"""Gao et al. (2013) IPI decomposition for non-commercial research."""

from dataclasses import dataclass
from itertools import product
from math import ceil, hypot, isfinite, sqrt
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class PatchGrid:
    image_shape: tuple[int, int]
    patch_height: int
    patch_width: int
    y_step: int
    x_step: int

    def __post_init__(self) -> None:
        for length, patch, step in zip(
            self.image_shape, (self.patch_height, self.patch_width), (self.y_step, self.x_step)
        ):
            if type(patch) is not int or type(step) is not int or not 1 <= step <= patch <= length:
                raise ValueError("每轴须满足 1 ≤ 步长 ≤ 窗口尺寸 ≤ 图像尺寸，且窗口和步长须为整数。")

    @property
    def rows(self) -> range:
        return range(0, self.image_shape[0] - self.patch_height + 1, self.y_step)

    @property
    def columns(self) -> range:
        return range(0, self.image_shape[1] - self.patch_width + 1, self.x_step)

    @property
    def covered_shape(self) -> tuple[int, int]:
        return self.rows[-1] + self.patch_height, self.columns[-1] + self.patch_width

    @property
    def matrix_shape(self) -> tuple[int, int]:
        return self.patch_height * self.patch_width, len(self.rows) * len(self.columns)

    def extract(self, image: np.ndarray) -> np.ndarray:
        if image.shape != self.image_shape:
            raise ValueError("输入图像尺寸与窗口网格不一致。")
        matrix = np.empty(self.matrix_shape, dtype=np.float64, order="F")
        for index, (y, x) in enumerate(product(self.rows, self.columns)):
            patch = image[y : y + self.patch_height, x : x + self.patch_width]
            matrix[:, index] = patch.ravel(order="F")
        return matrix

    def reconstruct(self, matrix: np.ndarray) -> np.ndarray:
        if matrix.shape != self.matrix_shape:
            raise ValueError("Patch-Image 矩阵尺寸与窗口网格不一致。")
        image = np.zeros(self.image_shape, dtype=np.float64)
        covered_height, covered_width = self.covered_shape
        overlap_y = ceil(self.patch_height / self.y_step)
        overlap_x = ceil(self.patch_width / self.x_step)
        for top in range(0, covered_height, 64):
            bottom = min(top + 64, covered_height)
            values = np.full((bottom - top, covered_width, overlap_y * overlap_x), np.nan)
            first_row = max(0, (top - self.patch_height) // self.y_step + 1)
            last_row = min(len(self.rows), (bottom - 1) // self.y_step + 1)
            for row_index in range(first_row, last_row):
                y = self.rows[row_index]
                start, stop = max(y, top), min(y + self.patch_height, bottom)
                for column_index, x in enumerate(self.columns):
                    index = row_index * len(self.columns) + column_index
                    patch = matrix[:, index].reshape((self.patch_height, self.patch_width), order="F")
                    # Windows sharing a slot cannot overlap in both dimensions.
                    slot = (row_index % overlap_y) * overlap_x + column_index % overlap_x
                    values[start - top : stop - top, x : x + self.patch_width, slot] = patch[start - y : stop - y]
            image[top:bottom, :covered_width] = np.nanmedian(values, axis=2, overwrite_input=True)
        return image


def normalize_patch_image(matrix: np.ndarray) -> tuple[float, float]:
    """Apply MATLAB mat2gray in place and return the affine offset and scale."""
    minimum, maximum = float(matrix.min()), float(matrix.max())
    scale = maximum - minimum
    if scale == 0:
        np.clip(matrix, 0, 1, out=matrix)
        return minimum - float(matrix.flat[0]), 1.0
    matrix -= minimum
    matrix /= scale
    return minimum, scale


def frobenius_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix.ravel(order="K")))


@dataclass
class APGResult:
    background: np.ndarray
    target: np.ndarray
    mu_floor: float
    stop_reason: str
    trace: list[dict[str, int | float]]


def shrink_singular_values(matrix: np.ndarray, threshold: float) -> tuple[np.ndarray, int]:
    left, singular_values, right = np.linalg.svd(matrix, full_matrices=False)
    rank = int(np.count_nonzero(singular_values > threshold))
    background = np.empty_like(matrix)
    np.matmul((left[:, :rank] * (singular_values[:rank] - threshold)), right[:rank], out=background)
    return background, rank


def solve_apg(
    observed: np.ndarray,
    *,
    lambda_weight: float,
    continuation_decay: float,
    mu_floor_factor: float,
    tolerance: float,
    max_iterations: int,
    rank_stability_iterations: int,
    cardinality_tolerance: int,
    rank_limit_fraction: float,
    progress: Callable[[dict[str, int | float]], None] | None = None,
    background_step: Callable[[np.ndarray, float], tuple[np.ndarray, int]] = shrink_singular_values,
) -> APGResult:
    """Solve paper Eq. (10) with the continuation and stops in APG_IR.m."""
    if observed.ndim != 2 or min(observed.shape) < 4:
        raise ValueError("IPI 需要至少四个奇异值来设置 μ。请检查窗口和步长。")
    if not all(isfinite(value) and value > 0 for value in (lambda_weight, mu_floor_factor, tolerance)):
        raise ValueError("λ、μ 下限系数和收敛容差须为正有限数。")
    if not 0 < continuation_decay < 1 or not 0 < rank_limit_fraction <= 1:
        raise ValueError("μ 递减系数须介于 0 和 1 之间，秩上限比例须介于 0 和 1（含）之间。")
    if any(type(value) is not int or value < 1 for value in (max_iterations, rank_stability_iterations, cardinality_tolerance)):
        raise ValueError("最大迭代数、秩稳定次数和稀疏项非零数容差须为正整数。")

    singular_values = np.linalg.svd(observed, compute_uv=False)
    mu = float(singular_values[1])
    mu_floor = mu_floor_factor * float(singular_values[3])
    observed_norm = frobenius_norm(observed)
    difference = previous_difference = np.zeros_like(observed)
    acceleration = previous_acceleration = 1.0
    previous_rank = reference_cardinality = stable_iterations = 0
    trace = []
    stop_reason = "max_iterations"

    for iteration in range(1, max_iterations + 1):
        # At step size 1/2, both gradient arguments depend only on Y_B - Y_T.
        momentum = difference - previous_difference
        momentum *= (previous_acceleration - 1) / acceleration
        momentum += difference
        background_argument = observed + momentum
        background_argument *= 0.5
        singular_threshold = mu / 2
        background, rank = background_step(background_argument, singular_threshold)
        del background_argument

        target_argument = observed - momentum
        target_argument *= 0.5
        target = np.abs(target_argument)
        target -= lambda_weight * singular_threshold
        np.maximum(target, 0, out=target)
        np.copysign(target, target_argument, out=target)
        del target_argument
        cardinality = int(np.count_nonzero(target))

        previous_difference, difference = difference, background - target
        # The two stopping residuals of APG_IR are opposites because tau = 2.
        momentum -= difference
        denominator = 2 * max(1, hypot(frobenius_norm(background), frobenius_norm(target)))
        criterion = sqrt(2) * frobenius_norm(momentum) / denominator
        np.subtract(observed, background, out=momentum)
        momentum -= target
        residual = frobenius_norm(momentum) / (observed_norm or 1.0)
        del momentum
        if not isfinite(criterion) or not isfinite(residual):
            raise ValueError("APG 迭代出现非有限值。")
        entry = {
            "iteration": iteration, "mu": mu, "rank": rank, "cardinality": cardinality,
            "stopping_criterion": criterion, "relative_patch_residual": residual,
        }
        trace.append(entry)
        if progress is not None:
            progress(entry)

        if rank == previous_rank:
            stable_iterations += 1
        else:
            stable_iterations = 0
            reference_cardinality = cardinality
        if criterion <= tolerance:
            stop_reason = "tolerance"
            break
        if stable_iterations > rank_stability_iterations and abs(cardinality - reference_cardinality) < cardinality_tolerance:
            stop_reason = "rank_stability"
            break
        if rank > rank_limit_fraction * min(observed.shape):
            stop_reason = "rank_limit"
            break
        if iteration == max_iterations:
            break
        del background, target
        previous_rank = rank
        previous_acceleration, acceleration = acceleration, (1 + sqrt(1 + 4 * acceleration**2)) / 2
        mu = max(continuation_decay * mu, mu_floor)

    return APGResult(background, target, mu_floor, stop_reason, trace)
