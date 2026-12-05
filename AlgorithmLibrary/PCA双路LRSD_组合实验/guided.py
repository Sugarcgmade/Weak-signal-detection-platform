"""块矩阵双路实验的 OC 导引逐位置 PC 软阈值。"""

from collections.abc import Callable
from dataclasses import dataclass
from math import hypot, isfinite, sqrt
from time import perf_counter

import cv2
import numpy as np

from AlgorithmLibrary.IPI.ipi import (
    APGResult, PatchGrid, frobenius_norm, normalize_patch_image, shrink_singular_values, solve_apg,
)

from .decomposition import split_matrix


def solve_weighted_apg(
    observed: np.ndarray,
    weights: np.ndarray,
    *,
    lambda_weight: float,
    continuation_decay: float,
    mu_floor_factor: float,
    tolerance: float,
    max_iterations: int,
    rank_stability_iterations: int,
    cardinality_tolerance: int,
    rank_limit_fraction: float,
    background_step: Callable[[np.ndarray, float], tuple[np.ndarray, int]] = shrink_singular_values,
) -> APGResult:
    """IPI 1.0 的 APG，PC 稀疏项改用逐位置阈值 μλW/2。"""
    if observed.ndim != 2 or min(observed.shape) < 4:
        raise ValueError("APG 需要至少四个奇异值来设置 μ。")
    if weights.shape != observed.shape or not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError("PC 权重须与块矩阵同形，且为正有限数。")
    if not all(isfinite(value) and value > 0 for value in (lambda_weight, mu_floor_factor, tolerance)):
        raise ValueError("λ、μ 下限系数和收敛容差须为正有限数。")
    if not 0 < continuation_decay < 1 or not 0 < rank_limit_fraction <= 1:
        raise ValueError("μ 递减系数须介于 0 和 1 之间，秩上限比例须介于 0 和 1（含）之间。")
    if any(type(value) is not int or value < 1 for value in (max_iterations, rank_stability_iterations, cardinality_tolerance)):
        raise ValueError("最大迭代数、秩稳定次数和稀疏项非零数容差须为正整数。")

    weighted_lambda = lambda_weight * weights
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
        target -= weighted_lambda * singular_threshold
        np.maximum(target, 0, out=target)
        np.copysign(target, target_argument, out=target)
        del target_argument
        cardinality = int(np.count_nonzero(target))

        previous_difference, difference = difference, background - target
        momentum -= difference
        denominator = 2 * max(1, hypot(frobenius_norm(background), frobenius_norm(target)))
        criterion = sqrt(2) * frobenius_norm(momentum) / denominator
        np.subtract(observed, background, out=momentum)
        momentum -= target
        residual = frobenius_norm(momentum) / (observed_norm or 1.0)
        del momentum
        if not isfinite(criterion) or not isfinite(residual):
            raise ValueError("APG 迭代出现非有限值。")
        trace.append({
            "iteration": iteration, "mu": mu, "rank": rank, "cardinality": cardinality,
            "stopping_criterion": criterion, "relative_patch_residual": residual,
        })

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


@dataclass(frozen=True)
class Guidance:
    mask: np.ndarray
    peaks: list[dict]
    threshold: float


def find_guidance(
    image: np.ndarray, *, smooth_sigma: float, threshold_sigma: float, radius_pixels: int, max_peaks: int,
) -> Guidance:
    """平滑有符号 OC 稀疏图，再从正局部峰生成像素圆盘。"""
    smooth = cv2.GaussianBlur(image, (0, 0), smooth_sigma, borderType=cv2.BORDER_REFLECT_101)
    threshold = max(0.0, float(smooth.mean() + threshold_sigma * smooth.std()))
    neighbor_max = cv2.dilate(smooth, np.ones((3, 3), dtype=np.uint8))
    ys, xs = np.nonzero((smooth > threshold) & (image > 0) & (smooth == neighbor_max))
    order = np.argsort(-smooth[ys, xs], kind="stable")
    peaks = []
    mask = np.zeros(image.shape, dtype=np.uint8)
    for index in order:
        x, y = int(xs[index]), int(ys[index])
        if any((x - p["x"]) ** 2 + (y - p["y"]) ** 2 <= (2 * radius_pixels) ** 2 for p in peaks):
            continue
        cv2.circle(mask, (x, y), radius_pixels, 1, thickness=-1)
        peaks.append({"x": x, "y": y, "smoothed_response": float(smooth[y, x])})
        if len(peaks) == max_peaks:
            break
    return Guidance(mask, peaks, threshold)


def _zero_sparse_kkt(
    pc: np.ndarray, lambda_weight: float, weights: dict[str, np.ndarray], legacy: APGResult,
) -> dict:
    """固定 μ 时，所有比值 ≤ 1 是 PC 稀疏项可全零的充要条件。"""
    left, singular_values, right = np.linalg.svd(pc, full_matrices=False)
    result = {}
    for label, mu in (("legacy_stop", legacy.trace[-1]["mu"]), ("mu_floor", legacy.mu_floor)):
        ratios = {}
        if mu > 0:
            # X - SVT_μ(X) 的奇异值等于 min(σ, μ)。
            residual = np.abs((left * np.minimum(singular_values, mu)) @ right)
            ratios = {
                role: float(np.max(residual / (mu * lambda_weight * weight)))
                for role, weight in weights.items()
            }
        result[label] = {"mu": mu, "ratios": ratios}
    return result


def run_ablation(
    image: np.ndarray, grid: PatchGrid, components: int, apg_parameters: dict, guidance_parameters: dict,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """同一归一化和块网格下求解 IPI 与四种 PC 权重。"""
    if grid.covered_shape != image.shape:
        raise ValueError("本预试要求块网格完全覆盖图像。")
    observed = grid.extract(image)
    offset, scale = normalize_patch_image(observed)
    pc, oc, pca = split_matrix(image, grid, components)
    if (offset, scale) != (pca["offset"], pca["scale"]):
        raise ValueError("IPI 与双路必须共用强度坐标。")
    apg = {}

    def solve(role: str, matrix: np.ndarray, weights: np.ndarray | None = None) -> APGResult:
        transpose_retries = 0

        def shrink(argument: np.ndarray, threshold: float) -> tuple[np.ndarray, int]:
            nonlocal transpose_retries
            try:
                return shrink_singular_values(argument, threshold)
            except np.linalg.LinAlgError:
                # Transposition preserves the singular values and their soft-thresholding.
                transpose_retries += 1
                result, rank = shrink_singular_values(argument.T, threshold)
                return result.T, rank

        start = perf_counter()
        if weights is None:
            result = solve_apg(matrix, **apg_parameters, background_step=shrink)
        else:
            result = solve_weighted_apg(matrix, weights, **apg_parameters, background_step=shrink)
        apg[role] = {
            "stop_reason": result.stop_reason, "mu_floor": result.mu_floor, "trace": result.trace,
            "seconds": perf_counter() - start, "svd_transpose_retries": transpose_retries,
        }
        return result

    ipi = solve("ipi", observed)
    oc_fit = solve("oc", oc)
    oc_sparse = grid.reconstruct(oc_fit.target) * scale
    pc_weight = guidance_parameters["pc_weight"]
    guide = find_guidance(oc_sparse, **{key: value for key, value in guidance_parameters.items() if key != "pc_weight"})
    shift = tuple(length // 2 for length in image.shape)
    shifted = np.roll(guide.mask, shift, axis=(0, 1))
    weights = {
        "legacy": np.ones(pc.shape, dtype=np.float64),
        "uniform": np.full(pc.shape, pc_weight),
        "shifted": 1 - (1 - pc_weight) * grid.extract(shifted),
        "guided": 1 - (1 - pc_weight) * grid.extract(guide.mask),
    }
    legacy_pc = solve("legacy", pc)
    responses = {"ipi": grid.reconstruct(ipi.target) * scale, "oc": oc_sparse}
    saved = {
        "pc": grid.reconstruct(pc) * scale + offset,
        "oc": grid.reconstruct(oc) * scale,
        "ipi_background": grid.reconstruct(ipi.background) * scale + offset,
        "legacy_pc_sparse": grid.reconstruct(legacy_pc.target) * scale,
        "guide": guide.mask,
        "shifted_guide": shifted,
    }
    fusions = {}
    for role, weight in weights.items():
        fit = legacy_pc if role == "legacy" else solve(role, pc, weight)
        responses[role] = grid.reconstruct(oc_fit.target + fit.target) * scale
        delta = responses[role] - oc_sparse
        fusions[role] = {
            "image_pixels_changed_from_oc": int(np.count_nonzero(delta)),
            "image_max_abs_change_from_oc": float(np.max(np.abs(delta))),
            "matrix_weight_pixels_relaxed": int(np.count_nonzero(weight < 1)),
        }
        if role == "guided":
            saved["guided_pc_sparse"] = grid.reconstruct(fit.target) * scale
    diagnostic = _zero_sparse_kkt(pc, apg_parameters["lambda_weight"], weights, legacy_pc)
    return responses, saved, {
        "pca": pca, "apg": apg, "fusions": fusions,
        "guidance": {"peaks": guide.peaks, "threshold": guide.threshold, "image_pixels_relaxed": int(guide.mask.sum()),
                     "shift_yx": shift, "shifted_image_pixels_relaxed": int(shifted.sum())},
        "pc_zero_sparse_kkt": diagnostic,
    }
