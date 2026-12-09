"""逐图对 IPI 的 Patch Matrix 做中心化 PCA。"""

from dataclasses import dataclass
from bisect import bisect_right

import numpy as np

from AlgorithmLibrary.IPI.ipi import PatchGrid, validate_image


PATCH_BATCH_BYTES = 64 * 1024**2


@dataclass(frozen=True)
class PCAResult:
    pc: np.ndarray
    oc: np.ndarray
    explained_variance: np.ndarray
    explained_variance_ratio: np.ndarray | None
    solver: str


def validate_components(grid: PatchGrid, n_components: int) -> None:
    features, samples = grid.matrix_shape
    limit = min(features, samples - 1)
    if type(n_components) is not int or not 1 <= n_components <= limit:
        raise ValueError(f"当前 Patch Matrix 可选的主成分数为 1 至 {limit}，实际为 {n_components}。")


def _extract_rows(image: np.ndarray, grid: PatchGrid, first: int, stop: int) -> tuple[PatchGrid, np.ndarray]:
    band = image[grid.rows[first] : grid.rows[stop - 1] + grid.patch_height]
    band_grid = PatchGrid(band.shape, grid.patch_height, grid.patch_width, grid.y_step, grid.x_step,
                          grid.boundary_mode, tuple(y - grid.rows[first] for y in grid.rows[first:stop]),
                          tuple(grid.columns))
    return band_grid, band_grid.extract(band)


def _patch_batches(image: np.ndarray, grid: PatchGrid, rows_per_batch: int):
    for first in range(0, len(grid.rows), rows_per_batch):
        _, patches = _extract_rows(image, grid, first, min(first + rows_per_batch, len(grid.rows)))
        yield patches


def _fit(image: np.ndarray, grid: PatchGrid, k: int, rows_per_batch: int):
    features, samples = grid.matrix_shape
    if samples <= features and len(grid.rows) <= rows_per_batch:
        patches = grid.extract(image)
        mean = patches.mean(axis=1, keepdims=True)
        patches -= mean
        left, singular_values, _ = np.linalg.svd(patches, full_matrices=False)
        squared = singular_values**2
        return mean, left[:, :k].copy(), squared[:k], float(squared.sum()), "svd"

    mean = np.zeros((features, 1), dtype=np.float64)
    for patches in _patch_batches(image, grid, rows_per_batch):
        mean[:, 0] += patches.sum(axis=1)
    mean /= samples

    scatter = np.zeros((features, features), dtype=np.float64)
    for patches in _patch_batches(image, grid, rows_per_batch):
        patches -= mean
        scatter += patches @ patches.T
    total = float(scatter.trace())
    eigenvalues, vectors = np.linalg.eigh(scatter)
    leading = np.maximum(eigenvalues[-k:][::-1], 0)
    return mean, vectors[:, -k:][:, ::-1].copy(), leading, total, "covariance_eigh"


def decompose(image: np.ndarray, grid: PatchGrid, n_components: int) -> PCAResult:
    """将前 k 个主方向和均值重建为 PC，将正交补重建为 OC。"""
    if image.shape != grid.image_shape or not np.isfinite(image).all():
        raise ValueError("需要与 IPI 网格尺寸一致且像素有限的灰度图。")
    validate_components(grid, n_components)
    features, samples = grid.matrix_shape
    bytes_per_row = features * len(grid.columns) * np.dtype(np.float64).itemsize
    rows_per_batch = max(1, PATCH_BATCH_BYTES // bytes_per_row)
    mean, basis, leading, total, solver = _fit(image, grid, n_components, rows_per_batch)

    covered_height, covered_width = grid.covered_shape
    pc = np.zeros(image.shape, dtype=np.float64)
    overlap_rows = (grid.patch_height - 1) // grid.y_step
    band_height = max(1, rows_per_batch - overlap_rows) * grid.y_step
    for top in range(0, covered_height, band_height):
        bottom = min(top + band_height, covered_height)
        # 保留所有覆盖当前条带的块，确保中位数与整矩阵重建一致。
        first = bisect_right(grid.rows, top - grid.patch_height)
        stop = bisect_right(grid.rows, bottom - 1)
        band_grid, patches = _extract_rows(image, grid, first, stop)
        patches -= mean
        projected = basis @ (basis.T @ patches)
        projected += mean
        reconstruction = band_grid.reconstruct(projected)
        offset = top - grid.rows[first]
        pc[top:bottom, :covered_width] = reconstruction[offset : offset + bottom - top, :covered_width]

    oc = np.zeros_like(pc)
    covered = np.s_[:covered_height, :covered_width]
    # 同一输出像素在所有原始块中取同一个值，因此这等价于逐块残差的中位数重建。
    oc[covered] = image[covered] - pc[covered]
    return PCAResult(pc, oc, leading / (samples - 1), leading / total if total > 0 else None, solver)


def decompose_image(
    image: np.ndarray, *, patch_height: int, patch_width: int, y_step: int, x_step: int, n_components: int,
    boundary_mode: str = "legacy",
) -> PCAResult:
    """Run centered PCA directly on a grayscale array."""
    validate_image(image)
    return decompose(image, PatchGrid(image.shape, patch_height, patch_width, y_step, x_step, boundary_mode), n_components)
