"""在同一 IPI 块矩阵上完成 PCA、双路 APG 和稀疏矩阵融合。"""

from collections.abc import Callable
from time import perf_counter

import numpy as np

from AlgorithmLibrary.IPI.ipi import (
    PatchGrid, normalize_patch_image, prepare_image_parameters, shrink_singular_values, solve_apg, validate_image,
)
from AlgorithmLibrary.对matchMatrix的PCA.pca import PATCH_BATCH_BYTES, _fit, validate_components


def shrink_from_gram(matrix: np.ndarray, threshold: float) -> tuple[np.ndarray, int]:
    """Evaluate the same singular-value shrinkage from the smaller left Gram matrix."""
    eigenvalues, vectors = np.linalg.eigh(matrix @ matrix.T)
    squared_threshold = threshold**2
    roundoff = np.finfo(np.float64).eps * max(matrix.shape) * max(float(eigenvalues[-1]), 0.0)
    if squared_threshold <= roundoff or np.any(np.abs(eigenvalues - squared_threshold) <= roundoff):
        return shrink_singular_values(matrix, threshold)
    active = eigenvalues > squared_threshold
    left = vectors[:, active]
    weights = 1 - threshold / np.sqrt(eigenvalues[active])
    background = np.empty_like(matrix)
    np.matmul(left * weights, left.T @ matrix, out=background)
    return background, len(weights)


def split_matrix(image: np.ndarray, grid: PatchGrid, components: int) -> tuple[np.ndarray, np.ndarray, dict]:
    validate_components(grid, components)
    observed = grid.extract(image)
    offset, scale = normalize_patch_image(observed)
    features, _ = observed.shape
    batch_columns = max(1, PATCH_BATCH_BYTES // (features * observed.itemsize))
    rows_per_batch = max(1, batch_columns // len(grid.columns))
    normalized_image = (image.astype(np.float64) - offset) / scale
    mean, basis, leading, total, solver = _fit(normalized_image, grid, components, rows_per_batch)
    pc = np.empty_like(observed)
    split_error = 0.0
    for first in range(0, observed.shape[1], batch_columns):
        columns = slice(first, first + batch_columns)
        batch = observed[:, columns]
        projected = mean + basis @ (basis.T @ (batch - mean))
        pc[:, columns] = projected
        residual = batch - projected
        split_error = max(split_error, float(np.max(np.abs(projected + residual - batch))))
        batch[...] = residual
    return pc, observed, {
        "offset": offset, "scale": scale, "pca_solver": solver,
        "cumulative_explained_variance_ratio": float(leading.sum() / total) if total > 0 else None,
        "split_max_abs_error": split_error,
    }


def decompose(
    image: np.ndarray,
    grid: PatchGrid,
    components: int,
    parameters: dict,
    progress: Callable[[str, dict], None] | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    pc, oc, summary = split_matrix(image, grid, components)
    use_gram = pc.shape[1] >= 4 * pc.shape[0]
    background_step = shrink_from_gram if use_gram else shrink_singular_values
    summary["background_step"] = "left_gram_with_svd_fallback" if use_gram else "economic_svd"
    scale = summary["scale"]
    solver_summary = {}

    def solve(matrix: np.ndarray, role: str) -> np.ndarray:
        if progress is not None:
            progress(role, {})
        start = perf_counter()
        callback = (lambda entry: progress(role, entry)) if progress is not None else None
        result = solve_apg(matrix, **parameters, progress=callback, background_step=background_step)
        solver_summary[role] = {"apg_seconds": perf_counter() - start, "stop_reason": result.stop_reason,
                                "mu_floor": result.mu_floor, "trace": result.trace}
        return result.target

    sparse_pc = solve(pc, "PC")
    del pc
    sparse_oc = solve(oc, "OC")
    del oc
    responses = {"pc": grid.reconstruct(sparse_pc), "oc": grid.reconstruct(sparse_oc)}
    sparse_oc += sparse_pc
    del sparse_pc
    responses["sum"] = grid.reconstruct(sparse_oc)
    del sparse_oc
    summary["image_sum_max_abs_difference"] = scale * float(
        np.max(np.abs(responses["sum"] - (responses["oc"] + responses["pc"])))
    )
    for response in responses.values():
        response *= scale
    summary["apg"] = solver_summary
    return responses, summary


def decompose_image(
    image: np.ndarray, *, n_components: int, progress: Callable[[str, dict], None] | None = None, **parameters,
) -> tuple[dict[str, np.ndarray], dict]:
    """Run the signed PC/OC fusion directly on a grayscale array."""
    validate_image(image)
    grid, solver = prepare_image_parameters(image.shape, parameters)
    return decompose(image, grid, n_components, solver, progress)
