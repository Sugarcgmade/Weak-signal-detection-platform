"""Signed PC sparse recovery on the sliding-window coefficient grid."""

from math import hypot, isfinite, sqrt

import numpy as np

from AlgorithmLibrary.IPI.ipi import PatchGrid, frobenius_norm, shrink_singular_values
from AlgorithmLibrary.对matchMatrix的PCA.pca import validate_components


def _compress_pc(pc: np.ndarray, components: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Recover an orthonormal basis of the already fitted PC subspace in batches."""
    features, samples = pc.shape
    extrema = (float(pc.min()), float(pc.max()))
    if not all(map(isfinite, extrema)):
        raise ValueError("PC 块矩阵的条目须有限。")
    precision = np.finfo(pc.dtype).eps if pc.dtype.kind == "f" else np.finfo(float).eps
    roundoff = 128 * max(precision, np.finfo(float).eps) * max(map(abs, extrema)) * sqrt(features)

    # Relative centering keeps a repeated window vector exactly constant in floating point.
    reference = pc[:, :1].astype(np.float64)
    mean_difference = np.zeros_like(reference)
    batch_columns = 128
    for first in range(0, samples, batch_columns):
        batch = slice(first, first + batch_columns)
        mean_difference += (pc[:, batch] - reference).sum(axis=1, keepdims=True)
    mean_difference /= samples

    basis = np.empty((features, 0))
    scores = np.zeros((components, samples))
    max_error = 0.0
    for first in range(0, samples, batch_columns):
        batch = slice(first, first + batch_columns)
        centered = pc[:, batch] - reference - mean_difference
        residual = centered - basis @ (basis.T @ centered)
        for _ in range(components - basis.shape[1]):
            lengths = np.linalg.norm(residual, axis=0)
            pivot = int(np.argmax(lengths))
            if lengths[pivot] <= roundoff:
                break
            vector = residual[:, pivot]
            vector = vector - basis @ (basis.T @ vector)
            vector /= np.linalg.norm(vector)
            basis = np.column_stack((basis, vector))
            residual -= np.outer(vector, vector @ residual)
        batch_scores = basis.T @ centered
        error = float(np.max(np.linalg.norm(centered - basis @ batch_scores, axis=0)))
        if error > roundoff:
            raise ValueError("去均值后的 PC 块矩阵超出了指定主空间的秩。")
        max_error = max(max_error, error)
        scores[:basis.shape[1], batch] = batch_scores
    return basis, scores, max_error


def _window_edges(grid: PatchGrid, graph: str, shuffle_seed: int) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    if graph == "none":
        return [], 0
    windows = np.arange(grid.matrix_shape[1]).reshape(len(grid.rows), len(grid.columns))
    edges = [
        (windows[:, :-1].ravel(), windows[:, 1:].ravel()),
        (windows[:-1, :].ravel(), windows[1:, :].ravel()),
    ]
    if graph == "spatial":
        return edges, 0

    # Relabel only within equal-degree groups, including corners and boundary windows.
    degrees = np.bincount(np.concatenate([endpoint for pair in edges for endpoint in pair]), minlength=windows.size)
    permutation = np.arange(windows.size)
    rng = np.random.default_rng(shuffle_seed)
    for degree in np.unique(degrees):
        group = np.flatnonzero(degrees == degree)
        permutation[group] = rng.permutation(group)
    shuffled = [(permutation[left], permutation[right]) for left, right in edges]
    original_pairs = {tuple(sorted((int(i), int(j)))) for left, right in edges for i, j in zip(left, right)}
    changed = sum(
        tuple(sorted((int(i), int(j)))) not in original_pairs
        for left, right in shuffled for i, j in zip(left, right)
    )
    return shuffled, changed


def _laplacian(values: np.ndarray, edges: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    gradient = np.zeros_like(values)
    for left, right in edges:
        # Each source and destination appears at most once per edge orientation.
        differences = values[:, left] - values[:, right]
        gradient[:, left] += differences
        gradient[:, right] -= differences
    return gradient


def _group_shrink(values: np.ndarray, threshold: float) -> np.ndarray:
    lengths = np.linalg.norm(values, axis=0)
    fractions = np.divide(
        np.maximum(lengths - threshold, 0), lengths, out=np.zeros_like(lengths), where=lengths > 0,
    )
    return values * fractions


def fit_coefficient_pc(
    pc: np.ndarray,
    grid: PatchGrid,
    n_components: int = 5,
    *,
    graph: str = "spatial",
    shuffle_seed: int = 20261130,
    nuclear_weight: float = 0.04,
    graph_weight: float = 0.3,
    sparse_weight: float = 0.26,
    tolerance: float = 1e-7,
    max_iterations: int = 1000,
) -> tuple[np.ndarray, dict]:
    """Fit low-rank background C and column-group outliers A to centered PC scores.

    The input retains the patch mean and uses the IPI normalization shared with OC.
    Solve 0.5||Z-C-A||_F² + τ||C||_* + λ||A||₂,₁ + γ/2 Σ_edges||C_i-C_j||²
    in scores Z with unit root-mean-square window norm. The dimensionless τ is
    nuclear_weight times sqrt(number of windows), λ is sparse_weight, and γ is
    graph_weight. Return U A in the input matrix's units and window order.
    """
    pc = np.asarray(pc)
    if pc.shape != grid.matrix_shape or pc.dtype.kind not in "fiu":
        raise ValueError("需要与窗口网格一致的实数 PC 块矩阵。")
    validate_components(grid, n_components)
    if graph not in ("spatial", "shuffled", "none"):
        raise ValueError("graph 须为 spatial、shuffled 或 none。")
    if type(shuffle_seed) is not int or shuffle_seed < 0:
        raise ValueError("打乱邻接的种子须为非负整数。")
    if not all(isfinite(x) and x > 0 for x in (nuclear_weight, sparse_weight, tolerance)):
        raise ValueError("核范数权重、列稀疏权重和收敛容差须为正有限数。")
    if not isfinite(graph_weight) or graph_weight < 0:
        raise ValueError("邻接平滑权重须为非负有限数。")
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("最大迭代数须为正整数。")

    basis, scores, projection_error = _compress_pc(pc, n_components)
    windows = scores.shape[1]
    score_scale = frobenius_norm(scores) / sqrt(windows)
    edges, changed_edges = _window_edges(grid, graph, shuffle_seed)
    diagnostics = {
        "graph": graph,
        "shuffle_seed": shuffle_seed if graph == "shuffled" else None,
        "edge_count": sum(left.size for left, _ in edges),
        "changed_edges": changed_edges,
        "window_count": windows,
        "effective_pc_rank": basis.shape[1],
        "maximum_pc_column_projection_error": projection_error,
        "score_rms": score_scale,
        "nuclear_penalty": nuclear_weight * sqrt(windows),
        "sparse_penalty": sparse_weight,
        "graph_penalty": graph_weight if edges else 0.0,
        "background_rank": 0,
        "active_windows": 0,
        "relative_sparse_norm": 0.0,
        "relative_fit_residual": 0.0,
        "objective": 0.0,
        "stationarity": 0.0,
        "iterations": 0,
        "stop_reason": "constant_pc",
        "trace": [],
    }
    if score_scale == 0:
        return np.zeros_like(pc, dtype=np.float64), diagnostics

    z = scores / score_scale
    tau, lam, gamma = (diagnostics[key] for key in ("nuclear_penalty", "sparse_penalty", "graph_penalty"))
    # Eliminating A by exact group shrinkage gives a Huber loss in Z-C. Its gradient
    # has Lipschitz bound 1; the grid Laplacian has spectral norm at most 2*4.
    step = 1 / (1 + 8 * gamma)
    current = z.copy()
    extrapolated = current
    acceleration = 1.0
    stop_reason = "max_iterations"
    trace = diagnostics["trace"]
    for iteration in range(1, max_iterations + 1):
        difference = z - extrapolated
        gradient = _group_shrink(difference, lam) - difference
        if gamma:
            gradient += gamma * _laplacian(extrapolated, edges)
        background, rank = shrink_singular_values(extrapolated - step * gradient, step * tau)
        criterion = frobenius_norm(extrapolated - background) / (step * sqrt(windows))
        remainder = z - background
        anomalies = _group_shrink(remainder, lam)
        column_lengths = np.linalg.norm(anomalies, axis=0)
        residual = frobenius_norm(remainder - anomalies) / sqrt(windows)
        entry = {
            "iteration": iteration,
            "background_rank": rank,
            "active_windows": int(np.count_nonzero(column_lengths)),
            "relative_fit_residual": residual,
            "stationarity": criterion,
        }
        trace.append(entry)
        if criterion <= tolerance:
            stop_reason = "tolerance"
            break

        direction = background - current
        if np.vdot(extrapolated - background, direction) > 0:
            # Gradient restart discards momentum when it points against descent.
            acceleration, extrapolated = 1.0, background
        else:
            next_acceleration = (1 + hypot(1, 2 * acceleration)) / 2
            extrapolated = background + ((acceleration - 1) / next_acceleration) * direction
            acceleration = next_acceleration
        current = background

    objective = (
        0.5 * windows * residual**2
        + tau * float(np.linalg.svd(background, compute_uv=False).sum())
        + lam * float(column_lengths.sum())
        + 0.5 * gamma * float(np.vdot(background, _laplacian(background, edges)))
    )
    sparse_pc = np.empty_like(pc, dtype=np.float64, order="F")
    np.matmul(basis, anomalies[:basis.shape[1]] * score_scale, out=sparse_pc)
    diagnostics.update({
        "iterations": iteration,
        "objective": objective,
        "background_rank": rank,
        "active_windows": entry["active_windows"],
        "relative_sparse_norm": frobenius_norm(anomalies) / sqrt(windows),
        "relative_fit_residual": residual,
        "stationarity": criterion,
        "stop_reason": stop_reason,
    })
    return sparse_pc, diagnostics
