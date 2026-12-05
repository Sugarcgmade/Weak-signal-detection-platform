"""Low-rank background with competing projected PSF and impulse atoms."""

from dataclasses import dataclass
from math import sqrt
from time import perf_counter

import cv2
import numpy as np

from AlgorithmLibrary.IPI.ipi import PatchGrid, frobenius_norm, normalize_patch_image, shrink_singular_values, solve_apg

from .run_hot_pixel_pilot import median3_reflect


PARTS = ("full", "pc", "oc")


def _svd(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        return np.linalg.svd(values, full_matrices=False)
    except np.linalg.LinAlgError:
        right, spectrum, left = np.linalg.svd(values.T, full_matrices=False)
        return left.T, spectrum, right.T


@dataclass(frozen=True)
class PatchProjection:
    grid: PatchGrid
    basis: np.ndarray

    @classmethod
    def from_matrix(cls, matrix: np.ndarray, grid: PatchGrid, n_components: int) -> "PatchProjection":
        centered = matrix - matrix.mean(axis=1, keepdims=True)
        left, _, _ = _svd(centered)
        return cls(grid, left[:, :n_components].copy())

    def project(self, matrix: np.ndarray, part: str) -> np.ndarray:
        if part == "full":
            return matrix
        mean = matrix.mean(axis=1, keepdims=True)
        centered = matrix - mean
        direction = self.basis @ (self.basis.T @ centered)
        return mean + direction if part == "pc" else centered - direction

    def aggregate(self, matrix: np.ndarray) -> np.ndarray:
        result = np.zeros(self.grid.image_shape, dtype=np.float64)
        height, width = self.grid.patch_height, self.grid.patch_width
        n_columns = len(self.grid.columns)
        for i, y in enumerate(self.grid.rows):
            for j, x in enumerate(self.grid.columns):
                result[y:y + height, x:x + width] += matrix[:, i * n_columns + j].reshape((height, width), order="F")
        return result


def gaussian_readout(image: np.ndarray, sigma_inner: float, sigma_outer: float, radius: int) -> np.ndarray:
    size = (2 * radius + 1, 2 * radius + 1)
    return (
        cv2.GaussianBlur(image, size, sigma_inner, borderType=cv2.BORDER_REFLECT_101)
        - cv2.GaussianBlur(image, size, sigma_outer, borderType=cv2.BORDER_REFLECT_101)
    )


def shared_candidates(image: np.ndarray, matched: np.ndarray, params: dict) -> np.ndarray:
    maximum = cv2.dilate(matched, np.ones((3, 3), dtype=np.uint8))
    y, x = np.nonzero((matched > 0) & (matched == maximum))
    ordered = np.argsort(-matched[y, x], kind="stable")
    peaks: list[tuple[int, int]] = []
    spacing2 = params["psf_candidate_spacing"] ** 2
    for item in ordered:
        px, py = int(x[item]), int(y[item])
        if any((px - previous_x) ** 2 + (py - previous_y) ** 2 < spacing2 for previous_x, previous_y in peaks):
            continue
        peaks.append((px, py))
        if len(peaks) == params["psf_candidates"]:
            break
    impulse_map = image - median3_reflect(image)
    vy, vx = np.nonzero(impulse_map > 0)
    pulse_order = np.argsort(-impulse_map[vy, vx], kind="stable")[:params["pulse_candidates"]]
    pulses = [(int(vx[item]), int(vy[item])) for item in pulse_order]
    return np.asarray(list(dict.fromkeys(peaks + pulses)), dtype=np.intp).reshape(-1, 2)


@dataclass(frozen=True)
class AtomBank:
    patches: PatchProjection
    coordinates: np.ndarray
    kernel: np.ndarray
    norms: dict[str, np.ndarray]
    noise_gains: dict[str, np.ndarray]

    @classmethod
    def build(cls, patches: PatchProjection, coordinates: np.ndarray, sigma: float, radius: int) -> "AtomBank":
        ticks = np.arange(-radius, radius + 1, dtype=np.float64)
        gaussian = np.exp(-0.5 * (ticks / sigma) ** 2)
        kernel = gaussian / gaussian.sum()
        size = len(coordinates)
        norms = {part: np.zeros(2 * size) for part in PARTS}
        gains = {part: np.zeros(2 * size) for part in PARTS}
        bank = cls(patches, coordinates, kernel, norms, gains)
        for index, (x, y) in enumerate(coordinates):
            peak = np.zeros(patches.grid.image_shape, dtype=np.float64)
            peak[y, x] = 1.0
            for atom_index, pixels in ((index, bank.blur(peak)), (index + size, peak)):
                raw = patches.grid.extract(pixels)
                pc = patches.project(raw, "pc")
                for part, matrix in (("full", raw), ("pc", pc), ("oc", raw - pc)):
                    norm = frobenius_norm(matrix)
                    if norm > 1e-12:
                        norms[part][atom_index] = norm
                        gains[part][atom_index] = frobenius_norm(patches.aggregate(matrix)) / norm
        return bank

    def blur(self, image: np.ndarray) -> np.ndarray:
        return cv2.sepFilter2D(image, -1, self.kernel, self.kernel, borderType=cv2.BORDER_CONSTANT)

    def norm_factor(self, part: str) -> np.ndarray:
        return np.divide(1, self.norms[part], out=np.zeros_like(self.norms[part]), where=self.norms[part] > 0)

    def physical_maps(self, coefficients: np.ndarray, inverse_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        active = coefficients * inverse_norm
        positions = self.coordinates
        x, y = positions[:, 0], positions[:, 1]
        source = np.zeros(self.patches.grid.image_shape, dtype=np.float64)
        pulse = np.zeros_like(source)
        source[y, x], pulse[y, x] = np.split(active, 2)
        return source, pulse

    def forward(self, coefficients: np.ndarray, part: str, inverse_norm: np.ndarray) -> np.ndarray:
        source, pulse = self.physical_maps(coefficients, inverse_norm)
        return self.patches.project(self.patches.grid.extract(self.blur(source) + pulse), part)

    def adjoint(self, matrix: np.ndarray, part: str, inverse_norm: np.ndarray) -> np.ndarray:
        reduced = self.patches.aggregate(self.patches.project(matrix, part))
        x, y = self.coordinates[:, 0], self.coordinates[:, 1]
        return np.concatenate((self.blur(reduced)[y, x], reduced[y, x])) * inverse_norm


@dataclass(frozen=True)
class DictionaryFit:
    spots: np.ndarray
    pulse: np.ndarray
    diagnostics: dict


def _background(matrix: np.ndarray, shrinkage: float) -> tuple[np.ndarray, float, int]:
    left, values, right = _svd(matrix)
    rank = int(np.count_nonzero(values > shrinkage))
    surviving = values[:rank] - shrinkage
    return (left[:, :rank] * surviving) @ right[:rank], float(surviving.sum()), rank


def _pc_background(matrix: np.ndarray, basis: np.ndarray, shrinkage: float) -> tuple[np.ndarray, float, int]:
    """The PC range has at most k basis directions plus one orthogonal mean."""
    coefficients = basis.T @ matrix
    mean = matrix.mean(axis=1)
    perpendicular = mean - basis @ coefficients.mean(axis=1)
    length = float(np.linalg.norm(perpendicular))
    mean_axis = perpendicular / length if length > 1e-13 else np.zeros_like(perpendicular)
    compact = np.vstack((coefficients, np.full(matrix.shape[1], length if length > 1e-13 else 0)))
    reduced, nuclear, rank = _background(compact, shrinkage)
    return basis @ reduced[:-1] + mean_axis[:, None] * reduced[-1], nuclear, rank


def solve_dictionary(bank: AtomBank, observed: np.ndarray, part: str, noise: float, params: dict) -> DictionaryFit:
    """Minimize a convex nuclear-plus-nonnegative-sparse objective using variable projection."""
    start = perf_counter()
    inverse = bank.norm_factor(part)
    n_sources = len(bank.coordinates)
    type_penalty = np.repeat([params["psf_sigma_penalty"], params["pulse_sigma_penalty"]], n_sources)
    penalty = type_penalty * noise * bank.noise_gains[part]
    shrinkage = params["nuclear_sigma"] * noise * sum(sqrt(axis) for axis in observed.shape)

    def fit(values: np.ndarray) -> tuple[np.ndarray, float, int]:
        remainder = observed - bank.forward(values, part, inverse)
        if part == "pc":
            background, nuclear, rank = _pc_background(remainder, bank.patches.basis, shrinkage)
        else:
            background, nuclear, rank = _background(remainder, shrinkage)
        return background - remainder, nuclear, rank

    state = np.zeros(2 * n_sources)
    point = state.copy()
    acceleration = 1.0
    lipschitz = 1.0
    trace = []
    reason = "max_iterations"
    for step in range(1, params["max_iterations"] + 1):
        residual, _, _ = fit(point)
        gradient = bank.adjoint(residual, part, inverse)
        while True:
            updated = np.maximum(point - (gradient + penalty) / lipschitz, 0)
            delta = updated - point
            forward_delta = bank.forward(delta, part, inverse)
            norm_delta = float(np.dot(delta, delta))
            norm_forward = frobenius_norm(forward_delta) ** 2
            if norm_forward <= lipschitz * norm_delta * (1 + 1e-12) or norm_delta <= 1e-24:
                break
            lipschitz *= 2
        motion = float(np.linalg.norm(updated - state) / max(1.0, np.linalg.norm(updated)))
        trace.append({"iteration": step, "relative_step": motion, "lipschitz": lipschitz})
        if motion <= params["stopping_tolerance"] and (step >= 12 or not np.any(updated)):
            state = updated
            reason = "relative_step"
            break
        next_acceleration = (1 + sqrt(1 + 4 * acceleration**2)) / 2
        point = updated + (acceleration - 1) / next_acceleration * (updated - state)
        state, acceleration = updated, next_acceleration

    residual, nuclear, rank = fit(state)
    gradient = bank.adjoint(residual, part, inverse)
    stationarity = float(np.linalg.norm(state - np.maximum(state - gradient - penalty, 0)))
    source, pulse = bank.physical_maps(state, inverse)
    source_matrix = bank.patches.project(bank.patches.grid.extract(bank.blur(source)), part)
    residual_norm = frobenius_norm(residual)
    return DictionaryFit(source_matrix, pulse, {
        "stop_reason": reason, "trace": trace, "stationarity_norm": stationarity,
        "residual_relative": residual_norm / (frobenius_norm(observed) or 1.0),
        "objective": 0.5 * residual_norm**2 + shrinkage * nuclear + float(np.dot(penalty, state)),
        "noise_estimate": noise, "nuclear_shrinkage": shrinkage, "background_rank": rank,
        "active_source_count": int(np.count_nonzero(source)), "active_pulse_count": int(np.count_nonzero(pulse)),
        "min_active_atom_norm": float(bank.norms[part][bank.norms[part] > 0].min()) if np.any(inverse) else None,
        "max_atom_norm": float(bank.norms[part].max(initial=0)), "solver_seconds": perf_counter() - start,
        "background_step": "compact_pc_svd" if part == "pc" else "economy_svd",
    })


def prepare_matrix(image: np.ndarray, grid: PatchGrid, components: int, noise_floor: float):
    matrix = grid.extract(image)
    offset, scale = normalize_patch_image(matrix)
    normalized = (image - offset) / scale
    differences = np.concatenate([np.diff(normalized, axis=axis).ravel() for axis in (0, 1)])
    noise = max(noise_floor, float(1.4826 * np.median(np.abs(differences - np.median(differences))) / sqrt(2)))
    projection = PatchProjection.from_matrix(matrix, grid, components)
    pc = projection.project(matrix, "pc")
    return {"full": matrix, "pc": pc, "oc": matrix - pc}, projection, (offset, scale, noise)


def solve_legacy(matrix: np.ndarray, parameters: dict):
    """Use current IPI steps, retrying transpose SVD only upon LAPACK failure."""
    start = perf_counter()
    transpose_retries = 0

    def shrink(argument: np.ndarray, threshold: float) -> tuple[np.ndarray, int]:
        nonlocal transpose_retries
        try:
            return shrink_singular_values(argument, threshold)
        except np.linalg.LinAlgError:
            transpose_retries += 1
            result, rank = shrink_singular_values(argument.T, threshold)
            return result.T, rank

    result = solve_apg(matrix, **parameters, background_step=shrink)
    return result, {"stop_reason": result.stop_reason, "mu_floor": result.mu_floor, "trace": result.trace,
                    "svd_transpose_retries": transpose_retries, "seconds": perf_counter() - start}
