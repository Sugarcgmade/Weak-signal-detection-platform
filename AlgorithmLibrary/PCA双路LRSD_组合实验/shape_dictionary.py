"""Choose one PSF shape per blind candidate and keep its exact patch adjoint."""

from dataclasses import dataclass
from math import cos, radians, sin

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from AlgorithmLibrary.IPI.ipi import frobenius_norm

from .optical_dictionary import AtomBank, gaussian_readout


def _kernels(radius: int, settings: dict) -> np.ndarray:
    ticks = np.arange(-radius, radius + 1, dtype=np.float64)
    y, x = np.meshgrid(ticks, ticks, indexing="ij")
    circle = np.exp(-0.5 * (x**2 + y**2) / settings["circular_sigma"]**2)
    kernels = [circle]
    sx, sy = settings["ellipse_sigma_xy"]
    for angle in settings["ellipse_angles"]:
        rad = radians(angle)
        a = x * cos(rad) + y * sin(rad)
        b = -x * sin(rad) + y * cos(rad)
        kernels.append(np.exp(-0.5 * ((a / sx)**2 + (b / sy)**2)))
    result = np.stack(kernels)
    result /= result.sum(axis=(1, 2), keepdims=True)
    return result


def choose_shapes(image: np.ndarray, candidates: np.ndarray, settings: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radius = settings["candidate_patch_radius"]
    kernels = _kernels(radius, settings)
    y, x = np.meshgrid(np.arange(-radius, radius + 1.0), np.arange(-radius, radius + 1.0), indexing="ij")
    plane = np.column_stack((np.ones(x.size), x.ravel(), y.ravel()))
    plane /= np.linalg.norm(plane, axis=0)

    def remove_plane(rows: np.ndarray) -> np.ndarray:
        return rows - (rows @ plane) @ plane.T

    templates = remove_plane(kernels.reshape(len(kernels), -1))
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)
    col, row = candidates[:, 0], candidates[:, 1]
    tiles = sliding_window_view(np.pad(image, radius, mode="reflect"), kernels.shape[1:])[row, col]
    residual = remove_plane(tiles.reshape(len(candidates), x.size))
    norms = np.linalg.norm(residual, axis=1, keepdims=True)
    correlations = np.divide(residual @ templates.T, norms, out=np.zeros((len(candidates), len(kernels))), where=norms > 0)
    return kernels, np.argmax(correlations, axis=1), correlations


def max_matched_shape_readout(image: np.ndarray, settings: dict, readout: dict) -> np.ndarray:
    inner, outer, radius = readout["gaussian_sigma_inner"], readout["gaussian_sigma_outer"], readout["radius"]
    response = gaussian_readout(image, inner, outer, radius)
    axis = np.arange(-radius, radius + 1, dtype=np.float64)
    wide = np.exp(-0.5 * axis**2 / outer**2)
    wide /= wide.sum()
    filters = _kernels(radius, settings) - np.outer(wide, wide)
    circle_energy = float(np.linalg.norm(filters[0]))
    for kernel in filters[1:]:
        scaled = kernel * (circle_energy / np.linalg.norm(kernel))
        np.maximum(response, cv2.filter2D(image, -1, scaled, borderType=cv2.BORDER_REFLECT_101), out=response)
    return response


@dataclass(frozen=True)
class ShapeAtomBank(AtomBank):
    pixel_indices: np.ndarray
    atom_values: np.ndarray

    @classmethod
    def from_circle(cls, circle: AtomBank, kernels: np.ndarray, choices: np.ndarray) -> "ShapeAtomBank":
        height, width = circle.patches.grid.image_shape
        positions = circle.coordinates
        radius = kernels.shape[1] // 2
        y, x = np.meshgrid(np.arange(-radius, radius + 1), np.arange(-radius, radius + 1), indexing="ij")
        ys = positions[:, 1, None] + y.ravel()
        xs = positions[:, 0, None] + x.ravel()
        valid = (ys >= 0) & (ys < height) & (xs >= 0) & (xs < width)
        indices = np.where(valid, ys * width + xs, 0)
        values = kernels[choices].reshape(indices.shape) * valid
        norms = {part: items.copy() for part, items in circle.norms.items()}
        gains = {part: items.copy() for part, items in circle.noise_gains.items()}
        result = cls(circle.patches, positions, circle.kernel, norms, gains, indices, values)
        for index in np.flatnonzero(choices):
            image = np.bincount(indices[index], weights=values[index], minlength=height * width).reshape(height, width)
            raw = circle.patches.grid.extract(image)
            pc = circle.patches.project(raw, "pc")
            for part, matrix in (("full", raw), ("pc", pc), ("oc", raw - pc)):
                norm = frobenius_norm(matrix)
                norms[part][index] = norm if norm > 1e-12 else 0
                gains[part][index] = frobenius_norm(circle.patches.aggregate(matrix)) / norm if norm > 1e-12 else 0
        return result

    def blur(self, image: np.ndarray) -> np.ndarray:
        x, y = self.coordinates[:, 0], self.coordinates[:, 1]
        weights = self.atom_values * image[y, x, None]
        blurred = np.bincount(self.pixel_indices.ravel(), weights=weights.ravel(), minlength=image.size)
        return blurred.reshape(image.shape).astype(np.float64, copy=False)

    def adjoint(self, matrix: np.ndarray, part: str, inverse_norm: np.ndarray) -> np.ndarray:
        reduced = self.patches.aggregate(self.patches.project(matrix, part))
        x, y = self.coordinates[:, 0], self.coordinates[:, 1]
        correlation = np.sum(self.atom_values * reduced.ravel()[self.pixel_indices], axis=1)
        return np.concatenate((correlation, reduced[y, x])) * inverse_norm
