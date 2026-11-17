"""Threshold a continuous target map and find its 8-connected components."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class TargetMap:
    pixels: np.ndarray
    mean: float
    std: float


@dataclass(frozen=True, slots=True)
class Candidate:
    label: int
    center: tuple[float, float]
    box: tuple[int, int, int, int]
    area: int


@dataclass(frozen=True, slots=True)
class Detection:
    threshold: float
    mask: np.ndarray
    labels: np.ndarray
    candidates: tuple[Candidate, ...]


def load_target_map(source: str | Path | np.ndarray) -> TargetMap:
    """Read an unchanged single-channel image, or prepare a numeric array."""
    if isinstance(source, np.ndarray):
        pixels = source
    else:
        path = Path(source)
        if path.suffix.lower() == ".npy":
            with path.open("rb") as stream:
                try:
                    pixels = np.load(stream, allow_pickle=False)
                except (EOFError, ValueError) as error:
                    raise ValueError(f"Cannot read numeric target-map array: {path}") from error
        else:
            encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
            if not encoded.size:
                raise ValueError(f"Empty target-map file: {path}")
            try:
                pixels = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
            except cv2.error as error:
                raise ValueError(f"Cannot decode target-map file: {path}") from error
            if pixels is None:
                raise ValueError(f"Cannot decode target-map file: {path}")

    if not isinstance(pixels, np.ndarray) or pixels.ndim != 2 or not pixels.size or pixels.dtype.kind not in "iuf":
        raise ValueError("Expected a nonempty, numeric, single-channel target map.")
    pixels = pixels.astype(np.float64, copy=False)
    if not np.isfinite(pixels).all():
        raise ValueError("Target-map values must be finite.")

    low, high = float(pixels.min()), float(pixels.max())
    if low == high:
        return TargetMap(pixels, low, 0.0)
    if not np.any((pixels != low) & (pixels != high)):
        raise ValueError("Two-level target maps are binary. Supply the continuous grayscale map.")

    with np.errstate(over="ignore", invalid="ignore"):
        mean, std = float(pixels.mean()), float(pixels.std(ddof=0))
    if not isfinite(mean) or not isfinite(std):
        raise ValueError("Target-map mean and standard deviation must be finite.")
    return TargetMap(pixels, mean, std)


def detect_components(target_map: TargetMap, k: float) -> Detection:
    """Return the binary mask, labels and all foreground components for one k."""
    threshold = target_map.mean + k * target_map.std
    if not isfinite(threshold):
        raise ValueError("The detection threshold must be finite.")
    mask = np.ascontiguousarray(target_map.pixels > threshold, dtype=np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    candidates = []
    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        cx, cy = map(float, centroids[label])
        # Convert pixel-index centroids to the edge coordinates used by ROI boxes.
        candidates.append(Candidate(label, (cx + 0.5, cy + 0.5), (x, y, width, height), area))
    return Detection(threshold, mask, labels, tuple(candidates))
