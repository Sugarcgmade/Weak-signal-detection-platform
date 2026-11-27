"""Compute SCRG and both BSF variants for one aligned image pair."""

from collections.abc import Mapping
from fractions import Fraction
from math import ceil, isfinite
from numbers import Real
from pathlib import Path

import cv2
import numpy as np

from .labelme_annotations import load_annotation


def _read_grayscale(source: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(source, np.ndarray):
        pixels = source
    else:
        path = Path(source)
        encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        if not encoded.size:
            raise ValueError(f"Empty image file: {path}")
        pixels = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
        if pixels is None:
            raise ValueError(f"Cannot decode image: {path}")

    if pixels.dtype.kind not in "iuf":
        raise ValueError("Image pixels must be real numbers.")
    pixels = pixels.astype(np.float64, copy=False)
    if pixels.ndim == 2:
        gray = pixels
    elif pixels.ndim == 3 and pixels.shape[2] in (3, 4):
        gray = 0.114 * pixels[..., 0] + 0.587 * pixels[..., 1] + 0.299 * pixels[..., 2]
    else:
        raise ValueError("Expected a 2-D grayscale image or a BGR/BGRA image.")

    if not gray.size or not np.isfinite(gray).all():
        raise ValueError("The grayscale image must be nonempty and finite.")
    return gray


def _integer(value: object, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return value


def read_roi(
    roi: str | Path | Mapping[str, object], height: int, width: int, roi_index: int | None
) -> tuple[int, int, int, int]:
    """Validate the selected rectangle and return its half-open bounds."""
    roi = load_annotation(roi)
    image_id = roi.get("image_id")
    if not isinstance(image_id, str) or not image_id.strip():
        raise ValueError("image_id must be a nonempty string.")
    roi_width = _integer(roi.get("image_width"), "image_width", 1)
    roi_height = _integer(roi.get("image_height"), "image_height", 1)
    if (roi_height, roi_width) != (height, width):
        raise ValueError("ROI metadata dimensions differ from the image dimensions.")

    boxes = [roi["roi"]] if "roi" in roi else roi.get("rois")
    if not isinstance(boxes, (list, tuple)) or not boxes:
        raise ValueError("SCRG and BSF require at least one rectangle annotation.")
    if roi_index is None and len(boxes) > 1:
        raise ValueError("Multiple rectangles are annotated. Choose one with roi_index (starting at 0).")
    index = 0 if roi_index is None else _integer(roi_index, "roi_index", 0)
    if index >= len(boxes):
        raise ValueError(f"roi_index {index} is out of range for {len(boxes)} rectangles.")
    box = boxes[index]
    if not isinstance(box, Mapping):
        raise ValueError("roi must be a JSON object with x, y, w and h.")
    x = _integer(box.get("x"), "roi.x", 0)
    y = _integer(box.get("y"), "roi.y", 0)
    right = x + _integer(box.get("w"), "roi.w", 1)
    bottom = y + _integer(box.get("h"), "roi.h", 1)
    if right > width or bottom > height:
        raise ValueError("Target ROI lies outside the image.")
    return x, y, right, bottom


def _scale(value: float, name: str) -> Fraction:
    message = f"{name} must be a finite number >= 1."
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(message)
    try:
        # Parse the supplied decimal value exactly before taking the pixel ceiling.
        scale = Fraction(str(value))
    except ValueError as error:
        raise ValueError(message) from error
    if scale < 1:
        raise ValueError(message)
    return scale


def _ring_padding(
    roi_width: int,
    roi_height: int,
    guard_gap: int | None,
    ring_width: int | None,
    inner_scale: float | None,
    outer_scale: float | None,
) -> tuple[tuple[int, int], tuple[int, int]]:
    if guard_gap is not None or ring_width is not None:
        if inner_scale is not None or outer_scale is not None:
            raise ValueError("Choose either pixel settings or scale settings for the background ring.")
        gap = _integer(guard_gap, "guard_gap", 0)
        margin = gap + _integer(ring_width, "ring_width", 1)
        return (gap, gap), (margin, margin)

    inner = _scale(1.5 if inner_scale is None else inner_scale, "inner_scale")
    outer = _scale(4.0 if outer_scale is None else outer_scale, "outer_scale")
    if outer <= inner:
        raise ValueError("outer_scale must be greater than inner_scale.")

    inner_factor = (inner - 1) / 2
    outer_factor = (outer - 1) / 2
    return (
        (ceil(roi_width * inner_factor), ceil(roi_height * inner_factor)),
        (ceil(roi_width * outer_factor), ceil(roi_height * outer_factor)),
    )


def _std(pixels: np.ndarray) -> float | None:
    if not pixels.size:
        return None
    # Centering on a pixel keeps a constant floating-point region exactly constant.
    return float(np.std(pixels - pixels[0], ddof=0))


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    if not isfinite(numerator) or not isfinite(denominator):
        return None
    result = numerator / denominator
    return result if isfinite(result) else None


def _scr(target: np.ndarray, background: np.ndarray, sigma: float | None) -> float | None:
    if sigma is None or sigma == 0:
        return None
    contrast = abs(float(np.mean(target)) - float(np.mean(background)))
    return _ratio(contrast, sigma)


def evaluate_scrg_bsf(
    original: str | Path | np.ndarray,
    processed: str | Path | np.ndarray,
    roi: str | Path | Mapping[str, object],
    *,
    guard_gap: int | None = None,
    ring_width: int | None = None,
    inner_scale: float | None = None,
    outer_scale: float | None = None,
    roi_index: int | None = None,
) -> dict[str, float | None]:
    """Evaluate a single ROI. Images must be aligned and share an intensity scale.

    Accepts image paths or grayscale/BGR/BGRA arrays, and a native or Labelme JSON path or mapping.
    If multiple rectangles are annotated, use roi_index to select one (starting at 0).
    Defaults to ROI scaling with inner_scale=1.5 and outer_scale=4.0.
    Supply guard_gap and ring_width together to use fixed pixel padding instead.
    Returns scr_in, scr_out, scrg, bsf_local and bsf_global. Undefined values are None.
    """
    image_in = _read_grayscale(original)
    image_out = _read_grayscale(processed)
    if image_in.shape != image_out.shape:
        raise ValueError("Original and processed image dimensions must match.")

    height, width = image_in.shape
    x, y, right, bottom = read_roi(roi, height, width, roi_index)
    target = np.s_[y:bottom, x:right]

    (inner_x, inner_y), (outer_x, outer_y) = _ring_padding(
        right - x, bottom - y, guard_gap, ring_width, inner_scale, outer_scale
    )
    x0, x1 = max(0, x - outer_x), min(width, right + outer_x)
    y0, y1 = max(0, y - outer_y), min(height, bottom + outer_y)
    outer = np.s_[y0:y1, x0:x1]
    guard = np.s_[
        max(0, y - inner_y) - y0 : min(height, bottom + inner_y) - y0,
        max(0, x - inner_x) - x0 : min(width, right + inner_x) - x0,
    ]
    ring = np.ones((y1 - y0, x1 - x0), dtype=bool)
    ring[guard] = False

    global_background = np.ones(image_in.shape, dtype=bool)
    global_background[target] = False
    local_in = image_in[outer][ring]
    local_out = image_out[outer][ring]

    with np.errstate(over="ignore", invalid="ignore"):
        sigma_in = sigma_out = None
        if local_in.size >= 2:
            sigma_in = _std(local_in)
            sigma_out = _std(local_out)
        scr_in = _scr(image_in[target], local_in, sigma_in)
        scr_out = _scr(image_out[target], local_out, sigma_out)
        return {
            "scr_in": scr_in,
            "scr_out": scr_out,
            "scrg": _ratio(scr_out, scr_in),
            "bsf_local": _ratio(sigma_in, sigma_out),
            "bsf_global": _ratio(_std(image_in[global_background]), _std(image_out[global_background])),
        }
