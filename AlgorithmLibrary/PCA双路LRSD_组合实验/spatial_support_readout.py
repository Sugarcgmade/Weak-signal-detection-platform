"""Check dual-branch responses against local support in the measured image."""

import json
from math import ceil
from pathlib import Path

import cv2
import numpy as np

from 评价体系.froc import _evaluate_image, _read_annotation, _scan_values
from 评价体系.froc_detector import load_target_map


RADIUS = 2
ROOT = Path(__file__).resolve().parents[2]


def _standardize(image: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(image)):
        raise ValueError("Expected finite pixel values.")
    if image.max() == image.min():
        return np.zeros_like(image)
    scale = float(image.std())
    return (image - image.mean()) / scale if scale > 0 else np.zeros_like(image)


def supported_response(dual_response: np.ndarray, raw_response: np.ndarray) -> np.ndarray:
    """Keep positive dual evidence supported by a raw response within two pixels."""
    dual = np.asarray(dual_response, dtype=np.float64)
    raw = np.asarray(raw_response, dtype=np.float64)
    if dual.ndim != 2 or dual.shape != raw.shape or not dual.size:
        raise ValueError("Expected two matching, nonempty 2-D response maps.")
    y, x = np.ogrid[-RADIUS:RADIUS + 1, -RADIUS:RADIUS + 1]
    disk = (y**2 + x**2 <= RADIUS**2).astype(np.uint8)
    support = cv2.dilate(_standardize(raw), disk, borderType=cv2.BORDER_REPLICATE)
    return np.clip(np.minimum(_standardize(dual), support), 0, None)


def calibrate_archived_development() -> dict:
    """Choose k on the 16 old development images under the registered 1 FPPI budget."""
    base = Path(__file__).resolve().parent
    parameters = json.loads((base / "guided_pilot.yaml").read_text(encoding="utf-8"))["evaluation"]
    archive_root = ROOT / "输出与评价" / base.name
    cases = []
    sources = {}
    for experiment, dual, raw in (("EXP_0004", "dictionary_split", "raw_clean"), ("EXP_0005", "circle_split", "raw_circle")):
        record, = archive_root.glob(f"{experiment}_*/run.json")
        data = json.loads(record.read_text(encoding="utf-8"))
        rows = [row for row in data["samples"] if row["group"] == "development"]
        sources[experiment] = [row["sample_id"] for row in rows]
        for row in rows:
            folder = record.parent
            d = load_target_map(folder / row["output"][dual]["response"]).pixels
            r = load_target_map(folder / row["output"][raw]["response"]).pixels
            target = load_target_map(supported_response(d, r))
            _, boxes = _read_annotation(folder / row["files"]["annotation"], target.pixels.shape)
            cases.append((experiment + "_" + row["sample_id"], target, boxes))
    grid = {k for bounds in parameters["froc_k_ranges"] for k in _scan_values(*bounds)}
    highest_z = max(((float(t.pixels.max()) - t.mean) / t.std for _, t, _ in cases if t.std), default=0)
    grid.add(float(max(max(grid), ceil(highest_z) + 1)))
    feasible = []
    for k in sorted(grid):
        tp = fp = 0
        for sid, target, boxes in cases:
            det = _evaluate_image(sid, target, boxes, k)
            tp += len(det.matches)
            fp += len(det.unmatched_candidates)
        if fp <= len(cases):
            feasible.append((tp, -fp, k))
    tp, minus_fp, k = max(feasible)
    return {"k": k, "tp": tp, "fp": -minus_fp, "frames": len(cases), "truth": sum(len(b) for _, _, b in cases),
            "budget_fppi": 1, "radius_pixels": RADIUS, "development_samples": sources}


if __name__ == "__main__":
    print(json.dumps(calibrate_archived_development(), ensure_ascii=False, indent=2))
