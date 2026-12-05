"""Audit the effect of spatial alignment at cutoffs fixed on the same development data."""

import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np

from 评价体系.froc import _evaluate_image, _read_annotation, _scan_values
from 评价体系.froc_detector import load_target_map

from .spatial_support_readout import ROOT, _standardize, supported_response


def _cases(record: Path, group: str, dual_role: str, raw_role: str) -> list:
    result = []
    archive = record.parent
    for row in json.loads(record.read_text(encoding="utf-8"))["samples"]:
        if row["group"] != group:
            continue
        dual = load_target_map(archive / row["output"][dual_role]["response"]).pixels
        raw = load_target_map(archive / row["output"][raw_role]["response"]).pixels
        shift = tuple(length // 2 for length in raw.shape)
        images = {
            "aligned": supported_response(dual, raw),
            "dual_positive": np.maximum(_standardize(dual), 0),
            "raw_positive": np.maximum(_standardize(raw), 0),
            "shifted": supported_response(dual, np.roll(raw, shift, axis=(0, 1))),
        }
        _, boxes = _read_annotation(archive / row["files"]["annotation"], raw.shape)
        result.append((row["sample_id"], boxes, {key: load_target_map(image) for key, image in images.items()}))
    return result


def _count(cases: list, role: str, k: float) -> tuple[int, int]:
    tp = fp = 0
    for sid, boxes, maps in cases:
        point = _evaluate_image(sid, maps[role], boxes, k)
        tp += len(point.matches)
        fp += len(point.unmatched_candidates)
    return tp, fp


def compare(confirmation: Path | None) -> dict:
    module = Path(__file__).resolve().parent
    archive_root = ROOT / "输出与评价" / module.name
    settings = json.loads((module / "guided_pilot.yaml").read_text(encoding="utf-8"))["evaluation"]
    dev = []
    for experiment, dual, raw in (("EXP_0004", "dictionary_split", "raw_clean"), ("EXP_0005", "circle_split", "raw_circle")):
        record, = archive_root.glob(f"{experiment}_*/run.json")
        dev.extend(_cases(record, "development", dual, raw))
    grid = {k for bounds in settings["froc_k_ranges"] for k in _scan_values(*bounds)}
    max_z = max((float(t.pixels.max()) - t.mean) / t.std for _, _, maps in dev for t in maps.values() if t.std)
    grid.add(float(max(max(grid), ceil(max_z) + 1)))
    results = {}
    for role in dev[0][2]:
        points = [(*_count(dev, role, k), k) for k in grid]
        feasible = [p for p in points if p[1] <= len(dev)]
        tp, fp, k = max(feasible, key=lambda p: (p[0], -p[1], p[2]))
        results[role] = {"k": k, "development_tp": tp, "development_fp": fp}
    if confirmation is not None:
        cases = _cases(confirmation / "run.json", "confirmation", "circle_split", "raw_circle")
        for role, values in results.items():
            tp, fp = _count(cases, role, values["k"])
            values.update(confirmation_tp=tp, confirmation_fp=fp, confirmation_frames=len(cases))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.confirmation), indent=2))
