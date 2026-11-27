"""用既有 FROC 的阈值、连通域和匹配规则汇总四路响应。"""

from math import ceil
from pathlib import Path

import cv2

from 评价体系.froc import _evaluate_image, _read_annotation, _scan_values
from 评价体系.froc_detector import load_target_map

from AlgorithmLibrary.IPI.run import read_input_image


def sweep_responses(rows: list[dict], directory: Path, parameters: dict) -> dict:
    """Keep every threshold's counts without holding its candidate objects in memory."""
    cv2.setNumThreads(2)
    case_data, excluded = [], {}
    for row in rows:
        sample_id = row["sample_id"]
        height, width = row["covered_shape"]
        annotation = {"image_id": sample_id, "image_height": height, "image_width": width,
                      "rois": [{"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0} for x0, y0, x1, y1 in row["roi_boxes_xyxy"]]}
        _, boxes = _read_annotation(annotation, (height, width))
        maps = {}
        for role, files in row["output"].items():
            image = read_input_image((directory / files["response"]).read_bytes())[:height, :width]
            try:
                target = load_target_map(image)
            except ValueError as error:
                excluded[sample_id] = f"{role}，{error}"
                break
            peak = float(target.pixels.max())
            maps[role] = (target, peak)
        if sample_id not in excluded:
            case_data.append((sample_id, boxes, maps))
    if not case_data:
        raise ValueError("四路没有共有的合格 FROC 输入。")
    grid = {k for bounds in parameters["froc_k_ranges"] for k in _scan_values(*bounds)}
    largest_peak_k = max(((peak - target.mean) / target.std for _, _, maps in case_data
                          for target, peak in maps.values() if target.std > 0), default=0.0)
    endpoint = max(max(grid), float(ceil(largest_peak_k) + 1))
    grid.add(endpoint)
    thresholds = sorted(grid)
    truth_count = sum(len(boxes) for _, boxes, _ in case_data)
    sweeps, operating_points = {}, {}
    for role in case_data[0][2]:
        print(f"  FROC {role} · {len(thresholds)} 个阈值 · {len(case_data)} 张图", flush=True)
        points = []
        for k in thresholds:
            samples = {}
            for sample_id, boxes, maps in case_data:
                target, peak = maps[role]
                threshold = target.mean + k * target.std
                if threshold >= peak:
                    hits, fp = [], 0
                else:
                    point = _evaluate_image(sample_id, target, boxes, k)
                    hits = [match.truth_index + 1 for match in point.matches]
                    fp = len(point.unmatched_candidates)
                samples[sample_id] = {"threshold": threshold, "tp": len(hits), "fp": fp,
                                      "fn": len(boxes) - len(hits), "matched_rois": hits}
            tp = sum(sample["tp"] for sample in samples.values())
            fp = sum(sample["fp"] for sample in samples.values())
            points.append({"k": k, "pd": tp / truth_count, "fppi": fp / len(case_data),
                           "tp": tp, "fp": fp, "fn": truth_count - tp, "samples": samples})
        sweeps[role] = points
        operating_points[role] = []
        for budget in parameters["fppi_budgets"]:
            feasible = [point for point in points if point["fppi"] <= budget]
            best = max(feasible, key=lambda point: (point["tp"], -point["fp"], point["k"]))
            operating_points[role].append({"budget": budget, **best})
    return {"included_samples": [sample_id for sample_id, _, _ in case_data], "excluded_samples": excluded,
            "truth_count": truth_count, "max_k_endpoint": endpoint, "curves": sweeps, "operating_points": operating_points}
