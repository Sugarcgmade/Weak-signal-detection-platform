"""用既有 FROC 的阈值、连通域和匹配规则汇总四路响应。"""

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import cv2

from 评价体系.froc import (
    _evaluate_image, _read_annotation, segmented_scan_values, select_froc_budget_point, zero_candidate_k,
)
from 评价体系.froc_detector import load_target_map

from AlgorithmLibrary.IPI.run import read_input_image


def _score_point(case_data: list, role: str, k: float, truth_count: int) -> dict:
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
    return {"k": k, "pd": tp / truth_count if truth_count else None, "fppi": fp / len(case_data),
            "tp": tp, "fp": fp, "fn": truth_count - tp, "samples": samples}


def sweep_responses(
    rows: list[dict], directory: Path, parameters: dict, *, fixed_k_by_role: Mapping[str, float] | None = None,
) -> dict:
    """Keep the scan counts and separately score any requested fixed thresholds."""
    frames = (
        (row, {role: read_input_image((directory / files["response"]).read_bytes())
               for role, files in row["output"].items()})
        for row in rows
    )
    return sweep_response_maps(frames, parameters, fixed_k_by_role=fixed_k_by_role,
                               progress=lambda message: print(message, flush=True))


def sweep_response_maps(
    frames: Iterable[tuple[dict, Mapping]], parameters: dict, *,
    fixed_k_by_role: Mapping[str, float] | None = None, endpoint: float | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Evaluate the same scan using in-memory responses and, for replay, a recorded endpoint."""
    cv2.setNumThreads(2)
    case_data, excluded = [], {}
    for row, responses in frames:
        sample_id = row["sample_id"]
        height, width = row["covered_shape"]
        annotation = {"image_id": sample_id, "image_height": height, "image_width": width,
                      "rois": [{"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0} for x0, y0, x1, y1 in row["roi_boxes_xyxy"]]}
        _, boxes = _read_annotation(annotation, (height, width))
        maps = {}
        for role, image in responses.items():
            try:
                target = load_target_map(image[:height, :width])
            except ValueError as error:
                excluded[sample_id] = f"{role}，{error}"
                break
            peak = float(target.pixels.max())
            maps[role] = (target, peak)
        if sample_id not in excluded:
            case_data.append((sample_id, boxes, maps))
    if not case_data:
        raise ValueError("四路没有共有的合格 FROC 输入。")
    if endpoint is None:
        endpoint = zero_candidate_k(item for _, _, maps in case_data for item in maps.values())
    thresholds = segmented_scan_values(parameters["froc_k_ranges"], endpoint)
    truth_count = sum(len(boxes) for _, boxes, _ in case_data)
    fixed_k_by_role = fixed_k_by_role or {}
    sweeps, operating_points, fixed_points = {}, {}, {}
    for role in case_data[0][2]:
        if progress is not None:
            progress(f"  FROC {role} · {len(thresholds)} 个阈值 · {len(case_data)} 张图")
        points = [_score_point(case_data, role, k, truth_count) for k in thresholds]
        sweeps[role] = points
        if role in fixed_k_by_role:
            k = fixed_k_by_role[role]
            fixed = next((point for point in points if point["k"] == k), None)
            fixed_points[role] = fixed if fixed is not None else _score_point(case_data, role, k, truth_count)
        operating_points[role] = []
        for budget in parameters["fppi_budgets"]:
            best = select_froc_budget_point(points, budget)
            if best is None:
                raise ValueError(f"{role} 的 FROC 扫描未覆盖 FPPI≤{budget:g}。")
            operating_points[role].append({"budget": budget, **best})
    return {"included_samples": [sample_id for sample_id, _, _ in case_data], "excluded_samples": excluded,
            "truth_count": truth_count, "max_k_endpoint": endpoint, "curves": sweeps,
            "operating_points": operating_points, "fixed_points": fixed_points}
