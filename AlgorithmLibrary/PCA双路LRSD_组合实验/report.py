"""多路检测的工作点、分组和条件统计显示。"""

from AlgorithmLibrary.Common.archive import format_detection_rate, format_detection_result


def format_operating_point(point: dict | None) -> str:
    if point is None:
        return "扫描未覆盖"
    rate = format_detection_rate(point["tp"], point["tp"] + point["fn"])
    return f"{rate} · {point['fppi']:.3g} 个/图（虚警数 {point['fp']}） · k={point['k']:g}"


def format_peak_stratum(point: dict, rows: list[dict], roi_number: int) -> str:
    samples = point["samples"]
    truth_ids = [row["sample_id"] for row in rows
                 if row["sample_id"] in samples and len(row["roi_boxes_xyxy"]) >= roi_number]
    hits = sum(roi_number in samples[sid]["matched_rois"] for sid in truth_ids)
    return format_detection_rate(hits, len(truth_ids))


def format_condition_detection(samples: dict, sample_ids: set[str]) -> str:
    counts = [point for sample_id, point in samples.items() if sample_id in sample_ids]
    if not counts:
        return "未评"
    tp = sum(point["tp"] for point in counts)
    fp = sum(point["fp"] for point in counts)
    fn = sum(point["fn"] for point in counts)
    return format_detection_result({"tp": tp, "fp": fp, "fn": fn, "fppi": fp / len(counts)})
