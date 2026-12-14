"""Evaluate existing methods and raw-image support at frozen thresholds on new backgrounds."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import sqrt
import os
from pathlib import Path
import re
from time import perf_counter, sleep
from uuid import uuid4

import cv2
import numpy as np

from AlgorithmLibrary.Common.archive import (
    refresh_after_publish, prepare_archive,
    TEMPLATE_DIR, archive_path, format_detection_rate, format_detection_result, render_report, validate_outputs,
)
from AlgorithmLibrary.IPI.ipi import PatchGrid
from AlgorithmLibrary.IPI.run import METRIC_VERSION, RING, ROOT, preview_path, project_path, read_input_image
from AlgorithmLibrary.IPI.run_pca_components import read_json, write_json
from 评价体系.froc import FROC_COMPARISON_BUDGETS, _evaluate_image, _read_annotation
from 评价体系.froc_detector import load_target_map
from 评价体系.scrg_bsf import evaluate_scrg_bsf

from .coincidence_readout import coincidence_readout
from .cross_field_inputs import CONDITIONS
from .frozen_pilot_inputs import GEOMETRY_LABELS, prepare_frozen_samples
from .run import GRID_KEYS, METHOD_DIR
from .run_guided_pilot import _metric, _tiff
from .report import format_condition_detection, format_peak_stratum
from .shape_pilot import LABELS as SHAPE_LABELS, _score
from .spatial_support_readout import calibrate_archived_development, supported_response


DESIGN = METHOD_DIR / "frozen_pilot.yaml"
LABELS = {**SHAPE_LABELS, "raw_coincidence": "裸图＋棋盘一致读出", "supported_circle": "圆形双路＋原图邻域互证"}
REPORT_ROLES = ("raw_circle", "raw_adaptive", "raw_coincidence", "ipi_clean", "legacy_clean",
                "circle_split", "adaptive_split", "supported_circle")


def _locked_thresholds(design: dict) -> dict:
    prior = {}
    trials = {}
    for role, source in design["historical_thresholds"].items():
        exp = source["exp"]
        if exp not in trials:
            config_path = ROOT / "实验管理" / f"{METHOD_DIR.name}_{exp}.yaml"
            config = read_json(config_path)
            record_path = ROOT / config["output"]["numerical_record"]
            trials[exp] = read_json(record_path)
            prior[exp] = {"config": project_path(config_path), "record": project_path(record_path),
                          "config_sha256": sha256(config_path.read_bytes()).hexdigest(),
                          "record_sha256": sha256(record_path.read_bytes()).hexdigest()}
        existing = trials[exp]["development_selection"][source["development_role"]]["k"]
        if existing != source["k"]:
            raise ValueError(f"{exp} 的开发阈值与已登记的 {role} 不一致。")
    support = calibrate_archived_development()
    if support["k"] != design["supported_threshold"]["k"] or support["radius_pixels"] != design["supported_threshold"]["radius_pixels"]:
        raise ValueError("旧开发集复算结果与预先登记的邻域互证阈值不一致。")
    if set(support["development_samples"]) != set(design["supported_threshold"]["development_experiments"]):
        raise ValueError("邻域互证须使用预先登记的开发集。")
    k = {role: spec["k"] for role, spec in design["historical_thresholds"].items()}
    k["supported_circle"] = support["k"]
    if k.keys() != LABELS.keys():
        raise ValueError("须为每路预先登记一个冻结阈值。")
    return {
        "design_sha256": sha256(DESIGN.read_bytes()).hexdigest(), "k": k,
        "historical_sources": design["historical_thresholds"], "historical_archives": prior,
        "support_calibration": support,
        "support_source_sha256": sha256((METHOD_DIR / "spatial_support_readout.py").read_bytes()).hexdigest(),
    }


def _resize_preview_limit(values: np.ndarray) -> tuple[float, float]:
    limit = float(np.quantile(np.abs(values), 0.9995)) or float(np.max(np.abs(values))) or 1.0
    return -limit, limit


def _worker(arguments: tuple) -> dict:
    sample, grid, apg, shape, cross, guide, staging = arguments
    row = _score(sample, grid, apg, shape, cross, guide, staging)
    dual = read_input_image((staging / row["output"]["circle_split"]["response"]).read_bytes())
    raw = read_input_image((staging / row["output"]["raw_circle"]["response"]).read_bytes())
    extension = {"raw_coincidence": coincidence_readout(sample.image), "supported_circle": supported_response(dual, raw)}
    sid = sample.sample_id
    for role, values in extension.items():
        path = Path(f"样本_{sid}") / "最终目标响应图" / f"{sid}_{LABELS[role].replace(' ', '')}_响应.tif"
        preview = _resize_preview_limit(values) if role == "supported_circle" else row["display_response"]
        _tiff(staging / path, values, preview)
        row["files"][f"{role}_response"] = path.as_posix()
        row["output"][role] = {"response": path.as_posix()}
        per_roi = [evaluate_scrg_bsf(sample.image, values, sample.annotation, roi_index=i, **RING)
                   for i in range(len(row["roi_boxes_xyxy"]))]
        if role == "supported_circle":
            for scores in per_roi:
                scores.update(bsf_local=None, bsf_global=None)
        row["roi_scores"][role] = per_roi
    return row


def fixed_evaluation(rows: list[dict], staging: Path, k: dict) -> dict:
    """Call the platform's frozen-parameter detector and matching once per sample and arm."""
    scores = {role: {} for role in LABELS}
    excluded = {}
    for row in rows:
        sid = row["sample_id"]
        try:
            targets = {}
            for role in LABELS:
                targets[role] = load_target_map(staging / row["output"][role]["response"])
        except ValueError as error:
            excluded[sid] = f"{role}，{error}"
            continue
        truth_path = staging / row["files"]["annotation"]
        for role, target in targets.items():
            _, boxes = _read_annotation(truth_path, target.pixels.shape)
            point = _evaluate_image(sid, target, boxes, k[role])
            scores[role][sid] = {
                "threshold": point.threshold, "tp": len(point.matches), "fp": len(point.unmatched_candidates),
                "fn": len(point.unmatched_truth), "matched_rois": [match.truth_index + 1 for match in point.matches],
                "matches": [{"roi": m.truth_index + 1, "center_xy": point.candidates[m.candidate_index].center,
                             "nce": m.nce} for m in point.matches], "candidate_count": len(point.candidates),
            }
    included = list(next(iter(scores.values())))
    if not included:
        raise ValueError("所有方案缺少共有的合格 FROC 输入。")
    points = {}
    for role, cases in scores.items():
        total = {key: sum(val[key] for val in cases.values()) for key in ("tp", "fp", "fn")}
        truth = total["tp"] + total["fn"]
        points[role] = {"k": k[role], **total, "fppi": total["fp"] / len(included),
                        "pd": total["tp"] / truth if truth else None, "samples": cases}
    return {"included_samples": included, "excluded_samples": excluded, "fixed_points": points}


def _ordered_spots(rows):
    for row in rows:
        targets = row["source"].get("targets", [])
        boxes = row.get("roi_boxes_xyxy", [])
        if len(targets) != len(boxes) or len(boxes) not in (0, 2):
            return []
        if targets and targets[0]["peak"] >= targets[1]["peak"]:
            return []
        for target, (x0, y0, x1, y1) in zip(targets, boxes):
            x, y = target["pixel_center_index_xy"]
            if not (x0 <= x < x1 and y0 <= y < y1):
                return []
    return ["弱光斑", "亮光斑"]


def _report(rows: list[dict], score: dict, lock: dict, budget: float) -> dict:
    points = score["fixed_points"]
    eligible = [role for role, point in points.items() if point["fppi"] <= budget]
    rank = max(((points[role]["tp"], -points[role]["fp"]) for role in eligible), default=None)
    winners = [role for role in eligible if (points[role]["tp"], -points[role]["fp"]) == rank]
    truth = points["circle_split"]["tp"] + points["circle_split"]["fn"]
    if winners:
        winner = points[winners[0]]
        names = "、".join(LABELS[role] for role in winners)
        overview = (f"沿用旧开发阈值，{names}在确认 FPPI≤{budget:g} 个/图的方法中居首。"
                    f"目标检出率为 {format_detection_result(winner)}。")
    else:
        overview = f"沿用旧开发阈值，确认组的各路实际 FPPI 均高于 {budget:g}。"
    circle, support = (points[role] for role in ("circle_split", "supported_circle"))
    raw = points["raw_circle"]
    budget_headers = " | ".join(f"FPPI≤{limit:g}" for limit in FROC_COMPARISON_BUDGETS)
    grouped = [
        f"| 处理 | 冻结 k | 目标检出率 $P_d$ | 实际 FPPI（个/图） | {budget_headers} | "
        "虚警数 | 漏检数 | 较低峰值档 $P_d$ | 较高峰值档 $P_d$ | SCRG | 局部 BSF |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for role, title in LABELS.items():
        point = points[role]
        scores = [item for row in rows for item in row["roi_scores"][role]]
        bsf = "量纲不适用" if role == "supported_circle" else _metric(scores, "bsf_local")
        rate = format_detection_rate(point["tp"], truth)
        lower, higher = (format_peak_stratum(point, rows, roi_number) for roi_number in (1, 2))
        checks = " | ".join("达标" if point["fppi"] <= limit else "超预算" for limit in FROC_COMPARISON_BUDGETS)
        grouped.append(f"| {title} | {point['k']:g} | {rate} | {point['fppi']:.3g} | {checks} | "
                       f"{point['fp']} | {point['fn']} | {lower} | {higher} | {_metric(scores, 'scrg')} | {bsf} |")
    strata = [
        "| 成像条件 | 较低峰值档光斑形状 | " + " | ".join(LABELS[role] for role in REPORT_ROLES) + " |",
        "| --- | --- | " + " | ".join(["---:"] * len(REPORT_ROLES)) + " |",
    ]
    for condition, label in CONDITIONS.items():
        for geometry, name in GEOMETRY_LABELS.items():
            ids = {row["sample_id"] for row in rows if row["source"]["condition"] == condition
                   and row["source"]["weak_geometry"] == geometry}
            totals = [format_condition_detection(points[role]["samples"], ids) for role in REPORT_ROLES]
            strata.append(f"| {label} | {name} | " + " | ".join(totals) + " |")
    excluded = f"共有排除 {len(score['excluded_samples'])} 帧，详情见 run.json。" if score["excluded_samples"] else "全部 48 帧通过共有 FROC 预检。"
    return {
        "research_question": "原图邻域互证能否减少虚警？",
        "comparison": "每个合成场景包含一张有斑图和一张无斑图。",
        "roi_groups": _ordered_spots(rows),
        "kind": "comparison", "focus_roles": ["circle_split", "supported_circle", "raw_circle", "ipi_clean"],
        "labels": LABELS, "summary": overview,
        "confirmed": (f"校正裸图圆形匹配为 {format_detection_result(raw)}。"
                      f"圆形双路为 {format_detection_result(circle)}，"
                      f"加原图邻域互证后为 {format_detection_result(support)}。"),
        "uncertain": ("24 个新场景各有一张有斑和一张配对无斑图。每种成像条件和较低峰值档光斑形状的组合各含 3 个背景。"
                      "结果适用于本轮合成噪声、形状和冻结阈值。"),
        "sections": [
            {"title": "冻结阈值的独立确认",
             "body": (
                 f"{excluded}各臂阈值在新场景求解前写入锁。两档都用表中的同一个实测点检查是否达标。"
                 f"本轮排序采用预先登记的 FPPI≤{budget:g} 个/图，按命中多、虚警少排序。"
                 "邻域互证读取圆形双路响应与校正裸图的匹配响应，核对原始观测是否在两像素内提供同向支持。"
                 f"它的 k={lock['k']['supported_circle']:g} 只用 EXP_0004/0005 的 16 个开发帧确定。"
                 "互证响应是标准化分数，直接比较 SCRG 与 FROC。局部 BSF 需要图像相同强度单位。"
                 "较低峰值档和较高峰值档由合成时的注入峰值确定，分别对应真值框 1 和框 2。两档共用整组 FPPI。\n\n"
                 + "\n".join(grouped)
             )},
            {"title": "按成像条件和光斑形状分组",
             "body": ("每格给出该图像子组的 $P_d$、FPPI 和计数。每个组合有三个独立背景及六帧。"
                      "较低峰值档光斑形状使用独立随机流。\n\n" + "\n".join(strata))},
        ],
    }


def _configuration(exp, output, report, purpose, nickname, rows, data, design, shape, cross, guide, ipi, apg):
    files = {item["sample_id"]: {key: project_path(output / value) for key, value in item["files"].items()} for item in rows}
    samples = []
    points = data["evaluation"]["fixed_points"]
    for item in rows:
        sid = item["sample_id"]
        samples.append({
            "sample_id": sid, "name": item["name"], "source_type": "Synthetic", "dataset": project_path(DESIGN),
            "image": files[sid]["original"], "annotations": files[sid]["annotation"],
            "settings": {**item["source"], "sha256": item["input_sha256"], "annotation_sha256": item["annotation_sha256"]},
        })
    columns = [{"title": f"{LABELS[role]} $T_d$", "reason": "以旧开发集冻结的同一路 k 逐图评价",
                "values": {sid: format_detection_result(entry) for sid, entry in points[role]["samples"].items()}}
               for role in REPORT_ROLES]
    return {
        "experiment_id": exp, "purpose": purpose, "sample_short_name": nickname,
        "method": {"directory": project_path(METHOD_DIR), "version": "1.5-pilot",
                   "entry_point": "AlgorithmLibrary.PCA双路LRSD_组合实验.frozen_pilot",
                   "design": project_path(DESIGN), "design_sha256": data["lock"]["design_sha256"],
                   "parameters": {"evaluation_design": design, "shape": shape, "cross_field": cross,
                                  "initial_design": guide, "ipi": ipi, "effective_apg": apg},
                   "sample_parameters": {row["sample_id"]: apg for row in rows}},
        "inputs": {"samples": samples},
        "output": {"directory": project_path(output), "report": project_path(output / report),
                   "numerical_record": project_path(output / "run.json"), "samples": files,
                   "previews": [preview_path(Path(path)).as_posix() for paths in files.values() for path in paths.values()
                                if Path(path).suffix == ".tif"]},
        "evaluation": {"version": {"roi": METRIC_VERSION, "froc": "froc-v1.0"}, "metrics": ["SCRG", "BSF", "FROC"],
                       "report_response": {"key": "circle_split", "label": "圆形双路字典"},
                       "report_columns": columns,
                       "settings": {"locked_k": data["lock"]["k"], "fppi_budget": design["fppi_budget"],
                                    "fppi_comparison_budgets": list(FROC_COMPARISON_BUDGETS), "roi": RING}},
        "reader_report": _report(rows, data["evaluation"], data["lock"], design["fppi_budget"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", help="已有研究问题短题，临时想法也可复用。省略时归入随手试验。")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    args = parser.parse_args()
    exp = args.experiment_id
    if not re.fullmatch(r"EXP_\d{4}", exp):
        parser.error("实验编号格式为 EXP_0006。")
    output_base = ROOT / "输出与评价" / METHOD_DIR.name / exp
    config_path = ROOT / "实验管理" / f"{METHOD_DIR.name}_{exp}.yaml"
    if config_path.exists() or output_base.exists() or any(output_base.parent.glob(f"{exp}_*")):
        raise FileExistsError(f"{exp} 已占用，请另选。")
    design = read_json(DESIGN)
    shape_path = METHOD_DIR / design["base_design"]
    shape = read_json(shape_path)
    cross_path = METHOD_DIR / shape["base_design"]
    cross = read_json(cross_path)
    guide_path = METHOD_DIR / cross["base_design"]
    guide = read_json(guide_path)
    ipi_path = ROOT / guide["ipi_method"]
    ipi = read_json(ipi_path)["parameters"]
    grid = PatchGrid(tuple(guide["shape"]), **{key: ipi[key] for key in GRID_KEYS})
    apg = {key: value for key, value in ipi.items() if key not in GRID_KEYS}
    if apg["lambda_weight"] is None:
        apg["lambda_weight"] = 1 / sqrt(max(grid.image_shape))
    if grid.covered_shape != grid.image_shape:
        raise ValueError("冻结确认须使用完整覆盖的窗口网格。")
    lock = _locked_thresholds(design)
    digest = sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest()
    samples = prepare_frozen_samples(design, cross, shape, guide)
    purpose, nickname = "冻结泛化与原图邻域互证", f"弱光{len(samples)}图"
    output = archive_path(output_base, purpose, nickname, args.question)
    report = f"{exp}_弱光_{len(samples)}张.md"
    staging = output.parent / f".{exp}-{uuid4().hex}"
    staging.mkdir(parents=True)
    write_json(staging / "run.json", {"lock": lock, "lock_sha256": digest})
    print(f"{len(samples)} 张输入及标注通过检查，阈值锁定 {digest}。", lock["k"], flush=True)
    start = perf_counter()
    calls = ((sample, grid, apg, shape, cross, guide, staging) for sample in samples)
    cv2.setNumThreads(2)
    try:
        if args.workers <= 1:
            rows = [_worker(call) for call in calls]
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                rows = list(pool.map(_worker, calls))
        evaluation = fixed_evaluation(rows, staging, lock["k"])
        files = [Path(__file__), DESIGN, shape_path, cross_path, guide_path, ipi_path, ROOT / "AlgorithmLibrary/IPI/ipi.py"]
        files.extend(METHOD_DIR / name for name in ("shape_pilot.py", "shape_dictionary.py", "optical_dictionary.py",
                                                   "frozen_pilot_inputs.py", "shape_pilot_inputs.py", "cross_field_inputs.py",
                                                   "guided_pilot_inputs.py", "coincidence_readout.py", "spatial_support_readout.py"))
        data = {
            "samples": rows, "evaluation": evaluation, "lock": lock, "lock_sha256": digest,
            "seconds": perf_counter() - start, "workers": args.workers, "numpy": np.__version__, "opencv": cv2.__version__,
            "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "code_sha256": {project_path(path): sha256(path.read_bytes()).hexdigest() for path in files},
        }
        write_json(staging / "run.json", data)
        config = _configuration(exp, output, report, purpose, nickname, rows, data, design, shape, cross, guide, ipi, apg)
        prepare_archive(staging, config, config_path)
        (staging / report).write_text(render_report(staging, config, config_path, TEMPLATE_DIR), encoding="utf-8")
        validate_outputs(staging, config["output"])
        content = json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        with config_path.open("x", encoding="utf-8") as stream:
            try:
                stream.write(content)
            except BaseException:
                stream.close()
                config_path.unlink()
                raise
        try:
            for attempt in range(4):
                try:
                    staging.rename(output)
                    break
                except PermissionError as error:
                    if attempt == 3 or getattr(error, "winerror", None) not in (5, 32, 33) or output.exists():
                        raise
                    sleep(0.05 * 2**attempt)
        except BaseException:
            config_path.unlink()
            raise
    except BaseException:
        print(f"本次未发布，暂存目录为 {project_path(staging)}。", flush=True)
        raise
    refresh_after_publish(ROOT)
    print(project_path(output / report), flush=True)


if __name__ == "__main__":
    main()
