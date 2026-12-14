"""Compare circular and blind orientation-adaptive PSFs in the same two-branch LRSD."""

import argparse
from hashlib import sha256
import json
from math import sqrt
import os
from pathlib import Path
import re
from statistics import median
from time import perf_counter, sleep
from uuid import uuid4

import cv2
import numpy as np

from AlgorithmLibrary.Common.archive import (
    refresh_after_publish, prepare_archive,
    TEMPLATE_DIR, archive_path, format_detection_rate, format_detection_result, render_report, sample_folder, validate_outputs,
)
from AlgorithmLibrary.IPI.ipi import PatchGrid
from AlgorithmLibrary.IPI.run import METRIC_VERSION, RING, ROOT, preview_path, project_path
from AlgorithmLibrary.IPI.run_pca_components import read_json, write_json, write_png
from 评价体系.froc import FROC_COMPARISON_BUDGETS
from 评价体系.scrg_bsf import evaluate_scrg_bsf, read_roi

from .cross_field_inputs import CONDITIONS
from .evaluation import sweep_responses
from .guided_pilot_inputs import PilotSample
from .optical_dictionary import PARTS, AtomBank, gaussian_readout, prepare_matrix, shared_candidates, solve_dictionary, solve_legacy
from .run import GRID_KEYS, METHOD_DIR
from .run_cross_field_pilot import _calibration_checks, _fixed_counts
from .run_guided_pilot import _at_budget, _limits, _metric, _tiff
from .report import format_operating_point, format_peak_stratum
from .run_hot_pixel_pilot import bright_pixel_mask, correct_response
from .shape_dictionary import ShapeAtomBank, choose_shapes, max_matched_shape_readout
from .shape_pilot_inputs import prepare_shape_samples


DESIGN = METHOD_DIR / "shape_pilot.yaml"
LABELS = {
    "raw_circle": "校正裸图＋圆形匹配", "raw_adaptive": "校正裸图＋多取向匹配",
    "ipi_clean": "校正 IPI", "legacy_clean": "校正旧双路",
    "circle_full": "未拆分圆形字典", "adaptive_full": "未拆分自选形状字典",
    "circle_split": "圆形双路字典", "adaptive_split": "自选形状双路字典",
    "circle_oc": "OC 圆形字典", "adaptive_oc": "OC 自选形状字典", "adaptive_pc": "PC 自选形状字典",
}


def _shape_logs(sample: PilotSample, coordinates: np.ndarray, choices: np.ndarray, angles: list, scores: np.ndarray) -> dict:
    axis = [None, *angles]
    targets = []
    for item in sample.provenance.get("targets", []):
        x, y = item["pixel_center_index_xy"]
        angle = item.get("angle_degrees")
        if len(coordinates):
            distances = np.hypot(coordinates[:, 0] - x, coordinates[:, 1] - y)
            index = int(np.argmin(distances))
            choice = int(choices[index])
            picked = axis[choice]
            angular_error = abs((picked - angle + 90) % 180 - 90) if picked is not None and angle is not None else None
            targets.append({"truth_xy": [x, y], "true_angle": angle, "candidate_xy": coordinates[index].tolist(),
                            "nearest_distance_pixels": float(distances[index]), "candidate_shape_index": choice,
                            "selected_ellipse_angle": picked, "angle_error_180": angular_error})
    return {"coordinate_xy": coordinates.tolist(), "shape_indices": choices.tolist(), "palette_ellipse_angles": axis,
            "correlations": scores.tolist(), "nearest_to_target_centers": targets}


def _score(
    sample: PilotSample, grid: PatchGrid, apg: dict, design: dict, cross: dict, guide: dict, staging: Path,
) -> dict:
    start = perf_counter()
    sid = sample.sample_id
    print(f"{sid} · {sample.name}", flush=True)
    readout = cross["readout"]
    config = cross["dictionary"]
    axes = design["bank"]
    projections, basis, (offset, scale, noise) = prepare_matrix(sample.image, grid, guide["n_components"], config["noise_scale_floor"])

    def matched(image: np.ndarray) -> np.ndarray:
        return gaussian_readout(image, readout["gaussian_sigma_inner"], readout["gaussian_sigma_outer"], readout["radius"])

    coords = shared_candidates(sample.image, matched(sample.image), config)
    kernels, choices, correlations = choose_shapes(sample.image, coords, axes)
    circle = AtomBank.build(basis, coords, config["psf_sigma"], config["psf_radius"])
    adaptive = ShapeAtomBank.from_circle(circle, kernels, choices)
    checks = _calibration_checks(basis, adaptive, projections)
    fits = {
        key: {part: solve_dictionary(bank, projections[part], part, noise, config) for part in PARTS}
        for key, bank in (("circle", circle), ("adaptive", adaptive))
    }
    old = {part: solve_legacy(projections[part], apg) for part in PARTS}
    mask, mask_note = bright_pixel_mask(sample.image, **cross["common_bright_pixel_control"])
    original_corrected = correct_response(sample.image, mask)
    responses = {"raw_circle": matched(original_corrected), "raw_adaptive": max_matched_shape_readout(original_corrected, axes, readout)}
    ipi = grid.reconstruct(old["full"][0].target) * scale
    legacy = grid.reconstruct(old["pc"][0].target + old["oc"][0].target) * scale
    for name, image in (("ipi_clean", ipi), ("legacy_clean", legacy)):
        responses[name] = matched(correct_response(image, mask))
    pre_readout = {}
    for family, model in fits.items():
        for part, values in model.items():
            pre_readout[f"{family}_{part}"] = grid.reconstruct(values.spots) * scale
        pre_readout[f"{family}_split"] = grid.reconstruct(model["pc"].spots + model["oc"].spots) * scale
    for role, image in pre_readout.items():
        if role in LABELS:
            responses[role] = matched(image)

    boxes = [read_roi(sample.annotation, *sample.image.shape, index) for index in range(len(sample.annotation["rois"]))]
    roi = {
        name: [evaluate_scrg_bsf(sample.image, image, sample.annotation, roi_index=i, **RING) for i in range(len(boxes))]
        for name, image in responses.items()
    }
    files = {}
    root = sample_folder(staging, sid)
    middle = sample_folder(staging, sid, "中间处理图")
    final = sample_folder(staging, sid, "最终目标响应图")

    def save(role: str, folder: Path, suffix: str, image: np.ndarray, limits: tuple[float, float]) -> None:
        path = folder / f"{sid}_{suffix}.tif"
        _tiff(staging / path, image, limits)
        files[role] = path.as_posix()

    raw_range = _limits(sample.image)
    save("original", root, "原始输入", sample.image, raw_range)
    save("pc", root, "PC_主成分", grid.reconstruct(projections["pc"]) * scale + offset, raw_range)
    physical = grid.reconstruct(projections["oc"]) * scale
    oc_limit = float(np.max(np.abs(physical))) or 1.0
    save("oc", root, "OC_正交补", physical, (-oc_limit, oc_limit))
    annotation = root / f"{sid}_标注.json"
    write_json(staging / annotation, sample.annotation)
    files["annotation"] = annotation.as_posix()
    mask_path = middle / f"{sid}_亮点校正掩膜.png"
    write_png(staging / mask_path, mask.astype(np.uint8) * 255)
    files["mask"] = mask_path.as_posix()
    for role, image in sample.truth.items():
        save(role, middle, f"{role}_合成真值", image, _limits(image))
    signed_limit = max(float(np.quantile(np.abs(item), 0.9995)) for item in responses.values()) or 1.0
    signed = (-signed_limit, signed_limit)
    source_limit = max(float(np.max(np.abs(item))) for item in pre_readout.values()) or 1.0
    for role in ("circle_split", "adaptive_split", "adaptive_pc", "adaptive_oc"):
        save(f"{role}_physical", middle, f"{LABELS[role].replace(' ', '')}_读出前", pre_readout[role], (-source_limit, source_limit))
    for role in LABELS:
        save(f"{role}_response", final, f"{LABELS[role].replace(' ', '')}_响应", responses[role], signed)
    detail = _shape_logs(sample, coords, choices, axes["ellipse_angles"], correlations)
    result = {
        "sample_id": sid, "name": sample.name, "group": sample.group, "source": sample.provenance,
        "input_sha256": sha256((staging / files["original"]).read_bytes()).hexdigest(),
        "annotation_sha256": sha256((staging / files["annotation"]).read_bytes()).hexdigest(),
        "roi_scores": roi, "roi_boxes_xyxy": boxes, "covered_shape": grid.covered_shape, "matrix_shape": grid.matrix_shape,
        "files": files, "output": {role: {"response": files[f"{role}_response"]} for role in LABELS},
        "shape_selection": detail, "adjoint_checks": checks, "display_response": signed,
        "apg": {part: value[1] for part, value in old.items()},
        "dictionary": {family: {part: value.diagnostics for part, value in model.items()} for family, model in fits.items()},
        "bright_mask": {**mask_note, "positive_pixels": int(mask.sum())}, "seconds": perf_counter() - start,
    }
    print(f"  {len(coords)} 个候选 · 椭圆选择 {np.count_nonzero(choices)} 个 · {result['seconds']:.2f}s", flush=True)
    return result


def _reader(rows: list[dict], data: dict, budget: float) -> dict:
    fixed = data["fixed_points"]["confirmation"]
    criteria = {role: (v["tp"], -v["fp"]) for role, v in fixed.items() if v["fppi"] <= budget}
    winners = [LABELS[key] for key, rank in criteria.items() if rank == max(criteria.values())]
    confirm = data["froc"]["confirmation"]
    denominator = confirm["truth_count"]
    circle, adaptive = fixed["circle_split"], fixed["adaptive_split"]
    cases = [row for row in rows if row["group"] == "confirmation"]
    circle_low, adaptive_low = (format_peak_stratum(point, cases, 1) for point in (circle, adaptive))
    title = (f"冻结阈值下，圆形双路为 {format_detection_result(circle)}。"
             f"逐候选自选形状后为 {format_detection_result(adaptive)}。"
             f"其中较低峰值档椭圆光斑的检出率由 {circle_low} 变为 {adaptive_low}。")
    title += f"满足虚警预算且排名最高的为{'、'.join(winners)}。" if winners else "各方法在确认集的实际 FPPI 均超出预算。"
    weak = [row["shape_selection"]["nearest_to_target_centers"][0] for row in cases if row["shape_selection"]["nearest_to_target_centers"]]
    orientations = [row["angle_error_180"] for row in weak if row["angle_error_180"] is not None]
    limit = sum(len(row["dictionary"]["adaptive"]["pc"]["trace"]) == 160 for row in cases)
    report_lines = [
        "| 方法 | 开发锁定 k | 确认 $P_d$ | 确认 FPPI（个/图） | 虚警数 | 漏检数 | 较低峰值档 $P_d$ | 回看≤0.5 | 回看≤1 | 确认 SCRG | 确认局部 BSF |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for role, name in LABELS.items():
        values = [item for row in cases for item in row["roi_scores"][role]]
        point = fixed[role]
        rate = format_detection_rate(point["tp"], denominator)
        strict, standard = (format_operating_point(_at_budget(confirm, role, limit)) for limit in FROC_COMPARISON_BUDGETS)
        report_lines.append(f"| {name} | {point['k']:g} | {rate} | {point['fppi']:.3g} | {point['fp']} | {point['fn']} | "
                            f"{format_peak_stratum(point, cases, 1)} | {strict} | {standard} | "
                            f"{_metric(values,'scrg')} | {_metric(values,'bsf_local')} |")
    real = [row for row in rows if row["group"] == "real"]
    names = [row["name"].replace("·", "／") for row in real]
    real_lines = ["| 方法 | " + " | ".join(names) + " |", "| --- | " + " | ".join(["---:"] * len(real)) + " |"]
    for role in LABELS:
        points = data["fixed_points"]["real"][role]["samples"]
        real_lines.append(f"| {LABELS[role]} | " + " | ".join(
            format_detection_result(points[item["sample_id"]]) if item["sample_id"] in points else "未评"
            for item in real) + " |")
    weak_lines = ["| 较低峰值档椭圆样本 | 实际角度 | 最近候选距离 | 盲选角度 | 圆双路 | 自选双路 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for case in cases:
        targets = case["shape_selection"]["nearest_to_target_centers"]
        if not targets:
            continue
        item, sid = targets[0], case["sample_id"]
        chosen = item["selected_ellipse_angle"]
        statuses = ["命中" if 1 in fit["samples"].get(sid, {}).get("matched_rois", []) else "—" for fit in (circle, adaptive)]
        weak_lines.append(f"| {sid} · {CONDITIONS[case['source']['condition']]} | {item['true_angle']:g}° | "
                          f"{item['nearest_distance_pixels']:.2f}px | {str(chosen)+'°' if chosen is not None else '圆形'} | "
                          + " | ".join(statuses) + " |")
    angle_note = f"有 {len(orientations)} 个选择椭圆，180° 周期的误差中位为 {median(orientations):g}°。" if orientations else "这些最近候选均选择圆形。"
    excluded = {name: values["excluded_samples"] for name, values in data["froc"].items() if values["excluded_samples"]}
    scope = f"共评样本排除见 run.json，涉及 {', '.join(excluded)}。" if excluded else "三个组的响应图均通过共同 FROC 校验。"
    return {
        "kind": "comparison", "focus_roles": ["circle_split", "adaptive_split", "raw_circle", "ipi_clean"],
        "labels": LABELS, "summary": title,
        "confirmed": f"确认组中，距较低峰值档光斑真中心最近的 {len(weak)} 个候选里，{angle_note}自选形状的 PC 字典有 {limit}/{len(cases)} 帧达到迭代上限。",
        "uncertain": ("开发与确认由独立种子生成。较低峰值档光斑均为椭圆。同场有斑与无斑帧共享背景和噪声。"
                      "各条件仅含两个确认背景，三张实拍裁剪取自同一帧。"),
        "sections": [
            {"title": "开发阈值冻结后的确认结果",
             "body": (f"每路只用开发组 FPPI≤{budget:g} 选阈值，依次比较命中、实际虚警和 k。"
                      "确认组以实际虚警达标、命中优先、虚警次之。回看列允许在确认组重新选择阈值。"
                      "较低峰值档按合成时的注入峰值确定，对应真值框 1。FPPI 按整组图像统计。"
                      "SCRG 与局部 BSF 为有效框中位数，括号内为有效框数及纳入框数。"
                      f"{scope}\n\n" + "\n".join(report_lines))},
            {"title": "较低峰值档光斑的形状选择",
             "body": "候选和形状选择仅使用原图。表中匹配由已冻结的各自阈值产生。\n\n" + "\n".join(weak_lines)},
            {"title": "同帧实拍裁剪",
             "body": "按开发锁定阈值逐裁剪报告 $T_d$、虚警数和漏检数。\n\n" + "\n".join(real_lines)},
        ],
    }


def _configuration(experiment, output, report, purpose, length, rows, data, design, cross, guide, ipi, apg, budget):
    files = {row["sample_id"]: {role: project_path(output / path) for role, path in row["files"].items()} for row in rows}
    samples = [{
        "sample_id": row["sample_id"], "name": row["name"], "source_type": "Real" if row["group"] == "real" else "Synthetic",
        "dataset": "输入图像/Real" if row["group"] == "real" else project_path(DESIGN),
        "image": files[row["sample_id"]]["original"], "annotations": files[row["sample_id"]]["annotation"],
        "settings": {**row["source"], "sha256": row["input_sha256"], "annotation_sha256": row["annotation_sha256"]},
    } for row in rows]
    columns = []
    for role in ("raw_circle", "raw_adaptive", "circle_split", "adaptive_split", "adaptive_full", "adaptive_oc"):
        values = {**data["development_selection"][role]["samples"], **data["fixed_points"]["confirmation"][role]["samples"],
                  **data["fixed_points"]["real"][role]["samples"]}
        columns.append({"title": f"{LABELS[role]} $T_d$", "reason": "各方法使用各自在开发组锁定的阈值逐图评价",
                        "values": {sid: format_detection_result(result) for sid, result in values.items()}})
    return {
        "experiment_id": experiment, "purpose": purpose, "sample_short_name": length,
        "method": {"directory": project_path(METHOD_DIR), "version": "1.4-pilot",
                   "entry_point": "AlgorithmLibrary.PCA双路LRSD_组合实验.shape_pilot",
                   "design": project_path(DESIGN), "design_sha256": sha256(DESIGN.read_bytes()).hexdigest(),
                   "parameters": {"shape": design, "cross_field": cross, "base": guide, "ipi": ipi, "effective_apg": apg},
                   "sample_parameters": {row["sample_id"]: apg for row in rows}},
        "inputs": {"samples": samples},
        "output": {"directory": project_path(output), "report": project_path(output / report),
                   "numerical_record": project_path(output / "run.json"), "samples": files,
                   "previews": [preview_path(Path(path)).as_posix() for paths in files.values() for path in paths.values()
                                if Path(path).suffix == ".tif"]},
        "evaluation": {"version": {"roi": METRIC_VERSION, "froc": "froc-v1.0"}, "metrics": ["SCRG", "BSF", "FROC"],
                       "report_response": {"key": "adaptive_split", "label": "自选形状双路字典"}, "report_columns": columns,
                       "settings": {"locked_k": data["lock"]["k"], "froc": guide["evaluation"], "roi": RING,
                                    "groups": {key: {item: group[item] for item in ("included_samples", "excluded_samples", "max_k_endpoint")}
                                               for key, group in data["froc"].items()}}},
        "reader_report": _reader(rows, data, budget),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", help="已有研究问题短题，临时想法也可复用。省略时归入随手试验。")
    parser.add_argument("--experiment-id", required=True)
    exp = parser.parse_args().experiment_id
    if not re.fullmatch(r"EXP_\d{4}", exp):
        parser.error("实验编号格式为 EXP_0005。")
    output_base = ROOT / "输出与评价" / METHOD_DIR.name / exp
    config_path = ROOT / "实验管理" / f"{METHOD_DIR.name}_{exp}.yaml"
    if config_path.exists() or output_base.exists() or any(output_base.parent.glob(f"{exp}_*")):
        raise FileExistsError(f"{exp} 已占用，请另选。")
    design = read_json(DESIGN)
    cross_path = METHOD_DIR / design["base_design"]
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
        raise ValueError("预试要求完整覆盖。")
    if (design["bank"]["circular_sigma"], design["bank"]["candidate_patch_radius"]) != (
        cross["dictionary"]["psf_sigma"], cross["dictionary"]["psf_radius"]
    ):
        raise ValueError("圆模板对照应与盲选模板中的圆形一致。")
    samples = prepare_shape_samples(design, cross, guide)
    print(f"{len(samples)} 张输入与标注预检通过。", flush=True)
    purpose, length = "圆形与自选形状竞争字典", f"弱光{len(samples)}图"
    output = archive_path(output_base, purpose, length, args.question)
    report = f"{exp}_弱光_{len(samples)}张.md"
    staging = output.parent / f".{exp}-{uuid4().hex}"
    staging.mkdir(parents=True)
    start = perf_counter()
    rows, groups = [], {}
    locked_k = {}
    budget = cross["evaluation_plan"]["selection_budget_fppi"]
    try:
        for cohort in ("development", "confirmation", "real"):
            batch = [_score(sample, grid, apg, design, cross, guide, staging) for sample in samples if sample.group == cohort]
            rows.extend(batch)
            groups[cohort] = sweep_responses(batch, staging, guide["evaluation"], fixed_k_by_role=locked_k)
            if cohort == "development":
                selection = {role: _at_budget(groups[cohort], role, budget) for role in LABELS}
                locked_k = {role: val["k"] for role, val in selection.items()}
                lock = {"design_sha256": sha256(DESIGN.read_bytes()).hexdigest(), "k": locked_k}
                digest = sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest()
                write_json(staging / "run.json", {"lock": lock, "lock_sha256": digest})
                print("开发阈值已冻结，进入独立确认。", lock["k"], flush=True)
        fixed = {cohort: _fixed_counts(groups[cohort], selection) for cohort in ("confirmation", "real")}
        sources = [Path(__file__), DESIGN, cross_path, guide_path, ipi_path, ROOT / "AlgorithmLibrary/IPI/ipi.py"]
        sources.extend(METHOD_DIR / name for name in ("shape_dictionary.py", "shape_pilot_inputs.py", "optical_dictionary.py",
                                                     "cross_field_inputs.py", "guided_pilot_inputs.py", "run_cross_field_pilot.py",
                                                     "evaluation.py", "run_guided_pilot.py", "run_hot_pixel_pilot.py"))
        data = {
            "samples": rows, "froc": groups, "development_selection": selection, "fixed_points": fixed,
            "lock": lock, "lock_sha256": digest, "seconds": perf_counter() - start,
            "numpy": np.__version__, "opencv": cv2.__version__, "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "code_sha256": {project_path(path): sha256(path.read_bytes()).hexdigest() for path in sources},
        }
        write_json(staging / "run.json", data)
        conf = _configuration(exp, output, report, purpose, length, rows, data, design, cross, guide, ipi, apg, budget)
        prepare_archive(staging, conf, config_path)
        (staging / report).write_text(render_report(staging, conf, config_path, TEMPLATE_DIR), encoding="utf-8")
        validate_outputs(staging, conf["output"])
        content = json.dumps(conf, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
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
