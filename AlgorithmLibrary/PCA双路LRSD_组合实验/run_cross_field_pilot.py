"""锁定开发阈值后对照投影字典、窗口系数及跨领域读出。"""

import argparse
from hashlib import sha256
import json
from math import hypot, sqrt
import os
from pathlib import Path
import re
import sys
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

from .coefficient_graph import fit_coefficient_pc
from .coincidence_readout import coincidence_readout
from .cross_field_inputs import CONDITIONS, PilotSample, prepare_cross_field_samples
from .evaluation import sweep_responses
from .optical_dictionary import AtomBank, PARTS, gaussian_readout, prepare_matrix, shared_candidates, solve_dictionary, solve_legacy
from .run import GRID_KEYS, METHOD_DIR
from .run_guided_pilot import _at_budget, _at_k, _limits, _metric, _tiff
from .report import format_condition_detection, format_operating_point
from .run_hot_pixel_pilot import bright_pixel_mask, correct_response


DESIGN = METHOD_DIR / "cross_field_pilot.yaml"
LABELS = {
    "raw": "裸图＋匹配读出", "ipi": "IPI＋匹配读出", "legacy": "旧双路＋匹配读出",
    "raw_clean": "裸图校正＋匹配读出", "ipi_clean": "IPI 校正＋匹配读出", "legacy_clean": "旧双路校正＋匹配读出",
    "raw_coincidence": "裸图＋棋盘一致读出", "legacy_coincidence": "旧双路＋棋盘一致读出",
    "graph": "PC 空间系数双路", "graph_shuffled": "PC 打乱系数双路",
    "dictionary_full": "未拆分竞争字典", "dictionary_split": "独立双路竞争字典",
    "dictionary_pc": "仅 PC 字典分量", "dictionary_oc": "仅 OC 字典分量",
}
LEADING = ("raw", "raw_clean", "ipi", "ipi_clean", "legacy", "legacy_clean", "raw_coincidence",
           "legacy_coincidence", "graph", "graph_shuffled", "dictionary_full", "dictionary_split",
           "dictionary_pc", "dictionary_oc")


def _calibration_checks(projection, bank, matrices: dict) -> dict:
    rng = np.random.default_rng(72)
    image_probe = rng.normal(size=projection.grid.image_shape)
    matrix_probe = rng.normal(size=projection.grid.matrix_shape)
    expanded = projection.grid.extract(image_probe)
    left = np.vdot(expanded, matrix_probe)
    right = np.vdot(image_probe, projection.aggregate(matrix_probe))
    np.testing.assert_allclose(left, right, atol=1e-9, rtol=1e-12)
    pc, oc = matrices["pc"], matrices["oc"]
    np.testing.assert_allclose(pc + oc, matrices["full"], atol=1e-12, rtol=1e-12)
    norm_sum = np.vdot(pc, pc) + np.vdot(oc, oc)
    np.testing.assert_allclose(norm_sum, np.vdot(matrices["full"], matrices["full"]), atol=1e-8, rtol=1e-12)
    errors = {}
    for part in PARTS:
        coefficients = rng.normal(size=2 * len(bank.coordinates))
        inverse = bank.norm_factor(part)
        inner1 = np.vdot(bank.forward(coefficients, part, inverse), matrix_probe)
        inner2 = np.vdot(coefficients, bank.adjoint(matrix_probe, part, inverse))
        np.testing.assert_allclose(inner1, inner2, atol=1e-9, rtol=1e-12)
        errors[part] = float(abs(inner1 - inner2))
    return {"patch_adjoint_abs_error": float(abs(left - right)), "atom_adjoint_abs_errors": errors,
            "pca_energy_abs_error": float(abs(norm_sum - np.vdot(matrices["full"], matrices["full"])))}


def _score_sample(sample: PilotSample, grid: PatchGrid, apg: dict, design: dict, base: dict, staging: Path) -> dict:
    start = perf_counter()
    sid = sample.sample_id
    print(f"{sid} · {sample.name}", flush=True)
    settings = design["dictionary"]
    components = base["n_components"]
    matrices, projection, (offset, scale, noise) = prepare_matrix(sample.image, grid, components, settings["noise_scale_floor"])
    ipi, ipi_diag = solve_legacy(matrices["full"], apg)
    pc, pc_diag = solve_legacy(matrices["pc"], apg)
    oc, oc_diag = solve_legacy(matrices["oc"], apg)
    spatial, spatial_diag = fit_coefficient_pc(matrices["pc"], grid, n_components=components, graph="spatial", **design["graph"])
    shuffled, shuffled_diag = fit_coefficient_pc(matrices["pc"], grid, n_components=components, graph="shuffled", **design["graph"])
    readout = design["readout"]

    def matched(image: np.ndarray) -> np.ndarray:
        return gaussian_readout(image, readout["gaussian_sigma_inner"], readout["gaussian_sigma_outer"], readout["radius"])

    raw_matched = matched(sample.image)
    coordinates = shared_candidates(sample.image, raw_matched, settings)
    bank = AtomBank.build(projection, coordinates, settings["psf_sigma"], settings["psf_radius"])
    checks = _calibration_checks(projection, bank, matrices)
    fits = {part: solve_dictionary(bank, matrices[part], part, noise, settings) for part in PARTS}
    baselines = {
        "raw": sample.image, "ipi": grid.reconstruct(ipi.target) * scale,
        "legacy": grid.reconstruct(pc.target + oc.target) * scale,
    }
    physical = {
        **baselines,
        "graph": grid.reconstruct(oc.target + spatial) * scale,
        "graph_shuffled": grid.reconstruct(oc.target + shuffled) * scale,
        "dictionary_full": grid.reconstruct(fits["full"].spots) * scale,
        "dictionary_split": grid.reconstruct(fits["pc"].spots + fits["oc"].spots) * scale,
        "dictionary_pc": grid.reconstruct(fits["pc"].spots) * scale,
        "dictionary_oc": grid.reconstruct(fits["oc"].spots) * scale,
    }
    mask, mask_log = bright_pixel_mask(sample.image, **design["common_bright_pixel_control"])
    responses = {role: matched(image) for role, image in physical.items()}
    responses.update({f"{role}_clean": matched(correct_response(image, mask)) for role, image in baselines.items()})
    responses.update({f"{role}_coincidence": coincidence_readout(baselines[role]) for role in design["coincidence_readout_arms"]})
    boxes = [read_roi(sample.annotation, *sample.image.shape, index) for index in range(len(sample.annotation["rois"]))]
    if len(coordinates):
        nearest = [float(np.min(np.hypot(coordinates[:, 0] + 0.5 - (x0 + x1) / 2,
                                         coordinates[:, 1] + 0.5 - (y0 + y1) / 2))) for x0, y0, x1, y1 in boxes]
    else:
        nearest = [None] * len(boxes)
    in_radius = [dist is not None and dist <= 0.5 * hypot(x1 - x0, y1 - y0)
                 for dist, (x0, y0, x1, y1) in zip(nearest, boxes, strict=True)]
    roi_scores = {}
    for role, image in responses.items():
        roi_scores[role] = [
            evaluate_scrg_bsf(sample.image, image, sample.annotation, roi_index=index, **RING) for index in range(len(boxes))
        ]

    sample_dir = sample_folder(staging, sid)
    intermediate = sample_folder(staging, sid, "中间处理图")
    result_dir = sample_folder(staging, sid, "最终目标响应图")
    files = {}

    def save(role: str, directory: Path, name: str, image: np.ndarray, limits: tuple[float, float]) -> None:
        path = directory / f"{sid}_{name}.tif"
        _tiff(staging / path, image, limits)
        files[role] = path.as_posix()

    raw_limits = _limits(sample.image)
    response_limit = max(float(np.quantile(np.abs(item), 0.9995)) for item in responses.values()) or 1.0
    split_limits = (-response_limit, response_limit)
    save("original", sample_dir, "原始输入", sample.image, raw_limits)
    annotation = sample_dir / f"{sid}_标注.json"
    write_json(staging / annotation, sample.annotation)
    files["annotation"] = annotation.as_posix()
    save("background_component", sample_dir, "IPI的L_低秩背景", grid.reconstruct(ipi.background) * scale + offset, raw_limits)
    save("pc", sample_dir, "PC_主成分", grid.reconstruct(matrices["pc"]) * scale + offset, raw_limits)
    oc_view = grid.reconstruct(matrices["oc"]) * scale
    oc_limit = float(np.max(np.abs(oc_view))) or 1.0
    save("oc", sample_dir, "OC_正交补", oc_view, (-oc_limit, oc_limit))
    for role, image in sample.truth.items():
        save(role, intermediate, f"{role}_合成真值", image, _limits(image))
    bright_mask = intermediate / f"{sid}_共同亮点掩膜.png"
    write_png(staging / bright_mask, mask.astype(np.uint8) * 255)
    files["bright_mask"] = bright_mask.as_posix()
    for role, label in (("ipi", "IPI"), ("legacy", "旧双路"), ("graph", "PC空间系数双路"),
                        ("dictionary_pc", "字典PC"), ("dictionary_oc", "字典OC"), ("dictionary_split", "字典双路")):
        item = physical[role]
        amplitude = float(np.max(np.abs(item))) or 1.0
        save(f"{role}_physical", intermediate, f"{label}_匹配读出前", item, (-amplitude, amplitude))
    for role in LEADING:
        save(f"{role}_response", result_dir, f"{LABELS[role].replace(' ', '')}_响应", responses[role], split_limits)
    coordinates_and_errors = {
        "count": len(coordinates), "coordinate_xy": coordinates.tolist(), "nearest_roi_center_pixels": nearest,
        "inside_roi_nce_radius": in_radius, "operator_checks": checks,
    }
    result = {
        "sample_id": sid, "name": sample.name, "group": sample.group, "source": sample.provenance,
        "input_sha256": sha256((staging / files["original"]).read_bytes()).hexdigest(),
        "annotation_sha256": sha256((staging / files["annotation"]).read_bytes()).hexdigest(),
        "covered_shape": grid.covered_shape, "matrix_shape": grid.matrix_shape, "roi_boxes_xyxy": boxes,
        "roi_scores": roi_scores, "candidate_coverage": coordinates_and_errors,
        "apg": {"ipi": ipi_diag, "pc": pc_diag, "oc": oc_diag},
        "coefficient_models": {"spatial": spatial_diag, "shuffled": shuffled_diag},
        "dictionary_models": {part: fit.diagnostics for part, fit in fits.items()},
        "normalization": {"offset": offset, "scale": scale, "noise": noise},
        "bright_pixel_control": {**mask_log, "mask_pixels": int(mask.sum())},
        "files": files, "response_display": split_limits,
        "output": {role: {"response": files[f"{role}_response"]} for role in LEADING},
        "seconds": perf_counter() - start,
    }
    print(f"  {len(coordinates)} 个盲候选 · 字典光斑原子 full/PC/OC "
          + "/".join(str(fit.diagnostics["active_source_count"]) for fit in fits.values())
          + f" · {result['seconds']:.2f} s", flush=True)
    return result


def _fixed_counts(froc: dict, selection: dict) -> dict:
    return {role: _at_k(froc, role, info["k"]) for role, info in selection.items()}


def _qualification(scores: dict, budget: float) -> list[str]:
    eligible = [role for role in LEADING if scores[role]["fppi"] <= budget]
    if not eligible:
        return []
    best = max((scores[role]["tp"], -scores[role]["fp"]) for role in eligible)
    return [role for role in eligible if (scores[role]["tp"], -scores[role]["fp"]) == best]


def _report(rows: list[dict], froc: dict, selection: dict, fixed: dict, budget: float) -> dict:
    confirm = froc["confirmation"]
    truth = confirm["truth_count"]
    scores = fixed["confirmation"]
    selected = _qualification(scores, budget)
    if selected:
        names = "、".join(LABELS[role] for role in selected)
        point = scores[selected[0]]
        summary = (f"开发阈值原样用于确认集。{names}在平均每图虚警≤{budget:g}的可用方法中居首，"
                   f"目标检出率为 {format_detection_result(point)}。")
    else:
        summary = f"开发阈值应用到确认集后，各路实际 FPPI 均高于 {budget:g}。"
    confirm_rows = [row for row in rows if row["group"] == "confirmation"]
    candidate_count = sum(sum(row["candidate_coverage"]["inside_roi_nce_radius"]) for row in confirm_rows)
    tables = [
        "| 方法 | 开发选点 | 确认 $P_d$ | 确认 FPPI（个/图） | 虚警数 | 漏检数 | 确认回看≤0.5 | 确认回看≤1 | 确认 SCRG | 确认局部 BSF |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for role in LEADING:
        p = scores[role]
        group_roi = [value for row in confirm_rows for value in row["roi_scores"][role]]
        rate = format_detection_rate(p["tp"], truth)
        strict, standard = (format_operating_point(_at_budget(confirm, role, limit)) for limit in FROC_COMPARISON_BUDGETS)
        tables.append(f"| {LABELS[role]} | {format_operating_point(selection[role])} | {rate} | {p['fppi']:.3g} | "
                      f"{p['fp']} | {p['fn']} | {strict} | {standard} | "
                      f"{_metric(group_roi, 'scrg')} | {_metric(group_roi, 'bsf_local')} |")
    conditions = [
        "| 确认场景 | 裸图 | 裸图校正 | IPI 校正 | 旧双路校正 | 棋盘裸图 | 空间系数双路 | 打乱 | 未拆分字典 | 双路字典 | 仅 OC 字典 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    condition_roles = ("raw", "raw_clean", "ipi_clean", "legacy_clean", "raw_coincidence", "graph", "graph_shuffled",
                       "dictionary_full", "dictionary_split", "dictionary_oc")
    for condition, label in CONDITIONS.items():
        ids = {row["sample_id"] for row in confirm_rows if row["source"]["condition"] == condition}
        cells = [format_condition_detection(scores[role]["samples"], ids) for role in condition_roles]
        conditions.append(f"| {label} | " + " | ".join(cells) + " |")
    real_rows = [row for row in rows if row["group"] == "real"]
    real_table = [
        "| 方法 | " + " | ".join(row["name"].replace("·", "／") for row in real_rows) + " |",
        "| --- | " + " | ".join(["---:"] * len(real_rows)) + " |",
    ]
    for role in LEADING:
        values = fixed["real"][role]["samples"]
        real_table.append(
            f"| {LABELS[role]} | " + " | ".join(
                format_detection_result(values[row["sample_id"]]) if row["sample_id"] in values else "未评"
                for row in real_rows
            ) + " |"
        )

    def result(role: str) -> str:
        point = scores[role]
        return f"{format_detection_rate(point['tp'], truth)}，虚警数 {point['fp']}"

    exclusions = {name: sorted(source["excluded_samples"]) for name, source in froc.items() if source["excluded_samples"]}
    admission = f"共有样本排除记录见 run.json，样本编号 {exclusions}。" if exclusions else "各组图像均通过同一 FROC 输入预检。"
    return {
        "kind": "comparison", "focus_roles": ["raw_clean", "dictionary_split", "ipi_clean", "legacy_clean"],
        "labels": LABELS, "summary": summary,
        "confirmed": (
            f"确认集盲候选覆盖 {candidate_count}/{sum(len(row['roi_boxes_xyxy']) for row in confirm_rows)} 个标注框的 NCE 半径。"
            f"冻结阈值下，未拆分字典、独立双路字典、仅 OC 字典的目标检出率和虚警数分别为 "
            f"{result('dictionary_full')}、{result('dictionary_split')}、{result('dictionary_oc')}。"
            f"空间系数双路和打乱邻接对照分别为 {result('graph')}、{result('graph_shuffled')}。"
        ),
        "uncertain": (
            "四个开发背景和八个确认背景使用独立种子。每个场景的有斑与无斑图共享背景和噪声。"
            "四类确认条件各有两个背景。三幅实拍裁剪来自同一个 PWM100 帧，只给描述性计数。"
        ),
        "sections": [
            {"title": "独立确认组",
             "body": (
                 f"各路在开发组按 FPPI≤{budget:g}、最多命中、最少虚警、最大 k 的顺序锁定阈值。"
                 f"确认组入选条件为实际 FPPI≤{budget:g}，之后按最多命中和最少虚警排序。"
                 "两列回看结果允许在确认组重新选阈值，用于查看区分潜力。括号内为指标有效框数与纳入框数。"
                 f"{admission}\n\n" + "\n".join(tables)
             )},
            {"title": "场景压力测试",
             "body": ("使用各自在开发集锁定的阈值。各成像条件的 $P_d$ 和 FPPI 仅用该条件的图像计算。"
                      "每类含配对有斑和无斑帧。\n\n" + "\n".join(conditions))},
            {"title": "同帧实拍裁剪",
             "body": ("使用各自在开发集锁定的阈值逐裁剪评价。每格给出 $T_d$、虚警数和漏检数。\n\n"
                      + "\n".join(real_table))},
        ],
    }


def _config(experiment_id: str, design: dict, base_path: Path, base: dict, ipi: dict, apg: dict, directory: Path,
            report: Path, rows: list[dict], numerical: dict, purpose: str, short_name: str) -> dict:
    all_files = {row["sample_id"]: {role: project_path(directory / path) for role, path in row["files"].items()} for row in rows}
    samples = []
    for row in rows:
        sid = row["sample_id"]
        source_type = "Real" if row["group"] == "real" else "Synthetic"
        files = all_files[sid]
        samples.append({
            "sample_id": sid, "name": row["name"], "source_type": source_type,
            "dataset": "输入图像/Real" if source_type == "Real" else project_path(DESIGN),
            "image": files["original"], "annotations": files["annotation"],
            "settings": {"image_sha256": row["input_sha256"], "annotation_sha256": row["annotation_sha256"], **row["source"]},
        })
    fixed = numerical["fixed_points"]
    columns = []
    for role in ("raw_clean", "ipi_clean", "legacy_clean", "raw_coincidence", "graph", "dictionary_full", "dictionary_split"):
        points = {**numerical["development_selection"][role]["samples"], **fixed["confirmation"][role]["samples"],
                  **fixed["real"][role]["samples"]}
        columns.append({"title": f"{LABELS[role]} $T_d$", "reason": "各方法使用各自在开发组锁定的阈值逐图评价",
                        "values": {sid: format_detection_result(point) for sid, point in points.items()}})
    froc, selected = numerical["froc"], numerical["development_selection"]
    return {
        "experiment_id": experiment_id, "purpose": purpose, "sample_short_name": short_name,
        "method": {"directory": project_path(METHOD_DIR), "version": "1.3-pilot",
                   "entry_point": "AlgorithmLibrary.PCA双路LRSD_组合实验.run_cross_field_pilot",
                   "design": project_path(DESIGN), "design_sha256": sha256(DESIGN.read_bytes()).hexdigest(),
                   "base_design": project_path(base_path), "base_design_sha256": sha256(base_path.read_bytes()).hexdigest(),
                   "parameters": {"design": design, "base": base, "ipi": ipi, "effective_apg": apg},
                   "sample_parameters": {row["sample_id"]: apg for row in rows}},
        "inputs": {"samples": samples},
        "output": {"directory": project_path(directory), "report": project_path(report),
                   "numerical_record": project_path(directory / "run.json"), "samples": all_files,
                   "previews": [preview_path(Path(path)).as_posix() for files in all_files.values() for path in files.values()
                                if Path(path).suffix == ".tif"]},
        "evaluation": {"version": {"roi": METRIC_VERSION, "froc": "froc-v1.0"}, "metrics": ["SCRG", "BSF", "FROC"],
                       "report_response": {"key": "dictionary_split", "label": "独立双路竞争字典"},
                       "report_columns": columns,
                       "settings": {"roi": RING, "froc": base["evaluation"], "plan": design["evaluation_plan"],
                                    "locked_k": {role: point["k"] for role, point in selected.items()},
                                    "groups": {key: {item: value[item] for item in ("included_samples", "excluded_samples", "max_k_endpoint")}
                                               for key, value in froc.items()}}},
        "reader_report": _report(rows, froc, selected, fixed, design["evaluation_plan"]["selection_budget_fppi"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", help="已有研究问题短题，临时想法也可复用。省略时归入随手试验。")
    parser.add_argument("--experiment-id", required=True)
    args = parser.parse_args()
    experiment_id = args.experiment_id
    if not re.fullmatch(r"EXP_\d{4}", experiment_id):
        parser.error("实验编号格式为 EXP_0004。")
    base_output = ROOT / "输出与评价" / METHOD_DIR.name / experiment_id
    config_path = ROOT / "实验管理" / f"{METHOD_DIR.name}_{experiment_id}.yaml"
    if config_path.exists() or base_output.exists() or any(base_output.parent.glob(f"{experiment_id}_*")):
        raise FileExistsError(f"{experiment_id} 已占用，请选另一个编号。")
    design = read_json(DESIGN)
    base_path = METHOD_DIR / design["base_design"]
    base = read_json(base_path)
    ipi_path = ROOT / base["ipi_method"]
    ipi = read_json(ipi_path)["parameters"]
    grid = PatchGrid(tuple(base["shape"]), **{key: ipi[key] for key in GRID_KEYS})
    apg = {key: value for key, value in ipi.items() if key not in GRID_KEYS}
    if apg["lambda_weight"] is None:
        apg["lambda_weight"] = 1 / sqrt(max(grid.image_shape))
    if grid.covered_shape != grid.image_shape:
        raise ValueError("预试要求完整覆盖。")
    samples = prepare_cross_field_samples(design, base)
    print(f"{len(samples)} 张输入与标注预检通过。", flush=True)
    purpose, short_name = "跨领域结构与读出验证", f"弱光{len(samples)}图"
    directory = archive_path(base_output, purpose, short_name, args.question)
    report = f"{experiment_id}_弱光_{len(samples)}张.md"
    staging = directory.parent / f".{experiment_id}-{uuid4().hex}"
    staging.mkdir(parents=True)
    start = perf_counter()
    rows, froc = [], {}
    locked_k = {}
    try:
        for cohort in ("development", "confirmation", "real"):
            batch = [_score_sample(sample, grid, apg, design, base, staging) for sample in samples if sample.group == cohort]
            rows.extend(batch)
            froc[cohort] = sweep_responses(batch, staging, base["evaluation"], fixed_k_by_role=locked_k)
            if cohort == "development":
                budget = design["evaluation_plan"]["selection_budget_fppi"]
                selection = {role: _at_budget(froc[cohort], role, budget) for role in LEADING}
                locked_k = {role: point["k"] for role, point in selection.items()}
                payload = {"design_sha256": sha256(DESIGN.read_bytes()).hexdigest(), "k": locked_k}
                lock_digest = sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
                write_json(staging / "run.json", {"development_lock": payload, "development_lock_sha256": lock_digest})
                print("开发阈值已冻结，开始确认集。", locked_k, flush=True)
        fixed = {key: _fixed_counts(froc[key], selection) for key in ("confirmation", "real")}
        sources = [DESIGN, base_path, Path(__file__), ipi_path, ROOT / "AlgorithmLibrary/IPI/ipi.py"]
        sources.extend(METHOD_DIR / name for name in ("optical_dictionary.py", "coefficient_graph.py", "coincidence_readout.py",
                                                     "cross_field_inputs.py", "guided_pilot_inputs.py", "evaluation.py",
                                                     "run_guided_pilot.py", "run_hot_pixel_pilot.py"))
        numerical = {
            "samples": rows, "froc": froc, "development_selection": selection, "fixed_points": fixed,
            "development_lock": payload, "development_lock_sha256": lock_digest,
            "python": sys.version, "numpy_version": np.__version__, "opencv_version": cv2.__version__,
            "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"), "elapsed_seconds": perf_counter() - start,
            "code_sha256": {project_path(path): sha256(path.read_bytes()).hexdigest() for path in sources},
        }
        write_json(staging / "run.json", numerical)
        config = _config(experiment_id, design, base_path, base, ipi, apg, directory, directory / report,
                         rows, numerical, purpose, short_name)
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
                    staging.rename(directory)
                    break
                except PermissionError as error:
                    if attempt == 3 or getattr(error, "winerror", None) not in (5, 32, 33) or directory.exists():
                        raise
                    sleep(0.05 * 2**attempt)
        except BaseException:
            config_path.unlink()
            raise
    except BaseException:
        print(f"本次未发布，已产生产物位于 {project_path(staging)}。", flush=True)
        raise
    refresh_after_publish(ROOT)
    print(project_path(directory / report), flush=True)


if __name__ == "__main__":
    main()
