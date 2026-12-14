"""在新合成场景上验证孤立亮点校正与 PC 整图降阈。"""

import argparse
from hashlib import sha256
import json
from math import sqrt
import os
from pathlib import Path
import re
from uuid import uuid4

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from AlgorithmLibrary.Common.archive import (
    refresh_after_publish, prepare_archive,
    TEMPLATE_DIR, archive_path, format_detection_rate, format_detection_result, render_report, sample_folder, validate_outputs,
)
from AlgorithmLibrary.IPI.ipi import PatchGrid
from AlgorithmLibrary.IPI.run import METRIC_VERSION, RING, ROOT, preview_path, project_path
from AlgorithmLibrary.IPI.run_pca_components import read_json, write_json, write_png
from 评价体系.froc import FROC_COMPARISON_BUDGETS
from 评价体系.scrg_bsf import evaluate_scrg_bsf, read_roi

from .evaluation import sweep_responses
from .guided import run_ablation
from .guided_pilot_inputs import PilotSample, prepare_samples
from .run import GRID_KEYS, METHOD_DIR
from .run_guided_pilot import _at_budget, _at_k, _limits, _metric, _tiff
from .report import format_operating_point


DESIGN = METHOD_DIR / "hot_pixel_pilot.yaml"
METHODS = {"ipi": "直接 IPI", "legacy": "旧双路", "uniform": "PC 整图降阈"}
LABELS = {**METHODS, **{f"{role}_clean": f"{label} + 校正" for role, label in METHODS.items()}}


def median3_reflect(image: np.ndarray) -> np.ndarray:
    padded = np.pad(image, 1, mode="reflect")
    return np.median(sliding_window_view(padded, (3, 3)), axis=(-1, -2))


def bright_pixel_mask(image: np.ndarray, mad_scale: float, sigma_multiplier: float) -> tuple[np.ndarray, dict]:
    residual = image - median3_reflect(image)
    center = float(np.median(residual))
    scale = mad_scale * float(np.median(np.abs(residual - center)))
    threshold = center + sigma_multiplier * scale
    mask = residual > threshold if scale > 0 else np.zeros(image.shape, dtype=bool)
    return mask, {"residual_median": center, "scaled_mad": scale, "threshold": threshold}


def correct_response(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask, median3_reflect(image), image)


def _frozen_inputs(pilot: dict, base_config: Path) -> dict:
    design = read_json(base_config)
    scenes = design["synthetic"]["scenes"]
    seeds = pilot["scene_seeds"]
    if len(set(seeds)) != len(seeds) or set(seeds) & {scene["seed"] for scene in scenes}:
        raise ValueError("第二轮场景种子须唯一并独立于第一轮。")
    design["synthetic"]["scenes"] = [{**scene, "seed": seed} for scene, seed in zip(scenes, seeds, strict=True)]
    return design


def _mask_diagnostic(sample: PilotSample, mask: np.ndarray, settings: dict) -> dict:
    rows, cols = np.nonzero(mask)
    covered = list(zip(cols.tolist(), rows.tolist(), strict=True))
    result = {"masked_pixels": len(covered), "masked_pixels_xy": covered}
    if sample.group == "synthetic":
        settings = settings["synthetic"]
        seed = sample.provenance["scene_seed"]
        stream = sample.provenance["streams"]["hot"]
        rng = np.random.default_rng(np.random.SeedSequence([seed, stream]))
        hot = rng.choice(mask.size, round(mask.size * settings["hot_pixel_fraction"]), replace=False)
        centers = [target["pixel_center_index_xy"] for target in sample.provenance["targets"]]
        result.update(hot_pixel_count=len(hot), masked_hot_pixels=int(mask.ravel()[hot].sum()),
                      target_center_count=len(centers), masked_target_centers=sum(bool(mask[y, x]) for x, y in centers))
    else:
        x0, y0, x1, y1 = read_roi(sample.annotation, *sample.image.shape, roi_index=0)
        result["masked_pixels_in_annotation"] = int(mask[y0:y1, x0:x1].sum())
    return result


def _sample(
    sample: PilotSample, grid: PatchGrid, apg: dict, design: dict, pilot: dict, staging: Path,
) -> dict:
    sid = sample.sample_id
    print(f"{sid} · {sample.name}", flush=True)
    responses, components, solver = run_ablation(sample.image, grid, design["n_components"], apg, design["guidance"])
    params = pilot["bright_pixel_correction"]
    mask, diagnostic = bright_pixel_mask(sample.image, params["mad_scale"], params["sigma_multiplier"])
    diagnostic.update(_mask_diagnostic(sample, mask, design))
    baseline = {role: responses[role] for role in METHODS}
    corrected = {f"{role}_clean": correct_response(response, mask) for role, response in baseline.items()}
    evaluated = {**baseline, **corrected}
    diagnostic["changed_response_pixels"] = {
        role: int(np.count_nonzero(corrected[f"{role}_clean"] != image)) for role, image in baseline.items()
    }

    folder = sample_folder(staging, sid)
    intermediate = sample_folder(staging, sid, "中间处理图")
    response_folder = sample_folder(staging, sid, "最终目标响应图")
    raw_limits = _limits(sample.image)
    limit = max(float(np.quantile(np.abs(image), 0.9995)) for image in evaluated.values())
    limits = (-limit, limit) if limit > 0 else (-1.0, 1.0)
    files = {}

    def save(role: str, path: Path, image: np.ndarray, display: tuple[float, float]) -> None:
        _tiff(staging / path, image, display)
        files[role] = path.as_posix()

    save("original", folder / f"{sid}_原始输入.tif", sample.image, raw_limits)
    annotation_path = folder / f"{sid}_标注.json"
    write_json(staging / annotation_path, sample.annotation)
    files["annotation"] = annotation_path.as_posix()
    mask_path = intermediate / f"{sid}_共同亮点掩膜.png"
    write_png(staging / mask_path, mask.astype(np.uint8) * 255)
    files["mask"] = mask_path.as_posix()
    save("background_component", folder / f"{sid}_IPI的L_低秩背景.tif", components["ipi_background"], raw_limits)
    save("pc", folder / f"{sid}_PC_主成分.tif", components["pc"], raw_limits)
    oc_abs = float(np.max(np.abs(components["oc"]))) or 1.0
    save("oc", folder / f"{sid}_OC_正交补.tif", components["oc"], (-oc_abs, oc_abs))
    save("ipi_component", folder / f"{sid}_IPI的S_稀疏项.tif", baseline["ipi"], limits)
    save("oc_component", folder / f"{sid}_OC的S_稀疏项.tif", responses["oc"], limits)
    save("pc_component", folder / f"{sid}_旧PC的S_稀疏项.tif", components["legacy_pc_sparse"], limits)
    for component, image in sample.truth.items():
        save(component, intermediate / f"{sid}_{component}_合成真值.tif", image, _limits(image))
    for role, image in evaluated.items():
        label = LABELS[role].replace(" ", "").replace("+", "_")
        save(f"{role}_response", response_folder / f"{sid}_{label}_响应.tif", image, limits)

    roi_count = len(sample.annotation["rois"])
    scores = {
        role: [evaluate_scrg_bsf(sample.image, image, sample.annotation, roi_index=i, **RING) for i in range(roi_count)]
        for role, image in evaluated.items()
    }
    provenance = {
        **sample.provenance,
        "sha256": sha256((staging / files["original"]).read_bytes()).hexdigest(),
        "annotation_sha256": sha256((staging / files["annotation"]).read_bytes()).hexdigest(),
    }
    return {
        "sample_id": sid, "name": sample.name, "group": sample.group, "provenance": provenance,
        "covered_shape": grid.covered_shape, "matrix_shape": grid.matrix_shape,
        "roi_boxes_xyxy": [read_roi(sample.annotation, *sample.image.shape, i) for i in range(roi_count)],
        "roi_scores": scores, "files": files, "response_display": limits,
        "output": {role: {"response": files[f"{role}_response"]} for role in evaluated},
        "diagnostics": {"isolated_bright_pixels": diagnostic, "pca": solver["pca"],
                        "apg": {role: solver["apg"][role] for role in (*METHODS, "oc")}},
    }


def _report(rows: list[dict], groups: dict, evaluation: dict) -> dict:
    synthetic, real = groups["synthetic"], groups["real"]
    k, budget = evaluation["fixed_k"], evaluation["primary_fppi_budget"]
    truth = synthetic["truth_count"]
    fitted = {role: _at_budget(synthetic, role, budget) for role in LABELS}
    masks = [row["diagnostics"]["isolated_bright_pixels"] for row in rows if row["group"] == "synthetic"]
    mask_count = sum(item["masked_pixels"] for item in masks)
    hit_count = sum(item["masked_hot_pixels"] for item in masks)
    hot_count = sum(item["hot_pixel_count"] for item in masks)
    target_count = sum(item["target_center_count"] for item in masks)
    masked_targets = sum(item["masked_target_centers"] for item in masks)
    lower_budget, higher_budget = FROC_COMPARISON_BUDGETS
    table = [
        f"| 响应 | 合成回看 $P_d$ · FPPI≤{lower_budget:g} | 合成回看 $P_d$ · FPPI≤{higher_budget:g} | 合成固定 k 对照 | 实拍固定 k 对照 | 合成 SCRG | 合成局部 BSF |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for role, name in LABELS.items():
        roi = [entry for row in rows if row["group"] == "synthetic" for entry in row["roi_scores"][role]]
        lower_point, higher_point = (_at_budget(synthetic, role, limit) for limit in FROC_COMPARISON_BUDGETS)
        table.append(
            f"| {name} | {format_operating_point(lower_point)} | {format_operating_point(higher_point)} | "
            f"{format_detection_result(_at_k(synthetic, role, k))} | {format_detection_result(_at_k(real, role, k))} | "
            f"{_metric(roi, 'scrg')} | {_metric(roi, 'bsf_local')} |"
        )
    clean_delta = fitted["uniform_clean"]["tp"] - fitted["legacy_clean"]["tp"]
    raw_delta = fitted["uniform"]["tp"] - fitted["legacy"]["tp"]
    summary = (
        f"合成 FPPI≤{budget:g} 个/图时，IPI、旧双路、PC 整图降阈的目标检出率分别为 "
        + "、".join(
            f"{format_detection_rate(fitted[role]['tp'], truth)}→{format_detection_rate(fitted[f'{role}_clean']['tp'], truth)}"
            for role in METHODS
        )
        + "，箭头表示同一方案应用亮点校正前后。"
    )
    return {
        "kind": "comparison", "focus_roles": ["ipi", "ipi_clean", "legacy", "legacy_clean"],
        "labels": LABELS, "summary": summary,
        "confirmed": (f"12 张合成图共标记 {mask_count} 个像素，包含已知热像素 {hit_count}/{hot_count}，"
                      f"标记了 {masked_targets}/{target_count} 个目标中心。"
                      f"同一虚警预算下，PC 整图降阈相对旧双路增加的命中数为校正前 {raw_delta:+d}、校正后 {clean_delta:+d}。"),
        "uncertain": ("六个合成场景使用新随机种子，沿用同一模拟规则。每个背景有一张有斑图和一张共享背景及噪声的无斑图。"
                      "实拍复用第一轮的同一个标注框裁剪。该实拍结果用于查看规则对原样本的影响。"),
        "sections": [{
            "title": "两组干预对照",
            "body": ("三种原始响应分别与自己的校正版配对，区分各方法共有的亮点校正收益与 PC 降阈的额外收益。"
                     "每张原始输入只生成一张掩膜，三条响应都只在相同掩膜内用各自的 3×3 中位数替换。"
                     f"固定阈值列统一使用 k={k:g}，FROC 预算为同组扫描工作点。SCRG 和局部 BSF 为有效框的中位数，"
                     "括号为有效框数与纳入框数。同图的六路显示共用对称灰度范围。\n\n" + "\n".join(table)),
        }],
    }


def _config(experiment_id: str, pilot: dict, design: dict, base: Path, params: dict, apg: dict,
            output: Path, report: Path, rows: list[dict], groups: dict, purpose: str, short_name: str) -> dict:
    files = {row["sample_id"]: {key: project_path(output / path) for key, path in row["files"].items()} for row in rows}
    sources = []
    for row in rows:
        sid = row["sample_id"]
        source_type = "Synthetic" if row["group"] == "synthetic" else "Real"
        sources.append({
            "sample_id": sid, "name": row["name"], "source_type": source_type,
            "dataset": "输入图像/Real" if source_type == "Real" else project_path(DESIGN),
            "image": files[sid]["original"], "annotations": files[sid]["annotation"], "settings": row["provenance"],
        })
    eval_spec = design["evaluation"]
    k, budget = eval_spec["fixed_k"], eval_spec["primary_fppi_budget"]
    columns = []
    for role in LABELS:
        counts = {**_at_budget(groups["synthetic"], role, budget)["samples"], **_at_k(groups["real"], role, k)["samples"]}
        columns.append({
            "title": f"{LABELS[role]} $T_d$",
            "reason": f"合成列为各法 FPPI≤{budget:g} 的取用工作点计数，实拍统一 k={k:g}",
            "values": {sid: format_detection_result(point) for sid, point in counts.items()},
        })
    return {
        "experiment_id": experiment_id, "purpose": purpose, "sample_short_name": short_name,
        "method": {"directory": project_path(METHOD_DIR), "version": "1.2-pilot",
                   "entry_point": "AlgorithmLibrary.PCA双路LRSD_组合实验.run_hot_pixel_pilot",
                   "design": project_path(DESIGN), "design_sha256": sha256(DESIGN.read_bytes()).hexdigest(),
                   "base_design": project_path(base), "base_design_sha256": sha256(base.read_bytes()).hexdigest(),
                   "parameters": {**params, "n_components": design["n_components"], "pc_weight_uniform": 0.25,
                                  "images": design["shape"], "synthetic": design["synthetic"], "real": design["real"],
                                  "hot_pixel_correction": pilot["bright_pixel_correction"],
                                  "fusion": "signed sum in patch matrix before median",
                                  "normalization": "shared mat2gray on patch matrix"},
                   "sample_parameters": {row["sample_id"]: apg for row in rows}},
        "inputs": {"samples": sources},
        "output": {"directory": project_path(output), "report": project_path(report),
                   "numerical_record": project_path(output / "run.json"), "samples": files,
                   "previews": [preview_path(Path(path)).as_posix() for file in files.values() for path in file.values()
                                if Path(path).suffix == ".tif"]},
        "evaluation": {"version": {"roi": METRIC_VERSION, "froc": "froc-v1.0"},
                       "metrics": ["SCRG", "BSF", "FROC"], "report_response": {"key": "uniform_clean", "label": "PC 整图降阈与亮点校正"},
                       "report_columns": columns,
                       "settings": {"roi": RING, "froc": eval_spec, "domain": "shared covered region",
                                    "groups": {key: {item: value[item] for item in ("included_samples", "excluded_samples", "max_k_endpoint")}
                                               for key, value in groups.items()}}},
        "reader_report": _report(rows, groups, eval_spec),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", help="已有研究问题短题，临时想法也可复用。省略时归入随手试验。")
    parser.add_argument("--experiment-id", required=True)
    args = parser.parse_args()
    experiment_id = args.experiment_id
    if not re.fullmatch(r"EXP_\d{4}", experiment_id):
        parser.error("实验编号格式为 EXP_0003。")
    base = ROOT / "输出与评价" / METHOD_DIR.name / experiment_id
    config_path = ROOT / "实验管理" / f"{METHOD_DIR.name}_{experiment_id}.yaml"
    if config_path.exists() or base.exists() or any(base.parent.glob(f"{experiment_id}_*")):
        raise FileExistsError(f"{experiment_id} 已占用，请选另一个编号。")

    pilot = read_json(DESIGN)
    design_path = METHOD_DIR / pilot["base_design"]
    design = _frozen_inputs(pilot, design_path)
    if design["guidance"]["pc_weight"] != 0.25:
        raise ValueError("本预试要求 PC 整图权重固定为 0.25。")
    params = read_json(ROOT / design["ipi_method"])["parameters"]
    grid = PatchGrid(tuple(design["shape"]), **{key: params[key] for key in GRID_KEYS})
    apg = {key: value for key, value in params.items() if key not in GRID_KEYS}
    if apg["lambda_weight"] is None:
        apg["lambda_weight"] = 1 / sqrt(max(grid.image_shape))
    samples = prepare_samples(design)
    print(f"{len(samples)} 张输入及标注已预检。", flush=True)
    purpose, short_name = "孤立亮点校正与PC降阈", f"弱光{len(samples)}图"
    output = archive_path(base, purpose, short_name, args.question)
    report_name = f"{experiment_id}_弱光_{len(samples)}张.md"
    staging = output.parent / f".{experiment_id}-{uuid4().hex}"
    staging.mkdir(parents=True)
    try:
        rows = [_sample(sample, grid, apg, design, pilot, staging) for sample in samples]
        fixed_k = {role: design["evaluation"]["fixed_k"] for role in LABELS}
        groups = {
            key: sweep_responses([row for row in rows if row["group"] == key], staging, design["evaluation"],
                                 fixed_k_by_role=fixed_k)
            for key in ("synthetic", "real")
        }
        sources = [DESIGN, design_path, Path(__file__), ROOT / design["ipi_method"], ROOT / "AlgorithmLibrary/IPI/ipi.py"]
        sources.extend(METHOD_DIR / name for name in ("guided.py", "guided_pilot_inputs.py", "run_guided_pilot.py",
                                                     "decomposition.py", "evaluation.py"))
        write_json(staging / "run.json", {
            "samples": rows, "froc": groups, "numpy_version": np.__version__, "opencv_version": cv2.__version__,
            "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "code_sha256": {project_path(path): sha256(path.read_bytes()).hexdigest() for path in sources},
        })
        config = _config(experiment_id, pilot, design, design_path, params, apg, output, output / report_name,
                         rows, groups, purpose, short_name)
        prepare_archive(staging, config, config_path)
        (staging / report_name).write_text(render_report(staging, config, config_path, TEMPLATE_DIR), encoding="utf-8")
        validate_outputs(staging, config["output"])
        content = json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        with config_path.open("x", encoding="utf-8") as stream:
            try:
                stream.write(content)
            except BaseException:
                stream.close()
                config_path.unlink()
                raise
        try:
            staging.rename(output)
        except BaseException:
            config_path.unlink()
            raise
    except BaseException:
        print(f"本次未发布，已产生产物位于 {project_path(staging)}。", flush=True)
        raise
    refresh_after_publish(ROOT)
    print(project_path(output / report_name), flush=True)


if __name__ == "__main__":
    main()
