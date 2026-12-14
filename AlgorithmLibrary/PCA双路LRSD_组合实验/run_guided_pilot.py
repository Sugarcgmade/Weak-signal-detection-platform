"""运行预先登记的 OC 导引 PC 稀疏阈值配对预试。"""

import argparse
from hashlib import sha256
import json
from math import sqrt
import os
from pathlib import Path
import re
from statistics import median
import sys
from time import sleep
from uuid import uuid4

import cv2
import numpy as np

from AlgorithmLibrary.Common.archive import (
    refresh_after_publish, prepare_archive,
    TEMPLATE_DIR, archive_path, format_detection_result, render_report, sample_folder, validate_outputs,
)
from AlgorithmLibrary.IPI.ipi import PatchGrid
from AlgorithmLibrary.IPI.run import METRIC_VERSION, RING, ROOT, preview_path, project_path, write_component
from AlgorithmLibrary.IPI.run_pca_components import gray_preview, read_json, write_json, write_png
from 评价体系.froc import FROC_COMPARISON_BUDGETS, _evaluate_image, _read_annotation
from 评价体系.froc_detector import load_target_map
from 评价体系.scrg_bsf import evaluate_scrg_bsf, read_roi

from .evaluation import sweep_responses
from .report import format_operating_point
from .guided import run_ablation
from .guided_pilot_inputs import PilotSample, prepare_samples
from .run import GRID_KEYS, METHOD_DIR


DESIGN = METHOD_DIR / "guided_pilot.yaml"
ROLES = {"ipi": "直接 IPI", "oc": "仅 OC", "legacy": "旧双路", "uniform": "PC 整图降阈",
         "shifted": "PC 平移导引", "guided": "OC 导引 PC"}
RESPONSE_FILES = {"ipi": "IPI", "oc": "仅OC", "legacy": "旧双路", "uniform": "PC整图降阈",
                  "shifted": "PC平移导引", "guided": "OC导引PC"}
COMPONENT_FILES = {"pc": "PC_主成分", "oc": "OC_正交补", "ipi_background": "IPI的L_低秩背景",
                   "ipi_component": "IPI的S_稀疏项", "oc_component": "OC的S_稀疏项",
                   "legacy_pc_sparse": "旧PC的S_稀疏项", "guided_pc_sparse": "导引PC的S_稀疏项"}


def _limits(image: np.ndarray) -> tuple[float, float]:
    lower, upper = float(image.min()), float(image.max())
    return lower, upper if upper > lower else lower + 1.0


def _tiff(path: Path, image: np.ndarray, limits: tuple[float, float]) -> None:
    write_component(path, image)
    write_png(preview_path(path), gray_preview(image, *limits))


def _localization(
    path: Path, sample: PilotSample, responses: dict, display: tuple[float, float], k: float,
) -> None:
    """画同一固定 k 下的三路检测，匹配规则沿用 FROC v1.0。"""
    height, width = sample.image.shape
    _, boxes = _read_annotation(sample.annotation, sample.image.shape)
    raw = cv2.cvtColor(gray_preview(sample.image, *display), cv2.COLOR_GRAY2BGR)
    tile = 182
    labels = (("ipi", "IPI"), ("oc", "OC only"), ("legacy", "Legacy"), ("guided", "OC-guided"))
    canvas = np.full((tile + 32, tile * len(labels)), 24, dtype=np.uint8)
    canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    for column, (role, title) in enumerate(labels):
        point = _evaluate_image(sample.sample_id, load_target_map(responses[role]), boxes, k)
        pane = cv2.resize(raw, (tile, tile), interpolation=cv2.INTER_NEAREST)
        for box in boxes:
            left, top = round(box.x * tile / width), round(box.y * tile / height)
            right, bottom = round((box.x + box.w) * tile / width), round((box.y + box.h) * tile / height)
            cv2.rectangle(pane, (left, top), (right - 1, bottom - 1), (80, 233, 120), 1)
        unmatched = set(point.unmatched_candidates)
        for index, candidate in enumerate(point.candidates):
            x, y = candidate.center
            color = (35, 134, 255) if index in unmatched else (255, 230, 58)
            cv2.circle(pane, (round(x * tile / width), round(y * tile / height)), 2, color, thickness=1)
        x0 = column * tile
        canvas[32:, x0:x0 + tile] = pane
        cv2.putText(canvas, f"{title} | k={k:g}", (x0 + 5, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (237, 237, 237), 1, cv2.LINE_AA)
    write_png(path, canvas)


def _run_sample(sample: PilotSample, grid: PatchGrid, apg_parameters: dict, design: dict, staging: Path) -> dict:
    sample_id = sample.sample_id
    print(f"{sample_id} · {sample.name} · {grid.matrix_shape}", flush=True)
    responses, components, diagnostics = run_ablation(
        sample.image, grid, design["n_components"], apg_parameters, design["guidance"],
    )
    components.update(ipi_component=responses["ipi"], oc_component=responses["oc"])
    trace = " · ".join(f"{role} {len(fit['trace'])}/{fit['stop_reason']}" for role, fit in diagnostics["apg"].items())
    print(f"  候选 {len(diagnostics['guidance']['peaks'])} 个 · {trace}", flush=True)
    sample_dir = sample_folder(staging, sample_id)
    response_dir = sample_folder(staging, sample_id, "最终目标响应图")
    intermediate_dir = sample_folder(staging, sample_id, "中间处理图")
    raw_display = _limits(sample.image)
    sparse_images = [*responses.values(), components["legacy_pc_sparse"], components["guided_pc_sparse"]]
    limit = max(float(np.quantile(np.abs(image), 0.9995)) for image in sparse_images)
    limit = limit or max(float(np.max(np.abs(image))) for image in sparse_images) or 1.0
    signed = (-limit, limit)
    oc_limit = float(np.max(np.abs(components["oc"]))) or 1.0
    components_display = {"pc": raw_display, "oc": (-oc_limit, oc_limit), "ipi_background": raw_display}

    original = sample_dir / f"{sample_id}_原始输入.tif"
    annotation = sample_dir / f"{sample_id}_标注.json"
    _tiff(staging / original, sample.image, raw_display)
    write_json(staging / annotation, sample.annotation)
    files = {"original": original.as_posix(), "annotation": annotation.as_posix()}
    for role, filename in COMPONENT_FILES.items():
        path = sample_dir / f"{sample_id}_{filename}.tif"
        _tiff(staging / path, components[role], components_display.get(role, signed))
        archive_role = "background_component" if role == "ipi_background" else role
        files[archive_role] = path.as_posix()
    for role, label in (("guide", "OC导引掩膜"), ("shifted_guide", "平移导引掩膜")):
        path = intermediate_dir / f"{sample_id}_{label}.png"
        write_png(staging / path, components[role] * 255)
        files[role] = path.as_posix()
    for role, image in sample.truth.items():
        path = intermediate_dir / f"{sample_id}_{role}_合成真值.tif"
        _tiff(staging / path, image, _limits(image))
        files[role] = path.as_posix()

    response_files = {}
    for role, image in responses.items():
        path = response_dir / f"{sample_id}_{RESPONSE_FILES[role]}_响应.tif"
        _tiff(staging / path, image, signed)
        response_files[role] = {"response": path.as_posix()}
        files[f"{role}_response"] = path.as_posix()

    roi_scores = {}
    boxes = [read_roi(sample.annotation, *sample.image.shape, index)
             for index in range(len(sample.annotation["rois"]))]
    samples_to_evaluate = {
        **responses, "legacy_pc": components["legacy_pc_sparse"], "guided_pc": components["guided_pc_sparse"],
    }
    for role, image in samples_to_evaluate.items():
        roi_scores[role] = [
            {**evaluate_scrg_bsf(sample.image, image, sample.annotation, roi_index=index, **RING),
             "peak_in_roi": float(image[y0:y1, x0:x1].max())}
            for index, (x0, y0, x1, y1) in enumerate(boxes)
        ]
    guide_in_rois = [int(components["guide"][y0:y1, x0:x1].sum()) for x0, y0, x1, y1 in boxes]
    try:
        for role in ("ipi", "oc", "legacy", "guided"):
            load_target_map(responses[role])
    except ValueError:
        pass  # The shared FROC sweep records which response caused any exclusion.
    else:
        path = sample_folder(staging, sample_id, "最终检测定位图") / f"{sample_id}_固定阈值定位.png"
        _localization(staging / path, sample, responses, raw_display, design["evaluation"]["fixed_k"])
        files["localization"] = path.as_posix()

    return {
        "sample_id": sample_id, "name": sample.name, "group": sample.group, "input_shape": sample.image.shape,
        "input_dtype": str(sample.image.dtype), "input_sha256": sha256((staging / original).read_bytes()).hexdigest(),
        "annotation_sha256": sha256((staging / annotation).read_bytes()).hexdigest(),
        "covered_shape": grid.covered_shape, "matrix_shape": grid.matrix_shape,
        "roi_boxes_xyxy": boxes, "guide_pixels_in_rois": guide_in_rois, "provenance": sample.provenance,
        "solver_parameters": apg_parameters,
        "roi_scores": roi_scores, "diagnostics": diagnostics, "output": response_files, "files": files,
        "display": {"raw": raw_display, "responses": signed, "oc_pca": [-oc_limit, oc_limit]},
    }


def _at_budget(froc: dict, role: str, budget: float) -> dict:
    return next(point for point in froc["operating_points"][role] if point["budget"] == budget)


def _at_k(froc: dict, role: str, k: float) -> dict:
    fixed = froc.get("fixed_points", {}).get(role)
    if fixed is not None and fixed["k"] == k:
        return fixed
    return next(point for point in froc["curves"][role] if point["k"] == k)


def _metric(values: list[dict], key: str) -> str:
    valid = [row[key] for row in values if row[key] is not None]
    return f"{median(valid):.3g}（{len(valid)}/{len(values)}）" if valid else f"未定义（0/{len(values)}）"


def _reader_report(rows: list[dict], froc: dict, evaluation: dict) -> dict:
    synthetic_rows = [row for row in rows if row["group"] == "synthetic"]
    primary, k = evaluation["primary_fppi_budget"], evaluation["fixed_k"]
    synthetic, real = froc["synthetic"], froc["real"]
    guided, oc, legacy, ipi = (_at_budget(synthetic, role, primary) for role in ("guided", "oc", "legacy", "ipi"))
    guided_changed = sum(row["diagnostics"]["fusions"]["guided"]["image_pixels_changed_from_oc"] > 0 for row in synthetic_rows)
    old_changed = sum(row["diagnostics"]["fusions"]["legacy"]["image_pixels_changed_from_oc"] > 0 for row in synthetic_rows)
    candidate_truth = sum(pixels > 0 for row in synthetic_rows for pixels in row["guide_pixels_in_rois"])
    pc_nonzero = sum(row["diagnostics"]["apg"]["guided"]["trace"][-1]["cardinality"] > 0 for row in synthetic_rows)
    lower_budget, higher_budget = FROC_COMPARISON_BUDGETS
    table = [
        f"| 响应 | 合成回看 $P_d$ · FPPI≤{lower_budget:g} | 合成回看 $P_d$ · FPPI≤{higher_budget:g} | 合成 SCRG | 合成局部 BSF | 合成固定 k 对照 | 实拍固定 k 对照 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for role, label in ROLES.items():
        lower_point, higher_point = (_at_budget(synthetic, role, budget) for budget in FROC_COMPARISON_BUDGETS)
        roi = [item for row in synthetic_rows for item in row["roi_scores"][role]]
        table.append(
            f"| {label} | {format_operating_point(lower_point)} | {format_operating_point(higher_point)} | {_metric(roi, 'scrg')} | "
            f"{_metric(roi, 'bsf_local')} | {format_detection_result(_at_k(synthetic, role, k))} | "
            f"{format_detection_result(_at_k(real, role, k))} |"
        )
    positive = [row for row in synthetic_rows if row["roi_boxes_xyxy"]]
    kkt_table = [
        "| 样本 | 原 PC 结束时 μ 的旧/导引比值 | μ 下限的旧/导引比值 | 旧/导引 PC 稀疏项非零条目 | OC 结束原因 / 残差 |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for row in [*positive, *(item for item in rows if item["group"] == "real")]:
        diag = row["diagnostics"]
        kkt = diag["pc_zero_sparse_kkt"]
        pairs = [
            " / ".join(f"{ratios[role]:.3g}" for role in ("legacy", "guided")) if ratios else "未定义"
            for ratios in (kkt["legacy_stop"]["ratios"], kkt["mu_floor"]["ratios"])
        ]
        cardinality = " / ".join(str(diag["apg"][role]["trace"][-1]["cardinality"]) for role in ("legacy", "guided"))
        oc_result = diag["apg"]["oc"]
        residual = oc_result["trace"][-1]["relative_patch_residual"]
        kkt_table.append(f"| {row['sample_id']} | {' | '.join(pairs)} | {cardinality} | {oc_result['stop_reason']} / {residual:.3g} |")
    return {
        "kind": "comparison", "focus_roles": ["legacy", "guided", "ipi", "oc"],
        "labels": ROLES,
        "summary": (
            f"合成组在 FPPI≤{primary:g} 个/图时，OC 导引为 {format_operating_point(guided)}。"
            f"仅 OC、旧双路和直接 IPI 分别为 "
            f"{format_operating_point(oc)}、{format_operating_point(legacy)}、{format_operating_point(ipi)}。"
        ),
        "confirmed": (
            f"合成 {len(synthetic_rows)} 帧中，旧 PC 改变了 {old_changed} 帧融合响应，"
            f"导引 PC 改变了 {guided_changed} 帧，后者的块矩阵稀疏项在 {pc_nonzero} 帧中非零。"
            f"OC 导引掩膜与 {candidate_truth} 个合成目标标注框相交。"
        ),
        "uncertain": (
            "六个合成背景各有一张带斑图和一张匹配无斑图。背景、暗电流、热像素和读出噪声在配对帧内共享。"
            "FROC 从整组合成帧回看各方法的可达工作点。实拍仅为自采一帧中的一个已知框裁剪，并做 2 倍面平均降采样。"
            "这些数据可核对本轮机制与相对表现。实际工作阈值和全尺寸实拍效果仍待验证。"
        ),
        "sections": [
            {"title": "对照和评价口径",
             "body": (
                 "IPI、OC 及各 PC 路共用块网格、强度坐标、λ 和 APG 停止规则。旧双路 PC 权重全为 1。"
                 "整图降阈权重全为 0.25。导引与平移只有掩膜内降至 0.25。平移沿高宽各环移一半，"
                 "保持图像掩膜面积一致，块矩阵内降权条目可因各像素覆盖次数而改变。"
                 "合成无斑帧分担虚警分母。表内 SCRG/局部 BSF 为逐目标有效值的中位数，括号内为有效/纳入框数。"
                 f"固定阈值列统一使用 k={k:g}。定位图绿框为标注，浅蓝圆为匹配，橙圆为虚警。"
                 "同一张图的各路稀疏响应使用统一对称灰度范围，数值见 run.json 的 display。\n\n"
                 + "\n".join(table)
             )},
            {"title": "PC 机制核验",
             "body": (
                 "给定 μ，PC 全零稀疏项可成为目标函数的最优解，当且仅当 "
                 "`max(|Xpc − SVT_μ(Xpc)| / (μλW)) ≤ 1`。下表用旧 PC 实际终止的 μ 以及 μ 下限各核对一次，"
                 "两列应用同一个 μ 比较旧权重和导引权重。完整全局/平移比值、秩、停止准则和逐轮残差见数值记录。"
                 "秩上限或秩稳定停止的数值解仍需结合此诊断判断。\n\n" + "\n".join(kkt_table)
             )},
        ],
    }


def _config(experiment_id: str, design: dict, ipi: dict, output: Path, report_name: str,
            rows: list[dict], froc: dict, purpose: str, sample_short_name: str) -> dict:
    all_files = {
        row["sample_id"]: {role: project_path(output / path) for role, path in row["files"].items()}
        for row in rows
    }
    samples = []
    for row in rows:
        real = row["group"] == "real"
        paths = all_files[row["sample_id"]]
        samples.append({
            "sample_id": row["sample_id"], "name": row["name"], "source_type": "Real" if real else "Synthetic",
            "dataset": "输入图像/Real" if real else project_path(DESIGN),
            "image": paths["original"], "annotations": paths["annotation"],
            "settings": {"sha256": row["input_sha256"], "annotation_sha256": row["annotation_sha256"],
                         **row["provenance"]},
        })
    evaluation = design["evaluation"]
    primary, k = evaluation["primary_fppi_budget"], evaluation["fixed_k"]
    columns = []
    for role in ("ipi", "oc", "legacy", "guided"):
        values = {
            **_at_budget(froc["synthetic"], role, primary)["samples"],
            **_at_k(froc["real"], role, k)["samples"],
        }
        columns.append({
            "title": f"{ROLES[role]} $T_d$",
            "reason": f"合成列为各法 FPPI≤{primary:g} 的取用工作点逐图计数，实拍统一 k={k:g}",
            "values": {sample_id: format_detection_result(point) for sample_id, point in values.items()},
        })
    previews = [preview_path(Path(path)).as_posix() for files in all_files.values()
                for path in files.values() if Path(path).suffix == ".tif"]
    return {
        "experiment_id": experiment_id, "purpose": purpose, "sample_short_name": sample_short_name,
        "method": {
            "directory": project_path(METHOD_DIR), "version": "1.1-pilot",
            "entry_point": "AlgorithmLibrary.PCA双路LRSD_组合实验.run_guided_pilot",
            "design": project_path(DESIGN), "design_sha256": sha256(DESIGN.read_bytes()).hexdigest(),
            "parameters": {"n_components": design["n_components"], **ipi["parameters"], "guidance": design["guidance"],
                           "image_shape": design["shape"], "synthetic": design["synthetic"], "real": design["real"],
                           "normalization": "shared mat2gray on patch matrix", "fusion": "signed sum in patch matrix before median"},
            "sample_parameters": {row["sample_id"]: row["solver_parameters"] for row in rows},
        },
        "inputs": {"samples": samples},
        "output": {
            "directory": project_path(output), "report": project_path(output / report_name),
            "numerical_record": project_path(output / "run.json"), "samples": all_files, "previews": previews,
        },
        "evaluation": {
            "version": {"roi": METRIC_VERSION, "froc": "froc-v1.0"}, "metrics": ["SCRG", "BSF", "FROC"],
            "report_response": {"key": "guided", "label": "OC 导引 PC 融合"}, "report_columns": columns,
            "settings": {"roi": RING, "domain": "shared covered region", "froc": evaluation,
                         "groups": {key: {item: group[item] for item in ("included_samples", "excluded_samples", "max_k_endpoint")}
                                    for key, group in froc.items()}},
        },
        "reader_report": _reader_report(rows, froc, evaluation),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", help="已有研究问题短题，临时想法也可复用。省略时归入随手试验。")
    parser.add_argument("--experiment-id", required=True)
    args = parser.parse_args()
    experiment_id = args.experiment_id
    if not re.fullmatch(r"EXP_\d{4}", experiment_id):
        parser.error("实验编号格式为 EXP_0002。")
    base = ROOT / "输出与评价" / METHOD_DIR.name / experiment_id
    config_path = ROOT / "实验管理" / f"{METHOD_DIR.name}_{experiment_id}.yaml"
    if config_path.exists() or base.exists() or any(base.parent.glob(f"{experiment_id}_*")):
        raise FileExistsError(f"{experiment_id} 已占用，请选另一个编号。")

    design = read_json(DESIGN)
    ipi = read_json(ROOT / design["ipi_method"])
    samples = prepare_samples(design)
    grid = PatchGrid(tuple(design["shape"]), **{key: ipi["parameters"][key] for key in GRID_KEYS})
    apg_parameters = {key: value for key, value in ipi["parameters"].items() if key not in GRID_KEYS}
    if apg_parameters["lambda_weight"] is None:
        apg_parameters["lambda_weight"] = 1 / sqrt(max(grid.image_shape))
    purpose, sample_short_name = "OC导引PC稀疏阈值预试", f"弱光{len(samples)}图"
    output = archive_path(base, purpose, sample_short_name, args.question)
    report_name = f"{experiment_id}_弱光_{len(samples)}张.md"
    staging = output.parent / f".{experiment_id}-{uuid4().hex}"
    staging.mkdir(parents=True)
    print(f"{len(samples)} 张输入及标注已预检。", flush=True)
    try:
        rows = [_run_sample(sample, grid, apg_parameters, design, staging) for sample in samples]
        fixed_k = {role: design["evaluation"]["fixed_k"] for role in ROLES}
        froc = {
            group: sweep_responses([row for row in rows if row["group"] == group], staging, design["evaluation"],
                                   fixed_k_by_role=fixed_k)
            for group in ("synthetic", "real")
        }
        sources = [Path(__file__), DESIGN, ROOT / design["ipi_method"]]
        sources.extend(METHOD_DIR / name for name in ("guided.py", "guided_pilot_inputs.py", "decomposition.py", "evaluation.py"))
        sources.append(ROOT / "AlgorithmLibrary/IPI/ipi.py")
        write_json(staging / "run.json", {
            "samples": rows, "froc": froc, "python": sys.version, "numpy_version": np.__version__,
            "opencv_version": cv2.__version__, "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "code_sha256": {project_path(path): sha256(path.read_bytes()).hexdigest() for path in sources},
        })
        config = _config(experiment_id, design, ipi, output, report_name, rows, froc, purpose, sample_short_name)
        prepare_archive(staging, config, config_path)
        report = render_report(staging, config, config_path, TEMPLATE_DIR)
        (staging / report_name).write_text(report, encoding="utf-8")
        validate_outputs(staging, config["output"])
        with config_path.open("x", encoding="utf-8") as stream:
            try:
                stream.write(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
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
        print(f"本次未发布，已产生产物位于 {project_path(staging)}。", flush=True)
        raise
    refresh_after_publish(ROOT)
    print(project_path(output / report_name), flush=True)


if __name__ == "__main__":
    main()
