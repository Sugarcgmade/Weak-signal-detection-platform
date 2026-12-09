"""运行指定样本的 IPI、OC、PC 和矩阵融合对照。"""

from AlgorithmLibrary.Common.archive import (
    archive_path, format_detection_result, publish_brief, sample_folder, validate_outputs,
)

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isclose, sqrt
import os
from pathlib import Path
import re
from shutil import copyfile, rmtree
from time import sleep
from uuid import uuid4

import cv2
import numpy as np

from AlgorithmLibrary.IPI.ipi import PatchGrid
from AlgorithmLibrary.IPI.run import (
    BATCH_REPORT_TEMPLATE, METRIC_VERSION, RING, ROOT, STOP_LABELS,
    TIFF_SUFFIXES, classify_image, matlab_grayscale, preview_path, project_path, read_input_image, write_component,
)
from AlgorithmLibrary.IPI.run_pca_components import gray_preview, read_json, target_crops, write_json, write_png
from AlgorithmLibrary.对matchMatrix的PCA.pca import validate_components
from 评价体系.labelme_annotations import load_annotation
from 评价体系.scrg_bsf import evaluate_scrg_bsf, read_roi
from 实验管理.replay_manifest import replay_manifest

from .decomposition import decompose


METHOD_DIR = Path(__file__).resolve().parent
SUBSET = ROOT / "输入图像" / "ichoose_less"
GRID_KEYS = ("patch_height", "patch_width", "y_step", "x_step")
ROLES = {"ipi": "IPI", "oc": "仅OC", "pc": "仅PC", "sum": "OC加PC"}


@dataclass(frozen=True)
class Sample:
    sample_id: str
    name: str
    source: Path
    annotation: Path
    annotation_sha256: str
    source_sha256: str
    gray: np.ndarray
    grid: PatchGrid
    boxes: list[tuple[int, int, int, int]]
    solver_parameters: dict
    baseline: dict

    @property
    def label(self) -> str:
        return f"{self.sample_id} · {self.name}"


def read_baseline(record: dict, digest: str, gray: np.ndarray, grid: PatchGrid, ipi: dict, parameters: dict) -> dict:
    experiment_id, sample_id = record["experiment_id"], record["sample_id"]
    config_path = (ROOT / record.get("config", f"实验管理/IPI_{experiment_id}.yaml")).resolve()
    if not config_path.is_relative_to(ROOT):
        raise ValueError("IPI 基线配置须位于项目目录内。")
    config = read_json(config_path)
    method = config["method"]
    if (config["experiment_id"] != experiment_id or method["directory"] != "AlgorithmLibrary/IPI"
            or method["version"] != ipi["method_version"]
            or method.get("entry_point", "AlgorithmLibrary.IPI.run") != "AlgorithmLibrary.IPI.run"):
        raise ValueError(f"{experiment_id} 需要原版 IPI 1.0 的归档。")
    used_parameters = {**method["parameters"], **method.get("sample_parameters", {}).get(sample_id, {})}
    if used_parameters.get("boundary_mode", "legacy") != parameters.get("boundary_mode", "legacy"):
        raise ValueError(f"{experiment_id} 的边缘模式不同。旧基线可用 --boundary-mode legacy；"
                         "贴边模式需先生成匹配的 IPI 基线。")
    comparable_used = dict(used_parameters)
    comparable_parameters = dict(parameters)
    if comparable_used.get("boundary_mode") == "legacy":
        comparable_used.pop("boundary_mode")
    if comparable_parameters.get("boundary_mode") == "legacy":
        comparable_parameters.pop("boundary_mode")
    if comparable_used != comparable_parameters:
        raise ValueError(f"{experiment_id} 的分块或 APG 参数与本次不一致。")
    archive = config["output"]
    trace_path = (ROOT / archive.get("numerical_record", f"{archive['directory']}/run.json")).resolve()
    if not trace_path.is_relative_to(ROOT):
        raise ValueError("IPI 基线数值记录须位于项目目录内。")
    trace = read_json(trace_path)
    if sample_id is None:
        source, response_path = config["inputs"], archive["target_response"]
    else:
        source = next(row for row in config["inputs"]["samples"] if row["sample_id"] == sample_id)
        response_path = archive["samples"][sample_id]["target_response"]
        trace = next(row for row in trace["samples"] if row["sample_id"] == sample_id)
    if trace["input_sha256"] != digest or source["settings"]["sha256"] != digest:
        raise ValueError(f"{experiment_id} 的原始图像 SHA-256 与本次不一致。")
    coverage = grid.covered_shape
    if tuple(trace["covered_shape"]) != coverage or tuple(trace["patch_matrix_shape"]) != grid.matrix_shape:
        raise ValueError(f"{experiment_id} 的分块矩阵或覆盖区与本次不一致。")
    values = gray[:coverage[0], :coverage[1]]
    offset, scale = float(values.min()), float(values.max()) - float(values.min())
    applied = trace["input_scale_transform"]
    if not isclose(applied["offset"], offset, abs_tol=1e-12) or not isclose(applied["scale"], scale, abs_tol=1e-12):
        raise ValueError(f"{experiment_id} 的归一化参数与本次不一致。")
    response_file = (ROOT / response_path).resolve()
    if not response_file.is_relative_to(ROOT):
        raise ValueError("IPI 基线响应须位于项目目录内。")
    data = response_file.read_bytes()
    pixels = read_input_image(data)
    if pixels.dtype != np.float64 or pixels.shape != gray.shape:
        raise ValueError(f"{experiment_id} 需要与原图配准的 float64 响应。")
    return {**record, "config": project_path(config_path), "report": archive["report"], "response": response_path,
            "response_sha256": sha256(data).hexdigest(), "stop_reason": trace["stop_reason"],
            "final_iteration": trace["apg_trace"][-1]}


def prepare_samples(method: dict, ipi: dict, input_directory: Path = SUBSET) -> list[Sample]:
    input_directory = (ROOT / input_directory).resolve()
    if not input_directory.is_relative_to(ROOT) or not input_directory.is_dir():
        raise ValueError("输入基准目录须为项目内已存在的目录。")
    samples, errors, seen = [], [], set()
    for item in method["samples"]:
        label = f"{item['sample_id']} · {item['name']}"
        try:
            sample_id = item["sample_id"]
            if sample_id in seen or not re.fullmatch(r"\d{3}", sample_id):
                raise ValueError("样本编号须唯一且为三位数字。")
            seen.add(sample_id)
            source = (input_directory / item["image"]).resolve()
            annotation_path = (input_directory / item["annotation"]).resolve()
            if not all(path.is_relative_to(ROOT) for path in (source, annotation_path)):
                raise ValueError("图像和标注须位于项目目录内。")
            data = source.read_bytes()
            gray = matlab_grayscale(read_input_image(data))
            digest = sha256(data).hexdigest()
            parameters = dict(ipi["parameters"])
            if parameters["lambda_weight"] is None:
                parameters["lambda_weight"] = 1 / sqrt(max(gray.shape))
            grid_settings = {key: parameters[key] for key in GRID_KEYS}
            grid = PatchGrid(gray.shape, **grid_settings, boundary_mode=parameters.get("boundary_mode", "legacy"))
            validate_components(grid, method["parameters"]["n_components"])
            annotation_bytes = annotation_path.read_bytes()
            annotation = load_annotation(json.loads(annotation_bytes.decode("utf-8-sig")))
            if annotation.get("image_id") not in (source.stem, source.parent.name):
                raise ValueError("标注的 image_id 与图像不符。")
            box_count = len(annotation["rois"]) if "rois" in annotation else 1
            boxes = [read_roi(annotation, *gray.shape, roi_index=index) for index in range(box_count)]
            height, width = grid.covered_shape
            if not boxes or any(x1 > width or y1 > height for _, _, x1, y1 in boxes):
                raise ValueError("目标框缺失或超出有效覆盖区。")
            baseline = read_baseline(item["baseline"], digest, gray, grid, ipi, parameters)
            solver_parameters = {key: value for key, value in parameters.items() if key not in (*GRID_KEYS, "boundary_mode")}
            samples.append(Sample(sample_id, item["name"], source, annotation_path,
                                  sha256(annotation_bytes).hexdigest(), digest, gray, grid,
                                  boxes, solver_parameters, baseline))
        except (OSError, KeyError, StopIteration, TypeError, ValueError, cv2.error) as error:
            errors.append(f"- {label}，{error}")
    if errors:
        raise ValueError("样本或 IPI 基线检查未通过。\n" + "\n".join(errors))
    if not samples:
        raise ValueError("双路 LRSD 至少需要一个样本。")
    return samples


def run_sample(sample: Sample, components: int, staging: Path) -> dict:
    print(f"{sample.label} · MM {sample.grid.matrix_shape}", flush=True)

    def progress(role: str, entry: dict) -> None:
        if not entry:
            print(f"  {role} 开始求解", flush=True)
        elif entry["iteration"] == 1 or entry["iteration"] % 5 == 0:
            print(f"  {role} 第 {entry['iteration']} 次 · 秩 {entry['rank']} · 残差 {entry['relative_patch_residual']:.3%}", flush=True)

    responses, details = decompose(sample.gray, sample.grid, components, sample.solver_parameters, progress)
    for role, result in details["apg"].items():
        print(f"  {role} {STOP_LABELS[result['stop_reason']]} · {len(result['trace'])} 次 · {result['apg_seconds']:.1f} 秒", flush=True)
    baseline_bytes = (ROOT / sample.baseline["response"]).read_bytes()
    if sha256(baseline_bytes).hexdigest() != sample.baseline["response_sha256"]:
        raise ValueError(f"{sample.label} 的 IPI 归档在运行期间发生变化。")
    responses["ipi"] = read_input_image(baseline_bytes)
    height, width = sample.grid.covered_shape
    valid = np.s_[:height, :width]
    limit = max(float(np.quantile(np.abs(image[valid]), 0.9999)) for image in responses.values())
    if limit == 0:
        limit = max(float(np.max(np.abs(image[valid]))) for image in responses.values()) or 1.0

    original = sample_folder(staging, sample.sample_id) / f"{sample.sample_id}_{sample.source.name}"
    data = sample.source.read_bytes()
    if sha256(data).hexdigest() != sample.source_sha256:
        raise ValueError(f"{sample.label} 的原图在运行期间发生变化。")
    (staging / original).write_bytes(data)
    if original.suffix.lower() in TIFF_SUFFIXES:
        raw = sample.gray
        write_png(staging / preview_path(original), gray_preview(raw, float(raw.min()), float(raw.max())))

    files, scores = {}, {}
    for role, name in ROLES.items():
        image = responses[role]
        filename = f"{sample.sample_id}_{name}_稀疏S.tif"
        component = sample_folder(staging, sample.sample_id) / filename
        target = sample_folder(staging, sample.sample_id, "最终目标响应图") / filename
        if role == "ipi":
            (staging / component).write_bytes(baseline_bytes)
        else:
            write_component(staging / component, image)
        preview = np.zeros(image.shape, np.uint8)
        preview[valid] = gray_preview(image[valid], -limit, limit)
        write_png(staging / preview_path(component), preview)
        copyfile(staging / component, staging / target)
        copyfile(staging / preview_path(component), staging / preview_path(target))
        files[role] = {"component": component.as_posix(), "response": target.as_posix()}
        rows = []
        for x0, y0, x1, y1 in sample.boxes:
            roi = {"image_id": sample.sample_id, "image_width": width, "image_height": height,
                   "roi": {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}}
            values = evaluate_scrg_bsf(sample.gray[valid], image[valid], roi, **RING)
            rows.append({**values, "sparse_peak": float(image[y0:y1, x0:x1].max())})
        scores[role] = rows

    crops_path = sample_folder(staging, sample.sample_id, "最终目标响应图") / f"{sample.sample_id}_四路目标区对照.png"
    pair = {"raw": sample.gray, "shape": sample.grid.covered_shape, "boxes": sample.boxes}
    detail = target_crops(pair, [responses[role] for role in ROLES], staging / crops_path,
                          response_labels=("IPI", "OC only", "PC only", "OC + PC in MM"))
    return {"sample_id": sample.sample_id, "name": sample.name, "input": project_path(sample.source),
            "input_sha256": sample.source_sha256, "input_dtype": str(sample.gray.dtype), "input_shape": sample.gray.shape,
            "annotation": project_path(sample.annotation), "annotation_sha256": sample.annotation_sha256,
            "covered_shape": sample.grid.covered_shape,
            "matrix_shape": sample.grid.matrix_shape, "roi_boxes_xyxy": sample.boxes,
            "solver_parameters": sample.solver_parameters, "baseline": sample.baseline,
            "decomposition": details, "roi_scores": scores, "original": original.as_posix(),
            "output": files, "display_range": [-limit, limit], "detail": {**detail, "path": crops_path.as_posix()}}


def experiment_config(experiment_id: str, method: dict, ipi: dict, output: Path, report_name: str,
                      rows: list[dict], froc: dict) -> dict:
    all_files, previews = {}, []
    for row in rows:
        outputs = {"original": project_path(output / row["original"]), "comparison": project_path(output / row["detail"]["path"])}
        for role, files in row["output"].items():
            outputs.update({f"{role}_{label}": project_path(output / path) for label, path in files.items()})
        all_files[row["sample_id"]] = outputs
        previews.extend(preview_path(Path(path)).as_posix() for path in outputs.values() if Path(path).suffix.lower() in TIFF_SUFFIXES)
    inputs = []
    for row in rows:
        source_type, dataset = classify_image(ROOT / row["input"], ROOT)
        inputs.append({
            "sample_id": row["sample_id"], "name": row["name"], "source_type": source_type,
            "dataset": project_path(dataset), "image": row["input"], "annotations": row["annotation"],
            "settings": {"sha256": row["input_sha256"], "annotation_sha256": row["annotation_sha256"],
                         "ipi_baseline": row["baseline"]},
        })
    return {
        "experiment_id": experiment_id,
        "method": {"directory": project_path(METHOD_DIR), "version": method["method_version"],
                   "entry_point": "AlgorithmLibrary.PCA双路LRSD_组合实验.run",
                   "parameters": {"n_components": method["parameters"]["n_components"], **ipi["parameters"],
                                  "normalization": "once on the shared patch matrix", "fusion": "signed matrix sum before median"},
                   "sample_parameters": {row["sample_id"]: row["solver_parameters"] for row in rows}},
        "inputs": {"samples": inputs},
        "replay": replay_manifest(METHOD_DIR.name),
        "output": {"directory": project_path(output), "report": project_path(output / report_name),
                   "samples": all_files, "previews": previews, "intermediates": []},
        "evaluation": {"version": {"roi": METRIC_VERSION, "froc": "froc-v1.0"}, "metrics": ["SCRG", "BSF", "FROC"],
                       "report_response": {"key": "sum", "label": "双路融合"},
                       "settings": {"image_processing": {"ring_mode": "proportional", **RING},
                                    "domain": "shared covered region", "froc": {"ranges": method["parameters"]["froc_k_ranges"],
                                    "max_k_endpoint": froc["max_k_endpoint"], "fppi_budgets": method["parameters"]["fppi_budgets"],
                                    "included_samples": froc["included_samples"], "excluded_samples": froc["excluded_samples"]}}},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--purpose", default="块矩阵双路消融", help="本次实验目的，用于归档目录和摘要。")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--method-config", type=Path, help="项目内写有实际图像、标注及 IPI 基线的方案配置。")
    parser.add_argument("--input-directory", type=Path, help="自定义清单中的图像和标注相对路径的基准目录。")
    parser.add_argument("--boundary-mode", choices=("edge", "legacy"), help="所选 IPI 基线须采用同一种边缘模式。")
    args = parser.parse_args()
    experiment_id = args.experiment_id
    if not re.fullmatch(r"EXP_\d{4}", experiment_id):
        parser.error("实验编号格式为 EXP_0001。")
    method_file = (ROOT / args.method_config).resolve() if args.method_config else METHOD_DIR / "method.yaml"
    if not method_file.is_relative_to(ROOT):
        parser.error("方案配置须位于项目目录内。")
    method = read_json(method_file)
    input_directory = (ROOT / (args.input_directory or (ROOT if args.method_config else SUBSET))).resolve()
    ipi_config = (ROOT / method["parameters"]["ipi_method"]).resolve()
    if not ipi_config.is_relative_to(ROOT):
        parser.error("IPI 默认参数配置须位于项目目录内。")
    ipi = read_json(ipi_config)
    ipi["parameters"].setdefault("boundary_mode", "edge")
    if args.boundary_mode == "legacy":
        ipi["parameters"].pop("boundary_mode", None)
    elif args.boundary_mode == "edge":
        ipi["parameters"]["boundary_mode"] = "edge"
    output = ROOT / "输出与评价" / METHOD_DIR.name / experiment_id
    config_path = ROOT / "实验管理" / f"{METHOD_DIR.name}_{experiment_id}.yaml"
    if config_path.exists() or output.exists() or any(output.parent.glob(f"{experiment_id}_*")):
        raise FileExistsError(f"{experiment_id} 已占用，请选一个新的实验编号。")
    if not all(path.parent.resolve().is_relative_to(ROOT) for path in (output, config_path)):
        raise ValueError("配置和输出须位于项目内。")
    template = BATCH_REPORT_TEMPLATE.read_text(encoding="utf-8-sig")
    sections = re.findall(r"^(## .+?) <!-- report:([a-z_]+) -->[ \t]*$", template, re.MULTILINE)
    keys = [key for _, key in sections]
    if len(keys) != len(set(keys)) or not {"conditions", "samples", "results", "visuals"}.issubset(keys):
        raise ValueError(f"{BATCH_REPORT_TEMPLATE.name} 的章节标记重复或缺失。")
    samples = prepare_samples(method, ipi, input_directory)
    print(f"{len(samples)} 张原图、矩形标注及原版 IPI 基线已全部核对。", flush=True)

    purpose = args.purpose
    sample_short_name = f"精选{len(samples)}图" if input_directory == SUBSET else f"{input_directory.name}_{len(samples)}图"
    output = archive_path(output, purpose, sample_short_name)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = (output.parent / f".{experiment_id}-{uuid4().hex}").resolve()
    if staging.parent != output.parent.resolve():
        raise ValueError("暂存目录须位于方案输出目录内。")
    staging.mkdir()
    rows = []
    try:
        for sample in samples:
            rows.append(run_sample(sample, method["parameters"]["n_components"], staging))
            write_json(staging / ".progress.json", {"samples": rows})

        from .evaluation import sweep_responses
        from .report import froc_tables, make_report

        print("开始四路组级 FROC 评价。", flush=True)
        froc = sweep_responses(rows, staging, method["parameters"])
        report_name = f"{experiment_id}_{input_directory.name}_{len(rows)}张_B分支消融.md"
        report = make_report(experiment_id, config_path, method, ipi, rows, froc, sections)
        (staging / report_name).write_text(report, encoding="utf-8")
        write_json(staging / "run.json", {"samples": rows, "froc": froc, "numpy_version": np.__version__,
                                          "opencv_version": cv2.__version__, "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS")})
        (staging / ".progress.json").unlink()
        config = experiment_config(experiment_id, method, ipi, output, report_name, rows, froc)
        config.update(purpose=purpose, sample_short_name=sample_short_name)
        if (staging / "run.json").is_file():
            config["output"]["numerical_record"] = (output / "run.json").relative_to(ROOT).as_posix()
        validate_outputs(staging, config["output"])
        zero_points = {role: next((p for p in points if p["budget"] == 0), None)
                       for role, points in froc["operating_points"].items()}
        truth_count = froc["truth_count"]
        finding = f"组级 FROC 纳入 {len(froc['included_samples'])} 张图、{truth_count} 个目标。"
        config["evaluation"]["report_columns"] = [
            {"title": f"{ROLES[role]} $T_d$", "reason": "使用本组扫描所得的零虚警工作点逐图评价",
             "values": {sid: format_detection_result(sample) for sid, sample in point["samples"].items()}}
            for role, point in zero_points.items() if point
        ]
        publish_brief(staging, staging / report_name, config, config_path,
                      summary="在同一组输入上比较了 IPI、仅 PC、仅 OC 和块矩阵双路融合。",
                      confirmed=finding, comparison="同一输入、标注和有效覆盖区内比较四路响应。",
                      sections=[{"title": "两档 FPPI 整组对照", "body": "\n".join(froc_tables(froc, method["parameters"]))}])
        file = config_path.open("x", encoding="utf-8")
        try:
            with file:
                file.write(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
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
        if rows:
            print(f"已完成产物仍在暂存目录 {project_path(staging)}。", flush=True)
        else:
            rmtree(staging)
        raise
    print(project_path(output / report_name), flush=True)


if __name__ == "__main__":
    main()
