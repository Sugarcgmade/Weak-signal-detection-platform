"""在同一个实验中对一张或多张图像执行 IPI 并归档。"""

from AlgorithmLibrary.Common.archive import annotation_status, refresh_after_publish, question_folder
from AlgorithmLibrary.Common.archive import archive_path, publish_brief, sample_folder

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re
import shutil
from time import sleep
from uuid import uuid4

import cv2
import numpy as np

from 评价体系.labelme_annotations import load_annotation
from 评价体系.froc import _read_annotation
from 评价体系.scrg_bsf import evaluate_scrg_bsf, read_roi
from 实验管理.replay_manifest import replay_manifest

from .ipi import PatchGrid, decompose_image, prepare_image_parameters


METHOD_DIR = Path(__file__).resolve().parent
ROOT = METHOD_DIR.parents[1]
TIFF_SUFFIXES = {".tif", ".tiff"}
PREVIEW_NOTE = "PNG 预览保留 8 位图像像素，其他类型按各图最小值到最大值线性映射为 8 位。"
METRIC_VERSION = "scrg-bsf-v1.1"
METRIC_LABELS = {
    "scr_in": "原图 SCR", "scr_out": "响应图 SCR", "scrg": "SCRG",
    "bsf_local": "局部 BSF", "bsf_global": "全局 BSF",
}
UNDEFINED_METRIC_NOTE = "背景环像素不足、分母为零或结果非有限时，对应指标记为未定义。"
IMAGE_LABELS = {
    "original": "原图", "background_component": "背景分量",
    "target_component": "目标分量", "target_response": "最终目标响应",
}
RING = {"inner_scale": 1.5, "outer_scale": 4.0}
STOP_LABELS = {
    "tolerance": "达到 APG 数值容差",
    "rank_stability": "触发作者源码的秩和非零数稳定条件",
    "rank_limit": "触发作者源码的秩上限",
    "max_iterations": "达到迭代上限",
}
DATA_SOURCES = {"Synthetic", "Real", "Public", "ichoose", "ichoose_less"}
# MATLAB rgb2gray weights in OpenCV BGR order.
BGR_WEIGHTS = np.array([0.114020904255103, 0.587043074451121, 0.298936021293776])


@dataclass(frozen=True)
class SampleInput:
    path: Path
    is_sample_directory: bool = False
    roi_path: Path | None = None
    roi_index: int | None = None


@dataclass(frozen=True)
class PreparedSample:
    name: str
    image_path: Path
    source_bytes: bytes
    original: np.ndarray
    image: np.ndarray
    inputs: dict
    annotation: Mapping[str, object] | None
    roi_settings: dict | None
    grid: PatchGrid
    solver_parameters: dict


@dataclass(frozen=True)
class ImageResult:
    inputs: dict
    parameters: dict
    files: dict[str, Path]
    summary: dict


def project_path(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def classify_image(path: Path, root: Path) -> tuple[str | None, Path]:
    input_root = root / "输入图像"
    if path.is_relative_to(input_root):
        parts = path.relative_to(input_root).parts
        if len(parts) > 1 and parts[0] in DATA_SOURCES:
            return parts[0], input_root.joinpath(*parts[:-1][:2])
    return None, path.parent


def read_input_image(source_bytes: bytes) -> np.ndarray:
    if not source_bytes:
        raise ValueError("输入图像文件为空。")
    image = cv2.imdecode(np.frombuffer(source_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or not image.size or not np.isfinite(image).all():
        raise ValueError("需要非空、像素有限的图像。")
    return image


def matlab_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        if image.dtype.kind != "u" or not np.all(image[..., 3] == np.iinfo(image.dtype).max):
            raise ValueError("带 Alpha 的图像须完全不透明。请为含透明像素的图像提供灰度或 RGB 输入。")
        image = image[..., :3]
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("输入图像须为灰度、RGB 或全不透明的 RGBA 图。")
    grayscale = image @ BGR_WEIGHTS
    if image.dtype.kind == "u":
        grayscale = np.floor(grayscale + 0.5)
    return grayscale.astype(image.dtype, copy=False)


def write_component(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".tif", image)
    if not ok:
        raise ValueError(f"无法编码 {path.name}。")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if decoded is None or decoded.dtype != np.float64 or not np.array_equal(image, decoded):
        raise ValueError(f"{path.name} 的 float64 TIFF 往返检查失败。")
    path.write_bytes(encoded.tobytes())


def preview_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_预览.png")


def write_tiff_preview(path: Path, image: np.ndarray) -> None:
    pixels = image if image.dtype == np.uint8 else cv2.normalize(
        image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U,
    )
    ok, encoded = cv2.imencode(".png", pixels)
    if not ok:
        raise ValueError(f"无法编码 {path.name}。")
    path.write_bytes(encoded.tobytes())


def _prepare_sample(source: SampleInput, method_parameters: dict) -> PreparedSample:
    if not source.path.is_relative_to(ROOT):
        raise ValueError("实验输入须位于项目目录内。")
    if not source.path.exists():
        raise FileNotFoundError(f"输入路径不存在。{source.path}")
    roi_path, roi_index = source.roi_path, source.roi_index
    if roi_index is not None and roi_path is None:
        raise ValueError("选择 ROI 序号时须指定标注文件。")
    input_directory = ROOT / "输入图像"
    if source.is_sample_directory:
        sample = source.path
        metadata_path = sample / "metadata.json"
        metadata_bytes = metadata_path.read_bytes()
        metadata = json.loads(metadata_bytes.decode("utf-8-sig"))
        if not isinstance(metadata, dict):
            raise ValueError("生成记录 metadata.json 须为 JSON 对象。")
        if (metadata.get("dataset_name"), metadata.get("image_id")) != (sample.parent.name, sample.name):
            raise ValueError("生成记录的数据集或样本编号与目录不一致。"
                             f"dataset_name 应为 {sample.parent.name!r}，image_id 应为 {sample.name!r}。")
        source_type = next(
            (name for name in ("ichoose", "ichoose_less") if sample.is_relative_to(input_directory / name)),
            "Synthetic",
        )
        dataset, sample_name = sample.parent, sample.name
        image_path = (sample / metadata["files"]["D"]).resolve()
        if image_path.parent != sample or image_path.suffix.lower() not in TIFF_SUFFIXES:
            raise ValueError("混合图 D 须为合成样本目录内的 TIFF。")
        source_bytes = image_path.read_bytes()
        original = image = read_input_image(source_bytes)
        info = metadata["image"]
        if (source_bytes[:4] not in (b"II*\x00", b"MM\x00*") or info["format"] != "TIFF"
                or info["channels"] != 1 or image.shape != (info["height"], info["width"])
                or image.dtype != np.dtype(info["dtype"])):
            raise ValueError("需要与生成记录尺寸和数值类型一致的单通道 TIFF。")
        annotations = project_path(sample)
        input_settings = {"metadata": project_path(metadata_path), "metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest()}
    else:
        image_path = source.path
        source_type, dataset = classify_image(image_path, ROOT)
        sample_name = image_path.stem
        source_bytes = image_path.read_bytes()
        original = read_input_image(source_bytes)
        image = matlab_grayscale(original)
        annotations = None
        input_settings = {"grayscale": "MATLAB rgb2gray" if original.ndim == 3 else "as stored"}
        if original.ndim == 3 and original.shape[2] == 4:
            input_settings["grayscale"] = "MATLAB rgb2gray after removing fully opaque alpha"

    annotation = None
    roi_settings = None
    auto_annotation = roi_path is None and source.is_sample_directory
    if auto_annotation:
        declared = metadata["files"].get("target_rois")
        fallback = image_path.with_suffix(".weaklight.json")
        if declared is not None or fallback.is_file():
            roi_path = (sample / declared).resolve() if declared is not None else fallback.resolve()
            if roi_path.parent != sample:
                raise ValueError("生成的目标框标注须位于同一合成样本目录。")
    if roi_path is not None:
        roi_path = (ROOT / roi_path).resolve()
        roi_record = project_path(roi_path)
        try:
            payload = roi_path.read_bytes()
            raw_annotation = json.loads(payload.decode("utf-8-sig"))
            annotation = load_annotation(raw_annotation)
            status = annotation_status(raw_annotation, input_settings)
            if annotation.get("image_id") not in (sample_name, image_path.stem):
                raise ValueError("矩形标注的图像编号与输入样本不符。")
            if status == "negative" and roi_index is None:
                _read_annotation(annotation, image.shape)
                indices = []
            elif auto_annotation:
                _, boxes = _read_annotation(annotation, image.shape)
                indices = list(range(len(boxes)))
            else:
                read_roi(annotation, *image.shape, roi_index)
                indices = [0 if roi_index is None else roi_index]
        except (OSError, ValueError) as error:
            raise ValueError(f"标注 {roi_record} 校验失败。{error}") from error
        annotations = roi_record
        digest = hashlib.sha256(payload).hexdigest()
        input_settings["annotation_sha256"] = digest
        if indices:
            roi_settings = {"roi": roi_record, "roi_index": indices[0], "roi_sha256": digest, **RING}
            if len(indices) > 1:
                roi_settings["roi_indices"] = indices

    grid, parameters = prepare_image_parameters(image.shape, method_parameters)

    inputs = {
        "source_type": source_type, "dataset": project_path(dataset),
        "image": project_path(image_path), "annotations": annotations,
        "settings": {**input_settings, "sha256": hashlib.sha256(source_bytes).hexdigest(),
                     "image_shape": list(original.shape), "image_dtype": str(original.dtype)},
    }
    return PreparedSample(
        name=sample_name, image_path=image_path, source_bytes=source_bytes, original=original, image=image,
        inputs=inputs, annotation=annotation, roi_settings=roi_settings, grid=grid, solver_parameters=parameters,
    )


def _run_image(source: SampleInput, method_parameters: dict, staging: Path, sample_id: str | None) -> ImageResult:
    sample = _prepare_sample(source, method_parameters)
    image, grid = sample.image, sample.grid
    dataset_name = Path(sample.inputs["dataset"]).name
    print(f"{dataset_name}/{sample.name} · {image.shape[1]}×{image.shape[0]} {image.dtype}", flush=True)
    print(f"Patch-Image {grid.matrix_shape[0]}×{grid.matrix_shape[1]}，正在执行 APG。", flush=True)

    def show_progress(entry: dict) -> None:
        print(f"APG {entry['iteration']:4d}  rank={entry['rank']:4d}  "
              f"criterion={entry['stopping_criterion']:.3e}  "
              f"residual={entry['relative_patch_residual']:.3e}", flush=True)

    result = decompose_image(image, **{**method_parameters, **sample.solver_parameters}, progress=show_progress)
    print(f"{STOP_LABELS[result.stop_reason]}，已重建分量。", flush=True)
    background, target = result.background, result.target

    evaluation = {"version": METRIC_VERSION, "status": "missing_roi", "values": None}
    if sample.roi_settings is not None:
        index = sample.roi_settings["roi_index"]
        indices = sample.roi_settings.get("roi_indices", [index])
        rows = [{"roi_index": roi_index, "values": evaluate_scrg_bsf(image, target, sample.annotation,
                                                                   roi_index=roi_index, **RING)}
                for roi_index in indices]
        evaluation.update(status="evaluated", values=rows[0]["values"], settings=sample.roi_settings)
        if len(rows) > 1:
            evaluation["per_roi"] = rows

    name = sample.name if sample_id is None else f"{sample_id}_{sample.name}"
    files = {
        "original": sample_folder(staging, sample_id) / f"{name}_原始输入{sample.image_path.suffix}",
        "background_component": sample_folder(staging, sample_id) / f"{name}_背景分量.tif",
        "target_component": sample_folder(staging, sample_id) / f"{name}_目标分量.tif",
        "target_response": sample_folder(staging, sample_id, "最终目标响应图") / f"{name}_最终目标响应.tif",
    }
    (staging / files["original"]).write_bytes(sample.source_bytes)
    write_component(staging / files["background_component"], background)
    write_component(staging / files["target_component"], target)
    shutil.copyfile(staging / files["target_component"], staging / files["target_response"])
    for role, pixels in (("original", sample.original), ("background_component", background), ("target_component", target)):
        path = files[role]
        if path.suffix.lower() in TIFF_SUFFIXES:
            write_tiff_preview(staging / preview_path(path), pixels)
    shutil.copyfile(staging / preview_path(files["target_component"]), staging / preview_path(files["target_response"]))
    summary = {
        "input_shape": image.shape, "input_dtype": str(image.dtype), "input_sha256": sample.inputs["settings"]["sha256"],
        "patch_matrix_shape": grid.matrix_shape, "covered_shape": grid.covered_shape,
        "input_scale_transform": {"offset": result.offset, "scale": result.scale},
        "step_size": 0.5, "mu_floor": result.mu_floor, "apg_seconds": result.apg_seconds,
        "stop_reason": result.stop_reason, "apg_trace": result.trace,
        "components": {
            "background": {"min": float(background.min()), "max": float(background.max())},
            "target": {"min": float(target.min()), "max": float(target.max()), "nonzero": int(np.count_nonzero(target))},
        },
        "evaluation": evaluation, "numpy_version": np.__version__, "opencv_version": cv2.__version__,
    }
    return ImageResult(sample.inputs, {**method_parameters, **sample.solver_parameters}, files, summary)


def _experiment_config(
    experiment_id: str, method: dict, output: Path, results: dict[str, ImageResult],
) -> dict:
    first = next(iter(results.values()))
    output_settings = {
        "directory": project_path(output),
        "intermediates": [],
        "previews": [
            project_path(output / preview_path(path))
            for result in results.values()
            for path in result.files.values()
            if path.suffix.lower() in TIFF_SUFFIXES
        ],
    }
    method_settings = {"directory": project_path(METHOD_DIR), "version": method["method_version"],
                       "entry_point": "AlgorithmLibrary.IPI.run"}
    if len(results) == 1:
        inputs = first.inputs.copy()
        inputs["images"] = inputs.pop("image")
        method_settings["parameters"] = first.parameters
        evaluation_settings = first.summary["evaluation"].get("settings")
        output_settings.update({
            key: project_path(output / path) for key, path in first.files.items()
        })
    else:
        inputs = {"samples": [{"sample_id": sample_id, **result.inputs} for sample_id, result in results.items()]}
        output_settings["samples"] = {
            sample_id: {role: project_path(output / path) for role, path in result.files.items()}
            for sample_id, result in results.items()
        }
        parameters = method["parameters"].copy()
        if parameters["lambda_weight"] is None:
            del parameters["lambda_weight"]
            method_settings["sample_parameters"] = {
                sample_id: {"lambda_weight": result.parameters["lambda_weight"]}
                for sample_id, result in results.items()
            }
        method_settings["parameters"] = parameters
        evaluated = {
            sample_id: result.summary["evaluation"]["settings"]
            for sample_id, result in results.items() if result.summary["evaluation"]["status"] == "evaluated"
        }
        evaluation_settings = {"samples": evaluated} if evaluated else None

    return {
        "experiment_id": experiment_id,
        "method": method_settings,
        "inputs": inputs,
        "output": output_settings,
        "replay": replay_manifest(METHOD_DIR.name),
        "evaluation": {
            "version": METRIC_VERSION if evaluation_settings else None,
            "metrics": [{"name": name, "version": METRIC_VERSION} for name in ("SCRG", "BSF")]
            if evaluation_settings else [],
            "settings": {"detection": None, "matching": None, "image_processing": evaluation_settings, "runtime": None},
        },
    }


def _evaluated_rois(evaluation: dict) -> list[dict]:
    if evaluation["values"] is None:
        return []
    return evaluation.get("per_roi") or [
        {"roi_index": evaluation["settings"]["roi_index"], "values": evaluation["values"]},
    ]


def run(
    experiment_id: str,
    sample_directory: Path | None = None,
    roi_path: Path | None = None,
    roi_index: int | None = None,
    *,
    image_file: Path | None = None,
    samples: Sequence[SampleInput] | None = None,
    purpose: str = "复现分解",
    question: str | None = None,
    report_dataset: str | None = None,
    report_setting: str | None = None,
    boundary_mode: str | None = None,
) -> Path:
    if not re.fullmatch(r"EXP_\d{4}", experiment_id):
        raise ValueError("实验编号格式为 EXP_0001。")
    for label in (report_dataset, report_setting):
        if label is not None and (not label.strip() or re.search(r'[<>:"/\\|?*\x00-\x1f]', label)):
            raise ValueError("报告的数据集短名和设置须为非空文字，且不能包含文件名禁用字符。")
    output = ROOT / "输出与评价" / "IPI" / experiment_id
    config_path = ROOT / "实验管理" / f"IPI_{experiment_id}.yaml"
    if config_path.exists() or output.exists() or any(output.parent.glob(f"{experiment_id}_*")):
        raise FileExistsError(f"实验 {experiment_id} 已占用，请使用新编号。")

    method = json.loads((METHOD_DIR / "method.yaml").read_text(encoding="utf-8-sig"))
    method["parameters"].setdefault("boundary_mode", "edge")
    if boundary_mode is not None:
        method["parameters"]["boundary_mode"] = boundary_mode
    parameters = method["parameters"]
    if samples is None:
        if image_file is not None and sample_directory is not None:
            raise ValueError("请用 samples 同时传入图像文件和合成样本目录。")
        path = image_file if image_file is not None else sample_directory or Path(method["sample_directory"])
        samples = [SampleInput(path, is_sample_directory=image_file is None, roi_path=roi_path, roi_index=roi_index)]
    elif not samples or any(value is not None for value in (sample_directory, image_file, roi_path, roi_index)):
        raise ValueError("请传入非空的 samples，并在其中指定各图输入和标注。")
    sources = [replace(source, path=(ROOT / source.path).resolve()) for source in samples]
    batch = len(sources) > 1
    if batch:
        print(f"正在检查 {len(sources)} 个实验输入。", flush=True)
        errors = []
        seen = set()
        for index, source in enumerate(sources, start=1):
            path = project_path(source.path) if source.path.is_relative_to(ROOT) else str(source.path)
            label = f"样本 {index:03d}（{path}）"
            if source.path in seen:
                errors.append(f"- {label} 重复选择了同一路径，请移除重复输入。")
                continue
            seen.add(source.path)
            try:
                _prepare_sample(source, parameters)
            except (OSError, KeyError, TypeError, ValueError, cv2.error) as error:
                errors.append(f"- {label} {error}")
        if errors:
            raise ValueError("\n".join(["整组输入检查未通过。", *errors]))
        print(f"{len(sources)} 个实验输入均通过检查。", flush=True)

    parent = question_folder(ROOT, question)
    staging = (parent / f".{experiment_id}-{uuid4().hex}").resolve()
    if staging.parent != parent.resolve():
        raise ValueError("暂存目录须位于 IPI 输出目录内。")
    staging.mkdir(parents=True)
    try:
        results = {}
        for index, source in enumerate(sources, start=1):
            sample_id = f"{index:03d}"
            if batch:
                print(f"[{index}/{len(sources)}] {source.path}", flush=True)
            try:
                results[sample_id] = _run_image(source, parameters, staging, sample_id if batch else None)
            except (OSError, KeyError, TypeError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
                if not batch:
                    raise
                raise ValueError(f"样本 {sample_id}（{source.path}）处理失败。{error}") from error

        datasets = {Path(result.inputs["dataset"]) for result in results.values()}
        default_dataset = next(iter(datasets)).name if len(datasets) == 1 else "混合数据集"
        sample_short_name = f"{report_dataset or default_dataset}_{len(results)}张"
        output = archive_path(output, purpose, sample_short_name, question)
        config = _experiment_config(experiment_id, method, output, results)
        if batch:
            summary = {
                "sample_count": len(results),
                "samples": [{"sample_id": sample_id, **result.summary} for sample_id, result in results.items()],
            }
        else:
            first = next(iter(results.values()))
            summary = first.summary
        name_parts = [experiment_id, (report_dataset or default_dataset).strip(), f"{len(results)}张"]
        if report_setting is not None:
            name_parts.append(report_setting.strip())
        report_name = "_".join(name_parts) + ".md"
        config["output"]["report"] = project_path(output / report_name)
        (staging / "run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

        config.update(purpose=purpose, sample_short_name=sample_short_name)
        if (staging / "run.json").is_file():
            config["output"]["numerical_record"] = (output / "run.json").relative_to(ROOT).as_posix()
        assessed = [_evaluated_rois(r.summary["evaluation"]) for r in results.values()]
        scores = [row["values"]["scrg"] for rows in assessed for row in rows]
        valid = [value for value in scores if value is not None]
        finding = f"{sum(bool(rows) for rows in assessed)}/{len(results)} 张图有标注框评价"
        if valid:
            finding += f"，其中 {sum(value > 1 for value in valid)}/{len(valid)} 个有效 SCRG 大于 1，范围为 {min(valid):.4g} 至 {max(valid):.4g}。"
        else:
            finding += "；缺少可定义的 SCRG，局部区分度增益无法判断。"
        publish_brief(staging, staging / report_name, config, config_path,
                      summary=finding, confirmed=finding)
        file = config_path.open("x", encoding="utf-8")
        try:
            with file:
                file.write(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
            # Windows can briefly deny renaming a directory after its files were written.
            for attempt in range(4):
                try:
                    staging.rename(output)
                except PermissionError as error:
                    if attempt == 3 or getattr(error, "winerror", None) not in (5, 32, 33) or output.exists():
                        raise
                    sleep(0.05 * 2**attempt)
                else:
                    break
        except BaseException:
            config_path.unlink()
            raise
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    refresh_after_publish(ROOT)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--purpose", default="复现分解", help="本次实验目的，用于归档目录和摘要。")
    parser.add_argument("--question", help="已有研究问题短题，临时想法也可复用。省略时归入随手试验。")
    parser.add_argument("--experiment-id", default="EXP_0001")
    input_choice = parser.add_mutually_exclusive_group()
    input_choice.add_argument("--sample-directory", type=Path, nargs="+", action="extend", help="一个或多个合成样本目录。")
    input_choice.add_argument("--image", type=Path, nargs="+", action="extend", help="Public、Real、ichoose 或 ichoose_less 下的一张或多张图像。")
    input_choice.add_argument(
        "--sample", nargs="+", action="append", metavar="PATH",
        help="依次填图像文件或合成样本目录、可选 ROI JSON、可选框序号。多图时对每张图重复一次。",
    )
    parser.add_argument("--roi", type=Path, help="单图使用的矩形 ROI JSON。")
    parser.add_argument("--roi-index", type=int, help="多个矩形时选用的框序号，从 0 开始。")
    parser.add_argument("--report-dataset", help="报告名使用的数据集或子集短名。默认从输入推断。")
    parser.add_argument("--report-setting", help="设置对照时附在报告名末尾的实际设置，如 步长5。")
    parser.add_argument("--boundary-mode", choices=("edge", "legacy"), help="edge 贴边补窗，legacy 沿用原版。")
    args = parser.parse_args()
    report_options = {"purpose": args.purpose, "question": args.question, "report_dataset": args.report_dataset, "report_setting": args.report_setting,
                      "boundary_mode": args.boundary_mode}
    paths = args.image or args.sample_directory
    try:
        if args.sample:
            if args.roi is not None or args.roi_index is not None:
                parser.error("使用 --sample 时请把标注路径和框序号跟在对应图像后面。")
            samples = []
            for fields in args.sample:
                if len(fields) > 3:
                    parser.error("每个 --sample 接受一个输入路径、一个可选标注路径和一个可选框序号。")
                path = Path(fields[0])
                source = ROOT / path
                samples.append(SampleInput(
                    path, is_sample_directory=source.is_dir(),
                    roi_path=Path(fields[1]) if len(fields) >= 2 else None,
                    roi_index=int(fields[2]) if len(fields) == 3 else None,
                ))
            output = run(args.experiment_id, samples=samples, **report_options)
        elif paths:
            if len(paths) > 1 and (args.roi is not None or args.roi_index is not None):
                parser.error("多图各自的标注请使用 --sample 图像或目录 标注 [框序号] 逐组指定。")
            output = run(args.experiment_id, samples=[
                SampleInput(path, is_sample_directory=args.sample_directory is not None,
                            roi_path=args.roi, roi_index=args.roi_index)
                for path in paths
            ], **report_options)
        else:
            output = run(args.experiment_id, roi_path=args.roi, roi_index=args.roi_index, **report_options)
        print(output)
    except (OSError, ValueError, KeyError, TypeError, cv2.error, np.linalg.LinAlgError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
