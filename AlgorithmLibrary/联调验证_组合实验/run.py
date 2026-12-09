"""在同一个实验中对一个或多个合成 TIFF 样本执行直通验证。"""

from AlgorithmLibrary.Common.archive import archive_path, publish_brief, sample_folder, validate_outputs

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from time import sleep
from uuid import uuid4

import cv2
import numpy as np

from 实验管理.replay_manifest import replay_manifest


METHOD_DIR = Path(__file__).resolve().parent
ROOT = METHOD_DIR.parents[1]
REPORT_TEMPLATE = ROOT / "输出与评价" / "报告模板" / "EXPERIMENT_REPORT.template.md"
BATCH_REPORT_TEMPLATE = REPORT_TEMPLATE.with_name("BATCH_EXPERIMENT_REPORT.template.md")
PREVIEW_NOTE = "PNG 预览保留 8 位图像像素，其他类型按原图最小值到最大值线性映射为 8 位。"


@dataclass(frozen=True)
class ImageResult:
    inputs: dict
    original_file: Path
    processed_file: Path
    shape: tuple[int, int]
    dtype: np.dtype
    max_error: float
    rmse: float


def decode_tiff(content: bytes) -> np.ndarray:
    if content[:4] not in (b"II*\x00", b"MM\x00*"):
        raise ValueError("需要 TIFF 图像。")
    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 2 or not image.size or not np.isfinite(image).all():
        raise ValueError("需要非空、数值有限的单通道 TIFF。")
    return image


def identity_image(image: np.ndarray) -> np.ndarray:
    return image.copy()


def validate_composition(components: dict[str, np.ndarray]) -> tuple[float, float]:
    reference = components["D"]
    dtype = reference.dtype
    if any(image.shape != reference.shape or image.dtype != dtype for image in components.values()):
        raise ValueError("B、T、N、D 须使用相同尺寸和数值类型。")
    background, target, noise, mixed = (components[key].astype(np.float64) for key in "BTND")
    error = np.abs((background + target + noise) - mixed)
    epsilon = np.finfo(dtype).eps if dtype.kind == "f" else 0
    tolerance = epsilon * (np.abs(background) + np.abs(target) + np.abs(noise) + np.abs(mixed))
    if np.any(error > tolerance):
        raise ValueError("B + T + N 与 D 的差异超出存储精度的舍入范围。")
    return float(error.max()), float(np.sqrt(np.mean(error**2)))


def _preview_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_预览.png")


def _image_links(label: str, path: Path) -> str:
    return f"[{label}](<{path.as_posix()}>)（[PNG](<{_preview_path(path).as_posix()}>)）"


def _run_sample(sample: Path, staging: Path, sample_id: str | None) -> ImageResult:
    metadata_path = sample / "metadata.json"
    metadata_bytes = metadata_path.read_bytes()
    metadata = json.loads(metadata_bytes.decode("utf-8-sig"))
    if (metadata["dataset_name"], metadata["image_id"]) != (sample.parent.name, sample.name):
        raise ValueError("生成记录的数据集或样本编号与目录不一致。")
    image_info = metadata["image"]
    shape = (image_info["height"], image_info["width"])
    dtype = np.dtype(image_info["dtype"])
    if image_info["format"] != "TIFF" or image_info["channels"] != 1:
        raise ValueError("生成记录须声明单通道 TIFF。")

    files = {key: (sample / metadata["files"][key]).resolve() for key in "BTND"}
    if any(path.parent != sample for path in files.values()):
        raise ValueError("B、T、N、D 须为合成样本目录内的图像。")
    content = {key: path.read_bytes() for key, path in files.items()}
    components = {key: decode_tiff(data) for key, data in content.items()}
    for key, image in components.items():
        if image.shape != shape or image.dtype != dtype:
            raise ValueError(f"{files[key].name} 的尺寸或数值类型与生成记录不一致。")
    max_error, rmse = validate_composition(components)

    original = components["D"]
    processed = identity_image(original)
    ok, encoded = cv2.imencode(".tif", processed)
    if not ok:
        raise ValueError("直通图像 TIFF 编码失败。")
    tiff_bytes = encoded.tobytes()
    decoded = decode_tiff(tiff_bytes)
    if decoded.dtype != original.dtype or not np.array_equal(decoded, original):
        raise ValueError("直通图像的 TIFF 往返检查失败。")

    name = sample.name if sample_id is None else f"{sample_id}_{sample.name}"
    original_file = sample_folder(staging, sample_id) / f"{name}_原始输入.tif"
    processed_file = sample_folder(staging, sample_id, "中间处理图") / f"{name}_Identity.tif"
    (staging / original_file).write_bytes(content["D"])
    (staging / processed_file).write_bytes(tiff_bytes)
    pixels = original if original.dtype == np.uint8 else cv2.normalize(
        original, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U,
    )
    ok, encoded = cv2.imencode(".png", pixels)
    if not ok:
        raise ValueError("直通图像 PNG 预览编码失败。")
    preview_bytes = encoded.tobytes()
    for path in (original_file, processed_file):
        (staging / _preview_path(path)).write_bytes(preview_bytes)
    inputs = {
        "source_type": "ichoose" if sample.is_relative_to(ROOT / "输入图像" / "ichoose") else "Synthetic",
        "dataset": sample.parent.relative_to(ROOT).as_posix(),
        "image": files["D"].relative_to(ROOT).as_posix(),
        "annotations": sample.relative_to(ROOT).as_posix(),
        "settings": {
            "metadata": metadata_path.relative_to(ROOT).as_posix(),
            "metadata_sha256": sha256(metadata_bytes).hexdigest(),
            "components": {key: path.relative_to(ROOT).as_posix() for key, path in files.items()},
            "component_sha256": {key: sha256(data).hexdigest() for key, data in content.items()},
            "sha256": sha256(content["D"]).hexdigest(),
        },
    }
    return ImageResult(inputs, original_file, processed_file, shape, dtype, max_error, rmse)


def _single_report(result: ImageResult) -> dict[str, str]:
    height, width = result.shape
    return {
        "conditions": f"""- 输入 `{result.inputs['image']}`。研究问题为直通图能否保留原始像素值与数值类型。
- 根据生成记录定位 B、T、N 和 D。方案直接复制 D 的像素，按原类型保存为 TIFF。""",
        "results": f"""| 检查项 | 结果 |
| --- | --- |
| 样本编号、分量文件、尺寸和数值类型 | 与生成记录一致。四张 TIFF 均为 {width}×{height} 单通道 {result.dtype} |
| B + T + N 与 D | 最大绝对误差 {result.max_error:.9g}，RMSE {result.rmse:.9g}。全部像素在存储精度的舍入范围内 |
| 直通 TIFF 往返 | 尺寸及类型一致，逐像素最大绝对误差为 0 |""",
        "visuals": f"- {_image_links('原图', result.original_file)}按字节复制。\n"
                   f"- {_image_links('直通结果', result.processed_file)}按原数值类型编码。\n"
                   f"- {PREVIEW_NOTE}",
    }


def _batch_report(results: dict[str, ImageResult]) -> dict[str, str]:
    sample_rows, check_rows, image_rows = [], [], []
    for sample_id, result in results.items():
        height, width = result.shape
        dataset_name = Path(result.inputs["dataset"]).name
        sample_name = Path(result.inputs["annotations"]).name
        sample_label = f"{sample_id} · `{dataset_name}_{sample_name}`"
        sample_rows.append(
            f"| {sample_label} | `{result.inputs['image']}` | {width}×{height} `{result.dtype}` | "
            f"`{result.inputs['settings']['metadata']}` |"
        )
        check_rows.append(f"| {sample_label} | {result.max_error:.9g} | {result.rmse:.9g} | 0 |")
        image_rows.append(
            f"| {sample_label} | {_image_links('原图', result.original_file)} · "
            f"{_image_links('直通结果', result.processed_file)} |"
        )
    return {
        "conditions": f"- 共处理 {len(results)} 张合成图像，逐张检验分量加和、直通后的像素值与存储类型。",
        "samples": "\n".join([
            "| 样本编号与短名 | 输入路径 | 尺寸及类型 | 标注与逐图设置 |", "| --- | --- | --- | --- |", *sample_rows,
        ]),
        "results": "\n".join([
            f"{len(results)}/{len(results)} 张图均通过生成记录校验、分量加和及直通 TIFF 往返检查。", "",
            "| 样本编号与短名 | 分量加和最大绝对误差 | 分量加和 RMSE | 直通往返最大绝对误差 |",
            "| --- | --- | --- | --- |", *check_rows,
        ]),
        "visuals": "\n".join(["| 样本编号与短名 | 图像产物 |", "| --- | --- |", *image_rows, "", PREVIEW_NOTE]),
    }


def run(
    experiment_id: str,
    sample_directory: Path | None = None,
    *,
    sample_directories: Sequence[Path] | None = None,
    purpose: str = "直通验证",
    report_dataset: str | None = None,
    report_setting: str | None = None,
) -> Path:
    if not re.fullmatch(r"EXP_\d{4}", experiment_id):
        raise ValueError("实验编号格式为 EXP_0001。")
    for label in (report_dataset, report_setting):
        if label is not None and (not label.strip() or re.search(r'[<>:"/\\|?*\x00-\x1f]', label)):
            raise ValueError("报告的数据集短名和设置须为非空文字，且不能包含文件名禁用字符。")
    method = json.loads((METHOD_DIR / "method.yaml").read_text(encoding="utf-8-sig"))
    output = ROOT / "输出与评价" / METHOD_DIR.name / experiment_id
    config_path = ROOT / "实验管理" / f"{METHOD_DIR.name}_{experiment_id}.yaml"
    if config_path.exists() or output.exists() or any(output.parent.glob(f"{experiment_id}_*")):
        raise FileExistsError(f"实验 {experiment_id} 已占用，请使用新编号。")
    if sample_directories is None:
        sample_directories = [sample_directory if sample_directory is not None else Path(method["sample_directory"])]
    elif not sample_directories or sample_directory is not None:
        raise ValueError("请通过 sample_directories 传入非空的样本目录列表。")
    samples = [(ROOT / path).resolve() for path in sample_directories]
    if any(not sample.is_relative_to(ROOT) for sample in samples):
        raise ValueError("样本目录须位于项目目录内。")
    if len(set(samples)) != len(samples):
        raise ValueError("同一实验重复选择了输入，请移除重复路径。")

    batch = len(samples) > 1
    template = BATCH_REPORT_TEMPLATE if batch else REPORT_TEMPLATE
    template_text = template.read_text(encoding="utf-8-sig")
    report_sections = re.findall(r"^(## .+?) <!-- report:([a-z_]+) -->[ \t]*$", template_text, re.MULTILINE)
    section_keys = [key for _, key in report_sections]
    required_sections = {"conditions", "results", "visuals"}
    if batch:
        required_sections.add("samples")
    if len(section_keys) != len(set(section_keys)) or not required_sections.issubset(section_keys):
        raise ValueError(f"{template.name} 的章节标记重复或缺失。应包含 {', '.join(sorted(required_sections))}。")

    config = {
        "experiment_id": experiment_id,
        "method": {
            "directory": METHOD_DIR.relative_to(ROOT).as_posix(),
            "version": method["method_version"],
            "entry_point": "AlgorithmLibrary.联调验证_组合实验.run",
            "parameters": method["parameters"],
        },
        "evaluation": {
            "version": None,
            "metrics": [],
            "settings": dict.fromkeys(("detection", "matching", "image_processing", "runtime")),
        },
        "replay": replay_manifest(METHOD_DIR.name),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = (output.parent / f".{experiment_id}-{uuid4().hex}").resolve()
    if staging.parent != output.parent.resolve():
        raise ValueError("暂存目录须位于方案输出目录内。")
    staging.mkdir()
    try:
        results = {}
        for index, sample in enumerate(samples, start=1):
            sample_id = f"{index:03d}"
            if batch:
                print(f"[{index}/{len(samples)}] {sample}", flush=True)
            try:
                results[sample_id] = _run_sample(sample, staging, sample_id if batch else None)
            except (OSError, KeyError, ValueError, cv2.error) as error:
                if not batch:
                    raise
                raise ValueError(f"样本 {sample_id}（{sample}）处理失败。{error}") from error

        datasets = {Path(result.inputs["dataset"]) for result in results.values()}
        default_dataset = next(iter(datasets)).name if len(datasets) == 1 else "混合数据集"
        sample_short_name = f"{report_dataset or default_dataset}_{len(results)}张"
        output = archive_path(output, purpose, sample_short_name)
        config["output"] = {
            "directory": output.relative_to(ROOT).as_posix(),
            "intermediates": [(output / result.processed_file).relative_to(ROOT).as_posix() for result in results.values()],
            "previews": [
                (output / _preview_path(path)).relative_to(ROOT).as_posix()
                for result in results.values()
                for path in (result.original_file, result.processed_file)
            ],
        }
        if batch:
            config["inputs"] = {"samples": [{"sample_id": sample_id, **result.inputs} for sample_id, result in results.items()]}
            config["output"]["samples"] = {
                sample_id: {
                    "original": (output / result.original_file).relative_to(ROOT).as_posix(),
                    "intermediate": (output / result.processed_file).relative_to(ROOT).as_posix(),
                }
                for sample_id, result in results.items()
            }
            report_content = _batch_report(results)
        else:
            first = next(iter(results.values()))
            inputs = first.inputs.copy()
            inputs["images"] = inputs.pop("image")
            config["inputs"] = inputs
            report_content = _single_report(first)
        report_content["conditions"] = (
            f"- {method['method_name']} v{method['method_version']}。 "
            f"[实验配置](<../../../{config_path.relative_to(ROOT).as_posix()}>)\n{report_content['conditions']}"
        )
        mode = "多图" if batch else "单图"
        report_parts = [f"# {METHOD_DIR.name} {experiment_id} {mode}实验报告", f"采用模板 [{template.name}](../../报告模板/{template.name})。"]
        report_parts.extend(f"{heading}\n\n{report_content[key]}" for heading, key in report_sections if key in report_content)
        name_parts = [experiment_id, (report_dataset or default_dataset).strip(), f"{len(results)}张"]
        if report_setting is not None:
            name_parts.append(report_setting.strip())
        report_name = "_".join(name_parts) + ".md"
        config["output"]["report"] = (output / report_name).relative_to(ROOT).as_posix()
        (staging / report_name).write_text("\n\n".join(report_parts) + "\n", encoding="utf-8")

        config.update(purpose=purpose, sample_short_name=sample_short_name)
        rows = [{"sample_id": sample_id, "input_sha256": result.inputs["settings"]["sha256"],
                 "input_shape": result.shape, "input_dtype": str(result.dtype),
                 "composition_max_abs_error": result.max_error, "composition_rmse": result.rmse}
                for sample_id, result in results.items()]
        record = {"samples": rows, "numpy_version": np.__version__, "opencv_version": cv2.__version__}
        (staging / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
        config["output"]["numerical_record"] = (output / "run.json").relative_to(ROOT).as_posix()
        validate_outputs(staging, config["output"])
        publish_brief(staging, staging / report_name, config, config_path,
                      summary=f"本次 {len(results)} 张合成图的直通结果均保留输入像素与类型。",
                      confirmed=f"直通 TIFF 往返像素误差为 0。分量加和的最大绝对误差为 {max(r.max_error for r in results.values()):.4g}。")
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
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--purpose", default="直通验证", help="本次实验目的，用于归档目录和摘要。")
    parser.add_argument("--experiment-id", default="EXP_0001")
    parser.add_argument("--sample-directory", type=Path, nargs="+", action="extend", help="一个或多个合成样本目录。")
    parser.add_argument("--report-dataset", help="报告名使用的数据集或子集短名。默认从输入推断。")
    parser.add_argument("--report-setting", help="设置对照时附在报告名末尾的实际设置。")
    args = parser.parse_args()
    try:
        print(run(args.experiment_id, sample_directories=args.sample_directory,
                  purpose=args.purpose, report_dataset=args.report_dataset, report_setting=args.report_setting))
    except (OSError, ValueError, KeyError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
