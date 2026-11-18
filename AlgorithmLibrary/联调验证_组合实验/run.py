"""在同一个实验中对一个或多个合成 TIFF 样本执行直通验证。"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
from time import sleep
from uuid import uuid4

import cv2
import numpy as np


METHOD_DIR = Path(__file__).resolve().parent
ROOT = METHOD_DIR.parents[1]
REPORT_TEMPLATE = ROOT / "输出与评价" / "报告模板" / "EXPERIMENT_REPORT.template.md"
BATCH_REPORT_TEMPLATE = REPORT_TEMPLATE.with_name("BATCH_EXPERIMENT_REPORT.template.md")
IMAGE_DIRECTORIES = ("原始输入图像", "中间处理图", "分量图", "最终目标响应图", "最终检测定位图")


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


def _run_sample(sample: Path, staging: Path, sample_id: str | None) -> ImageResult:
    metadata_path = sample / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    if (metadata["dataset_name"], metadata["image_id"]) != (sample.parent.name, sample.name):
        raise ValueError("生成记录的数据集或样本编号与目录不一致。")
    image_info = metadata["image"]
    shape = (image_info["height"], image_info["width"])
    dtype = np.dtype(image_info["dtype"])
    if image_info["format"] != "TIFF" or image_info["channels"] != 1:
        raise ValueError("生成记录须声明单通道 TIFF。")

    files = {key: sample / metadata["files"][key] for key in "BTND"}
    content = {key: path.read_bytes() for key, path in files.items()}
    components = {key: decode_tiff(data) for key, data in content.items()}
    for key, image in components.items():
        if image.shape != shape or image.dtype != dtype:
            raise ValueError(f"{files[key].name} 的尺寸或数值类型与生成记录不一致。")
    background, target, noise, mixed = (components[key].astype(np.float64) for key in "BTND")
    error = np.abs((background + target + noise) - mixed)
    # Compare in float64 against a rounding bound in the stored precision.
    epsilon = np.finfo(dtype).eps if dtype.kind == "f" else 0
    tolerance = epsilon * (np.abs(background) + np.abs(target) + np.abs(noise) + np.abs(mixed))
    if np.any(error > tolerance):
        raise ValueError("B + T + N 与 D 的差异超出存储精度的舍入范围。")

    original = components["D"]
    processed = original.copy()
    ok, encoded = cv2.imencode(".tif", processed)
    if not ok:
        raise ValueError("直通图像 TIFF 编码失败。")
    tiff_bytes = encoded.tobytes()
    decoded = decode_tiff(tiff_bytes)
    if decoded.dtype != original.dtype or not np.array_equal(decoded, original):
        raise ValueError("直通图像的 TIFF 往返检查失败。")

    name = sample.name if sample_id is None else f"{sample_id}_{sample.name}"
    original_file = Path(IMAGE_DIRECTORIES[0]) / f"{name}_原始输入.tif"
    processed_file = Path(IMAGE_DIRECTORIES[1]) / f"{name}_Identity.tif"
    (staging / original_file).write_bytes(content["D"])
    (staging / processed_file).write_bytes(tiff_bytes)
    inputs = {
        "source_type": "Synthetic",
        "dataset": sample.parent.relative_to(ROOT).as_posix(),
        "image": files["D"].relative_to(ROOT).as_posix(),
        "annotations": sample.relative_to(ROOT).as_posix(),
        "settings": {
            "metadata": metadata_path.relative_to(ROOT).as_posix(),
            "components": {key: path.relative_to(ROOT).as_posix() for key, path in files.items()},
        },
    }
    return ImageResult(inputs, original_file, processed_file, shape, dtype, float(error.max()), float(np.sqrt(np.mean(error**2))))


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
        "visuals": f"- [原图](<{result.original_file.as_posix()}>)按字节复制。\n"
                   f"- [直通结果](<{result.processed_file.as_posix()}>)按原数值类型编码。",
    }


def _batch_report(results: dict[str, ImageResult]) -> dict[str, str]:
    sample_rows, check_rows, image_rows = [], [], []
    for sample_id, result in results.items():
        height, width = result.shape
        sample_rows.append(
            f"| {sample_id} | `{result.inputs['image']}` | {width}×{height} `{result.dtype}` | "
            f"`{result.inputs['settings']['metadata']}` |"
        )
        check_rows.append(f"| {sample_id} | {result.max_error:.9g} | {result.rmse:.9g} | 0 |")
        image_rows.append(
            f"| {sample_id} | [原图](<{result.original_file.as_posix()}>) · [直通结果](<{result.processed_file.as_posix()}>) |"
        )
    return {
        "conditions": f"- 共处理 {len(results)} 张合成图像，逐张检验分量加和、直通后的像素值与存储类型。",
        "samples": "\n".join([
            "| 样本 | 输入路径 | 尺寸及类型 | 标注与逐图设置 |", "| --- | --- | --- | --- |", *sample_rows,
        ]),
        "results": "\n".join([
            f"{len(results)}/{len(results)} 张图均通过生成记录校验、分量加和及直通 TIFF 往返检查。", "",
            "| 样本 | 分量加和最大绝对误差 | 分量加和 RMSE | 直通往返最大绝对误差 |",
            "| --- | --- | --- | --- |", *check_rows,
        ]),
        "visuals": "\n".join(["| 样本 | 图像产物 |", "| --- | --- |", *image_rows]),
    }


def run(
    experiment_id: str,
    sample_directory: Path | None = None,
    *,
    sample_directories: Sequence[Path] | None = None,
) -> Path:
    if not re.fullmatch(r"EXP_\d{4}", experiment_id):
        raise ValueError("实验编号格式为 EXP_0001。")
    method = json.loads((METHOD_DIR / "method.yaml").read_text(encoding="utf-8-sig"))
    output = ROOT / "输出与评价" / METHOD_DIR.name / experiment_id
    config_path = ROOT / "实验管理" / f"{METHOD_DIR.name}_{experiment_id}.yaml"
    if output.exists() or config_path.exists():
        raise FileExistsError(f"实验 {experiment_id} 已占用，请使用新编号。")
    if sample_directories is None:
        sample_directories = [sample_directory if sample_directory is not None else Path(method["sample_directory"])]
    elif not sample_directories or sample_directory is not None:
        raise ValueError("请通过 sample_directories 传入非空的样本目录列表。")
    samples = [(ROOT / path).resolve() for path in sample_directories]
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
            "parameters": method["parameters"],
        },
        "evaluation": {
            "version": None,
            "metrics": [],
            "settings": dict.fromkeys(("detection", "matching", "image_processing", "runtime")),
        },
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = (output.parent / f".{experiment_id}-{uuid4().hex}").resolve()
    if staging.parent != output.parent.resolve():
        raise ValueError("暂存目录须位于方案输出目录内。")
    staging.mkdir()
    try:
        for name in IMAGE_DIRECTORIES:
            (staging / name).mkdir()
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

        config["output"] = {
            "directory": output.relative_to(ROOT).as_posix(),
            "intermediates": [(output / result.processed_file).relative_to(ROOT).as_posix() for result in results.values()],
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
        (staging / "EXPERIMENT_REPORT.md").write_text("\n\n".join(report_parts) + "\n", encoding="utf-8")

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
    parser.add_argument("--experiment-id", default="EXP_0001")
    parser.add_argument("--sample-directory", type=Path, nargs="+", action="extend", help="一个或多个合成样本目录。")
    args = parser.parse_args()
    try:
        print(run(args.experiment_id, sample_directories=args.sample_directory))
    except (OSError, ValueError, KeyError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
