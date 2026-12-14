"""对所选代表性输入逐图分解并归档 PC、OC 和实验报告。"""

from AlgorithmLibrary.Common.archive import (
    refresh_after_publish,
    archive_path, publish_brief, sample_folder,
)

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import shutil
from time import sleep
from uuid import uuid4

import cv2
import numpy as np

from AlgorithmLibrary.IPI.ipi import PatchGrid
from AlgorithmLibrary.IPI.run import (
    ROOT, TIFF_SUFFIXES,
    classify_image, matlab_grayscale, preview_path, project_path, read_input_image, write_component, write_tiff_preview,
)
from 实验管理.replay_manifest import replay_manifest

from .pca import decompose, validate_components


METHOD_DIR = Path(__file__).resolve().parent
IMAGE_SUFFIXES = TIFF_SUFFIXES | {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
OC_PREVIEW_QUANTILE = 0.995


@dataclass(frozen=True)
class Sample:
    sample_id: str
    path: Path
    dataset: Path
    name: str
    grid: PatchGrid
    dtype: str
    settings: dict[str, object]

    @property
    def label(self) -> str:
        return f"{self.sample_id} · {self.name}"


@dataclass(frozen=True)
class SampleResult:
    sample: Sample
    files: dict[str, Path]
    previews: dict[str, Path]
    summary: dict


def _prepare_samples(directory: Path, parameters: dict) -> list[Sample]:
    directory = directory.resolve()
    if not directory.is_relative_to(ROOT) or not directory.is_dir():
        raise ValueError("输入目录须为项目内已存在的目录。")
    metadata_paths = set(directory.rglob("metadata.json"))
    synthetic_dirs = {path.parent for path in metadata_paths}
    image_paths = {
        path for path in directory.rglob("*")
        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
        and path.parent not in synthetic_dirs and not path.stem.endswith(("_预览", "_目标掩膜"))
        and not {"annotations", "masks"}.intersection(part.casefold() for part in path.relative_to(directory).parts[:-1])
    }
    sources = sorted(metadata_paths | image_paths)
    if not sources:
        raise ValueError(f"{project_path(directory)} 中没有找到输入图像。")

    samples, errors = [], []
    for index, source in enumerate(sources, start=1):
        try:
            if not source.resolve().is_relative_to(directory):
                raise ValueError("输入文件须在所选输入目录对应的样本集内。")
            metadata = None
            path = source
            if source in metadata_paths:
                metadata_bytes = source.read_bytes()
                metadata = json.loads(metadata_bytes.decode("utf-8-sig"))
                path = (source.parent / metadata["files"]["D"]).resolve()
                if path.parent != source.parent or path.suffix.lower() not in TIFF_SUFFIXES:
                    raise ValueError("合成混合图 D 须为样本目录内的 TIFF。")
            data = path.read_bytes()
            original = read_input_image(data)
            image = matlab_grayscale(original)
            settings = {"sha256": hashlib.sha256(data).hexdigest(), "grayscale": "as stored",
                        "image_shape": list(original.shape), "image_dtype": str(original.dtype)}
            if original.ndim == 3:
                settings["grayscale"] = "MATLAB rgb2gray" if original.shape[2] == 3 else (
                    "MATLAB rgb2gray after removing fully opaque alpha"
                )
            if metadata is not None:
                info = metadata["image"]
                if (data[:4] not in (b"II*\x00", b"MM\x00*") or info["format"] != "TIFF" or info["channels"] != 1
                        or original.ndim != 2
                        or image.shape != (info["height"], info["width"]) or image.dtype != np.dtype(info["dtype"])):
                    raise ValueError("合成混合图 D 须为与生成记录尺寸及类型一致的单通道图像。")
                settings["metadata"] = project_path(source)
                settings["metadata_sha256"] = hashlib.sha256(metadata_bytes).hexdigest()
            grid = PatchGrid(image.shape, *(parameters[key] for key in ("patch_height", "patch_width", "y_step", "x_step")),
                             parameters.get("boundary_mode", "legacy"))
            validate_components(grid, parameters["n_components"])
            _, dataset = classify_image(path, ROOT)
            if metadata is not None:
                dataset = source.parent.parent
            name = f"{dataset.name}/{path.parent.name if metadata is not None else path.stem}"
            samples.append(Sample(f"{index:03d}", path, dataset, name, grid, str(image.dtype), settings))
        except (OSError, KeyError, TypeError, ValueError, cv2.error) as error:
            errors.append(f"- {project_path(source)} · {error}")
    if errors:
        raise ValueError("\n".join(["整组输入检查未通过。", *errors]))
    return samples


def _component_preview(path: Path, image: np.ndarray, covered_shape: tuple[int, int],
                       limits: tuple[float, float], constant_gray: int) -> None:
    height, width = covered_shape
    low, high = limits
    pixels = np.zeros(image.shape, dtype=np.uint8)
    view = pixels[:height, :width]
    if high > low:
        scaled = (np.clip(image[:height, :width], low, high) - low) / (high - low)
        view[:] = np.rint(scaled * 255).astype(np.uint8)
    else:
        view.fill(constant_gray)
    ok, encoded = cv2.imencode(".png", pixels)
    if not ok:
        raise ValueError(f"无法编码 {path.name}。")
    path.write_bytes(encoded.tobytes())


def _process(sample: Sample, n_components: int, staging: Path) -> SampleResult:
    data = sample.path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sample.settings["sha256"]:
        raise ValueError("输入自检查后发生变化，请重新运行整组。")
    original = read_input_image(data)
    image = matlab_grayscale(original)
    result = decompose(image, sample.grid, n_components)

    files = {
        "original": sample_folder(staging, sample.sample_id) / f"{sample.sample_id}_{sample.path.name}",
        "pc": sample_folder(staging, sample.sample_id) / f"{sample.sample_id}_PC.tif",
        "oc": sample_folder(staging, sample.sample_id) / f"{sample.sample_id}_OC.tif",
    }
    previews = {role: preview_path(path) for role, path in files.items() if path.suffix.lower() in TIFF_SUFFIXES}
    (staging / files["original"]).write_bytes(data)
    if "original" in previews:
        write_tiff_preview(staging / previews["original"], original)

    height, width = sample.grid.covered_shape
    covered = np.s_[:height, :width]
    absolute_oc = np.abs(result.oc[covered])
    radius = float(np.quantile(absolute_oc, OC_PREVIEW_QUANTILE)) or float(absolute_oc.max())
    pc_limits = (0.0, 255.0) if image.dtype == np.uint8 else (float(image.min()), float(image.max()))
    preview_limits = {"pc": pc_limits, "oc": (-radius, radius)}
    components = {}
    for role, pixels, constant_gray in (("pc", result.pc, 0), ("oc", result.oc, 128)):
        write_component(staging / files[role], pixels)
        limits = preview_limits[role]
        _component_preview(staging / previews[role], pixels, sample.grid.covered_shape, limits, constant_gray)
        components[role] = {"min": float(pixels[covered].min()), "max": float(pixels[covered].max()), "preview_range": limits}

    ratios = result.explained_variance_ratio
    summary = {
        "sample_id": sample.sample_id, "name": sample.name, "input_sha256": sample.settings["sha256"],
        "input_shape": image.shape, "input_dtype": sample.dtype,
        "patch_matrix_shape": sample.grid.matrix_shape, "covered_shape": sample.grid.covered_shape,
        "k": n_components, "solver": result.solver, "explained_variance": result.explained_variance.tolist(),
        "explained_variance_ratio": ratios.tolist() if ratios is not None else None,
        "cumulative_explained_variance_ratio": float(ratios.sum()) if ratios is not None else None,
        "components": components,
    }
    return SampleResult(sample, files, previews, summary)


def _make_config(experiment_id: str, method: dict, output: Path, report_name: str,
                 results: list[SampleResult]) -> dict:
    inputs, files, previews = [], {}, []
    for result in results:
        sample = result.sample
        source_type, _ = classify_image(sample.path, ROOT)
        inputs.append({"sample_id": sample.sample_id, "source_type": source_type, "dataset": project_path(sample.dataset),
                       "image": project_path(sample.path), "annotations": None, "settings": sample.settings})
        files[sample.sample_id] = {role: project_path(output / path) for role, path in result.files.items()}
        previews.extend(project_path(output / path) for path in result.previews.values())
    input_config = {"samples": inputs}
    if len(inputs) == 1:
        input_config = inputs[0].copy()
        input_config.pop("sample_id")
        input_config["images"] = input_config.pop("image")
    return {
        "experiment_id": experiment_id,
        "method": {"directory": project_path(METHOD_DIR), "version": method["method_version"],
                   "entry_point": "AlgorithmLibrary.对matchMatrix的PCA.run",
                   "parameters": {**method["parameters"], "centering": "per patch position across samples",
                                  "reconstruction": "IPI overlap median", "oc_preview_abs_quantile": OC_PREVIEW_QUANTILE}},
        "inputs": input_config,
        "replay": replay_manifest(METHOD_DIR.name),
        "output": {"directory": project_path(output), "report": project_path(output / report_name),
                   "samples": files, "intermediates": [], "previews": previews},
        "evaluation": {"version": None, "metrics": [], "settings": None},
    }


def _publish(staging: Path, output: Path, config_path: Path, config: dict) -> None:
    config_text = json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    file = config_path.open("x", encoding="utf-8")
    try:
        with file:
            file.write(config_text)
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


def run(experiment_id: str, purpose: str = "观察PCA分量", *, question: str | None = None, input_directory: Path | None = None,
        boundary_mode: str | None = None) -> Path:
    if not re.fullmatch(r"EXP_\d{4}", experiment_id):
        raise ValueError("实验编号格式为 EXP_0001。")
    output = ROOT / "输出与评价" / METHOD_DIR.name / experiment_id
    config_path = ROOT / "实验管理" / f"{METHOD_DIR.name}_{experiment_id}.yaml"
    if config_path.exists() or output.exists() or any(output.parent.glob(f"{experiment_id}_*")):
        raise FileExistsError(f"实验 {experiment_id} 已占用，请使用新编号。")
    if not all(path.resolve().is_relative_to(ROOT) for path in (output.parent, config_path.parent)):
        raise ValueError("实验输出和配置须在项目目录内。")

    method = json.loads((METHOD_DIR / "method.yaml").read_text(encoding="utf-8-sig"))
    if boundary_mode is not None:
        method["parameters"]["boundary_mode"] = boundary_mode
    input_directory = (ROOT / (input_directory if input_directory is not None else method["input_directory"])).resolve()
    print(f"正在检查 {input_directory} 输入。", flush=True)
    samples = _prepare_samples(input_directory, method["parameters"])
    print(f"{len(samples)} 张图通过检查，将逐图拟合 PCA 并保存 PC 和 OC。", flush=True)
    report_name = f"{experiment_id}_{input_directory.name}_{len(samples)}张.md"
    sample_short_name = f"{input_directory.name}_{len(samples)}张"
    output = archive_path(output, purpose, sample_short_name, question)
    output.parent.mkdir(parents=True, exist_ok=True)

    staging = (output.parent / f".{experiment_id}-{uuid4().hex}").resolve()
    if staging.parent != output.parent.resolve():
        raise ValueError("暂存目录须位于方案输出目录内。")
    staging.mkdir(parents=True)
    try:
        results = []
        for index, sample in enumerate(samples, start=1):
            rows, columns = sample.grid.matrix_shape
            print(f"[{index}/{len(samples)}] {sample.label} · Patch Matrix {rows}×{columns}", flush=True)
            try:
                results.append(_process(sample, method["parameters"]["n_components"], staging))
            except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
                raise ValueError(f"样本 {sample.label} 处理失败。{error}") from error
        summary = {"sample_count": len(results), "numpy_version": np.__version__, "opencv_version": cv2.__version__,
                   "samples": [result.summary for result in results]}
        (staging / "run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        config = _make_config(experiment_id, method, output, report_name, results)
        config.update(purpose=purpose, sample_short_name=sample_short_name)
        if (staging / "run.json").is_file():
            config["output"]["numerical_record"] = (output / "run.json").relative_to(ROOT).as_posix()
        ratios = [r.summary["cumulative_explained_variance_ratio"] for r in results
                  if r.summary["cumulative_explained_variance_ratio"] is not None]
        finding = (f"{len(ratios)} 张图的累计解释方差为 {min(ratios):.2%} 至 {max(ratios):.2%}。"
                   if ratios else "本次所有输入的累计解释方差均未定义。")
        publish_brief(staging, staging / report_name, config, config_path,
                      summary=finding,
                      confirmed=finding, kind="quick")
        _publish(staging, output, config_path, config)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    refresh_after_publish(ROOT)
    return output / report_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--purpose", default="观察PCA分量", help="本次实验目的，用于归档目录和摘要。")
    parser.add_argument("--question", help="已有研究问题短题，临时想法也可复用。省略时归入随手试验。")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--input-directory", type=Path, help="项目内待处理目录。省略时使用方案默认样本。")
    parser.add_argument("--boundary-mode", choices=("edge", "legacy"), help="edge 贴边补窗，legacy 沿用原版。")
    args = parser.parse_args()
    try:
        report = run(args.experiment_id, args.purpose, question=args.question, input_directory=args.input_directory, boundary_mode=args.boundary_mode)
    except (OSError, KeyError, TypeError, ValueError, MemoryError) as error:
        parser.exit(1, f"{error}\n")
    print(f"报告已保存到 {project_path(report)}", flush=True)


if __name__ == "__main__":
    main()
