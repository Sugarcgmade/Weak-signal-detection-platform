"""对 ichoose_less 的已归档 PCA 重建图执行图像域 LRSD。"""

from AlgorithmLibrary.Common.archive import archive_path, publish_brief, sample_folder, validate_outputs

import argparse
from hashlib import sha256
import json
from math import sqrt
import os
from pathlib import Path
import re
from shutil import copyfile, rmtree
from time import perf_counter, sleep
from uuid import uuid4

import cv2
import numpy as np

from 评价体系.labelme_annotations import load_annotation
from 评价体系.scrg_bsf import evaluate_scrg_bsf, read_roi
from 实验管理.replay_manifest import replay_manifest

from .ipi import solve_apg
from .run import (
    BATCH_REPORT_TEMPLATE, METHOD_DIR, METRIC_VERSION,
    RING, ROOT, STOP_LABELS, matlab_grayscale, preview_path, project_path,
    read_input_image, write_component,
)


SUBSET = ROOT / "输入图像" / "ichoose_less"
PCA_CONFIG = ROOT / "实验管理" / "对matchMatrix的PCA_EXP_0001.yaml"
PCA_SAMPLES = {
    "001": "IPI 作者示例图 1",
    "007": "SIRST Misc_1",
    "011": "SIRST Misc_5",
    "015": "多弱光斑 · 提亮",
    "014": "多弱光斑 · 再提亮",
}
BRANCHES = ("OC", "PC")
MAX_ITERATIONS = 80
PREVIEW_QUANTILE = 0.995
ROLE_NAMES = ("original", "low_rank", "sparse", "target_response")
RESPONSE_LABELS = ("Sparse S from OC", "Sparse S from PC")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare_pairs(pca: dict) -> list[dict]:
    earlier_samples = {sample["sample_id"]: sample for sample in pca["inputs"]["samples"]}
    earlier_run = ROOT / pca["output"]["directory"] / "run.json"
    coverage = {sample["sample_id"]: tuple(sample["covered_shape"]) for sample in read_json(earlier_run)["samples"]}
    pairs, errors = [], []
    for pca_id, name in PCA_SAMPLES.items():
        try:
            earlier = earlier_samples[pca_id]
            relative_image = Path(earlier["image"]).relative_to(Path("输入图像") / "ichoose")
            raw_path = SUBSET / relative_image
            raw_bytes = raw_path.read_bytes()
            if sha256(raw_bytes).hexdigest() != earlier["settings"]["sha256"]:
                raise ValueError("原图校验值与前次 PCA 不匹配。")
            raw = matlab_grayscale(read_input_image(raw_bytes))
            height, width = coverage[pca_id]
            covered = np.s_[:height, :width]
            if not (4 <= height <= raw.shape[0] and 4 <= width <= raw.shape[1]):
                raise ValueError("PCA 覆盖区尺寸无效。")

            annotation_path = raw_path.with_suffix(".weaklight.json")
            if not annotation_path.is_file():
                annotation_path = raw_path.with_suffix(".json")
            annotation = load_annotation(annotation_path)
            boxes = [read_roi(annotation, *raw.shape, roi_index=index) for index in range(len(annotation["rois"]))]
            if not boxes or any(x1 > width or y1 > height for _, _, x1, y1 in boxes):
                raise ValueError("标注缺失或超出有效覆盖区。")

            inputs = []
            for branch in BRANCHES:
                path = ROOT / pca["output"]["samples"][pca_id][branch.lower()]
                source_bytes = path.read_bytes()
                pixels = read_input_image(source_bytes)
                if pixels.shape != raw.shape or pixels.dtype != np.float64:
                    raise ValueError(f"{branch} 需要同尺寸的 float64 TIFF。")
                inputs.append({"branch": branch, "path": path, "pixels": pixels,
                               "sha256": sha256(source_bytes).hexdigest()})
            if not np.allclose(inputs[0]["pixels"][covered] + inputs[1]["pixels"][covered], raw[covered], rtol=1e-12, atol=1e-12):
                raise ValueError("OC 与 PC 在有效区相加未还原原图。")
            pairs.append({"pca_id": pca_id, "name": name, "raw": raw, "raw_path": raw_path,
                          "annotation": annotation_path, "boxes": boxes, "shape": (height, width), "inputs": inputs})
        except (OSError, KeyError, TypeError, ValueError, cv2.error) as error:
            errors.append(f"- {pca_id} · {name}，{error}")
    if errors:
        raise ValueError("输入检查未通过。\n" + "\n".join(errors))
    return pairs


def write_png(path: Path, pixels: np.ndarray) -> None:
    ok, data = cv2.imencode(".png", pixels)
    if not ok:
        raise ValueError(f"无法编码 {path.name}。")
    path.write_bytes(data.tobytes())


def gray_preview(values: np.ndarray, lower: float, upper: float) -> np.ndarray:
    return np.rint(np.clip((values - lower) / (upper - lower), 0, 1) * 255).astype(np.uint8)


def target_crops(pair: dict, responses: list[np.ndarray], path: Path, *, response_labels: tuple[str, ...] = RESPONSE_LABELS) -> dict:
    height, width = pair["shape"]
    crops = []
    for x0, y0, x1, y1 in pair["boxes"]:
        side = min(max(x1 - x0, y1 - y0, 8) + 24, height, width)
        left = max(0, min((x0 + x1 - side) // 2, width - side))
        top = max(0, min((y0 + y1 - side) // 2, height - side))
        crops.append((left, top, left + side, top + side))
    values = np.concatenate([np.abs(image[t:b, l:r]).ravel() for image in responses for l, t, r, b in crops])
    limit = float(np.quantile(values, PREVIEW_QUANTILE) or values.max() or 1.0)
    raw = pair["raw"]
    raw_limits = (0.0, 255.0) if raw.dtype == np.uint8 else (float(raw.min()), float(raw.max()))
    titles = ("Original D", *response_labels)
    size, gutter, header = 168, 8, 30
    canvas_width = len(titles) * (size + gutter) + gutter
    canvas = np.full((header + len(crops) * (size + gutter), canvas_width), 34, dtype=np.uint8)
    canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    for col, (title, image) in enumerate(zip(titles, (raw, *responses), strict=True)):
        left = gutter + col * (size + gutter)
        cv2.putText(canvas, title, (left + 4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (238, 238, 238), 1, cv2.LINE_AA)
        lower, upper = raw_limits if col == 0 else (-limit, limit)
        for row, ((l, t, r, b), (x0, y0, x1, y1)) in enumerate(zip(crops, pair["boxes"], strict=True)):
            tile = gray_preview(image[t:b, l:r], lower, upper)
            tile = cv2.cvtColor(cv2.resize(tile, (size, size), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            scale = size / (r - l)
            cv2.rectangle(tile, (round((x0 - l) * scale) - 1, round((y0 - t) * scale) - 1),
                          (round((x1 - l) * scale), round((y1 - t) * scale)), (45, 200, 255), 1)
            cv2.putText(tile, str(row + 1), (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (45, 200, 255), 1, cv2.LINE_AA)
            top = header + row * (size + gutter)
            canvas[top:top + size, left:left + size] = tile
    write_png(path, canvas)
    return {"path": path.name, "bounds_xyxy": crops, "raw_display_range": raw_limits, "sparse_display_range": [-limit, limit]}


def write_response_sum(pair: dict, samples: list[dict], responses: list[np.ndarray], directory: Path) -> dict:
    oc, pc = samples
    sparse_oc, sparse_pc = responses
    if (oc["branch"], pc["branch"]) != BRANCHES or oc["pca_sample_id"] != pc["pca_sample_id"]:
        raise ValueError("相加需要同一张原图对应的 OC 和 PC 稀疏分量。")
    if sparse_oc.shape != sparse_pc.shape or sparse_oc.dtype != np.float64 or sparse_pc.dtype != np.float64:
        raise ValueError("相加需要同尺寸的 float64 稀疏分量。")
    sparse_sum = sparse_oc + sparse_pc
    sample_id = oc["sample_id"]
    files = {
        "sparse": sample_folder(directory, sample_id) / f"{sample_id}_OC加PC_稀疏S.tif",
        "target_response": sample_folder(directory, sample_id, "最终目标响应图") / f"{sample_id}_OC加PC_稀疏S.tif",
    }
    write_component(directory / files["sparse"], sparse_sum)
    height, width = pair["shape"]
    covered = np.s_[:height, :width]
    display_range = oc["display_range"]
    preview = np.zeros(sparse_sum.shape, dtype=np.uint8)
    preview[covered] = gray_preview(sparse_sum[covered], *display_range)
    write_png(directory / preview_path(files["sparse"]), preview)
    copyfile(directory / files["sparse"], directory / files["target_response"])
    copyfile(directory / preview_path(files["sparse"]), directory / preview_path(files["target_response"]))

    gallery = sample_folder(directory, sample_id, "最终目标响应图") / f"{sample_id}_OC_PC_相加对照.png"
    detail = target_crops(pair, [sparse_oc, sparse_pc, sparse_sum], directory / gallery,
                          response_labels=(*RESPONSE_LABELS, "S from OC + PC"))
    return {"operation": "image_space_signed_sum", "source_sample_ids": [sample_id, pc["sample_id"]],
            "source_responses": [item["output"]["target_response"] for item in samples],
            "output": {role: path.as_posix() for role, path in files.items()},
            "display_range": display_range, "detail": {**detail, "path": gallery.as_posix()}}


def solve_component(image: np.ndarray, covered_shape: tuple[int, int], parameters: dict, progress=None):
    """Solve the image-domain APG on a reconstructed PCA component."""
    height, width = covered_shape
    if image.ndim != 2 or not (4 <= height <= image.shape[0] and 4 <= width <= image.shape[1]):
        raise ValueError("PCA 覆盖区尺寸无效。")
    result = solve_apg(np.ascontiguousarray(image[:height, :width]), **parameters, progress=progress)
    for entry in result.trace:
        entry["relative_image_residual"] = entry.pop("relative_patch_residual")
    low_rank = np.zeros_like(image, dtype=np.float64)
    sparse = np.zeros_like(low_rank)
    low_rank[:height, :width] = result.background
    sparse[:height, :width] = result.target
    return low_rank, sparse, result


def component_roi_scores(observed: np.ndarray, sparse: np.ndarray, boxes: list, sample_id: str) -> list[dict]:
    height, width = observed.shape
    scores = []
    for x0, y0, x1, y1 in boxes:
        roi = {"image_id": sample_id, "image_width": width, "image_height": height,
               "roi": {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}}
        values = evaluate_scrg_bsf(observed, sparse, roi, **RING)
        target = sparse[y0:y1, x0:x1]
        scores.append({**values, "bounds_xyxy": [x0, y0, x1, y1], "sparse_min": float(target.min()),
                       "sparse_max": float(target.max()), "sparse_nonzero": int(np.count_nonzero(target))})
    return scores


def solve_pair(pair: dict, first_id: int, parameters: dict, staging: Path) -> tuple[list[dict], dict]:
    height, width = pair["shape"]
    covered = np.s_[:height, :width]
    actual_parameters = {**parameters, "lambda_weight": 1 / sqrt(max(pair["shape"]))}
    limit = max(float(np.quantile(np.abs(source["pixels"][covered]), PREVIEW_QUANTILE)) for source in pair["inputs"]) or 1.0
    results, responses = [], []
    for index, source in enumerate(pair["inputs"], first_id):
        branch = source["branch"]
        sample_id = f"{index:03d}"
        print(f"[{sample_id}/010] {pair['name']} · {branch} · {width}×{height}", flush=True)

        def progress(entry: dict) -> None:
            if entry["iteration"] == 1 or entry["iteration"] % 5 == 0:
                print(f"  迭代 {entry['iteration']:2} · 秩 {entry['rank']:4} · 相对残差 {entry['relative_patch_residual']:.3%}", flush=True)

        start = perf_counter()
        low_rank, sparse, result = solve_component(source["pixels"], pair["shape"], actual_parameters, progress)
        elapsed = perf_counter() - start
        last = result.trace[-1]
        print(f"  {STOP_LABELS[result.stop_reason]} · {last['iteration']} 次 · {elapsed:.1f} 秒", flush=True)

        responses.append(sparse)
        paths = dict(zip(ROLE_NAMES, (
            sample_folder(staging, sample_id) / f"{sample_id}_{branch}_PCA输入.tif",
            sample_folder(staging, sample_id) / f"{sample_id}_{branch}_低秩L.tif",
            sample_folder(staging, sample_id) / f"{sample_id}_{branch}_稀疏S.tif",
            sample_folder(staging, sample_id, "最终目标响应图") / f"{sample_id}_{branch}_稀疏S.tif",
        ), strict=True))
        copyfile(source["path"], staging / paths["original"])
        write_component(staging / paths["low_rank"], low_rank)
        write_component(staging / paths["sparse"], sparse)
        for role, pixels in zip(ROLE_NAMES[:3], (source["pixels"], low_rank, sparse), strict=True):
            preview = np.zeros(pixels.shape, dtype=np.uint8)
            preview[covered] = gray_preview(pixels[covered], -limit, limit)
            write_png(staging / preview_path(paths[role]), preview)
        copyfile(staging / paths["sparse"], staging / paths["target_response"])
        copyfile(staging / preview_path(paths["sparse"]), staging / preview_path(paths["target_response"]))

        roi_results = component_roi_scores(source["pixels"][covered], sparse[covered], pair["boxes"], sample_id)
        results.append({
            "sample_id": sample_id, "name": f"{pair['name']} · {branch}", "branch": branch,
            "pca_sample_id": pair["pca_id"], "input_image": project_path(source["path"]),
            "input_sha256": source["sha256"], "input_shape": list(sparse.shape), "covered_shape": pair["shape"],
            "original_scene": project_path(pair["raw_path"]), "annotation": project_path(pair["annotation"]),
            "parameters": actual_parameters, "display_range": [-limit, limit],
            "output": {key: path.as_posix() for key, path in paths.items()}, "roi_results": roi_results,
            "apg_seconds": elapsed, "apg_trace": result.trace, "stop_reason": result.stop_reason,
            "mu_floor": result.mu_floor, "sparse_min": float(sparse.min()), "sparse_max": float(sparse.max()),
        })
    crop_path = sample_folder(staging, f"{first_id:03d}", "最终目标响应图") / f"{first_id:03d}_OC_PC_目标区域对照.png"
    crops = target_crops(pair, responses, staging / crop_path)
    return results, {**crops, "path": crop_path.as_posix(), "sample_ids": [r["sample_id"] for r in results],
                     "pca_sample_id": pair["pca_id"], "name": pair["name"],
                     "response_sum": write_response_sum(pair, results, responses, staging)}


def response_sum_report(comparisons: list[dict]) -> list[str]:
    lines = ["### 两路稀疏响应相加", "",
             "以已归档的图像域 $S_{\\mathrm{OC}}$ 和 $S_{\\mathrm{PC}}$ 逐像素作有符号相加。"
             "每行四幅图使用同一裁剪。三列稀疏响应用同一对称刻度，零为中灰。相加全图沿用单路全图刻度。", ""]
    for item in comparisons:
        response = item["response_sum"]
        path = response["detail"]["path"]
        tiff = Path(response["output"]["target_response"])
        png = preview_path(tiff).as_posix()
        limits = response["detail"]["sparse_display_range"]
        lines.extend([f"**{item['name']}**（放大刻度 ±{limits[1]:.5g}） · [相加全图 PNG](<{png}>) · [TIFF](<{tiff.as_posix()}>)",
                      "", f"[![{item['name']} 相加对照](<{path}>)](<{path}>)", ""])
    return lines


def add_response_sum_config(config: dict, output: Path, comparisons: list[dict]) -> None:
    archived = config["output"]
    archived["response_sums"] = {}
    for item in comparisons:
        response = item["response_sum"]
        sample_ids = response["source_sample_ids"]
        files = {role: project_path(output / path) for role, path in response["output"].items()}
        comparison = project_path(output / response["detail"]["path"])
        archived["response_sums"][sample_ids[0]] = {
            "operation": response["operation"], "source_sample_ids": sample_ids,
            "source_responses": [project_path(output / path) for path in response["source_responses"]],
            **files, "comparison": comparison,
        }
        archived["previews"].extend(preview_path(Path(path)).as_posix() for path in files.values())
        archived["target_comparisons"].append(comparison)


def make_report(experiment_id: str, config_path: Path, pca: dict, results: list[dict], comparisons: list[dict], method: dict) -> str:
    template = BATCH_REPORT_TEMPLATE
    sections = re.findall(r"^(## .+?) <!-- report:([a-z_]+) -->[ \t]*$", template.read_text(encoding="utf-8-sig"), re.MULTILINE)
    keys = [key for _, key in sections]
    if len(keys) != len(set(keys)) or not {"conditions", "samples", "results", "visuals"}.issubset(keys):
        raise ValueError(f"{template.name} 的章节标记重复或缺失。")

    conditions = [
        f"- 同一批五张原图的 OC 和 PC 成对对照，共 {len(results)} 张 LRSD 输入。上次 PCA 归档了 OC 和 PC，本次将请求中的 OA 按 PC 处理。"
        f" [前次 PCA 报告](<../../../{pca['output']['report']}>) · [实验配置](<../../../{project_path(config_path)}>) · [逐次迭代与 ROI 数值](run.json)",
        f"- 复用 IPI {method['method_version']} 的 APG，将每路 PCA 重建图的有效区作为 $X$，直接拟合 $X \\approx L+S$。"
        "计算采用有符号 float64 原始灰度。每张图的 OC 和 PC 使用相同的 $\\lambda=1/\\sqrt{\\max(H,W)}$。"
        f"每路最多迭代 {MAX_ITERATIONS} 次，另沿用 IPI 的数值容差、秩和稀疏非零数停止条件。 [方案记录](../../../AlgorithmLibrary/IPI/METHOD_RECORD.md)",
        f"- ROI 评价使用 {METRIC_VERSION} 的比例背景环（1.5、4.0）。分别使用各路 PCA 图与对应的稀疏分量计算 SCRG 和 BSF，仅统计有效覆盖区。",
        "- [目标区域放大](#目标区域放大) · [两路相加](#两路稀疏响应相加) · [输入与分量全图](#全图)",
    ]
    samples = ["| 样本编号与短名 | PCA 输入 | 宽×高 · 有效区 | 原图和标注 |", "| --- | --- | --- | --- |"]
    roi_count = sum(len(result["roi_results"]) for result in results)
    result_rows = [
        f"已分解 {len(results)} 张浮点图，按两路计算了 {roi_count} 组 ROI 统计值。"
        "相对拟合残差为 $\\lVert X-L-S\\rVert_F/\\lVert X\\rVert_F$。秩和非零比例来自有效区。",
        "", "| 样本编号与短名 | 迭代 | 停止原因 | $L$ 的秩 | $S$ 非零比例 | 相对拟合残差 |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]
    metrics = [
        "SCR 使用目标与背景环均值差的绝对值。背景环方差为零的结果标为未定义，放大图可直接查看该处响应。",
        "", "| 样本编号与短名 | 标注框 | 输入 SCR | 稀疏分量 SCR | SCRG | 局部 BSF | 全局 BSF |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    full_images = ["| 样本编号与短名 | 共用刻度 | PCA 输入 | 低秩 $L$ | 稀疏 $S$ |", "| --- | ---: | --- | --- | --- |"]
    used_metrics = ("scr_in", "scr_out", "scrg", "bsf_local", "bsf_global")
    for result in results:
        sample = f"{result['sample_id']} · {result['name']}"
        files = {role: Path(result["output"][role]) for role in ROLE_NAMES}
        h, w = result["input_shape"]
        ch, cw = result["covered_shape"]
        original = Path(result["original_scene"])
        original_link = f"[原图](<../../../{original.as_posix()}>)"
        if original.suffix.lower() in {".tif", ".tiff"}:
            original_link += f" · [PNG](<../../../{preview_path(original).as_posix()}>)"
        samples.append(f"| {sample} | [PCA {result['pca_sample_id']}](<../../../{result['input_image']}>) · "
                       f"[PNG](<../../../{preview_path(Path(result['input_image'])).as_posix()}>) | "
                       f"{w}×{h} · {cw}×{ch} | {original_link} · [标注](<../../../{result['annotation']}>) |")
        last = result["apg_trace"][-1]
        result_rows.append(f"| {sample} | {last['iteration']} | {STOP_LABELS[result['stop_reason']]} | {last['rank']} | "
                           f"{last['cardinality'] / (ch * cw):.2%} | {last['relative_image_residual']:.2%} |")
        for index, row in enumerate(result["roi_results"], 1):
            cells = ["未定义" if row[key] is None else f"{row[key]:.3g}" for key in used_metrics]
            metrics.append(f"| {sample} | {index} | {' | '.join(cells)} |")
        cells = []
        for role, alt in (("original", "输入"), ("low_rank", "低秩 L"), ("target_response", "稀疏 S")):
            tiff, png = files[role].as_posix(), preview_path(files[role]).as_posix()
            cells.append(f"[![{alt}](<{png}>)](<{png}>)<br>[TIFF](<{tiff}>)")
        full_images.append(f"| {sample} | ±{result['display_range'][1]:.5g} | {' | '.join(cells)} |")

    visuals = ["### 目标区域放大", "",
               "同一行的三幅图采用相同裁剪和最近邻放大。橙框是现有标注。两列稀疏分量共享对称刻度，零为中灰。原图列使用原图显示刻度。", ""]
    for item in comparisons:
        path = item["path"]
        sample_ids = " / ".join(item["sample_ids"])
        visuals.append(f"**{item['name']}**（{sample_ids}，稀疏分量刻度 ±{item['sparse_display_range'][1]:.5g}）")
        visuals.extend(["", f"[![{item['name']} 目标区域对照](<{path}>)](<{path}>)", ""])
    visuals.extend(response_sum_report(comparisons))
    visuals.extend(["### 全图", "", "同一原图的两路全图共享刻度。未覆盖的右侧和底部填零，预览以黑边显示。TIFF 保留原始有符号 float64 数值。", "", *full_images])

    by_id = {result["sample_id"]: result for result in results}
    observations = ["| 原图 | OC 的稀疏分量 | PC 的稀疏分量 |", "| --- | --- | --- |"]
    for item in comparisons:
        cells = []
        for sample_id in item["sample_ids"]:
            rows = by_id[sample_id]["roi_results"]
            positive = sum(row["sparse_max"] > 0 for row in rows)
            empty = sum(row["sparse_nonzero"] == 0 for row in rows)
            cells.append(f"{positive}/{len(rows)} 个标注框内有正响应，{empty} 个框全零")
        observations.append(f"| {item['name']} | {' | '.join(cells)} |")
    observations.extend(["", "框内出现正响应只表示对应位置有亮响应，实际目标形状和框外杂波可在放大图与全图核对。"])
    content = {"conditions": conditions, "samples": samples, "results": [*result_rows, "", *metrics],
               "visuals": visuals, "observations": observations}
    parts = [f"# {experiment_id} · ichoose_less PCA 重建图的 LRSD 对照",
             f"采用模板 [{template.name}](../../报告模板/{template.name})。"]
    parts.extend(f"{heading}\n\n" + "\n".join(content[key]) for heading, key in sections if key in content)
    return "\n\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--purpose", default="图像域双路对照", help="本次实验目的，用于归档目录和摘要。")
    parser.add_argument("--experiment-id", required=True)
    args = parser.parse_args()
    experiment_id = args.experiment_id
    if not re.fullmatch(r"EXP_\d{4}", experiment_id):
        parser.error("实验编号格式为 EXP_0001。")
    output = ROOT / "输出与评价" / "IPI" / experiment_id
    config_path = ROOT / "实验管理" / f"IPI_{experiment_id}.yaml"
    if config_path.exists() or output.exists() or any(output.parent.glob(f"{experiment_id}_*")):
        raise FileExistsError(f"{experiment_id} 已存在，请使用新编号。")
    if not all(path.parent.resolve().is_relative_to(ROOT) for path in (output, config_path)):
        raise ValueError("暂存和归档路径须位于项目目录内。")
    pca = read_json(PCA_CONFIG)
    method = read_json(METHOD_DIR / "method.yaml")
    parameters = {key: value for key, value in method["parameters"].items()
                  if key not in {"patch_height", "patch_width", "y_step", "x_step", "lambda_weight"}}
    parameters["max_iterations"] = MAX_ITERATIONS
    pairs = prepare_pairs(pca)
    print(f"{len(pairs)} 张原图及 10 张 PCA TIFF 已通过检查。", flush=True)
    purpose = args.purpose
    sample_short_name = f"精选{len(pairs)}景_{2 * len(pairs)}张分量"
    output = archive_path(output, purpose, sample_short_name)
    staging = (output.parent / f".{experiment_id}-{uuid4().hex}").resolve()
    if staging.parent != output.parent.resolve():
        raise ValueError("暂存目录须位于 IPI 输出目录内。")
    staging.mkdir()
    try:
        results, comparisons = [], []
        for pair in pairs:
            pair_results, comparison = solve_pair(pair, len(results) + 1, parameters, staging)
            results.extend(pair_results)
            comparisons.append(comparison)

        report_name = f"{experiment_id}_ichoose_less_{len(results)}张_OC与PC.md"
        (staging / report_name).write_text(make_report(experiment_id, config_path, pca, results, comparisons, method), encoding="utf-8")
        write_json(staging / "run.json", {"scene_count": len(pairs), "sample_count": len(results), "samples": results,
                                          "comparisons": comparisons, "numpy_version": np.__version__, "opencv_version": cv2.__version__})
        config = {
            "experiment_id": experiment_id,
            "method": {"directory": project_path(METHOD_DIR), "version": method["method_version"],
                       "entry_point": "AlgorithmLibrary.IPI.run_pca_components",
                       "parameters": {**parameters, "domain": "covered reconstructed image", "intensity_transform": "identity",
                                      "step_size": 0.5, "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS")},
                       "sample_parameters": {item["sample_id"]: {"lambda_weight": item["parameters"]["lambda_weight"]} for item in results}},
            "inputs": {"upstream_experiment": project_path(PCA_CONFIG), "samples": [
                {"sample_id": item["sample_id"], "source_type": "ichoose", "dataset": project_path(SUBSET),
                 "image": item["input_image"], "annotations": item["annotation"],
                 "settings": {key: item[key] for key in ("original_scene", "pca_sample_id", "branch", "input_sha256", "input_shape", "covered_shape")}}
                for item in results]},
            "output": {"directory": project_path(output), "report": project_path(output / report_name),
                       "samples": {item["sample_id"]: {role: project_path(output / path) for role, path in item["output"].items()} for item in results},
                       "previews": [project_path(output / preview_path(Path(path))) for item in results for path in item["output"].values()],
                       "intermediates": [], "target_comparisons": [project_path(output / item["path"]) for item in comparisons]},
            "evaluation": {"version": METRIC_VERSION, "metrics": ["SCR", "SCRG", "BSF"],
                           "settings": {"domain": "PCA covered region", "baseline": "corresponding PCA component",
                                        "image_processing": {"ring_mode": "proportional", **RING}}},
            "replay": replay_manifest("IPI_image_domain"),
        }
        add_response_sum_config(config, output, comparisons)
        config.update(purpose=purpose, sample_short_name=sample_short_name)
        if (staging / "run.json").is_file():
            config["output"]["numerical_record"] = (output / "run.json").relative_to(ROOT).as_posix()
        validate_outputs(staging, config["output"])
        publish_brief(staging, staging / report_name, config, config_path,
                      summary=f"{len(pairs)} 个场景的 PC 和 OC 重建图均完成图像域分解。",
                      confirmed=f"共生成 {len(results)} 路稀疏响应，{len(comparisons)} 组同景对照。",
                      comparison="逐场景对照 PC、OC 重建图的稀疏响应及其图像域相加结果。")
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
    finally:
        if staging.exists():
            rmtree(staging)
    print(project_path(output / report_name), flush=True)


if __name__ == "__main__":
    main()
