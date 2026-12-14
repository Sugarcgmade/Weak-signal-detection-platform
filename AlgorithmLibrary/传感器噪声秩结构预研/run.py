"""Run the registered single-frame noise experiment and publish its evidence."""

from __future__ import annotations

import argparse
import json
import os
import re
from hashlib import sha256
from pathlib import Path
from shutil import rmtree
from urllib.parse import quote
from uuid import uuid4

from AlgorithmLibrary.Common.archive import (
    refresh_after_publish, prepare_archive,
    TEMPLATE_DIR, archive_path, render_report, validate_outputs,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GALLERY = ROOT.parent / "Weak-Light-Scene-Generator" / "输出" / "单机制噪声图谱_20261126"
PURPOSE = "检验热像素交叉补全"
SAMPLE_NAME = "五类噪声与弱光斑"


def project_path(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def make_config(staging: Path, output: Path, experiment_id: str, gallery: Path, method: dict, record: dict) -> dict:
    sample_inputs = []
    sample_outputs = {}
    gallery_keys = {item["sample_id"]: key for key, item in record["gallery"].items()}
    prefix = project_path(output)
    for sample in record["samples"]:
        sample_id = sample["sample_id"]
        image = staging / sample["image"]
        if not image.is_file() or not image.resolve().is_relative_to((staging / f"样本_{sample_id}").resolve()):
            raise ValueError(f"输入样本路径无效 {sample_id} {image}")
        sample_inputs.append({
            "sample_id": sample_id, "name": sample["name"], "source_type": "Synthetic",
            "dataset": SAMPLE_NAME, "image": f"{prefix}/{sample['image']}",
            "annotations": f"{prefix}/{sample['annotation']}" if sample.get("annotation") else None,
            "settings": {
                key: sample[key] for key in ("group", "seed", "condition", "mechanism", "source", "preview_ranges")
                if key in sample
            },
        })
        if sample_id in gallery_keys:
            sample_inputs[-1]["settings"]["source_file"] = record["input_checksums"][gallery_keys[sample_id]]
        sample_outputs[sample_id] = {
            role: f"{prefix}/{relative}" for role, relative in sample["files"].items()
            if isinstance(relative, str)
        }
    method_files = sorted(HERE.glob("*.py")) + [HERE / "method.yaml"]
    report_name = f"{experiment_id}_{SAMPLE_NAME}_{len(sample_inputs)}张.md"
    return {
        "experiment_id": experiment_id, "purpose": PURPOSE, "sample_short_name": SAMPLE_NAME,
        "method": {
            "directory": project_path(HERE), "version": method["method_version"],
            "entry_point": f"AlgorithmLibrary.{HERE.name}.run",
            "parameters": method["parameters"],
            "source_sha256": {p.name: digest(p) for p in method_files},
        },
        "inputs": {
            "samples": sample_inputs, "gallery_directory": str(gallery),
            "gallery_sha256": {Path(item["path"]).name: item["sha256"]
                               for item in record["input_checksums"].values()},
            "simulation": record["settings"]["simulation"],
        },
        "output": {
            "directory": prefix, "report": f"{prefix}/{report_name}", "numerical_record": f"{prefix}/run.json",
            "samples": sample_outputs,
            "previews": [f"{prefix}/{p.relative_to(staging).as_posix()}" for p in sorted(staging.rglob("*.png"))],
        },
        "evaluation": {
            "version": "scrg-bsf-v1.1", "metrics": ["SCRG", "BSF"],
            "report_response": {"key": "response_carrier", "label": "扩展补全的稀疏"},
            "settings": method["parameters"]["evaluation"],
            "report_columns": [
                {"title": "原图前五阶能量", "reason": "图谱沿用原始浮点残差的奇异值平方能量口径",
                 "values": {r["sample_id"]: f"{r['spectrum']['first_five_energy']:.2%}"
                            for r in record["gallery"].values()}},
                {"title": "90% 能量阶数", "reason": "累计 90% 能量需要多少个奇异分量",
                 "values": {r["sample_id"]: r["spectrum"]["r90"] for r in record["gallery"].values()}},
            ],
        },
        "reader_report": make_reader_report(record),
    }


def measurements_table(conditions: dict, metric: str, include_blank: bool) -> str:
    methods = ("plain", "direct", "aligned", "sham", "carrier", "carrier_sham")
    labels = {"no_hot": "无热像素", "separate": "分离", "intersection": "行列交叉", "overlap": "同像素"}
    rows = ["| 光斑与坏点位置 | 未校正 | 直接校正 | 交叉补全 | 错位补全 | 扩展补全 | 错位扩展 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, label in labels.items():
        if name == "no_hot" and not include_blank:
            continue
        values = [conditions[name]["methods"][method]["measurements"][metric]["mean"] for method in methods]
        cells = ["—" if value is None else f"{value:.1%}" for value in values]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def response_gallery(record: dict) -> str:
    variants = record["protocol"]["variants"]
    table = ["| 场景 | " + " | ".join(variants.values()) + " |",
             "| --- | " + " | ".join("---" for _ in variants) + " |"]
    for sample in record["samples"]:
        if sample["group"] != "mixture":
            continue
        thumbnails = []
        for key in variants:
            raw = Path(sample["files"]["response_" + key])
            preview = quote(raw.with_name(raw.stem + "_预览.png").as_posix(), safe="/")
            thumbnails.append(f'<a href="{preview}"><img src="{preview}" width="88" alt="{variants[key]}"></a>')
        table.append("| " + record["protocol"]["conditions"][sample["condition"]] + " | " +
                     " | ".join(thumbnails) + " |")
    return "\n".join(table)


def make_reader_report(record: dict) -> dict:
    gallery = record["gallery"]
    conditions = record["summary"]["conditions"]
    names = record["protocol"]["conditions"]
    repetitions = len(record["scenes"])
    oracle = gallery["hot_pixels"]["oracle"]
    full = next(row for row in oracle["sweep"] if row["gamma"] == 1.0)
    dark = gallery["dark_current"]
    simple = conditions["separate"]["methods"]
    baseline = simple["direct"]["measurements"]
    extended = simple["carrier"]["measurements"]
    crossing = conditions["intersection"]["methods"]
    direct_crossing = crossing["direct"]["measurements"]
    added_crossing = crossing["aligned"]["measurements"]
    spectra = ["| 原始残差 | 前五阶能量 | 随机置乱的中央 95% 范围 | 90% 能量阶数 |",
               "| --- | ---: | ---: | ---: |"]
    for name, detail in gallery.items():
        for label, item in [(detail["source_metrics"]["label"], detail)] + (
                [("暗电流扣已知均值", detail["after_fixed_offset"])] if name == "dark_current" else []):
            limits = item["permutation_reference"]["quantiles"]["first_five_energy"]
            spectrum = item["spectrum"]
            spectra.append(f"| {label} | {spectrum['first_five_energy']:.2%} | "
                           f"{limits[0]:.2%}–{limits[2]:.2%} | {spectrum['r90']} |")
    pairs = ["| 光斑位置 | 可用种子 | 原域坏点归属误差差值 | 框内通量误差差值 |",
             "| --- | ---: | ---: | ---: |"]
    for name in ("separate", "intersection", "overlap"):
        pair = conditions[name]["paired_differences"]["carrier_minus_direct"]
        cells = []
        for key in ("hot_low_rank_relative_error", "target_flux_absolute_relative_error"):
            stats = pair["measurements"][key]
            ci = stats["paired_bootstrap_mean_ci95"]
            cells.append("未估计" if ci is None else
                         f"{100*stats['mean']:+.2f} [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}]")
        pairs.append(f"| {names[name]} | {len(pair['converged_pair_seeds'])} | " + " | ".join(cells) + " |")
    fits = [m for cond in conditions.values() for m in cond["methods"].values()]
    fit_count = sum(m["solver_converged_count"] for m in fits)
    fit_total = len(fits) * repetitions
    pretests = record["settings"]["gallery"]["permutation_repeats"]
    paired = [conditions[key]["paired_differences"]["carrier_minus_direct"]["measurements"]
              for key in ("separate", "intersection", "overlap")]
    hot_ci = [row["hot_low_rank_relative_error"]["paired_bootstrap_mean_ci95"] for row in paired]
    flux_ci = [row["target_flux_absolute_relative_error"]["paired_bootstrap_mean_ci95"] for row in paired]
    interpretation = ""
    if all(ci and ci[0] > 0.0 for ci in hot_ci):
        interpretation += "三种有热像素的摆放中，扩展补全对原始坏点的全图恢复都劣于同候选直接校正。"
    if all(ci and ci[0] <= 0.0 <= ci[1] for ci in flux_ci):
        interpretation += "光斑框内通量误差的三组配对区间都包含零，当前种子数下仍无法确认通量优势。"
    return {
        "kind": "comparison", "primary_section": "弱光斑的恢复是否改善",
        "summary": (
            f"图谱热像素补全后由秩 {gallery['hot_pixels']['spectrum']['rank']} 降为 {full['spectrum']['rank']}。"
            f"在光斑与坏点分离的 {repetitions} 个种子中，扩展补全的整图坏点归属误差均值为 "
            f"{extended['hot_low_rank_relative_error']['mean']:.1%}，直接校正为 "
            f"{baseline['hot_low_rank_relative_error']['mean']:.1%}。"
            f"两者的光斑框内通量误差依次为 {extended['target_flux_absolute_relative_error']['mean']:.1%} 和 "
            f"{baseline['target_flux_absolute_relative_error']['mean']:.1%}。" + interpretation
        ),
        "confirmed": (
            f"在已知位置与幅值的图谱上，交叉补入的平方能量是原热像素的 "
            f"{full['addition_energy_over_hot_energy']:.2f} 倍。暗电流扣除图谱中的固定偏置后，前五阶能量由 "
            f"{dark['spectrum']['first_five_energy']:.2%} 变为 {dark['after_fixed_offset']['spectrum']['first_five_energy']:.2%}。"
            f"在 {fit_total} 个方法与场景组合中，{fit_count} 个达到预设重构残差与对偶间隙要求。"
            "输入相同的组合复用同一分解。"
        ),
        "uncertain": "每种摆放有同一批独立种子。热像素幅值、光斑宽度、背景类型和相机噪声参数固定。"
                     "真实相机上的收益、低于候选阈值的坏点和其他噪声机制的分离能力仍待验证。",
        "sections": [{
            "title": "同一灰度分布打散位置以后",
            "body": f"每张残差随机置乱 {pretests} 次。整幅图按像素行列做 SVD。于是灰度分布、均值和噪声能量相同，"
                    "空间排列不同。置乱范围是模拟参考分布。\n\n" + "\n".join(spectra),
        }, {
            "title": "原来的坏点去了哪里",
            "body": (
                    "光斑与坏点分离时，仅在真实坏点位置求和，交叉补全和扩展补全分别将原坏点强度的 "
                    f"{simple['aligned']['measurements']['hot_low_rank_support_fraction']['mean']:.1%} 与 "
                    f"{extended['hot_low_rank_support_fraction']['mean']:.1%} 归到低秩侧。"
                    "归属比例还需配合全图误差解读，否则人工图案在其他像素的残留会被遗漏。"
                    "先从低秩分量中扣回对应人工添加图，再减去同一场景无坏点的低秩解。"
                    "用这个差量估计原始坏点，计算全图 Frobenius 误差与真实坏点范数之比，越低越好。"
                    "直接校正所移除的坏点已计入其干扰估计。表中是各几何所有种子的均值。\n\n" +
                    measurements_table(conditions, "hot_low_rank_relative_error", False)),
        }, {
            "title": "弱光斑的恢复是否改善",
            "body": "带符号稀疏分量在点源真值框内求和，与真实光斑在同框的总量比较，"
                    "逐图取绝对相对误差后求均值。框内残余噪声也计入误差。\n\n" +
                    measurements_table(conditions, "target_flux_absolute_relative_error", True),
        }, {
            "title": "扩展补全减直接校正的配对差",
            "body": "单位是百分点，负值表示扩展补全误差较低。方括号给出按独立种子配对重采样的均值差 95% 百分位区间。"
                    "每种摆放单独汇总。\n\n" + "\n".join(pairs),
        }, {
            "title": "光斑落在人工交叉点时",
            "body": (
                f"直接校正的平均 SCRG 为 {direct_crossing['scrg']['mean']:.2f}，普通交叉补全为 "
                f"{added_crossing['scrg']['mean']:.2f}。两种方法的真值框通量绝对相对误差分别为 "
                f"{direct_crossing['target_flux_absolute_relative_error']['mean']:.1%} 和 "
                f"{added_crossing['target_flux_absolute_relative_error']['mean']:.1%}。"
                "该位置的人造亮值可以进入稀疏响应。光斑本身是可分离高斯函数，在同一空间矩阵中也是秩一。"
            ),
        }, {
            "title": "用相同灰度范围逐路看光斑响应",
            "body": "001–005 为原始图谱，006–009 为第一颗预定种子的四种摆放。"
                    "所有方法的混合图稀疏响应使用同一灰度范围。真值和人工增量使用相同的原始灰度单位，"
                    "按角色指定预览上下界。数值记录的 preview_ranges 字段保存各图范围。\n\n" +
                    response_gallery(record),
        }, {
            "title": "方法与文献",
            "body": "[实验前假设](<../../../AlgorithmLibrary/传感器噪声秩结构预研/METHOD_RECORD.md>) · "
                    "[文献对照](<../../../AlgorithmLibrary/传感器噪声秩结构预研/文献对照.md>)",
        }],
    }


def run(experiment_id: str, gallery: Path = GALLERY, question: str | None = None) -> Path:
    if not re.fullmatch(r"EXP_\d{4}", experiment_id):
        raise ValueError("实验编号须为 EXP_ 加四位数字。")
    gallery = gallery.resolve()
    if gallery.name == "数组":
        gallery = gallery.parent
    method = json.loads((HERE / "method.yaml").read_text(encoding="utf-8-sig"))
    base = ROOT / "输出与评价" / HERE.name
    output = archive_path(base / experiment_id, PURPOSE, SAMPLE_NAME, question)
    config_path = ROOT / "实验管理" / f"{HERE.name}_{experiment_id}.yaml"
    if config_path.exists() or (base / experiment_id).exists() or any(base.glob(f"{experiment_id}_*")):
        raise FileExistsError(f"{experiment_id} 已归档，请使用新编号。")

    # Resolve the BLAS thread count before importing NumPy from the numerical entry point.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from .experiment import run_experiment
    from .preview import render_hot_support

    staging = (output.parent / f".{experiment_id}-{uuid4().hex}").resolve()
    if staging.parent != output.parent.resolve():
        raise ValueError("暂存目录须位于本方案归档目录。")
    staging.mkdir(parents=True)
    try:
        run_experiment(method["parameters"], gallery, staging)
        record = json.loads((staging / "run.json").read_text(encoding="utf-8-sig"))
        hot_sample = next((sample for sample in record["samples"] if "热像素" in sample["name"]
                           or sample.get("mechanism") == "hot_pixels"), None)
        diagnostic = None
        if hot_sample:
            image_dir = (staging / hot_sample["image"]).parent
            candidate = image_dir / "中间处理图" / "热像素交叉补全_非零行列.png"
            if render_hot_support(gallery / "数组" / "hot_pixels.npy", candidate):
                diagnostic = candidate.relative_to(staging).as_posix()
        config = make_config(staging, output, experiment_id, gallery, method, record)
        if diagnostic:
            config["output"]["support_preview"] = f"{project_path(output)}/{diagnostic}"
            config["reader_report"]["sections"].append({
                "title": "热像素怎样组成一个秩一块",
                "body": "只取该原始图真正有坏点的行和列，按热像素一一对应的顺序排列。三图共用同一灰度范围。"
                        f"[查看放大图](<{diagnostic}>)",
            })
        report = staging / Path(config["output"]["report"]).name
        prepare_archive(staging, config, config_path)
        report.write_text(render_report(staging, config, config_path, TEMPLATE_DIR), encoding="utf-8")
        validate_outputs(staging, config["output"])
        encoded = json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        guard = config_path.open("x", encoding="utf-8")
        try:
            with guard:
                guard.write(encoded)
            staging.rename(output)
        except BaseException:
            config_path.unlink(missing_ok=True)
            raise
    finally:
        if staging.exists():
            rmtree(staging)
    refresh_after_publish(ROOT)
    return output / report.name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", help="已有研究问题短题，临时想法也可复用。省略时归入随手试验。")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--gallery", type=Path, default=GALLERY, help="原始单机制噪声图谱目录")
    args = parser.parse_args()
    print(run(args.experiment_id, args.gallery, args.question))
