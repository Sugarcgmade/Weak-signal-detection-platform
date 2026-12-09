"""Shared experiment naming, per-sample storage and Markdown navigation (v1)."""

import argparse
from html import escape
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import quote


def archive_path(base: Path, purpose: str, sample_short_name: str) -> Path:
    for label in (purpose, sample_short_name):
        if not label.strip() or re.search(r'[<>:"/\\|?*\x00-\x1f]', label) or label.endswith((".", " ")):
            raise ValueError(f"实验目的和样本短名须为有效的文件名片段：{label!r}")
    return base.with_name(f"{base.name}_{purpose}_{sample_short_name}")


def sample_folder(staging: Path, sample_id: str | None, role: str = "") -> Path:
    sample_id = sample_id or "001"
    if not re.fullmatch(r"[0-9]{3,}", sample_id) or role not in ("", "中间处理图", "最终目标响应图", "最终检测定位图"):
        raise ValueError(f"样本编号或图像类别无效：{sample_id}, {role}")
    relative = Path(f"样本_{sample_id}") / role
    (staging / relative).mkdir(parents=True, exist_ok=True)
    return relative


PREVIEW_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _thumbnails(images: list[Path], folder: Path) -> str:
    links = []
    for image in sorted(images):
        if not image.is_file() or image.suffix.lower() not in PREVIEW_SUFFIXES:
            continue
        path = quote(image.relative_to(folder).as_posix(), safe="/")
        title = escape(image.stem.removesuffix("_预览"), quote=True)
        links.append(f'<a href="{path}"><img src="{path}" width="115" alt="{title}" title="{title}"></a>')
    return " ".join(links) or "—"


TEMPLATES = {"A": "A_逐图速读.template.md", "B": "B_方案对照.template.md"}
TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "输出与评价" / "报告模板"


COMPONENT_COLUMNS = {
    "background_component": "L（低秩背景）",
    "target_component": "S（稀疏目标）",
    "low_rank": "L（低秩分量）",
    "sparse": "S（稀疏分量）",
    "image_space_sum": "S（图像域相加）",
    "pc": "PC（主成分）",
    "oc": "OC（正交补）",
    "ipi_component": "S（IPI 基线）",
    "pc_component": "S（仅 PC）",
    "oc_component": "S（仅 OC）",
    "sum_component": "S（块矩阵融合）",
}
# These files may be absent from the per-sample role mapping.
UNMAPPED_COMPONENT_ROLES = {
    "背景分量": "background_component",
    "目标分量": "target_component",
    "OC加PC_稀疏S": "image_space_sum",
}


def _input_samples(inputs: dict) -> list[dict]:
    return inputs.get("samples") or [{"sample_id": "001", **inputs}]


def _sample_label(item: dict) -> str:
    source = Path(item.get("image") or item.get("images") or "")
    dataset = Path(item.get("dataset", "")).name
    is_synthetic = source.stem.startswith("D_") or item.get("settings", {}).get("metadata")
    short_name = source.parent.name if is_synthetic else source.stem
    label = item.get("name") or "_".join(filter(None, (dataset, short_name)))
    return f"{item['sample_id']} · {label}".replace("|", "／")


def _gallery(folder: Path, inputs: dict, output: dict) -> str:
    rows = []
    used_columns = set()
    for item in _input_samples(inputs):
        sample_id = item["sample_id"]
        sample = folder / f"样本_{sample_id}"
        files = output.get("samples", {}).get(sample_id, output)
        roles = {
            Path(path).stem: role for role, path in files.items()
            if (role in COMPONENT_COLUMNS or role == "original") and isinstance(path, str)
        }
        source = Path(item.get("image") or item.get("images") or "")
        stems = {source.stem, f"{sample_id}_{source.stem}"}
        groups = {"输入": [], "最终响应": list((sample / "最终目标响应图").glob("*")),
                  "定位": list((sample / "最终检测定位图").glob("*"))}
        if (sample / "中间处理图").is_dir():
            groups["中间结果"] = list((sample / "中间处理图").glob("*"))
        for picture in sorted(sample.iterdir()):
            if not picture.is_file() or picture.suffix.lower() not in PREVIEW_SUFFIXES:
                continue
            stem = picture.stem.removesuffix("_预览")
            role = roles.get(stem)
            if role in COMPONENT_COLUMNS:
                column = COMPONENT_COLUMNS[role]
            elif role == "original" or stem in stems or stem.endswith(("_原始输入", "_原图灰度", "_PCA输入")):
                column = "输入"
            else:
                short = stem.removeprefix(sample_id + "_")
                inferred_role = next(
                    (key for suffix, key in UNMAPPED_COMPONENT_ROLES.items()
                     if short == suffix or short.endswith("_" + suffix)),
                    None,
                )
                column = COMPONENT_COLUMNS.get(inferred_role, short.replace("|", "／"))
            groups.setdefault(column, []).append(picture)
        rows.append((_sample_label(item), groups))
        used_columns.update(groups)

    order = ["输入", *COMPONENT_COLUMNS.values()]
    trailing = ["中间结果", "最终响应", "定位"]
    extras = sorted(used_columns.difference(order, trailing))
    columns = [column for column in (*order, *extras, *trailing) if column in used_columns]
    headers = ["样本", *columns]
    table = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for label, groups in rows:
        cells = [_thumbnails(groups.get(column, []), folder) for column in columns]
        table.append("| " + " | ".join([label, *cells]) + " |")
    return "\n".join(table)


FIXED_METRICS = {
    "scrg": "目标区分度 SCRG",
    "bsf_local": "局部背景抑制 BSF",
}


def _roi_records(sample: dict, response_key: str | None) -> list[dict]:
    if "roi_scores" in sample:
        return sample["roi_scores"].get(response_key, [])
    if "roi_results" in sample:
        return sample["roi_results"]
    evaluation = sample.get("evaluation") or {}
    if evaluation.get("per_roi"):
        return [item["values"] for item in evaluation["per_roi"]]
    values = evaluation.get("values")
    return [values] if isinstance(values, dict) else values or []


def _evaluation_value(value: str | int | float | list | None) -> str:
    if isinstance(value, str):
        return " ".join(value.splitlines()).replace("|", "／")
    values = value if isinstance(value, list) else [value]
    if not values:
        return "未评"
    valid = [number for number in values if number is not None]
    text = "未定义"
    if valid:
        low, high = f"{min(valid):.4g}", f"{max(valid):.4g}"
        text = low if low == high else f"{low}–{high}"
    if len(values) > 1:
        return f"{text}（{len(valid)}/{len(values)} 框）"
    return text


def format_detection_rate(hits: int, truth_count: int) -> str:
    if not truth_count:
        return "未定义（0 个真值目标）"
    percent = f"{100 * hits / truth_count:.1f}".removesuffix(".0")
    return f"{percent}%（{hits}/{truth_count}）"


def format_detection_result(point: dict) -> str:
    rate = format_detection_rate(point["tp"], point["tp"] + point["fn"])
    fppi = f"，FPPI {point['fppi']:.3g} 个/图" if "fppi" in point else ""
    return f"{rate}{fppi}，虚警数 {point['fp']}，漏检数 {point['fn']}"


def _single_image_detection_columns(record: dict) -> list[dict]:
    evaluation = record.get("evaluation") or {}
    froc = evaluation.get("froc") or {}
    point = froc.get("display_point") or evaluation.get("detection") or {}
    if not {"k", "tp", "fp", "fn"} <= point.keys():
        return []
    reason = f"使用原记录的展示阈值 k={point['k']:g}"
    values = {
        "目标检出率 $T_d$": format_detection_rate(point["tp"], point["tp"] + point["fn"]),
        "虚警数": point["fp"],
        "漏检数": point["fn"],
    }
    return [{"title": title, "reason": reason, "values": {"001": value}} for title, value in values.items()]


def _single_image_froc_comparison(record: dict) -> str:
    if "samples" in record:
        return ""
    evaluation = record.get("evaluation") or {}
    points = (evaluation.get("froc") or {}).get("points")
    if not points:
        return ""

    from 评价体系.froc import FROC_COMPARISON_BUDGETS, select_froc_budget_point

    lines = [
        "**FROC 两档预算回看**　从本图已保存的扫描结果选点。", "",
        "| FPPI 预算（个/图） | 所用 k | 目标检出率 $T_d$ | 实际 FPPI（个/图） | 虚警数 | 漏检数 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for budget in FROC_COMPARISON_BUDGETS:
        point = select_froc_budget_point(points, budget)
        if point is None:
            lines.append(f"| ≤ {budget:g} | — | 扫描未覆盖 | — | — | — |")
            continue
        rate = format_detection_rate(point["tp"], point["tp"] + point["fn"])
        lines.append(f"| ≤ {budget:g} | {point['k']:g} | {rate} | {point['fppi']:.3g} | {point['fp']} | {point['fn']} |")
    return "\n".join(lines)


def _evaluation_table(config: dict, record: dict) -> str:
    evaluation = config.get("evaluation") or {}
    metrics = {item["name"] if isinstance(item, dict) else item for item in (evaluation.get("metrics") or [])}
    results = {item["sample_id"]: item for item in record["samples"]} if "samples" in record else {"001": record}
    has_fixed = bool({"SCRG", "BSF"} & metrics) or any(
        (item.get("evaluation") or {}).get("status") == "missing_roi" for item in results.values()
    )
    optional = evaluation.get("report_columns") or []
    if "FROC" in metrics and "samples" not in record:
        detection_columns = _single_image_detection_columns(record)
        if detection_columns:
            replaced = {"命中 / 标注", *(column["title"] for column in detection_columns)}
            optional = [*detection_columns, *(column for column in optional if column["title"].strip() not in replaced)]
    if not has_fixed and not optional:
        return ""

    samples = _input_samples(config["inputs"])
    sample_ids = {item["sample_id"] for item in samples}
    response = evaluation.get("report_response") or {}
    headers = ["样本", *(FIXED_METRICS.values() if has_fixed else [])]
    for column in optional:
        title = column["title"].strip()
        values = column["values"]
        if not title or not column["reason"].strip() or not isinstance(values, dict) or not values:
            raise ValueError("增评列需要指标名、选用理由和实测值。")
        if missing_ids := values.keys() - sample_ids:
            raise ValueError(f"增评列 {title} 引用了未知样本：{', '.join(sorted(missing_ids))}")
        headers.append(title.replace("|", "／"))

    table = ["| " + " | ".join(headers) + " |",
             "| --- | " + " | ".join(["---:"] * (len(headers) - 1)) + " |"]
    for item in samples:
        sample_id = item["sample_id"]
        result = results.get(sample_id, {})
        cells = [_sample_label(item)]
        if has_fixed:
            rois = _roi_records(result, response.get("key"))
            if (result.get("evaluation") or {}).get("status") == "missing_roi":
                cells.extend(["未评（缺标注）"] * len(FIXED_METRICS))
            else:
                for metric in FIXED_METRICS:
                    values = [roi[metric] for roi in rois if metric in roi]
                    cells.append(_evaluation_value(values))
        for column in optional:
            cells.append(_evaluation_value(column["values"].get(sample_id, [])))
        table.append("| " + " | ".join(cells) + " |")

    if response.get("label") and has_fixed:
        table.extend(["", f"固定项基于{response['label']}响应。"])
    if optional:
        reasons = dict.fromkeys(column["reason"].strip().rstrip("。") for column in optional)
        table.extend(["", "**增评依据**　" + "。".join(reasons) + "。"])
    return "\n".join(table)


def render_report(folder: Path, config: dict, config_path: Path, template_dir: Path) -> str:
    content = config["reader_report"]
    style = content.get("style", "A")
    template = TEMPLATES[style]
    layout = (template_dir / template).read_text(encoding="utf-8-sig")
    record_path = folder / "run.json"
    record = json.loads(record_path.read_text(encoding="utf-8-sig")) if record_path.is_file() else {}
    evaluation_table = _evaluation_table(config, record)
    evaluation_section = "## 逐图评价\n\n{{evaluation_table}}\n\n" if evaluation_table else ""
    layout = layout.replace("{{evaluation_section}}\n\n", evaluation_section)
    titles = re.findall(r"^## (.+)$", layout, re.M)
    toc = []
    for i, title in enumerate(titles, 1):
        layout = layout.replace(f"## {title}\n", f'<a id="section-{i}"></a>\n\n## {title}\n', 1)
        toc.append(f"[{title}](#section-{i})")
    summary = content["summary"].strip()
    confirmed = content.get("confirmed", "").strip()
    if not summary or not (confirmed or content.get("sections")):
        raise ValueError("请填写摘要和本次实测结果。")
    findings = [f"**肯定（限本实验）**　{confirmed}"] if confirmed else []
    if content.get("uncertain"):
        findings.append("**不确定（已有依据）**　" + content["uncertain"].strip())
    if content.get("guess"):
        findings.append("**猜测（未经验证）**　" + content["guess"].strip())
    for section in content.get("sections", []):
        findings.append(f"**{section['title']}**　{section['body']}")
    if budget_comparison := _single_image_froc_comparison(record):
        findings.append(budget_comparison)
    comparison = content.get("comparison", "").strip()
    if style == "B" and not comparison:
        raise ValueError("B 版需要比较对象，请填写 reader_report.comparison 或传 --comparison。")
    references = [f"[实验配置](<../../../实验管理/{config_path.name}>)"]
    if (folder / "run.json").is_file():
        references.append("[数值记录](run.json)")
    references.append(f"[模板 {style}](<../../报告模板/{template}>)")
    fields = {
        "title": content.get("title") or f"{config['experiment_id']} · {config['purpose']}",
        "summary": summary, "toc": " · ".join(toc), "gallery": _gallery(folder, config["inputs"], config["output"]),
        "evaluation_table": evaluation_table,
        "findings": "\n\n".join(findings), "comparison": comparison, "references": " · ".join(references),
    }
    return re.sub(r"\{\{(\w+)\}\}", lambda match: fields[match[1]], layout)


def publish_brief(folder: Path, report: Path, config: dict, config_path: Path, *, summary: str,
                  confirmed: str, comparison: str = "", sections: list[dict] | None = None) -> None:
    config["reader_report"] = {"style": "A", "summary": summary, "confirmed": confirmed}
    if sections:
        config["reader_report"]["sections"] = sections
    if comparison:
        config["reader_report"]["comparison"] = comparison
    config["previous_report_markdown"] = report.read_text(encoding="utf-8")
    _atomic_text(report, render_report(folder, config, config_path, TEMPLATE_DIR))


def _atomic_text(path: Path, text: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def validate_outputs(staging: Path, output: dict) -> None:
    """Resolve published references against staging before claiming the experiment ID."""
    prefix = output["directory"].rstrip("/") + "/"

    def inspect(value):
        if isinstance(value, str) and value.startswith(prefix):
            path = (staging / value.removeprefix(prefix)).resolve()
            if not path.is_relative_to(staging.resolve()) or not path.is_file():
                raise ValueError(f"归档文件缺失：{value}")
        elif isinstance(value, dict):
            for item in value.values():
                inspect(item)
        elif isinstance(value, list):
            for item in value:
                inspect(item)

    inspect(output)
    for path in staging.rglob("*"):
        if path.suffix.lower() in {".tif", ".tiff"} and not path.with_name(path.stem + "_预览.png").is_file():
            raise ValueError(f"TIFF 缺少预览：{path.name}")


def compose(config_path: Path, root: Path, style: str | None = None, comparison: str | None = None) -> None:
    """Render agent-authored, experiment-specific sections without rerunning a solver."""
    config_path = config_path.resolve()
    if config_path.parent != (root / "实验管理").resolve():
        raise ValueError("请选择实验管理目录中的实验配置。")
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    folder = (root / config["output"]["directory"]).resolve()
    report = (root / config["output"]["report"]).resolve()
    if not folder.is_relative_to((root / "输出与评价").resolve()) or report.parent != folder or report.suffix != ".md":
        raise ValueError("报告须位于本实验的输出目录内。")
    content = config["reader_report"]
    content["style"] = style or "A"
    if comparison is not None:
        content["comparison"] = comparison
    validate_outputs(folder, config["output"])
    markdown = render_report(folder, config, config_path, root / "输出与评价" / "报告模板")
    if report.is_file() and "previous_report_markdown" not in config:
        config["previous_report_markdown"] = report.read_text(encoding="utf-8")
    _atomic_text(config_path, json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    _atomic_text(report, markdown)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="据实验配置中的 reader_report 重排简报")
    parser.add_argument("config", type=Path)
    parser.add_argument("--style", choices=TEMPLATES, help="A 逐图速读；B 显式对照。")
    parser.add_argument("--comparison", help="B 版的比较对象与条件。")
    args = parser.parse_args()
    compose(args.config, Path(__file__).resolve().parents[2], args.style, args.comparison)
