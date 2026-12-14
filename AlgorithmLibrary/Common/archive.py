"""Shared experiment naming, per-sample storage and Markdown navigation (v6)."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import quote, unquote


def _question_path(root: Path, question: str | None) -> Path:
    title = (question or "").strip()
    if title and (re.search(r'[<>:"/\\|?*\x00-\x1f]', title) or title.endswith(".")):
        raise ValueError("研究问题请用一个简短标题，去掉路径符号和英文问号。")
    folder = root / "输出与评价" / (f"研究问题_{title}" if title else "随手试验")
    if folder.resolve().parent != (root / "输出与评价").resolve() or folder.resolve() != folder.absolute():
        raise ValueError("研究问题目录不可指向其他位置。")
    return folder


def create_question(root: Path, title: str) -> Path:
    """Call only after the researcher has chosen this exact title."""
    if not title.strip():
        raise ValueError("请使用已确认的非空短题。")
    folder = _question_path(root, title)
    folder.mkdir()
    return folder


def question_folder(root: Path, question: str | None) -> Path:
    folder = _question_path(root, question)
    if question is not None and not question.strip():
        raise ValueError("请指定已有短题，或省略 --question 归入随手试验。")
    if question and not folder.is_dir():
        raise ValueError("没有此研究问题目录。请核对已有短题。新建前请先给出候选名称，"
                         "待用户选定后用 --create-question 创建，再用 --question 复用。")
    return folder


def archive_path(base: Path, purpose: str, sample_short_name: str, question: str | None = None) -> Path:
    for label in (purpose, sample_short_name):
        if not label.strip() or re.search(r'[<>:"/\\|?*\x00-\x1f]', label) or label.endswith((".", " ")):
            raise ValueError(f"实验目的和样本短名须为有效的文件名片段：{label!r}")
    folder = question_folder(base.parents[2], question)
    prefix = f"{base.name}_{base.parent.name}_"
    if any(folder.glob(f"{prefix}*")):
        raise FileExistsError(f"{prefix}已有归档，请使用新编号。")
    return folder / f"{prefix}{purpose}_{sample_short_name}"


def refresh_after_publish(root: Path) -> None:
    from .catalog import refresh_questions
    if not (root / "README.md").is_file():
        return
    try:
        refresh_questions(root)
    except (OSError, ValueError) as error:
        # The archive has already been committed. Never roll it back for an index error.
        print(f"实验已保存，索引刷新失败：{error}。请运行 python -m AlgorithmLibrary.Common.catalog。")


def annotation_status(annotation: dict, settings: dict) -> str:
    from 评价体系.labelme_annotations import load_annotation
    parsed = load_annotation(annotation)
    boxes = [parsed["roi"]] if "roi" in parsed else parsed.get("rois")
    blank = settings.get("pair_role") == "blank" or annotation.get("confirmed_empty") is True
    if not isinstance(boxes, list):
        return "unlabeled"
    if boxes:
        if blank:
            raise ValueError("标注包含目标框，不能同时声明无目标。")
        return "positive"
    generated = annotation.get("annotation_version") == "synthetic-peak-mask-v1.0"
    if settings.get("pair_role") == "positive":
        raise ValueError("有目标的配对图缺少标注框。")
    return "negative" if blank or generated else "unlabeled"


def _register_inputs(folder: Path, root: Path, config: dict) -> None:
    import cv2
    import numpy as np

    directory = Path(config["output"]["directory"])

    def resolve(value):
        path = Path(value)
        if path.is_relative_to(directory):
            parent, path = folder, path.relative_to(directory)
        else:
            parent = root
        path = (parent / path).resolve()
        if not path.is_relative_to(parent.resolve()):
            raise ValueError(f"样本路径超出目录：{value}")
        return path

    counts = dict(positive=0, negative=0, unlabeled=0)
    inputs = config["inputs"]
    samples = inputs.get("samples") or [inputs]
    for item in samples:
        settings = item.setdefault("settings", {})
        image = resolve(item.get("image") or item["images"])
        payload = image.read_bytes()
        digest = sha256(payload).hexdigest()
        stored = settings.get("sha256") or settings.get("input_sha256") or settings.get("image_sha256")
        if stored and digest != stored:
            raise ValueError(f"归档时输入校验失败：{image.name}")
        settings["sha256"] = digest
        source = item.get("source_type")
        if source in ("ichoose", "ichoose_less"):
            item["selection"] = source
            item["origin"] = "Synthetic" if settings.get("metadata") else None
        else:
            item["origin"] = source
        if "image_shape" not in settings or "image_dtype" not in settings:
            pixels = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
            if pixels is None:
                raise ValueError(f"无法读取原图：{image}")
            settings.update(image_shape=list(pixels.shape), image_dtype=str(pixels.dtype))
        status = "unlabeled"
        if item.get("annotations"):
            path = resolve(item["annotations"])
            if path.suffix.lower() == ".json" and path.name != "metadata.json":
                raw = path.read_bytes()
                actual = sha256(raw).hexdigest()
                if settings.get("annotation_sha256", actual) != actual:
                    raise ValueError(f"归档时标注校验失败：{path.name}")
                settings["annotation_sha256"] = actual
                annotation = json.loads(raw.decode("utf-8-sig"))
                status = annotation_status(annotation, settings)
                if annotation.get("annotation_version"):
                    settings["annotation_version"] = annotation["annotation_version"]
        item["annotation_status"] = status
        counts[status] += 1
        for key in ("scene_id", "scene_seed", "original_scene"):
            if settings.get(key) is not None:
                item["scene_id"] = str(settings[key])
                break
    overview = {"images": len(samples), **counts}
    scenes = {(row.get("dataset"), row["scene_id"]) for row in samples if "scene_id" in row}
    if scenes:
        overview["known_scenes"] = len(scenes)
        overview["images_without_scene"] = sum("scene_id" not in row for row in samples)
    config["input_summary"] = overview


def prepare_archive(folder: Path, config: dict, config_path: Path) -> None:
    """Finalize new records once, before rendering. Reformatting never modifies run.json."""
    output = config["output"]
    group = Path(output["directory"]).parent.name
    config["question"] = group.removeprefix("研究问题_") if group != "随手试验" else None
    content = config["reader_report"]
    content["style"] = report_style(content)
    _register_inputs(folder, config_path.parents[1], config)
    files = output.get("samples") or {"001": output}
    roles = {k for row in files.values() for k in row
             if k.endswith(("_response", "_physical")) or k in ("pc", "oc", "response_carrier")}
    entry = config["method"].get("entry_point", "")
    semantics = {}
    for key in sorted(roles):
        if key in ("pc", "oc"):
            kind, scale = "component", "input"
        elif key.endswith("_physical") or (key == "target_response" and ".IPI." in entry):
            kind, scale = "reconstructed_intensity", "input"
        elif entry.endswith(".PCA双路LRSD_组合实验.run"):
            kind, scale = "reconstructed_intensity", "input"
        elif key == "supported_circle_response":
            kind, scale = "detection_score", "standardized"
        else:
            kind, scale = "response", "unverified"
        semantics[key] = {"kind": kind, "scale": scale}
    if semantics:
        output["roles"] = semantics
    record_path = folder / "run.json"
    columns = config.get("evaluation", {}).get("report_columns", [])
    record = json.loads(record_path.read_text(encoding="utf-8-sig"))
    rows = record.get("samples") or []
    by_id = {row["sample_id"]: row for row in rows if isinstance(row, dict) and "sample_id" in row}
    for item in config["inputs"].get("samples") or [config["inputs"]]:
        row = by_id.get(item.get("sample_id", "001"), record)
        if row.get("covered_shape"):
            item["settings"]["covered_shape"] = row["covered_shape"]
    if columns:
        for i, column in enumerate(columns):
            key = f"column_{i + 1}"
            record.setdefault("report_values", {})[key] = column.pop("values")
            column["value_key"] = key
        _atomic_text(record_path, json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        if "numerical_record_sha256" in output:
            output["numerical_record_sha256"] = sha256(record_path.read_bytes()).hexdigest()


def sample_folder(staging: Path, sample_id: str | None, role: str = "") -> Path:
    sample_id = sample_id or "001"
    if not re.fullmatch(r"[0-9]{3,}", sample_id) or role not in ("", "中间处理图", "最终目标响应图", "最终检测定位图"):
        raise ValueError(f"样本编号或图像类别无效：{sample_id}, {role}")
    relative = Path(f"样本_{sample_id}") / role
    (staging / relative).mkdir(parents=True, exist_ok=True)
    return relative


ESTIMATED_ROW_HEIGHT_PX = 64
GALLERY_HEIGHT_PX = 900
PREVIEW_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _thumbnails(images: list[Path], folder: Path) -> str:
    links = []
    for image in sorted(images):
        if not image.is_file() or image.suffix.lower() not in PREVIEW_SUFFIXES:
            continue
        path = quote(image.relative_to(folder).as_posix(), safe="/")
        title = re.sub(r"[\[\]|]", " ", image.stem.removesuffix("_预览"))
        # Native image tokens let VS Code resolve the preview relative to this Markdown file.
        links.append(f"[![{title}]({path})]({path})")
    return " ".join(links) or "—"


REPORT_TEMPLATE = "实验报告.template.md"
REPORT_MODES = ("A", "B")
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
    dataset = Path(item.get("dataset") or "").name
    is_synthetic = source.stem.startswith("D_") or item.get("settings", {}).get("metadata")
    short_name = source.parent.name if is_synthetic else source.stem
    label = item.get("name") or "_".join(filter(None, (dataset, short_name)))
    return f"{item['sample_id']} · {label}".replace("|", "／")


def _pictures(folder: Path, samples: list, output: dict, methods: tuple, labels: dict) -> dict:
    """Index stored previews once. Links and thumbnails use the same sample and method."""
    pictures = {}
    for item in samples:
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
        intermediate = files.get("intermediate")
        if not intermediate and len(output.get("intermediates", [])) == 1:
            intermediate = output["intermediates"][0]
        if isinstance(intermediate, str) and Path(intermediate).stem.endswith("_Identity"):
            preview = sample / "中间处理图" / (Path(intermediate).stem + "_预览.png")
            if preview.is_file():
                groups["直通结果"] = [preview]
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
        # Keep each preview tied to its stored role, including methods with many branches.
        for role in methods:
            path = files.get(role + "_response")
            if isinstance(path, str):
                stem = Path(path).stem
                matches = [pic for pic in groups["最终响应"]
                           if pic.stem.removesuffix("_预览") == stem and pic.suffix.lower() in PREVIEW_SUFFIXES]
                if matches:
                    groups[labels.get(role, role)] = matches
        groups = {key: [pic for pic in pics if pic.suffix.lower() in PREVIEW_SUFFIXES]
                  for key, pics in groups.items()}
        pictures[sample_id] = groups
    return pictures


def _sample_link(sid: str, pictures: dict) -> str:
    originals = pictures[sid].get("输入", [])
    if not originals:
        return f"{sid}（缺原图预览）"
    path = quote(f"{originals[0].parent.name}/{originals[0].name}", safe="/")
    return f"[{sid}](<{path}>)"


def _gallery(folder: Path, samples: list, pictures: dict, pair: tuple, labels: dict,
             changes: dict | None = None, guesses: dict | None = None, *, extra_methods=False, counts=None) -> str:
    rows = []
    used_columns = set()
    for item in samples:
        sid = item["sample_id"]
        groups = pictures[sid]
        if changes is not None and sid not in changes:
            continue
        label = _sample_link(sid, pictures) if extra_methods else _sample_label(item)
        if counts and sid in counts:
            label += "<br>" + counts[sid]
        if changes is not None:
            label = f"{_sample_link(sid, pictures)} · {changes[sid]}"
        rows.append((label, groups, sid))
        used_columns.update(key for key, pics in groups.items() if pics)
    if not rows:
        return ""
    order = ["输入", *(labels.get(role, role) for role in pair), *COMPONENT_COLUMNS.values()]
    trailing = ["最终响应", "定位"]
    extras = sorted(used_columns.difference(order, trailing))
    columns = [column for column in dict.fromkeys([*order, *extras, *trailing]) if column in used_columns]
    if pair:
        # Never substitute an unrelated response or localization for a missing method.
        columns = ([] if extra_methods else ["输入"]) + [labels.get(role, role) for role in pair]
    if not used_columns and changes is None:
        return ""
    headers = ["样本与实测事实" if changes is not None else "样本", *columns]
    if guesses:
        headers.append("猜测（未经验证）")
    table = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for label, groups, sid in rows:
        cells = []
        for column in columns:
            pictures = groups.get(column, [])
            if column == "最终响应" and pictures and any(groups.get(c) for c in COMPONENT_COLUMNS.values()):
                # Component studies already show the signal. Link the response copies and extra branches.
                if len(pictures) == 1:
                    cells.append(f"[放大](<{pictures[0].relative_to(folder).as_posix()}>)")
                else:
                    cells.append(f"[查看 {len(pictures)} 路](<{pictures[0].parent.relative_to(folder).as_posix()}/>)")
            else:
                cells.append(_thumbnails(pictures, folder))
        if guesses:
            cells.append(guesses.get(sid, "—"))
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
    optional = []
    for column in evaluation.get("report_columns") or []:
        if "value_key" in column:
            column = {**column, "values": record["report_values"][column["value_key"]]}
        optional.append(column)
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
                reason = "确认无目标" if item.get("annotation_status") == "negative" else "缺标注"
                cells.extend([f"未评（{reason}）"] * len(FIXED_METRICS))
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


def report_style(content: dict) -> str:
    """Legacy mode selects evidence, never a different layout."""
    if content.get("style"):
        if content["style"] not in REPORT_MODES:
            raise ValueError("报告格式须为 A 或 B。")
        return content["style"]
    if content.get("kind") == "quick":
        return "A"
    if content.get("kind") in ("comparison", "ablation", "parameter") or content.get("comparison"):
        return "B"
    return "A"


def _notes(value) -> list[str]:
    items = [value] if isinstance(value, str) else value or []
    return list(dict.fromkeys(" ".join(item.split()) for item in items if item.strip()))


def _comparison_points(record: dict):
    """Keep frozen confirmation points separate from retrospective curve selection."""
    from 评价体系.froc import FROC_COMPARISON_BUDGETS, select_froc_budget_point

    evaluation = record.get("evaluation") or {}
    froc = record.get("froc") or {}
    fixed = (record.get("fixed_points") or {}).get("confirmation") or evaluation.get("fixed_points")
    if fixed:
        group = froc.get("confirmation") or evaluation
        return group, "确认组 · 使用预先冻结的阈值", {role: [p] for role, p in fixed.items()}, True
    group = froc.get("synthetic", froc)
    points = {role: [select_froc_budget_point(curve, b) for b in FROC_COMPARISON_BUDGETS]
              for role, curve in (group.get("curves") or {}).items()}
    label = "合成组" if "synthetic" in froc else "本组"
    return group, f"{label} · 同批扫描回看", points, False


def _point_table(points: dict, labels: dict, frozen: bool) -> str:
    from 评价体系.froc import FROC_COMPARISON_BUDGETS

    def cell(point):
        if point is None:
            return "扫描未覆盖"
        return (format_detection_rate(point["tp"], point["tp"] + point["fn"])
                + f" · {point['fppi']:.3g} · {point['k']:g}")

    if frozen:
        lines = ["| 方法 | 检出率（命中/目标） | 实际 FPPI | 冻结 k | 满足的预算 |", "| --- | ---: | ---: | ---: | --- |"]
        for role, (p,) in points.items():
            name = labels.get(role, role)
            passed = "、".join(f"≤{b:g}" for b in FROC_COMPARISON_BUDGETS if p["fppi"] <= b) or "均超出"
            rate = format_detection_rate(p["tp"], p["tp"] + p["fn"])
            lines.append(f"| {name} | {rate} | {p['fppi']:.3g} | {p['k']:g} | {passed} |")
        note = "每图平均虚警数（FPPI）按 0.5 和 1 个/图检查，同一方法只用原冻结点。"
    else:
        lines = ["| 方法 | " + " | ".join(f"每图虚警 ≤ {b:g}" for b in FROC_COMPARISON_BUDGETS) + " |",
                 "| --- | --- | --- |"]
        for role, pair in points.items():
            lines.append(f"| {labels.get(role, role)} | " + " | ".join(map(cell, pair)) + " |")
        note = "每格依次为检出率（命中/目标）、实际每图虚警数和阈值系数 k。"
    return "\n".join(lines) + "\n\n" + note


def _comparison_examples(samples: list, points: dict, group: dict, labels: dict, frozen: bool):
    """Explain both directions at each common operating point, keeping the full denominator."""
    from 评价体系.froc import FROC_COMPARISON_BUDGETS

    left, right = points
    methods = f"{labels.get(left, left)} → {labels.get(right, right)}"
    included = group.get("included_samples")
    eligible = [s["sample_id"] for s in samples if included is None or s["sample_id"] in included]
    notes, breakdown = [], []
    selected = {}
    counts = {}
    for index, (a, b) in enumerate(zip(points[left], points[right])):
        setting = "冻结点" if frozen else f"每图虚警 ≤ {FROC_COMPARISON_BUDGETS[index]:g}"
        if not a or not b:
            notes.append(f"{setting} 缺少共同工作点。")
            continue
        rows, extremes, changed = {}, {}, set()
        for sid in eligible:
            x, y = ((p.get("samples") or {}).get(sid) for p in (a, b))
            if not all(row and row.get("tp") is not None and row.get("fp") is not None for row in (x, y)):
                continue
            rows[sid] = f"命中 {x['tp']} → {y['tp']}，虚警 {x['fp']} → {y['fp']}"
            for key, title in (("tp", "命中"), ("fp", "虚警")):
                delta = y[key] - x[key]
                if delta:
                    changed.add(sid)
                    direction = title + ("增加" if delta > 0 else "减少")
                    if direction not in extremes or abs(delta) > extremes[direction][0]:
                        extremes[direction] = (abs(delta), sid)
        if frozen:
            counts = rows
        if len(rows) != len(eligible) or not rows:
            notes.append(f"{setting} 有 {len(rows)}/{len(eligible)} 张可逐图对照。")
        if changed:
            notes.append(f"{setting}，{len(rows)} 张可比图中有 {len(changed)} 张的命中或虚警数发生变化。")
        if rows and not extremes:
            notes.append(f"{setting} 可比样本的命中数和虚警数相同，位置可能不同。")
        reasons = {}
        for direction, (_, sid) in extremes.items():
            reasons.setdefault(sid, []).append(direction + "最多")
        for sid, reason in reasons.items():
            selected.setdefault(sid, []).append(f"{setting} · {'、'.join(reason)}<br>{rows[sid]}")
        if rows:
            table = [f"**{setting}**", "", "| 样本 | 命中与虚警 |", "| --- | --- |"]
            table.extend(f"| [{sid}](<样本_{sid}/>) | {values} |" for sid, values in rows.items())
            breakdown.append("\n".join(table))
    changes = {sid: "<br>".join(lines) for sid, lines in selected.items()}
    if changes:
        notes.append("按命中和虚警的增减分别取变化最大的样本，并列按输入顺序。")
    detail = methods + "\n\n" + "\n\n".join(breakdown) if breakdown else ""
    return changes, " ".join(notes), detail, counts


def _group_hits(a, b, groups):
    """Each annotated frame must have exactly the registered ROI order."""
    if not isinstance(groups, list) or not groups or not a.get("samples") or a["samples"].keys() != (b.get("samples") or {}).keys():
        return []
    hits = []
    for point in (a, b):
        counts = [0] * len(groups)
        frames = 0
        for row in point["samples"].values():
            if row.get("fn") is None or row.get("matched_rois") is None:
                return []
            total = row["tp"] + row["fn"]
            matches = set(row["matched_rois"])
            if total not in (0, len(groups)) or len(matches) != row["tp"]:
                return []
            if any(i < 1 or i > total for i in matches):
                return []
            frames += int(total > 0)
            for i in matches:
                counts[i - 1] += 1
        if not frames or frames * len(groups) != point["tp"] + point["fn"] or sum(counts) != point["tp"]:
            return []
        hits.append(counts)
    for sid, x in a["samples"].items():
        y = b["samples"][sid]
        if x["tp"] + x["fn"] != y["tp"] + y["fn"]:
            return []
    return [(label, x, y, frames) for label, x, y in zip(groups, *hits)]


def _pair_results(pair, points, labels, frozen, groups):
    from 评价体系.froc import FROC_COMPARISON_BUDGETS

    def delta(x, y, unit=""):
        if x == y:
            return "持平"
        return ("↑ " if y > x else "↓ ") + f"{abs(y-x)}{unit}"

    conclusions, tables = [], []
    left, right = pair
    for index, (a, b) in enumerate(zip(points[left], points[right])):
        if not a or not b or any(p.get("fp") is None for p in (a, b)):
            continue
        n = a["tp"] + a["fn"]
        if n != b["tp"] + b["fn"]:
            return "两种方法的目标数不同，无法直接比较。", ""
        setting = "" if frozen else f"每图虚警 ≤ {FROC_COMPARISON_BUDGETS[index]:g} 时，"
        lines = [f"| 评价指标 | {labels.get(left,left)} | {labels.get(right,right)} | 变化 |",
                 "| --- | ---: | ---: | ---: |"]
        x, y = a["tp"], b["tp"]
        if n:
            arrow = "↑" if y > x else "↓"
            change = f"{arrow} {abs(y-x)*100/n:.2f} 个百分点" if x != y else "持平"
            lines.extend([f"| 检出率 | {100*x/n:.2f}% | {100*y/n:.2f}% | {change} |",
                          f"| 命中数 | {x}/{n} | {y}/{n} | {delta(x,y)} |"])
        else:
            lines.append("| 检出率 | 无目标 | 无目标 | — |")
        subgroups = _group_hits(a, b, groups)
        for name, old, new, count in subgroups:
            lines.append(f"| {name}命中 | {old}/{count} | {new}/{count} | {delta(old,new)} |")
        u, v = a["fp"], b["fp"]
        lines.append(f"| 虚警数 | {u} 次 | {v} 次 | {delta(u,v,' 次')} |")
        fp = "虚警数持平"
        if u != v:
            size = f"{abs(v-u)/u:.1%}" if u else f"{v} 次"
            fp = f"虚警{'减少' if v < u else '增加'} {size}（{u} → {v} 次）"
        hit = "命中数持平" if x == y else f"{'多' if y>x else '少'}检出 {abs(y-x)} 个目标"
        if subgroups and y < x:
            # Only attribute a lost target when individual matched indices establish its identity.
            lost, gained = [], []
            for sid, previous in a["samples"].items():
                old = set(previous["matched_rois"])
                new = set(b["samples"][sid]["matched_rois"])
                lost.extend(groups[i - 1] for i in old - new)
                gained.extend(new - old)
            if not gained and len(set(lost)) == 1:
                hit = f"额外漏检 {len(lost)} 个{lost[0]}"
        conclusions.append(setting + fp + ("，" + hit if n else "") + "。")
        tables.append((f"**{setting[:-2]}**\n\n" if setting else "") + "\n".join(lines))
    return " ".join(conclusions), "\n\n".join(tables)


def _section_table(content: dict) -> str:
    # Specialized photometry studies already supply a measurement table per study.
    sections = content.get("sections", [])
    for section in sorted(sections, key=lambda s: s["title"] != content.get("primary_section")):
        table = re.search(r"(?m)^\|[^\n]+\n\|[ :|\-]+\n(?:\|[^\n]+(?:\n|$))+", section["body"])
        if table:
            return f"**{section['title']}**\n\n" + table[0].strip()
    return ""


def _fold(label: str, body: str, *, expanded: bool = False) -> str:
    opening = "<details open>" if expanded else "<details>"
    return f"{opening}\n<summary>{label}</summary>\n\n{body}\n\n</details>" if body else ""


def _link_mentions(text: str, pictures: dict) -> str:
    """Only explicit sample references, never a threshold, year or experiment number."""
    def link(match):
        sid = match["id"]
        if sid not in pictures:
            return match[0]
        return match["prefix"] + _sample_link(sid, pictures)

    return re.sub(r"(?P<prefix>样本\s*|(?<![\d.])(?=\d+\s*号))"
                  r"(?P<id>\d+)(?!\d)", link, text)


def _findings(folder, samples, pictures, roles, labels, content, changes, caption):
    facts = changes.copy()
    guesses = {}
    for entry in content.get("findings", []):
        sid = entry["sample_id"]
        if sid not in pictures:
            raise ValueError(f"实验发现引用了未知样本 {sid}，请核对输入编号。")
        fact = " ".join(entry["fact"].split()).replace("|", "／")
        if not fact:
            raise ValueError(f"样本 {sid} 的实验发现缺少实测事实。")
        facts[sid] = "<br>".join(filter(None, (facts.get(sid), fact)))
        guess = " ".join(entry.get("guess", "").split()).replace("|", "／")
        if guess:
            guesses[sid] = "<br>".join(filter(None, (guesses.get(sid), guess)))
    table = _gallery(folder, samples, pictures, roles, labels, facts, guesses) if facts else ""
    parts = [caption, table]
    for note in _notes(content.get("analysis")):
        parts.append("- " + _link_mentions(note, pictures))
    for guess in _notes(content.get("guess")):
        parts.append("**猜测（未经验证）**　" + _link_mentions(guess, pictures))
    return "\n\n".join(filter(None, parts))


def render_report(folder: Path, config: dict, config_path: Path, template_dir: Path) -> str:
    content = config["reader_report"]
    style = report_style(content)
    layout = (template_dir / REPORT_TEMPLATE).read_text(encoding="utf-8-sig")
    record_path = folder / "run.json"
    record = json.loads(record_path.read_text(encoding="utf-8-sig")) if record_path.is_file() else {}
    summary = content.get("summary", "").strip()
    confirmed = content.get("confirmed", "").strip()
    comparison = content.get("comparison", "").strip()
    samples = _input_samples(config["inputs"])
    labels = content.get("labels", {})
    group, scope, points, frozen = _comparison_points(record) if style == "B" else ({}, "", {}, False)
    if style == "B" and not (comparison or points or content.get("kind") in ("comparison", "ablation", "parameter")):
        raise ValueError("B 版需要比较对象，请填写 reader_report.comparison 或传 --comparison。")

    requested = list(dict.fromkeys(content.get("focus_roles") or []))
    focus = {key: points[key] for key in requested if key in points} or points
    pair = tuple(requested[:2]) if requested else tuple(points)
    if len(pair) != 2 or not all(k in points for k in pair):
        pair = ()
    headline = " ".join(summary.split())
    pair_table = ""
    changes, caption, breakdown, counts = {}, "", "", {}
    if pair:
        changes, caption, breakdown, counts = _comparison_examples(
            samples, {key: points[key] for key in pair}, group, labels, frozen
        )
        brief, pair_table = _pair_results(pair, points, labels, frozen, content.get("roi_groups"))
        headline = brief or headline
    conditions = [f"{len(samples)} 张图像"]
    overview = config.get("input_summary", {})
    if overview.get("known_scenes") and not overview.get("images_without_scene"):
        conditions[0] = f"{overview['known_scenes']} 个场景，共 {len(samples)} 张图像"
    if points:
        if pair and frozen:
            totals = {points[key][0]["tp"] + points[key][0]["fn"] for key in pair}
            if len(totals) == 1:
                conditions[0] += f"，评价覆盖 {totals.pop()} 个目标"
        conditions.append(scope)
        if "included_samples" in group and len(group["included_samples"]) != len(samples):
            conditions.append(f"纳入 {len(group['included_samples'])} 张")
    if pair and frozen:
        conditions.append("阈值系数 k 为 " + "，".join(
            f"{labels.get(key, key)} {points[key][0]['k']:g}" for key in pair))
    if comparison and style == "B":
        conditions.append(comparison)
    elif not points and config.get("sample_short_name"):
        short_name = re.sub(r"_?\d+张$", "", config["sample_short_name"])
        if short_name:
            conditions.append(short_name)

    full = _evaluation_table(config, record)
    metrics = _point_table(focus, labels, frozen) if points else ""
    if not metrics and style == "B":
        metrics = _section_table(content)
    metrics = metrics or full
    long_sheet = len(samples) * ESTIMATED_ROW_HEIGHT_PX > GALLERY_HEIGHT_PX
    warnings = _notes(content.get("warnings"))
    if pair and frozen and points[pair[0]][0]["k"] != points[pair[1]][0]["k"]:
        warnings.append("两种方法的阈值不同，无法单独判断方法改动对结果的影响。")
    if points and any(key not in points for key in requested):
        warnings.append("预设对照方法的记录不全，未改用其他方法选图。")
    if group.get("excluded_samples"):
        warnings.append(f"本组有 {len(group['excluded_samples'])} 张图未纳入，见数值记录。")
    if not record_path.is_file():
        warnings.append("数值记录缺失，请核对归档。")
    if not metrics and style == "B":
        warnings.append("没有保存可对照的指标，不能判断检测优劣。")

    roles = tuple(requested) if style == "A" and len(requested) == 1 else pair
    methods = tuple(dict.fromkeys([*roles, *points]))
    pictures = _pictures(folder, samples, config["output"], methods, labels)
    result = []
    main_table = pair_table
    if pair_table:
        result.append(_fold("全部方法的指标对照", _point_table(points, labels, frozen)))
    elif metrics:
        title = "指标对照" if style == "B" else "逐图评价"
        if long_sheet and metrics == full:
            result.append(_fold("展开整组逐图评价", full))
        else:
            main_table = f"### {title}\n\n{metrics}"
        if len(points) > len(focus):
            result.append(_fold("全部方法的指标对照", _point_table(points, labels, frozen)))
    if full and full != metrics:
        result.append(_fold("全部样本的逐图评价", full))
    if budget_comparison := _single_image_froc_comparison(record):
        result.append(_fold("单图虚警预算对照", budget_comparison))

    # Rows compare outputs for one input, columns follow one method across the batch.
    sheet = _gallery(folder, samples, pictures, roles, labels, counts=counts)
    images = ""
    if sheet:
        title = f"整组原图和处理结果（{len(samples)} 张，按输入顺序）"
        groups = [_fold(title, sheet, expanded=not long_sheet)]
        others = [role for role in points if role not in roles]
        if roles and others:
            other = _gallery(folder, samples, pictures, tuple(others), labels, extra_methods=True)
            groups.append(_fold(f"查看其他 {len(others)} 种方法", other))
        images = "## 二、图像结果\n\n" + "\n\n".join(groups)

    findings = _findings(folder, samples, pictures, roles, labels, content, changes, caption)
    if breakdown:
        findings += "\n\n" + _fold("同一工作点的逐图命中和虚警", breakdown)
    # Keep study-specific text accessible without repeating the configuration or the main table.
    notes = []
    for text in (summary, confirmed):
        if text and " ".join(text.split()) != headline and text not in notes:
            notes.append(text)
    if scope_note := content.get("uncertain", "").strip():
        notes.append("**适用范围**　" + scope_note)
    for section in content.get("sections", []):
        body = section["body"].strip()
        if body and body not in metrics:
            notes.append(f"**{section['title']}**\n\n{body}")
    if notes:
        findings += "\n\n" + _fold("补充观察与适用范围", "\n\n".join(notes))
    references = [f"[实验配置](<../../../实验管理/{config_path.name}>)"]
    if record_path.is_file():
        references.append("[完整数值](run.json)")
    references.extend(["[全部样本](./)", "[按编号查询](../../报告模板/README.md)"])
    question = " ".join(content.get("research_question", "").split())
    fields = {
        "title": content.get("title") or f"{config['experiment_id']} · {config['purpose']}",
        "question": f"### {question}" if question else "",
        "conclusion": f"> **{headline}**" if headline else "",
        "metrics": main_table,
        "conditions": "\n".join("- " + " ".join(c.split()) for c in conditions if c),
        "limitations": "> ⚠️ **结论限制**\n>\n> " + " ".join(dict.fromkeys(warnings)) if warnings else "",
        "additional": "\n\n".join(result), "images": images,
        "findings": "## 三、实验发现\n\n" + findings.strip() if findings.strip() else "",
        "references": " · ".join(references),
    }
    slots = re.findall(r"\{\{(\w+)\}\}", layout)
    if slots != list(fields):
        raise ValueError("统一报告模板的字段缺失、重复或顺序错误，请核对模板版本。")
    markdown = re.sub(r"\{\{(\w+)\}\}", lambda m: fields[m[1]], layout)
    return re.sub(r"\n{3,}", "\n\n", markdown).strip() + "\n"


def publish_brief(folder: Path, report: Path, config: dict, config_path: Path, *, summary: str,
                  confirmed: str, comparison: str = "", sections: list[dict] | None = None,
                  kind: str | None = None, labels: dict | None = None,
                  focus_roles: tuple[str, ...] = ()) -> None:
    config["reader_report"] = {"kind": kind or ("comparison" if comparison else "quick"),
                               "summary": summary, "confirmed": confirmed}
    if labels:
        config["reader_report"]["labels"] = labels
    if focus_roles:
        config["reader_report"]["focus_roles"] = list(focus_roles)
    if sections:
        config["reader_report"]["sections"] = sections
    if comparison:
        config["reader_report"]["comparison"] = comparison
    prepare_archive(folder, config, config_path)
    _atomic_text(report, render_report(folder, config, config_path, TEMPLATE_DIR))
    validate_outputs(folder, config["output"])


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
    content["style"] = style or report_style(content)
    if comparison is not None:
        content["comparison"] = comparison
    validate_outputs(folder, config["output"])
    markdown = render_report(folder, config, config_path, root / "输出与评价" / "报告模板")
    if report.is_file() and "question" not in config and "previous_report_markdown" not in config:
        config["previous_report_markdown"] = report.read_text(encoding="utf-8")
    _atomic_text(config_path, json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    _atomic_text(report, markdown)


def summary(config: dict) -> dict:
    return {
        "experiment": config["experiment_id"], "question": config.get("question"),
        "recorded_summary": (config.get("reader_report") or {}).get("summary"),
        "inputs": config.get("input_summary", {"images": len(_input_samples(config["inputs"]))}),
        "report": config["output"]["report"], "replay_recorded": bool(config.get("replay")),
    }


def compare_records(left: dict, right: dict) -> dict:
    """Conservative preflight on recorded facts. No file writes or solver calls."""
    from collections import defaultdict

    def index(config):
        groups = defaultdict(list)
        for sample in _input_samples(config["inputs"]):
            settings = sample.get("settings") or {}
            key = settings.get("sha256") or settings.get("image_sha256") or settings.get("input_sha256")
            if key:
                groups[key].append(sample)
        return groups

    a, b = index(left), index(right)
    issues = []
    pairs = []
    fields = {"annotation_sha256": "标注校验值", "covered_shape": "有效区域",
              "crop_xyxy_exclusive": "裁剪范围", "grayscale": "灰度转换"}
    for key in sorted(a.keys() & b.keys()):
        if len(a[key]) != 1 or len(b[key]) != 1:
            issues.append(f"{key[:12]} 同一原图多次出现，需按分支或裁剪范围核对")
            continue
        first, second = a[key][0], b[key][0]
        pair = [first["sample_id"], second["sample_id"]]
        pairs.append(pair)
        for field, title in fields.items():
            x, y = (item["settings"].get(field) for item in (first, second))
            if x != y or (x is None and field in ("annotation_sha256", "covered_shape")):
                issues.append(f"{pair[0]}/{pair[1]} {title}缺失或不同")
        if any(row.get("annotation_status") not in ("positive", "negative") for row in (first, second)):
            issues.append(f"{pair[0]}/{pair[1]} 标注状态待核实")
        elif first["annotation_status"] != second["annotation_status"]:
            issues.append(f"{pair[0]}/{pair[1]} 标注状态不同")
    if not pairs or any(len(pairs) != len(_input_samples(c["inputs"])) for c in (left, right)):
        issues.append("未完整配对，不能直接比较整组汇总")
    for name, extract in (
        ("边缘模式", lambda c: c["method"].get("parameters", {}).get("boundary_mode")),
        ("指标版本", lambda c: c.get("evaluation", {}).get("version")),
        ("评价设置", lambda c: c.get("evaluation", {}).get("settings")),
        ("评价指标", lambda c: c.get("evaluation", {}).get("metrics")),
        ("响应与尺度", lambda c: c["output"].get("roles")),
    ):
        x, y = extract(left), extract(right)
        if not x or x != y:
            issues.append(f"{name}缺失或不同")
    if any(role.get("scale") in (None, "unverified") for c in (left, right)
           for role in c["output"].get("roles", {}).values()):
        issues.append("存在尺度未核实的响应，不能据此比较 BSF")
    return {"images": [len(_input_samples(c["inputs"])) for c in (left, right)],
            "matched_images": len(pairs), "issue_count": len(issues), "examples": issues[:5],
            "review": "仅核对记录。另查指标适用范围、阈值来源及场景独立性。"}


def _read_config(path: Path, root: Path) -> dict:
    path = path.resolve()
    if path.suffix.lower() == ".md" and path.is_relative_to((root / "输出与评价").resolve()):
        # Experiment IDs are only unique within a method.
        exp = re.match(r"EXP_[0-9]{4}", path.parent.name)
        if exp:
            for candidate in (root / "实验管理").glob(f"*_{exp[0]}.yaml"):
                config = json.loads(candidate.read_text(encoding="utf-8-sig"))
                if (root / config["output"]["report"]).resolve() == path:
                    return config
        raise ValueError("未找到与报告路径对应的配置，请改用实验管理中的 YAML。")
    if path.parent != (root / "实验管理").resolve() or path.suffix.lower() != ".yaml":
        raise ValueError("请选择本项目的实验 YAML 或已归档的报告。")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_report(path: Path, root: Path) -> None:
    """Compare a published report with the current rules, without modifying any files."""
    if path.suffix.lower() != ".yaml":
        raise ValueError("请提供待检查新报告的实验 YAML。")
    config = _read_config(path, root)
    folder = (root / config["output"]["directory"]).resolve()
    report = (root / config["output"]["report"]).resolve()
    if not folder.is_relative_to((root / "输出与评价").resolve()) or report.parent != folder:
        raise ValueError("报告路径与实验归档不一致。")
    actual = report.read_text(encoding="utf-8-sig")
    expected = render_report(folder, config, path, root / "输出与评价" / "报告模板")
    if actual != expected:
        raise ValueError("报告与当前模板或实验记录不一致，请核对来源。未修改任何文件。")
    for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", actual):
        image = (folder / unquote(target)).resolve()
        if not image.is_relative_to(folder) or not image.is_file():
            raise ValueError(f"找不到本实验的预览图 {target}")


def _lookup(data, field: str):
    for key in field.split("."):
        if isinstance(data, dict) and key in data:
            data = data[key]
        elif isinstance(data, list) and key.isascii() and key.isdigit() and int(key) < len(data):
            data = data[int(key)]
        else:
            choices = "、".join(list(data)[:16]) if isinstance(data, dict) else ""
            raise ValueError(f"未找到字段 {key}。请核对路径，当前可选键 {choices or '无'}。")
    return data


def query_data(config: dict, root: Path, sample_id: str | None = None, field: str | None = None):
    """Read saved files only. This path never renders, evaluates, or starts a solver."""
    output = config["output"]
    directory = (root / output["directory"]).resolve()
    record_path = (root / (output.get("numerical_record") or directory / "run.json")).resolve()
    if not directory.is_relative_to((root / "输出与评价").resolve()) or record_path.parent != directory:
        raise ValueError("数值记录必须在本次归档内。")
    samples = _input_samples(config["inputs"])
    files = output.get("samples") or {"001": {k: v for k, v in output.items()
             if k not in ("directory", "report", "numerical_record", "roles")}}
    available = record_path.is_file()
    record = json.loads(record_path.read_text(encoding="utf-8-sig")) if available else {}
    if not sample_id and not field:
        return {"report": output["report"], "numerical_record": str(record_path) if available else None,
                "keys": list(record), "sample_ids": [s["sample_id"] for s in samples],
                "file_roles": sorted({k for row in files.values() for k in row}),
                "columns": [c["title"] for c in config.get("evaluation", {}).get("report_columns", [])]}
    if sample_id:
        item = next((x for x in samples if x["sample_id"] == sample_id), None)
        if not item:
            raise ValueError(f"未找到样本 {sample_id}，请用 --list-data 查看已有编号。")
        rows = record.get("samples") or []
        row = next((x for x in rows if isinstance(x, dict) and x.get("sample_id") == sample_id), None)
        if not rows and len(samples) == 1 and available:
            row = {k: v for k, v in record.items() if k not in ("technical_markdown", "report_values")}
        columns = {}
        for col in config.get("evaluation", {}).get("report_columns", []):
            values = col.get("values", record.get("report_values", {}).get(col.get("value_key"), {}))
            if sample_id in values:
                columns[col["title"]] = values[sample_id]
        view = {"input": item, "files": files.get(sample_id, {}), "record": row, "metrics": columns}
        fixed = (record.get("evaluation") or {}).get("fixed_points") or {}
        groups = {"confirmation": fixed} if fixed else record.get("fixed_points", {})
        for name, methods in groups.items():
            for method, point in methods.items():
                if isinstance(point, dict) and sample_id in point.get("samples", {}):
                    view.setdefault("fixed_points", {}).setdefault(name, {})[method] = point["samples"][sample_id]
        if not available:
            view["warning"] = "未找到数值记录，请检查本地归档和备份。"
        if field and field.split(".")[0] == "record" and row is None:
            raise ValueError("没有对应的逐图记录，请用 --list-data 核对整组记录及备份。")
        return _lookup(view, field) if field else view
    if not available:
        raise ValueError("未找到数值记录，请检查本地归档和备份。")
    return _lookup(record, field)


def main():
    parser = argparse.ArgumentParser(description="只读查询、显式重排或创建已确认名称的研究问题目录")
    parser.add_argument("config", nargs="?", type=Path, help="实验 YAML，查询时也可用报告路径")
    parser.add_argument("--style", choices=REPORT_MODES, help="使用统一模板重排，A 取单方案数据，B 取对照数据")
    parser.add_argument("--comparison", help="B 的比较对象与条件")
    query = parser.add_mutually_exclusive_group()
    query.add_argument("--check-report", action="store_true", help="只读检查新报告与模板、数据和预览图")
    query.add_argument("--summary", action="store_true", help="查看实验摘要")
    query.add_argument("--compare", type=Path, help="核对另一份实验配置")
    query.add_argument("--list-data", action="store_true", help="列出可查字段和样本")
    query.add_argument("--create-question", help="仅在用户选定题名后创建目录")
    parser.add_argument("--sample", help="只查一个样本，如 035")
    parser.add_argument("--get", help="读取指定字段，如 evaluation.fixed_points.circle_split")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    lookup = args.sample is not None or args.get is not None
    editing = args.style is not None or args.comparison is not None
    if args.sample == "" or args.get == "":
        parser.error("样本编号和查询字段不能为空。")
    if args.create_question is not None:
        if args.config or editing or lookup:
            parser.error("创建问题目录须单独执行。")
        print(create_question(root, args.create_question))
        return
    if not args.config:
        parser.error("请提供实验配置或报告路径。")
    if args.check_report:
        if lookup or editing:
            parser.error("检查报告不能同时查询样本或重排。")
        check_report(args.config, root)
        print("报告与当前模板和记录一致，已核对内嵌图片路径。")
        return
    if lookup and (args.summary or args.compare or args.list_data):
        parser.error("--sample 和 --get 仅用于读取已保存的数据。")
    if editing:
        if lookup or args.summary or args.compare or args.list_data:
            parser.error("只读查询不能同时重排报告。")
        compose(args.config, root, args.style or "B", args.comparison)
        return
    config = _read_config(args.config, root)
    if args.compare:
        result = compare_records(config, _read_config(args.compare, root))
    elif args.summary:
        result = summary(config)
    else:
        result = query_data(config, root, args.sample, args.get)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from None
