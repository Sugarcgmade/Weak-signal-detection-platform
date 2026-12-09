"""将同图四路结果填入当前多图实验报告模板。"""

from pathlib import Path

from AlgorithmLibrary.Common.archive import format_detection_rate, format_detection_result
from AlgorithmLibrary.IPI.run import BATCH_REPORT_TEMPLATE, METRIC_VERSION, STOP_LABELS, TIFF_SUFFIXES, preview_path, project_path

from 评价体系.froc import FROC_COMPARISON_BUDGETS, select_froc_budget_point

from .run import METHOD_DIR, ROLES


def response_link(path: Path) -> str:
    png = preview_path(path).as_posix()
    return f"[![响应](<{png}>)](<{png}>)<br>[TIFF](<{path.as_posix()}>)"


def froc_tables(froc: dict, parameters: dict) -> list[str]:
    samples = "、".join(froc["included_samples"])
    count = froc["truth_count"]
    ranges = "、".join(f"{start}–{stop}（步长 {step}）" for start, stop, step in parameters["froc_k_ranges"])
    curves = froc["curves"]
    lines = [f"纳入 {samples}，共 {len(froc['included_samples'])} 张图、{count} 个目标。"
             f"四路共用分段步长设置 {ranges}。本组实际扫描终点为 $k={froc['max_k_endpoint']:g}$。",
             "以下为本组扫描回看。每档预算内先选检出率最高的点，再选虚警数最少的点，最后取较大的 k。",
             "", "每格给出整组目标检出率 $P_d$、实际 FPPI 和取用的 k。", "",
             "| FPPI 预算（个/图） | IPI | 仅 OC | 仅 PC | OC＋PC |", "| ---: | ---: | ---: | ---: | ---: |"]
    for budget in FROC_COMPARISON_BUDGETS:
        points = (select_froc_budget_point(curves[role], budget) for role in ROLES)
        cells = " | ".join(format_operating_point(point) for point in points)
        lines.append(f"| ≤ {budget:g} | {cells} |")
    if froc["excluded_samples"]:
        lines.extend(["", "四路共同剔除 " + "、".join(f"{key}（{reason}）" for key, reason in froc["excluded_samples"].items()) + "。"])
    return lines


def format_operating_point(point: dict | None) -> str:
    if point is None:
        return "扫描未覆盖"
    rate = format_detection_rate(point["tp"], point["tp"] + point["fn"])
    return f"{rate} · {point['fppi']:.3g} 个/图（虚警数 {point['fp']}） · k={point['k']:g}"


def format_peak_stratum(point: dict, rows: list[dict], roi_number: int) -> str:
    samples = point["samples"]
    truth_ids = [row["sample_id"] for row in rows
                 if row["sample_id"] in samples and len(row["roi_boxes_xyxy"]) >= roi_number]
    hits = sum(roi_number in samples[sid]["matched_rois"] for sid in truth_ids)
    return format_detection_rate(hits, len(truth_ids))


def format_condition_detection(samples: dict, sample_ids: set[str]) -> str:
    counts = [point for sample_id, point in samples.items() if sample_id in sample_ids]
    if not counts:
        return "未评"
    tp = sum(point["tp"] for point in counts)
    fp = sum(point["fp"] for point in counts)
    fn = sum(point["fn"] for point in counts)
    return format_detection_result({"tp": tp, "fp": fp, "fn": fn, "fppi": fp / len(counts)})


def format_metric(value: float | None) -> str:
    return "未定义" if value is None else f"{value:.4g}"


def make_report(experiment_id: str, config_path: Path, method: dict, ipi: dict,
                rows: list[dict], froc: dict, sections: list[tuple[str, str]]) -> str:
    params = ipi["parameters"]
    conditions = [
        f"- 对照同一块矩阵直接走 IPI，以及 PCA 拆分后各自 LRSD、稀疏矩阵相加再重建。"
        f"方案 v{method['method_version']}，{len(rows)} 张图。 [实验配置](<../../../{project_path(config_path)}>) · "
        f"[数值与迭代记录](run.json) · [方案记录](<../../../{project_path(METHOD_DIR / 'METHOD_RECORD.md')}>)",
        f"- 窗口 {params['patch_height']}×{params['patch_width']}，纵横步长 {params['y_step']}、{params['x_step']}，"
        f"中心化 PCA 保留 {method['parameters']['n_components']} 个主方向，均值归入 PC。"
        "同一原始 MM 一次归一化，同图沿用一个 λ。APG 采用 IPI 的默认规则，各路的 μ 初值和下限由各自的谱决定。",
        "- 使用已归档的原版 IPI 浮点响应作为基线。基线按图核对原图 SHA-256、IPI 版本、参数及有效覆盖区。"
        "两路稀疏矩阵保留符号后相加，四路图都用原灰度单位。",
        f"- 逐框用 {METRIC_VERSION}，比例环为 1.5 和 4.0。各路共用原图、有效覆盖区和标注。"
        "组级 FROC 使用同一亮目标阈值规则及 NCE ≤ 0.5 的一对一匹配。",
        "- [组级 FROC](#组级-froc) · [四路目标区放大](#四路目标区放大)",
    ]
    inputs = ["| 样本编号与短名 | 输入及标注 | 宽×高 · MM 形状 | IPI 基线 |", "| --- | --- | --- | --- |"]
    solvers = ["### 逐路停止情况", "", "残差按各路自身 MM 的 Frobenius 范数归一化。", "",
               "| 样本编号与短名 | 路线 | 迭代 | 停止原因 | $L$ 的秩 | 相对残差 |", "| --- | --- | ---: | --- | ---: | ---: |"]
    scores = ["### 逐框 SCRG 与 BSF", "",
              "邻域标准差为零等情形按评价定义标为未定义。框序号对应原标注和放大图。", "",
              "| 样本编号与短名 | 框号 | 路线 | 原图 SCR | 响应 SCR | SCRG | 局部 BSF | 全局 BSF |",
              "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    visuals = ["### 四路目标区放大", "",
               "每行用同一裁剪和最近邻放大，橙框是原标注。四列稀疏响应共用对称灰度刻度，零为中灰。"
               "原图列使用原图的显示刻度。具体裁剪和刻度也记录在 `run.json`。", ""]
    images = ["### 全图响应", "",
              "同一原图的所有响应共用一个对称灰度刻度。未覆盖区填零，预览显示为黑边。TIFF 保存有符号 float64 数值。", "",
              "| 样本编号与短名 | 全图范围 | IPI | 仅 OC | 仅 PC | OC＋PC |", "| --- | ---: | --- | --- | --- | --- |"]
    for row in rows:
        sample = f"{row['sample_id']} · {row['name']}"
        height, width = row["input_shape"]
        matrix_rows, matrix_columns = row["matrix_shape"]
        baseline = row["baseline"]
        label = baseline["experiment_id"] + (f" · {baseline['sample_id']}" if baseline["sample_id"] is not None else "")
        original = Path(row["original"])
        source_link = f"[原图](<{original.as_posix()}>)"
        if original.suffix.lower() in TIFF_SUFFIXES:
            source_link += f" · [PNG](<{preview_path(original).as_posix()}>)"
        inputs.append(f"| {sample} | {source_link} · [标注](<../../../{row['annotation']}>) | "
                      f"{width}×{height} · {matrix_rows}×{matrix_columns} | [{label}](<../../../{baseline['report']}>) |")
        diagnostics = [("IPI", baseline["stop_reason"], baseline["final_iteration"])]
        for role in ("OC", "PC"):
            trace = row["decomposition"]["apg"][role]
            diagnostics.append((role, trace["stop_reason"], trace["trace"][-1]))
        for role, stop, last in diagnostics:
            solvers.append(f"| {sample} | {role} | {last['iteration']} | {STOP_LABELS[stop]} | "
                           f"{last['rank']} | {last['relative_patch_residual']:.2%} |")
        metric_names = ("scr_in", "scr_out", "scrg", "bsf_local", "bsf_global")
        for index in range(len(row["roi_boxes_xyxy"])):
            for role, label in ROLES.items():
                metric = row["roi_scores"][role][index]
                cells = " | ".join(format_metric(metric[key]) for key in metric_names)
                scores.append(f"| {sample} | {index + 1} | {label} | {cells} |")
        chart = row["detail"]["path"]
        scale = row["detail"]["sparse_display_range"][1]
        visuals.extend([f"**{sample}**（稀疏响应 ±{scale:.5g}）", "", f"[![{sample} 四路对照](<{chart}>)](<{chart}>)", ""])
        cells = " | ".join(response_link(Path(row["output"][role]["response"])) for role in ROLES)
        images.append(f"| {sample} | ±{row['display_range'][1]:.5g} | {cells} |")

    box_count = sum(len(row["roi_boxes_xyxy"]) for row in rows)
    results = [f"处理 {len(rows)} 张图，对 {box_count} 个标注框逐路计算评价。两张合成图是同一场景的亮度变体。", ""]
    results.extend(["### 组级 FROC", "", *froc_tables(froc, method["parameters"]), "", *solvers, "", *scores])
    count = froc["truth_count"]
    summary = [
        "| FPPI 预算（个/图） | IPI → 双路相加 $P_d$ | 仅 OC → 双路相加 $P_d$ |",
        "| ---: | ---: | ---: |",
    ]
    points = froc["operating_points"]
    for i, fused in enumerate(points["sum"]):
        ipi_point, oc_point = points["ipi"][i], points["oc"][i]
        ipi_rate, oc_rate, fused_rate = (format_detection_rate(point["tp"], count)
                                         for point in (ipi_point, oc_point, fused))
        summary.append(f"| ≤ {fused['budget']:g} | {ipi_rate} → {fused_rate} | {oc_rate} → {fused_rate} |")
    summary.extend(["", "不同 FPPI 预算会改变各路可选阈值。逐图命中数、虚警数、漏检数和命中框号见数值记录。"])
    content = {"conditions": conditions, "samples": inputs, "results": results, "visuals": [*visuals, *images],
               "observations": summary}
    heading = [f"# PCA 双路 LRSD 组合实验 {experiment_id}",
               f"采用模板 [{BATCH_REPORT_TEMPLATE.name}](../../报告模板/{BATCH_REPORT_TEMPLATE.name})。"]
    heading.extend(f"{section}\n\n" + "\n".join(content[key]) for section, key in sections if key in content)
    return "\n\n".join(heading) + "\n"
