"""Build the two follow-up reports from paired trials and published sample images."""

from html import escape
from pathlib import Path
from statistics import mean
from urllib.parse import quote


def table(headings, rows):
    lines = [headings, ["---"] * len(headings), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def response_table(record, methods):
    rows = []
    for sample in record["samples"]:
        cells = [sample["sample_id"] + " · " + sample["name"].split(" · seed")[0]]
        for key, label in methods.items():
            raw = sample["files"].get("response_" + key)
            if raw is None:
                cells.append("—")
                continue
            path = Path(raw)
            preview = quote(path.with_name(path.stem + "_预览.png").as_posix(), safe="/")
            cells.append(f'<a href="{preview}"><img src="{preview}" width="90" alt="{escape(label)}"></a>')
        rows.append(cells)
    return table(["代表样本", *methods.values()], rows)


def interval(stats, key, scale, decimals):
    lo, hi = stats[key]
    return (f"{scale*stats['mean']:+.{decimals}f} "
            f"[{scale*lo:+.{decimals}f}, {scale*hi:+.{decimals}f}]")


REFERENCES = {
    "title": "方法和已有工作",
    "body": "[实验假设、指标和复现命令](<../../../AlgorithmLibrary/传感器噪声秩结构预研/METHOD_RECORD.md>) · "
            "[文献对照](<../../../AlgorithmLibrary/传感器噪声秩结构预研/文献对照.md>)",
}


def halo_report(record):
    settings = record["settings"]
    conditions = record["summary"]["conditions"]
    labels = {key: value["name"] for key, value in settings["conditions"].items()}
    variants = record["protocol"]["variants"]
    flux = "target_flux_absolute_relative_error"
    center = "true_hot_center_rmse_to_nohot"

    def value(condition, method, metric):
        return conditions[condition]["methods"][method]["measurements"][metric]["mean"]

    def paired(condition, method, metric):
        return conditions[condition]["paired_differences"][method]["measurements"][metric]

    flux_table, center_table, pair_table = [], [], []
    for key, name in labels.items():
        flux_values = [value(key, method, flux) for method in variants]
        centers = [value(key, method, center) for method in variants]
        if flux_values[0] is not None:
            flux_table.append([name, *[f"{v:.2%}" for v in flux_values]])
        if centers[0] is not None:
            center_table.append([name, *[f"{v:.5f}" for v in centers]])
        if flux_values[0] is not None and centers[0] is not None:
            pair_table.append([name, *[interval(paired(key, pair, flux), "paired_bootstrap_mean_ci95", 100, 2)
                                      for pair in ("fusion_minus_median", "fusion_minus_psf",
                                                   "block_aligned_minus_block_plain", "block_aligned_minus_fusion")]])
    n = len(record["trials"])
    block_rows = []
    for key in ("center_equal", "offset_equal", "center_mixed", "rare_outlier", "narrow_mixed"):
        rows = conditions[key]["block_svd"]
        block_rows.append([labels[key], *[f"{rows[m]['rank1_tail_frobenius']['mean']:.5f}"
                                          for m in ("block_plain", "block_aligned", "block_sham")],
                           f"{rows['block_aligned']['addition_energy']['mean']:.4f}"])
    blank = conditions["blank_mixed"]
    narrow_pass = round(n * conditions["narrow_mixed"]["candidate"]["anchor_psf_gate_pass_count"]["mean"])
    error = max(c["embedding_identity"]["max_round_trip_abs_error"] for c in conditions.values())
    headers = ["光斑和坏点", *variants.values()]
    return {
        "kind": "comparison", "primary_section": "光斑净通量的绝对相对误差",
        "summary": (
            f"光斑正对等幅坏点时，{n} 个配对种子的坏点中心恢复误差均值为 "
            f"{value('center_equal','median',center):.5f}（中值）、{value('center_equal','peer',center):.5f}"
            f"（仅借用其他坏点幅度）和 {value('center_equal','fusion',center):.5f}（结合光晕）。"
            f"对应的 5×5 光斑净通量误差为 {value('center_equal','median',flux):.2%}、"
            f"{value('center_equal','peer',flux):.2%} 和 {value('center_equal','fusion',flux):.2%}。"
            "中心修复和整斑测光给出了不同的判断。"),
        "confirmed": (
            f"正对异幅坏点时，仅借用其他坏点幅度的通量误差达 {value('center_mixed','peer',flux):.2%}，"
            f"联合校正为 {value('center_mixed','fusion',flux):.2%}，只用光晕为 "
            f"{value('center_mixed','psf',flux):.2%}。等幅场景下，对齐增填的中心恢复误差为 "
            f"{value('center_equal','block_aligned',center):.5f}，直接联合校正为 "
            f"{value('center_equal','fusion',center):.5f}。"),
        "uncertain": "坏点为加性、可检测的孤立亮点，背景平滑。每颗种子只生成一个光斑和一组传感器噪声。"
                     "仍缺实拍、复杂纹理和低于候选门限的坏点证据。光度使用已知位置给校正图评分。",
        "sections": [
            {"title": "一个被覆盖中心的两条信息来源",
             "body": "局部中值是直接基线。光晕法遮住同图全部候选中心，再用 9×9 邻域拟合背景平面和可偏心的高斯光斑。"
                     "同伴法从其余候选估计典型增量，联合估计按幅度离散和预测不确定度加权。"
                     f"门限由独立的 {len(record['calibration']['frame_scores'])} 张空白帧固定，"
                     f"每种场景使用相同的 {n} 个新种子。所有路线共用盲候选。"},
            {"title": "光斑净通量的绝对相对误差",
             "body": "对校正图在真值定位的 5×5 框内求和，各方法扣除同一原观测背景环中值。"
                     "逐图取相对误差绝对值，再对种子求均值。\n\n" + table(headers, flux_table)},
            {"title": "真实坏点中心的恢复误差",
             "body": "参考是保留了同一份散粒和读出噪声、仅移去坏点偏移的配对观测。"
                     "在各图的真坏点位置计算 RMSE，再跨种子平均。单位为模拟 RAW 亮度。\n\n" +
                     table(headers, center_table)},
            {"title": "方法间的光度误差差值",
             "body": "数值为前者减后者，单位为百分点。方括号为按种子配对重采样的 95% 百分位区间，按场景分别给出。\n\n" +
                     table(["光斑和坏点", "联合减中值", "联合减仅光晕", "同向增填减原块", "同向增填减直接联合"], pair_table)},
            {"title": "向残差块实际增填了什么",
             "body": "各候选的 9×9 残差块按列对齐，每列中心外四个固定位置各补入该候选估计幅度的一半。"
                     "错位对照逐列随机改变位置，添加的平方和相同。三路均从最佳秩一近似读回中心幅度。"
                     "表中前三个数是第一奇异分量以外的绝对 Frobenius 范数均值。"
                     f"另做已知加量完整扣回对照，与直接校正的最大像素差为 {error:.2g}。\n\n" +
                     table(["场景", "原块尾部", "同向增填尾部", "错位增填尾部", "同向补量平方和"], block_rows)},
            {"title": "窄光斑与空白帧",
             "body": f"光斑实际宽度为 0.65 像素、拟合宽度固定为 1.2 时，覆盖光斑中心的候选只有 {narrow_pass}/{n} 个通过"
                     f"翼部门限。等幅及异幅空白帧中，每组分别有 {conditions['blank_equal']['frames_with_any_psf_gate_pass']}/{n} "
                     f"和 {blank['frames_with_any_psf_gate_pass']}/{n} 帧至少通过一次。异幅空白帧中，"
                     f"全图平滑后的最大正峰均值为 {value('blank_mixed','peer','blank_frame_positive_peak'):.5f}（仅同伴）和 "
                     f"{value('blank_mixed','fusion','blank_frame_positive_peak'):.5f}（联合）。检测率需另作带阈值的评价。"},
            {"title": "逐路对照图", "body": "校正图共用灰度范围，点击查看预览。"
             "两种居中代表样本另存三种块秩一结果。\n\n" + response_table(record, variants)}, REFERENCES,
        ],
    }


def flat_report(record):
    import numpy as np

    summary = record["summary"]
    conditions = summary["conditions"]
    trials = record["trials"]
    schedules = record["protocol"]["schedules"]
    names = {regime + "_" + schedule: reg_name + " · " + sc_name
             for regime, reg_name in record["protocol"]["regimes"].items() for schedule, sc_name in schedules.items()}
    methods = record["protocol"]["methods"]
    metrics = ("gain_rmse", "offset_rmse_e", "calibration_rmse_e", "clean_rmse_e", "flux_absrel")

    def value(condition, method, metric):
        return conditions[condition]["methods"][method][metric]["mean"]

    rows = []
    for condition in conditions:
        for method, label in methods.items():
            gain, bias, calibration, clean, flux = [value(condition, method, metric) for metric in metrics]
            rows.append([names[condition], label, f"{gain:.3%}", f"{bias:.3f}", f"{calibration:.3f}",
                         f"{clean:.3f}", f"{flux:.2%}"])
    pairs = []
    for regime in ("with_dark", "flats_only"):
        for comp in ("constant", "narrow"):
            key = f"{regime}_wide_minus_{comp}"
            if key not in summary["wide_minus_comparator"]:
                continue
            for method, measures in summary["wide_minus_comparator"][key].items():
                pairs.append([names[regime + "_wide"] + " 减 " + schedules[comp], methods[method],
                              interval(measures["calibration_rmse_e"], "ci95", 1, 4),
                              interval(measures["clean_rmse_e"], "ci95", 1, 4),
                              interval(measures["flux_absrel"], "ci95", 100, 2)])
    spectra = []
    for schedule, label in schedules.items():
        s = [t["schedules"][schedule] for t in trials]
        levels = np.asarray(s[0]["flat_levels_e"])
        center_frames = np.eye(levels.size) - np.full((levels.size, levels.size), 1 / levels.size)
        noise_variances = levels + record["settings"]["sensor"]["read_sigma_e"]**2
        null_eigenvalues = np.linalg.eigvalsh(center_frames @ np.diag(noise_variances) @ center_frames)
        spectra.append([label, f"{min(levels):,.0f} / {max(levels):,.0f}",
                        str(s[0]["centered_expected_prnu_rank"]),
                        f"{mean(v['centered_expected_prnu_rms_e'] for v in s):.2f}",
                        f"{mean(v['measured_first_energy_lit_frames'] for v in s):.2%}",
                        f"{null_eigenvalues[-1]/null_eigenvalues.sum():.2%}"])
    narrow = conditions["flats_only_narrow"]["methods"]["shrink"]
    wide = conditions["flats_only_wide"]["methods"]["shrink"]
    bootstrap = record["settings"]["uncertainty"]
    draws = np.random.default_rng(bootstrap["bootstrap_seed"]).integers(
        0, len(trials), (bootstrap["resamples"], len(trials)))
    control = [t["conditions"]["flats_only_wide"]["methods"] for t in trials]
    differences = np.array([row["shrink"]["clean_rmse_e"] - row["global"]["clean_rmse_e"] for row in control])
    lo, hi = np.quantile(differences[draws].mean(axis=1), [0.025, 0.975])
    return {
        "kind": "comparison", "primary_section": "校准误差、整图误差与光斑光度",
        "summary": (
            f"{len(trials)} 个模拟传感器各用同一张独立弱光 RAW 评分。只使用八张亮场时，固定总期望光量并拉开明暗差，"
            f"收缩回归的校准误差从 {narrow['calibration_rmse_e']['mean']:.3f} 降至 {wide['calibration_rmse_e']['mean']:.3f} e⁻。"
            f"宽跨度下只用全图平均系数也达到 {value('flats_only_wide','global','calibration_rmse_e'):.3f} e⁻。"
            "加入两张暗帧后，跨度对同一指标的影响很小。光斑净通量误差差值的区间见下表。"),
        "confirmed": (
            f"只有亮场时，宽、窄跨度的增益 RMSE 分别为 {wide['gain_rmse']['mean']:.3%} 和 "
            f"{narrow['gain_rmse']['mean']:.3%}。直接加权回归与沿已知亮度方向的加权投影对逐像元增益的最大绝对差为 "
            f"{max(c['max_gain_projection_difference'] for c in conditions.values()):.2g}，"
            f"对偏置的最大绝对差为 {max(c['max_offset_projection_difference_e'] for c in conditions.values()):.2g} e⁻。"
            f"纯泊松、已知零偏置的总计数增益估计，在所有照度安排间的最大差为 {summary['pure_poisson_max_abs_gain_diff']:g}。"),
        "uncertain": "传感器响应假定线性、未饱和，平场亮度已知、空间均匀，增益和偏置在标定与测光期间稳定。"
                     "这些约束在真实传感器上的偏离程度尚无实拍数据验证。",
        "sections": [
            {"title": "等预算下结构振幅有多大",
             "body": "每种安排均有四张低亮和四张高亮平场，总期望入射量为每像元 20,000 e⁻。"
                     "表中秩指扣除名义光量、逐像元沿亮场帧去均值后的期望 PRNU 项。"
                     "对模拟平场作同样变换，计算第一奇异值平方占比。最末列给出事后推导的零 PRNU 参照。"
                     "令所有像元增益相同、读噪方差为 9，每帧的随机噪声方差就是名义光量加 9。"
                     "将这组对角方差沿帧去均值，求总体协方差的最大特征值占迹的比例。"
                     "即使没有固定增益差异，亮暗两组的方差差异也能让谱集中。这一理论值与有限样本实测比例的差，还受抽样波动影响。\n\n" +
                     table(["安排", "每张低亮 / 高亮（e⁻）", "期望 PRNU 秩", "期望 PRNU RMS（e⁻）",
                            "模拟观测首阶占比", "零 PRNU 理论首阶占比"], spectra)},
            {"title": "校准误差、整图误差与光斑光度",
             "body": "每个场景给出跨传感器的均值。增益 RMSE 以标称增益 1 为分母。校准误差参考由真实系数校正的同一张 RAW，"
                     "整图误差参考无噪声图像。净通量使用真实位置的 5×5 框，扣各路校正图的周围背景环中值后计算绝对相对误差。"
                     "全局法使用各像元直接回归系数的全图均值。错位组将收缩估计的两张系数图同时平移一列。"
                     "同一级亮场且没有暗帧时，增益和偏置不可分别估计。\n\n" +
                     table(["标定数据", "方法", "增益 RMSE", "偏置 RMSE（e⁻）", "校准误差（e⁻）", "整图误差（e⁻）", "通量误差"], rows)},
            {"title": "改变明暗差可以带来多少收益",
             "body": "两种照度安排在同一模拟传感器上复用暗帧、读噪与科学帧。亮场的泊松计数从同一总计数分拆，"
                     "使每种安排符合各自的泊松模型。以下为宽跨度减对照的均值差与按传感器配对重采样的 95% 区间。"
                     "普通逐像元回归对窄跨度、无暗帧下的偏置外推很敏感，收缩利用像元间的系数离散度限制这种误差。"
                     "另在只有宽跨度亮场时复核全图平均系数这个基线，逐像元收缩减全局法的整图 RMSE 差为 "
                     f"{differences.mean():+.4f} e⁻，配对 95% 区间 [{lo:+.4f}, {hi:+.4f}]。\n\n" +
                     table(["照度比较", "方法", "校准误差差（e⁻）", "整图误差差（e⁻）", "通量误差差（百分点）"], pairs)},
            {"title": "在同一张弱光帧上看校正结果",
             "body": "五行来自第一颗预定种子。原帧、光斑和注入噪声相同，各路校正图共用灰度范围。\n\n" +
                     response_table(record, {m: methods[m] for m in ("global", "wls", "shrink", "oracle")})}, REFERENCES,
        ],
    }
