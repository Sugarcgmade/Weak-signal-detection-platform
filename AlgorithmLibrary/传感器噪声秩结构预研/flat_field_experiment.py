"""Compare equal-dose flat-field designs on independent simulated sensor units."""

from pathlib import Path

import cv2
import numpy as np

from AlgorithmLibrary.Common.archive import sample_folder
from AlgorithmLibrary.IPI.run_pca_components import write_json
from 评价体系.scrg_bsf import evaluate_scrg_bsf
from .experiment import _describe, _rng, _save_visuals


SCHEDULES = {"constant": "恒级", "narrow": "窄跨度", "wide": "宽跨度"}
REGIMES = {"with_dark": "有暗帧", "flats_only": "只有亮场"}
METHODS = {
    "global": "全局增益与偏置", "wls": "逐像元直接回归",
    "shrink": "逐像元回归加收缩", "shifted": "错位标定", "oracle": "理想标定",
}
METRICS = ("gain_rmse", "offset_rmse_e", "calibration_rmse_e", "clean_rmse_e", "flux_absrel")


def rms(image):
    return float(np.sqrt(np.mean(np.square(image))))


def make_sensor(seed, settings):
    sensor = settings["sensor"]
    shape = (sensor["size"],) * 2
    deviations = _rng(seed, 1).normal(0, sensor["gain_sd"], shape)
    gain = 1 + deviations - deviations.mean()
    offsets = _rng(seed, 2).normal(0, sensor["offset_sd_e"], shape)
    bias = sensor["offset_mean_e"] + offsets - offsets.mean()
    sc = settings["science"]
    yy, xx = np.indices(shape)
    phases = _rng(seed, 3).uniform(0, 2*np.pi, 2)
    background = (sc["background_e"] + sc["background_mode_e"][0]*np.sin(2*np.pi*xx/shape[1]+phases[0])
                  + sc["background_mode_e"][1]*np.cos(2*np.pi*yy/shape[0]+phases[1]))
    row, col = _rng(seed, 4).uniform(12, shape[0]-13, 2)
    target = sc["target_peak_e"] * np.exp(-((yy-row)**2+(xx-col)**2)/(2*sc["target_width_px"]**2))
    clean = background + target
    raw = _rng(seed, 5).poisson(gain*clean) + bias + _rng(seed, 6).normal(0, sensor["read_sigma_e"], shape)
    return gain, bias, raw, clean, target, float(row), float(col)


def split_counts(total, levels, rng):
    """Poisson thinning gives independent exposure counts marginally for each pixel."""
    remaining = total.copy()
    remaining_dose = float(levels.sum())
    counts = []
    for level in levels[:-1]:
        current = rng.binomial(remaining, level/remaining_dose)
        counts.append(current)
        remaining -= current
        remaining_dose -= level
    counts.append(remaining)
    return np.stack(counts)


def fit_maps(frames, levels, read_variance):
    # Scale the slope column before least squares. Work on observed minus nominal level.
    scale = float(levels.max())
    weights = 1.0/(levels+read_variance)
    design = np.column_stack((np.ones(levels.size), levels/scale))
    residual = (frames-levels[:, None, None]).reshape(levels.size, -1)
    weighted = design * np.sqrt(weights[:, None])
    beta, _, rank, _ = np.linalg.lstsq(weighted, residual*np.sqrt(weights[:, None]), rcond=None)
    if rank != 2:
        raise ValueError("这组亮度无法同时估计像元偏置与增益。")
    shape = frames.shape[1:]
    bias = beta[0].reshape(shape)
    slope = beta[1].reshape(shape)/scale
    covariance = np.linalg.inv(weighted.T @ weighted)
    sampling = (float(covariance[0, 0]), float(covariance[1, 1]/scale**2))
    factors = [max(0.0, 1-var/max(float(np.var(values, ddof=1)), np.finfo(float).tiny))
               for values, var in zip((bias, slope), sampling, strict=True)]
    shrunk_bias = bias.mean() + factors[0]*(bias-bias.mean())
    shrunk_slope = slope.mean() + factors[1]*(slope-slope.mean())

    xbar = float(np.average(levels, weights=weights))
    pattern = levels - xbar
    projected_slope = (weights*pattern) @ residual / np.sum(weights*pattern**2)
    projected_bias = np.average(residual, axis=0, weights=weights) - xbar*projected_slope
    checks = {
        "projection_gain_max_abs_diff": float(np.max(np.abs(projected_slope-slope.ravel()))),
        "projection_offset_max_abs_diff_e": float(np.max(np.abs(projected_bias-bias.ravel()))),
        "offset_shrink_factor": factors[0], "gain_shrink_factor": factors[1],
    }
    return (1+slope, bias), (1+shrunk_slope, shrunk_bias), checks


def measure(sensor, gain_map, offset_map, aperture, ring):
    gain, bias, raw, clean, target, *_ = sensor
    if np.min(gain_map) <= 0:
        raise ValueError("标定增益必须为正。")
    corrected = (raw-offset_map)/gain_map
    ideal = (raw-bias)/gain
    flux = float(corrected[aperture].sum()-aperture.sum()*np.median(corrected[ring]))
    rel = flux/float(target[aperture].sum())
    return {
        "gain_rmse": rms(gain_map-gain), "offset_rmse_e": rms(offset_map-bias),
        "calibration_rmse_e": rms(corrected-ideal), "clean_rmse_e": rms(corrected-clean),
        "flux_ratio": rel, "flux_absrel": abs(rel-1),
    }, corrected


def attach_sample(staging, samples, seed, key, label, images, annotation, scores):
    sid = f"{len(samples)+1:03d}"
    files, ranges = _save_visuals(staging, sid, images)
    relative = sample_folder(staging, sid)/"标注.json"
    write_json(staging/relative, {**annotation, "image_id": sid})
    files["annotation"] = relative.as_posix()
    samples.append({
        "sample_id": sid, "name": label, "seed": seed, "condition": key, "group": "science",
        "image": files["original"], "files": files, "preview_ranges": ranges, "annotation": files["annotation"],
        "evaluation": {"response": "response_shrink", "values": scores},
    })


def run_sensor(seed, settings, staging, samples, illustrate):
    sensor = make_sensor(seed, settings)
    gain, bias, raw, clean, target, row, col = sensor
    cf, sc = settings["calibration"], settings["science"]
    noise = settings["sensor"]["read_sigma_e"]
    nd, nf, mean = cf["dark_count"], cf["flat_count"], cf["mean_e"]
    shape = gain.shape
    darks = bias + _rng(seed, 7).normal(0, noise, (nd, *shape))
    read = _rng(seed, 8).normal(0, noise, (nf, *shape))
    total = _rng(seed, 9).poisson(nf*mean*gain)
    pure_known_gain = total/(nf*mean)
    yy, xx = np.indices(shape)
    distance = np.maximum(abs(yy-round(row)), abs(xx-round(col)))
    half = sc["aperture_half_width"]
    aperture = distance <= half
    ring = (distance > sc["ring_inner_half_width"]) & (distance <= sc["ring_outer_half_width"])
    annotation = {"image_width": shape[1], "image_height": shape[0],
                  "roi": {"x": round(col)-half, "y": round(row)-half, "w": 2*half+1, "h": 2*half+1}}
    conditions = {}
    spectral = {}
    common_count_error = 0.0
    for index, (schedule, span) in enumerate(cf["half_span_fraction"].items()):
        levels = np.repeat([mean*(1-span), mean*(1+span)], nf//2)
        if levels.sum() != nf*mean:
            raise ValueError("平场光量预算不一致。")
        counts = split_counts(total, levels, _rng(seed, 20+index))
        pure = counts.sum(axis=0)/levels.sum()
        common_count_error = max(common_count_error, float(np.max(np.abs(pure-pure_known_gain))))
        flats = counts + bias + read
        centered = (flats-levels[:, None, None]).reshape(nf, -1)
        centered -= centered.mean(axis=0)
        eigvals = np.linalg.eigvalsh(centered @ centered.T)
        spectral[schedule] = {
            "flat_levels_e": levels.tolist(), "reference_dose_e": float(levels.sum()),
            "centered_expected_prnu_rms_e": rms(gain-1)*float(np.std(levels)),
            "centered_expected_prnu_rank": int(span != 0 and np.any(gain != 1)),
            "measured_first_energy_lit_frames": float(eigvals[-1]/eigvals.sum()),
        }
        for regime in REGIMES:
            if regime == "flats_only" and span == 0:
                continue
            frames, timeline = flats, levels
            if regime == "with_dark":
                frames = np.concatenate([darks, flats])
                timeline = np.r_[np.zeros(nd), levels]
            direct, shrunk, checks = fit_maps(frames, timeline, noise**2)
            shifted = tuple(np.roll(v, cf["mismatch_column_shift"], axis=1) for v in shrunk)
            maps = {"global": tuple(v.mean() for v in direct), "wls": direct, "shrink": shrunk,
                    "shifted": shifted, "oracle": (gain, bias)}
            scores = {}
            key = f"{regime}_{schedule}"
            if illustrate:
                d = settings["display"]
                images = {
                    "original": ("科学帧观测", raw, d["raw_e"]),
                    "clean_truth": ("无噪声科学帧", clean, d["raw_e"]),
                    "target_truth": ("光斑真值", target, d["target_e"]),
                    "gain_truth": ("原始增益偏差", gain-1, d["gain_delta"]),
                    "gain_wls": ("直接回归增益偏差", direct[0]-1, d["gain_delta"]),
                    "gain_shrink": ("收缩回归增益偏差", shrunk[0]-1, d["gain_delta"]),
                }
            for name, (gm, bm) in maps.items():
                scores[name], corrected = measure(sensor, gm, bm, aperture, ring)
                if illustrate and name in ("global", "wls", "shrink", "oracle"):
                    images["response_"+name] = (METHODS[name]+"校正图", corrected, d["raw_e"])
            conditions[key] = {"methods": scores, **checks}
            if illustrate:
                corrected = images["response_shrink"][1]
                response_scores = evaluate_scrg_bsf(raw, corrected, {**annotation, "image_id": str(seed)})
                attach_sample(staging, samples, seed, key, REGIMES[regime]+" · "+SCHEDULES[schedule],
                              images, annotation, response_scores)
    return {
        "seed": seed, "target_center_row_col": [row, col], "true_flux_e": float(target[aperture].sum()),
        "pure_poisson_max_abs_gain_diff": common_count_error, "gain_true_sd": float(gain.std()),
        "schedules": spectral, "conditions": conditions,
    }


def summarize(trials, settings):
    by_condition = {}
    for key in trials[0]["conditions"]:
        cases = [trial["conditions"][key] for trial in trials]
        by_condition[key] = {
            "methods": {name: {metric: _describe([case["methods"][name][metric] for case in cases])
                               for metric in METRICS} for name in METHODS},
            "max_gain_projection_difference": max(c["projection_gain_max_abs_diff"] for c in cases),
            "max_offset_projection_difference_e": max(c["projection_offset_max_abs_diff_e"] for c in cases),
        }
    n = len(trials)
    rng = np.random.default_rng(settings["uncertainty"]["bootstrap_seed"])
    draws = rng.integers(0, n, (settings["uncertainty"]["resamples"], n))
    paired = {}
    for regime in REGIMES:
        for comp in (["constant", "narrow"] if regime == "with_dark" else ["narrow"]):
            key = f"{regime}_wide_minus_{comp}"
            paired[key] = {}
            for name in ("wls", "shrink"):
                paired[key][name] = {}
                for metric in METRICS:
                    differences = np.asarray([t["conditions"][regime+"_wide"]["methods"][name][metric]
                                              - t["conditions"][regime+"_"+comp]["methods"][name][metric]
                                              for t in trials])
                    ci = np.quantile(differences[draws].mean(axis=1), [0.025, 0.975])
                    paired[key][name][metric] = {"mean": float(differences.mean()), "ci95": ci.tolist(), "n": n}
    return {"conditions": by_condition, "wide_minus_comparator": paired,
            "pure_poisson_max_abs_gain_diff": max(t["pure_poisson_max_abs_gain_diff"] for t in trials)}


def run_experiment(settings: dict, staging: Path) -> None:
    cv2.setNumThreads(1)
    seeds = settings["seeds"]
    cf = settings["calibration"]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or cf["flat_count"] % 2 or cf["dark_count"] < 1:
        raise ValueError("须提供独立的多个种子、偶数张平场及至少一张暗帧。")
    staging.mkdir(exist_ok=True, parents=True)
    samples, trials = [], []
    for i, seed in enumerate(seeds):
        trials.append(run_sensor(seed, settings, staging, samples, i == 0))
    write_json(staging/"run.json", {
        "settings": settings, "software": {"numpy": np.__version__, "opencv": cv2.__version__},
        "samples": samples, "trials": trials, "summary": summarize(trials, settings),
        "protocol": {
            "domain": "像元×标定帧，输入单位为参考像元等效光电子。64×64 科学帧独立于标定噪声。",
            "methods": METHODS, "schedules": SCHEDULES, "regimes": REGIMES,
            "noise": "固定 PRNU 增益、加性像元偏置、独立读噪与泊松散粒。无饱和。每个种子代表一个传感器。",
            "coupling": "每种安排把同一泊松总计数按各曝光光量拆分。单个安排内各次计数边际独立。跨安排还共用读噪、暗帧和科学帧。",
            "fit": "直接 WLS 使用 1/(名义光量+读噪方差) 的固定权重，以相机输出减去名义光量为因变量，同时估计截距与增益偏差。对照投影用同一权重。",
            "shrink": "偏置和增益偏差各自向全图均值收缩。系数取 max(0, 1−WLS系数的理论采样方差/像元间样本方差)。理论方差取自名义逆权重模型。",
            "science": "同一测试 RAW 的校正为 (RAW−偏置)/增益。校准误差相对该 RAW 的理想校正。总误差与无噪声背景加光斑比较。两者各取整图 RMS。",
            "flux": "以真值定位 5×5 测光框，仅用于评分。扣每路校正图同位置背景环中值，净通量与真光斑框内总光子数比较，均值指标为绝对相对误差。",
            "control": "只有亮场且恒级时偏置与增益不可辨。纯泊松已知零偏置使用相同总计数的充分统计量。错位负控将增益与偏置估计同时平移一列。",
            "comparison": "两种照度安排在同一模拟传感器上求差。95% 区间用独立传感器为单位的配对百分位 bootstrap。",
        },
    })
