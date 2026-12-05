"""从单帧观测用光晕和同伴亮点估计热像素偏移。"""

from dataclasses import dataclass
from itertools import product
from math import ceil, pi, sqrt
from pathlib import Path

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from AlgorithmLibrary.Common.archive import sample_folder
from AlgorithmLibrary.IPI.run_pca_components import write_json
from 评价体系.scrg_bsf import evaluate_scrg_bsf

from .experiment import _describe, _estimate_hot, _independent_pixels, _map_pixels, _rank_one_block, _rng, _save_visuals


DIRECT_METHODS = {
    "median": "局部中值校正",
    "psf": "翼部PSF校正",
    "peer": "留一同伴幅值校正",
    "fusion": "光晕与同伴联合校正",
}
BLOCK_METHODS = {
    "block_plain": "块残差秩一校正",
    "block_aligned": "同向增填块秩一校正",
    "block_sham": "错位增填块秩一校正",
}
METHODS = DIRECT_METHODS | BLOCK_METHODS
PAIRS = (
    ("fusion", "median"), ("fusion", "psf"), ("fusion", "peer"), ("psf", "median"), ("peer", "median"),
    ("block_aligned", "block_plain"), ("block_aligned", "block_sham"), ("block_aligned", "fusion"),
)
MEASUREMENT_KEYS = (
    "target_aperture_flux_ratio",
    "target_flux_absolute_relative_error",
    "candidate_center_rmse_to_nohot",
    "true_hot_center_rmse_to_nohot",
    "image_rmse_to_nohot",
    "blank_frame_positive_peak",
    "scrg",
    "bsf_local",
)


@dataclass(frozen=True)
class SceneBase:
    background: np.ndarray
    gain: np.ndarray
    background_observed: np.ndarray
    anchor: tuple[int, int]
    hot_positions: tuple[tuple[int, int], ...]
    mixed_amplitudes: np.ndarray
    offset_direction: tuple[int, int]
    phases: np.ndarray


@dataclass(frozen=True)
class Scene:
    observed: np.ndarray
    nohot: np.ndarray
    target: np.ndarray
    hot: np.ndarray
    center: tuple[float, float] | None
    annotation: dict | None


@dataclass(frozen=True)
class WingFit:
    score: float
    plane_at_center: float
    source_at_center: float
    noise_variance: float
    plane_prediction_variance: float
    source_prediction_variance: float
    best_offset_row_col: tuple[float, float] | None
    valid_pixels: int
    plane_coefficients: np.ndarray
    source_plane_projection: np.ndarray
    source_amplitude: float


def _seed_sequence(specification: dict) -> range:
    begin = specification["seed_start"]
    return range(begin, begin + specification["seed_count"])


def _scene_base(seed: int, config: dict, size: int) -> SceneBase:
    axis = np.arange(size)
    rng = _rng(seed, 1)
    margin = config["target_margin"]
    row, col = rng.integers(margin, size - margin, size=2).tolist()
    phases = rng.uniform(0, 2 * np.pi, size=(2, 2))
    background = np.full((size, size), config["background_level"])
    for mode, (amplitude, phase) in enumerate(zip(config["background_mode_amplitudes"], phases, strict=True), 1):
        angle = 2 * np.pi * mode * axis / size
        background += amplitude * np.outer(np.sin(angle + phase[0]), np.cos(angle + phase[1]))

    deviations = _rng(seed, 2).normal(0.0, config["prnu_sigma"], size=background.shape)
    gain = 1.0 + deviations - deviations.mean()
    photo_scale = config["photo_scale"]
    photons = _rng(seed, 3).poisson(background * gain * photo_scale) / photo_scale
    dark_scale = config["dark_scale"]
    dark = _rng(seed, 4).poisson(config["dark_level"] * dark_scale, size=background.shape) / dark_scale
    read = _rng(seed, 5).normal(0.0, config["read_sigma"], size=background.shape)

    hot_rng = _rng(seed, 6)
    amplitudes = config["mixed_hot_amplitudes"]
    positions = hot_rng.choice(size * size - 1, size=len(amplitudes) - 1, replace=False)
    positions += positions >= row * size + col
    sites = ((row, col), *(divmod(position, size) for position in positions.tolist()))
    directions = ((1, 0), (-1, 0), (0, 1), (0, -1))
    return SceneBase(
        background, gain, photons + dark + read, (row, col), sites,
        hot_rng.permutation(amplitudes), directions[rng.integers(len(directions))], phases,
    )


def _scene(seed: int, base: SceneBase, settings: dict, condition: dict) -> Scene:
    config = settings["simulation"]
    size = settings["image_size"]
    target = np.zeros_like(base.background)
    nohot = base.background_observed
    center, annotation = None, None
    width = condition["target_sigma"]
    if width is not None:
        center = tuple(p + condition["offset_px"] * d for p, d in zip(base.anchor, base.offset_direction, strict=True))
        row, col = center
        axis = np.arange(size)
        radius2 = (axis[:, None] - row) ** 2 + (axis[None, :] - col) ** 2
        target = config["target_peak"] * np.exp(-0.5 * radius2 / width**2)
        photo_scale = config["photo_scale"]
        target_observed = _rng(seed, 7).poisson(target * base.gain * photo_scale) / photo_scale
        nohot = base.background_observed + target_observed
        half_width = settings["evaluation"]["roi_half_width"]
        annotation = {
            "image_id": f"halo-{seed}", "image_width": size, "image_height": size,
            "roi": {"x": round(col) - half_width, "y": round(row) - half_width,
                    "w": 2 * half_width + 1, "h": 2 * half_width + 1},
        }

    level = config["equal_hot_amplitude"]
    equal = [level] * len(base.hot_positions)
    populations = {
        "equal": equal,
        "mixed": base.mixed_amplitudes.tolist(),
        "rare": [config["rare_hot_amplitude"], *equal[1:]],
        "single": [level, *([0.0] * (len(equal) - 1))],
        "none": [0.0] * len(equal),
    }
    hot = np.zeros_like(target)
    for site, amplitude in zip(base.hot_positions, populations[condition["population"]], strict=True):
        hot[site] = amplitude
    return Scene(nohot + hot, nohot, target, hot, center, annotation)


def _observed_candidates(image: np.ndarray, config: dict) -> tuple[list, np.ndarray, dict]:
    # The rank-one experiment's row/column exclusion has no role in local correction.
    _, _, detection = _estimate_hot(image, config)
    candidates = detection["proposed_row_col_amplitude"]
    mask = np.zeros(image.shape, dtype=bool)
    for row, col, _ in candidates:
        mask[row, col] = True
    return candidates, mask, {
        "threshold": detection["threshold"], "scaled_mad": detection["scaled_mad"],
        "above_threshold_count": detection["above_threshold_count"],
        "candidate_row_col_median_amplitude": candidates,
        "count": len(candidates),
    }


def _wing_fit(
    image: np.ndarray, candidate_mask: np.ndarray, row: int, col: int, median_estimate: float,
    fallback_variance: float, offsets: np.ndarray, config: dict,
) -> WingFit:
    radius = config["window_radius"]
    row_end, col_end = image.shape
    rows = slice(max(0, row - radius), min(row_end, row + radius + 1))
    cols = slice(max(0, col - radius), min(col_end, col + radius + 1))
    wing_mask = ~candidate_mask[rows, cols]
    y, x = np.nonzero(wing_mask)
    y = y + rows.start - row
    x = x + cols.start - col
    count = y.size
    plane = np.column_stack((np.ones(count), y, x))
    if count < config["min_unmasked_pixels"] or np.linalg.matrix_rank(plane) < plane.shape[1]:
        return WingFit(
            0.0, median_estimate, 0.0, fallback_variance, fallback_variance, 0.0, None, count,
            np.array([median_estimate, 0.0, 0.0]), np.zeros(3), 0.0,
        )
    samples = image[rows, cols][wing_mask]
    plane_coefficients = np.linalg.pinv(plane)
    plane_only = plane_coefficients @ samples
    residual = samples - plane @ plane_only

    dy, dx = offsets.T
    scale = -0.5 / config["nominal_sigma"]**2
    templates = np.exp(scale * ((y[:, None] - dy)**2 + (x[:, None] - dx)**2))
    projection = plane_coefficients @ templates
    residual_templates = templates - plane @ projection
    energy = np.einsum("ij,ij->j", residual_templates, residual_templates)
    matched = np.maximum(residual @ residual_templates, 0)
    improvement = matched**2 / energy
    winner = int(np.argmax(improvement))
    variance = max(config["variance_floor"], float((residual @ residual - improvement[winner]) / (count - 4)))
    score = sqrt(float(improvement[winner]) / variance)
    center_template = np.exp(scale * float(np.dot(offsets[winner], offsets[winner]))) - projection[0, winner]
    source_amplitude = float(matched[winner] / energy[winner])
    return WingFit(
        score, float(plane_only[0]), float(center_template * source_amplitude),
        variance, variance * float(plane_coefficients[0] @ plane_coefficients[0]),
        variance * float(center_template**2 / energy[winner]), tuple(offsets[winner].tolist()), count,
        plane_only, projection[:, winner], source_amplitude,
    )


def _fit_candidates(image: np.ndarray, settings: dict, offsets: np.ndarray) -> tuple[list, np.ndarray, dict, list[WingFit]]:
    candidates, mask, record = _observed_candidates(image, settings["candidate"])
    config = settings["psf"]
    fallback_variance = max(config["variance_floor"], record["scaled_mad"]**2)
    fits = [
        _wing_fit(image, mask, row, col, image[row, col] - amplitude, fallback_variance, offsets, config)
        for row, col, amplitude in candidates
    ]
    return candidates, mask, record, fits


def _calibrate(settings: dict, offsets: np.ndarray) -> dict:
    config = settings["calibration"]
    seeds = _seed_sequence(config)
    condition = settings["conditions"][config["condition"]]
    if condition["target_sigma"] is not None:
        raise ValueError("翼部拟合阈值须在无光斑帧校准。")
    order = ceil((len(seeds) + 1) * (1 - config["frame_alpha"]))
    if not 1 <= order <= len(seeds):
        raise ValueError("校准种子数量不足以估计指定的逐帧门限。")
    maxima = []
    for seed in seeds:
        base = _scene_base(seed, settings["simulation"], settings["image_size"])
        scene = _scene(seed, base, settings, condition)
        _, _, _, fits = _fit_candidates(scene.observed, settings, offsets)
        maxima.append(max((fit.score for fit in fits), default=0.0))
    return {
        "score_threshold": sorted(maxima)[order - 1],
        "frame_max_score_order_statistic": order,
        "frame_scores": [{"seed": seed, "max_score": score} for seed, score in zip(seeds, maxima, strict=True)],
    }


def _correct(
    image: np.ndarray, candidates: list, fits: list[WingFit], settings: dict, threshold: float,
) -> tuple[dict, dict, list]:
    corrections = {name: np.zeros_like(image) for name in DIRECT_METHODS}
    residue = np.array([amplitude for _, _, amplitude in candidates])
    # Approximate the noise contribution to a raw center minus local median.
    median_factor = 1.0 + pi / (2.0 * (settings["candidate"]["median_window"]**2 - 1))
    std_factor = settings["candidate"]["mad_scale"]
    noise_variances = np.array([fit.noise_variance * median_factor for fit in fits])
    diagnostics = []
    for index, ((row, col, amplitude), fit) in enumerate(zip(candidates, fits, strict=True)):
        accept = fit.score > threshold
        local_prediction = fit.plane_at_center + (fit.source_at_center if accept else 0.0)
        psf_amplitude = max(0.0, float(image[row, col] - local_prediction))
        local_variance = fit.noise_variance + fit.plane_prediction_variance
        if accept:
            local_variance += fit.source_prediction_variance

        other = np.arange(len(candidates)) != index
        count = len(candidates) - 1
        peer_amplitude, peer_weight = amplitude, 0.0
        peer_spread, peer_predictive_variance, z = None, None, None
        reason = "too_few_peers"
        if count >= settings["peer"]["min_other_candidates"]:
            neighbors = residue[other]
            peer_amplitude = float(np.median(neighbors))
            observed_spread = std_factor * float(np.median(np.abs(neighbors - peer_amplitude)))
            peer_noise = float(np.median(noise_variances[other]))
            intrinsic_variance = max(0.0, observed_spread**2 - peer_noise)
            peer_spread = sqrt(intrinsic_variance)
            peer_predictive_variance = intrinsic_variance + pi * (intrinsic_variance + peer_noise) / (2.0 * count)
            uncertainty = local_variance + peer_predictive_variance
            z = abs(psf_amplitude - peer_amplitude) / sqrt(uncertainty)
            if z <= settings["peer"]["compatibility_std"]:
                peer_weight, reason = local_variance / uncertainty, "compatible"
            else:
                reason = "peer_incompatible"
        corrections["median"][row, col] = amplitude
        corrections["psf"][row, col] = psf_amplitude
        corrections["peer"][row, col] = peer_amplitude
        corrections["fusion"][row, col] = (1.0 - peer_weight) * psf_amplitude + peer_weight * peer_amplitude
        diagnostics.append({
            "row_col": [row, col], "valid_wing_pixels": fit.valid_pixels, "psf_score": fit.score,
            "psf_gate_pass": accept, "best_psf_offset_row_col": fit.best_offset_row_col,
            "fitted_psf_at_candidate": fit.source_at_center if accept else 0.0,
            "local_prediction": local_prediction, "median_amplitude": amplitude, "psf_amplitude": psf_amplitude,
            "peer_amplitude": peer_amplitude, "peer_count": count, "peer_weight": peer_weight,
            "peer_rule": reason, "peer_intrinsic_spread": peer_spread, "peer_predictive_variance": peer_predictive_variance,
            "local_hot_variance": local_variance, "peer_difference_std": z,
        })
    corrected = {name: image - correction for name, correction in corrections.items()}
    return corrected, corrections, diagnostics


def _residual_blocks(
    image: np.ndarray, candidates: list, mask: np.ndarray, fits: list[WingFit], radius: int,
    sigma: float, threshold: float,
) -> np.ndarray:
    side = 2 * radius + 1
    y, x = np.indices((side, side)) - radius
    planes = np.stack((np.ones_like(y), y, x), axis=-1)
    blocks = np.zeros((side * side, len(candidates)))
    height, width = image.shape
    for index, ((row, col, _), fit) in enumerate(zip(candidates, fits, strict=True)):
        rr, cc = row + y, col + x
        in_frame = (rr >= 0) & (rr < height) & (cc >= 0) & (cc < width)
        rr_valid, cc_valid = rr[in_frame], cc[in_frame]
        predicted = planes @ fit.plane_coefficients
        if fit.best_offset_row_col is not None and fit.score > threshold:
            dy, dx = fit.best_offset_row_col
            template = np.exp(-((y - dy)**2 + (x - dx)**2) / (2 * sigma**2))
            predicted += fit.source_amplitude * (template - planes @ fit.source_plane_projection)
        residual = np.zeros((side, side))
        residual[in_frame] = image[rr_valid, cc_valid] - predicted[in_frame]
        exclude = np.zeros((side, side), dtype=bool)
        exclude[in_frame] = mask[rr_valid, cc_valid]
        exclude[radius, radius] = False
        residual[exclude] = 0.0
        blocks[:, index] = residual.ravel()
    return blocks


def _block_corrections(
    image: np.ndarray, candidates: list, mask: np.ndarray, fits: list[WingFit],
    fusion_estimate: np.ndarray, threshold: float, settings: dict, rng: np.random.Generator,
) -> tuple[dict, dict]:
    if not candidates:
        return dict.fromkeys(BLOCK_METHODS, image), {"columns": 0, "methods": {}}
    radius = settings["psf"]["window_radius"]
    sigma = settings["psf"]["nominal_sigma"]
    blocks = _residual_blocks(image, candidates, mask, fits, radius, sigma, threshold)
    config = settings["block_svd"]
    side = 2 * radius + 1
    center = radius * side + radius
    sites = [(y + radius) * side + x + radius for y, x in config["carrier_offsets_row_col"]]
    sham_options = np.setdiff1d(np.arange(side * side), [center, *sites])
    rows = np.array([row for row, _, _ in candidates])
    cols = np.array([col for _, col, _ in candidates])
    amplitude = fusion_estimate[rows, cols] * config["carrier_value"]
    same = np.zeros_like(blocks)
    same[sites] = amplitude
    sham = np.zeros_like(blocks)
    sham_sites = [rng.choice(sham_options, size=len(sites), replace=False) for _ in candidates]
    for index, positions in enumerate(sham_sites):
        sham[positions, index] = amplitude[index]

    zero = np.zeros_like(blocks)
    corrected, diagnostics = {}, {}
    for name, addition in zip(BLOCK_METHODS, (zero, same, sham), strict=True):
        left, values, right = np.linalg.svd(blocks + addition, full_matrices=False)
        center_amplitudes = np.maximum(0.0, left[center, 0] * values[0] * right[0])
        fixed = image.copy()
        fixed[rows, cols] -= center_amplitudes
        corrected[name] = fixed
        diagnostics[name] = {
            "addition_energy": float(np.sum(addition**2)),
            "rank1_tail_frobenius": float(np.linalg.norm(values[1:])),
            "estimated_amplitudes": center_amplitudes.tolist(),
        }
    return corrected, {
        "columns": len(candidates), "offset_grid_side": side, "methods": diagnostics,
        "sham_flat_pixel_indices_per_column": [positions.tolist() for positions in sham_sites],
    }


def _reversible_embedding(raw: np.ndarray, estimated_hot: np.ndarray, corrected: np.ndarray) -> tuple[dict, np.ndarray]:
    pixels = sorted(_map_pixels(estimated_hot), key=lambda p: -p[2])
    independent = _independent_pixels(pixels)
    block, _ = _rank_one_block(independent, raw.shape[0], 0, 1.0, _rng(0, 0))
    remainder = estimated_hot.copy()
    addition = block.copy()
    for row, col, _ in independent:
        remainder[row, col] = 0.0
        addition[row, col] = 0.0
    aligned_corrected = (raw + addition) - (block + remainder)
    return {
        "distinct_row_col_count": len(independent), "addition_nonzero_pixels": int(np.count_nonzero(addition)),
        "addition_frobenius_norm": float(np.linalg.norm(addition.ravel())),
        "round_trip_max_abs_error": float(np.abs(aligned_corrected - corrected).max()),
    }, addition


def _photometry_region(scene: Scene, masked: np.ndarray, settings: dict) -> tuple[tuple[slice, slice], float]:
    roi = scene.annotation["roi"]
    left, top = roi["x"], roi["y"]
    side = roi["w"]
    inner = ceil((settings["inner_scale"] - 1) * side / 2)
    outer = ceil((settings["outer_scale"] - 1) * side / 2)
    ring = np.zeros(scene.observed.shape, dtype=bool)
    ring[top - outer : top + side + outer, left - outer : left + side + outer] = True
    ring[top - inner : top + side + inner, left - inner : left + side + inner] = False
    region = np.s_[top : top + side, left : left + side]
    return region, float(np.median(scene.observed[ring & ~masked]))


def _local_median(image: np.ndarray, window: int) -> np.ndarray:
    padded = np.pad(image, window // 2, mode="reflect")
    return np.median(sliding_window_view(padded, (window, window)), axis=(-1, -2))


def _rmse(difference: np.ndarray) -> float | None:
    return float(np.sqrt(np.mean(difference**2))) if difference.size else None


def _measure(scene: Scene, corrected: dict, mask: np.ndarray, settings: dict) -> tuple[dict, dict]:
    evaluation = settings["evaluation"]
    photometry = {}
    output = {}
    has_target = scene.annotation is not None
    if has_target:
        roi, background = _photometry_region(scene, mask, evaluation)
        target_flux = float(scene.target[roi].sum())
        photometry.update({
            "observed_ring_median": background, "true_aperture_flux": target_flux,
            "uncorrected_flux_ratio": float((scene.observed[roi] - background).sum() / target_flux),
            "nohot_flux_ratio": float((scene.nohot[roi] - background).sum() / target_flux),
        })
    else:
        median_map = _local_median(scene.observed, settings["candidate"]["median_window"])

    for method, image in corrected.items():
        difference = image - scene.nohot
        measures = {
            "candidate_center_rmse_to_nohot": _rmse(difference[mask]),
            "true_hot_center_rmse_to_nohot": _rmse(difference[scene.hot > 0]),
            "image_rmse_to_nohot": _rmse(difference),
            "target_aperture_flux_ratio": None, "target_flux_absolute_relative_error": None,
            "blank_frame_positive_peak": None, "scrg": None, "bsf_local": None,
        }
        if has_target:
            flux_ratio = float((image[roi] - background).sum() / target_flux)
            metric_values = evaluate_scrg_bsf(
                scene.observed, image, scene.annotation,
                inner_scale=evaluation["inner_scale"], outer_scale=evaluation["outer_scale"],
            )
            measures.update(target_aperture_flux_ratio=flux_ratio,
                            target_flux_absolute_relative_error=abs(flux_ratio - 1.0), **metric_values)
        else:
            blurred = cv2.GaussianBlur(image - median_map, (0, 0), settings["psf"]["nominal_sigma"])
            measures["blank_frame_positive_peak"] = max(0.0, float(blurred.max()))
        output[method] = {"measurements": measures}
    return output, photometry


def _save_example(
    staging: Path, sample_id: str, seed: int, condition: str, base: SceneBase, scene: Scene,
    corrected: dict, addition: np.ndarray, measurements: dict, settings: dict,
) -> dict:
    preview = settings["preview"]
    view = preview["intensity"]
    images = {
        "original": ("混合观测", scene.observed, view),
        "background_truth": ("背景真值", base.background, view),
        "target_truth": ("光斑真值", scene.target, preview["target_truth"]),
        "hot_truth": ("热像素真值", scene.hot, preview["hot_truth"]),
        "noise_truth": ("合计噪声真值", scene.observed - base.background - scene.target, preview["noise_truth"]),
        "nohot_reference": ("同源无热观测", scene.nohot, view),
        **{f"response_{name}": (METHODS[name], image, view) for name, image in corrected.items()
           if name in DIRECT_METHODS or condition in settings["block_svd"]["example_conditions"]},
    }
    if np.any(addition):
        images["identity_addition"] = ("等价嵌入的非零补量", addition, preview["identity_addition"])
    files, ranges = _save_visuals(staging, sample_id, images)
    annotation = None
    evaluation = {"reason": "无光斑实测对照，无目标标注框"}
    if scene.annotation is not None:
        relative = sample_folder(staging, sample_id) / "标注.json"
        write_json(staging / relative, {**scene.annotation, "image_id": sample_id})
        annotation = files["annotation"] = relative.as_posix()
        evaluation = {"response": "response_fusion", "values": measurements["fusion"]["measurements"]}
    return {
        "sample_id": sample_id, "name": f"{settings['conditions'][condition]['name']} · seed {seed}",
        "group": "mixture", "seed": seed, "condition": condition,
        "image": files["original"], "files": files, "preview_ranges": ranges,
        "annotation": annotation, "evaluation": evaluation,
    }


def _run_trial(
    seed: int, condition: str, base: SceneBase, settings: dict, offsets: np.ndarray, threshold: float,
    samples: list, staging: Path,
) -> dict:
    scene = _scene(seed, base, settings, settings["conditions"][condition])
    candidates, mask, detection, fits = _fit_candidates(scene.observed, settings, offsets)
    corrected, corrections, details = _correct(scene.observed, candidates, fits, settings, threshold)
    stream = settings["block_svd"]["sham_stream_start"] + list(settings["conditions"]).index(condition)
    block_outputs, block_diagnostics = _block_corrections(
        scene.observed, candidates, mask, fits, corrections["fusion"], threshold, settings, _rng(seed, stream),
    )
    corrected.update(block_outputs)
    identity, addition = _reversible_embedding(scene.observed, corrections["fusion"], corrected["fusion"])
    methods, photometry = _measure(scene, corrected, mask, settings)
    actual_hot = scene.hot > 0
    detection.update({
        "true_count": int(actual_hot.sum()), "missed_true_count": int(np.count_nonzero(actual_hot & ~mask)),
        "false_count": int(np.count_nonzero(mask & ~actual_hot)),
        "psf_gate_pass_count": sum(row["psf_gate_pass"] for row in details),
        "anchor_psf_gate_pass_count": sum(row["psf_gate_pass"] and row["row_col"] == list(base.anchor) for row in details),
        "fusion_incompatible_count": sum(row["peer_rule"] == "peer_incompatible" for row in details),
        "fusion_too_few_peers_count": sum(row["peer_rule"] == "too_few_peers" for row in details),
        "fits": details,
    })
    record = {
        "candidate": detection, "anchor_row_col": base.anchor, "target_center_row_col": scene.center,
        "hot_truth_row_col_amplitude": _map_pixels(scene.hot), "annotation": scene.annotation,
        "methods": methods, "photometry": photometry, "embedding_identity": identity, "block_svd": block_diagnostics,
    }
    examples = settings["examples"]
    if seed == examples["seed"] and condition in examples["conditions"]:
        sample_id = f"{len(samples) + 1:03d}"
        samples.append(_save_example(staging, sample_id, seed, condition, base, scene, corrected, addition, methods, settings))
        record["sample_id"] = sample_id
    return record


def _summarize(trials: list, settings: dict) -> dict:
    config = settings["evaluation"]
    rng = _rng(config["bootstrap_seed"], 0)
    summary = {}
    for condition in settings["conditions"]:
        scenes = [seed_result["conditions"][condition] for seed_result in trials]
        methods = {
            name: {"measurements": {
                key: _describe([row["methods"][name]["measurements"][key] for row in scenes])
                for key in MEASUREMENT_KEYS
            }}
            for name in METHODS
        }
        pairs = {}
        for first, second in PAIRS:
            metrics = {}
            for key in MEASUREMENT_KEYS:
                values = [
                    (row["methods"][first]["measurements"][key], row["methods"][second]["measurements"][key])
                    for row in scenes
                ]
                difference = [a - b for a, b in values if a is not None and b is not None]
                interval = None
                if len(difference) > 1:
                    draws = rng.choice(difference, (config["bootstrap_repeats"], len(difference)), replace=True)
                    interval = np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist()
                metrics[key] = {**_describe(difference), "paired_bootstrap_mean_ci95": interval}
            pairs[f"{first}_minus_{second}"] = {"measurements": metrics}
        candidate_keys = (
            "count", "true_count", "missed_true_count", "false_count", "psf_gate_pass_count",
            "anchor_psf_gate_pass_count", "fusion_incompatible_count", "fusion_too_few_peers_count",
        )
        identities = [row["embedding_identity"] for row in scenes]
        block_measurements = [row["block_svd"]["methods"] for row in scenes if row["block_svd"]["columns"]]
        summary[condition] = {
            "n_seeds": len(scenes), "methods": methods, "paired_differences": pairs,
            "candidate": {key: _describe([row["candidate"][key] for row in scenes]) for key in candidate_keys},
            "frames_with_any_psf_gate_pass": sum(row["candidate"]["psf_gate_pass_count"] > 0 for row in scenes),
            "embedding_identity": {
                "frames_with_nonzero_addition": sum(row["addition_nonzero_pixels"] > 0 for row in identities),
                "max_addition_frobenius_norm": max(row["addition_frobenius_norm"] for row in identities),
                "max_round_trip_abs_error": max(row["round_trip_max_abs_error"] for row in identities),
            },
            "block_svd": {
                name: {
                    field: _describe([row[name][field] for row in block_measurements])
                    for field in ("addition_energy", "rank1_tail_frobenius")
                }
                for name in BLOCK_METHODS
            },
        }
    return {"conditions": summary}


def run_experiment(settings: dict, staging: Path) -> None:
    """运行单帧校正对照，输出逐种子数值记录及预先指定的样本。"""
    cv2.setNumThreads(1)
    test_seeds = _seed_sequence(settings["simulation"])
    calibration_seeds = _seed_sequence(settings["calibration"])
    if not test_seeds or set(test_seeds) & set(calibration_seeds):
        raise ValueError("校准与测试须使用独立种子。")
    if settings["examples"]["seed"] not in test_seeds or not set(settings["examples"]["conditions"]) <= settings["conditions"].keys():
        raise ValueError("预览须选用已配置的测试种子和条件。")
    offsets = np.array(list(product(settings["psf"]["center_offsets_px"], repeat=2)))
    calibration = _calibrate(settings, offsets)
    staging = Path(staging)
    staging.mkdir(parents=True, exist_ok=True)
    print(f"校准完成 · {len(calibration_seeds)} 帧", flush=True)
    trials, samples = [], []
    for index, seed in enumerate(test_seeds, 1):
        base = _scene_base(seed, settings["simulation"], settings["image_size"])
        threshold = calibration["score_threshold"]
        conditions = {
            name: _run_trial(seed, name, base, settings, offsets, threshold, samples, staging)
            for name in settings["conditions"]
        }
        trials.append({"seed": seed, "background_phases_radians": base.phases.tolist(), "conditions": conditions})
        if index % 8 == 0 or index == len(test_seeds):
            print(f"测试 · {index}/{len(test_seeds)} 个独立种子", flush=True)
    write_json(staging / "run.json", {
        "settings": settings, "samples": samples, "calibration": calibration,
        "summary": _summarize(trials, settings), "trials": trials,
        "software": {"numpy": np.__version__, "opencv": cv2.__version__},
        "protocol": {
            "variants": METHODS,
            "candidate": "所有路线共用首轮5×5中值残差的正亮点和孤立条件，保留所有候选，不要求行列互斥。只有候选中心被修改。",
            "simulation": "单张128×128浮点RAW模拟，背景为常量与两个可分离模式。光子背景和光斑分量分别采泊松计数并独立相加；另外模拟PRNU、暗电流及读出，无裁剪。每场景的热像素是同时加在同一无热观测的纯加性偏移。",
            "random_streams": "NumPy default_rng，SeedSequence([seed,stream])。1=背景相位及坏点锚点、2=PRNU、3=背景光子、4=暗电流、5=读出、6=坏点位置及异幅放置、7=光斑光子、8加条件序号=块错位补量。",
            "psf": "逐候选取局部9×9，排除全部候选中心。最小二乘平面与非负名义PSF，盲搜相对中心的小网格，胜出模板的截距预测受独立无光斑校准门限控制。",
            "calibration": "每个无光斑校准帧取所有候选统计量最大值，门限为 ceil((n+1)(1-alpha)) 次序统计量。测试只在严格大于门限时接受模板。",
            "peer": "足够候选时，peer直接减去其他候选局部中值残差的中位数。少候选时改用本候选局部中值。",
            "fusion": "留一中位数的预测方差为由MAD扣噪后估出坏点幅值内在方差，再加同伴中位数的抽样方差。其与翼部估计方差共同决定融合权重。少候选或超出兼容门限时只取本候选翼部估计。",
            "block_svd": "每列是9×9观测减盲拟合的残差块；图外和其他候选中心置零。对照用该矩阵的秩一近似，或先把融合估计幅值的各半放在四个距中心2像素的轴位置，再取秩一近似；错位组每列独立变更这四处位置，补量逐列等能。三路只回写非负的秩一中心行估计。",
            "embedding_identity": "从联合校正的正幅值估计选互异行列，构成秩一外积P。添加A=P−Hhat_sub，再扣P和其余候选Hhat_rest。与直接减Hhat比较，补量不进入校正估计。",
            "photometry": "原观测的固定5×5真值框背景环排除检测候选后取中值，各路线扣相同数值。框内带符号净通量除以同框真目标光学通量，绝对误差为此比值与1的距离。",
            "raw_error": "校正RAW对同源无热RAW的误差。分别在盲候选中心、真坏点中心和全图求RMSE，原亮度单位。",
            "blank_frame_positive_peak": "无光斑图内，以共用原观测的5×5局部中值为背景，名义PSF平滑后取整个图的最大正幅值。没有目标锚点和检测阈值。",
            "scrg_bsf": "scrg-bsf-v1.1，将各校正RAW与同单位原观测及同一矩形真值标注配对。",
            "paired_uncertainty": "各几何按独立种子内配对，报告均值差及种子重采样95%区间；不同几何单独汇总。",
        },
    })
