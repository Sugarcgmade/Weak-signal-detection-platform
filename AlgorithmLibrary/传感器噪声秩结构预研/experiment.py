"""在单幅原始空间图像上测量噪声秩结构，以及交叉补量的分离效果。"""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import sqrt
from pathlib import Path
import json

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from AlgorithmLibrary.Common.archive import sample_folder
from AlgorithmLibrary.IPI.ipi import shrink_singular_values
from AlgorithmLibrary.IPI.run import preview_path, write_component
from AlgorithmLibrary.IPI.run_pca_components import gray_preview, write_json, write_png
from 评价体系.scrg_bsf import evaluate_scrg_bsf


GALLERY_NAMES = {
    "poisson": "光子散粒",
    "gaussian": "高斯读出",
    "dark_current": "暗电流",
    "prnu": "光响应不均匀",
    "hot_pixels": "热像素",
}
CONDITIONS = {
    "no_hot": "无热像素",
    "separate": "光斑与坏点分离",
    "intersection": "光斑位于行列交叉",
    "overlap": "光斑与坏点同像素",
}
METHODS = {
    "plain": "原图直接分解",
    "direct": "同候选直接校正",
    "aligned": "定向交叉补全",
    "sham": "错位交叉对照",
    "carrier": "定向补全加扩展载体",
    "carrier_sham": "错位扩展载体对照",
}
PAIRS = (
    ("aligned", "plain"),
    ("aligned", "sham"),
    ("aligned", "direct"),
    ("carrier", "aligned"),
    ("carrier", "carrier_sham"),
    ("carrier", "direct"),
)
SPECTRUM_KEYS = ("first_one_energy", "first_five_energy", "r90", "rank")
MEASUREMENT_KEYS = (
    "rank1_tail_to_hot_norm",
    "hot_low_rank_support_fraction",
    "hot_low_rank_relative_error",
    "hot_low_rank_support_relative_error",
    "target_aperture_flux_ratio",
    "target_flux_absolute_relative_error",
    "target_roi_relative_l2",
    "off_roi_positive_max",
    "scrg",
    "bsf_local",
)
Pixel = tuple[int, int, float]


@dataclass(frozen=True)
class PCPResult:
    low_rank: np.ndarray
    sparse: np.ndarray
    solver: dict


@dataclass(frozen=True)
class InputTransform:
    input_image: np.ndarray
    addition: np.ndarray
    block: np.ndarray
    placement: dict


def _rng(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))


def _norm(image: np.ndarray) -> float:
    return float(np.linalg.norm(image.ravel()))


def _spectrum(image: np.ndarray, *, store_values: bool = False) -> dict:
    values = np.linalg.svd(image, compute_uv=False)
    energy = values**2
    total = float(energy.sum())
    cutoff = max(image.shape) * np.finfo(values.dtype).eps * values[0]
    result = {
        "rank": int(np.count_nonzero(values > cutoff)),
        "first_one_energy": float(energy[0] / total) if total else None,
        "first_five_energy": float(energy[:5].sum() / total) if total else None,
        "r90": int(np.searchsorted(np.cumsum(energy) / total, 0.90) + 1) if total else None,
        "frobenius_norm": sqrt(total),
        "rank1_tail_norm": float(np.linalg.norm(values[1:])),
    }
    if store_values:
        result["singular_values"] = values.tolist()
    return result


def _preflight_gallery(directory: Path, size: int) -> tuple[dict, dict, dict]:
    if directory.name == "数组":
        directory = directory.parent
    arrays, source_files, issues = {}, {}, []
    inputs = {"metadata": directory / "指标.json"}
    inputs.update({name: directory / "数组" / f"{name}.npy" for name in GALLERY_NAMES})
    metadata = {}
    for name, path in inputs.items():
        try:
            data = path.read_bytes()
            if name == "metadata":
                metadata = json.loads(data.decode("utf-8-sig"))
                for key in GALLERY_NAMES:
                    row = metadata["mechanisms"][key]
                    if len(row["grayscale_range"]) != 2:
                        raise ValueError(f"{key} 预览范围无效")
                    float(row["first_five_energy"])
                    int(row["singular_values_for_90_percent_energy"])
            else:
                image = np.load(BytesIO(data), allow_pickle=False)
                if image.shape == (1, size, size):
                    image = image[0]
                if image.shape != (size, size) or image.dtype.kind != "f" or not np.isfinite(image).all():
                    raise ValueError(f"需要有限的 {size}×{size} 浮点数组，实际 {image.shape}, {image.dtype}")
                arrays[name] = image.astype(np.float64)
            source_files[name] = {"path": str(path.resolve()), "sha256": sha256(data).hexdigest()}
        except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError) as error:
            issues.append(f"{path}：{error}")
    if issues:
        raise ValueError("图谱预检失败\n" + "\n".join(issues))
    return arrays, metadata, source_files


def _permutation_reference(image: np.ndarray, seed: int, stream: int, repeats: int) -> dict:
    rng = _rng(seed, stream)
    flat = image.ravel()
    values = [_spectrum(rng.permutation(flat).reshape(image.shape)) for _ in range(repeats)]
    return {
        "repeats": repeats,
        "quantile_probabilities": [0.025, 0.5, 0.975],
        "quantiles": {
            key: np.quantile([row[key] for row in values], [0.025, 0.5, 0.975]).tolist()
            for key in SPECTRUM_KEYS
        },
    }


def _map_pixels(image: np.ndarray) -> list[Pixel]:
    return [(int(row), int(col), float(image[row, col])) for row, col in zip(*np.nonzero(image), strict=True)]


def _independent_pixels(pixels: list[Pixel]) -> list[Pixel]:
    selected = []
    used_rows, used_cols = set(), set()
    for row, col, amplitude in pixels:
        if row in used_rows or col in used_cols:
            continue
        selected.append((row, col, amplitude))
        used_rows.add(row)
        used_cols.add(col)
    return selected


def _estimate_hot(image: np.ndarray, settings: dict) -> tuple[np.ndarray, list[Pixel], dict]:
    window = settings["median_window"]
    padded = np.pad(image, window // 2, mode="reflect")
    median = np.median(sliding_window_view(padded, (window, window)), axis=(-1, -2))
    residual = image - median
    center = float(np.median(residual))
    sigma = settings["mad_scale"] * float(np.median(np.abs(residual - center)))
    threshold = max(settings["absolute_threshold"], center + settings["relative_threshold"] * sigma)
    neighbors = np.ones((3, 3), dtype=np.uint8)
    neighbors[1, 1] = 0
    neighbor_max = cv2.dilate(residual, neighbors)
    peaks = (residual > threshold) & (neighbor_max < settings["neighbor_fraction"] * residual)
    proposed = sorted(_map_pixels(np.where(peaks, residual, 0.0)), key=lambda pixel: -pixel[2])
    selected = _independent_pixels(proposed)
    estimated = np.zeros_like(image)
    for row, col, amplitude in selected:
        estimated[row, col] = amplitude
    return estimated, selected, {
        "threshold": threshold,
        "scaled_mad": sigma,
        "residual_median": center,
        "above_threshold_count": int(np.count_nonzero(residual > threshold)),
        "isolated_count": len(proposed),
        "rejected_shared_axis_count": len(proposed) - len(selected),
        "selected_count": len(selected),
        "proposed_row_col_amplitude": proposed,
        "selected_row_col_amplitude": selected,
    }


def _rank_one_block(
    pixels: list[Pixel], size: int, extra: int, amplitude_factor: float, rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    left = np.zeros(size)
    right = np.zeros(size)
    for row, col, amplitude in pixels:
        left[row] = right[col] = sqrt(amplitude)
    carrier_rows, carrier_cols, carrier_amplitude = [], [], None
    if pixels and extra:
        carrier_rows = rng.choice(np.flatnonzero(left == 0), size=extra, replace=False).tolist()
        carrier_cols = rng.choice(np.flatnonzero(right == 0), size=extra, replace=False).tolist()
        carrier_amplitude = amplitude_factor * float(np.median([item[2] for item in pixels]))
        left[carrier_rows] = right[carrier_cols] = sqrt(carrier_amplitude)
    return np.outer(left, right), {
        "carrier_rows": carrier_rows,
        "carrier_cols": carrier_cols,
        "carrier_amplitude": carrier_amplitude,
    }


def _misplace_block(block: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    source_rows = np.flatnonzero(np.any(block != 0, axis=1))
    source_cols = np.flatnonzero(np.any(block != 0, axis=0))
    row_options = np.setdiff1d(np.arange(block.shape[0]), source_rows)
    col_options = np.setdiff1d(np.arange(block.shape[1]), source_cols)
    rows = rng.choice(row_options, size=source_rows.size, replace=False)
    cols = rng.choice(col_options, size=source_cols.size, replace=False)
    shifted = np.zeros_like(block)
    shifted[np.ix_(rows, cols)] = block[np.ix_(source_rows, source_cols)]
    return shifted, {
        "sham_source_rows": source_rows.tolist(),
        "sham_source_cols": source_cols.tolist(),
        "sham_destination_rows": rows.tolist(),
        "sham_destination_cols": cols.tolist(),
    }


def _gallery_results(
    arrays: dict, metadata: dict, settings: dict, staging: Path,
) -> tuple[dict, list]:
    gallery, samples = {}, []
    for index, (name, image) in enumerate(arrays.items(), 1):
        sample_id = f"{index:03d}"
        source = metadata["mechanisms"][name]
        config = settings["gallery"]
        detail = _spectrum(image, store_values=True)
        _, _, candidates = _estimate_hot(image, settings["candidate"])
        record = {
            "sample_id": sample_id,
            "source_metrics": source,
            "spectrum": detail,
            "array_mean": float(image.mean()),
            "array_std": float(image.std()),
            "permutation_reference": _permutation_reference(
                image, config["permutation_seed"], index, config["permutation_repeats"]
            ),
            "candidate": candidates,
        }
        limits = tuple(source["grayscale_range"])
        images = {"original": (f"{index:03d}_{GALLERY_NAMES[name]}", image, limits)}
        if name == "dark_current":
            centered = image - config["dark_offset"]
            record["after_fixed_offset"] = {
                "offset": config["dark_offset"],
                "spectrum": _spectrum(centered, store_values=True),
                "permutation_reference": _permutation_reference(
                    centered, config["permutation_seed"], index, config["permutation_repeats"]
                ),
            }
            images["dark_centered"] = ("扣已知偏置后的暗电流", centered, limits)
        if name == "hot_pixels":
            record["oracle"], extra_images = _hot_oracle(image, config["oracle_gamma"], limits)
            images.update(extra_images)
        files, ranges = _save_visuals(staging, sample_id, images)
        gallery[name] = record
        samples.append({
            "sample_id": sample_id, "name": GALLERY_NAMES[name], "group": "gallery",
            "image": files["original"], "files": files, "preview_ranges": ranges,
            "evaluation": {"reason": "单机制残差图没有目标标注框"},
        })
    return gallery, samples


def _hot_oracle(hot: np.ndarray, gamma_values: list[float], limits: tuple) -> tuple[dict, dict]:
    known = sorted(_map_pixels(hot), key=lambda pixel: -pixel[2])
    selected = _independent_pixels(known)
    block, _ = _rank_one_block(selected, hot.shape[0], 0, 1.0, _rng(0, 0))
    for row, col, _ in selected:
        block[row, col] = 0.0
    original = _spectrum(hot)
    norm, tail = original["frobenius_norm"], original["rank1_tail_norm"]
    sweep = []
    for gamma in gamma_values:
        addition = gamma * block
        spectrum = _spectrum(hot + addition, store_values=True)
        sweep.append({
            "gamma": gamma,
            "spectrum": spectrum,
            "tail_to_original_norm": spectrum["rank1_tail_norm"] / norm,
            "tail_to_unfilled_tail": spectrum["rank1_tail_norm"] / tail if tail else None,
            "addition_energy_over_hot_energy": (_norm(addition) / norm)**2,
        })
    return {
        "true_row_col_amplitude": known,
        "selected_count": len(selected),
        "sweep": sweep,
    }, {
        "oracle_addition": ("真值交叉补量", block, limits),
        "oracle_completed": ("仅热像素加真值补量", hot + block, limits),
    }


def _pcp(image: np.ndarray, settings: dict) -> PCPResult:
    """用 ADMM 求等式约束 PCP，并记录可行上界与可行对偶下界。"""
    image_norm = _norm(image) or 1.0
    weight = settings["lambda_factor"] / sqrt(max(image.shape))
    rho = settings["initial_penalty"]
    sparse, dual = np.zeros_like(image), np.zeros_like(image)
    limit = settings["max_iterations"]
    for iteration in range(1, limit + 1):
        low_rank, rank = shrink_singular_values(image - sparse + dual / rho, 1.0 / rho)
        sparse_argument = image - low_rank + dual / rho
        previous_sparse = sparse
        sparse = np.sign(sparse_argument) * np.maximum(np.abs(sparse_argument) - weight / rho, 0.0)
        residual = image - low_rank - sparse
        dual += rho * residual
        if iteration % settings["check_interval"] and iteration < limit:
            continue

        absolute_residual = _norm(residual)
        fit_error = absolute_residual / image_norm
        dual_residual = rho * _norm(sparse - previous_sparse)
        upper = float(np.linalg.svd(low_rank, compute_uv=False).sum())
        upper += weight * float(np.abs(image - low_rank).sum())
        dual_scale = max(
            1.0, np.linalg.svd(dual, compute_uv=False)[0], np.abs(dual).max() / weight,
        )
        lower = float(np.sum(dual * image)) / dual_scale
        gap = max(0.0, upper - lower) / (upper or 1.0)
        if not np.isfinite((absolute_residual, upper, lower)).all():
            raise ValueError("PCP 迭代出现非有限值。")
        converged = bool(fit_error <= settings["fit_tolerance"] and gap <= settings["relative_duality_gap_tolerance"])
        if converged or iteration == limit:
            break
        ratio = settings["penalty_residual_ratio"]
        if absolute_residual > ratio * dual_residual:
            rho = min(settings["max_penalty"], 2.0 * rho)
        elif dual_residual > ratio * absolute_residual:
            rho = max(settings["min_penalty"], rho / 2.0)

    return PCPResult(low_rank, sparse, {
        "converged": converged,
        "iterations": iteration,
        "output_low_rank": rank,
        "output_sparse_nonzero": int(np.count_nonzero(sparse)),
        "relative_fit_residual": fit_error,
        "absolute_fit_residual": absolute_residual,
        "dual_residual_frobenius": dual_residual,
        "relative_duality_gap": gap,
        "feasible_objective_upper_bound": upper,
        "feasible_dual_lower_bound": lower,
        "final_penalty": rho,
        "lambda": weight,
    })


def _scene_components(seed: int, settings: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """生成同源的无热观测；各热像素几何在其上添加确定的 H。"""
    size = settings["image_size"]
    config = settings["simulation"]
    axis = np.arange(size)
    rng = _rng(seed, 1)
    margin = config["target_margin"]
    row, col = rng.integers(margin, size - margin, size=2).tolist()
    phases = rng.uniform(0, 2 * np.pi, size=(2, 2))
    background = np.full((size, size), config["background_level"])
    for mode, (amplitude, phase) in enumerate(zip(config["background_mode_amplitudes"], phases, strict=True), 1):
        angle = 2 * np.pi * mode * axis / size
        background += amplitude * np.outer(np.sin(angle + phase[0]), np.cos(angle + phase[1]))
    distance2 = (axis[:, None] - row)**2 + (axis[None, :] - col)**2
    target = config["target_peak"] * np.exp(-0.5 * distance2 / config["target_sigma"]**2)

    deviations = _rng(seed, 2).normal(0.0, config["prnu_sigma"], size=background.shape)
    gain = 1.0 + deviations - deviations.mean()
    photo_scale = config["photo_scale"]
    photons = _rng(seed, 3).poisson((background + target) * gain * photo_scale) / photo_scale
    dark_scale = config["dark_scale"]
    dark = _rng(seed, 4).poisson(config["dark_level"] * dark_scale, size=background.shape) / dark_scale
    read = _rng(seed, 5).normal(0, config["read_sigma"], size=background.shape)

    half_width = settings["evaluation"]["roi_half_width"]
    annotation = {
        "image_id": f"scene-{seed}", "image_width": size, "image_height": size,
        "roi": {"x": col - half_width, "y": row - half_width, "w": 2 * half_width + 1, "h": 2 * half_width + 1},
    }
    return background, target, photons + dark + read, {
        "target_center_row_col": [row, col], "background_phases_radians": phases.tolist(),
        "annotation": annotation,
        "noise_without_hot_rms": float(np.sqrt(np.mean((photons + dark + read - background - target)**2))),
    }


def _hot_maps(seed: int, center: list[int], size: int, config: dict) -> dict:
    row, col = center
    rng = _rng(seed, 6)
    axis = np.arange(size)
    row_pool = axis[np.abs(axis - row) >= config["separate_axis_distance"]]
    col_pool = axis[np.abs(axis - col) >= config["separate_axis_distance"]]

    anchor_rows = rng.choice(row_pool, size=2, replace=False)
    anchor_cols = rng.choice(col_pool, size=2, replace=False)
    remaining_rows = np.setdiff1d(row_pool, anchor_rows)
    remaining_cols = np.setdiff1d(col_pool, anchor_cols)
    indices = rng.choice(remaining_rows.size * remaining_cols.size, size=config["hot_count"] - 2, replace=False)
    common = list(zip(remaining_rows[indices // remaining_cols.size], remaining_cols[indices % remaining_cols.size]))
    placements = {
        "no_hot": [],
        "separate": list(zip(anchor_rows, anchor_cols, strict=True)) + common,
        "intersection": [(row, anchor_cols[0]), (anchor_rows[1], col)] + common,
        "overlap": [(row, col), (anchor_rows[1], anchor_cols[1])] + common,
    }
    maps = {}
    for name, coordinates in placements.items():
        hot = np.zeros((size, size))
        for r, c in coordinates:
            hot[r, c] = config["hot_amplitude"]
        maps[name] = hot
    return maps


def _transforms(
    image: np.ndarray, estimated: np.ndarray, candidates: list[Pixel], config: dict,
    seed: int, geometry_index: int,
) -> dict[str, InputTransform]:
    base = image - estimated
    zero = np.zeros_like(image)
    results = {
        "plain": InputTransform(image, zero, zero, {}),
        "direct": InputTransform(base, -estimated, zero, {}),
    }
    groups = (("aligned", "sham", 0), ("carrier", "carrier_sham", config["extra_rows_and_columns"]))
    for index, (aligned_name, sham_name, extra) in enumerate(groups):
        rng = _rng(seed, 20 + 4 * geometry_index + index)
        block, placement = _rank_one_block(candidates, image.shape[0], extra, config["amplitude_factor"], rng)
        misplaced, sham = _misplace_block(block, rng)
        addition = block - estimated
        for row, col, _ in candidates:
            addition[row, col] = 0.0
        results[aligned_name] = InputTransform(image + addition, addition, block, placement)
        results[sham_name] = InputTransform(base + misplaced, misplaced - estimated, misplaced, placement | sham)
    return results


def _method_result(
    result: PCPResult, transform: InputTransform, hot: np.ndarray, no_hot_low: np.ndarray,
    image: np.ndarray, target: np.ndarray, annotation: dict, settings: dict,
) -> tuple[dict, np.ndarray]:
    low_rank_delta = result.low_rank - transform.addition - no_hot_low
    hot_mask = hot > 0
    hot_norm = _norm(hot)
    hot_spectrum = _spectrum(hot + transform.addition)
    block_spectrum = _spectrum(transform.block)
    block_norm = block_spectrum["frobenius_norm"]
    addition_norm = _norm(transform.addition)
    box = annotation["roi"]
    roi = np.s_[box["y"] : box["y"] + box["h"], box["x"] : box["x"] + box["w"]]
    outside = np.ones(image.shape, dtype=bool)
    outside[roi] = False
    sparse = result.sparse
    flux_ratio = float(sparse[roi].sum() / target[roi].sum())
    metric = evaluate_scrg_bsf(
        image, sparse, annotation, inner_scale=settings["inner_scale"], outer_scale=settings["outer_scale"]
    )
    return {
        "solver": result.solver,
        "transform": {
            "placement": transform.placement,
            "block_rank": block_spectrum["rank"],
            "block_nonzero": int(np.count_nonzero(transform.block)),
            "block_frobenius_norm": block_norm,
            "block_l1_over_nuclear_pcp_cost": (
                result.solver["lambda"] * float(np.abs(transform.block).sum()) / block_norm if block_norm else None
            ),
            "addition_frobenius_norm": addition_norm,
            "addition_energy_over_hot_energy": (addition_norm / hot_norm)**2 if hot_norm else None,
            "true_hot_plus_addition_spectrum": hot_spectrum,
        },
        "measurements": {
            "rank1_tail_to_hot_norm": hot_spectrum["rank1_tail_norm"] / hot_norm if hot_norm else None,
            "hot_low_rank_support_fraction": (
                float(low_rank_delta[hot_mask].sum() / hot.sum()) if hot_norm else None
            ),
            "hot_low_rank_relative_error": _norm(low_rank_delta - hot) / hot_norm if hot_norm else None,
            "hot_low_rank_support_relative_error": (
                _norm((low_rank_delta - hot)[hot_mask]) / hot_norm if hot_norm else None
            ),
            "target_aperture_flux_ratio": flux_ratio,
            "target_flux_absolute_relative_error": abs(flux_ratio - 1.0),
            "target_roi_relative_l2": _norm(sparse[roi] - target[roi]) / _norm(target[roi]),
            "off_roi_positive_max": max(0.0, float(sparse[outside].max())),
            **metric,
        },
    }, low_rank_delta


def _save_visuals(staging: Path, sample_id: str, images: dict) -> tuple[dict, dict]:
    files, ranges = {}, {}
    for key, (label, image, limits) in images.items():
        folder = "最终目标响应图" if key.startswith("response_") else ""
        relative = sample_folder(staging, sample_id, folder) / f"{label}.tif"
        path = staging / relative
        write_component(path, image)
        write_png(preview_path(path), gray_preview(image, *limits))
        files[key] = relative.as_posix()
        ranges[key] = list(limits)
    return files, ranges


def _representative_sample(
    sample_id: str, condition: str, seed: int, images: dict, annotation: dict, methods: dict, staging: Path,
) -> dict:
    files, ranges = _save_visuals(staging, sample_id, images)
    roi_path = sample_folder(staging, sample_id) / "标注.json"
    write_json(staging / roi_path, {**annotation, "image_id": sample_id})
    files["annotation"] = roi_path.as_posix()
    return {
        "sample_id": sample_id, "name": f"{CONDITIONS[condition]} · seed {seed}",
        "group": "mixture", "seed": seed, "condition": condition,
        "image": files["original"], "files": files, "preview_ranges": ranges,
        "annotation": files["annotation"],
        "evaluation": {"response": "response_carrier", "values": methods["carrier"]["measurements"]},
    }


def _run_scene(seed: int, settings: dict, staging: Path, samples: list, save_images: bool) -> dict:
    background, target, without_hot, record = _scene_components(seed, settings)
    hot_maps = _hot_maps(seed, record["target_center_row_col"], settings["image_size"], settings["simulation"])
    reference = _pcp(without_hot, settings["pcp"])
    preview = settings["preview"]
    annotation = record["annotation"]
    trials = {}
    for geometry_index, (condition, hot) in enumerate(hot_maps.items()):
        image = without_hot + hot
        estimated, candidates, candidate_record = _estimate_hot(image, settings["candidate"])
        chosen = estimated > 0
        hot_mask = hot > 0
        candidate_record.update({
            "true_count": int(hot_mask.sum()),
            "selected_true_count": int(np.count_nonzero(chosen & hot_mask)),
            "selected_false_count": int(np.count_nonzero(chosen & ~hot_mask)),
            "missed_true_count": int(np.count_nonzero(hot_mask & ~chosen)),
            "estimate_relative_error": _norm(estimated - hot) / _norm(hot) if hot_mask.any() else None,
        })
        transforms = _transforms(image, estimated, candidates, settings["carrier"], seed, geometry_index)
        fitted = [(without_hot, reference)]
        methods = {}
        images = {
            "original": ("混合观测", image, preview["original"]),
            "background_truth": ("背景真值", background, preview["background_truth"]),
            "target_truth": ("光斑真值", target, preview["target_truth"]),
            "hot_truth": ("热像素真值", hot, preview["hot_truth"]),
            "noise_truth": ("合计噪声真值", image - background - target, preview["noise_truth"]),
        }
        for name, transform in transforms.items():
            result = next((fit for prior, fit in fitted if np.array_equal(prior, transform.input_image)), None)
            if result is None:
                result = _pcp(transform.input_image, settings["pcp"])
                fitted.append((transform.input_image, result))
            methods[name], low_delta = _method_result(
                result, transform, hot, reference.low_rank, image, target, annotation, settings["evaluation"]
            )
            if save_images:
                images[f"response_{name}"] = (f"S_{METHODS[name]}", result.sparse, preview["response"])
                if name in ("aligned", "carrier"):
                    images[f"addition_{name}"] = (f"A_{METHODS[name]}", transform.addition, preview["addition"])
                if name in ("direct", "carrier"):
                    images[f"low_rank_hot_delta_{name}"] = (
                        f"低秩侧热像素归属_{METHODS[name]}", low_delta, preview["low_rank_hot_delta"]
                    )
        trial = {
            "candidate": candidate_record,
            "true_hot_row_col_amplitude": _map_pixels(hot),
            "methods": methods,
        }
        if save_images:
            sample_id = f"{len(samples) + 1:03d}"
            samples.append(_representative_sample(sample_id, condition, seed, images, annotation, methods, staging))
            trial["sample_id"] = sample_id
        trials[condition] = trial
    return {"seed": seed, **record, "no_hot_reference_solver": reference.solver, "conditions": trials}


def _describe(values: list[float | None]) -> dict:
    data = np.array([value for value in values if value is not None])
    if not data.size:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "n": int(data.size), "mean": float(data.mean()), "median": float(np.median(data)),
        "min": float(data.min()), "max": float(data.max()),
    }


def _summarize(scenes: list, settings: dict) -> dict:
    rng = _rng(settings["bootstrap_seed"], 0)
    conditions = {}
    for condition in CONDITIONS:
        trials = [scene["conditions"][condition] for scene in scenes]
        methods = {}
        for name in METHODS:
            entries = [trial["methods"][name] for trial in trials]
            solver = [entry["solver"] for entry in entries]
            diag_keys = ("block_l1_over_nuclear_pcp_cost", "addition_energy_over_hot_energy")
            methods[name] = {
                "solver_converged_count": sum(result["converged"] for result in solver),
                "solver_iterations": _describe([result["iterations"] for result in solver]),
                "solver_max_relative_fit_residual": max(result["relative_fit_residual"] for result in solver),
                "solver_max_relative_duality_gap": max(result["relative_duality_gap"] for result in solver),
                "transforms": {key: _describe([entry["transform"][key] for entry in entries]) for key in diag_keys},
                "measurements": {
                    key: _describe([entry["measurements"][key] for entry in entries]) for key in MEASUREMENT_KEYS
                },
            }
        paired = {}
        for first, second in PAIRS:
            available = [
                (scene["seed"], trial["methods"][first]["measurements"], trial["methods"][second]["measurements"])
                for scene, trial in zip(scenes, trials, strict=True)
                if scene["no_hot_reference_solver"]["converged"]
                and trial["methods"][first]["solver"]["converged"] and trial["methods"][second]["solver"]["converged"]
            ]
            measurements = {}
            for key in MEASUREMENT_KEYS:
                difference = [a[key] - b[key] for _, a, b in available if a[key] is not None and b[key] is not None]
                stat = _describe(difference)
                bounds = None
                if len(difference) > 1:
                    size = (settings["bootstrap_repeats"], len(difference))
                    bootstrap_means = rng.choice(difference, size=size, replace=True).mean(axis=1)
                    bounds = np.quantile(bootstrap_means, [0.025, 0.975]).tolist()
                measurements[key] = {**stat, "paired_bootstrap_mean_ci95": bounds}
            paired[f"{first}_minus_{second}"] = {
                "converged_pair_seeds": [seed for seed, _, _ in available], "measurements": measurements,
            }
        candidate_keys = ("selected_count", "selected_true_count", "selected_false_count", "missed_true_count")
        conditions[condition] = {
            "n_seeds": len(trials),
            "candidate": {key: _describe([trial["candidate"][key] for trial in trials]) for key in candidate_keys},
            "methods": methods, "paired_differences": paired,
        }
    return {"conditions": conditions}


def run_experiment(settings: dict, gallery_dir: Path, staging: Path) -> None:
    """运行冻结参数，写入 run.json 和预检后的逐样本图像。"""
    cv2.setNumThreads(1)
    arrays, metadata, source_files = _preflight_gallery(Path(gallery_dir), settings["image_size"])
    seeds = settings["simulation"]["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("实验须使用非空且不重复的场景种子。")
    staging = Path(staging)
    staging.mkdir(parents=True, exist_ok=True)
    gallery, samples = _gallery_results(arrays, metadata, settings, staging)
    scenes = []
    for index, seed in enumerate(seeds):
        print(f"场景 {index + 1}/{len(seeds)} · seed {seed}", flush=True)
        scenes.append(_run_scene(seed, settings, staging, samples, save_images=index == 0))
    write_json(staging / "run.json", {
        "settings": settings,
        "software": {"numpy": np.__version__, "opencv": cv2.__version__},
        "input_checksums": source_files,
        "gallery_metadata": metadata,
        "samples": samples,
        "gallery": gallery,
        "scenes": scenes,
        "summary": _summarize(scenes, settings["evaluation"]),
        "protocol": {
            "matrix": "单帧原域，矩阵行与列对应实际空间行、列。各路线用原亮度单位。",
            "variants": METHODS,
            "conditions": CONDITIONS,
            "simulation": "B 为常量与两个分离正弦模式；光子计数以 (B+T)×PRNU 为率，另加暗电流计数与高斯读出。模拟无裁剪。每个种子共用同一 B、T 和非热噪声。",
            "random_streams": "NumPy default_rng，SeedSequence([seed,stream])。模拟 1=背景相位及光斑中心、2=PRNU、3=光子、4=暗电流、5=读出、6=热像素位置。错位及载体用 20+4×几何序号+块类型序号。",
            "pcp": "最小化 ||L||_*+λ||S||_1；L+S=输入。恢复原域低秩侧为 L−A；响应为带符号 S。",
            "sham": "在相同的 Y−Hhat 上加同行列置换的 P_sham。P 与 P_sham 的能量、直方图和秩相同。由于 A=P−Hhat，A 的能量可能不同；相应扣回各自的 A。",
            "rank1_tail_to_hot_norm": "||σ₂:(H+A)||₂ / ||H||_F，原图、直接校正、两类补全及其错位对照共用当前种子的真实 H 作分母。",
            "hot_low_rank": "ΔL=L−A−L(Y_without_hot)；归属比例为 Σ_H ΔL/Σ_H H，原域全图归属误差为 ||ΔL−H||_F/||H||_F。直接校正的 A=−Hhat。",
            "target_aperture_flux_ratio": "原单位带符号 S 在真值 5×5 框的和除以同框真实光斑 T 的和；绝对通量误差为该比值离 1 的绝对差。",
            "target_roi_relative_l2": "||S−T||_F/||T||_F，分子分母仅取真值框。",
            "off_roi_positive_max": "真值框外 S 的最大正响应，原亮度单位；未经过检测阈值。",
            "scrg_bsf": "scrg-bsf-v1.1，按该样本原观测对比处理后同单位 S，使用冻结的矩形 ROI 与比例背景环。",
            "paired_uncertainty": "各几何独立汇报种子内配对差。仅纳入两路线与同源无热参照均达预设停止条件的种子。按种子重采样，给均值差的百分位 95% 区间。几何和像素不增加独立重复数。",
            "visual_examples": "选固定第一个种子，图像保留 float64 TIFF。预览按角色固定范围线性映射，显示越界值有裁剪。未出图的种子可从记录和设置重建。",
        },
    })
