"""Prepare locked development and confirmation images for the cross-field pilot."""

from dataclasses import replace
from hashlib import sha256
from math import cos, radians, sin

import cv2
import numpy as np

from AlgorithmLibrary.IPI.run import ROOT

from .guided_pilot_inputs import PilotSample, _real_sample, _sample, _synthetic_pair


CONDITIONS = {"nominal": "平滑无坏点", "hot": "强热像素", "cluster": "条纹与邻接坏点", "mismatch": "PSF 失配"}
COHORTS = {"development": "开发", "confirmation": "确认"}


def _replay_target_noise(target: np.ndarray, provenance: dict, settings: dict) -> np.ndarray:
    seed, streams = provenance["scene_seed"], provenance["streams"]
    gain_rng = np.random.default_rng(np.random.SeedSequence([seed, streams["prnu"]]))
    shot_rng = np.random.default_rng(np.random.SeedSequence([seed, streams["target_shot"]]))
    gain = np.maximum(0, gain_rng.normal(1.0, settings["prnu_sigma"], target.shape))
    gain /= gain.mean()
    factor = settings["photon_scale"]
    return shot_rng.poisson(target * gain * factor) / factor


def _shape_variation(positive: PilotSample, settings: dict) -> tuple[np.ndarray, list[dict]]:
    ys, xs = np.indices(positive.image.shape, dtype=np.float64)
    ellipse, moffat = positive.provenance["targets"]
    sx, sy = settings["ellipse_sigma_xy"]
    angle = radians(settings["ellipse_angle_degrees"])
    x, y = ellipse["pixel_center_index_xy"]
    u = (xs - x) * cos(angle) + (ys - y) * sin(angle)
    v = -(xs - x) * sin(angle) + (ys - y) * cos(angle)
    target = ellipse["peak"] * np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))
    x, y = moffat["pixel_center_index_xy"]
    alpha, beta = settings["moffat_alpha"], settings["moffat_beta"]
    target += moffat["peak"] * (1 + ((xs - x) ** 2 + (ys - y) ** 2) / alpha**2) ** -beta
    return target, [
        {**ellipse, "shape": "rotated_ellipse", "sigma_xy": [sx, sy], "angle_degrees": settings["ellipse_angle_degrees"]},
        {key: value for key, value in moffat.items() if key != "sigma_xy"} | {"shape": "moffat", "alpha": alpha, "beta": beta},
    ]


def _cluster_pixels(blank: PilotSample, first_target: dict, settings: dict) -> list[tuple[int, int]]:
    h, w = blank.image.shape
    rng = np.random.default_rng(np.random.SeedSequence([blank.provenance["scene_seed"], settings["rng_stream"]]))
    x, y = first_target["pixel_center_index_xy"]
    x += settings["anchor_dx"]
    pairs = [(x, y), (x + 1, y)]
    while len(pairs) < 2 * settings["count"]:
        x, y = int(rng.integers(5, w - 5)), int(rng.integers(5, h - 5))
        if (x, y) not in pairs and (x + 1, y) not in pairs:
            pairs.extend(((x, y), (x + 1, y)))
    return pairs


def _paired_scene(
    first: int, cohort: str, seed: int, condition: str, shape: tuple[int, int], base: dict,
    design: dict, source_hash: str,
) -> list[PilotSample]:
    profile = design["conditions"][condition]
    noise = {**base, "hot_pixel_fraction": profile["hot_fraction"], "hot_pixel_intensity": profile["hot_intensity"]}
    scene = {"seed": seed, "texture": profile["texture"], "peaks": design["target_peaks"]}
    positive, blank = _synthetic_pair(first, scene, shape, noise, source_hash)
    targets = [{**item, "shape": "gaussian"} for item in positive.provenance["targets"]]
    target = positive.truth["T"]
    peaks = positive.image - blank.image
    if condition == "mismatch":
        target, targets = _shape_variation(positive, design["mismatch"])
        peaks = _replay_target_noise(target, blank.provenance, noise)
    blank_data = blank.image.copy()
    cluster = []
    if condition == "cluster":
        cluster = _cluster_pixels(blank, targets[0], design["cluster"])
        for x, y in cluster:
            blank_data[y, x] += design["cluster"]["pixel_increment"]
    radius = design["target_box_radius"]
    boxes = [(x - radius, y - radius, x + radius + 1, y + radius + 1)
             for x, y in (item["pixel_center_index_xy"] for item in targets)]
    common = {"condition": condition, "cohort": cohort, "scene_id": str(seed), "hot_fraction": profile["hot_fraction"],
              "hot_intensity": profile["hot_intensity"], "cluster_pixel_xy": cluster}
    samples = []
    frames = ((positive, blank_data + peaks, target, boxes, targets), (blank, blank_data, np.zeros(shape), [], []))
    for offset, (source, image, signal, rois, source_targets) in enumerate(frames):
        label = "有斑" if offset == 0 else "无斑"
        name = f"{COHORTS[cohort]} · {CONDITIONS[condition]} · {seed} · {label}"
        background = source.truth["B"]
        provenance = {**source.provenance, **common, "targets": source_targets}
        samples.append(_sample(first + offset, name, cohort, image, rois, provenance,
                               {"B": background, "T": signal, "N": image - background - signal}))
    return samples


def prepare_cross_field_samples(design: dict, base: dict) -> list[PilotSample]:
    shape = tuple(base["shape"])
    synthetic = base["synthetic"]
    errors, samples = [], []
    try:
        source_hash = sha256((ROOT / synthetic["source_profile"]).read_bytes()).hexdigest()
    except OSError as error:
        errors.append(str(error))
    else:
        for cohort, scenes in design["cohorts"].items():
            for seed, condition in scenes:
                try:
                    samples.extend(_paired_scene(len(samples) + 1, cohort, seed, condition, shape, synthetic,
                                                 design["synthetic"], source_hash))
                except (ValueError, KeyError, TypeError) as error:
                    errors.append(f"{cohort} {seed}，{error}")
    for crop in design["real_crops"]:
        try:
            sample = _real_sample(len(samples) + 1, shape, {**base["real"], **crop})
            order, factor = crop["roi_index"] + 1, crop["downsample"]
            scale = "原像素间距" if factor == 1 else f"{factor} 倍降采样"
            samples.append(replace(sample, name=f"PWM100 · 第 {order} 框 · {scale}",
                                   provenance={**sample.provenance, "scene_id": "PWM100"}))
        except (OSError, KeyError, TypeError, ValueError, cv2.error) as error:
            errors.append(f"PWM100 {crop}，{error}")
    if errors:
        raise ValueError("输入预检未通过。\n" + "\n".join(errors))
    return samples
