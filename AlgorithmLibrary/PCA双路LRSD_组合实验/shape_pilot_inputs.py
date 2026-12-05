"""Regenerate optical sources on locked, independent paired backgrounds."""

from dataclasses import replace
from math import cos, radians, sin

import numpy as np

from .cross_field_inputs import _replay_target_noise, prepare_cross_field_samples
from .guided_pilot_inputs import PilotSample


def _change_source(positive: PilotSample, blank: PilotSample, truth: dict, base: dict, beta: float) -> PilotSample:
    y, x = np.indices(positive.image.shape, dtype=np.float64)
    weak, strong = positive.provenance["targets"]
    wx, wy = weak["pixel_center_index_xy"]
    theta = radians(truth["angle"])
    u = (x - wx) * cos(theta) + (y - wy) * sin(theta)
    v = -(x - wx) * sin(theta) + (y - wy) * cos(theta)
    sx, sy = truth["ellipse_sigma"]
    target = weak["peak"] * np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))
    weak = {**weak, "shape": "rotated_ellipse", "sigma_xy": [sx, sy], "angle_degrees": truth["angle"]}
    bx, by = strong["pixel_center_index_xy"]
    radius_squared = (x - bx) ** 2 + (y - by) ** 2
    size = truth["bright_scale"]
    if truth["condition"] == "mismatch":
        target += strong["peak"] * (1 + radius_squared / size**2) ** -beta
        strong = {key: value for key, value in strong.items() if key != "sigma_xy"}
        strong.update(shape="moffat", alpha=size, beta=beta)
    else:
        target += strong["peak"] * np.exp(-0.5 * radius_squared / size**2)
        strong = {**strong, "shape": "round_gaussian", "sigma_xy": [size, size]}
    image = blank.image + _replay_target_noise(target, positive.provenance, base["synthetic"])
    background = blank.truth["B"]
    return replace(positive, image=image, truth={"B": background, "T": target, "N": image - background - target},
                   provenance={**positive.provenance, "targets": [weak, strong]})


def prepare_shape_samples(shape_design: dict, cross_design: dict, guide_design: dict) -> list[PilotSample]:
    plan = {cohort: entries for cohort, entries in shape_design["truth"].items() if isinstance(entries, list)}
    by_seed = {item["seed"]: item for rows in plan.values() for item in rows}
    previous = {seed for rows in cross_design["cohorts"].values() for seed, _ in rows}
    if len(by_seed) != sum(map(len, plan.values())) or previous & by_seed.keys():
        raise ValueError("形状验证使用独立、唯一的新种子。")
    cohorts = {name: [[item["seed"], item["condition"]] for item in items] for name, items in plan.items()}
    samples = prepare_cross_field_samples({**cross_design, "cohorts": cohorts}, guide_design)
    by_id = {sample.sample_id: sample for sample in samples}
    for i, sample in enumerate(samples):
        if sample.group == "real" or sample.provenance["pair_role"] != "positive":
            continue
        blank = by_id[sample.provenance["paired_sample_id"]]
        samples[i] = _change_source(sample, blank, by_seed[sample.provenance["scene_seed"]],
                                    guide_design, shape_design["truth"]["moffat_beta"])
    return samples
