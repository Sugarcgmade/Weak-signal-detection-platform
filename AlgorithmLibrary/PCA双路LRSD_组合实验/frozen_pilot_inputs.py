"""Generate a balanced, independent confirmation group for fixed-threshold evaluation."""

from dataclasses import replace
from itertools import product

import numpy as np

from .cross_field_inputs import prepare_cross_field_samples
from .guided_pilot_inputs import PilotSample
from .shape_pilot_inputs import _change_source


GEOMETRY_LABELS = {"near_round": "近圆", "ellipse": "椭圆"}


def _geometry(seed: int, condition: str, weak_geometry: str, settings: dict) -> dict:
    generator = np.random.default_rng(np.random.SeedSequence([seed, settings["geometry_rng_stream"]]))
    angle = float(generator.uniform(*settings["angle_range_deg"]))
    if weak_geometry == "near_round":
        short = generator.uniform(*settings["near_round_sigma"])
        long = short * generator.uniform(*settings["near_round_aspect"])
    else:
        long, short = [generator.uniform(*bounds) for bounds in settings["ellipse_sigmas"]]
    bright_bounds = settings["bright_moffat_alpha"] if condition == "mismatch" else settings["bright_sigma"]
    return {
        "seed": seed, "condition": condition, "weak_geometry": weak_geometry, "angle": angle,
        "ellipse_sigma": [float(long), float(short)], "bright_scale": float(generator.uniform(*bright_bounds)),
    }


def prepare_frozen_samples(frozen: dict, cross: dict, shape: dict, guide: dict) -> list[PilotSample]:
    settings = frozen["synthetic"]
    cells = product(settings["conditions"], settings["weak_geometry"], range(settings["scenes_per_cell"]))
    records = [
        _geometry(settings["first_seed"] + index, condition, geometry, settings)
        for index, (condition, geometry, _) in enumerate(cells)
    ]
    previous = {seed for items in cross["cohorts"].values() for seed, _ in items}
    previous.update(entry["seed"] for stage in ("development", "confirmation") for entry in shape["truth"][stage])
    if any(item["seed"] in previous for item in records):
        raise ValueError("冻结确认的场景种子必须独立于已用开发和确认种子。")
    by_seed = {record["seed"]: record for record in records}
    cohorts = {"confirmation": [[row["seed"], row["condition"]] for row in records]}
    samples = prepare_cross_field_samples({**cross, "cohorts": cohorts, "real_crops": []}, guide)
    by_id = {sample.sample_id: sample for sample in samples}
    for index, sample in enumerate(samples):
        detail = by_seed[sample.provenance["scene_seed"]]
        if sample.provenance["pair_role"] == "positive":
            sibling = by_id[sample.provenance["paired_sample_id"]]
            sample = _change_source(sample, sibling, detail, guide, settings["moffat_beta"])
        label = GEOMETRY_LABELS[detail["weak_geometry"]]
        samples[index] = replace(sample, name=f"{sample.name} · 较低峰值档形状 {label}",
                                 provenance={**sample.provenance, "weak_geometry": detail["weak_geometry"],
                                             "geometry_rng_stream": settings["geometry_rng_stream"]})
    return samples
