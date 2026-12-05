"""在冻结的 EXP_0004 检测点复核 PC 字典迭代上限。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from AlgorithmLibrary.IPI.ipi import PatchGrid
from AlgorithmLibrary.IPI.run import ROOT, read_input_image
from 评价体系.froc import _evaluate_image, _read_annotation
from 评价体系.froc_detector import load_target_map

from .optical_dictionary import AtomBank, gaussian_readout, prepare_matrix, shared_candidates, solve_dictionary
from .run import GRID_KEYS, METHOD_DIR


CONFIG = ROOT / "实验管理" / f"{METHOD_DIR.name}_EXP_0004.yaml"
ROLE = "dictionary_split"
GROUPS = ("confirmation", "real")
COUNTS = ("tp", "fp", "fn")
FIT_FIELDS = ("stop_reason", "active_source_count", "active_pulse_count", "residual_relative",
              "stationarity_norm", "objective", "solver_seconds")


def _verified_data(path: Path, digest: str) -> bytes:
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"文件与 EXP_0004 的 SHA-256 记录不一致：{path}")
    return data


def _fit_summary(diagnostics: dict) -> dict:
    last = diagnostics["trace"][-1]
    return {**{key: diagnostics[key] for key in FIT_FIELDS},
            "iteration": last["iteration"], "relative_step": last["relative_step"]}


def _response_check(computed: np.ndarray, path: Path, sample_id: str) -> float:
    expected = read_input_image(path.read_bytes())
    np.testing.assert_allclose(computed, expected, atol=1e-11, rtol=1e-9, err_msg=f"{sample_id} · {path.name}")
    return float(np.max(np.abs(computed - expected)))


def _audit_sample(row: dict, point: dict, archive: Path, grid: PatchGrid, components: int,
                  design: dict, k: float, high_limit: int) -> dict:
    start = perf_counter()
    sid, name = row["sample_id"], row["name"]
    files = row["files"]
    image = read_input_image(_verified_data(archive / files["original"], row["input_sha256"]))
    annotation = json.loads(_verified_data(archive / files["annotation"], row["annotation_sha256"]))
    image_id, boxes = _read_annotation(annotation, grid.covered_shape)
    if image_id != sid:
        raise ValueError(f"{sid} 的归档图像 ID 与标注不一致。")
    settings = design["dictionary"]
    readout = design["readout"]

    def matched(values: np.ndarray) -> np.ndarray:
        return gaussian_readout(values, readout["gaussian_sigma_inner"], readout["gaussian_sigma_outer"], readout["radius"])

    def evaluate(response: np.ndarray) -> dict:
        scored = _evaluate_image(sid, load_target_map(response), boxes, k)
        hits = [item.truth_index + 1 for item in scored.matches]
        return {"threshold": scored.threshold, "tp": len(hits), "fp": len(scored.unmatched_candidates),
                "fn": len(scored.unmatched_truth), "matched_rois": hits}

    print(f"{sid} · {name}", file=sys.stderr, flush=True)
    matrices, projection, (offset, scale, noise) = prepare_matrix(image, grid, components, settings["noise_scale_floor"])
    np.testing.assert_equal([offset, scale, noise], [row["normalization"][key] for key in ("offset", "scale", "noise")])
    coordinates = shared_candidates(image, matched(image), settings)
    np.testing.assert_array_equal(coordinates.tolist(), row["candidate_coverage"]["coordinate_xy"])
    bank = AtomBank.build(projection, coordinates, settings["psf_sigma"], settings["psf_radius"])
    # Freeze the matrix, since the archived OC image cannot be added after median reconstruction.
    oc = solve_dictionary(bank, matrices["oc"], "oc", noise, settings)
    oc_error = _response_check(grid.reconstruct(oc.spots) * scale, archive / files["dictionary_oc_physical"], sid)

    pc_low = solve_dictionary(bank, matrices["pc"], "pc", noise, settings)
    original_pc = row["dictionary_models"]["pc"]
    low_summary = _fit_summary(pc_low.diagnostics)
    old_summary = _fit_summary(original_pc)
    for key in ("stop_reason", "iteration", "active_source_count", "active_pulse_count"):
        np.testing.assert_equal(low_summary[key], old_summary[key], err_msg=f"{sid} · PC {key}")
    for key in ("residual_relative", "stationarity_norm", "objective", "relative_step"):
        np.testing.assert_allclose(low_summary[key], old_summary[key], atol=1e-12, rtol=1e-8, err_msg=f"{sid} · PC {key}")
    pc_error = _response_check(grid.reconstruct(pc_low.spots) * scale, archive / files["dictionary_pc_physical"], sid)
    low_response = matched(grid.reconstruct(pc_low.spots + oc.spots) * scale)
    low_response_error = _response_check(low_response, archive / files[f"{ROLE}_response"], sid)
    low_counts = evaluate(low_response)
    for key in (*COUNTS, "matched_rois"):
        np.testing.assert_equal(low_counts[key], point[key], err_msg=f"{sid} · 冻结 k 的基线 {key}")
    np.testing.assert_allclose(low_counts["threshold"], point["threshold"], atol=1e-11, rtol=1e-9)

    pc_high = solve_dictionary(bank, matrices["pc"], "pc", noise, {**settings, "max_iterations": high_limit})
    high_response = matched(grid.reconstruct(pc_high.spots + oc.spots) * scale)
    high_counts = evaluate(high_response)
    high_summary = _fit_summary(pc_high.diagnostics)
    print(f"  命中/虚警 {low_counts['tp']}/{low_counts['fp']} → {high_counts['tp']}/{high_counts['fp']}"
          f" · PC 光斑原子 {low_summary['active_source_count']} → {high_summary['active_source_count']}"
          f" · {perf_counter() - start:.2f} s", file=sys.stderr, flush=True)
    return {"id": sid, "name": name, "group": row["group"], "truth_count": len(boxes),
            "baseline_reproduction_max_error": {"pc": pc_error, "oc": oc_error, "fused_readout": low_response_error},
            "fused_readout_max_change": float(np.max(np.abs(low_response - high_response))),
            "baseline": {"score": low_counts, "pc": low_summary},
            "extended": {"score": high_counts, "pc": high_summary}, "seconds": perf_counter() - start}


def _summarize(rows: list[dict], setting: str) -> dict:
    scores = [row[setting]["score"] for row in rows]
    fits = [row[setting]["pc"] for row in rows]
    total = {key: sum(score[key] for score in scores) for key in COUNTS}
    truth = sum(row["truth_count"] for row in rows)
    return {
        **total, "truth_count": truth, "pd": total["tp"] / truth, "fppi": total["fp"] / len(rows),
        "active_source_total": sum(fit["active_source_count"] for fit in fits),
        "active_pulse_total": sum(fit["active_pulse_count"] for fit in fits),
        "stop_at_limit": sum(fit["stop_reason"] == "max_iterations" for fit in fits),
        "stop_by_relative_step": sum(fit["stop_reason"] == "relative_step" for fit in fits),
        "median_residual": float(np.median([fit["residual_relative"] for fit in fits])),
        "median_stationarity": float(np.median([fit["stationarity_norm"] for fit in fits])),
        "median_relative_step": float(np.median([fit["relative_step"] for fit in fits])),
        "median_objective": float(np.median([fit["objective"] for fit in fits])),
        "pc_solver_seconds": sum(fit["solver_seconds"] for fit in fits),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended-limit", type=int, default=800)
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    archived_parameters = config["method"]["parameters"]
    base = archived_parameters["base"]
    design = archived_parameters["design"]
    ipi = archived_parameters["ipi"]
    low_limit = design["dictionary"]["max_iterations"]
    if args.extended_limit <= low_limit:
        parser.error(f"扩展上限应大于 EXP_0004 的 {low_limit} 步。")
    grid = PatchGrid(tuple(base["shape"]), **{key: ipi[key] for key in GRID_KEYS})
    record = ROOT / config["output"]["numerical_record"]
    numerical = json.loads(record.read_text(encoding="utf-8"))
    source = (METHOD_DIR / "optical_dictionary.py").relative_to(ROOT).as_posix()
    _verified_data(ROOT / source, numerical["code_sha256"][source])
    k = numerical["development_lock"]["k"][ROLE]
    np.testing.assert_equal(k, config["evaluation"]["settings"]["locked_k"][ROLE])
    row_by_id = {row["sample_id"]: row for row in numerical["samples"]}
    cv2.setNumThreads(2)
    start = perf_counter()
    rows, groups = [], {}
    for group in GROUPS:
        fixed = numerical["fixed_points"][group][ROLE]
        np.testing.assert_equal(fixed["k"], k)
        ids = numerical["froc"][group]["included_samples"]
        np.testing.assert_equal(ids, [row["sample_id"] for row in numerical["samples"] if row["group"] == group])
        cases = [_audit_sample(row_by_id[sid], fixed["samples"][sid], record.parent, grid, base["n_components"],
                               design, k, args.extended_limit) for sid in ids]
        groups[group] = {setting: _summarize(cases, setting) for setting in ("baseline", "extended")}
        for key in COUNTS:
            np.testing.assert_equal(groups[group]["baseline"][key], fixed[key])
        rows.extend(cases)
    output = {
        "archive_record": str(record), "frozen_k": k, "baseline_limit": low_limit,
        "extended_limit": args.extended_limit, "stopping_tolerance": design["dictionary"]["stopping_tolerance"],
        "seconds": perf_counter() - start, "groups": groups, "samples": rows,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
