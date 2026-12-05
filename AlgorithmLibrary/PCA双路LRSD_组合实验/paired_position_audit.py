"""Check a detected spot's position on the archived blank from the same simulated scene."""

import argparse
import json
from pathlib import Path

from AlgorithmLibrary.IPI.run import read_input_image
from 评价体系.froc import _evaluate_image, _read_annotation
from 评价体系.froc_detector import load_target_map


def audit_pairs(archive: Path, methods: list[str] | None = None) -> dict:
    run = json.loads((archive / "run.json").read_text(encoding="utf-8"))
    scores = run["fixed_points"]["confirmation"] if "fixed_points" in run else run["evaluation"]["fixed_points"]
    samples = {row["sample_id"]: row for row in run["samples"] if row["group"] == "confirmation"}
    result = {}
    for method in methods or scores:
        fixed = scores[method]
        matches, also_on_blank, only_on_blank = [], [], []
        pair_count = 0
        truth_count = 0
        for sid, positive in samples.items():
            source = positive["source"]
            if source["pair_role"] != "positive" or sid not in fixed["samples"]:
                continue
            blank = samples[source["paired_sample_id"]]
            bid = blank["sample_id"]
            if blank["source"]["pair_role"] != "blank" or blank["source"]["paired_sample_id"] != sid:
                raise ValueError(f"Inconsistent pairing at {sid}.")
            if bid not in fixed["samples"]:
                continue
            height, width = positive["covered_shape"]
            _, boxes = _read_annotation(archive / positive["files"]["annotation"], (height, width))
            pair_count += 1
            truth_count += len(boxes)
            matched = []
            for row in (positive, blank):
                response = archive / row["output"][method]["response"]
                pixels = read_input_image(response.read_bytes())[:height, :width]
                detection = _evaluate_image(row["sample_id"], load_target_map(pixels), boxes, fixed["k"])
                official = fixed["samples"][row["sample_id"]]
                if len(detection.candidates) != official["tp"] + official["fp"]:
                    raise ValueError(f"Archive count differs for {row['sample_id']}, {method}.")
                matched.append({hit.truth_index + 1 for hit in detection.matches})
            positive_hits, blank_hits = matched
            if positive_hits != set(fixed["samples"][sid]["matched_rois"]):
                raise ValueError(f"Archive matches differ for {sid}, {method}.")
            matches.extend((sid, roi) for roi in sorted(positive_hits))
            also_on_blank.extend((sid, roi) for roi in sorted(positive_hits & blank_hits))
            only_on_blank.extend((sid, roi) for roi in sorted(blank_hits - positive_hits))
        result[method] = {
            "eligible_pairs": pair_count,
            "truth_count": truth_count,
            "matched": matches,
            "also_on_blank": also_on_blank,
            "only_on_blank": only_on_blank,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--methods", nargs="+")
    args = parser.parse_args()
    print(json.dumps(audit_pairs(args.archive, args.methods), ensure_ascii=False, indent=2))
