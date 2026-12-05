from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from AlgorithmLibrary.IPI.run_pca_components import read_json
from 评价体系.froc import _read_annotation
from 评价体系.froc_detector import load_target_map

from . import frozen_pilot
from .frozen_pilot_inputs import prepare_frozen_samples


class FrozenConfirmationTests(unittest.TestCase):
    def test_new_geometry_cells_and_paired_annotations(self):
        design = read_json(frozen_pilot.DESIGN)
        shape = read_json(frozen_pilot.METHOD_DIR / design["base_design"])
        cross = read_json(frozen_pilot.METHOD_DIR / shape["base_design"])
        guide = read_json(frozen_pilot.METHOD_DIR / cross["base_design"])
        samples = prepare_frozen_samples(design, cross, shape, guide)
        self.assertEqual(len(samples), 48)
        cells = Counter()
        seeds = set()
        for positive, blank in zip(samples[::2], samples[1::2], strict=True):
            left, right = positive.provenance, blank.provenance
            self.assertEqual(left["paired_sample_id"], blank.sample_id)
            self.assertEqual(right["paired_sample_id"], positive.sample_id)
            self.assertEqual(left["scene_seed"], right["scene_seed"])
            seeds.add(left["scene_seed"])
            cells.update([(left["condition"], left["weak_geometry"])])
            self.assertEqual(len(positive.annotation["rois"]), 2)
            self.assertEqual(len(blank.annotation["rois"]), 0)
            np.testing.assert_array_equal(positive.truth["B"], blank.truth["B"])
        self.assertEqual(len(seeds), 24)
        self.assertEqual(len(cells), 8)
        self.assertEqual(set(cells.values()), {3})

    def test_scores_only_frozen_thresholds_on_common_images(self):
        image = np.zeros((12, 12))
        image[4, 3] = 5
        image[8, 8] = 2
        point_map = load_target_map(image)
        annotation = {
            "image_id": "001", "image_height": 12, "image_width": 12,
            "rois": [{"x": 2, "y": 3, "w": 3, "h": 3}],
        }
        rows = [
            {"sample_id": sid, "files": {"annotation": sid},
             "output": {role: {"response": f"{sid}-{role}"} for role in frozen_pilot.LABELS}}
            for sid in ("001", "002")
        ]
        k = {role: 2 for role in frozen_pilot.LABELS}
        k["supported_circle"] = 40

        def read_map(path):
            if path.name == "002-supported_circle":
                raise ValueError("Two-level target map.")
            return point_map

        with patch.object(frozen_pilot, "load_target_map", side_effect=read_map), patch.object(
            frozen_pilot, "_read_annotation", side_effect=lambda path, shape: _read_annotation(annotation, shape)
        ):
            result = frozen_pilot.fixed_evaluation(rows, Path("."), k)
        self.assertEqual(result["included_samples"], ["001"])
        self.assertIn("002", result["excluded_samples"])
        raw = result["fixed_points"]["raw_circle"]
        gated = result["fixed_points"]["supported_circle"]
        self.assertEqual((raw["k"], raw["tp"], raw["fp"]), (2, 1, 1))
        self.assertEqual((gated["k"], gated["tp"], gated["fp"]), (40, 0, 0))


if __name__ == "__main__":
    unittest.main()
