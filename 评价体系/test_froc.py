import json
import unittest
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from 评价体系.froc import (
    FROC_COMPARISON_BUDGETS, TruthBox, evaluate_froc, match_candidates, segmented_scan_values, select_froc_budget_point,
)
from 评价体系.froc_detector import Candidate, detect_components, load_target_map


def _annotation(image, image_id, *boxes):
    height, width = image.shape
    return {"image_id": image_id, "image_width": width, "image_height": height, "rois": list(boxes)}


def _candidate(x, y):
    return Candidate(1, (x, y), (0, 0, 1, 1), 1)


class DetectorTests(unittest.TestCase):
    def test_adaptive_threshold_and_eight_connected_centroids(self):
        image = np.array([[6, 0, 0, 1], [0, 6, 0, 0], [0, 0, 0, 5]], dtype=float)
        detection = detect_components(load_target_map(image), k=1)
        self.assertAlmostEqual(detection.threshold, 1.5 + np.sqrt(71 / 12))
        np.testing.assert_array_equal(detection.mask, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
        self.assertEqual(detection.labels[0, 0], detection.labels[1, 1])
        self.assertNotEqual(detection.labels[0, 0], detection.labels[2, 3])
        self.assertEqual([item.center for item in detection.candidates], [(1.0, 1.0), (3.5, 2.5)])
        self.assertEqual([item.area for item in detection.candidates], [2, 1])

    def test_pixel_equal_to_threshold_is_background(self):
        detection = detect_components(load_target_map(np.array([[0, 1, 2]])), k=0)
        np.testing.assert_array_equal(detection.mask, [[0, 0, 1]])

    def test_rejects_binary_nonfinite_and_colour_maps(self):
        for image in (np.array([[False, True]]), np.array([[0, 255, 0]]),
                      np.array([[0, 1, np.inf]]), np.zeros((3, 4, 3))):
            with self.subTest(image=image), self.assertRaises(ValueError):
                load_target_map(image)


class MatchingTests(unittest.TestCase):
    def test_competing_candidates_use_a_maximum_one_to_one_matching(self):
        boxes = (TruthBox(0, 0, 6, 8), TruthBox(4, 0, 6, 8))
        candidates = (_candidate(4, 4), _candidate(0, 4), _candidate(20, 4))
        matches = match_candidates(candidates, boxes)
        self.assertEqual([(pair.candidate_index, pair.truth_index) for pair in matches], [(1, 0), (0, 1)])
        self.assertEqual([pair.nce for pair in matches], [0.3, 0.3])

    def test_nce_limit_includes_the_boundary_and_count_is_one_to_one(self):
        box = TruthBox(0, 0, 6, 8)
        boundary = _candidate(8, 4)
        outside = _candidate(8.0001, 4)
        self.assertEqual(match_candidates((outside,), (box,)), ())
        matches = match_candidates((boundary, outside, boundary), (box,))
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].nce, 0.5)


class FrocTests(unittest.TestCase):
    def test_labelme_json_reads_all_rectangles_and_keeps_native_results(self):
        image = np.zeros((6, 8))
        image[2, 3], image[4, 6], image[0, 0] = 10, 9, 1
        labelme = {
            "imagePath": r"..\Images\001.png", "imageHeight": 6, "imageWidth": 8,
            "imageData": None,
            "shapes": [
                {"label": "one", "shape_type": "rectangle", "points": [[4.1, 3.1], [1.9, 1.9]]},
                {"label": "note", "shape_type": "point", "points": [[2, 2]]},
                {"label": "two", "shape_type": "rectangle", "points": [[6, 4], [8, 6]]},
            ],
        }
        native = _annotation(
            image, "001", {"x": 1, "y": 1, "w": 4, "h": 3}, {"x": 6, "y": 4, "w": 2, "h": 2},
        )
        settings = dict(k_start=1, k_stop=2, k_step=1)
        with NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8-sig", delete=False) as output:
            path = Path(output.name)
            self.addCleanup(path.unlink)
            json.dump(labelme, output)
        actual = evaluate_froc([(image, path)], **settings)
        self.assertEqual(actual, evaluate_froc([(image, native)], **settings))
        self.assertEqual((actual[0].tp, actual[0].fn), (2, 0))

    def test_labelme_distinguishes_confirmed_empty_from_unusable_shapes(self):
        image = np.array([[0, 1, 5], [0, 0, 0]])
        labelme = {"imagePath": "001.png", "imageHeight": 2, "imageWidth": 3, "shapes": []}
        settings = dict(k_start=0, k_stop=0, k_step=1)
        point, = evaluate_froc([(image, labelme)], **settings)
        self.assertIsNone(point.pd)
        self.assertEqual((point.tp, point.fp, point.fn), (0, 1, 0))

        for shape in (
            {"shape_type": "polygon", "points": [[0, 0], [2, 0], [2, 2]]},
            {"shape_type": "rectangle", "points": [[1.1, 1], [1.1, 1.5]]},
            {"shape_type": "rectangle", "points": [[0, 0], [3.1, 2]]},
            {"shape_type": "rectangle", "points": [[float("nan"), 0], [3, 2]]},
        ):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                evaluate_froc([(image, dict(labelme, shapes=[shape]))], **settings)
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            evaluate_froc([(image, dict(labelme, imageWidth=4))], **settings)

    def test_counts_across_one_group_and_debug_details(self):
        first = np.zeros((8, 10))
        first[2, 2], first[6, 8], first[0, 0] = 8, 5, 1
        second = np.zeros_like(first)
        second[2, 7], second[0, 0] = 4, 0.2
        positive_annotation = _annotation(
            first, "positive", {"x": 2, "y": 2, "w": 1, "h": 1}, {"x": 6, "y": 1, "w": 1, "h": 1},
        )
        samples = [(first, positive_annotation), (second, _annotation(second, "negative"))]

        points = evaluate_froc(samples, k_start=1, k_stop=11, k_step=5)
        self.assertEqual([point.k for point in points], [1, 6, 11])
        self.assertEqual(
            [(point.tp, point.fp, point.fn, point.pd, point.fppi) for point in points],
            [(1, 2, 1, 0.5, 1.0), (1, 1, 1, 0.5, 0.5), (0, 0, 2, 0.0, 0.0)],
        )
        detail = points[0].images[0]
        self.assertAlmostEqual(detail.threshold, first.mean() + first.std())
        self.assertNotEqual(detail.threshold, points[0].images[1].threshold)
        self.assertEqual(detail.candidates[0].center, (2.5, 2.5))
        self.assertEqual(detail.matches[0].nce, 0.0)
        self.assertEqual(detail.unmatched_candidates, (1,))
        self.assertEqual(detail.unmatched_truth, (1,))

    def test_selects_two_budget_points_from_measured_fppi(self):
        points = [
            {"k": 1, "tp": 5, "fp": 6, "fppi": 1.5},
            {"k": 2, "tp": 4, "fp": 4, "fppi": 1.0},
            {"k": 3, "tp": 3, "fp": 2, "fppi": 0.5},
            {"k": 4, "tp": 3, "fp": 1, "fppi": 0.25},
            {"k": 5, "tp": 3, "fp": 1, "fppi": 0.25},
        ]
        strict, relaxed = FROC_COMPARISON_BUDGETS
        self.assertIs(select_froc_budget_point(points, strict), points[4])
        self.assertIs(select_froc_budget_point(points, relaxed), points[1])
        self.assertIsNone(select_froc_budget_point(points[:2], strict))

    def test_automatic_stop_uses_largest_peak_and_includes_off_grid_endpoint(self):
        low = np.array([[0, 1, 2]], dtype=float)
        high = np.zeros((4, 4))
        high[0, 0], high[2, 2] = 0.5, 4
        samples = [(low, _annotation(low, "low")), (high, _annotation(high, "high"))]

        auto = evaluate_froc(samples, k_start=0, k_step=2)
        self.assertEqual([point.k for point in auto], [0, 2, 4, 5])
        self.assertGreater(auto[0].fp, 0)
        self.assertFalse(any(image.candidates for image in auto[-1].images))

        replay = evaluate_froc(samples, k_start=0, k_stop=6.25, k_step=2)
        self.assertEqual([point.k for point in replay], [0, 2, 4, 6])

        constant = np.ones((2, 3))
        empty_group = [(constant, _annotation(constant, "constant"))]
        self.assertEqual([point.k for point in evaluate_froc(empty_group, k_start=0, k_step=2)], [0, 1])
        self.assertEqual([point.k for point in evaluate_froc(empty_group, k_start=3, k_step=2)], [3])

    def test_segmented_scan_truncates_tail_and_extends_final_step(self):
        grid = [(0, 2, 0.5), (2, 4, 1)]
        self.assertEqual(segmented_scan_values(grid, 1.25), [0, 0.5, 1.0, 1.25])
        self.assertEqual(segmented_scan_values(grid, 5.5), [0, 0.5, 1, 1.5, 2, 3, 4, 5, 5.5])

    def test_decimal_sweep_and_single_roi_schema(self):
        image = np.array([[0, 1, 5]])
        annotation = _annotation(image, "legacy")
        annotation.pop("rois")
        annotation["roi"] = {"x": 2, "y": 0, "w": 1, "h": 1}
        points = evaluate_froc([(image, annotation)], k_start=0.1, k_stop=0.3, k_step=0.1)
        self.assertEqual([point.k for point in points], [0.1, 0.2, 0.3])
        self.assertTrue(all((point.tp, point.fp, point.fn) == (1, 0, 0) for point in points))

    def test_threshold_sweep_recomputes_components_when_a_region_splits(self):
        image = np.zeros((5, 7))
        image[2, 2:5] = [10, 3, 10]
        image[0, 0] = 0.5
        annotation = _annotation(
            image, "bridged", {"x": 2, "y": 2, "w": 1, "h": 1}, {"x": 4, "y": 2, "w": 1, "h": 1},
        )
        joined, split = evaluate_froc([(image, annotation)], k_start=0, k_stop=2, k_step=2)
        self.assertEqual([len(point.images[0].candidates) for point in (joined, split)], [1, 2])
        self.assertEqual((joined.tp, joined.fp, joined.fn), (0, 1, 2))
        self.assertEqual((split.tp, split.fp, split.fn), (2, 0, 0))

    def test_constant_input_and_negative_only_group(self):
        constant = np.full((2, 3), 0.1)
        points = evaluate_froc(
            [(constant, _annotation(constant, "blank", {"x": 1, "y": 1, "w": 1, "h": 1}))],
            k_start=-2, k_stop=2, k_step=2,
        )
        self.assertTrue(all((p.tp, p.fp, p.fn, p.pd) == (0, 0, 1, 0.0) for p in points))

        signal = np.array([[0, 1, 3]])
        negative, = evaluate_froc([(signal, _annotation(signal, "negative"))], k_start=0, k_stop=0, k_step=1)
        self.assertEqual((negative.tp, negative.fp, negative.fn, negative.pd, negative.fppi), (0, 1, 0, None, 1.0))

    def test_invalid_groups_boxes_and_scan_settings(self):
        image = np.array([[0, 1, 5]])
        annotation = _annotation(image, "test")
        valid = [(image, annotation)]
        wrong_shape = dict(annotation, image_width=2)
        outside = _annotation(image, "outside", {"x": 2, "y": 0, "w": 2, "h": 1})
        for group in ([], valid * 2, [(image, wrong_shape)], [(image, outside)]):
            with self.subTest(group=group), self.assertRaises(ValueError):
                evaluate_froc(group, k_start=0, k_stop=1, k_step=1)
        for start, stop, step in ((0, 1, 0), (2, 1, 1), (0, 1, -1), (0, 1, float("nan"))):
            with self.subTest(start=start, stop=stop, step=step), self.assertRaises(ValueError):
                evaluate_froc(valid, k_start=start, k_stop=stop, k_step=step)
