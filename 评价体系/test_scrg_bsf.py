import unittest

import numpy as np

from 评价体系.scrg_bsf import evaluate_scrg_bsf


def _roi(shape, x, y, w, h):
    height, width = shape
    return {
        "image_id": "test",
        "image_width": width,
        "image_height": height,
        "roi": {"x": x, "y": y, "w": w, "h": h},
    }


class BackgroundRingTests(unittest.TestCase):
    def test_labelme_can_select_one_rectangle_without_changing_roi_statistics(self):
        original = np.arange(80, dtype=float).reshape(8, 10)
        processed = original.copy()
        processed[3:6, 2:5] += 20
        first = {"shape_type": "rectangle", "points": [[1, 1], [2, 2]]}
        second = {"shape_type": "rectangle", "points": [[2.3, 3.6], [4.2, 5.1]]}
        labelme = {"imagePath": "test.tif", "imageWidth": 10, "imageHeight": 8, "shapes": [first, second]}
        native = _roi(original.shape, 2, 3, 3, 3)

        expected = evaluate_scrg_bsf(original, processed, native)
        self.assertEqual(evaluate_scrg_bsf(original, processed, labelme, roi_index=1), expected)
        self.assertEqual(evaluate_scrg_bsf(original, processed, dict(labelme, shapes=[second])), expected)
        with self.assertRaisesRegex(ValueError, "Choose one with roi_index"):
            evaluate_scrg_bsf(original, processed, labelme)
        with self.assertRaisesRegex(ValueError, "out of range"):
            evaluate_scrg_bsf(original, processed, labelme, roi_index=2)

    def assert_regions(self, shape, box, outer, inner, **settings):
        x, y, w, h = box
        target = np.s_[y:y + h, x:x + w]
        grid = np.arange(np.prod(shape), dtype=float).reshape(shape)
        original = grid % 17 + grid % 5
        processed = grid % 11 + original / 4
        original[target] += 40
        processed[target] += 60
        roi = _roi(shape, *box)

        ring = np.zeros(shape, dtype=bool)
        ring[outer] = True
        ring[inner] = False
        bg_in, bg_out = original[ring], processed[ring]
        scr_in = abs(original[target].mean() - bg_in.mean()) / bg_in.std()
        scr_out = abs(processed[target].mean() - bg_out.mean()) / bg_out.std()
        global_mask = np.ones(shape, dtype=bool)
        global_mask[target] = False

        metrics = evaluate_scrg_bsf(original, processed, roi, **settings)
        self.assertAlmostEqual(metrics["scr_in"], scr_in)
        self.assertAlmostEqual(metrics["scr_out"], scr_out)
        self.assertAlmostEqual(metrics["scrg"], scr_out / scr_in)
        self.assertAlmostEqual(metrics["bsf_local"], bg_in.std() / bg_out.std())
        self.assertAlmostEqual(
            metrics["bsf_global"], original[global_mask].std() / processed[global_mask].std(),
        )
        return metrics

    def test_default_and_explicit_scales_for_rectangular_roi(self):
        args = (25, 30), (12, 10, 4, 2), np.s_[7:15, 6:22], np.s_[9:13, 11:17]
        defaults = self.assert_regions(*args)
        explicit = self.assert_regions(*args, inner_scale=1.5, outer_scale=4.0)
        self.assertEqual(defaults, explicit)

    def test_fractional_scales_at_image_edges(self):
        # 1.1 gives exactly one horizontal pixel per side for a 20-pixel ROI.
        self.assert_regions(
            (12, 25), (0, 1, 20, 10), np.s_[0:12, 0:24], np.s_[0:12, 0:21],
            inner_scale=1.1, outer_scale=1.4,
        )

    def test_fixed_pixel_parameters_remain_compatible(self):
        shape, box = (25, 30), (12, 10, 4, 2)
        fixed = self.assert_regions(
            shape, box, np.s_[8:14, 10:18], np.s_[9:13, 11:17],
            guard_gap=1, ring_width=1,
        )
        scaled = self.assert_regions(shape, box, np.s_[7:15, 6:22], np.s_[9:13, 11:17])
        self.assertEqual(fixed["bsf_global"], scaled["bsf_global"])

    def test_fewer_than_two_ring_pixels_only_disables_local_metrics(self):
        original = np.array([[9, 4, 6, 8]])
        processed = np.array([[12, 2, 3, 4]])
        roi = _roi(original.shape, 0, 0, 1, 1)
        for inner, outer in ((1.1, 1.2), (1.0, 2.0)):
            with self.subTest(inner=inner, outer=outer):
                metrics = evaluate_scrg_bsf(
                    original, processed, roi, inner_scale=inner, outer_scale=outer,
                )
                self.assertEqual(metrics, {
                    "scr_in": None, "scr_out": None, "scrg": None,
                    "bsf_local": None, "bsf_global": 2.0,
                })

    def test_invalid_ring_parameters(self):
        image = np.ones((6, 8))
        roi = _roi(image.shape, 2, 2, 2, 2)
        for settings in (
            {"inner_scale": 0.9}, {"outer_scale": 1.5}, {"outer_scale": float("inf")},
            {"inner_scale": float("nan")}, {"inner_scale": True},
            {"guard_gap": 1}, {"ring_width": 2}, {"guard_gap": 1, "ring_width": 0},
            {"guard_gap": 1, "ring_width": 2, "inner_scale": 1.5},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                evaluate_scrg_bsf(image, image, roi, **settings)
