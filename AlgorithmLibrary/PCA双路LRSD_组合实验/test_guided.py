import unittest

import numpy as np

from AlgorithmLibrary.IPI.ipi import PatchGrid, solve_apg

from .decomposition import decompose
from .guided import find_guidance, run_ablation, solve_weighted_apg
from .run_hot_pixel_pilot import bright_pixel_mask, correct_response, median3_reflect


APG = {
    "lambda_weight": 0.2, "continuation_decay": 0.9, "mu_floor_factor": 0.005,
    "tolerance": 1e-6, "max_iterations": 25, "rank_stability_iterations": 10,
    "cardinality_tolerance": 20, "rank_limit_fraction": 0.3,
}
GUIDANCE = {"smooth_sigma": 1.0, "threshold_sigma": 4.0, "radius_pixels": 4, "max_peaks": 5}


class WeightedApGTests(unittest.TestCase):
    def test_constant_weights_match_scalar_ipi(self):
        observed = np.random.default_rng(123).normal(size=(16, 6))
        for weight in (1.0, 0.25):
            weights = np.full(observed.shape, weight)
            weighted = solve_weighted_apg(observed, weights, **APG)
            baseline = solve_apg(observed, **{**APG, "lambda_weight": APG["lambda_weight"] * weight})
            np.testing.assert_array_equal(weighted.target, baseline.target)
            np.testing.assert_array_equal(weighted.background, baseline.background)
            self.assertEqual(weighted.trace, baseline.trace)
            self.assertEqual(weighted.stop_reason, baseline.stop_reason)

    def test_first_sparse_step_uses_local_signed_threshold(self):
        observed = np.diag([4.0, 3.0, -2.0, -1.0])
        weights = np.ones(observed.shape)
        weights[0, 0] = weights[2, 2] = 0.25
        result = solve_weighted_apg(observed, weights, **{**APG, "max_iterations": 1})
        initial_mu = 3.0
        expected = np.sign(observed) * np.maximum(np.abs(observed) / 2 - APG["lambda_weight"] * initial_mu * weights / 2, 0)
        np.testing.assert_allclose(result.target, expected)


class GuidanceTests(unittest.TestCase):
    def test_zero_and_negative_images_produce_no_candidates(self):
        zero = np.zeros((40, 40))
        negative = zero.copy()
        negative[20, 20] = -3
        for image in (zero, negative):
            guide = find_guidance(image, **GUIDANCE)
            self.assertEqual(guide.peaks, [])
            self.assertFalse(guide.mask.any())

    def test_legacy_fusion_and_shift_keep_their_controls(self):
        image = np.random.default_rng(321).uniform(size=(24, 24))
        grid = PatchGrid(image.shape, 12, 12, 4, 4)
        original, _ = decompose(image, grid, 5, APG, lambda *args: None)
        responses, components, _ = run_ablation(image, grid, 5, APG, {**GUIDANCE, "pc_weight": 0.25})
        np.testing.assert_array_equal(responses["legacy"], original["sum"])
        np.testing.assert_array_equal(responses["oc"], original["oc"])
        np.testing.assert_array_equal(components["legacy_pc_sparse"], original["pc"])
        np.testing.assert_array_equal(components["shifted_guide"], np.roll(components["guide"], (12, 12), axis=(0, 1)))
        self.assertEqual(int(components["shifted_guide"].sum()), int(components["guide"].sum()))


class BrightPixelCorrectionTests(unittest.TestCase):
    def test_reflected_neighborhood_and_zero_mad(self):
        values = np.arange(9, dtype=np.float64).reshape(3, 3)
        self.assertEqual(median3_reflect(values)[0, 0], 3.0)
        spike = np.zeros((11, 11))
        spike[5, 5] = 100
        mask, details = bright_pixel_mask(spike, 1.4826, 6.0)
        self.assertEqual(details["scaled_mad"], 0.0)
        self.assertFalse(mask.any())

    def test_mask_is_fixed_and_correction_uses_original_response(self):
        observed = np.random.default_rng(52).normal(size=(20, 20))
        observed[9, 10] = observed[9, 11] = 100
        mask, _ = bright_pixel_mask(observed, 1.4826, 6.0)
        self.assertTrue(mask[9, 10] and mask[9, 11])
        response = np.random.default_rng(20).normal(size=observed.shape)
        original = response.copy()
        corrected = correct_response(response, mask)
        np.testing.assert_array_equal(response, original)
        np.testing.assert_array_equal(corrected[~mask], original[~mask])
        np.testing.assert_array_equal(corrected[mask], median3_reflect(original)[mask])


if __name__ == "__main__":
    unittest.main()
