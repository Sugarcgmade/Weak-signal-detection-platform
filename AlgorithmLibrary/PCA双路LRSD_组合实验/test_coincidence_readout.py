import unittest

import cv2
import numpy as np

from .coincidence_readout import balanced_mean_readout, coincidence_readout


class CoincidenceReadoutTests(unittest.TestCase):
    def test_single_impulse_has_no_positive_coincidence_including_at_frame_edge(self):
        for y, x in [(0, 0), (1, 32), (45, 47)]:
            with self.subTest(y=y, x=x):
                image = np.full((64, 70), 12.5)
                image[y, x] += 20
                self.assertEqual(coincidence_readout(image).max(), 0)
                self.assertGreater(balanced_mean_readout(image)[y, x], 0)

    def test_extended_spot_survives_and_has_correct_center(self):
        y, x = np.ogrid[:61, :73]
        spot = np.exp(-((y - 28) ** 2 + (x - 40) ** 2) / 8)
        response = coincidence_readout(spot)
        self.assertEqual(np.unravel_index(response.argmax(), spot.shape), (28, 40))
        self.assertGreater(response.max(), 0.39)
        self.assertLess(response.min(), 0)
        np.testing.assert_allclose(coincidence_readout(3 * spot + 120), 3 * response, atol=1e-13)

    def test_mean_control_matches_classical_difference_of_gaussians(self):
        samples = np.random.default_rng(8193).normal(size=(41, 46))
        narrow, wide = [cv2.GaussianBlur(samples, (37, 37), s, borderType=cv2.BORDER_REFLECT_101)
                        for s in (2.0, 6.0)]
        # 截断高斯的两个格点子集质量仅近似各占一半。
        np.testing.assert_allclose(balanced_mean_readout(samples), narrow - wide, rtol=0, atol=2e-6)
        self.assertTrue(np.all(coincidence_readout(samples) <= balanced_mean_readout(samples)))

    def test_constant_and_invalid_inputs(self):
        np.testing.assert_array_equal(coincidence_readout(np.full((2, 3), 17)), np.zeros((2, 3)))
        for image in (np.ones(7), np.ones((1, 8)), np.array([[np.nan, 1], [2, 3]])):
            with self.assertRaises(ValueError):
                coincidence_readout(image)
