import unittest

import numpy as np

from .spatial_support_readout import supported_response


class SpatialSupportReadoutTest(unittest.TestCase):
    def test_support_preserves_the_dual_location(self):
        dual = np.zeros((17, 17))
        raw = np.zeros_like(dual)
        dual[8, 8] = 1
        raw[8, 10] = 1
        score = supported_response(dual, raw)
        self.assertEqual(np.argwhere(score > 0).tolist(), [[8, 8]])
        raw[8, 10] = 0
        raw[9, 10] = 1
        self.assertFalse(supported_response(dual, raw).any())

    def test_either_flat_map_yields_zero(self):
        raw = np.full((130, 130), 0.1)
        dual = raw.copy()
        dual[3, 12] += 1
        self.assertFalse(supported_response(dual, raw).any())
        self.assertFalse(supported_response(raw, dual).any())

    def test_positive_rescaling_and_offsets_preserve_the_readout(self):
        rng = np.random.default_rng(126)
        dual = rng.standard_normal((11, 13))
        raw = rng.standard_normal(dual.shape)
        expected = supported_response(dual, raw)
        np.testing.assert_allclose(supported_response(5 * dual - 8, 2 * raw + 3), expected, atol=1e-14)

    def test_support_does_not_wrap_at_border(self):
        dual = np.zeros((9, 9))
        raw = np.zeros_like(dual)
        dual[0, 0] = raw[-1, -1] = 1
        self.assertFalse(supported_response(dual, raw).any())
