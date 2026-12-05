import unittest

import numpy as np

from AlgorithmLibrary.IPI.ipi import PatchGrid

from .optical_dictionary import AtomBank, PARTS, PatchProjection, gaussian_readout
from .shape_dictionary import ShapeAtomBank, _kernels, choose_shapes, max_matched_shape_readout


BANK = {"circular_sigma": 2.0, "ellipse_sigma_xy": [3.4, 1.2], "ellipse_angles": [0, 45, 90, 135],
        "candidate_patch_radius": 6}


class ShapeDictionaryTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(252)
        self.grid = PatchGrid((19, 19), 7, 7, 3, 3)
        raw = self.rng.normal(size=self.grid.image_shape)
        self.projection = PatchProjection.from_matrix(self.grid.extract(raw), self.grid, 5)
        self.coordinates = np.array([[9, 9], [0, 0], [14, 15]])
        self.circle = AtomBank.build(self.projection, self.coordinates, 2.0, 6)
        self.kernels = _kernels(6, BANK)

    def test_plane_removed_and_correct_shapes_selected(self):
        y, x = np.indices(self.grid.image_shape)
        plane = 10.0 + 0.2 * x - 0.3 * y
        for desired in (0, 2, 4):
            image = plane.copy()
            image[3:16, 3:16] += self.kernels[desired]
            _, chosen, correlations = choose_shapes(image, self.coordinates[:1], BANK)
            self.assertEqual(chosen.tolist(), [desired])
            self.assertAlmostEqual(float(correlations[0, desired]), 1.0)

    def test_mixed_shape_projection_adjoint_and_pulse_preservation(self):
        bank = ShapeAtomBank.from_circle(self.circle, self.kernels, np.array([2, 4, 0]))
        observed_test = self.rng.normal(size=self.grid.matrix_shape)
        coefficients = self.rng.normal(size=2 * len(self.coordinates))
        for part in PARTS:
            actual = bank.norm_factor(part)
            np.testing.assert_array_equal(actual[3:], self.circle.norm_factor(part)[3:])
            left = np.vdot(bank.forward(coefficients, part, actual), observed_test)
            right = np.vdot(coefficients, bank.adjoint(observed_test, part, actual))
            self.assertAlmostEqual(float(left), float(right), places=10)
            for atom in np.flatnonzero(actual):
                unit = np.eye(len(actual))[atom]
                self.assertAlmostEqual(float(np.linalg.norm(bank.forward(unit, part, actual))), 1.0, places=11)

    def test_all_circle_bank_reproduces_circle_control(self):
        bank = ShapeAtomBank.from_circle(self.circle, self.kernels, np.zeros(len(self.coordinates), dtype=np.intp))
        values = self.rng.normal(size=2 * len(self.coordinates))
        observed = self.rng.normal(size=self.grid.matrix_shape)
        for part in PARTS:
            norm = bank.norm_factor(part)
            np.testing.assert_allclose(bank.forward(values, part, norm), self.circle.forward(values, part, norm), atol=1e-14)
            np.testing.assert_allclose(bank.adjoint(observed, part, norm), self.circle.adjoint(observed, part, norm), atol=1e-14)

    def test_raw_shape_control_includes_circle_and_removes_dc(self):
        raw = self.rng.normal(size=self.grid.image_shape)
        readout = {"radius": 18, "gaussian_sigma_inner": 2.0, "gaussian_sigma_outer": 6.0}
        maximum = max_matched_shape_readout(raw, BANK, readout)
        self.assertTrue(np.all(maximum >= gaussian_readout(raw, 2.0, 6.0, 18)))
        np.testing.assert_allclose(max_matched_shape_readout(np.ones(raw.shape), BANK, readout), 0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
