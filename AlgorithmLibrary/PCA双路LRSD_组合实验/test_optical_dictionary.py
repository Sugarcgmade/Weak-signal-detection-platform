import unittest

import numpy as np

from AlgorithmLibrary.IPI.ipi import PatchGrid

from .optical_dictionary import (
    PARTS, AtomBank, PatchProjection, _background, _pc_background, gaussian_readout, solve_dictionary,
)


class OpticalDictionaryTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(512)
        self.grid = PatchGrid((19, 19), 7, 7, 3, 3)
        self.image = self.rng.normal(size=self.grid.image_shape)
        self.matrix = self.grid.extract(self.image)
        self.projection = PatchProjection.from_matrix(self.matrix, self.grid, 5)
        self.coordinates = np.array([[4, 4], [13, 13], [0, 0]])
        self.bank = AtomBank.build(self.projection, self.coordinates, 1.2, 4)

    def test_projection_and_window_adjoint(self):
        pc = self.projection.project(self.matrix, "pc")
        oc = self.projection.project(self.matrix, "oc")
        np.testing.assert_allclose(pc + oc, self.matrix, atol=1e-13)
        self.assertAlmostEqual(float(np.vdot(pc, oc)), 0.0, places=11)
        probe = self.rng.normal(size=self.grid.matrix_shape)
        self.assertAlmostEqual(float(np.vdot(self.matrix, probe)),
                               float(np.vdot(self.image, self.projection.aggregate(probe))), places=11)

    def test_projected_dictionary_adjoint_and_unit_atoms(self):
        probe = self.rng.normal(size=self.grid.matrix_shape)
        values = self.rng.normal(size=2 * len(self.coordinates))
        for part in PARTS:
            inverse = self.bank.norm_factor(part)
            predicted = self.bank.forward(values, part, inverse)
            self.assertAlmostEqual(float(np.vdot(predicted, probe)),
                                   float(np.vdot(values, self.bank.adjoint(probe, part, inverse))), places=11)
            for atom_index in np.flatnonzero(inverse):
                unit = np.eye(len(inverse))[atom_index]
                result = self.bank.forward(unit, part, inverse)
                self.assertAlmostEqual(float(np.linalg.norm(result)), 1.0, places=11)

    def test_compact_pc_soft_threshold_matches_full_svd(self):
        projected = self.projection.project(self.matrix, "pc")
        for shrinkage in (0.05, 1.0, 10.0):
            exact, norm, rank = _background(projected, shrinkage)
            compact, compact_norm, compact_rank = _pc_background(projected, self.projection.basis, shrinkage)
            np.testing.assert_allclose(compact, exact, atol=2e-13)
            self.assertAlmostEqual(norm, compact_norm, places=11)
            self.assertEqual(compact_rank, rank)

    def test_competing_pulse_and_light_atoms(self):
        point_source = np.zeros(self.grid.image_shape)
        point_source[4, 4] = 0.8
        image = self.bank.blur(point_source)
        image[13, 13] = 0.9
        parameters = {"nuclear_sigma": 30.0, "psf_sigma_penalty": 2.8, "pulse_sigma_penalty": 3.8,
                      "max_iterations": 120, "stopping_tolerance": 1e-9}
        fit = solve_dictionary(self.bank, self.grid.extract(image), "full", 0.005, parameters)
        recovered = self.grid.reconstruct(fit.spots)
        self.assertGreater(recovered[4, 4], 0.04)
        self.assertEqual(recovered[13, 13], 0.0)
        self.assertGreater(fit.pulse[13, 13], 0.8)
        self.assertEqual(fit.pulse[4, 4], 0.0)
        np.testing.assert_allclose(gaussian_readout(np.ones(self.grid.image_shape), 2.0, 6.0, 18), 0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
