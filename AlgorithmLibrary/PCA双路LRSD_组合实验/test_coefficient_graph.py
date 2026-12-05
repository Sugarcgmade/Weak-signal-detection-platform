import unittest

import numpy as np

from AlgorithmLibrary.IPI.ipi import PatchGrid

from .coefficient_graph import _compress_pc, _window_edges, fit_coefficient_pc


class CoefficientGraphTests(unittest.TestCase):
    def test_identical_windows_have_no_centered_response(self):
        grid = PatchGrid((26, 30), 10, 10, 4, 4)
        constant_window = np.linspace(0.17, 0.83, grid.matrix_shape[0])[:, None]
        for mean in (np.zeros_like(constant_window), constant_window):
            pc = np.broadcast_to(mean, grid.matrix_shape)
            sparse, diagnostics = fit_coefficient_pc(pc, grid)
            np.testing.assert_array_equal(sparse, np.zeros_like(pc))
            self.assertEqual(diagnostics["stop_reason"], "constant_pc")
            self.assertEqual(diagnostics["effective_pc_rank"], 0)

    def test_group_shrink_has_a_signed_closed_form_with_zero_background(self):
        grid = PatchGrid((14, 14), 6, 6, 4, 4)
        direction = np.ones((grid.matrix_shape[0], 1)) / 6
        coefficients = np.zeros((1, grid.matrix_shape[1]))
        coefficients[0, [1, 6]] = [2, -2]
        pc = 0.6 + direction @ coefficients
        original = pc.copy()
        response, diagnostics = fit_coefficient_pc(pc, grid, graph="none", nuclear_weight=1.0)
        threshold = 0.26 * np.linalg.norm(coefficients) / np.sqrt(coefficients.size)
        expected = direction @ (np.sign(coefficients) * np.maximum(np.abs(coefficients) - threshold, 0))
        np.testing.assert_allclose(response, expected, atol=1e-14)
        np.testing.assert_array_equal(pc, original)
        rescaled, _ = fit_coefficient_pc(3.5 * pc + direction, grid, graph="none", nuclear_weight=1.0)
        np.testing.assert_allclose(rescaled, 3.5 * response, atol=1e-13)
        self.assertEqual(diagnostics["background_rank"], 0)
        self.assertEqual(diagnostics["active_windows"], 2)
        self.assertEqual(diagnostics["stop_reason"], "tolerance")

    def test_compression_recovers_direction_that_appears_in_a_later_batch(self):
        rng = np.random.default_rng(331)
        true_basis, _ = np.linalg.qr(rng.normal(size=(25, 5)))
        coefficients = np.zeros((5, 160))
        coefficients[:4, :128:2] = rng.normal(size=(4, 64))
        coefficients[:4, 1:128:2] = -coefficients[:4, :128:2]
        coefficients[4, 150:152] = [2, -2]
        centered = true_basis @ coefficients
        basis, scores, error = _compress_pc(0.3 + centered, 5)
        np.testing.assert_allclose(basis.T @ basis, np.eye(5), atol=1e-14)
        np.testing.assert_allclose(basis @ scores, centered, atol=1e-14)
        self.assertLess(error, 1e-14)

    def test_shuffling_preserves_node_degrees_and_changes_pc_output(self):
        grid = PatchGrid((26, 30), 10, 10, 4, 4)
        spatial, _ = _window_edges(grid, "spatial", 20261130)
        shuffled, changed = _window_edges(grid, "shuffled", 20261130)
        vertical_stride = len(grid.columns)
        np.testing.assert_array_equal(spatial[0][0][:vertical_stride], np.array([0, 1, 2, 3, 4, 6]))
        np.testing.assert_array_equal(spatial[0][1] - spatial[0][0], 1)
        np.testing.assert_array_equal(spatial[1][1] - spatial[1][0], vertical_stride)
        direct_degrees = np.bincount(np.concatenate([index for pair in spatial for index in pair]))
        shuffled_degrees = np.bincount(np.concatenate([index for pair in shuffled for index in pair]))
        np.testing.assert_array_equal(direct_degrees, shuffled_degrees)
        self.assertGreater(changed, 0)

        rng = np.random.default_rng(83)
        basis, _ = np.linalg.qr(rng.normal(size=(grid.matrix_shape[0], 5)))
        coefficients = rng.normal(size=(5, grid.matrix_shape[1]))
        coefficients[2, [8, 9, 14, 15]] *= 8
        matrix = 0.5 + basis @ coefficients
        direct, summary = fit_coefficient_pc(matrix, grid)
        control, control_summary = fit_coefficient_pc(matrix, grid, graph="shuffled")
        self.assertGreater(summary["active_windows"], 0)
        self.assertEqual(summary["stop_reason"], "tolerance")
        self.assertEqual(control_summary["stop_reason"], "tolerance")
        self.assertEqual(summary["sparse_penalty"], control_summary["sparse_penalty"])
        self.assertEqual(summary["edge_count"], control_summary["edge_count"])
        self.assertGreater(np.linalg.norm(grid.reconstruct(direct) - grid.reconstruct(control)), 1e-3)
        np.testing.assert_allclose(direct, basis @ (basis.T @ direct), atol=1e-14)


if __name__ == "__main__":
    unittest.main()
