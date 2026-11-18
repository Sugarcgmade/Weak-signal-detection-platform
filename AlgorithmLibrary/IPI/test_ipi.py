"""Regression checks for IPI numerics and experiment archiving."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4

import cv2
import numpy as np

from . import run as ipi_run
from .ipi import PatchGrid, solve_apg


class IPITest(unittest.TestCase):
    def test_patch_columns_follow_matlab_order(self):
        image = np.arange(30, dtype=np.float32).reshape(5, 6)
        grid = PatchGrid(image.shape, 3, 2, 2, 2)
        matrix = grid.extract(image)
        np.testing.assert_array_equal(matrix[:, 0], [0, 6, 12, 1, 7, 13])
        np.testing.assert_array_equal(matrix[:, 1], [2, 8, 14, 3, 9, 15])
        np.testing.assert_array_equal(matrix[:, 3], [12, 18, 24, 13, 19, 25])
        np.testing.assert_array_equal(grid.reconstruct(matrix), image)

    def test_overlaps_use_the_median_of_present_values(self):
        grid = PatchGrid((6, 8), 3, 3, 2, 2)
        matrix = np.broadcast_to([2, 10, 25, 50, 80, 110], grid.matrix_shape)
        reconstructed = grid.reconstruct(matrix)
        self.assertEqual(reconstructed[0, 0], 2)
        self.assertEqual(reconstructed[0, 2], 6)
        self.assertEqual(reconstructed[2, 2], 30)
        np.testing.assert_array_equal(reconstructed[5], 0)
        np.testing.assert_array_equal(reconstructed[:, 7], 0)

    def test_apg_reaches_tolerance_on_diagonal_problem(self):
        observed = np.eye(8)
        result = solve_apg(
            observed, lambda_weight=0.25, continuation_decay=0.9, mu_floor_factor=0.005,
            tolerance=1e-6, max_iterations=1000, rank_stability_iterations=1000,
            cardinality_tolerance=20, rank_limit_fraction=1.0,
        )
        self.assertEqual(result.stop_reason, "tolerance")
        self.assertLessEqual(result.trace[-1]["stopping_criterion"], 1e-6)
        np.testing.assert_allclose(result.background, 0, atol=1e-6)
        np.testing.assert_allclose(result.target, observed * (1 - 0.25 * result.mu_floor), atol=4e-6)


class ExperimentRunTest(unittest.TestCase):
    def setUp(self):
        work_directory = (ipi_run.ROOT / "实验管理").resolve()
        self.root = (work_directory / f".ipi-test-{uuid4().hex}").resolve()
        self.assertEqual(self.root.parent, work_directory)
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)
        method_dir = self.root / "AlgorithmLibrary" / "IPI"
        method_dir.mkdir(parents=True)
        (self.root / "实验管理").mkdir()
        method = json.loads((ipi_run.METHOD_DIR / "method.yaml").read_text(encoding="utf-8-sig"))
        method["parameters"].update(patch_height=4, patch_width=4, y_step=2, x_step=2, max_iterations=4)
        (method_dir / "method.yaml").write_text(json.dumps(method), encoding="utf-8")
        self.enterContext(patch.multiple(ipi_run, ROOT=self.root, METHOD_DIR=method_dir))
        self.enterContext(redirect_stdout(io.StringIO()))

    def make_image(self, dataset, shape, seed):
        path = self.root / "输入图像" / "Public" / dataset / "spot.png"
        path.parent.mkdir(parents=True)
        image = np.random.default_rng(seed).integers(0, 256, size=shape, dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", image)
        self.assertTrue(ok)
        path.write_bytes(encoded.tobytes())
        return path

    def read_config(self, experiment_id):
        path = self.root / "实验管理" / f"IPI_{experiment_id}.yaml"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_batch_preserves_same_named_inputs_and_pairs_annotations(self):
        first = self.make_image("dataset A", (16, 17), seed=1)
        second = self.make_image("dataset B", (14, 15), seed=2)
        roi = first.with_suffix(".json")
        roi.write_text(json.dumps({
            "image_id": first.stem, "image_width": 17, "image_height": 16,
            "rois": [{"x": 1, "y": 1, "w": 2, "h": 2}, {"x": 5, "y": 5, "w": 3, "h": 3}],
        }), encoding="utf-8")
        with patch("sys.argv", [
            "run.py", "--experiment-id", "EXP_0001", "--sample", str(first), str(roi), "1", "--sample", str(second),
        ]):
            ipi_run.main()

        config = self.read_config("EXP_0001")
        output = self.root / config["output"]["directory"]
        self.assertEqual(list(output.parent.iterdir()), [output])
        self.assertEqual(len(list((self.root / "实验管理").iterdir())), 1)
        self.assertEqual(list(output.glob("*.md")), [output / "EXPERIMENT_REPORT.md"])
        self.assertEqual({path.name for path in output.iterdir() if path.is_dir()}, set(ipi_run.IMAGE_DIRECTORIES))
        inputs = config["inputs"]["samples"]
        self.assertEqual([sample["sample_id"] for sample in inputs], ["001", "002"])
        self.assertEqual([self.root / sample["image"] for sample in inputs], [first, second])
        self.assertEqual(self.root / inputs[0]["annotations"], roi)
        self.assertIsNone(inputs[1]["annotations"])
        for sample, source, longest_side in zip(inputs, [first, second], [17, 15], strict=True):
            sample_id = sample["sample_id"]
            files = config["output"]["samples"][sample_id]
            self.assertTrue(all(Path(path).name.startswith(f"{sample_id}_") for path in files.values()))
            self.assertEqual((self.root / files["original"]).read_bytes(), source.read_bytes())
            self.assertEqual((self.root / files["target_response"]).read_bytes(),
                             (self.root / files["target_component"]).read_bytes())
            self.assertAlmostEqual(config["method"]["sample_parameters"][sample_id]["lambda_weight"],
                                   1 / np.sqrt(longest_side))
        summary = json.loads((output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["samples"][0]["evaluation"]["settings"]["roi_index"], 1)
        self.assertEqual(summary["samples"][1]["evaluation"]["status"], "missing_roi")
        report = (output / "EXPERIMENT_REPORT.md").read_text(encoding="utf-8")
        self.assertIn(ipi_run.BATCH_REPORT_TEMPLATE.name, report)
        self.assertIn("1/2 张图", report)

    def test_single_run_retains_legacy_paths_and_record_shape(self):
        source = self.make_image("dataset A", (16, 17), seed=1)
        with patch("sys.argv", ["run.py", "--experiment-id", "EXP_0001", "--image", str(source)]):
            ipi_run.main()
        config = self.read_config("EXP_0001")
        output = self.root / config["output"]["directory"]
        self.assertEqual(self.root / config["inputs"]["images"], source)
        self.assertTrue((output / "原始输入图像" / "spot_原始输入.png").is_file())
        self.assertTrue((self.root / config["output"]["target_response"]).is_file())
        self.assertIn("input_shape", json.loads((output / "run.json").read_text(encoding="utf-8")))
        report = (output / "EXPERIMENT_REPORT.md").read_text(encoding="utf-8")
        self.assertIn(f"[{ipi_run.REPORT_TEMPLATE.name}]", report)

    def test_image_option_accepts_multiple_paths(self):
        first = self.make_image("dataset A", (16, 17), seed=1)
        second = self.make_image("dataset B", (14, 15), seed=2)
        with patch("sys.argv", ["run.py", "--experiment-id", "EXP_0001", "--image", str(first), str(second)]):
            ipi_run.main()
        config = self.read_config("EXP_0001")
        self.assertEqual([self.root / item["image"] for item in config["inputs"]["samples"]], [first, second])

    def test_failure_on_later_input_leaves_experiment_id_available(self):
        first = self.make_image("dataset A", (16, 17), seed=1)
        second = first.with_name("invalid.png")
        second.write_bytes(b"invalid image")
        samples = [ipi_run.SampleInput(first), ipi_run.SampleInput(second)]
        with self.assertRaisesRegex(ValueError, "样本 002"):
            ipi_run.run("EXP_0001", samples=samples)
        archive = self.root / "输出与评价" / "IPI"
        self.assertEqual(list(archive.iterdir()), [])
        self.assertEqual(list((self.root / "实验管理").iterdir()), [])
        output = ipi_run.run("EXP_0001", image_file=first)
        self.assertTrue(output.is_dir())

    def test_archive_recovers_from_a_transient_windows_rename_error(self):
        source = self.make_image("dataset A", (16, 17), seed=1)
        rename = Path.rename
        attempts = 0

        def temporarily_locked(path, target):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                error = PermissionError("Archive temporarily locked")
                error.winerror = 5
                raise error
            return rename(path, target)

        with patch.object(Path, "rename", temporarily_locked):
            output = ipi_run.run("EXP_0001", image_file=source)
        self.assertGreaterEqual(attempts, 2)
        self.assertEqual(list(output.parent.iterdir()), [output])
        with self.assertRaises(FileExistsError):
            ipi_run.run("EXP_0001", image_file=source)


if __name__ == "__main__":
    unittest.main()
