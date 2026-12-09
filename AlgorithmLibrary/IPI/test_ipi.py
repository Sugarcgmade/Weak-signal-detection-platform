"""Regression checks for IPI numerics and experiment archiving."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4

import cv2
import numpy as np

from urllib.parse import unquote

from AlgorithmLibrary.Common.archive import compose
from 实验管理.replay_manifest import CODE_BY_METHOD, SOURCE_ROOT
from . import run as ipi_run
from .ipi import PatchGrid, solve_apg


class IPITest(unittest.TestCase):
    def test_edge_windows_cover_image_and_reconstruct_all_overlaps(self):
        image = np.arange(128 * 128, dtype=np.float64).reshape(128, 128)
        grid = PatchGrid(image.shape, 50, 50, 10, 10, "edge")
        self.assertEqual(list(grid.rows), [0, 10, 20, 30, 40, 50, 60, 70, 78])
        self.assertEqual(grid.matrix_shape, (2500, 81))
        np.testing.assert_array_equal(grid.reconstruct(grid.extract(image)), image)
        matrix = np.broadcast_to(np.arange(81), grid.matrix_shape)
        rebuilt = grid.reconstruct(matrix)
        expected = [i * len(grid.columns) + j for i, y in enumerate(grid.rows)
                    for j, x in enumerate(grid.columns) if y <= 119 < y + 50 and x <= 119 < x + 50]
        self.assertEqual(rebuilt[119, 119], np.median(expected))
        self.assertEqual(PatchGrid((130, 130), 50, 50, 10, 10, "edge").rows[-1], 80)

    def test_edge_pca_batched_reconstructs_full_image(self):
        from AlgorithmLibrary.对matchMatrix的PCA import pca
        image = np.random.default_rng(8).random((26, 29))
        grid = PatchGrid(image.shape, 8, 8, 5, 5, "edge")
        with patch.object(pca, "PATCH_BATCH_BYTES", 8 * 8 * len(grid.columns) * 8 * 2):
            result = pca.decompose(image, grid, 3)
        self.assertEqual(grid.covered_shape, image.shape)
        np.testing.assert_allclose(result.pc + result.oc, image, atol=1e-12)
        mean, basis, _, _, _ = pca._fit(image, grid, 3, 2)
        patches = grid.extract(image)
        expected = basis @ (basis.T @ (patches - mean)) + mean
        np.testing.assert_allclose(result.pc, grid.reconstruct(expected), atol=1e-12)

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

    def make_image(self, dataset, shape, seed, suffix=".png", *, source_type="Public", stem="spot"):
        path = self.root / "输入图像" / source_type / dataset / f"{stem}{suffix}"
        path.parent.mkdir(parents=True)
        image = np.random.default_rng(seed).integers(0, 256, size=shape, dtype=np.uint8)
        ok, encoded = cv2.imencode(suffix, image)
        self.assertTrue(ok)
        path.write_bytes(encoded.tobytes())
        return path

    def read_config(self, experiment_id):
        path = self.root / "实验管理" / f"IPI_{experiment_id}.yaml"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_batch_preserves_same_named_inputs_and_pairs_annotations(self):
        first = self.make_image("dataset A", (16, 17), seed=1)
        second = self.make_image("dataset B", (14, 15), seed=2, suffix=".tiff")
        roi = first.with_suffix(".json")
        roi.write_text(json.dumps({
            "image_id": first.stem, "image_width": 17, "image_height": 16,
            "rois": [{"x": 1, "y": 1, "w": 2, "h": 2}, {"x": 5, "y": 5, "w": 3, "h": 3}],
        }), encoding="utf-8")
        with patch("sys.argv", [
            "run.py", "--experiment-id", "EXP_0001", "--sample", str(first), str(roi), "1", "--sample", str(second),
            "--report-dataset", "验证子集", "--report-setting", "步长2",
        ]):
            ipi_run.main()

        config = self.read_config("EXP_0001")
        output = self.root / config["output"]["directory"]
        self.assertEqual(list(output.parent.iterdir()), [output])
        self.assertEqual(len(list((self.root / "实验管理").iterdir())), 1)
        report_path = self.root / config["output"]["report"]
        self.assertEqual(report_path, output / "EXP_0001_验证子集_2张_步长2.md")
        self.assertEqual(list(output.glob("*.md")), [report_path])
        self.assertEqual(output.name, "EXP_0001_复现分解_验证子集_2张")
        self.assertEqual({path.name for path in output.iterdir() if path.is_dir()}, {"样本_001", "样本_002"})
        inputs = config["inputs"]["samples"]
        self.assertEqual([sample["sample_id"] for sample in inputs], ["001", "002"])
        self.assertEqual([self.root / sample["image"] for sample in inputs], [first, second])
        self.assertEqual(self.root / inputs[0]["annotations"], roi)
        self.assertIsNone(inputs[1]["annotations"])
        previews = config["output"]["previews"]
        self.assertEqual(len(previews), 7)
        for sample, source, longest_side in zip(inputs, [first, second], [17, 15], strict=True):
            sample_id = sample["sample_id"]
            files = config["output"]["samples"][sample_id]
            self.assertTrue(all(Path(path).name.startswith(f"{sample_id}_") for path in files.values()))
            self.assertEqual((self.root / files["original"]).read_bytes(), source.read_bytes())
            self.assertEqual((self.root / files["target_response"]).read_bytes(),
                             (self.root / files["target_component"]).read_bytes())
            target_preview = ipi_run.preview_path(self.root / files["target_component"])
            response_preview = ipi_run.preview_path(self.root / files["target_response"])
            self.assertEqual(target_preview.read_bytes(), response_preview.read_bytes())
            if source.suffix == ".tiff":
                original_preview = ipi_run.preview_path(self.root / files["original"])
                np.testing.assert_array_equal(
                    ipi_run.read_input_image(original_preview.read_bytes()),
                    ipi_run.read_input_image(source.read_bytes()),
                )
            self.assertAlmostEqual(config["method"]["sample_parameters"][sample_id]["lambda_weight"],
                                   1 / np.sqrt(longest_side))
        summary = json.loads((output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["samples"][0]["evaluation"]["settings"]["roi_index"], 1)
        self.assertEqual(summary["samples"][1]["evaluation"]["status"], "missing_roi")
        report = report_path.read_text(encoding="utf-8")
        self.assertIn("A_逐图速读.template.md", report)
        self.assertIn(ipi_run.BATCH_REPORT_TEMPLATE.name, config["previous_report_markdown"])
        self.assertIn("1/2 张图", report)
        gallery, _, evaluation = unquote(report).partition("## 逐图评价")
        lines = [line.strip("| ").split(" | ") for line in gallery.splitlines() if line.startswith("|")]
        for row, sample_id in zip(lines[2:], ("001", "002"), strict=True):
            for header, role in (("L（低秩背景）", "background_component"), ("S（稀疏目标）", "target_component")):
                cell = row[lines[0].index(header)]
                preview = ipi_run.preview_path(self.root / config["output"]["samples"][sample_id][role])
                self.assertIn(preview.relative_to(output).as_posix(), cell)
                self.assertEqual(cell.count("<img "), 1)
        metric_rows = [line.strip("| ").split(" | ") for line in evaluation.splitlines() if line.startswith("|")]
        self.assertEqual(metric_rows[0], ["样本", "目标区分度 SCRG", "局部背景抑制 BSF"])
        self.assertEqual([row[0] for row in metric_rows[2:]], [row[0] for row in lines[2:]])
        values = summary["samples"][0]["evaluation"]["values"]
        self.assertEqual(metric_rows[2][1:], [
            f"{values[key]:.4g}" if values[key] is not None else "未定义" for key in ("scrg", "bsf_local")
        ])
        self.assertEqual(metric_rows[3][1:], ["未评（缺标注）", "未评（缺标注）"])
        for preview in previews:
            path = self.root / preview
            self.assertIn(path.relative_to(output).as_posix(), unquote(report))
            pixels = ipi_run.read_input_image(path.read_bytes())
            self.assertEqual(pixels.dtype, np.uint8)

    def test_single_run_groups_original_and_components_and_retains_record_shape(self):
        source = self.make_image("dataset A", (16, 17), seed=1)
        with patch("sys.argv", ["run.py", "--experiment-id", "EXP_0001", "--image", str(source)]):
            ipi_run.main()
        config = self.read_config("EXP_0001")
        output = self.root / config["output"]["directory"]
        self.assertEqual(self.root / config["inputs"]["images"], source)
        self.assertTrue((output / "样本_001" / "spot_原始输入.png").is_file())
        self.assertTrue((self.root / config["output"]["target_response"]).is_file())
        self.assertIn("input_shape", json.loads((output / "run.json").read_text(encoding="utf-8")))
        report_path = self.root / config["output"]["report"]
        self.assertEqual(report_path, output / "EXP_0001_dataset A_1张.md")
        report = report_path.read_text(encoding="utf-8")
        self.assertIn("A_逐图速读.template.md", report)
        self.assertIn(ipi_run.REPORT_TEMPLATE.name, config["previous_report_markdown"])

    def test_image_option_accepts_multiple_paths(self):
        first = self.make_image("dataset A", (16, 17), seed=1)
        second = self.make_image("dataset B", (14, 15), seed=2)
        with patch("sys.argv", ["run.py", "--experiment-id", "EXP_0001", "--image", str(first), str(second)]):
            ipi_run.main()
        config = self.read_config("EXP_0001")
        self.assertEqual([self.root / item["image"] for item in config["inputs"]["samples"]], [first, second])
        self.assertEqual(Path(config["output"]["report"]).name, "EXP_0001_混合数据集_2张.md")

    def test_ichoose_reads_local_images_and_synthetic_samples(self):
        photo = self.make_image("SIRST", (16, 17, 3), seed=1, source_type="ichoose", stem="Misc_1")
        colors = ipi_run.read_input_image(photo.read_bytes())
        rgba = np.dstack((colors, np.full(colors.shape[:2], 255, dtype=np.uint8)))
        ok, encoded = cv2.imencode(".png", rgba)
        self.assertTrue(ok)
        photo.write_bytes(encoded.tobytes())
        np.testing.assert_array_equal(ipi_run.matlab_grayscale(rgba), ipi_run.matlab_grayscale(colors))

        roi = photo.with_suffix(".weaklight.json")
        roi.write_text(json.dumps({
            "image_id": photo.stem, "image_width": 17, "image_height": 16,
            "roi": {"x": 1, "y": 1, "w": 2, "h": 2},
        }), encoding="utf-8")
        synthetic = self.root / "输入图像" / "ichoose" / "SyntheticSpot" / "001"
        synthetic.mkdir(parents=True)
        mixed = synthetic / "D.tif"
        values = np.linspace(0, 1, 16 * 17, dtype=np.float32).reshape(16, 17)
        ok, encoded = cv2.imencode(".tif", values)
        self.assertTrue(ok)
        mixed.write_bytes(encoded.tobytes())
        (synthetic / "metadata.json").write_text(json.dumps({
            "dataset_name": "SyntheticSpot", "image_id": "001", "files": {"D": mixed.name},
            "image": {"height": 16, "width": 17, "dtype": "float32", "channels": 1, "format": "TIFF"},
        }), encoding="utf-8")

        with patch("sys.argv", ["run.py", "--sample", str(photo), str(roi), "--sample", str(synthetic)]):
            ipi_run.main()

        config = self.read_config("EXP_0001")
        records = config["inputs"]["samples"]
        self.assertEqual([record["source_type"] for record in records], ["ichoose", "ichoose"])
        self.assertEqual([self.root / record["image"] for record in records], [photo, mixed])
        self.assertEqual([self.root / record["annotations"] for record in records], [roi, synthetic])
        archived = self.root / config["output"]["samples"]["001"]["original"]
        self.assertEqual(archived.read_bytes(), photo.read_bytes())
        report = (self.root / config["output"]["report"]).read_text(encoding="utf-8")
        self.assertEqual(report.count("001 · SIRST_Misc_1"), 2)
        self.assertEqual(report.count("002 · SyntheticSpot_001"), 2)

    def test_ichoose_less_is_independent_for_public_and_synthetic_inputs(self):
        photo = self.make_image("SIRST", (16, 17), seed=2, source_type="ichoose_less", stem="Misc_1")
        synthetic = self.root / "输入图像" / "ichoose_less" / "SyntheticSpot" / "001"
        synthetic.mkdir(parents=True)
        mixed = synthetic / "D.tif"
        pixels = np.linspace(0, 1, 16 * 17, dtype=np.float32).reshape(16, 17)
        ok, encoded = cv2.imencode(".tif", pixels)
        self.assertTrue(ok)
        mixed.write_bytes(encoded.tobytes())
        (synthetic / "metadata.json").write_text(json.dumps({
            "dataset_name": "SyntheticSpot", "image_id": "001", "files": {"D": mixed.name},
            "image": {"height": 16, "width": 17, "dtype": "float32", "channels": 1, "format": "TIFF"},
        }), encoding="utf-8")
        self.assertFalse((self.root / "输入图像" / "ichoose").exists())
        with patch("sys.argv", ["run.py", "--sample", str(photo), "--sample", str(synthetic)]):
            ipi_run.main()
        records = self.read_config("EXP_0001")["inputs"]["samples"]
        self.assertEqual([record["source_type"] for record in records], ["ichoose_less", "ichoose_less"])
        self.assertEqual([self.root / record["image"] for record in records], [photo, mixed])
        self.assertFalse((self.root / "输入图像" / "ichoose").exists())

    def test_config_records_inputs_parameters_code_environment_and_outputs(self):
        for name in CODE_BY_METHOD["IPI"]:
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE_ROOT / name, target)
        image = self.make_image("自编号扫描", (16, 17), seed=2, source_type="自定义目录")
        annotation = image.with_suffix(".weaklight.json")
        annotation.write_text(json.dumps({
            "image_id": image.stem, "image_width": 17, "image_height": 16,
            "roi": {"x": 2, "y": 2, "w": 3, "h": 3},
        }), encoding="utf-8")
        ipi_run.run("EXP_0001", image_file=image, roi_path=annotation)
        config = self.read_config("EXP_0001")
        self.assertEqual(self.root / config["inputs"]["images"], image)
        self.assertEqual(self.root / config["inputs"]["annotations"], annotation)
        self.assertTrue(config["inputs"]["settings"]["sha256"])
        self.assertTrue(config["inputs"]["settings"]["annotation_sha256"])
        self.assertEqual(config["method"]["entry_point"], "AlgorithmLibrary.IPI.run")
        self.assertEqual(config["method"]["parameters"]["patch_height"], 4)
        self.assertTrue(config["replay"]["code_sha256"])
        self.assertTrue(config["replay"]["environment"]["python"])
        self.assertEqual(set(config["replay"]["tolerance"]), {"atol", "rtol"})
        self.assertTrue((self.root / config["output"]["target_response"]).is_file())

    def test_synthetic_config_records_generated_annotations_and_scores_all_boxes(self):
        sample = self.root / "输入图像" / "自定义合成" / "001"
        sample.mkdir(parents=True)
        mixed = sample / "D_混合图像.tif"
        pixels = np.random.default_rng(2).random((16, 17), dtype=np.float32)
        self.assertTrue(cv2.imencode(".tif", pixels)[0])
        mixed.write_bytes(cv2.imencode(".tif", pixels)[1].tobytes())
        annotation = mixed.with_suffix(".weaklight.json")
        annotation.write_text(json.dumps({
            "image_id": mixed.stem, "image_width": 17, "image_height": 16,
            "rois": [{"x": 2, "y": 2, "w": 3, "h": 3}, {"x": 10, "y": 10, "w": 3, "h": 3}],
        }), encoding="utf-8")
        (sample / "metadata.json").write_text(json.dumps({
            "dataset_name": sample.parent.name, "image_id": sample.name,
            "files": {"D": mixed.name, "target_rois": annotation.name},
            "image": {"height": 16, "width": 17, "dtype": "float32", "channels": 1, "format": "TIFF"},
        }), encoding="utf-8")
        with patch.object(ipi_run, "replay_manifest", return_value={}):
            output = ipi_run.run("EXP_0001", sample_directory=sample)
        config = self.read_config("EXP_0001")
        summary = json.loads((output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(self.root / config["inputs"]["annotations"], annotation)
        self.assertEqual([item["roi_index"] for item in summary["evaluation"]["per_roi"]], [0, 1])

    def test_comparison_is_explicit_and_preserves_evidence(self):
        first = self.make_image("SIRST", (14, 15), seed=1)
        output = ipi_run.run("EXP_0001", image_file=first)
        config_path = self.root / "实验管理" / "IPI_EXP_0001.yaml"
        config = self.read_config("EXP_0001")
        details = config["previous_report_markdown"]
        config["reader_report"].update(guess="增大窗口可能改变边缘响应。")
        seconds = json.loads((output / "run.json").read_text(encoding="utf-8"))["apg_seconds"]
        config["evaluation"]["report_columns"] = [
            {"title": "求解耗时（秒）", "reason": "观察本次 APG 的计算时长", "values": {"001": seconds}}
        ]
        config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        templates = self.root / "输出与评价" / "报告模板"
        shutil.copytree(ipi_run.REPORT_TEMPLATE.parent, templates, dirs_exist_ok=True)
        report = self.root / config["output"]["report"]
        original = report.read_bytes()
        self.assertNotIn("求解耗时（秒）", original.decode("utf-8"))
        with self.assertRaisesRegex(ValueError, "比较对象"):
            compose(config_path, self.root, "B")
        self.assertEqual(report.read_bytes(), original)
        compose(config_path, self.root, "B", "相同 ROI 的原图与目标响应。")
        compared = report.read_text(encoding="utf-8")
        self.assertIn("B_方案对照.template.md", compared)
        self.assertIn("相同 ROI", compared)
        self.assertLess(compared.index("## 本次比较了什么"), compared.index("## 各方案逐图并排对照"))
        self.assertLess(compared.index("## 各方案逐图并排对照"), compared.index("## 逐图评价"))
        self.assertIn(f"| 求解耗时（秒） |", compared)
        self.assertIn(f"| {seconds:.4g} |", compared)
        self.assertIn("观察本次 APG 的计算时长", compared)
        self.assertIn("猜测（未经验证）", compared)
        compose(config_path, self.root)
        self.assertNotIn("B_方案对照", report.read_text(encoding="utf-8"))
        self.assertEqual(self.read_config("EXP_0001")["previous_report_markdown"], details)

    def test_batch_reports_all_input_errors_before_any_solver_call(self):
        first = self.make_image("dataset A", (16, 17), seed=1)
        second = first.with_name("invalid.png")
        second.write_bytes(b"invalid image")
        third = self.make_image("dataset B", (16, 17), seed=2)
        roi = third.with_suffix(".json")
        roi.write_text(json.dumps({
            "image_id": third.stem, "image_width": 17, "image_height": 16,
            "rois": [{"x": 1, "y": 1, "w": 2, "h": 2}, {"x": 5, "y": 5, "w": 3, "h": 3}],
        }), encoding="utf-8")
        missing = first.with_name("missing.png")
        stderr = io.StringIO()
        argv = ["run.py", "--sample", str(first), "--sample", str(second),
                "--sample", str(third), str(roi), "--sample", str(missing)]
        with patch("sys.argv", argv), patch.object(ipi_run, "decompose_image") as solve, redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as failure:
                ipi_run.main()
            self.assertEqual(failure.exception.code, 1)
            solve.assert_not_called()

        message = stderr.getvalue()
        for sample_id, name in (("002", second.name), ("003", roi.name), ("004", missing.name)):
            self.assertIn(f"样本 {sample_id}（", message)
            self.assertIn(name, message)
        self.assertIn("roi_index", message)
        self.assertFalse((self.root / "输出与评价" / "IPI").exists())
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
