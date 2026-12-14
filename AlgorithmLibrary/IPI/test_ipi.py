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

from AlgorithmLibrary.Common.archive import (
    annotation_status, archive_path, compare_records, compose, prepare_archive, render_report, TEMPLATE_DIR,
    create_question, query_data, report_style, _read_config, _comparison_examples,
)
from AlgorithmLibrary.Common.catalog import refresh_questions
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

    def test_grouped_archive_index_and_legacy_coexist(self):
        output_root = self.root / "输出与评价"
        output_root.mkdir()
        for page in (self.root / "README.md", output_root / "README.md"):
            page.write_text("<!-- catalog:questions -->\n<!-- /catalog:questions -->", encoding="utf-8")
        legacy = output_root / "IPI" / "EXP_0009_旧实验"
        legacy.mkdir(parents=True)
        original = legacy / "old.md"
        original.write_bytes(b"legacy")
        image = self.make_image("dataset", (14, 15), seed=1)
        question = "PCA 能否减少漏检"
        with self.assertRaisesRegex(ValueError, "候选名称"):
            ipi_run.run("EXP_0001", image_file=image, question=question)
        self.assertFalse((output_root / ("研究问题_" + question)).exists())
        self.assertFalse((output_root / "随手试验").exists())
        with self.assertRaises(ValueError):
            create_question(self.root, "../outside")
        self.assertEqual(create_question(self.root, question).name, "研究问题_" + question)
        with self.assertRaises(FileExistsError):
            create_question(self.root, question)
        with patch("sys.argv", ["run.py", "--question", question, "--image", str(image)]):
            ipi_run.main()
        config = self.read_config("EXP_0001")
        self.assertEqual(config["question"], question)
        self.assertEqual(config["input_summary"]["unlabeled"], 1)
        self.assertEqual(config["inputs"]["settings"]["image_shape"], [14, 15])
        self.assertEqual(config["output"]["roles"]["target_response"]["scale"], "input")
        self.assertNotIn("previous_report_markdown", config)
        archive = self.root / config["output"]["directory"]
        self.assertEqual(archive.parent.name, "研究问题_" + question)
        another = archive_path(output_root / "Other" / "EXP_0001", "试跑", "单图", question)
        self.assertEqual(archive.parent, another.parent)
        self.assertNotEqual(archive, another)
        refresh_questions(self.root, check=True)
        self.assertIn(archive.name, (output_root / "README.md").read_text(encoding="utf-8"))
        self.assertEqual(original.read_bytes(), b"legacy")
        with self.assertRaises(FileExistsError):
            ipi_run.run("EXP_0009", image_file=image, question=question)
        with self.assertRaises(ValueError):
            ipi_run.run("EXP_0002", image_file=image, question="../outside")

    def test_unverified_empty_and_confirmed_blank_are_distinct(self):
        source = self.make_image("dataset", (14, 15), seed=1)
        roi = source.with_suffix(".json")
        annotation = {"image_id": source.stem, "image_width": 15, "image_height": 14, "rois": []}
        self.assertEqual(annotation_status(annotation, {}), "unlabeled")
        self.assertEqual(annotation_status(annotation, {"pair_role": "blank"}), "negative")
        with self.assertRaises(ValueError):
            annotation_status({"rois": [{"x": 1}]}, {"pair_role": "blank"})
        annotation["confirmed_empty"] = True
        roi.write_text(json.dumps(annotation), encoding="utf-8")
        folder = ipi_run.run("EXP_0001", image_file=source, roi_path=roi)
        config = self.read_config("EXP_0001")
        self.assertEqual(folder.parent.name, "随手试验")
        self.assertEqual(config["input_summary"]["negative"], 1)
        self.assertIn("确认无目标", (self.root / config["output"]["report"]).read_text(encoding="utf-8"))

    def test_staged_pair_and_numerical_reference(self):
        image = self.make_image("dataset", (14, 15), seed=1)
        folder = ipi_run.run("EXP_0001", image_file=image)
        config = self.read_config("EXP_0001")
        path = self.root / "实验管理" / "IPI_EXP_0001.yaml"
        sample = config["inputs"]
        sample["images"] = config["output"]["directory"] + "/样本_001/spot_原始输入.png"
        sample["settings"]["scene_seed"] = 17
        config["evaluation"]["report_columns"] = [
            {"title": "示例", "reason": "测试读取", "values": {"001": 2.5}}]
        prepare_archive(folder, config, path)
        self.assertEqual(sample["scene_id"], "17")
        self.assertNotIn("values", config["evaluation"]["report_columns"][0])
        self.assertIn("| 2.5 |", render_report(folder, config, path, TEMPLATE_DIR))
        self.assertEqual(compare_records(config, config)["matched_images"], 1)
        copy = json.loads(json.dumps(config))
        copy["inputs"]["settings"]["sha256"] = "changed"
        self.assertEqual(compare_records(config, copy)["matched_images"], 0)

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
        self.assertEqual(output.name, "EXP_0001_IPI_复现分解_验证子集_2张")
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
        self.assertEqual(config["reader_report"]["style"], "A")
        self.assertLess(report.index("### 逐图评价"), report.index("## 二、图像结果"))
        self.assertNotIn("technical_markdown", summary)
        self.assertIn("1/2 张图", report)
        evaluation, _, gallery = unquote(report).partition("## 二、图像结果")
        lines = [line.strip("| ").split(" | ") for line in gallery.splitlines() if line.startswith("|")]
        for row, sample_id in zip(lines[2:], ("001", "002"), strict=True):
            for header, role in (("L（低秩背景）", "background_component"), ("S（稀疏目标）", "target_component")):
                cell = row[lines[0].index(header)]
                preview = ipi_run.preview_path(self.root / config["output"]["samples"][sample_id][role])
                self.assertIn(preview.relative_to(output).as_posix(), cell)
                self.assertEqual(cell.count("!["), 1)
                self.assertTrue(cell.startswith("[!["))
                self.assertNotIn("<img", cell)
                self.assertNotIn("../", cell)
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
        self.assertEqual(config["reader_report"]["style"], "A")
        self.assertLess(report.index("### 逐图评价"), report.index("## 二、图像结果"))
        self.assertNotIn("technical_markdown", json.loads((output / "run.json").read_text(encoding="utf-8")))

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
        details = (output / "run.json").read_bytes()
        config["reader_report"].update(guess="增大窗口可能改变边缘响应。")
        seconds = json.loads((output / "run.json").read_text(encoding="utf-8"))["apg_seconds"]
        config["evaluation"]["report_columns"] = [
            {"title": "求解耗时（秒）", "reason": "观察本次 APG 的计算时长", "values": {"001": seconds}}
        ]
        config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        templates = self.root / "输出与评价" / "报告模板"
        shutil.copytree(TEMPLATE_DIR, templates, dirs_exist_ok=True)
        report = self.root / config["output"]["report"]
        original = report.read_bytes()
        self.assertNotIn("求解耗时（秒）", original.decode("utf-8"))
        with self.assertRaisesRegex(ValueError, "比较对象"):
            compose(config_path, self.root, "B")
        self.assertEqual(report.read_bytes(), original)
        compose(config_path, self.root, "B", "相同 ROI 的原图与目标响应。")
        compared = report.read_text(encoding="utf-8")
        self.assertEqual(self.read_config("EXP_0001")["reader_report"]["style"], "B")
        self.assertIn("相同 ROI", compared)
        self.assertLess(compared.index("## 指标对照"), compared.index("相同 ROI"))
        self.assertLess(compared.index("## 指标对照"), compared.index("## 二、图像结果"))
        self.assertIn(f"| 求解耗时（秒） |", compared)
        self.assertIn(f"| {seconds:.4g} |", compared)
        self.assertIn("观察本次 APG 的计算时长", compared)
        self.assertIn("猜测（未经验证）", compared)
        compose(config_path, self.root, "A")
        self.assertEqual(self.read_config("EXP_0001")["reader_report"]["style"], "A")
        self.assertNotIn("## 指标对照", report.read_text(encoding="utf-8"))
        self.assertEqual((output / "run.json").read_bytes(), details)

    def test_approved_comparison_format_and_missing_evidence(self):
        from AlgorithmLibrary.Common.archive import _pair_results
        # The two targets in each frame are registered in weak/bright order.
        def method(weak, fp):
            rows = {}
            for i in range(24):
                ids = ([1] if i < weak else []) + ([2] if i < 23 else [])
                rows[str(i)] = {"tp": len(ids), "fn": 2-len(ids), "matched_rois": ids}
            return {"tp": 23+weak, "fn": 25-weak, "fp": fp, "samples": rows}

        points = {"原方案": [method(16, 11)], "改动": [method(15, 2)]}
        def render():
            return _pair_results(tuple(points), points, {}, True, ["弱光斑", "亮光斑"])
        headline, table = render()
        self.assertEqual(headline, "虚警减少 81.8%（11 → 2 次），额外漏检 1 个弱光斑。")
        self.assertIn("| 检出率 | 81.25% | 79.17% | ↓ 2.08 个百分点 |", table)
        self.assertIn("| 弱光斑命中 | 16/24 | 15/24 | ↓ 1 |", table)
        self.assertIn("| 亮光斑命中 | 23/24 | 23/24 | 持平 |", table)
        points["原方案"][0]["fp"] = 0
        del points["改动"][0]["samples"]["2"]["matched_rois"]
        headline, table = render()
        self.assertNotIn("%", headline)
        self.assertNotIn("弱光斑", headline + table)
        points["改动"][0]["fn"] += 1
        self.assertIn("无法直接比较", render()[0])

    def test_pca_and_identity_publish_from_records_without_drafts(self):
        from AlgorithmLibrary.对matchMatrix的PCA import run as pca
        from AlgorithmLibrary.联调验证_组合实验 import run as identity
        from AlgorithmLibrary.Common.archive import check_report

        templates = self.root / "输出与评价" / "报告模板"
        templates.mkdir(parents=True)
        shutil.copyfile(TEMPLATE_DIR / "实验报告.template.md", templates / "实验报告.template.md")
        for module in (pca, identity):
            folder = self.root / "AlgorithmLibrary" / module.METHOD_DIR.name
            folder.mkdir()
            shutil.copyfile(module.METHOD_DIR / "method.yaml", folder / "method.yaml")
            self.enterContext(patch.multiple(module, ROOT=self.root, METHOD_DIR=folder))

        source = self.make_image("example", (64, 64), seed=2)
        pca.run("EXP_0001", input_directory=source.parent)
        samples = []
        for sid in ("001", "002"):
            sample = self.root / "输入图像" / "Synthetic" / "example" / sid
            sample.mkdir(parents=True)
            files = {role: role + ".tif" for role in "BTND"}
            for role, value in zip("BTND", (1, 2, 0, 3)):
                ok, pixels = cv2.imencode(".tif", np.full((8, 8), value, dtype=np.uint8))
                self.assertTrue(ok)
                (sample / files[role]).write_bytes(pixels.tobytes())
            info = dict(height=8, width=8, dtype="uint8", format="TIFF", channels=1)
            metadata = dict(dataset_name="example", image_id=sid, image=info, files=files)
            (sample / "metadata.json").write_text(json.dumps(metadata), encoding="utf8")
            samples.append(sample)
        identity.run("EXP_0001", sample_directory=samples[0])
        identity.run("EXP_0002", sample_directories=samples)
        configs = list((self.root / "实验管理").glob("*.yaml"))
        self.assertEqual(len(configs), 3)
        for path in configs:
            check_report(path, self.root)
            data = json.loads(path.read_text(encoding="utf8"))
            report = self.root / data["output"]["report"]
            page = report.read_text(encoding="utf8")
            self.assertEqual(list(report.parent.glob("*.md")), [report])
            record = json.loads((report.parent / "run.json").read_text(encoding="utf8"))
            self.assertNotIn("technical_markdown", record)
            if "联调" in path.name:
                self.assertEqual(page.count("!["), 2 * len(record["samples"]))
                self.assertIn("直通结果", page)
                self.assertEqual(record["samples"][0]["composition_rmse"], 0)
            else:
                self.assertIn("cumulative_explained_variance_ratio", record["samples"][0])

    def test_published_report_can_be_checked_without_writing(self):
        from AlgorithmLibrary.Common.archive import check_report
        source = self.make_image("check", (16, 17), seed=1)
        with patch("sys.argv", ["run.py", "--image", str(source)]):
            ipi_run.main()
        cfg = self.root / "实验管理" / "IPI_EXP_0001.yaml"
        report = self.root / self.read_config("EXP_0001")["output"]["report"]
        shutil.copytree(TEMPLATE_DIR, self.root / "输出与评价" / "报告模板", dirs_exist_ok=True)
        check_report(cfg, self.root)
        edited = report.read_bytes() + b"extra"
        report.write_bytes(edited)
        with self.assertRaisesRegex(ValueError, "不一致"):
            check_report(cfg, self.root)
        self.assertEqual(report.read_bytes(), edited)

    def test_quick_report_keeps_whole_group_in_order_and_queryable(self):
        images = [self.make_image(f"set{i}", (14, 15), seed=i) for i in range(10)]
        with patch("sys.argv", ["run.py", "--image", *map(str, images)]):
            ipi_run.main()
        config = self.read_config("EXP_0001")
        report = self.root / config["output"]["report"]
        folder = report.parent
        paths = [report, folder / "run.json", self.root / "实验管理" / "IPI_EXP_0001.yaml"]
        before = [p.read_bytes() for p in paths]
        main = report.read_text(encoding="utf8").split("<details>")[0]
        gallery = main.split("## 二、图像结果")[1]
        self.assertIn("<details open>", gallery)
        self.assertIn("10 张，按输入顺序", gallery)
        self.assertEqual([line[2:5] for line in gallery.splitlines() if line.startswith("| 0")],
                         [f"{i:03d}" for i in range(1, 11)])
        for i in range(1, 11):
            self.assertIn(f"样本_{i:03d}/", unquote(gallery))
        self.assertIn("样本_010/", report.read_text(encoding="utf8"))
        self.assertEqual(report_style(config["reader_report"]), "A")
        with patch.object(ipi_run, "decompose_image", side_effect=AssertionError("query ran solver")):
            found = _read_config(report, self.root)
            self.assertEqual(query_data(found, self.root)["sample_ids"][-1], "010")
            sample = query_data(found, self.root, "010")
            self.assertEqual(sample["input"]["sample_id"], "010")
            self.assertTrue((self.root / sample["files"]["target_response"]).is_file())
            value = query_data(found, self.root, "010", "record.apg_trace.0")
            self.assertEqual(value, json.loads(before[1])["samples"][9]["apg_trace"][0])
            with self.assertRaisesRegex(ValueError, "未找到字段"):
                query_data(found, self.root, field="unknown")
            with self.assertRaisesRegex(ValueError, "未找到样本"):
                query_data(found, self.root, "099")
        self.assertEqual(before, [p.read_bytes() for p in paths])

    def test_unified_report_links_facts_and_separates_guesses(self):
        samples = [{"sample_id": sid, "name": "同名输入"} for sid in ("001", "035")]
        for item in samples:
            sid = item["sample_id"]
            folder = self.root / f"样本_{sid}"
            folder.mkdir()
            (folder / f"{sid}_原始输入.png").touch()
            (folder / f"{sid}_目标分量.png").touch()
        content = {"kind": "quick"}
        config = {"experiment_id": "EXP_0001", "purpose": "只观察分量", "inputs": {"samples": samples},
                  "output": {}, "reader_report": content}
        def page():
            return unquote(render_report(self.root, config, Path("test.yaml"), TEMPLATE_DIR))
        quick = page()
        self.assertNotIn("## 三、实验发现", quick)
        self.assertNotIn("猜测", quick)
        self.assertIn("<details open>", quick)
        content["findings"] = [{"sample_id": "035", "fact": "目标附近有正响应。", "guess": "可能来自背景。"}]
        content["analysis"] = "检查035号和样本 001。"
        report = page()
        self.assertEqual([l for l in report.splitlines() if l.startswith("## ")],
                         ["## 一、实验结果", "## 二、图像结果", "## 三、实验发现", "## 四、实验档案"])
        facts, archive = report.split("## 三、实验发现")[1].split("## 四、实验档案")
        self.assertIn("猜测（未经验证）", facts)
        row = next(l for l in facts.splitlines() if "目标附近" in l)
        self.assertIn("[035](<样本_035/035_原始输入.png>)", row)
        self.assertIn("035_目标分量.png", row)
        self.assertNotIn("001_", row)
        self.assertTrue(row.endswith("| 可能来自背景。 |"))
        self.assertIn("检查[035](<样本_035/035_原始输入.png>)号和样本 [001]", facts)
        self.assertEqual(len(archive.strip().splitlines()), 1)
        self.assertNotIn("run.json", archive)
        content["findings"][0]["sample_id"] = "999"
        with self.assertRaisesRegex(ValueError, "未知样本"):
            page()

    def test_long_sheet_folds_without_cutting_summary_or_samples(self):
        samples = [{"sample_id": f"{n:03d}", "name": f"样本 {n}"} for n in range(1, 51)]
        for item in samples:
            folder = self.root / f"样本_{item['sample_id']}"
            folder.mkdir()
            (folder / "图_原始输入.png").touch()
        summary = "本批次的统计仅覆盖已标注样本。" * 8 + "其余样本未评。"
        config = {"experiment_id": "EXP_0001", "purpose": "图像预览", "inputs": {"samples": samples},
                  "output": {}, "reader_report": {"summary": summary, "confirmed": summary}}
        page = render_report(self.root, config, Path("test.yaml"), TEMPLATE_DIR)
        front = page.split("<details>")[0]
        self.assertIn(summary, front)
        self.assertNotIn("![", front)
        self.assertIn("整组原图和处理结果（50 张", page)
        self.assertEqual(page.count("!["), len(samples))
        self.assertIn("样本_050/", unquote(page))

    def test_comparison_keeps_folded_sheet_and_extra_responses(self):
        ids = [f"{i:03d}" for i in range(1, 21)]
        outputs = {}
        for sid in ids:
            folder = self.root / f"样本_{sid}"
            responses = folder / "最终目标响应图"
            responses.mkdir(parents=True)
            (folder / f"{sid}_原始输入.png").touch()
            outputs[sid] = {}
            for key in ("left", "right", "extra"):
                (responses / f"{sid}_{key}_预览.png").touch()
                outputs[sid][key + "_response"] = f"{sid}_{key}.tif"
        points = {}
        for role in ("left", "right", "extra"):
            rows = {sid: {"tp": int(sid == "020" and role == "right"), "fp": 0} for sid in ids}
            hits = sum(r["tp"] for r in rows.values())
            points[role] = {"tp": hits, "fn": 20 - hits, "fp": 0, "fppi": 0, "k": 1, "samples": rows}
        record = {"evaluation": {"fixed_points": points, "included_samples": ids}}
        (self.root / "run.json").write_text(json.dumps(record), encoding="utf8")
        config = {"experiment_id": "EXP_0001", "purpose": "对照", "output": {"samples": outputs},
                  "inputs": {"samples": [{"sample_id": sid} for sid in ids]},
                  "reader_report": {"kind": "comparison", "focus_roles": ["left", "right"],
                                    "summary": "对照结果", "confirmed": "全组结果"}}
        page = unquote(render_report(self.root, config, Path("test.yaml"), TEMPLATE_DIR))
        sheet, front = page.split("## 三、实验发现")
        sheet = sheet.split("## 二、图像结果")[1]
        self.assertIn("20 张可比图中有 1 张", front)
        self.assertEqual(front.count("!["), 3)
        self.assertTrue(sheet.strip().startswith("<details>"))
        primary, rest = sheet.split("</details>", 1)
        self.assertEqual(primary.count("!["), 60)
        for sid in ids:
            self.assertIn(f"{sid}_原始输入.png", primary)
            self.assertIn(f"{sid}_left_预览.png", primary)
            self.assertIn(f"{sid}_right_预览.png", primary)
            self.assertIn(f"{sid}_extra_预览.png", rest)

    def test_component_finding_pairs_same_scene_and_location(self):
        from .run_pca_components import component_finding

        def sample(scene, branch, scores):
            return {"pca_sample_id": scene, "branch": branch, "roi_results": [
                {"bounds_xyxy": [x, 0, x + 1, 1], "scr_out": score} for x, score in scores]}

        text = component_finding([
            sample("a", "OC", [(1, 2), (2, 3), (3, None)]),
            sample("b", "PC", [(1, 4)]), sample("b", "OC", [(1, 1)]),
            sample("a", "PC", [(2, 3), (1, 1), (3, 0)]),
        ])
        self.assertIn("3 个可比标注框", text)
        self.assertIn("OC 较高 1 个，PC 较高 1 个，相同 1 个，另有 1 个框无法比较", text)

    def test_examples_cover_both_directions_and_keep_budgets_separate(self):
        samples = [{"sample_id": f"{n:03d}"} for n in range(1, 11)]
        ids = [s["sample_id"] for s in samples]
        group = {"included_samples": ids[:-1]}

        def point(changes):
            rows = {sid: {"tp": 2, "fp": 3} for sid in ids}
            for sid, (tp, fp) in changes.items():
                rows[sid] = {"tp": tp, "fp": fp}
            return {"samples": rows}

        same = point({})
        changed = point({"001": (3, 3), "002": (3, 3), "003": (0, 3), "004": (2, 0),
                         "005": (2, 5), "010": (9, 9)})
        other = point({"009": (4, 0), "001": (3, 3)})
        del other["samples"]["008"]
        points = {"before": [same, same], "after": [changed, other]}
        examples, caption, all_rows, _ = _comparison_examples(samples, points, group, {}, False)
        self.assertEqual(set(examples), {"001", "003", "004", "005", "009"})
        self.assertIn("命中增加最多", examples["001"])
        self.assertIn("命中减少最多", examples["003"])
        self.assertIn("虚警减少最多", examples["004"])
        self.assertIn("虚警增加最多", examples["005"])
        self.assertIn("命中增加最多、虚警减少最多", examples["009"])
        self.assertIn("8/9 张可逐图对照", caption)
        self.assertIn("[002]", all_rows)
        self.assertNotIn("[010]", all_rows)
        self.assertIn("每图虚警 ≤ 0.5", examples["001"])
        self.assertNotIn("每图虚警 ≤ 0.5", examples["009"])
        points = {"before": [same, None], "after": [same, other]}
        examples, caption, _, _ = _comparison_examples(samples, points, group, {}, False)
        self.assertFalse(examples)
        self.assertIn("位置可能不同", caption)
        self.assertIn("缺少共同工作点", caption)

    def test_comparison_orders_fixed_evidence_and_selects_actual_difference(self):
        for kind in ("comparison", "ablation", "parameter"):
            self.assertEqual(report_style({"kind": kind}), "B")
        self.assertEqual(report_style({"kind": "ablation", "style": "A"}), "A")
        self.assertEqual(report_style({}), "A")
        images = [self.make_image(f"group{i}", (14, 15), seed=i) for i in range(4)]
        with patch("sys.argv", ["run.py", "--image", *map(str, images)]):
            ipi_run.main()
        c = self.read_config("EXP_0001")
        folder = self.root / c["output"]["directory"]
        c["reader_report"] = {"kind": "ablation", "summary": "甲。乙。丙。丁。", "confirmed": "完整证据。",
                              "labels": {"left": "原始", "right": "改进"}, "analysis": "样本 004 增加一次命中。",
                              "comparison": "相同 ROI 的比较。" * 12 + "有效区保持不变。",
                              "warnings": ["缺标注。", "有效区受限。", "部分结果未评。", "缺标注。"]}
        record = json.loads((folder / "run.json").read_text(encoding="utf8"))
        points = {}
        for i, name in enumerate(("left", "right")):
            points[name] = {"tp": i, "fn": 1-i, "k": 4.25, "fppi": 0.75, "fp": 3,
                            "samples": {"001": {"tp": 0, "fp": 3}, "004": {"tp": i, "fp": 0}}}
        record["evaluation"] = {"fixed_points": points, "included_samples": ["001", "004"]}
        (folder / "run.json").write_text(json.dumps(record), encoding="utf8")
        page = render_report(folder, c, Path("test.yaml"), TEMPLATE_DIR)
        front, images = page.split("## 二、图像结果")
        sheet, highlights = images.split("## 三、实验发现")
        self.assertIn("> **虚警数持平，多检出 1 个目标。**", front)
        self.assertIn("命中增加最多", highlights)
        self.assertIn("有效区保持不变。", front)
        self.assertIn("部分结果未评。", front)
        self.assertEqual(front.count("缺标注。"), 1)
        self.assertIn("- 样本 [004](<样本_004/", unquote(highlights))
        self.assertIn("甲。乙。丙。丁。", page)
        self.assertIn("[001](<样本_001/>) | 命中 0 → 0，虚警 3 → 3", page)
        self.assertIn("100%（1/1） | 0.75 | 4.25 | ≤1", page)
        self.assertIn("| 评价指标 | 原始 | 改进 | 变化 |", front)
        self.assertIn("[004](<样本_004/", unquote(highlights))
        self.assertIn("<details open>", sheet)
        self.assertIn("2 张可比图中有 1 张", highlights)
        self.assertNotIn("| 001 ·", highlights)
        self.assertEqual([line[2:5] for line in sheet.splitlines() if line.startswith("| 0")],
                         ["001", "002", "003", "004"])
        points["right"] = points["left"]
        (folder / "run.json").write_text(json.dumps(record), encoding="utf8")
        tied = render_report(folder, c, Path("test.yaml"), TEMPLATE_DIR)
        self.assertIn("命中数和虚警数相同", tied)
        self.assertNotIn("命中增加最多", tied)
        self.assertIn("整组原图和处理结果（4 张", tied)
        self.assertIn("| 004 ·", tied)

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
