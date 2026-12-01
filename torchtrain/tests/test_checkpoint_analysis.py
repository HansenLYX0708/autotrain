"""Run with each framework's interpreter; no production data is touched.

CHECKPOINT_TEST_FRAMEWORK=PaddleDetection selects Paddle; default is TorchDet.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "checkpoint_analysis.py"
loader = importlib.util.spec_from_file_location("checkpoint_analysis", SCRIPT)
analysis = importlib.util.module_from_spec(loader)
loader.loader.exec_module(analysis)
FRAMEWORK = os.environ.get("CHECKPOINT_TEST_FRAMEWORK", "TorchDet")


class CheckpointAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        arrays = {
            "backbone.conv.weight": np.arange(24, dtype=np.float32).reshape(2, 3, 2, 2),
            "backbone.bn.running_mean": np.ones(2, dtype=np.float32),
            "backbone.bn.running_var": np.ones(2, dtype=np.float32),
            "backbone.fpn.conv.weight": np.ones((2, 2, 1, 1), dtype=np.float32),
            "roi_heads.box_predictor.weight": np.ones((2, 2), dtype=np.float32),
        }
        if FRAMEWORK == "TorchDet":
            import torch
            self.source = self.root / "model.pt"
            torch.save({"state_dict": {k: torch.tensor(v) for k, v in arrays.items()},
                        "architecture": "fixture", "epoch": 7}, self.source)
        else:
            import paddle
            self.source = self.root / "model.pdparams"
            paddle.save(arrays, str(self.source))
        self.original_hash = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.weights = analysis.Weights(str(self.source), FRAMEWORK)

    def tearDown(self):
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), self.original_hash)
        self.temporary.cleanup()

    def test_module_assignment_prioritizes_fpn_over_backbone(self):
        report = analysis.inspect(self.weights)
        groups = {layer["name"]: layer["group"] for layer in report["layers"]}
        self.assertEqual(groups["backbone.fpn.conv.weight"], "neck")
        self.assertEqual(groups["roi_heads.box_predictor.weight"], "head")
        self.assertEqual(analysis.group_for("unknown.weight"), "other")

    def test_group_ablation_leaves_bn_buffers_alone(self):
        changed = self.weights.changed_arrays({"group": "backbone"}, 0)
        self.assertEqual(list(changed), ["backbone.conv.weight"])
        self.assertFalse(changed["backbone.conv.weight"].any())
        self.assertTrue(self.weights.arrays["backbone.conv.weight"].any())

    def test_kernel_edit_changes_only_selected_slice_and_preserves_envelope(self):
        target = {"layer": "backbone.conv.weight", "outputChannel": 1, "inputChannel": 2}
        changes = self.weights.changed_arrays(target, 0)
        output = self.root / ("candidate" + self.source.suffix)
        self.weights.save(str(output), changes)
        candidate = analysis.Weights(str(output), FRAMEWORK)
        expected = self.weights.arrays[target["layer"]].copy()
        expected[1, 2] = 0
        np.testing.assert_array_equal(candidate.arrays[target["layer"]], expected)
        for name in self.weights.arrays:
            if name != target["layer"]:
                np.testing.assert_array_equal(candidate.arrays[name], self.weights.arrays[name])
        if FRAMEWORK == "TorchDet":
            self.assertEqual(candidate.payload["architecture"], "fixture")
            self.assertEqual(candidate.payload["epoch"], 7)
        np.testing.assert_array_equal(
            analysis.numpy_value(self.weights.state[target["layer"]]), self.weights.arrays[target["layer"]])

    def test_kernel_bounds_and_invalid_targets_fail(self):
        for target in [
            {"layer": "backbone.conv.weight", "outputChannel": -1},
            {"layer": "backbone.conv.weight", "outputChannel": 2},
            {"layer": "backbone.conv.weight", "inputChannel": 0},
            {"group": "backbone", "outputChannel": 0},
            {"group": "backbone", "layer": "backbone.conv.weight"},
            {"layer": "not-a-weight"},
        ]:
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.weights.changed_arrays(target, 0)
        for factor in (-1, float("nan"), float("inf"), 3):
            with self.assertRaises(ValueError):
                self.weights.changed_arrays({"group": "backbone"}, factor)

    def test_nonfinite_report_is_json_serializable_and_counts_zeros(self):
        result = analysis.stats(np.array([0.0, 2.0, np.nan, np.inf]))
        self.assertEqual(result["nonFinite"], 2)
        self.assertEqual(result["zeroFraction"], .25)
        self.assertEqual(result["mean"], 1)
        json.dumps(result, allow_nan=False)

    def test_each_search_trial_starts_from_original_and_saves_best(self):
        seen = []

        class FakeEvaluator:
            def __init__(self, spec, weights):
                self.count = 3

            def evaluate(self, changes):
                seen.append(changes)
                # Best is the FIRST candidate, not the last.
                return [[.4, .5, .3], [.6, .7, .5], [.3, .4, .2]][len(seen) - 1]

        spec = dict(framework=FRAMEWORK, action="optimize", target={"group": "backbone"},
                    factors=[.5, 1.5], snapshot=str(self.source), runDir=str(self.root))
        with patch.object(analysis, "Evaluator", FakeEvaluator):
            result = analysis.experiment(spec, self.weights)
        self.assertEqual(seen[0], {})
        np.testing.assert_array_equal(seen[2]["backbone.conv.weight"],
                                      self.weights.arrays["backbone.conv.weight"] * 1.5)
        saved = analysis.Weights(result["candidatePath"], FRAMEWORK)
        np.testing.assert_array_equal(saved.arrays["backbone.conv.weight"],
                                      self.weights.arrays["backbone.conv.weight"] * .5)
        self.assertAlmostEqual(result["bestDeltaMap"], .2)

    def test_search_without_improvement_saves_nothing(self):
        class FakeEvaluator:
            def __init__(self, spec, weights):
                self.count = 3

            def evaluate(self, changes):
                return [.4, .5, .3]

        spec = dict(framework=FRAMEWORK, action="optimize", target={"group": "backbone"},
                    factors=[.5], snapshot=str(self.source), runDir=str(self.root))
        with patch.object(analysis, "Evaluator", FakeEvaluator):
            result = analysis.experiment(spec, self.weights)
        self.assertIsNone(result["candidatePath"])
        self.assertFalse(list(self.root.glob("candidate.*")))

    def test_empty_predictions_are_zero_map_with_ground_truth(self):
        anno = self.root / "coco.json"
        anno.write_text(json.dumps({
            "images": [{"id": 1, "width": 32, "height": 32, "file_name": "1.png"}],
            "categories": [{"id": 1, "name": "defect"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                             "bbox": [0, 0, 16, 16], "area": 256, "iscrowd": 0}],
        }), encoding="utf-8")
        try:
            import pycocotools  # noqa: F401
        except ImportError:
            self.skipTest("pycocotools not installed")
        result = analysis.empty_coco_stats(str(anno), {1})
        self.assertEqual(result[0], 0)

    def test_full_inspection_runner_deletes_snapshot_and_records_hash(self):
        run_dir = self.root / "run"
        run_dir.mkdir()
        analysis.run(dict(framework=FRAMEWORK, checkpoint=str(self.source),
                          runDir=str(run_dir), action="inspect"))
        report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["sourceSha256"], self.original_hash)
        self.assertEqual(len(report["layers"]), 5)
        self.assertFalse(list(run_dir.glob("source.*")))

    @unittest.skipUnless(FRAMEWORK == "TorchDet", "Taylor uses torch autograd")
    def test_taylor_uses_absolute_gate_sum_per_sample_and_preserves_buffers(self):
        import torch
        from torch import nn

        class TinyDetector(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Module()
                self.backbone.conv = nn.Conv2d(3, 2, 2, bias=False)
                self.backbone.bn = nn.BatchNorm2d(2)
                self.unused = nn.Linear(2, 2, bias=False)

            def forward(self, images, targets):
                assert self.training and not self.backbone.bn.training
                output = self.backbone.bn(self.backbone.conv(images[0].unsqueeze(0)))
                return {"loss": output.sum() * targets[0]["sign"]}

        detector = TinyDetector()
        detector.backbone.conv.weight.data.copy_(torch.tensor(self.weights.arrays["backbone.conv.weight"]))
        original = {key: value.clone() for key, value in detector.state_dict().items()}
        self.weights.arrays["unused.weight"] = np.ones((2, 2), dtype=np.float32)

        class FakeEvaluator:
            def __init__(self, spec, weights):
                self.model = detector
                self.original = original
                self.count = 2
                self.device = torch.device("cpu")
                self.dataset = [(torch.ones(3, 2, 2), {"image_id": torch.tensor(i), "sign": torch.tensor(sign)})
                                for i, sign in enumerate((1.0, -1.0))]

        with patch.object(analysis, "Evaluator", FakeEvaluator):
            report = analysis.taylor_sensitivity(
                dict(framework="TorchDet", calibrationSamples=2), self.weights)["sensitivity"]
        layers = {item["name"]: item for item in report["layers"]}
        expected = float(self.weights.arrays["backbone.conv.weight"].sum()) / np.sqrt(1 + detector.backbone.bn.eps)
        self.assertAlmostEqual(layers["backbone.conv.weight"]["score"], expected, places=4)
        self.assertIsNone(layers["unused.weight"]["score"])
        self.assertEqual(layers["unused.weight"]["channels"], [])
        self.assertEqual(set(report["imageIds"]), {0, 1})
        for name, value in detector.state_dict().items():
            self.assertTrue(torch.equal(value, original[name]), name)

    @unittest.skipUnless(os.environ.get("CHECKPOINT_TEST_INTEGRATION") == "1",
                         "Set CHECKPOINT_TEST_INTEGRATION=1 for real detector evaluation")
    def test_real_detector_evaluation_on_synthetic_coco(self):
        from PIL import Image
        Image.new("RGB", (64, 64), (127, 127, 127)).save(self.root / "image.png")
        (self.root / "annotations.json").write_text(json.dumps({
            "images": [{"id": 1, "width": 64, "height": 64, "file_name": "image.png"},
                       {"id": 2, "width": 64, "height": 64, "file_name": "image.png"}],
            "categories": [{"id": 1, "name": "defect"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                             "bbox": [16, 16, 20, 20], "area": 400, "iscrowd": 0}],
        }), encoding="utf-8")
        config_path = self.root / "config.yml"
        real_source = self.root / ("detector" + self.source.suffix)
        if FRAMEWORK == "TorchDet":
            import torch
            import yaml
            work_dir = SCRIPT.parent.parent / "torchtrain"
            sys.path.insert(0, str(work_dir))
            from torchtrain.det.models import build_model
            cfg = {
                "architecture": "SSD", "SSD": {"backbone": "MobileNetV3-Large"},
                "num_classes": 1, "metric": "COCO", "pretrain_weights": "", "use_gpu": False,
                "EvalDataset": {"dataset_dir": str(self.root), "image_dir": ".",
                                "anno_path": "annotations.json", "allow_empty": True},
                "EvalReader": {"sample_transforms": []},
            }
            config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            model, meta = build_model(cfg, 1)
            torch.save(dict(state_dict=model.state_dict(), **meta), real_source)
        else:
            import paddle
            work_dir = Path(os.environ["CHECKPOINT_TEST_PD_ROOT"])
            sys.path.insert(0, str(work_dir))
            from ppdet.core.workspace import load_config, create
            base = (work_dir / "configs/ppyoloe/ppyoloe_crn_s_300e_coco.yml").as_posix()
            config_path.write_text(
                "_BASE_: ['%s']\nnum_classes: 1\npretrain_weights: ''\nnorm_type: bn\n"
                "worker_num: 0\nuse_gpu: false\neval_size: [64, 64]\n"
                "EvalDataset:\n  name: COCODataSet\n  dataset_dir: '%s'\n"
                "  image_dir: .\n  anno_path: annotations.json\n  allow_empty: true\n"
                "EvalReader:\n  batch_size: 1\n  sample_transforms:\n"
                "    - Decode: {}\n    - Resize: {target_size: [64, 64], keep_ratio: false}\n"
                "    - NormalizeImage: {is_scale: true}\n    - Permute: {}\n"
                % (base, self.root.as_posix()), encoding="utf-8")
            cfg = load_config(str(config_path))
            paddle.set_device("cpu")
            model = create(cfg.architecture)
            paddle.save(model.state_dict(), str(real_source))
        del model
        run_dir = self.root / "integration"
        run_dir.mkdir()
        spec = dict(framework=FRAMEWORK, checkpoint=str(real_source), action="ablate",
                    moduleSweep=True, targets=[{"group": group} for group in ("backbone", "neck", "head")],
                    device="cpu", config=str(config_path), workDir=str(work_dir), runDir=str(run_dir))
        spec_path = self.root / "spec.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        before = hashlib.sha256(real_source.read_bytes()).hexdigest()
        result = subprocess.run([sys.executable, str(SCRIPT), "--spec", str(spec_path)],
                                cwd=str(work_dir), capture_output=True, encoding="utf-8",
                                env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"),
                                timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-5000:])
        report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["trials"])
        self.assertEqual(len(report["baseline"]), 12)
        self.assertIn("2 images", report["evaluation"])
        if FRAMEWORK == "TorchDet":
            spec.update(action="taylor", moduleSweep=False, calibrationSamples=2)
            spec_path.write_text(json.dumps(spec), encoding="utf-8")
            result = subprocess.run([sys.executable, str(SCRIPT), "--spec", str(spec_path)],
                                    cwd=str(work_dir), capture_output=True, encoding="utf-8",
                                    env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"),
                                    timeout=180)
            self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-5000:])
            sensitivity = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))["sensitivity"]
            self.assertEqual(sensitivity["samples"], 2)
            self.assertTrue(any((layer["score"] or 0) > 0 for layer in sensitivity["layers"]))
        self.assertEqual(hashlib.sha256(real_source.read_bytes()).hexdigest(), before)


if __name__ == "__main__":
    unittest.main()
