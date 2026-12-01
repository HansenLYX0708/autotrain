"""Checkpoint inspection and measured weight interventions for detection.

No model downloads, training, or source checkpoint writes. A zeroed parameter
slice is a weight intervention, NOT a removed activation or structural pruning.
Run in the job's own PaddleDetection / torchtrain Python environment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys

import numpy as np


def write_json(path, value):
    temporary = str(path) + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False)
    os.replace(temporary, path)


def group_for(name):
    """Conservative name heuristic; unknown names stay unclassified."""
    lower = name.lower()
    if re.search(r"(^|\.)(neck|fpn|pan|panet|bifpn)(\.|_)", lower):
        return "neck"
    if re.search(r"(^|\.)(head|yolo_head|bbox_head|detr_head|roi_heads|rpn|"
                 r"box_predictor|classifier|fc)(\.|_)", lower):
        return "head"
    if re.search(r"(^|\.)(backbone|body)(\.|_)", lower):
        return "backbone"
    return "other"


def stats(array):
    values = np.asarray(array, dtype=np.float64).reshape(-1)
    finite = values[np.isfinite(values)]
    return {
        "count": int(values.size),
        "mean": float(finite.mean()) if finite.size else None,
        "std": float(finite.std()) if finite.size else None,
        "rms": float(np.sqrt(np.mean(finite ** 2))) if finite.size else None,
        "zeroFraction": float(np.count_nonzero(values == 0) / max(1, values.size)),
        "nonFinite": int(values.size - finite.size),
    }


def numpy_value(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        # numpy does not understand torch bfloat16.
        if str(value.dtype) == "torch.bfloat16":
            value = value.float()
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value)


class Weights:
    def __init__(self, filename, framework):
        self.framework = framework
        if framework == "PaddleDetection":
            import paddle
            paddle.set_device("cpu")
            self.payload = paddle.load(filename)
            self.state = self.payload
        elif framework == "TorchDet":
            import torch
            # Never retry an object checkpoint with unrestricted pickle loading.
            self.payload = torch.load(filename, map_location="cpu", weights_only=True)
            self.state = self.payload.get("state_dict", self.payload)
        else:
            raise ValueError("Supported frameworks: PaddleDetection, TorchDet")
        if not isinstance(self.state, dict) or not self.state:
            raise ValueError("Checkpoint must contain a non-empty state dictionary")
        self.arrays = {}
        for name, value in self.state.items():
            if hasattr(value, "shape") and (hasattr(value, "numpy") or isinstance(value, np.ndarray)):
                arr = numpy_value(value)
                if np.issubdtype(arr.dtype, np.floating):
                    self.arrays[name] = arr.copy()
        if not self.arrays:
            raise ValueError("No floating point weights found")

    def selected(self, target):
        group, layer = target.get("group"), target.get("layer")
        if bool(group) == bool(layer):
            raise ValueError("Choose exactly one module group or tensor")
        if group and group not in ("backbone", "neck", "head"):
            raise ValueError("Unknown module group")
        names = [name for name in self.arrays
                 if (name == layer if layer else group_for(name) == group)]
        # Groups change learned matrix/kernel weights only; BN buffers and biases
        # must not be zeroed (zeroing running variance would confound the test).
        if group:
            names = [name for name in names if self.arrays[name].ndim >= 2]
        if not names:
            raise ValueError("Target contains no supported weights")
        out, inp = target.get("outputChannel"), target.get("inputChannel")
        if inp is not None and out is None:
            raise ValueError("inputChannel requires outputChannel")
        if out is not None:
            if not layer or self.arrays[layer].ndim != 4:
                raise ValueError("Channel selection requires a 4D convolution tensor")
            shape = self.arrays[layer].shape
            for index, size in ((out, shape[0]), (inp, shape[1])):
                if index is not None and (type(index) is not int or index < 0 or index >= size):
                    raise ValueError("Channel index out of range")
        return names

    def changed_arrays(self, target, factor):
        if not math.isfinite(factor) or factor < 0 or factor > 2:
            raise ValueError("Weight scale must be in [0, 2]")
        result = {}
        for name in self.selected(target):
            arr = self.arrays[name].copy()
            out, inp = target.get("outputChannel"), target.get("inputChannel")
            if out is None:
                arr *= factor
            elif inp is None:
                arr[out] *= factor
            else:
                arr[out, inp] *= factor
            if not np.isfinite(arr).all():
                raise ValueError("Non-finite weights in intervention")
            result[name] = arr
        return result

    def tensor(self, name, arr):
        original = self.state[name]
        if isinstance(original, np.ndarray):
            return arr.astype(original.dtype)
        if self.framework == "TorchDet":
            import torch
            return torch.as_tensor(arr).to(dtype=original.dtype)
        import paddle
        return paddle.to_tensor(arr, dtype=original.dtype, place=paddle.CPUPlace())

    def save(self, filename, changes):
        originals = {name: self.state[name] for name in changes}
        try:
            for name, arr in changes.items():
                self.state[name] = self.tensor(name, arr)
            if self.framework == "TorchDet":
                import torch
                torch.save(self.payload, filename)
            else:
                import paddle
                paddle.save(self.payload, filename)
        finally:
            self.state.update(originals)


def inspect(weights):
    layers, groups = [], {}
    for name, arr in weights.arrays.items():
        group = group_for(name)
        layers.append(dict(name=name, group=group, shape=list(arr.shape),
                           convolution=arr.ndim == 4 and name.endswith("weight"),
                           **stats(arr)))
        aggregate = groups.setdefault(group, dict(name=group, parameters=0, tensors=0))
        aggregate["parameters"] += int(arr.size)
        aggregate["tensors"] += 1
    return {"layers": layers, "groups": list(groups.values())}


def kernel(weights, target):
    weights.selected(target)
    name = target.get("layer")
    if not name or weights.arrays[name].ndim != 4:
        raise ValueError("Choose a 4D convolution weight")
    arr = weights.arrays[name]
    out, inp = target.get("outputChannel", 0), target.get("inputChannel", 0)
    if out >= arr.shape[0] or inp >= arr.shape[1]:
        raise ValueError("Channel index out of range")
    return {"kernel": {
        "layer": name, "shape": list(arr.shape), "outputChannel": out, "inputChannel": inp,
        "values": [[float(v) if np.isfinite(v) else None for v in row] for row in arr[out, inp]],
        "filters": [dict(channel=i, **stats(row)) for i, row in enumerate(arr)],
    }}


def seed(framework):
    random.seed(2026)
    np.random.seed(2026)
    if framework == "TorchDet":
        import torch
        torch.manual_seed(2026)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        import paddle
        paddle.seed(2026)


def empty_coco_stats(annotation_file, image_ids):
    """COCO.loadRes([]) crashes; an empty detection COCO is still evaluable."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ground_truth = COCO(annotation_file)
    predictions = COCO()
    predictions.dataset = {
        "images": ground_truth.dataset["images"],
        "categories": ground_truth.dataset["categories"],
        "annotations": [],
    }
    predictions.createIndex()
    evaluator = COCOeval(ground_truth, predictions, "bbox")
    evaluator.params.imgIds = sorted(image_ids)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return evaluator.stats


class Evaluator:
    """Rebuild once, restore the full original state before every intervention."""
    def __init__(self, spec, weights):
        self.framework = spec["framework"]
        self.weights = weights
        sys.path.insert(0, spec["workDir"])
        seed(self.framework)
        if self.framework == "TorchDet":
            from types import SimpleNamespace
            from torchtrain import config
            from torchtrain.det import trainer
            cfg = config.load_config(spec["config"])
            if str(cfg.get("metric", "COCO")).upper() != "COCO":
                raise ValueError("Experiments require COCO bounding-box validation")
            if not isinstance(cfg.get("EvalDataset"), dict):
                raise ValueError("An explicit EvalDataset is required (no training-set fallback)")
            cfg["EvalDataset"]["allow_empty"] = True
            args = SimpleNamespace(cpu=spec.get("device") == "cpu", num_workers=0)
            self.model, _, self.data, self.dataset, self.device = trainer.load_model_for_inference(
                cfg, args, spec["snapshot"], need_dataset=True)
            self.original = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            self.count = len(self.dataset)
        else:
            import paddle
            from ppdet.core.workspace import load_config, merge_config
            from ppdet.engine import Trainer
            cfg = load_config(spec["config"])
            if cfg.get("metric") != "COCO":
                raise ValueError("Experiments require metric: COCO")
            merge_config({"use_gpu": spec.get("device") != "cpu", "worker_num": 0,
                          "EvalDataset.allow_empty": True,
                          "output_eval": spec["runDir"], "save_prediction_only": False})
            for key in ("use_npu", "use_xpu", "use_mlu", "use_gcu"):
                cfg[key] = False
            cfg["EvalDataset"]["allow_empty"] = True
            dataset_config = cfg["EvalDataset"]
            annotation_file = Path(dataset_config.get("dataset_dir", "")) / dataset_config.get("anno_path", "")
            if not annotation_file.is_file():
                raise ValueError("Validation annotations do not exist: " + str(annotation_file))
            paddle.set_device("cpu" if spec.get("device") == "cpu" else "gpu:0")
            self.trainer = Trainer(cfg, mode="eval")
            self.model = self.trainer.model
            model_state = self.model.state_dict()
            missing = [k for k, v in model_state.items() if k not in weights.state
                       or list(v.shape) != list(weights.state[k].shape)]
            if missing:
                raise ValueError("Checkpoint/config mismatch: " + ", ".join(missing[:5]))
            self.model.set_state_dict(weights.state)
            self.original = {k: v.clone() for k, v in self.model.state_dict().items()}
            self.count = len(self.trainer.dataset)
        if not self.count:
            raise ValueError("Validation dataset is empty")
        print("Validation images: %d; fixed seed: 2026" % self.count, flush=True)

    def evaluate(self, changes):
        seed(self.framework)
        state = dict(self.original)
        for name, arr in changes.items():
            if name not in state:
                raise ValueError("Target is not present in the evaluated model: " + name)
            state[name] = self.weights.tensor(name, arr)
        if self.framework == "TorchDet":
            from torchtrain.det import trainer
            self.model.load_state_dict(state, strict=True)
            result = trainer.evaluate(self.model, self.dataset, self.data, self.device,
                                      num_workers=0, print_detail=True)
            values = result["stats"]
        else:
            import paddle
            self.model.set_state_dict(state)
            self.model.eval()
            for metric in self.trainer._metrics:
                metric.reset()
            image_ids = set()
            with paddle.no_grad():
                for index, batch in enumerate(self.trainer.loader):
                    inputs = batch[0] if isinstance(batch, (list, tuple)) else batch
                    image_ids.update(int(i) for i in numpy_value(inputs["im_id"]).reshape(-1))
                    output = self.model(batch)
                    for metric in self.trainer._metrics:
                        metric.update(batch, output)
                    if index % 25 == 0:
                        print("Eval batch: %d" % index, flush=True)
            values = None
            for metric in self.trainer._metrics:
                metric.accumulate()
                results = metric.get_results()
                if "bbox" in results:
                    values = results["bbox"]
                elif hasattr(metric, "anno_file") and getattr(metric, "results", {}).get("bbox") == []:
                    values = empty_coco_stats(metric.anno_file, image_ids)
            if values is None:
                raise ValueError("COCO evaluator returned no bbox metrics")
        values = [float(v) for v in values]
        if len(values) < 3 or not all(math.isfinite(v) for v in values) or values[0] < 0:
            raise ValueError("Validation has no valid mAP (check labelled objects/categories)")
        return values


def experiment(spec, weights):
    if any(not np.isfinite(arr).all() for arr in weights.arrays.values()):
        raise ValueError("Repair non-finite weights before running an experiment")
    targets = spec.get("targets") or [spec["target"]]
    if spec.get("moduleSweep"):
        targets = [target for target in targets if any(
            group_for(name) == target["group"] and arr.ndim >= 2 for name, arr in weights.arrays.items())]
        if not targets:
            raise ValueError("No recognised Backbone/Neck/Head weight groups")
    for target in targets:
        weights.selected(target)
    evaluator = Evaluator(spec, weights)
    print("Evaluating unchanged baseline", flush=True)
    baseline = evaluator.evaluate({})
    factors = [0.0] if spec["action"] == "ablate" else spec["factors"]
    trials, best, candidate = [], 0.0, None
    for target in targets:
        for factor in factors:
            print("Evaluating %s x %s" % (json.dumps(target), factor), flush=True)
            changes = weights.changed_arrays(target, factor)
            values = evaluator.evaluate(changes)
            delta = values[0] - baseline[0]
            trials.append(dict(target=target, factor=factor, stats=values, deltaMap=delta))
            # Saving an improved search candidate is not deployment approval or
            # evidence of generalisation to an independent holdout dataset.
            if spec["action"] == "optimize" and delta > best + 1e-6:
                candidate = str(Path(spec["runDir"]) / ("candidate" + Path(spec["snapshot"]).suffix))
                weights.save(candidate, changes)
                best = delta
    return dict(baseline=baseline, trials=trials, candidatePath=candidate,
                bestDeltaMap=best,
                evaluation="%d images; original job EvalDataset; seed=2026; COCO bbox AP[.50:.95]"
                           % evaluator.count)


def taylor_sensitivity(spec, weights):
    """Mean absolute first-order loss change for a weight-scaling gate.

    For each sample and group G: abs(sum(w * dL/dw for w in G)).
    Absolute value is applied AFTER summing each gate's signed terms, and BEFORE
    averaging samples; taking abs elementwise measures a different quantity.
    """
    if spec["framework"] != "TorchDet":
        raise ValueError("Taylor sensitivity currently requires TorchDet")
    if any(not np.isfinite(arr).all() for arr in weights.arrays.values()):
        raise ValueError("Non-finite weights cannot be used for Taylor sensitivity")
    import torch
    from torch import nn
    sample_count = spec.get("calibrationSamples", 16)
    if type(sample_count) is not int or not 1 <= sample_count <= 64:
        raise ValueError("calibrationSamples must be an integer in [1, 64]")
    evaluator = Evaluator(spec, weights)
    model = evaluator.model
    parameters = {name: value for name, value in model.named_parameters()
                  if name in weights.arrays and value.ndim >= 2}
    if not parameters:
        raise ValueError("No matrix/convolution parameters available for gradients")
    for parameter in parameters.values():
        parameter.requires_grad_(True)
    model.train()  # torchvision returns its native detection losses in this mode.
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                               nn.SyncBatchNorm, nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.eval()  # Do not update running statistics or sample dropout.
    indices = random.Random(2026).sample(range(evaluator.count), min(sample_count, evaluator.count))
    scores = {name: {"score": 0.0, "observed": 0, "channels": np.zeros(value.shape[0], dtype=np.float64)}
              for name, value in parameters.items()}
    module_scores, image_ids, loss_sum = {}, [], 0.0
    try:
        for step, index in enumerate(indices):
            model.zero_grad(set_to_none=True)
            image, target = evaluator.dataset[index]
            image_ids.append(int(target["image_id"].item()))
            target = {key: value.to(evaluator.device) if hasattr(value, "to") else value
                      for key, value in target.items()}
            losses = model([image.to(evaluator.device)], [target])
            if not isinstance(losses, dict) or not losses:
                raise ValueError("Detector did not return native training losses")
            loss = sum(losses.values())
            if not bool(torch.isfinite(loss).all()):
                raise ValueError("Non-finite detection loss during gradient calibration")
            loss.backward()
            loss_sum += float(loss.detach().cpu())
            signed_modules = {}
            for name, parameter in parameters.items():
                if parameter.grad is None:
                    continue
                weighted = parameter.detach().float() * parameter.grad.detach().float()
                if not bool(torch.isfinite(weighted).all()):
                    raise ValueError("Non-finite weight-gradient product: " + name)
                signed_channels = weighted.reshape(weighted.shape[0], -1).sum(dim=1).cpu().numpy()
                signed_layer = float(signed_channels.sum(dtype=np.float64))
                scores[name]["score"] += abs(signed_layer)
                scores[name]["channels"] += np.abs(signed_channels)
                scores[name]["observed"] += 1
                group = group_for(name)
                signed_modules[group] = signed_modules.get(group, 0.0) + signed_layer
            for group, signed in signed_modules.items():
                module_scores[group] = module_scores.get(group, 0.0) + abs(signed)
            print("Taylor sample %d/%d; loss %.6f" % (step + 1, len(indices), float(loss.detach().cpu())),
                  flush=True)
    finally:
        model.zero_grad(set_to_none=True)
        model.load_state_dict(evaluator.original, strict=True)
        model.eval()
    count = len(indices)
    return {
        "sensitivity": {
            "method": "mean(abs(sum(weight * loss_gradient))) per weight-scaling gate",
            "samples": count, "imageIds": image_ids, "meanLoss": loss_sum / count,
            "modules": [dict(name=name, score=value / count) for name, value in module_scores.items()],
            "layers": [
                dict(name=name, group=group_for(name), shape=list(parameters[name].shape),
                     score=item["score"] / count if item["observed"] else None,
                     observedSamples=item["observed"],
                     channels=[dict(index=i, score=float(value / count))
                               for i, value in enumerate(item["channels"])] if item["observed"] else [])
                for name, item in scores.items()
            ],
        },
        **inspect(weights),
    }


def run(spec):
    run_dir = Path(spec["runDir"])
    source = Path(spec["checkpoint"])
    snapshot = run_dir / ("source" + source.suffix)
    shutil.copyfile(source, snapshot)
    spec["snapshot"] = str(snapshot)
    digest = hashlib.sha256()
    with snapshot.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    weights = Weights(str(snapshot), spec["framework"])
    report = dict(action=spec["action"], sourceSha256=digest.hexdigest(),
                  framework=spec["framework"], notes=[
                      "模块按参数名称推断；other 表示未识别。参数量、范数和零值比例不是检测贡献度。",
                      "四维权重按 [输出通道, 输入通道/组, 高, 宽] 展示；转置卷积需按其真实布局解释。",
                      "消融仅缩放权重，不移除激活或网络结构；BN、偏置、残差仍可能产生输出。各模块贡献不可相加。",
                      "搜索集上的 mAP 提升可能过拟合；候选权重需在独立留出集复验。该实验不保证提升速度或精度。",
                  ])
    if spec.get("moduleSweep"):
        report["notes"].append("模块对比仅运行可识别且包含矩阵/卷积权重的模块；未识别的模块跳过。")
    try:
        if spec["action"] == "inspect":
            report.update(inspect(weights))
        elif spec["action"] == "kernel":
            report.update(kernel(weights, spec["target"]))
        elif spec["action"] == "taylor":
            report.update(taylor_sensitivity(spec, weights))
            report["notes"].append(
                "Taylor 分数是验证样本原生训练损失对权重缩放门的一阶敏感度，非 mAP 贡献。"
                "固定 BN 统计与 dropout；未执行优化器更新。低分通道仍需实测消融，且不可跨数据集比较绝对分数。")
        elif spec["action"] in ("ablate", "optimize"):
            report.update(experiment(spec, weights))
        else:
            raise ValueError("Unknown action")
        write_json(run_dir / "report.json", report)
    finally:
        # Keep only the report, config snapshot and any accepted candidate.
        snapshot.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    args = parser.parse_args()
    with open(args.spec, encoding="utf-8") as handle:
        run(json.load(handle))
