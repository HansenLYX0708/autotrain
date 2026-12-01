"""Compute ResNet50 image embeddings and near-duplicate pairs for a dataset.

Usage:
    python tools/dataset_embed.py --list <utf-8 txt of abs paths> --out <json>
        [--min_sim 0.85] [--topk 30] [--batch 64]

Prints `PROGRESS <done> <total>` lines for the Node caller and writes a JSON
file: {"model": <which weights were used>, "pairs": [[i, j, cosine], ...],
"failed": [<path>, ...]}. Pair indices refer to the input list order minus
failed images — actually kept dense: pairs index into the *surviving* list,
which is written to "<out>.keys.json" so the caller can map back.
"""

import argparse
import json
import os
import sys


def resolve_weights(model):
    """Pick the best available ResNet50 weights, offline first."""
    import torch
    from torchvision.models import ResNet50_Weights

    checkpoints = os.path.join(torch.hub.get_dir(), "checkpoints")

    def cached(name):
        return os.path.isfile(os.path.join(checkpoints, name))

    # 1. Proper ImageNet weights already on disk -> load silently.
    for weights, fname in [
        (ResNet50_Weights.IMAGENET1K_V2, "resnet50-11ad3fa6.pth"),
        (ResNet50_Weights.IMAGENET1K_V1, "resnet50-0676ba61.pth"),
    ]:
        if cached(fname):
            model.load_state_dict(weights.get_state_dict(progress=False), strict=True)
            return weights.url.split("/")[-1]

    # 2. The FasterRCNN COCO checkpoint ships a trained ResNet50-FPN backbone;
    #    its `backbone.body.*` tensors populate most of resnet50.
    frcnn = os.path.join(checkpoints, "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth")
    if os.path.isfile(frcnn):
        state = torch.load(frcnn, map_location="cpu", weights_only=False)
        backbone = {}
        for key, value in state.items():
            if key.startswith("backbone.body."):
                backbone[key[len("backbone.body."):]] = value
        missing, unexpected = model.load_state_dict(backbone, strict=False)
        print(
            f"Loaded FasterRCNN backbone: {len(backbone)} tensors, "
            f"{len(missing)} missing, {len(unexpected)} unexpected",
            file=sys.stderr,
            flush=True,
        )
        return "fasterrcnn_resnet50_fpn_coco(backbone)"

    # 3. Online fallback.
    try:
        model.load_state_dict(ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=True), strict=True)
        return "resnet50-11ad3fa6.pth(downloaded)"
    except Exception as exc:  # noqa: BLE001 - offline machines land here
        print(f"ERROR: no cached ResNet50 weights and download failed: {exc}", file=sys.stderr, flush=True)
        sys.exit(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--min_sim", type=float, default=0.85)
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import models, transforms

    with open(args.list, "r", encoding="utf-8") as handle:
        paths = [line.rstrip("\n") for line in handle if line.strip()]
    total = len(paths)
    print(f"PROGRESS 0 {total}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Identity()
    model_name = resolve_weights(model)
    model = model.to(device).eval()
    use_fp16 = device.type == "cuda"
    if use_fp16:
        model = model.half()
    print(f"Using weights: {model_name} on {device}", file=sys.stderr, flush=True)

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    to_tensor = transforms.ToTensor()

    features = []
    keep_indices = []  # dense feature row -> original list index
    failed = []
    batch_tensors = []
    batch_indices = []

    def flush_batch():
        if not batch_tensors:
            return
        batch = torch.stack(batch_tensors).to(device)
        if use_fp16:
            batch = batch.half()
        with torch.no_grad():
            feats = model(batch).float()
        feats = F.normalize(feats, p=2, dim=1)
        features.append(feats.cpu())
        keep_indices.extend(batch_indices)
        batch_tensors.clear()
        batch_indices.clear()

    done = 0
    for idx, p in enumerate(paths):
        try:
            with Image.open(p) as img:
                img = img.convert("RGB").resize((224, 224), Image.BILINEAR)
                batch_tensors.append(normalize(to_tensor(img)))
                batch_indices.append(idx)
        except Exception:  # noqa: BLE001 - unreadable image: skip, don't crash
            failed.append(p)
        if len(batch_tensors) >= args.batch:
            flush_batch()
        done += 1
        if done % args.batch == 0 or done == total:
            print(f"PROGRESS {done} {total}", flush=True)
    flush_batch()

    if not features:
        pairs = []
        keys = []
    else:
        feats = torch.cat(features).to(device)
        n = feats.shape[0]
        keys = [paths[i] for i in keep_indices]
        pairs = []
        chunk = 1024
        seen = set()
        for start in range(0, n, chunk):
            block = feats[start:start + chunk]
            sims = block @ feats.T  # (chunk, n)
            topk = min(args.topk + 1, n)
            values, indices = torch.topk(sims, topk, dim=1)
            values = values.cpu()
            indices = indices.cpu()
            for row in range(values.shape[0]):
                i = start + row
                for k in range(topk):
                    j = int(indices[row, k])
                    s = float(values[row, k])
                    if j <= i or s < args.min_sim:
                        continue
                    if (i, j) not in seen:
                        seen.add((i, j))
                        pairs.append([i, j, round(s, 6)])
            print(f"PROGRESS {total} {total} pairing {min(start + chunk, n)}/{n}", flush=True)

    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump({"model": model_name, "pairs": pairs, "failed": failed}, handle)
    with open(args.out + ".keys.json", "w", encoding="utf-8") as handle:
        json.dump(keys, handle)
    print(f"Done: {len(keys)} embedded, {len(failed)} failed, {len(pairs)} pairs", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
