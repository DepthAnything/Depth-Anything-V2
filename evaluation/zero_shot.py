"""Day 2 (E): zero-shot Depth Anything V2 on the target dataset.

Saves model output (affine-invariant disparity, original resolution, divided by its
positive median so fine-tuned models do not overflow) as float16 .npy per sample,
then scores it with evaluation/evaluate.py so the numbers are reproducible from the
saved predictions alone. --ckpt also accepts training-framework checkpoints.

Example
-------
python -m evaluation.zero_shot --encoder vits --input-size 518 \
    --list splits/test.txt --data-root D:/data/C3VD --preset c3vd \
    --out outputs/zeroshot_vits_518
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402
from evaluation.datasets import PRESETS, read_list, read_rgb_bgr  # noqa: E402
from evaluation.evaluate import evaluate, format_summary, sample_key, write_results  # noqa: E402

MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}


def to_fp16(disp: np.ndarray) -> np.ndarray:
    """Divide by the median of positive values before casting to float16.

    Fine-tuned models (scale-invariant loss) drift to outputs of 1e8-1e13, which overflow
    float16 (max 65504) to inf and turn every metric into NaN. lsq_disp / lsq_depth / median
    alignment re-fit the scale per image, so a constant factor does not change any metric.
    Same fix as the training framework (d/train c7ddd06).
    """
    pos = disp[disp > 0]
    if pos.size:
        disp = disp / np.median(pos)
    return disp.astype(np.float16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="vits", choices=list(MODEL_CONFIGS))
    p.add_argument("--ckpt", default=None, help="default: checkpoints/depth_anything_v2_<encoder>.pth")
    p.add_argument("--input-size", type=int, default=518)
    p.add_argument("--list", required=True)
    p.add_argument("--data-root", default="")
    p.add_argument("--preset", default="flsea", choices=list(PRESETS))
    p.add_argument("--align", default="lsq_disp", choices=["lsq_disp", "lsq_depth", "median", "none"])
    p.add_argument("--out", required=True)
    p.add_argument("--random-init", action="store_true", help="smoke test only: skip loading weights")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DepthAnythingV2(**MODEL_CONFIGS[a.encoder])
    if not a.random_init:
        ckpt = a.ckpt or f"checkpoints/depth_anything_v2_{a.encoder}.pth"
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model" in state:  # training-framework checkpoint (outputs/<exp>/ckpt/*.pth)
            state = state["model"]
        model.load_state_dict(state)
    model = model.to(device).eval()

    pred_dir = os.path.join(a.out, "pred")
    os.makedirs(pred_dir, exist_ok=True)
    pairs = read_list(a.list, a.data_root)
    print(f"{len(pairs)} samples, encoder={a.encoder}, input_size={a.input_size}, device={device}")

    t0 = time.time()
    with torch.no_grad():
        for i, (rgb_path, _) in enumerate(pairs):
            key = sample_key(rgb_path, a.data_root)
            out = os.path.join(pred_dir, key + ".npy")
            if os.path.exists(out):
                continue
            disp = model.infer_image(read_rgb_bgr(rgb_path), a.input_size)
            np.save(out, to_fp16(disp))
            if (i + 1) % 50 == 0:
                print(f"  inferred {i + 1}/{len(pairs)}  ({time.time() - t0:.0f}s)")
    infer_s = time.time() - t0

    def pred_fn(_rgb, key):
        return np.load(os.path.join(pred_dir, key + ".npy")).astype(np.float32)

    summary, rows = evaluate(pairs, a.data_root, PRESETS[a.preset], pred_fn, "disparity", a.align)
    summary.update(encoder=a.encoder, input_size=a.input_size, ckpt=None if a.random_init else (a.ckpt or "official"),
                   list=a.list, infer_seconds=round(infer_s, 1))
    write_results(a.out, summary, rows)
    with open(os.path.join(a.out, "args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(a), f, indent=2)
    print(format_summary(summary))


if __name__ == "__main__":
    main()
