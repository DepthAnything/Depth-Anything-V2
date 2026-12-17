"""Evaluate saved predictions against GT.

Every line of the team (baseline, loss, LoRA, freezing, pseudo-label) should
dump raw predictions as .npy with `sample_key()` names and call this script,
so all numbers in the shared experiment log come from ONE scoring code path.

Example
-------
python -m evaluation.evaluate --list splits/test.txt --data-root D:/data/C3VD \
    --preset c3vd --pred-dir outputs/zeroshot_vits/pred --pred-type disparity \
    --align lsq_disp --out outputs/zeroshot_vits
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import cv2
import numpy as np

from evaluation.datasets import PRESETS, read_depth_m, read_list
from evaluation.metrics import METRIC_KEYS, MetricAccumulator, align_prediction, valid_mask


def storage_disparity(pred: np.ndarray) -> np.ndarray:
    """Preserve the usual float16 rounding unless a frame would overflow.

    Relative disparity has no fixed scale. Never clip it to the metric GT range.
    """
    pred = np.asarray(pred, dtype=np.float32)
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite raw disparity")
    if np.abs(pred).max() > float(np.finfo(np.float16).max):
        return pred
    return pred.astype(np.float16)


def sample_key(rgb_path: str, data_root: str = "") -> str:
    rel = os.path.relpath(rgb_path, data_root) if data_root else rgb_path
    rel = os.path.splitext(rel)[0]
    return rel.replace("\\", "/").replace("/", "__").replace(":", "")


_FRAME_DIRS = {"imgs", "img", "images", "image", "rgb", "color", "colour"}


def sequence_name(rgb_path: str, data_root: str = "") -> str:
    """Sequence = folder of the RGB file relative to data_root, minus a trailing
    'imgs'/'images'/'rgb'-style folder. e.g. canyons/flatiron/imgs/x.tiff -> canyons/flatiron"""
    rel = os.path.relpath(rgb_path, data_root) if data_root else rgb_path
    parts = os.path.dirname(rel).replace("\\", "/").split("/")
    parts = [p for p in parts if p not in ("", ".")]
    if parts and parts[-1].lower() in _FRAME_DIRS:
        parts = parts[:-1]
    return "/".join(parts) if parts else "(root)"


def per_sequence_summary(rows: list[dict]) -> dict:
    """Per-image average inside each sequence (same aggregation as the headline number)."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        if r["n_valid"] > 0:
            groups.setdefault(r["seq"], []).append(r)
    return {seq: {"num_images": len(g), **{k: float(np.mean([r[k] for r in g])) for k in METRIC_KEYS}}
            for seq, g in sorted(groups.items())}


def resize_to(pred: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if pred.shape == shape:
        return pred
    return cv2.resize(pred.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def evaluate(pairs, data_root, preset, pred_fn, pred_type, align, min_depth=None, max_depth=None):
    """pred_fn(rgb_path, key) -> raw prediction (H,W). Returns (summary, rows)."""
    min_d = preset.min_depth if min_depth is None else min_depth
    max_d = preset.max_depth if max_depth is None else max_depth
    acc = MetricAccumulator()
    for i, (rgb_path, gt_path) in enumerate(pairs):
        key = sample_key(rgb_path, data_root)
        seq = sequence_name(rgb_path, data_root)
        gt = read_depth_m(gt_path, preset)
        pred = resize_to(pred_fn(rgb_path, key), gt.shape)
        mask = valid_mask(gt, min_d, max_d)
        if mask.sum() < 10:
            acc.update(key, gt, gt, np.zeros_like(mask), extra={"seq": seq})
            continue
        if not np.isfinite(pred[mask]).all():
            raise ValueError(f"Non-finite prediction on valid pixels for {key}")
        depth, info = align_prediction(pred, gt, mask, pred_type, align, min_d, max_d)
        acc.update(key, depth, gt, mask, extra={"seq": seq, "scale": info["scale"], "shift": info["shift"],
                                                "valid_ratio": float(mask.mean())})
        if (i + 1) % 50 == 0:
            print(f"  evaluated {i + 1}/{len(pairs)}")
    summary = acc.summary()
    summary["per_sequence"] = per_sequence_summary(acc.per_image)
    summary.update(preset=preset.name, align=align, pred_type=pred_type, min_depth=min_d, max_depth=max_d)
    return summary, acc.per_image


def write_results(out_dir: str, summary: dict, rows: list[dict]):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if rows:
        keys = list(rows[0].keys())
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(os.path.join(out_dir, "per_image.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    seqs = summary.get("per_sequence", {})
    if seqs:
        with open(os.path.join(out_dir, "per_sequence.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["seq", "num_images"] + METRIC_KEYS)
            for seq, v in seqs.items():
                w.writerow([seq, v["num_images"]] + [v[k] for k in METRIC_KEYS])


def format_summary(summary: dict) -> str:
    head = "| aggregation | " + " | ".join(METRIC_KEYS) + " |"
    sep = "|---" * (len(METRIC_KEYS) + 1) + "|"
    lines = ["Headline = per_image (team decision).", head, sep]
    for agg in ("per_image", "dataset"):
        vals = summary.get(agg, {})
        lines.append(f"| {agg} | " + " | ".join(f"{vals.get(k, float('nan')):.4f}" for k in METRIC_KEYS) + " |")
    seqs = summary.get("per_sequence", {})
    if seqs:
        lines += ["", "| sequence | #img | abs_rel | rmse | d1 |", "|---|---|---|---|---|"]
        for seq, v in seqs.items():
            lines.append(f"| {seq} | {v['num_images']} | {v['abs_rel']:.4f} | {v['rmse']:.4f} | {v['d1']:.4f} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", required=True)
    p.add_argument("--data-root", default="")
    p.add_argument("--preset", default="flsea", choices=list(PRESETS))
    p.add_argument("--pred-dir", required=True, help="dir with <sample_key>.npy raw predictions")
    p.add_argument("--pred-type", default="disparity", choices=["disparity", "depth"])
    p.add_argument("--align", default="lsq_disp", choices=["lsq_disp", "lsq_depth", "median", "none"])
    p.add_argument("--min-depth", type=float, default=None)
    p.add_argument("--max-depth", type=float, default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    pairs = read_list(a.list, a.data_root)
    preset = PRESETS[a.preset]

    def pred_fn(_rgb, key):
        return np.load(os.path.join(a.pred_dir, key + ".npy")).astype(np.float32)

    summary, rows = evaluate(pairs, a.data_root, preset, pred_fn, a.pred_type, a.align, a.min_depth, a.max_depth)
    write_results(a.out, summary, rows)
    print(format_summary(summary))


if __name__ == "__main__":
    main()
