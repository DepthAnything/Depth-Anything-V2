"""Edge vs flat-region errors and depth-boundary errors (loss line, owner: A).

Global AbsRel is dominated by the large smooth seafloor, so a loss that only sharpens
depth discontinuities barely moves it (the DAv2 paper says the same about its own
fine-detail gains, Sec. 7.2 / B.7). This script scores the SAME saved predictions as
evaluation/evaluate.py (same readers, valid mask and lsq_disp alignment) and adds:

  abs_rel_edge / d1_edge / rmse_edge : metrics on the GT depth-edge band only
  abs_rel_flat / d1_flat / rmse_flat : metrics on all other valid pixels
  dbe_acc  : mean distance (px) from predicted depth edges to the nearest GT edge
  dbe_comp : mean distance (px) from GT depth edges to the nearest predicted edge
             (iBims-1 style depth boundary errors, distances truncated at --dbe-max px)

Edge band (same rule as losses.depth_losses.edge_map): median/MAD-normalise the GT
disparity over valid pixels, mark both pixels of every valid neighbour pair whose
difference >= --tau, dilate by --dilate px. DBE boundaries: Canny on the normalised
disparity with the same parameters for GT and prediction (a per-pixel step rule finds
nothing in smooth predictions), ignoring the border of the valid region. All at GT
resolution.

python -m analysis.edge_metrics --list splits/test.txt --data-root D:/data/FLSea \
    --pred-dir outputs/<run>/pred --out outputs/<run>/edge
python -m analysis.edge_metrics --self-test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

from evaluation.datasets import PRESETS, read_depth_m, read_list
from evaluation.evaluate import resize_to, sample_key, sequence_name
from evaluation.metrics import align_prediction, compute_metrics, valid_mask

KEYS = ["abs_rel", "rmse", "d1", "abs_rel_edge", "rmse_edge", "d1_edge", "abs_rel_flat", "rmse_flat", "d1_flat",
        "edge_frac", "dbe_acc", "dbe_comp"]


def normalize(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    v = x[mask]
    t = np.median(v)
    s = np.mean(np.abs(v - t)) + 1e-6
    return np.where(mask, (x - t) / s, 0.0)


def edges(x_norm: np.ndarray, mask: np.ndarray, tau: float) -> np.ndarray:
    e = np.zeros(x_norm.shape, dtype=bool)
    dx = np.abs(np.diff(x_norm, axis=1)) >= tau
    dx &= mask[:, 1:] & mask[:, :-1]
    dy = np.abs(np.diff(x_norm, axis=0)) >= tau
    dy &= mask[1:, :] & mask[:-1, :]
    e[:, 1:] |= dx
    e[:, :-1] |= dx
    e[1:, :] |= dy
    e[:-1, :] |= dy
    return e


def dilate(e: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return e
    return cv2.dilate(e.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)


def dist_to(e: np.ndarray) -> np.ndarray:
    """Distance (px) from every pixel to the nearest True pixel of e."""
    if not e.any():
        return np.full(e.shape, np.inf, dtype=np.float32)
    return cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 5)


CANNY_RANGE = (-6.0, 10.0)  # normalised-disparity units mapped to 0..255


def boundaries(x_norm: np.ndarray, mask: np.ndarray, lo: float, hi: float, sigma: float) -> np.ndarray:
    """Thin depth boundaries for DBE: Canny on the normalised disparity, identical for GT and
    prediction. lo/hi are gradient thresholds in normalised units per pixel (after the blur).
    Canny is used because predictions are smoother than GT, and a per-pixel step rule finds
    no edges at all in them."""
    a, b = CANNY_RANGE
    k = 255.0 / (b - a)
    img = np.clip((x_norm - a) * k, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), sigma)
    # cv2.Canny uses a 3x3 Sobel: response = 8 x slope per px, in 8-bit levels
    e = cv2.Canny(img, 8 * k * lo, 8 * k * hi, L2gradient=True) > 0
    # drop responses at the border of the valid region (GT holes are not depth edges)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return e & inner


def score_one(depth_pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, tau: float, r: int, dbe_max: float,
              canny=(0.05, 0.15, 1.5)) -> dict:
    gt_disp = np.where(mask, 1.0 / np.where(mask, gt, 1.0), 0.0)
    pr_disp = np.where(mask, 1.0 / np.clip(depth_pred, 1e-8, None), 0.0)
    gt_n, pr_n = normalize(gt_disp, mask), normalize(pr_disp, mask)
    band = dilate(edges(gt_n, mask, tau), r) & mask
    e_gt = boundaries(gt_n, mask, *canny)
    e_pr = boundaries(pr_n, mask, *canny)
    flat = mask & ~band
    out = {}
    for name, m in (("", mask), ("_edge", band), ("_flat", flat)):
        if m.sum() >= 10:
            r_ = compute_metrics(depth_pred, gt, m)
            out.update({f"abs_rel{name}": r_["abs_rel"], f"rmse{name}": r_["rmse"], f"d1{name}": r_["d1"]})
        else:
            out.update({f"abs_rel{name}": np.nan, f"rmse{name}": np.nan, f"d1{name}": np.nan})
    out["edge_frac"] = float(band.sum() / max(mask.sum(), 1))
    # completeness: every GT boundary px, distance to the nearest predicted one (dbe_max if none)
    out["dbe_comp"] = float(np.minimum(dist_to(e_pr)[e_gt], dbe_max).mean()) if e_gt.any() else np.nan
    # accuracy: only defined when the prediction has boundaries at all
    out["dbe_acc"] = float(np.minimum(dist_to(e_gt)[e_pr], dbe_max).mean()) if (e_gt.any() and e_pr.any()) else np.nan
    out["n_bnd_gt"], out["n_bnd_pred"] = int(e_gt.sum()), int(e_pr.sum())
    return out


def summarize(rows: list[dict]) -> dict:
    return {k: float(np.nanmean([r[k] for r in rows])) if rows else float("nan") for k in KEYS}


def run(pairs, data_root, preset, pred_fn, pred_type="disparity", align="lsq_disp", tau=0.5, r=2, dbe_max=10.0):
    rows = []
    for i, (rgb_path, gt_path) in enumerate(pairs):
        key = sample_key(rgb_path, data_root)
        gt = read_depth_m(gt_path, preset)
        mask = valid_mask(gt, preset.min_depth, preset.max_depth)
        if mask.sum() < 100:
            continue
        pred = resize_to(pred_fn(rgb_path, key), gt.shape)
        depth, _ = align_prediction(pred, gt, mask, pred_type, align, preset.min_depth, preset.max_depth)
        row = {"name": key, "seq": sequence_name(rgb_path, data_root)}
        row.update(score_one(depth, gt, mask, tau, r, dbe_max))
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(pairs)}")
    seqs = {}
    for row in rows:
        seqs.setdefault(row["seq"], []).append(row)
    summary = {"num_images": len(rows), "per_image": summarize(rows),
               "per_sequence": {s: summarize(v) for s, v in sorted(seqs.items())},
               "tau": tau, "dilate": r, "dbe_max": dbe_max, "align": align}
    return summary, rows


def self_test() -> bool:
    """GT as prediction -> zero errors; a blurred prediction -> worse on edges than on flat."""
    H, W = 120, 160
    yy = np.linspace(0, 1, H)[:, None] * np.ones((1, W))
    gt = (8.0 - 6.0 * yy).astype(np.float32)
    gt[40:80, 50:110] = 1.5
    mask = np.ones_like(gt, dtype=bool)
    mask[:, :5] = False
    perfect = score_one(gt.copy(), gt, mask, 0.5, 2, 10.0)
    disp = 1.0 / gt
    blurred = cv2.blur(disp, (9, 9))
    s, t = np.polyfit(blurred[mask], disp[mask], 1)
    bl = score_one(1.0 / np.clip(s * blurred + t, 1e-3, None), gt, mask, 0.5, 2, 10.0)
    shifted = (8.0 - 6.0 * yy).astype(np.float32)  # sharp, but the object is drawn 3 px down-right
    shifted[43:83, 53:113] = 1.5
    sh = score_one(shifted, gt, mask, 0.5, 2, 10.0)
    ok1 = perfect["abs_rel"] < 1e-6 and perfect["abs_rel_edge"] < 1e-6 and perfect["dbe_acc"] == 0 \
        and perfect["dbe_comp"] == 0 and perfect["n_bnd_gt"] > 0
    ok2 = bl["abs_rel_edge"] > 3 * bl["abs_rel_flat"] and 0 < bl["dbe_comp"] < 10
    ok3 = 1.5 < sh["dbe_acc"] < 4.5 and 1.5 < sh["dbe_comp"] < 4.5
    print(f"[{'PASS' if ok1 else 'FAIL'}] GT as prediction: abs_rel {perfect['abs_rel']:.1e}, "
          f"edge {perfect['abs_rel_edge']:.1e}, dbe {perfect['dbe_acc']}/{perfect['dbe_comp']}, "
          f"edge band {100 * perfect['edge_frac']:.1f}%, {perfect['n_bnd_gt']} boundary px")
    print(f"[{'PASS' if ok2 else 'FAIL'}] blurred prediction: abs_rel_edge {bl['abs_rel_edge']:.4f} vs "
          f"flat {bl['abs_rel_flat']:.4f}, global {bl['abs_rel']:.4f}, dbe_acc {bl['dbe_acc']:.2f} px, "
          f"dbe_comp {bl['dbe_comp']:.2f} px")
    print(f"[{'PASS' if ok3 else 'FAIL'}] 3-px shifted prediction: dbe_acc {sh['dbe_acc']:.2f} px, "
          f"dbe_comp {sh['dbe_comp']:.2f} px (expect ~3)")
    return ok1 and ok2 and ok3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--list")
    p.add_argument("--data-root", default="")
    p.add_argument("--preset", default="flsea", choices=list(PRESETS))
    p.add_argument("--pred-dir")
    p.add_argument("--pred-type", default="disparity", choices=["disparity", "depth"])
    p.add_argument("--align", default="lsq_disp", choices=["lsq_disp", "lsq_depth", "median", "none"])
    p.add_argument("--tau", type=float, default=0.5, help="edge threshold on median/MAD-normalised disparity")
    p.add_argument("--dilate", type=int, default=2, help="edge band half-width in px (GT resolution)")
    p.add_argument("--dbe-max", type=float, default=10.0)
    p.add_argument("--out")
    a = p.parse_args()
    if a.self_test:
        sys.exit(0 if self_test() else 1)
    if not (a.list and a.pred_dir and a.out):
        p.error("--list, --pred-dir and --out are required (or use --self-test)")

    def pred_fn(_rgb, key):
        return np.load(os.path.join(a.pred_dir, key + ".npy")).astype(np.float32)

    summary, rows = run(read_list(a.list, a.data_root), a.data_root, PRESETS[a.preset], pred_fn, a.pred_type,
                        a.align, a.tau, a.dilate, a.dbe_max)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "edge_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if rows:
        with open(os.path.join(a.out, "edge_per_image.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    s = summary["per_image"]
    print(" | ".join(f"{k} {s[k]:.4f}" for k in KEYS))


if __name__ == "__main__":
    main()
