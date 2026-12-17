"""Pick edge_tau for L_edge on the real training data (run once C's split exists).

Reads GT exactly like evaluation/ (same preset, same valid mask), resizes so the short
side is --size and centre-crops to size x size (nearest neighbour), then reports the
share of valid pixels inside the edge band for several tau values, overall and per
sequence. Aim for a band of roughly 5-10% of valid pixels: much more and L_edge turns
into a second L_gm, much less and it rests on a handful of pixels.

python -m losses.calibrate_edge --list splits/train.txt --data-root D:/data/FLSea --size 392 --n 300
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import torch

from evaluation.datasets import PRESETS, read_depth_m, read_list
from evaluation.evaluate import sequence_name
from evaluation.metrics import valid_mask
from losses.depth_losses import edge_map, normalize_median_mad, to_disparity


def crop(x, size, interp=cv2.INTER_NEAREST):
    h, w = x.shape
    s = size / min(h, w)
    x = cv2.resize(x, (max(size, round(w * s)), max(size, round(h * s))), interpolation=interp)
    h, w = x.shape
    y0, x0 = (h - size) // 2, (w - size) // 2
    return x[y0:y0 + size, x0:x0 + size]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--data-root", default="")
    ap.add_argument("--preset", default="flsea", choices=list(PRESETS))
    ap.add_argument("--size", type=int, default=392)
    ap.add_argument("--n", type=int, default=300, help="frames sampled evenly from the list")
    ap.add_argument("--dilate", type=int, default=1)
    ap.add_argument("--taus", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5])
    a = ap.parse_args()
    preset = PRESETS[a.preset]
    pairs = read_list(a.list, a.data_root)
    idx = np.linspace(0, len(pairs) - 1, min(a.n, len(pairs))).round().astype(int)
    fracs = {t: [] for t in a.taus}
    seqs, valid_fracs = [], []
    for i in idx:
        rgb, gt_path = pairs[i]
        gt = read_depth_m(gt_path, preset)
        m = valid_mask(gt, preset.min_depth, preset.max_depth)
        gt = crop(np.where(m, gt, 0).astype(np.float32), a.size)
        m = crop(m.astype(np.uint8), a.size).astype(bool)
        if m.sum() < 64:
            continue
        gt_t, m_t = torch.from_numpy(gt)[None], torch.from_numpy(m)[None]
        g = normalize_median_mad(to_disparity(gt_t, m_t, "depth"), m_t)
        for t in a.taus:
            e = edge_map(g, m_t, t, a.dilate)
            fracs[t].append(float(e.sum() / m_t.sum()))
        seqs.append(sequence_name(rgb, a.data_root))
        valid_fracs.append(float(m.mean()))
    print(f"{len(seqs)} frames, {a.size}x{a.size} crops, valid px {100 * np.mean(valid_fracs):.1f}% on average")
    print("\n| tau | mean edge band % | median | p10 | p90 | frames with no edge |")
    print("|---|---|---|---|---|---|")
    for t in a.taus:
        v = 100 * np.array(fracs[t])
        print(f"| {t} | {v.mean():.1f} | {np.median(v):.1f} | {np.percentile(v, 10):.1f} | "
              f"{np.percentile(v, 90):.1f} | {(v == 0).sum()} |")
    print("\nper sequence (mean edge band %):")
    for s in sorted(set(seqs)):
        sel = [k for k, q in enumerate(seqs) if q == s]
        print(f"  {s:<30} n={len(sel):<4} " + "  ".join(f"tau {t}: {100 * np.mean([fracs[t][k] for k in sel]):.1f}"
                                                         for t in a.taus))


if __name__ == "__main__":
    main()
