"""Day-3 smoke test of the loss line on GPU, before D's framework / C's loader exist.

ViT-S student, 392x392 (team ablation size), the 20 official example images with
ViT-B teacher pseudo labels as disparity targets (gt_type="disparity", same path as C's
pseudo-label line). Each loss preset trains the same student from the same start for
--steps and reports: loss going down, speed / memory overhead of each term, and the
error vs the teacher on the depth-edge band and the flat region (analysis.edge_metrics).
Pipeline check only: 20 land images scored on themselves say nothing about FLSea.

python -m losses.overfit_loss --steps 150
"""
from __future__ import annotations

import argparse
import glob
import time

import cv2
import numpy as np
import torch

from analysis.edge_metrics import score_one
from depth_anything_v2.dpt import DepthAnythingV2
from losses.depth_losses import build_loss

CFG = {"vits": dict(encoder="vits", features=64, out_channels=[48, 96, 192, 384]),
       "vitb": dict(encoder="vitb", features=128, out_channels=[96, 192, 384, 768])}
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def load_img(path, size):
    img = cv2.cvtColor(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) / 255.0
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
    return torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1)).float()


def build(enc, device):
    m = DepthAnythingV2(**CFG[enc])
    m.load_state_dict(torch.load(f"checkpoints/depth_anything_v2_{enc}.pth", map_location="cpu", weights_only=True))
    return m.to(device)


def edge_scores(student, x, target, tau):
    """Error of the student vs the teacher on train images: global / edge band / flat."""
    student.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = student(x).float()
    student.train()
    rows = []
    for p, t in zip(pred.cpu().numpy(), target.cpu().numpy()):
        mask = t > 0.05 * np.percentile(t, 99)
        gt_depth = np.where(mask, 1.0 / np.maximum(t, 1e-6), 0.0)
        s, sh = np.polyfit(p[mask], t[mask], 1)  # lsq in disparity space, as evaluation/
        # cap like evaluation/metrics.py (disparity >= 1/max_depth): here the farthest valid target
        depth = 1.0 / np.clip(s * p + sh, t[mask].min(), None)
        rows.append(score_one(depth, gt_depth, mask, tau, 2, 10.0))
    return {k: float(np.nanmean([r[k] for r in rows])) for k in ("abs_rel", "abs_rel_edge", "abs_rel_flat", "dbe_comp")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--size", type=int, default=392)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr-enc", type=float, default=5e-6)
    ap.add_argument("--lr-dec", type=float, default=5e-5)
    ap.add_argument("--presets", nargs="+", default=["ssi", "ssi_gm", "ssi_gm_edge", "ssi_gm_iedge"])
    ap.add_argument("--edge-tau", type=float, default=0.5)
    a = ap.parse_args()
    device = "cuda"
    torch.backends.cudnn.benchmark = True

    paths = sorted(glob.glob("assets/examples/*.jpg"))
    x = torch.stack([load_img(p, a.size) for p in paths]).to(device)
    teacher = build("vitb", device).eval()
    with torch.no_grad():
        target = teacher(x).float()  # pseudo disparity
    del teacher
    valid = target > 0.05 * torch.quantile(target.flatten(1), 0.99, dim=1)[:, None, None]  # drop sky / far
    print(f"{len(paths)} images at {a.size}, teacher ViT-B; valid px {100 * valid.float().mean():.1f}%")

    results = {}
    for preset in a.presets:
        torch.manual_seed(0)
        student = build("vits", device).train()
        crit = build_loss(preset, edge_tau=a.edge_tau)
        opt = torch.optim.AdamW([
            {"params": student.pretrained.parameters(), "lr": a.lr_enc},
            {"params": student.depth_head.parameters(), "lr": a.lr_dec}], weight_decay=0.01)
        before = edge_scores(student, x, target, a.edge_tau)
        torch.cuda.reset_peak_memory_stats()
        g = torch.Generator().manual_seed(0)
        hist, t_loss = [], 0.0
        for step in range(a.steps):
            idx = torch.randperm(len(paths), generator=g)[:a.bs].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = student(x[idx])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            loss, logs = crit(pred, target[idx], valid[idx], gt_type="disparity", image=x[idx])
            torch.cuda.synchronize()
            t_loss += time.perf_counter() - t0
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            hist.append(logs)
        after = edge_scores(student, x, target, a.edge_tau)
        first = {k: np.mean([h[k] for h in hist[:10]]) for k in hist[0]}
        last = {k: np.mean([h[k] for h in hist[-10:]]) for k in hist[0]}
        results[preset] = dict(before=before, after=after, first=first, last=last,
                               loss_ms=1000 * t_loss / a.steps, mem=torch.cuda.max_memory_allocated() / 2**30)
        print(f"[{preset}] {crit.extra_repr()}")
        print(f"   loss {first['loss']:.4f} -> {last['loss']:.4f} | ssi {first['ssi']:.4f} -> {last['ssi']:.4f} | "
              f"gm {first['gm']:.4f} -> {last['gm']:.4f} | edge {first['edge']:.4f} -> {last['edge']:.4f} "
              f"(edge px {100 * last['edge_frac']:.1f}%)")
        print(f"   vs teacher AbsRel all {before['abs_rel']:.4f} -> {after['abs_rel']:.4f} | edge band "
              f"{before['abs_rel_edge']:.4f} -> {after['abs_rel_edge']:.4f} | flat {before['abs_rel_flat']:.4f} -> "
              f"{after['abs_rel_flat']:.4f} | loss fn {results[preset]['loss_ms']:.1f} ms/step, "
              f"peak {results[preset]['mem']:.2f} GB")
        del student, opt
        torch.cuda.empty_cache()

    print("\n| preset | AbsRel all | AbsRel edge | AbsRel flat | DBE comp (px) | loss ms/step |")
    print("|---|---|---|---|---|---|")
    b = next(iter(results.values()))["before"]
    print(f"| (start: ViT-S zero-shot) | {b['abs_rel']:.4f} | {b['abs_rel_edge']:.4f} | {b['abs_rel_flat']:.4f} | "
          f"{b['dbe_comp']:.2f} | - |")
    for k, r in results.items():
        f = r["after"]
        print(f"| {k} | {f['abs_rel']:.4f} | {f['abs_rel_edge']:.4f} | {f['abs_rel_flat']:.4f} | {f['dbe_comp']:.2f} | "
              f"{r['loss_ms']:.1f} |")


if __name__ == "__main__":
    main()
