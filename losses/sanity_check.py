"""Loss-line checks on random tensors (A, day 1-2). No data or GPU needed.

python -m losses.sanity_check

 1. perfect prediction up to scale & shift -> every term ~0 (median and lstsq align)
 2. random prediction -> clearly > 0
 3. garbage (incl. NaN/inf) in invalid pixels changes neither loss nor gradients
 4. all-invalid batch -> loss 0, finite gradients
 5. depth input == 1/depth given as disparity
 6. per-image scale/shift invariance inside a batch
 7. w_edge = 0 reproduces the plain MiDaS/DAv2 loss exactly
 8. edge term reacts to a blurred depth step much more than L_gm does
 9. edge map finds a step, ignores a smooth ramp, ignores invalid borders
10. trim limits the effect of label outliers
11. bf16 / (B,1,H,W) / mismatched-resolution inputs work
"""
from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

from losses.depth_losses import (DepthLoss, build_loss, edge_map, image_edge_map, image_gray, normalize_median_mad,
                                 to_disparity)

_failed = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        _failed.append(name)


def scene(B=3, H=96, W=128, seed=0):
    """Depth in metres: smooth slope + a rectangular 'rock' in front, 15% invalid, NaN rows."""
    g = torch.Generator().manual_seed(seed)
    yy = torch.linspace(0, 1, H).view(H, 1).expand(H, W)
    depth = (8.0 - 6.0 * yy).expand(B, H, W).clone()               # far at top, near at bottom
    depth[:, H // 3:2 * H // 3, W // 3:2 * W // 3] = 1.5             # near object -> depth step
    depth *= (1 + 0.2 * torch.rand(B, 1, 1, generator=g))
    invalid = torch.rand(B, H, W, generator=g) < 0.15
    depth[invalid] = 0.0
    depth[:, :3] = float("nan")
    depth[:, -2:, :5] = float("inf")
    mask = torch.isfinite(depth) & (depth > 0)
    return depth, mask, g


def main():
    torch.manual_seed(0)
    depth, mask, g = scene()
    disp = to_disparity(depth, mask, "depth")
    full = DepthLoss(w_ssi=1, w_gm=2, w_edge=1)

    # 1 -------------------------------------------------------------------------
    for align in ("median", "lstsq"):
        crit = DepthLoss(w_ssi=1, w_gm=2, w_edge=1, align=align)
        loss, logs = crit(3.0 * disp + 0.4, depth, mask)
        check(f"affine copy -> ~0 ({align})", loss.item() < 1e-4,
              f"loss {loss.item():.1e} (ssi {logs['ssi']:.1e}, gm {logs['gm']:.1e}, edge {logs['edge']:.1e})")

    # 2 -------------------------------------------------------------------------
    rnd = torch.rand(depth.shape, generator=g)
    loss_rnd, logs_rnd = full(rnd, depth, mask)
    check("random prediction -> clearly > 0", loss_rnd.item() > 0.5,
          f"loss {loss_rnd.item():.3f} (ssi {logs_rnd['ssi']:.3f}, gm {logs_rnd['gm']:.3f}, edge {logs_rnd['edge']:.3f})")

    # 3 -------------------------------------------------------------------------
    pred = (rnd + 2 * disp).requires_grad_()
    l1, _ = full(pred, depth, mask)
    l1.backward()
    g1 = pred.grad.clone()
    pred2 = pred.detach().clone()
    pred2[~mask] = torch.randn(int((~mask).sum()), generator=g) * 1e4
    pred2.requires_grad_()
    depth2 = depth.clone()
    depth2[~mask] = torch.tensor([float("nan"), float("inf"), -5.0, 0.0])[torch.randint(0, 4, (int((~mask).sum()),),
                                                                                           generator=g)]
    l2, _ = full(pred2, depth2, mask)
    l2.backward()
    same_loss = abs(l1.item() - l2.item()) < 1e-5
    same_grad = torch.allclose(g1[mask], pred2.grad[mask], atol=1e-6) and torch.isfinite(pred2.grad).all()
    check("garbage/NaN in invalid px: same loss", same_loss, f"{l1.item():.6f} vs {l2.item():.6f}")
    check("garbage/NaN in invalid px: same & finite grads", bool(same_grad),
          f"max grad on invalid {pred2.grad[~mask].abs().max().item():.1e}")

    # 4 -------------------------------------------------------------------------
    p0 = rnd.clone().requires_grad_()
    l0, _ = full(p0, depth, torch.zeros_like(mask))
    l0.backward()
    check("all-invalid batch -> 0 and finite grads", l0.item() == 0.0 and torch.isfinite(p0.grad).all().item(),
          f"loss {l0.item()}")

    # 5 -------------------------------------------------------------------------
    la, _ = full(pred.detach(), depth, mask, gt_type="depth")
    lb, _ = full(pred.detach(), torch.where(mask, 1.0 / depth.clamp(min=1e-6), torch.zeros_like(depth)), mask,
                 gt_type="disparity")
    check("gt_type depth == 1/depth as disparity", abs(la.item() - lb.item()) < 1e-5, f"{la.item():.6f} vs {lb.item():.6f}")

    # 6 -------------------------------------------------------------------------
    scaled = pred.detach().clone()
    scaled[1] = 7.0 * scaled[1] + 3.0
    ls, _ = full(scaled, depth, mask)
    check("per-image scale/shift invariance", abs(ls.item() - la.item()) < 1e-4, f"{la.item():.6f} vs {ls.item():.6f}")

    # 7 -------------------------------------------------------------------------
    base = DepthLoss(w_ssi=1, w_gm=2, w_edge=0)(pred.detach(), depth, mask)[0]
    preset = build_loss("ssi_gm")(pred.detach(), depth, mask)[0]
    check("w_edge=0 == MiDaS/DAv2 loss == preset ssi_gm", abs(base.item() - preset.item()) < 1e-7,
          f"{base.item():.6f}")

    # 8 -------------------------------------------------------------------------
    # selectivity: edge/gm ratio for an error AT edges (blur) vs an error everywhere (noise)
    blurred = F.avg_pool2d(disp[:, None], 9, stride=1, padding=4, count_include_pad=False)[:, 0]
    _, lg = DepthLoss(w_ssi=1, w_gm=2, w_edge=1)(blurred, depth, mask)
    sharp_noise = disp + 0.02 * disp.std() * torch.randn(disp.shape, generator=g)
    _, ln = DepthLoss(w_ssi=1, w_gm=2, w_edge=1)(sharp_noise, depth, mask)
    r_blur = lg["edge"] / max(lg["gm"], 1e-12)
    r_noise = ln["edge"] / max(ln["gm"], 1e-12)
    check("edge term is selective to errors at depth edges", r_blur > 3 * r_noise,
          f"edge/gm: blurred step {r_blur:.2f} vs uniform noise {r_noise:.2f} (x{r_blur / r_noise:.1f}), "
          f"edge px {100 * lg['edge_frac']:.1f}%")

    # 9 -------------------------------------------------------------------------
    H, W = 64, 64
    step = torch.ones(1, H, W)
    step[:, :, W // 2:] = 4.0
    ramp = torch.linspace(1, 4, W).view(1, 1, W).expand(1, H, W).clone()
    m = torch.ones(1, H, W, dtype=torch.bool)
    e_step = edge_map(normalize_median_mad(step, m), m, tau=0.5, dilate=1)
    e_ramp = edge_map(normalize_median_mad(ramp, m), m, tau=0.5, dilate=1)
    cols = e_step[0].sum(0).nonzero().flatten().tolist()
    check("edge map: step found as a 4-px band", cols == [W // 2 - 2, W // 2 - 1, W // 2, W // 2 + 1], f"cols {cols}")
    check("edge map: smooth ramp gives no edges", e_ramp.sum().item() == 0)
    m_hole = m.clone()
    m_hole[:, :, :W // 4] = False
    flat = torch.ones(1, H, W)
    e_hole = edge_map(normalize_median_mad(flat, m_hole), m_hole, tau=0.5, dilate=1)
    check("edge map: invalid border is not an edge", e_hole.sum().item() == 0)

    # 10 ------------------------------------------------------------------------
    noisy_gt = depth.clone()
    outl = (torch.rand(depth.shape, generator=g) < 0.05) & mask
    noisy_gt[outl] *= 5.0
    clean = DepthLoss(w_gm=0)(disp, depth, mask)[0].item()
    no_trim = DepthLoss(w_gm=0)(disp, noisy_gt, mask)[0].item()
    trim = DepthLoss(w_gm=0, trim=0.1)(disp, noisy_gt, mask)[0].item()
    # not to ~0: the outliers also move each image's median/MAD, which shifts every residual a little
    check("trim 10% reduces the effect of 5% label outliers", trim < 0.7 * no_trim,
          f"clean {clean:.4f}, outliers {no_trim:.4f}, outliers+trim {trim:.4f}")

    # 11 ------------------------------------------------------------------------
    lbf, _ = full(pred.detach().bfloat16(), depth, mask)
    check("bf16 prediction", torch.isfinite(lbf).item() and abs(lbf.item() - la.item()) < 0.05 * la.item(),
          f"{lbf.item():.4f} vs fp32 {la.item():.4f}")
    l4d, _ = full(pred.detach()[:, None], depth[:, None], mask[:, None])
    check("(B,1,H,W) inputs", abs(l4d.item() - la.item()) < 1e-6)
    small = F.interpolate(pred.detach()[:, None], scale_factor=0.5, mode="bilinear", align_corners=True)[:, 0]
    lsm, _ = full(small, depth, mask)
    check("low-res prediction is upsampled to GT size", torch.isfinite(lsm).item(), f"{lsm.item():.4f}")
    # image with the same rectangle as the depth step, plus mild texture noise
    B, H, W = depth.shape
    img = 0.3 * torch.randn(B, 3, H, W, generator=g)
    img[:, :, H // 3:2 * H // 3, W // 3:2 * W // 3] += 1.0
    e_img = image_edge_map(image_gray(img), mask, frac=0.05, dilate=0).bool()
    inner = torch.zeros(B, H, W, dtype=torch.bool)
    outer = torch.zeros(B, H, W, dtype=torch.bool)
    outer[:, H // 3 - 3:2 * H // 3 + 3, W // 3 - 3:2 * W // 3 + 3] = True
    inner[:, H // 3 + 3:2 * H // 3 - 3, W // 3 + 3:2 * W // 3 - 3] = True
    border = outer & ~inner
    precision = (e_img & border).sum().item() / max(e_img.sum().item(), 1)
    check("image edges (blur + top 5%) land on the object border despite texture", precision > 0.8,
          f"{100 * precision:.0f}% of edge px within 3 px of the border")
    lim, lgim = build_loss("ssi_gm_iedge")(pred.detach(), depth, mask, image=img)
    check("image-edge loss variant runs", torch.isfinite(lim).item(), f"edge px (top 10%, dilated) "
          f"{100 * lgim['edge_frac']:.1f}%")

    print(f"\n{'ALL PASSED' if not _failed else 'FAILED: ' + ', '.join(_failed)}")
    sys.exit(1 if _failed else 0)


if __name__ == "__main__":
    main()
