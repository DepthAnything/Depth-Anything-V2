"""Losses for relative (affine-invariant) inverse depth -- loss line (owner: A).

Team conventions (same as evaluation/):
  * pred : raw Depth Anything V2 output = affine-invariant DISPARITY, (B,H,W) or (B,1,H,W).
  * gt   : depth in METRES from C's loader (gt_type="depth"), or a disparity map such
           as a teacher pseudo label (gt_type="disparity").
  * mask : valid pixels (B,H,W) bool. If None: finite & gt > 0. NaN/inf/0 in invalid
           pixels are allowed and never reach the arithmetic.
All terms are computed in disparity space, per image, then averaged over the batch.

  L = w_ssi * L_ssi + w_gm * L_gm + w_edge * L_edge

L_ssi  scale-and-shift-invariant MAE (MiDaS; Depth Anything V1 eq. 1-2). Each image's
       prediction and target are normalised by median and mean absolute deviation
       (align="median"), or the prediction is least-squares fitted to the target
       (align="lstsq"). Optional `trim` drops the largest residual fraction per image
       (DAv2 uses 10% on pseudo labels).
L_gm   multi-scale gradient matching on the normalised residual R = p - g (MiDaS,
       4 scales). Normalised by the number of valid pixels, so thin depth edges are a
       tiny share of it. DAv2 uses L_ssi : L_gm = 1 : 2.
L_edge edge-aware gradient matching (ours): the same residual-gradient penalty, but
       weighted by an edge map E and normalised by sum(E), so it measures the error at
       depth discontinuities only and is not diluted by the large flat seafloor.
       edge_source="gt"   : E = 1 where |grad(median/MAD-normalised GT disparity)| >= edge_tau,
                            dilated by edge_dilate px (depth discontinuities).
       edge_source="image": E = strongest edge_image_frac of blurred Sobel magnitude of the
                            grey input image (pass image=...), for comparison: image edges
                            include texture, depth edges do not.
       With w_edge = 0 the loss is exactly the MiDaS / DAv2 loss.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- helpers
def to_disparity(gt: torch.Tensor, mask: torch.Tensor, gt_type: str = "depth") -> torch.Tensor:
    """Target disparity, exactly 0 on invalid pixels (no NaN/inf can leak out)."""
    safe = torch.where(mask, gt, torch.ones_like(gt))
    if gt_type == "depth":
        disp = 1.0 / safe.clamp(min=1e-6)
    elif gt_type == "disparity":
        disp = safe
    else:
        raise ValueError(f"gt_type must be 'depth' or 'disparity', got {gt_type!r}")
    return torch.where(mask, disp, torch.zeros_like(disp))


def masked_median_mad(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6):
    """Per-image median t and mean absolute deviation s over valid pixels."""
    B = x.shape[0]
    xf, mf = x.reshape(B, -1), mask.reshape(B, -1)
    n = mf.sum(1)
    # Same value as torch.nanmedian (lower median of the valid pixels), but via a stable sort:
    # nanmedian picks an arbitrary index among tied values on CUDA, and under bf16 autocast
    # ties are common, so the gradient landed on a different pixel every run (D, 12/12).
    srt = torch.sort(xf.masked_fill(~mf, float("inf")), dim=1, stable=True).values
    t = srt.gather(1, ((n - 1) // 2).clamp(min=0)[:, None])[:, 0]
    t = torch.where(n > 0, t, torch.zeros_like(t))
    dev = torch.where(mf, (xf - t[:, None]).abs(), torch.zeros_like(xf))
    s = dev.sum(1) / n.clamp(min=1)
    s = torch.where(n > 0, s, torch.ones_like(s)) + eps
    return t, s


def normalize_median_mad(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    t, s = masked_median_mad(x, mask)
    return torch.where(mask, (x - t[:, None, None]) / s[:, None, None], torch.zeros_like(x))


def align_lstsq(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    """Per-image s, t minimising sum_mask (s * pred + t - target)^2 (closed form, MiDaS)."""
    B = pred.shape[0]
    p = pred.reshape(B, -1).double()
    g = target.reshape(B, -1).double()
    m = mask.reshape(B, -1).double()
    a00, a01, a11 = (m * p * p).sum(1), (m * p).sum(1), m.sum(1)
    b0, b1 = (m * p * g).sum(1), (m * g).sum(1)
    det = a00 * a11 - a01 * a01
    ok = det.abs() > 1e-12 * (a00 * a11).clamp(min=1e-30)
    det = torch.where(ok, det, torch.ones_like(det))
    s = torch.where(ok, (a11 * b0 - a01 * b1) / det, torch.ones_like(det))
    t = torch.where(ok, (-a01 * b0 + a00 * b1) / det, torch.zeros_like(det))
    return s.to(pred.dtype), t.to(pred.dtype)


def _pair_diffs(r: torch.Tensor, m: torch.Tensor):
    """Forward differences along x and y, with masks requiring both pixels valid."""
    gx = (r[:, :, 1:] - r[:, :, :-1]).abs()
    gy = (r[:, 1:, :] - r[:, :-1, :]).abs()
    mx = m[:, :, 1:] & m[:, :, :-1]
    my = m[:, 1:, :] & m[:, :-1, :]
    return gx, mx, gy, my


# ----------------------------------------------------------------------------- terms
def ssi_loss(p: torch.Tensor, g: torch.Tensor, mask: torch.Tensor, trim: float = 0.0) -> torch.Tensor:
    """Mean |p - g| over valid pixels; with trim > 0 the largest `trim` fraction per image is dropped."""
    res = torch.where(mask, (p - g).abs(), torch.zeros_like(p))
    if trim <= 0:
        return res.sum() / mask.sum().clamp(min=1)
    B = res.shape[0]
    r = res.reshape(B, -1).masked_fill(~mask.reshape(B, -1), float("inf"))
    r_sorted, _ = torch.sort(r, dim=1)
    k = torch.floor((1.0 - trim) * mask.reshape(B, -1).sum(1)).long()
    keep = torch.arange(r.shape[1], device=r.device)[None, :] < k[:, None]
    return torch.where(keep, r_sorted, torch.zeros_like(r_sorted)).sum() / k.sum().clamp(min=1)


def gradient_matching_loss(p, g, mask, scales: int = 4) -> torch.Tensor:
    """MiDaS multi-scale gradient matching; each scale normalised by its valid-pixel count."""
    total = p.new_zeros(())
    for k in range(scales):
        s = 2 ** k
        pk, gk, mk = p[:, ::s, ::s], g[:, ::s, ::s], mask[:, ::s, ::s]
        r = torch.where(mk, pk - gk, torch.zeros_like(pk))
        gx, mx, gy, my = _pair_diffs(r, mk)
        num = torch.where(mx, gx, torch.zeros_like(gx)).sum() + torch.where(my, gy, torch.zeros_like(gy)).sum()
        total = total + num / mk.sum().clamp(min=1)
    return total


def edge_map(x_norm: torch.Tensor, mask: torch.Tensor, tau: float, dilate: int = 1) -> torch.Tensor:
    """Binary edge band (float 0/1): |forward diff| >= tau between two valid pixels, both
    pixels of the pair marked, then dilated by `dilate` px. x_norm should be scale-free
    (e.g. median/MAD normalised) so one tau works for every image."""
    gx, mx, gy, my = _pair_diffs(x_norm, mask)
    ex = (mx & (gx >= tau)).float()
    ey = (my & (gy >= tau)).float()
    e = torch.zeros_like(x_norm)
    e[:, :, 1:] = torch.maximum(e[:, :, 1:], ex)
    e[:, :, :-1] = torch.maximum(e[:, :, :-1], ex)
    e[:, 1:, :] = torch.maximum(e[:, 1:, :], ey)
    e[:, :-1, :] = torch.maximum(e[:, :-1, :], ey)
    if dilate > 0:
        e = F.max_pool2d(e[:, None], 2 * dilate + 1, stride=1, padding=dilate)[:, 0]
    return e * mask.float()


def edge_gradient_loss(p, g, mask, edge: torch.Tensor, scales: int = 4) -> torch.Tensor:
    """Residual-gradient penalty weighted by the edge map, normalised by edge mass per scale."""
    total = p.new_zeros(())
    for k in range(scales):
        s = 2 ** k
        pk, gk, mk = p[:, ::s, ::s], g[:, ::s, ::s], mask[:, ::s, ::s]
        # max-pool keeps 1-px edges alive at coarse scales; ceil_mode matches the ::s slicing size
        ek = edge if s == 1 else F.max_pool2d(edge[:, None], s, stride=s, ceil_mode=True)[:, 0]
        ek = ek * mk.float()
        r = torch.where(mk, pk - gk, torch.zeros_like(pk))
        gx, mx, gy, my = _pair_diffs(r, mk)
        wx = torch.maximum(ek[:, :, 1:], ek[:, :, :-1]) * mx.float()
        wy = torch.maximum(ek[:, 1:, :], ek[:, :-1, :]) * my.float()
        # weights are <= 1, so den == 0 exactly when there is no edge (then num == 0 too)
        den = (wx.sum() + wy.sum()).clamp(min=1.0)
        total = total + ((wx * gx).sum() + (wy * gy).sum()) / den
    return total


def image_gray(image: torch.Tensor) -> torch.Tensor:
    """(B,3,H,W) normalised RGB -> (B,H,W) luminance (any affine colour normalisation is fine)."""
    w = image.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (image.float() * w).sum(1)


def image_edge_map(gray: torch.Tensor, mask: torch.Tensor, frac: float = 0.1, sigma: float = 1.5,
                   dilate: int = 1) -> torch.Tensor:
    """Edges of the input image: Gaussian blur, Sobel magnitude, keep the strongest `frac`
    of valid pixels per image. A fixed threshold does not work here: texture, particles
    and haze change gradient statistics from frame to frame, and raw gradients of a
    textured image exceed any small threshold almost everywhere."""
    r = max(1, int(round(3 * sigma)))
    xs = torch.arange(-r, r + 1, device=gray.device, dtype=gray.dtype)
    k1 = torch.exp(-0.5 * (xs / sigma) ** 2)
    k1 = k1 / k1.sum()
    x = gray[:, None]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k1.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k1.view(1, 1, -1, 1))
    sob = gray.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(xp, sob.view(1, 1, 3, 3))
    gy = F.conv2d(xp, sob.t().reshape(1, 1, 3, 3))
    mag = torch.sqrt(gx ** 2 + gy ** 2)[:, 0]
    e = torch.zeros_like(mag)
    for b in range(mag.shape[0]):
        v = mag[b][mask[b]]
        if v.numel() > 0:
            thr = torch.quantile(v.float(), 1.0 - frac)
            e[b] = ((mag[b] >= thr) & mask[b]).float()
    if dilate > 0:
        e = F.max_pool2d(e[:, None], 2 * dilate + 1, stride=1, padding=dilate)[:, 0]
    return e * mask.float()


# ----------------------------------------------------------------------------- module
class DepthLoss(nn.Module):
    def __init__(self, w_ssi: float = 1.0, w_gm: float = 2.0, w_edge: float = 0.0, align: str = "median",
                 gm_scales: int = 4, trim: float = 0.0, edge_source: str = "gt", edge_tau: float = 0.5,
                 edge_dilate: int = 1, edge_image_frac: float = 0.1, min_valid: int = 64):
        super().__init__()
        if align not in ("median", "lstsq"):
            raise ValueError("align must be 'median' or 'lstsq'")
        if edge_source not in ("gt", "image"):
            raise ValueError("edge_source must be 'gt' or 'image'")
        self.w_ssi, self.w_gm, self.w_edge = w_ssi, w_gm, w_edge
        self.align, self.gm_scales, self.trim = align, gm_scales, trim
        self.edge_source, self.edge_tau, self.edge_dilate = edge_source, edge_tau, edge_dilate
        self.edge_image_frac = edge_image_frac
        self.min_valid = min_valid

    def extra_repr(self):
        return (f"w_ssi={self.w_ssi}, w_gm={self.w_gm}, w_edge={self.w_edge}, align={self.align}, "
                f"trim={self.trim}, edge_source={self.edge_source}, edge_tau={self.edge_tau}, "
                f"edge_dilate={self.edge_dilate}")

    def forward(self, pred, gt, mask=None, gt_type: str = "depth", image=None):
        """Returns (loss, logs). logs holds detached floats for logging."""
        if pred.dim() == 4:
            pred = pred[:, 0]
        if gt.dim() == 4:
            gt = gt[:, 0]
        pred, gt = pred.float(), gt.float()
        if pred.shape[-2:] != gt.shape[-2:]:
            pred = F.interpolate(pred[:, None], gt.shape[-2:], mode="bilinear", align_corners=True)[:, 0]
        if mask is None:
            mask = torch.isfinite(gt) & (gt > 0)
        else:
            if mask.dim() == 4:
                mask = mask[:, 0]
            mask = mask.bool() & torch.isfinite(gt)
        n = mask.flatten(1).sum(1)
        mask = mask & (n >= self.min_valid)[:, None, None]   # drop images with too few valid px

        target = to_disparity(gt, mask, gt_type)
        g_norm = normalize_median_mad(target, mask)
        if self.align == "median":
            p, g = normalize_median_mad(pred, mask), g_norm
        else:
            s, t = align_lstsq(pred, target, mask)
            p, g = s[:, None, None] * pred + t[:, None, None], target

        zero = pred.new_zeros(())
        ssi = ssi_loss(p, g, mask, self.trim) if self.w_ssi > 0 else zero
        gm = gradient_matching_loss(p, g, mask, self.gm_scales) if self.w_gm > 0 else zero
        edge, edge_frac = zero, zero
        if self.w_edge > 0:
            if self.edge_source == "gt":
                e = edge_map(g_norm.detach(), mask, self.edge_tau, self.edge_dilate)
            else:
                if image is None:
                    raise ValueError("edge_source='image' needs image=(B,3,H,W)")
                gray = image_gray(image.detach())
                if gray.shape[-2:] != mask.shape[-2:]:
                    gray = F.interpolate(gray[:, None], mask.shape[-2:], mode="bilinear", align_corners=True)[:, 0]
                e = image_edge_map(gray, mask, self.edge_image_frac, dilate=self.edge_dilate)
            edge = edge_gradient_loss(p, g, mask, e, self.gm_scales)
            edge_frac = e.sum() / mask.sum().clamp(min=1)
        loss = self.w_ssi * ssi + self.w_gm * gm + self.w_edge * edge
        logs = {"loss": loss.detach(), "ssi": ssi.detach(), "gm": gm.detach(), "edge": edge.detach(),
                "edge_frac": edge_frac.detach(), "valid_frac": mask.float().mean().detach()}
        return loss, {k: float(v) for k, v in logs.items()}


# ----------------------------------------------------------------------------- presets
# Ablation groups of the loss line. Everything not listed keeps the DepthLoss default.
LOSS_PRESETS = {
    "ssi":          dict(w_ssi=1.0, w_gm=0.0, w_edge=0.0),   # L1: only L_ssi
    "ssi_gm":       dict(w_ssi=1.0, w_gm=2.0, w_edge=0.0),   # L2: paper loss (DAv2 1:2) = team baseline
    "ssi_gm_edge":  dict(w_ssi=1.0, w_gm=2.0, w_edge=1.0),   # L3: + edge-aware term (ours)
    "ssi_gm_iedge": dict(w_ssi=1.0, w_gm=2.0, w_edge=1.0, edge_source="image"),  # L3b: image edges
}


def build_loss(cfg=None, **overrides) -> DepthLoss:
    """build_loss("ssi_gm_edge", w_edge=2.0) or build_loss({"preset": "ssi_gm", "w_gm": 4.0})."""
    if cfg is None:
        cfg = {}
    if isinstance(cfg, str):
        cfg = {"preset": cfg}
    cfg = dict(cfg)
    preset = cfg.pop("preset", None)
    kwargs = dict(LOSS_PRESETS[preset]) if preset else {}
    kwargs.update(cfg)
    kwargs.update(overrides)
    return DepthLoss(**kwargs)
