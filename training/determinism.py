"""Make DINOv2's positional-embedding interpolation backward deterministic.

`F.interpolate(mode="bicubic")` has no deterministic CUDA backward (atomicAdd), so two runs
with the same seed drift apart from the first step. The interpolation is a fixed linear map
M (out_pixels x in_pixels) per size, so the backward is just grad_in = grad_out @ M -- a
plain matmul, which is deterministic.

The forward still calls F.interpolate with the original arguments, so outputs (and the
zero-shot numbers) are bit-identical to the unpatched model; only the gradient path changes.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_MATS: dict = {}


def _interp_matrix(h_in, w_in, kwargs, device) -> torch.Tensor:
    key = (h_in, w_in, tuple(sorted(kwargs.items())), str(device))
    if key not in _MATS:
        n = h_in * w_in
        basis = torch.eye(n, dtype=torch.float64).reshape(1, n, h_in, w_in)
        out = F.interpolate(basis, **kwargs)                      # (1, n, h_out, w_out), CPU float64
        _MATS[key] = out.reshape(n, -1).t().contiguous().float().to(device)   # (out_px, in_px)
    return _MATS[key]


class _DeterministicInterp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kwargs):
        ctx.in_shape = x.shape
        ctx.kwargs = kwargs
        return F.interpolate(x, **kwargs)

    @staticmethod
    def backward(ctx, g):
        b, c, h_in, w_in = ctx.in_shape
        m = _interp_matrix(h_in, w_in, ctx.kwargs, g.device)
        gi = g.float().reshape(b * c, -1) @ m                     # (b*c, in_px)
        return gi.reshape(ctx.in_shape).to(g.dtype), None


def interpolate_pos_encoding(self, x, w, h):
    """Copy of DinoVisionTransformer.interpolate_pos_encoding using _DeterministicInterp."""
    previous_dtype = x.dtype
    npatch = x.shape[1] - 1
    N = self.pos_embed.shape[1] - 1
    if npatch == N and w == h:
        return self.pos_embed
    pos_embed = self.pos_embed.float()
    class_pos_embed = pos_embed[:, 0]
    patch_pos_embed = pos_embed[:, 1:]
    dim = x.shape[-1]
    w0 = w // self.patch_size + self.interpolate_offset
    h0 = h // self.patch_size + self.interpolate_offset
    sqrt_N = math.sqrt(N)
    sx, sy = float(w0) / sqrt_N, float(h0) / sqrt_N
    kwargs = {"scale_factor": (sx, sy), "mode": "bicubic", "antialias": self.interpolate_antialias}
    src = patch_pos_embed.reshape(1, int(sqrt_N), int(sqrt_N), dim).permute(0, 3, 1, 2)
    if torch.is_grad_enabled() and src.requires_grad:
        patch_pos_embed = _DeterministicInterp.apply(src, kwargs)
    else:
        patch_pos_embed = F.interpolate(src, **kwargs)
    assert int(w0) == patch_pos_embed.shape[-2]
    assert int(h0) == patch_pos_embed.shape[-1]
    patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
    return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1).to(previous_dtype)


def patch_dinov2():
    from depth_anything_v2.dinov2 import DinoVisionTransformer
    DinoVisionTransformer.interpolate_pos_encoding = interpolate_pos_encoding


def _self_test():
    """Forward bit-identical, gradient equal to autograd's (up to fp32 rounding)."""
    torch.manual_seed(0)
    src = torch.randn(1, 8, 37, 37, dtype=torch.float32, device="cuda" if torch.cuda.is_available() else "cpu",
                      requires_grad=True)
    kw = {"scale_factor": (28.1 / 37, 28.1 / 37), "mode": "bicubic", "antialias": False}
    ref = F.interpolate(src, **kw)
    out = _DeterministicInterp.apply(src, kw)
    assert torch.equal(ref, out), "forward differs"
    g = torch.randn_like(ref)
    (ga,) = torch.autograd.grad(ref, src, g)
    (gb,) = torch.autograd.grad(out, src, g)
    err = (ga - gb).abs().max().item()
    assert err < 1e-4, err
    print(f"deterministic interp OK (max grad diff {err:.2e})")


if __name__ == "__main__":
    _self_test()
