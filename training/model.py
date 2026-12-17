"""Build DA V2, apply the freezing / LoRA / SE options and the optimizer parameter groups."""
from __future__ import annotations

import re

import torch

from depth_anything_v2.dpt import DepthAnythingV2

MODEL_CONFIGS = {   # 與 evaluation/zero_shot.py 相同
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}


def build_model(cfg: dict, load_pretrained: bool = True) -> torch.nn.Module:
    """Official DA V2 weights, then freeze / LoRA / SE as the config says.

    LoRA A-matrices are random: the caller seeds torch BEFORE calling this.
    """
    model = DepthAnythingV2(**MODEL_CONFIGS[cfg["model"]["encoder"]])
    if load_pretrained and cfg["model"]["pretrained"]:
        state = torch.load(cfg["model"]["pretrained"], map_location="cpu", weights_only=True)
        model.load_state_dict(state)

    fz = cfg["freeze"]
    enc = model.pretrained
    if fz["mode"] == "decoder_only":
        for p in enc.parameters():
            p.requires_grad = False
    elif fz["mode"] == "partial":
        k = int(fz["trainable_last_blocks"])
        n = len(enc.blocks)
        if not 0 < k <= n:
            raise ValueError(f"trainable_last_blocks must be in 1..{n}")
        for name, p in enc.named_parameters():
            m = re.match(r"blocks\.(\d+)\.", name)
            p.requires_grad = (m is not None and int(m.group(1)) >= n - k) or name.startswith("norm.")

    if cfg["lora"]["enabled"]:
        try:
            from depth_anything_v2.lora import add_lora   # B 的 lora 分支
        except ImportError as e:
            raise ImportError("lora.enabled=true 但找不到 depth_anything_v2/lora.py（B 的 lora 分支尚未合併）") from e
        lc = cfg["lora"]
        add_lora(model, r=lc["r"], alpha=lc["alpha"], targets=tuple(lc["targets"]),
                 blocks=lc["blocks"], dropout=lc["dropout"])

    if cfg["se"]["enabled"]:
        raise NotImplementedError("se.enabled=true：SE 模組由 B 實作，合併後在 training/model.py 接上")
    return model


def count_params(model: torch.nn.Module) -> dict:
    n = lambda ps: sum(p.numel() for p in ps)
    return {
        "total": n(model.parameters()),
        "trainable": n(p for p in model.parameters() if p.requires_grad),
        "encoder_trainable": n(p for k, p in model.named_parameters()
                               if k.startswith("pretrained.") and "lora_" not in k and p.requires_grad),
        "lora": n(p for k, p in model.named_parameters() if "lora_" in k),
        "decoder": n(model.depth_head.parameters()),
    }


def _encoder_layer_id(name: str, num_blocks: int) -> int:
    """0 = embeddings, i+1 = block i, num_blocks+1 = final norm (BEiT-style layer decay)."""
    name = name[len("pretrained."):]
    m = re.match(r"blocks\.(\d+)\.", name)
    if m:
        return int(m.group(1)) + 1
    if name.startswith(("cls_token", "pos_embed", "mask_token", "register_tokens", "patch_embed")):
        return 0
    return num_blocks + 1


def param_groups(model: torch.nn.Module, cfg: dict) -> list[dict]:
    """Encoder (optionally per-layer decayed), decoder, LoRA, SE: each group carries its own lr."""
    oc = cfg["optim"]
    enc_lr = oc["encoder_lr"]
    dec_lr = enc_lr * oc["decoder_lr_mult"]
    wd = oc["weight_decay"]
    decay = oc["layer_decay"]
    nb = len(model.pretrained.blocks)

    groups: dict[str, dict] = {}

    def add(key, p, lr, weight_decay):
        g = groups.setdefault(key, {"name": key, "params": [], "lr": lr, "weight_decay": weight_decay})
        g["params"].append(p)

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in name:
            add("lora", p, cfg["lora"]["lr"], 0.0)
        elif name.startswith("pretrained."):
            if decay < 1.0:
                lid = _encoder_layer_id(name, nb)
                add(f"encoder_l{lid:02d}", p, enc_lr * decay ** (nb + 1 - lid), wd)
            else:
                add("encoder", p, enc_lr, wd)
        elif ".se" in name or name.startswith("se"):
            add("se", p, cfg["se"]["lr"] or dec_lr, wd)
        else:
            add("decoder", p, dec_lr, wd)
    out = [groups[k] for k in sorted(groups)]
    for g in out:
        g["base_lr"] = g["lr"]
    return out
