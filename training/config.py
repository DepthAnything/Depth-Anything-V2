"""Experiment config: JSON file deep-merged over DEFAULTS, then `--set a.b=value` overrides.

Every field the team needs lives here, so an experiment is fully described by the resolved
config.json written next to its outputs.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

DEFAULTS = {
    "exp_name": None,            # default: config file stem
    "owner": "D",
    "note": "",                  # 一句觀察，會寫進實驗紀錄
    "seed": 0,
    "output_root": "outputs",
    "model": {
        "encoder": "vits",
        "pretrained": "checkpoints/depth_anything_v2_{encoder}.pth",
    },
    "data": {
        "root": "data/flsea_vi",
        "train_manifest": "splits/train.jsonl",
        "epoch_samples": None,   # C: repeat L to match the full train-set step budget
        "pseudo_dir": None,      # C: completed raw-disparity cache for this seed
        "val_list": "splits/val.txt",
        "test_list": "splits/test.txt",
        "input_size": 392,       # 訓練裁切與推論解析度（392 消融／518 整合版）
        "num_workers": 6,
        "train_limit": None,     # 只取 train 前 N 筆（過擬合測試／煙霧測試）
        "train_stride": 1,       # train_limit 時每隔幾筆取一筆
        "val_on_train": False,   # 驗證改用同一批 train 影像（過擬合測試用）
        "val_limit": None,       # 只評估 val 前 N 張（快速檢查用，正式實驗不可設）
    },
    "loss": {"preset": "ssi_gm"},  # A 的 build_loss 參數；ssi_gm = 論文設定 = 全組 baseline
    "optim": {
        "batch_size": 8,         # 有效 batch（每次參數更新看到的影像數）
        "accum_steps": 1,        # 梯度累積：每次餵 batch_size/accum_steps 張，累積後才更新
        "epochs": 5,
        "encoder_lr": 5e-6,      # DA V2 論文：編碼器 5e-6
        "decoder_lr_mult": 10.0, # 解碼器 = encoder_lr × 此倍率（論文 10×）
        "weight_decay": 0.01,
        "betas": [0.9, 0.999],
        "grad_clip": None,
        "layer_decay": 1.0,      # <1 時啟用 layer-wise lr decay（1.0 = 關閉）
    },
    "sched": {
        "type": "poly",          # poly | cosine | constant
        "power": 0.9,
        "warmup_steps": 0,
        "min_lr_ratio": 0.0,
    },
    "freeze": {
        "mode": "none",          # none（全部微調）| decoder_only | partial
        "trainable_last_blocks": None,  # partial：只訓練編碼器最後 k 個 block（+norm）
    },
    "lora": {                    # B：LoRA
        "enabled": False, "r": 8, "alpha": 16, "targets": ["q", "v"],
        "blocks": None, "lr": 1e-4, "dropout": 0.0,
    },
    "se": {                      # B：解碼器通道注意力（預留欄位）
        "enabled": False, "reduction": 4, "lr": None,
    },
    "train": {
        "amp": "bf16",           # bf16 | fp16 | none
        "deterministic": True,
        "log_every": 50,
        "eval_every_epochs": 1,
        "max_steps": None,       # 煙霧測試用：跑到這一步就停
        "save_last": True,
    },
    "eval": {"preset": "flsea", "align": "lsq_disp"},
}


def deep_merge(base: dict, over: dict, path: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k.startswith("_"):            # "_comment" 之類的說明欄位
            continue
        if k not in out:
            raise KeyError(f"Unknown config key: {path}{k}")
        if isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v, f"{path}{k}.")
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """overrides like ["optim.encoder_lr=1e-5", "lora.enabled=true", "lora.targets=[\"q\",\"v\"]"]."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        key, sep, val = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects key=value, got {item!r}")
        node, parts = cfg, key.split(".")
        for p in parts[:-1]:
            if p not in node or not isinstance(node[p], dict):
                raise KeyError(f"Unknown config key: {key}")
            node = node[p]
        if parts[-1] not in node and not (parts[0] == "loss"):
            raise KeyError(f"Unknown config key: {key}")
        node[parts[-1]] = _parse_value(val)
    return cfg


def validate(cfg: dict):
    n = cfg["data"]["epoch_samples"]
    if n is not None and (type(n) is not int or n < cfg["optim"]["batch_size"]):
        raise ValueError("data.epoch_samples must provide at least one effective batch")
    if cfg["data"]["input_size"] % 14:
        raise ValueError("data.input_size must be a multiple of 14")
    if cfg["train"]["amp"] not in ("bf16", "fp16", "none"):
        raise ValueError("train.amp must be bf16, fp16 or none")
    if cfg["sched"]["type"] not in ("poly", "cosine", "constant"):
        raise ValueError("sched.type must be poly, cosine or constant")
    fm = cfg["freeze"]["mode"]
    if fm not in ("none", "decoder_only", "partial"):
        raise ValueError("freeze.mode must be none, decoder_only or partial")
    if fm == "partial" and not cfg["freeze"]["trainable_last_blocks"]:
        raise ValueError("freeze.mode=partial needs freeze.trainable_last_blocks")
    if cfg["lora"]["enabled"] and fm != "none":
        raise ValueError("LoRA already freezes the encoder; keep freeze.mode=none")
    if cfg["optim"]["batch_size"] % cfg["optim"]["accum_steps"]:
        raise ValueError("optim.batch_size must be divisible by optim.accum_steps")
    if not 0 < cfg["optim"]["layer_decay"] <= 1:
        raise ValueError("optim.layer_decay must be in (0, 1]")


def load_config(path: str | None, overrides: list[str] | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        cfg = deep_merge(cfg, json.loads(Path(path).read_text(encoding="utf-8")))
        if cfg["exp_name"] is None:
            cfg["exp_name"] = Path(path).stem
    cfg = apply_overrides(cfg, overrides)
    if cfg["exp_name"] is None:
        cfg["exp_name"] = "unnamed"
    cfg["model"]["pretrained"] = (cfg["model"]["pretrained"] or "").format(encoder=cfg["model"]["encoder"]) or None
    validate(cfg)
    return cfg
