"""Data plumbing around C's FLSea loader (metric_depth/dataset/flsea.py) and E's split lists."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, RandomSampler

from evaluation.datasets import read_list
from metric_depth.dataset.flsea import FLSea, seed_worker


def _subset_manifest(cfg: dict, out_dir: Path) -> str:
    """Write the first `train_limit` rows (every `train_stride`-th) to out_dir; return its path."""
    dc = cfg["data"]
    rows = [l for l in Path(dc["train_manifest"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = rows[::max(1, int(dc["train_stride"]))][: int(dc["train_limit"])]
    path = out_dir / "train_subset.jsonl"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return str(path)


def build_train_loader(cfg: dict, out_dir: Path) -> tuple[DataLoader, str]:
    dc = cfg["data"]
    manifest = _subset_manifest(cfg, out_dir) if dc["train_limit"] else dc["train_manifest"]
    size = (dc["input_size"], dc["input_size"])
    ds = FLSea(manifest, dc["root"], "train", size=size)
    if dc["pseudo_dir"]:
        from training.c_pseudo import combine
        ds = combine(ds, cfg)
    bs = cfg["optim"]["batch_size"] // cfg["optim"]["accum_steps"]   # micro-batch
    generator = torch.Generator().manual_seed(cfg["seed"])
    # Without replacement within each cycle. Reseeding loader.generator also
    # replays this sampler on resume. The full-data branch keeps its old order.
    sampler = None
    if dc["epoch_samples"] is not None:
        sampler = RandomSampler(ds, replacement=False, num_samples=dc["epoch_samples"], generator=generator)
    loader = DataLoader(
        ds, batch_size=bs, shuffle=sampler is None, sampler=sampler,
        drop_last=len(ds) >= bs or sampler is not None,
        num_workers=dc["num_workers"], pin_memory=True,
        # 不用 persistent_workers：每個 epoch 重建 worker，隨機裁切只由 seed+epoch 決定，
        # 從 last.pth 續跑才會和不中斷的結果逐位元相同。
        persistent_workers=False,
        worker_init_fn=seed_worker, generator=generator,
    )
    return loader, manifest


def eval_pairs(cfg: dict, split: str, train_manifest: str | None = None) -> list[tuple[str, str]]:
    """(rgb_path, gt_path) pairs in E's list format, for evaluation.evaluate()."""
    dc = cfg["data"]
    if split == "val" and dc["val_on_train"]:
        rows = [json.loads(l) for l in Path(train_manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
        pairs = [(str(Path(dc["root"]) / r["image"]), str(Path(dc["root"]) / r["depth"])) for r in rows]
    else:
        pairs = read_list(dc[f"{split}_list"], dc["root"])
    if split == "val" and dc["val_limit"]:
        pairs = pairs[: int(dc["val_limit"])]
    return pairs
