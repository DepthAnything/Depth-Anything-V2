"""Train-only raw teacher disparities for the C line. No U depth paths are accepted."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset

from metric_depth.dataset.transform import NormalizeImage, PrepareForNet, Resize

BUDGET = Path("splits/c20")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(2**20), b""):
            h.update(part)
    return h.hexdigest()


def budget():
    meta = json.loads((BUDGET/"summary.json").read_bytes())
    for name in ("labeled", "unlabeled"):
        if digest(BUDGET/f"{name}.jsonl") != meta[f"{name}_sha256"]:
            raise ValueError(f"Changed C {name} manifest")
    return meta


def pool_for(cfg):
    dc = cfg["data"]
    meta = budget()
    if digest(dc["train_manifest"]) != meta["labeled_sha256"] or dc["train_limit"] or dc["val_on_train"]:
        raise ValueError("Pseudo supervision needs the complete, fixed L-only manifest")
    rows = [json.loads(line) for line in (BUDGET/"unlabeled.jsonl").read_bytes().splitlines()]
    return RGBPool(rows, dc["root"], dc["input_size"])


class RGBPool(Dataset):
    """Resize and normalize exactly as the L loader does, before random crop."""
    def __init__(self, rows, root, size):
        self.rows = rows
        self.root = Path(root).resolve()
        self.size = size
        ids = set()
        for r in rows:
            if set(r) != {"sequence","frame_id","image","sample_id","split"} or r["split"] != "train":
                raise ValueError("Only RGB-only train records are permitted")
            seq, stamp = r["sequence"], r["frame_id"]
            if (not re.fullmatch(r"(?:canyons|red_sea)/[a-z_]+", seq) or not stamp.isdecimal()
                    or r["sample_id"] != f"{seq}/{stamp}" or r["image"] != f"{seq}/imgs/{stamp}.tiff"
                    or r["sample_id"] in ids or not (self.root/r["image"]).resolve().is_relative_to(self.root)):
                raise ValueError("Invalid or duplicate U frame")
            ids.add(r["sample_id"])
        self.resize = Resize(width=size, height=size, resize_target=False, keep_aspect_ratio=True,
                             ensure_multiple_of=14, resize_method="lower_bound",
                             image_interpolation_method=cv2.INTER_CUBIC)
        self.normalize = NormalizeImage(mean=[.485,.456,.406],std=[.229,.224,.225])
        self.prepare = PrepareForNet()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image = tifffile.imread(self.root/self.rows[index]["image"])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("Bad RGB format")
        sample = self.resize({"image": image.astype(np.float32)/255.})
        return torch.from_numpy(self.prepare(self.normalize(sample))["image"]), index


def cache_path(folder, row):
    return Path(folder)/"disp"/(row["sample_id"]+".npy")


def read_disp(path, shape):
    disp = np.load(path, allow_pickle=False)
    if (disp.shape != tuple(shape) or disp.dtype not in (np.float16, np.float32) or not np.isfinite(disp).all()
            or disp.min() < 0 or disp.max() == disp.min()):
        raise ValueError(f"Bad pseudo disparity for {path.name}")
    return disp.astype(np.float32)


class MixedDataset(Dataset):
    """Return a common inverse-depth target. The student receives no U depth file."""
    def __init__(self, labeled, pool, folder):
        self.labeled, self.pool, self.folder = labeled, pool, Path(folder)
        ids = {r["sample_id"] for r in labeled.rows}
        if any(r["sample_id"] in ids for r in pool.rows):
            raise ValueError("L and U overlap")

    def __len__(self):
        return len(self.labeled) + len(self.pool)

    def __getitem__(self, index):
        if index < len(self.labeled):
            item = self.labeled[index]
            m = item["valid_mask"]
            target = torch.zeros_like(item["depth"])
            target[m] = item["depth"][m].reciprocal()
            return {"image":item["image"], "target":target, "valid_mask":m,
                    "sample_id":item["sample_id"], "pseudo":False}
        idx = index - len(self.labeled)
        image, _ = self.pool[idx]
        row = self.pool.rows[idx]
        disp = read_disp(cache_path(self.folder,row), image.shape[-2:])
        # A zero raw relative disparity is a valid teacher prediction. Metric GT
        # depth thresholds do not apply to this tensor.
        cropped = self.labeled.crop({"image":image.numpy(), "depth":disp})
        target = torch.from_numpy(np.ascontiguousarray(cropped["depth"]))
        return {"image":torch.from_numpy(np.ascontiguousarray(cropped["image"])),
                "target":target, "valid_mask":torch.ones_like(target,dtype=torch.bool),
                "sample_id":row["sample_id"], "pseudo":True}


def combine(labeled, cfg):
    pool = pool_for(cfg)
    folder = Path(cfg["data"]["pseudo_dir"])
    info = json.loads((folder/"complete.json").read_bytes())
    meta = budget()
    if (info["unlabeled_sha256"] != meta["unlabeled_sha256"]
            or info["labeled_sha256"] != meta["labeled_sha256"]
            or info["seed"] != cfg["seed"] or info["input_size"] != pool.size
            or info["count"] != len(pool) or info["target"] != "disparity"):
        raise ValueError("Teacher cache does not match this experiment")
    paths = {cache_path(folder, r) for r in pool.rows}
    if set((folder/"disp").rglob("*.npy")) != paths:
        raise ValueError("Pseudo-label files do not match U exactly")
    return MixedDataset(labeled, pool, folder)
