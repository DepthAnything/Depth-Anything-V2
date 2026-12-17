"""Minimal readers for evaluation (owner: E draft -> C owns the final dataloader).

The contract between everyone is a SPLIT LIST FILE, one sample per line:

    <rgb_path> <gt_depth_path>

(paths relative to --data-root, whitespace-separated). Project FLSea lists are
published under splits/; see splits/README.md for the sequence-holdout protocol.

Presets below encode how to turn stored GT into METRES. FLSea units and range
were checked against the actual files and share configs/flsea.json with training.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

from configs.flsea import FLSEA_DEPTH


@dataclass
class DepthPreset:
    name: str
    scale_to_m: float     # gt_m = raw * scale_to_m
    min_depth: float      # metres, exclusive
    max_depth: float      # metres, exclusive
    note: str


PRESETS = {
    # C3VD: 16-bit TIFF, 0..65535 linearly maps to 0..100 mm  -> metres
    "c3vd": DepthPreset("c3vd", 0.1 / 65535.0, 1e-4, 0.1, "uint16 tiff, 0-65535 => 0-100 mm (verify!)"),
    # FLSea: float TIFF already in metres, 0 / nan = invalid
    "flsea": DepthPreset("flsea", FLSEA_DEPTH.scale_to_m, FLSEA_DEPTH.min_depth, FLSEA_DEPTH.max_depth,
                         "float32 TIFF in metres; finite GT strictly inside (0.001, 40) m"),
    # generic: float depth in metres (npy / tiff / exr)
    "generic": DepthPreset("generic", 1.0, 1e-3, 1e3, "already metres"),
}


def read_list(list_file: str, data_root: str = "") -> list[tuple[str, str]]:
    pairs = []
    with open(list_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rgb, gt = line.split()[:2]
            pairs.append((os.path.join(data_root, rgb), os.path.join(data_root, gt)))
    return pairs


def read_rgb_bgr(path: str) -> np.ndarray:
    """BGR uint8, the format DepthAnythingV2.infer_image expects."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def read_depth_m(path: str, preset: DepthPreset) -> np.ndarray:
    """GT depth in metres as float32. Invalid stays 0/nan and is masked later."""
    if path.endswith(".npy"):
        raw = np.load(path)
    else:
        raw = cv2.imread(path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_UNCHANGED)
        if raw is None:  # some float tiffs need tifffile
            import tifffile
            raw = tifffile.imread(path)
    if raw.ndim == 3:
        raw = raw[..., 0]
    return raw.astype(np.float32) * np.float32(preset.scale_to_m)
