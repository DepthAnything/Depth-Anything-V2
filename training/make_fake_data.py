"""Write a tiny synthetic dataset in the exact FLSea layout (uint8 RGB TIFF + float32 metre GT
TIFF + JSONL manifests + split lists), so the whole pipeline -- C's loader, A's loss, E's
evaluation -- can be exercised before the real data is downloaded.

Scenes: a tilted seafloor plane plus a few boxes/spheres ("rocks"); RGB is a shaded,
depth-attenuated rendering of that geometry so depth is learnable from the image.
A few pixels are set to 0 / NaN / >40 m to exercise the validity mask.

python -m training.make_fake_data --out outputs/_fake_flsea
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile


def make_scene(rng: np.random.Generator, h: int, w: int):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = yy / h
    depth = 2.0 + 10.0 * (1.0 - v) ** 2 + rng.uniform(-1, 1) * xx / w      # floor, far at top
    for _ in range(rng.integers(2, 5)):
        cy, cx = rng.uniform(0.3, 0.9) * h, rng.uniform(0.1, 0.9) * w
        r = rng.uniform(0.06, 0.15) * h
        d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        inside = d < r
        obj = rng.uniform(1.5, 5.0) - np.sqrt(np.clip(r ** 2 - d ** 2, 0, None)) / r * 0.8
        depth = np.where(inside & (obj < depth), obj, depth)
    depth = depth.astype(np.float32)
    shade = 0.5 + 0.5 * np.cos(xx / w * 6 + yy / h * 3) * 0.2
    atten = np.exp(-depth / 8.0)
    base = np.array([0.1, 0.45, 0.5], np.float32) * (1 - atten[..., None])   # water colour
    albedo = np.stack([0.8 * atten, 0.7 * atten, 0.5 * atten], -1) * shade[..., None]
    rgb = np.clip(base + albedo + rng.normal(0, 0.01, (h, w, 3)), 0, 1)
    rgb = (rgb * 255).astype(np.uint8)
    holes = rng.random((h, w))
    depth[holes < 0.01] = 0.0
    depth[(holes >= 0.01) & (holes < 0.012)] = np.nan
    depth[(holes >= 0.012) & (holes < 0.013)] = 55.0      # beyond max_depth -> masked
    return rgb, depth


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="outputs/_fake_flsea")
    p.add_argument("--n", type=int, nargs=3, default=[32, 8, 8], metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--hw", type=int, nargs=2, default=[304, 484])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    root = Path(a.out)
    data = root / "data"
    rng = np.random.default_rng(a.seed)
    for split, n in zip(("train", "val", "test"), a.n):
        seq = f"fake/{split}"
        (data / seq / "imgs").mkdir(parents=True, exist_ok=True)
        (data / seq / "depth").mkdir(parents=True, exist_ok=True)
        rows, lines = [], []
        for i in range(n):
            fid = f"{i:06d}"
            rgb, depth = make_scene(rng, *a.hw)
            img_rel, d_rel = f"{seq}/imgs/{fid}.tiff", f"{seq}/depth/{fid}_abs_depth.tif"
            tifffile.imwrite(data / img_rel, rgb)
            tifffile.imwrite(data / d_rel, depth)
            rows.append({"sample_id": f"{seq}/{fid}", "sequence": seq, "frame_id": fid, "image": img_rel,
                         "depth": d_rel, "variant": "original", "split": split})
            lines.append(f"{img_rel} {d_rel}")
        (root / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        (root / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {sum(a.n)} samples to {root}")


if __name__ == "__main__":
    main()
