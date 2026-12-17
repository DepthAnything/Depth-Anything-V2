"""GT identity and trivial constant-depth references on the complete validation set."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from evaluation.datasets import PRESETS, read_depth_m, read_list
from evaluation.metrics import MetricAccumulator, valid_mask, align_prediction
from tools.flsea.label_budget import build

PRESET = PRESETS["flsea"]


def read(path):
    gt = read_depth_m(str(path), PRESET)
    mask = valid_mask(gt, PRESET.min_depth, PRESET.max_depth)
    return gt, mask


def totals(path):
    gt, mask = read(path)
    return gt[mask].sum(dtype=np.float64), int(mask.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/flsea_vi"))
    parser.add_argument("--out", type=Path, default=Path("outputs/c_controls.json"))
    args = parser.parse_args()
    l_rows, _, meta = build(Path("splits"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        stats = list(pool.map(totals, [args.root / row["depth"] for row in l_rows]))
    mean_m = float(sum(s for s, _ in stats) / sum(n for _, n in stats))
    acc = {k: MetricAccumulator() for k in ("gt_identity", "gt_inverse_lsq", "labeled_mean", "image_mean_oracle")}
    pairs = read_list("splits/val.txt", str(args.root))
    skipped = []
    for i, (_, path) in enumerate(pairs):
        gt, mask = read(path)
        # Same minimum as evaluation.evaluate. Keep the sample in the manifest.
        if mask.sum() < 10:
            skipped.append({"file":Path(path).name, "valid_pixels":int(mask.sum())})
            continue
        inv = np.divide(1., gt, out=np.zeros_like(gt), where=mask)
        aligned, _ = align_prediction(inv, gt, mask, "disparity", "lsq_disp",
                                      PRESET.min_depth, PRESET.max_depth)
        for name, pred in (("gt_identity", gt), ("gt_inverse_lsq", aligned),
                           ("labeled_mean", np.full_like(gt, mean_m)),
                           ("image_mean_oracle", np.full_like(gt, gt[mask].mean(dtype=np.float64)))):
            acc[name].update(str(i), pred, gt, mask)
        if (i+1) % 100 == 0:
            print("validation", i+1, flush=True)
    results = {k: a.summary()["per_image"] for k,a in acc.items()}
    if not (results["gt_identity"]["abs_rel"] == 0 and results["gt_identity"]["d1"] == 1
            and results["gt_inverse_lsq"]["abs_rel"] < 1e-5
            and results["labeled_mean"]["abs_rel"] > 0 and results["image_mean_oracle"]["abs_rel"] > 0):
        raise ValueError("GT self-test or constant-depth comparison failed")
    output = {"release":meta["release_id"], "labeled_sha256":meta["labeled_sha256"],
              "labeled_count":len(l_rows), "val_count":len(pairs), "pixel_weighted_l_mean_m":mean_m,
              "val_scored":len(pairs)-len(skipped), "skipped":skipped,
              "min_depth":PRESET.min_depth,"max_depth":PRESET.max_depth,
              "per_image":results,
              "note":"Constant predictions are in metres without alignment. The per-image oracle uses val GT only for a sanity check."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(output))


if __name__ == "__main__":
    main()
