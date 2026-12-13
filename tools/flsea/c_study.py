"""Run C's two paired seeds serially. Freeze all validation choices before final scoring."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from training.config import load_config

OUT = Path("outputs")
METRICS = ("abs_rel", "rmse", "d1")
WEIGHTS = "715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378"


def experiment(seed, mixed):
    name = ("C_L20_U80" if mixed else "C_L20") + f"_s{seed}"
    path = "configs/train/c_l20_u80_392.json" if mixed else "configs/train/c_l20_392.json"
    overrides = [f"exp_name={name}",f"seed={seed}"]
    if mixed:
        overrides.append(f"data.pseudo_dir=outputs/C_pseudo_s{seed}")
    return name, path, overrides


def select(folder):
    rows = [json.loads(line) for line in (folder/"val_log.jsonl").read_bytes().splitlines()]
    if ([(r["epoch"],r["step"]) for r in rows] != [(i,2251*(i+1)) for i in range(5)]
            or not all(math.isfinite(r[k]) for r in rows for k in METRICS)):
        raise ValueError(f"Incomplete validation for {folder.name}")
    best = min(rows, key=lambda r:r["abs_rel"])
    if best != json.loads((folder/"summary.json").read_bytes())["best_val"]:
        raise ValueError("Checkpoint and minimum validation AbsRel disagree")
    ckpt = folder/"ckpt/best.pth"
    return {"experiment":folder.name, "best_epoch":best["epoch"]+1,
            "step":best["step"], "validation":{k:best[k] for k in METRICS},
            "checkpoint_sha256":hashlib.sha256(ckpt.read_bytes()).hexdigest()}


def invoke(module,*args):
    print("Running", module, *args, flush=True)
    subprocess.run([sys.executable, "-u","-m",module,*args],check=True)


def run_study(final):
    invoke("tools.flsea.build_splits","--check")
    invoke("tools.flsea.label_budget","--check")
    if hashlib.sha256(Path("checkpoints/depth_anything_v2_vits.pth").read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("Check the official ViT-S weights")
    choices = []
    for seed in (0,1):
        for mixed in (False,True):
            name,path,overrides = experiment(seed,mixed)
            folder = OUT/name
            cfg = load_config(path,overrides)
            if (folder/"config.json").exists():
                old = json.loads((folder/"config.json").read_bytes())
                old["data"].setdefault("pseudo_dir",None)
                if old != cfg:
                    raise ValueError(f"Existing configuration differs for {name}")
            if not (folder/"summary.json").is_file():
                if mixed:
                    invoke("tools.flsea.make_pseudo","--seed",str(seed))
                resume = ["--resume"] if (folder/"ckpt/last.pth").is_file() else []
                if not resume and (folder/"train_log.jsonl").exists():
                    raise ValueError(f"Inspect interrupted first epoch before retrying {name}")
                invoke("training.train","--config",path,"--set",*overrides,*resume)
            choices.append(select(folder))
    lock = OUT/"C_selection.json"
    if lock.exists() and json.loads(lock.read_bytes()) != choices:
        raise ValueError("Frozen validation selection changed")
    if not lock.exists():
        tmp = lock.with_suffix(".tmp")
        tmp.write_text(json.dumps(choices,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        tmp.replace(lock)
    print("Selection frozen from validation",flush=True)
    if not final:
        return
    for seed in (0,1):
        for mixed in (False,True):
            name,path,overrides = experiment(seed,mixed)
            folder = OUT/name
            result = folder/"final_test"
            if not (result/"config.json").is_file():
                invoke("training.train","--config",path,"--set",*overrides,"--eval-only","--ckpt",
                       str(folder/"ckpt/best.pth"),"--split","test","--tag","final_test","--save-pred")
            metrics = json.loads((result/"metrics.json").read_bytes())
            if (metrics["split"] != "test" or metrics["num_images"] != 1520
                    or metrics["max_depth"] != 40 or metrics["align"] != "lsq_disp"
                    or metrics["input_size"] != 392 or not all(math.isfinite(metrics["per_image"][k]) for k in METRICS)
                    or json.loads((result/"config.json").read_bytes()) != load_config(path,overrides)):
                raise ValueError(f"Final protocol mismatch for {name}")
    print("All four final evaluations complete",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--final",action="store_true",help="Score frozen checkpoints on test once, after both seed pairs")
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    lock = OUT/"C_study.pid"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        run_study(args.final)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
