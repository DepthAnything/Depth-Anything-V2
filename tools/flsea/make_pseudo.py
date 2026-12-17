"""Generate offline U pseudo-labels from the fixed last epoch of an L-only run."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from evaluation.evaluate import storage_disparity
from training.c_pseudo import budget, cache_path, digest, pool_for, read_disp
from training.config import load_config
from training.model import build_model


def check_teacher(state, seed):
    cfg = state["config"]
    expected = load_config("configs/train/c_l20_392.json")
    dc = cfg["data"]
    if (cfg["seed"] != seed or cfg["model"] != expected["model"]
            or cfg["optim"] != expected["optim"] or cfg["loss"] != expected["loss"]
            or dc["input_size"] != 392 or dc.get("pseudo_dir") or dc["train_limit"]
            or dc["epoch_samples"] != 18014 or dc["val_on_train"]
            or dc["val_limit"] or cfg["train"]["max_steps"]
            or state["epoch"] != 4 or state["step"] != 11255
            or digest(dc["train_manifest"]) != budget()["labeled_sha256"]):
        raise ValueError("Use the finished L-only 392 run for this seed")


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


@torch.inference_mode()
def infer(model, pool, folder, batch_size, num_workers, device):
    # Reuse only valid frames from the same teacher. Partial files are never published.
    pending = []
    for i,row in enumerate(pool.rows):
        path = cache_path(folder,row)
        if path.exists():
            try:
                read_disp(path, pool[i][0].shape[-2:])
                continue
            except (ValueError, OSError, EOFError):
                pass
        pending.append(i)
    loader = DataLoader(Subset(pool,pending), batch_size=batch_size, num_workers=num_workers,
                        pin_memory=device.type=="cuda", shuffle=False)
    model.eval()
    n = len(pool)-len(pending)
    for image, indices in loader:
        pred = model(image.to(device,non_blocking=True)).float().cpu().numpy()
        for j, idx in enumerate(indices.tolist()):
            path = cache_path(folder, pool.rows[idx])
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp = path.with_suffix(".part.npy")
            np.save(tmp, storage_disparity(pred[j]), allow_pickle=False)
            read_disp(tmp, image.shape[-2:])
            tmp.replace(path)
            n += 1
            if n % 250 == 0 or n == len(pool):
                print(f"Pseudo {n}/{len(pool)}",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--root",default="data/flsea_vi")
    args = p.parse_args()
    source = Path(f"outputs/C_L20_s{args.seed}/ckpt/last.pth")
    folder = Path(f"outputs/C_pseudo_s{args.seed}")
    # D's own last checkpoints include optimizer state and Python/NumPy RNG state.
    state = torch.load(source,map_location="cpu",weights_only=False)
    check_teacher(state,args.seed)
    cfg = state["config"]
    cfg["data"]["root"] = args.root
    pool = pool_for(cfg)
    meta = budget()
    info = {"seed":args.seed,"input_size":pool.size,"teacher_sha256":digest(source),
            "teacher_step":state["step"], "target":"disparity", "dtype":"float16_or_float32",
            "unlabeled_sha256":meta["unlabeled_sha256"],"labeled_sha256":meta["labeled_sha256"]}
    folder.mkdir(parents=True,exist_ok=True)
    provenance = folder/"teacher.json"
    if provenance.exists():
        if json.loads(provenance.read_bytes()) != info:
            raise ValueError("Cache is bound to a different teacher, use a fresh directory")
    elif (folder/"disp").exists():
        raise ValueError("Unattributed pseudo-labels found")
    else:
        atomic_json(provenance,info)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg,load_pretrained=False)
    model.load_state_dict(state["model"])
    del state
    infer(model.to(device),pool,folder,args.batch_size,args.workers,device)
    expected = {cache_path(folder,r) for r in pool.rows}
    if set((folder/"disp").rglob("*.npy")) != expected or len(expected)!=meta["unlabeled"]:
        raise ValueError("U and pseudo-label files are not one-to-one")
    h = hashlib.sha256()
    for path in sorted(expected):
        h.update(f"{digest(path)}  {path.relative_to(folder).as_posix()}\n".encode())
    info.update(count=len(pool), manifest_sha256=h.hexdigest())
    atomic_json(folder/"complete.json",info)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
