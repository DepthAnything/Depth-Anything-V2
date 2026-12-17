"""D 的共用訓練框架：FLSea 相對深度微調 Depth Anything V2。

訓練（每個 epoch 在 val 上評估，以 val AbsRel 存 best.pth）：
    python -m training.train --config configs/train/baseline_vits_392.json
    python -m training.train --config configs/train/baseline_vits_392.json --set optim.encoder_lr=1e-5 --name lr1e-5

只評估（不訓練）：不給 --ckpt 就是官方權重 = 零樣本
    python -m training.train --config configs/train/baseline_vits_392.json --eval-only --split val
    python -m training.train --config ... --eval-only --ckpt outputs/<exp>/ckpt/best.pth --split test --save-pred

test 只能在最後報告時跑一次，不能用來選模型或調參。
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # 必須在 CUDA 初始化前設定（決定性）

import argparse
import csv
import datetime as dt
import json
import math
import platform
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from evaluation.datasets import PRESETS, read_rgb_bgr
from evaluation.evaluate import evaluate, format_summary, sample_key, storage_disparity, write_results
from losses import build_loss
from training.config import load_config
from training.determinism import patch_dinov2
from training.data import build_train_loader, eval_pairs
from training.model import build_model, count_params, param_groups

HEADLINE = ("abs_rel", "rmse", "d1")


# ----------------------------------------------------------------------------- utils
def set_seed(seed: int, deterministic: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        patch_dinov2()   # bicubic 位置編碼插值的反向傳播改成決定性版本（forward 不變）


def git_info() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def env_info(cfg: dict) -> dict:
    cuda = torch.cuda.is_available()
    return {
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
        "gpu_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if cuda else None,
        "amp": cfg["train"]["amp"],
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "python": platform.python_version(),
        "git": git_info(),
        "command": " ".join(sys.argv),
        "time": dt.datetime.now().isoformat(timespec="seconds"),
    }


def lr_lambda(cfg: dict, total_steps: int):
    sc = cfg["sched"]
    warm, floor = int(sc["warmup_steps"]), float(sc["min_lr_ratio"])

    def f(step: int) -> float:
        if warm and step < warm:
            return (step + 1) / warm
        t = min(1.0, (step - warm) / max(1, total_steps - warm))
        if sc["type"] == "poly":
            m = (1 - t) ** sc["power"]
        elif sc["type"] == "cosine":
            m = 0.5 * (1 + math.cos(math.pi * t))
        else:
            m = 1.0
        return floor + (1 - floor) * m
    return f


def append_jsonl(path: Path, record: dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def run_eval(model, cfg: dict, pairs, out_dir: Path | None = None, save_pred: bool = False) -> dict:
    """Same path as E's zero_shot.py: infer_image on the full-resolution RGB (fp32), then
    evaluation.evaluate with the team preset/alignment. Returns the summary dict."""
    model.eval()
    size = cfg["data"]["input_size"]
    root = cfg["data"]["root"]
    pred_dir = None
    if save_pred:
        pred_dir = out_dir / "pred"
        pred_dir.mkdir(parents=True, exist_ok=True)

    def pred_fn(rgb_path, key):
        # 與 zero_shot.py 共用精度規則，計分時讀取與存檔相同的值。
        disp = storage_disparity(model.infer_image(read_rgb_bgr(rgb_path), size))
        if pred_dir is not None:
            np.save(pred_dir / f"{sample_key(rgb_path, root)}.npy", disp)
        return disp.astype(np.float32)

    ec = cfg["eval"]
    summary, rows = evaluate(pairs, root, PRESETS[ec["preset"]], pred_fn, "disparity", ec["align"])
    if not all(math.isfinite(v) for v in summary["per_image"].values()):
        raise ValueError("Non-finite validation or evaluation metrics")
    if out_dir is not None:
        write_results(str(out_dir), summary, rows)
    return summary


# ----------------------------------------------------------------------------- checkpoints
def save_ckpt(path: Path, model, optimizer=None, scheduler=None, scaler=None, **extra):
    state = {"model": model.state_dict(), **extra}
    if optimizer is not None:
        state.update(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     scaler=scaler.state_dict() if scaler is not None else None,
                     rng={"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                          "numpy": np.random.get_state(), "python": random.getstate()})
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_model_weights(model, path: str):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model", state))
    return state


# ----------------------------------------------------------------------------- experiment log
LOG_FIELDS = ["date", "owner", "exp_name", "encoder", "input_size", "loss", "encoder_lr", "decoder_lr_mult",
              "layer_decay", "sched", "epochs", "batch_size", "seed", "freeze", "lora", "se", "trainable_params",
              "best_epoch", "val_abs_rel", "val_rmse", "val_d1", "best_ckpt", "host", "gpu", "amp",
              "peak_mem_gb", "sec_per_step", "git_commit", "note"]


def experiment_row(cfg, env, params, best, ckpt_path, perf) -> dict:
    lc = cfg["lora"]
    return {
        "date": dt.date.today().isoformat(), "owner": cfg["owner"], "exp_name": cfg["exp_name"],
        "encoder": cfg["model"]["encoder"], "input_size": cfg["data"]["input_size"],
        "loss": json.dumps(cfg["loss"], sort_keys=True), "encoder_lr": cfg["optim"]["encoder_lr"],
        "decoder_lr_mult": cfg["optim"]["decoder_lr_mult"], "layer_decay": cfg["optim"]["layer_decay"],
        "sched": cfg["sched"]["type"], "epochs": cfg["optim"]["epochs"], "batch_size": cfg["optim"]["batch_size"],
        "seed": cfg["seed"],
        "freeze": cfg["freeze"]["mode"] + (f"(last {cfg['freeze']['trainable_last_blocks']})"
                                           if cfg["freeze"]["mode"] == "partial" else ""),
        "lora": f"r={lc['r']},a={lc['alpha']},{''.join(lc['targets'])},blocks={lc['blocks']},lr={lc['lr']}"
                if lc["enabled"] else "off",
        "se": f"r={cfg['se']['reduction']}" if cfg["se"]["enabled"] else "off",
        "trainable_params": params["trainable"],
        "best_epoch": best.get("epoch"),
        **{f"val_{k}": round(best.get(k, float("nan")), 4) for k in HEADLINE},
        "best_ckpt": str(Path(ckpt_path).resolve()) if ckpt_path else "",
        "host": env["host"], "gpu": env["gpu"], "amp": env["amp"],
        "peak_mem_gb": perf.get("peak_mem_gb"), "sec_per_step": perf.get("sec_per_step"),
        "git_commit": (env["git"]["commit"] or "")[:8] + ("+dirty" if env["git"]["dirty"] else ""),
        "note": cfg["note"],
    }


def append_experiment_log(path: Path, row: dict):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


# ----------------------------------------------------------------------------- main
def train(cfg: dict, out: Path, resume: bool):
    tc, oc = cfg["train"], cfg["optim"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = env_info(cfg)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "env.json").write_text(json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8")

    set_seed(cfg["seed"], tc["deterministic"])
    model = build_model(cfg).to(dev)
    params = count_params(model)
    print("params:", " | ".join(f"{k} {v:,}" for k, v in params.items()))

    loader, manifest = build_train_loader(cfg, out)
    val_pairs = eval_pairs(cfg, "val", manifest)
    criterion = build_loss(cfg["loss"])
    groups = param_groups(model, cfg)
    print("param groups:", ", ".join(f"{g['name']}(lr={g['lr']:.2e}, n={sum(p.numel() for p in g['params']):,})"
                                     for g in groups))
    optimizer = torch.optim.AdamW(groups, betas=tuple(oc["betas"]))
    accum = int(oc["accum_steps"])
    steps_per_epoch = len(loader) // accum          # optimizer steps；有效 batch = batch_size
    total_steps = steps_per_epoch * oc["epochs"]
    if tc["max_steps"]:
        total_steps = min(total_steps, int(tc["max_steps"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda(cfg, total_steps))
    amp = tc["amp"] if dev.type == "cuda" else "none"
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)
    scaler = torch.amp.GradScaler("cuda") if amp == "fp16" else None

    step, start_epoch, best = 0, 0, {"abs_rel": float("inf")}
    last = out / "ckpt" / "last.pth"
    if resume and last.exists():
        st = load_model_weights(model, str(last))
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        if scaler is not None and st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        step, start_epoch, best = st["step"], st["epoch"] + 1, st["best"]
        for f in ("train_log.jsonl", "val_log.jsonl"):   # 中斷後寫下、checkpoint 之後的紀錄會重跑，先移除
            p = out / f
            if p.exists():
                keep = [l for l in p.read_text(encoding="utf-8").splitlines(True) if json.loads(l)["step"] <= step]
                p.write_text("".join(keep), encoding="utf-8")
        rng = st["rng"]
        torch.set_rng_state(rng["torch"]); torch.cuda.set_rng_state_all(rng["cuda"])
        np.random.set_state(rng["numpy"]); random.setstate(rng["python"])
        print(f"resumed from {last} at epoch {start_epoch}, step {step}")

    print(f"train {len(loader.dataset)} imgs, {steps_per_epoch} steps/epoch, total {total_steps} steps; "
          f"val {len(val_pairs)} imgs; amp={amp}; device={env['gpu']}")
    torch.cuda.reset_peak_memory_stats() if dev.type == "cuda" else None
    t_steps, perf = [], {}
    done = False
    for epoch in range(start_epoch, oc["epochs"]):
        model.train()
        loader.generator.manual_seed(cfg["seed"] + epoch)   # 每個 epoch 的順序只由 seed+epoch 決定（可續跑）
        acc, n_acc, t0 = {}, 0, time.time()
        for micro, batch in enumerate(loader):
            if micro >= steps_per_epoch * accum:     # 湊不滿一次 accumulation 的尾巴丟掉
                break
            img = batch["image"].to(dev, non_blocking=True)
            mixed = "target" in batch
            target = batch["target" if mixed else "depth"].to(dev, non_blocking=True)
            mask = batch["valid_mask"].to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                pred = model(img)
            loss, logs = criterion(pred.float(), target, mask,
                                   gt_type="disparity" if mixed else "depth", image=img)
            if mixed:
                logs["pseudo_fraction"] = batch["pseudo"].float().mean().item()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}: {logs}")
            if micro % accum == 0:
                optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss / accum).backward()
            else:
                (loss / accum).backward()
            for k, v in logs.items():
                acc[k] = acc.get(k, 0.0) + v / accum
            if (micro + 1) % accum:
                continue
            if scaler is not None:
                scaler.unscale_(optimizer)
            if oc["grad_clip"]:
                torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], oc["grad_clip"])
            if scaler is not None:
                scaler.step(optimizer); scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            step += 1
            n_acc += 1
            if step % tc["log_every"] == 0 or step == total_steps:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                dt_step = (time.time() - t0) / n_acc
                t_steps.append(dt_step)
                rec = {"step": step, "epoch": epoch, **{k: v / n_acc for k, v in acc.items()},
                       "pred_median": float(pred.detach().float().median()),   # 觀察輸出尺度漂移
                       "lr": {g["name"]: g["lr"] for g in optimizer.param_groups},
                       "sec_per_step": round(dt_step, 4),
                       "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3) if dev.type == "cuda" else None}
                append_jsonl(out / "train_log.jsonl", rec)
                print(f"ep {epoch} step {step}/{total_steps} loss {rec['loss']:.4f} "
                      f"(ssi {rec['ssi']:.4f} gm {rec['gm']:.4f} edge {rec['edge']:.4f}) "
                      f"{dt_step:.3f}s/step mem {rec['peak_mem_gb']}GB", flush=True)
                acc, n_acc, t0 = {}, 0, time.time()
            if step >= total_steps:
                done = True
                break

        last_epoch = done or epoch == oc["epochs"] - 1
        if (epoch + 1) % tc["eval_every_epochs"] == 0 or last_epoch:
            s = run_eval(model, cfg, val_pairs)
            rec = {"epoch": epoch, "step": step, **{k: s["per_image"][k] for k in s["per_image"]}}
            append_jsonl(out / "val_log.jsonl", rec)
            print(f"[val] epoch {epoch}: " + " ".join(f"{k} {rec[k]:.4f}" for k in HEADLINE), flush=True)
            if rec["abs_rel"] < best["abs_rel"]:
                best = rec
                save_ckpt(out / "ckpt" / "best.pth", model, epoch=epoch, step=step, val=rec, config=cfg)
        if tc["save_last"]:
            save_ckpt(last, model, optimizer, scheduler, scaler, epoch=epoch, step=step, best=best, config=cfg)
        if done:
            break

    if t_steps:
        steady = t_steps[1:] or t_steps          # 第一段含 warm-up／cudnn 初始化
        perf = {"sec_per_step": round(float(np.median(steady)), 4)}
    if dev.type == "cuda":
        perf["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    best_path = out / "ckpt" / "best.pth"
    summary = {"exp_name": cfg["exp_name"], "best_val": best, "params": params, "perf": perf,
               "best_ckpt": str(best_path.resolve()) if best_path.exists() else None, "env": env}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    row = experiment_row(cfg, env, params, best, summary["best_ckpt"], perf)
    append_experiment_log(Path(cfg["output_root"]) / "experiment_log.csv", row)
    print("\n實驗紀錄（已附加到 experiment_log.csv）：")
    print(json.dumps(row, indent=1, ensure_ascii=False))


def eval_only(cfg: dict, out: Path, ckpt: str | None, split: str, save_pred: bool, tag: str | None):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 推論沿用 PyTorch 預設 cuDNN 設定，與 E 的 zero_shot.py 完全相同（逐位元一致）；
    # 推論本身沒有隨機性，不需要決定性模式。
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    model = build_model(cfg).to(dev)
    if ckpt:
        load_model_weights(model, ckpt)
    if split == "test":
        print("⚠ 正在評估 test：只能用於最終報告，不可據此選模型或調參。")
    pairs = eval_pairs(cfg, split)
    name = tag or f"eval_{split}_{cfg['data']['input_size']}_{'ckpt' if ckpt else 'zeroshot'}"
    eval_dir = out / name
    summary = run_eval(model, cfg, pairs, eval_dir, save_pred)
    summary.update(ckpt=str(Path(ckpt).resolve()) if ckpt else "official", split=split,
                   input_size=cfg["data"]["input_size"], env=env_info(cfg))
    write_results(str(eval_dir), summary, [])
    (eval_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(format_summary(summary))
    print(f"→ {eval_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="+", action="extend", default=[], metavar="KEY=VALUE", help="覆寫 config，例如 optim.encoder_lr=1e-5")
    p.add_argument("--name", help="覆寫 exp_name（輸出資料夾名稱）")
    p.add_argument("--resume", action="store_true", help="從 outputs/<exp>/ckpt/last.pth 續跑")
    p.add_argument("--overwrite", action="store_true", help="輸出資料夾已存在時仍然覆寫")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--ckpt", help="--eval-only 用的權重；不給 = 官方權重（零樣本）")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--save-pred", action="store_true", help="存 pred/*.npy（E 的定性圖、重算分數用）")
    p.add_argument("--tag", help="--eval-only 的輸出子資料夾名稱")
    a = p.parse_args()

    overrides = list(a.set) + ([f"exp_name={a.name}"] if a.name else [])
    cfg = load_config(a.config, overrides)
    out = Path(cfg["output_root"]) / cfg["exp_name"]
    if a.eval_only:
        eval_only(cfg, out, a.ckpt, a.split, a.save_pred, a.tag)
        return
    if (out / "ckpt" / "last.pth").exists() and not (a.resume or a.overwrite):
        sys.exit(f"{out} 已有訓練結果；續跑加 --resume，重跑加 --overwrite，或用 --name 換名稱")
    if a.overwrite and not a.resume:
        for f in ("train_log.jsonl", "val_log.jsonl", "ckpt/best.pth", "ckpt/last.pth", "summary.json"):
            (out / f).unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    train(cfg, out, a.resume)


if __name__ == "__main__":
    main()
