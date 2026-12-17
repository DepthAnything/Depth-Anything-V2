"""Export allowlisted per-image metrics and paired seed differences for C."""
import argparse
import csv
from datetime import date
import json
import math
from pathlib import Path
from statistics import mean

from tools.flsea.c_study import experiment, select, METRICS, OUT
from training.config import load_config


def metrics(raw, split):
    expected = {"min_depth":.001,"max_depth":40.,"align":"lsq_disp","pred_type":"disparity",
                "preset":"flsea","split":split,"num_images":{"val":951,"test":1520}[split],
                "input_size":392}
    if any(raw.get(k) != v for k,v in expected.items()):
        raise ValueError("Evaluation protocol mismatch")
    result = {k:float(raw["per_image"][k]) for k in METRICS}
    if not all(math.isfinite(v) for v in result.values()) or not 0 <= result["d1"] <= 1:
        raise ValueError("Invalid metrics")
    n = int(raw["num_images_with_valid_px"])
    if not 0 < n <= expected["num_images"] or (split=="val" and n!=950):
        raise ValueError("Unexpected number of scored frames")
    return {**result,"scored":n}


def compare(rows, split):
    pair = {(r["seed"],r["method"]):r[split] for r in rows}
    if len(rows)!=4 or set(pair) != {(s,m) for s in (0,1) for m in ("L","L+U")}:
        raise ValueError("Need both complete seed pairs")
    groups = {m:{k:mean(pair[s,m][k] for s in (0,1)) for k in METRICS} for m in ("L","L+U")}
    deltas = {str(s):{k:pair[s,"L+U"][k]-pair[s,"L"][k] for k in METRICS} for s in (0,1)}
    return {"mean":groups, "delta_by_seed":deltas,
            "mean_delta":{k:groups["L+U"][k]-groups["L"][k] for k in METRICS}}


def team_record(log, folder, choice, seed):
    """Cross-check D's zero-based log. Never copy free text or local paths."""
    matches = [r for r in log if r["exp_name"] == folder.name]
    if len(matches) != 1:
        raise ValueError(f"Expected one training log entry for {folder.name}")
    entry = matches[0]
    epoch = choice["best_epoch"]
    val = choice["validation"]
    if (entry["owner"] != "C" or int(entry["seed"]) != seed
            or int(entry["best_epoch"]) + 1 != epoch
            or any(float(entry[f"val_{k}"]) != round(val[k], 4) for k in METRICS)):
        raise ValueError(f"Experiment log and selected checkpoint disagree for {folder.name}")
    last = json.loads((folder/"val_log.jsonl").read_bytes().splitlines()[-1])["abs_rel"]
    note = f"第 {epoch} 輪的驗證 AbsRel 最低（{val['abs_rel']:.5f}）"
    if epoch < 5:
        note += f"，第 5 輪為 {last:.5f}"
    return {"date":date.fromisoformat(entry["date"]).isoformat(), "owner":"C", "observation":note+"。"}


def export(out):
    locked = json.loads((OUT/"C_selection.json").read_bytes())
    with (OUT/"experiment_log.csv").open(encoding="utf-8-sig",newline="") as f:
        team_log = list(csv.DictReader(f))
    rows = []
    for seed in (0,1):
        for mixed in (False,True):
            name,path,overrides = experiment(seed,mixed)
            folder = OUT/name
            choice = select(folder)
            if choice not in locked:
                raise ValueError("Unfrozen checkpoint")
            raw = json.loads((folder/"final_test/metrics.json").read_bytes())
            cfg = json.loads((folder/"config.json").read_bytes())
            cfg["data"].setdefault("pseudo_dir",None)  # first L run predates the optional field
            if (cfg != load_config(path,overrides)
                    or cfg != json.loads((folder/"final_test/config.json").read_bytes())):
                raise ValueError("Training and test configs must match the study")
            if mixed:
                provenance = json.loads((OUT/f"C_pseudo_s{seed}/complete.json").read_bytes())
                if provenance["count"] != 14411 or provenance["seed"] != seed:
                    raise ValueError("Incomplete pseudo supervision")
            log = [json.loads(x) for x in (folder/"train_log.jsonl").read_bytes().splitlines()]
            if log[-1]["step"] != 11255 or not all(math.isfinite(x["loss"]) for x in log):
                raise ValueError("Training budget or loss invalid")
            if mixed and not any(x.get("pseudo_fraction",0)>0 for x in log):
                raise ValueError("No pseudo samples reached training")
            rows.append({**choice, **team_record(team_log, folder, choice, seed),
                         "config":path, "seed":seed,"method":"L+U" if mixed else "L",
                         "test":metrics(raw,"test"),"weights":f"outputs/{name}/ckpt/best.pth"})
    if len({r["test"]["scored"] for r in rows}) != 1:
        raise ValueError("Inconsistent test coverage")
    result = {"runs":rows, "delta_definition":"L+U minus L",
              "validation":compare(rows,"validation"),"test":compare(rows,"test")}
    out.mkdir(parents=True,exist_ok=True)
    (out/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (out/"experiments.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["date","owner","run","seed","method","config","epoch_1_based",
                         "val_absrel","val_rmse_m","val_delta1","test_absrel","test_rmse_m",
                         "test_delta1","test_scored","checkpoint","sha256","observation"])
        for r in rows:
            writer.writerow([r["date"],r["owner"],r["experiment"],r["seed"],r["method"],r["config"],
                             r["best_epoch"],*(r["validation"][k] for k in METRICS),
                             *(r["test"][k] for k in METRICS),r["test"]["scored"],
                             r["weights"],r["checkpoint_sha256"],r["observation"]])
    print(json.dumps(result["test"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT/"C_report")
    p.add_argument("--zero-only",action="store_true")
    args = p.parse_args()
    if args.zero_only:
        data = json.loads((OUT/"C_zero_val/controls_val/metrics.json").read_bytes())
        record = metrics(data,"val")
        print(json.dumps(record))
        args.out.mkdir(exist_ok=True,parents=True)
        (args.out/"zero_val.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    else:
        export(args.out)
