"""E line: find failure cases from an evaluation's per_image.csv.

* worst / best N images by a metric, plus the per-sequence spread
* writes worst-N as a list file that qualitative.py can draw directly
* --compare: images where method B got WORSE than method A (regressions)

Only use this on VAL to pick what to study; on TEST it is for describing
results in the report, never for choosing models or settings.

python -m evaluation.failure_cases --eval-dir outputs/baseline_392 --list splits/test.txt --n 6
python -m evaluation.failure_cases --eval-dir outputs/zeroshot_vits_392 --compare outputs/baseline_392
"""
from __future__ import annotations

import argparse
import csv
import os


def load_rows(eval_dir):
    with open(os.path.join(eval_dir, "per_image.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["n_valid"]) > 0]
    for r in rows:
        for k in ("abs_rel", "rmse", "d1", "valid_ratio"):
            if r.get(k) not in (None, ""):
                r[k] = float(r[k])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, help="folder with per_image.csv (method A)")
    ap.add_argument("--compare", default=None, help="second eval folder (method B) to find regressions")
    ap.add_argument("--metric", default="abs_rel", choices=["abs_rel", "rmse", "d1"])
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--list", default=None, help="split list; if given, write worst-N list file for qualitative.py")
    a = ap.parse_args()

    higher_better = a.metric == "d1"
    rows = load_rows(a.eval_dir)
    rows.sort(key=lambda r: r[a.metric], reverse=not higher_better)   # worst first

    def show(title, rs):
        print(f"\n{title}\n| image | seq | {a.metric} | valid px |\n|---|---|---|---|")
        for r in rs:
            print(f"| {r['name']} | {r.get('seq', '')} | {r[a.metric]:.4f} | {r.get('valid_ratio', float('nan')):.0%} |")

    show(f"Worst {a.n} ({a.eval_dir})", rows[:a.n])
    show(f"Best {a.n}", rows[::-1][:a.n])

    if a.list:
        keep = {r["name"] for r in rows[:a.n]}
        from evaluation.evaluate import sample_key
        out = os.path.join(a.eval_dir, f"worst{a.n}_{a.metric}.txt")
        with open(a.list, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as g:
            for line in f:
                parts = line.split()
                if parts and sample_key(parts[0]) in keep:
                    g.write(line if line.endswith("\n") else line + "\n")
        print(f"\nworst-{a.n} list for qualitative.py -> {out}")

    if a.compare:
        b = {r["name"]: r for r in load_rows(a.compare)}
        diffs = []
        for r in rows:
            if r["name"] in b:
                d = b[r["name"]][a.metric] - r[a.metric]
                diffs.append((d if not higher_better else -d, r, b[r["name"]]))
        diffs.sort(key=lambda x: x[0], reverse=True)
        worse = [x for x in diffs if x[0] > 0]
        print(f"\nB ({a.compare}) worse than A on {len(worse)}/{len(diffs)} images. Largest regressions:")
        print(f"| image | A {a.metric} | B {a.metric} |\n|---|---|---|")
        for _, ra, rb in worse[:a.n]:
            print(f"| {ra['name']} | {ra[a.metric]:.4f} | {rb[a.metric]:.4f} |")


if __name__ == "__main__":
    main()
