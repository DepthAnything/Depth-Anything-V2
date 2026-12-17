"""Derive the train-only 20% labels and 80% RGB-only pool from the v1 release."""
from collections import defaultdict
import argparse
from hashlib import sha256
import json
from pathlib import Path

SPLITS = Path(__file__).resolve().parents[2] / "splits"
VERSION = "flsea_vi_v5_sequence_v1"
SEED = 42
BLOCK = 100


def encode(rows):
    return "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()


def build(folder):
    summary = json.loads((folder / "summary.json").read_bytes())
    if summary["release_id"] != VERSION:
        raise ValueError("Expected the v1 FLSea sequence holdout")
    ids, images, groups = set(), set(), defaultdict(list)
    for split in ("train", "val", "test"):
        name = split + ".jsonl"
        raw = (folder / name).read_bytes()
        if sha256(raw).hexdigest() != summary["files"][name]["sha256"]:
            raise ValueError(f"Unexpected split checksum: {name}")
        for line in raw.splitlines():
            row = json.loads(line)
            if row["split"] != split or row["image"] in images or row["sample_id"] in ids:
                raise ValueError("Duplicated image or incorrect source split")
            ids.add(row["sample_id"])
            images.add(row["image"])
            if split == "train":
                groups[row["sequence"]].append(row)
    # Largest remainders keep the total exactly round(N/5), with per-sequence error < 1.
    target = (sum(map(len, groups.values())) + 2) // 5
    quotas = {s: len(rows) // 5 for s, rows in groups.items()}
    for s in sorted(groups, key=lambda s: (-(len(groups[s]) % 5), s))[:target-sum(quotas.values())]:
        quotas[s] += 1
    labeled, unlabeled, counts = [], [], {}
    for seq, rows in sorted(groups.items()):
        rows.sort(key=lambda r: r["frame_id"])
        # Use blocks of adjacent frames to reduce L/U interleaving. No GT values are consulted.
        starts = sorted(range(0, len(rows), BLOCK),
                        key=lambda i: sha256(f"{SEED}/{seq}/{i}".encode()).digest())
        chosen = set()
        for start in starts:
            if len(chosen) == quotas[seq]:
                break
            take = min(BLOCK, len(rows) - start, quotas[seq] - len(chosen))
            chosen.update(range(start, start + take))
        for i, row in enumerate(rows):
            if i in chosen:
                labeled.append(row)
            else:
                unlabeled.append({k: row[k] for k in ("sample_id","image","split","sequence","frame_id")})
        counts[seq] = {"labeled": len(chosen), "unlabeled": len(rows) - len(chosen)}
    meta = {"release_id": VERSION, "seed": SEED, "block_frames": BLOCK,
            "train_sha256": summary["files"]["train.jsonl"]["sha256"],
            "labeled": len(labeled), "unlabeled": len(unlabeled), "per_sequence": counts,
            "labeled_sha256": sha256(encode(labeled)).hexdigest(),
            "unlabeled_sha256": sha256(encode(unlabeled)).hexdigest()}
    return labeled, unlabeled, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    labeled, unlabeled, meta = build(SPLITS)
    folder = SPLITS / "c20"
    if not args.check:
        folder.mkdir(exist_ok=True)
    files = {"labeled.jsonl": encode(labeled), "unlabeled.jsonl": encode(unlabeled),
             "summary.json": (json.dumps(meta, indent=2) + "\n").encode()}
    for name, raw in files.items():
        path = folder / name
        if args.check:
            if not path.is_file() or path.read_bytes() != raw:
                raise SystemExit(f"Release differs: {name}")
        else:
            path.write_bytes(raw)
    print(f"L={len(labeled)}, U={len(unlabeled)}, total={len(labeled)+len(unlabeled)}")


if __name__ == "__main__":
    main()
