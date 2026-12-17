"""Verify FLSea files against the committed SHA-256 list (Python 3.10+)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys


MANIFEST_DIR = Path(__file__).resolve().parents[2] / "data_manifests/flsea_vi_v5"
DEFAULT_CHECKSUMS = MANIFEST_DIR / "SHA256SUMS"


def load_checksums(path):
    raw = path.read_bytes()
    entries, seen = [], set()
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line)
        if not match:
            raise ValueError(f"Invalid checksum syntax at line {line_number}")
        digest, name = match.groups()
        parts = name.split("/")
        if (PurePosixPath(name).is_absolute() or "\\" in name or ":" in name
                or any(part in ("", ".", "..") for part in parts)):
            raise ValueError(f"Invalid relative path at line {line_number}")
        if name in seen:
            raise ValueError(f"Duplicate file at line {line_number}")
        seen.add(name)
        entries.append((name, digest.lower()))
    if not entries:
        raise ValueError("Checksum manifest is empty")
    checksum = hashlib.sha256(raw).hexdigest()
    if path.resolve() == DEFAULT_CHECKSUMS.resolve():
        metadata = json.loads((MANIFEST_DIR / "source.json").read_text(encoding="utf-8"))
        if checksum != metadata["sha256sums_sha256"] or len(entries) != metadata["expected_files"]:
            raise ValueError("Checksum manifest does not match source.json")
    return entries, checksum


def check_file(root, entry):
    name, expected = entry
    try:
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            return {"path": name, "reason": "outside_root"}
        if not path.is_file():
            return {"path": name, "reason": "missing"}
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            return {"path": name, "reason": "mismatched"}
        return None
    except (OSError, RuntimeError):
        return {"path": name, "reason": "unreadable"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--checksums", type=Path, default=DEFAULT_CHECKSUMS)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    try:
        entries, manifest_sha = load_checksums(args.checksums)
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as error:
        message = str(error) if isinstance(error, ValueError) else "Cannot read a valid checksum manifest"
        print(json.dumps({"status": "invalid_manifest", "message": message}))
        return 2
    root = args.data_root.resolve()
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for count, failure in enumerate(pool.map(lambda entry: check_file(root, entry), entries), 1):
            if failure:
                failures.append(failure)
            if count % 2000 == 0:
                print(f"Verified {count}/{len(entries)} files", file=sys.stderr, flush=True)
    summary = {
        "status": "fail" if failures else "pass",
        "checksums_sha256": manifest_sha,
        "expected": len(entries),
        "matched": len(entries) - len(failures),
        "missing": sum(row["reason"] == "missing" for row in failures),
        "mismatched": sum(row["reason"] == "mismatched" for row in failures),
        "unreadable": sum(row["reason"] == "unreadable" for row in failures),
        "outside_root": sum(row["reason"] == "outside_root" for row in failures),
        "failures": failures,
    }
    if args.report:
        try:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        except OSError:
            print(json.dumps({"status": "report_error", "message": "Cannot write verification report"}))
            return 2
    # Keep console output bounded even when the wrong root contains no selected files.
    console = {key: value for key, value in summary.items() if key != "failures"}
    console["first_failures"] = failures[:10]
    print(json.dumps(console))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
