"""Reproduce/check the project FLSea VI v5 split using only committed metadata."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

REPO = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(REPO))
from tools.flsea.verify_files import load_checksums

SPLITS = ('train', 'val', 'test')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def partition(rows, excluded, plan):
    """Require a complete partition of unique usable samples and whole groups."""
    by_id = {row['sample_id']: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError('Duplicate sample IDs')
    for field in ('image', 'depth'):
        if len({row[field] for row in rows}) != len(rows):
            raise ValueError(f'Duplicate {field} paths')
    assignments = plan['sequences']
    if set(assignments) != {row['sequence'] for row in rows}:
        raise ValueError('Plan must cover exactly the available sequences')
    group_splits = defaultdict(set)
    for cfg in assignments.values():
        if cfg['split'] not in SPLITS or not cfg['overlap_group']:
            raise ValueError('Invalid split or overlap group')
        group_splits[cfg['overlap_group']].add(cfg['split'])
    if any(len(splits) != 1 for splits in group_splits.values()):
        raise ValueError('An overlap group crosses split boundaries')
    excluded_ids = set()
    for row in excluded:
        sample_id = row['sample_id']
        if sample_id not in by_id or sample_id in excluded_ids:
            raise ValueError('Unknown or duplicate excluded sample')
        if any(row[field] != by_id[sample_id][field] for field in ('image', 'depth')):
            raise ValueError('Excluded sample paths do not match the inventory')
        excluded_ids.add(sample_id)
    result = {split: [] for split in SPLITS}
    for row in sorted(rows, key=lambda r: r['sample_id']):
        if row['sample_id'] not in excluded_ids:
            cfg = assignments[row['sequence']]
            result[cfg['split']].append(dict(row, **cfg))
    if not all(result.values()):
        raise ValueError('Every split must contain usable samples')
    return result


def build_release(repo):
    folder = repo / 'data_manifests/flsea_vi_v5'
    source = json.loads((folder / 'source.json').read_text(encoding='utf-8'))
    entries, checksum = load_checksums(folder / 'SHA256SUMS')
    if checksum != source['sha256sums_sha256'] or len(entries) != source['expected_files']:
        raise ValueError('Source inventory checksum/count mismatch')
    excluded_raw = (folder / 'excluded_samples.json').read_bytes()
    if sha(excluded_raw) != source['excluded_samples_sha256']:
        raise ValueError('Exclusion checksum mismatch')
    excluded = json.loads(excluded_raw)
    plan_raw = (folder / 'split_plan.json').read_bytes()
    plan = json.loads(plan_raw)
    if plan['dataset_version'] != source['kaggle_version'] or plan['status'] != 'released':
        raise ValueError('Split plan version/status mismatch')
    review_raw = (repo / plan['review_record']).read_bytes()
    files = dict(entries)
    rows = []
    for name in sorted(files):
        match = re.fullmatch(r'((?:canyons|red_sea)/[^/]+)/imgs/([0-9]+)\.tiff', name)
        if match:
            sequence, frame = match.groups()
            depth = f'{sequence}/depth/{frame}_SeaErra_abs_depth.tif'
            if depth not in files:
                raise ValueError(f'Missing exact-timestamp GT for {name}')
            rows.append({'sample_id': f'{sequence}/{frame}', 'sequence': sequence,
                         'frame_id': frame, 'image': name, 'depth': depth, 'variant': 'original'})
    parts = partition(rows, excluded, plan)
    raw_counts = Counter(row['sequence'] for row in rows)
    usable_counts = Counter(row['sequence'] for part in parts.values() for row in part)
    if len(rows) != source['rgb_gt_pairs'] or len(excluded) != source['excluded_pairs']:
        raise ValueError('Pair/exclusion counts do not match source.json')
    if sum(usable_counts.values()) != source['usable_pairs']:
        raise ValueError('Usable sample count mismatch')
    for sequence, counts in source['per_sequence'].items():
        if raw_counts[sequence] != counts['pairs'] or usable_counts[sequence] != counts['usable']:
            raise ValueError(f'Sequence count mismatch: {sequence}')
    # A second guard catches byte-identical RGB saved under different names.
    digest_splits = defaultdict(set)
    for split, part in parts.items():
        for row in part:
            digest_splits[files[row['image']]].add(split)
    if any(len(splits) > 1 for splits in digest_splits.values()):
        raise ValueError('Identical RGB contents occur in different splits')
    outputs = {}
    for split, part in parts.items():
        outputs[f'{split}.txt'] = ''.join(f"{r['image']} {r['depth']}\n" for r in part).encode('utf-8')
        outputs[f'{split}.jsonl'] = ''.join(json.dumps(r, separators=(',', ':'))+'\n' for r in part).encode('utf-8')
    counts = {split: len(part) for split, part in parts.items()}
    summary = {
        'release_id': plan['release_id'], 'type': plan['type'], 'source': source['kagglehub_handle'],
        'source_checksums_sha256': checksum, 'exclusions_sha256': sha(excluded_raw),
        'split_plan_sha256': sha(plan_raw), 'split_review_sha256': sha(review_raw),
        'raw_pairs': len(rows), 'excluded_pairs': len(excluded), 'usable_pairs': sum(counts.values()),
        'counts': counts,
        'percentages': {split: round(100*count/sum(counts.values()), 4) for split,count in counts.items()},
        'per_sequence': {sequence: dict(plan['sequences'][sequence], usable=usable_counts[sequence]) for sequence in sorted(raw_counts)},
        'checks': {'complete_partition': True, 'sample_overlap': 0, 'sequence_overlap': 0,
                   'declared_group_overlap': 0, 'exact_rgb_content_overlap': 0, 'excluded_present': 0},
        'spatial_disjointness_proven': False,
        'files': {name: {'sha256':sha(raw),'lines':len(raw.splitlines())} for name,raw in outputs.items()},
    }
    outputs['summary.json'] = json_bytes(summary)
    outputs['SHA256SUMS'] = ''.join(f'{sha(raw)}  {name}\n' for name,raw in sorted(outputs.items())).encode('ascii')
    return {'counts': counts, 'parts': parts, 'files': outputs}


def write_release(output, products):
    output.mkdir(parents=True, exist_ok=True)
    for name, raw in products['files'].items():
        (output / name).write_bytes(raw)


def check_release(output, products):
    return [name for name,raw in products['files'].items()
            if not (output/name).is_file() or (output/name).read_bytes() != raw]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=REPO/'splits')
    parser.add_argument('--check', action='store_true', help='Check committed lists without rewriting them')
    parser.add_argument('--data-root', type=Path, help='Also check all selected RGB/GT paths exist under this root')
    args = parser.parse_args()
    try:
        products = build_release(REPO)
        if args.check:
            changed = check_release(args.output, products)
            if changed:
                print(json.dumps({'status':'fail','changed_or_missing':changed}))
                return 1
        else:
            write_release(args.output, products)
        checked_files = 0
        if args.data_root:
            root = args.data_root.resolve()
            for rows in products['parts'].values():
                for row in rows:
                    for field in ('image','depth'):
                        path = (root / row[field]).resolve()
                        if not path.is_relative_to(root) or not path.is_file():
                            raise ValueError(f'Missing file or path outside root: {row[field]}')
                        checked_files += 1
        print(json.dumps({'status':'pass', 'counts':products['counts'], 'checked_files':checked_files}))
        return 0
    except (ValueError, KeyError, OSError, TypeError) as error:
        message = str(error) if isinstance(error,ValueError) else 'Cannot read valid split inputs or outputs'
        print(json.dumps({'status':'error','message':message}))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
