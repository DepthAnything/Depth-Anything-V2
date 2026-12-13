"""Checks that C's fixed label budget cannot admit held-out or hidden targets."""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ProtocolTests(unittest.TestCase):
    def test_training_inventory_only_and_no_hidden_labels(self):
        from tools.flsea.label_budget import build
        a, b, meta = build(ROOT / 'splits')
        self.assertEqual((len(a), len(b)), (3603, 14411))
        self.assertEqual(len(meta['per_sequence']), 10)
        held = {json.loads(s)['image'] for k in ('val','test')
                for s in (ROOT/'splits'/f'{k}.jsonl').read_text().splitlines()}
        all_train = {json.loads(s)['image'] for s in (ROOT/'splits/train.jsonl').read_text().splitlines()}
        names = [r['image'] for r in a + b]
        self.assertFalse(set(names) & held)
        self.assertEqual(set(names), all_train)
        self.assertEqual(len(set(names)), len(names))
        self.assertTrue(all(r['depth'].endswith('.tif') for r in a))
        self.assertTrue(all(set(r) == {'sample_id','image','split','sequence','frame_id'} for r in b))
        self.assertEqual((a,b,meta), build(ROOT / 'splits'))

    def test_corrupted_source_is_rejected(self):
        import tempfile
        import shutil
        from tools.flsea.label_budget import build
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('train.jsonl','val.jsonl','test.jsonl','summary.json'):
                shutil.copy(ROOT/'splits'/name, tmp)
            with (Path(tmp)/'train.jsonl').open('ab') as f:
                f.write((ROOT/'splits/val.jsonl').read_bytes().splitlines()[0]+b'\n')
            with self.assertRaises(ValueError):
                build(Path(tmp))
