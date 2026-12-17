"""Prevent split leakage, incomplete partitions and accidental split edits."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / 'tools/flsea/build_splits.py'


class SplitTests(unittest.TestCase):
    def module(self):
        self.assertTrue(TOOL.is_file(), 'Split builder must be implemented')
        spec = importlib.util.spec_from_file_location('build_splits', TOOL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def fixture(self):
        rows = [{'sample_id': f'canyons/{seq}/{i}', 'sequence': f'canyons/{seq}',
                 'image': f'canyons/{seq}/imgs/{i}.tiff',
                 'depth': f'canyons/{seq}/depth/{i}_SeaErra_abs_depth.tif'}
                for seq in ('a', 'b', 'c') for i in (1, 2)]
        plan = {'sequences': {f'canyons/{seq}': {'split': split, 'overlap_group': seq}
                             for seq, split in zip(('a','b','c'), ('train','val','test'))}}
        return rows, plan

    def test_complete_deterministic_partition_and_exclusions(self):
        module = self.module()
        rows, plan = self.fixture()
        excluded = [dict(rows[0], reason='no finite positive GT pixels')]
        split = module.partition(rows, excluded, plan)
        self.assertEqual({k:len(v) for k,v in split.items()}, {'train':1,'val':2,'test':2})
        self.assertEqual(split, module.partition(list(reversed(rows)), excluded, plan))
        ids = [r['sample_id'] for group in split.values() for r in group]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertNotIn(rows[0]['sample_id'], ids)
        self.assertEqual(set(ids), {r['sample_id'] for r in rows[1:]})

    def test_rejects_duplicate_missing_unknown_and_group_leakage(self):
        module = self.module()
        for case in ('duplicate', 'missing_sequence', 'unknown_sequence', 'group_leakage',
                     'unknown_exclusion', 'wrong_exclusion_path', 'empty_split'):
            with self.subTest(case=case):
                rows, plan = self.fixture()
                excluded = []
                if case == 'duplicate': rows.append(dict(rows[0]))
                if case == 'missing_sequence': del plan['sequences']['canyons/a']
                if case == 'unknown_sequence': plan['sequences']['canyons/d'] = dict(plan['sequences']['canyons/a'])
                if case == 'group_leakage': plan['sequences']['canyons/b']['overlap_group'] = 'a'
                if case == 'unknown_exclusion': excluded = [dict(rows[0],sample_id='missing')]
                if case == 'wrong_exclusion_path': excluded = [dict(rows[0],depth=rows[1]['depth'])]
                if case == 'empty_split': excluded = rows[:2]
                with self.assertRaises(ValueError): module.partition(rows,excluded,plan)

    def test_published_lists_reproduce_and_detect_tampering(self):
        module = self.module()
        products = module.build_release(REPO)
        self.assertEqual(products['counts'], {'train':18014,'val':951,'test':1520})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            module.write_release(out, products)
            self.assertEqual(module.check_release(out,products), [])
            train = out/'train.txt'
            train.write_bytes(train.read_bytes()+b'changed\n')
            self.assertIn('train.txt', module.check_release(out,products))


if __name__ == '__main__':
    unittest.main()
