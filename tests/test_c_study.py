"""Only validation can select a student checkpoint, before any test evaluation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest


class StudyTests(unittest.TestCase):
    def test_refuses_partial_or_inconsistent_checkpoint_selection(self):
        from tools.flsea.c_study import select
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'ckpt').mkdir()
            (root/'ckpt/best.pth').write_bytes(b'best')
            rows = [dict(epoch=i, step=(i+1)*2251, abs_rel=v,rmse=.2,d1=.8)
                    for i,v in enumerate([.25,.19,.17,.18,.20])]
            summary = root/'summary.json'
            summary.write_text(json.dumps({'best_val':rows[2]}))
            log = root/'val_log.jsonl'
            log.write_text(''.join(json.dumps(r)+'\n' for r in rows[:-1]))
            with self.assertRaises(ValueError):
                select(root)
            log.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            self.assertEqual(select(root)['best_epoch'],3)
            summary.write_text(json.dumps({'best_val':rows[4]}))
            with self.assertRaises(ValueError):
                select(root)

    def test_matched_protocol_across_seeds(self):
        from tools.flsea.c_study import experiment
        from training.config import load_config
        for seed in (0,1):
            configs = []
            for mixed in (False,True):
                name, path, overrides = experiment(seed,mixed)
                cfg = load_config(path,overrides)
                self.assertEqual(cfg['exp_name'],name)
                self.assertEqual(cfg['seed'],seed)
                self.assertEqual(cfg['data']['train_manifest'],'splits/c20/labeled.jsonl')
                self.assertTrue(not cfg['data']['train_limit'] and not cfg['data']['val_limit'])
                self.assertEqual(bool(cfg['data']['pseudo_dir']),mixed)
                if mixed:
                    self.assertTrue(cfg['data']['pseudo_dir'].endswith(f'_s{seed}'))
                configs.append(cfg)
            for key in ('model','loss','optim','sched','train','eval','freeze','lora','se'):
                self.assertEqual(configs[0][key], configs[1][key])
