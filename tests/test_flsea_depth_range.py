"""Exercise the 40 m protocol through TIFF loading, a train step and scoring."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile
import torch

from evaluation.datasets import PRESETS
from evaluation.evaluate import evaluate
from evaluation.metrics import valid_mask
from metric_depth.dataset.flsea import FLSea

REPO = Path(__file__).resolve().parents[1]


class DepthRangeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        values = np.array([
            0, -1, 0.001, np.nextafter(np.float32(0.001), np.float32(1)),
            0.0009, 1.25, 20, 25, 38.9, np.nextafter(np.float32(40), np.float32(0)),
            40, 41, np.nan, np.inf,
        ], dtype=np.float32)
        self.gt = np.tile(values, (42, 3))
        self.expected = np.isfinite(self.gt) & (self.gt > 0.001) & (self.gt < 40.0)
        tifffile.imwrite(self.root/'rgb.tiff', np.full((42,42,3),128,np.uint8), photometric='rgb')
        tifffile.imwrite(self.root/'gt.tif', self.gt)

    def dataset(self, mode):
        path = self.root/f'{mode}.jsonl'
        path.write_text(json.dumps({'sample_id':'canyons/example/100',
            'sequence':'canyons/example','frame_id':'100','image':'rgb.tiff',
            'depth':'gt.tif','variant':'original','split':mode})+'\n', encoding='utf-8')
        return FLSea(path,self.root,mode,size=(42,42))

    def test_shared_training_config_and_eval_preset(self):
        config_path = REPO/'configs/flsea.json'
        self.assertTrue(config_path.is_file(), 'Publish the shared FLSea depth config')
        cfg = json.loads(config_path.read_text(encoding='utf-8'))
        self.assertEqual(cfg, {'scale_to_m':1.0, 'min_depth':0.001, 'max_depth':40.0})
        preset = PRESETS['flsea']
        for mode in ('train','val','test'):
            ds = self.dataset(mode)
            self.assertEqual((ds.depth_scale,ds.min_depth,ds.max_depth),
                             (cfg['scale_to_m'],cfg['min_depth'],cfg['max_depth']))
        self.assertEqual((preset.scale_to_m,preset.min_depth,preset.max_depth),
                         (1.0,0.001,40.0))

    def test_same_exclusive_mask_in_all_loader_modes_and_training_step(self):
        preset = PRESETS['flsea']
        for mode in ('train','val','test'):
            with self.subTest(mode=mode):
                item = self.dataset(mode)[0]
                mask = item['valid_mask']
                np.testing.assert_array_equal(mask.numpy(), self.expected)
                np.testing.assert_array_equal(mask.numpy(), valid_mask(self.gt,preset.min_depth,preset.max_depth))
                self.assertTrue(torch.isfinite(item['depth']).all())
                np.testing.assert_array_equal(item['depth'].numpy()[self.expected],self.gt[self.expected])
                self.assertTrue((item['depth'][~mask]==0).all())
                if mode == 'train':
                    # Minimal relative-depth loss step verifies the loader contract;
                    # this does not benchmark or train a Depth Anything V2 model.
                    pred = torch.nn.Parameter(torch.zeros_like(item['depth']))
                    optimizer = torch.optim.SGD([pred],lr=0.01)
                    loss = (pred[mask] - item['depth'][mask].reciprocal()).square().mean()
                    loss.backward()
                    far = torch.from_numpy(self.expected & (self.gt >= 20))
                    self.assertTrue((pred.grad[far] != 0).all())
                    self.assertTrue((pred.grad[~mask] == 0).all())
                    optimizer.step()
                    self.assertTrue(torch.isfinite(pred).all())
                    self.assertTrue((pred[far] != 0).all())

    def test_real_evaluation_path_counts_far_pixels_and_reports_40m(self):
        pred = np.where(self.expected, self.gt, 1.0)
        pairs = [(str(self.root/'rgb.tiff'), str(self.root/'gt.tif'))]
        summary, rows = evaluate(pairs,str(self.root),PRESETS['flsea'],
                                 lambda *_: pred,'depth','none')
        self.assertEqual(summary['max_depth'],40.0)
        self.assertEqual(rows[0]['n_valid'],int(self.expected.sum()))
        self.assertEqual(summary['per_image']['abs_rel'],0.0)
        self.assertEqual(summary['per_image']['d1'],1.0)


if __name__ == '__main__':
    unittest.main()
