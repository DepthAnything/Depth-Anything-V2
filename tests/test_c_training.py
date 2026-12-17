"""Integration coverage for D's loader with C's fixed-step controls."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json

import numpy as np
import tifffile
from training.config import load_config
from training.data import build_train_loader


class BudgetTrainingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.seq = "red_sea/example"
        self.rows = []
        for i in range(5):
            row = dict(image=f"{i}.tiff", depth=f"{i}.tif", split="train", frame_id=str(i),
                       sequence=self.seq, sample_id=f"{self.seq}/{i}")
            tifffile.imwrite(self.root / row["image"], np.zeros((28,28,3),np.uint8), photometric='rgb')
            tifffile.imwrite(self.root / row["depth"], np.full((28,28), 4., np.float32))
            self.rows.append(row)
        self.manifest = self.root / 'labels.jsonl'
        self.manifest.write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
        self.cfg = load_config(None)
        self.cfg['data'].update(train_manifest=str(self.manifest), root=str(self.root),
                                epoch_samples=24, num_workers=0, input_size=28)

    def test_supervised_sampler_repeats_only_l_and_replays_epoch(self):
        loader, _ = build_train_loader(self.cfg, self.root)
        self.assertEqual(len(loader),3)
        def draw(seed):
            loader.generator.manual_seed(seed)
            return list(loader.sampler)
        ids = draw(6)
        self.assertEqual(set(ids), set(range(5)))
        self.assertEqual(len(ids),24)
        self.assertEqual(draw(6),ids)
        self.assertNotEqual(draw(7),ids)
        for i in range(5):
            self.assertIn(ids.count(i), (4,5))
