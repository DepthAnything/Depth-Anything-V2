"""Ensure hidden GT files are unnecessary, and teacher IDs, grid and units are preserved."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import tifffile
import torch

from metric_depth.dataset.flsea import FLSea
from losses import build_loss


class PseudoTests(unittest.TestCase):
    def test_teacher_must_be_full_budget_l_only_and_same_seed(self):
        from training.config import load_config
        from tools.flsea.make_pseudo import check_teacher
        import copy
        cfg = load_config("configs/train/c_l20_392.json")
        state = dict(config=cfg, step=11255, epoch=4)
        check_teacher(state,0)
        for wrong in ("seed", "train_manifest", "pseudo_dir", "step", "size"):
            altered = copy.deepcopy(state)
            data = altered["config"]["data"]
            if wrong == "seed": altered["config"]["seed"] = 1
            if wrong == "step": altered["step"] = 12
            if wrong == "train_manifest": data["train_manifest"] = "splits/train.jsonl"
            if wrong == "pseudo_dir": data["pseudo_dir"] = "bad"
            if wrong == "size": data["input_size"] = 518
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                check_teacher(altered,0)

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.rows = []
        for i in range(2):
            stamp = str(10+i)
            image = f'canyons/a/imgs/{stamp}.tiff'
            (self.root/image).parent.mkdir(exist_ok=True, parents=True)
            rgb = np.repeat(np.arange(28, dtype=np.uint8)[None,:,None], 28, axis=0)
            tifffile.imwrite(self.root/image, np.repeat(rgb,3,axis=2), photometric='rgb')
            self.rows.append(dict(image=image, sample_id='canyons/a/'+stamp,
                                  frame_id=stamp, sequence='canyons/a',split='train'))
        tifffile.imwrite(self.root/'gt.tif',np.full((28,28),4.,np.float32))
        manifest = self.root/'labeled.jsonl'
        manifest.write_text(json.dumps(dict(self.rows[0], depth='gt.tif')))
        self.labeled = FLSea(manifest,self.root,'train',size=(28,28))

    def test_mixed_targets_use_inverse_depth_and_rgb_only(self):
        from training.c_pseudo import MixedDataset, RGBPool, cache_path
        pool = RGBPool([self.rows[1]],self.root,28)
        self.assertEqual(tuple(pool[0][0].shape), (3,28,28))
        out = cache_path(self.root,self.rows[1])
        out.parent.mkdir(parents=True,exist_ok=True)
        disp = np.tile(np.arange(28,dtype=np.float16)*2,(28,1))
        np.save(out,disp)
        ds = MixedDataset(self.labeled,pool,self.root)
        gt,pseudo = ds[0],ds[1]
        self.assertEqual(set(gt),set(pseudo))
        self.assertTrue((gt['target']==.25).all())
        self.assertTrue(pseudo['valid_mask'].all())
        np.testing.assert_array_equal(pseudo['target'].numpy(),disp)
        self.assertTrue(torch.equal(pseudo['image'],pool[0][0]))
        pred = torch.randn(2,28,28,requires_grad=True)
        loss,_ = build_loss('ssi_gm')(pred,torch.stack([gt['target'],pseudo['target']]),
                         torch.stack([gt['valid_mask'],pseudo['valid_mask']]),gt_type='disparity')
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertGreater(pred.grad[1].abs().sum().item(),0)

    def test_reject_hidden_label_or_wrong_pool(self):
        from training.c_pseudo import RGBPool
        for bad in (dict(self.rows[1],depth='hidden.tif'),dict(self.rows[1],split='val'),
                    dict(self.rows[1],image='../other.tiff'),dict(self.rows[1],frame_id='99')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RGBPool([bad],self.root,28)

    def test_missing_bad_shape_or_invalid_cache_is_not_usable(self):
        from training.c_pseudo import MixedDataset, RGBPool, cache_path
        pool = RGBPool([self.rows[1]],self.root,28)
        path = cache_path(self.root,self.rows[1])
        path.parent.mkdir(parents=True,exist_ok=True)
        ds = MixedDataset(self.labeled,pool,self.root)
        with self.assertRaises(FileNotFoundError):
            ds[1]
        for bad in (np.ones((12,28)),np.full((28,28),np.inf),np.ones((28,28))):
            np.save(path,bad.astype(np.float16))
            with self.assertRaises(ValueError):
                ds[1]
