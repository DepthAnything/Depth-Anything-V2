"""Reproduce overflow in validation and in the offline teacher cache."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from evaluation.datasets import PRESETS
from evaluation.evaluate import evaluate
from tools.flsea.make_pseudo import infer
from training.c_pseudo import cache_path, read_disp
from training.train import run_eval


class DisparityStorageTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.gt = np.linspace(1., 5., 16, dtype=np.float32).reshape(4, 4)
        self.pairs = [("frame.tiff", "gt.tiff")]
        self.cfg = {"data": {"root": ".", "input_size": 392},
                    "eval": {"preset": "flsea", "align": "lsq_disp"}}

    def score(self, disp):
        model = Mock()
        model.infer_image.return_value = disp
        with patch("training.train.read_rgb_bgr"), patch("evaluation.evaluate.read_depth_m", return_value=self.gt):
            metrics = run_eval(model, self.cfg, self.pairs, self.root, save_pred=True)
            stored = np.load(self.root / "pred/frame.npy")
            replay, _ = evaluate(self.pairs, ".", PRESETS["flsea"], lambda *_: stored.astype(np.float32),
                                 "disparity", "lsq_disp")
        self.assertEqual(metrics, replay)
        return stored, metrics["per_image"]["abs_rel"]

    def test_large_finite_prediction_is_preserved(self):
        disp = 16_000_000 / self.gt
        stored, error = self.score(disp)
        self.assertEqual(stored.dtype, np.float32)
        np.testing.assert_array_equal(stored, disp)
        self.assertLess(error, 1e-6)

    def test_ordinary_prediction_keeps_existing_rounding(self):
        disp = 65504. / self.gt
        stored, _ = self.score(disp)
        self.assertEqual(stored.dtype, np.float16)
        np.testing.assert_array_equal(stored, disp.astype(np.float16))

    def test_nonfinite_model_and_saved_predictions_are_rejected(self):
        for bad in (np.nan, np.inf):
            disp = self.gt.copy()
            disp[0, 0] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.score(disp)
            with patch("evaluation.evaluate.read_depth_m", return_value=self.gt), self.assertRaises(ValueError):
                evaluate(self.pairs, ".", PRESETS["flsea"], lambda *_: disp, "disparity", "lsq_disp")

    def test_teacher_cache_roundtrip_and_resume_for_large_predictions(self):
        class Pool:
            rows = [{"sample_id": "canyons/a/01"}]

            def __len__(self):
                return 1

            def __getitem__(self, index):
                return torch.zeros(3, 4, 4), index

        teacher = Mock()
        disp = 16_000_000 / self.gt
        teacher.return_value = torch.from_numpy(disp[None])
        pool = Pool()
        for _ in range(2):
            infer(teacher, pool, self.root, 1, 0, torch.device("cpu"))
        teacher.assert_called_once()
        np.testing.assert_array_equal(read_disp(cache_path(self.root, pool.rows[0]), disp.shape), disp)
