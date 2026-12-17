import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

from metric_depth.dataset.flsea import FLSea


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.gt = np.tile(np.array([0,1.25,2.5,np.nan],np.float32),(28,14))
        tifffile.imwrite(self.root/'rgb.tiff',np.full((28,56,3),128,np.uint8),photometric='rgb')
        tifffile.imwrite(self.root/'gt.tif',self.gt)
        self.manifest = self.root/'manifest.jsonl'
        self.manifest.write_text(json.dumps({'sample_id':'sea/a/100','sequence':'sea/a',
                                            'frame_id':'100','image':'rgb.tiff','depth':'gt.tif',
                                            'split':'unassigned','variant':'original'})+'\n')

    def test_eval_preserves_gt_grid_and_absolute_values(self):
        item = FLSea(self.manifest,self.root,'val',size=(42,42),allow_unassigned=True)[0]
        self.assertEqual(tuple(item['depth'].shape),self.gt.shape)
        self.assertEqual(tuple(item['image'].shape),(3,42,84))
        np.testing.assert_array_equal(item['valid_mask'].numpy(),np.isfinite(self.gt)&(self.gt>0))
        np.testing.assert_array_equal(item['depth'].numpy(),np.nan_to_num(self.gt))
        self.assertTrue(np.isfinite(item['depth'].numpy()).all())

    def test_train_crop_keeps_mask_and_gt_consistent(self):
        item = FLSea(self.manifest,self.root,'train',size=(42,42),allow_unassigned=True)[0]
        self.assertEqual(tuple(item['image'].shape),(3,42,42))
        self.assertEqual(tuple(item['depth'].shape),(42,42))
        np.testing.assert_array_equal(item['valid_mask'].numpy(),item['depth'].numpy()>0)
        self.assertTrue(set(np.unique(item['depth'].numpy())) <= {0,1.25,2.5})

    def test_unassigned_manifest_cannot_accidentally_train(self):
        with self.assertRaisesRegex(ValueError,'smoke-test only'):
            FLSea(self.manifest,self.root,'train')

    def test_explicit_depth_range_masks_instead_of_clipping(self):
        item = FLSea(self.manifest,self.root,'val',max_depth=2.,allow_unassigned=True)[0]
        self.assertEqual(set(np.unique(item['depth'].numpy())),{0,1.25})
        np.testing.assert_array_equal(item['valid_mask'].numpy(),self.gt==1.25)


if __name__ == '__main__':
    unittest.main()
