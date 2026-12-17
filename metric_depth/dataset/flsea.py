"""Original RGB + native float32 absolute-depth TIFFs from FLSea VI.

No IMU/stereo inputs, GT min-max normalization, inverse-depth conversion,
hole filling or augmentation beyond the upstream train resize/random crop.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset

from configs.flsea import FLSEA_DEPTH
from evaluation.metrics import valid_mask as depth_valid_mask
from .transform import Resize, NormalizeImage, PrepareForNet, Crop


class FLSea(Dataset):
    def __init__(self, manifest_path, data_root, mode, size=(518, 518),
                 depth_scale=FLSEA_DEPTH.scale_to_m, min_depth=FLSEA_DEPTH.min_depth,
                 max_depth=FLSEA_DEPTH.max_depth,
                 allow_unassigned=False):
        if mode not in {'train', 'val', 'test'}:
            raise ValueError('mode must be train, val or test')
        if not np.isfinite(depth_scale) or depth_scale <= 0:
            raise ValueError('depth_scale must be positive and finite')
        if not np.isfinite(min_depth) or min_depth < 0:
            raise ValueError('min_depth must be finite and nonnegative')
        if max_depth is not None and (not np.isfinite(max_depth) or max_depth <= min_depth):
            raise ValueError('max_depth must be finite and exceed min_depth')
        if len(size) != 2 or any(s <= 0 or s % 14 for s in size):
            raise ValueError('size=(height,width) must contain positive multiples of 14')
        self.root = Path(data_root).resolve()
        self.mode = mode
        self.depth_scale = depth_scale
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.rows = [json.loads(line) for line in Path(manifest_path).read_text(encoding='utf-8').splitlines() if line.strip()]
        if not self.rows:
            raise ValueError('Empty manifest')
        ids = set()
        for r in self.rows:
            if r['sample_id'] in ids:
                raise ValueError(f'Duplicate sample_id: {r["sample_id"]}')
            ids.add(r['sample_id'])
            split = r.get('split', 'unassigned')
            if split != mode and not (allow_unassigned and split == 'unassigned'):
                raise ValueError(f'Manifest split {split} is not {mode}; unassigned is smoke-test only')
            if r.get('variant', 'original') != 'original':
                raise ValueError('Baseline loader expects original RGB only')
            for key in ['image','depth']:
                rel = Path(r[key])
                if rel.is_absolute() or '..' in rel.parts:
                    raise ValueError('Manifest paths must be relative and stay under data_root')
                resolved = (self.root/rel).resolve()
                resolved.relative_to(self.root)
                if not resolved.is_file():
                    raise FileNotFoundError(resolved)
        h,w = size
        self.resize = Resize(width=w, height=h, resize_target=(mode=='train'),
                             keep_aspect_ratio=True, ensure_multiple_of=14,
                             resize_method='lower_bound', image_interpolation_method=cv2.INTER_CUBIC)
        self.normalize = NormalizeImage(mean=[.485,.456,.406],std=[.229,.224,.225])
        self.prepare = PrepareForNet()
        self.crop = Crop((h,w))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = tifffile.imread(self.root/row['image'])
        depth = tifffile.imread(self.root/row['depth'])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f'Unexpected RGB format: {row["sample_id"]}')
        if depth.dtype != np.float32 or depth.ndim != 2 or image.shape[:2] != depth.shape:
            raise ValueError(f'Unexpected GT format/alignment: {row["sample_id"]}')
        original_size = depth.shape
        depth = depth * np.float32(self.depth_scale)
        # Match evaluation exactly, including exclusive endpoints and NaN/Inf.
        valid = depth_valid_mask(depth, self.min_depth,
                                 self.max_depth if self.max_depth is not None else np.inf)
        # Sanitization prevents NaNs propagating through masked losses. Holes stay
        # invalid and zero; they never become interpolated supervision.
        depth = np.where(valid, depth, 0).astype(np.float32)
        sample = {'image':image.astype(np.float32)/255.,'depth':depth,'mask':valid}
        sample = self.prepare(self.normalize(self.resize(sample)))
        if self.mode == 'train':
            sample = self.crop(sample)
        result = {
            'image':torch.from_numpy(np.ascontiguousarray(sample['image'],dtype=np.float32)),
            'depth':torch.from_numpy(np.ascontiguousarray(sample['depth'],dtype=np.float32)),
            'valid_mask':torch.from_numpy(np.ascontiguousarray(sample['mask'] > .5)),
            'image_path':str(self.root/row['image']),
            'sequence':row['sequence'], 'frame_id':row['frame_id'],
            'sample_id':row['sample_id'], 'original_size':original_size,
        }
        return result


def seed_worker(worker_id):
    """Pass to DataLoader with a seeded torch.Generator for reproducible crops."""
    np.random.seed(torch.initial_seed() % (2**32))
