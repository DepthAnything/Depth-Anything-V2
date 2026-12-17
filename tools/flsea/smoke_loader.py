"""Exercise C's loader on real TIFFs without loading or training a model."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import torch
from torch.utils.data import DataLoader
from metric_depth.dataset.flsea import FLSea, seed_worker


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True)
    p.add_argument('--manifest',required=True)
    p.add_argument('--mode',choices=['train','val','test'],default='val')
    p.add_argument('--allow-unassigned',action='store_true',help='Smoke test ONLY, not training/evaluation')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int,default=42)
    args = p.parse_args()
    ds = FLSea(args.manifest,args.root,args.mode,allow_unassigned=args.allow_unassigned)
    loader = DataLoader(ds,batch_size=2 if args.mode=='train' else 1,num_workers=args.workers,
                        worker_init_fn=seed_worker,generator=torch.Generator().manual_seed(args.seed))
    batch = next(iter(loader))
    print(json.dumps({'mode':args.mode,'samples':len(ds),
                      'scale_to_m':ds.depth_scale,'min_depth':ds.min_depth,'max_depth':ds.max_depth,
                      'image_shape':list(batch['image'].shape),
                      'depth_shape':list(batch['depth'].shape),
                      'image_dtype':str(batch['image'].dtype),
                      'depth_dtype':str(batch['depth'].dtype),
                      'mask_dtype':str(batch['valid_mask'].dtype),
                      'all_finite':bool(torch.isfinite(batch['depth']).all()),
                      'valid_pixels':int(batch['valid_mask'].sum()),
                      'sample_ids':batch['sample_id']}))


if __name__ == '__main__':
    main()
