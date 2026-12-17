"""Small end-to-end C plumbing check, isolated from all formal teacher caches."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import torch
from torch.utils.data import DataLoader, Subset

from losses import build_loss
from metric_depth.dataset.flsea import FLSea
from tools.flsea.make_pseudo import infer
from training.c_pseudo import MixedDataset, RGBPool, pool_for
from training.config import load_config
from training.model import build_model


def main():
    torch.manual_seed(0)
    cfg = load_config("configs/train/c_l20_392.json")
    dc = cfg["data"]
    full = pool_for(cfg)
    rows = full.rows[::len(full)//4][:4]
    pool = RGBPool(rows, full.root, full.size)
    labeled = FLSea(dc["train_manifest"],dc["root"],"train",size=(392,392))
    # Use the official initialization only to exercise data and gradient paths.
    # This smoke test never writes into the formal teacher cache.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        infer(model,pool,folder,2,0,device)
        mixed = MixedDataset(labeled,pool,folder)
        batch = next(iter(DataLoader(Subset(mixed,[0,len(labeled),1,len(labeled)+1]), batch_size=4)))
        image, target, mask = [batch[k].to(device) for k in ("image","target","valid_mask")]
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=5e-6)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=device.type=="cuda"):
            pred = model(image)
        pred.retain_grad()
        loss,_ = build_loss(cfg["loss"])(pred.float(),target,mask,gt_type="disparity",image=image)
        loss.backward()
        norm = pred.grad.float().abs().flatten(1).sum(1)
        if not torch.isfinite(loss) or not torch.isfinite(norm).all() or (norm == 0).any():
            raise ValueError("Missing or non-finite gradients")
        opt.step()
        print(json.dumps({"status":"pass","pseudo_written":len(pool),
                          "labeled_batch":2,"pseudo_batch":2,"nonzero_gradient_frames":int((norm>0).sum())}))


if __name__ == "__main__":
    main()
