"""Where does the A100 step time go: data loader or GPU?"""
import sys, time
sys.path.insert(0, "/project/liuziang/ARC-Depth/phys_head")
import torch
from torch.utils.data import DataLoader
from dataset_enhance import EnhancePairs

DATA = "/project/liuziang/datasets/enhance/enhance_dataset"
ds = EnhancePairs(DATA, "train", crop=256, augment=True)
print("len train", len(ds))
for nw in (0, 4, 8, 16):
    dl = DataLoader(ds, batch_size=16, shuffle=True, num_workers=nw, pin_memory=True, drop_last=True)
    it = iter(dl); next(it)
    t0 = time.time(); n = 0
    for b in it:
        n += 1
        if n >= 10:
            break
    print(f"workers={nw:>2d}  data-only {((time.time()-t0)/n):.3f} s/batch")
    del dl
