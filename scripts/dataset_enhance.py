"""Paired enhancement dataset reader for enhance_dataset/.

Layout
  enhance_dataset/{train,val,test}/input/<source>__<name>.<ext>   LQ RGB
  enhance_dataset/{train,val,test}/target/<source>__<name>.<ext>  HQ RGB (GT)

Resolutions differ (256x256 EUVP, 1280x720 video, mixed UIEB), so train with
random crops; for val/test use full-image (resize to multiples of 8) or a
centre crop, and report metrics at native size.

    from dataset_enhance import EnhancePairs
    ds = EnhancePairs("D:/RDK/data/video131/enhance_dataset", "train", crop=256)
    lq, gt = ds[0]                     # torch.FloatTensor 3xHxW in [0,1]
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _to_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr.transpose(2, 0, 1).astype(np.float32) / 255.0)


class EnhancePairs(Dataset):
    def __init__(self, root, split="train", crop=None, augment=False,
                 source=None, min_side=64, box=False):
        self.root = Path(root) / split
        self.crop = crop
        self.augment = augment
        # box=True also returns the crop window (y, x, ch, cw, H, W) so a spatially
        # defined requirement map, computed on the whole image, can be cropped the
        # same way. Geometric augmentation is skipped in that mode: it would move
        # the map out of sync with the image.
        self.box = box
        names = sorted(p.name for p in (self.root / "input").iterdir()
                       if p.suffix.lower() in EXTS)
        if source:
            keep = {source} if isinstance(source, str) else set(source)
            names = [n for n in names if n.split("__", 1)[0] in keep]
        # keep only complete pairs
        self.names = [n for n in names if (self.root / "target" / n).exists()]
        self.skipped = len(names) - len(self.names)
        self.min_side = min_side

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        lq = np.asarray(Image.open(self.root / "input" / name).convert("RGB"))
        gt = np.asarray(Image.open(self.root / "target" / name).convert("RGB"))
        h, w = lq.shape[:2]
        y = x = 0
        ch = cw = min(h, w)

        if self.crop:
            ch = cw = self.crop
            if min(h, w) < self.crop:  # upscale small EUVP samples
                s = self.crop / min(h, w)
                nw, nh = max(cw, int(round(w * s))), max(ch, int(round(h * s)))
                lq = np.asarray(Image.fromarray(lq).resize((nw, nh), Image.BICUBIC))
                gt = np.asarray(Image.fromarray(gt).resize((nw, nh), Image.BICUBIC))
                h, w = lq.shape[:2]
            y = np.random.randint(0, h - ch + 1)
            x = np.random.randint(0, w - cw + 1)
            lq, gt = lq[y:y + ch, x:x + cw], gt[y:y + ch, x:x + cw]

        if self.augment and not self.box:
            if np.random.rand() < 0.5:
                lq, gt = lq[:, ::-1], gt[:, ::-1]
            if np.random.rand() < 0.5:
                lq, gt = lq[::-1], gt[::-1]
            k = np.random.randint(4)
            if k:
                lq, gt = np.rot90(lq, k), np.rot90(gt, k)

        out = (_to_tensor(np.ascontiguousarray(lq)), _to_tensor(np.ascontiguousarray(gt)))
        if self.box:
            return out + ((y, x, ch, cw, h, w),)
        return out


class EnhanceFull(EnhancePairs):
    """Eval mode: whole image, no crop, keeps native size (padded to /8)."""

    def __init__(self, root, split, **kw):
        super().__init__(root, split, crop=None, augment=False, **kw)

    def __getitem__(self, i):
        name = self.names[i]
        lq = np.asarray(Image.open(self.root / "input" / name).convert("RGB"))
        gt = np.asarray(Image.open(self.root / "target" / name).convert("RGB"))
        h, w = lq.shape[:2]
        ph, pw = (-h) % 8, (-w) % 8
        if ph or pw:
            lq = np.pad(lq, ((0, ph), (0, pw), (0, 0)), mode="reflect")
            gt = np.pad(gt, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        return _to_tensor(lq), _to_tensor(gt), name, (h, w)


if __name__ == "__main__":
    for sp in ("train", "val", "test"):
        ds = EnhancePairs(r"D:/RDK/data/video131/enhance_dataset", sp, crop=256)
        lq, gt = ds[0]
        print(sp, len(ds), tuple(lq.shape), float(lq.mean()), float(gt.mean()))
