import numpy as np, json
from pathlib import Path
from PIL import Image, ImageFilter
ROOT = Path("D:/RDK/data/video131/enhance_dataset/test")
groups = {"coral": [], "uieb": [], "euvp": []}
for p in sorted((ROOT/"input").iterdir()):
    n = p.name
    g = ("euvp" if n.startswith("euvp") else "uieb" if n.startswith("uieb")
         else "coral" if n.startswith("video") else None)
    if g and (ROOT/"target"/n).exists():
        groups[g].append(n)
CAPS = (0.2, 0.25, 0.3, 0.4)
res = {}
for g, ns in groups.items():
    if g == "euvp":
        rng = np.random.default_rng(0)
        ns = list(rng.choice(ns, 300, replace=False))
    px = 0
    excess = {c: 0.0 for c in CAPS}
    e2 = 0.0
    lf = {4: 0.0, 8: 0.0, 16: 0.0}
    luma_lf8 = 0.0; luma_e2 = 0.0
    chroma_e2 = 0.0; chroma_lf8 = 0.0
    mean_abs = np.zeros(3)
    frac_gt = {0.1: 0, 0.2: 0, 0.3: 0}
    for nm in ns:
        a = Image.open(ROOT/"input"/nm).convert("RGB")
        b = Image.open(ROOT/"target"/nm).convert("RGB")
        if a.size != b.size:
            b = b.resize(a.size, Image.BICUBIC)
        A = np.asarray(a, np.float32)/255.
        B = np.asarray(b, np.float32)/255.
        D = B - A
        ad = np.abs(D)
        px += D.size
        mean_abs += ad.reshape(-1, 3).sum(0)
        e2 += float((D**2).sum())
        for c in CAPS:
            excess[c] += float((np.clip(ad - c, 0, None)**2).sum())
        for t in frac_gt:
            frac_gt[t] += int((ad > t).sum())
        for s in lf:
            low = np.empty_like(D)
            for c in range(3):
                u8 = np.clip(D[:, :, c]*0.5 + 0.5, 0, 1)*255.0
                im = Image.fromarray(u8.astype(np.uint8)).filter(ImageFilter.GaussianBlur(s))
                low[:, :, c] = (np.asarray(im, np.float32)/255.0 - 0.5)*2
            lf[s] += float((low**2).sum())
            if s == 8:
                lum = D.mean(2); ll = low.mean(2)
                luma_e2 += float((lum**2).sum()); luma_lf8 += float((ll**2).sum())
                ch = D - lum[..., None]; cl = low - ll[..., None]
                chroma_e2 += float((ch**2).sum()); chroma_lf8 += float((cl**2).sum())
    bound = {str(c): float(10*np.log10(1.0/max(excess[c]/px, 1e-12))) for c in CAPS}
    res[g] = {
        "n_eval": len(ns),
        "frac_abs_gt": {str(t): frac_gt[t]/px for t in frac_gt},
        "mean_abs_rgb": (mean_abs/(px/3)).tolist(),
        "cap_bound_psnr": bound,
        "lf_energy_frac_sigma": {str(s): lf[s]/e2 for s in lf},
        "luma_lf_frac_s8": luma_lf8/luma_e2,
        "chroma_lf_frac_s8": chroma_lf8/chroma_e2,
        "luma_energy_share": luma_e2/e2,
    }
    print(g, "n", len(ns),
          "| cap-bound 0.2/0.25/0.3/0.4:", " ".join(f"{bound[str(c)]:.2f}" for c in CAPS),
          "| >0.2px %.3f >0.3px %.3f" % (frac_gt[0.2]/px, frac_gt[0.3]/px),
          "| LF frac s4/8/16:", " ".join(f"{lf[s]/e2:.2f}" for s in (4, 8, 16)),
          "| luma LF %.2f chroma LF %.2f luma-share %.2f" % (luma_lf8/luma_e2, chroma_lf8/chroma_e2, luma_e2/e2),
          "| mean|d| RGB", np.round(mean_abs/(px/3), 3).tolist())
json.dump(res, open("D:/RDK/experiments/results/phys/diag_main_residual2.json", "w"), indent=1)
