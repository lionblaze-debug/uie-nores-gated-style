import numpy as np, json, sys
from pathlib import Path
from PIL import Image, ImageFilter

ROOT = Path("D:/RDK/data/video131/enhance_dataset/test")
out = {"domains": {}, "n": 0}
groups = {"coral": [], "uieb": [], "euvp": []}
for p in sorted((ROOT/"input").iterdir()):
    n = p.name
    if n.startswith("euvp"): g = "euvp"
    elif n.startswith("uieb"): g = "uieb"
    elif n.startswith("video"): g = "coral"
    else: continue
    q = ROOT/"target"/n
    if not q.exists(): continue
    groups[g].append(n)

def stats_for(g, names, max_n=None):
    if max_n and len(names) > max_n:
        rng = np.random.default_rng(0)
        names = list(rng.choice(names, max_n, replace=False))
    sat = {t: 0 for t in (0.1, 0.15, 0.2, 0.3)}
    tot = 0
    cap_err2 = 0.0   # excess energy beyond +-0.2 cap
    d_mean = np.zeros(3); d_abs_sum = 0.0
    lf_e2 = 0.0; hf_e2 = 0.0; tot_e2 = 0.0
    per_img = []
    for n in names:
        a = Image.open(ROOT/"input"/n).convert("RGB")
        b = Image.open(ROOT/"target"/n).convert("RGB")
        if a.size != b.size: b = b.resize(a.size, Image.BICUBIC)
        A = np.asarray(a, dtype=np.float32)/255.0
        B = np.asarray(b, dtype=np.float32)/255.0
        D = B - A
        tot += D.size
        ad = np.abs(D)
        for t in sat: sat[t] += int((ad > t).sum())
        over = np.clip(ad - 0.2, 0, None)
        cap_err2 += float((over**2).sum())
        d_mean += D.reshape(-1,3).sum(0)
        d_abs_sum += float(ad.sum())
        # band split on mean-channel residual
        dm = D.mean(2, keepdims=True).repeat(3, axis=2)
        dm_u8 = np.clip(dm*0.5+0.5, 0, 1)*255
        low = np.asarray(Image.fromarray(dm_u8.astype(np.uint8)).filter(ImageFilter.GaussianBlur(8)), dtype=np.float32)/255.0
        low = (low-0.5)*2
        high = D - low
        lf_e2 += float((low**2).sum()); hf_e2 += float((high**2).sum()); tot_e2 += float((D**2).sum())
        per_img.append((n, a.size, float((D**2).mean()), float((ad>0.2).mean())))
    k = len(names)
    px = tot
    bound_mse = cap_err2 / px
    bound_psnr = 10*np.log10(1.0/ max(bound_mse, 1e-12))
    res = {
        "n_img": k,
        "frac_abs_gt": {str(t): sat[t]/px for t in sat},
        "mean_shift_rgb": (d_mean/px).tolist(),
        "mean_abs_diff": d_abs_sum/px,
        "cap_bound_psnr_if_perfect": float(bound_psnr),
        "cap_excess_mse": float(bound_mse),
        "lf_energy_frac(mean-ch, sigma8)": lf_e2/tot_e2,
        "hf_energy_frac": hf_e2/tot_e2,
        "raw_mse": tot_e2/px,
    }
    return res, per_img

for g, names in groups.items():
    r, per = stats_for(g, names)
    out["domains"][g] = r
    print(g, "n", r["n_img"], "frac>0.2", round(r["frac_abs_gt"]["0.2"],3),
          "frac>0.1", round(r["frac_abs_gt"]["0.1"],3),
          "cap-bound PSNR", round(r["cap_bound_psnr_if_perfect"],2),
          "raw-identity PSNR", round(10*np.log10(1/max(r["raw_mse"],1e-12)),2),
          "mean shift", np.round(r["mean_shift_rgb"],3).tolist(),
          "LF frac", round(r["lf_energy_frac(mean-ch, sigma8)"],3), "HF frac", round(r["hf_energy_frac"],3))
json.dump(out, open("D:/RDK/experiments/results/phys/diag_main_residual.json","w"), indent=1)
