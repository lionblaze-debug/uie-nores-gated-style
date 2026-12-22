"""Pure GPU step time, no dataloader, on the HPC A100."""
import sys, time
sys.path.insert(0, "/project/liuziang/ARC-Depth/phys_head")
import torch
import train_enh_gpu as tg, train_rgb_v7 as v7
print(torch.__version__, torch.cuda.get_device_name(0))
for amp in (False, True):
    net = v7.RGBEnhancerV7(wide=True, deep=True, use_fdfef=True, use_ssm=True)
    m = tg.PhysLite(net, ch=24, a_learn=True).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-4)
    x = torch.rand(16, 3, 256, 256, device="cuda"); y = torch.rand_like(x)
    ts = []
    for i in range(12):
        t0 = time.time()
        with torch.cuda.amp.autocast(enabled=amp):
            j, t, tb, a = m(x, return_phys=True)
            loss = (j - y).abs().mean() + 0.1 * tg.phys_recon(j.clamp(0, 1), t, tb, a, x)
        opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize()
        ts.append(time.time() - t0)
    print(f"amp={amp}: median step {(sorted(ts[4:])[len(ts[4:])//2]):.3f}s  first5 {[round(v,2) for v in ts[:5]]}")
    print("  threads:", torch.get_num_threads(), "cudnn.benchmark", torch.backends.cudnn.benchmark)
