# P14 ONNX exports

Two single-file ONNX graphs (opset 20) with the same I/O contract and the same
export-friendly backbone lowering:

| File | Model | PSNR / macro (1352 test) |
| --- | --- | --- |
| `exports/p14_refit_v3.onnx` | **released best**: P14-refit-v3 (EUVP-protected staged backbone + refit P14 heads/gate) | 24.3642 / 27.4733 |
| `exports/p14.onnx` | original P14 (frozen NORES + P14 heads/gate) | 24.3299 / 27.4654 |

Both graphs embed:

- the 1.902M-parameter backbone (`RGBEnhancerV7` + FineSSM);
- horizontal-flip TTA (`0.5 * (y0(x) + flip(y0(flip(x))))`);
- five residual-affine style heads (`neg`, `mlp123`, `wide`, `pca`, `mse`)
  averaged in parameter space;
- five-seed 3-class domain-reliability gate (`pdom = p(coral) + p(UIEB)`,
  `tau = 0.8`) selecting style output vs. TTA output.

P14.1 (forcing the gate closed for images tagged EUVP) is a domain-tag rule and
is **not** embedded in these graphs; they implement the deployable definition
(`configs/p14_inference.json`).

## Files

| | `p14_refit_v3.onnx` | `p14.onnx` |
| --- | --- | --- |
| Size | 18,018,738 bytes (18.02 MB) | 18,018,738 bytes (18.02 MB) |
| SHA-256 | `42fb29e5b5390af9b30b597036c251945d7bceaa14051030b02057147ca4e201` | `ef4c56efb4116644d538f6fe25fb9527889774f9862992f9eac81d51b0ca98dc` |
| IR / opset | IR 9 / ONNX opset **20** (uses `DFT`) | IR 9 / ONNX opset **20** (uses `DFT`) |
| Nodes | 8954 | 8954 |
| Input | `image`: float32 `[batch, 3, height, width]`, RGB in `[0, 1]` | same |
| Output | `output`: float32 `[batch, 3, height, width]`, clamped `[0, 1]` | same |
| Constraints | `height` and `width` multiples of **8** (batch and spatial dims dynamic) | same |

The evaluation protocol pads images to a multiple of 8 with edge replication
and crops the output back to the original size. The same must be done by the
caller, because the graphs have no internal pad/crop:

```python
import numpy as np
from PIL import Image
import onnxruntime as ort

im = np.asarray(Image.open("input.jpg").convert("RGB"), dtype=np.float32) / 255.0
h, w = im.shape[:2]
ph, pw = (-h) % 8, (-w) % 8
if ph or pw:
    im = np.pad(im, ((0, ph), (0, pw), (0, 0)), mode="edge")

sess = ort.InferenceSession("exports/p14_refit_v3.onnx", providers=["CPUExecutionProvider"])
x = im.transpose(2, 0, 1)[None].astype(np.float32)  # N,3,H,W
y = sess.run(None, {"image": x})[0][0].transpose(1, 2, 0)
y = y[:h, :w]                                      # crop back
Image.fromarray((np.clip(y, 0, 1) * 255).round().astype(np.uint8)).save("out.png")
```

Requirements: ONNX Runtime >= 1.19 (opset 20 `DFT` support), or another ONNX
runtime with opset-20 `DFT` and standard ops. Tested with onnxruntime 1.19.2
CPU. Both graphs were validated against the corresponding unmodified PyTorch
pipeline (same weights, hflip TTA, five style heads, gate).

## Validation

Exported with `scripts/export_p14_onnx.py` from the PyTorch 2.8 CPU environment.

**P14-refit-v3** (`--variant p14_refit_v3`, checkpoints `F_STAGED3_best.pt` +
`p14_refit_v3_heads.pt`; full log in `results/p14_refit_v3/onnx_validation.json`):

| Test input | Size | Gate | max abs diff (PyTorch vs ONNX) |
| --- | --- | --- | ---: |
| UIEB `uieb__10909.png` | 640x360 | open (`pdom=1.0`) | 8.05e-06 |
| EUVP `euvp_dark__264318_n02655020_17544.jpeg` | 256x256 | closed (`pdom=0.0`) | 2.98e-07 |
| random tensor (export sanity) | 128x128 | closed | 2.38e-07 |

Dynamic shapes (ORT): `64x64` 2.4e-07, `128x128` 2.4e-07, `96x160` 9.6e-07,
`256x256` 3.6e-07, `360x640` 3.5e-06, batch 2 (`256x192`) 1.0e-06. Outputs are
finite and in `[0, 1]`.

**P14** (`p14.onnx`): UIEB `uieb__10909.png` 640x360 open 7.15e-06; EUVP
`euvp_dark__264318_n02655020_17544.jpeg` 256x256 closed 3.58e-07; dynamic
shapes `64x64`, `128x128`, `256x256`, `96x160`, `640x360`, batch 2 all <= 3.6e-6.

CPU ORT is slower than PyTorch on this model because the export uses a
vectorised prefix scan for the SSM branches; use a GPU ONNX Runtime execution
provider for throughput.

## Re-export

```bash
# released best (P14-refit-v3)
python scripts/export_p14_onnx.py --root . --variant p14_refit_v3 \
  --out exports/p14_refit_v3.onnx --dummy-h 128 --dummy-w 128
# original P14
python scripts/export_p14_onnx.py --root . \
  --out exports/p14.onnx --dummy-h 96 --dummy-w 128
```

Needed weights (not tracked in git; see `checkpoints/README.md`):
`checkpoints/F_STAGED3_best.pt`, `checkpoints/p14_refit_v3_heads.pt` for the
released model; the original P14 head/backbone files for `p14.onnx`.

The script replaces FDFEF complex FFTs with real-valued ops lowering to ONNX
`DFT` (opset 20) and the Python-loop SSM scan with a numerically equivalent
Hillis-Steele scan during export only; training/evaluation code is unchanged.
