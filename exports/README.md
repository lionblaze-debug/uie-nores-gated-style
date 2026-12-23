# P14 ONNX export

`p14.onnx` is the complete **P14** enhancement model exported as a single
self-contained ONNX graph (opset 20):

- frozen NORES backbone (`RGBEnhancerV7` + FineSSM, 1.902M parameters);
- horizontal-flip TTA (`0.5 * (y0(x) + flip(y0(flip(x))))`);
- five residual-affine style heads (`neg`, `mlp123`, `wide`, `pca`, `mse`)
  averaged in parameter space;
- five-seed 3-class domain-reliability gate (`pdom = p(coral) + p(UIEB)`,
  `tau = 0.8`) selecting style output vs. TTA output.

P14.1 (forcing the gate closed for images tagged EUVP) is a domain-tag rule and
is **not** embedded in this graph; the graph implements the deployable P14
definition (`configs/p14_inference.json`).

## File

| | |
| --- | --- |
| File | `exports/p14.onnx` (18.0 MB) |
| SHA-256 | `ef4c56efb4116644d538f6fe25fb9527889774f9862992f9eac81d51b0ca98dc` |
| IR / opset | IR 9 / ONNX opset **20** (uses `DFT`) |
| Input | `image`: float32 `[batch, 3, height, width]`, RGB in `[0, 1]` |
| Output | `output`: float32 `[batch, 3, height, width]`, clamped `[0, 1]` |
| Constraints | `height` and `width` multiples of **8** (batch and spatial dims are dynamic) |

The evaluation protocol pads images to a multiple of 8 with edge replication
and crops the output back to the original size. The same must be done by the
caller, because the graph itself has no internal pad/crop:

```python
import numpy as np
from PIL import Image
import onnxruntime as ort

im = np.asarray(Image.open("input.jpg").convert("RGB"), dtype=np.float32) / 255.0
h, w = im.shape[:2]
ph, pw = (-h) % 8, (-w) % 8
if ph or pw:
    im = np.pad(im, ((0, ph), (0, pw), (0, 0)), mode="edge")

sess = ort.InferenceSession("exports/p14.onnx", providers=["CPUExecutionProvider"])
x = im.transpose(2, 0, 1)[None].astype(np.float32)  # N,3,H,W
y = sess.run(None, {"image": x})[0][0].transpose(1, 2, 0)
y = y[:h, :w]                                      # crop back
Image.fromarray((np.clip(y, 0, 1) * 255).round().astype(np.uint8)).save("out.png")
```

Requirements: ONNX Runtime >= 1.19 (opset 20 `DFT` support), or another ONNX
runtime with opset-20 `DFT` and standard ops. Tested with onnxruntime 1.19.2
CPU. The exported graph was validated against the PyTorch P14 pipeline; see
the validation table below.

## Validation

Exported with `scripts/export_p14_onnx.py` from the PyTorch 2.8 CPU environment
and checked against the unmodified PyTorch P14 pipeline (same weights, hflip TTA,
five style heads, gate):

| Test input | Size | Gate | max abs diff (PyTorch vs ONNX) |
| --- | --- | --- | ---: |
| UIEB `uieb__10909.png` | 640x360 | open (`pdom=1.0`) | 7.15e-06 |
| EUVP `euvp_dark__264318_n02655020_17544.jpeg` | 256x256 | closed (`pdom=0.0`) | 3.58e-07 |
| random tensor (export sanity) | 96x128 | closed | 3.58e-07 |

Dynamic shapes tested with ONNX Runtime: `64x64`, `128x128`, `256x256`,
`96x160`, `640x360`, and batch size 2 (`2x3x96x128`). Outputs are finite and in
`[0, 1]`.

CPU ORT is slower than PyTorch on this model because the export uses a
vectorised prefix scan for the SSM branches; use a GPU ONNX Runtime execution
provider for throughput.

## Re-export

```bash
python scripts/export_p14_onnx.py \
  --root . --out exports/p14.onnx --dummy-h 96 --dummy-w 128
```

The script replaces FDFEF complex FFTs with real-valued ops lowering to ONNX
`DFT` (opset 20) and the Python-loop SSM scan with a numerically equivalent
Hillis-Steele scan during export only; training/evaluation code is unchanged.
