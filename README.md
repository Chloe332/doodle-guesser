# Doodle Guesser ✎

**Live demo: [chloe332.github.io/doodle-guesser](https://chloe332.github.io/doodle-guesser/)**

<!-- TODO: record a GIF of someone drawing, save as results/demo.gif, then uncomment:
![demo](results/demo.gif) -->

Collect mode for the real-user test: [chloe332.github.io/doodle-guesser/?collect=1](https://chloe332.github.io/doodle-guesser/?collect=1)

Draw on a canvas and a 97k‑parameter CNN guesses your doodle live, showing its top‑3 guesses
after every stroke. The model runs entirely in your browser with ONNX Runtime Web: there is no
server, nothing you draw leaves your device, and the demo costs $0 to host.

```
Python, once:   Quick, Draw! data → train tiny CNN → evaluate → export ONNX (+ INT8)
Browser, every stroke:   canvas → preprocess (crop, centre, 28×28) → ONNX Runtime Web → top‑3
```

## Results

Test split: 1,000 held‑out drawings per class × 30 classes (used once, at the end).

| Model | Parameters | File size | Top‑1 | Top‑3 | Browser latency (median of 100) |
|---|---|---|---|---|---|
| Logistic regression (raw pixels) | 23,550 | 92 KB | 61.4% | 79.8% | — |
| **Tiny CNN (FP32), deployed** | **96,990** | **379 KB** | **86.5%** | **96.0%** | 1.1 ms |
| Tiny CNN (INT8, static QDQ) | 96,990 | 108 KB | 86.4% | 96.0% | 1.0 ms |
| Wider CNN (2× channels) | 378,270 | 1,478 KB | 89.0% | 96.9% | — |

Latency measured with `performance.now()` in Chrome 158 on an M3 MacBook (steady state; the first ~100 runs after page load are slower while WebAssembly warms up). Add a phone measurement here (single‑threaded WASM).
Use the "Run latency benchmark" link at the bottom of the page to measure your own device.

* **The CNN adds 25 points** over a linear model on the same pixels.
* **INT8 quantisation**: the file is 3.5× smaller and accuracy drops by only 0.09 points.
* **Size vs accuracy**: the wider CNN has 3.9× the parameters and file size and gains 2.5 points top‑1 but only 0.8 top‑3. The app shows 3 guesses, so top‑3 is the number that matters, and the tiny CNN is the one deployed.

![learning curves](results/learning_curves.png)

### What gets confused

![confusion matrix](results/confusion_tiny.png)

The five most‑confused pairs on the test split (tiny CNN):

| Pair | Errors (a→b / b→a) | Why |
|---|---|---|
| cup ↔ mug | 349 / 141 | Many "cups" are drawn with a handle, so they're mugs on paper. The labels are partly ambiguous. |
| cat ↔ dog | 114 / 74 | Side‑on four‑legged animal with a head. Ears and tail are 2–3 pixels at 28×28. |
| banana ↔ moon | 127 / 57 | A thin banana and a crescent moon are almost the same curve. |
| dog ↔ tiger | 33 / 145 | Tigers drawn without stripes are just quadrupeds. |
| cat ↔ tiger | 39 / 124 | Tiger faces are often drawn as cat faces with whiskers. |

![confused pairs](results/confused_pairs.png)

Some "errors" are label noise in the dataset. One "dog" is the word *dog* written out.

## Real‑user test

Dataset accuracy overstates how well the app works for real people: they use different devices,
pen widths, sizes and positions. To measure the gap:

1. Open the app with `?collect=1`. It shows a prompt ("Draw a **lion**"), and **Save drawing & next**
   stores exactly the 28×28 input the model saw, plus the intended label, in the browser.
2. Each friend draws 2–3 prompts; then click **Download JSON** and put the files in `results/real_user/`.
3. `python train/evaluate.py --real-user results/real_user` adds `real_top1` / `real_top3` to `results/metrics.json`.

| Set | Drawings | Tiny CNN top‑1 | Top‑3 |
|---|---|---|---|
| Dataset test split | 30,000 | 86.5% | 96.0% |
| Real users (before fix) | _n_ | _%_ | _%_ |
| Real users (after fix: _…_) | _n_ | _%_ | _%_ |

_Drawings by friends are used with their permission and are not published._

## How it works

> Full walkthrough of every stage and every file: **[HOW_IT_WORKS.md](HOW_IT_WORKS.md)**

### Data (`train/download.py`)
30 classes from the [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset)
(see `classes.txt`): a mix of distinctive shapes (sun, ladder) and look‑alikes (cat/dog/lion/tiger,
cup/mug/bucket). For each class, 10k train / 1k val / 1k test drawings are sampled with a fixed seed,
so the classes are balanced. The full per‑class files (~4 GB) are deleted after sampling.

![samples](results/samples_grid.png)

### Model and training (`train/models.py`, `train/train.py`)
```
Input 1×28×28
Conv 3×3, 32  → BatchNorm → ReLU → MaxPool 2   (14×14)
Conv 3×3, 64  → BatchNorm → ReLU → MaxPool 2   (7×7)
Conv 3×3, 128 → BatchNorm → ReLU → global average pool
Dropout 0.3 → Linear 128 → 30
```
Global average pooling replaces a large fully connected layer, which keeps the model at 97k parameters.
AdamW (lr 1e‑3, cosine decay), batch 256, 15 epochs, best‑validation checkpoint kept.
Augmentation runs on whole batches on the GPU: rotation ±15°, scale 0.9–1.1, shift ±2 px, and occasional
stroke thickening or thinning. Training accuracy sits *below* validation accuracy because training
images are augmented and dropout is on.

### Export (`train/export.py`)
`torch.onnx.export` (opset 17), then ONNX Runtime in Python checks the output against PyTorch
(max |Δlogit| 3e‑5, identical predictions). INT8 uses static QDQ quantisation calibrated on
500 validation images, so it only uses standard operators that ONNX Runtime Web supports.
The INT8 model is checked too (at least 97% agreement with FP32, at most 1.5 points of accuracy
lost), and `web/` is only updated once every check passes.

### Browser preprocessing (`web/app.js`), where real‑world accuracy is won or lost
The dataset bitmaps are white strokes on black, ~2 px wide, and every drawing is scaled so its
**longest side spans 26 of the 28 pixels** and centred (measured from the data, not assumed).
The app reproduces that exactly:

1. Keep the stroke **points** (not just screen pixels), which also makes Undo trivial.
2. Take their bounding box, scale the longest side to 26/28 of the frame keeping aspect ratio, and centre it.
3. Re‑render white‑on‑black at 280×280 with a fixed line width, so stroke thickness is the same
   whether you drew big or small.
4. Downsample to 28×28 by averaging each 10×10 block. A single `drawImage` at 10× reduction aliases.
5. Send it as a `Float32Array` of shape `[1, 1, 28, 28]` in 0–1.

The small black box labelled "What the model sees" shows that exact tensor, as a debugging aid.
Prediction runs on every `pointerup` and every 300 ms while drawing; softmax → top‑3 bars.

## Run it yourself

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train/download.py                              # ~15 min, builds data/splits.npz
python train/train.py --model logreg --no-augment --epochs 10
python train/train.py --model tiny  --epochs 15       # ~20 min on an M‑series Mac (MPS)
python train/train.py --model wide  --epochs 15       # optional, ~1 h
python train/evaluate.py                              # metrics + plots in results/
python train/export.py                                # web/doodle.onnx, web/doodle_int8.onnx
cd web && python -m http.server 8000                  # open http://localhost:8000
```
Serve the page over HTTP. Opening `index.html` as a file won't load the model.
URL flags: `?model=int8` loads the quantised model; `?collect=1` turns on the real‑user test mode.

## Credits
Data: [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) by Google Creative Lab,
licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Inference: [ONNX Runtime Web](https://onnxruntime.ai/).
