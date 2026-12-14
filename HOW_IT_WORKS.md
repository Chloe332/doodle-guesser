# How Doodle Guesser works, end to end

This document walks through the whole project: what happens to the data, how the model is
built and trained, how it gets into the browser, and what every file does. It's written so
you can rebuild the project from scratch, or explain any part of it in an interview.

**Live demo:** https://chloe332.github.io/doodle-guesser/

---

## Contents

1. [The big picture](#1-the-big-picture)
2. [Folder map](#2-folder-map)
3. [Stage 1 – Data](#3-stage-1--data-traindownloadpy)
4. [Stage 2 – The models](#4-stage-2--the-models-trainmodelspy)
5. [Stage 3 – Training](#5-stage-3--training-traintrainpy--traindatasetpy)
6. [Stage 4 – Evaluation](#6-stage-4--evaluation-trainevaluatepy)
7. [Stage 5 – Export to ONNX](#7-stage-5--export-to-onnx-trainexportpy)
8. [Stage 6 – The browser app](#8-stage-6--the-browser-app-web)
9. [Stage 7 – Deployment](#9-stage-7--deployment-githubworkflowspagesyml)
10. [The real-user test](#10-the-real-user-test)
11. [Every file, one by one](#11-every-file-one-by-one)
12. [Results and what they mean](#12-results-and-what-they-mean)
13. [Bugs found along the way](#13-bugs-found-along-the-way)
14. [Glossary](#14-glossary)
15. [Interview talking points](#15-interview-talking-points)

---

## 1. The big picture

The project has two halves that run at very different times:

```
 ┌──────────────────────── PYTHON: runs once, on your laptop ────────────────────────┐
 │                                                                                    │
 │  Quick, Draw!   ──►  sample 12k     ──►  train CNN   ──►  evaluate  ──►  export    │
 │  (Google, .npy)      per class           (PyTorch,        (test set,     to ONNX   │
 │                      10k/1k/1k split     M3 GPU)          confusion)     + INT8    │
 │                                                                            │       │
 └────────────────────────────────────────────────────────────────────────────┼───────┘
                                                                              │
                                                    web/doodle.onnx (379 KB)  │
                                                                              ▼
 ┌──────────────────── BROWSER: runs on every stroke, on the visitor's device ────────┐
 │                                                                                    │
 │  you draw  ──►  preprocess          ──►  ONNX Runtime Web  ──►  softmax  ──►  top-3 │
 │  on canvas      (crop, centre,           (WebAssembly,          → probs       bars  │
 │                 re-render, 28×28)        ~1 ms)                                     │
 └────────────────────────────────────────────────────────────────────────────────────┘
```

**The key idea:** training is expensive and happens once. The result is a small file of numbers
(the model's weights). Anyone's browser can then run that file locally in about a millisecond.
There's no server, so hosting is free and nothing a visitor draws ever leaves their device.

**The key risk:** the model only knows what Quick, Draw! images look like. If the browser
hands it an image that looks different (wrong size, position, stroke width or colours), it
fails, however good its test accuracy is. That's why preprocessing gets the most care.

---

## 2. Folder map

```
doodle_guesser/
├── README.md                 Public-facing summary: demo link, results table, plots
├── HOW_IT_WORKS.md           This file
├── classes.txt               The 30 category names. Single source of truth for labels
├── requirements.txt          Python packages needed
├── .gitignore                Keeps data/, .venv/, checkpoints/ out of git
├── .github/workflows/
│   └── pages.yml             Auto-deploys web/ to GitHub Pages on every push
│
├── train/                    ── PYTHON PIPELINE ──
│   ├── download.py           Stage 1: get data, sample, split
│   ├── dataset.py            Load splits to GPU + batch augmentation
│   ├── models.py             Stage 2: logistic regression, tiny CNN, wide CNN
│   ├── train.py              Stage 3: training loop, best checkpoint
│   ├── evaluate.py           Stage 4: accuracy, confusion matrix, plots, real-user eval
│   └── export.py             Stage 5: ONNX export, correctness check, INT8
│
├── web/                      ── BROWSER APP (this whole folder is the website) ──
│   ├── index.html            Page structure; loads ONNX Runtime Web from a CDN
│   ├── app.js                Drawing, preprocessing, inference, UI, collect mode
│   ├── style.css             Look and feel
│   ├── classes.txt           Labels from the checkpoint (written by export.py)
│   ├── doodle.onnx           The trained tiny CNN, FP32 (default)
│   └── doodle_int8.onnx      Same model quantised to INT8 (?model=int8)
│
├── results/                  Outputs that go in the README
│   ├── metrics.json          Every number: accuracy, sizes, worst pairs, per-class
│   ├── samples_grid.png      8 random training drawings per class
│   ├── learning_curves.png   Loss/accuracy per epoch for all models
│   ├── confusion_tiny.png    30×30 confusion matrix
│   ├── confused_pairs.png    Example mistakes for the 5 worst pairs
│   ├── history_*.json        Per-epoch numbers from each training run
│   └── train_wide.log        Console log from training the wide CNN
│
├── data/          (not in git) splits.npz: the 360k sampled drawings, 272 MB
├── checkpoints/   (not in git) logreg.pt, tiny.pt, wide.pt: PyTorch weights
└── .venv/         (not in git) Python virtual environment
```

---

## 3. Stage 1 – Data (`train/download.py`)

### What the raw data is

Google's Quick, Draw! game asked millions of people to draw a named object in 20 seconds.
The dataset has ~50 million drawings across 345 categories. We use the **"numpy bitmap"**
version: one `.npy` file per category, where each drawing is already a **28×28 grayscale
image** flattened to 784 numbers from 0 to 255 (white strokes on a black background).

### Choosing 30 classes (`classes.txt`)

```
sun ladder fish cat dog lion tiger cup mug bucket rainbow pizza house star snail
ice cream bicycle tree apple banana umbrella car airplane clock eye flower guitar key moon spider
```

There's a deliberate mix of:
- **Easy, distinctive shapes:** sun, ladder, star, rainbow. The model should almost never miss these.
- **Look-alike groups:** cat/dog/lion/tiger, cup/mug/bucket, banana/moon. These make the
  confusion matrix interesting and give you something to analyse.
- **Fun things to draw:** pizza, snail, ice cream, bicycle, so people enjoy the demo.

Both the training code and the web app read this one file, so label number 3 always means
"cat" everywhere. If the two ever disagreed, every prediction would show the wrong name.

### What the script does

1. **Downloads** each category's full file (100–250 MB each, ~4 GB total) from Google's
   public storage bucket, 6 at a time in parallel.
2. **Samples 12,000 drawings** per class at random. It uses a fixed seed (`SEED + class index`),
   so rerunning gives exactly the same sample, and the sample doesn't depend on which download
   finished first.
3. **Deletes the full file** right away, so the 4 GB never accumulates.
4. **Splits** each class's 12,000 into **10,000 train / 1,000 validation / 1,000 test**.
5. **Saves** everything into one compressed file, `data/splits.npz`:
   `x_train (300000, 784)`, `y_train (300000,)`, and the same for `val` (30k) and `test` (30k).
6. **Draws a sample grid** (`results/samples_grid.png`) so you can see what the data looks like.

### Why three splits?

| Split | Used for | Why it's separate |
|---|---|---|
| **Train** (300k) | Updating the model's weights | The model learns from these |
| **Validation** (30k) | Picking the best epoch | Tuning on test data would be cheating |
| **Test** (30k) | One final, honest score | Never seen during any decision |

Every class has exactly the same count (**balanced**), so 86% accuracy means the model does
well across classes. With unbalanced data, it could score high just by favouring big classes.

### Something we measured, not assumed

Before writing the browser preprocessing, we measured the dataset images directly:
- **The longest side of every drawing spans exactly 26 of 28 pixels.** Wide drawings touch
  the left and right edges (with 1 px margin); tall ones touch top and bottom.
- **Drawings are centred** on the other axis (equal margins above and below a wide drawing).
- **Strokes are about 2 px wide.**

These three facts are the spec the browser has to match (see [Stage 6](#8-stage-6--the-browser-app-web)).

---

## 4. Stage 2 – The models (`train/models.py`)

We train three models so the results show trade-offs rather than a single number.

### Model A: Logistic regression (baseline)

```
28×28 image → flatten to 784 numbers → Linear(784 → 30) → 30 scores
```

Each class gets one weight per pixel, so the model is basically 30 "template images" that it
compares the drawing against. It can't understand shapes, only "which pixels are usually on".
**Parameters:** 784 × 30 weights + 30 biases = **23,550**.

Its purpose is to answer: *how much does a CNN actually add?*

### Model B: Tiny CNN (the one deployed)

```
Input                          1 × 28 × 28
Conv 3×3, 32 filters + BN + ReLU   32 × 28 × 28
MaxPool 2×2                    32 × 14 × 14
Conv 3×3, 64 filters + BN + ReLU   64 × 14 × 14
MaxPool 2×2                    64 × 7 × 7
Conv 3×3, 128 filters + BN + ReLU 128 × 7 × 7
Global average pool            128
Dropout 0.3                    128
Linear 128 → 30                30 scores ("logits")
```

What each piece does:

- **Convolution (Conv 3×3):** slides small 3×3 pattern detectors across the image. The first
  layer learns edges and curves. The second combines those into corners, loops and crossings.
  The third combines those into parts like "wheel", "ear" or "handle".
- **BatchNorm (BN):** rescales each layer's outputs to a steady range, which makes training
  faster and more stable.
- **ReLU:** keeps positive values and zeroes negatives. This non-linearity lets stacked layers
  learn complex shapes instead of collapsing into one linear function.
- **MaxPool 2×2:** halves the width and height by keeping the strongest response in each 2×2
  patch. It cuts computation and makes the model tolerant of small shifts.
- **Global average pooling (GAP):** averages each of the 128 feature maps down to one number.
  This is the trick that keeps the model tiny. Flattening `128×7×7` into a fully connected layer
  would need 6,272 × 30 ≈ 188k weights; GAP needs none.
- **Dropout 0.3:** during training, randomly zeroes 30% of the 128 features, so the model
  can't rely on any single one. It's switched off at prediction time.
- **Linear 128 → 30:** turns the 128 features into one score per class.

**Parameter count (where the 96,990 comes from):**

| Layer | Calculation | Parameters |
|---|---|---|
| Conv1 | 1 × 32 × 3 × 3 + 32 | 320 |
| BN1 | 2 × 32 | 64 |
| Conv2 | 32 × 64 × 3 × 3 + 64 | 18,496 |
| BN2 | 2 × 64 | 128 |
| Conv3 | 64 × 128 × 3 × 3 + 128 | 73,856 |
| BN3 | 2 × 128 | 256 |
| Linear | 128 × 30 + 30 | 3,870 |
| **Total** | | **96,990** |

At 4 bytes per number (32-bit float), that's ~379 KB, which downloads instantly.

### Model C: Wider CNN

Same architecture with every channel count doubled (64 → 128 → 256). Conv weights scale with
input × output channels, so doubling both gives **~4× the parameters: 378,270** (1.5 MB).
It answers: *is a bigger model worth it?*

### Code structure

`DoodleCNN(width=32)` is the tiny model and `DoodleCNN(width=64)` is the wide one: one class,
one knob. `build("tiny")` returns the right model by name, and `n_params(model)` counts parameters
with `sum(p.numel() for p in model.parameters())`. Run `python train/models.py` to print all three counts.

---

## 5. Stage 3 – Training (`train/train.py` + `train/dataset.py`)

### Loading the data (`dataset.py → load_splits`)

All 360k images go onto the GPU as **uint8** (1 byte per pixel, ~280 MB) rather than float32
(4 bytes, ~1.1 GB). Each batch is converted to floats in 0–1 just before use (`to_float`).
With everything already on the GPU, there's no data loader bottleneck.

### Augmentation (`dataset.py → augment`)

Augmentation means randomly distorting each training image every time it's seen, so the model
learns "a cat is a cat even if it's tilted, smaller or drawn with a thicker pen". It's applied to
**training batches only**, never to validation or test.

| Distortion | Range | Mimics |
|---|---|---|
| Rotation | ±15° | People drawing at a slant |
| Scale | 0.9–1.1× | Slightly different sizes after centring |
| Shift | ±2 px | Imperfect centring |
| Stroke thickening | 15% of images | A thicker pen or finger on a phone |
| Stroke thinning | 15% of images | A thin mouse line |

**How it's implemented:** rotation, scale and shift are combined into one 2×3 affine matrix per
image. Then `F.affine_grid` + `F.grid_sample` warp the **whole batch of 256 at once on the GPU**.
This is much faster than torchvision's per-image transforms on the CPU, which would have been
the bottleneck. Thickening is a 2×2 max-pool (each pixel takes its brightest neighbour, so
strokes grow ~1 px); thinning is the reverse (min-pool). We first tried 3×3, but that doubled a
2 px stroke and produced glowing blobs, so we switched to 2×2 after looking at the output.

### The training loop (`train.py`)

```
for each epoch (15 total):
    shuffle the 300k training images
    for each batch of 256:
        augment the batch
        logits = model(batch)                     # forward pass: 30 scores per image
        loss = cross_entropy(logits, true_labels) # how wrong were we?
        loss.backward()                           # compute gradients
        optimiser.step()                          # nudge every weight to reduce loss
        scheduler.step()                          # lower the learning rate a little
    measure accuracy on the validation set
    if it's the best so far → save checkpoint
```

- **Cross-entropy loss:** turns the 30 scores into probabilities and penalises low probability
  on the correct class. It's the standard loss for classification.
- **AdamW optimiser:** an adaptive version of gradient descent (each weight gets its own step size),
  plus weight decay, a gentle pull of weights towards zero that reduces overfitting.
- **Learning rate 1e-3 with cosine decay:** steps start fairly large and smoothly shrink to
  near zero by the last batch, following a cosine curve. Big steps explore early; tiny steps fine-tune at the end.
- **Batch size 256:** a good speed/stability balance for this model size.
- **Best checkpoint by validation accuracy:** the epoch that did best on validation is saved
  to `checkpoints/<model>.pt`. The test set is never looked at here.
- **Fixed seeds:** `random`, `numpy` and `torch` are all seeded, so runs are repeatable.
- **Device:** picks CUDA (NVIDIA), else **MPS (Apple GPU, used here on the M3)**, else CPU.

Each epoch's numbers are saved to `results/history_<model>.json` for the learning-curve plot.

### Reading the training log

```
epoch 14  loss 0.600  train 0.826  val 0.869  (62s)  * saved
```

**Training accuracy (82.6%) is *lower* than validation (86.9%).** That looks backwards but
is expected: training images are augmented (harder), and dropout is on during training (handicapped).
Validation images are clean and dropout is off. It also shows the model isn't overfitting.

### Commands used

```bash
python train/train.py --model logreg --epochs 10 --no-augment   # ~30 s
python train/train.py --model tiny   --epochs 15                # ~20 min on M3
python train/train.py --model wide   --epochs 15                # ~50 min on M3
```

Other flags: `--bs`, `--lr`, `--wd`, `--seed`, and `--tag _something`, which saves to a different
file name. That's useful for the real-user "try a fix" experiment, so you don't overwrite the original.

---

## 6. Stage 4 – Evaluation (`train/evaluate.py`)

This is the only script that touches the test set. It produces:

### Accuracy numbers
- **Top-1 accuracy:** the highest-scoring class is correct.
- **Top-3 accuracy:** the correct class is among the 3 highest. This matters most here because
  the app *shows* three guesses.

It evaluates all three PyTorch checkpoints, plus **both ONNX files** through ONNX Runtime. That
proves the exported files score the same as the PyTorch originals.

### Confusion matrix (`results/confusion_tiny.png`)
A 30×30 grid: row = true class, column = predicted class, normalised so each row sums to 1.
A perfect model would be a bright diagonal. Off-diagonal bright spots are systematic confusions.

### Worst pairs (`results/confused_pairs.png`)
The matrix is added to its own transpose, so "cup→mug" and "mug→cup" count together. The script
then takes the 5 largest pairs and shows 6 example mistakes in each direction.

### Learning curves (`results/learning_curves.png`)
Training loss, plus train and validation accuracy per epoch for every model, from the `history_*.json` files.

### Real-user evaluation (`--real-user <folder>`)
Loads every JSON file the app's collect mode saved and scores all models on them. It adds
`real_top1` / `real_top3` to the metrics. See [section 10](#10-the-real-user-test).

Everything is written to `results/metrics.json`, including per-class accuracy for the tiny CNN.

---

## 7. Stage 5 – Export to ONNX (`train/export.py`)

### Why ONNX?

PyTorch doesn't run in a browser. **ONNX** (Open Neural Network Exchange) is a standard file
format that describes a model as a graph of basic operations (Conv, Relu, MaxPool…) plus its
weights. **ONNX Runtime Web** can then run that graph in any browser using WebAssembly.

### Steps

1. **Load the best checkpoint** and call `model.eval()`. This matters: it switches BatchNorm to
   its saved averages and turns Dropout off. Exporting in training mode would give a broken model.
2. **Export** with `torch.onnx.export(..., opset_version=17, input_names=["input"], output_names=["logits"])`.
   The batch dimension is marked dynamic, so the same file can score 1 drawing in the browser
   or 4,096 at once in `evaluate.py`. The input/output names are what `app.js` uses.
3. **Verify:** run 600 test images through both PyTorch and ONNX Runtime and compare.
   Result: largest difference **0.00003**, with **100% identical predictions**. The script
   refuses to continue if the difference exceeds 0.001.
4. **Quantise to INT8:** store weights as 8-bit integers instead of 32-bit floats, so the file is
   ~4× smaller. We use **static QDQ quantisation**:
   - *Static* means it's **calibrated** on 500 validation images to learn the typical range of each
     layer's activations, so those can be stored as 8-bit too.
   - *QDQ format* inserts Quantize/Dequantize nodes around standard ops instead of using
     special integer ops. We chose it because ONNX Runtime Web supports it; the other
     ("dynamic") approach uses `ConvInteger`, which browsers may not support.
   - `per_channel=True` gives every conv filter its own scale, which preserves accuracy.
   - Result: **379 KB → 108 KB, accuracy 86.53% → 86.44%**.
   - **Checked like the FP32 model:** it must agree with FP32 on at least 97% of the 600 test
     images and lose at most 1.5 accuracy points, or the export stops.
5. **Write `classes.txt`** from the label list stored in the checkpoint, so the website's labels
   are exactly the ones the model was trained with. If the repo's `classes.txt` has changed since
   training, the export stops: the checkpoint is stale.

**Nothing in `web/` changes until every check passes.** That folder is what gets deployed, so all
three files are built in a temporary folder first and moved into place at the end. A failed
check leaves the old, working files untouched. Both models are also checked against what
`app.js` expects: an input named `input` [batch,1,28,28] and an output named `logits` with one
score per label.

---

## 8. Stage 6 – The browser app (`web/`)

### `index.html`: the page structure
- Loads **ONNX Runtime Web 1.31.1** from the jsDelivr CDN with a `<script>` tag (no build step, no npm).
- Main elements: a `280×280` drawing canvas (`#pad`), Undo/Clear buttons, a verdict line, a list
  for the top-3 bars, a `28×28` preview canvas, a hidden collect-mode panel, a benchmark link,
  and the dataset credit (required by the CC BY 4.0 licence).

### `app.js`: the program, section by section

#### Settings at the top
| Constant | Value | Meaning |
|---|---|---|
| `PEN` | 14 | On-screen pen width (what you see) |
| `MODEL_LINE` | 18 | Stroke width when re-rendering for the model at 10× scale = ~1.8 px at 28×28 |
| `INK_BOX` | 260 | Longest side of the drawing fills 260/280 = 26/28 px, like the dataset |
| `CONFIDENT` | 0.5 | Show "I think it's a…" only above 50% |
| `LIVE_EVERY_MS` | 300 | Also predict every 300 ms while drawing |

URL flags: `?model=int8` loads the INT8 file; `?collect=1` turns on the real-user test mode.

#### 1. Drawing
- **Pointer events** (`pointerdown`, `pointermove`, `pointerup`) handle mouse, touch and stylus
  with one code path, which gives phone support for free.
- The canvas is CSS-scaled to fit the screen, so `canvasPoint()` converts screen coordinates
  back to the canvas's own 280×280 coordinates.
- **Strokes are stored as lists of points**, not just pixels. That makes **Undo** trivial (remove
  the last list and redraw) and enables the preprocessing trick below.
- `touch-action: none` in the CSS stops phones from scrolling while you draw.
- **Coalesced events** (`getCoalescedEvents`) recover the extra points the browser groups together
  during fast movement, which gives smoother lines.
- Ctrl/Cmd+Z also triggers Undo.

#### 2. Preprocessing: making the drawing look like a dataset image
`preprocess()` turns your strokes into exactly what the model was trained on:

```
your strokes (any size, anywhere on the canvas)
   │
   ├─ a. bounding box of all stroke points
   ├─ b. scale so the longest side = 260 − 18 px (leaving room for the line width), keep aspect ratio
   ├─ c. centre it in a 280×280 off-screen canvas
   ├─ re-draw: white lines, width 18, round caps, on black
   ├─ d. shrink to 28×28 by averaging each 10×10 block of pixels
   └─ e. Float32Array of 784 values in 0..1  → shape [1, 1, 28, 28]
```

Why each choice matters:
- **Re-rendering from points instead of cropping pixels:** if you crop pixels, a tiny drawing
  scaled up gets fat strokes and a big drawing scaled down gets thin ones. Re-drawing the points
  after scaling gives the **same stroke width whatever size you drew**, just like the dataset,
  where every drawing was normalised before rendering.
- **Averaging 10×10 blocks** instead of `drawImage` to 28×28: browsers' built-in downscaling
  samples only a few pixels at large reductions, which makes jagged, broken lines. Averaging
  every pixel gives smooth, faithful grey edges like the dataset's.
- **The scale cap (12×)** stops a single dot from being blown up to fill the frame.

`drawPreview()` paints those exact 784 numbers into the small black box ("What the model sees").
If predictions ever look wrong, compare this box with `results/samples_grid.png`. A mismatch
there explains almost every "good test accuracy, bad app" problem.

#### 3. Inference
- On page load, `ort.InferenceSession.create("doodle.onnx")` downloads and prepares the model
  **once**. `numThreads = 1`, because GitHub Pages can't send the security headers that
  multi-threaded WebAssembly needs (and for a model this small, threads don't help).
- `runModel()` wraps the 784 floats in an `ort.Tensor` of shape `[1,1,28,28]` and calls
  `session.run({ input })`. Back come 30 raw scores (**logits**). Every run goes through one
  queue, because ONNX Runtime Web throws "Session already started" if two runs overlap (for
  example, drawing while the benchmark runs).
- **Start-up check:** the model and `classes.txt` are exported separately, so on load the app
  does one blank run and checks that the number of outputs equals the number of labels. If they
  differ, or `classes.txt` is missing, it shows an error instead of guessing with the wrong names.
- `softmax()` turns the logits into probabilities that sum to 1 (subtracting the max first
  avoids overflow in `exp`).
- **When it runs:** on every `pointerup` (end of a stroke), and at most every 300 ms while drawing.
- **The `busy`/`pending` flags:** if a prediction is requested while one is still running, it's
  remembered and run straight after. Without this, the final stroke could be skipped.
- The time for each prediction is measured with `performance.now()` and shown under the preview.

#### 4. UI
- `showGuesses()` sorts the 30 probabilities, takes the top 3 and renders them as bars (the
  top one in orange). It also picks "a"/"an" for the verdict.
- **Latency benchmark** (footer link): runs the model 150 times to warm up, then 100 timed runs.
  It reports the median and 90th percentile, plus which model and browser. The warm-up matters:
  WebAssembly is slow for the first ~100 runs (see [section 13](#13-bugs-found-along-the-way)).

#### 5. Collect mode (`?collect=1`)
- Shows a random prompt, like the original game ("Draw a **lion**").
- **Save drawing & next** stores `{label, pixels[784], model, timestamp}` in the browser's
  `localStorage`. The pixels are the model input for what's on the canvas at the moment you press
  Save (the same preprocessing the model sees), not a screenshot. They're computed fresh rather
  than taken from the last prediction, which can lag one stroke behind.
- If storage is full or the saved data can't be read, Save says so and writes nothing, so
  earlier drawings are never overwritten.
- **Skip** gives a new prompt; **Download JSON** downloads exactly what's stored as one file.
- Nothing is uploaded anywhere. Each person downloads their own file and sends it to you.

### `style.css`: the look
A notebook-paper theme: cream canvas with a hard drop shadow, rounded pill buttons, orange
accent for the top guess. Two-column layout on desktop, stacking to one column under 640 px wide
(phones). `image-rendering: pixelated` makes the 28×28 preview show crisp, real pixels instead of a blur.

---

## 9. Stage 7 – Deployment (`.github/workflows/pages.yml`)

GitHub Pages hosts static files for free. The workflow runs on every push to `main`:

1. **checkout:** gets the repo's files.
2. **configure-pages:** sets up Pages.
3. **upload-pages-artifact (path: web):** packages **only the `web/` folder** as the site.
4. **deploy-pages:** publishes it to https://chloe332.github.io/doodle-guesser/.

The first run failed because Pages wasn't turned on yet. That was expected; turning it on with
`gh api ... build_type=workflow` and rerunning fixed it. From now on, every `git push` redeploys automatically.

**Why a server is still needed locally:** browsers block web pages opened as files (`file://`)
from fetching other files, like `doodle.onnx`. So locally, always use
`cd web && python3 -m http.server 8000`, then open `http://localhost:8000`.

---

## 10. The real-user test

Test accuracy (86.5%) is measured on drawings from the same game, same devices and same
process as the training data. Real people using *your* app draw with different devices, pen
widths, sizes and habits, so accuracy will probably be lower. **Measuring that gap, then closing
part of it, is the most interesting result of the project.**

### How to run it
1. Send friends https://chloe332.github.io/doodle-guesser/?collect=1 and ask each for 5–10 drawings.
   Get their permission to use the drawings, and don't publish them unless they agree.
2. Each person taps **Download JSON** and sends you the file.
3. Put the files in `results/real_user/`.
4. Run `python train/evaluate.py --real-user results/real_user`.
5. Compare `real_top1` with the test-set `top1`.

### Then try one fix and measure again
Ideas, depending on what you see in the drawings:
- **Stronger augmentation** (bigger rotation, scale or shift ranges in `dataset.py → augment`),
  then retrain with `--tag _strongaug` and compare.
- **A different `MODEL_LINE`** in `app.js`, if the preview looks thicker or thinner than dataset samples.
- **Look at the failures:** if many are "drawing not finished", that's a prompt/UI issue, not a model issue.

Note: `data/splits.npz` is needed for retraining, so keep it until you've finished this step.

---

## 11. Every file, one by one

| File | What it is | Key contents | When you'd edit it |
|---|---|---|---|
| `classes.txt` | The 30 labels, one per line | Order = class index 0–29 | To change categories (then re-download, retrain, export) |
| `requirements.txt` | Python dependencies | torch, torchvision, numpy, scikit-learn, matplotlib, onnx, onnxruntime | Adding a library |
| `.gitignore` | Files git ignores | `.venv/ data/ checkpoints/ __pycache__/ .export-*/` | Rarely |
| `train/download.py` | Data fetch + split | `fetch_and_sample`, `save_sample_grid`, `N_TRAIN/N_VAL/N_TEST`, `SEED` | Changing sample sizes |
| `train/dataset.py` | Data loading + augmentation | `load_splits`, `to_float`, `augment` | The real-user "stronger augmentation" fix |
| `train/models.py` | Model definitions | `DoodleCNN`, `LogReg`, `build`, `n_params` | Trying a different architecture |
| `train/train.py` | Training loop | `pick_device`, `accuracy`, AdamW + cosine, best-checkpoint save | Changing hyperparameters (or use CLI flags) |
| `train/evaluate.py` | All measurement + plots | `topk`, `plot_confusion`, `worst_pairs`, `plot_pairs`, `plot_curves`, `load_real_user` | Adding a new metric |
| `train/export.py` | PyTorch → ONNX → INT8 | export, PyTorch-vs-ONNX and INT8 checks, `quantize_static`, writes classes.txt; replaces web/ files only if all checks pass | Exporting a different checkpoint (`--model wide`) |
| `web/index.html` | Page layout | Canvas, buttons, guess list, preview, collect panel, credits, CDN script tag | Changing text or layout |
| `web/app.js` | The whole app logic | Drawing, `preprocess`, `predict`, `showGuesses`, benchmark, collect mode | Tuning preprocessing constants, adding features |
| `web/style.css` | Styling | Colours in `:root`, grid layout, bar styles | Visual changes |
| `web/classes.txt` | Copy of labels for the site | Written by `export.py` | Never by hand |
| `web/doodle.onnx` | Deployed model (FP32) | Graph + 97k weights | Regenerated by `export.py` |
| `web/doodle_int8.onnx` | Quantised model | Same graph with INT8 weights | Regenerated by `export.py` |
| `results/metrics.json` | All final numbers | Per-model accuracy and sizes, worst pairs, per-class accuracy | Regenerated by `evaluate.py` |
| `results/*.png` | Plots for the README | Samples, curves, confusion matrix, confused pairs | Regenerated by scripts |
| `results/history_*.json` | Per-epoch training numbers | loss, train_acc, val_acc | Regenerated by `train.py` |
| `.github/workflows/pages.yml` | Auto-deploy | Publishes `web/` on every push | Rarely |
| `README.md` | The public summary | Demo link, results table, findings, how to run | Adding real-user results, GIF |

### Running the whole pipeline from scratch

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train/download.py                                         # ~15 min (network-bound)
python train/train.py --model logreg --no-augment --epochs 10    # ~30 s
python train/train.py --model tiny  --epochs 15                  # ~20 min on M3
python train/train.py --model wide  --epochs 15                  # ~50 min, optional
python train/evaluate.py                                         # ~1 min
python train/export.py                                           # seconds
cd web && python3 -m http.server 8000                            # test at localhost:8000
git add -A && git commit -m "..." && git push                    # redeploys the site
```

---

## 12. Results and what they mean

| Model | Parameters | File | Top-1 | Top-3 | Browser time |
|---|---|---|---|---|---|
| Logistic regression | 23,550 | 92 KB | 61.4% | 79.8% | — |
| **Tiny CNN (deployed)** | **96,990** | **379 KB** | **86.5%** | **96.0%** | **~1.1 ms** |
| Tiny CNN INT8 | 96,990 | 108 KB | 86.4% | 96.0% | ~1.0 ms |
| Wider CNN | 378,270 | 1,478 KB | 89.0% | 96.9% | — |

*(Browser time: median of 100 runs after warm-up, Chrome on an M3 MacBook.)*

**What to take from it:**
- **The CNN adds +25 points over the baseline.** Shape understanding matters; pixel templates
  can't handle the same object drawn in different places or styles.
- **The wide CNN: 4× the size for +2.5 points top-1, but only +0.8 top-3.** The app shows 3
  guesses, so the tiny model is the better engineering choice: smaller download, same experience.
- **INT8: 3.5× smaller for −0.09 points.** Essentially free compression. Both run in ~1 ms,
  because at this size the overhead of calling the model costs more than the maths.
- **The five most-confused pairs** (cup↔mug, cat↔dog, banana↔moon, tiger↔dog, tiger↔cat)
  are mostly *genuine ambiguity*: cups drawn with handles are mugs, thin bananas are crescents,
  and tigers drawn without stripes are just four-legged animals. Some are label noise; one
  "dog" in the test set is just the word "dog" written out. Even a perfect model can't get these right.

---

## 13. Bugs found along the way

These are worth knowing because they're exactly the kind of thing that breaks ML demos.

1. **Strokes recorded as dots.** `getCoalescedEvents()` can return an *empty* list, and then
   every `pointermove` was dropped. The model received a few dots and guessed "banana" for
   everything. **The 28×28 preview showed this immediately.** Fix: fall back to the event itself
   when the list is empty.
2. **`setPointerCapture` throwing** for pointers the browser doesn't consider live, which
   aborted the stroke before it started. Fix: wrap it in try/catch.
3. **A final stroke could be skipped** if it ended while the previous prediction was still running.
   Fix: the `pending` flag reruns the prediction afterwards.
4. **A misleading benchmark.** The first ~100 runs took 80–100 ms because WebAssembly code starts
   in a slow, unoptimised tier. The real steady-state speed is ~1 ms. Fix: warm up 150 runs before timing.
5. **Augmentation too strong.** A 3×3 dilation doubled 2 px strokes into glowing blobs that
   looked nothing like real drawings. We caught it by **plotting augmented samples before
   training**, and switched to 2×2.
6. **Browser caching during development.** An old `app.js` kept running after fixes, so the
   results didn't change. Fix: force-reload. Worth remembering when "my fix didn't work".

---

## 14. Glossary

| Term | Meaning |
|---|---|
| **CNN** | Convolutional neural network: a network built from small sliding pattern detectors, the standard for images |
| **Parameter / weight** | A learned number in the model; training adjusts them |
| **Epoch** | One full pass over all training images |
| **Batch** | The group of images (256 here) processed together before one weight update |
| **Logits** | The raw scores a model outputs before softmax |
| **Softmax** | Converts scores into probabilities that sum to 1 |
| **Cross-entropy** | The loss: low when the correct class gets high probability |
| **Augmentation** | Random distortions of training images to improve robustness |
| **Overfitting** | Memorising the training data instead of learning general patterns |
| **Checkpoint** | A saved copy of the model's weights |
| **Top-k accuracy** | Correct answer is within the model's k highest guesses |
| **Confusion matrix** | Grid of true vs predicted classes, showing which mistakes are made |
| **ONNX** | Portable model file format that many runtimes can execute |
| **ONNX Runtime Web** | Library that runs ONNX models in the browser |
| **WebAssembly (WASM)** | Fast, low-level code format browsers can run; used by ONNX Runtime Web |
| **Quantisation (INT8)** | Storing numbers in 8 bits instead of 32 for smaller, often faster models |
| **MPS** | Metal Performance Shaders, PyTorch's backend for Apple-silicon GPUs |
| **On-device inference** | Running the model on the user's own device instead of a server |

---

## 15. Interview talking points

1. **"Why does preprocessing matter so much?"** The model only knows dataset-style images.
   I measured the dataset (26/28 px longest side, centred, ~2 px strokes) and made the browser
   reproduce it, re-rendering from stroke points so stroke width doesn't depend on drawing size.
   The 28×28 preview made a pipeline bug (strokes saved as dots) obvious in seconds.
2. **"How did you choose the model size?"** I compared three models. The wide CNN was 4× bigger
   for +0.8 points top-3, which is the metric users actually see, so the tiny CNN was the right
   trade-off. INT8 cut the file 3.5× for under 0.1 points.
3. **"Dataset accuracy vs real-world accuracy."** Test data comes from the same distribution as
   training data; real users don't. I built a collect mode that saves the exact model input with
   the intended label, measured the gap, and tried a targeted fix. *(Fill in your numbers.)*
4. **"What does the model get wrong?"** Mostly genuinely ambiguous pairs (cup/mug, banana/moon),
   plus some label noise. That's a ceiling the data imposes, not a model failure.
5. **"How do you know the export is correct?"** I compared ONNX Runtime against PyTorch on 600
   test images (max logit difference 3e-5, identical predictions) and evaluated both ONNX files
   on the full test set.
6. **"Why measure latency carefully?"** A naive benchmark said 83 ms; the real steady state is
   ~1 ms. WebAssembly warm-up would have made me misreport latency by 80×.

---

*Data: [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) by Google
Creative Lab, CC BY 4.0. Inference: [ONNX Runtime Web](https://onnxruntime.ai/).*
