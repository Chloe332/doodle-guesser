"""Step 1 - Download the Quick, Draw! numpy bitmaps for classes.txt and build balanced splits.

Each category is one .npy file of shape (N, 784): 28x28 grayscale, white strokes (255)
on black (0). The full files are 100-250 MB each, so we download one, randomly sample
12,000 drawings with a fixed seed, and delete the full file. The result is a single
compact file: data/splits.npz (~280 MB of uint8).

Usage:  python train/download.py
"""
import os
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"

N_TRAIN, N_VAL, N_TEST = 10_000, 1_000, 1_000
SEED = 42


def read_classes():
    with open(os.path.join(ROOT, "classes.txt")) as f:
        return [line.strip() for line in f if line.strip()]


def fetch_and_sample(args):
    idx, name = args
    out = os.path.join(DATA, "raw", f"{name}.npy")
    if os.path.exists(out):
        return name, np.load(out)
    tmp = out + ".full"
    urllib.request.urlretrieve(URL.format(urllib.parse.quote(name)), tmp)
    full = np.load(tmp, mmap_mode="r")
    # Per-class RNG so the sample does not depend on download order.
    rng = np.random.default_rng(SEED + idx)
    pick = rng.choice(len(full), N_TRAIN + N_VAL + N_TEST, replace=False)
    sample = np.asarray(full[np.sort(pick)], dtype=np.uint8)
    rng.shuffle(sample)
    np.save(out, sample)
    del full
    os.remove(tmp)
    print(f"  {name:12s} {sample.shape[0]} sampled")
    return name, sample


def save_sample_grid(x, y, classes, path, per_class=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(classes), per_class, figsize=(per_class * 0.8, len(classes) * 0.8))
    for c, name in enumerate(classes):
        idx = np.where(y == c)[0][:per_class]
        for j, i in enumerate(idx):
            ax = axes[c, j]
            ax.imshow(x[i].reshape(28, 28), cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close(fig)


def main():
    os.makedirs(os.path.join(DATA, "raw"), exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
    classes = read_classes()
    print(f"Downloading {len(classes)} classes ...")
    with ThreadPoolExecutor(max_workers=6) as pool:
        samples = dict(pool.map(fetch_and_sample, enumerate(classes)))

    splits = {k: ([], []) for k in ("train", "val", "test")}
    for c, name in enumerate(classes):
        s = samples[name]
        parts = {"train": s[:N_TRAIN], "val": s[N_TRAIN:N_TRAIN + N_VAL], "test": s[N_TRAIN + N_VAL:]}
        for k, arr in parts.items():
            splits[k][0].append(arr)
            splits[k][1].append(np.full(len(arr), c, dtype=np.int64))

    out = {}
    for k, (xs, ys) in splits.items():
        out[f"x_{k}"] = np.concatenate(xs)
        out[f"y_{k}"] = np.concatenate(ys)
        print(f"{k:5s}: {out[f'x_{k}'].shape}")
    np.savez(os.path.join(DATA, "splits.npz"), **out)

    save_sample_grid(out["x_train"], out["y_train"], classes, os.path.join(RESULTS, "samples_grid.png"))
    print("Saved data/splits.npz and results/samples_grid.png")


if __name__ == "__main__":
    sys.exit(main())
