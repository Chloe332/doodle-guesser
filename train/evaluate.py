"""Step 4 - Evaluate everything on the test split (used only here) and on real-user drawings.

  python train/evaluate.py                         # dataset test split, all models
  python train/evaluate.py --real-user results/real_user   # + drawings saved from the app

Writes results/metrics.json, results/confusion_tiny.png, results/confused_pairs.png,
results/learning_curves.png.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import confusion_matrix

from dataset import ROOT, read_classes
from models import build, n_params

RESULTS = os.path.join(ROOT, "results")
WEB = os.path.join(ROOT, "web")


def topk(logits, y, k):
    top = np.argsort(-logits, axis=1)[:, :k]
    return float((top == y[:, None]).any(1).mean())


def torch_logits(name, x):
    ckpt = torch.load(os.path.join(ROOT, "checkpoints", f"{name}.pt"), map_location="cpu")
    model = build(ckpt["model"], len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with torch.no_grad():
        out = [model(torch.from_numpy(x[i:i + 4096])).numpy() for i in range(0, len(x), 4096)]
    return np.concatenate(out), n_params(model)


def onnx_logits(path, x):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return np.concatenate([sess.run(None, {"input": x[i:i + 4096]})[0] for i in range(0, len(x), 4096)])


def load_real_user(folder, classes):
    """Each file is the JSON the app's 'save drawing' button downloads: {label, pixels[784]}."""
    xs, ys = [], []
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
        items = json.load(open(f))
        for it in items if isinstance(items, list) else [items]:
            if isinstance(it, dict) and it.get("label") in classes and len(it.get("pixels", [])) == 784:
                xs.append(np.asarray(it["pixels"], dtype=np.float32).reshape(1, 28, 28))
                ys.append(classes.index(it["label"]))
    return np.stack(xs), np.array(ys)


def plot_confusion(cm, classes, path):
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Tiny CNN - confusion matrix on the test split (row-normalised)")
    fig.colorbar(im, fraction=0.046)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close(fig)


def worst_pairs(cm, classes, n=5):
    sym = cm + cm.T
    np.fill_diagonal(sym, 0)
    iu = np.triu_indices(len(classes), 1)
    order = np.argsort(-sym[iu])[:n]
    return [(classes[iu[0][o]], classes[iu[1][o]], int(cm[iu[0][o], iu[1][o]]), int(cm[iu[1][o], iu[0][o]]))
            for o in order]


def plot_pairs(pairs, x, y, pred, classes, path, k=6):
    fig, axes = plt.subplots(len(pairs), 2 * k, figsize=(2 * k * 0.9, len(pairs) * 1.1))
    for r, (a, b, _, _) in enumerate(pairs):
        ia, ib = classes.index(a), classes.index(b)
        a_as_b = np.where((y == ia) & (pred == ib))[0][:k]
        b_as_a = np.where((y == ib) & (pred == ia))[0][:k]
        for j in range(2 * k):
            ax = axes[r, j]; ax.axis("off")
            src = a_as_b if j < k else b_as_a
            jj = j % k
            if jj < len(src):
                ax.imshow(x[src[jj], 0], cmap="gray", vmin=0, vmax=1)
        axes[r, 0].set_title(f"{a} -> {b}", fontsize=8, loc="left")
        axes[r, k].set_title(f"{b} -> {a}", fontsize=8, loc="left")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close(fig)


def plot_curves(path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for f in sorted(glob.glob(os.path.join(RESULTS, "history_*.json"))):
        name = os.path.basename(f)[8:-5]
        h = json.load(open(f))
        ep = [e["epoch"] for e in h]
        ax[0].plot(ep, [e["train_loss"] for e in h], label=name)
        ax[1].plot(ep, [e["val_acc"] for e in h], label=f"{name} val")
        ax[1].plot(ep, [e["train_acc"] for e in h], "--", alpha=0.5, label=f"{name} train")
    ax[0].set_title("training loss"); ax[1].set_title("accuracy (train dashed = augmented)")
    for a in ax:
        a.set_xlabel("epoch"); a.legend(fontsize=7); a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-user", help="folder of JSON drawings saved from the app")
    args = ap.parse_args()

    classes = read_classes()
    d = np.load(os.path.join(ROOT, "data", "splits.npz"))
    x = (d["x_test"].reshape(-1, 1, 28, 28) / 255.0).astype(np.float32)
    y = d["y_test"]
    real = load_real_user(args.real_user, classes) if args.real_user else None

    metrics = {}
    tiny_pred = None
    for name in ("logreg", "tiny", "wide"):
        if not os.path.exists(os.path.join(ROOT, "checkpoints", f"{name}.pt")):
            continue
        logits, p = torch_logits(name, x)
        metrics[name] = {"params": p, "fp32_kb": round(p * 4 / 1024, 1),
                         "top1": topk(logits, y, 1), "top3": topk(logits, y, 3)}
        if name == "tiny":
            tiny_pred = logits.argmax(1)
        if real is not None:
            rl, _ = torch_logits(name, real[0])
            metrics[name]["real_top1"] = topk(rl, real[1], 1)
            metrics[name]["real_top3"] = topk(rl, real[1], 3)

    for tag, fname in (("tiny_onnx_fp32", "doodle.onnx"), ("tiny_onnx_int8", "doodle_int8.onnx")):
        path = os.path.join(WEB, fname)
        if os.path.exists(path):
            logits = onnx_logits(path, x)
            metrics[tag] = {"file_kb": round(os.path.getsize(path) / 1024, 1),
                            "top1": topk(logits, y, 1), "top3": topk(logits, y, 3)}
            if real is not None:
                rl = onnx_logits(path, real[0])
                metrics[tag]["real_top1"] = topk(rl, real[1], 1)
                metrics[tag]["real_top3"] = topk(rl, real[1], 3)
    if real is not None:
        metrics["real_user_n"] = int(len(real[1]))

    if tiny_pred is not None:
        cm = confusion_matrix(y, tiny_pred, labels=range(len(classes)))
        plot_confusion(cm, classes, os.path.join(RESULTS, "confusion_tiny.png"))
        pairs = worst_pairs(cm, classes)
        metrics["worst_pairs"] = [{"a": a, "b": b, "a_as_b": ab, "b_as_a": ba} for a, b, ab, ba in pairs]
        plot_pairs(pairs, x, y, tiny_pred, classes, os.path.join(RESULTS, "confused_pairs.png"))
        per_class = cm.diagonal() / cm.sum(1)
        metrics["tiny_per_class"] = {c: round(float(a), 3) for c, a in zip(classes, per_class)}

    plot_curves(os.path.join(RESULTS, "learning_curves.png"))
    with open(os.path.join(RESULTS, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    print(json.dumps({k: v for k, v in metrics.items() if k != "tiny_per_class"}, indent=1))


if __name__ == "__main__":
    main()
