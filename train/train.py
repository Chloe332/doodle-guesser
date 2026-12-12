"""Step 3 - Train one model; keep the checkpoint with the best *validation* accuracy.

  python train/train.py --model logreg --epochs 10 --no-augment
  python train/train.py --model tiny   --epochs 15
  python train/train.py --model wide   --epochs 15

AdamW, lr 1e-3 with cosine decay, batch 256. The test split is never touched here;
it is used once, in evaluate.py.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from dataset import ROOT, augment, load_splits, read_classes, to_float
from models import build, n_params


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


@torch.no_grad()
def accuracy(model, x, y, bs=2048):
    model.eval()
    correct = 0
    for i in range(0, len(x), bs):
        logits = model(to_float(x[i:i + bs]))
        correct += (logits.argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tiny", choices=["logreg", "tiny", "wide"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _strongaug")
    args = ap.parse_args()

    set_seed(args.seed)
    device = pick_device()
    classes = read_classes()
    data = load_splits(device)
    x_tr, y_tr = data["train"]
    x_va, y_va = data["val"]

    model = build(args.model, len(classes)).to(device)
    print(f"{args.model}: {n_params(model):,} params on {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = (len(x_tr) + args.bs - 1) // args.bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)

    name = args.model + args.tag
    os.makedirs(os.path.join(ROOT, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    ckpt_path = os.path.join(ROOT, "checkpoints", f"{name}.pt")
    history, best = [], -1.0
    g = torch.Generator(device="cpu").manual_seed(args.seed)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(x_tr), generator=g).to(device)
        loss_sum, correct = 0.0, 0
        for i in range(steps_per_epoch):
            idx = perm[i * args.bs:(i + 1) * args.bs]
            xb, yb = to_float(x_tr[idx]), y_tr[idx]
            if not args.no_augment:
                xb = augment(xb)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()

        train_loss, train_acc = loss_sum / len(x_tr), correct / len(x_tr)
        val_acc = accuracy(model, x_va, y_va)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "val_acc": val_acc})
        flag = ""
        if val_acc > best:
            best = val_acc
            torch.save({"model": args.model, "state_dict": model.state_dict(), "classes": classes,
                        "epoch": epoch, "val_acc": val_acc}, ckpt_path)
            flag = "  * saved"
        print(f"epoch {epoch:2d}  loss {train_loss:.3f}  train {train_acc:.3f}  val {val_acc:.3f}"
              f"  ({time.time() - t0:.0f}s){flag}")

    with open(os.path.join(ROOT, "results", f"history_{name}.json"), "w") as f:
        json.dump(history, f, indent=1)
    print(f"best val acc {best:.4f} -> {ckpt_path}")


if __name__ == "__main__":
    main()
