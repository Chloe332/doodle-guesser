"""Step 5 - Export the tiny CNN to ONNX, check it matches PyTorch, and make an INT8 copy.

  python train/export.py [--model tiny]

Writes (next to --out, which defaults to web/doodle.onnx):
  doodle.onnx       FP32 model the browser loads
  doodle_int8.onnx  INT8 (static QDQ quantisation, calibrated on validation images)
  classes.txt       the checkpoint's label list, in class-index order

web/ is what gets deployed, so nothing there changes until every file has passed its checks:
all three are built in a temporary folder and moved into place at the end. If any check
fails, the files already in web/ are left exactly as they were.
"""
import argparse
import os
import shutil
import tempfile

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from dataset import ROOT, read_classes
from models import build

WEB = os.path.join(ROOT, "web")

MAX_FP32_DIFF = 1e-3       # ONNX FP32 vs PyTorch, largest logit difference
MIN_INT8_AGREE = 0.97      # INT8 vs FP32, share of identical predictions (measured: 0.992)
MAX_INT8_ACC_DROP = 0.015  # INT8 accuracy may be at most 1.5 points below FP32 (measured: 0.0)


class ExportCheckFailed(Exception):
    pass


def check(ok, msg):
    # Not `assert`: python -O strips asserts, and these checks guard what gets deployed.
    if not ok:
        raise ExportCheckFailed(msg)


def check_app_contract(path, n_classes):
    """web/app.js feeds `input` as float32 [1,1,28,28] and reads `logits` with one score per label."""
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    ins, outs = sess.get_inputs(), sess.get_outputs()
    name = os.path.basename(path)
    check([i.name for i in ins] == ["input"] and ins[0].type == "tensor(float)" and ins[0].shape[1:] == [1, 28, 28],
          f"{name}: expected one float input 'input' [batch,1,28,28], got "
          f"{[(i.name, i.type, i.shape) for i in ins]}")
    check([o.name for o in outs] == ["logits"] and outs[0].shape[1:] == [n_classes],
          f"{name}: expected one output 'logits' [batch,{n_classes}], got {[(o.name, o.shape) for o in outs]}")
    return sess


class ValReader(CalibrationDataReader):
    """Feeds a few hundred validation images so the quantiser can pick INT8 ranges."""

    def __init__(self, x, bs=32):
        self.batches = iter([{"input": x[i:i + bs]} for i in range(0, len(x), bs)])

    def get_next(self):
        return next(self.batches, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tiny")
    ap.add_argument("--out", default=os.path.join(WEB, "doodle.onnx"))
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    if not out.endswith(".onnx"):
        ap.error("--out must end in .onnx")  # the INT8 file name is derived from it
    out_dir = os.path.dirname(out)
    if not os.path.isdir(out_dir):
        ap.error(f"--out folder does not exist: {out_dir}")
    final = {"fp32": out, "int8": out[:-len(".onnx")] + "_int8.onnx",
             "classes": os.path.join(out_dir, "classes.txt")}

    ckpt = torch.load(os.path.join(ROOT, "checkpoints", f"{args.model}.pt"), map_location="cpu")
    classes = list(ckpt["classes"])
    # The app gets its labels from the checkpoint (the list the model was trained with). If the
    # repo's classes.txt has since changed, the checkpoint is stale: shipping either list could
    # put the wrong names on the model's outputs, and the app can only catch a wrong *count*.
    check(classes == read_classes(),
          f"checkpoints/{args.model}.pt was trained with different labels than classes.txt. "
          "Retrain, or restore classes.txt, before exporting.")
    model = build(ckpt["model"], len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()  # important: BatchNorm uses running stats, Dropout is off

    d = np.load(os.path.join(ROOT, "data", "splits.npz"))
    x_test = (d["x_test"][::50].reshape(-1, 1, 28, 28) / 255.0).astype(np.float32)
    y_test = d["y_test"][::50]

    # Same folder as the outputs, so the final os.replace is a rename on one filesystem.
    stage = tempfile.mkdtemp(prefix=".export-", dir=out_dir)
    try:
        fp32, prep, int8 = (os.path.join(stage, f) for f in ("fp32.onnx", "prep.onnx", "int8.onnx"))
        classes_txt = os.path.join(stage, "classes.txt")

        # 1. Export. dynamo=False uses the TorchScript exporter -> one self-contained file.
        torch.onnx.export(
            model, torch.zeros(1, 1, 28, 28), fp32,
            opset_version=17, input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False,
        )
        print(f"exported FP32  ({os.path.getsize(fp32) / 1024:.1f} KB)")

        # 2. Check ONNX Runtime gives the same logits as PyTorch on real test images.
        sess = check_app_contract(fp32, len(classes))
        with torch.no_grad():
            ref = model(torch.from_numpy(x_test)).numpy()
        got = sess.run(None, {"input": x_test})[0]
        diff = np.abs(ref - got).max()
        agree = (ref.argmax(1) == got.argmax(1)).mean()
        print(f"ONNX vs PyTorch on {len(x_test)} test images: max |diff| = {diff:.2e}, argmax agree = {agree:.3f}")
        check(diff < MAX_FP32_DIFF, f"ONNX output does not match PyTorch (max |diff| {diff:.2e})")

        # 3. INT8. Static quantisation (QDQ) keeps Conv as standard ops that ONNX Runtime Web supports.
        x_cal = (d["x_val"][::60].reshape(-1, 1, 28, 28) / 255.0).astype(np.float32)  # 500 images
        quant_pre_process(fp32, prep)
        quantize_static(prep, int8, ValReader(x_cal), quant_format=QuantFormat.QDQ,
                        per_channel=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
        print(f"quantised INT8  ({os.path.getsize(int8) / 1024:.1f} KB)")

        # 4. Check INT8 too: it ships behind ?model=int8, so it must not quietly lose accuracy.
        q = check_app_contract(int8, len(classes)).run(None, {"input": x_test})[0]
        q_agree = (q.argmax(1) == got.argmax(1)).mean()
        acc32, acc8 = (got.argmax(1) == y_test).mean(), (q.argmax(1) == y_test).mean()
        print(f"INT8 vs FP32 on {len(x_test)} test images: argmax agree = {q_agree:.3f}, "
              f"accuracy {acc32:.3f} -> {acc8:.3f}")
        check(q_agree >= MIN_INT8_AGREE, f"INT8 agrees with FP32 on only {q_agree:.1%} of test images")
        check(acc32 - acc8 <= MAX_INT8_ACC_DROP, f"INT8 accuracy drops {acc32 - acc8:.1%} below FP32")

        with open(classes_txt, "w") as f:
            f.write("\n".join(classes) + "\n")

        # 5. Every check passed: move all three into place.
        for src, key in ((classes_txt, "classes"), (int8, "int8"), (fp32, "fp32")):
            os.replace(src, final[key])
            rel = os.path.relpath(final[key], ROOT)
            print(f"wrote {final[key] if rel.startswith('..') else rel}")
    finally:
        shutil.rmtree(stage, ignore_errors=True)  # temp files go on success and on failure


if __name__ == "__main__":
    main()
