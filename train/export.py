"""Step 5 - Export the tiny CNN to ONNX, check it matches PyTorch, and make an INT8 copy.

  python train/export.py [--model tiny]

Writes:
  web/doodle.onnx       FP32 model the browser loads
  web/doodle_int8.onnx  INT8 (static QDQ quantisation, calibrated on validation images)
  web/classes.txt       copy of classes.txt so the app and training share one label list
"""
import argparse
import os
import shutil

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from dataset import ROOT
from models import build

WEB = os.path.join(ROOT, "web")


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

    ckpt = torch.load(os.path.join(ROOT, "checkpoints", f"{args.model}.pt"), map_location="cpu")
    model = build(ckpt["model"], len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()  # important: BatchNorm uses running stats, Dropout is off

    # 1. Export. dynamo=False uses the TorchScript exporter -> one self-contained file.
    torch.onnx.export(
        model, torch.zeros(1, 1, 28, 28), args.out,
        opset_version=17, input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False,
    )
    print(f"exported {args.out}  ({os.path.getsize(args.out) / 1024:.1f} KB)")

    # 2. Check ONNX Runtime gives the same logits as PyTorch on real test images.
    d = np.load(os.path.join(ROOT, "data", "splits.npz"))
    x_test = (d["x_test"][::50].reshape(-1, 1, 28, 28) / 255.0).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x_test)).numpy()
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input": x_test})[0]
    diff = np.abs(ref - got).max()
    agree = (ref.argmax(1) == got.argmax(1)).mean()
    print(f"ONNX vs PyTorch on {len(x_test)} test images: max |diff| = {diff:.2e}, argmax agree = {agree:.3f}")
    assert diff < 1e-3, "ONNX output does not match PyTorch!"

    # 3. INT8. Static quantisation (QDQ) keeps Conv as standard ops that ONNX Runtime Web supports.
    x_cal = (d["x_val"][::60].reshape(-1, 1, 28, 28) / 255.0).astype(np.float32)  # 500 images
    prep = args.out.replace(".onnx", "_prep.onnx")
    int8 = args.out.replace(".onnx", "_int8.onnx")
    quant_pre_process(args.out, prep)
    quantize_static(prep, int8, ValReader(x_cal), quant_format=QuantFormat.QDQ,
                    per_channel=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
    os.remove(prep)
    print(f"quantised {int8}  ({os.path.getsize(int8) / 1024:.1f} KB)")

    shutil.copy(os.path.join(ROOT, "classes.txt"), os.path.join(WEB, "classes.txt"))
    print("copied classes.txt -> web/")


if __name__ == "__main__":
    main()
