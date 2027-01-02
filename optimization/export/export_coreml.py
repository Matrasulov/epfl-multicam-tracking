"""
Convert the detector and the re-identification model to CoreML for Apple hardware.

Usage: python optimization/export/export_coreml.py [--precision fp16]

The detector also returns the three feature maps that BoT-SORT uses to compare
people. Ultralytics' own CoreML export leaves them out, and its tracker then
switches to a different appearance model.
"""
import argparse
import sys
from pathlib import Path

import coremltools as ct
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from coreml_models import DETECTOR_SIZE, FEATURES, MODELS_DIR  # noqa: E402
from detector import DetectorWithFeatures  # noqa: E402
from osnet import osnet_x1_0  # noqa: E402

REID_SIZE = (256, 128)
PRECISIONS = {"fp16": ct.precision.FLOAT16, "fp32": ct.precision.FLOAT32}


def convert(model, example, inputs, outputs, precision):
    with torch.no_grad():
        model(example)                     # lets YOLO build its anchors first
        traced = torch.jit.trace(model, example, strict=False, check_trace=False)
    return ct.convert(
        traced, inputs=inputs, outputs=[ct.TensorType(name=n) for n in outputs],
        convert_to="mlprogram", compute_precision=PRECISIONS[precision],
        minimum_deployment_target=ct.target.macOS13)


def export_detector(name, precision):
    shape = (1, 3, *DETECTOR_SIZE)
    return convert(
        DetectorWithFeatures(name), torch.rand(shape),
        [ct.ImageType("image", shape=shape, scale=1 / 255,
                      color_layout=ct.colorlayout.RGB)],
        ["predictions", *FEATURES], precision)


def export_reid(weights, precision):
    shape = (1, 3, *REID_SIZE)
    return convert(osnet_x1_0(weights).eval(), torch.rand(shape),
                   [ct.TensorType("crop", shape=shape)], ["embedding"], precision)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--detector", default="yolo11s")
    ap.add_argument("--reid", choices=("msmt17", "imagenet"), default="msmt17")
    ap.add_argument("--precision", choices=PRECISIONS, default="fp16")
    args = ap.parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in (
            (args.detector, export_detector(args.detector, args.precision)),
            (f"osnet_x1_0_{args.reid}", export_reid(args.reid, args.precision))):
        path = MODELS_DIR / f"{name}_{args.precision}.mlpackage"
        model.save(str(path))
        size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        print(f"Saved {path.relative_to(ROOT)} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
