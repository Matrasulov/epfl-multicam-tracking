"""
Convert the detector and the re-identification model to ONNX.

Usage: python optimization/export/export_onnx.py

The detector accepts any image size that is a multiple of 32, and OSNet any number
of people. As in export_coreml.py, the detector also returns BoT-SORT's features.
"""
import argparse
import sys
from pathlib import Path

import onnx
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from coreml_models import FEATURES  # noqa: E402
from detector import DetectorWithFeatures  # noqa: E402
from onnx_models import MODELS_DIR  # noqa: E402
from osnet import osnet_x1_0  # noqa: E402

OPSET = 17


def export(model, example, path, inputs, outputs, dynamic_axes):
    torch.onnx.export(model, example, str(path), dynamo=False, opset_version=OPSET,
                      input_names=inputs, output_names=outputs,
                      dynamic_axes=dynamic_axes)
    onnx.checker.check_model(str(path))
    print(f"Saved {path.relative_to(ROOT)} ({path.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--detector", default="yolo11s")
    ap.add_argument("--reid", choices=("msmt17", "imagenet"), default="msmt17")
    args = ap.parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    export(DetectorWithFeatures(args.detector, "onnx", dynamic=True),
           torch.rand(1, 3, 256, 320), MODELS_DIR / f"{args.detector}.onnx",
           ["image"], ["predictions", *FEATURES],
           {"image": {2: "height", 3: "width"}, "predictions": {2: "anchors"},
            **{f: {2: f"{f}_height", 3: f"{f}_width"} for f in FEATURES}})
    export(osnet_x1_0(args.reid).eval(), torch.rand(2, 3, 256, 128),
           MODELS_DIR / f"osnet_x1_0_{args.reid}.onnx", ["crops"], ["embeddings"],
           {"crops": {0: "people"}, "embeddings": {0: "people"}})


if __name__ == "__main__":
    main()
