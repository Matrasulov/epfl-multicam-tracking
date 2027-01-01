"""
Run the full tracker with the CoreML models instead of PyTorch.

Usage: python optimization/benchmarks/track_coreml.py --sequence 6p --no-display \
           --output-dir outputs/coreml
Takes the same options as inference_multiview.py. Score the result with evaluate.py.
"""
import os
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "optimization" / "export")]

import inference_multiview as app  # noqa: E402
from export_coreml import DETECTOR_SIZE, MODELS_DIR  # noqa: E402

PRECISION = os.environ.get("COREML_PRECISION", "fp16")


def load(name):
    path = MODELS_DIR / f"{name}_{PRECISION}.mlpackage"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run optimization/export/export_coreml.py")
    return ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)


def load_yolo(name):
    """A YOLO object that tracks as usual but gets its predictions from CoreML."""
    coreml = load(name)
    yolo = YOLO(str(app.WEIGHTS_DIR / f"{name}.pt"))
    head = yolo.model.model[-1]

    def predict(x, *args, **kwargs):
        if tuple(x.shape) != (1, 3, *DETECTOR_SIZE):
            raise ValueError(f"The CoreML detector cannot take input {tuple(x.shape)}")
        pixels = (x[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        out = coreml.predict({"image": Image.fromarray(pixels)})
        # BoT-SORT listens to the input of the last layer for its features.
        features = [torch.from_numpy(out[f"features_{s}"]) for s in (8, 16, 32)]
        for hook in list(head._forward_pre_hooks.values()):
            hook(head, (features,))
        return torch.from_numpy(out["predictions"])

    yolo.model._predict_once = predict
    yolo.predict(np.zeros((288, 360, 3), np.uint8), imgsz=app.IMGSZ, device="cpu",
                 verbose=False)
    return yolo


class Fusion(app.MultiviewFusion):
    def __init__(self, device, reid, floor_area):
        super().__init__(device, reid, floor_area)
        coreml = load(f"osnet_x1_0_{reid}")
        self.osnet = lambda crops: torch.from_numpy(np.concatenate(
            [coreml.predict({"crop": c[None].numpy()})["embedding"] for c in crops]))


if __name__ == "__main__":
    app.DEVICE = "cpu"                    # only for the steps around the models
    app.load_yolo = load_yolo
    app.MultiviewFusion = Fusion
    app.main()
