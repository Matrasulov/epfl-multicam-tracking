"""
The detector and re-identification model on CoreML, for Macs.

Create the models first with optimization/export/export_coreml.py. They run on the
Neural Engine, because macOS 26.5 crashes when it compiles this YOLO for the GPU.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "optimization" / "models" / "coreml"
# Height and width. The 360x288 videos fit this without extra padding.
DETECTOR_SIZE = (256, 320)
FEATURES = ("features_8", "features_16", "features_32")


def load(name, precision="fp16"):
    path = MODELS_DIR / f"{name}_{precision}.mlpackage"
    if not path.exists():
        raise SystemExit(f"Missing CoreML model: {path}\n"
                         "Run python optimization/export/export_coreml.py")
    try:
        import coremltools as ct
    except ImportError as e:
        raise SystemExit("CoreML needs: pip install -r "
                         "optimization/requirements-coreml.txt") from e
    return ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)


def send_features(head, features):
    """Give the feature maps to the hooks on YOLO's last layer, for BoT-SORT."""
    features = [torch.from_numpy(f) for f in features]
    for hook in list(head._forward_pre_hooks.values()):
        hook(head, (features,))


def predict_boxes(coreml, head, x):
    """Run the detector on one Ultralytics input tensor."""
    if tuple(x.shape) != (1, 3, *DETECTOR_SIZE):
        raise ValueError(f"The CoreML detector needs input {(1, 3, *DETECTOR_SIZE)}, "
                         f"not {tuple(x.shape)}. Use --backend pytorch for this video.")
    pixels = (x[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    out = coreml.predict({"image": Image.fromarray(pixels)})
    send_features(head, [out[name] for name in FEATURES])
    return torch.from_numpy(out["predictions"])


def load_detector(weights):
    """A YOLO object that tracks as usual but gets its predictions from CoreML."""
    coreml = load(weights.stem)
    yolo = YOLO(str(weights))
    head = yolo.model.model[-1]
    yolo.model._predict_once = lambda x, *_, **__: predict_boxes(coreml, head, x)
    return yolo


def load_reid(weights):
    """Replacement for OSNet: a batch of crops in, a batch of embeddings out."""
    coreml = load(f"osnet_x1_0_{weights}")
    return lambda crops: torch.from_numpy(np.concatenate(
        [coreml.predict({"crop": c[None].numpy()})["embedding"] for c in crops]))
