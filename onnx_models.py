"""
The detector and re-identification model on ONNX Runtime.

Create the models first with optimization/export/export_onnx.py. They use an NVIDIA
GPU if onnxruntime-gpu is installed, otherwise the CPU.
"""
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from coreml_models import send_features

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "optimization" / "models" / "onnx"
GPU_BATCH = 16                       # crops that OSNet always gets on a GPU


def load(name):
    path = MODELS_DIR / f"{name}.onnx"
    if not path.exists():
        raise SystemExit(f"Missing ONNX model: {path}\n"
                         "Run python optimization/export/export_onnx.py")
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise SystemExit("ONNX needs: pip install -r "
                         "optimization/requirements-onnx.txt") from e
    wanted = ("CUDAExecutionProvider", "CPUExecutionProvider")
    available = ort.get_available_providers()
    return ort.InferenceSession(str(path),
                                providers=[p for p in wanted if p in available])


def predict_boxes(session, head, x):
    """Run the detector on one Ultralytics input tensor."""
    predictions, *features = session.run(None, {"image": x.numpy()})
    send_features(head, features)
    return torch.from_numpy(predictions)


def load_detector(weights):
    """A YOLO object that tracks as usual but gets its predictions from ONNX."""
    session = load(weights.stem)
    yolo = YOLO(str(weights))
    head = yolo.model.model[-1]
    yolo.model._predict_once = lambda x, *_, **__: predict_boxes(session, head, x)
    return yolo


def load_reid(weights):
    """Replacement for OSNet: a batch of crops in, a batch of embeddings out."""
    session = load(f"osnet_x1_0_{weights}")

    def embed(crops):
        return session.run(None, {"crops": crops})[0]

    def embed_fixed(crops):
        # On a GPU, each new batch size makes ONNX Runtime search for the fastest
        # convolutions again, which takes seconds. So the size never changes.
        out = []
        for start in range(0, len(crops), GPU_BATCH):
            part = crops[start:start + GPU_BATCH]
            full = np.zeros((GPU_BATCH, *crops.shape[1:]), crops.dtype)
            full[:len(part)] = part
            out.append(embed(full)[:len(part)])
        return np.concatenate(out)

    run = embed_fixed if "CUDAExecutionProvider" in session.get_providers() else embed
    return lambda crops: torch.from_numpy(run(crops.numpy()))
