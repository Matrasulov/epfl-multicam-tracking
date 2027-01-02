"""
The detector and re-identification model on ONNX Runtime.

Create the models first with optimization/export/export_onnx.py. They use an NVIDIA
GPU if onnxruntime-gpu is installed, otherwise the CPU.
"""
from pathlib import Path

import torch
from ultralytics import YOLO

from coreml_models import send_features

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "optimization" / "models" / "onnx"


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
    return lambda crops: torch.from_numpy(
        session.run(None, {"crops": crops.numpy()})[0])
