"""
The detector and re-identification model on TensorRT, for NVIDIA GPUs.

Create the engines first with optimization/export/export_tensorrt.py, on the same
computer. Images and results stay on the GPU between the steps.
"""
from pathlib import Path

import torch
from ultralytics import YOLO

from coreml_models import send_features

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "optimization" / "models" / "tensorrt"
DEVICE = "cuda"
MAX_PEOPLE = 32                      # crops that OSNet takes at once


class Engine:
    """A TensorRT engine that takes one GPU tensor and returns a list of them."""
    def __init__(self, path):
        import tensorrt as trt
        runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        self.engine = runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise SystemExit(f"Cannot load {path}. It may come from another GPU or "
                             "TensorRT version; run export_tensorrt.py again.")
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i)
                 for i in range(self.engine.num_io_tensors)]
        is_input = [self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT
                    for n in names]
        self.input = names[is_input.index(True)]
        self.outputs = [n for n, i in zip(names, is_input) if not i]

    def __call__(self, x):
        x = x.contiguous().float()
        self.context.set_input_shape(self.input, tuple(x.shape))
        self.context.set_tensor_address(self.input, x.data_ptr())
        out = {}
        for name in self.outputs:
            shape = tuple(self.context.get_tensor_shape(name))
            out[name] = torch.empty(shape, device=DEVICE)
            self.context.set_tensor_address(name, out[name].data_ptr())
        # PyTorch's own stream, so its next step waits for this one.
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT failed")
        return out


def load(name, precision="fp16"):
    path = MODELS_DIR / f"{name}_{precision}.engine"
    if not path.exists():
        raise SystemExit(f"Missing TensorRT engine: {path}\n"
                         "Run python optimization/export/export_tensorrt.py")
    try:
        import tensorrt  # noqa: F401
    except ImportError as e:
        raise SystemExit("TensorRT needs: pip install -r "
                         "optimization/requirements-tensorrt.txt") from e
    return Engine(path)


def predict_boxes(engine, head, x):
    """Run the detector on one Ultralytics input tensor."""
    out = engine(x)
    send_features(head, [out[f"features_{s}"] for s in (8, 16, 32)])
    return out["predictions"]


def load_detector(weights):
    """A YOLO object that tracks as usual but gets its predictions from TensorRT."""
    engine = load(weights.stem)
    yolo = YOLO(str(weights)).to(DEVICE)
    head = yolo.model.model[-1]
    yolo.model._predict_once = lambda x, *_, **__: predict_boxes(engine, head, x)
    return yolo


def load_reid(weights):
    """Replacement for OSNet: a batch of crops in, a batch of embeddings out."""
    engine = load(f"osnet_x1_0_{weights}")
    return lambda crops: torch.cat(
        [engine(c)["embeddings"] for c in crops.split(MAX_PEOPLE)])
