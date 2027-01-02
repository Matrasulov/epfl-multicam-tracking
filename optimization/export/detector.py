"""The detector in the form that the export scripts convert."""
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]


class DetectorWithFeatures(torch.nn.Module):
    """YOLO that returns its predictions and the inputs of its last layer."""
    def __init__(self, name, export_format="coreml", dynamic=False):
        super().__init__()
        self.net = YOLO(str(ROOT / "weights" / f"{name}.pt")).model.float().eval()
        self.net.fuse()
        head = self.net.model[-1]
        if head.end2end:
            raise SystemExit(f"{name} has no separate NMS step and is not supported")
        head.export, head.format, head.dynamic = True, export_format, dynamic
        self.features = ()
        head.register_forward_pre_hook(self._keep)

    def _keep(self, module, inputs):
        self.features = tuple(inputs[0])

    def forward(self, x):
        predictions = self.net(x)
        return (predictions, *self.features)
