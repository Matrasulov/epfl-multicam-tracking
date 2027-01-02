import numpy as np
import pytest
import torch

import onnx_models as om


class FakeSession:
    def __init__(self, *outputs):
        self.outputs, self.inputs = outputs, []

    def run(self, names, inputs):
        self.inputs.append(inputs)
        return list(self.outputs)


def test_detector_shares_its_features():
    maps = [np.full((1, 2, 2, 2), i, np.float32) for i in range(3)]
    session = FakeSession(np.ones((1, 84, 5), np.float32), *maps)
    head, seen = torch.nn.Identity(), []
    head.register_forward_pre_hook(lambda module, inputs: seen.extend(inputs[0]))
    x = torch.rand(1, 3, 192, 320)

    assert om.predict_boxes(session, head, x).shape == (1, 84, 5)
    assert np.array_equal(session.inputs[0]["image"], x.numpy())
    assert [int(f[0, 0, 0, 0]) for f in seen] == [0, 1, 2]


def test_reid_sends_all_crops_together(monkeypatch):
    session = FakeSession(np.ones((3, 512), np.float32))
    monkeypatch.setattr(om, "load", lambda name: session)
    assert om.load_reid("msmt17")(torch.zeros(3, 3, 256, 128)).shape == (3, 512)
    assert len(session.inputs) == 1


def test_missing_model_says_how_to_create_it(tmp_path, monkeypatch):
    monkeypatch.setattr(om, "MODELS_DIR", tmp_path)
    with pytest.raises(SystemExit, match="export_onnx.py"):
        om.load("yolo11s")
