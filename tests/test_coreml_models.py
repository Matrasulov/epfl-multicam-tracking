import numpy as np
import pytest
import torch

import coreml_models as cm


class FakeModel:
    def __init__(self, out):
        self.out, self.inputs = out, []

    def predict(self, inputs):
        self.inputs.append(inputs)
        return self.out


def test_detector_gets_the_image_and_shares_its_features():
    out = {"predictions": np.ones((1, 84, 1680), np.float32)}
    out |= {n: np.full((1, 2, 2, 2), i, np.float32) for i, n in enumerate(cm.FEATURES)}
    model, head, seen = FakeModel(out), torch.nn.Identity(), []
    head.register_forward_pre_hook(lambda module, inputs: seen.extend(inputs[0]))
    pixels = np.random.default_rng(0).integers(0, 256, (256, 320, 3), np.uint8)
    x = torch.from_numpy(pixels).permute(2, 0, 1)[None].float() / 255

    boxes = cm.predict_boxes(model, head, x)

    assert np.array_equal(np.asarray(model.inputs[0]["image"]), pixels)
    assert boxes.shape == (1, 84, 1680)
    assert [int(f[0, 0, 0, 0]) for f in seen] == [0, 1, 2]


def test_other_video_sizes_are_refused():
    with pytest.raises(ValueError, match="--backend pytorch"):
        cm.predict_boxes(None, None, torch.zeros(1, 3, 192, 320))


def test_reid_keeps_the_order_of_the_crops(monkeypatch):
    class Mean:
        def predict(self, inputs):
            assert inputs["crop"].shape == (1, 3, 256, 128)
            return {"embedding": inputs["crop"].mean((2, 3))}
    monkeypatch.setattr(cm, "load", lambda name: Mean())
    crops = torch.arange(3.0)[:, None, None, None].expand(3, 3, 256, 128)
    assert cm.load_reid("msmt17")(crops)[:, 0].tolist() == [0, 1, 2]


def test_missing_model_says_how_to_create_it(tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "MODELS_DIR", tmp_path)
    with pytest.raises(SystemExit, match="export_coreml.py"):
        cm.load("yolo11s")
