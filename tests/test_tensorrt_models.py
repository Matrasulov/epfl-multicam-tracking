import pytest
import torch

import tensorrt_models as tm


def test_detector_shares_its_features():
    out = {f"features_{s}": torch.full((1, 2, 2, 2), float(s)) for s in (8, 16, 32)}
    out["predictions"] = torch.ones(1, 84, 5)
    head, seen = torch.nn.Identity(), []
    head.register_forward_pre_hook(lambda module, inputs: seen.extend(inputs[0]))
    assert tm.predict_boxes(lambda x: out, head, None) is out["predictions"]
    assert [int(f[0, 0, 0, 0]) for f in seen] == [8, 16, 32]


def test_large_groups_are_split_and_stay_in_order(monkeypatch):
    sizes = []

    def engine(crops):
        sizes.append(len(crops))
        return {"embeddings": crops.mean((2, 3))}
    monkeypatch.setattr(tm, "load", lambda name: engine)
    crops = torch.arange(70.0)[:, None, None, None].expand(70, 3, 256, 128)
    assert tm.load_reid("msmt17")(crops)[:, 0].tolist() == list(range(70))
    assert sizes == [32, 32, 6]


def test_missing_engine_says_how_to_create_it(tmp_path, monkeypatch):
    monkeypatch.setattr(tm, "MODELS_DIR", tmp_path)
    with pytest.raises(SystemExit, match="export_tensorrt.py"):
        tm.load("yolo11s")
