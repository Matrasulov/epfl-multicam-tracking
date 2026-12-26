import torch

import osnet


def test_loading_removes_negligible_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(osnet, "WEIGHTS_DIR", tmp_path)
    build = {"blocks": [osnet.OSBlock] * 3, "layers": [1, 1, 1],
             "channels": [16, 16, 16, 16]}
    saved = osnet.OSNet(10, **build).state_dict()
    weights = saved["conv1.conv.weight"]
    weights[0], weights[1] = 1e-39, 0.5
    torch.save({"module." + k: v for k, v in saved.items()},
               tmp_path / "osnet_x1_0_test.pth")

    model = osnet.OSNet(5, **build)
    osnet.load_pretrained(model, "test")
    loaded = model.conv1.conv.weight
    assert (loaded[0] == 0).all()
    assert (loaded[1] == 0.5).all()
    assert torch.equal(loaded[2:], weights[2:])
