"""Cross-camera tracking on made-up people, with colors standing in for OSNet."""
import numpy as np
import pytest
import torch

import multiview_fusion as mf

DT = 0.2
RED, BLUE, GREEN = (40, 40, 220), (220, 40, 40), (40, 220, 40)       # BGR


class ColorNet(torch.nn.Module):
    def forward(self, x):
        return x.mean(dim=(2, 3))


@pytest.fixture
def fusion(monkeypatch):
    return make_fusion(monkeypatch)


def make_fusion(monkeypatch, floor_area=None):
    monkeypatch.setattr(mf, "osnet_x1_0", lambda _: ColorNet())
    return mf.MultiviewFusion("cpu", floor_area=floor_area)


def seen(cam, person, xy, color):
    """One detection, with a crop that is large and sharp enough to be used."""
    noise = np.random.default_rng(cam * 10 + person).integers(-30, 30, (120, 50, 1))
    crop = np.clip(np.array(color) + noise, 0, 255).astype(np.uint8)
    left = 100 * person
    return {"cam_id": cam, "track_id": person, "bbox": (left, 0, left + 50, 120),
            "crop": crop, "floor": xy}


def walk(fusion, steps, people=(0, 1), start=0, edit=lambda dets: dets):
    """Two people walk back and forth, seen by two cameras a little apart."""
    out = []
    for i in range(start, start + steps):
        dx = 30 * np.sin(i * DT)
        where = {0: ((60 + dx, 60), RED), 1: ((300 - dx, 300), BLUE)}
        dets = [seen(cam, p, (where[p][0][0] + 2 * cam, where[p][0][1]), where[p][1])
                for cam in (0, 1) for p in people]
        out.append(fusion.process_frame(edit(dets), now=i * DT))
    return out


def test_same_person_gets_one_id_in_both_cameras(fusion):
    ids = walk(fusion, 100)[-1]
    assert ids[0, 0] == ids[1, 0] > 0
    assert ids[0, 1] == ids[1, 1] > 0
    assert ids[0, 0] != ids[0, 1]
    assert fusion.public_id_count == 2


@pytest.mark.parametrize("gap", [30, 120])      # recently lost, long gone
def test_returning_person_gets_their_old_id(fusion, gap):
    before = walk(fusion, 100)[-1]
    walk(fusion, gap, people=(0,), start=100)
    assert len(fusion.confirmed_tracks) == 1
    after = walk(fusion, 30, start=100 + gap)[-1]
    assert after == before
    assert fusion.public_id_count == 2


@pytest.mark.parametrize("area, expected", [(None, 3), ((358, 360), 2)])
def test_no_new_id_outside_the_room(monkeypatch, area, expected):
    fusion = make_fusion(monkeypatch, area)
    walk(fusion, 100)
    walk(fusion, 30, start=100,
         edit=lambda dets: [*dets, seen(0, 2, (180, -60), GREEN)])
    assert fusion.public_id_count == expected


@pytest.mark.parametrize("track_id, expected", [
    (1, 2),         # camera 0 is still following person 1: a wrong position
    (5, 3),         # a camera track nobody had before: a new person
])
def test_known_camera_track_is_not_a_new_person(fusion, track_id, expected):
    def hide_feet(dets):
        """Camera 0 sees person 1 far from where camera 1 sees them."""
        jumped = {**seen(0, 1, (300, 60), BLUE), "track_id": track_id}
        return [d for d in dets if (d["cam_id"], d["track_id"]) != (0, 1)] + [jumped]

    walk(fusion, 100)
    walk(fusion, 15, start=100, edit=hide_feet)
    assert fusion.public_id_count == expected


def test_results_are_repeatable(monkeypatch):
    runs = []
    for _ in range(2):
        fusion = make_fusion(monkeypatch)
        runs.append((walk(fusion, 80), [t.position for t in fusion.confirmed_tracks]))
    assert runs[0] == runs[1]


def test_crop_quality():
    good = seen(0, 0, (0, 0), RED)
    ok, _, score = mf.evaluate_crop_quality(good["crop"], good["bbox"], [good["bbox"]])
    assert ok
    flat = np.full_like(good["crop"], 128)
    blurry_ok, reason, blurry_score = mf.evaluate_crop_quality(
        flat, good["bbox"], [good["bbox"]])
    assert not blurry_ok and reason.startswith("blurry")
    assert blurry_score < score
    ok, reason, _ = mf.evaluate_crop_quality(
        good["crop"], good["bbox"], [good["bbox"], (5, 0, 55, 120)])
    assert not ok and reason == "overlap"
