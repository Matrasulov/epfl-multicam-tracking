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


def third_camera(dets):
    return dets + [{**d, "cam_id": 2} for d in dets if d["cam_id"] == 0]


def near_the_other(dets):
    """Camera 1 places person 1 (blue) where person 0 (red) stands."""
    red = next(d for d in dets if d["track_id"] == 0)
    return third_camera([
        {**d, "floor": red["floor"]} if (d["cam_id"], d["track_id"]) == (1, 1) else d
        for d in dets if (d["cam_id"], d["track_id"]) != (1, 0)])


def test_box_in_the_wrong_group_keeps_the_right_label(fusion):
    right = walk(fusion, 100, edit=third_camera)[-1]
    for labels in walk(fusion, 5, start=100, edit=near_the_other):
        assert labels[1, 1] == right[1, 1]
        assert labels[0, 0] == right[0, 0] and labels[0, 1] == right[0, 1]


def test_label_check_does_not_change_the_tracks(monkeypatch):
    positions, mistakes = [], []
    for check in (True, False):
        fusion = make_fusion(monkeypatch)
        if not check:
            monkeypatch.setattr(fusion, "_check_labels", lambda labels, *_: labels)
        right = walk(fusion, 100, edit=third_camera)[-1]
        last = walk(fusion, 5, start=100, edit=near_the_other)[-1]
        mistakes.append(last[1, 1] != right[1, 1])
        positions.append({t.public_global_id: t.position for t in fusion.confirmed_tracks})
    assert positions[0] == positions[1]
    assert mistakes == [False, True]


def test_one_camera_never_shows_an_id_twice(fusion):
    walk(fusion, 100)

    def same_look(dets):
        return [{**d, "crop": dets[0]["crop"]} for d in dets]
    for labels in walk(fusion, 5, start=100, edit=same_look):
        for cam in (0, 1):
            shown = [g for (c, _), g in labels.items() if c == cam and g > 0]
            assert len(shown) == len(set(shown))


def test_id_of_an_unchecked_box_is_not_given_to_another(fusion):
    looks = np.eye(3)
    fusion._looks = {1: (looks[0], 50), 2: (looks[1], 50)}
    boxes = [{"track_id": 1, "feature": looks[1], "crop_is_good": True},      # looks like 2
             {"track_id": 2, "feature": None, "crop_is_good": False}]         # too small
    labels = {(0, 1): 1, (0, 2): 2}
    assert fusion._check_labels(labels, {0: boxes}) == {(0, 1): -1, (0, 2): 2}
    boxes[1].update(feature=looks[0], crop_is_good=True)
    assert fusion._check_labels(labels, {0: boxes}) == {(0, 1): 2, (0, 2): 1}


@pytest.mark.parametrize("problem, advice", [("MPS backend out of memory", True),
                                             ("wrong input shape", False)])
def test_osnet_failure_stops_the_run(fusion, monkeypatch, problem, advice):
    walk(fusion, 3)

    def fail(_):
        raise RuntimeError(problem)
    monkeypatch.setattr(fusion, "osnet", fail)
    with pytest.raises(mf.AppearanceError, match=problem) as error:
        walk(fusion, 1, start=3)
    assert ("Close other programs" in str(error.value)) == advice


def test_very_small_people_are_not_an_osnet_failure(fusion):
    def tiny(dets):
        return [{**d, "crop": d["crop"][:20, :10]} for d in dets]
    walk(fusion, 3, edit=tiny)


def test_known_after_the_same_time_at_any_frame_rate(monkeypatch):
    times = []
    for frames_per_step in (1, 5):
        fusion = make_fusion(monkeypatch)
        for i in range(60 * frames_per_step):
            now = i * DT / frames_per_step
            fusion.process_frame([seen(c, 0, (60 + 10 * now, 60), RED) for c in (0, 1)], now)
            if fusion.confirmed_tracks:
                times.append(now)
                break
    assert times[1] == pytest.approx(times[0], abs=DT)


def test_cluster_radius_does_not_depend_on_the_frame_rate(monkeypatch):
    """Boxes shake a little in every frame; that is not fast walking."""
    radius = []
    for frames_per_step in (1, 5):
        fusion = make_fusion(monkeypatch)
        shake = np.random.default_rng(0)
        for i in range(60 * frames_per_step):
            now = i * DT / frames_per_step
            spot = np.array([60 + 10 * now, 60]) + shake.normal(0, 2, 2)
            fusion.process_frame([seen(0, 0, tuple(spot), RED)], now)
        radius.append(fusion._cluster_radius)
    assert radius[1] == pytest.approx(radius[0], rel=0.6)


def test_cluster_radius_stays_small_in_a_crowd(monkeypatch):
    fusion = make_fusion(monkeypatch, floor_area=(400, 300))
    spots = np.random.default_rng(0)
    for i in range(60):                    # boxes jump all over the room
        fusion.process_frame([seen(c, 0, tuple(spots.uniform(0, 300, 2)), RED)
                              for c in (0, 1)], i * DT)
        assert (fusion._cluster_radius or fusion._max_cluster_radius) <= 60
