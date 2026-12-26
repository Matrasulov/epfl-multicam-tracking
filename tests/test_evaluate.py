import sys

import pytest

import evaluate as ev

GT = {f: {0: (50.0, 50.0), 1: (200.0, 200.0)} for f in range(0, 100, 25)}


def tracks_like(gt, ids):
    """Perfect positions; ids(frame, person) gives the ID, or None to miss."""
    return {f: {ids(f, p): xy for p, xy in people.items() if ids(f, p)}
            for f, people in gt.items()}


def test_perfect_tracks():
    s = ev.evaluate(GT, tracks_like(GT, lambda f, p: p + 1), 30)
    assert (s["IDF1"], s["MOTA"], s["ID switches"], s["IDs"]) == (1, 1, 0, 2)


def test_id_switch():
    # Person 0 changes from ID 1 to ID 9 halfway.
    s = ev.evaluate(GT, tracks_like(
        GT, lambda f, p: 2 if p else (1 if f < 50 else 9)), 30)
    assert s["ID switches"] == 1
    assert s["MOTA"] == pytest.approx(1 - 1 / 8)
    assert s["IDF1"] == pytest.approx(6 / 8)


def test_missed_person_and_false_person():
    tracks = tracks_like(GT, lambda f, p: 1 if p == 0 else None)
    tracks[0][7] = (300.0, 20.0)
    s = ev.evaluate(GT, tracks, 30)
    assert (s["FN"], s["FP"]) == (4, 1)
    assert s["Recall"] == 0.5
    assert s["Precision"] == pytest.approx(4 / 5)


def test_match_distance_limit():
    gt = {0: {0: (50.0, 50.0)}}
    tracks = {0: {1: (75.0, 50.0)}}
    assert ev.evaluate(gt, tracks, 30)["Recall"] == 1
    assert ev.evaluate(gt, tracks, 20)["Recall"] == 0


def test_ground_truth_gaps(tmp_path):
    # Person 1: absent, in cell 0, missing label, in cell 3. Frame 2 is unusable.
    path = tmp_path / "gt.txt"
    path.write_text("4 2 2 2 1 0 3\n0 -1\n1 0\n2 -1\n-2 3\n")
    gt = ev.load_gt(path)
    assert sorted(gt) == [0, 1, 3]
    assert sorted(gt[0]) == [0]
    assert sorted(gt[3]) == [1]                  # person 0 is outside the area
    assert gt[1][1] == (358 / 4, 360 / 4)


def test_predictions_outside_the_area_are_ignored(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("frame,id,x,y\n0,1,50,50\n0,2,429,32\n25,1,50,50\n")
    tracks, last = ev.load_tracks(path)
    assert list(tracks[0]) == [1]
    assert last == 25


@pytest.mark.parametrize("x, last, ok", [
    (50, 75, True),
    (300, 75, False),       # wrong positions
    (50, 25, False),        # run stopped early
])
def test_min_idf1(tmp_path, monkeypatch, x, last, ok):
    tracks = tmp_path / "t.csv"
    tracks.write_text("frame,id,x,y\n" + "".join(
        f"{f},1,{x},50\n" for f in range(0, last + 1, 25)))
    monkeypatch.setattr(ev, "load_gt", lambda _: {
        f: {0: (50.0, 50.0)} for f in range(0, 100, 25)})
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py", "--tracks", str(tracks), "--min-idf1", "0.9"])
    if ok:
        ev.main()
    else:
        with pytest.raises(SystemExit) as stop:
            ev.main()
        assert stop.value.code not in (None, 0)
