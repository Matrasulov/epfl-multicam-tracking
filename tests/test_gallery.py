from types import SimpleNamespace

import numpy as np
import pytest

from calibration import load_calibration
from gallery import GalleryBuilder, camera_position, covered_share, view_scores

# Camera at (100, 300) on the floor, 120 high, looking down towards low y.
CAMERA = np.array([100.0, 300.0])


def homography(focal=330.0, tilt=0.5):
    down, ahead = np.sin(tilt), np.cos(tilt)
    r = np.array([[1, 0, 0], [0, down, -ahead], [0, -ahead, -down]])
    center = np.array([*CAMERA, 120.0])
    k = np.array([[focal, 0, 180], [0, focal, 144], [0, 0, 1]])
    return np.linalg.inv(k @ np.c_[r[:, 0], r[:, 1], -r @ center])


def walk(direction, steps=12, label=1, feature=(1.0, 0.0)):
    b = GalleryBuilder({0: {"ground": homography()}}, 0.2)
    frame = np.random.default_rng(0).integers(0, 255, (288, 360, 3), np.uint8)
    for k in range(steps):
        pos = np.array([100.0, 120.0]) + np.array(direction) * 8.0 * k
        det = {"cam_id": 0, "track_id": 1, "bbox": (150, 50, 210, 230),
               "feature": np.array(feature)}
        b.add([frame], [det], {(0, 1): label},
              [SimpleNamespace(public_global_id=1, position=pos)], k * 5)
    return b


def test_camera_position_from_homography():
    assert camera_position(homography()) == pytest.approx(CAMERA, abs=2)


@pytest.mark.parametrize("direction, view", [((0, 1), "front"), ((0, -1), "back")])
def test_view_follows_walking_direction(direction, view):
    best = walk(direction).result()[1]
    assert [v for v, p in best.items() if p] == [view]


def test_person_standing_still_gives_no_photo():
    assert not any(walk((0, 0)).result()[1].values())


def test_boxes_without_an_id_are_ignored():
    assert not walk((0, 1), label=-1).photos


def test_only_closer_people_cover_someone():
    box = (0, 0, 100, 200)
    assert covered_share(box, [(50, 50, 150, 250)]) == pytest.approx(0.375)
    assert covered_share(box, [(50, 0, 150, 150)]) == 0


def test_photo_that_looks_like_someone_else_is_rejected():
    b = walk((0, 1))
    for p in b.photos[1]:
        p["feature"] = np.array([1.0, 0.0])
    b.photos[1][5]["feature"] = np.array([0.0, 1.0])
    b.photos[1][5]["sharp"] = 1e6
    assert b.result()[1]["front"]["likeness"] == pytest.approx(1)


def test_real_calibration_gives_four_corners():
    path = __import__("pathlib").Path("data/calibration_6p.txt")
    if not path.exists():
        pytest.skip("dataset not downloaded")
    places = {c: camera_position(m["ground"]) for c, m in load_calibration(str(path)).items()}
    middle = np.mean(list(places.values()), axis=0)
    assert len({tuple(p > middle) for p in places.values()}) == 4


def pose(nose, eyes, ears, shoulders, seen=(1, 1, 1, 1, 1, 1, 1)):
    """Keypoints of a 200-pixel person; eyes, ears, shoulders are (left, right)."""
    k = np.zeros((17, 3))
    k[:7, :2] = [nose, *eyes, *ears, *shoulders]
    k[:7, 2] = seen
    k[15:17] = [[110, 220, 1], [90, 220, 1]]
    return k


SHOULDERS = ((125, 60), (75, 60))
FACE = pose((100, 28), ((105, 22), (95, 22)), ((112, 23), (88, 23)), SHOULDERS)


def test_pose_shows_the_view():
    turned_away = pose((100, 28), ((0, 0),) * 2, ((90, 23), (110, 23)),
                       SHOULDERS[::-1], (0.02, 0.02, 0.02, 1, 1, 1, 1))
    profile = pose((120, 28), ((115, 22), (114, 22)), ((0, 0), (100, 23)),
                   ((102, 60), (98, 60)), (1, 0.5, 1, 0.05, 1, 1, 1))
    for keypoints, view in ((FACE, "front"), (turned_away, "back"), (profile, "side")):
        scores = view_scores(keypoints)
        assert max(scores, key=scores.get) == view
        assert scores[view] > 0.8


def test_looking_aside_or_down_is_a_worse_front():
    aside = pose((94, 28), ((105, 22), (95, 22)), ((112, 23), (88, 23)), SHOULDERS)
    down = pose((100, 35), ((105, 32), (95, 32)), ((112, 20), (88, 20)), SHOULDERS)
    best = view_scores(FACE)["front"]
    assert view_scores(aside)["front"] < 0.3 * best
    assert view_scores(down)["front"] < 0.8 * best


def test_front_photo_must_show_the_face():
    b = walk((0, 1))
    chosen = b.photos[1][6]["crop"]
    hidden = FACE.copy()
    hidden[:3, 2] = 0.1
    best = b.result(lambda crops: [FACE if c is chosen else hidden for c in crops])[1]
    assert best["front"]["crop"] is chosen
    assert b.result(lambda crops: [hidden] * len(crops))[1]["front"] is None
