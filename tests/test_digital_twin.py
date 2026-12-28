import cv2
import numpy as np
import pytest

from digital_twin import ASSETS_DIR, Motion, figure

AREA = (358.0, 360.0)


@pytest.fixture
def motion():
    return Motion(AREA, fps=25, stride=5)


def test_impossible_positions_are_replaced(motion):
    assert motion.clean({5: (100, 100)}, 0) == {5: (100, 100)}
    assert motion.clean({5: (-466, 90)}, 1) == {5: (100, 100)}      # outside
    assert motion.clean({5: (300, 300)}, 2) == {5: (100, 100)}      # too fast
    assert motion.clean({5: (110, 100)}, 3) == {5: (110, 100)}


def test_person_first_seen_outside_is_not_drawn(motion):
    assert motion.clean({1: (-50, 90)}, 0) == {}


def test_real_move_is_accepted_after_a_while(motion):
    motion.clean({1: (50, 50)}, 0)
    shown = [motion.clean({1: (250, 250)}, k)[1] for k in range(1, 9)]
    assert shown[0] == (50, 50) and shown[-1] == (250, 250)


def test_movement_is_smooth_and_faces_forward(motion):
    steps = [{1: (100 + 8 * k, 200)} for k in range(20)]
    seen = [motion.advance(steps, k, i / 5)[1] for k in range(3, 15) for i in range(5)]
    xs = np.array([p["pos"][0] for p in seen])
    assert np.diff(xs) == pytest.approx(8 / 5)
    assert seen[-1]["heading"] == pytest.approx(0, abs=0.01)
    assert seen[-1]["speed"] == pytest.approx(40, abs=1)


def test_heading_is_kept_when_standing_still(motion):
    steps = [{1: (100, 100 + 8 * min(k, 8))} for k in range(30)]
    for k in range(25):
        person = motion.advance(steps, k, 0.0)[1]
    assert person["heading"] == pytest.approx(np.pi / 2, abs=0.05)


def test_figure_stands_at_its_position(motion):
    person = {"pos": np.array([120.0, 80.0]), "heading": 0.7, "speed": 0.0,
              "phase": 0.0}
    points = figure(person, (54, 162, 235))[:, :3]
    middle = (points.min(axis=0) + points.max(axis=0)) / 2
    assert middle[:2] == pytest.approx([120, 80], abs=4)
    assert points[:, 2].min() == pytest.approx(0, abs=1)
    assert 85 < points[:, 2].max() < 97


def test_room_covers_the_tracked_floor():
    with np.load(ASSETS_DIR / "room_6p.npz") as room:
        x0, y0, x1, y1 = room["floor_box"]
        floor = cv2.imdecode(room["floor"], cv2.IMREAD_UNCHANGED)
    assert x0 <= 0 and y0 <= 0 and x1 >= AREA[0] and y1 >= AREA[1]
    assert floor.shape[2] == 4
