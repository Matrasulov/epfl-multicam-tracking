from types import SimpleNamespace

import numpy as np
import pytest

from floor_tracker import FloorTrack
from inference_multiview import BEV_H, BEV_W, TILE_H, TITLE_H, BirdsEyeView

AREA = (358.0, 360.0)
# One camera looking at the room from the high-y side.
CAMERA = {0: {"ground": np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])}}


@pytest.fixture
def view():
    return BirdsEyeView(BEV_W, BEV_H, AREA, CAMERA)


def person(x, y, gid=1):
    track = FloorTrack(gid, (x, y), now=0.0)
    track.confirm(gid, now=0.0)
    return track


def room(view, *tracks):
    """The map without the list below it."""
    fusion = SimpleNamespace(confirmed_tracks=list(tracks), public_id_count=len(tracks))
    return view.render(fusion, {})[:view.y1 + 1]


def test_panel_is_as_tall_as_the_camera_tiles(view):
    assert view.height == 2 * (TILE_H + TITLE_H)
    assert view.y1 < view.height and view.x1 < view.width


def test_person_is_drawn_at_the_right_place(view):
    changed = np.argwhere((room(view, person(90, 270)) != room(view)).any(axis=2))
    v, u = changed.mean(axis=0)
    assert (u, v) == pytest.approx(view._project(90, 270), abs=1)


def test_positions_outside_the_room_do_not_change_the_map(view):
    inside = person(100, 100)
    before = room(view, inside)
    after = room(view, inside, person(900, -400, gid=2))
    assert (before == after).all()


def test_camera_label_is_on_the_side_it_looks_from(view):
    u, v = view.cameras[0]
    assert v > view.y1
    assert view.x0 < u < view.x1
