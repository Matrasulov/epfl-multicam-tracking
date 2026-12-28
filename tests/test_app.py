import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("moderngl")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import app as desktop  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "outputs" / "app"
if not (SAVED / "6p_session.json").exists():
    pytest.skip("no processed recording", allow_module_level=True)


@pytest.fixture(scope="module")
def qt():
    return desktop.QApplication.instance() or desktop.QApplication([])


@pytest.fixture
def window(qt, tmp_path):
    shutil.copy(SAVED / "6p_session.json", tmp_path)
    shutil.copytree(SAVED / "6p_gallery", tmp_path / "6p_gallery")
    w = desktop.Window(tmp_path, ROOT / "data")
    yield w
    w.close()


def test_every_id_button_shows_that_persons_photos(window):
    p = window.player
    for gid in p.session.ids:
        p.buttons.button(gid).click()
        assert p.selected == gid
        for view, card in p.cards.items():
            assert card.photo["file"].startswith(f"ID_{gid}/{view}")
            assert card.picture.image is not None
            shown = [b for b in card.findChildren(desktop.QToolButton) if not b.isHidden()]
            assert len(shown) == len(p.gallery[str(gid)][view])


def test_clicking_people_selects_them(window):
    p = window.player
    p.go(2300)
    for gid, person in p.people.items():
        x, y = p.room.project([*person["pos"], 60], p.frame)
        p.twin.clicked.emit(x, y - desktop.TWIN_ROWS.start)
        others = [np.hypot(*(q["pos"] - person["pos"])) for g, q in p.people.items() if g != gid]
        if min(others) > 60:               # nobody close enough to be meant instead
            assert p.selected == gid
    step, _, _ = p.session.moment(2300)
    for cam in range(4):
        boxes = [(b, step["gids"][k]) for k, b in step["boxes"].items()
                 if k[0] == cam and step["gids"][k] > 0]
        box, gid = max(boxes, key=lambda b: b[0][3])
        p.views[cam].clicked.emit((box[0] + box[2]) / 2 * desktop.CAM_W / 360,
                                  (box[3] - 4) * desktop.CAM_H / 288)
        assert p.selected == gid


def test_clicking_an_empty_place_changes_nothing(window):
    p = window.player
    p.select(3)
    p.twin.clicked.emit(5, 5)
    assert p.selected == 3


def test_photo_click_goes_to_its_moment(window):
    p = window.player
    p.select(4)
    card = p.cards["back"]
    card.picture.clicked.emit(1, 1)
    assert p.frame == card.photo["frame"]
    assert 4 in p.people


def test_photo_choice_is_remembered(window):
    p = window.player
    p.select(1)
    p.cards["front"].chosen.emit("front", 2)
    assert p.cards["front"].photo["file"] == "ID_1/front_3.png"
    again = desktop.Player(window.folder, window.data_dir)
    again.select(1)
    assert again.cards["front"].photo["file"] == "ID_1/front_3.png"
    again.close_files()


def test_jumping_shows_the_same_images_as_playing(window):
    v = window.player.videos
    wanted, seen = (0, 7, 301, 640), {}
    for f in range(641):
        images = v.read(f)
        if f in wanted:
            seen[f] = [i.copy() for i in images]
    for f in (640, 7, 301, 0):
        assert all((a == b).all() for a, b in zip(v.read(f), seen[f]))


def test_playing_stops_at_the_end(window):
    p = window.player
    p.go(p.session.frames - 2)
    p.toggle()
    p.started = (p.started[0] - 10, p.started[1])
    p._tick()
    assert not p.playing and p.frame == p.session.frames - 1
    p.go(10 ** 9)
    assert p.frame == p.session.frames - 1


def test_failed_processing_is_reported(qt, tmp_path, monkeypatch):
    w = desktop.Window(tmp_path, ROOT / "data")
    assert w.player is None and w.pages.currentWidget() is w.processing
    monkeypatch.setattr(desktop.sys, "executable", "/usr/bin/false")
    w.processing.button.click()
    end = time.time() + 10
    while w.processing.process is not None and time.time() < end:
        qt.processEvents()
        time.sleep(0.01)
    assert w.processing.title.text() == "Processing failed"
    w.close()


def test_saved_positions_match_the_tracks(window):
    data = json.loads((SAVED / "6p_session.json").read_text())
    p = window.player.session
    k = 500
    for gid, pos in data["steps"][k]["people"].items():
        drawn = p.people(k * p.stride)[int(gid)]["pos"]
        assert np.hypot(*(drawn - pos)) < 12
