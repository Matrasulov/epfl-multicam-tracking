"""
Desktop app: play a tracked recording next to its digital twin, pick a person
and see that person's front, side and back photos.

    python3 app.py                 opens the last processed recording
    python3 app.py --process       processes the recording again first
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QProcess, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QMainWindow, QProgressBar, QPushButton, QSizePolicy, QStackedWidget, QToolButton,
    QVBoxLayout, QWidget)

from calibration import FLOOR_AREA
from digital_twin import (
    ASSETS_DIR, CAM_H, CAM_W, FIGURE_HEIGHT, TWIN_W, RoomRenderer, boxes_between,
    draw_camera, draw_names)
from session import Session

ROOT = Path(__file__).resolve().parent
SEQUENCE = "6p"                            # the recording that has a 3-D room
CAMERAS = 4
TWIN_ROWS = slice(120, 800)                # the part of the 3-D picture with the room
CARD_COLOR = (42, 38, 38)                  # BGR of #26262a
VIEWS = ("front", "side", "back")
TRACK_COLORS = [
    (54, 162, 235), (255, 99, 132), (75, 192, 192), (255, 206, 86), (153, 102, 255),
    (80, 175, 60), (83, 102, 255), (255, 99, 255), (255, 159, 64), (235, 54, 54)]

STYLE = """
* { font-size: 13px; color: #e8e8ec; }
QMainWindow, QWidget#page { background: #1c1c1e; }
QFrame#card { background: #26262a; border-radius: 10px; }
QLabel#title { font-size: 15px; font-weight: 600; }
QLabel#name { font-size: 22px; font-weight: 700; }
QLabel#muted { color: #a0a0a8; }
QPushButton, QToolButton, QComboBox {
  background: #34343a; border: 1px solid #44444c; border-radius: 7px; padding: 6px 12px; }
QPushButton:hover, QToolButton:hover { background: #40404a; }
QPushButton:disabled { color: #6c6c74; }
QProgressBar { background: #34343a; border: none; border-radius: 6px; height: 12px; }
QProgressBar::chunk { background: #5b8def; border-radius: 6px; }
"""


def color_for(gid):
    """The person's color as BGR, the same as in the videos."""
    return TRACK_COLORS[int(gid) % len(TRACK_COLORS)]


def css(gid):
    b, g, r = color_for(gid)
    return f"rgb({r},{g},{b})"


def clock(frame, fps):
    seconds = int(frame / fps)
    return f"{seconds // 60}:{seconds % 60:02d}"


def to_image(bgr):
    bgr = np.ascontiguousarray(bgr)
    h, w = bgr.shape[:2]
    return QImage(bgr.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy()


# ── WIDGETS ───────────────────────────────────────────────────────────────────
class Picture(QWidget):
    """Shows an image as large as fits; reports clicks in image coordinates."""
    clicked = Signal(float, float)

    def __init__(self, hint=QSize(300, 240)):
        super().__init__()
        self.image, self.hint = None, hint
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(80, 80)

    def sizeHint(self):
        return self.hint

    def show_image(self, bgr):
        self.image = to_image(bgr)
        self.update()

    def area(self):
        w, h = self.image.width(), self.image.height()
        s = min(self.width() / w, self.height() / h)
        return QRectF((self.width() - w * s) / 2, (self.height() - h * s) / 2, w * s, h * s)

    def paintEvent(self, _):
        if self.image is not None:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(self.area(), self.image)

    def mousePressEvent(self, event):
        if self.image is None:
            return
        area, p = self.area(), event.position()
        if area.contains(p):
            self.clicked.emit((p.x() - area.x()) / area.width() * self.image.width(),
                              (p.y() - area.y()) / area.height() * self.image.height())


class Timeline(QWidget):
    """Click or drag to move in time. Shows when the selected person is there."""
    moved = Signal(int)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(30)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.frames, self.frame, self.span, self.marks, self.color = 1, 0, None, [], None

    def x_of(self, frame):
        return 8 + (self.width() - 16) * frame / max(1, self.frames - 1)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        y = self.height() / 2
        p.setBrush(QColor("#3c3c44"))
        p.drawRoundedRect(QRectF(8, y - 3, self.width() - 16, 6), 3, 3)
        if self.span:
            a, b = map(self.x_of, self.span)
            p.setBrush(self.color)
            p.drawRoundedRect(QRectF(a, y - 3, b - a, 6), 3, 3)
        p.setPen(QPen(QColor("#ffffff"), 2))
        for frame in self.marks:           # moments of the shown photos
            p.drawLine(int(self.x_of(frame)), int(y - 9), int(self.x_of(frame)), int(y + 9))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(QRectF(self.x_of(self.frame) - 7, y - 7, 14, 14))

    def _go(self, event):
        part = (event.position().x() - 8) / max(1, self.width() - 16)
        self.moved.emit(int(np.clip(part, 0, 1) * (self.frames - 1)))

    def mousePressEvent(self, event):
        self._go(event)

    def mouseMoveEvent(self, event):
        self._go(event)


class PhotoCard(QWidget):
    """One view of a person: the chosen photo and small ones to choose from."""
    jump = Signal(int)
    chosen = Signal(str, int)

    def __init__(self, view):
        super().__init__()
        self.view = view
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(5)
        title = QLabel(view.capitalize())
        title.setObjectName("title")
        title.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.picture = Picture(QSize(150, 260))
        self.picture.setToolTip("Click to go to this moment in the video")
        self.picture.setCursor(Qt.CursorShape.PointingHandCursor)
        self.picture.clicked.connect(lambda *_: self.photo and self.jump.emit(self.photo["frame"]))
        self.note = QLabel()
        self.note.setObjectName("muted")
        self.note.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.small = QHBoxLayout()
        self.small.setSpacing(3)
        box.addWidget(title)
        box.addWidget(self.picture, 1)
        box.addWidget(self.note)
        box.addLayout(self.small)
        self.photo = None

    def show_photos(self, photos, choice, folder, fps):
        while self.small.count():
            old = self.small.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        self.photo = photos[choice] if photos else None
        self.picture.image = None
        if self.photo:
            self.picture.show_image(cv2.imread(str(folder / self.photo["file"])))
            self.note.setText(f"Camera {self.photo['camera']}, {clock(self.photo['frame'], fps)}")
        else:
            self.note.setText("Not seen clearly")
        self.picture.update()
        for n, photo in enumerate(photos if len(photos) > 1 else []):
            button = QToolButton()
            button.setFixedSize(25, 52)
            button.setIconSize(QSize(21, 46))
            button.setIcon(QPixmap(str(folder / photo["file"])))
            button.setToolTip(f"Use photo {n + 1}")
            edge = "#ffffff" if n == choice else "#44444c"
            button.setStyleSheet(f"padding:1px; border:2px solid {edge}; border-radius:4px;")
            button.clicked.connect(lambda _=False, n=n: self.chosen.emit(self.view, n))
            self.small.addWidget(button)


# ── PLAYER ────────────────────────────────────────────────────────────────────
class Videos:
    """The four camera files, read one after another or from any frame."""
    def __init__(self, paths):
        self.caps = [cv2.VideoCapture(str(p)) for p in paths]
        for cap, path in zip(self.caps, paths):
            if not cap.isOpened():
                raise FileNotFoundError(f"Cannot open {path}")
        self.next, self.images = 0, None

    def read(self, frame):
        if self.images is not None and frame == self.next - 1:
            return self.images
        if not 0 <= frame - self.next <= 12:
            for cap in self.caps:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            self.next = frame
        while self.next < frame:
            for cap in self.caps:
                cap.grab()
            self.next += 1
        read = [cap.read() for cap in self.caps]
        self.next += 1
        if all(ok for ok, _ in read):
            self.images = [image for _, image in read]
        return self.images

    def close(self):
        for cap in self.caps:
            cap.release()


class Player(QWidget):
    def __init__(self, folder, data_dir):
        super().__init__()
        self.setObjectName("page")
        self.session = Session(folder / f"{SEQUENCE}_session.json", FLOOR_AREA)
        self.photo_dir = folder / f"{SEQUENCE}_gallery"
        self.gallery = json.loads((self.photo_dir / "gallery.json").read_text())
        self.choice_file = self.photo_dir / "choices.json"
        self.choices = (json.loads(self.choice_file.read_text())
                        if self.choice_file.exists() else {})
        self.videos = Videos([data_dir / f"{SEQUENCE}-c{c}.avi" for c in range(CAMERAS)])
        self.room = RoomRenderer(ASSETS_DIR / f"room_{SEQUENCE}.npz", CARD_COLOR)
        self.frame, self.selected, self.playing, self.speed = 0, None, False, 1.0
        self.started = (0.0, 0)
        self._build()
        self.timer = QTimer(self, interval=15)
        self.timer.timeout.connect(self._tick)
        self.select(self.session.ids[0] if self.session.ids else None)
        self.go(0)

    # layout
    def _build(self):
        cameras = QGridLayout()
        cameras.setSpacing(6)
        self.views = []
        for c in range(CAMERAS):
            card, box = self._card(4)
            title = QLabel(f"Camera {c}")
            title.setObjectName("title")
            view = Picture(QSize(CAM_W, CAM_H))
            view.clicked.connect(lambda x, y, c=c: self._pick_in_camera(c, x, y))
            box.addWidget(title)
            box.addWidget(view, 1)
            self.views.append(view)
            cameras.addWidget(card, c // 2, c % 2)

        twin_card, box = self._card(6)
        title = QLabel("Digital twin")
        title.setObjectName("title")
        self.status = QLabel()
        self.status.setObjectName("muted")
        row = QHBoxLayout()
        row.addWidget(title)
        row.addStretch()
        row.addWidget(self.status)
        self.twin = Picture(QSize(TWIN_W, 680))
        self.twin.clicked.connect(self._pick_in_twin)
        box.addLayout(row)
        box.addWidget(self.twin, 1)

        person_card, box = self._card(10)
        self.name, self.seen = QLabel(), QLabel()
        self.name.setObjectName("name")
        self.seen.setObjectName("muted")
        row = QHBoxLayout()
        row.addWidget(self.name)
        row.addStretch()
        row.addWidget(self.seen)
        box.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.cards = {}
        for view in VIEWS:
            card = self.cards[view] = PhotoCard(view)
            card.jump.connect(self._jump)
            card.chosen.connect(self._choose)
            row.addWidget(card, 1)
        box.addLayout(row, 1)

        right = QVBoxLayout()
        right.setSpacing(6)
        right.addWidget(twin_card, 11)
        right.addWidget(person_card, 10)
        top = QHBoxLayout()
        top.setSpacing(6)
        left_side, right_side = QWidget(), QWidget()
        left_side.setLayout(cameras)
        right_side.setLayout(right)
        for side, share in ((left_side, 65), (right_side, 35)):
            side.layout().setContentsMargins(0, 0, 0, 0)
            policy = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
            policy.setHorizontalStretch(share)
            side.setSizePolicy(policy)
            top.addWidget(side)

        page = QVBoxLayout(self)
        page.setContentsMargins(8, 8, 8, 8)
        page.setSpacing(6)
        page.addLayout(top, 1)
        page.addWidget(self._controls())

    @staticmethod
    def _card(margin):
        card = QFrame()
        card.setObjectName("card")
        box = QVBoxLayout(card)
        box.setContentsMargins(margin + 2, margin, margin + 2, margin + 2)
        box.setSpacing(4)
        return card, box

    def _controls(self):
        card, box = self._card(6)
        row = QHBoxLayout()
        self.play_button = QPushButton("Play")
        self.play_button.setFixedWidth(76)
        self.play_button.clicked.connect(self.toggle)
        self.time = QLabel()
        self.time.setFixedWidth(88)
        self.timeline = Timeline()
        self.timeline.frames = self.session.frames
        self.timeline.moved.connect(self.go)
        speed = QComboBox()
        for value in (0.5, 1.0, 2.0):
            speed.addItem(f"{value:g}x", value)
        speed.setCurrentIndex(1)
        speed.currentIndexChanged.connect(lambda _: self._set_speed(speed.currentData()))
        row.addWidget(self.play_button)
        row.addWidget(self.time)
        row.addWidget(self.timeline, 1)
        row.addWidget(speed)
        row.addSpacing(10)
        self.buttons = QButtonGroup(self)
        for gid in self.session.ids:
            button = QPushButton(f"ID {gid}")
            button.setCheckable(True)
            button.setStyleSheet(
                f"QPushButton {{ border: 2px solid {css(gid)}; font-weight: 600; }}"
                f"QPushButton:checked {{ background: {css(gid)}; color: #101012; }}")
            button.clicked.connect(lambda _=False, g=gid: self.select(g))
            self.buttons.addButton(button, gid)
            row.addWidget(button)
        self.again = QPushButton("Process again")
        row.addSpacing(10)
        row.addWidget(self.again)
        box.addLayout(row)
        return card

    # playing
    def toggle(self):
        if self.playing:
            self.pause()
        else:
            if self.frame >= self.session.frames - 1:
                self.go(0)
            self.playing = True
            self.started = (time.perf_counter(), self.frame)
            self.play_button.setText("Pause")
            self.timer.start()

    def pause(self):
        self.playing = False
        self.play_button.setText("Play")
        self.timer.stop()

    def _set_speed(self, speed):
        self.speed = speed
        self.started = (time.perf_counter(), self.frame)

    def _tick(self):
        passed = time.perf_counter() - self.started[0]
        frame = self.started[1] + int(passed * self.session.fps * self.speed)
        if frame >= self.session.frames - 1:
            self._draw(self.session.frames - 1)
            self.pause()
        elif frame != self.frame:
            self._draw(frame)

    def go(self, frame):
        """Move to a frame; keeps playing from there if it was playing."""
        self._draw(int(np.clip(frame, 0, self.session.frames - 1)))
        self.started = (time.perf_counter(), self.frame)

    def _draw(self, frame):
        self.frame = frame
        step, later, part = self.session.moment(frame)
        for c, image in enumerate(self.videos.read(frame)):
            self.views[c].show_image(
                draw_camera(image, c, step, later, part, color_for, self.selected))
        self.people = self.session.people(frame)
        picture, names = self.room.draw(self.people, color_for, frame, self.selected)
        draw_names(picture, names, color_for)
        self.twin.show_image(picture[TWIN_ROWS])
        self.timeline.frame = frame
        self.timeline.update()
        end = self.session.frames - 1
        self.time.setText(f"{clock(frame, self.session.fps)} / {clock(end, self.session.fps)}")
        self.status.setText(f"In the room: {len(self.people)}    IDs so far: {step['total']}")
        self._draw_seen()

    # selecting
    def select(self, gid):
        if gid not in self.session.ids:
            return
        self.selected = gid
        self.buttons.button(gid).setChecked(True)
        self.name.setText(f"ID {gid}")
        self.name.setStyleSheet(f"color: {css(gid)};")
        self._show_photos()
        self._draw(self.frame)

    def _show_photos(self):
        photos = self.gallery.get(str(self.selected), {})
        chosen = self.choices.get(str(self.selected), {})
        for view, card in self.cards.items():
            found = photos.get(view, [])
            n = chosen.get(view, 0)
            card.show_photos(found, n if n < len(found) else 0, self.photo_dir, self.session.fps)
        self.timeline.span = self.session.present(self.selected)
        b, g, r = color_for(self.selected)
        self.timeline.color = QColor(r, g, b)
        self.timeline.marks = [c.photo["frame"] for c in self.cards.values() if c.photo]
        self.timeline.update()

    def _draw_seen(self):
        if self.selected is None:
            return
        if self.selected not in self.people:
            first, _ = self.session.present(self.selected)
            text = (f"Enters at {clock(first, self.session.fps)}" if self.frame < first
                    else "Not in the room")
        else:
            cams = self.session.seen_by(self.selected, self.frame)
            text = ("Seen by " + ", ".join(f"C{c}" for c in cams) if cams
                    else "No camera sees this person; position estimated")
        self.seen.setText(text)

    def _choose(self, view, n):
        self.choices.setdefault(str(self.selected), {})[view] = n
        self.choice_file.write_text(json.dumps(self.choices, indent=2))
        self._show_photos()

    def _jump(self, frame):
        self.pause()
        self.go(frame)

    def _pick_in_camera(self, cam, x, y):
        step, later, part = self.session.moment(self.frame)
        x, y = x * 360 / CAM_W, y * 288 / CAM_H
        hits = [(b[3], gid) for _, b, gid in boxes_between(step, later, cam, part)
                if gid and b[0] <= x <= b[2] and b[1] <= y <= b[3]]
        if hits:                           # the lowest feet belong to the closest person
            self.select(max(hits)[1])

    def _pick_in_twin(self, x, y):
        y += TWIN_ROWS.start
        best = None
        for gid, p in self.people.items():
            feet, head = (np.array(self.room.project([*p["pos"], z], self.frame))
                          for z in (0, FIGURE_HEIGHT))
            along = np.clip((np.array([x, y]) - feet) @ (head - feet)
                            / ((head - feet) @ (head - feet)), 0, 1.25)
            off = np.linalg.norm(feet + along * (head - feet) - [x, y])
            if off < 28 and (best is None or off < best[0]):
                best = off, gid
        if best:
            self.select(best[1])

    def close_files(self):
        self.pause()
        self.videos.close()


# ── PROCESSING ────────────────────────────────────────────────────────────────
class Processing(QWidget):
    """Runs the normal inference as a separate program and shows its progress."""
    finished = Signal()
    cancelled = Signal()

    def __init__(self, folder):
        super().__init__()
        self.setObjectName("page")
        self.folder, self.process, self.log = folder, None, ""
        box = QVBoxLayout(self)
        box.addStretch()
        self.title = QLabel("This recording has not been processed yet")
        self.title.setObjectName("name")
        self.text = QLabel("Tracking and choosing the photos takes a few minutes.")
        self.text.setObjectName("muted")
        self.text.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setFixedWidth(460)
        self.bar.setTextVisible(False)
        self.button = QPushButton("Process video")
        self.button.clicked.connect(self.start)
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(self._cancel)
        for w in (self.title, self.text, self.bar, self.button, self.cancel):
            box.addWidget(w, 0, Qt.AlignmentFlag.AlignHCenter)
            box.addSpacing(10)
        box.addStretch()
        self.bar.hide()
        self.cancel.hide()

    def start(self):
        if self.process is not None:
            return
        self.title.setText("Processing the recording")
        self.text.setText("Loading the models")
        self.button.hide()
        self.cancel.show()
        self.bar.setRange(0, 0)
        self.bar.show()
        self.log = ""
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.setWorkingDirectory(str(ROOT))
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.finished.connect(self._done)
        self.process.errorOccurred.connect(self._failed)
        self.process.start(sys.executable, [
            "-u", str(ROOT / "inference_multiview.py"), "--sequence", SEQUENCE,
            "--no-display", "--session", "--output-dir", str(self.folder)])

    def _read(self):
        if self.process is None:           # cancelled while output was arriving
            return
        self.log += bytes(self.process.readAllStandardOutput()).decode(errors="replace")
        steps = re.findall(r"\[Progress\] frame (\d+) of (\d+)", self.log)
        if "[Gallery]" in self.log:
            self.bar.setRange(0, 0)
            self.text.setText("Choosing the best photos")
        elif steps:
            done, total = map(int, steps[-1])
            self.bar.setRange(0, total)
            self.bar.setValue(done)
            self.text.setText(f"Tracking people: {100 * done // total}%")

    def _failed(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._done(1)

    def _done(self, code, *_):
        if self.process is None:
            return
        self.process = None
        self._ready()
        if code == 0:
            self.finished.emit()
        else:
            self.title.setText("Processing failed")
            self.text.setText("\n".join(self.log.strip().splitlines()[-6:]))
            self.button.setText("Try again")

    def _ready(self):
        self.bar.hide()
        self.cancel.hide()
        self.button.show()

    def _cancel(self):
        self.stop()
        self._ready()
        self.title.setText("Processing was cancelled")
        self.text.setText("")
        self.cancelled.emit()

    def stop(self):
        if self.process is not None:
            process, self.process = self.process, None
            process.kill()
            process.waitForFinished(3000)


class Window(QMainWindow):
    def __init__(self, folder, data_dir, process=False):
        super().__init__()
        self.setWindowTitle("Multi-camera tracking")
        self.folder, self.data_dir, self.player = folder, data_dir, None
        self.pages = QStackedWidget()
        self.setCentralWidget(self.pages)
        self.processing = Processing(folder)
        self.processing.finished.connect(self.open)
        self.processing.cancelled.connect(self._open_saved)
        self.pages.addWidget(self.processing)
        if process:
            self.processing.start()
        else:
            self._open_saved()
        for key, action in ((Qt.Key.Key_Space, lambda p: p.toggle()),
                            (Qt.Key.Key_Left, lambda p: p.go(p.frame - 25)),
                            (Qt.Key.Key_Right, lambda p: p.go(p.frame + 25))):
            QShortcut(QKeySequence(key), self, lambda a=action: self.player and a(self.player))

    def _open_saved(self):
        if (self.folder / f"{SEQUENCE}_session.json").exists():
            self.open()

    def open(self):
        try:
            self.player = Player(self.folder, self.data_dir)
        except (OSError, ValueError, KeyError) as e:
            self.processing.text.setText(str(e))
            return
        self.player.again.clicked.connect(self._again)
        self.pages.addWidget(self.player)
        self.pages.setCurrentWidget(self.player)

    def _again(self):
        player, self.player = self.player, None
        player.close_files()
        self.pages.setCurrentWidget(self.processing)
        self.pages.removeWidget(player)
        player.deleteLater()
        self.processing.start()

    def closeEvent(self, event):
        self.processing.stop()
        if self.player:
            self.player.close_files()
        event.accept()


def main():
    ap = argparse.ArgumentParser(description="Multi-camera tracking app")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "app",
                    help="where the processed recording is kept")
    ap.add_argument("--process", action="store_true", help="process the recording again")
    args = ap.parse_args()
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = Window(args.output_dir.resolve(), ROOT / "data", args.process)
    window.resize(1440, 860)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
