"""
Multi-camera person tracking on EPFL's synchronized Laboratory sequences.

All cameras are read in lockstep and the tracker uses video time, not the
computer's clock, so results do not depend on how fast the machine is.
Writes an annotated video and a CSV of floor positions for evaluate.py.
"""
from __future__ import annotations

import argparse
import csv
import time
import warnings
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import gallery
import coreml_models
import onnx_models
import session
import tensorrt_models
from calibration import FLOOR_AREA, load_calibration, project_foot, project_point
from multiview_fusion import AppearanceError, MultiviewFusion

warnings.filterwarnings("ignore", category=UserWarning)

# ── CONFIG ────────────────────────────────────────────────────────────────────
ROOT             = Path(__file__).resolve().parent
DATA_DIR         = ROOT / "data"
WEIGHTS_DIR      = ROOT / "weights"
OUTPUT_DIR       = ROOT / "outputs"
CONF             = 0.25
IOU              = 0.50
IMGSZ            = 320
TRACKER          = str(ROOT / "botsort.yaml")

NUM_CAMERAS   = 4
OUTPUT_FOURCC = "mp4v"

TILE_W, TILE_H, TITLE_H = 480, 360, 28
BEV_W, BEV_H = 480, 2 * (TILE_H + TITLE_H)
PERSON_CLASS_ID = 0


def resolve_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


DEVICE = resolve_device()

TRACK_COLORS = [
    (54, 162, 235), (255, 99, 132), (75, 192, 192),
    (255, 206, 86), (153, 102, 255), (80, 175, 60),
    (83, 102, 255), (255, 99, 255), (255, 159, 64),
    (235, 54, 54),
]


def color_for(gid):
    return TRACK_COLORS[int(gid) % len(TRACK_COLORS)]


# ── CAMERA STATE ──────────────────────────────────────────────────────────────
class CameraState:
    def __init__(self, cam_id, source):
        self.cam_id = cam_id
        self.label = f"Camera {cam_id}"
        self.cap = cv2.VideoCapture(str(source))
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open video: {source}")
        self.src_fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.display_frame = None
        self.fps = 0.0
        self._inf_times = deque(maxlen=30)
        self.model = None
        self.device = DEVICE

    def record(self, elapsed):
        self._inf_times.append(elapsed)
        self.fps = 1.0 / (sum(self._inf_times) / len(self._inf_times))


# Modules that replace PyTorch for both models
BACKENDS = {"coreml": coreml_models, "onnx": onnx_models,
            "tensorrt": tensorrt_models}


def load_yolo(name, device, backend="pytorch"):
    weights = WEIGHTS_DIR / f"{name}.pt"
    if backend in BACKENDS:
        model = BACKENDS[backend].load_detector(weights)
    else:
        model = YOLO(str(weights)).to(device)
    # CoreML accepts only this size.
    dummy = np.zeros((*coreml_models.DETECTOR_SIZE, 3), dtype=np.uint8)
    model.predict(dummy, imgsz=IMGSZ, device=device,
                   classes=[PERSON_CLASS_ID], verbose=False)
    return model


# ── ANNOTATION ────────────────────────────────────────────────────────────────
def annotate_camera(frame, boxes, gid_lookup, cam_id):
    out = frame.copy()
    if boxes is None or boxes.id is None:
        return out
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        track_id = int(box.id[0])
        gid = gid_lookup.get((cam_id, track_id), -1)
        if gid == -1:
            color = (110, 110, 110)
            label = "?"
            thickness = 1
        else:
            color = color_for(gid)
            label = f"ID:{gid}"
            thickness = 2
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        cv2.circle(out, ((x1 + x2) // 2, y2), 4, (0, 255, 255), -1)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 2)
        pad = 3
        cv2.rectangle(out, (x1, max(0, y1 - th - pad * 2)),
                       (x1 + tw + pad * 2, y1), color, -1)
        cv2.putText(out, label, (x1 + pad, y1 - pad),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                     (255, 255, 255), 1, cv2.LINE_AA)
    return out


def build_tile(state):
    src = state.display_frame
    if src is None:
        tile = np.zeros((TILE_H, TILE_W, 3), dtype=np.uint8)
        cv2.putText(tile, "Waiting...", (TILE_W // 2 - 50, TILE_H // 2),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 2)
    else:
        tile = cv2.resize(src, (TILE_W, TILE_H), interpolation=cv2.INTER_LINEAR)
    cv2.putText(tile, f"{state.fps:.1f} FPS",
                 (TILE_W - 95, TILE_H - 10),
                 cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 80), 2, cv2.LINE_AA)
    bar = np.full((TITLE_H, TILE_W, 3), (28, 28, 28), dtype=np.uint8)
    cv2.putText(bar, state.label, (10, TITLE_H - 8),
                 cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, tile])


# ── BEV ───────────────────────────────────────────────────────────────────────
def put(img, text, xy, scale=0.5, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick,
                cv2.LINE_AA)


class BirdsEyeView:
    """Fixed-scale map of the room, with the list of people below it."""
    BG, FLOOR, GRID = (40, 40, 45), (58, 58, 64), (78, 78, 84)
    MUTED = (180, 180, 190)
    MARGIN = 34                      # room for the camera labels
    TOP = 32
    GRID_CELLS = 6
    COASTING_STEPS = 2               # steps without a detection before it shows

    def __init__(self, width, height, floor_area, cal):
        self.width, self.height = width, height
        self.area = floor_area
        self.scale = (width - 2 * self.MARGIN) / max(floor_area)
        self.x0 = int((width - floor_area[0] * self.scale) / 2)
        self.y0 = self.TOP + self.MARGIN
        self.x1, self.y1 = self._project(*floor_area)
        self.cameras = {c: self._camera_label(m["ground"]) for c, m in cal.items()}

    def _project(self, x, y):
        return (int(round(self.x0 + x * self.scale)),
                int(round(self.y0 + y * self.scale)))

    def _inside(self, x, y):
        return 0 <= x <= self.area[0] and 0 <= y <= self.area[1]

    def _camera_label(self, ground):
        """
        Where to write a camera's name: beyond the room's edge, on the side it
        looks from. The homography gives this direction, not the exact position.
        """
        near = np.array(project_point(ground, 180, 287))
        far = np.array(project_point(ground, 180, 200))
        away = (near - far) / np.linalg.norm(near - far)
        center = np.array(self.area) / 2
        # Walk from the view line towards the camera until outside the room.
        point = near.copy()
        while self._inside(*point):
            point += away
        point = np.clip(point, 0, self.area)
        u, v = self._project(*point)
        out = np.sign(point - center) * (np.abs(point - center) >= center - 1)
        return int(u + out[0] * 17), int(v + out[1] * 17)

    def _draw_room(self, canvas):
        cv2.rectangle(canvas, (self.x0, self.y0), (self.x1, self.y1), self.FLOOR, -1)
        for i in range(1, self.GRID_CELLS):
            x, _ = self._project(self.area[0] * i / self.GRID_CELLS, 0)
            _, y = self._project(0, self.area[1] * i / self.GRID_CELLS)
            cv2.line(canvas, (x, self.y0), (x, self.y1), self.GRID, 1)
            cv2.line(canvas, (self.x0, y), (self.x1, y), self.GRID, 1)
        cv2.rectangle(canvas, (self.x0, self.y0), (self.x1, self.y1), self.MUTED, 1)
        for cam, (u, v) in self.cameras.items():
            cv2.circle(canvas, (u, v), 13, (28, 28, 28), -1, cv2.LINE_AA)
            cv2.circle(canvas, (u, v), 13, self.MUTED, 1, cv2.LINE_AA)
            put(canvas, f"C{cam}", (u - 9, v + 4), 0.42)

    def _draw_people(self, canvas, people):
        for t in people:
            points = [self._project(*p) for p in t.history if self._inside(*p)][-20:]
            for k, pt in enumerate(points):
                fade = (k + 1) / len(points)
                c = tuple(int(f + (ch - f) * fade) for ch, f in
                          zip(color_for(t.public_global_id), self.FLOOR))
                cv2.circle(canvas, pt, 2, c, -1, cv2.LINE_AA)
        for t in people:
            if not self._inside(*t.position):
                continue
            u, v = self._project(*t.position)
            color = color_for(t.public_global_id)
            if t.time_since_update > self.COASTING_STEPS:      # position is a guess
                cv2.circle(canvas, (u, v), 14, self.FLOOR, -1, cv2.LINE_AA)
                cv2.circle(canvas, (u, v), 14, color, 2, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (u, v), 14, color, -1, cv2.LINE_AA)
                cv2.circle(canvas, (u, v), 15, (255, 255, 255), 1, cv2.LINE_AA)
            text = str(t.public_global_id)
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            for c, thick in (((30, 30, 30), 4), ((255, 255, 255), 2)):
                put(canvas, text, (u - w // 2, v + h // 2), 0.55, c, thick)

    def _draw_list(self, canvas, people, seen_by, total):
        y = self.y1 + self.MARGIN + 22
        put(canvas, f"In the room: {len(people)}    Global IDs so far: {total}",
            (self.x0, y), 0.55)
        rows = max(1, (self.height - y - 20) // 26)
        for k, t in enumerate(people[:2 * rows]):
            x = self.x0 + (k // rows) * 210
            yy = y + 30 + (k % rows) * 26
            cams = sorted(seen_by.get(t.public_global_id, ()))
            cv2.circle(canvas, (x + 7, yy - 5), 7, color_for(t.public_global_id), -1,
                       cv2.LINE_AA)
            where = " ".join(f"C{c}" for c in cams) or "not seen"
            put(canvas, f"ID {t.public_global_id}", (x + 22, yy), 0.5)
            put(canvas, where, (x + 72, yy), 0.45, self.MUTED)

    def render(self, fusion, gids):
        """`gids` maps (camera, camera track) to the global ID in this step."""
        canvas = np.full((self.height, self.width, 3), self.BG, dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (self.width, 28), (28, 28, 28), -1)
        put(canvas, "Bird's-eye view", (10, 20), 0.55)
        put(canvas, "outline = position estimated", (238, 20), 0.42, self.MUTED)
        people = sorted(fusion.confirmed_tracks, key=lambda t: t.public_global_id)
        seen_by = {}
        for (cam, _), gid in gids.items():
            seen_by.setdefault(gid, set()).add(cam)
        self._draw_room(canvas)
        self._draw_people(canvas, people)
        self._draw_list(canvas, people, seen_by, fusion.public_id_count)
        return canvas


# ── MAIN ──────────────────────────────────────────────────────────────────────
def parse_args():
    ap = argparse.ArgumentParser(
        description="Multi-camera person tracking on EPFL Laboratory sequences")
    ap.add_argument("--sequence", choices=("4p", "6p"), default="4p")
    ap.add_argument("--detector", default="yolo11s",
                    help="Ultralytics model name (default yolo11s)")
    ap.add_argument("--reid", choices=("msmt17", "imagenet"), default="msmt17",
                    help="OSNet weights (default msmt17)")
    ap.add_argument("--backend", choices=("pytorch", *BACKENDS), default="pytorch",
                    help="coreml for Macs, tensorrt for NVIDIA; see optimization/README.md")
    ap.add_argument("--stride", type=int, choices=(1, 5), default=5,
                    help="process every frame or every 5th (default 5)")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="stop after this many source frames")
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--no-display", action="store_true",
                    help="run without opening a preview window")
    ap.add_argument("--digital-twin", action="store_true",
                    help="also draw the people in a 3-D model of the room (6p only)")
    ap.add_argument("--gallery", action="store_true",
                    help="save front, side and back photos of every global ID")
    ap.add_argument("--session", action="store_true",
                    help="save everything app.py needs, including the gallery")
    args = ap.parse_args()
    args.gallery |= args.session
    if args.digital_twin and args.sequence != "6p":
        ap.error("--digital-twin needs --sequence 6p; the 4p room has no 3-D model")
    return args


def read_step(states, stride, skipped=None):
    """
    Advance every camera by `stride` frames; None once any video ends.
    The frames passed over are added to the list `skipped`, if given.
    """
    for _ in range(stride - 1):
        if not all([s.cap.grab() for s in states]):
            return None
        if skipped is not None:
            skipped.append([s.cap.retrieve()[1] for s in states])
    grabbed = [s.cap.read() for s in states]
    return [f for _, f in grabbed] if all(ok for ok, _ in grabbed) else None


def detect(state, frame, cal):
    """Run detection and per-camera tracking; return (boxes, detections)."""
    t0 = time.perf_counter()
    result = state.model.track(
        frame, classes=[PERSON_CLASS_ID], conf=CONF, iou=IOU, imgsz=IMGSZ,
        persist=True, tracker=TRACKER, device=state.device, verbose=False)[0]
    dets = []
    if result.boxes is not None and result.boxes.id is not None:
        for box in result.boxes:
            x1, y1, x2, y2 = bbox = tuple(map(int, box.xyxy[0]))
            dets.append({
                "cam_id":   state.cam_id,
                "track_id": int(box.id[0]),
                "bbox":     bbox,
                "crop":     frame[max(0, y1):y2, max(0, x1):x2],
                "floor":    project_foot(cal, state.cam_id, bbox),
            })
    state.record(time.perf_counter() - t0)
    return result.boxes, dets


def compose(states, bev, fusion, gids):
    tiles = [build_tile(s) for s in states]
    left = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    return np.hstack([left, bev.render(fusion, gids)])


class TwinOutput:
    """Writes the digital twin video and shows it while tracking runs."""
    TITLE = "Digital twin"

    def __init__(self, path, fps, stride, sequence, show):
        try:
            from digital_twin import HEIGHT, WIDTH, DigitalTwin
        except ImportError as e:
            raise SystemExit(f"Cannot load the digital twin: {e}") from e
        self.path, self.show, self.stopped = path, show, False
        self.twin = DigitalTwin(sequence, FLOOR_AREA, fps, stride, color_for)
        # H.264 gives much smaller files, but not every OpenCV build can write it.
        for codec in ("avc1", OUTPUT_FOURCC):
            self.writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*codec), fps, (WIDTH, HEIGHT))
            if self.writer.isOpened():
                break
        else:
            raise SystemExit(f"Cannot write video: {path}")
        if show:
            cv2.namedWindow(self.TITLE, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.TITLE, WIDTH * 3 // 4, HEIGHT * 3 // 4)

    def _output(self, screens):
        for screen in screens:
            self.writer.write(screen)
            if self.show and not self.stopped:
                cv2.imshow(self.TITLE, screen)
                self.stopped = cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27)

    def add(self, *step):
        self._output(self.twin.add(*step))

    def close(self):
        self._output(self.twin.finish())
        self.writer.release()


def main():
    args = parse_args()
    seq = args.sequence
    cal_path = DATA_DIR / f"calibration_{seq}.txt"
    sources = [DATA_DIR / f"{seq}-c{i}.avi" for i in range(NUM_CAMERAS)]
    missing = [str(p) for p in [cal_path, *sources] if not p.exists()]
    if missing:
        raise SystemExit("Missing files:\n  " + "\n  ".join(missing)
                         + f"\nRun ./download_data.sh {seq}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    video_path = args.output_dir / f"{seq}_output.mp4"
    csv_path = args.output_dir / f"{seq}_tracks.csv"
    cal = load_calibration(str(cal_path))
    states = [CameraState(i, p) for i, p in enumerate(sources)]
    fps = states[0].src_fps
    n_frames = int(min(s.cap.get(cv2.CAP_PROP_FRAME_COUNT) for s in states))
    if args.max_frames is not None:
        n_frames = min(n_frames, args.max_frames)
    # CoreML and ONNX Runtime take images from the CPU and pick their own processor.
    backend = BACKENDS.get(args.backend)
    device = getattr(backend, "DEVICE", "cpu") if backend else DEVICE
    print(f"Sequence {seq}  |  device {args.backend if backend else device}  |  stride {args.stride} "
          f"({fps / args.stride:.1f} steps per video second)")
    for s in states:
        s.model, s.device = load_yolo(args.detector, device, args.backend), device
    fusion = MultiviewFusion(device, args.reid, FLOOR_AREA,
                             backend.load_reid(args.reid) if backend else None)
    bev = BirdsEyeView(BEV_W, BEV_H, FLOOR_AREA, cal)

    twin = None
    if args.digital_twin:
        twin = TwinOutput(args.output_dir / f"{seq}_digital_twin.mp4", fps,
                          args.stride, seq, not args.no_display)

    photos = gallery.GalleryBuilder(cal, args.stride / fps) if args.gallery else None
    record = session.Recorder(seq, fps, args.stride) if args.session else None

    writer = None
    steps = 0
    started = time.perf_counter()
    try:
        with open(csv_path, "w", newline="") as f:
            tracks_csv = csv.writer(f)
            tracks_csv.writerow(["frame", "id", "x", "y"])
            frames = read_step(states, 1)
            frame_idx = 0
            skipped = []
            while frames is not None:
                if args.max_frames is not None and frame_idx >= args.max_frames:
                    break
                boxes, dets = [], []
                for state, frame in zip(states, frames):
                    b, d = detect(state, frame, cal)
                    boxes.append(b)
                    dets.extend(d)
                try:
                    gids = fusion.process_frame(dets, now=frame_idx / fps)
                except AppearanceError as e:
                    minutes, seconds = divmod(int(frame_idx / fps), 60)
                    raise SystemExit(f"\nStopped at {minutes}:{seconds:02d} in the video. "
                                     f"{e}\nThe saved results are incomplete.") from e
                for t in fusion.confirmed_tracks:
                    x, y = t.position
                    tracks_csv.writerow([frame_idx, t.public_global_id,
                                         f"{x:.3f}", f"{y:.3f}"])

                if record is not None:
                    record.add(dets, gids, fusion.confirmed_tracks, fusion.public_id_count)
                if photos is not None:
                    photos.add(frames, dets, gids, fusion.confirmed_tracks, frame_idx)

                for state, frame, b in zip(states, frames, boxes):
                    state.display_frame = annotate_camera(
                        frame, b, gids, state.cam_id)
                composite = compose(states, bev, fusion, gids)
                if writer is None:
                    h, w = composite.shape[:2]
                    writer = cv2.VideoWriter(
                        str(video_path), cv2.VideoWriter_fourcc(*OUTPUT_FOURCC),
                        fps / args.stride, (w, h))
                    if not writer.isOpened():
                        raise SystemExit(f"Cannot write video: {video_path}")
                writer.write(composite)
                steps += 1
                if steps % 50 == 0:
                    print(f"[Progress] frame {frame_idx} of {n_frames}, "
                          f"{time.perf_counter() - started:.0f}s", flush=True)

                if twin is not None:
                    twin.add(skipped, frames, dets, gids, fusion.confirmed_tracks,
                             fusion.public_id_count)
                    if twin.stopped:
                        break
                elif not args.no_display:
                    cv2.imshow("Multi-camera tracking", composite)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                        break
                skipped = []
                frames = read_step(states, args.stride,
                                   skipped if twin is not None else None)
                frame_idx += args.stride
    finally:
        for s in states:
            s.cap.release()
        if writer is not None:
            writer.release()
        if twin is not None:
            twin.close()
        if not args.no_display:
            cv2.destroyAllWindows()

    if record is not None:
        record.save(args.output_dir / f"{seq}_session.json")
    if photos is not None:
        print("[Gallery] choosing photos", flush=True)
        folder = args.output_dir / f"{seq}_gallery"
        people = photos.result(
            gallery.PoseReader(WEIGHTS_DIR / "yolo11s-pose.pt", DEVICE))
        gallery.save(people, folder, fps)
        if people:
            cv2.imwrite(str(folder / "all_people.png"),
                        gallery.sheet(people, color_for, fps))
        print(f"\nGallery                  : {folder}")
    print(f"\nPublic IDs (visible)     : {fusion.public_id_count}")
    print(f"Duplicates merged        : {fusion.stats_premerge_to_active}")
    print(f"Ghost / dormant revivals : {fusion.stats_ghosts_revived} / "
          f"{fusion.stats_dormants_revived}")
    print(f"Processed                : {steps} steps in "
          f"{time.perf_counter() - started:.0f}s")
    print(f"Video                    : {video_path}")
    if twin is not None:
        print(f"Digital twin             : {twin.path}")
    print(f"Tracks                   : {csv_path}")


if __name__ == "__main__":
    main()
