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

from calibration import FLOOR_AREA, load_calibration, project_foot
from multiview_fusion import MultiviewFusion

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
BEV_W, BEV_H = 480, 480 * 2 + 28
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
    (255, 206, 86), (153, 102, 255), (255, 159, 64),
    (83, 102, 255), (255, 99, 255), (54, 235, 162),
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

    def record(self, elapsed):
        self._inf_times.append(elapsed)
        self.fps = 1.0 / (sum(self._inf_times) / len(self._inf_times))


def load_yolo(name):
    model = YOLO(str(WEIGHTS_DIR / f"{name}.pt"))
    model.to(DEVICE)
    dummy = np.zeros((IMGSZ, IMGSZ, 3), dtype=np.uint8)
    model.predict(dummy, imgsz=IMGSZ, device=DEVICE,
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
class BirdsEyeView:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.bounds_min = np.array([float("inf"), float("inf")])
        self.bounds_max = np.array([float("-inf"), float("-inf")])

    def update_bounds(self, fusion):
        for t in fusion.tracks:
            if t.is_deleted or t.is_dormant:
                continue
            x, y = t.position
            if not (np.isnan(x) or np.isnan(y)):
                self.bounds_min[0] = min(self.bounds_min[0], x)
                self.bounds_min[1] = min(self.bounds_min[1], y)
                self.bounds_max[0] = max(self.bounds_max[0], x)
                self.bounds_max[1] = max(self.bounds_max[1], y)

    def _project(self, x, y):
        if not np.all(np.isfinite(self.bounds_min)) or \
           not np.all(np.isfinite(self.bounds_max)):
            return (self.width // 2, self.height // 2)
        span = self.bounds_max - self.bounds_min
        pad = span * 0.15
        bmin = self.bounds_min - pad
        bmax = self.bounds_max + pad
        span = bmax - bmin
        if span[0] <= 0 or span[1] <= 0:
            return (self.width // 2, self.height // 2)
        scale = min(self.width / span[0], self.height / span[1])
        cx_off = (self.width - span[0] * scale) / 2.0
        cy_off = (self.height - span[1] * scale) / 2.0
        u = int((x - bmin[0]) * scale + cx_off)
        v = int((y - bmin[1]) * scale + cy_off)
        return (u, v)

    def render(self, fusion):
        canvas = np.full((self.height, self.width, 3), (40, 40, 45),
                         dtype=np.uint8)
        self.update_bounds(fusion)

        cv2.rectangle(canvas, (0, 0), (self.width, 32), (28, 28, 28), -1)
        cv2.putText(canvas, "Bird's-Eye View",
                     (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                     (255, 255, 255), 1, cv2.LINE_AA)
        if fusion._velocity_limit is None:
            status = "Calibrating..."
        else:
            status = (f"v={fusion._velocity_limit:.0f} u/s, "
                      f"r={fusion._cluster_radius:.0f} u")
        cv2.putText(canvas, status, (10, self.height - 10),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                     (180, 180, 200), 1, cv2.LINE_AA)

        for track in fusion.tracks:
            if not track.is_confirmed:
                continue
            color = color_for(track.public_global_id)
            history = list(track.history)
            for k, pt in enumerate(history):
                u, v = self._project(pt[0], pt[1])
                fade = (k + 1) / len(history)
                c = tuple(int(ch * fade) for ch in color)
                cv2.circle(canvas, (u, v), 2, c, -1)

        for track in fusion.tracks:
            if not track.is_confirmed:
                continue
            x, y = track.position
            u, v = self._project(x, y)
            color = color_for(track.public_global_id)
            cv2.circle(canvas, (u, v), 10, color, -1)
            cv2.circle(canvas, (u, v), 12, (255, 255, 255), 2)
            vx, vy = track.velocity
            if abs(vx) + abs(vy) > 1.0:
                u2 = int(u + vx * 0.3)
                v2 = int(v + vy * 0.3)
                cv2.arrowedLine(canvas, (u, v), (u2, v2),
                                (255, 255, 255), 2, tipLength=0.3)
            cv2.putText(canvas, f"ID:{track.public_global_id}",
                         (u + 14, v + 4),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                         (255, 255, 255), 2, cv2.LINE_AA)

        for track in fusion.tracks:
            if not (track.is_tentative or track.is_probationary):
                continue
            x, y = track.position
            u, v = self._project(x, y)
            cv2.circle(canvas, (u, v), 5, (0, 200, 200), 1)
            cv2.putText(canvas, f"t{track.internal_id}",
                         (u + 7, v + 3),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                         (0, 200, 200), 1, cv2.LINE_AA)

        for track in fusion.tracks:
            if not track.is_ghost:
                continue
            x, y = track.position
            u, v = self._project(x, y)
            cv2.circle(canvas, (u, v), 8, (140, 140, 140), 1)
            if track.public_global_id is not None:
                cv2.putText(canvas, f"g{track.public_global_id}",
                             (u + 10, v + 3),
                             cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                             (140, 140, 140), 1, cv2.LINE_AA)

        dormants = [t for t in fusion.tracks if t.is_dormant]
        if dormants:
            cv2.putText(canvas, f"Dormant pool: {len(dormants)}",
                         (10, self.height - 30),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                         (160, 100, 100), 1, cv2.LINE_AA)
            x_offset = 10
            for d in dormants[:8]:
                cv2.circle(canvas, (x_offset, self.height - 50), 4,
                            color_for(d.public_global_id), -1)
                x_offset += 12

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
    ap.add_argument("--stride", type=int, choices=(1, 5), default=5,
                    help="process every frame or every 5th (default 5)")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="stop after this many source frames")
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--no-display", action="store_true",
                    help="run without opening a preview window")
    args = ap.parse_args()
    return args


def read_step(states, stride):
    """Advance every camera by `stride` frames; None once any video ends."""
    for _ in range(stride - 1):
        if not all([s.cap.grab() for s in states]):
            return None
    grabbed = [s.cap.read() for s in states]
    return [f for _, f in grabbed] if all(ok for ok, _ in grabbed) else None


def detect(state, frame, cal):
    """Run detection and per-camera tracking; return (boxes, detections)."""
    t0 = time.perf_counter()
    result = state.model.track(
        frame, classes=[PERSON_CLASS_ID], conf=CONF, iou=IOU, imgsz=IMGSZ,
        persist=True, tracker=TRACKER, device=DEVICE, verbose=False)[0]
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


def compose(states, bev, fusion):
    tiles = [build_tile(s) for s in states]
    left = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    bev_img = bev.render(fusion)
    if bev_img.shape[0] != left.shape[0]:
        bev_img = cv2.resize(bev_img, (bev_img.shape[1], left.shape[0]))
    composite = np.hstack([left, bev_img])
    status = (f"Public IDs: {fusion.public_id_count}  |  "
              f"Confirmed: {len(fusion.confirmed_tracks)}  |  "
              f"Ghost: {sum(t.is_ghost for t in fusion.tracks)}  |  "
              f"Dormant: {sum(t.is_dormant for t in fusion.tracks)}  |  "
              f"Revivals (G/D): {fusion.stats_ghosts_revived}/"
              f"{fusion.stats_dormants_revived}")
    cv2.putText(composite, status, (110, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (220, 220, 220), 1, cv2.LINE_AA)
    return composite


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
    print(f"Sequence {seq}  |  device {DEVICE}  |  stride {args.stride} "
          f"({fps / args.stride:.1f} steps per video second)")
    for s in states:
        s.model = load_yolo(args.detector)
    fusion = MultiviewFusion(DEVICE, args.reid, FLOOR_AREA)
    bev = BirdsEyeView(BEV_W, BEV_H)

    writer = None
    steps = 0
    started = time.perf_counter()
    try:
        with open(csv_path, "w", newline="") as f:
            tracks_csv = csv.writer(f)
            tracks_csv.writerow(["frame", "id", "x", "y"])
            frames = read_step(states, 1)
            frame_idx = 0
            while frames is not None:
                if args.max_frames is not None and frame_idx >= args.max_frames:
                    break
                boxes, dets = [], []
                for state, frame in zip(states, frames):
                    b, d = detect(state, frame, cal)
                    boxes.append(b)
                    dets.extend(d)
                gids = fusion.process_frame(dets, now=frame_idx / fps)
                for t in fusion.confirmed_tracks:
                    x, y = t.position
                    tracks_csv.writerow([frame_idx, t.public_global_id,
                                         f"{x:.3f}", f"{y:.3f}"])

                for state, frame, b in zip(states, frames, boxes):
                    state.display_frame = annotate_camera(
                        frame, b, gids, state.cam_id)
                composite = compose(states, bev, fusion)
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

                if not args.no_display:
                    cv2.imshow("Multi-camera tracking", composite)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                        break
                frames = read_step(states, args.stride)
                frame_idx += args.stride
    finally:
        for s in states:
            s.cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    print(f"\nPublic IDs (visible)     : {fusion.public_id_count}")
    print(f"Duplicates merged        : {fusion.stats_premerge_to_active}")
    print(f"Ghost / dormant revivals : {fusion.stats_ghosts_revived} / "
          f"{fusion.stats_dormants_revived}")
    print(f"Processed                : {steps} steps in "
          f"{time.perf_counter() - started:.0f}s")
    print(f"Video                    : {video_path}")
    print(f"Tracks                   : {csv_path}")


if __name__ == "__main__":
    main()
