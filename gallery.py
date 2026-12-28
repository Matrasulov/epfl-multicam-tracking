"""
Photo gallery: the clearest front, side and back view of every global ID.

Which side of a person a camera sees follows from two known things: the way the
person walks and where the camera stands. That says nothing about the head, so a
pose model then checks the best candidates: a front photo must show the face, a
side photo a profile, and a back photo no face.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

VIEWS = {"front": 0.0, "side": 90.0, "back": 180.0}    # angle to the camera
MAX_ANGLE_ERROR = 30.0
MIN_SPEED = 22.0               # floor units per second; slower is not walking
MIN_HEIGHT = 85                # pixels
MAX_COVERED = 0.12             # share of the box hidden behind closer people
EDGE = 5                       # pixels a full body must keep from the border
MIN_LIKENESS = 0.55            # to the person's typical appearance
MARGIN = 0.08
# Photos per person given to the pose model. Faces are the hardest to catch.
SHORTLIST = {"front": 400, "side": 90, "back": 90}
CHOICES = 5                    # photos kept per view, best first
CHOICE_GAP = 1.0               # seconds between two choices from one camera
MIN_VIEW = 0.45                # how clearly the head and shoulders show the view

NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SHOULDER, R_SHOULDER = range(7)


def camera_position(homography, width=360, height=288):
    """Floor position of a camera, from its image-to-floor homography."""
    to_image = np.linalg.inv(homography)
    best = None
    for focal in np.arange(200.0, 600.0, 2.0):
        k = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
        b = np.linalg.inv(k) @ to_image
        n1, n2 = np.linalg.norm(b[:, 0]), np.linalg.norm(b[:, 1])
        error = (b[:, 0] @ b[:, 1] / n1 / n2) ** 2 + np.log(n1 / n2) ** 2
        if best is None or error < best[0]:
            best = error, b * 2 / (n1 + n2)
    b = best[1]
    u, _, v = np.linalg.svd(np.c_[b[:, 0], b[:, 1], np.cross(b[:, 0], b[:, 1])])
    return (-(u @ v).T @ b[:, 2])[:2]


def covered_share(box, others):
    """Largest share of `box` hidden by one person standing closer (lower feet)."""
    x1, y1, x2, y2 = box
    share = 0.0
    for a1, b1, a2, b2 in others:
        if b2 <= y2:
            continue
        w, h = min(x2, a2) - max(x1, a1), min(y2, b2) - max(y1, b1)
        if w > 0 and h > 0:
            share = max(share, w * h / ((x2 - x1) * (y2 - y1)))
    return share


def view_scores(k):
    """
    How clearly 17 COCO keypoints (x, y, confidence) show each view, 0 to 1.
    "Left" is the person's own left, on the right of the image from the front.
    """
    c = k[:, 2]
    shoulders = min(c[L_SHOULDER], c[R_SHOULDER])
    width = k[L_SHOULDER, 0] - k[R_SHOULDER, 0]
    size = max(np.ptp(k[c > 0.3, 1]) if (c > 0.3).sum() > 1 else 0.0, 1.0)
    turned = width / size                   # about +0.25 front, 0 side, -0.25 back

    front = 0.0
    eyes = k[L_EYE, 0] - k[R_EYE, 0]
    if eyes > 0 and turned > 0:
        middle = 1 - 1.6 * abs((k[NOSE, 0] - k[R_EYE, 0]) / eyes - 0.5)
        front = min(c[NOSE], c[L_EYE], c[R_EYE]) * max(0.0, middle)
        # The nose sinks towards the shoulders when someone looks at the floor.
        lift = (k[[L_SHOULDER, R_SHOULDER], 1].mean() - k[NOSE, 1]) / size
        front *= np.clip((lift - 0.06) / 0.085, 0.2, 1.0)
        front *= min(1.0, turned / 0.15)
    one_ear = abs(c[L_EAR] - c[R_EAR]) * c[NOSE]
    side = one_ear * max(0.0, 1 - abs(turned) / 0.2)
    back = 0.0
    if turned < 0:
        back = shoulders * min(1.0, -turned / 0.15) * (1 - max(c[NOSE], c[L_EYE], c[R_EYE]))
    return {"front": float(front), "side": float(side), "back": float(back)}


class PoseReader:
    """Finds the keypoints of the main person in each photo."""
    ZOOM = 2.5

    def __init__(self, weights, device):
        from ultralytics import YOLO
        self.model, self.device = YOLO(str(weights)), device

    def __call__(self, crops):
        images = [cv2.resize(c, None, fx=self.ZOOM, fy=self.ZOOM,
                             interpolation=cv2.INTER_CUBIC) for c in crops]
        found = []
        for i in range(0, len(images), 16):
            batch = images[i:i + 16]
            for image, r in zip(batch, self.model.predict(
                    batch, imgsz=640, device=self.device, conf=0.3, verbose=False)):
                if len(r.boxes) == 0:
                    found.append(None)
                    continue
                box = r.boxes.xyxy.cpu().numpy()
                off = abs(box[:, [0, 2]].mean(axis=1) / image.shape[1] - 0.5)
                tall = (box[:, 3] - box[:, 1]) / image.shape[0]
                found.append(r.keypoints.data[int(np.argmax(tall - off))].cpu().numpy())
        return found


class GalleryBuilder:
    def __init__(self, calibration, step_seconds):
        self.cameras = {c: camera_position(m["ground"]) for c, m in calibration.items()}
        self.step_seconds = step_seconds
        self.path = defaultdict(dict)          # id -> step -> floor position
        self.photos = defaultdict(list)        # id -> candidate photos
        self.step = -1

    def add(self, frames, dets, gids, tracks, frame_index):
        """Take over one tracking step."""
        self.step += 1
        for t in tracks:
            self.path[t.public_global_id][self.step] = np.array(t.position)
        for d in dets:
            gid = gids.get((d["cam_id"], d["track_id"]))
            if gid is None or gid <= 0 or d.get("feature") is None:
                continue
            image = frames[d["cam_id"]]
            h, w = image.shape[:2]
            x1, y1, x2, y2 = box = tuple(map(int, d["bbox"]))
            others = [o["bbox"] for o in dets
                      if o is not d and o["cam_id"] == d["cam_id"]]
            covered = covered_share(box, others)
            if (y2 - y1 < MIN_HEIGHT or not 1.9 < (y2 - y1) / max(1, x2 - x1) < 4.5
                    or x1 < EDGE + 6 or x2 > w - EDGE - 6 or y1 < EDGE or y2 > h - EDGE
                    or covered > MAX_COVERED):
                continue
            mx, my = int((x2 - x1) * MARGIN), int((y2 - y1) * MARGIN)
            crop = image[max(0, y1 - my):y2 + my, max(0, x1 - mx):x2 + mx].copy()
            grey = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            self.photos[gid].append({
                "step": self.step, "frame": frame_index, "camera": d["cam_id"],
                "crop": crop, "height": y2 - y1, "covered": covered,
                "sharp": float(cv2.Laplacian(grey, cv2.CV_64F).std()),
                "feature": np.asarray(d["feature"], float)})

    def _walk(self, gid, step):
        """Smoothed velocity around a step, or None if the path is not steady."""
        path, moves = self.path[gid], []
        for k in range(step - 3, step + 3):
            if k in path and k + 1 in path:
                moves.append((path[k + 1] - path[k]) / self.step_seconds)
        if len(moves) < 5:
            return None
        moves = np.array(moves)
        mean = moves.mean(axis=0)
        speed = np.linalg.norm(mean)
        steady = speed / (np.linalg.norm(moves, axis=1).mean() + 1e-6)
        return mean if speed >= MIN_SPEED and steady > 0.9 else None

    def angle(self, gid, step, camera):
        """0 when walking straight at the camera, 180 when walking away."""
        walk = self._walk(gid, step)
        if walk is None:
            return None
        to_camera = self.cameras[camera] - self.path[gid][step]
        cosine = walk @ to_camera / np.linalg.norm(walk) / np.linalg.norm(to_camera)
        return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))

    def result(self, read_poses=None):
        """
        {id: {view: photo or None}} with the best photo of each view.
        Without `read_poses` only the walking direction is used.
        """
        typical = {}
        for gid, photos in self.photos.items():
            features = np.array([p["feature"] / np.linalg.norm(p["feature"])
                                 for p in photos])
            middle = np.median(features, axis=0)
            typical[gid] = middle / np.linalg.norm(middle)
        gallery = {}
        for gid in sorted(self.path):
            candidates = {view: [] for view in VIEWS}
            for p in self.photos[gid]:
                f = p["feature"] / np.linalg.norm(p["feature"])
                like = {g: float(f @ t) for g, t in typical.items()}
                # Wrong labels happen: the photo must look most like its own ID.
                if like[gid] < MIN_LIKENESS or max(like, key=like.get) != gid:
                    continue
                angle = self.angle(gid, p["step"], p["camera"])
                quality = (min(p["height"], 220) / 220 + 0.4 * min(p["sharp"], 40) / 40
                           + 0.6 * like[gid] - 2 * p["covered"])
                photo = {**p, "angle": angle, "likeness": like[gid], "score": quality}
                for view, wanted in VIEWS.items():
                    if angle is None:
                        # Standing: only the pose can tell the view.
                        if read_poses is not None:
                            candidates[view].append(photo)
                        continue
                    off = abs(angle - wanted)
                    if off <= MAX_ANGLE_ERROR * (2 if read_poses is not None else 1):
                        candidates[view].append({**photo, "score": quality - off / 60 * (
                            0.3 if read_poses is not None else 1)})
            gallery[gid] = {view: self._best(view, photos, read_poses, self.step_seconds)
                            for view, photos in candidates.items()}
        return gallery

    @staticmethod
    def _best(view, photos, read_poses, step_seconds):
        """The best photo, with the next best under the key "others"."""
        photos = sorted(photos, key=lambda p: -p["score"])
        if read_poses is None or not photos:
            return photos[0] if photos else None
        photos = photos[:SHORTLIST[view]]
        clear_ones = []
        for p, keypoints in zip(photos, read_poses([p["crop"] for p in photos])):
            clear = view_scores(keypoints)[view] if keypoints is not None else 0.0
            score = p["score"] + (4.0 if view == "front" else 2.5) * clear
            if clear >= MIN_VIEW:
                clear_ones.append({**p, "score": score, "clear": clear})
        kept = []
        for p in sorted(clear_ones, key=lambda p: -p["score"]):
            if all(p["camera"] != q["camera"]
                   or abs(p["step"] - q["step"]) * step_seconds >= CHOICE_GAP
                   for q in kept):
                kept.append(p)
            if len(kept) == CHOICES:
                break
        return {**kept[0], "others": kept[1:]} if kept else None


def save(gallery, folder, fps):
    """
    Write ID_<n>/<view>.png, the other good photos as <view>_2.png and so on,
    and gallery.json, which lists the photos of each view, best first.
    """
    folder = Path(folder)
    index = {}
    (folder / "choices.json").unlink(missing_ok=True)      # made for the old photos
    for gid, views in gallery.items():
        (folder / f"ID_{gid}").mkdir(parents=True, exist_ok=True)
        index[gid] = {}
        for view, best in views.items():
            for old in (folder / f"ID_{gid}").glob(f"{view}*.png"):
                old.unlink()
            photos = [] if best is None else [best, *best.get("others", [])]
            index[gid][view] = []
            for n, p in enumerate(photos, 1):
                name = f"ID_{gid}/{view}{'' if n == 1 else f'_{n}'}.png"
                cv2.imwrite(str(folder / name), p["crop"])
                index[gid][view].append({
                    "file": name, "camera": p["camera"], "frame": p["frame"],
                    "seconds": round(p["frame"] / fps, 2),
                    "angle": None if p["angle"] is None else round(p["angle"]),
                    "clear": round(p.get("clear", 0.0), 2),
                    "likeness": round(p["likeness"], 2)})
    (folder / "gallery.json").write_text(json.dumps(index, indent=2))


def sheet(gallery, color_for, fps):
    """One picture with every person's photos, for a quick check."""
    w, h, font = 190, 400, cv2.FONT_HERSHEY_DUPLEX
    people = []
    for gid, views in gallery.items():
        cells = []
        for view, p in views.items():
            cell = np.full((h + 62, w, 3), (30, 28, 28), np.uint8)
            cv2.putText(cell, view.capitalize(), (8, 24), font, 0.6, (255,) * 3, 1, cv2.LINE_AA)
            if p is None:
                cv2.putText(cell, "not seen", (50, h // 2), font, 0.6, (140,) * 3, 1, cv2.LINE_AA)
            else:
                s = min((w - 8) / p["crop"].shape[1], (h - 8) / p["crop"].shape[0])
                photo = cv2.resize(p["crop"], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
                y, x = 34 + (h - photo.shape[0]) // 2, (w - photo.shape[1]) // 2
                cell[y:y + photo.shape[0], x:x + photo.shape[1]] = photo
                t = p["frame"] / fps
                cv2.putText(cell, f"C{p['camera']}  {int(t) // 60}:{int(t) % 60:02d}",
                            (8, h + 52), font, 0.48, (180,) * 3, 1, cv2.LINE_AA)
            cells.append(cell)
        row = np.hstack(cells)
        title = np.full((44, row.shape[1], 3), color_for(gid), np.uint8)
        cv2.putText(title, f"ID {gid}", (10, 31), font, 0.95, (255,) * 3, 2, cv2.LINE_AA)
        people.append(cv2.copyMakeBorder(np.vstack([title, row]), 8, 8, 8, 8,
                                         cv2.BORDER_CONSTANT, value=(12, 12, 12)))
    while len(people) % 3:
        people.append(np.full_like(people[0], 12))
    return np.vstack([np.hstack(people[i:i + 3]) for i in range(0, len(people), 3)])
