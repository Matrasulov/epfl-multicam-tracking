"""Saves one tracking run and plays it back at any moment, for app.py."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from digital_twin import Motion

VERSION = 1


class Recorder:
    def __init__(self, sequence, fps, stride):
        self.data = {"version": VERSION, "sequence": sequence, "fps": fps,
                     "stride": stride, "steps": []}

    def add(self, dets, gids, tracks, total_ids):
        self.data["steps"].append({
            "boxes": [[d["cam_id"], d["track_id"], *map(int, d["bbox"]),
                       gids.get((d["cam_id"], d["track_id"])) or -1] for d in dets],
            "people": {t.public_global_id: [round(float(v), 3) for v in t.position]
                       for t in tracks},
            "total": total_ids})

    def save(self, path):
        Path(path).write_text(json.dumps(self.data))


class Session:
    """A saved run. Every source frame can be asked for, in any order."""
    TRAIL = 101

    def __init__(self, path, floor_area):
        data = json.loads(Path(path).read_text())
        if data.get("version") != VERSION:
            raise ValueError("This run was saved by another version; process it again")
        self.sequence, self.fps, self.stride = data["sequence"], data["fps"], data["stride"]
        self.steps = [{
            "boxes": {(b[0], b[1]): b[2:6] for b in s["boxes"]},
            "gids": {(b[0], b[1]): b[6] for b in s["boxes"]},
            "total": s["total"]} for s in data["steps"]]
        self.frames = max(1, (len(self.steps) - 1) * self.stride + 1)
        self._move(data["steps"], floor_area)
        self.ids = sorted(self.tracks)

    def _move(self, steps, floor_area):
        """Work out smooth movement once, so that jumping in time is instant."""
        motion = Motion(floor_area, self.fps, self.stride)
        positions = [motion.clean({int(g): p for g, p in s["people"].items()}, k)
                     for k, s in enumerate(steps)]
        self.tracks = {}
        for frame in range(self.frames):
            k, i = divmod(frame, self.stride)
            for gid, p in motion.advance(positions, k, i / self.stride).items():
                t = self.tracks.setdefault(gid, np.full((self.frames, 5), np.nan))
                t[frame] = [*p["pos"], p["heading"], p["speed"], p["phase"]]

    def people(self, frame):
        """What RoomRenderer.draw() needs for one frame."""
        found = {}
        for gid, t in self.tracks.items():
            x, y, heading, speed, phase = t[frame]
            if np.isnan(x):
                continue
            trail = t[max(0, frame - self.TRAIL + 1):frame + 1, :2]
            found[gid] = {"pos": np.array([x, y]), "heading": heading, "speed": speed,
                          "phase": phase, "trail": trail[~np.isnan(trail[:, 0])]}
        return found

    def moment(self, frame):
        """(step, boxes of the next step, how far between them)."""
        k, i = divmod(frame, self.stride)
        later = self.steps[k + 1]["boxes"] if k + 1 < len(self.steps) else {}
        return self.steps[k], later, i / self.stride

    def seen_by(self, gid, frame):
        step = self.steps[frame // self.stride]
        return sorted({cam for (cam, _), g in step["gids"].items() if g == gid})

    def present(self, gid):
        """First and last frame of a person."""
        seen = np.flatnonzero(~np.isnan(self.tracks[gid][:, 0]))
        return int(seen[0]), int(seen[-1])
