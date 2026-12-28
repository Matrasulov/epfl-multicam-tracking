"""
Digital twin view: the four cameras next to a 3-D model of the room, with a
walking figure for every tracked person.

The room in assets/room_<sequence>.npz was measured with Depth Anything 3 from
the empty-room frames and aligned to EPFL's floor calibration, so tracker
positions are used unchanged. Figures show position and walking direction; arm
and leg movement is an animation, not a measured pose.

Tracking runs a few times per second. The view is drawn for every source frame,
a few steps late, so that it can move smoothly between tracked positions.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import numpy as np

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
WIDTH, HEIGHT = 1920, 1080
TWIN_W = 672                               # 35 % of the width; cameras get 65 %
CAM_W, CAM_H, BAR_H = 624, 500, 40         # one camera view and its title bar

FONT = cv2.FONT_HERSHEY_DUPLEX
WHITE, GREY, DARK = (255, 255, 255), (180, 180, 186), (26, 24, 24)
BACKGROUND = (30, 28, 28)

FIGURE_HEIGHT = 90.0                       # floor units, about 1.7 m
STRIDE_LENGTH = 70.0                       # floor distance of two steps


def put(img, text, xy, scale, color=WHITE):
    cv2.putText(img, text, xy, FONT, scale, color, 1, cv2.LINE_AA)


def label(img, text, x, y, color, scale):
    """Dark label with a colored outline; (x, y) is its bottom-left corner."""
    (w, h), _ = cv2.getTextSize(text, FONT, scale, 1)
    cv2.rectangle(img, (x, y - h - 12), (x + w + 14, y), DARK, -1)
    cv2.rectangle(img, (x, y - h - 12), (x + w + 14, y), color, 2, cv2.LINE_AA)
    put(img, text, (x + 7, y - 6), scale)


# ── MOVEMENT ──────────────────────────────────────────────────────────────────
class Motion:
    """Turns tracked positions into smooth movement for the figures."""
    LOOKAHEAD = 3                          # steps needed after the drawn one
    WEIGHTS = {-2: 1, -1: 2, 0: 3, 1: 2, 2: 1}
    MAX_SPEED = 220.0                      # floor units per second
    WALL_GAP = 5.0

    def __init__(self, floor_area, fps, stride):
        self.area, self.fps, self.stride = floor_area, fps, stride
        self.good = {}                     # id -> (step, last believable position)
        self.state = {}                    # id -> heading, phase, speed, trail

    def clean(self, positions, step):
        """Replace impossible positions with the last believable one."""
        out = {}
        for gid, (x, y) in positions.items():
            inside = (self.WALL_GAP < x < self.area[0] - self.WALL_GAP
                      and self.WALL_GAP < y < self.area[1] - self.WALL_GAP)
            if gid in self.good:
                then, last = self.good[gid]
                seconds = (step - then) * self.stride / self.fps
                inside &= bool(np.hypot(x - last[0], y - last[1])
                               <= self.MAX_SPEED * seconds)
            if inside:
                self.good[gid] = (step, (x, y))
            if gid in self.good:
                out[gid] = self.good[gid][1]
        return out

    def smooth(self, steps, k, gid):
        """Weighted mean position around step k; None if the person is absent."""
        total, weight = np.zeros(2), 0.0
        for d, w in self.WEIGHTS.items():
            if 0 <= k + d < len(steps) and gid in steps[k + d]:
                total += w * np.array(steps[k + d][gid])
                weight += w
        return total / weight if weight and gid in steps[k] else None

    def advance(self, steps, k, part):
        """Figures `part` (0 to 1) of the way from step k to step k + 1."""
        people = {}
        for gid in sorted(steps[k]):
            here = self.smooth(steps, k, gid)
            after = self.smooth(steps, k + 1, gid) if k + 1 < len(steps) else None
            move = (after - here) if after is not None else np.zeros(2)
            pos = here + move * part
            velocity = move * self.fps / self.stride
            s = self.state.setdefault(gid, {
                "heading": float(np.arctan2(velocity[1], velocity[0])),
                "phase": 0.0, "velocity": velocity, "trail": deque(maxlen=101)})
            s["velocity"] = 0.85 * s["velocity"] + 0.15 * velocity
            speed = float(np.hypot(*s["velocity"]))
            if speed > 9:                  # keep facing the same way when standing
                want = np.arctan2(s["velocity"][1], s["velocity"][0])
                turn = (want - s["heading"] + np.pi) % (2 * np.pi) - np.pi
                s["heading"] += turn * min(1.0, 0.12 * speed / 30)
            s["phase"] += speed / self.fps / STRIDE_LENGTH * 2 * np.pi
            s["trail"].append(pos)
            people[gid] = {"pos": pos, "heading": s["heading"], "speed": speed,
                           "phase": s["phase"], "trail": np.array(s["trail"])}
        return people


# ── SHAPES ────────────────────────────────────────────────────────────────────
def _capsule_template(sides=14, rings=5):
    profile = [(0, np.cos(a), np.sin(a)) for a in np.linspace(-np.pi / 2, 0, rings)]
    profile += [(1, np.cos(a), np.sin(a)) for a in np.linspace(0, np.pi / 2, rings)]
    faces = []
    for a in range(len(profile) - 1):
        for b in range(sides):
            c = (b + 1) % sides
            faces += [a * sides + b, a * sides + c, (a + 1) * sides + b,
                      a * sides + c, (a + 1) * sides + c, (a + 1) * sides + b]
    angle = np.linspace(0, 2 * np.pi, sides, endpoint=False)[:, None]
    return profile, np.array(faces), np.cos(angle), np.sin(angle)


PROFILE, FACES, COS, SIN = _capsule_template()


def capsule(p, q, r1, r2, color, side=None, wide=1.0):
    """Rounded cylinder from p to q, `wide` times broader along `side`."""
    axis = (q - p) / np.linalg.norm(q - p)
    u = np.cross(axis, [0.31, 0.95, 0.05]) if side is None else np.array(side)
    u = u - axis * (u @ axis)
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    points, normals = [], []
    for end, c, s in PROFILE:
        center, radius = (q, r2) if end else (p, r1)
        points.append(center + radius * (c * (COS * u * wide + SIN * w) + s * axis))
        n = c * (COS * u / wide + SIN * w) + s * axis
        normals.append(n / np.linalg.norm(n, axis=1, keepdims=True))
    points, normals = np.vstack(points), np.vstack(normals)
    colors = np.broadcast_to(np.array(color) / 255.0, points.shape)
    return np.hstack([points, normals, colors])[FACES]


def figure(person, bgr):
    """Triangles (position, normal, color) of one walking person."""
    h, phase = person["heading"], person["phase"]
    f = np.array([np.cos(h), np.sin(h), 0.0])
    s = np.array([-f[1], f[0], 0.0])
    z = np.array([0.0, 0.0, 1.0])
    swing = min(person["speed"] / 32, 1.0) * 0.42
    shirt = np.array(bgr[::-1], float)
    trousers = shirt * 0.42 + 18
    skin, hair, shoe = (226, 190, 164), (66, 54, 48), (38, 38, 42)
    lift = abs(np.sin(phase)) * swing * 1.6
    hip = np.array([*person["pos"], 0.0]) + z * (45 - swing * 2.2 + lift)
    parts = []
    for sign, p in ((1, phase), (-1, phase + np.pi)):
        leg = np.sin(p) * swing * 1.15
        shin = leg - (max(0.0, np.cos(p)) * swing * 1.7 + 0.05)
        top = hip + s * sign * 4.6
        knee = top + 22 * (np.sin(leg) * f - np.cos(leg) * z)
        ankle = knee + 21 * (np.sin(shin) * f - np.cos(shin) * z)
        ankle[2] = max(ankle[2], 2.4)
        parts += [capsule(top, knee, 4.9, 3.7, trousers),
                  capsule(knee, ankle, 3.6, 2.5, trousers),
                  capsule(ankle - f * 0.5, ankle + f * 6.5 - z * 0.4, 2.4, 2.1, shoe)]
        arm = -np.sin(p) * swing * 0.95
        fore = arm + 0.25 + swing * 0.5
        shoulder = hip + z * 26 + s * sign * 10.2
        elbow = shoulder + 15 * (np.sin(arm) * f - np.cos(arm) * z + s * sign * 0.13)
        wrist = elbow + 13.5 * (np.sin(fore) * f - np.cos(fore) * z)
        parts += [capsule(shoulder, elbow, 3.4, 2.7, shirt),
                  capsule(elbow, wrist, 2.6, 2.0, shirt * 0.94),
                  capsule(wrist, wrist - z * 2.5 + f * 0.6, 2.1, 1.8, skin)]
    head = hip + z * 39.2
    parts += [capsule(hip - z, hip + z * 5, 5.2, 5.4, trousers, s, 1.5),
              capsule(hip + z * 8, hip + z * 25, 5.6, 5.4, shirt, s, 1.75),
              capsule(hip + z * 28, hip + z * 34, 2.7, 2.7, skin),
              capsule(head - z * 1.4 + f * 0.6, head + z * 1.6 + f * 0.6, 5, 5, skin),
              capsule(head + z * 1.2 - f * 1.1, head + z * 2.8 - f * 0.7, 5.1, 5, hair)]
    return np.vstack(parts)


def strip(left, right, color, alpha_left, alpha_right):
    """Triangles between two lines on the floor, as (x, y, z, r, g, b, alpha)."""
    n = len(left)
    if n < 2:
        return np.zeros((0, 7))
    rgb = np.broadcast_to(color, (n, 3))
    a = np.hstack([left, rgb, np.broadcast_to(alpha_left, n)[:, None]])
    b = np.hstack([right, rgb, np.broadcast_to(alpha_right, n)[:, None]])
    return np.stack([a[:-1], b[:-1], b[1:], a[:-1], b[1:], a[1:]], 1).reshape(-1, 7)


def ring(pos, r0, r1, z, color, alpha0, alpha1):
    t = np.linspace(0, 2 * np.pi, 37)
    unit = np.stack([np.cos(t), np.sin(t)], 1)
    height = np.full((37, 1), z)
    return strip(np.hstack([pos + unit * r0, height]),
                 np.hstack([pos + unit * r1, height]), color, alpha0, alpha1)


def trail(points, color):
    points = points[::-4][::-1]
    if len(points) < 3:
        return np.zeros((0, 7))
    d = np.gradient(points, axis=0)
    normal = np.stack([-d[:, 1], d[:, 0]], 1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-6
    n = len(points)
    width = np.linspace(0.6, 1.9, n)[:, None]
    fade = np.linspace(0, 0.85, n) ** 1.3
    height = np.full((n, 1), 0.75)
    return strip(np.hstack([points + normal * width, height]),
                 np.hstack([points - normal * width, height]), color, fade, fade)


# ── RENDERING ─────────────────────────────────────────────────────────────────
VERTEX = """#version 330
uniform mat4 view; in vec3 p; in {t} a; out {t} v; {extra}
void main() {{ gl_Position = view * vec4(p, 1.0); v = a; {body} }}"""
TEXTURED = """#version 330
uniform sampler2D image; in vec2 v; out vec4 o;
void main() { o = texture(image, v); if (o.a < 0.5) discard; }"""
COLORED = "#version 330\nin vec4 v; out vec4 o; void main() { o = v; }"
LIT = """#version 330
uniform vec3 eye; in vec3 v; in vec3 n; out vec4 o;
void main() {
  vec3 m = normalize(n);
  float sun = max(dot(m, normalize(vec3(0.35, -0.45, 1.0))), 0.0);
  float rim = pow(1.0 - max(dot(m, eye), 0.0), 3.0);
  o = vec4(v * (0.50 + 0.62 * sun) + rim * 0.10, 1.0);
}"""
# Floor coordinates are left-handed seen from above, OpenGL is right-handed.
FLIP = np.array([1.0, -1.0, 1.0])


class RoomRenderer:
    """Draws the room and the people into a TWIN_W x HEIGHT image."""
    TARGET = np.array([188.0, 232.0, 0.0])
    ELEVATION, DISTANCE, FIELD_OF_VIEW = 57, 1215, 33

    def __init__(self, path, background=BACKGROUND):
        import moderngl
        self.background = background
        self.gl = moderngl
        try:
            self.ctx = ctx = moderngl.create_standalone_context(require=330)
        except Exception as e:
            raise SystemExit(f"The digital twin needs OpenGL 3.3: {e}") from e
        size = (TWIN_W, HEIGHT)
        self.canvas = ctx.framebuffer([ctx.renderbuffer(size, 3, samples=4)],
                                      ctx.depth_renderbuffer(size, samples=4))
        self.result = ctx.framebuffer([ctx.renderbuffer(size, 3)])
        self.textured = ctx.program(
            VERTEX.format(t="vec2", extra="", body=""), TEXTURED)
        self.colored = ctx.program(
            VERTEX.format(t="vec4", extra="", body=""), COLORED)
        self.lit = ctx.program(VERTEX.format(
            t="vec3", extra="in vec3 b; out vec3 n;", body="n = b;"), LIT)
        with np.load(path) as room:
            self._load(room)

    def _load(self, room):
        x0, y0, x1, y1 = room["floor_box"]
        self.floor = self._picture(room["floor"], [
            [x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]])
        top = float(room["height"])
        self.walls = []
        for k, (ax, ay, bx, by) in enumerate(room["ends"]):
            corners = [[ax, ay, top], [bx, by, top], [bx, by, 0], [ax, ay, 0]]
            self.walls.append((np.array([ax, ay]), room["normals"][k],
                               self._picture(room[f"wall_{k}"], corners)))
        colors = np.hstack([room["colors"] / 255.0, np.ones((len(room["colors"]), 1))])
        data = np.hstack([room["vertices"] * FLIP, colors])[room["triangles"].ravel()]
        self.furniture = self._shape(self.colored, data, "3f 4f", ("p", "a"))

    def _shape(self, program, data, layout, names):
        buffer = self.ctx.buffer(np.asarray(data, "f4").tobytes())
        return self.ctx.vertex_array(program, [(buffer, layout, *names)])

    def _picture(self, png, corners):
        image = cv2.cvtColor(cv2.imdecode(png, cv2.IMREAD_UNCHANGED),
                             cv2.COLOR_BGRA2RGBA if self._alpha(png)
                             else cv2.COLOR_BGR2RGBA)
        texture = self.ctx.texture(image.shape[1::-1], 4, image.tobytes())
        texture.build_mipmaps()
        texture.filter = (self.gl.LINEAR_MIPMAP_LINEAR, self.gl.LINEAR)
        texture.anisotropy = 8.0
        texture.repeat_x = texture.repeat_y = False
        quad = np.hstack([np.array(corners, float) * FLIP,
                          [[0, 0], [1, 0], [1, 1], [0, 1]]])[[0, 1, 2, 0, 2, 3]]
        return texture, self._shape(self.textured, quad, "3f 2f", ("p", "a"))

    @staticmethod
    def _alpha(png):
        return cv2.imdecode(png, cv2.IMREAD_UNCHANGED).shape[2] == 4

    def _camera(self, frame):
        azimuth = np.radians(90 + 2.5 * np.sin(2 * np.pi * frame / 1500))
        up = np.radians(self.ELEVATION)
        toward = np.array([np.cos(azimuth) * np.cos(up),
                           np.sin(azimuth) * np.cos(up), np.sin(up)])
        eye = self.TARGET + self.DISTANCE * toward
        forward = -toward * FLIP
        x = np.cross(forward, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        view = np.eye(4)
        view[:3, :3] = [x, np.cross(x, forward), -forward]
        view[:3, 3] = -view[:3, :3] @ (eye * FLIP)
        k = 1 / np.tan(np.radians(self.FIELD_OF_VIEW / 2))
        near, far = 20.0, 3000.0
        lens = np.array([[k * HEIGHT / TWIN_W, 0, 0, 0], [0, k, 0, 0],
                         [0, 0, (far + near) / (near - far),
                          2 * far * near / (near - far)], [0, 0, -1, 0]])
        return eye, toward, lens @ view

    def project(self, point, frame):
        """Where a floor-coordinate point (x, y, height) appears in the image."""
        q = self._camera(frame)[2] @ [point[0], -point[1], point[2], 1.0]
        return (q[0] / q[3] + 1) / 2 * TWIN_W, (1 - q[1] / q[3]) / 2 * HEIGHT

    def _draw_once(self, program, data, layout, names):
        data = data.copy()
        data[:, 1] *= -1
        shape = self._shape(program, data, layout, names)
        shape.render()
        shape.release()

    def draw(self, people, color_for, frame, selected=None):
        """Return the BGR image and, per person, where to write the name."""
        eye, toward, matrix = self._camera(frame)
        self.canvas.use()
        self.ctx.enable(self.gl.DEPTH_TEST)
        self.ctx.disable(self.gl.BLEND)
        self.ctx.clear(*[c / 255 for c in self.background[::-1]])
        for program in (self.textured, self.colored, self.lit):
            program["view"].write(matrix.T.astype("f4").tobytes())
        shown = [w for a, n, w in self.walls if (eye[:2] - a) @ n > 0]
        for texture, quad in [self.floor, *shown]:
            texture.use()
            quad.render()
        self.furniture.render()

        names, marks, bodies = {}, [], []
        for gid, person in people.items():
            bgr, pos = color_for(gid), person["pos"]
            rgb = np.array(bgr[::-1]) / 255.0
            marks += [trail(person["trail"], rgb),
                      ring(pos, 0, 17, 0.5, np.zeros(3), 0.5, 0.0),
                      ring(pos, 12.5, 15, 0.9, rgb, 0.95, 0.95)]
            if gid == selected:
                marks.append(ring(pos, 16.5, 20, 1.0, np.ones(3), 0.95, 0.95))
            bodies.append(figure(person, bgr))
            names[gid] = self.project([*pos, FIGURE_HEIGHT + 7], frame)
        if people:
            self.ctx.enable(self.gl.BLEND)
            self.canvas.depth_mask = False
            self._draw_once(self.colored, np.vstack(marks), "3f 4f", ("p", "a"))
            self.canvas.depth_mask = True
            self.ctx.disable(self.gl.BLEND)
            self.lit["eye"].value = tuple(toward * FLIP)
            data = np.vstack(bodies)
            data[:, 4] *= -1
            self._draw_once(self.lit, data, "3f 3f 3f", ("p", "b", "a"))
        self.ctx.copy_framebuffer(self.result, self.canvas)
        pixels = np.frombuffer(self.result.read(components=3, alignment=1), np.uint8)
        return pixels.reshape(HEIGHT, TWIN_W, 3)[::-1, :, ::-1].copy(), names


# ── CAMERA VIEWS ──────────────────────────────────────────────────────────────
def boxes_between(step, later, cam, part):
    """[(track key, box, id or None)] of one camera, `part` of the way to `later`."""
    found = []
    for key, box in step["boxes"].items():
        if key[0] == cam:
            gid = step["gids"][key]
            box = np.array(box) * (1 - part) + np.array(later.get(key, box)) * part
            found.append((key, box, gid if gid is not None and gid > 0 else None))
    return found


def draw_camera(image, cam, step, later, part, color_for, selected=None):
    """One enlarged camera image with boxes and names; `selected` stands out."""
    view = cv2.resize(image, (CAM_W, CAM_H), interpolation=cv2.INTER_CUBIC)
    scale = np.array([CAM_W / image.shape[1], CAM_H / image.shape[0]] * 2)
    names = []
    for _, box, gid in boxes_between(step, later, cam, part):
        x1, y1, x2, y2 = (box * scale).astype(int)
        color = color_for(gid) if gid else (130, 130, 130)
        width = 1 if not gid or selected not in (None, gid) else 3
        if gid and gid == selected:
            cv2.rectangle(view, (x1, y1), (x2, y2), WHITE, 7, cv2.LINE_AA)
        cv2.rectangle(view, (x1, y1), (x2, y2), color, width, cv2.LINE_AA)
        cv2.circle(view, ((x1 + x2) // 2, min(y2, CAM_H - 4)), 5,
                   (0, 255, 255), -1, cv2.LINE_AA)
        names.append((x1, y1, f"ID {gid}" if gid else "?", color))
    placed = []
    for x, y, text, color in sorted(names):
        (w, h), _ = cv2.getTextSize(text, FONT, 0.66, 1)
        x = int(np.clip(x - 1, 0, CAM_W - w - 14))
        y = max(y, h + 12)
        while any(abs(x - a) < w + 14 and abs(y - b) < h + 13 for a, b in placed):
            y += h + 14
        placed.append((x, y))
        label(view, text, x, y, color, 0.66)
    return view


def draw_names(image, names, color_for):
    placed = []
    for gid, (x, y) in sorted(names.items(), key=lambda n: n[1][1]):
        for _ in range(6):
            near = [b for a, b in placed if abs(a - x) < 62 and abs(b - y) < 30]
            if not near:
                break
            y = min(near) - 31
        placed.append((x, y))
        (w, _), _ = cv2.getTextSize(f"ID {gid}", FONT, 0.62, 1)
        label(image, f"ID {gid}", int(x - w / 2 - 7), int(y + 13), color_for(gid), 0.62)


# ── SCREEN ────────────────────────────────────────────────────────────────────
class DigitalTwin:
    """
    Collects tracking steps and returns finished screens, one per source frame.
    Screens come Motion.LOOKAHEAD steps late; call finish() for the last ones.
    """
    def __init__(self, sequence, floor_area, fps, stride, color_for):
        path = ASSETS_DIR / f"room_{sequence}.npz"
        if not path.exists():
            raise SystemExit(f"No 3-D room for sequence {sequence}: {path} is missing")
        self.room = RoomRenderer(path)
        self.motion = Motion(floor_area, fps, stride)
        self.fps, self.stride, self.color_for = fps, stride, color_for
        self.positions, self.steps, self.done = [], {}, 0

    def add(self, between, frames, dets, gids, tracks, total_ids):
        """
        between: camera images since the previous step, excluding `frames`
        tracks:  confirmed floor tracks; total_ids: global IDs given so far
        """
        k = len(self.positions)
        if k:
            self.steps[k - 1]["frames"] += between
        self.positions.append(self.motion.clean(
            {t.public_global_id: t.position for t in tracks}, k))
        boxes = {(d["cam_id"], d["track_id"]): d["bbox"] for d in dets}
        self.steps[k] = {"frames": [frames], "boxes": boxes, "total": total_ids,
                         "gids": {key: gids.get(key) for key in boxes}}
        while self.done + Motion.LOOKAHEAD <= k:
            yield from self._screens()

    def finish(self):
        while self.done < len(self.positions):
            yield from self._screens()

    def _screens(self):
        k = self.done
        step = self.steps.pop(k)
        later = self.steps.get(k + 1, {"boxes": {}})["boxes"]
        for i, frames in enumerate(step["frames"]):
            part, frame = i / self.stride, k * self.stride + i
            people = self.motion.advance(self.positions, k, part)
            yield np.hstack([self._cameras(frames, step, later, part),
                             self._twin(people, step, frame)])
        self.done += 1

    def _cameras(self, frames, step, later, part):
        tiles = []
        for cam, image in enumerate(frames):
            view = draw_camera(image, cam, step, later, part, self.color_for)
            bar = np.full((BAR_H, CAM_W, 3), BACKGROUND, np.uint8)
            put(bar, f"Camera {cam}", (12, 28), 0.7)
            tile = np.vstack([bar, view])
            tile[:, -2:] = BACKGROUND
            tiles.append(tile)
        return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])

    def _twin(self, people, step, frame):
        image, names = self.room.draw(people, self.color_for, frame)
        draw_names(image, names, self.color_for)
        seconds = int(frame / self.fps)
        put(image, "Digital twin", (28, 46), 1.05)
        put(image, f"{seconds // 60}:{seconds % 60:02d}   In the room: {len(people)}"
                   f"   Global IDs so far: {step['total']}", (28, 82), 0.64, GREY)
        put(image, "Seen by", (28, 908), 0.6, GREY)
        for n, gid in enumerate(people):
            x, y = 28 + (n % 2) * 318, 942 + (n // 2) * 36
            cams = sorted({c for (c, _), g in step["gids"].items() if g == gid})
            cv2.circle(image, (x + 9, y - 7), 9, self.color_for(gid), -1, cv2.LINE_AA)
            put(image, f"ID {gid}", (x + 28, y), 0.62)
            put(image, "  ".join(f"C{c}" for c in cams) or "no camera",
                (x + 100, y), 0.58, GREY)
        put(image, "Figures show position and direction, not real body poses",
            (28, HEIGHT - 16), 0.48, (140, 140, 146))
        return image
