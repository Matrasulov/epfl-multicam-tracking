"""
Score tracks against EPFL's ground truth on the floor plane.

Usage: python evaluate.py [--tracks outputs/6p_tracks.csv] [--gt data/gt_6p.txt]

EPFL labels people as cells of a floor grid. A prediction can match a person
when their floor distance is within --max-dist calibration units (one grid cell
is about 6.4 units). Metrics follow the CLEAR MOT and IDF1 definitions.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
TOP_VIEW = (358.0, 360.0)     # EPFL's published area for the 6p sequence
UNLABELED, OUTSIDE = -1, -2
MAIN_DISTANCE = 30


def load_gt(path):
    """
    Return {frame: {person: (x, y)}} for the labeled frames.

    -1 before a person's first position or after their last means they are not
    in the scene. A -1 in between is a missing label, so that frame is skipped.
    """
    rows = [list(map(int, ln.split()))
            for ln in Path(path).read_text().splitlines() if ln.strip()]
    if len(rows[0]) == 1:                             # format version line
        rows = rows[1:]
    n_frames, n_people, gw, gh, step, first, last = rows[0]
    labels = rows[1:]
    if len(labels) != n_frames or any(len(r) != n_people for r in labels):
        raise ValueError("unexpected ground-truth layout")

    frames = list(range(first, last + 1, step))
    span = {}
    for p in range(n_people):
        seen = [f for f in frames if labels[f][p] >= 0]
        if seen:
            span[p] = (seen[0], seen[-1])
    gt = {}
    for f in frames:
        inside = [p for p, (a, b) in span.items() if a <= f <= b]
        if any(labels[f][p] == UNLABELED for p in inside):
            continue
        gt[f] = {p: ((labels[f][p] % gw + 0.5) * TOP_VIEW[0] / gw,
                     (labels[f][p] // gw + 0.5) * TOP_VIEW[1] / gh)
                 for p in inside if labels[f][p] != OUTSIDE}
    return gt


def load_tracks(path):
    tracks, frames = defaultdict(dict), []
    with open(path) as f:
        for r in csv.DictReader(f):
            x, y = float(r["x"]), float(r["y"])
            frames.append(int(r["frame"]))
            if 0 <= x <= TOP_VIEW[0] and 0 <= y <= TOP_VIEW[1]:
                tracks[int(r["frame"])][int(r["id"])] = (x, y)
    return tracks, max(frames, default=-1)


def evaluate(gt, tracks, max_dist):
    n_gt = n_pred = tp = switches = 0
    last_id = {}
    overlap = defaultdict(int)
    for frame in sorted(gt):
        g, p = gt[frame], tracks.get(frame, {})
        n_gt += len(g)
        n_pred += len(p)
        dist = {(a, b): float(np.hypot(g[a][0] - p[b][0], g[a][1] - p[b][1]))
                for a in g for b in p}
        for pair, d in dist.items():
            if d <= max_dist:
                overlap[pair] += 1
        # CLEAR MOT: keep valid previous matches, then assign the rest.
        match = {}
        for a in g:
            b = last_id.get(a)
            if b not in match.values() and dist.get((a, b), np.inf) <= max_dist:
                match[a] = b
        ga = [a for a in g if a not in match]
        pb = [b for b in p if b not in match.values()]
        if ga and pb:
            cost = np.array([[dist[a, b] if dist[a, b] <= max_dist else 1e6
                              for b in pb] for a in ga])
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1e6:
                    match[ga[i]] = pb[j]
        for a, b in match.items():
            switches += a in last_id and last_id[a] != b
            last_id[a] = b
        tp += len(match)
    people = sorted({a for f in gt.values() for a in f})
    ids = sorted({b for f in gt for b in tracks.get(f, {})})
    idtp = 0
    if people and ids:
        m = np.array([[overlap[a, b] for b in ids] for a in people])
        idtp = int(m[linear_sum_assignment(-m)].sum())
    fp, fn = n_pred - tp, n_gt - tp
    return {"IDF1": 2 * idtp / max(1, n_gt + n_pred),
            "MOTA": 1 - (fp + fn + switches) / max(1, n_gt),
            "Precision": tp / max(1, n_pred), "Recall": tp / max(1, n_gt),
            "ID switches": switches, "FP": fp, "FN": fn,
            "People": len(people), "IDs": len(ids)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--tracks", default=ROOT / "outputs" / "6p_tracks.csv")
    ap.add_argument("--gt", default=ROOT / "data" / "gt_6p.txt")
    ap.add_argument("--max-dist", type=float, nargs="+", default=[20, 30, 40])
    ap.add_argument("--min-idf1", type=float,
                    help=f"fail if IDF1 at {MAIN_DISTANCE} units is lower (0 to 1), "
                         "or if the tracks do not cover every labeled frame")
    a = ap.parse_args()
    gt = load_gt(a.gt)
    tracks, last = load_tracks(a.tracks)
    scored = {f: v for f, v in gt.items() if f <= last}
    print(f"{len(scored)} of {len(gt)} labeled frames covered by the tracks")
    for d in a.max_dist:
        print(f"\nMax distance {d:g} units")
        for k, v in evaluate(scored, tracks, d).items():
            print(f"  {k:<12} {v:.1%}" if isinstance(v, float)
                  else f"  {k:<12} {v}")
    if a.min_idf1 is not None:
        idf1 = evaluate(scored, tracks, MAIN_DISTANCE)["IDF1"]
        if len(scored) < len(gt):
            raise SystemExit("\nFAILED: the tracks stop before the last labeled frame")
        if idf1 < a.min_idf1:
            raise SystemExit(f"\nFAILED: IDF1 {idf1:.1%} is below {a.min_idf1:.1%}")
        print(f"\nPassed: IDF1 {idf1:.1%} is at least {a.min_idf1:.1%}")


if __name__ == "__main__":
    main()
