"""
Compare the CoreML models with the PyTorch originals on real video frames.

Usage: python optimization/benchmarks/compare_coreml.py [--precision fp16]

Checks that both give the same boxes, features and embeddings, and times the
models alone. It does not measure tracking accuracy.
"""
import argparse
import sys
import time
from pathlib import Path

import coremltools as ct
import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.metrics import box_iou

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "optimization" / "export")]

from export_coreml import (DETECTOR_SIZE, MODELS_DIR, REID_SIZE,  # noqa: E402
                           DetectorWithFeatures)
from osnet import osnet_x1_0  # noqa: E402

# macOS 26.5 crashes when it compiles this YOLO model for the GPU.
UNITS = {"CPU": ct.ComputeUnit.CPU_ONLY,
         "CPU + Neural Engine": ct.ComputeUnit.CPU_AND_NE}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def sample_frames(per_camera):
    frames = []
    for cam in range(4):
        cap = cv2.VideoCapture(str(ROOT / "data" / f"6p-c{cam}.avi"))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for i in np.linspace(total * 0.1, total * 0.95, per_camera).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if ok:
                h, w = DETECTOR_SIZE
                frames.append(cv2.cvtColor(cv2.resize(frame, (w, h)),
                                           cv2.COLOR_BGR2RGB))
        cap.release()
    if not frames:
        raise SystemExit("No video frames. Run ./download_data.sh 6p")
    return frames


def crop_input(frame, box):
    x1, y1, x2, y2 = box.round().int().tolist()
    crop = frame[max(0, y1):y2, max(0, x1):x2]
    if min(crop.shape[:2]) < 10:
        return None
    crop = cv2.resize(crop, REID_SIZE[::-1]).astype(np.float32) / 255
    return ((crop - MEAN) / STD).transpose(2, 0, 1)[None]


def cosine(a, b):
    a, b = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def boxes_of(predictions):
    # A copy, because NMS changes its input.
    return non_max_suppression(torch.tensor(predictions), 0.25, 0.50, classes=[0])[0]


def median_ms(call, inputs, warmup=10, rounds=3):
    for x in inputs[:warmup]:
        call(x)
    times = []
    for _ in range(rounds):
        for x in inputs:
            start = time.perf_counter()
            call(x)
            times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times))


def torch_call(model, device):
    def call(x):
        with torch.inference_mode():
            # PyTorch on MPS gives wrong results for arrays in another memory order.
            out = model(torch.from_numpy(np.ascontiguousarray(x)).to(device))
            out = out if isinstance(out, tuple) else (out,)
            return [o.cpu().numpy() for o in out]
    return call


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--frames", type=int, default=15, help="frames per camera")
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    frames = sample_frames(args.frames)
    images = [Image.fromarray(f) for f in frames]
    tensors = [f.astype(np.float32).transpose(2, 0, 1)[None] / 255 for f in frames]
    yolo = torch_call(DetectorWithFeatures("yolo11s").to(device), device)
    osnet = torch_call(osnet_x1_0("msmt17").eval().to(device), device)
    expected = [yolo(t) for t in tensors]
    crops = [c for f, e in zip(frames, expected) for b in boxes_of(e[0])
             if (c := crop_input(f, b[:4])) is not None]
    embeddings = [osnet(c)[0] for c in crops]
    if not crops:
        raise SystemExit("The original detector found no people, nothing to compare")
    print(f"{len(frames)} frames, {len(crops)} person crops, {args.precision}\n")
    print(f"PyTorch {device}: YOLO {median_ms(yolo, tensors):.1f} ms, "
          f"OSNet {median_ms(osnet, crops):.1f} ms per crop\n")

    names = ("predictions", "features_8", "features_16", "features_32")
    for label, unit in UNITS.items():
        det = ct.models.MLModel(
            str(MODELS_DIR / f"yolo11s_{args.precision}.mlpackage"), compute_units=unit)
        reid = ct.models.MLModel(
            str(MODELS_DIR / f"osnet_x1_0_msmt17_{args.precision}.mlpackage"),
            compute_units=unit)
        people = matched = extra = 0
        ious, scores, feats = [], [], []
        for image, want in zip(images, expected):
            got = det.predict({"image": image})
            a, b = boxes_of(want[0]), boxes_of(got["predictions"])
            people += len(a)
            hits = 0
            if len(a) and len(b):
                iou, j = box_iou(a[:, :4], b[:, :4]).max(1)
                good = iou > 0.9
                hits = int(good.sum())
                ious += iou[good].tolist()
                scores += (a[good, 4] - b[j[good], 4]).abs().tolist()
            matched += hits
            extra += max(0, len(b) - hits)
            feats += [cosine(w, got[n]) for w, n in zip(want[1:], names[1:])]
        same = [cosine(w, reid.predict({"crop": c})["embedding"])
                for c, w in zip(crops, embeddings)]
        t_det = median_ms(lambda x: det.predict({"image": x}), images)
        t_reid = median_ms(lambda x: reid.predict({"crop": x}), crops)
        print(f"{label}: YOLO {t_det:.1f} ms, OSNet {t_reid:.1f} ms per crop")
        print(f"  boxes matched {matched}/{people}, extra {extra}, "
              f"mean IoU {np.mean(ious):.4f}, max score change {max(scores):.4f}")
        print(f"  lowest similarity: features {min(feats):.4f}, "
              f"embeddings {min(same):.4f} (median {np.median(same):.4f})\n")


if __name__ == "__main__":
    main()
