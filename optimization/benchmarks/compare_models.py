"""
Compare the converted models with the PyTorch originals on real video frames.

Usage: python optimization/benchmarks/compare_models.py coreml|onnx|tensorrt

Checks that both give the same boxes, features and embeddings, and times the
models alone. It does not measure tracking accuracy.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.metrics import box_iou

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "optimization" / "export")]

import coreml_models  # noqa: E402
import onnx_models  # noqa: E402
import tensorrt_models  # noqa: E402
from coreml_models import DETECTOR_SIZE, FEATURES  # noqa: E402
from detector import DetectorWithFeatures  # noqa: E402
from osnet import osnet_x1_0  # noqa: E402

REID_SIZE = (256, 128)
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
    # PyTorch on MPS gives wrong results for arrays in another memory order.
    return np.ascontiguousarray(((crop - MEAN) / STD).transpose(2, 0, 1)[None])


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
            out = model(torch.from_numpy(x).to(device))
            out = out if isinstance(out, tuple) else (out,)
            return [o.cpu().numpy() for o in out]
    return call


def coreml_calls(precision):
    """(label, detector, OSNet) for each processor; both take the PyTorch input."""
    import coremltools as ct
    det_path, reid_path = (
        coreml_models.MODELS_DIR / f"{name}_{precision}.mlpackage"
        for name in ("yolo11s", "osnet_x1_0_msmt17"))
    # macOS 26.5 crashes when it compiles this YOLO model for the GPU.
    for label, unit in (("CoreML, CPU", ct.ComputeUnit.CPU_ONLY),
                        ("CoreML, Neural Engine", ct.ComputeUnit.CPU_AND_NE)):
        det = ct.models.MLModel(str(det_path), compute_units=unit)
        reid = ct.models.MLModel(str(reid_path), compute_units=unit)

        def detect(x, det=det):
            pixels = (x[0].transpose(1, 2, 0) * 255).round().astype(np.uint8)
            out = det.predict({"image": Image.fromarray(pixels)})
            return [out[n] for n in ("predictions", *FEATURES)]

        yield label, detect, lambda c, reid=reid: reid.predict({"crop": c})["embedding"]


def onnx_calls(precision):
    det, reid = onnx_models.load("yolo11s"), onnx_models.load("osnet_x1_0_msmt17")
    provider = det.get_providers()[0].removesuffix("ExecutionProvider")
    yield (f"ONNX Runtime, {provider}", lambda x: det.run(None, {"image": x}),
           lambda c: reid.run(None, {"crops": c})[0])


def tensorrt_calls(precision):
    det = tensorrt_models.load("yolo11s", precision)
    reid = tensorrt_models.load("osnet_x1_0_msmt17", precision)

    def run(engine, x, names):
        out = engine(torch.from_numpy(x).cuda())
        return [out[n].cpu().numpy() for n in names]

    yield (f"TensorRT {precision}", lambda x: run(det, x, ("predictions", *FEATURES)),
           lambda c: run(reid, c, ("embeddings",))[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("backend", choices=("coreml", "onnx", "tensorrt"))
    ap.add_argument("--precision", choices=("fp16", "fp32"), default="fp16",
                    help="CoreML and TensorRT only")
    ap.add_argument("--frames", type=int, default=15, help="frames per camera")
    args = ap.parse_args()

    frames = sample_frames(args.frames)
    tensors = [np.ascontiguousarray(f.astype(np.float32).transpose(2, 0, 1)[None] / 255)
               for f in frames]
    # The reference runs on the CPU, where PyTorch is the most exact.
    yolo = torch_call(DetectorWithFeatures("yolo11s"), "cpu")
    osnet = torch_call(osnet_x1_0("msmt17").eval(), "cpu")
    expected = [yolo(t) for t in tensors]
    crops = [c for f, e in zip(frames, expected) for b in boxes_of(e[0])
             if (c := crop_input(f, b[:4])) is not None]
    if not crops:
        raise SystemExit("The original detector found no people, nothing to compare")
    embeddings = [osnet(c)[0] for c in crops]
    print(f"{len(frames)} frames, {len(crops)} person crops\n")

    def show_time(label, detect, embed):
        print(f"{label}: YOLO {median_ms(detect, tensors):.1f} ms, "
              f"OSNet {median_ms(embed, crops):.1f} ms per crop")

    show_time("PyTorch, CPU", yolo, osnet)
    gpu = ("mps" if torch.backends.mps.is_available() else
           "cuda" if torch.cuda.is_available() else None)
    if gpu:
        show_time(f"PyTorch, {gpu}",
                  torch_call(DetectorWithFeatures("yolo11s").to(gpu), gpu),
                  torch_call(osnet_x1_0("msmt17").eval().to(gpu), gpu))

    calls = {"coreml": coreml_calls, "onnx": onnx_calls,
             "tensorrt": tensorrt_calls}[args.backend]
    for label, detect, embed in calls(args.precision):
        people = matched = extra = 0
        ious, scores, feats = [], [], []
        for x, want in zip(tensors, expected):
            got = detect(x)
            a, b = boxes_of(want[0]), boxes_of(got[0])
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
            feats += [cosine(w, g) for w, g in zip(want[1:], got[1:])]
        if not ious:
            raise SystemExit(f"{label}: no box matches the original")
        same = [cosine(w, embed(c)) for c, w in zip(crops, embeddings)]
        show_time(label, detect, embed)
        print(f"  boxes matched {matched}/{people}, extra {extra}, "
              f"mean IoU {np.mean(ious):.4f}, max score change {max(scores):.4f}")
        print(f"  lowest similarity: features {min(feats):.4f}, "
              f"embeddings {min(same):.4f} (median {np.median(same):.4f})")


if __name__ == "__main__":
    main()
