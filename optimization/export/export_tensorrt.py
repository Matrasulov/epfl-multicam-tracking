"""
Build TensorRT engines from the ONNX models, on the NVIDIA GPU that will run them.

Usage: python optimization/export/export_onnx.py
       python optimization/export/export_tensorrt.py [--precision fp16]

An engine works only with the GPU type and TensorRT version that built it.
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import tensorrt as trt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import onnx_models  # noqa: E402
from tensorrt_models import MAX_PEOPLE, MODELS_DIR  # noqa: E402

# Smallest, usual and largest input. The usual one is what the 360x288 videos give.
DETECTOR_SHAPES = ((1, 3, 160, 160), (1, 3, 256, 320), (1, 3, 640, 640))
REID_SHAPES = tuple((people, 3, 256, 128) for people in (1, 8, MAX_PEOPLE))


def to_fp16(path, shape):
    """
    TensorRT 11 takes the precision from the model, so convert that first. ModelOpt
    runs the model on an example to find layers that need to stay FP32.
    """
    from modelopt.onnx.autocast import convert_to_mixed_precision
    name = onnx.load(str(path)).graph.input[0].name
    example = np.random.default_rng(0).random(shape, np.float32)
    with tempfile.TemporaryDirectory() as folder:
        example_path = Path(folder) / "example.npz"
        np.savez(example_path, **{name: example})
        return convert_to_mixed_precision(str(path), low_precision_type="fp16",
                                          keep_io_types=True,
                                          calibration_data=str(example_path))


def build(name, shapes, precision):
    source = onnx_models.MODELS_DIR / f"{name}.onnx"
    if not source.exists():
        raise SystemExit(f"Missing {source}. Run optimization/export/export_onnx.py")
    model = to_fp16(source, shapes[1]) if precision == "fp16" else onnx.load(str(source))

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(model.SerializeToString()):
        raise SystemExit("\n".join(str(parser.get_error(i))
                                   for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    profile = builder.create_optimization_profile()
    profile.set_shape(network.get_input(0).name, *shapes)
    config.add_optimization_profile(profile)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise SystemExit(f"TensorRT could not build {name}")

    path = MODELS_DIR / f"{name}_{precision}.engine"
    path.write_bytes(engine)
    print(f"Saved {path.relative_to(ROOT)} ({path.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--detector", default="yolo11s")
    ap.add_argument("--reid", choices=("msmt17", "imagenet"), default="msmt17")
    ap.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    args = ap.parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    build(args.detector, DETECTOR_SHAPES, args.precision)
    build(f"osnet_x1_0_{args.reid}", REID_SHAPES, args.precision)


if __name__ == "__main__":
    main()
