# Model optimization

Work on making the detector (YOLO11s) and the re-identification model (OSNet)
smaller and faster without losing tracking accuracy.

| Folder | Contents |
|---|---|
| `export/` | Scripts that convert the PyTorch weights to other formats |
| `quantization/` | Scripts that reduce precision, such as FP16 and INT8 |
| `benchmarks/` | Speed and accuracy comparisons with the original models |
| `models/` | Converted models; kept out of Git |

The original weights stay in `weights/`. The accuracy baseline is in
[BENCHMARK.md](../BENCHMARK.md).

## CoreML (Mac)

```bash
pip install -r requirements.txt -r optimization/requirements-coreml.txt
python optimization/export/export_coreml.py            # convert both models
python optimization/benchmarks/compare_models.py coreml # compare the models alone
python inference_multiview.py --sequence 6p --no-display --backend coreml
python evaluate.py                                     # score the run
```

Full tracker, 6-person sequence, every 5th frame, Apple M1 Pro with macOS 26.5.1,
one run each:

| Models | Time | Real-time factor | IDF1 | MOTA | ID switches | IDs |
|---|---|---|---|---|---|---|
| PyTorch (MPS) | 131 s | 0.90x | 96.8% | 93.7% | 0 | 6 |
| CoreML FP16 (Neural Engine) | 49 s | 2.41x | 96.2% | 92.6% | 0 | 6 |

Models alone, median time per call including the transfer of data:

| Models | YOLO11s, one frame | OSNet, one person |
|---|---|---|
| PyTorch (MPS) | 13.4 ms | 26.6 ms |
| CoreML FP16 (CPU) | 8.4 ms | 4.5 ms |
| CoreML FP16 (Neural Engine) | 1.6 ms | 1.1 ms |

The tracker gives PyTorch all crops of a step at once, so its real cost per person
is lower than in this table.

- The exported detector also returns the feature maps that BoT-SORT uses. Without
  them, Ultralytics switches to a different appearance model.
- The models run on the Neural Engine. CoreML crashes on macOS 26.5.1 when it
  compiles this YOLO model for the GPU.
- Only YOLO11s is supported. YOLO26 has no separate NMS step.
- The input size is fixed for 360x288 videos.

## ONNX (any computer)

```bash
pip install -r requirements.txt -r optimization/requirements-onnx.txt
python optimization/export/export_onnx.py              # convert both models
python optimization/benchmarks/compare_models.py onnx  # compare the models alone
python inference_multiview.py --sequence 6p --no-display --backend onnx
python evaluate.py                                     # score the run
```

With ONNX Runtime on the CPU of the same M1 Pro, the full tracker takes 129 s and
scores the same as PyTorch: 96.8% IDF1, 93.7% MOTA, 0 ID switches and 6 IDs.

| Models alone, on the CPU | YOLO11s, one frame | OSNet, one person |
|---|---|---|
| PyTorch | 37.2 ms | 23.2 ms |
| ONNX Runtime | 18.1 ms | 9.4 ms |

- On a Mac, CoreML is faster. ONNX is for computers without a supported GPU, and a
  step towards TensorRT.
- Any video size works, and OSNet takes all people of a step at once.
- An NVIDIA GPU is used if `onnxruntime-gpu` is installed. OSNet then always gets 16
  images at once, because ONNX Runtime spends seconds on tuning for each new batch
  size. The full tracker is not faster than PyTorch there; see below.

## TensorRT (NVIDIA GPU)

Run everything on the computer that will use the engines:

```bash
pip install -r requirements.txt -r optimization/requirements-tensorrt.txt
python optimization/export/export_onnx.py
python optimization/export/export_tensorrt.py              # build both engines
python optimization/benchmarks/compare_models.py tensorrt  # compare the models alone
python inference_multiview.py --sequence 6p --no-display --backend tensorrt
python evaluate.py                                         # score the run
```

RTX 5090, TensorRT 11.2, PyTorch 2.13. Models alone, median time per call including
the transfer of data:

| Models | YOLO11s, one frame | OSNet, one person |
|---|---|---|
| PyTorch (CUDA) | 3.3 ms | 4.5 ms |
| ONNX Runtime (CUDA) | 2.1 ms | 1.8 ms |
| TensorRT FP32 | 1.4 ms | 0.8 ms |
| TensorRT FP16 | 0.9 ms | 0.7 ms |

Full tracker, 6-person sequence, every 5th frame, median of three runs on a server
whose CPU was also busy with other work:

| Models | Time | IDF1 | MOTA | ID switches | IDs |
|---|---|---|---|---|---|
| PyTorch (CUDA) | 54 s | 96.1% | 92.4% | 0 | 6 |
| ONNX Runtime (CUDA) | 60 s | 96.6% | 93.3% | 0 | 6 |
| TensorRT FP16 | 43 s | 96.8% | 93.7% | 0 | 7 |

- The full tracker gains much less than the models, because most of the time goes to
  steps on the CPU: camera motion estimation in BoT-SORT, preparing the crops and
  writing the video.
- TensorRT creates a seventh ID in the last four steps of the video, in every run and
  also with FP32.
- An engine works only with the GPU type and TensorRT version that built it.
- TensorRT 11 takes the precision from the model, so ModelOpt first converts the ONNX
  file to FP16.
