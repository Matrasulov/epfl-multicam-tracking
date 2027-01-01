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
python optimization/benchmarks/compare_coreml.py       # compare the models alone
python optimization/benchmarks/track_coreml.py --sequence 6p --no-display \
    --output-dir outputs/opt_coreml                    # run the full tracker
python evaluate.py --tracks outputs/opt_coreml/6p_tracks.csv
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
