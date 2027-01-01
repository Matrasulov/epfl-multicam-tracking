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
