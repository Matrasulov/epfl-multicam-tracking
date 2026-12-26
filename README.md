# Multi-Camera Person Tracking on the EPFL Laboratory Sequences

Tracks people across four overlapping cameras and gives each person one global
ID. YOLO11s detects people, BoT-SORT tracks them within each camera, and
ground-plane homographies plus OSNet appearance features link them across
cameras. The output video shows the four views and a bird's-eye floor map.

## Demo

[**Watch the inference video**](https://drive.google.com/file/d/1IbJr09raAskdt324BZVBCLHoaLwEsEk7/view)
(1:58, 6-person sequence, default settings)

It shows the full run, including a known error: a false seventh ID appears on the
bird's-eye map at about 1:47. Original footage (c) CVLab - EPFL.

## Pipeline

```text
 Camera 0     Camera 1     Camera 2     Camera 3
     └────────────┴─────┬──────┴────────────┘
                        ▼
 1. READ FRAMES     all 4 cameras in step, every 5th frame
                        ▼
 2. YOLO11s         finds people (320 px, confidence 0.25)
                        ▼
 3. BoT-SORT        tracks people within each camera
                        ▼
            ┌───────────┴───────────┐
            ▼                       ▼
 4a. CALIBRATION             4b. OSNet (MSMT17)
 foot point → floor          person crop → appearance
 position                    features
            └───────────┬───────────┘
                        ▼
 5. GROUPING        merges nearby detections from different
                    cameras into one person
                        ▼
 6. FLOOR TRACKER   Kalman filter predicts movement;
                    Hungarian matching uses position + appearance
                        ▼
 7. GLOBAL ID       checks lost and existing people first,
                    then creates a new ID if none match
                        ▼
 OUTPUT             annotated video + bird's-eye map + tracks CSV
```

Best result on the 6-person sequence: **96.8% IDF1, 93.7% MOTA, 0 ID switches**,
with 7 global IDs for 6 people. It runs at about 0.86x real time on an Apple M1
Pro. See [Evaluation](#evaluation) and [BENCHMARK.md](BENCHMARK.md).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./download_data.sh          # 4 people, about 410 MB; slow server, re-run to resume
./download_data.sh 6p       # 6 people, about 310 MB, with ground truth
```

The YOLO11s and OSNet weights download automatically on first run if missing.

## Run

```bash
python inference_multiview.py                              # 4 people, with preview
python inference_multiview.py --sequence 6p --no-display   # 6 people, no window
python evaluate.py                                         # score the 6p run
python benchmark.py                                        # compare all setups
```

Each run writes `outputs/<sequence>_output.mp4` and
`outputs/<sequence>_tracks.csv`. By default every 5th frame is processed;
`--stride 1` uses every frame. Cameras are read in lockstep and the tracker uses
video time, so results do not depend on processing speed. CUDA, Apple MPS or CPU
is selected automatically.

## Evaluation

EPFL provides ground truth for the 6-person sequence, labeled every 25 frames,
but not for the 4-person one. `evaluate.py` reports IDF1, MOTA, precision, recall
and ID switches on the floor plane.

Results on the 6-person sequence (119 labeled frames, match distance 30 floor
units, every 5th frame, Apple MPS):

| Detector | OSNet weights | IDF1 | MOTA | Precision | Recall | ID switches | IDs |
|---|---|---|---|---|---|---|---|
| YOLO11s | ImageNet | 86.0% | 91.4% | 97.6% | 95.0% | 6 | 6 |
| YOLO26m | ImageNet | 89.4% | 92.6% | 97.0% | 96.4% | 4 | 8 |
| YOLO11s (default) | MSMT17 (default) | **96.8%** | **93.7%** | 98.5% | 95.2% | 0 | 7 |
| YOLO26m | MSMT17 | 95.7% | 91.4% | 96.2% | 95.2% | 0 | 7 |

Select a combination with `--detector yolo11s|yolo26m` and
`--reid msmt17|imagenet`. Predictions outside EPFL's labeled floor area are not
scored. This is one short sequence in one room. Every combination still creates
extra IDs: with MSMT17 weights, 7 IDs for 6 people, and 5 IDs for 4 people on the
4-person sequence, which has no ground truth.

## Files

| Path | Purpose |
|---|---|
| `inference_multiview.py` | Entry point: capture, detection, display, recording |
| `multiview_fusion.py` | Cross-camera association and global IDs |
| `floor_tracker.py` | Floor-plane Kalman tracks and feature banks |
| `calibration.py` | Homography loading and foot-point projection |
| `osnet.py` | OSNet re-identification model |
| `evaluate.py` | Accuracy against EPFL ground truth |
| `benchmark.py` | Runs and scores all model combinations; writes `BENCHMARK.md` |
| `botsort.yaml` | Per-camera tracker settings |
| `download_data.sh` | Fetches EPFL videos, calibration and ground truth into `data/` |

## Dataset and credits

- [EPFL CVLab multi-camera sequences](https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/),
  Laboratory sequences. Videos, calibration and ground truth are copyrighted by
  CVLab - EPFL and available for research purposes. If you publish results, cite:
  F. Fleuret, J. Berclaz, R. Lengagne, P. Fua, "Multi-Camera People Tracking with
  a Probabilistic Occupancy Map", IEEE TPAMI 30(2), 267-282, 2008.
- OSNet: [deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid)
- YOLO: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
