# Multi-Camera Person Tracking on the EPFL Laboratory Sequences

Tracks people across four overlapping cameras and gives each person one global
ID. On the 6-person sequence it reaches **96.8% IDF1, 0 ID switches, 6 IDs for 6
people** ([details and limits](#evaluation)). YOLO11s detects people, BoT-SORT tracks them within each camera, and
ground-plane homographies plus OSNet appearance features link them across
cameras. The output video shows the four views next to a bird's-eye floor map or a 3D digital
twin of the room. A [desktop app](#desktop-app) plays the result with the digital twin and
shows front, side and back photos of each person.

## Demo

![The desktop app playing the 6-person sequence. Each of the six people is selected in turn: they are highlighted in the four camera views and the 3D digital twin, and the photo gallery shows their front, side and back.](docs/app.gif)

The [desktop app](#desktop-app), selecting each of the six people in turn. The photo
gallery at the bottom right collects each person's best front, side and back views
from all four cameras.

[**Watch the inference video**](https://drive.google.com/file/d/1swR3XEpadgsydTmrvOHF5av9ChpiHu_G/view)
(1:58, 6-person sequence, default settings with `--digital-twin`)

It shows the full run: 6 people, 6 global IDs. The four camera views are on the left,
and a 3D digital twin of the room is on the right, with a figure for each person. The
figures show position and direction, not real body poses. The list below the room shows
which cameras (C0 to C3) see each person. The shared video is reduced to 8 frames per
second to keep it small. Original footage (c) CVLab - EPFL.

## Desktop app

![The app: four camera views with ID boxes, a 3D digital twin of the room with a figure for each person, and front, side and back photos of the selected person. Below are a timeline and one button per ID.](docs/app.jpg)

```bash
pip install -r requirements.txt -r requirements-app.txt
./download_data.sh 6p
python app.py
```

The first time, click **Process video**. This took about 3 minutes on an Apple M1
Pro. After that, the app opens the saved result right away.

- **Choose a person** with an ID button, or by clicking them in a camera view or in
  the digital twin. They are highlighted everywhere.
- **Photos** show the person's front, side and back, with up to five to choose from
  for each. Click a large photo to go to that moment in the video.
- **Timeline**: the colored part shows when the person is in the room, and the white
  lines mark the photos.
- **Keyboard**: Space plays or pauses, and the left and right arrows move one second.

**Digital twin.** The room was measured once from empty video frames with
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), which runs on
PyTorch. SciPy and NumPy aligned it to EPFL's calibration, and OpenCV, SciPy and NumPy
colored it from the four cameras. The furniture was then modeled by hand. ModernGL
(OpenGL) draws the room and the figures. The figures show each
person's tracked position and direction; their walk is an animation, not a measured
body pose.

**Photo gallery.** Photos are chosen by walking direction, appearance and sharpness.
YOLO11-pose then checks the view, so a front photo has to show the face. Tracking
does not use the photos, so its results stay the same.

The app and digital twin work only with the 6-person sequence, which is the one with
a 3D room model. They run directly on your computer, not in Docker.

## Pipeline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/pipeline-dark.svg">
  <img alt="Pipeline: four cameras are read in step, YOLO11s detects people and BoT-SORT tracks them in each camera. Calibration gives floor positions and OSNet gives appearance features. Grouping, the floor tracker and global ID matching combine the cameras, producing an annotated video and floor tracks." src="docs/pipeline-light.svg">
</picture>

YOLO11s and BoT-SORT run on each camera separately. Floor position and appearance
are then used to link the same person across cameras. Before creating a new
global ID, the tracker checks people it already knows, including recently lost
ones, and ignores positions outside the room. Finally, a box that clearly looks like
another person gets that person's ID, or none. This does not change the tracks.

Best result on the 6-person sequence: **96.8% IDF1, 93.7% MOTA, 0 ID switches**,
with 6 global IDs for 6 people. It runs at about 0.90x real time on an Apple M1
Pro. See [Evaluation](#evaluation) and [BENCHMARK.md](BENCHMARK.md).

### Full system

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/system-dark.svg">
  <img alt="Full system in six parts. In each camera: videos are read in step, YOLO11s finds people and BoT-SORT tracks them. Where and who: a homography gives floor positions and OSNet gives appearance features. Combine the cameras: grouping, floor tracker, global ID and label check. Results: tracks CSV, evaluation, tracking video, run data and photo gallery. 3D digital twin: Depth Anything 3 on PyTorch measured the empty room once, the room was modeled with SciPy, OpenCV and NumPy, and ModernGL draws it. The results are shown in the digital twin video and the desktop app." src="docs/system-light.svg">
</picture>

For an interactive version with links to the code, download
[`docs/system.html`](docs/system.html) and open it in a browser.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./download_data.sh          # 4 people, about 410 MB; slow server, re-run to resume
./download_data.sh 6p       # 6 people, about 310 MB, with ground truth
```

The YOLO11s, YOLO11-pose and OSNet weights download automatically when first needed.

## Run

```bash
python inference_multiview.py                              # 4 people, with preview
python inference_multiview.py --sequence 6p --no-display   # 6 people, no window
python inference_multiview.py --sequence 6p --digital-twin # also save a video with the 3D room
python inference_multiview.py --sequence 6p --gallery      # also save photos of each person
python inference_multiview.py --sequence 6p --backend coreml # faster on a Mac, see below
python evaluate.py                                         # score the 6p run
python benchmark.py                                        # compare all setups
```

Each run writes `outputs/<sequence>_output.mp4` and
`outputs/<sequence>_tracks.csv`. By default every 5th frame is processed;
`--stride 1` uses every frame, but it is over four times slower and less accurate
here (90.4% IDF1 instead of 96.8%), so the default is recommended. Cameras are read in lockstep and the tracker uses
video time, so results do not depend on processing speed. CUDA, Apple MPS or CPU
is selected automatically.

On a Mac, `--backend coreml` runs the models on the Neural Engine. On an Apple M1 Pro
the 6-person sequence then takes 49 s instead of 131 s (2.41x real time instead of
0.90x), with 96.2% IDF1 instead of 96.8% and still no ID switches. It needs
[a one-time model conversion](optimization/README.md#coreml-mac).

`--backend onnx` runs the models with ONNX Runtime, for computers without a supported
GPU. It gives the same scores as PyTorch; see
[the setup](optimization/README.md#onnx-any-computer).

`--backend tensorrt` is for NVIDIA GPUs. On an RTX 5090 the models alone run 4 to 6
times faster than with PyTorch, and the whole tracker 1.3 times, because the rest runs
on the CPU. See [the setup and limits](optimization/README.md#tensorrt-nvidia-gpu).

## Docker

```bash
docker compose run --rm download    # 6 people; add "4p" for the other sequence
docker compose run --rm track       # add options such as: --sequence 6p --stride 1
docker compose run --rm evaluate
```

Videos, weights and results stay in `data/`, `weights/` and `outputs/` on your
computer. The image runs on the CPU. Docker cannot use the Apple GPU, so on a Mac
the [direct setup](#setup) is faster.

On Linux, create the folders first and run as your own user:

```bash
mkdir -p data weights outputs
export HOST_UID=$(id -u) HOST_GID=$(id -g)
```

For an NVIDIA GPU with the NVIDIA Container Toolkit (not tested yet):

```bash
docker compose -f compose.yaml -f compose.gpu.yaml run --rm --build track
```

## Evaluation

EPFL provides ground truth for the 6-person sequence, labeled every 25 frames,
but not for the 4-person one. `evaluate.py` reports IDF1, MOTA, precision, recall
and ID switches on the floor plane.

Results on the 6-person sequence (119 labeled frames, match distance 30 floor
units, every 5th frame, Apple MPS):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/benchmark-dark.svg">
  <img alt="Dot chart of the table below. All setups create 6 global IDs for 6 people. Three reach about 97% IDF1 with 0 ID switches; YOLO11s with ImageNet weights reaches 74% with 6." src="docs/benchmark-light.svg">
</picture>

| Detector | OSNet weights | IDF1 | MOTA | Precision | Recall | ID switches | IDs |
|---|---|---|---|---|---|---|---|
| YOLO11s | ImageNet | 74.0% | 90.3% | 98.0% | 93.5% | 6 | 6 |
| YOLO26m | ImageNet | **97.0%** | **94.1%** | 98.7% | 95.4% | 0 | 6 |
| YOLO11s (default) | MSMT17 (default) | 96.8% | 93.7% | 98.7% | 95.0% | 0 | 6 |
| YOLO26m | MSMT17 | 96.9% | 93.9% | 98.7% | 95.2% | 0 | 6 |

The top three are too close to rank on one sequence. YOLO11s is the default because
it is faster. Results vary slightly between processors: on GitHub's x86
machines the default scores 96.1% IDF1 and 92.4% MOTA, with 2 ID switches and 6 IDs.

Select a combination with `--detector yolo11s|yolo26m` and
`--reid msmt17|imagenet`. Predictions outside EPFL's labeled floor area are not
scored. The scores measure floor positions, not the labels on the camera boxes. When
people overlap in a view, a box can briefly get the wrong ID. Each label is therefore
checked against the person's usual appearance, which lowered wrong labels on this
sequence from about 2.8% to 0.2% of boxes. This is an estimate from the same
appearance features, supported by a check by eye, because EPFL does not label boxes. This is one short sequence in one room.

The sequence starts with one person, which makes it easier. Starting at five later
points, with several people already in the room, gives 93% IDF1 on average (91% to
94%); these five runs used saved detections. Boxes from different cameras are grouped
only within a fifth of the room's shorter side. That limit was chosen on this room, so
check it on yours.

The default also gives 4 IDs for 4 people on the 4-person sequence, which has no
ground truth. The rules against extra IDs were developed on these two sequences, so
test them on your own footage.

## Tests and CI

```bash
pip install -r requirements-dev.txt
ruff check . && pytest
```

The tests use made-up data, so they need no videos or weights. The exception is
`tests/test_app.py`, which is skipped until the app has processed the recording.

| Workflow | When | What |
|---|---|---|
| `ci.yml` | Every push | Lint, tests, Docker image build and start |
| `accuracy.yml` | Mondays, or by hand | Full 6-person run on a CPU; fails if IDF1 is below 93% |
| `release.yml` | Version tag such as `v1.0.0` | Runs CI, then publishes the image to `ghcr.io` |

## Files

| Path | Purpose |
|---|---|
| `app.py` | Desktop app |
| `session.py` | Saves a run and plays it back in the app |
| `digital_twin.py`, `assets/room_6p.npz` | 3D room and figures |
| `gallery.py` | Chooses front, side and back photos |
| `inference_multiview.py` | Entry point: capture, detection, display, recording |
| `multiview_fusion.py` | Cross-camera association and global IDs |
| `floor_tracker.py` | Floor-plane Kalman tracks and feature banks |
| `calibration.py` | Homography loading and foot-point projection |
| `coreml_models.py` | CoreML versions of both models, for `--backend coreml` |
| `onnx_models.py` | ONNX versions of both models, for `--backend onnx` |
| `tensorrt_models.py` | TensorRT versions of both models, for `--backend tensorrt` |
| `osnet.py` | OSNet re-identification model |
| `optimization/` | Model conversion and speed comparisons |
| `evaluate.py` | Accuracy against EPFL ground truth |
| `benchmark.py` | Runs and scores all model combinations; writes `BENCHMARK.md` |
| `tests/` | Tests for tracking, scoring, the digital twin, the gallery and the app |
| `docs/system.html` | Interactive diagram of the full system |
| `docs/plot_benchmark.py` | Draws the benchmark chart from `BENCHMARK.md` |
| `Dockerfile`, `compose.yaml`, `compose.gpu.yaml` | Docker setup |
| `requirements-app.txt` | Extra package for the desktop app |
| `constraints.txt` | Exact versions used by Docker and CI |
| `botsort.yaml` | Per-camera tracker settings |
| `download_data.sh` | Fetches EPFL videos, calibration and ground truth into `data/` |

## Dataset and credits

- [EPFL CVLab multi-camera sequences](https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/),
  Laboratory sequences. Videos, calibration and ground truth are copyrighted by
  CVLab - EPFL and available for research purposes. If you publish results, cite:
  F. Fleuret, J. Berclaz, R. Lengagne, P. Fua, "Multi-Camera People Tracking with
  a Probabilistic Occupancy Map", IEEE TPAMI 30(2), 267-282, 2008.
- OSNet: [deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid) (MIT)
- YOLO: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
- Room measurement: [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3),
  DA3-BASE model (Apache-2.0)

## License

Copyright (C) 2026 Akbarjon Matrasulov

The code is licensed under the [GNU Affero General Public License v3.0](LICENSE)
(AGPL-3.0), the same license as Ultralytics YOLO, which it uses. The OSNet code in
`osnet.py` is based on deep-person-reid; its MIT notice is in that file.

The license does not cover EPFL's material: the videos, calibration and ground truth,
and the footage shown in `docs/app.gif`, `docs/app.jpg`, the demo video and the room
textures in `assets/room_6p.npz`. These remain under EPFL's terms (see above).
