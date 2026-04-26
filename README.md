# Tennis Computer Vision Analysis Pipeline

**Zero labeling. No trackers. Production-ready.**

---

## Architecture

```
Video Frame
    │
    ▼
┌─────────────────────────────┐
│  RT-DETR v2  (out-of-box)  │  ← Pretrained on COCO, detects persons + sports ball
│  PekingU/rtdetr_v2_r50vd   │    No fine-tuning, no labeling required
└────────────┬────────────────┘
             │  person_boxes, ball_boxes
             ▼
┌─────────────────────────────┐
│  CourtSideAssigner          │  ← THE TRICK: no tracker needed
│  (spatial heuristic)        │    Sort persons by horizontal center → left/right player
└────────────┬────────────────┘
             │  [("left", box), ("right", box)]
             ▼
┌─────────────────────────────┐
│  ViTPose  (per-frame crop)  │  ← 17-keypoint COCO pose on each player crop
│  usyd-community/vitpose-*   │    Applied independently, no temporal memory
└────────────┬────────────────┘
             │  keypoints (17, 3): x, y, confidence
             ▼
       FrameResult → Annotated Video / Analytics
```

---

## Why No Tracker?

Traditional tracking (SORT, DeepSORT, ByteTrack) solves the **identity problem**:
"Is this person in frame 100 the same as in frame 99?"

For a fixed-camera tennis broadcast, the identity problem reduces to:
> "Which side of the court is this person on?"

The court is divided by the net. The camera doesn't move. So spatial position
**is** identity. We sort detected persons by their horizontal center (`cx`) and
label the leftmost as `"left"` and the rightmost as `"right"` — consistently,
every single frame, independently.

**Benefits:**
- No re-ID model needed
- No ID-switch bugs
- No tracker hyperparameter tuning
- Robust to occlusion (each frame is independent)
- Works even on sparse frames (skip_frames > 1)

---

## Models Used

### RT-DETR v2 (Real-Time Detection Transformer)
- **What it is**: End-to-end object detector using a transformer decoder
- **Why it works out of the box**: Pretrained on COCO 80 classes, which includes:
  - `person` (class 0) → detects players, ball boys, umpire
  - `sports ball` (class 32) → detects tennis ball (when visible/unblurred)
- **No labeling required**: We filter COCO outputs by class and confidence
- **Speed**: r18vd ≈ 60fps, r50vd ≈ 40fps, r101vd ≈ 25fps on GPU

### ViTPose (Vision Transformer for Pose Estimation)
- **What it is**: Pure ViT backbone for human pose estimation
- **17 COCO keypoints**: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles
- **Applied per-crop**: Each detected player's bounding box is cropped and fed independently
- **Why ViT**: Captures long-range spatial dependencies better than CNN-based approaches
- **Models**: base-simple (fastest) → base → large → huge (most accurate)

---

## Installation

```bash
pip install -r requirements.txt
```

For GPU support, install the matching CUDA version of PyTorch:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## Interactive Interface

Launch the local Streamlit interface:

```bash
streamlit run ui_app.py
```

The UI lets you:
- upload a tennis video or choose a bundled sample
- tune thresholds, exclusion zones, model resolution, and frame skipping
- run the full pipeline without memorizing CLI flags
- view the annotated output video, movement overlay, and shot snapshots

Generated files are saved under `output/runs/<timestamp>_<id>/`.

For in-browser playback, the UI generates an H.264 web copy when
`imageio-ffmpeg` is installed from `requirements.txt`.

### Stroke Classifier Pipeline

The project includes a feature-based ML pipeline for classifying detected shots
as `forehand`, `backhand`, or `volley`.

Recommended dataset: download THETIS and point the indexer at its `VIDEO_RGB`
folder. The helper maps THETIS subclasses into the three project classes:

- forehand: `foreflat`, `foreopen`, `fslice`
- backhand: `backhand`, `backhand2h`, `bslice`
- volley: `fvolley`, `bvolley`

```bash
python prepare_stroke_dataset.py \
    --rgb-root /path/to/THETIS/VIDEO_RGB \
    --output data/stroke_videos.csv

python extract_stroke_features.py \
    --index data/stroke_videos.csv \
    --output data/stroke_features.csv

python train_stroke_classifier.py \
    --features data/stroke_features.csv \
    --model models/stroke_classifier.joblib
```

After training, enable **Classify strokes** in the Streamlit sidebar, or run:

```bash
python tennis_analyzer.py \
    --input inputs/sample_1080.mp4 \
    --output output/annotated.mp4 \
    --stroke-classifier \
    --stroke-model models/stroke_classifier.joblib
```

Each run saves `stroke_predictions.json` when stroke predictions are produced.

---

## Usage

### Process a video file
```bash
python tennis_analyzer.py \
    --input match_clip.mp4 \
    --output output/analyzed.mp4 \
    --rtdetr PekingU/rtdetr_v2_r50vd \
    --vitpose usyd-community/vitpose-base-simple \
    --skip 1
```

### Live webcam
```bash
python tennis_analyzer.py --input 0
```

### Skip frames for speed (e.g. process every 2nd frame)
```bash
python tennis_analyzer.py --input match.mp4 --output out.mp4 --skip 2
```

### Disable pose estimation (detection only, much faster)
```bash
python tennis_analyzer.py --input match.mp4 --output out.mp4 --no-pose
```

### Programmatic use
```python
from tennis_analyzer import TennisAnalysisPipeline, TennisAnalytics

pipeline = TennisAnalysisPipeline(
    rtdetr_model  = "PekingU/rtdetr_v2_r50vd",
    vitpose_model = "usyd-community/vitpose-base-simple",
    device        = "cuda",
)

results = pipeline.process_video("match.mp4", "output/out.mp4", skip_frames=2)

# Analytics
analytics = TennisAnalytics.summary(results, fps=30)
positions = TennisAnalytics.player_positions(results)
ball_traj = TennisAnalytics.ball_trajectory(results)
wrist_vel = TennisAnalytics.wrist_velocities(results)
```

---

## Output

### Visual annotations per frame:
- **Bounding box** per player (left=yellow, right=blue)
- **17-keypoint skeleton** drawn on each player
- **Ball detection** with confidence score
- **HUD overlay**: frame index, player count, inference time

### Analytics extracted:
- `player_positions()` → time-series of player locations → heatmaps
- `ball_trajectory()` → ball path for rally analysis
- `wrist_velocities()` → right-wrist speed proxy for swing detection
- `summary()` → overall stats (detection rates, FPS, etc.)

---

## Model Options

| RT-DETR Model             | Speed (GPU) | COCO AP |
|---------------------------|-------------|---------|
| rtdetr_v2_r18vd           | ~60 fps     | 48.9    |
| rtdetr_v2_r50vd (default) | ~40 fps     | 53.4    |
| rtdetr_v2_r101vd          | ~25 fps     | 54.3    |

| ViTPose Model                      | Speed | AP (COCO) |
|------------------------------------|-------|-----------|
| vitpose-base-simple (default)      | fast  | 73.5      |
| vitpose-base                       | med   | 75.8      |
| vitpose-large                      | slow  | 78.3      |
| vitpose-huge                       | slowest | 79.1    |

---

## Limitations & Extensions

| Limitation | Solution |
|---|---|
| Ball detection unreliable at high speed | Add specialized ball detector (TrackNet) |
| Court-side assignment fails in doubles | Extend assigner to 4 players |
| No temporal smoothing of keypoints | Add Kalman filter on keypoints only (not for ID) |
| ViTPose slow on CPU | Use vitpose-base-simple or skip_frames > 1 |

---

## File Structure

```
tennis_analysis/
├── tennis_analyzer.py      # Main pipeline: RT-DETR + CourtSideAssigner + ViTPose
├── utils/
│   └── visualize.py        # Heatmaps, ball trail, dashboard
├── requirements.txt
├── README.md
└── output/                 # Generated videos and images
```
