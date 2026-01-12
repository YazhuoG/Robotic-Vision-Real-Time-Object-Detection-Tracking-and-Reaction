# Notebook-Driven Real-Time Object Detection, Tracking, and Reaction

A complete robotic computer vision pipeline implemented in Jupyter notebooks for learning and experimentation.

## Overview

This project demonstrates an end-to-end vision system for robotics using:
- **Detection**: YOLOv8 for real-time object detection
- **Tracking**: SORT (Simple Online and Realtime Tracking) for multi-object tracking
- **Reaction**: Reactive controller converting perception to robot commands
- **Metrics**: Real-time FPS and latency measurement

All functionality is implemented in runnable Jupyter notebooks, ideal for learning and rapid prototyping.

## Features

- YOLOv8 object detection with configurable models
- SORT tracking with Kalman filtering and stable IDs
- Reactive controller for person-following behavior
- Real-time performance metrics (FPS, latency)
- Video export with overlays (bounding boxes, IDs, commands)
- Progressive learning notebooks (00-04)
- GPU/CPU automatic fallback
- Configurable parameters via YAML

## Demo

The complete pipeline (`notebooks/04_full_demo.ipynb`) processes video:

```
Video Input → YOLOv8 Detection → SORT Tracking → Command Generation → Visualization
```

**Commands**: `MOVE_FORWARD`, `TURN_LEFT`, `TURN_RIGHT`, `STOP`

**Performance**: 15-30 FPS (GPU) or 3-8 FPS (CPU)

## Project Structure

```
robotic_vision/
├── notebooks/              # Progressive learning notebooks
│   ├── 00_setup_and_video_io.ipynb
│   ├── 01_detection_yolo.ipynb
│   ├── 02_tracking_sort.ipynb
│   ├── 03_reaction_logic.ipynb
│   └── 04_full_demo.ipynb                # ⭐ COMPLETE DEMO
├── src/                    # Reusable modules
│   ├── detector.py         # YOLOv8 wrapper
│   ├── tracker.py          # SORT tracker
│   ├── controller.py       # Reactive controller
│   ├── metrics.py          # Performance metrics
│   └── utils.py            # Video I/O and helpers
├── configs/
│   └── default.yaml        # Configuration file
├── scripts/
│   ├── test_pipeline.py    # Quick test
│   ├── run_demo.py         # Interactive demo
│   └── export_video.py     # Video export
├── data/videos/            # Demo videos
└── requirements.txt
```

## Requirements

- Python 3.10+
- PyTorch (CUDA-enabled for GPU support)
- Ultralytics YOLOv8
- OpenCV, NumPy, SciPy
- FilterPy, lap, Jupyter
- 4GB RAM minimum (8GB+ recommended)

## Installation

### 1. Create Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate  # Linux/macOS
# or .venv\Scripts\activate  # Windows
```

### 2. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Install PyTorch (if needed)
```bash
# For CUDA GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 4. Verify Installation
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Usage

### Quick Start: Complete Demo

1. Activate virtual environment and launch Jupyter:
   ```bash
   source .venv/bin/activate
   jupyter lab
   ```

2. Open `notebooks/04_full_demo.ipynb`

3. Run all cells: Kernel → Restart & Run All

The demo will auto-download video, initialize components, and process 200 frames with visualizations.

### Learning Path

Work through notebooks in order:
1. **00_setup_and_video_io.ipynb** - Video I/O basics
2. **01_detection_yolo.ipynb** - YOLOv8 detection
3. **02_tracking_sort.ipynb** - SORT tracking
4. **03_reaction_logic.ipynb** - Command generation
5. **04_full_demo.ipynb** - Complete integrated system

### Export Video

Export processed video with overlays:
```bash
python3 scripts/export_video.py
```

Creates MP4 with bounding boxes, IDs, commands, FPS, and frame counter.

### Using Your Own Video

Edit `configs/default.yaml`:
```yaml
video:
  source: "path/to/your/video.mp4"
  auto_download: false
```

Or use webcam:
```yaml
video:
  use_webcam: true
  source: 0
```

## Configuration

Edit `configs/default.yaml` to customize:

```yaml
# Detection
detection:
  model: "yolov8n.pt"  # n=nano, s=small, m=medium, l=large, x=xlarge
  confidence_threshold: 0.5
  device: "cuda"  # or "cpu"
  target_classes: [0]  # 0=person

# Tracking
tracking:
  max_age: 30  # Frames to keep track without detection
  min_hits: 3  # Min detections before confirmed
  iou_threshold: 0.3

# Controller
controller:
  turn_threshold: 0.15  # Deviation to trigger turn
  min_bbox_area: 0.05  # Min area to move forward
  max_bbox_area: 0.4  # Max area (too close)
```

## Architecture

### Pipeline Flow

```
┌─────────────┐
│ Video Input │
└──────┬──────┘
       ↓
┌─────────────┐
│  YOLOv8     │  Detects objects → boxes, scores, classes
└──────┬──────┘
       ↓
┌─────────────┐
│  SORT       │  Tracks objects → boxes with stable IDs
└──────┬──────┘
       ↓
┌─────────────┐
│ Controller  │  Generates commands → STOP/FORWARD/TURN
└──────┬──────┘
       ↓
┌─────────────┐
│Visualization│  Overlays boxes, IDs, commands, metrics
└─────────────┘
```

### Core Components

- **detector.py**: YOLOv8 wrapper with GPU/CPU fallback
- **tracker.py**: SORT with Kalman filtering and Hungarian algorithm
- **controller.py**: Reactive person-following behavior
- **metrics.py**: Rolling FPS and latency tracking
- **utils.py**: Video I/O, config loading, rendering

## Algorithm Details

### YOLOv8 Detection
- Pre-trained on COCO dataset
- Single-stage detector for real-time performance
- Filters by confidence threshold and target classes
- GPU-accelerated inference

### SORT Tracking
- Kalman filter for motion prediction
- Hungarian algorithm for data association
- Stable ID assignment across frames
- Handles occlusions and missed detections

### Reactive Controller
Person-following logic:
1. Select person with largest bounding box
2. Calculate horizontal deviation from center
3. Evaluate bbox area (distance proxy)
4. Generate command:
   - `MOVE_FORWARD`: Centered, good distance
   - `TURN_LEFT`: Left of center
   - `TURN_RIGHT`: Right of center
   - `STOP`: No person or too close/far

## Performance

| Hardware | FPS | Latency | Notes |
|----------|-----|---------|-------|
| GPU (RTX 3060+) | 20-30 | 33-50ms | Recommended |
| GPU (GTX 1660) | 15-25 | 40-67ms | Good |
| CPU (Modern i7) | 5-8 | 125-200ms | Usable |

**Time Distribution (GPU)**:
- Detection (YOLOv8): ~95%
- Tracking (SORT): ~4%
- Controller: ~1%

**Optimization Tips**:
- Use smaller model (yolov8n.pt)
- Reduce input resolution
- Enable GPU acceleration
- Skip frames if needed

## Troubleshooting

### CUDA Out of Memory
- Use smaller YOLO model (yolov8n.pt)
- Reduce input resolution
- Fall back to CPU

### Low FPS
- Verify GPU is being used: `torch.cuda.is_available()`
- Update GPU drivers
- Use nano model (yolov8n.pt)

### Unstable Tracking IDs
- Increase `max_age` in config
- Decrease `min_hits`
- Lower detection confidence threshold

## Extensions

- **Multi-class**: Add more target classes in config
- **Advanced control**: Implement PID controller
- **DeepSORT**: Use appearance features for better tracking
- **ROS2**: Integrate with robot middleware
- **Webcam**: Create real-time webcam demo

## Citation

- **YOLOv8**: Ultralytics (2023)
- **SORT**: Bewley et al. (2016) - "Simple Online and Realtime Tracking"
- **OpenCV**: Open Source Computer Vision Library

## License

Educational purposes. Component licenses: YOLOv8 (AGPL-3.0), OpenCV (Apache 2.0), PyTorch (BSD)


