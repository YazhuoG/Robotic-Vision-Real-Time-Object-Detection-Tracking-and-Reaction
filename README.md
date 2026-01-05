# Notebook-Driven Real-Time Object Detection, Tracking, and Reaction

A complete robotic computer vision pipeline implemented in Jupyter notebooks for learning and experimentation.

## Overview

This project demonstrates an end-to-end vision system for robotics:
- **Detection**: YOLOv8 for real-time object detection
- **Tracking**: SORT (Simple Online and Realtime Tracking) for stable multi-object tracking
- **Reaction**: Simple reactive controller converting perception to robot commands
- **Metrics**: Real-time FPS and latency measurement

**Key Feature**: All functionality is implemented in runnable Jupyter notebooks, making this ideal for learning, experimentation, and rapid prototyping.

## Demo

The final demo (`notebooks/04_full_demo.ipynb`) processes video through the complete pipeline:

```
Video Input → YOLOv8 Detection → SORT Tracking → Command Generation → Visualization
```

**Commands Generated**:
- `MOVE_FORWARD`: Person centered at good distance
- `TURN_LEFT`: Person left of frame center
- `TURN_RIGHT`: Person right of frame center
- `STOP`: No person, or person too close/far

**Performance**: 15-30 FPS (GPU) or 3-8 FPS (CPU) on typical hardware.

## Video Export Feature

Export processed video with all overlays as a shareable MP4 file:

```bash
python3 scripts/export_video.py
```

Creates a video with:
- Colored bounding boxes with tracking IDs
- Robot commands (STOP, MOVE_FORWARD, TURN_LEFT, TURN_RIGHT)
- Real-time FPS and latency display
- Frame counter
- Target center line and deviation indicators

Perfect for presentations, documentation, and sharing results!

See `VIDEO_EXPORT_GUIDE.md` for full documentation.

## Project Structure

```
robotic_vision/
├── notebooks/              # Progressive learning notebooks
│   ├── 00_setup_and_video_io.ipynb      # Video I/O and setup
│   ├── 01_detection_yolo.ipynb           # YOLOv8 detection
│   ├── 02_tracking_sort.ipynb            # SORT tracking
│   ├── 03_reaction_logic.ipynb           # Controller/commands
│   └── 04_full_demo.ipynb                # ⭐ COMPLETE DEMO
├── src/                    # Reusable modules
│   ├── detector.py         # YOLOv8 wrapper
│   ├── tracker.py          # SORT tracker
│   ├── controller.py       # Reactive controller
│   ├── metrics.py          # Performance metrics
│   └── utils.py            # Video I/O and helpers
├── configs/
│   └── default.yaml        # Configuration file
├── data/videos/            # Demo videos (auto-downloaded)
├── scripts/                # Demo and utility scripts
│   ├── test_pipeline.py    # Quick pipeline test
│   ├── run_demo.py         # Interactive demo with visualizations
│   └── export_video.py     # 🎬 Export video with overlays
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── SESSION_LOG.md          # Complete development log
├── VIDEO_EXPORT_GUIDE.md   # Video export documentation
└── FEATURE_VIDEO_EXPORT.md # Video export feature spec
```

## Requirements

### System Requirements
- **Python**: 3.10 or higher
- **OS**: Linux, macOS, or Windows
- **GPU**: CUDA-capable GPU recommended (CPU fallback available)
- **RAM**: 4GB minimum, 8GB+ recommended

### Python Dependencies
- PyTorch (with CUDA support if available)
- Ultralytics YOLOv8
- OpenCV
- NumPy, SciPy
- FilterPy (for Kalman filtering)
- lap (for Hungarian algorithm)
- Jupyter/JupyterLab
- PyYAML, matplotlib

All dependencies are listed in `requirements.txt`.

## Installation

### 1. Clone or Download

```bash
# If you have this as a git repo
git clone <repository-url>
cd robotic_vision

# Or simply navigate to the project directory
cd /path/to/robotic_vision
```

### 2. Create Virtual Environment

**Linux/macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\activate
```

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note**: PyTorch installation may vary depending on your system. If you have a CUDA GPU, install PyTorch with CUDA support:

```bash
# For CUDA 11.8 (check your CUDA version first)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

See [PyTorch installation guide](https://pytorch.org/get-started/locally/) for details.

### 4. Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
python -c "from ultralytics import YOLO; print('YOLOv8: OK')"
```

## Usage

### Quick Start: Run the Complete Demo

1. **Activate virtual environment** (if not already active):
   ```bash
   source .venv/bin/activate  # Linux/macOS
   # or
   .venv\Scripts\activate  # Windows
   ```

2. **Launch Jupyter**:
   ```bash
   jupyter lab
   ```

3. **Open the final demo notebook**:
   - Navigate to `notebooks/04_full_demo.ipynb`
   - Click "Kernel" → "Restart & Run All"
   - Watch the complete pipeline execute!

The demo will:
- Auto-download the demo video if missing
- Initialize all pipeline components
- Process 200 frames through the full pipeline
- Display sample frames with all visualizations
- Show performance metrics and command analysis

### Learning Path: Progressive Notebooks

To understand each component step-by-step, work through the notebooks in order:

1. **00_setup_and_video_io.ipynb**: Learn video I/O, frame processing, baseline FPS
2. **01_detection_yolo.ipynb**: Understand YOLOv8 detection, visualization
3. **02_tracking_sort.ipynb**: Explore SORT tracking, ID stability
4. **03_reaction_logic.ipynb**: See command generation logic
5. **04_full_demo.ipynb**: Experience the complete integrated system

Each notebook is self-contained and includes:
- Clear explanations
- Runnable code cells
- Visualizations
- Performance measurements

### Using Your Own Video

To use a different video:

1. **Option A: Update config**
   ```yaml
   # Edit configs/default.yaml
   video:
     source: "data/videos/my_video.mp4"
     auto_download: false
   ```

2. **Option B: Modify notebook directly**
   ```python
   # In any notebook, replace video path:
   video_path = "path/to/your/video.mp4"
   cap = cv2.VideoCapture(str(video_path))
   ```

3. **Option C: Use webcam**
   ```yaml
   # Edit configs/default.yaml
   video:
     use_webcam: true
     source: 0  # Webcam index
   ```

### Configuration Options

Edit `configs/default.yaml` to customize behavior:

```yaml
# Detection
detection:
  model: "yolov8n.pt"  # n=nano, s=small, m=medium, l=large, x=extra-large
  confidence_threshold: 0.5  # Lower = more detections
  device: "cuda"  # "cuda" or "cpu"

# Tracking
tracking:
  max_age: 30  # Frames to keep track without detection
  min_hits: 3  # Minimum detections before track confirmed
  iou_threshold: 0.3  # IOU threshold for matching

# Controller
controller:
  turn_threshold: 0.15  # Deviation from center to trigger turn
  min_bbox_area: 0.05  # Min normalized area to move forward
  max_bbox_area: 0.4  # Max area (too close)
```

## Architecture

### Pipeline Flow

```
┌─────────────┐
│ Video Input │
└──────┬──────┘
       │
       v
┌─────────────┐
│  Detector   │  YOLOv8 detects objects
│  (YOLOv8)   │  Returns: boxes, scores, classes
└──────┬──────┘
       │
       v
┌─────────────┐
│   Tracker   │  SORT tracks objects across frames
│   (SORT)    │  Returns: boxes with stable IDs
└──────┬──────┘
       │
       v
┌─────────────┐
│ Controller  │  Converts perception to commands
│  (Reactive) │  Returns: STOP/FORWARD/TURN_LEFT/TURN_RIGHT
└──────┬──────┘
       │
       v
┌─────────────┐
│Visualization│  Overlays boxes, IDs, commands, metrics
└─────────────┘
```

### Module Descriptions

#### `detector.py` - YOLOv8 Wrapper
- Loads pre-trained YOLOv8 models
- Filters detections by confidence and class
- Provides drawing utilities
- GPU/CPU automatic fallback

#### `tracker.py` - SORT Tracker
- Implements Kalman filtering for smooth tracking
- Uses Hungarian algorithm for data association
- Maintains stable IDs across frames
- Handles occlusions and missed detections

#### `controller.py` - Reactive Controller
- Simple person-following behavior
- Position-based command generation
- Configurable thresholds
- Debug visualization

#### `metrics.py` - Performance Tracking
- Rolling FPS calculation
- Latency measurement
- Per-component timing
- Command logging

#### `utils.py` - Utilities
- Video I/O with auto-download
- Frame resizing
- Text overlay rendering
- Configuration loading

## Performance

### Expected Performance

| Hardware | FPS | Latency | Notes |
|----------|-----|---------|-------|
| GPU (RTX 3060+) | 20-30 | 33-50ms | Recommended |
| GPU (GTX 1660) | 15-25 | 40-67ms | Good |
| CPU (Modern i7) | 5-8 | 125-200ms | Usable |
| CPU (Older) | 2-4 | 250-500ms | Slow |

### Performance Breakdown

Typical time distribution (GPU):
- **Detection (YOLOv8)**: 95% (~30-40ms)
- **Tracking (SORT)**: 4% (~0.5-1ms)
- **Controller**: 1% (~0.1ms)

**Bottleneck**: Detection is the primary bottleneck. To improve FPS:
- Use smaller YOLOv8 model (nano is fastest)
- Reduce input resolution (e.g., 320x240)
- Use GPU acceleration
- Skip frames (process every 2nd or 3rd frame)

## Troubleshooting

### Issue: "CUDA out of memory"

**Solution**:
1. Use a smaller YOLO model: Change `yolov8n.pt` to `yolov8n.pt` (if not already)
2. Reduce batch size (model processes 1 frame at a time by default)
3. Reduce input resolution in config: `video: width: 320`
4. Fall back to CPU: `detection: device: "cpu"`

### Issue: "No module named 'ultralytics'"

**Solution**:
```bash
# Ensure virtual environment is activated
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# Reinstall requirements
pip install -r requirements.txt
```

### Issue: "Failed to download video"

**Solution**:
1. Check internet connection
2. Manually download demo video:
   ```bash
   mkdir -p data/videos
   curl -L -o data/videos/demo.avi https://github.com/opencv/opencv/raw/master/samples/data/vtest.avi
   ```
3. Or use your own video (see "Using Your Own Video" above)

### Issue: Low FPS on GPU

**Diagnostics**:
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA device: {torch.cuda.get_device_name(0)}")

# In notebook, check if detector is using GPU
print(f"Detector device: {detector.device}")
```

**Solutions**:
- Ensure CUDA-enabled PyTorch is installed
- Update GPU drivers
- Check GPU utilization: `nvidia-smi`
- Try smaller YOLO model

### Issue: "Kernel died" in Jupyter

**Causes**: Usually out-of-memory

**Solutions**:
- Restart kernel: Kernel → Restart
- Reduce video resolution
- Use smaller YOLO model
- Close other applications

### Issue: Tracking IDs not stable

**Solutions**:
- Increase `max_age` in config (e.g., 50)
- Decrease `min_hits` (e.g., 2)
- Improve detection quality:
  - Lower `confidence_threshold`
  - Use larger YOLO model

### Issue: Incorrect commands

**Solutions**:
- Verify target position: Check yellow center line in visualization
- Adjust `turn_threshold` in config
- Check bbox area thresholds (`min_bbox_area`, `max_bbox_area`)
- Examine debug info in command overlay

## Extending the Project

### Add New Object Classes

Edit `configs/default.yaml`:
```yaml
detection:
  target_classes: [0, 2, 7]  # person, car, truck
```

COCO class IDs: 0=person, 2=car, 5=bus, 7=truck, etc.
See [COCO classes](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml)

### More Sophisticated Control

Modify `src/controller.py`:
- Add velocity estimation
- Implement PID control
- Add obstacle avoidance
- Multi-target selection strategies

### Integrate with ROS2

1. Install ROS2 and `rclpy`
2. Create ROS2 node that:
   - Subscribes to camera topic
   - Runs pipeline on frames
   - Publishes command as `Twist` message
3. See ROS2 tutorials for robot integration

### Use DeepSORT Instead of SORT

DeepSORT adds appearance features for better tracking:
1. Install: `pip install deep-sort-realtime`
2. Replace `SORTTracker` with `DeepSort` in notebooks
3. Provides better tracking through occlusions

### Real-time Webcam Demo

Create `notebooks/05_webcam_demo.ipynb`:
```python
cap = cv2.VideoCapture(0)  # Webcam
while True:
    ret, frame = cap.read()
    # Run pipeline...
    cv2.imshow('Demo', frame_vis)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
```

## Citation

This project uses:
- **YOLOv8**: Ultralytics (2023)
- **SORT**: Bewley et al. (2016) - "Simple Online and Realtime Tracking"
- **OpenCV**: Open Source Computer Vision Library

## License

This project is for educational purposes. Component licenses:
- YOLOv8: AGPL-3.0
- OpenCV: Apache 2.0
- PyTorch: BSD

## Support

For issues or questions:
1. Check this README's troubleshooting section
2. Review notebook comments and docstrings
3. Open an issue in the project repository
4. Consult component documentation (YOLOv8, OpenCV, etc.)

## Acknowledgments

- Ultralytics for YOLOv8
- Alex Bewley for SORT algorithm
- OpenCV community

---

**Happy Learning! 🚀**

For questions or improvements, feel free to open an issue or pull request.
