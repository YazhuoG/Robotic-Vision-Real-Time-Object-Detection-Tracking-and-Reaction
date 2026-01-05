#!/usr/bin/env python3
"""
Quick test script to verify the full pipeline works.
"""
import sys
from pathlib import Path
import time

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))

import cv2
import numpy as np

from utils import load_config, open_video_source, resize_frame
from detector import ObjectDetector
from tracker import SORTTracker
from controller import SimpleController, Command
from metrics import PerformanceMetrics, CommandLogger


def main():
    print("=" * 60)
    print("ROBOTIC VISION PIPELINE - TEST RUN")
    print("=" * 60)

    # Load configuration
    print("\n1. Loading configuration...")
    config_path = project_root / 'configs' / 'default.yaml'
    config = load_config(str(config_path))
    print(f"   ✓ Config loaded")

    # Open video
    print("\n2. Opening video...")
    video_path = project_root / config['video']['source']
    cap = open_video_source(
        str(video_path),
        auto_download=config['video']['auto_download'],
        download_url=config['video']['download_url']
    )

    if cap is None:
        print("   ✗ Failed to open video")
        return 1

    # Get frame dimensions
    ret, sample_frame = cap.read()
    if not ret:
        print("   ✗ Failed to read first frame")
        return 1

    sample_frame = resize_frame(sample_frame, config['video']['width'])
    frame_h, frame_w = sample_frame.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print(f"   ✓ Video ready ({frame_w}x{frame_h})")

    # Initialize pipeline components
    print("\n3. Initializing pipeline components...")

    detector = ObjectDetector(
        model_name=config['detection']['model'],
        confidence_threshold=config['detection']['confidence_threshold'],
        target_classes=config['detection']['target_classes'],
        device=config['detection']['device'],
        imgsz=config['detection']['imgsz']
    )

    tracker = SORTTracker(
        max_age=config['tracking']['max_age'],
        min_hits=config['tracking']['min_hits'],
        iou_threshold=config['tracking']['iou_threshold']
    )

    controller = SimpleController(
        frame_width=frame_w,
        frame_height=frame_h,
        target_center_x=config['controller']['target_bbox_center_x'],
        turn_threshold=config['controller']['turn_threshold'],
        min_bbox_area=config['controller']['min_bbox_area'],
        max_bbox_area=config['controller']['max_bbox_area']
    )

    metrics = PerformanceMetrics(window_size=30)
    command_logger = CommandLogger()

    print("   ✓ All components initialized")

    # Process frames
    print("\n4. Processing frames...")
    print("-" * 60)

    num_frames = 50  # Test with 50 frames

    for frame_num in range(num_frames):
        metrics.start_frame()

        # Read frame
        ret, frame = cap.read()
        if not ret:
            print(f"   End of video at frame {frame_num}")
            break

        frame = resize_frame(frame, config['video']['width'])

        # Detection
        t0 = time.time()
        boxes, scores, class_ids, class_names = detector.detect(frame)
        detection_time = (time.time() - t0) * 1000
        metrics.record_detection_time(detection_time)

        # Tracking
        t0 = time.time()
        tracks = tracker.update(boxes)
        tracking_time = (time.time() - t0) * 1000
        metrics.record_tracking_time(tracking_time)

        # Control
        t0 = time.time()
        command, debug_info = controller.compute_command(tracks)
        controller_time = (time.time() - t0) * 1000
        metrics.record_controller_time(controller_time)

        command_logger.log_command(command.value)

        metrics.end_frame()

        # Print progress every 10 frames
        if (frame_num + 1) % 10 == 0:
            print(f"Frame {frame_num + 1:3d}: "
                  f"{len(boxes)} det → {len(tracks)} tracks → {command.value:15s} | "
                  f"FPS: {metrics.get_fps():5.1f}")

    # Results
    print("-" * 60)
    print("\n5. Results:")
    print("-" * 60)

    stats = metrics.get_stats()
    print(f"\nPerformance:")
    print(f"  • FPS (average):      {stats['fps']:.2f}")
    print(f"  • Latency:            {stats['latency_ms']:.2f} ms")
    print(f"  • Detection time:     {stats['detection_ms']:.2f} ms")
    print(f"  • Tracking time:      {stats['tracking_ms']:.2f} ms")
    print(f"  • Controller time:    {stats['controller_ms']:.2f} ms")
    print(f"  • Frames processed:   {stats['total_frames']}")

    print(f"\nCommand Distribution:")
    dist = command_logger.get_command_distribution()
    for cmd, count in sorted(dist.items(), key=lambda x: -x[1]):
        percentage = (count / stats['total_frames'] * 100) if stats['total_frames'] > 0 else 0
        print(f"  • {cmd:15s}: {count:3d} ({percentage:5.1f}%)")

    print("\n" + "=" * 60)
    print("✓ PIPELINE TEST COMPLETE - ALL SYSTEMS OPERATIONAL")
    print("=" * 60)

    # Cleanup
    cap.release()

    return 0


if __name__ == "__main__":
    sys.exit(main())
