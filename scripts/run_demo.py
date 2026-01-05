#!/usr/bin/env python3
"""
Interactive demo script - runs the complete pipeline and saves visualized frames.
"""
import sys
from pathlib import Path
import time

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))

import cv2
import numpy as np
import matplotlib.pyplot as plt

from utils import load_config, open_video_source, resize_frame, draw_text_with_background
from detector import ObjectDetector
from tracker import SORTTracker
from controller import SimpleController, Command
from metrics import PerformanceMetrics, CommandLogger


def draw_tracks(frame, tracks, bbox_thickness=2, font_scale=0.6):
    """Draw tracked objects with colored bounding boxes and IDs."""
    frame_vis = frame.copy()

    colors = [
        (0, 255, 0),    # Green
        (255, 0, 0),    # Blue
        (0, 255, 255),  # Yellow
        (255, 0, 255),  # Magenta
        (0, 165, 255),  # Orange
        (255, 255, 0),  # Cyan
    ]

    for track in tracks:
        x1, y1, x2, y2, track_id = track
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        track_id = int(track_id)

        color = colors[track_id % len(colors)]

        # Draw bounding box
        cv2.rectangle(frame_vis, (x1, y1), (x2, y2), color, bbox_thickness)

        # Draw ID label with background
        label = f"ID: {track_id}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2
        )

        cv2.rectangle(
            frame_vis,
            (x1, y1 - text_height - 10),
            (x1 + text_width + 10, y1),
            color,
            -1
        )

        cv2.putText(
            frame_vis, label, (x1 + 5, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale,
            (255, 255, 255), 2, cv2.LINE_AA
        )

    return frame_vis


def draw_metrics_overlay(frame, fps, latency_ms, font_scale=0.6):
    """Draw FPS and latency metrics on frame."""
    frame_vis = frame.copy()
    h, w = frame_vis.shape[:2]

    # FPS (top right, green)
    fps_text = f"FPS: {fps:.1f}"
    frame_vis = draw_text_with_background(
        frame_vis, fps_text,
        position=(w - 150, 30),
        font_scale=font_scale,
        text_color=(0, 255, 0),
        bg_color=(0, 0, 0)
    )

    # Latency (top right, cyan)
    latency_text = f"Latency: {latency_ms:.1f}ms"
    frame_vis = draw_text_with_background(
        frame_vis, latency_text,
        position=(w - 150, 60),
        font_scale=font_scale,
        text_color=(255, 255, 0),
        bg_color=(0, 0, 0)
    )

    return frame_vis


def main():
    print("\n" + "=" * 70)
    print("ROBOTIC VISION - INTERACTIVE DEMO")
    print("=" * 70)

    # Setup output directory
    output_dir = project_root / 'data' / 'demo_output'
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")

    # Load configuration
    print("\n[1/6] Loading configuration...")
    config = load_config(str(project_root / 'configs' / 'default.yaml'))
    print("      ✓ Configuration loaded")

    # Open video
    print("\n[2/6] Opening video source...")
    video_path = project_root / config['video']['source']
    cap = open_video_source(
        str(video_path),
        auto_download=config['video']['auto_download'],
        download_url=config['video']['download_url']
    )

    if cap is None:
        print("      ✗ Failed to open video")
        return 1

    ret, sample_frame = cap.read()
    sample_frame = resize_frame(sample_frame, config['video']['width'])
    frame_h, frame_w = sample_frame.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print(f"      ✓ Video ready: {frame_w}x{frame_h}")

    # Initialize pipeline
    print("\n[3/6] Initializing pipeline components...")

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

    print("      ✓ All components initialized")

    # Process video
    print("\n[4/6] Processing video with full pipeline...")
    print("      Video → Detection → Tracking → Commands → Visualization")
    print()

    num_frames = 150
    save_frames = [10, 30, 50, 70, 90, 110, 130, 150]  # Frames to save
    saved_visualizations = []

    for frame_num in range(1, num_frames + 1):
        metrics.start_frame()

        # Read frame
        ret, frame = cap.read()
        if not ret:
            print(f"      End of video at frame {frame_num}")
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

        # Save visualization for selected frames
        if frame_num in save_frames:
            # Draw everything
            frame_vis = draw_tracks(frame, tracks,
                                   bbox_thickness=config['visualization']['bbox_thickness'],
                                   font_scale=config['visualization']['font_scale'])

            frame_vis = controller.draw_command_overlay(frame_vis, command, debug_info,
                                                       font_scale=0.7)

            frame_vis = draw_metrics_overlay(frame_vis,
                                           metrics.get_fps(),
                                           metrics.get_latency_ms(),
                                           font_scale=0.6)

            # Save frame
            output_path = output_dir / f"frame_{frame_num:04d}.jpg"
            cv2.imwrite(str(output_path), frame_vis)
            saved_visualizations.append((frame_num, output_path, command.value, len(tracks)))

        # Progress
        if frame_num % 30 == 0:
            print(f"      Frame {frame_num:3d}: "
                  f"{len(boxes):2d} det → {len(tracks):2d} tracks → {command.value:15s} | "
                  f"FPS: {metrics.get_fps():5.1f}")

    print(f"\n      ✓ Processed {metrics.total_frames} frames")
    print(f"      ✓ Saved {len(saved_visualizations)} visualized frames to {output_dir}")

    # Display results
    print("\n[5/6] Performance Analysis...")
    print("-" * 70)

    stats = metrics.get_stats()
    print(f"\n  Performance Metrics:")
    print(f"    • Average FPS:        {stats['fps']:6.2f} fps")
    print(f"    • Overall FPS:        {stats['overall_fps']:6.2f} fps")
    print(f"    • Total latency:      {stats['latency_ms']:6.2f} ms/frame")
    print(f"    • Detection time:     {stats['detection_ms']:6.2f} ms  ({stats['detection_ms']/stats['latency_ms']*100:.1f}%)")
    print(f"    • Tracking time:      {stats['tracking_ms']:6.2f} ms  ({stats['tracking_ms']/stats['latency_ms']*100:.1f}%)")
    print(f"    • Controller time:    {stats['controller_ms']:6.2f} ms  ({stats['controller_ms']/stats['latency_ms']*100:.1f}%)")

    print(f"\n  Command Distribution:")
    dist = command_logger.get_command_distribution()
    total = sum(dist.values())
    for cmd, count in sorted(dist.items(), key=lambda x: -x[1]):
        percentage = (count / total * 100) if total > 0 else 0
        bar_length = int(percentage / 2)
        bar = "█" * bar_length
        print(f"    • {cmd:15s}: {count:3d} ({percentage:5.1f}%) {bar}")

    print(f"\n  Saved Visualizations:")
    for frame_num, path, cmd, tracks in saved_visualizations:
        print(f"    • Frame {frame_num:4d}: {tracks} tracks, CMD={cmd:15s} → {path.name}")

    # Create summary plot
    print("\n[6/6] Creating performance visualization...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Time breakdown pie chart
    breakdown = {
        'Detection': stats['detection_ms'],
        'Tracking': stats['tracking_ms'],
        'Controller': stats['controller_ms']
    }
    colors_pie = ['#ff6b6b', '#4ecdc4', '#45b7d1']
    axes[0].pie(breakdown.values(), labels=breakdown.keys(), autopct='%1.1f%%',
               startangle=90, colors=colors_pie)
    axes[0].set_title('Pipeline Time Breakdown', fontsize=12, fontweight='bold')

    # Command distribution bar chart
    commands = list(dist.keys())
    counts = list(dist.values())
    colors_bar = ['red', 'green', 'blue', 'cyan'][:len(commands)]
    bars = axes[1].bar(commands, counts, color=colors_bar, alpha=0.7, edgecolor='black')
    axes[1].set_xlabel('Command', fontsize=10)
    axes[1].set_ylabel('Count', fontsize=10)
    axes[1].set_title('Command Distribution', fontsize=12, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)

    # Add count labels on bars
    for bar in bars:
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plot_path = output_dir / 'performance_summary.png'
    plt.savefig(str(plot_path), dpi=150, bbox_inches='tight')
    print(f"      ✓ Saved performance plot: {plot_path.name}")

    # Cleanup
    cap.release()

    # Final summary
    print("\n" + "=" * 70)
    print("✓ DEMO COMPLETE!")
    print("=" * 70)
    print(f"\n  Results saved to: {output_dir}/")
    print(f"    • {len(saved_visualizations)} visualized frames (frame_*.jpg)")
    print(f"    • 1 performance summary plot (performance_summary.png)")
    print(f"\n  System Performance:")
    print(f"    • Achieved {stats['fps']:.1f} FPS average")
    print(f"    • Processed {stats['total_frames']} frames")
    print(f"    • Detection: {stats['detection_ms']:.1f}ms, Tracking: {stats['tracking_ms']:.1f}ms")
    print(f"\n  Next Steps:")
    print(f"    1. View saved frames: ls {output_dir}/*.jpg")
    print(f"    2. Open frames with image viewer")
    print(f"    3. Run Jupyter for interactive exploration: jupyter lab")
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
