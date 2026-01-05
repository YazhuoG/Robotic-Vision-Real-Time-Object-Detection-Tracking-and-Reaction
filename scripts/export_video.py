#!/usr/bin/env python3
"""
Export processed video with all overlays (bounding boxes, IDs, commands, metrics).
"""
import sys
from pathlib import Path
import time
import argparse

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))

import cv2
import numpy as np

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


def draw_metrics_overlay(frame, fps, latency_ms, frame_num, font_scale=0.6):
    """Draw FPS, latency, and frame number on frame."""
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

    # Frame number (top right, white)
    frame_text = f"Frame: {frame_num}"
    frame_vis = draw_text_with_background(
        frame_vis, frame_text,
        position=(w - 150, 90),
        font_scale=font_scale,
        text_color=(255, 255, 255),
        bg_color=(0, 0, 0)
    )

    return frame_vis


def main():
    parser = argparse.ArgumentParser(description='Export processed video with overlays')
    parser.add_argument('--output', '-o', type=str, default='data/demo_output/processed_video.mp4',
                        help='Output video path (default: data/demo_output/processed_video.mp4)')
    parser.add_argument('--frames', '-n', type=int, default=300,
                        help='Number of frames to process (default: 300, 0 = all)')
    parser.add_argument('--fps', type=int, default=30,
                        help='Output video FPS (default: 30)')
    parser.add_argument('--codec', type=str, default='mp4v',
                        help='Video codec (default: mp4v)')
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("VIDEO EXPORT - PROCESSING WITH OVERLAYS")
    print("=" * 70)

    # Setup output path
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput: {output_path}")
    print(f"Target frames: {args.frames if args.frames > 0 else 'all'}")
    print(f"Output FPS: {args.fps}")

    # Load configuration
    print("\n[1/5] Loading configuration...")
    config = load_config(str(project_root / 'configs' / 'default.yaml'))
    print("      ✓ Configuration loaded")

    # Open video
    print("\n[2/5] Opening video source...")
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
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    frames_to_process = args.frames if args.frames > 0 else total_frames
    frames_to_process = min(frames_to_process, total_frames)

    print(f"      ✓ Video ready: {frame_w}x{frame_h}")
    print(f"      ✓ Total frames available: {total_frames}")
    print(f"      ✓ Will process: {frames_to_process} frames")

    # Initialize video writer
    print("\n[3/5] Initializing video writer...")
    fourcc = cv2.VideoWriter_fourcc(*args.codec)
    out = cv2.VideoWriter(str(output_path), fourcc, args.fps, (frame_w, frame_h))

    if not out.isOpened():
        print("      ✗ Failed to create video writer")
        return 1

    print(f"      ✓ Video writer ready (codec: {args.codec})")

    # Initialize pipeline
    print("\n[4/5] Initializing pipeline components...")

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
    print("\n[5/5] Processing and exporting video...")
    print("      " + "-" * 66)

    start_time = time.time()
    frames_written = 0

    for frame_num in range(1, frames_to_process + 1):
        metrics.start_frame()

        # Read frame
        ret, frame = cap.read()
        if not ret:
            print(f"\n      End of video at frame {frame_num}")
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

        # Visualize
        frame_vis = draw_tracks(frame, tracks,
                               bbox_thickness=config['visualization']['bbox_thickness'],
                               font_scale=config['visualization']['font_scale'])

        frame_vis = controller.draw_command_overlay(frame_vis, command, debug_info,
                                                   font_scale=0.7)

        frame_vis = draw_metrics_overlay(frame_vis,
                                        metrics.get_fps(),
                                        metrics.get_latency_ms(),
                                        frame_num,
                                        font_scale=0.6)

        # Write frame
        out.write(frame_vis)
        frames_written += 1

        # Progress update
        if frame_num % 30 == 0 or frame_num == frames_to_process:
            progress = (frame_num / frames_to_process) * 100
            print(f"      [{progress:5.1f}%] Frame {frame_num:4d}/{frames_to_process}: "
                  f"{len(tracks):2d} tracks → {command.value:15s} | "
                  f"FPS: {metrics.get_fps():5.1f}")

    total_time = time.time() - start_time

    print("      " + "-" * 66)
    print(f"\n      ✓ Processed {frames_written} frames in {total_time:.1f}s")
    print(f"      ✓ Processing speed: {frames_written/total_time:.1f} FPS")

    # Cleanup
    cap.release()
    out.release()

    # File info
    output_size = output_path.stat().st_size / (1024 * 1024)  # MB

    # Final summary
    print("\n" + "=" * 70)
    print("✓ VIDEO EXPORT COMPLETE!")
    print("=" * 70)

    stats = metrics.get_stats()
    print(f"\n  Output Video:")
    print(f"    • Path:         {output_path}")
    print(f"    • Size:         {output_size:.1f} MB")
    print(f"    • Frames:       {frames_written}")
    print(f"    • Resolution:   {frame_w}x{frame_h}")
    print(f"    • FPS:          {args.fps}")
    print(f"    • Duration:     {frames_written/args.fps:.1f}s")

    print(f"\n  Processing Performance:")
    print(f"    • Pipeline FPS:    {stats['fps']:.1f}")
    print(f"    • Detection:       {stats['detection_ms']:.1f} ms")
    print(f"    • Tracking:        {stats['tracking_ms']:.1f} ms")
    print(f"    • Controller:      {stats['controller_ms']:.1f} ms")
    print(f"    • Total time:      {total_time:.1f}s")

    print(f"\n  Command Distribution:")
    dist = command_logger.get_command_distribution()
    total_cmds = sum(dist.values())
    for cmd, count in sorted(dist.items(), key=lambda x: -x[1]):
        percentage = (count / total_cmds * 100) if total_cmds > 0 else 0
        print(f"    • {cmd:15s}: {count:3d} ({percentage:5.1f}%)")

    print(f"\n  Next Steps:")
    print(f"    • Play video:  vlc {output_path}")
    print(f"    • Or:          ffplay {output_path}")
    print(f"    • Or:          mpv {output_path}")
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
