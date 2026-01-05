"""
Utility functions for video handling, downloading, and visualization.
"""
import os
import urllib.request
from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np
import yaml


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def download_video(url: str, save_path: str) -> bool:
    """
    Download video from URL if it doesn't exist.

    Args:
        url: URL to download from
        save_path: Local path to save video

    Returns:
        True if download successful or file exists, False otherwise
    """
    save_path = Path(save_path)

    # Check if file already exists
    if save_path.exists():
        print(f"Video already exists at {save_path}")
        return True

    # Create parent directories
    save_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        print(f"Downloading video from {url}...")
        urllib.request.urlretrieve(url, save_path)
        print(f"Download complete: {save_path}")
        return True
    except Exception as e:
        print(f"Error downloading video: {e}")
        return False


def open_video_source(source: str, auto_download: bool = True,
                     download_url: Optional[str] = None) -> Optional[cv2.VideoCapture]:
    """
    Open video source (file or webcam).

    Args:
        source: Path to video file or webcam index (0, 1, etc.)
        auto_download: Whether to auto-download if file doesn't exist
        download_url: URL to download from if auto_download is True

    Returns:
        cv2.VideoCapture object or None if failed
    """
    # Handle webcam
    if isinstance(source, int) or source.isdigit():
        cap = cv2.VideoCapture(int(source))
        if cap.isOpened():
            print(f"Opened webcam: {source}")
            return cap
        else:
            print(f"Failed to open webcam: {source}")
            return None

    # Handle video file
    if not os.path.exists(source):
        if auto_download and download_url:
            success = download_video(download_url, source)
            if not success:
                print(f"Failed to download video. Please provide video manually at: {source}")
                return None
        else:
            print(f"Video file not found: {source}")
            return None

    cap = cv2.VideoCapture(source)
    if cap.isOpened():
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Opened video: {source}")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps:.2f}")
        print(f"  Frames: {frame_count}")
        return cap
    else:
        print(f"Failed to open video: {source}")
        return None


def resize_frame(frame: np.ndarray, target_width: int) -> np.ndarray:
    """
    Resize frame maintaining aspect ratio.

    Args:
        frame: Input frame
        target_width: Target width in pixels

    Returns:
        Resized frame
    """
    h, w = frame.shape[:2]
    if w == target_width:
        return frame

    aspect_ratio = h / w
    target_height = int(target_width * aspect_ratio)
    resized = cv2.resize(frame, (target_width, target_height))
    return resized


def draw_text_with_background(frame: np.ndarray, text: str,
                               position: Tuple[int, int],
                               font_scale: float = 0.6,
                               font_thickness: int = 2,
                               text_color: Tuple[int, int, int] = (255, 255, 255),
                               bg_color: Tuple[int, int, int] = (0, 0, 0),
                               padding: int = 5) -> np.ndarray:
    """
    Draw text with background rectangle for better visibility.

    Args:
        frame: Input frame
        text: Text to draw
        position: (x, y) position for text
        font_scale: Font scale
        font_thickness: Font thickness
        text_color: Text color (B, G, R)
        bg_color: Background color (B, G, R)
        padding: Padding around text

    Returns:
        Frame with text drawn
    """
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, font_thickness
    )

    x, y = position

    # Draw background rectangle
    cv2.rectangle(
        frame,
        (x - padding, y - text_height - padding),
        (x + text_width + padding, y + baseline + padding),
        bg_color,
        -1
    )

    # Draw text
    cv2.putText(
        frame,
        text,
        (x, y),
        font,
        font_scale,
        text_color,
        font_thickness,
        cv2.LINE_AA
    )

    return frame


def fps_counter():
    """
    Simple FPS counter using generator pattern.

    Usage:
        counter = fps_counter()
        next(counter)  # initialize
        for frame in video:
            fps = counter.send(None)
    """
    import time

    fps = 0.0
    frame_count = 0
    start_time = time.time()

    while True:
        frame_count += 1
        elapsed = time.time() - start_time

        if elapsed > 1.0:  # Update FPS every second
            fps = frame_count / elapsed
            frame_count = 0
            start_time = time.time()

        yield fps
