"""
Performance metrics tracking for robotic vision pipeline.
"""
import time
from typing import Optional, Dict
from collections import deque
import numpy as np


class PerformanceMetrics:
    """
    Track FPS, latency, and other performance metrics.
    """

    def __init__(self, window_size: int = 30):
        """
        Initialize metrics tracker.

        Args:
            window_size: Number of frames for rolling average
        """
        self.window_size = window_size

        # Rolling windows
        self.frame_times = deque(maxlen=window_size)
        self.detection_times = deque(maxlen=window_size)
        self.tracking_times = deque(maxlen=window_size)
        self.controller_times = deque(maxlen=window_size)

        # Counters
        self.total_frames = 0
        self.start_time = time.time()
        self.last_frame_time = time.time()

        print(f"✓ Metrics initialized (window_size={window_size})")

    def start_frame(self):
        """Mark start of frame processing."""
        self.frame_start_time = time.time()

    def end_frame(self):
        """Mark end of frame processing."""
        frame_time = time.time() - self.frame_start_time
        self.frame_times.append(frame_time)
        self.total_frames += 1
        self.last_frame_time = time.time()

    def record_detection_time(self, elapsed_ms: float):
        """Record detection time in milliseconds."""
        self.detection_times.append(elapsed_ms)

    def record_tracking_time(self, elapsed_ms: float):
        """Record tracking time in milliseconds."""
        self.tracking_times.append(elapsed_ms)

    def record_controller_time(self, elapsed_ms: float):
        """Record controller time in milliseconds."""
        self.controller_times.append(elapsed_ms)

    def get_fps(self) -> float:
        """
        Get current FPS (rolling average).

        Returns:
            FPS value
        """
        if len(self.frame_times) == 0:
            return 0.0

        avg_frame_time = np.mean(self.frame_times)
        if avg_frame_time > 0:
            return 1.0 / avg_frame_time
        return 0.0

    def get_overall_fps(self) -> float:
        """
        Get overall FPS since start.

        Returns:
            Overall FPS
        """
        elapsed = time.time() - self.start_time
        if elapsed > 0:
            return self.total_frames / elapsed
        return 0.0

    def get_latency_ms(self) -> float:
        """
        Get current latency in milliseconds (rolling average).

        Returns:
            Latency in ms
        """
        if len(self.frame_times) == 0:
            return 0.0

        return np.mean(self.frame_times) * 1000

    def get_detection_time_ms(self) -> float:
        """Get average detection time in ms."""
        if len(self.detection_times) == 0:
            return 0.0
        return np.mean(self.detection_times)

    def get_tracking_time_ms(self) -> float:
        """Get average tracking time in ms."""
        if len(self.tracking_times) == 0:
            return 0.0
        return np.mean(self.tracking_times)

    def get_controller_time_ms(self) -> float:
        """Get average controller time in ms."""
        if len(self.controller_times) == 0:
            return 0.0
        return np.mean(self.controller_times)

    def get_stats(self) -> Dict[str, float]:
        """
        Get all statistics.

        Returns:
            Dictionary with all metrics
        """
        return {
            'fps': self.get_fps(),
            'overall_fps': self.get_overall_fps(),
            'latency_ms': self.get_latency_ms(),
            'detection_ms': self.get_detection_time_ms(),
            'tracking_ms': self.get_tracking_time_ms(),
            'controller_ms': self.get_controller_time_ms(),
            'total_frames': self.total_frames,
        }

    def print_stats(self):
        """Print current statistics."""
        stats = self.get_stats()
        print(f"\\nPerformance Statistics:")
        print(f"  FPS (rolling):  {stats['fps']:.2f}")
        print(f"  FPS (overall):  {stats['overall_fps']:.2f}")
        print(f"  Latency:        {stats['latency_ms']:.2f} ms")
        print(f"  Detection:      {stats['detection_ms']:.2f} ms")
        print(f"  Tracking:       {stats['tracking_ms']:.2f} ms")
        print(f"  Controller:     {stats['controller_ms']:.2f} ms")
        print(f"  Total frames:   {stats['total_frames']}")

    def reset(self):
        """Reset all metrics."""
        self.frame_times.clear()
        self.detection_times.clear()
        self.tracking_times.clear()
        self.controller_times.clear()
        self.total_frames = 0
        self.start_time = time.time()
        self.last_frame_time = time.time()


class CommandLogger:
    """
    Log robot commands for analysis.
    """

    def __init__(self):
        """Initialize command logger."""
        self.commands = []
        self.timestamps = []
        print("✓ Command logger initialized")

    def log_command(self, command: str, timestamp: Optional[float] = None):
        """
        Log a command.

        Args:
            command: Command string
            timestamp: Optional timestamp (uses current time if None)
        """
        if timestamp is None:
            timestamp = time.time()

        self.commands.append(command)
        self.timestamps.append(timestamp)

    def get_command_history(self):
        """Get full command history."""
        return list(zip(self.timestamps, self.commands))

    def get_command_distribution(self) -> Dict[str, int]:
        """
        Get distribution of commands.

        Returns:
            Dictionary mapping command to count
        """
        from collections import Counter
        return dict(Counter(self.commands))

    def print_distribution(self):
        """Print command distribution."""
        dist = self.get_command_distribution()
        total = len(self.commands)

        print("\\nCommand Distribution:")
        for cmd, count in sorted(dist.items(), key=lambda x: -x[1]):
            percentage = (count / total * 100) if total > 0 else 0
            print(f"  {cmd}: {count} ({percentage:.1f}%)")

    def get_recent_commands(self, n: int = 10):
        """
        Get n most recent commands.

        Args:
            n: Number of recent commands

        Returns:
            List of (timestamp, command) tuples
        """
        return list(zip(self.timestamps[-n:], self.commands[-n:]))

    def reset(self):
        """Reset logger."""
        self.commands.clear()
        self.timestamps.clear()
