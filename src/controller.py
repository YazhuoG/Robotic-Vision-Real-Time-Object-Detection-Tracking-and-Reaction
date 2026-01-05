"""
Controller module for converting perception to robot commands.

Implements simple reactive behaviors based on detected/tracked objects.
"""
from typing import List, Tuple, Optional
from enum import Enum
import numpy as np


class Command(Enum):
    """Robot command enumeration."""
    STOP = "STOP"
    MOVE_FORWARD = "MOVE_FORWARD"
    TURN_LEFT = "TURN_LEFT"
    TURN_RIGHT = "TURN_RIGHT"


class SimpleController:
    """
    Simple reactive controller for person-following behavior.

    Logic:
    1. If no person detected: STOP
    2. If person is centered: MOVE_FORWARD (unless too close)
    3. If person is left of center: TURN_LEFT
    4. If person is right of center: TURN_RIGHT
    5. If person too close (large bbox): STOP
    """

    def __init__(self,
                 frame_width: int,
                 frame_height: int,
                 target_center_x: float = 0.5,
                 turn_threshold: float = 0.15,
                 min_bbox_area: float = 0.05,
                 max_bbox_area: float = 0.4):
        """
        Initialize controller.

        Args:
            frame_width: Frame width in pixels
            frame_height: Frame height in pixels
            target_center_x: Normalized target x position [0, 1]
            turn_threshold: Deviation from center to trigger turn
            min_bbox_area: Minimum normalized bbox area to trigger forward
            max_bbox_area: Maximum normalized area (too close -> stop)
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.target_center_x = target_center_x
        self.turn_threshold = turn_threshold
        self.min_bbox_area = min_bbox_area
        self.max_bbox_area = max_bbox_area

        self.frame_area = frame_width * frame_height

        print(f"✓ Controller initialized")
        print(f"  Frame size: {frame_width}x{frame_height}")
        print(f"  Target center: {target_center_x}")
        print(f"  Turn threshold: {turn_threshold}")
        print(f"  Bbox area range: [{min_bbox_area}, {max_bbox_area}]")

    def compute_command(self, tracks: np.ndarray) -> Tuple[Command, Optional[dict]]:
        """
        Compute robot command based on tracked objects.

        Args:
            tracks: (N, 5) array of [x1, y1, x2, y2, track_id]

        Returns:
            Tuple of (command, debug_info):
                - command: Command enum
                - debug_info: Dictionary with decision variables (for visualization)
        """
        # No detections -> STOP
        if len(tracks) == 0:
            return Command.STOP, {'reason': 'no_detections'}

        # Choose primary target (closest to center)
        target_track, debug_info = self._select_primary_target(tracks)

        # Compute normalized bbox center and area
        x1, y1, x2, y2, track_id = target_track
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0

        # Normalize to [0, 1]
        norm_center_x = center_x / self.frame_width
        norm_center_y = center_y / self.frame_height

        # Bbox area
        bbox_area = (x2 - x1) * (y2 - y1)
        norm_area = bbox_area / self.frame_area

        # Update debug info
        debug_info.update({
            'track_id': int(track_id),
            'center_x': center_x,
            'center_y': center_y,
            'norm_center_x': norm_center_x,
            'norm_area': norm_area,
            'bbox': [x1, y1, x2, y2]
        })

        # Decision logic
        deviation = norm_center_x - self.target_center_x

        # Too close
        if norm_area > self.max_bbox_area:
            debug_info['reason'] = 'too_close'
            return Command.STOP, debug_info

        # Too small (too far or uncertain)
        if norm_area < self.min_bbox_area:
            debug_info['reason'] = 'too_far'
            return Command.STOP, debug_info

        # Turn if off-center
        if abs(deviation) > self.turn_threshold:
            if deviation < 0:
                debug_info['reason'] = 'target_left'
                return Command.TURN_LEFT, debug_info
            else:
                debug_info['reason'] = 'target_right'
                return Command.TURN_RIGHT, debug_info

        # Centered and good distance -> move forward
        debug_info['reason'] = 'centered'
        return Command.MOVE_FORWARD, debug_info

    def _select_primary_target(self, tracks: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Select primary target from multiple tracks.

        Strategy: Choose track closest to frame center.

        Args:
            tracks: (N, 5) array of tracks

        Returns:
            Tuple of (selected_track, debug_info)
        """
        # Compute distance of each track to frame center
        center_x = self.frame_width / 2.0
        center_y = self.frame_height / 2.0

        distances = []
        for track in tracks:
            x1, y1, x2, y2, track_id = track
            bbox_center_x = (x1 + x2) / 2.0
            bbox_center_y = (y1 + y2) / 2.0

            dist = np.sqrt((bbox_center_x - center_x)**2 + (bbox_center_y - center_y)**2)
            distances.append(dist)

        # Select closest
        min_idx = np.argmin(distances)
        selected_track = tracks[min_idx]

        debug_info = {
            'num_tracks': len(tracks),
            'selected_index': min_idx,
            'distance_to_center': distances[min_idx]
        }

        return selected_track, debug_info

    def draw_command_overlay(self,
                            frame: np.ndarray,
                            command: Command,
                            debug_info: Optional[dict] = None,
                            font_scale: float = 0.8,
                            font_thickness: int = 2) -> np.ndarray:
        """
        Draw command and debug info on frame.

        Args:
            frame: Input frame
            command: Command enum
            debug_info: Debug information dictionary
            font_scale: Font scale
            font_thickness: Font thickness

        Returns:
            Frame with overlay
        """
        import cv2

        frame_vis = frame.copy()

        # Command color mapping
        command_colors = {
            Command.STOP: (0, 0, 255),           # Red
            Command.MOVE_FORWARD: (0, 255, 0),   # Green
            Command.TURN_LEFT: (255, 0, 0),      # Blue
            Command.TURN_RIGHT: (255, 255, 0)    # Cyan
        }

        color = command_colors.get(command, (255, 255, 255))

        # Draw command at top
        command_text = f"CMD: {command.value}"
        (text_width, text_height), baseline = cv2.getTextSize(
            command_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )

        # Background
        cv2.rectangle(
            frame_vis,
            (10, 10),
            (20 + text_width, 20 + text_height),
            color,
            -1
        )

        # Text
        cv2.putText(
            frame_vis,
            command_text,
            (15, 15 + text_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),  # Black text
            font_thickness,
            cv2.LINE_AA
        )

        # Draw debug info if available
        if debug_info:
            y_offset = 50 + text_height

            # Draw reason
            if 'reason' in debug_info:
                reason_text = f"Reason: {debug_info['reason']}"
                cv2.putText(
                    frame_vis,
                    reason_text,
                    (15, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )
                y_offset += 25

            # Draw target info
            if 'track_id' in debug_info:
                target_text = f"Target ID: {debug_info['track_id']}"
                cv2.putText(
                    frame_vis,
                    target_text,
                    (15, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )
                y_offset += 25

            # Draw center line and target center
            frame_h, frame_w = frame_vis.shape[:2]
            target_x = int(self.target_center_x * frame_w)

            # Vertical center line
            cv2.line(
                frame_vis,
                (target_x, 0),
                (target_x, frame_h),
                (0, 255, 255),  # Yellow
                1
            )

            # Draw target bbox if available
            if 'bbox' in debug_info:
                x1, y1, x2, y2 = [int(v) for v in debug_info['bbox']]
                bbox_center_x = int((x1 + x2) / 2)
                bbox_center_y = int((y1 + y2) / 2)

                # Draw line from bbox center to target center
                cv2.line(
                    frame_vis,
                    (bbox_center_x, bbox_center_y),
                    (target_x, bbox_center_y),
                    (255, 0, 255),  # Magenta
                    2
                )

                # Draw dot at bbox center
                cv2.circle(frame_vis, (bbox_center_x, bbox_center_y), 5, (255, 0, 255), -1)

        return frame_vis

    def get_command_string(self, command: Command) -> str:
        """Get command as string."""
        return command.value
