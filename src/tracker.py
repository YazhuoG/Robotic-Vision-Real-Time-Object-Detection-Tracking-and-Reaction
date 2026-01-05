"""
Multi-object tracking using SORT (Simple Online and Realtime Tracking).

Based on: https://github.com/abewley/sort
"""
from typing import List, Tuple
import numpy as np
from filterpy.kalman import KalmanFilter


def iou_batch(bboxes1: np.ndarray, bboxes2: np.ndarray) -> np.ndarray:
    """
    Compute IOU between two sets of bounding boxes.

    Args:
        bboxes1: (N, 4) array of [x1, y1, x2, y2]
        bboxes2: (M, 4) array of [x1, y1, x2, y2]

    Returns:
        (N, M) array of IOUs
    """
    if len(bboxes1) == 0 or len(bboxes2) == 0:
        return np.zeros((len(bboxes1), len(bboxes2)))

    # Expand dimensions for broadcasting
    bboxes1 = np.expand_dims(bboxes1, 1)  # (N, 1, 4)
    bboxes2 = np.expand_dims(bboxes2, 0)  # (1, M, 4)

    # Compute intersection
    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])

    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    intersection = w * h

    # Compute union
    area1 = (bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])
    area2 = (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1])
    union = area1 + area2 - intersection

    iou = intersection / (union + 1e-6)
    return iou


def linear_assignment(cost_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve linear assignment problem using Hungarian algorithm.

    Args:
        cost_matrix: (N, M) cost matrix

    Returns:
        Tuple of (matches, unmatched_a, unmatched_b):
            - matches: (K, 2) array of matched indices
            - unmatched_a: indices in A that are unmatched
            - unmatched_b: indices in B that are unmatched
    """
    try:
        import lap
        _, x, y = lap.lapjv(cost_matrix, extend_cost=True)
        matches = np.array([[i, x[i]] for i in range(len(x)) if x[i] >= 0])
        unmatched_a = np.where(x < 0)[0]
        unmatched_b = np.where(y < 0)[0]
    except ImportError:
        # Fallback to scipy if lap not available
        from scipy.optimize import linear_sum_assignment
        x, y = linear_sum_assignment(cost_matrix)
        matches = np.array([[i, j] for i, j in zip(x, y)])

        all_a = set(range(cost_matrix.shape[0]))
        all_b = set(range(cost_matrix.shape[1]))
        matched_a = set(x)
        matched_b = set(y)

        unmatched_a = np.array(list(all_a - matched_a))
        unmatched_b = np.array(list(all_b - matched_b))

    return matches, unmatched_a, unmatched_b


def associate_detections_to_trackers(detections: np.ndarray,
                                     trackers: np.ndarray,
                                     iou_threshold: float = 0.3) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Assign detections to tracked objects using IOU.

    Args:
        detections: (N, 4) array of detections [x1, y1, x2, y2]
        trackers: (M, 4) array of predicted tracker positions [x1, y1, x2, y2]
        iou_threshold: Minimum IOU for match

    Returns:
        Tuple of (matches, unmatched_detections, unmatched_trackers)
    """
    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0,), dtype=int)

    if len(detections) == 0:
        return np.empty((0, 2), dtype=int), np.empty((0,), dtype=int), np.arange(len(trackers))

    iou_matrix = iou_batch(detections, trackers)

    # Convert IOU to cost (1 - IOU)
    cost_matrix = 1 - iou_matrix

    matches, unmatched_detections, unmatched_trackers = linear_assignment(cost_matrix)

    # Filter out matches with low IOU
    if len(matches) > 0:
        valid_matches = []
        for m in matches:
            if iou_matrix[m[0], m[1]] >= iou_threshold:
                valid_matches.append(m)

        if len(valid_matches) == 0:
            matches = np.empty((0, 2), dtype=int)
        else:
            matches = np.array(valid_matches)

        # Add back filtered matches to unmatched
        matched_det_indices = matches[:, 0] if len(matches) > 0 else np.array([])
        matched_trk_indices = matches[:, 1] if len(matches) > 0 else np.array([])

        all_det_indices = set(range(len(detections)))
        all_trk_indices = set(range(len(trackers)))

        unmatched_detections = np.array(list(all_det_indices - set(matched_det_indices)))
        unmatched_trackers = np.array(list(all_trk_indices - set(matched_trk_indices)))

    return matches, unmatched_detections, unmatched_trackers


class KalmanBoxTracker:
    """
    Kalman filter for tracking bounding boxes in image space.

    State: [x, y, s, r, dx, dy, ds]
        where (x, y) is box center, s is scale (area), r is aspect ratio
    """
    count = 0  # Global track ID counter

    def __init__(self, bbox: np.ndarray):
        """
        Initialize tracker with initial bounding box.

        Args:
            bbox: [x1, y1, x2, y2]
        """
        # Define constant velocity model
        self.kf = KalmanFilter(dim_x=7, dim_z=4)

        # State transition matrix
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],  # x = x + dx
            [0, 1, 0, 0, 0, 1, 0],  # y = y + dy
            [0, 0, 1, 0, 0, 0, 1],  # s = s + ds
            [0, 0, 0, 1, 0, 0, 0],  # r = r
            [0, 0, 0, 0, 1, 0, 0],  # dx = dx
            [0, 0, 0, 0, 0, 1, 0],  # dy = dy
            [0, 0, 0, 0, 0, 0, 1]   # ds = ds
        ])

        # Measurement matrix (we observe x, y, s, r)
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])

        # Measurement noise
        self.kf.R[2:, 2:] *= 10.

        # Process noise
        self.kf.P[4:, 4:] *= 1000.  # High uncertainty for velocity
        self.kf.P *= 10.

        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        # Initialize state
        self.kf.x[:4] = self._convert_bbox_to_z(bbox)

        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def update(self, bbox: np.ndarray):
        """
        Update tracker with new detection.

        Args:
            bbox: [x1, y1, x2, y2]
        """
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(self._convert_bbox_to_z(bbox))

    def predict(self):
        """
        Advance state and return predicted bounding box.

        Returns:
            Predicted bbox [x1, y1, x2, y2]
        """
        if self.kf.x[6] + self.kf.x[2] <= 0:
            self.kf.x[6] = 0

        self.kf.predict()
        self.age += 1

        if self.time_since_update > 0:
            self.hit_streak = 0

        self.time_since_update += 1
        self.history.append(self._convert_x_to_bbox(self.kf.x))
        return self.history[-1]

    def get_state(self) -> np.ndarray:
        """
        Return current bounding box estimate.

        Returns:
            bbox [x1, y1, x2, y2]
        """
        return self._convert_x_to_bbox(self.kf.x)

    @staticmethod
    def _convert_bbox_to_z(bbox: np.ndarray) -> np.ndarray:
        """
        Convert [x1, y1, x2, y2] to [x, y, s, r].

        where x,y is center, s is scale/area, r is aspect ratio
        """
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = bbox[0] + w / 2.
        y = bbox[1] + h / 2.
        s = w * h
        r = w / (h + 1e-6)
        return np.array([x, y, s, r]).reshape((4, 1))

    @staticmethod
    def _convert_x_to_bbox(x: np.ndarray) -> np.ndarray:
        """
        Convert [x, y, s, r] to [x1, y1, x2, y2].
        """
        w = np.sqrt(x[2] * x[3])
        h = x[2] / (w + 1e-6)
        return np.array([
            x[0] - w / 2.,
            x[1] - h / 2.,
            x[0] + w / 2.,
            x[1] + h / 2.
        ]).flatten()


class SORTTracker:
    """
    SORT: Simple Online and Realtime Tracking.
    """

    def __init__(self, max_age: int = 30, min_hits: int = 3, iou_threshold: float = 0.3):
        """
        Initialize SORT tracker.

        Args:
            max_age: Maximum frames to keep track without detection
            min_hits: Minimum detections before track is confirmed
            iou_threshold: IOU threshold for matching
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count = 0

        print(f"✓ SORT Tracker initialized")
        print(f"  max_age: {max_age}")
        print(f"  min_hits: {min_hits}")
        print(f"  iou_threshold: {iou_threshold}")

    def update(self, detections: np.ndarray) -> np.ndarray:
        """
        Update tracker with new detections.

        Args:
            detections: (N, 4) array of [x1, y1, x2, y2]

        Returns:
            (M, 5) array of [x1, y1, x2, y2, track_id] for confirmed tracks
        """
        self.frame_count += 1

        # Get predicted locations from existing trackers
        trks = np.zeros((len(self.trackers), 4))
        to_del = []

        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()
            trk[:] = pos
            if np.any(np.isnan(pos)):
                to_del.append(t)

        # Remove invalid trackers
        for t in reversed(to_del):
            self.trackers.pop(t)
        trks = np.delete(trks, to_del, axis=0)

        # Associate detections to trackers
        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            detections, trks, self.iou_threshold
        )

        # Update matched trackers
        for m in matched:
            self.trackers[m[1]].update(detections[m[0]])

        # Create new trackers for unmatched detections
        for i in unmatched_dets:
            trk = KalmanBoxTracker(detections[i])
            self.trackers.append(trk)

        # Return confirmed tracks
        ret = []
        for trk in self.trackers:
            # Only return tracks that have been seen enough times
            if trk.time_since_update < 1 and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                d = trk.get_state()
                ret.append(np.concatenate((d, [trk.id])))

        # Remove dead tracks
        self.trackers = [t for t in self.trackers if t.time_since_update < self.max_age]

        if len(ret) > 0:
            return np.array(ret)
        return np.empty((0, 5))

    def get_active_track_count(self) -> int:
        """Get number of currently active tracks."""
        return len([t for t in self.trackers if t.time_since_update < 1])

    def reset(self):
        """Reset tracker state."""
        self.trackers = []
        self.frame_count = 0
        KalmanBoxTracker.count = 0
