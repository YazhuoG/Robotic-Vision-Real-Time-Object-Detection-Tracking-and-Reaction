"""
Object detection module using YOLOv8.
"""
from typing import List, Tuple, Optional
import numpy as np
import torch
from ultralytics import YOLO


class ObjectDetector:
    """
    YOLOv8-based object detector.

    Detects objects and returns bounding boxes, classes, and confidence scores.
    """

    def __init__(self,
                 model_name: str = "yolov8n.pt",
                 confidence_threshold: float = 0.5,
                 target_classes: Optional[List[int]] = None,
                 device: str = "cuda",
                 imgsz: int = 640):
        """
        Initialize detector.

        Args:
            model_name: YOLOv8 model name (yolov8n, yolov8s, yolov8m, etc.)
            confidence_threshold: Minimum confidence for detections
            target_classes: List of class IDs to detect (None = all classes)
            device: Device to run on ('cuda' or 'cpu')
            imgsz: Input image size for inference
        """
        self.confidence_threshold = confidence_threshold
        self.target_classes = target_classes
        self.imgsz = imgsz

        # Check CUDA availability
        if device == "cuda" and not torch.cuda.is_available():
            print("Warning: CUDA requested but not available. Falling back to CPU.")
            device = "cpu"

        self.device = device

        # Load model
        print(f"Loading YOLOv8 model: {model_name} on {device}")
        self.model = YOLO(model_name)
        self.model.to(device)

        # COCO class names for reference
        self.class_names = self.model.names

        print(f"✓ Detector initialized")
        print(f"  Model: {model_name}")
        print(f"  Device: {device}")
        print(f"  Confidence threshold: {confidence_threshold}")
        print(f"  Target classes: {target_classes}")
        if target_classes:
            class_names = [self.class_names[c] for c in target_classes]
            print(f"  Target class names: {class_names}")

    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Run detection on a frame.

        Args:
            frame: Input frame (BGR format from OpenCV)

        Returns:
            Tuple of (boxes, scores, class_ids, class_names):
                - boxes: (N, 4) array of [x1, y1, x2, y2] in pixel coordinates
                - scores: (N,) array of confidence scores
                - class_ids: (N,) array of class IDs
                - class_names: (N,) array of class name strings
        """
        # Run inference
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            imgsz=self.imgsz,
            verbose=False,
            device=self.device
        )[0]  # Get first result (single image)

        # Extract detections
        boxes = results.boxes.xyxy.cpu().numpy()  # (N, 4) [x1, y1, x2, y2]
        scores = results.boxes.conf.cpu().numpy()  # (N,)
        class_ids = results.boxes.cls.cpu().numpy().astype(int)  # (N,)

        # Filter by target classes if specified
        if self.target_classes is not None:
            mask = np.isin(class_ids, self.target_classes)
            boxes = boxes[mask]
            scores = scores[mask]
            class_ids = class_ids[mask]

        # Get class names
        class_names = np.array([self.class_names[cid] for cid in class_ids])

        return boxes, scores, class_ids, class_names

    def draw_detections(self,
                       frame: np.ndarray,
                       boxes: np.ndarray,
                       scores: np.ndarray,
                       class_names: np.ndarray,
                       bbox_color: Tuple[int, int, int] = (0, 255, 0),
                       bbox_thickness: int = 2,
                       font_scale: float = 0.6,
                       font_thickness: int = 2) -> np.ndarray:
        """
        Draw detection boxes and labels on frame.

        Args:
            frame: Input frame
            boxes: (N, 4) array of [x1, y1, x2, y2]
            scores: (N,) array of confidence scores
            class_names: (N,) array of class names
            bbox_color: Color for bounding boxes (B, G, R)
            bbox_thickness: Thickness of bounding box lines
            font_scale: Font scale for text
            font_thickness: Font thickness

        Returns:
            Frame with detections drawn
        """
        import cv2

        frame_vis = frame.copy()

        for box, score, class_name in zip(boxes, scores, class_names):
            x1, y1, x2, y2 = box.astype(int)

            # Draw bounding box
            cv2.rectangle(frame_vis, (x1, y1), (x2, y2), bbox_color, bbox_thickness)

            # Prepare label
            label = f"{class_name}: {score:.2f}"

            # Get text size for background
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
            )

            # Draw label background
            cv2.rectangle(
                frame_vis,
                (x1, y1 - text_height - 10),
                (x1 + text_width, y1),
                bbox_color,
                -1
            )

            # Draw label text
            cv2.putText(
                frame_vis,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),  # Black text on colored background
                font_thickness,
                cv2.LINE_AA
            )

        return frame_vis

    def get_detection_stats(self, boxes: np.ndarray, class_names: np.ndarray) -> dict:
        """
        Get statistics about detections.

        Args:
            boxes: (N, 4) array of boxes
            class_names: (N,) array of class names

        Returns:
            Dictionary with detection statistics
        """
        stats = {
            'total_detections': len(boxes),
            'classes_detected': {},
        }

        # Count detections per class
        unique_classes, counts = np.unique(class_names, return_counts=True)
        for cls, cnt in zip(unique_classes, counts):
            stats['classes_detected'][cls] = int(cnt)

        return stats
