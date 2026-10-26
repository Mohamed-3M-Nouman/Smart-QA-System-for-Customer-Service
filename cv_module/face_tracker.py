import cv2
import mediapipe as mp
import numpy as np
from typing import List, Tuple, Optional


class FaceTracker:
    """
    Real-time face detection and tracking using MediaPipe Face Detection.
    Extracts face bounding boxes and cropped regions of interest (ROI) in RGB format.
    """

    def __init__(self, min_detection_confidence: float = 0.7, model_selection: int = 0):
        """
        Initialize the MediaPipe face detector.

        Args:
            min_detection_confidence (float): Minimum confidence value ([0.0, 1.0]) for face detection.
            model_selection (int): 0 for short-range faces (within 2 meters, e.g. webcam),
                                   1 for full-range faces (within 5 meters).
        """
        self.min_detection_confidence = min_detection_confidence
        self.model_selection = model_selection

        self.mp_face_detection = mp.solutions.face_detection
        self.detector = self.mp_face_detection.FaceDetection(
            model_selection=self.model_selection,
            min_detection_confidence=self.min_detection_confidence
        )

    def detect_faces(self, frame: np.ndarray) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        Detect faces in a BGR video frame and extract cropped face ROIs in RGB format.

        Args:
            frame (np.ndarray): Input image/frame in BGR format (standard OpenCV format).

        Returns:
            List[Tuple[np.ndarray, Tuple[int, int, int, int]]]: A list of tuples, where each tuple contains:
                - roi_rgb (np.ndarray): Cropped face region in RGB format.
                - bbox (Tuple[int, int, int, int]): Bounding box (x, y, w, h) in pixel coordinates.
        """
        if frame is None or frame.size == 0:
            return []

        ih, iw, _ = frame.shape
        # Convert BGR frame to RGB for MediaPipe processing and DL model input
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb_frame)

        detected_faces: List[Tuple[np.ndarray, Tuple[int, int, int, int]]] = []

        if not results.detections:
            return detected_faces

        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box

            # Convert relative coordinates to absolute pixel coordinates
            x = int(bboxC.xmin * iw)
            y = int(bboxC.ymin * ih)
            w = int(bboxC.width * iw)
            h = int(bboxC.height * ih)

            # Clamp coordinates to frame boundaries to avoid index errors
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(iw, x + w)
            y2 = min(ih, y + h)

            clamped_w = x2 - x1
            clamped_h = y2 - y1

            if clamped_w <= 0 or clamped_h <= 0:
                continue

            # Extract cropped face ROI in RGB format
            roi_rgb = rgb_frame[y1:y2, x1:x2]

            if roi_rgb.size == 0:
                continue

            detected_faces.append((roi_rgb, (x1, y1, clamped_w, clamped_h)))

        return detected_faces

    def detect_primary_face(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
        """
        Convenience method to retrieve the primary (largest) face detected in the frame.

        Args:
            frame (np.ndarray): Input image/frame in BGR format.

        Returns:
            Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
                - roi_rgb: Cropped face ROI in RGB format or None if no face detected.
                - bbox: (x, y, w, h) coordinates or None if no face detected.
        """
        faces = self.detect_faces(frame)
        if not faces:
            return None, None

        # Select the face with the largest area (width * height)
        primary_face = max(faces, key=lambda item: item[1][2] * item[1][3])
        return primary_face

    def close(self):
        """Release MediaPipe detector resources."""
        if hasattr(self, 'detector') and self.detector is not None:
            self.detector.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
