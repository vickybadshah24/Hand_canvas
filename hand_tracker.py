"""
hand_tracker.py
===============
Thin wrapper around MediaPipe Hands.

Provides:
- Real-time detection of up to two hands.
- Per-hand 21-landmark coordinates in normalized [0,1] and pixel space.
- Handedness (Left / Right) for multi-hand role assignment.
- Optional drawing of landmarks and connections on the camera frame.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np

from config import (
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    MODEL_COMPLEXITY,
)

logger = logging.getLogger(__name__)

_mp_hands = mp.solutions.hands
_mp_drawing = mp.solutions.drawing_utils


@dataclass
class HandLandmarks:
    """Container for one detected hand."""

    landmarks_px: np.ndarray     # shape (21, 2), int pixel coords
    landmarks_norm: np.ndarray   # shape (21, 2), float in [0,1]
    handedness: str              # "Left" or "Right"
    score: float                 # handedness confidence in [0,1]


class HandTracker:
    """Encapsulates MediaPipe Hands with a friendly API."""

    def __init__(
        self,
        max_num_hands: int = MAX_NUM_HANDS,
        min_detection_confidence: float = MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = MIN_TRACKING_CONFIDENCE,
        model_complexity: int = MODEL_COMPLEXITY,
        static_image_mode: bool = False,
    ) -> None:
        self.max_num_hands = max_num_hands
        self.hands = _mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        logger.info(
            "HandTracker initialized (max_hands=%d, complexity=%d)",
            max_num_hands,
            model_complexity,
        )

    def process(self, frame_bgr: np.ndarray) -> List[HandLandmarks]:
        """Run detection on one BGR frame and return a list of detected hands."""
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)

        detected: List[HandLandmarks] = []
        if results.multi_hand_landmarks is None:
            return detected

        for hand_lms, handed in zip(
            results.multi_hand_landmarks, results.multi_handedness
        ):
            norm = np.array(
                [(lm.x, lm.y) for lm in hand_lms.landmark], dtype=np.float32
            )
            px = np.stack(
                [norm[:, 0] * w, norm[:, 1] * h], axis=1
            ).astype(np.int32)
            detected.append(
                HandLandmarks(
                    landmarks_px=px,
                    landmarks_norm=norm,
                    handedness=handed.classification[0].label,
                    score=handed.classification[0].score,
                )
            )
        return detected

    def draw(
        self,
        frame: np.ndarray,
        hands: List[HandLandmarks],
        draw_connections: bool = True,
        draw_points: bool = True,
    ) -> None:
        """Annotate the frame in place with landmarks / connections."""
        for hand in hands:
            pts = hand.landmarks_px
            if draw_connections:
                for conn in _mp_hands.HAND_CONNECTIONS:
                    a, b = conn
                    cv2.line(
                        frame,
                        tuple(pts[a]),
                        tuple(pts[b]),
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
            if draw_points:
                for i, p in enumerate(pts):
                    color = (0, 255, 255) if i == 8 else (0, 0, 255)
                    cv2.circle(frame, tuple(p), 4, color, -1, cv2.LINE_AA)

    def close(self) -> None:
        """Release MediaPipe resources."""
        self.hands.close()
        logger.info("HandTracker closed")
