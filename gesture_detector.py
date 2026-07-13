"""
gesture_detector.py
===================
Recognize discrete hand gestures from MediaPipe hand landmarks.

Gestures
--------
Gesture        | Finger pattern                                  | Action
---------------|-------------------------------------------------|---------------------
INDEX_ONLY     | index up, others folded                          | Draw
PINCH          | thumb-index tip distance < threshold             | Stop / hover
INDEX_MIDDLE   | index + middle up, ring + pinky folded           | Move cursor (no draw)
OPEN_PALM      | all five fingers extended, thumb spread wide      | Clear canvas (hold)
THREE_FINGERS  | index + middle + ring up, thumb + pinky folded    | Cycle color
FOUR_FINGERS   | four fingers up, thumb folded                     | Increase brush size
FIVE_FINGERS   | five fingers extended, thumb against index        | Decrease brush size
THUMB_PINKY    | thumb + pinky extended, others folded             | Save drawing
FIST           | all fingers folded                                | Pause drawing
UNKNOWN        | none of the above matched                         | No-op

OPEN_PALM vs FIVE_FINGERS
-------------------------
Both have all five fingertips extended, but OPEN_PALM has the thumb spread
wide (thumb-index tip distance > 60% of palm size) while FIVE_FINGERS has
the thumb tucked against the side of the index finger. This distinction
lets us map them to different actions (clear vs decrease brush size).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Tuple

import numpy as np

from config import INDEX_MCP, INDEX_TIP, PINKY_TIP, THUMB_TIP, WRIST

logger = logging.getLogger(__name__)


class Gesture(str, Enum):
    INDEX_ONLY = "INDEX_ONLY"
    PINCH = "PINCH"
    INDEX_MIDDLE = "INDEX_MIDDLE"
    OPEN_PALM = "OPEN_PALM"
    THREE_FINGERS = "THREE_FINGERS"
    FOUR_FINGERS = "FOUR_FINGERS"
    FIVE_FINGERS = "FIVE_FINGERS"
    THUMB_PINKY = "THUMB_PINKY"
    FIST = "FIST"
    UNKNOWN = "UNKNOWN"


GESTURE_LABELS = {
    Gesture.INDEX_ONLY:    "Draw (Index)",
    Gesture.PINCH:         "Hover (Pinch)",
    Gesture.INDEX_MIDDLE:  "Move Cursor",
    Gesture.OPEN_PALM:     "Clear (Open Palm)",
    Gesture.THREE_FINGERS: "Change Color",
    Gesture.FOUR_FINGERS:  "Bigger Brush",
    Gesture.FIVE_FINGERS:  "Smaller Brush",
    Gesture.THUMB_PINKY:   "Save",
    Gesture.FIST:          "Pause",
    Gesture.UNKNOWN:       "Idle",
}


@dataclass
class FingerState:
    """Per-finger extended flag, order = [thumb, index, middle, ring, pinky]."""

    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool

    def as_tuple(self) -> Tuple[bool, bool, bool, bool, bool]:
        return (self.thumb, self.index, self.middle, self.ring, self.pinky)

    def count(self) -> int:
        return sum(self.as_tuple())


class GestureDetector:
    """Stateless gesture classifier."""

    PINCH_REL_THRESHOLD: float = 0.35       # thumb-index / palm ratio for pinch
    THUMB_PINKY_MIN_RATIO: float = 0.85     # thumb-pinky / palm for save pose
    THUMB_SPREAD_THRESHOLD: float = 0.6     # thumb-index spread ratio for OPEN_PALM
    FINGER_EXTEND_FACTOR: float = 1.10      # tip-vs-pip distance ratio for "extended"
    THUMB_EXTEND_FACTOR: float = 1.05       # thumb tip-vs-IP distance from index MCP

    def detect(
        self, landmarks_px: np.ndarray, landmarks_norm: np.ndarray
    ) -> Gesture:
        """Classify a single hand's pose into a Gesture."""
        fingers = self._finger_states(landmarks_norm)
        pinch = self._is_pinch(landmarks_norm)
        thumb_pinky = self._is_thumb_pinky(landmarks_norm, fingers)

        # Pinch has highest priority — useful for "hover" / stop-drawing
        if pinch:
            return Gesture.PINCH
        if thumb_pinky:
            return Gesture.THUMB_PINKY

        cnt = fingers.count()
        if cnt == 0:
            return Gesture.FIST
        if cnt == 5:
            # Distinguish OPEN_PALM (thumb spread wide) from FIVE_FINGERS
            # (thumb against index).
            spread = self._thumb_index_spread_ratio(landmarks_norm)
            return Gesture.OPEN_PALM if spread > self.THUMB_SPREAD_THRESHOLD else Gesture.FIVE_FINGERS
        if cnt == 4 and not fingers.thumb:
            return Gesture.FOUR_FINGERS
        if cnt == 3 and fingers.index and fingers.middle and fingers.ring:
            return Gesture.THREE_FINGERS
        if cnt == 2 and fingers.index and fingers.middle:
            return Gesture.INDEX_MIDDLE
        if cnt == 1 and fingers.index:
            return Gesture.INDEX_ONLY
        return Gesture.UNKNOWN

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _palm_size(norm: np.ndarray) -> float:
        """Reference length: wrist (0) -> middle MCP (9)."""
        d = norm[9] - norm[0]
        return float(np.linalg.norm(d) + 1e-6)

    def _finger_states(self, norm: np.ndarray) -> FingerState:
        """
        Per-finger "extended" flags.

        For the four fingers (index/middle/ring/pinky) a finger is extended
        when its tip is at least FINGER_EXTEND_FACTOR times farther from the
        wrist than its PIP joint. This is orientation-independent.

        For the thumb we use a lateral test: the thumb tip's distance to
        the index MCP is compared against the thumb IP's distance to the
        index MCP. If the tip is farther, the thumb is extended.
        """
        wrist = norm[WRIST]

        # Thumb -----------------------------------------------------------
        idx_mcp = norm[INDEX_MCP]
        thumb_tip_d = float(np.linalg.norm(norm[THUMB_TIP] - idx_mcp))
        thumb_ip_d = float(np.linalg.norm(norm[3] - idx_mcp))
        thumb_extended = thumb_tip_d > thumb_ip_d * self.THUMB_EXTEND_FACTOR

        # Other fingers ---------------------------------------------------
        def finger_up(tip: int, pip: int) -> bool:
            tip_d = float(np.linalg.norm(norm[tip] - wrist))
            pip_d = float(np.linalg.norm(norm[pip] - wrist))
            return tip_d > pip_d * self.FINGER_EXTEND_FACTOR

        return FingerState(
            thumb=thumb_extended,
            index=finger_up(8, 6),
            middle=finger_up(12, 10),
            ring=finger_up(16, 14),
            pinky=finger_up(20, 18),
        )

    def _is_pinch(self, norm: np.ndarray) -> bool:
        """Thumb-index pinch: tip distance small relative to palm size."""
        palm = self._palm_size(norm)
        d = float(np.linalg.norm(norm[THUMB_TIP] - norm[INDEX_TIP]))
        return (d / palm) < self.PINCH_REL_THRESHOLD

    def _is_thumb_pinky(self, norm: np.ndarray, fingers: FingerState) -> bool:
        """Thumb + pinky extended, index/middle/ring folded (the 'call me' pose)."""
        if not (fingers.thumb and fingers.pinky):
            return False
        if fingers.index or fingers.middle or fingers.ring:
            return False
        palm = self._palm_size(norm)
        d = float(np.linalg.norm(norm[THUMB_TIP] - norm[PINKY_TIP]))
        return (d / palm) > self.THUMB_PINKY_MIN_RATIO

    def _thumb_index_spread_ratio(self, norm: np.ndarray) -> float:
        """Thumb-index tip distance / palm size — high for OPEN_PALM."""
        palm = self._palm_size(norm)
        d = float(np.linalg.norm(norm[THUMB_TIP] - norm[INDEX_TIP]))
        return d / palm
