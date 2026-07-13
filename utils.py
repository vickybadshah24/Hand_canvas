"""
utils.py
========
Small utility helpers used across the codebase.
"""
from __future__ import annotations

import time
from collections import deque
from typing import Tuple


class FPS:
    """Rolling-average FPS counter.

    Keeps a sliding window of frame timestamps and computes the rate as
    (frames - 1) / dt, which is robust to single-frame jitter.
    """

    def __init__(self, window: int = 30) -> None:
        self._frames: deque[float] = deque(maxlen=window)

    def tick(self) -> None:
        self._frames.append(time.monotonic())

    def fps(self) -> float:
        if len(self._frames) < 2:
            return 0.0
        dt = self._frames[-1] - self._frames[0]
        if dt <= 0:
            return 0.0
        return (len(self._frames) - 1) / dt


def distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """Euclidean distance between two 2-D points."""
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def bgr_to_hex(bgr: Tuple[int, int, int]) -> str:
    """Convert an OpenCV BGR tuple to a `#RRGGBB` hex string."""
    b, g, r = bgr
    return f"#{r:02X}{g:02X}{b:02X}"


def clamp(v: float, lo: float, hi: float) -> float:
    """Clamp `v` to the closed interval [lo, hi]."""
    return max(lo, min(hi, v))
