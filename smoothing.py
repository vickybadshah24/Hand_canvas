"""
smoothing.py
============
Temporal smoothing filters for finger / cursor tracking.

The One-Euro Filter (Casiez et al., 2012) adapts its cutoff frequency to the
speed of the signal: when the finger moves slowly the filter is highly
smoothed to remove jitter; when the finger moves fast the smoothing is
reduced to minimize lag. This makes it ideal for air drawing, where the user
expects both stable handwriting and responsive strokes.

Reference: https://gery.casiez.net/1euro/
"""
from __future__ import annotations

import math
import time
from typing import Optional, Tuple

from config import (
    ONE_EURO_BETA,
    ONE_EURO_D_CUTOFF,
    ONE_EURO_FREQ_HZ,
    ONE_EURO_MIN_CUTOFF,
)


class LowPassFilter:
    """First-order low-pass filter with a configurable alpha."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha: float = alpha
        self._y: Optional[float] = None
        self._has_value: bool = False

    def update(self, x: float, alpha: Optional[float] = None) -> float:
        """Push a new sample, return the filtered value."""
        a = self.alpha if alpha is None else alpha
        if not self._has_value:
            # Initialize on first sample so the filter doesn't smear
            # an arbitrary zero into the output.
            self._y = x
            self._has_value = True
        else:
            self._y = a * x + (1.0 - a) * self._y  # type: ignore[operator]
        return self._y  # type: ignore[return-value]

    def last_value(self) -> Optional[float]:
        return self._y

    def reset(self) -> None:
        self._y = None
        self._has_value = False


class OneEuroFilter:
    """One-Euro adaptive low-pass filter for 1-D signals."""

    def __init__(
        self,
        freq: float = ONE_EURO_FREQ_HZ,
        mincutoff: float = ONE_EURO_MIN_CUTOFF,
        beta: float = ONE_EURO_BETA,
        dcutoff: float = ONE_EURO_D_CUTOFF,
    ) -> None:
        if freq <= 0.0:
            raise ValueError("freq must be > 0")
        if mincutoff <= 0.0 or dcutoff <= 0.0:
            raise ValueError("cutoff frequencies must be > 0")
        self.freq: float = freq
        self.mincutoff: float = mincutoff
        self.beta: float = beta
        self.dcutoff: float = dcutoff
        self._x_filter: LowPassFilter = LowPassFilter()
        self._dx_filter: LowPassFilter = LowPassFilter()
        self._last_time: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        te = 1.0 / freq
        return 1.0 / (1.0 + tau / te)

    def update(self, x: float, timestamp: Optional[float] = None) -> float:
        """Push a new sample and return the smoothed value."""
        if timestamp is None:
            timestamp = time.monotonic()
        if self._last_time is not None and timestamp > self._last_time:
            dt = timestamp - self._last_time
            if dt > 0:
                self.freq = 1.0 / dt
        self._last_time = timestamp

        # Estimate derivative of the raw signal
        prev_x = self._x_filter.last_value()
        dx = 0.0 if prev_x is None else (x - prev_x) * self.freq
        edx = self._dx_filter.update(dx, alpha=self._alpha(self.dcutoff, self.freq))

        # Adaptive cutoff: faster motion -> higher cutoff -> less smoothing
        cutoff = self.mincutoff + self.beta * abs(edx)
        return self._x_filter.update(x, alpha=self._alpha(cutoff, self.freq))

    def reset(self) -> None:
        self._x_filter.reset()
        self._dx_filter.reset()
        self._last_time = None


class Vec2OneEuro:
    """Convenience wrapper that applies OneEuro to (x, y) independently."""

    def __init__(self, **kwargs) -> None:
        self._fx = OneEuroFilter(**kwargs)
        self._fy = OneEuroFilter(**kwargs)

    def update(
        self, x: float, y: float, timestamp: Optional[float] = None
    ) -> Tuple[float, float]:
        sx = self._fx.update(x, timestamp)
        sy = self._fy.update(y, timestamp)
        return sx, sy

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
