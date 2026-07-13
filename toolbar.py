"""
toolbar.py
==========
Floating toolbar rendered on top of the camera frame.

Layout: a horizontal panel at the top of the screen containing
- Round color chips (one per palette entry in TOOLBAR_COLORS)
- Square action buttons: Brush, Eraser, Undo, Redo, Clear, Save, Shape

Activation: the user points the index finger at a button and holds for
TOOLBAR_HOLD_TIME_S seconds. A progress ring fills around the chip (or a
progress bar fills inside the action button) while the dwell is in
progress; on completion the action fires and the dwell state resets.

Multi-hand support: a second hand can operate the toolbar while the
primary hand keeps drawing.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import (
    ACTION_BUTTON_SIZE,
    COLOR_CHIP_RADIUS,
    COLOR_PALETTE,
    THEME_DARK,
    THEME_DARK_ACCENT,
    THEME_DARK_PANEL,
    THEME_DARK_SUBTLE,
    THEME_DARK_TEXT,
    THEME_LIGHT_ACCENT,
    THEME_LIGHT_PANEL,
    THEME_LIGHT_SUBTLE,
    THEME_LIGHT_TEXT,
    TOOLBAR_COLORS,
    TOOLBAR_HEIGHT,
    TOOLBAR_HOLD_TIME_S,
    TOOLBAR_HIT_RADIUS,
    TOOLBAR_MARGIN,
)

logger = logging.getLogger(__name__)


@dataclass
class Button:
    id: str
    label: str
    rect: Tuple[int, int, int, int]    # x, y, w, h (for color chips, x,y = center)
    kind: str                           # "color" | "action"
    payload: Optional[Tuple[int, int, int]] = None   # BGR color for chips


class Toolbar:
    """Floating toolbar at the top of the screen."""

    def __init__(self, width: int, dark: bool = THEME_DARK) -> None:
        self.width = width
        self.dark = dark
        self.height = TOOLBAR_HEIGHT
        self.margin = TOOLBAR_MARGIN
        self.hold_time: float = TOOLBAR_HOLD_TIME_S
        self.hit_radius: int = TOOLBAR_HIT_RADIUS

        # Per-button dwell state
        self._active_button_id: Optional[str] = None
        self._dwell_start: Optional[float] = None

        self.buttons: List[Button] = self._build_layout()
        self._callbacks: Dict[str, Callable[[], None]] = {}

    # ------------------------------------------------------------------ #
    # Theme
    # ------------------------------------------------------------------ #
    def _theme(self, key: str) -> Tuple[int, int, int]:
        if self.dark:
            return {
                "panel": THEME_DARK_PANEL,
                "text": THEME_DARK_TEXT,
                "accent": THEME_DARK_ACCENT,
                "subtle": THEME_DARK_SUBTLE,
            }[key]
        return {
            "panel": THEME_LIGHT_PANEL,
            "text": THEME_LIGHT_TEXT,
            "accent": THEME_LIGHT_ACCENT,
            "subtle": THEME_LIGHT_SUBTLE,
        }[key]

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #
    def _build_layout(self) -> List[Button]:
        buttons: List[Button] = []
        x = self.margin
        y = self.margin

        # Round color chips
        for name in TOOLBAR_COLORS:
            buttons.append(
                Button(
                    id=f"color:{name}",
                    label=name,
                    rect=(
                        x + COLOR_CHIP_RADIUS,
                        y + COLOR_CHIP_RADIUS,
                        COLOR_CHIP_RADIUS * 2,
                        COLOR_CHIP_RADIUS * 2,
                    ),
                    kind="color",
                    payload=COLOR_PALETTE[name],
                )
            )
            x += COLOR_CHIP_RADIUS * 2 + self.margin

        # Spacer
        x += self.margin * 2

        # Action buttons (compact single-letter labels)
        actions: List[Tuple[str, str]] = [
            ("action:brush",  "B"),
            ("action:eraser", "E"),
            ("action:undo",   "U"),
            ("action:redo",   "R"),
            ("action:clear",  "C"),
            ("action:save",   "S"),
            ("action:shape",  "[]"),
        ]
        bw, bh = ACTION_BUTTON_SIZE
        for bid, label in actions:
            buttons.append(
                Button(
                    id=bid,
                    label=label,
                    rect=(x, y + 2, bw, bh),
                    kind="action",
                )
            )
            x += bw + self.margin // 2

        return buttons

    # ------------------------------------------------------------------ #
    # Hit testing + dwell
    # ------------------------------------------------------------------ #
    def hit_test(self, x: int, y: int) -> Optional[Button]:
        """Return the button under (x, y), or None."""
        for btn in self.buttons:
            if btn.kind == "color":
                cx, cy, _, _ = btn.rect
                r = COLOR_CHIP_RADIUS + self.hit_radius // 2
                if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                    return btn
            else:
                bx, by, bw, bh = btn.rect
                if bx - 4 <= x <= bx + bw + 4 and by - 4 <= y <= by + bh + 4:
                    return btn
        return None

    def update(
        self, cursor: Optional[Tuple[int, int]], now: Optional[float] = None
    ) -> Optional[str]:
        """
        Advance dwell state given the current cursor position.

        Returns the id of the button that was *confirmed* on this call,
        or None. After firing, the dwell state resets so the user must
        release the button (move cursor away) before re-triggering.
        """
        if now is None:
            now = time.monotonic()
        hit = self.hit_test(*cursor) if cursor is not None else None

        if hit is None:
            self._active_button_id = None
            self._dwell_start = None
            return None

        if hit.id != self._active_button_id:
            self._active_button_id = hit.id
            self._dwell_start = now
            return None

        # Same button held — check if it has dwelled long enough
        if self._dwell_start is not None and (now - self._dwell_start) >= self.hold_time:
            self._dwell_start = None
            self._active_button_id = None
            logger.info("Toolbar confirmed: %s", hit.id)
            return hit.id
        return None

    def dwell_progress(
        self, now: Optional[float] = None
    ) -> Tuple[Optional[str], float]:
        """Return (active button id, [0,1] progress) for the progress-ring UI."""
        if self._active_button_id is None or self._dwell_start is None:
            return None, 0.0
        if now is None:
            now = time.monotonic()
        p = min(1.0, (now - self._dwell_start) / self.hold_time)
        return self._active_button_id, p

    # ------------------------------------------------------------------ #
    # Callbacks
    # ------------------------------------------------------------------ #
    def register(self, button_id: str, fn: Callable[[], None]) -> None:
        self._callbacks[button_id] = fn

    def fire(self, button_id: str) -> None:
        fn = self._callbacks.get(button_id)
        if fn is not None:
            fn()

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def draw(
        self,
        frame: np.ndarray,
        active_color: Tuple[int, int, int],
    ) -> None:
        panel = self._theme("panel")
        text = self._theme("text")
        accent = self._theme("accent")
        subtle = self._theme("subtle")

        # Panel background
        panel_h = self.height + self.margin
        cv2.rectangle(
            frame, (0, 0), (self.width, panel_h), panel, -1, cv2.LINE_AA
        )
        cv2.line(
            frame, (0, panel_h), (self.width, panel_h),
            subtle, 1, cv2.LINE_AA,
        )

        now = time.monotonic()
        active_btn_id, progress = self.dwell_progress(now)

        for btn in self.buttons:
            if btn.kind == "color":
                self._draw_color_chip(
                    frame, btn, text, accent, active_btn_id, progress,
                    is_selected=(btn.payload == active_color),
                )
            else:
                self._draw_action_button(
                    frame, btn, text, accent, subtle, active_btn_id, progress
                )

    def _draw_color_chip(
        self,
        frame: np.ndarray,
        btn: Button,
        text_color: Tuple[int, int, int],
        accent: Tuple[int, int, int],
        active_id: Optional[str],
        progress: float,
        is_selected: bool,
    ) -> None:
        cx, cy, _, _ = btn.rect
        radius = COLOR_CHIP_RADIUS
        bgr = btn.payload if btn.payload is not None else (128, 128, 128)
        # Body
        cv2.circle(frame, (cx, cy), radius, bgr, -1, cv2.LINE_AA)
        # Selection ring (selected color in palette)
        if is_selected:
            cv2.circle(frame, (cx, cy), radius + 4, accent, 2, cv2.LINE_AA)
        # White border for visibility on similar-color backgrounds
        cv2.circle(frame, (cx, cy), radius, (255, 255, 255), 1, cv2.LINE_AA)
        # Dwell progress ring (arcs from -90deg clockwise)
        if active_id == btn.id and progress > 0:
            angle = int(360 * progress)
            cv2.ellipse(
                frame, (cx, cy),
                (radius + 8, radius + 8),
                0, -90, -90 + angle, accent, 3, cv2.LINE_AA,
            )

    def _draw_action_button(
        self,
        frame: np.ndarray,
        btn: Button,
        text_color: Tuple[int, int, int],
        accent: Tuple[int, int, int],
        subtle: Tuple[int, int, int],
        active_id: Optional[str],
        progress: float,
    ) -> None:
        bx, by, bw, bh = btn.rect
        # Body
        cv2.rectangle(
            frame, (bx, by), (bx + bw, by + bh), subtle, -1, cv2.LINE_AA
        )
        cv2.rectangle(
            frame, (bx, by), (bx + bw, by + bh), (255, 255, 255), 1, cv2.LINE_AA
        )
        # Label
        (tw, th), _ = cv2.getTextSize(
            btn.label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        tx = bx + (bw - tw) // 2
        ty = by + (bh + th) // 2
        cv2.putText(
            frame, btn.label, (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA,
        )
        # Dwell progress bar (fills from bottom)
        if active_id == btn.id and progress > 0:
            ph = int(bh * progress)
            cv2.rectangle(
                frame,
                (bx, by + bh - ph),
                (bx + bw, by + bh),
                accent, -1, cv2.LINE_AA,
            )
            # Re-draw label so it stays readable
            cv2.putText(
                frame, btn.label, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA,
            )
