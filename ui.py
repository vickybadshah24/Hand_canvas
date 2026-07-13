"""
ui.py
=====
Heads-up display: FPS, current color, brush size, mode, gesture name,
hand status, save notifications, plus transient toast messages.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import (
    THEME_DARK,
    THEME_DARK_ACCENT,
    THEME_DARK_BG,
    THEME_DARK_PANEL,
    THEME_DARK_SUBTLE,
    THEME_DARK_TEXT,
    THEME_LIGHT_ACCENT,
    THEME_LIGHT_BG,
    THEME_LIGHT_PANEL,
    THEME_LIGHT_SUBTLE,
    THEME_LIGHT_TEXT,
)
from gesture_detector import GESTURE_LABELS, Gesture


@dataclass
class Toast:
    text: str
    expire_at: float
    color: Tuple[int, int, int]


class HUD:
    """Renders the on-screen status panel + transient toast messages."""

    def __init__(self, width: int, height: int, dark: bool = THEME_DARK) -> None:
        self.width = width
        self.height = height
        self.dark = dark
        self._toasts: List[Toast] = []

    # ------------------------------------------------------------------ #
    # Theme
    # ------------------------------------------------------------------ #
    def _theme(self, key: str) -> Tuple[int, int, int]:
        if self.dark:
            return {
                "bg": THEME_DARK_BG,
                "panel": THEME_DARK_PANEL,
                "text": THEME_DARK_TEXT,
                "accent": THEME_DARK_ACCENT,
                "subtle": THEME_DARK_SUBTLE,
            }[key]
        return {
            "bg": THEME_LIGHT_BG,
            "panel": THEME_LIGHT_PANEL,
            "text": THEME_LIGHT_TEXT,
            "accent": THEME_LIGHT_ACCENT,
            "subtle": THEME_LIGHT_SUBTLE,
        }[key]

    # ------------------------------------------------------------------ #
    # Toasts
    # ------------------------------------------------------------------ #
    def toast(
        self,
        text: str,
        duration_s: float = 2.0,
        color: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        if color is None:
            color = self._theme("accent")
        self._toasts.append(
            Toast(text=text, expire_at=time.monotonic() + duration_s, color=color)
        )

    def _prune_toasts(self) -> None:
        now = time.monotonic()
        self._toasts = [t for t in self._toasts if t.expire_at > now]

    # ------------------------------------------------------------------ #
    # Drawing
    # ------------------------------------------------------------------ #
    def draw(
        self,
        frame: np.ndarray,
        *,
        fps: float,
        color_name: str,
        color_bgr: Tuple[int, int, int],
        brush_size: int,
        mode: str,
        gesture: Gesture,
        hands_detected: int,
    ) -> None:
        text = self._theme("text")
        accent = self._theme("accent")
        subtle = self._theme("subtle")
        panel = self._theme("panel")

        # ----- Bottom-left status panel ------------------------------------
        pad = 10
        line_h = 22
        panel_w = 280
        panel_h = line_h * 6 + pad * 2
        px = pad
        py = self.height - panel_h - pad

        cv2.rectangle(
            frame, (px, py), (px + panel_w, py + panel_h),
            panel, -1, cv2.LINE_AA,
        )
        cv2.rectangle(
            frame, (px, py), (px + panel_w, py + panel_h),
            subtle, 1, cv2.LINE_AA,
        )

        items = [
            f"FPS:        {fps:5.1f}",
            f"Hands:      {hands_detected}",
            f"Gesture:    {GESTURE_LABELS.get(gesture, '-')}",
            f"Mode:       {mode}",
            f"Brush:      {brush_size}px",
        ]
        for i, line in enumerate(items):
            cv2.putText(
                frame, line, (px + pad, py + pad + (i + 1) * line_h - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, text, 1, cv2.LINE_AA,
            )

        # Color swatch + name
        sw_x = px + panel_w - 32
        sw_y = py + pad
        cv2.rectangle(
            frame, (sw_x, sw_y), (sw_x + 22, sw_y + 22),
            color_bgr, -1, cv2.LINE_AA,
        )
        cv2.rectangle(
            frame, (sw_x, sw_y), (sw_x + 22, sw_y + 22),
            subtle, 1, cv2.LINE_AA,
        )
        cv2.putText(
            frame, color_name, (sw_x - 90, sw_y + 16),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, text, 1, cv2.LINE_AA,
        )

        # ----- Bottom-right: keyboard hints -------------------------------
        hint = "ESC exit | C clear | S save | Z undo | Y redo | E eraser | B brush"
        (tw, th), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        hx = self.width - tw - pad
        hy = self.height - pad
        cv2.putText(
            frame, hint, (hx, hy),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, subtle, 1, cv2.LINE_AA,
        )

        # ----- Toasts (bottom-center, only the latest is shown) -----------
        self._prune_toasts()
        if self._toasts:
            toast = self._toasts[-1]
            (tw, th), _ = cv2.getTextSize(
                toast.text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            tx = (self.width - tw) // 2
            ty = self.height - 60
            # Background pill
            cv2.rectangle(
                frame, (tx - 16, ty - th - 10), (tx + tw + 16, ty + 10),
                panel, -1, cv2.LINE_AA,
            )
            cv2.rectangle(
                frame, (tx - 16, ty - th - 10), (tx + tw + 16, ty + 10),
                toast.color, 2, cv2.LINE_AA,
            )
            cv2.putText(
                frame, toast.text, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, toast.color, 2, cv2.LINE_AA,
            )
