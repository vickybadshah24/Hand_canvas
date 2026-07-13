"""
drawing_canvas.py
=================
The transparent drawing layer that overlays the camera feed.

Key features:
- RGBA overlay stored as a numpy array, blended onto the camera frame.
- Smooth strokes via OneEuro-filtered points + cv2.LINE_AA polylines.
- Eraser mode (clears overlay pixels along the stroke path).
- Undo / redo with bounded history (MAX_HISTORY levels).
- Shape mode (rectangle, circle, line, triangle) drawn from start point
  to current cursor, with a live preview rendered on the camera frame
  (not on the overlay) until the stroke is committed.
"""
from __future__ import annotations

import logging
from enum import Enum
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import (
    BRUSH_SIZES,
    COLOR_PALETTE,
    DEFAULT_BRUSH_KEY,
    DEFAULT_COLOR_NAME,
    ERASER_SIZE,
    MAX_HISTORY,
    MIN_POINT_DISTANCE_PX,
)

logger = logging.getLogger(__name__)


class DrawMode(str, Enum):
    BRUSH = "BRUSH"
    ERASER = "ERASER"
    SHAPE = "SHAPE"


class ShapeType(str, Enum):
    NONE = "NONE"
    RECT = "RECT"
    CIRCLE = "CIRCLE"
    LINE = "LINE"
    TRIANGLE = "TRIANGLE"


class DrawingCanvas:
    """Transparent overlay layer with undo / redo history."""

    def __init__(
        self,
        width: int,
        height: int,
        default_color: Tuple[int, int, int] = COLOR_PALETTE[DEFAULT_COLOR_NAME],
        default_brush: int = BRUSH_SIZES[DEFAULT_BRUSH_KEY],
    ) -> None:
        self.width = width
        self.height = height
        self.color: Tuple[int, int, int] = default_color
        self.brush_size: int = default_brush
        self.mode: DrawMode = DrawMode.BRUSH
        self.shape: ShapeType = ShapeType.NONE

        # The persistent overlay (RGBA, uint8)
        self.overlay: np.ndarray = np.zeros((height, width, 4), dtype=np.uint8)
        # Per-stroke polyline points
        self._current_points: List[Tuple[int, int]] = []
        # Shape preview start point
        self._shape_start: Optional[Tuple[int, int]] = None

        # History (deep copies of the overlay)
        self._undo_stack: List[np.ndarray] = []
        self._redo_stack: List[np.ndarray] = []
        self._max_history: int = MAX_HISTORY

        logger.info(
            "DrawingCanvas initialized (%dx%d, color=%s, brush=%d)",
            width, height, default_color, default_brush,
        )

    # ------------------------------------------------------------------ #
    # Color / brush / mode setters
    # ------------------------------------------------------------------ #
    def set_color(self, color: Tuple[int, int, int]) -> None:
        self.color = color
        self.mode = DrawMode.BRUSH  # selecting a color implies brush mode

    def set_brush_size(self, size: int) -> None:
        self.brush_size = max(1, int(size))

    def set_mode(self, mode: DrawMode) -> None:
        if self.mode != mode:
            # Drop any in-flight stroke when switching modes
            self._current_points.clear()
            self._shape_start = None
        self.mode = mode

    def set_shape(self, shape: ShapeType) -> None:
        self.shape = shape
        if shape != ShapeType.NONE:
            self.mode = DrawMode.SHAPE

    # ------------------------------------------------------------------ #
    # Stroke lifecycle
    # ------------------------------------------------------------------ #
    def begin_stroke(self, x: int, y: int) -> None:
        """Begin a new stroke at (x, y)."""
        self._current_points = [(x, y)]
        if self.mode == DrawMode.SHAPE and self.shape != ShapeType.NONE:
            self._shape_start = (x, y)

    def add_point(self, x: int, y: int) -> None:
        """Add a point to the current stroke (with a min-distance filter)."""
        if not self._current_points:
            self._current_points.append((x, y))
            return
        lx, ly = self._current_points[-1]
        if (x - lx) ** 2 + (y - ly) ** 2 < MIN_POINT_DISTANCE_PX ** 2:
            return
        self._current_points.append((x, y))
        # For freehand drawing we render incrementally onto the overlay so
        # the user sees the stroke grow in real time. Shape mode renders a
        # live preview on the frame instead (see draw_preview).
        if self.mode == DrawMode.BRUSH or self.mode == DrawMode.ERASER:
            self._draw_segment(lx, ly, x, y)

    def end_stroke(self) -> None:
        """Finalize the current stroke and push the previous overlay to undo."""
        if not self._current_points:
            return
        if self.mode == DrawMode.SHAPE and self._shape_start is not None:
            self._commit_shape(self._shape_start, self._current_points[-1])
        self._push_undo()
        self._current_points.clear()
        self._shape_start = None

    def cancel_stroke(self) -> None:
        """Abort the in-flight stroke without committing."""
        self._current_points.clear()
        self._shape_start = None

    # ------------------------------------------------------------------ #
    # History
    # ------------------------------------------------------------------ #
    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        self._redo_stack.append(self.overlay.copy())
        self.overlay = self._undo_stack.pop()
        logger.info(
            "Undo (undo=%d, redo=%d)", len(self._undo_stack), len(self._redo_stack)
        )
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        self._undo_stack.append(self.overlay.copy())
        self.overlay = self._redo_stack.pop()
        logger.info(
            "Redo (undo=%d, redo=%d)", len(self._undo_stack), len(self._redo_stack)
        )
        return True

    def clear(self) -> None:
        """Wipe the canvas and record the previous state for undo."""
        self._push_undo()
        self.overlay.fill(0)
        self._current_points.clear()
        self._shape_start = None

    def _push_undo(self) -> None:
        self._undo_stack.append(self.overlay.copy())
        if len(self._undo_stack) > self._max_history:
            self._undo_stack.pop(0)
        # Any new stroke invalidates the redo branch
        self._redo_stack.clear()

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def composite(self, background: np.ndarray) -> np.ndarray:
        """Alpha-blend the overlay onto the background BGR frame."""
        out = background.copy()
        if self.overlay.shape[2] != 4:
            return out
        alpha = self.overlay[:, :, 3:4].astype(np.float32) / 255.0
        rgb = self.overlay[:, :, :3].astype(np.float32)
        out_f = out.astype(np.float32) * (1.0 - alpha) + rgb * alpha
        return out_f.astype(np.uint8)

    def draw_preview(
        self, frame: np.ndarray, cursor: Optional[Tuple[int, int]]
    ) -> None:
        """Draw a live preview of the in-flight shape on the frame.

        Does NOT touch the overlay — the shape is only committed on
        `end_stroke()`.
        """
        if self.mode != DrawMode.SHAPE or self._shape_start is None or cursor is None:
            return
        self._draw_shape_on_image(frame, self._shape_start, cursor, preview=True)

    # ------------------------------------------------------------------ #
    # Internal drawing primitives
    # ------------------------------------------------------------------ #
    def _draw_segment(self, x1: int, y1: int, x2: int, y2: int) -> None:
        """Draw a single anti-aliased line segment onto the overlay."""
        if self.mode == DrawMode.ERASER:
            self._erase_segment(x1, y1, x2, y2)
            return
        b, g, r = self.color
        cv2.line(
            self.overlay,
            (x1, y1), (x2, y2),
            (int(b), int(g), int(r), 255),
            self.brush_size,
            cv2.LINE_AA,
        )

    def _erase_segment(self, x1: int, y1: int, x2: int, y2: int) -> None:
        """Erase a thick segment by zeroing overlay pixels along it.

        cv2.line cannot paint transparency directly, so we build a 1-channel
        mask of the stroke path and use it to clear the alpha channel.
        """
        size = max(self.brush_size * 2, ERASER_SIZE)
        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        cv2.line(mask, (x1, y1), (x2, y2), 255, size, cv2.LINE_AA)
        self.overlay[mask > 0] = (0, 0, 0, 0)

    def _commit_shape(
        self, start: Tuple[int, int], end: Tuple[int, int]
    ) -> None:
        self._draw_shape_on_image(self.overlay, start, end, preview=False)

    def _draw_shape_on_image(
        self,
        img: np.ndarray,
        start: Tuple[int, int],
        end: Tuple[int, int],
        preview: bool,
    ) -> None:
        """Draw the currently selected shape onto an image (overlay or frame)."""
        b, g, r = self.color
        # Preview uses lower alpha so the user can still see through it.
        color = (int(b), int(g), int(r), 180 if preview else 255)
        thickness = self.brush_size
        if self.shape == ShapeType.RECT:
            cv2.rectangle(img, start, end, color, thickness, cv2.LINE_AA)
        elif self.shape == ShapeType.CIRCLE:
            radius = int(np.hypot(end[0] - start[0], end[1] - start[1]))
            cv2.circle(img, start, radius, color, thickness, cv2.LINE_AA)
        elif self.shape == ShapeType.LINE:
            cv2.line(img, start, end, color, thickness, cv2.LINE_AA)
        elif self.shape == ShapeType.TRIANGLE:
            x1, y1 = start
            x2, y2 = end
            pts = np.array(
                [[x1, y2], [(x1 + x2) // 2, y1], [x2, y2]], dtype=np.int32
            )
            cv2.polylines(img, [pts], True, color, thickness, cv2.LINE_AA)
