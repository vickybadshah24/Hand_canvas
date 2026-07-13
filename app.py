"""
app.py
======
Main application orchestrator for AI Air Canvas.

Pipeline (per frame):
1. Read frame from webcam.
2. Mirror horizontally so the user sees a natural "mirror" view.
3. Run MediaPipe hand detection.
4. For the primary hand classify the gesture; for a secondary hand,
   route its index fingertip straight to the toolbar (multi-hand mode).
5. Apply OneEuro smoothing to the primary hand's index fingertip.
6. Dispatch the gesture to the drawing canvas / toolbar / save manager.
7. Composite drawing layer + toolbar + HUD onto the frame.
8. Show the frame and handle keyboard input.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import (
    BRUSH_SIZES,
    CAMERA_BACKEND,
    CAMERA_HEIGHT,
    CAMERA_INDEX,
    CAMERA_WIDTH,
    COLOR_PALETTE,
    DEFAULT_BRUSH_KEY,
    DEFAULT_COLOR_NAME,
    KEY_SHORTCUTS,
    MIRROR,
    TARGET_FPS,
    THEME_DARK,
    TOOLBAR_COLORS,
    WINDOW_NAME,
)
from drawing_canvas import DrawMode, DrawingCanvas, ShapeType
from gesture_detector import Gesture, GestureDetector
from hand_tracker import HandLandmarks, HandTracker
from save_manager import SaveManager
from smoothing import Vec2OneEuro
from toolbar import Toolbar
from ui import HUD
from utils import FPS

logger = logging.getLogger(__name__)


class AirCanvasApp:
    """Top-level controller wiring all modules together."""

    BRUSH_KEYS: List[str] = list(BRUSH_SIZES.keys())

    def __init__(
        self,
        camera_index: int = CAMERA_INDEX,
        width: int = CAMERA_WIDTH,
        height: int = CAMERA_HEIGHT,
        dark: bool = THEME_DARK,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.dark = dark

        # --- Webcam -----------------------------------------------------
        self.cap = cv2.VideoCapture(camera_index, CAMERA_BACKEND)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera index {camera_index}. "
                "Check that the device is connected and not in use by "
                "another app (Zoom, Teams, browser, etc.)."
            )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

        # --- Modules ----------------------------------------------------
        self.tracker = HandTracker()
        self.gesture_detector = GestureDetector()
        self.canvas = DrawingCanvas(width=width, height=height)
        self.toolbar = Toolbar(width=width, dark=dark)
        self.hud = HUD(width=width, height=height, dark=dark)
        self.save_manager = SaveManager()
        self.smoother = Vec2OneEuro()

        # --- Runtime state ---------------------------------------------
        self.fps_counter = FPS()
        self.current_color_name: str = DEFAULT_COLOR_NAME
        self.current_color: Tuple[int, int, int] = COLOR_PALETTE[DEFAULT_COLOR_NAME]
        self.current_brush_key_idx: int = self.BRUSH_KEYS.index(DEFAULT_BRUSH_KEY)
        self.current_gesture: Gesture = Gesture.UNKNOWN
        self.previous_gesture: Gesture = Gesture.UNKNOWN
        self.gesture_stable_frames: int = 0
        self.clear_hold_frames: int = 0
        self.drawing_active: bool = False
        self.last_save_path: Optional[Path] = None
        self.running: bool = False

        self._wire_toolbar()

    # ------------------------------------------------------------------ #
    # Toolbar wiring
    # ------------------------------------------------------------------ #
    def _wire_toolbar(self) -> None:
        for name in TOOLBAR_COLORS:
            self.toolbar.register(
                f"color:{name}", lambda n=name: self._select_color(n)
            )
        self.toolbar.register("action:brush",  lambda: self._set_mode(DrawMode.BRUSH))
        self.toolbar.register("action:eraser", lambda: self._set_mode(DrawMode.ERASER))
        self.toolbar.register("action:undo",   self.canvas.undo)
        self.toolbar.register("action:redo",   self.canvas.redo)
        self.toolbar.register("action:clear",  self._clear)
        self.toolbar.register("action:save",   self._save)
        self.toolbar.register("action:shape",  self._cycle_shape)

    # ------------------------------------------------------------------ #
    # Toolbar action handlers
    # ------------------------------------------------------------------ #
    def _select_color(self, name: str) -> None:
        if name in COLOR_PALETTE:
            self.current_color_name = name
            self.current_color = COLOR_PALETTE[name]
            self.canvas.set_color(self.current_color)
            self.hud.toast(f"Color: {name}")

    def _set_mode(self, mode: DrawMode) -> None:
        self.canvas.set_mode(mode)
        self.hud.toast(f"Mode: {mode.value}")

    def _clear(self) -> None:
        self.canvas.clear()
        self.hud.toast("Canvas cleared")

    def _cycle_shape(self) -> None:
        order = [
            ShapeType.NONE, ShapeType.RECT, ShapeType.CIRCLE,
            ShapeType.LINE, ShapeType.TRIANGLE,
        ]
        try:
            i = order.index(self.canvas.shape)
        except ValueError:
            i = -1
        nxt = order[(i + 1) % len(order)]
        self.canvas.set_shape(nxt)
        self.hud.toast(f"Shape: {nxt.value}")

    def _adjust_brush(self, delta: int) -> None:
        idx = max(
            0,
            min(len(self.BRUSH_KEYS) - 1, self.current_brush_key_idx + delta),
        )
        if idx != self.current_brush_key_idx:
            self.current_brush_key_idx = idx
            key = self.BRUSH_KEYS[idx]
            self.canvas.set_brush_size(BRUSH_SIZES[key])
            self.hud.toast(f"Brush: {key}")

    def _cycle_color(self) -> None:
        names = list(TOOLBAR_COLORS)
        try:
            i = names.index(self.current_color_name)
        except ValueError:
            i = -1
        nxt = names[(i + 1) % len(names)]
        self._select_color(nxt)

    def _save(self) -> None:
        try:
            path = self.save_manager.save(self.canvas.overlay)
            self.last_save_path = path
            self.hud.toast(f"Saved: {path.name}", duration_s=2.5)
        except Exception as exc:
            logger.exception("Save failed")
            self.hud.toast(f"Save failed: {exc}", duration_s=3.0)

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    def run(self) -> None:
        self.running = True
        logger.info("AI Air Canvas running. Press ESC to exit.")
        try:
            while self.running:
                ok, frame = self.cap.read()
                if not ok:
                    logger.error("Camera read failed; exiting.")
                    break

                if MIRROR:
                    frame = cv2.flip(frame, 1)

                self.fps_counter.tick()
                fps = self.fps_counter.fps()

                # Detect hands
                hands: List[HandLandmarks] = self.tracker.process(frame)

                # Draw landmarks on the frame (subtle white skeleton)
                self.tracker.draw(
                    frame, hands, draw_connections=True, draw_points=True
                )

                # Pick the primary hand (first detected). The secondary
                # hand (if any) is used for toolbar interaction.
                primary = hands[0] if hands else None
                secondary = hands[1] if len(hands) > 1 else None

                # Gesture classification from the primary hand
                gesture = Gesture.UNKNOWN
                cursor: Optional[Tuple[int, int]] = None
                if primary is not None:
                    gesture = self.gesture_detector.detect(
                        primary.landmarks_px, primary.landmarks_norm
                    )
                    raw = primary.landmarks_px[8]  # index fingertip
                    sx, sy = self.smoother.update(
                        float(raw[0]), float(raw[1])
                    )
                    cursor = (int(sx), int(sy))

                self.current_gesture = gesture
                self._handle_gesture(gesture, cursor, secondary)

                # Render toolbar (always on top of the camera frame)
                self.toolbar.draw(frame, active_color=self.current_color)

                # Render drawing preview (shape in-flight, not yet committed)
                self.canvas.draw_preview(frame, cursor)

                # Composite the persistent drawing layer onto the frame
                frame = self.canvas.composite(frame)

                # Render HUD
                mode_label = (
                    self.canvas.mode.value
                    if self.canvas.shape == ShapeType.NONE
                    else f"{self.canvas.shape.value}"
                )
                self.hud.draw(
                    frame,
                    fps=fps,
                    color_name=self.current_color_name,
                    color_bgr=self.current_color,
                    brush_size=self.canvas.brush_size,
                    mode=mode_label,
                    gesture=gesture,
                    hands_detected=len(hands),
                )

                cv2.imshow(WINDOW_NAME, frame)
                wait_ms = max(1, int(1000 / TARGET_FPS) - 5)
                key = cv2.waitKey(wait_ms) & 0xFF
                if key == 27:  # ESC
                    break
                self._handle_key(chr(key) if 0 < key < 128 else "")
        finally:
            self.stop()

    # ------------------------------------------------------------------ #
    # Gesture handling
    # ------------------------------------------------------------------ #
    def _handle_gesture(
        self,
        gesture: Gesture,
        cursor: Optional[Tuple[int, int]],
        secondary: Optional[HandLandmarks],
    ) -> None:
        # ----- Multi-hand: secondary hand always drives the toolbar ------
        if secondary is not None:
            sec_pt = secondary.landmarks_px[8]
            confirmed = self.toolbar.update((int(sec_pt[0]), int(sec_pt[1])))
            if confirmed:
                self.toolbar.fire(confirmed)
        else:
            # No secondary hand: the primary hand may interact with the
            # toolbar only when it is in a "hover / cursor" gesture.
            if gesture in (Gesture.INDEX_MIDDLE, Gesture.PINCH) and cursor is not None:
                confirmed = self.toolbar.update(cursor)
                if confirmed:
                    self.toolbar.fire(confirmed)
                    # Consumed by the toolbar; do not also draw this frame.
                    return
            else:
                self.toolbar.update(None)

        # ----- Debounce gesture changes ---------------------------------
        if gesture == self.previous_gesture:
            self.gesture_stable_frames += 1
        else:
            self.gesture_stable_frames = 0
            self.previous_gesture = gesture
        stable = self.gesture_stable_frames >= 3

        if cursor is None:
            if self.drawing_active:
                self.canvas.end_stroke()
                self.drawing_active = False
            return

        cx, cy = cursor

        # ----- Continuous gestures --------------------------------------
        if gesture == Gesture.INDEX_ONLY:
            if not self.drawing_active:
                self.canvas.begin_stroke(cx, cy)
                self.drawing_active = True
            self.canvas.add_point(cx, cy)

        elif gesture == Gesture.INDEX_MIDDLE:
            # Move cursor without drawing
            if self.drawing_active:
                self.canvas.end_stroke()
                self.drawing_active = False

        elif gesture == Gesture.PINCH:
            if self.drawing_active:
                self.canvas.end_stroke()
                self.drawing_active = False

        elif gesture == Gesture.FIST:
            if self.drawing_active:
                self.canvas.end_stroke()
                self.drawing_active = False

        elif gesture == Gesture.OPEN_PALM and stable:
            self.clear_hold_frames += 1
            if self.clear_hold_frames >= 15:
                self._clear()
                self.clear_hold_frames = 0
        else:
            self.clear_hold_frames = 0

        # ----- Edge-triggered gestures (fire once per stable hold) -----
        if stable and self.gesture_stable_frames == 3:
            if gesture == Gesture.THREE_FINGERS:
                self._cycle_color()
            elif gesture == Gesture.FOUR_FINGERS:
                self._adjust_brush(+1)
            elif gesture == Gesture.FIVE_FINGERS:
                self._adjust_brush(-1)
            elif gesture == Gesture.THUMB_PINKY:
                self._save()

    # ------------------------------------------------------------------ #
    # Keyboard
    # ------------------------------------------------------------------ #
    def _handle_key(self, ch: str) -> None:
        action = KEY_SHORTCUTS.get(ch)
        if action is None:
            return
        if action == "exit":
            self.running = False
        elif action == "clear":
            self._clear()
        elif action == "save":
            self._save()
        elif action == "undo":
            self.canvas.undo()
        elif action == "redo":
            self.canvas.redo()
        elif action == "eraser":
            self._set_mode(DrawMode.ERASER)
        elif action == "brush":
            self._set_mode(DrawMode.BRUSH)
        elif action == "toggle_dark":
            self.dark = not self.dark
            self.toolbar.dark = self.dark
            self.hud.dark = self.dark

    # ------------------------------------------------------------------ #
    # Teardown
    # ------------------------------------------------------------------ #
    def stop(self) -> None:
        self.running = False
        try:
            self.tracker.close()
        except Exception:
            logger.exception("Error closing hand tracker")
        if self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()


def parse_args(argv: Optional[List[str]] = None):
    import argparse

    p = argparse.ArgumentParser(
        description="AI Air Canvas - draw in the air with your hand."
    )
    p.add_argument(
        "--camera", type=int, default=CAMERA_INDEX,
        help="Webcam index (default 0)",
    )
    p.add_argument("--width", type=int, default=CAMERA_WIDTH)
    p.add_argument("--height", type=int, default=CAMERA_HEIGHT)
    p.add_argument(
        "--light", action="store_true",
        help="Start in light theme (default: dark)",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    try:
        app = AirCanvasApp(
            camera_index=args.camera,
            width=args.width,
            height=args.height,
            dark=not args.light,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    try:
        app.run()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
