"""
config.py
=========
Centralized configuration constants for the AI Air Canvas application.

All tunable parameters live here so the rest of the codebase stays free of
hardcoded values. Edit this file to adjust camera, gestures, colors,
brushes, toolbar layout, smoothing, and file paths.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

# --------------------------------------------------------------------------
# Project paths
# --------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent
SAVE_DIR: Path = PROJECT_ROOT / "Saved_Drawings"
LOG_DIR: Path = PROJECT_ROOT / "logs"

# --------------------------------------------------------------------------
# Camera settings
# --------------------------------------------------------------------------
CAMERA_INDEX: int = 0                # 0 = default webcam, 1 = external USB
CAMERA_WIDTH: int = 1280
CAMERA_HEIGHT: int = 720
TARGET_FPS: int = 30
CAMERA_BACKEND: int = 0              # 0 = CAP_ANY (auto)

# --------------------------------------------------------------------------
# Window settings
# --------------------------------------------------------------------------
WINDOW_NAME: str = "AI Air Canvas"
MIRROR: bool = True                  # mirror camera horizontally (natural feel)

# --------------------------------------------------------------------------
# Theme
# --------------------------------------------------------------------------
THEME_DARK: bool = True              # start in dark mode
THEME_DARK_BG: Tuple[int, int, int] = (28, 28, 34)
THEME_DARK_PANEL: Tuple[int, int, int] = (45, 45, 55)
THEME_DARK_TEXT: Tuple[int, int, int] = (235, 235, 235)
THEME_DARK_ACCENT: Tuple[int, int, int] = (255, 188, 0)    # amber
THEME_DARK_SUBTLE: Tuple[int, int, int] = (110, 110, 120)

THEME_LIGHT_BG: Tuple[int, int, int] = (245, 245, 245)
THEME_LIGHT_PANEL: Tuple[int, int, int] = (225, 225, 225)
THEME_LIGHT_TEXT: Tuple[int, int, int] = (30, 30, 30)
THEME_LIGHT_ACCENT: Tuple[int, int, int] = (200, 110, 0)
THEME_LIGHT_SUBTLE: Tuple[int, int, int] = (140, 140, 140)

# --------------------------------------------------------------------------
# Color palette (BGR tuples for OpenCV)
# --------------------------------------------------------------------------
COLOR_PALETTE: Dict[str, Tuple[int, int, int]] = {
    "Black":  (0, 0, 0),
    "White":  (255, 255, 255),
    "Red":    (0, 0, 255),
    "Green":  (0, 200, 0),
    "Blue":   (255, 0, 0),
    "Yellow": (0, 220, 255),
    "Orange": (0, 140, 255),
    "Purple": (180, 0, 180),
    "Cyan":   (255, 220, 0),
    "Pink":   (180, 105, 255),
}
DEFAULT_COLOR_NAME: str = "Blue"
ERASER_COLOR_NAME: str = "White"     # visual indicator name only

# Compact subset rendered as toolbar chips
TOOLBAR_COLORS: Tuple[str, ...] = (
    "Black", "Blue", "Green", "Red", "Yellow", "Purple", "White",
)

# --------------------------------------------------------------------------
# Brush settings (pixels)
# --------------------------------------------------------------------------
BRUSH_SIZES: Dict[str, int] = {
    "Small":       4,
    "Medium":      8,
    "Large":      16,
    "Extra Large": 28,
}
DEFAULT_BRUSH_KEY: str = "Medium"
ERASER_SIZE: int = 40                # default eraser thickness (used as floor)

# --------------------------------------------------------------------------
# Hand tracking (MediaPipe)
# --------------------------------------------------------------------------
MAX_NUM_HANDS: int = 2
MIN_DETECTION_CONFIDENCE: float = 0.7
MIN_TRACKING_CONFIDENCE: float = 0.6
MODEL_COMPLEXITY: int = 1            # 0 = lite, 1 = full

# MediaPipe hand landmark indices
# 0=wrist, 1-4=thumb, 5-8=index, 9-12=middle, 13-16=ring, 17-20=pinky
FINGER_TIPS: Tuple[int, ...] = (4, 8, 12, 16, 20)
FINGER_PIPS: Tuple[int, ...] = (3, 6, 10, 14, 18)
FINGER_MCPS: Tuple[int, ...] = (2, 5, 9, 13, 17)
INDEX_TIP: int = 8
MIDDLE_TIP: int = 12
THUMB_TIP: int = 4
PINKY_TIP: int = 20
INDEX_MCP: int = 5
WRIST: int = 0

# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
MAX_HISTORY: int = 30                # undo levels kept in memory
MIN_POINT_DISTANCE_PX: float = 1.5   # denser polyline if smaller

# --------------------------------------------------------------------------
# Toolbar
# --------------------------------------------------------------------------
TOOLBAR_HEIGHT: int = 60
TOOLBAR_MARGIN: int = 12
TOOLBAR_HOLD_TIME_S: float = 1.0     # dwell time to confirm an action
COLOR_CHIP_RADIUS: int = 18
ACTION_BUTTON_SIZE: Tuple[int, int] = (44, 36)
TOOLBAR_HIT_RADIUS: int = 22

# --------------------------------------------------------------------------
# OneEuro smoothing
# --------------------------------------------------------------------------
ONE_EURO_FREQ_HZ: float = 30.0       # initial guess; updated each frame
ONE_EURO_MIN_CUTOFF: float = 1.5     # lower = smoother, more lag
ONE_EURO_BETA: float = 0.05          # higher = faster reaction to fast motion
ONE_EURO_D_CUTOFF: float = 1.0       # derivative filter cutoff

# --------------------------------------------------------------------------
# Gesture
# --------------------------------------------------------------------------
GESTURE_CONFIRM_FRAMES: int = 3      # frames a gesture must persist to fire
CLEAR_HOLD_FRAMES: int = 15          # frames OPEN_PALM must persist to wipe

# --------------------------------------------------------------------------
# Save
# --------------------------------------------------------------------------
SAVE_FORMAT: str = "png"             # png = lossless, supports alpha
SAVE_TIMESTAMP_FMT: str = "%Y%m%d_%H%M%S"

# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
LOG_LEVEL: str = "INFO"

# --------------------------------------------------------------------------
# Keyboard shortcuts (matched against the ASCII char from cv2.waitKey)
# --------------------------------------------------------------------------
KEY_SHORTCUTS: Dict[str, str] = {
    "\x1b": "exit",        # ESC
    "c": "clear",
    "s": "save",
    "z": "undo",
    "y": "redo",
    "e": "eraser",
    "b": "brush",
    "d": "toggle_dark",
}
