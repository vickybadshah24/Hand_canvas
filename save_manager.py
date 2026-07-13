"""
save_manager.py
===============
Persist the current drawing to disk as a PNG with a timestamp filename.

By default the overlay is composited onto a white background so dark
strokes are visible on disk. If `background_bgr` is provided (e.g. the
live camera frame), the overlay is alpha-blended onto that instead,
producing an annotated snapshot of what the user sees on screen.
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config import SAVE_DIR, SAVE_FORMAT, SAVE_TIMESTAMP_FMT

logger = logging.getLogger(__name__)


class SaveManager:
    """Persist the drawing layer to disk."""

    def __init__(self, save_dir: Path = SAVE_DIR) -> None:
        self.save_dir = save_dir
        self.save_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Save directory ready: %s", self.save_dir)

    def save(
        self,
        overlay_bgra: np.ndarray,
        background_bgr: Optional[np.ndarray] = None,
    ) -> Path:
        """
        Save the image.

        Parameters
        ----------
        overlay_bgra : np.ndarray
            The drawing layer in BGRA format (H, W, 4).
        background_bgr : np.ndarray, optional
            If provided, the overlay is alpha-blended onto this BGR image.
            Otherwise the overlay is composited onto a white background.
        """
        if background_bgr is not None:
            h, w = background_bgr.shape[:2]
            ov = cv2.resize(overlay_bgra, (w, h), interpolation=cv2.INTER_AREA)
            if ov.shape[2] == 4:
                alpha = ov[:, :, 3:4].astype(np.float32) / 255.0
                rgb = ov[:, :, :3]
                out = (
                    background_bgr.astype(np.float32) * (1 - alpha)
                    + rgb.astype(np.float32) * alpha
                ).astype(np.uint8)
            else:
                out = ov
        else:
            # Composite onto white so dark strokes are visible on disk
            h, w = overlay_bgra.shape[:2]
            white = np.full((h, w, 3), 255, dtype=np.uint8)
            if overlay_bgra.shape[2] == 4:
                alpha = overlay_bgra[:, :, 3:4].astype(np.float32) / 255.0
                rgb = overlay_bgra[:, :, :3]
                out = (
                    white.astype(np.float32) * (1 - alpha)
                    + rgb.astype(np.float32) * alpha
                ).astype(np.uint8)
            else:
                out = overlay_bgra

        timestamp = datetime.now().strftime(SAVE_TIMESTAMP_FMT)
        filename = f"air_canvas_{timestamp}.{SAVE_FORMAT}"
        path = self.save_dir / filename
        ok = cv2.imwrite(str(path), out)
        if not ok:
            raise IOError(f"Failed to write {path}")
        logger.info("Drawing saved to %s", path)
        return path
