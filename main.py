"""
main.py
========
Entry point for the AI Air Canvas application.

Run with:
    python main.py

Optional flags:
    python main.py --camera 0 --width 1280 --height 720 --light
"""
from __future__ import annotations

import sys

from app import main


if __name__ == "__main__":
    sys.exit(main())
