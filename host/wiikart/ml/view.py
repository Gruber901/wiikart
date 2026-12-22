"""Which part of the TV the driver sees: the whole picture, or player 3's split-screen quadrant.

In 4-player mode the minimap sits at the TV's center, so a piece of it lands in the top-right corner
of player 3's bottom-left quadrant. That piece is hidden from the network, in driving and training.
Recordings keep it, so correcting the box below never needs new races.
"""
from __future__ import annotations

import numpy as np

FULL, P3 = "full", "p3"
VIEWS = (FULL, P3)
P3_MAP_BOX = (0.70, 0.0, 1.0, 0.40)     # x0, y0, x1, y1 as shares of the view. Check against a real capture.
NEUTRAL = 128                           # the network sees this gray as about 0


def hide_map(image: np.ndarray, view: str) -> np.ndarray:
    """H x W x C picture with the map piece grayed out. The full view is returned untouched."""
    if view == FULL:
        return image
    if view != P3:
        raise ValueError(f"Unknown view '{view}'. Choose from: {', '.join(VIEWS)}")
    h, w = image.shape[:2]
    x0, y0, x1, y1 = P3_MAP_BOX
    out = image.copy()
    out[round(y0 * h):round(y1 * h), round(x0 * w):round(x1 * w)] = NEUTRAL
    return out
