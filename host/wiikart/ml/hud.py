"""Where the item slot, race position and lap counter sit in the rectified 640x360 picture."""
from __future__ import annotations

import numpy as np

from .items import ITEM_CLASSES, UNKNOWN

CROPS = {               # x0, y0, x1, y1, with margin for small differences between TVs
    "item": (12, 8, 128, 100),
    "place": (16, 262, 150, 352),
    "lap": (500, 44, 628, 96),
    "pow": (200, 50, 440, 170),     # the POW sign above the kart, near the horizon
}
CROP_SIZES = {"item": (64, 64), "place": (96, 64), "lap": (128, 52), "pow": (160, 80)}     # network width, height
CLASSES = {
    "item": ITEM_CLASSES,
    "place": tuple(str(n) for n in range(1, 13)) + (UNKNOWN,),
    "lap": ("1", "2", "3", UNKNOWN),
    "pow": ("none", "pow"),
}


def crop(image: np.ndarray, field: str) -> np.ndarray:
    x0, y0, x1, y1 = CROPS[field]
    return image[y0:y1, x0:x1]


def network_crop(image: np.ndarray, field: str) -> np.ndarray:
    """RGB crop at the network's size, from a BGR 640x360 picture."""
    import cv2

    small = cv2.resize(crop(image, field), CROP_SIZES[field], interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
