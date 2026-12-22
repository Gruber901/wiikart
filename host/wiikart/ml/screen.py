"""TV calibration: map the 4 clicked corners to a fixed, flat 16:9 image."""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass

import cv2
import numpy as np

from .view import FULL

RECT_W, RECT_H = 640, 360
REF_W, REF_H = 160, 90
MOVED_BELOW = 0.6       # background correlation under this means the phone probably moved


def order_corners(points) -> np.ndarray:
    """Sort 4 points into top-left, top-right, bottom-right, bottom-left."""
    p = np.asarray(points, dtype=np.float32)
    if p.shape != (4, 2):
        raise ValueError("Calibration needs exactly 4 corners")
    total, diff = p.sum(axis=1), p[:, 0] - p[:, 1]
    ordered = np.array([p[total.argmin()], p[diff.argmax()], p[total.argmax()], p[diff.argmin()]],
                       dtype=np.float32)
    if len({tuple(c) for c in ordered.tolist()}) != 4 or abs(cv2.contourArea(ordered)) < 100:
        raise ValueError("The 4 corners do not outline a screen")
    return ordered


def tv_outline(corners: np.ndarray, view: str = FULL) -> np.ndarray:
    """The whole TV's corners. Player 3's quadrant is the bottom-left quarter of the screen."""
    if view == FULL:
        return corners
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    to_camera = cv2.getPerspectiveTransform(unit, corners)
    whole = np.array([[[0, -1], [2, -1], [2, 1], [0, 1]]], dtype=np.float32)
    return cv2.perspectiveTransform(whole, to_camera)[0]


def _background(image: np.ndarray, corners: np.ndarray, view: str = FULL) -> tuple[np.ndarray, np.ndarray]:
    """Small grayscale view of the room and a mask that excludes the changing TV picture."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    mask = np.full((h, w), 255, dtype=np.uint8)
    corners = tv_outline(corners, view)
    center = corners.mean(axis=0)
    grown = center + (corners - center) * 1.05          # also hide the TV's glow at the edge
    cv2.fillConvexPoly(mask, np.round(grown).astype(np.int32), 0)
    small = cv2.resize(gray, (REF_W, REF_H), interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(mask, (REF_W, REF_H), interpolation=cv2.INTER_NEAREST) > 0
    return small, small_mask


@dataclass
class ScreenCalibration:
    corners: np.ndarray
    frame_size: tuple[int, int]             # camera (width, height)
    reference: np.ndarray | None = None     # room background when calibrated
    view: str = FULL                        # what the 4 corners outline

    def __post_init__(self) -> None:
        self.corners = order_corners(self.corners)
        target = np.array([[0, 0], [RECT_W - 1, 0], [RECT_W - 1, RECT_H - 1], [0, RECT_H - 1]],
                          dtype=np.float32)
        self.matrix = cv2.getPerspectiveTransform(self.corners, target)

    @classmethod
    def from_clicks(cls, points, image: np.ndarray, view: str = FULL) -> "ScreenCalibration":
        corners = order_corners(points)
        h, w = image.shape[:2]
        reference, _ = _background(image, corners, view)
        return cls(corners, (w, h), reference, view)

    def rectify(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        if (w, h) != self.frame_size:
            raise ValueError(f"Camera is {w}x{h}, but calibration was made at "
                             f"{self.frame_size[0]}x{self.frame_size[1]}")
        return cv2.warpPerspective(image, self.matrix, (RECT_W, RECT_H), flags=cv2.INTER_AREA)

    def background_match(self, image: np.ndarray) -> float | None:
        """Correlation of the room around the TV with calibration time (1.0 = identical)."""
        if self.reference is None:
            return None
        current, mask = _background(image, self.corners, self.view)
        a, b = self.reference[mask].astype(np.float32), current[mask].astype(np.float32)
        if a.size < 100 or a.std() < 1e-3 or b.std() < 1e-3:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    def appears_moved(self, image: np.ndarray) -> bool:
        match = self.background_match(image)
        return match is not None and match < MOVED_BELOW

    def save(self, path: pathlib.Path) -> None:
        data = {"corners": self.corners.tolist(), "frame_size": list(self.frame_size), "view": self.view,
                "reference": None if self.reference is None else self.reference.tolist()}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: pathlib.Path) -> "ScreenCalibration":
        data = json.loads(path.read_text(encoding="utf-8"))
        ref = data.get("reference")
        return cls(np.array(data["corners"], dtype=np.float32), tuple(data["frame_size"]),
                   None if ref is None else np.array(ref, dtype=np.uint8), data.get("view", FULL))
