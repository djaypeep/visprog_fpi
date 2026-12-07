"""Unified geometric Region representation and pixel mask helpers."""

from dataclasses import dataclass
from typing import Any
import numpy as np
from PIL import Image


def clip_box(box: Any, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Clamp a 4-element bounding box to image `(width, height)` bounds."""
    w, h = size
    x1, y1, x2, y2 = [int(round(float(v))) for v in box[:4]]
    x1 = max(0, min(w, x1))
    y1 = max(0, min(h, y1))
    x2 = max(x1, min(w, x2))
    y2 = max(y1, min(h, y2))
    return (x1, y1, x2, y2)


@dataclass(frozen=True, eq=False)
class Region:
    """Unified output/input type for LOC, SEG, FACEDET, SELECT, and regional ops."""

    box: tuple[int, int, int, int]
    label: str = ""
    score: float | None = None
    mask: np.ndarray | None = None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Region):
            return False
        if (self.box, self.label, self.score) != (other.box, other.label, other.score):
            return False
        if self.mask is None and other.mask is None:
            return True
        if self.mask is None or other.mask is None:
            return False
        return bool(np.array_equal(self.mask, other.mask))


def region_area(region: Region) -> float:
    """Return pixel bounding-box area of a Region."""
    x1, y1, x2, y2 = region.box
    return float(max(0, x2 - x1) * max(0, y2 - y1))


def regions_to_mask(regions: list[Region] | None, size: tuple[int, int]) -> np.ndarray:
    """Convert `list[Region]` (or None) into a unified `(H, W)` float32 mask in `[0, 1]`."""
    w, h = size
    if regions is None:
        return np.ones((h, w), dtype=np.float32)

    mask = np.zeros((h, w), dtype=np.float32)
    if not isinstance(regions, list):
        return mask

    for item in regions:
        if not isinstance(item, Region):
            raise TypeError(f"Expected Region object, got {type(item).__name__}: {item!r}")
        if item.mask is not None:
            m = np.asarray(item.mask, dtype=np.float32)
            if m.ndim > 2:
                m = m.squeeze()
            if m.shape != (h, w):
                raise ValueError(
                    f"Region mask shape {m.shape} does not match target image size {(h, w)}."
                )
            mask = np.maximum(mask, np.clip(m, 0.0, 1.0))
        else:
            x1, y1, x2, y2 = clip_box(item.box, size)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 1.0
    return mask


def blend_images(fg: np.ndarray, bg: np.ndarray, mask: np.ndarray) -> Image.Image:
    """Alpha-blend foreground and background RGB arrays with a `[0, 1]` float mask."""
    m3 = mask[:, :, None]
    out = np.clip(
        np.rint(fg.astype(np.float32) * m3 + bg.astype(np.float32) * (1.0 - m3)),
        0,
        255,
    ).astype(np.uint8)
    return Image.fromarray(out)
