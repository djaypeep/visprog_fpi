"""Centralized RGB image loading with memory-safe JPEG draft decode and configurable max side."""

from pathlib import Path
from PIL import Image
from .config import settings


def load_input_image(
    source: str | Path | Image.Image,
    max_side: int | None = None,
) -> Image.Image:
    """Load/convert an image to RGB and optionally cap its longest side via Lanczos thumbnail.

    Passing `max_side=0` disables resizing; `max_side=None` uses `settings.max_image_side`.
    """
    cap = settings.max_image_side if max_side is None else int(max_side)
    if isinstance(source, Image.Image):
        img = source.convert("RGB")
    else:
        with Image.open(source) as raw:
            if cap > 0:
                try:
                    raw.draft("RGB", (cap * 2, cap * 2))
                except Exception:
                    pass
            img = raw.convert("RGB")
    if cap > 0:
        img.thumbnail((cap, cap), Image.Resampling.LANCZOS)
    return img
