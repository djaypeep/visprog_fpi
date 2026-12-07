"""Visualization helpers and HTML Visual Rationale rendering."""

import base64
from io import BytesIO
import html
from typing import Any
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .regions import Region


def embed_image(img: Image.Image, max_size: int = 480) -> str:
    """Encode a PIL image thumbnail as an inline base64 PNG `<img>` HTML tag."""
    preview = img.copy().convert("RGB")
    preview.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    with BytesIO() as buf:
        preview.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return (
        f'<img style="vertical-align:middle;border-radius:6px;'
        f'border:1px solid #cbd5e1;margin:2px;" src="data:image/png;base64,{b64}"/>'
    )


def _load_box_font(size: int) -> ImageFont.ImageFont:
    """Load Pillow's default scalable font (with fallback for older Pillow releases)."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_boxes(
    img: Image.Image,
    boxes: list[tuple[int, int, int, int] | list[float]],
    labels: list[str] | None = None,
    color: str = "#ef4444",
) -> Image.Image:
    """Draw resolution- and box-proportional bounding boxes with non-clipping label bars."""
    out = img.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    img_w, img_h = out.size
    side = max(img_w, img_h)
    max_font = max(14, min(28, int(round(side / 55.0))))
    max_line = max(2, min(5, int(round(side / 300.0))))
    font_cache: dict[int, ImageFont.ImageFont] = {}

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(round(v)) for v in box[:4]]
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        line_w = max(2, min(max_line, int(round(min(bw, bh) / 22.0))))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)

        if labels and i < len(labels) and labels[i]:
            txt = str(labels[i])
            # Scale font by the tighter of box geometric mean (`dim_font`) and text width fit (`fit_font`).
            dim_font = int(round(((bw * bh) ** 0.5) * 0.16))
            fit_font = int(round(max(bw * 1.25, 80.0) / max(1.0, len(txt) * 0.62)))
            font_size = max(10, min(max_font, dim_font, fit_font))
            font = font_cache.get(font_size)
            if font is None:
                font = _load_box_font(font_size)
                font_cache[font_size] = font

            tx0, ty0, tx1, ty1 = draw.textbbox((0, 0), txt, font=font)
            tw = max(1, tx1 - tx0)
            th = max(font_size, ty1 - ty0)
            pad_x, pad_y = 4, 2
            bar_w = tw + 2 * pad_x
            bar_h = th + 2 * pad_y

            bx1 = max(0, min(img_w - bar_w, x1))
            bx2 = min(img_w, bx1 + bar_w)
            # Place label bar above the box when space allows; flip inside top edge if `y1 < bar_h`.
            if y1 >= bar_h:
                by1, by2 = y1 - bar_h, y1
            else:
                by1, by2 = max(0, y1), min(img_h, max(0, y1) + bar_h)

            draw.rectangle([bx1, by1, bx2, by2], fill=color)
            draw.text((bx1 + pad_x - tx0, by1 + pad_y - ty0), txt, fill="white", font=font)
    return out


def draw_regions(img: Image.Image, regions: list[Region]) -> Image.Image:
    """Overlay optional translucent masks, bounding boxes, labels, and scores."""
    if not regions:
        return img.copy().convert("RGB")

    palette = ((239, 68, 68), (34, 197, 94), (59, 130, 246), (234, 179, 8))
    base = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = base.shape[:2]
    boxes: list[tuple[int, int, int, int]] = []
    labels: list[str] = []

    for i, r in enumerate(regions):
        if r.mask is not None:
            m = np.asarray(r.mask, dtype=np.float32)
            if m.shape == (h, w):
                color = np.array(palette[i % len(palette)], dtype=np.float32)
                alpha = (m > 0.5).astype(np.float32)[:, :, None] * 0.45
                base = base * (1.0 - alpha) + color * alpha
        boxes.append(r.box)
        lbl = r.label or f"obj:{i}"
        if r.score is not None:
            lbl = f"{lbl} ({r.score:.2f})"
        labels.append(lbl)

    out = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    return draw_boxes(out, boxes, labels=labels) if boxes else out


def format_val(val: Any, max_size: int = 480) -> str:
    """Format an intermediate step input/output (PIL image, `list[Region]`, or scalar) as HTML."""
    if isinstance(val, Image.Image):
        return embed_image(val, max_size=max_size)
    if isinstance(val, list) and val and isinstance(val[0], Region):
        labels = ", ".join(dict.fromkeys(r.label or "obj" for r in val))
        return f'<span style="color:#0369a1;font-weight:600;">{len(val)} region(s) [{html.escape(labels)}]</span>'
    return f'<strong style="color:#15803d;">{html.escape(repr(val))}</strong>'


def render_trace_html(steps: list[dict[str, Any]], total_ms: float) -> str:
    """Stitch per-step HTML fragments and timings into a self-contained Visual Rationale panel."""
    rows = []
    for s in steps:
        raw = html.escape(s["raw"])
        rows.append(
            f'<div style="padding:10px 12px;border-bottom:1px solid #e2e8f0;">'
            f'<div style="display:flex;justify-content:space-between;font-size:12px;color:#475569;margin-bottom:4px;">'
            f'<span><b>Step {s["idx"]}:</b> <code>{raw}</code></span>'
            f'<span>{s["ms"]:.1f} ms</span></div>'
            f'<div style="font-family:monospace;font-size:13px;">{s["html"]}</div></div>'
        )
    return (
        '<div style="border:1px solid #cbd5e1;border-radius:8px;background:#f8fafc;font-family:sans-serif;overflow:hidden;">'
        '<div style="background:#0f172a;color:#fff;padding:8px 12px;display:flex;justify-content:space-between;font-size:13px;">'
        f'<b>Visual Rationale</b><span>Total: {total_ms:.1f} ms</span></div>'
        + "".join(rows)
        + "</div>"
    )
