"""Local CPU Scene Text Grounding operator (`LOC_TEXT`) via RapidOCR (0 VRAM, 0 API)."""

from difflib import SequenceMatcher
from typing import Any
import unicodedata
import numpy as np
from PIL import Image
from ..models import model_manager
from ..regions import Region, clip_box
from ..vis import draw_regions, format_val
from .base import BaseModule


def _strip_accents_upper(text: str) -> str:
    """Normalize Unicode text to accent-stripped uppercase ASCII-like characters."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).upper()


def _compact_with_map(text: str) -> tuple[str, list[int]]:
    """Return alphanumeric-only uppercase string and index map back to `text` char positions.

    The reverse index map enables proportional horizontal slicing of multi-word OCR line
    boxes back to the exact character span matched by a substring or fuzzy query.
    """
    norm = _strip_accents_upper(text)
    chars: list[str] = []
    idx_map: list[int] = []
    # Map decomposed characters back proportionally to original string indices.
    for orig_idx, raw_ch in enumerate(text):
        clean_ch = _strip_accents_upper(raw_ch)
        for ch in clean_ch:
            if ch.isalnum():
                chars.append(ch)
                idx_map.append(orig_idx)
    if not chars and norm:
        return "", []
    return "".join(chars), idx_map


def _poly_to_xyxy(poly: Any, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Convert an OCR quadrilateral polygon into a clipped axis-aligned `(x1, y1, x2, y2)` box."""
    pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    x1 = float(pts[:, 0].min())
    y1 = float(pts[:, 1].min())
    x2 = float(pts[:, 0].max())
    y2 = float(pts[:, 1].max())
    return clip_box((x1, y1, x2, y2), size)


def _slice_box_for_span(
    box: tuple[int, int, int, int],
    orig_start: int,
    orig_end: int,
    total_chars: int,
    size: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Proportionally slice a horizontal OCR line box to cover `[orig_start, orig_end]`."""
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    if total_chars <= 0 or bw < bh or (orig_start <= 0 and orig_end >= total_chars - 1):
        return box
    f0 = max(0.0, min(1.0, orig_start / float(total_chars)))
    f1 = max(f0, min(1.0, (orig_end + 1) / float(total_chars)))
    sx1 = x1 + int(round(bw * f0))
    sx2 = x1 + int(round(bw * f1))
    if sx2 <= sx1:
        return box
    return clip_box((sx1, y1, sx2, y2), size)


def _normalize_rapidocr_output(raw: Any, size: tuple[int, int]) -> list[tuple[tuple[int, int, int, int], str, float]]:
    """Adapt both `rapidocr_onnxruntime` tuple output and `rapidocr` v2+ object output."""
    if raw is None:
        return []

    # rapidocr v2+: object with .boxes, .txts, .scores
    if hasattr(raw, "boxes") and hasattr(raw, "txts"):
        boxes = raw.boxes if raw.boxes is not None else []
        txts = raw.txts if raw.txts is not None else []
        scores = raw.scores if getattr(raw, "scores", None) is not None else [1.0] * len(txts)
        entries = []
        for poly, txt, sc in zip(boxes, txts, scores):
            if txt:
                entries.append((_poly_to_xyxy(poly, size), str(txt), float(sc)))
        return entries

    # rapidocr_onnxruntime: (result_list, elapse) or result_list directly
    items = raw[0] if isinstance(raw, tuple) and len(raw) >= 1 else raw
    if not items:
        return []
    entries = []
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        poly, txt = item[0], item[1]
        sc = float(item[2]) if len(item) >= 3 and item[2] is not None else 1.0
        if txt:
            entries.append((_poly_to_xyxy(poly, size), str(txt), sc))
    return entries


class LocTextModule(BaseModule):
    """Locate occurrences of literal scene text on CPU via RapidOCR (0 VRAM, 0 API)."""

    name = "LOC_TEXT"
    signature = "LOC_TEXT(image: Image, text: str) -> list"
    description = (
        "Locate occurrences of literal visible `text` (words or phrases) in `image` via local OCR, "
        "returning a list of Regions."
    )
    required_args = ("image", "text")
    optional_args = ("min_ratio",)
    coord_space_mode = "produce_region"

    def _load_ocr(self) -> Any:
        try:
            from rapidocr import RapidOCR

            return RapidOCR()
        except ImportError:
            try:
                from rapidocr_onnxruntime import RapidOCR

                return RapidOCR()
            except ImportError as exc:
                raise RuntimeError(
                    "LOC_TEXT requires `rapidocr` and `onnxruntime` "
                    "(install via `pip install rapidocr onnxruntime`)."
                ) from exc

    def _detect_lines(self, img: Image.Image) -> list[tuple[tuple[int, int, int, int], str, float]]:
        engine = model_manager.get("rapidocr", self._load_ocr, heavy=False)
        arr = np.asarray(img.convert("RGB"))
        raw = engine(arr)
        return _normalize_rapidocr_output(raw, img.size)

    def execute(self, args: dict[str, Any], state: dict[str, Any], target: str) -> list[Region]:
        """Locate literal scene text via two-tier matching (exact substring first, then sliding-window fuzzy)."""
        img: Image.Image = args["image"]
        query = str(args["text"]).strip()
        min_ratio = float(args.get("min_ratio", 0.80))
        lines = self._detect_lines(img)
        if not lines:
            return []

        q_compact, _ = _compact_with_map(query)
        if not q_compact:
            return [
                Region(box=box, label=txt, score=score, mask=None)
                for box, txt, score in sorted(lines, key=lambda x: x[2], reverse=True)
            ]

        exact_matches: list[Region] = []
        fuzzy_matches: list[Region] = []
        q_len = len(q_compact)

        for box, raw_text, score in lines:
            line_compact, idx_map = _compact_with_map(raw_text)
            if not line_compact:
                continue
            n_chars = len(raw_text)

            # 1. Exact compact substring match(es)
            search_pos = 0
            found_exact = False
            while True:
                hit = line_compact.find(q_compact, search_pos)
                if hit < 0:
                    break
                found_exact = True
                orig_start = idx_map[hit]
                orig_end = idx_map[hit + q_len - 1]
                sub_box = _slice_box_for_span(box, orig_start, orig_end, n_chars, img.size)
                exact_matches.append(Region(box=sub_box, label=query, score=score, mask=None))
                search_pos = hit + q_len

            if found_exact:
                continue

            # 2. Sliding-window fuzzy fallback for minor OCR typos
            if q_len < 3 or len(line_compact) < max(3, int(q_len * 0.75)):
                continue
            win = min(len(line_compact), q_len)
            best_ratio = 0.0
            best_start = 0
            for start in range(0, len(line_compact) - win + 1):
                ratio = SequenceMatcher(None, q_compact, line_compact[start : start + win]).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_start = start
            if best_ratio >= min_ratio:
                orig_start = idx_map[best_start]
                orig_end = idx_map[best_start + win - 1]
                sub_box = _slice_box_for_span(box, orig_start, orig_end, n_chars, img.size)
                fuzzy_matches.append(
                    Region(box=sub_box, label=query, score=score * best_ratio, mask=None)
                )

        chosen = exact_matches if exact_matches else fuzzy_matches
        chosen.sort(key=lambda r: r.score or 0.0, reverse=True)
        return chosen

    def html(self, args: dict[str, Any], output: Any, state: dict[str, Any], target: str) -> str:
        vis = draw_regions(args["image"], output)
        return (
            f"<b style='color:#1d4ed8;'>{target}</b> = <b style='color:#b91c1c;'>LOC_TEXT</b>("
            f"text={args['text']!r}) &rarr; {len(output)} box(es) {format_val(vis)}"
        )
