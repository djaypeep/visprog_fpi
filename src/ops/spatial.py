"""Spatial operators: NMS, canonical centroid CROP variants, and SigLIP/geometric SELECT."""

from typing import Any
from PIL import Image
from ..config import settings
from ..models import model_manager
from ..regions import Region, region_area
from .base import BaseModule


def apply_nms(
    boxes: list[list[int]],
    scores: list[float],
    iou_threshold: float = 0.5,
) -> list[tuple[list[int], float]]:
    """Apply Non-Maximum Suppression sorted by confidence and return `(box, score)` pairs."""
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    kept: list[tuple[list[int], float]] = []
    while order:
        i = order.pop(0)
        b1 = boxes[i]
        kept.append((b1, float(scores[i])))
        area1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
        remaining = []
        for j in order:
            b2 = boxes[j]
            ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
            ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])
            union = area1 + area2 - inter
            if union <= 0 or (inter / union) <= iou_threshold:
                remaining.append(j)
        order = remaining
    return kept


def suppress_container_boxes(
    scored_boxes: list[tuple[list[int], float]],
    min_children: int = 2,
    containment_threshold: float = 0.85,
    max_child_area_ratio: float = 0.60,
) -> list[tuple[list[int], float]]:
    """Drop redundant group/container boxes that enclose >= `min_children` smaller detections.

    Uses child-coverage containment (`intersection / area_child >= containment_threshold`,
    i.e., IoMin rather than symmetric IoU) so a large group box spanning multiple smaller
    instances is suppressed while preserving individual detections.
    """
    if len(scored_boxes) <= min_children:
        return list(scored_boxes)

    areas = [max(0, b[2] - b[0]) * max(0, b[3] - b[1]) for b, _ in scored_boxes]
    kept: list[tuple[list[int], float]] = []
    for i, (b1, s1) in enumerate(scored_boxes):
        a1 = areas[i]
        if a1 <= 0:
            continue
        children = 0
        for j, (b2, _) in enumerate(scored_boxes):
            if i == j:
                continue
            a2 = areas[j]
            if a2 <= 0 or a2 > a1 * max_child_area_ratio:
                continue
            ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
            ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if (inter / a2) >= containment_threshold:
                children += 1
                if children >= min_children:
                    break
        if children < min_children:
            kept.append((b1, s1))
    return kept or list(scored_boxes)


class CropModule(BaseModule):
    """Crop an image relative to the primary Region (`full`, `rightof`, `leftof`, `above`, `below`)."""

    coord_space_mode = "crop"
    checks_image_region_space = True

    def __init__(self, name: str = "CROP", mode: str = "full") -> None:
        self.name = name
        self.mode = mode
        self.signature = f"{name}(image: Image, region: list) -> Image"
        desc_map = {
            "full": "Crop the bounding box of the primary object in `region` with contextual padding.",
            "rightof": "Crop the image region to the right of `region`'s primary centroid.",
            "leftof": "Crop the image region to the left of `region`'s primary centroid.",
            "above": "Crop the image region above `region`'s primary centroid.",
            "below": "Crop the image region below `region`'s primary centroid.",
        }
        self.description = desc_map[mode]
        self.required_args = ("image", "region")

    def execute(self, args: dict[str, Any], state: dict[str, Any], target: str) -> Image.Image:
        img: Image.Image = args["image"]
        regions: list[Region] = args["region"]
        if not regions:
            return img
        first = regions[0]
        if not isinstance(first, Region):
            raise TypeError(f"{self.name} expects list[Region], got {type(first).__name__}.")

        w, h = img.size
        x1, y1, x2, y2 = first.box
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # Exact half-image partitions (`TOP`/`BOTTOM`/`LEFT`/`RIGHT`) bypass the 1.15x object padding.
        halves = {(0, 0, w, h // 2), (0, h // 2, w, h), (0, 0, w // 2, h), (w // 2, 0, w, h)}
        if self.mode == "rightof":
            crop_box = (max(0, min(w - 1, cx)), 0, w, h)
        elif self.mode == "leftof":
            crop_box = (0, 0, max(1, min(w, cx)), h)
        elif self.mode == "above":
            crop_box = (0, 0, w, max(1, min(h, cy)))
        elif self.mode == "below":
            crop_box = (0, max(0, min(h - 1, cy)), w, h)
        elif (x1, y1, x2, y2) in halves:
            crop_box = (max(0, x1), max(0, y1), min(w, x2), min(h, y2))
        else:
            dw = int(round((x2 - x1) * 1.15 / 2))
            dh = int(round((y2 - y1) * 1.15 / 2))
            crop_box = (max(0, cx - dw), max(0, cy - dh), min(w, cx + dw), min(h, cy + dh))

        cx1, cy1, cx2, cy2 = crop_box
        if cx2 <= cx1 or cy2 <= cy1:
            return img
        return img.crop(crop_box)


class SelectModule(BaseModule):
    """Select one Region from a candidate list via local SigLIP similarity or geometric order."""

    name = "SELECT"
    signature = (
        "SELECT(region: list, index: int = 1, order: str = 'left_to_right', "
        "image: Image = None, query: str = None) -> list"
    )
    description = (
        "Select a candidate from `region` via local SigLIP visual similarity (`image` and `query`) "
        "or geometric order ('left_to_right', 'right_to_left', 'top_to_bottom', 'bottom_to_top', "
        "'largest', 'smallest', 'center'; pass `image=IMAGE` with 'center'; 1-based `index`, e.g. 2 or -1)."
    )
    required_args = ("region",)
    optional_args = ("index", "order", "image", "query")
    coord_space_mode = "preserve_region"
    checks_image_region_space = True

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or settings.select_model_id

    def _load_siglip(self) -> tuple[Any, Any]:
        """Load local SigLIP model and processor (fp16 on CUDA, fp32 on CPU)."""
        import torch
        from transformers import SiglipModel, SiglipProcessor

        dtype = torch.float16 if settings.device == "cuda" else torch.float32
        processor = SiglipProcessor.from_pretrained(self.model_id)
        model = SiglipModel.from_pretrained(self.model_id, torch_dtype=dtype).to(settings.device)
        model.eval()
        return model, processor

    def _rank_by_query(self, img: Image.Image, regions: list[Region], query: str) -> list[Region]:
        """Rank candidate crops descending by zero-shot SigLIP image-text similarity to `query`."""
        import torch

        model, processor = model_manager.get("siglip", self._load_siglip, heavy=False)
        w, h = img.size
        crops: list[Image.Image] = []
        rgb_img = img.convert("RGB")
        for r in regions:
            bx1, by1, bx2, by2 = r.box
            x1 = max(0, min(w - 1, bx1))
            y1 = max(0, min(h - 1, by1))
            x2 = max(x1 + 1, min(w, bx2))
            y2 = max(y1 + 1, min(h, by2))
            crops.append(rgb_img.crop((x1, y1, x2, y2)))

        inputs = processor(
            text=[f"a photo of {query}"],
            images=crops,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(settings.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
            logits = outputs.logits_per_image.squeeze(-1).cpu().tolist()
        if isinstance(logits, (int, float)):
            logits = [float(logits)]
        order_idx = sorted(range(len(regions)), key=lambda i: logits[i], reverse=True)
        return [regions[i] for i in order_idx]

    def execute(self, args: dict[str, Any], state: dict[str, Any], target: str) -> list[Region]:
        regions: list[Region] = args["region"]
        if not isinstance(regions, list) or not regions:
            return []
        for item in regions:
            if not isinstance(item, Region):
                raise TypeError(f"SELECT expects list[Region], got {type(item).__name__}.")

        query = str(args.get("query") or "").strip()
        img = args.get("image")
        if query and isinstance(img, Image.Image) and len(regions) > 1:
            ordered = self._rank_by_query(img, regions, query)
        else:
            order = str(args.get("order", "left_to_right")).strip().lower()
            if isinstance(img, Image.Image):
                ref_cx, ref_cy = img.size[0] / 2.0, img.size[1] / 2.0
            else:
                min_x = min(r.box[0] for r in regions)
                min_y = min(r.box[1] for r in regions)
                max_x = max(r.box[2] for r in regions)
                max_y = max(r.box[3] for r in regions)
                ref_cx, ref_cy = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0

            def _center_dist_sq(r: Region) -> float:
                cx = (r.box[0] + r.box[2]) / 2.0
                cy = (r.box[1] + r.box[3]) / 2.0
                return (cx - ref_cx) ** 2 + (cy - ref_cy) ** 2

            key_fns = {
                "left_to_right": (lambda r: r.box[0], False),
                "right_to_left": (lambda r: r.box[2], True),
                "top_to_bottom": (lambda r: r.box[1], False),
                "bottom_to_top": (lambda r: r.box[3], True),
                "largest": (region_area, True),
                "smallest": (region_area, False),
                "center": (_center_dist_sq, False),
            }
            if order not in key_fns:
                raise ValueError(f"Unknown order in SELECT: `{order}`. Use: {', '.join(key_fns)}.")
            key_fn, rev = key_fns[order]
            ordered = sorted(regions, key=key_fn, reverse=rev)

        index = int(args.get("index", 1))
        if index == 0:
            raise ValueError("`index` in SELECT is 1-based (e.g. 1, 2, or -1).")
        pos = index - 1 if index > 0 else len(ordered) + index
        if pos < 0 or pos >= len(ordered):
            raise ValueError(f"Index {index} out of bounds for {len(ordered)} region(s).")
        return [ordered[pos]]

    def html(self, args: dict[str, Any], output: Any, state: dict[str, Any], target: str) -> str:
        idx = args.get("index", 1)
        if args.get("query"):
            desc = f"query={args['query']!r}, index={idx!r}"
        else:
            desc = f"index={idx!r}, order={args.get('order', 'left_to_right')!r}"
        return (
            f"<b style='color:#1d4ed8;'>{target}</b> = <b style='color:#b91c1c;'>SELECT</b>("
            f"{desc}) &rarr; {len(output)} region(s)"
        )
