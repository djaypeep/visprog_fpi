"""Local perception operators: Grounding DINO Base (LOC), SAM 2.1 Base+ (SEG), and YOLO-Face (FACEDET)."""

from typing import Any
import warnings
import cv2
import numpy as np
from PIL import Image
from ..config import settings
from ..models import model_manager
from ..regions import Region, clip_box
from ..vis import draw_regions, format_val
from .base import BaseModule
from .spatial import apply_nms, suppress_container_boxes


class LocModule(BaseModule):
    name = "LOC"
    signature = "LOC(image: Image, object: str) -> list"
    description = "Locate instances of `object` in `image` (also accepts 'TOP', 'BOTTOM', 'LEFT', 'RIGHT')."
    required_args = ("image", "object")
    optional_args = ("threshold", "nms_threshold")
    coord_space_mode = "produce_region"

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or settings.dino_model_id

    def _load_dino(self) -> tuple[Any, Any]:
        """Load Grounding DINO model and processor onto the configured device."""
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        processor = AutoProcessor.from_pretrained(self.model_id)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id).to(settings.device)
        model.eval()
        return model, processor

    def _locate_dino(self, img: Image.Image, obj: str, args: dict[str, Any]) -> list[tuple[list[int], float]]:
        """Run open-vocabulary Grounding DINO detection followed by IoU NMS and container suppression."""
        import torch

        w, h = img.size
        model, processor = model_manager.get("grounding_dino", self._load_dino, heavy=False)
        thresh = float(args.get("threshold", settings.dino_box_threshold))
        text_thresh = settings.dino_text_threshold
        nms_thresh = float(args.get("nms_threshold", settings.dino_nms_threshold))
        # Grounding DINO expects lowercase object phrases terminated by a period.
        text = f"{obj.lower()}."
        inputs = processor(images=img.convert("RGB"), text=text, return_tensors="pt").to(settings.device)
        with torch.inference_mode():
            outputs = model(**inputs)
        res = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=thresh, text_threshold=text_thresh, target_sizes=[(h, w)]
        )[0]
        raw_boxes = [[int(round(c)) for c in b] for b in res["boxes"].cpu().tolist()]
        scores = [float(s) for s in res["scores"].cpu().tolist()]
        kept = apply_nms(raw_boxes, scores, iou_threshold=nms_thresh)
        return suppress_container_boxes(kept)

    def execute(self, args: dict[str, Any], state: dict[str, Any], target: str) -> list[Region]:
        img: Image.Image = args["image"]
        obj = str(args["object"]).strip()
        w, h = img.size
        halves = {
            "TOP": (0, 0, w, h // 2),
            "BOTTOM": (0, h // 2, w, h),
            "LEFT": (0, 0, w // 2, h),
            "RIGHT": (w // 2, 0, w, h),
        }
        if obj.upper() in halves:
            return [Region(box=halves[obj.upper()], label=obj.upper(), score=None, mask=None)]

        scored_boxes = self._locate_dino(img, obj, args)
        return [
            Region(box=clip_box(box, (w, h)), label=obj, score=score, mask=None)
            for box, score in scored_boxes
        ]

    def html(self, args: dict[str, Any], output: Any, state: dict[str, Any], target: str) -> str:
        vis = draw_regions(args["image"], output)
        return (
            f"<b style='color:#1d4ed8;'>{target}</b> = <b style='color:#b91c1c;'>LOC</b>("
            f"object={args['object']!r}) &rarr; {len(output)} box(es) {format_val(vis)}"
        )


def _load_sam(sam_model_id: str) -> tuple[Any, Any]:
    """Load SAM 2.1 model and processor onto the active device."""
    from transformers import Sam2Model, Sam2Processor

    processor = Sam2Processor.from_pretrained(sam_model_id)
    model = Sam2Model.from_pretrained(sam_model_id).to(settings.device)
    model.eval()
    return model, processor


def _fill_small_mask_holes(mask: np.ndarray, max_hole_ratio: float = 0.015) -> np.ndarray:
    """Fill tiny enclosed background pinholes inside a binary mask via 4-connected components."""
    binary = (mask > 0.5).astype(np.uint8)
    fg_area = int(binary.sum())
    if fg_area == 0 or fg_area == binary.size:
        return binary.astype(np.float32)

    h, w = binary.shape
    max_hole_area = max(16, int(fg_area * max_hole_ratio))
    inv = (binary == 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for lbl in range(1, num_labels):
        left = int(stats[lbl, cv2.CC_STAT_LEFT])
        top = int(stats[lbl, cv2.CC_STAT_TOP])
        width = int(stats[lbl, cv2.CC_STAT_WIDTH])
        height = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if left == 0 or top == 0 or (left + width) >= w or (top + height) >= h:
            continue
        if area <= max_hole_area:
            binary[labels == lbl] = 1
    return binary.astype(np.float32)


def _segment_boxes_with_sam(
    img: Image.Image,
    boxes: list[list[int]],
    sam_model_id: str,
) -> list[Any] | None:
    """Run shared SAM 2.1 box-prompted segmentation; return (H, W) float32 masks or None."""
    if not boxes:
        return []
    try:
        import torch

        sam_model, sam_processor = model_manager.get(
            "sam2", lambda: _load_sam(sam_model_id), heavy=False
        )
        inputs = sam_processor(
            images=img.convert("RGB"),
            input_boxes=[boxes],
            return_tensors="pt",
        ).to(settings.device)
        with torch.inference_mode():
            outputs = sam_model(**inputs, multimask_output=False)
        post = sam_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"],
        )[0]
        masks_list: list[np.ndarray] = []
        for i in range(len(boxes)):
            m = post[i].numpy().astype(np.float32)
            if m.ndim > 2:
                m = m[0]
            masks_list.append(_fill_small_mask_holes((m > 0).astype(np.float32)))
        return masks_list
    except Exception as exc:
        if exc.__class__.__name__ == "OutOfMemoryError" or "cuda out of memory" in str(exc).lower():
            raise
        warnings.warn(
            f"SAM 2 segmentation failed ({exc}); falling back to box mask.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


class SegModule(BaseModule):
    """Single-step text-prompted segmentation (Grounded-SAM 2)."""

    name = "SEG"
    signature = "SEG(image: Image, object: str) -> list"
    description = "Segment instances of `object` in `image` (Grounded-SAM 2), returning regions with pixel masks."
    required_args = ("image", "object")
    optional_args = ("threshold",)
    coord_space_mode = "produce_region"

    def __init__(
        self,
        loc_module: LocModule | None = None,
        sam_model_id: str | None = None,
    ) -> None:
        self._loc = loc_module or LocModule()
        self.sam_model_id = sam_model_id or settings.sam_model_id

    def execute(self, args: dict[str, Any], state: dict[str, Any], target: str) -> list[Region]:
        img: Image.Image = args["image"]
        obj = str(args["object"]).strip()
        loc_args = {"image": img, "object": obj}
        if "threshold" in args:
            loc_args["threshold"] = args["threshold"]
        loc_regions = self._loc.execute(loc_args, state, f"{target}_loc")

        w, h = img.size
        regions: list[Region] = []
        if not loc_regions:
            return regions

        input_boxes = [list(r.box) for r in loc_regions]
        masks_list = _segment_boxes_with_sam(img, input_boxes, self.sam_model_id)

        for idx, reg in enumerate(loc_regions):
            if masks_list is not None and idx < len(masks_list):
                mask = masks_list[idx]
            else:
                mask = np.zeros((h, w), dtype=np.float32)
                x1, y1, x2, y2 = reg.box
                mask[y1:y2, x1:x2] = 1.0
            regions.append(Region(box=reg.box, label=obj, score=reg.score, mask=mask))
        return regions

    def html(self, args: dict[str, Any], output: Any, state: dict[str, Any], target: str) -> str:
        vis = draw_regions(args["image"], output)
        return (
            f"<b style='color:#1d4ed8;'>{target}</b> = <b style='color:#b91c1c;'>SEG</b>("
            f"object={args['object']!r}) &rarr; {len(output)} mask(s) {format_val(vis)}"
        )


class FaceDetModule(BaseModule):
    """Dedicated local human face detection via YOLO-Face refined with shared SAM 2.1 masks."""

    name = "FACEDET"
    signature = "FACEDET(image: Image) -> list"
    description = "Detect human faces in `image`, returning a list of Regions."
    required_args = ("image",)
    optional_args = ()
    coord_space_mode = "produce_region"

    def __init__(
        self,
        model_repo: str | None = None,
        model_file: str | None = None,
        conf_threshold: float = 0.25,
        sam_model_id: str | None = None,
        use_sam: bool = True,
    ) -> None:
        self.model_repo = model_repo or settings.face_model_repo
        self.model_file = model_file or settings.face_model_file
        self.conf_threshold = conf_threshold
        self.sam_model_id = sam_model_id or settings.sam_model_id
        self.use_sam = use_sam

    def _load_yolo(self) -> Any:
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO

        weights_path = hf_hub_download(repo_id=self.model_repo, filename=self.model_file)
        return YOLO(weights_path)

    def _detect_faces(self, img: Image.Image) -> list[Region]:
        """Run two-stage face detection: YOLOv8-Face bounding boxes refined with shared SAM 2.1 masks."""
        model = model_manager.get("yolo_face", self._load_yolo, heavy=False)
        device = 0 if settings.device == "cuda" else "cpu"
        preds = model.predict(
            source=img.convert("RGB"),
            conf=self.conf_threshold,
            device=device,
            verbose=False,
        )
        if not preds:
            return []
        boxes_obj = getattr(preds[0], "boxes", None)
        if boxes_obj is None or len(boxes_obj) == 0:
            return []

        xyxy_list = boxes_obj.xyxy.cpu().tolist()
        conf_list = boxes_obj.conf.cpu().tolist()
        scored = sorted(
            [(clip_box(xyxy, img.size), float(conf)) for xyxy, conf in zip(xyxy_list, conf_list)],
            key=lambda item: item[1],
            reverse=True,
        )
        masks_list = (
            _segment_boxes_with_sam(img, [list(b) for b, _ in scored], self.sam_model_id)
            if self.use_sam
            else None
        )
        regions: list[Region] = []
        for idx, (box, conf) in enumerate(scored):
            mask = None
            if masks_list is not None and idx < len(masks_list) and float(masks_list[idx].sum()) > 0:
                mask = masks_list[idx]
            regions.append(Region(box=box, label="face", score=conf, mask=mask))
        return regions

    def execute(self, args: dict[str, Any], state: dict[str, Any], target: str) -> list[Region]:
        return self._detect_faces(args["image"])

    def html(self, args: dict[str, Any], output: Any, state: dict[str, Any], target: str) -> str:
        vis = draw_regions(args["image"], output)
        return (
            f"<b style='color:#1d4ed8;'>{target}</b> = <b style='color:#b91c1c;'>FACEDET</b>() "
            f"&rarr; {len(output)} face(s) {format_val(vis)}"
        )
