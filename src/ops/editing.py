"""Classical OpenCV/NumPy image processing operators guided by Region masks."""

from typing import Any
import cv2
import numpy as np
from PIL import Image
from ..regions import Region, blend_images, regions_to_mask
from ..vis import draw_boxes
from .base import BaseModule


_CHROMATIC_HSV: dict[str, tuple[int, int, int]] = {
    "red": (0, 12, 80),
    "orange": (15, 10, 80),
    "yellow": (28, 12, 70),
    "green": (60, 22, 60),
    "cyan": (90, 14, 60),
    "blue": (112, 18, 70),
    "purple": (138, 16, 60),
    "violet": (138, 16, 60),
    "pink": (160, 14, 55),
    "magenta": (160, 14, 55),
    "brown": (14, 12, 65),
}
_ACHROMATIC_COLORS = frozenset({"white", "black", "gray", "grey"})


def _odd_kernel(side: int, frac: float, minimum: int = 3) -> int:
    """Compute a resolution-proportional odd OpenCV kernel size."""
    k = max(minimum, int(round(side * frac)))
    return k if k % 2 == 1 else k + 1


def _validate_color_name(name: str, arg_name: str) -> str:
    """Validate and normalize a chromatic or achromatic color name for `FILTER(filter='recolor')`."""
    c = name.strip().lower()
    if c not in _CHROMATIC_HSV and c not in _ACHROMATIC_COLORS:
        supported = ", ".join(sorted([*_CHROMATIC_HSV.keys(), *_ACHROMATIC_COLORS]))
        raise ValueError(f"Unknown {arg_name} `{name}`. Supported colors: {supported}.")
    return c


def _apply_recolor(
    rgb: np.ndarray,
    region_mask: np.ndarray,
    target_color: str,
    source_color: str | None = None,
) -> Image.Image:
    """Recolor pixels inside `region_mask` via HSV color slicing while preserving lighting and ink/bg.

    Uses circular hue distance on OpenCV's `[0, 179]` hue wheel (`min(|h - hc|, 180 - |h - hc|)`)
    and soft saturation/value ramps (`S >= 35`, `V >= 30`) so dark ink outlines and white
    highlights inside the mask remain untouched.
    """
    target = _validate_color_name(target_color, "color")
    src = _validate_color_name(source_color, "source_color") if source_color is not None and str(source_color).strip() else None

    hsv_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h = hsv_u8[:, :, 0].astype(np.float32)
    s = hsv_u8[:, :, 1].astype(np.float32)
    v = hsv_u8[:, :, 2].astype(np.float32)

    eff_mask = region_mask.astype(np.float32).copy()
    if src is not None:
        if src in _CHROMATIC_HSV:
            hc, hw, _ = _CHROMATIC_HSV[src]
            dh = np.minimum(np.abs(h - float(hc)), 180.0 - np.abs(h - float(hc)))
            w_h = np.clip(1.0 - np.maximum(0.0, dh - float(hw)) / 8.0, 0.0, 1.0)
            w_sv = np.clip((s - 35.0) / 30.0, 0.0, 1.0) * np.clip((v - 30.0) / 30.0, 0.0, 1.0)
            slice_m = w_h * w_sv
        elif src == "white":
            slice_m = np.clip((60.0 - s) / 30.0, 0.0, 1.0) * np.clip((v - 160.0) / 40.0, 0.0, 1.0)
        elif src == "black":
            slice_m = np.clip((75.0 - v) / 35.0, 0.0, 1.0)
        else:  # gray / grey
            slice_m = (
                np.clip((60.0 - s) / 30.0, 0.0, 1.0)
                * np.clip((v - 50.0) / 30.0, 0.0, 1.0)
                * np.clip((200.0 - v) / 30.0, 0.0, 1.0)
            )
        slice_m = cv2.GaussianBlur(slice_m.astype(np.float32), (3, 3), 0)
        eff_mask = eff_mask * np.clip(slice_m, 0.0, 1.0)
    elif target in _CHROMATIC_HSV:
        fg = region_mask > 0.5
        if np.any(fg) and float((s[fg] > 40.0).mean()) > 0.05:
            chromatic_guard = np.clip((s - 20.0) / 30.0, 0.0, 1.0) * np.clip((v - 25.0) / 30.0, 0.0, 1.0)
            eff_mask = eff_mask * chromatic_guard

    if target in _CHROMATIC_HSV:
        th, _, min_s = _CHROMATIC_HSV[target]
        h_out = np.full_like(h, float(th))
        s_out = np.maximum(s, float(min_s))
        v_out = v * 0.65 if target == "brown" else v
    elif target == "white":
        h_out = h
        s_out = np.zeros_like(s)
        v_out = np.clip(v * 0.5 + 128.0, 0.0, 255.0)
    elif target == "black":
        h_out = h
        s_out = np.zeros_like(s)
        v_out = np.clip(v * 0.25, 0.0, 255.0)
    else:  # gray / grey
        h_out = h
        s_out = np.zeros_like(s)
        v_out = v

    hsv_out = np.stack(
        [
            np.clip(np.rint(h_out), 0, 179),
            np.clip(np.rint(s_out), 0, 255),
            np.clip(np.rint(v_out), 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    recolored_rgb = cv2.cvtColor(hsv_out, cv2.COLOR_HSV2RGB)
    return blend_images(recolored_rgb, rgb, np.clip(eff_mask, 0.0, 1.0))


class FilterModule(BaseModule):
    """Apply classical FPI filters globally or restricted to a Region list."""

    name = "FILTER"
    signature = "FILTER(image: Image, filter: str, region: list = None, color: str = None, source_color: str = None) -> Image"
    description = (
        "Apply a classical image filter ('canny', 'sobel', 'blur', 'sharpen', 'gray', 'invert', "
        "'threshold', 'equalize', 'sepia', 'warm', 'cool', 'emboss', 'cartoon', 'pixelate', 'recolor') "
        "to the full image or only inside `region`. For 'recolor', pass target `color='...'` "
        "(and optional `source_color='...'`)."
    )
    required_args = ("image", "filter")
    optional_args = ("region", "color", "source_color")
    coord_space_mode = "preserve_image"
    checks_image_region_space = True

    def execute(self, args: dict[str, Any], state: dict[str, Any], target: str) -> Image.Image:
        img: Image.Image = args["image"]
        kind = str(args["filter"]).strip().lower()
        region: list[Region] | None = args.get("region")
        color_arg = args.get("color")
        source_color_arg = args.get("source_color")

        if kind == "recolor":
            if color_arg is None or not str(color_arg).strip():
                raise ValueError("FILTER(filter='recolor') requires a target `color='...'` argument.")
            rgb = np.asarray(img.convert("RGB"))
            mask = regions_to_mask(region, img.size)
            return _apply_recolor(
                rgb,
                mask,
                str(color_arg),
                str(source_color_arg) if source_color_arg is not None else None,
            )

        if color_arg is not None or source_color_arg is not None:
            raise ValueError("`color` and `source_color` are only valid when filter='recolor'.")

        rgb = np.asarray(img.convert("RGB"))
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        if kind in ("canny", "edges"):
            edges = cv2.Canny(gray, 100, 200)
            filtered = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        elif kind == "sobel":
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.clip(cv2.magnitude(gx, gy), 0, 255).astype(np.uint8)
            filtered = cv2.cvtColor(mag, cv2.COLOR_GRAY2RGB)
        elif kind == "blur":
            k_blur = _odd_kernel(max(h, w), 0.026)
            filtered = cv2.GaussianBlur(rgb, (k_blur, k_blur), 0)
        elif kind == "sharpen":
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
            filtered = cv2.filter2D(rgb, -1, kernel)
        elif kind == "emboss":
            kernel = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32)
            filtered = np.clip(cv2.filter2D(rgb.astype(np.float32), -1, kernel) + 128, 0, 255).astype(np.uint8)
        elif kind in ("gray", "grayscale"):
            filtered = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        elif kind == "invert":
            filtered = 255 - rgb
        elif kind == "threshold":
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            filtered = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
        elif kind in ("equalize", "clahe"):
            lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_eq = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l_ch)
            filtered = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2RGB)
        elif kind == "sepia":
            mat = np.array([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]], dtype=np.float32)
            filtered = np.clip(rgb.astype(np.float32) @ mat.T, 0, 255).astype(np.uint8)
        elif kind == "warm":
            filtered = rgb.astype(np.int16)
            filtered[:, :, 0] = np.clip(filtered[:, :, 0] + 30, 0, 255)
            filtered[:, :, 2] = np.clip(filtered[:, :, 2] - 25, 0, 255)
            filtered = filtered.astype(np.uint8)
        elif kind == "cool":
            filtered = rgb.astype(np.int16)
            filtered[:, :, 0] = np.clip(filtered[:, :, 0] - 25, 0, 255)
            filtered[:, :, 2] = np.clip(filtered[:, :, 2] + 30, 0, 255)
            filtered = filtered.astype(np.uint8)
        elif kind == "cartoon":
            color = cv2.bilateralFilter(rgb, d=9, sigmaColor=75, sigmaSpace=75)
            edges = cv2.adaptiveThreshold(
                cv2.medianBlur(gray, 5), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 5
            )
            filtered = cv2.bitwise_and(color, color, mask=edges)
        elif kind == "pixelate":
            small = cv2.resize(rgb, (max(1, w // 12), max(1, h // 12)), interpolation=cv2.INTER_NEAREST)
            filtered = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            raise ValueError(
                f"Unknown filter `{kind}`. Use: canny, sobel, blur, sharpen, emboss, gray, "
                "invert, threshold, equalize, sepia, warm, cool, cartoon, pixelate, or recolor."
            )

        mask = regions_to_mask(region, img.size)
        return blend_images(filtered, rgb, mask)


class ColorpopModule(BaseModule):
    """Keep original color inside `region` and convert the background to grayscale."""

    name = "COLORPOP"
    signature = "COLORPOP(image: Image, region: list) -> Image"
    description = "Preserve color only inside `region` and convert the background to grayscale."
    required_args = ("image", "region")
    coord_space_mode = "preserve_image"
    checks_image_region_space = True

    def execute(self, args: dict[str, Any], state: dict[str, Any], target: str) -> Image.Image:
        img: Image.Image = args["image"]
        rgb = np.asarray(img.convert("RGB"))
        gray_rgb = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        mask = regions_to_mask(args["region"], img.size)
        return blend_images(rgb, gray_rgb, mask)


class BgBlurModule(BaseModule):
    """Blur the background while keeping `region` in sharp focus."""

    name = "BGBLUR"
    signature = "BGBLUR(image: Image, region: list) -> Image"
    description = "Blur the background while keeping the segmented/detected `region` sharp."
    required_args = ("image", "region")
    coord_space_mode = "preserve_image"
    checks_image_region_space = True

    @staticmethod
    def effective_mask(img: Image.Image, region: list[Region]) -> np.ndarray:
        """Compute an outward-only feathered mask (`max(mask, blur)`) so foreground stays 100% sharp."""
        mask = regions_to_mask(region, img.size)
        k_edge = _odd_kernel(max(img.size), 0.009)
        blurred = cv2.GaussianBlur(mask, (k_edge, k_edge), 0)
        return np.clip(np.maximum(mask, blurred), 0.0, 1.0)

    def execute(self, args: dict[str, Any], state: dict[str, Any], target: str) -> Image.Image:
        img: Image.Image = args["image"]
        rgb = np.asarray(img.convert("RGB"))
        k_blur = _odd_kernel(max(img.size), 0.031)
        blurred = cv2.GaussianBlur(rgb, (k_blur, k_blur), 0)
        smooth_mask = self.effective_mask(img, args["region"])
        return blend_images(rgb, blurred, smooth_mask)


class TagModule(BaseModule):
    """Draw labeled bounding boxes directly onto the output image."""

    name = "TAG"
    signature = "TAG(image: Image, region: list, label: str = None) -> Image"
    description = "Draw bounding boxes and labels onto `image` for every instance in `region`."
    required_args = ("image", "region")
    optional_args = ("label",)
    coord_space_mode = "preserve_image"
    checks_image_region_space = True

    def execute(self, args: dict[str, Any], state: dict[str, Any], target: str) -> Image.Image:
        img: Image.Image = args["image"]
        regions: list[Region] = args["region"]
        if not isinstance(regions, list) or not regions:
            return img.copy().convert("RGB")

        custom_label = args.get("label")
        boxes: list[tuple[int, int, int, int]] = []
        labels: list[str] = []
        for idx, item in enumerate(regions, start=1):
            if not isinstance(item, Region):
                raise TypeError(f"TAG expects list[Region], got {type(item).__name__}.")
            boxes.append(item.box)
            if custom_label is not None:
                labels.append(str(custom_label))
            elif item.label:
                labels.append(item.label)
            else:
                labels.append(f"#{idx}")
        return draw_boxes(img, boxes, labels=labels)
