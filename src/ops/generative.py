"""Pure CUDA generative inpainting operator via SDXL Inpainting (zero external API calls)."""

import gc
import html
from typing import Any
import cv2
import numpy as np
from PIL import Image
from ..config import clamp_replace_candidates, settings
from ..models import model_manager
from ..regions import Region, blend_images, regions_to_mask
from ..vis import embed_image, format_val
from .base import BaseModule

CONTEXT_SCALE = 1.6
TARGET_RES = 768
INPAINT_STEPS = 30
GUIDANCE_SCALE = 8.0
INPAINT_STRENGTH = 0.99
INPAINT_SEED = 42


def classify_image_style(img: Image.Image) -> str:
    """Classify visual domain as `'photo'` or `'illustration'` via classical FPI features.

    Combines three CPU-only descriptors on a `<= 512 px` thumbnail (0 VRAM):
      1. HSV chroma (`sat_p90`, high-saturation fraction `S > 0.60`);
      2. Sobel gradient bimodality on lit pixels (`V > 0.15`), separating optical PSF
         roll-off in photographs from sharp step edges in flat graphic art;
      3. Morphological Black-Hat (`cv2.MORPH_BLACKHAT`) dark ink contour density.

    Note: Thresholds are empirically calibrated for natural photos vs. bold-ink 2D
    illustrations; studio high-contrast photos or soft watercolor art may benefit from
    passing an explicit `style='photo'|'illustration'` override to `REPLACE`.
    """
    sample = img.convert("RGB")
    sample.thumbnail((512, 512), Image.Resampling.LANCZOS)
    rgb = np.asarray(sample)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = gray_u8.astype(np.float32)

    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    sat_p90 = float(np.percentile(sat, 90))
    high_sat_frac = float((sat > 0.60).mean())

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.magnitude(gx, gy) / 4.0

    lit = val > 0.15
    g_lit = gmag[lit] if int(lit.sum()) > 100 else gmag.ravel()
    g_med_lit = float(np.median(g_lit))
    strong = g_lit[g_lit > 20.0]
    g_edge = float(np.percentile(strong, 90)) if strong.size >= 32 else 0.0
    bimodality = g_edge / (g_med_lit + 1.0)

    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bhat = cv2.morphologyEx(gray_u8, cv2.MORPH_BLACKHAT, se)
    ink_frac = float((bhat > 70).mean())

    if sat_p90 < 0.08:
        if bimodality >= 55.0 and g_edge >= 165.0:
            return "illustration"
        return "photo"

    is_flat_graphic = bimodality >= 20.0 and g_edge >= 155.0
    is_inked_cartoon = ink_frac >= 0.10 and high_sat_frac >= 0.35 and g_edge >= 155.0
    if is_flat_graphic or is_inked_cartoon:
        return "illustration"
    return "photo"


def _build_style_prompts(prompt: str, style: str) -> tuple[str, str]:
    """Adapt positive and negative SDXL prompts to the detected FPI visual style (`photo` vs `illustration`)."""
    if style == "illustration":
        pos = (
            f"a 2d cartoon illustration of {prompt}, bold ink outlines, flat colors, "
            "matching the surrounding artwork style and texture, seamless integration"
        )
        neg = (
            "photorealistic, photograph, 3d render, live action, blurry, distorted, deformed, "
            "artifacts, seams, low quality, duplicate object, watermark"
        )
        return pos, neg

    pos = (
        f"a natural photograph of {prompt}, realistic lighting, realistic shadows, "
        "high detail, seamless match with surrounding scene"
    )
    neg = (
        "blurry, distorted, deformed, bad anatomy, artifacts, seams, low quality, "
        "cartoon, anime, illustration, 3d render, vector art, duplicate object, watermark"
    )
    return pos, neg


def _fill_masked_with_border_noise(crop_rgb: np.ndarray, sub_mask_u8: np.ndarray, seed: int) -> np.ndarray:
    """Initialize masked pixels with unstructured Gaussian noise centered on the surrounding border ring mean.

    Avoids leaking high-contrast structure of the replaced object without synthesizing false background textures.
    """
    mask_bool = sub_mask_u8 > 127
    if not np.any(mask_bool):
        return crop_rgb
    dilated = cv2.dilate(sub_mask_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 127
    ring = dilated & (~mask_bool)
    mean_rgb = crop_rgb[ring].mean(axis=0) if np.any(ring) else crop_rgb.mean(axis=(0, 1))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 32.0, size=(int(mask_bool.sum()), 3))
    out = crop_rgb.copy()
    out[mask_bool] = np.clip(np.rint(mean_rgb + noise), 0, 255).astype(np.uint8)
    return out


class ReplaceModule(BaseModule):
    """Replace the target `region` using local SDXL Inpainting while preserving the background."""

    name = "REPLACE"
    signature = "REPLACE(image: Image, region: list, prompt: str) -> Image"
    description = (
        "Replace the content inside `region` with a different object described by `prompt` "
        "via local SDXL inpainting, leaving the rest of the image untouched."
    )
    required_args = ("image", "region", "prompt")
    optional_args = ("style",)
    coord_space_mode = "preserve_image"
    checks_image_region_space = True

    def __init__(self, model_id: str | None = None, num_candidates: int | None = None) -> None:
        self.model_id = model_id or settings.sdxl_model_id
        raw_k = settings.replace_num_candidates if num_candidates is None else num_candidates
        self.num_candidates = clamp_replace_candidates(raw_k)
        self.last_candidates: list[tuple[Image.Image, float | None, int]] = []
        self._inpaint_prep: tuple[tuple[int, int, str], tuple[Any, ...]] | None = None

    def get_candidates(self) -> list[Any]:
        """Return all ranked candidate images when multi-candidate generation ran."""
        return [item[0] for item in self.last_candidates] if len(self.last_candidates) > 1 else []

    @staticmethod
    def build_soft_mask(img: Image.Image, regions: list[Region]) -> tuple[np.ndarray, np.ndarray]:
        """Build `(hard_mask, smooth_mask)` via 3-stage morphological closing, dilation, and feathering."""
        raw = regions_to_mask(regions, img.size)
        if float(raw.max()) <= 0.0:
            return raw, raw
        binary = (raw > 0.5).astype(np.uint8)
        ys, xs = np.where(binary > 0)
        if not len(xs):
            return raw, raw

        bw = int(xs.max()) - int(xs.min())
        bh = int(ys.max()) - int(ys.min())
        k_close = min(21, max(5, int(max(bw, bh) * 0.08) | 1))
        core = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)),
        )

        k_dil = min(41, max(11, int(max(bw, bh) * 0.12) | 1))
        k_mid = max(5, (k_dil // 2) | 1)
        k_blur = min(31, max(11, int(max(bw, bh) * 0.15) | 1))

        hard_mask = cv2.dilate(
            core,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil)),
            iterations=1,
        ).astype(np.float32)
        mid_mask = cv2.dilate(
            core,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_mid, k_mid)),
            iterations=1,
        ).astype(np.float32)

        blurred = cv2.GaussianBlur(mid_mask, (k_blur, k_blur), 0) * hard_mask
        smooth_mask = np.clip(np.maximum(blurred, core.astype(np.float32)), 0.0, 1.0)
        return hard_mask, smooth_mask

    @staticmethod
    def _compute_context_crop(img: Image.Image, mask_2d: np.ndarray) -> tuple[int, int, int, int]:
        """Compute a square contextual crop (`CONTEXT_SCALE` x mask span, >= 256 px) clamped to image bounds."""
        w, h = img.size
        ys, xs = np.where(mask_2d > 0.5)
        if not len(xs):
            return 0, 0, w, h
        bx1, bx2 = int(xs.min()), int(xs.max())
        by1, by2 = int(ys.min()), int(ys.max())
        bw, bh = bx2 - bx1, by2 - by1
        side = max(256, int(max(bw, bh) * CONTEXT_SCALE))

        if side <= min(w, h):
            cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
            x1 = max(0, min(w - side, cx - side // 2))
            y1 = max(0, min(h - side, cy - side // 2))
            return x1, y1, x1 + side, y1 + side

        pad_x, pad_y = max(32, bw // 4), max(32, bh // 4)
        return max(0, bx1 - pad_x), max(0, by1 - pad_y), min(w, bx2 + pad_x), min(h, by2 + pad_y)

    def _load_diffusers(self) -> Any:
        if settings.device != "cuda":
            raise RuntimeError("REPLACE requires a CUDA GPU (run in Google Colab T4).")
        import torch
        from diffusers import AutoencoderKL, StableDiffusionXLInpaintPipeline

        kwargs: dict[str, Any] = {
            "torch_dtype": torch.float16,
            "variant": "fp16",
            "use_safetensors": True,
        }
        try:
            kwargs["vae"] = AutoencoderKL.from_pretrained(settings.sdxl_vae_id, torch_dtype=torch.float16)
        except Exception:
            pass

        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(self.model_id, **kwargs)
        if "vae" not in kwargs:
            pipe.upcast_vae()
        pipe.enable_model_cpu_offload()
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        elif hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()
        return pipe

    def _prepare_inpaint_context(
        self,
        img: Image.Image,
        hard_mask: np.ndarray,
        prompt: str,
        style: str | None = None,
    ) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray, int, int, str, str]:
        """Precompute candidate-invariant crop geometry, mask slice, target size, and style prompts."""
        crop_box = self._compute_context_crop(img, hard_mask)
        cx1, cy1, cx2, cy2 = crop_box
        cw, ch = cx2 - cx1, cy2 - cy1
        crop_rgb = np.asarray(img.convert("RGB").crop(crop_box))
        sub_mask_u8 = (hard_mask[cy1:cy2, cx1:cx2] > 0.5).astype(np.uint8) * 255
        if cw == ch:
            tw, th = TARGET_RES, TARGET_RES
        else:
            scale = float(TARGET_RES) / max(cw, ch)
            tw = max(512, (int(round(cw * scale)) // 8) * 8)
            th = max(512, (int(round(ch * scale)) // 8) * 8)

        style_norm = str(style or "auto").strip().lower()
        if style_norm == "auto":
            resolved_style = classify_image_style(img)
        elif style_norm in ("photo", "illustration"):
            resolved_style = style_norm
        else:
            raise ValueError(f"Unknown style in REPLACE: `{style}`. Use: auto, photo, or illustration.")
        pos_prompt, neg_prompt = _build_style_prompts(prompt, resolved_style)
        return crop_box, crop_rgb, sub_mask_u8, tw, th, pos_prompt, neg_prompt

    def _inpaint_diffusers(
        self,
        img: Image.Image,
        hard_mask: np.ndarray,
        prompt: str,
        seed: int = INPAINT_SEED,
    ) -> Image.Image:
        """Run seeded SDXL inpainting on the contextual crop (multiple-of-8 dims) and paste back."""
        if settings.device != "cuda":
            raise RuntimeError("REPLACE requires a CUDA GPU (run in Google Colab T4).")
        import torch

        pipe = model_manager.get("sdxl_inpaint", self._load_diffusers, heavy=True, self_offloaded=True)
        prep_key = (id(img), id(hard_mask), prompt)
        if self._inpaint_prep is not None and self._inpaint_prep[0] == prep_key:
            crop_box, crop_rgb, sub_mask_u8, tw, th, pos_prompt, neg_prompt = self._inpaint_prep[1]
        else:
            crop_box, crop_rgb, sub_mask_u8, tw, th, pos_prompt, neg_prompt = self._prepare_inpaint_context(
                img, hard_mask, prompt
            )
        cx1, cy1, cx2, cy2 = crop_box
        cw, ch = cx2 - cx1, cy2 - cy1

        init_rgb = _fill_masked_with_border_noise(crop_rgb, sub_mask_u8, seed)
        crop_img = Image.fromarray(init_rgb)
        crop_mask = Image.fromarray(sub_mask_u8, mode="L")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        generator = torch.Generator(device=settings.device).manual_seed(seed)
        with torch.inference_mode():
            out = pipe(
                prompt=pos_prompt,
                negative_prompt=neg_prompt,
                image=crop_img.resize((tw, th), Image.Resampling.LANCZOS),
                mask_image=crop_mask.resize((tw, th), Image.Resampling.NEAREST),
                width=tw,
                height=th,
                strength=INPAINT_STRENGTH,
                guidance_scale=GUIDANCE_SCALE,
                num_inference_steps=INPAINT_STEPS,
                generator=generator,
            ).images[0]

        canvas = img.convert("RGB").copy()
        canvas.paste(out.resize((cw, ch), Image.Resampling.LANCZOS), (cx1, cy1))
        del out, crop_img, crop_mask
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return canvas

    def _score_candidates_siglip(self, crops: list[Image.Image], prompt: str) -> list[float] | None:
        """Rank generated candidate crops against `prompt` reusing the already-resident SigLIP model."""
        if len(crops) <= 1:
            return None
        try:
            import torch
            from .spatial import SelectModule

            model, processor = model_manager.get(
                "siglip", SelectModule()._load_siglip, heavy=False
            )
            inputs = processor(
                text=[prompt],
                images=crops,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).to(settings.device)
            with torch.inference_mode():
                logits = model(**inputs).logits_per_image.squeeze(-1).cpu().tolist()
            if isinstance(logits, float):
                return [float(logits)]
            return [float(v) for v in logits]
        except Exception:
            return None

    def execute(self, args: dict[str, Any], state: dict[str, Any], target: str) -> Image.Image:
        img: Image.Image = args["image"]
        regions: list[Region] = args["region"]
        prompt = str(args["prompt"]).strip()
        style_override = args.get("style")
        self.last_candidates = []

        hard_mask, smooth_mask = self.build_soft_mask(img, regions)
        if float(hard_mask.max()) <= 0.0:
            return img

        orig_rgb = np.asarray(img.convert("RGB"))
        k = clamp_replace_candidates(self.num_candidates)

        prep = self._prepare_inpaint_context(img, hard_mask, prompt, style=style_override)
        crop_box = prep[0]
        self._inpaint_prep = ((id(img), id(hard_mask), prompt), prep)

        candidates: list[Image.Image] = []
        seeds: list[int] = []
        try:
            for idx in range(k):
                seed = INPAINT_SEED + idx
                generated = self._inpaint_diffusers(img, hard_mask, prompt, seed=seed)
                gen_rgb = np.asarray(generated.convert("RGB"))
                candidates.append(blend_images(gen_rgb, orig_rgb, smooth_mask))
                seeds.append(seed)
        finally:
            self._inpaint_prep = None

        if k == 1:
            self.last_candidates = [(candidates[0], None, seeds[0])]
            return candidates[0]

        crops = [cand.crop(crop_box) for cand in candidates]
        scores = self._score_candidates_siglip(crops, prompt)

        if scores is not None and len(scores) == len(candidates):
            ranked = sorted(
                zip(candidates, scores, seeds),
                key=lambda item: float(item[1]),
                reverse=True,
            )
        else:
            ranked = [(cand, None, sd) for cand, sd in zip(candidates, seeds)]

        self.last_candidates = ranked
        return ranked[0][0]

    def html(self, args: dict[str, Any], output: Any, state: dict[str, Any], target: str) -> str:
        _, smooth_mask = self.build_soft_mask(args["image"], args["region"])
        mask_img = Image.fromarray((smooth_mask * 255).astype(np.uint8))
        if len(self.last_candidates) > 1:
            cards = []
            for rank, (cand_img, score, seed) in enumerate(self.last_candidates, start=1):
                badge = f"#{rank} ★" if rank == 1 else f"#{rank}"
                score_txt = f" | siglip={score:.2f}" if score is not None else ""
                cards.append(
                    "<div style='display:inline-block;text-align:center;margin:2px 6px;'>"
                    f"<div style='font-size:11px;color:#334155;'><b>{html.escape(badge)}</b> "
                    f"(seed={seed}{html.escape(score_txt)})</div>"
                    f"{embed_image(cand_img, max_size=140)}</div>"
                )
            gallery = f"<div style='margin-top:4px;'>{''.join(cards)}</div>"
        else:
            gallery = format_val(output)
        return (
            f"<b style='color:#1d4ed8;'>{target}</b> = <b style='color:#b91c1c;'>REPLACE</b>("
            f"prompt={args['prompt']!r}, mask={format_val(mask_img, 100)}) &rarr; {gallery}"
        )
