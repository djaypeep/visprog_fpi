"""100% local Visual Question Answering (VQA) and OCR via Qwen2.5-VL (0 API calls)."""

from typing import Any
from PIL import Image
from ..config import settings
from ..models import model_manager
from ..regions import Region
from .base import BaseModule


def _load_qwen_vl() -> tuple[Any, Any]:
    """Load local Qwen2.5-VL-3B-Instruct and its processor (fp16 on CUDA, fp32 on CPU)."""
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    dtype = torch.float16 if settings.device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(
        settings.vlm_model_id,
        min_pixels=256 * 28 * 28,
        max_pixels=settings.vlm_max_pixels,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        settings.vlm_model_id,
        torch_dtype=dtype,
    ).to(settings.device)
    model.eval()
    return model, processor


def run_local_vlm(img: Image.Image, prompt: str, max_new_tokens: int = 32) -> str:
    """Run deterministic greedy inference on local Qwen2.5-VL (zero external API calls)."""
    import torch

    model, processor = model_manager.get("qwen_vl", _load_qwen_vl, heavy=True, self_offloaded=False)
    rgb = img.convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": rgb},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text_input], images=[rgb], padding=True, return_tensors="pt")
    target_device = next(model.parameters()).device
    inputs = {k: v.to(target_device) if hasattr(v, "to") else v for k, v in inputs.items()}

    with torch.inference_mode():
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            top_k=None,
            top_p=None,
        )
    in_len = inputs["input_ids"].shape[1]
    decoded = processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)[0]
    return " ".join(decoded.split())


class VqaModule(BaseModule):
    name = "VQA"
    signature = "VQA(image: Image, question: str) -> str"
    description = "Answer a short visual question about `image` using local Qwen2.5-VL."
    required_args = ("image", "question")

    def execute(self, args: dict[str, Any], state: dict[str, Any], target: str) -> str:
        img: Image.Image = args["image"]
        question = str(args["question"])
        prompt = (
            "Answer concisely in 1 to 3 words using the simplest common name, "
            "unless the question explicitly asks for a specific type, brand, or species "
            f"(no full sentences, no extra explanation): {question}"
        )
        return run_local_vlm(img, prompt, max_new_tokens=32)


class OcrModule(BaseModule):
    """Extract visible text from an image or cropped Region list using local Qwen2.5-VL."""

    name = "OCR"
    signature = "OCR(image: Image, region: list = None, query: str = None) -> str"
    description = (
        "Read visible text in `image` (or cropped to `region`). "
        "If `query` is provided, extract only the requested value or phrase."
    )
    required_args = ("image",)
    optional_args = ("region", "query")
    checks_image_region_space = True

    def execute(self, args: dict[str, Any], state: dict[str, Any], target: str) -> str:
        img: Image.Image = args["image"]
        regions = args.get("region")
        if isinstance(regions, list) and regions:
            w, h = img.size
            boxes: list[tuple[int, int, int, int]] = []
            for item in regions:
                if not isinstance(item, Region):
                    raise TypeError(f"OCR expects list[Region], got {type(item).__name__}.")
                boxes.append(item.box)
            bx1 = min(b[0] for b in boxes)
            by1 = min(b[1] for b in boxes)
            bx2 = max(b[2] for b in boxes)
            by2 = max(b[3] for b in boxes)
            pad_x = max(8, int(round((bx2 - bx1) * 0.06)))
            pad_y = max(8, int(round((by2 - by1) * 0.06)))
            ux1 = max(0, bx1 - pad_x)
            uy1 = max(0, by1 - pad_y)
            ux2 = min(w, bx2 + pad_x)
            uy2 = min(h, by2 + pad_y)
            if ux2 > ux1 and uy2 > uy1:
                img = img.crop((ux1, uy1, ux2, uy2))

        query = str(args.get("query") or "").strip()
        if query:
            prompt = (
                f"Read the visible text in this image and transcribe ONLY the complete text matching: '{query}'. "
                "Include every word of the requested name, title, or value verbatim on a single line "
                "(do not shorten or omit words, no unrelated surrounding lines, no explanation). "
                "If the requested text is not visible, reply with an empty string and never repeat the query itself."
            )
        else:
            prompt = (
                "Transcribe ONLY the main visible text in this image on a single line. "
                "If there is no text, reply with empty string."
            )

        return run_local_vlm(img, prompt, max_new_tokens=48)
