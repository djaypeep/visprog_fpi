"""Centralized system settings loaded from environment variables (.env)."""

from dataclasses import dataclass, field
import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

DEFAULT_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
)
MAX_REPLACE_CANDIDATES = 4


def clamp_replace_candidates(value: int) -> int:
    """Clamp the REPLACE candidate count to `[1, MAX_REPLACE_CANDIDATES]`."""
    return max(1, min(MAX_REPLACE_CANDIDATES, int(value)))


def _resolve_device(requested: str) -> str:
    if requested and requested.lower() != "auto":
        return requested.lower()
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


@dataclass(frozen=True)
class Settings:
    """Environment configuration, Gemini planner keys, local model checkpoints, and device."""

    gemini_api_key: str
    gemini_model: str
    fallback_models: tuple[str, ...] = field(default=DEFAULT_FALLBACK_MODELS)
    device: str = "cpu"
    program_cache_path: str = "outputs/program_cache.json"
    dino_model_id: str = "IDEA-Research/grounding-dino-base"
    dino_box_threshold: float = 0.28
    dino_text_threshold: float = 0.24
    dino_nms_threshold: float = 0.60
    sam_model_id: str = "facebook/sam2.1-hiera-base-plus"
    select_model_id: str = "google/siglip-so400m-patch14-384"
    face_model_repo: str = "arnabdhar/YOLOv8-Face-Detection"
    face_model_file: str = "model.pt"
    vlm_model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    vlm_max_pixels: int = 768 * 768
    sdxl_model_id: str = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
    sdxl_vae_id: str = "madebyollin/sdxl-vae-fp16-fix"
    replace_num_candidates: int = 4
    planner_min_interval_s: float = 0.0
    max_image_side: int = 1600

    @classmethod
    def from_env(cls) -> "Settings":
        primary = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip()
        fallbacks = (primary,) + tuple(m for m in DEFAULT_FALLBACK_MODELS if m != primary)
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=primary,
            fallback_models=fallbacks,
            device=_resolve_device(os.getenv("VISPROG_DEVICE", "auto")),
            program_cache_path=os.getenv("VISPROG_PROGRAM_CACHE", "outputs/program_cache.json").strip(),
            dino_model_id=os.getenv("VISPROG_DINO_MODEL", "IDEA-Research/grounding-dino-base").strip(),
            dino_box_threshold=float(os.getenv("VISPROG_DINO_BOX_THRESHOLD", "0.28")),
            dino_text_threshold=float(os.getenv("VISPROG_DINO_TEXT_THRESHOLD", "0.24")),
            dino_nms_threshold=float(os.getenv("VISPROG_DINO_NMS_THRESHOLD", "0.60")),
            sam_model_id=os.getenv("VISPROG_SAM_MODEL", "facebook/sam2.1-hiera-base-plus").strip(),
            select_model_id=os.getenv("VISPROG_SELECT_MODEL", "google/siglip-so400m-patch14-384").strip(),
            face_model_repo=os.getenv("VISPROG_FACE_REPO", "arnabdhar/YOLOv8-Face-Detection").strip(),
            face_model_file=os.getenv("VISPROG_FACE_FILE", "model.pt").strip(),
            vlm_model_id=os.getenv("VISPROG_VLM_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct").strip(),
            vlm_max_pixels=int(os.getenv("VISPROG_VLM_MAX_PIXELS", str(768 * 768))),
            sdxl_model_id=os.getenv(
                "VISPROG_SDXL_MODEL", "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
            ).strip(),
            sdxl_vae_id=os.getenv("VISPROG_SDXL_VAE", "madebyollin/sdxl-vae-fp16-fix").strip(),
            replace_num_candidates=clamp_replace_candidates(
                int(os.getenv("VISPROG_REPLACE_CANDIDATES", str(MAX_REPLACE_CANDIDATES)))
            ),
            planner_min_interval_s=float(os.getenv("VISPROG_PLANNER_MIN_INTERVAL_S", "0.0")),
            max_image_side=int(os.getenv("VISPROG_MAX_IMAGE_SIDE", "1600")),
        )


settings = Settings.from_env()
