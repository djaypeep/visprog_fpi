"""Centralized lazy model registry and GPU<->CPU RAM lifecycle manager for Colab T4."""

import gc
from typing import Any, Callable
from .config import settings


def _empty_cuda_cache() -> None:
    """Release unused cached CUDA memory if PyTorch CUDA is available."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _extract_movable(entry: Any) -> Any:
    """Return the torch/diffusers object supporting `.to(...)` from a cached entry."""
    if hasattr(entry, "to"):
        return entry
    if isinstance(entry, tuple):
        for item in entry:
            if hasattr(item, "to"):
                return item
    return None


class ModelManager:
    """Loads local vision/VLM/diffusion models lazily with mutual GPU<->CPU RAM offloading.

    - Lightweight perception models (`grounding_dino`, `sam2`, `siglip`, `yolo_face`) remain
      resident on GPU (~3.3 GB combined).
    - Heavy models (`qwen_vl`, `sdxl_inpaint`) mutually offload inactive peers to CPU High-RAM
      via `.to("cpu")` instead of deleting weights and reloading from disk.
    """

    def __init__(self) -> None:
        self._entries: dict[str, Any] = {}
        self._heavy_keys: set[str] = set()
        self._self_offloaded: set[str] = set()
        self._on_cpu: set[str] = set()

    def loaded_keys(self) -> list[str]:
        """Return sorted keys of all currently cached models."""
        return sorted(self._entries.keys())

    def is_on_cpu(self, key: str) -> bool:
        """Return True if the model under `key` is currently offloaded to CPU RAM."""
        return key in self._on_cpu

    def offload_to_cpu(self, key: str) -> None:
        """Move a non-self-offloaded model to CPU RAM and flush CUDA cache."""
        entry = self._entries.get(key)
        if entry is None or key in self._on_cpu:
            return
        if key not in self._self_offloaded:
            movable = _extract_movable(entry)
            if movable is not None:
                movable.to("cpu")
            self._on_cpu.add(key)
        gc.collect()
        _empty_cuda_cache()

    def get(
        self,
        key: str,
        loader: Callable[[], Any],
        *,
        heavy: bool = False,
        self_offloaded: bool = False,
    ) -> Any:
        """Fetch or lazily load a model, mutually offloading peer `heavy` models to CPU RAM.

        Models with `self_offloaded=True` (e.g. `diffusers` pipelines using
        `enable_model_cpu_offload()`) manage their own hooks and are never moved via `.to(...)`.
        """
        if heavy:
            for other in list(self._heavy_keys):
                if other != key and other in self._entries and other not in self._on_cpu:
                    self.offload_to_cpu(other)
            _empty_cuda_cache()

        if key not in self._entries:
            self._entries[key] = loader()
            if heavy:
                self._heavy_keys.add(key)
            if self_offloaded:
                self._self_offloaded.add(key)
            self._on_cpu.discard(key)
        elif key in self._on_cpu and key not in self._self_offloaded:
            movable = _extract_movable(self._entries[key])
            if movable is not None:
                movable.to(settings.device)
            self._on_cpu.discard(key)

        return self._entries[key]

    def release(self, key: str) -> None:
        """Evict a single model entry and reclaim Python/CUDA memory."""
        self._entries.pop(key, None)
        self._heavy_keys.discard(key)
        self._self_offloaded.discard(key)
        self._on_cpu.discard(key)
        gc.collect()
        _empty_cuda_cache()

    def clear(self) -> None:
        """Evict all cached models and reclaim Python/CUDA memory."""
        self._entries.clear()
        self._heavy_keys.clear()
        self._self_offloaded.clear()
        self._on_cpu.clear()
        gc.collect()
        _empty_cuda_cache()


model_manager = ModelManager()
