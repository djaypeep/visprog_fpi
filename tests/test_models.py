"""Unit tests for ModelManager lazy loading and heavy GPU<->CPU RAM offloading."""

from src.config import settings
from src.models import ModelManager


class _FakeTorchModel:
    def __init__(self, name: str) -> None:
        self.name = name
        self.moves: list[str] = []

    def to(self, device: str):
        self.moves.append(device)
        return self


def test_model_manager_heavy_ram_offload_and_lightweight_residency() -> None:
    mgr = ModelManager()
    light = _FakeTorchModel("dino")
    qwen = _FakeTorchModel("qwen")
    sdxl = _FakeTorchModel("sdxl")
    loads = {"dino": 0, "qwen": 0, "sdxl": 0}

    def load_dino():
        loads["dino"] += 1
        return (light, "proc")

    def load_qwen():
        loads["qwen"] += 1
        return (qwen, "qwen_proc")

    def load_sdxl():
        loads["sdxl"] += 1
        return sdxl

    # Light model stays resident across heavy switches
    assert mgr.get("grounding_dino", load_dino, heavy=False)[0] is light
    assert mgr.get("qwen_vl", load_qwen, heavy=True, self_offloaded=False)[0] is qwen
    assert mgr.is_on_cpu("qwen_vl") is False

    # Activating SDXL offloads Qwen to CPU RAM without touching lightweight DINO
    assert mgr.get("sdxl_inpaint", load_sdxl, heavy=True, self_offloaded=True) is sdxl
    assert qwen.moves == ["cpu"]
    assert light.moves == []
    assert mgr.is_on_cpu("qwen_vl") is True

    # Re-activating Qwen restores it to active device without re-running loader from disk
    assert mgr.get("qwen_vl", load_qwen, heavy=True, self_offloaded=False)[0] is qwen
    assert qwen.moves == ["cpu", settings.device]
    assert sdxl.moves == []  # self_offloaded pipe hooks remain untouched
    assert mgr.is_on_cpu("qwen_vl") is False
    assert loads == {"dino": 1, "qwen": 1, "sdxl": 1}

    mgr.release("sdxl_inpaint")
    assert "sdxl_inpaint" not in mgr.loaded_keys()
    mgr.clear()
    assert mgr.loaded_keys() == []
