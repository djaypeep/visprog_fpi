"""Operator registry builder for all VisProg DSL modules."""

from .base import BaseModule
from .editing import BgBlurModule, ColorpopModule, FilterModule, TagModule
from .generative import ReplaceModule
from .logic import CountModule, EvalModule, ResultModule
from .perception import FaceDetModule, LocModule, SegModule
from .spatial import CropModule, SelectModule
from .text import LocTextModule
from .vlm import OcrModule, VqaModule


def build_registry(include_vision: bool = True) -> dict[str, BaseModule]:
    """Create the dictionary of available DSL operators."""
    mods: list[BaseModule] = [
        EvalModule(),
        ResultModule(),
        CountModule(),
        CropModule("CROP", "full"),
        CropModule("CROP_RIGHTOF", "rightof"),
        CropModule("CROP_LEFTOF", "leftof"),
        CropModule("CROP_ABOVE", "above"),
        CropModule("CROP_BELOW", "below"),
        SelectModule(),
        FilterModule(),
        ColorpopModule(),
        BgBlurModule(),
        TagModule(),
        ReplaceModule(),
    ]
    if include_vision:
        loc = LocModule()
        mods.extend([loc, LocTextModule(), VqaModule(), OcrModule(), SegModule(loc_module=loc), FaceDetModule()])
    return {m.name: m for m in mods}


def describe_modules(registry: dict[str, BaseModule]) -> str:
    return "\n".join(f"- `{m.signature}`: {m.description}" for m in registry.values())
