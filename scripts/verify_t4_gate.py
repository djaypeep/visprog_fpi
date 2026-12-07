"""Colab T4 VRAM, CPU-RAM swap, and zero-perception-API smoke gate for T4-T7."""

from pathlib import Path
import sys
import time
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.engine import ProgramGenerator, ProgramInterpreter
from src.imaging import load_input_image
from src.llm import get_api_calls, reset_api_calls
from src.models import model_manager
from src.ops import build_registry


def _mem_str() -> str:
    import torch

    vram_alloc = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    vram_peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    ram_txt = ""
    try:
        meminfo = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            k, v = line.split(":", 1)
            meminfo[k.strip()] = int(v.strip().split()[0]) / (1024 * 1024)
        total = meminfo.get("MemTotal", 0.0)
        avail = meminfo.get("MemAvailable", 0.0)
        ram_txt = f"RAM {total - avail:.2f}/{total:.2f} GB | "
    except Exception:
        pass
    return f"{ram_txt}VRAM alloc={vram_alloc:.2f} GB peak={vram_peak:.2f} GB"


def _load_img(rel_path: str) -> Image.Image:
    return load_input_image(PROJECT_ROOT / rel_path)


def main() -> int:
    import torch

    print(f"=== Colab T4 Gate | device={settings.device} ===")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    reg = build_registry(include_vision=True)
    if "REPLACE" in reg:
        reg["REPLACE"].num_candidates = 1
    interp = ProgramInterpreter(registry=reg)
    reset_api_calls()

    tests = [
        (
            "1. LOC + COUNT (Grounding DINO Base)",
            "inputs/coffeecups.jpg",
            "BOX0 = LOC(image=IMAGE, object='coffee cup')\nN0 = COUNT(region=BOX0)\nF = RESULT(var=N0)",
        ),
        (
            "2. SEG + SELECT SigLIP + TAG",
            "inputs/gempebbles.jpg",
            "SEG0 = SEG(image=IMAGE, object='gemstone')\n"
            "SEG1 = SELECT(region=SEG0, image=IMAGE, query='Tiger Eye gemstone', index=1)\n"
            "IMG0 = TAG(image=IMAGE, region=SEG1, label='Tiger Eye')\nF = RESULT(var=IMG0)",
        ),
        (
            "3. FACEDET (YOLO-Face) + FILTER",
            "inputs/astpcrew.jpg",
            "FACES0 = FACEDET(image=IMAGE)\nIMG0 = FILTER(image=IMAGE, filter='pixelate', region=FACES0)\nF = RESULT(var=IMG0)",
        ),
        (
            "4. OCR + VQA (Qwen2.5-VL-3B fp16 @ 768x768)",
            "inputs/gta4ad.jpg",
            "TXT0 = OCR(image=IMAGE, query='release date')\nF = RESULT(var=TXT0)",
        ),
        (
            "5. REPLACE (SDXL Inpainting -> offloads Qwen to CPU RAM)",
            "inputs/beer.jpg",
            "SEG0 = SEG(image=IMAGE, object='glass of beer')\n"
            "SEG1 = SELECT(region=SEG0, index=2, order='left_to_right')\n"
            "IMG0 = REPLACE(image=IMAGE, region=SEG1, prompt='a glass of red wine')\nF = RESULT(var=IMG0)",
        ),
        (
            "6. VQA post-SDXL (restores Qwen from CPU RAM -> CUDA)",
            "inputs/darkalley.jpg",
            "ANS0 = VQA(image=IMAGE, question='Is it day or night?')\nF = RESULT(var=ANS0)",
        ),
    ]

    for title, rel_img, prog in tests:
        img = _load_img(rel_img)
        t0 = time.perf_counter()
        res = interp.execute(prog, {"IMAGE": img}, inspect=False)
        elapsed = (time.perf_counter() - t0) * 1000.0
        out_desc = f"Image{res.final_output.size}" if isinstance(res.final_output, Image.Image) else repr(res.final_output)
        print(f"[PASS] {title}\n       out={out_desc} | {elapsed:.1f} ms | {_mem_str()}")

    api_after_ops = get_api_calls()
    print(f"\nPerception API calls across all 6 steps: {api_after_ops} (expected: 0)")
    assert api_after_ops == 0, f"Expected 0 perception API calls, got {api_after_ops}"

    if settings.gemini_api_key:
        gen = ProgramGenerator(registry=reg, use_cache=True)
        img_bar = _load_img("inputs/barblokes.jpg")
        q = "What color is the shirt of the man on the right?"
        r1 = interp.run_with_self_correction(gen, q, {"IMAGE": img_bar}, inspect=False)
        r2 = interp.run_with_self_correction(gen, q, {"IMAGE": img_bar}, inspect=False)
        print(
            f"[CACHE CHECK] Cold: out={r1.final_output!r} model={r1.planner_model} "
            f"api={r1.api_calls} perc_api={r1.perception_api_calls} cache_hit={r1.cache_hit}"
        )
        print(
            f"[CACHE CHECK] Warm: out={r2.final_output!r} model={r2.planner_model} "
            f"api={r2.api_calls} perc_api={r2.perception_api_calls} cache_hit={r2.cache_hit}"
        )
        assert r1.perception_api_calls == 0 and r2.api_calls == 0 and r2.cache_hit is True

    if torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"\nLoaded models: {model_manager.loaded_keys()} | Peak CUDA: {peak_gb:.2f} GB")
        assert peak_gb < 14.5, f"Peak VRAM {peak_gb:.2f} GB exceeded 14.5 GB T4 safety gate!"

    print("=== T4 GATE PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
