# Modernized VisProg for Image Processing (`visprog_fpi`)

Modernized neuro-symbolic adaptation of **VisProg** (*Visual Programming: Compositional Visual Reasoning without Training*, Gupta & Kembhavi, CVPR 2023) developed for **Image Processing and Computer Vision I (FPI — 2026/2)**.

All perception, scene-text localization, visual QA, OCR, classical image processing, and generative inpainting modules execute **100% locally** on a Google Colab T4 GPU (15 GB VRAM), reserving the Gemini API exclusively for symbolic program planning.

---

## 1. Architecture & Execution Flow

```text
Instruction + Image
       │
       ▼
ProgramGenerator (src/engine.py + src/llm.py + src/prompts.py)
  ├─ Persistent disk cache (SHA-256 over prompt version, module signatures, and question)
  └─ Gemini API (symbolic planning only: 1 cold call / 0 on cache hit)
       │
       ▼  Typed DSL (Region / region=)
parse_program + validate_program (src/dsl.py, ast.parse)
  └─ Self-correction loop (up to 2 retries on syntax/scope/coordinate-space errors)
       │
       ▼
ProgramInterpreter (src/engine.py) ──► 100% Local on T4 GPU (0 perception API calls)
  ├─ ModelManager (src/models.py): lightweight GPU residents (~3.5 GB) + GPU<->RAM offload for Qwen/SDXL
  ├─ Vision & VLM: Grounding DINO Base, SAM 2.1 Base+, SigLIP-so400m, YOLOv8-Face, RapidOCR, Qwen2.5-VL-3B
  └─ Classical FPI & Diffusion: 15 OpenCV filters (incl. HSV recolor), COLORPOP, BGBLUR, TAG, CROP*, SDXL Inpainting
       │
       ▼
ExecutionResult (answer/image + stateless Visual Rationale HTML in src/vis.py)
```

---

## 2. Catalog of 20 Operators & Local Models (Colab T4, `fp16`)

| Category | Operator(s) | Technique / Default Checkpoint | Runtime | API Calls |
|---|---|---|---|:---:|
| **Planning** | `ProgramGenerator` | Gemini API (`gemini-4-hydrogen` + fallback + disk cache + optional RPM pacing) | API | **1** *(0 cached)* |
| **Logic / Control** | `EVAL`, `COUNT`, `RESULT` | Restricted AST evaluator (`safe_eval_expr` with arithmetic, logic, and safe `str` ops) | Local CPU | **0** |
| **Geometry** | `CROP`, `CROP_RIGHTOF`, `CROP_LEFTOF`, `CROP_ABOVE`, `CROP_BELOW` | Canonical VisProg centroid `(cx, cy)` + `1.15x` expansion | Local CPU | **0** |
| **Localization** | `LOC` | `IDEA-Research/grounding-dino-base` (`0.28/0.24`) + IoU NMS (`0.60`) + container suppression (plus `TOP`/`BOTTOM`/`LEFT`/`RIGHT`) | Local GPU | **0** |
| **Scene Text** | `LOC_TEXT` | `RapidOCR` (ONNX on CPU, 0 VRAM) with exact/fuzzy matching and proportional horizontal slicing | Local CPU | **0** |
| **Segmentation** | `SEG` | Grounded-SAM 2 (`DINO Base` -> `facebook/sam2.1-hiera-base-plus` + 4-connected pinhole fill) | Local GPU | **0** |
| **Selection** | `SELECT` | `google/siglip-so400m-patch14-384` (`query`) or geometric ordering (`left_to_right`, `right_to_left`, `top_to_bottom`, `bottom_to_top`, `largest`, `smallest`, `center`) | Local GPU | **0** |
| **Face Detection** | `FACEDET` | `YOLOv8-Face` (`arnabdhar/YOLOv8-Face-Detection`) -> shared `SAM 2.1` silhouette masks | Local GPU | **0** |
| **Visual QA / OCR** | `VQA`, `OCR` | `Qwen/Qwen2.5-VL-3B-Instruct` (`fp16`, `max_pixels=768*768`, greedy decoding, proportional OCR padding) | Local GPU | **0** |
| **Classical FPI** | `FILTER`, `COLORPOP`, `BGBLUR`, `TAG` | OpenCV / NumPy over `list[Region]` (15 filters in `FILTER` incl. HSV `'recolor'`, outward-only `BGBLUR` feathering, box-proportional `TAG`) | Local CPU | **0** |
| **Inpainting** | `REPLACE` | `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` (`strength=0.99`, `guidance=8.0`, 2-domain FPI style classifier + border-noise fill + `4` SigLIP-ranked candidates) + `fp16-fix` VAE + alpha blend | Local GPU | **0** |

---

## 3. Repository Structure

```text
visprog_fpi/
├── src/
│   ├── config.py        # Environment settings (.env), checkpoints, DINO thresholds, and candidate clamping
│   ├── dsl.py           # AST parser (`ast.parse`) and static validator (args, scope, coordinate spaces, EVAL)
│   ├── engine.py        # ProgramGenerator (SHA-256 disk cache), ProgramInterpreter, and ExecutionResult
│   ├── imaging.py       # Memory-safe RGB image loading with JPEG draft decode and configurable `--max-size` (1600px)
│   ├── llm.py           # Gemini API client with HTTP timeout, RPM pacing, daily-quota failover, and call counter
│   ├── metrics.py       # Strict scalar/image evaluation, Wilson CI, OR-groups, and chained-edit mask fidelity
│   ├── models.py        # ModelManager with lazy loading and mutual GPU <-> CPU High-RAM offloading
│   ├── prompts.py       # Unified English system prompt + 18 few-shot examples
│   ├── regions.py       # Unified `Region(box, label, score, mask)`, `np.rint` blending, and strict mask conversion
│   ├── vis.py           # Stateless HTML Visual Rationale and box-proportional `draw_boxes` (`textbbox`)
│   └── ops/             # BaseModule, logic, spatial, perception, text (LOC_TEXT), vlm, editing, generative
├── notebooks/
│   ├── colab_demo.ipynb      # Standalone T4 interactive playground (pick any image in `inputs/` or upload + prompt)
│   ├── colab.examples.ipynb  # Curated T4 showcase (25 examples across all categories) + interactive playground
│   └── colab_benchmark.ipynb # Full T4 benchmark validation & evaluation (72 cases) + candidate gallery
├── scripts/
│   ├── run_eval.py           # Benchmark runner (`--max-size`, `--planner-delay`, `--resume`, `--redo`, `--dry-run`, `--rescore`)
│   ├── run_example.py        # Single-image CLI entrypoint
│   └── verify_t4_gate.py     # T4 VRAM (< 14.5 GB) and GPU<->RAM swap smoke gate
├── eval/
│   ├── benchmark.json        # 72 cases (70 in_scope [38 scalar, 32 image] + 2 out_of_scope)
│   └── visprog_original.json # 6 original VisProg comparison cases
├── inputs/              # 36 benchmark images + `inputs/extra/` (17 extra images) + `inputs/visprog_original/` (3 classic VisProg)
└── tests/               # Offline CPU unit test suite (`conftest.py` + `test_*.py`, mocks only)
```

---

## 4. How to Run

### Google Colab (Primary Environment — T4 GPU, High-RAM)
1. Open one of the notebooks in Google Colab with a **T4 GPU** runtime (enable **High-RAM** if available):
   - [notebooks/colab_demo.ipynb](notebooks/colab_demo.ipynb) — standalone interactive demo (choose any image from `inputs/` or upload your own and type a prompt).
   - [notebooks/colab.examples.ipynb](notebooks/colab.examples.ipynb) — 25 curated examples + interactive playground.
   - [notebooks/colab_benchmark.ipynb](notebooks/colab_benchmark.ipynb) — full benchmark evaluation and interactive results viewer.
2. In **Secrets** (left sidebar), configure:
   - `GEMINI_API_KEY` *(required to synthesize new programs)*
   - `HF_TOKEN` *(optional — speeds up Hugging Face model downloads)*
3. Run the setup cells to clone `https://github.com/djaypeep/visprog_fpi.git`, install `requirements.txt`, and initialize the 20-operator engine.

### Offline Unit Tests & CLI Validation (Local CPU)
```bash
# 1. Offline unit test suite (no GPU, no API, no model downloads)
python -m pytest tests -v

# 2. Dry-run validation across benchmark datasets
python scripts/run_eval.py --benchmark eval/benchmark.json --dry-run
python scripts/run_eval.py --benchmark eval/visprog_original.json --dry-run

# 3. Single-image CLI example
python scripts/run_example.py --image inputs/dogrunningfield.jpg --question "Create a color pop of the dog"
```
