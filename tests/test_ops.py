"""Unit tests for Region, spatial ops, local YOLO-Face, local VLM, FPI editing, and SDXL REPLACE."""

from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest

from src.engine import ProgramInterpreter
from src.imaging import load_input_image
from src.llm import get_api_calls, reset_api_calls
from src.metrics import EvalCase, evaluate_execution
from src.ops import build_registry
from src.ops.editing import BgBlurModule, _odd_kernel
import src.ops.generative as gen_mod
from src.ops.generative import classify_image_style
import src.ops.perception as perc_mod
from src.ops.perception import FaceDetModule, LocModule, _fill_small_mask_holes
from src.ops.spatial import apply_nms, suppress_container_boxes
import src.ops.text as text_mod
from src.ops.text import LocTextModule
import src.ops.vlm as vlm_mod
from src.regions import Region, regions_to_mask
from src.vis import draw_boxes


def test_region_equality_and_to_mask() -> None:
    m = np.zeros((20, 30), dtype=np.float32)
    m[5:15, 5:20] = 1.0
    r1 = Region(box=(5, 5, 20, 15), label="cat", score=0.9, mask=m)
    r2 = Region(box=(5, 5, 20, 15), label="cat", score=0.9, mask=m.copy())
    assert r1 == r2

    combined = regions_to_mask([r1], (30, 20))
    assert float(combined[10, 10]) == 1.0
    assert float(combined[0, 0]) == 0.0

    box_only = regions_to_mask([Region(box=(2, 2, 10, 10), label="box")], (30, 20))
    assert float(box_only[5, 5]) == 1.0
    assert float(box_only[18, 25]) == 0.0


def test_apply_nms_preserves_scores() -> None:
    boxes = [[154, 234, 326, 362], [116, 234, 326, 362], [317, 202, 664, 378]]
    scores = [0.75, 0.55, 0.85]
    kept = apply_nms(boxes, scores, iou_threshold=0.5)
    assert len(kept) == 2
    assert ([317, 202, 664, 378], 0.85) in kept
    assert ([154, 234, 326, 362], 0.75) in kept


def test_crop_regions_count_and_stateless_html() -> None:
    img = Image.new("RGB", (100, 80), color=(20, 40, 60))
    reg = build_registry(include_vision=False)
    reg["LOC"] = LocModule()

    interp = ProgramInterpreter(registry=reg)
    prog = """
    BOX0 = LOC(image=IMAGE, object='LEFT')
    C0 = COUNT(region=BOX0)
    IMG0 = CROP(image=IMAGE, region=BOX0)
    IMG1 = CROP_RIGHTOF(image=IMAGE, region=BOX0)
    FINAL = RESULT(var=C0)
    """
    res = interp.execute(prog, {"IMAGE": img}, inspect=True)
    assert res.final_output == 1
    assert res.state["IMG0"].size == (50, 80)
    assert res.state["IMG1"].size == (75, 80)
    assert not any(k.startswith("__") for k in res.state)
    assert "Visual Rationale" in res.html_trace


def test_canonical_visprog_centroid_crops_and_expansion() -> None:
    reg = build_registry(include_vision=False)
    img = Image.new("RGB", (200, 100), color=(20, 40, 60))
    regions = [Region(box=(20, 10, 100, 90), label="obj")]  # centroid cx=60, cy=50

    assert reg["CROP_RIGHTOF"].execute({"image": img, "region": regions}, {}, "C1").size == (140, 100)
    assert reg["CROP_LEFTOF"].execute({"image": img, "region": regions}, {}, "C2").size == (60, 100)
    assert reg["CROP_ABOVE"].execute({"image": img, "region": regions}, {}, "C3").size == (200, 50)
    assert reg["CROP_BELOW"].execute({"image": img, "region": regions}, {}, "C4").size == (200, 50)
    assert reg["CROP"].execute({"image": img, "region": regions}, {}, "C5").size == (92, 92)
    assert reg["COUNT"].execute({"region": regions}, {}, "N0") == 1


def test_filter_colorpop_bgblur_and_tag() -> None:
    arr = np.zeros((60, 80, 3), dtype=np.uint8)
    arr[:, :] = [220, 30, 30]
    arr[15:45, 25:55] = [20, 60, 230]
    img = Image.fromarray(arr)

    mask = np.zeros((60, 80), dtype=np.float32)
    mask[15:45, 25:55] = 1.0
    seg_regions = [Region(box=(25, 15, 55, 45), label="obj", score=0.95, mask=mask)]

    reg = build_registry(include_vision=False)
    interp = ProgramInterpreter(registry=reg)

    for fname in ("gray", "canny", "sobel", "emboss", "equalize", "sepia", "warm", "cool", "cartoon", "pixelate"):
        res_f = interp.execute(
            f"IMG0 = FILTER(image=IMAGE, filter='{fname}', region=SEG0)\nF = RESULT(var=IMG0)",
            {"IMAGE": img, "SEG0": seg_regions},
            inspect=False,
        )
        out_f = np.asarray(res_f.final_output)
        assert out_f.shape == (60, 80, 3)
        assert tuple(out_f[2, 2]) == (220, 30, 30)

    res_cp = interp.execute(
        "IMG0 = COLORPOP(image=IMAGE, region=SEG0)\nF = RESULT(var=IMG0)",
        {"IMAGE": img, "SEG0": seg_regions},
        inspect=True,
    )
    out_cp = np.asarray(res_cp.final_output)
    assert out_cp[2, 2, 0] == out_cp[2, 2, 1] == out_cp[2, 2, 2]
    assert out_cp[30, 40, 2] > out_cp[30, 40, 0]

    res_bg = interp.execute(
        "IMG0 = BGBLUR(image=IMAGE, region=SEG0)\nF = RESULT(var=IMG0)",
        {"IMAGE": img, "SEG0": seg_regions},
        inspect=False,
    )
    assert tuple(np.asarray(res_bg.final_output)[30, 40]) == (20, 60, 230)

    res_tag = interp.execute(
        "IMG0 = TAG(image=IMAGE, region=SEG0, label='box')\nF = RESULT(var=IMG0)",
        {"IMAGE": img, "SEG0": seg_regions},
        inspect=False,
    )
    assert not np.array_equal(np.asarray(res_tag.final_output), arr)


def test_select_ordinal_semantic_and_replace_preserves_background(monkeypatch) -> None:
    arr = np.zeros((80, 120, 3), dtype=np.uint8)
    arr[:, :] = [30, 80, 140]
    img = Image.fromarray(arr)

    m1 = np.zeros((80, 120), dtype=np.float32)
    m1[20:60, 10:35] = 1.0
    m2 = np.zeros((80, 120), dtype=np.float32)
    m2[20:60, 45:75] = 1.0
    m3 = np.zeros((80, 120), dtype=np.float32)
    m3[15:65, 85:115] = 1.0

    regions = [
        Region(box=(45, 20, 75, 60), label="glass", mask=m2),
        Region(box=(85, 15, 115, 65), label="glass", mask=m3),
        Region(box=(10, 20, 35, 60), label="glass", mask=m1),
    ]

    reg = build_registry(include_vision=False)
    reg["REPLACE"].num_candidates = 1
    monkeypatch.setattr(
        reg["REPLACE"],
        "_inpaint_diffusers",
        lambda src_img, hard_mask, prompt, seed=42: Image.new("RGB", src_img.size, color=(240, 20, 20)),
    )

    interp = ProgramInterpreter(registry=reg)
    prog = """
    SEG1 = SELECT(region=SEG0, index=2, order='left_to_right')
    IMG0 = REPLACE(image=IMAGE, region=SEG1, prompt='a glass of wine')
    F = RESULT(var=IMG0)
    """
    res = interp.execute(prog, {"IMAGE": img, "SEG0": regions}, inspect=True)
    assert res.state["SEG1"][0].box == (45, 20, 75, 60)
    assert not any(k.startswith("__") for k in res.state)

    out = np.asarray(res.final_output)
    assert out[40, 60, 0] > 200
    assert tuple(out[40, 22]) == (30, 80, 140)
    assert tuple(out[5, 5]) == (30, 80, 140)
    assert "REPLACE" in res.html_trace
    assert "array([" not in res.html_trace

    seen_queries: list[str] = []
    monkeypatch.setattr(
        reg["SELECT"],
        "_rank_by_query",
        lambda src_img, cand, q: (seen_queries.append(q), [cand[1], cand[0], cand[2]])[1],
    )
    sel_q = reg["SELECT"].execute({"region": regions, "image": img, "query": "large glass", "index": 1}, {}, "S")
    assert seen_queries == ["large glass"]
    assert sel_q == [regions[1]]


def test_replace_requires_cuda_on_cpu(monkeypatch) -> None:
    monkeypatch.setattr(gen_mod, "settings", replace(gen_mod.settings, device="cpu"))
    reg = build_registry(include_vision=False)
    img = Image.new("RGB", (64, 64), color=(50, 50, 50))
    r = [Region(box=(10, 10, 40, 40), label="obj")]
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        reg["REPLACE"].execute({"image": img, "region": r, "prompt": "a red apple"}, {}, "IMG0")


def test_facedet_yolo_region_contract(monkeypatch) -> None:
    class _FakeTensor:
        def __init__(self, data):
            self._data = data

        def cpu(self):
            return self

        def tolist(self):
            return self._data

    class _FakeBoxes:
        xyxy = _FakeTensor([[10.2, 20.4, 50.6, 60.8], [120.0, 15.0, 220.0, 95.0]])
        conf = _FakeTensor([0.72, 0.94])

        def __len__(self):
            return 2

    class _FakeYolo:
        def predict(self, source, conf, device, verbose):
            return [SimpleNamespace(boxes=_FakeBoxes())]

    monkeypatch.setattr(perc_mod.model_manager, "get", lambda key, loader, heavy=False: _FakeYolo())
    img = Image.new("RGB", (200, 100), color=(10, 20, 30))
    faces = FaceDetModule().execute({"image": img}, {}, "F0")
    assert len(faces) == 2
    assert faces[0].label == "face"
    assert faces[0].score == pytest.approx(0.94)
    assert faces[0].box == (120, 15, 200, 95)  # clipped to width=200
    assert faces[1].score == pytest.approx(0.72)
    assert faces[1].box == (10, 20, 51, 61)


def test_facedet_sam2_mask_restricts_filter_to_silhouette(monkeypatch) -> None:
    import torch

    class _FakeTensor:
        def __init__(self, data):
            self._data = data

        def cpu(self):
            return self

        def tolist(self):
            return self._data

    class _FakeBoxes:
        xyxy = _FakeTensor([[10.0, 10.0, 50.0, 50.0]])
        conf = _FakeTensor([0.95])

        def __len__(self):
            return 1

    class _FakeYolo:
        def predict(self, source, conf, device, verbose):
            return [SimpleNamespace(boxes=_FakeBoxes())]

    class _FakeInputs(dict):
        def to(self, device):
            return self

    class _FakeSamProcessor:
        def __call__(self, images, input_boxes, return_tensors):
            return _FakeInputs(original_sizes=[(60, 60)])

        def post_process_masks(self, pred_masks, original_sizes):
            silhouette = np.zeros((1, 1, 60, 60), dtype=np.float32)
            silhouette[0, 0, 20:40, 20:40] = 1.0
            return [torch.from_numpy(silhouette)]

    class _FakeSamModel:
        def __call__(self, **kwargs):
            return SimpleNamespace(pred_masks=torch.zeros((1, 1, 60, 60)))

    def fake_get(key, loader, heavy=False):
        if key == "yolo_face":
            return _FakeYolo()
        if key == "sam2":
            return _FakeSamModel(), _FakeSamProcessor()
        raise AssertionError(f"Unexpected model key: {key}")

    monkeypatch.setattr(perc_mod.model_manager, "get", fake_get)
    img = Image.new("RGB", (60, 60), color=(40, 80, 120))
    faces = FaceDetModule().execute({"image": img}, {}, "FACES0")
    assert len(faces) == 1
    assert faces[0].box == (10, 10, 50, 50)
    assert faces[0].mask is not None

    out = build_registry(include_vision=False)["FILTER"].execute(
        {"image": img, "filter": "invert", "region": faces},
        {},
        "IMG0",
    )
    assert out.getpixel((25, 25)) == (215, 175, 135)  # inside face silhouette -> inverted
    assert out.getpixel((12, 12)) == (40, 80, 120)    # inside box corner, outside mask -> untouched


def test_local_vlm_vqa_and_ocr_make_zero_api_calls(monkeypatch) -> None:
    calls: list[tuple[tuple[int, int], str]] = []

    def fake_vlm(src_img: Image.Image, prompt: str, max_new_tokens: int = 32) -> str:
        calls.append((src_img.size, prompt))
        if "release date" in prompt:
            return "OCTOBER 29, 2009"
        return "night"

    monkeypatch.setattr(vlm_mod, "run_local_vlm", fake_vlm)
    reset_api_calls()

    img = Image.new("RGB", (200, 100), color=(20, 20, 20))
    reg = build_registry(include_vision=True)
    interp = ProgramInterpreter(registry=reg)

    res_vqa = interp.execute(
        "A0 = VQA(image=IMAGE, question='Day or night?')\nF = RESULT(var=A0)",
        {"IMAGE": img},
        inspect=False,
    )
    assert res_vqa.final_output == "night"
    assert "simplest common name" in calls[0][1]
    assert "unless" in calls[0][1]

    res_ocr = interp.execute(
        "T0 = OCR(image=IMAGE, region=R0, query='release date')\nF = RESULT(var=T0)",
        {"IMAGE": img, "R0": [Region(box=(20, 20, 80, 60), label="sign")]},
        inspect=False,
    )
    assert res_ocr.final_output == "OCTOBER 29, 2009"
    assert calls[1][0] == (76, 56)  # 60+16 by 40+16 with 8px min padding
    assert "verbatim" in calls[1][1]
    assert "never repeat the query" in calls[1][1]
    assert get_api_calls() == 0

    # Larger box gets proportional 6% padding on width
    big_img = Image.new("RGB", (600, 300), color=(20, 20, 20))
    interp.execute(
        "T1 = OCR(image=IMAGE, region=R1, query='title')\nF = RESULT(var=T1)",
        {"IMAGE": big_img, "R1": [Region(box=(100, 100, 400, 200), label="sign")]},
        inspect=False,
    )
    assert calls[2][0] == (336, 116)  # bw=300 -> pad_x=18 (*2=36); bh=100 -> pad_y=8 (*2=16)


def test_regions_to_mask_rejects_mismatched_shape() -> None:
    wrong_mask = np.ones((20, 20), dtype=np.float32)
    with pytest.raises(ValueError, match="does not match target image size"):
        regions_to_mask([Region(box=(0, 0, 10, 10), mask=wrong_mask)], (100, 80))


def test_suppress_container_boxes() -> None:
    outer = ([0, 0, 200, 200], 0.90)
    child1 = ([10, 10, 80, 80], 0.85)
    child2 = ([100, 100, 180, 180], 0.80)
    kept = suppress_container_boxes([outer, child1, child2])
    assert kept == [child1, child2]

    # Single nested box (1-in-1) is preserved
    kept_pair = suppress_container_boxes([outer, child1])
    assert kept_pair == [outer, child1]


def test_loc_text_exact_substring_fuzzy_and_v2_adapter(monkeypatch) -> None:
    # 1. rapidocr_onnxruntime tuple format: ([poly, text, score], elapse)
    def fake_rapid_v1(arr):
        return (
            [
                ([[10, 20], [310, 20], [310, 50], [10, 50]], "CHILAQUILES BURRITO REGULAR 11.92", 0.96),
                ([[10, 70], [210, 70], [210, 100], [10, 100]], "CHILAQUILES REGULAR 11.92", 0.94),
                ([[10, 120], [160, 120], [160, 150], [10, 150]], "QUESADILLAS", 0.92),
            ],
            [0.1],
        )

    monkeypatch.setattr(text_mod.model_manager, "get", lambda key, loader, heavy=False: fake_rapid_v1)
    img = Image.new("RGB", (400, 200), color=(0, 0, 0))
    mod = LocTextModule()

    # Exact substring match slices horizontally proportionally to the matched span
    hits = mod.execute({"image": img, "text": "CHILAQUILES BURRITO"}, {}, "B0")
    assert len(hits) == 1
    assert hits[0].label == "CHILAQUILES BURRITO"
    assert hits[0].box[0] == 10
    assert 160 <= hits[0].box[2] <= 200  # ~19/33 of 300px line width

    # Fuzzy fallback handles minor OCR typo (1-char substitution, not an exact substring)
    fuzzy = mod.execute({"image": img, "text": "QUESAD1LLAS"}, {}, "B1")
    assert len(fuzzy) == 1
    assert fuzzy[0].box == (10, 120, 160, 150)

    # 2. rapidocr v2 object format (.boxes, .txts, .scores)
    def fake_rapid_v2(arr):
        return SimpleNamespace(
            boxes=[[[50, 10], [150, 10], [150, 40], [50, 40]]],
            txts=["CONFIDENTIAL"],
            scores=[0.99],
        )

    monkeypatch.setattr(text_mod.model_manager, "get", lambda key, loader, heavy=False: fake_rapid_v2)
    hits_v2 = mod.execute({"image": img, "text": "confidential"}, {}, "B2")
    assert len(hits_v2) == 1
    assert hits_v2[0].box == (50, 10, 150, 40)


def test_replace_fpi_style_prompts_and_strength(monkeypatch) -> None:
    import cv2
    import torch

    # 1. Verify 2-domain pure-FPI style classification on synthetic domains
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:300, 0:300]
    photo_arr = np.zeros((300, 300, 3), dtype=np.float32)
    photo_arr[:, :, 0] = 90 + 50 * np.sin(xx / 70.0) + rng.normal(0, 5, (300, 300))
    photo_arr[:, :, 1] = 110 + 40 * np.cos(yy / 60.0) + rng.normal(0, 5, (300, 300))
    photo_arr[:, :, 2] = 130 + 30 * np.sin((xx + yy) / 80.0) + rng.normal(0, 5, (300, 300))
    photo_arr = cv2.GaussianBlur(np.clip(photo_arr, 0, 255).astype(np.uint8), (3, 3), 0.8)
    photo_img = Image.fromarray(photo_arr)
    assert classify_image_style(photo_img) == "photo"

    bw_arr = cv2.cvtColor(cv2.cvtColor(photo_arr, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    bw_img = Image.fromarray(bw_arr)
    assert classify_image_style(bw_img) == "photo"  # B&W photos stay "photo" without banning color

    cartoon_arr = np.full((300, 300, 3), (245, 240, 225), dtype=np.uint8)
    cv2.circle(cartoon_arr, (150, 140), 70, (220, 40, 40), -1)
    cv2.circle(cartoon_arr, (150, 140), 70, (15, 15, 15), 5)
    cartoon_img = Image.fromarray(cartoon_arr)
    assert classify_image_style(cartoon_img) == "illustration"

    line_arr = np.full((300, 300, 3), 248, dtype=np.uint8)
    for r in (25, 55, 85, 115):
        cv2.circle(line_arr, (150, 150), r, (10, 10, 10), 4)
    assert classify_image_style(Image.fromarray(line_arr)) == "illustration"

    # 2. Verify SDXL kwargs, border-noise fill, style prompts, and multi-candidate ranking
    captured: list[dict] = []

    def fake_pipe(**kwargs):
        captured.append(dict(kwargs))
        call_idx = len(captured)
        fill_col = (20, 220, 40) if call_idx == 2 else (80, 90, 100)
        return SimpleNamespace(images=[Image.new("RGB", (kwargs["width"], kwargs["height"]), color=fill_col)])

    monkeypatch.setattr(gen_mod.model_manager, "get", lambda *a, **k: fake_pipe)
    orig_is_avail = torch.cuda.is_available
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(gen_mod, "settings", replace(gen_mod.settings, device="cuda"))
    orig_gen = torch.Generator
    monkeypatch.setattr(torch, "Generator", lambda device=None: orig_gen(device="cpu"))
    try:
        mod = gen_mod.ReplaceModule(num_candidates=1)
        assert gen_mod.ReplaceModule().num_candidates == 4  # default is 4 from Settings
        mask = np.zeros((300, 300), dtype=np.float32)
        mask[110:190, 110:190] = 1.0

        # Put bright magenta inside the mask on green-blue photo to verify border-noise fill erases it
        photo_with_obj = photo_arr.copy()
        photo_with_obj[120:180, 120:180] = (255, 0, 255)
        out_photo = mod._inpaint_diffusers(Image.fromarray(photo_with_obj), mask, "a rhino")
        assert out_photo.size == (300, 300)
        assert gen_mod.CONTEXT_SCALE == 1.6
        assert captured[-1]["strength"] == 0.99
        assert captured[-1]["guidance_scale"] == 8.0
        assert captured[-1]["num_inference_steps"] == 30
        assert "natural photograph" in captured[-1]["prompt"].lower()
        assert "cartoon" in captured[-1]["negative_prompt"].lower()
        assert captured[-1]["generator"] is not None
        fed_arr = np.asarray(captured[-1]["image"])
        cy, cx = fed_arr.shape[0] // 2, fed_arr.shape[1] // 2
        # Bright pure magenta (R=255, G=0, B=255) must be erased by border-mean Gaussian noise fill
        assert not (int(fed_arr[cy, cx, 0]) > 240 and int(fed_arr[cy, cx, 1]) < 15)

        # B&W photo uses natural photo prompt WITHOUT banning "colorful" (respects e.g. "a red apple")
        mod._inpaint_diffusers(bw_img, mask, "a red apple")
        assert "natural photograph" in captured[-1]["prompt"].lower()
        assert "colorful" not in captured[-1]["negative_prompt"].lower()

        # 2D cartoon gets illustration prompt (and does NOT ban cartoon in negative_prompt)
        mod._inpaint_diffusers(cartoon_img, mask, "blue shorts")
        assert "2d cartoon illustration" in captured[-1]["prompt"].lower()
        assert "photorealistic" in captured[-1]["negative_prompt"].lower()
        assert "cartoon" not in captured[-1]["negative_prompt"].lower()

        # 3. Verify k=3 multi-candidate generation + SigLIP ranking + ExecutionResult + HTML gallery
        captured.clear()
        reg = build_registry(include_vision=False)
        reg["REPLACE"].num_candidates = 3
        monkeypatch.setattr(reg["REPLACE"], "_score_candidates_siglip", lambda crops, q: [0.15, 0.92, 0.41])
        interp = ProgramInterpreter(registry=reg)
        res = interp.execute(
            "IMG0 = REPLACE(image=IMAGE, region=R0, prompt='a red apple')\nF = RESULT(var=IMG0)",
            {"IMAGE": bw_img, "R0": [Region(box=(110, 110, 190, 190), mask=mask)]},
            inspect=True,
        )
        assert len(res.generative_candidates) == 3
        # Candidate #2 scored 0.92 (bright green center fill=(20, 220, 40)) -> selected first
        assert int(np.asarray(res.final_output)[150, 150, 1]) > 180
        assert "seed=43" in res.html_trace
        assert "siglip=0.92" in res.html_trace
        assert "★" in res.html_trace
    finally:
        monkeypatch.setattr(torch.cuda, "is_available", orig_is_avail)


def test_filter_recolor_hsv_and_background_preservation() -> None:
    arr = np.zeros((100, 120, 3), dtype=np.uint8)
    arr[:, :] = (230, 225, 200)  # cream background outside mask
    # Region box [20:80, 30:90] representing a character/object:
    arr[20:80, 30:90] = (210, 30, 30)   # red body/shorts
    arr[20:80, 30:35] = (15, 15, 15)    # black ink outline inside mask
    arr[35:50, 45:60] = (245, 245, 245) # white button/patch inside mask
    arr[25:40, 70:85] = (235, 210, 40)  # yellow glove/patch inside mask
    img = Image.fromarray(arr)

    fg_mask = np.zeros((100, 120), dtype=np.float32)
    fg_mask[20:80, 30:90] = 1.0
    regions = [Region(box=(30, 20, 90, 80), label="shorts", mask=fg_mask)]

    reg = build_registry(include_vision=False)
    interp = ProgramInterpreter(registry=reg)
    res = interp.execute(
        "IMG0 = FILTER(image=IMAGE, filter='recolor', region=SEG0, color='blue', source_color='red')\nF = RESULT(var=IMG0)",
        {"IMAGE": img, "SEG0": regions},
        inspect=False,
    )
    out = np.asarray(res.final_output)
    # Red area turned blue (B >> R)
    assert int(out[60, 60, 2]) > 150 and int(out[60, 60, 0]) < 80
    # Black ink outline, white patch, and yellow patch inside mask remain preserved
    assert int(out[50, 32, 0]) < 30 and int(out[50, 32, 2]) < 30
    assert int(out[42, 52, 0]) > 220 and int(out[42, 52, 1]) > 220 and int(out[42, 52, 2]) > 220
    assert int(out[32, 77, 0]) > 200 and int(out[32, 77, 1]) > 180 and int(out[32, 77, 2]) < 80

    # Strict outside-mask background preservation (100.0%) via metrics evaluator
    m = evaluate_execution(
        EvalCase(
            id="recolor_test",
            category="fpi_editing",
            image="dummy.png",
            question="Recolor red to blue",
            expected_type="image",
            expected_ops=("FILTER",),
        ),
        res,
        img,
    )
    assert m.image_valid is True
    assert m.outside_mask_unchanged_pct == 100.0

    # Recolor without source_color turns chromatic region to green, and supports achromatic 'gray'
    out_green = np.asarray(
        reg["FILTER"].execute({"image": img, "filter": "recolor", "region": regions, "color": "green"}, {}, "F1")
    )
    assert int(out_green[60, 60, 1]) > int(out_green[60, 60, 0])
    out_gray = np.asarray(
        reg["FILTER"].execute({"image": img, "filter": "recolor", "region": regions, "color": "gray"}, {}, "F2")
    )
    assert out_gray[60, 60, 0] == out_gray[60, 60, 1] == out_gray[60, 60, 2]

    # Strict argument validation
    with pytest.raises(ValueError, match="requires a target `color"):
        reg["FILTER"].execute({"image": img, "filter": "recolor", "region": regions}, {}, "F3")
    with pytest.raises(ValueError, match="only valid when filter='recolor'"):
        reg["FILTER"].execute({"image": img, "filter": "blur", "region": regions, "color": "blue"}, {}, "F4")


def test_fill_small_mask_holes_and_bgblur_exact_foreground_and_per_box_tag(tmp_path) -> None:
    # 1. _fill_small_mask_holes fills small enclosed pinholes while keeping large holes and border notches
    m = np.zeros((100, 100), dtype=np.float32)
    m[10:90, 10:90] = 1.0          # fg_area ~ 6400 -> 1.5% threshold = 96 px
    m[20:25, 20:25] = 0.0          # 25 px enclosed pinhole -> MUST be filled
    m[50:70, 50:70] = 0.0          # 400 px large enclosed hole -> MUST be preserved
    m[10:15, 45:50] = 0.0          # touches outer background -> MUST be preserved
    filled = _fill_small_mask_holes(m, max_hole_ratio=0.015)
    assert float(filled[22, 22]) == 1.0
    assert float(filled[60, 60]) == 0.0
    assert float(filled[12, 47]) == 0.0

    # 2. Proportional FPI kernels
    assert _odd_kernel(800, 0.026) == 21
    assert _odd_kernel(1600, 0.026) == 43
    assert _odd_kernel(800, 0.031) == 25
    assert _odd_kernel(1600, 0.031) == 51
    assert _odd_kernel(800, 0.009) == 7
    assert _odd_kernel(1600, 0.009) == 15

    # 3. BgBlur outward-only feathering + np.rint preserves 100.0% of foreground pixels at 1600px
    rng = np.random.default_rng(123)
    big_arr = rng.integers(0, 255, size=(1200, 1600, 3), dtype=np.uint8)
    big = Image.fromarray(big_arr)
    fg_mask = np.zeros((1200, 1600), dtype=np.float32)
    fg_mask[300:900, 400:1200] = 1.0
    reg_list = [Region(box=(400, 300, 1200, 900), label="subject", mask=fg_mask)]
    reg = build_registry(include_vision=False)
    interp = ProgramInterpreter(registry=reg)
    res_bg = interp.execute(
        "IMG0 = BGBLUR(image=IMAGE, region=SEG0)\nF = RESULT(var=IMG0)",
        {"IMAGE": big, "SEG0": reg_list},
        inspect=False,
    )
    case_bg = EvalCase(
        id="bg_test",
        category="fpi_editing",
        image="dummy.png",
        question="Blur background",
        expected_type="image",
        expected_ops=("BGBLUR",),
    )
    metrics_bg = evaluate_execution(case_bg, res_bg, big)
    assert metrics_bg.image_valid is True
    assert metrics_bg.outside_mask_unchanged_pct == 100.0

    # 4. draw_boxes scales label bar proportionally to small boxes (and avoids top-edge clipping)
    canvas = Image.new("RGB", (1600, 1200), color=(0, 0, 0))
    tagged = draw_boxes(canvas, [(200, 200, 340, 216), (50, 0, 190, 20)], labels=["CHILAQUILES BURRITO", "TOP"])
    arr_tag = np.asarray(tagged)
    # Above y=200 around x=220, red label bar should be compact (height <= 18 px, not 32 px!)
    col_red = arr_tag[165:200, 220, 0] > 180
    assert 8 <= int(col_red.sum()) <= 18
    # Box at y1=0 should place its label bar inside [0, 20] without disappearing
    assert int((arr_tag[0:20, 70, 0] > 180).sum()) >= 8

    # 5. load_input_image caps large images to max_side, leaves smaller untouched, and supports 0=no cap
    p = tmp_path / "large.png"
    Image.new("RGB", (2400, 1200), color=(10, 20, 30)).save(p)
    assert load_input_image(p, max_side=1600).size == (1600, 800)
    assert load_input_image(p, max_side=0).size == (2400, 1200)
    small = Image.new("RGB", (600, 400), color=(10, 20, 30))
    assert load_input_image(small, max_side=1600).size == (600, 400)


def test_replace_build_soft_mask_closes_and_feathers() -> None:
    img = Image.new("RGB", (200, 200), color=(200, 200, 200))
    mask = np.zeros((200, 200), dtype=np.float32)
    mask[60:140, 60:140] = 1.0
    mask[98:102, 90:110] = 0.0  # narrow internal slit closed by MORPH_CLOSE

    hard_mask, smooth_mask = gen_mod.ReplaceModule.build_soft_mask(
        img, [Region(box=(60, 60, 140, 140), mask=mask)]
    )
    assert float(smooth_mask[100, 100]) == pytest.approx(1.0)
    assert float(smooth_mask[75, 75]) == pytest.approx(1.0)
    assert float(hard_mask[10, 10]) == 0.0
    assert float(smooth_mask[10, 10]) == 0.0


def test_eval_supports_pow_and_numeric_builtins() -> None:
    eval_mod = build_registry(include_vision=False)["EVAL"]
    state = {"TXT0": "70", "VAL": "-3.6"}
    assert eval_mod.execute({"expr": "'yes' if int({TXT0}) > 8 ** 2 else 'no'"}, state, "ANS0") == "yes"
    assert eval_mod.execute({"expr": "round(abs(float({VAL})))"}, state, "ANS1") == 4
    assert eval_mod.execute({"expr": "max(2 ** 3, 5)"}, state, "ANS2") == 8


def test_sam_segmentation_propagates_cuda_oom(monkeypatch) -> None:
    def _raise_oom(key, loader, heavy=False):
        raise RuntimeError("CUDA out of memory. Tried to allocate 256.00 MiB")

    monkeypatch.setattr(perc_mod.model_manager, "get", _raise_oom)
    img = Image.new("RGB", (64, 64), color=(10, 20, 30))
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        perc_mod._segment_boxes_with_sam(img, [[10, 10, 40, 40]], "dummy-sam")


def test_select_center_and_smallest_orders() -> None:
    img = Image.new("RGB", (200, 100), color=(0, 0, 0))
    left_big = Region(box=(0, 0, 60, 80), label="dino")       # area 4800, center (30, 40)
    mid_small = Region(box=(90, 40, 110, 60), label="dino")   # area 400, center (100, 50) == image center
    right_med = Region(box=(140, 10, 190, 70), label="dino")  # area 3000, center (165, 40)
    regions = [left_big, right_med, mid_small]

    select_mod = build_registry(include_vision=False)["SELECT"]
    assert select_mod.execute({"region": regions, "image": img, "order": "center", "index": 1}, {}, "S0") == [mid_small]
    assert select_mod.execute({"region": regions, "order": "center", "index": 1}, {}, "S1") == [mid_small]
    assert select_mod.execute({"region": regions, "order": "smallest", "index": 1}, {}, "S2") == [mid_small]
