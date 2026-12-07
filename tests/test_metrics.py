"""Unit tests for strict scalar matching, OR-group expected ops, image fidelity, and summaries."""

import numpy as np
from PIL import Image
import pytest

from src.engine import ProgramInterpreter
from src.metrics import (
    EvalCase,
    check_image_output,
    check_ops_matched,
    check_scalar_answer,
    evaluate_execution,
    summarize_metrics,
    wilson_ci,
)
from src.ops import build_registry
from src.regions import Region


def test_check_scalar_answer_blocks_substring_false_positives() -> None:
    # Positives
    assert check_scalar_answer("Yes.", "yes") is True
    assert check_scalar_answer("Não.", "no") is True
    assert check_scalar_answer("2", 2) is True
    assert check_scalar_answer("There are 2 cats", 2) is True
    assert check_scalar_answer("-3", -3) is True
    assert check_scalar_answer("Light blue.", "light blue") is True

    # Former substring traps that MUST be False
    assert check_scalar_answer("snow", "no") is False
    assert check_scalar_answer("north", "no") is False
    assert check_scalar_answer("checkered", "red") is False
    assert check_scalar_answer("20 people", 2) is False
    assert check_scalar_answer("1 or 2", 2) is False
    assert check_scalar_answer(0, "no") is False
    assert check_scalar_answer(2, "yes") is False
    assert check_scalar_answer("long dump " * 20 + "quesadillas", "quesadillas") is False


def test_check_ops_matched_or_groups() -> None:
    assert check_ops_matched({"SEG", "TAG", "RESULT"}, ("LOC|SEG", "TAG")) is True
    assert check_ops_matched({"LOC", "COUNT", "EVAL", "RESULT"}, ("LOC|SEG|FACEDET", "COUNT")) is True
    assert check_ops_matched({"VQA", "RESULT"}, ("LOC|SEG", "COUNT")) is False


def test_metrics_image_fidelity_and_in_scope_summary() -> None:
    arr = np.zeros((60, 80, 3), dtype=np.uint8)
    arr[:, :] = [200, 50, 30]
    img = Image.fromarray(arr)
    mask = np.zeros((60, 80), dtype=np.float32)
    mask[15:45, 20:60] = 1.0
    regions = [Region(box=(20, 15, 60, 45), label="obj", mask=mask)]

    ok_unchanged, pct_unchanged, _ = check_image_output(img.copy(), img)
    assert ok_unchanged is False
    assert pct_unchanged == 0.0

    ok_crop, _, _ = check_image_output(img.crop((0, 0, 30, 30)), img)
    assert ok_crop is True

    reg = build_registry(include_vision=False)
    interp = ProgramInterpreter(registry=reg)

    res_scalar = interp.execute(
        "C0 = COUNT(region=BOX0)\nF = RESULT(var=C0)",
        {"IMAGE": img, "BOX0": regions},
        inspect=False,
    )
    res_scalar.attempts = 2
    res_scalar.planner_model = "gemini-4-hydrogen"
    res_scalar.api_calls = 2
    res_scalar.perception_api_calls = 0

    case_scalar = EvalCase(
        id="c1",
        category="counting_logic",
        image="dummy.png",
        question="How many?",
        expected_type="scalar",
        expected_answer=1,
        expected_ops=("LOC|COUNT",),
    )
    m1 = evaluate_execution(case_scalar, res_scalar, img)
    assert m1.scalar_correct is True
    assert m1.retries_used == 1
    assert m1.is_compositional is False

    res_img = interp.execute(
        "IMG0 = COLORPOP(image=IMAGE, region=SEG0)\nF = RESULT(var=IMG0)",
        {"IMAGE": img, "SEG0": regions},
        inspect=False,
    )
    res_img.planner_model = "gemini-3.8-flash"
    res_img.api_calls = 1
    case_img = EvalCase(
        id="c2",
        category="fpi_editing",
        image="dummy.png",
        question="Color pop",
        expected_type="image",
        expected_ops=("COLORPOP",),
    )
    m2 = evaluate_execution(case_img, res_img, img)
    assert m2.image_valid is True
    assert m2.outside_mask_unchanged_pct == 100.0

    # Foreground-editing op (FILTER with region) must preserve 100% of pixels outside the mask
    res_filter = interp.execute(
        "IMG0 = FILTER(image=IMAGE, filter='invert', region=SEG0)\nF = RESULT(var=IMG0)",
        {"IMAGE": img, "SEG0": regions},
        inspect=False,
    )
    case_flt = EvalCase(
        id="c2b",
        category="fpi_editing",
        image="dummy.png",
        question="Invert object",
        expected_type="image",
        expected_ops=("FILTER",),
    )
    m2b = evaluate_execution(case_flt, res_filter, img)
    assert m2b.image_valid is True
    assert m2b.outside_mask_unchanged_pct == 100.0

    case_oos = EvalCase(
        id="oos1",
        category="ocr",
        image="dummy.png",
        question="How many R?",
        expected_type="scalar",
        expected_answer=3,
        expected_ops=("OCR", "COUNT"),
        in_scope=False,
    )
    m3 = evaluate_execution(case_oos, None, img)

    summary = summarize_metrics([m1, m2, m3])
    assert summary["total_cases"] == 3
    assert summary["in_scope_cases"] == 2
    assert summary["out_of_scope_cases"] == 1
    assert summary["execution_success_rate"] == pytest.approx(1.0)
    assert summary["scalar_accuracy"] == pytest.approx(1.0)
    assert summary["image_structural_validity"] == pytest.approx(1.0)
    assert summary["mean_outside_mask_unchanged_pct"] == pytest.approx(100.0)
    assert summary["self_correction_rate"] == pytest.approx(0.5)
    assert summary["mean_perception_api_calls"] == 0.0
    assert summary["out_of_scope_diagnostic"]["execution_success_rate"] == 0.0

    lo, hi = wilson_ci(1, 1)
    assert 0.0 < lo < hi <= 1.0


def test_metrics_chained_global_and_regional_edit_fidelity() -> None:
    arr = np.zeros((60, 80, 3), dtype=np.uint8)
    arr[:, :] = [210, 40, 20]
    img = Image.fromarray(arr)
    mask = np.zeros((60, 80), dtype=np.float32)
    mask[15:45, 20:60] = 1.0
    regions = [Region(box=(20, 15, 60, 45), label="obj", mask=mask)]

    reg = build_registry(include_vision=False)
    interp = ProgramInterpreter(registry=reg)
    prog = """
    IMG0 = FILTER(image=IMAGE, filter='gray')
    IMG1 = FILTER(image=IMG0, filter='invert', region=SEG0)
    F = RESULT(var=IMG1)
    """
    res = interp.execute(prog, {"IMAGE": img, "SEG0": regions}, inspect=False)
    case = EvalCase(
        id="chained_edit",
        category="fpi_editing",
        image="dummy.png",
        question="Convert to gray and invert object",
        expected_type="image",
        expected_ops=("FILTER",),
    )
    m = evaluate_execution(case, res, img)
    assert m.image_valid is True
    assert m.changed_pixel_pct is not None and m.changed_pixel_pct > 0.0
    assert m.outside_mask_unchanged_pct == 100.0
