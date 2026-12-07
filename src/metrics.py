"""Benchmark case definitions, strict evaluation checks, and capability telemetry."""

from dataclasses import dataclass
import math
import re
from typing import Any
import numpy as np
from PIL import Image
from .dsl import parse_program
from .engine import ExecutionResult
from .ops.editing import BgBlurModule
from .ops.generative import ReplaceModule
from .regions import Region, regions_to_mask

VISION_OPS = frozenset({"LOC", "LOC_TEXT", "SEG", "FACEDET", "VQA", "OCR", "REPLACE"})
FPI_OPS = frozenset({
    "SELECT", "FILTER", "COLORPOP", "BGBLUR", "TAG",
    "CROP", "CROP_RIGHTOF", "CROP_LEFTOF", "CROP_ABOVE", "CROP_BELOW",
    "COUNT", "EVAL", "RESULT",
})

_PUNCT_RE = re.compile(r"[^\w\sÀ-ÿ.-]", re.UNICODE)
_NUM_TOKEN_RE = re.compile(r"(?<!\w)-?\d+(?:\.\d+)?(?!\w)")
# Intentional multilingual input normalization (accepts English and Portuguese boolean tokens).
_BOOL_ALIASES = {
    "yes": "yes", "sim": "yes", "true": "yes", "verdadeiro": "yes",
    "no": "no", "nao": "no", "não": "no", "false": "no", "falso": "no",
}


@dataclass(frozen=True)
class EvalCase:
    """Single case from the evaluation suite."""

    id: str
    category: str
    image: str
    question: str
    expected_type: str  # "scalar" or "image"
    expected_answer: str | int | float | None = None
    expected_ops: tuple[str, ...] = ()
    in_scope: bool = True


@dataclass(frozen=True)
class CaseResultMetrics:
    """Per-case correctness, fidelity, composability, API usage, and latency metrics."""

    case_id: str
    category: str
    expected_type: str
    in_scope: bool
    execution_success: bool
    scalar_correct: bool | None
    image_valid: bool | None
    changed_pixel_pct: float | None
    outside_mask_unchanged_pct: float | None
    ops_matched: bool
    is_compositional: bool
    num_steps: int
    retries_used: int
    planner_model: str
    cache_hit: bool
    api_calls: int
    perception_api_calls: int
    raw_gen_ms: float
    gen_ms: float
    vision_ms: float
    fpi_ms: float
    total_ms: float
    used_ops: tuple[str, ...] = ()


def _normalize_scalar(val: Any) -> str:
    """Normalize a scalar answer by stripping punctuation, lowercasing, and mapping boolean aliases."""
    if isinstance(val, bool):
        return "yes" if val else "no"
    txt = _PUNCT_RE.sub("", str(val)).strip().rstrip(".").strip().lower()
    return _BOOL_ALIASES.get(txt, txt)


def check_scalar_answer(predicted: Any, expected: Any) -> bool:
    """Compare textual, boolean, or numeric answers without substring false positives."""
    if expected is None or predicted is None:
        return False
    # Tier 1: exact match after normalization and boolean alias canonicalization.
    p_norm = _normalize_scalar(predicted)
    e_norm = _normalize_scalar(expected)
    if p_norm == e_norm:
        return True

    # Tier 2: leading word-boundary match for yes/no responses (blocks "snow" vs "no").
    if e_norm in ("yes", "no"):
        return bool(re.match(rf"^{e_norm}\b", p_norm))

    # Tier 3: numeric tolerance on exact float or unambiguous single numeric token.
    try:
        e_num = float(e_norm)
    except ValueError:
        e_num = None

    if e_num is not None:
        try:
            return abs(float(p_norm) - e_num) < 1e-6
        except ValueError:
            tokens = _NUM_TOKEN_RE.findall(p_norm)
            return len(tokens) == 1 and abs(float(tokens[0]) - e_num) < 1e-6

    # Tier 4: word-boundary containment bounded by response length to block verbose dumps.
    if not e_norm or len(p_norm) > max(len(e_norm) * 2 + 12, 36):
        return False
    return bool(re.search(rf"(?<!\w){re.escape(e_norm)}(?!\w)", p_norm))


def check_ops_matched(used_ops: set[str], expected_ops: tuple[str, ...]) -> bool:
    """Check capability OR-groups (e.g. `LOC|SEG`) against actually executed operators."""
    for spec in expected_ops:
        alts = [s.strip() for s in spec.split("|") if s.strip()]
        if alts and not any(a in used_ops for a in alts):
            return False
    return True


def check_image_output(
    output: Any,
    input_img: Image.Image,
    preserved_mask: np.ndarray | None = None,
    reference_img: Image.Image | None = None,
) -> tuple[bool, float | None, float | None]:
    """Validate image type/size, changed pixel percentage, and untouched-region fidelity."""
    if not isinstance(output, Image.Image):
        return False, None, None
    w, h = output.size
    if w <= 0 or h <= 0:
        return False, None, None
    if output.size != input_img.size:
        return True, None, None

    out_arr = np.asarray(output.convert("RGB"))
    in_arr = np.asarray(input_img.convert("RGB"))
    diff = np.max(np.abs(out_arr.astype(np.int16) - in_arr.astype(np.int16)), axis=-1)
    changed_pixel_pct = float(np.mean(diff > 2) * 100.0)
    is_valid = changed_pixel_pct > 0.05

    outside_pct: float | None = None
    ref_img = reference_img if reference_img is not None else input_img
    if preserved_mask is not None and preserved_mask.shape == (h, w) and ref_img.size == output.size:
        ref_arr = in_arr if ref_img is input_img else np.asarray(ref_img.convert("RGB"))
        keep = preserved_mask > 0.5
        if bool(keep.any()):
            outside_pct = float(np.mean(np.all(out_arr[keep] == ref_arr[keep], axis=-1)) * 100.0)
    return is_valid, round(changed_pixel_pct, 3), (round(outside_pct, 3) if outside_pct is not None else None)


def _extract_preservation_target(
    res: ExecutionResult,
    input_img: Image.Image,
) -> tuple[np.ndarray | None, Image.Image]:
    """Return `(preserved_mask, reference_img)` for the final regional edit step."""
    try:
        steps = parse_program(res.program)
    except Exception:
        return None, input_img

    producer = steps[-1]
    if producer.op_name == "RESULT" and "var" in producer.args:
        var_name = getattr(producer.args["var"], "name", None)
        if var_name:
            matches = [s for s in steps if s.target == var_name]
            if matches:
                producer = matches[-1]

    if producer.op_name not in ("COLORPOP", "BGBLUR", "REPLACE", "FILTER"):
        return None, input_img

    img_ref = producer.args.get("image")
    ref_img = input_img
    if hasattr(img_ref, "name"):
        candidate_img = res.state.get(img_ref.name)
        if isinstance(candidate_img, Image.Image):
            ref_img = candidate_img

    reg_ref = producer.args.get("region")
    if not hasattr(reg_ref, "name"):
        return None, ref_img
    regions = res.state.get(reg_ref.name)
    if not isinstance(regions, list) or not regions or not all(isinstance(r, Region) for r in regions):
        return None, ref_img

    if producer.op_name == "REPLACE":
        _, smooth = ReplaceModule.build_soft_mask(ref_img, regions)
        return (smooth == 0.0).astype(np.float32), ref_img
    if producer.op_name == "FILTER":
        mask = regions_to_mask(regions, ref_img.size)
        return (mask == 0.0).astype(np.float32), ref_img
    if producer.op_name == "BGBLUR":
        smooth = BgBlurModule.effective_mask(ref_img, regions)
        return (smooth >= 0.999).astype(np.float32), ref_img
    # COLORPOP modifies background (mask == 0) and must keep foreground object (mask == 1) exact.
    mask = regions_to_mask(regions, ref_img.size)
    return (mask == 1.0).astype(np.float32), ref_img


def _extract_preserved_mask(res: ExecutionResult, input_img: Image.Image) -> np.ndarray | None:
    """Return boolean-like float mask (1.0 = pixels expected untouched by the regional op)."""
    mask, _ = _extract_preservation_target(res, input_img)
    return mask


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval in [0.0, 1.0]."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def evaluate_execution(
    case: EvalCase,
    res: ExecutionResult | None,
    input_img: Image.Image,
    retries_used: int | None = None,
) -> CaseResultMetrics:
    """Compute all evaluation metrics for one executed `EvalCase`."""
    if res is None:
        return CaseResultMetrics(
            case_id=case.id,
            category=case.category,
            expected_type=case.expected_type,
            in_scope=case.in_scope,
            execution_success=False,
            scalar_correct=(False if case.expected_type == "scalar" else None),
            image_valid=(False if case.expected_type == "image" else None),
            changed_pixel_pct=None,
            outside_mask_unchanged_pct=None,
            ops_matched=False,
            is_compositional=False,
            num_steps=0,
            retries_used=retries_used if retries_used is not None else 0,
            planner_model="",
            cache_hit=False,
            api_calls=0,
            perception_api_calls=0,
            raw_gen_ms=0.0,
            gen_ms=0.0,
            vision_ms=0.0,
            fpi_ms=0.0,
            total_ms=0.0,
            used_ops=(),
        )

    if case.expected_type == "image":
        preserved_mask, ref_img = _extract_preservation_target(res, input_img)
        img_ok, changed_pct, outside_pct = check_image_output(
            res.final_output,
            input_img,
            preserved_mask=preserved_mask,
            reference_img=ref_img,
        )
        scalar_ok = None
    else:
        scalar_ok = check_scalar_answer(res.final_output, case.expected_answer)
        img_ok, changed_pct, outside_pct = None, None, None

    non_result_ops = [op for op, _ in res.step_times_ms if op != "RESULT"]
    used_ops_set = {op for op, _ in res.step_times_ms}
    ops_ok = check_ops_matched(used_ops_set, case.expected_ops)
    vision_ms = sum(ms for op, ms in res.step_times_ms if op in VISION_OPS)
    fpi_ms = sum(ms for op, ms in res.step_times_ms if op in FPI_OPS)
    actual_retries = retries_used if retries_used is not None else max(0, res.attempts - 1)

    return CaseResultMetrics(
        case_id=case.id,
        category=case.category,
        expected_type=case.expected_type,
        in_scope=case.in_scope,
        execution_success=True,
        scalar_correct=scalar_ok,
        image_valid=img_ok,
        changed_pixel_pct=changed_pct,
        outside_mask_unchanged_pct=outside_pct,
        ops_matched=ops_ok,
        is_compositional=len(non_result_ops) >= 2,
        num_steps=len(non_result_ops),
        retries_used=actual_retries,
        planner_model=res.planner_model,
        cache_hit=res.cache_hit,
        api_calls=res.api_calls,
        perception_api_calls=res.perception_api_calls,
        raw_gen_ms=res.raw_gen_ms,
        gen_ms=res.gen_ms,
        vision_ms=vision_ms,
        fpi_ms=fpi_ms,
        total_ms=res.total_ms,
        used_ops=tuple(sorted(used_ops_set)),
    )


def _summarize_group(group: list[CaseResultMetrics]) -> dict[str, Any]:
    """Aggregate accuracy, structural validity, composability, API usage, and latency for a case group."""
    n = len(group)
    if n == 0:
        return {"total_cases": 0}

    ok_exec = [r for r in group if r.execution_success]
    n_exec = len(ok_exec)

    scalar_rows = [r for r in group if r.expected_type == "scalar"]
    n_scalar = len(scalar_rows)
    k_scalar = sum(bool(r.scalar_correct) for r in scalar_rows)

    scalar_by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted({r.category for r in scalar_rows}):
        cat_rows = [r for r in scalar_rows if r.category == cat]
        ck = sum(bool(r.scalar_correct) for r in cat_rows)
        cn = len(cat_rows)
        scalar_by_cat[cat] = {
            "correct": ck,
            "total": cn,
            "accuracy": ck / cn,
        }

    image_rows = [r for r in group if r.expected_type == "image"]
    n_image = len(image_rows)
    k_image = sum(bool(r.image_valid) for r in image_rows)
    outside_vals = [r.outside_mask_unchanged_pct for r in image_rows if r.outside_mask_unchanged_pct is not None]

    op_counts: dict[str, int] = {}
    model_counts: dict[str, int] = {}
    for r in group:
        for op in r.used_ops:
            op_counts[op] = op_counts.get(op, 0) + 1
        if r.planner_model:
            model_counts[r.planner_model] = model_counts.get(r.planner_model, 0) + 1

    planner_calls = [max(0, r.api_calls - r.perception_api_calls) for r in ok_exec]

    return {
        "total_cases": n,
        "execution_success_count": n_exec,
        "execution_success_rate": n_exec / n,
        "scalar_cases": n_scalar,
        "scalar_correct_count": k_scalar,
        "scalar_accuracy": (k_scalar / n_scalar) if n_scalar else 0.0,
        "scalar_accuracy_ci95": list(wilson_ci(k_scalar, n_scalar)) if n_scalar else [0.0, 0.0],
        "scalar_accuracy_by_category": scalar_by_cat,
        "image_cases": n_image,
        "image_valid_count": k_image,
        "image_structural_validity": (k_image / n_image) if n_image else 0.0,
        "mean_outside_mask_unchanged_pct": (sum(outside_vals) / len(outside_vals)) if outside_vals else None,
        "compositional_rate": sum(r.is_compositional for r in ok_exec) / max(1, n_exec),
        "mean_steps": sum(r.num_steps for r in ok_exec) / max(1, n_exec),
        "ops_match_rate": sum(r.ops_matched for r in group) / n,
        "self_correction_rate": sum(r.retries_used > 0 for r in ok_exec) / max(1, n_exec),
        "mean_planner_api_calls": sum(planner_calls) / max(1, n_exec),
        "mean_perception_api_calls": sum(r.perception_api_calls for r in ok_exec) / max(1, n_exec),
        "mean_api_calls": sum(r.api_calls for r in ok_exec) / max(1, n_exec),
        "cache_hit_rate": sum(r.cache_hit for r in ok_exec) / max(1, n_exec),
        "planner_model_counts": dict(sorted(model_counts.items())),
        "operator_counts": dict(sorted(op_counts.items())),
        "mean_raw_gen_ms": sum(r.raw_gen_ms for r in ok_exec) / max(1, n_exec),
        "mean_gen_ms": sum(r.gen_ms for r in ok_exec) / max(1, n_exec),
        "mean_vision_ms": sum(r.vision_ms for r in ok_exec) / max(1, n_exec),
        "mean_fpi_ms": sum(r.fpi_ms for r in ok_exec) / max(1, n_exec),
        "mean_total_ms": sum(r.total_ms for r in ok_exec) / max(1, n_exec),
    }


def summarize_metrics(results: list[CaseResultMetrics]) -> dict[str, Any]:
    """Aggregate in-scope metrics strictly separated from out-of-scope diagnostic cases."""
    if not results:
        return {"total_cases": 0, "in_scope_cases": 0, "out_of_scope_cases": 0}

    in_scope = [r for r in results if r.in_scope]
    out_of_scope = [r for r in results if not r.in_scope]

    summary = _summarize_group(in_scope)
    summary["total_cases"] = len(results)
    summary["in_scope_cases"] = len(in_scope)
    summary["out_of_scope_cases"] = len(out_of_scope)
    if out_of_scope:
        summary["out_of_scope_diagnostic"] = _summarize_group(out_of_scope)
    return summary
