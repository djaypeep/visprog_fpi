"""Run benchmark evaluation (`eval/benchmark.json`), dry-run validation, or offline rescoring."""

import argparse
import csv
import gc
import json
from pathlib import Path
import sys
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import clamp_replace_candidates, settings
from src.dsl import parse_program
from src.imaging import load_input_image
from src.llm import set_min_interval
from src.metrics import (
    CaseResultMetrics,
    EvalCase,
    check_image_output,
    check_ops_matched,
    check_scalar_answer,
    evaluate_execution,
    summarize_metrics,
)


def load_cases(json_path: Path, category_filter: str | None = None) -> list[EvalCase]:
    """Load benchmark cases from a JSON file, optionally filtering by category."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    cases: list[EvalCase] = []
    for item in raw:
        question = str(item.get("question", "")).strip()
        if not question:
            continue
        if category_filter and item.get("category") != category_filter:
            continue
        cases.append(
            EvalCase(
                id=str(item["id"]),
                category=str(item.get("category") or "general"),
                image=str(item["image"]),
                question=question,
                expected_type=str(item.get("expected_type", "scalar")),
                expected_answer=item.get("expected_answer"),
                expected_ops=tuple(item.get("expected_ops") or ()),
                in_scope=bool(item.get("in_scope", True)),
            )
        )
    return cases


def _case_metrics_to_row(m: CaseResultMetrics, program: str | None, output: object) -> dict:
    """Serialize `CaseResultMetrics` and execution output into a JSON-compatible report row."""
    return {
        "id": m.case_id,
        "category": m.category,
        "expected_type": m.expected_type,
        "in_scope": m.in_scope,
        "execution_success": m.execution_success,
        "scalar_correct": m.scalar_correct,
        "image_valid": m.image_valid,
        "changed_pixel_pct": m.changed_pixel_pct,
        "outside_mask_unchanged_pct": m.outside_mask_unchanged_pct,
        "ops_matched": m.ops_matched,
        "is_compositional": m.is_compositional,
        "num_steps": m.num_steps,
        "retries_used": m.retries_used,
        "planner_model": m.planner_model,
        "cache_hit": m.cache_hit,
        "api_calls": m.api_calls,
        "perception_api_calls": m.perception_api_calls,
        "raw_gen_ms": round(m.raw_gen_ms, 1),
        "gen_ms": round(m.gen_ms, 1),
        "vision_ms": round(m.vision_ms, 1),
        "fpi_ms": round(m.fpi_ms, 1),
        "total_ms": round(m.total_ms, 1),
        "used_ops": list(m.used_ops),
        "program": program,
        "output": None if isinstance(output, Image.Image) else output,
    }


def _row_to_case_metrics(r: dict, case_map: dict[str, EvalCase] | None = None) -> CaseResultMetrics:
    """Reconstruct `CaseResultMetrics` from a persisted `results.json` row (used by `--resume`)."""
    cid = str(r["id"])
    case = case_map.get(cid) if case_map else None
    exp_type = str(r.get("expected_type") or (case.expected_type if case else ("scalar" if r.get("output") is not None else "image")))
    in_scope = bool(r["in_scope"]) if "in_scope" in r else (case.in_scope if case else True)

    scalar_correct = r.get("scalar_correct")
    image_valid = r.get("image_valid")
    if scalar_correct is None and exp_type == "scalar":
        scalar_correct = bool(r.get("answer_correct", False))
    if image_valid is None and exp_type == "image":
        image_valid = bool(r.get("answer_correct", False))

    used_ops = tuple(r.get("used_ops") or ())
    return CaseResultMetrics(
        case_id=cid,
        category=str(r.get("category", case.category if case else "general")),
        expected_type=exp_type,
        in_scope=in_scope,
        execution_success=bool(r.get("execution_success", False)),
        scalar_correct=scalar_correct,
        image_valid=image_valid,
        changed_pixel_pct=r.get("changed_pixel_pct"),
        outside_mask_unchanged_pct=r.get("outside_mask_unchanged_pct"),
        ops_matched=bool(r.get("ops_matched", False)),
        is_compositional=bool(r.get("is_compositional", False)),
        num_steps=int(r.get("num_steps", 0)),
        retries_used=int(r.get("retries_used", 0)),
        planner_model=str(r.get("planner_model", "")),
        cache_hit=bool(r.get("cache_hit", False)),
        api_calls=int(r.get("api_calls", 0)),
        perception_api_calls=int(r.get("perception_api_calls", 0)),
        raw_gen_ms=float(r.get("raw_gen_ms", 0.0)),
        gen_ms=float(r.get("gen_ms", 0.0)),
        vision_ms=float(r.get("vision_ms", 0.0)),
        fpi_ms=float(r.get("fpi_ms", 0.0)),
        total_ms=float(r.get("total_ms", 0.0)),
        used_ops=used_ops,
    )


def _export_visual_review_csv(
    out_dir: Path,
    cases: list[EvalCase],
    rows: list[dict],
) -> None:
    """Export a CSV sheet for qualitative human scoring of image-output benchmark cases."""
    case_q = {c.id: c.question for c in cases}
    csv_path = out_dir / "eval_visual_review.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "case_id",
            "category",
            "in_scope",
            "question",
            "program",
            "image_valid",
            "changed_pixel_pct",
            "outside_mask_unchanged_pct",
            "human_score_0_1_2",
            "notes",
        ])
        for r in rows:
            if r.get("expected_type") != "image":
                continue
            writer.writerow([
                r["id"],
                r["category"],
                r["in_scope"],
                case_q.get(r["id"], ""),
                (r.get("program") or "").replace("\n", " | "),
                r.get("image_valid"),
                r.get("changed_pixel_pct"),
                r.get("outside_mask_unchanged_pct"),
                "",
                "",
            ])


def _save_report(
    out_dir: Path,
    results: list[CaseResultMetrics],
    detailed_rows: list[dict],
    filename: str = "results.json",
) -> dict:
    """Summarize case metrics and write the consolidated JSON report to disk."""
    summary = summarize_metrics(results)
    report = {"summary": summary, "cases": detailed_rows}
    (out_dir / filename).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _print_summary(title: str, summary: dict) -> None:
    """Pretty-print aggregated evaluation metrics to stdout."""
    print(f"\n=== {title} ===", flush=True)
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.3f}", flush=True)
        else:
            print(f"  {k}: {v}", flush=True)


def _dry_run(cases: list[EvalCase], bench_path: Path) -> int:
    """Validate benchmark JSON structure and verify all referenced input images exist."""
    missing_imgs = [c.image for c in cases if not (PROJECT_ROOT / c.image).is_file()]
    in_scope = [c for c in cases if c.in_scope]
    out_scope = [c for c in cases if not c.in_scope]
    print(f"[dry-run] Benchmark: {bench_path}")
    print(f"  Total cases: {len(cases)} (in_scope={len(in_scope)}, out_of_scope={len(out_scope)})")
    print(
        f"  In-scope breakdown: scalar={sum(c.expected_type == 'scalar' for c in in_scope)}, "
        f"image={sum(c.expected_type == 'image' for c in in_scope)}"
    )
    print(
        f"  Out-of-scope breakdown: scalar={sum(c.expected_type == 'scalar' for c in out_scope)}, "
        f"image={sum(c.expected_type == 'image' for c in out_scope)}"
    )
    if missing_imgs:
        print(f"[dry-run ERROR] Missing images: {missing_imgs}", flush=True)
        return 1
    print("[dry-run OK] All cases and images verified without errors.", flush=True)
    return 0


def _rescore_offline(cases: list[EvalCase], rescore_path: Path, out_dir: Path, max_size: int) -> int:
    """Re-evaluate a historical `results.json` offline under the current strict metrics."""
    raw = json.loads(rescore_path.read_text(encoding="utf-8"))
    old_by_id = {str(r["id"]): r for r in raw.get("cases", [])}
    out_dir.mkdir(parents=True, exist_ok=True)
    rescore_dir = rescore_path.parent

    results: list[CaseResultMetrics] = []
    detailed_rows: list[dict] = []

    for case in cases:
        old = old_by_id.get(case.id)
        if not old or not bool(old.get("execution_success", False)):
            m = evaluate_execution(case, None, Image.new("RGB", (1, 1)), retries_used=int((old or {}).get("retries_used", 0)))
            results.append(m)
            detailed_rows.append(_case_metrics_to_row(m, (old or {}).get("program"), (old or {}).get("output")))
            continue

        prog_text = str(old.get("program") or "")
        non_res_ops: list[str] = []
        used_ops_set: set[str] = set()
        if prog_text:
            try:
                steps = parse_program(prog_text)
                used_ops_set = {s.op_name for s in steps}
                non_res_ops = [s.op_name for s in steps if s.op_name != "RESULT"]
            except Exception:
                pass

        scalar_ok: bool | None = None
        image_ok: bool | None = None
        changed_pct: float | None = None
        if case.expected_type == "scalar":
            scalar_ok = check_scalar_answer(old.get("output"), case.expected_answer)
        else:
            png_path = rescore_dir / f"{case.id}.png"
            src_path = PROJECT_ROOT / case.image
            if png_path.exists() and src_path.exists():
                in_img = load_input_image(src_path, max_side=max_size)
                with Image.open(png_path) as p_raw:
                    out_img = p_raw.convert("RGB")
                image_ok, changed_pct, _ = check_image_output(out_img, in_img)
            else:
                image_ok = bool(old.get("answer_correct", False))

        m = CaseResultMetrics(
            case_id=case.id,
            category=case.category,
            expected_type=case.expected_type,
            in_scope=case.in_scope,
            execution_success=True,
            scalar_correct=scalar_ok,
            image_valid=image_ok,
            changed_pixel_pct=changed_pct,
            outside_mask_unchanged_pct=None,
            ops_matched=check_ops_matched(used_ops_set, case.expected_ops),
            is_compositional=len(non_res_ops) >= 2,
            num_steps=len(non_res_ops),
            retries_used=int(old.get("retries_used", 0)),
            planner_model=str(old.get("planner_model", "")),
            cache_hit=bool(old.get("cache_hit", False)),
            api_calls=int(old.get("api_calls", 0)),
            perception_api_calls=int(old.get("perception_api_calls", 0)),
            raw_gen_ms=float(old.get("raw_gen_ms", 0.0)),
            gen_ms=float(old.get("gen_ms", 0.0)),
            vision_ms=float(old.get("vision_ms", 0.0)),
            fpi_ms=float(old.get("fpi_ms", 0.0)),
            total_ms=float(old.get("total_ms", 0.0)),
            used_ops=tuple(sorted(used_ops_set)),
        )
        results.append(m)
        detailed_rows.append(_case_metrics_to_row(m, old.get("program"), old.get("output")))

    summary = _save_report(out_dir, results, detailed_rows, filename="baseline_rescored.json")
    _print_summary(f"Baseline Rescored Offline ({rescore_path.name})", summary)
    print(f"Report saved to: {out_dir / 'baseline_rescored.json'}", flush=True)
    return 0


def main() -> int:
    """CLI entrypoint for dry-run validation, offline rescoring, and full benchmark evaluation."""
    ap = argparse.ArgumentParser(description="Run the VisProg FPI evaluation suite.")
    ap.add_argument("--benchmark", default="eval/benchmark.json", help="Path to the benchmark cases JSON.")
    ap.add_argument("--out-dir", default="outputs/eval", help="Output directory for results and HTML traces.")
    ap.add_argument("--category", default=None, help="Filter cases by a specific category.")
    ap.add_argument("--limit", type=int, default=0, help="Limit number of cases to run (0 = all).")
    ap.add_argument("--start", type=int, default=1, help="1-based starting case index.")
    ap.add_argument("--resume", action="store_true", help="Skip cases already saved in `results.json`.")
    ap.add_argument("--redo", default="", help="Comma-separated case IDs to force re-execution with --resume.")
    ap.add_argument("--dry-run", action="store_true", help="Validate benchmark JSON and images without loading models or API.")
    ap.add_argument("--rescore", default="", help="Rescore a historical `results.json` offline under current metrics.")
    ap.add_argument(
        "--max-size",
        type=int,
        default=settings.max_image_side,
        help="Maximum longest side (px) when loading images (0 disables resizing; default: 1600).",
    )
    ap.add_argument(
        "--planner-delay",
        type=float,
        default=settings.planner_min_interval_s,
        help="Minimum interval in seconds between consecutive Gemini planner calls.",
    )
    ap.add_argument(
        "--replace-candidates",
        type=int,
        default=settings.replace_num_candidates,
        help="Number of candidates (1..4) generated and ranked via SigLIP in REPLACE (default: 4).",
    )
    args = ap.parse_args()

    bench_path = PROJECT_ROOT / args.benchmark
    cases = load_cases(bench_path, category_filter=args.category)
    if args.limit > 0:
        cases = cases[: args.limit]

    if not cases:
        print(f"No populated cases found in {bench_path}.", flush=True)
        return 0

    if args.dry_run:
        return _dry_run(cases, bench_path)

    out_dir = PROJECT_ROOT / args.out_dir
    if args.rescore:
        return _rescore_offline(cases, Path(args.rescore), out_dir, max_size=args.max_size)

    set_min_interval(args.planner_delay)

    from src.engine import ProgramGenerator, ProgramInterpreter
    from src.models import _empty_cuda_cache
    from src.ops import build_registry

    out_dir.mkdir(parents=True, exist_ok=True)
    case_map = {c.id: c for c in cases}
    redo_ids = {s.strip() for s in args.redo.split(",") if s.strip()}
    results: list[CaseResultMetrics] = []
    detailed_rows: list[dict] = []
    done_ids: set[str] = set()
    report_path = out_dir / "results.json"

    if args.resume and report_path.exists():
        prev = json.loads(report_path.read_text(encoding="utf-8"))
        retried = 0
        for r in prev.get("cases", []):
            cid = str(r["id"])
            if cid in redo_ids or not bool(r.get("execution_success", False)):
                retried += 1
                continue
            if cid in done_ids:
                continue
            done_ids.add(cid)
            detailed_rows.append(r)
            results.append(_row_to_case_metrics(r, case_map=case_map))
        print(
            f"[resume] Loaded {len(done_ids)} successful case(s) from {report_path}"
            + (f" ({retried} EXEC_ERR will be re-executed)." if retried else "."),
            flush=True,
        )

    reg = build_registry(include_vision=True)
    if "REPLACE" in reg:
        reg["REPLACE"].num_candidates = clamp_replace_candidates(args.replace_candidates)
    gen = ProgramGenerator(registry=reg)
    interp = ProgramInterpreter(registry=reg)

    for idx, case in enumerate(cases, start=1):
        if idx < args.start:
            continue
        if args.resume and case.id in done_ids:
            print(f"[{idx}/{len(cases)}] {case.id}: already completed (skipping).", flush=True)
            continue

        img_path = PROJECT_ROOT / case.image
        img = load_input_image(img_path, max_side=args.max_size)

        print(f"[{idx}/{len(cases)}] {case.id}: {case.question}", flush=True)
        res = None
        try:
            res = interp.run_with_self_correction(gen, case.question, {"IMAGE": img}, max_retries=2, inspect=True)
            (out_dir / f"{case.id}.html").write_text(res.html_trace, encoding="utf-8")
            if isinstance(res.final_output, Image.Image):
                res.final_output.save(out_dir / f"{case.id}.png")
            if len(res.generative_candidates) > 1:
                for ci, cand_img in enumerate(res.generative_candidates, start=1):
                    if isinstance(cand_img, Image.Image):
                        cand_img.save(out_dir / f"{case.id}_cand_{ci}.png")
        except Exception as exc:
            print(f"  [ERROR] {exc}", flush=True)

        m = evaluate_execution(case, res, img)
        results.append(m)
        detailed_rows.append(
            _case_metrics_to_row(m, res.program if res else None, res.final_output if res else None)
        )
        done_ids.add(case.id)
        _save_report(out_dir, results, detailed_rows)
        _export_visual_review_csv(out_dir, cases, detailed_rows)

        ok = m.scalar_correct if m.expected_type == "scalar" else m.image_valid
        status = "OK" if (m.execution_success and ok) else ("ANS_ERR" if m.execution_success else "EXEC_ERR")
        print(
            f"  -> {status} | ops={m.ops_matched} | retries={m.retries_used} | "
            f"api={m.api_calls} ({m.planner_model}) | {round(m.total_ms, 1)} ms",
            flush=True,
        )
        res = None
        img = None
        gc.collect()
        _empty_cuda_cache()

    summary = _save_report(out_dir, results, detailed_rows)
    _export_visual_review_csv(out_dir, cases, detailed_rows)
    _print_summary("Evaluation Summary", summary)
    print(f"Report saved to: {out_dir / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
