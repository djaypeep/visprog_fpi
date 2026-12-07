"""Program generator (with persistent disk cache) and interpreter with self-correction."""

from dataclasses import dataclass, field
import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Any
from .config import PROJECT_ROOT, settings
from .dsl import VarRef, clean_program, parse_program, validate_program
from .llm import call_gemini_with_fallback, get_api_calls, reset_api_calls
from .models import _empty_cuda_cache
from .ops import BaseModule, build_registry, describe_modules
from .prompts import PROMPT_VERSION, build_prompt
from .vis import render_trace_html


@dataclass(frozen=True)
class GenerationOutput:
    """Planner output and latency telemetry (`raw_gen_ms` = cold API latency, `gen_ms` = wall time)."""

    program: str
    planner_model: str
    raw_gen_ms: float
    gen_ms: float
    cache_hit: bool


@dataclass
class ExecutionResult:
    """End-to-end execution result, Visual Rationale HTML, and API/latency telemetry.

    Tracks `api_calls` (total Gemini HTTP requests) separately from `perception_api_calls`
    (expected to remain 0 for the 100% local vision stack).
    """

    final_output: Any
    state: dict[str, Any]
    program: str
    html_trace: str = ""
    planner_model: str = ""
    cache_hit: bool = False
    raw_gen_ms: float = 0.0
    gen_ms: float = 0.0
    exec_ms: float = 0.0
    total_ms: float = 0.0
    attempts: int = 1
    program_history: list[str] = field(default_factory=list)
    api_calls: int = 0
    perception_api_calls: int = 0
    step_times_ms: list[tuple[str, float]] = field(default_factory=list)
    generative_candidates: list[Any] = field(default_factory=list)


def _is_cuda_oom(exc: BaseException) -> bool:
    """Detect PyTorch CUDA out-of-memory errors so retries free VRAM instead of re-prompting LLM."""
    return exc.__class__.__name__ == "OutOfMemoryError" or "cuda out of memory" in str(exc).lower()


class ProgramGenerator:
    """Generates DSL programs via Gemini API with a persistent SHA-256 disk cache."""

    def __init__(
        self,
        registry: dict[str, BaseModule] | None = None,
        use_cache: bool = True,
        cache_path: Path | str | None = None,
    ) -> None:
        self.registry = registry if registry is not None else build_registry()
        self.use_cache = use_cache
        if cache_path is None:
            cfg_path = Path(settings.program_cache_path)
            self.cache_path = cfg_path if cfg_path.is_absolute() else PROJECT_ROOT / cfg_path
        else:
            self.cache_path = Path(cache_path)
        self._cache: dict[str, dict[str, Any]] = {}
        if self.use_cache and self.cache_path.exists():
            try:
                loaded = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._cache = loaded
            except Exception:
                self._cache = {}

    def _save_cache(self) -> None:
        """Persist the program cache atomically via a temporary `.tmp` file rename."""
        if not self.use_cache:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(self._cache, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(self.cache_path)

    def _cache_key(self, question: str, modules_doc: str, image_vars: tuple[str, ...]) -> str:
        """Hash `(PROMPT_VERSION, modules_doc, image_vars, question)` so schema changes auto-invalidate cache."""
        payload = f"{PROMPT_VERSION}\n{modules_doc}\n{','.join(image_vars)}\n{question.strip()}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _call_gemini(self, prompt: str) -> tuple[str, str]:
        raw, model_used = call_gemini_with_fallback(prompt, task_label="ProgramGenerator")
        return clean_program(raw), model_used

    def generate_with_meta(
        self,
        question: str,
        image_vars: tuple[str, ...] = ("IMAGE",),
        error_feedback: str | None = None,
        previous_program: str | None = None,
    ) -> GenerationOutput:
        """Generate a DSL program with cache-hit and latency metadata (bypassing cache on retries)."""
        modules_doc = describe_modules(self.registry)
        is_initial = not error_feedback and not previous_program
        key = self._cache_key(question, modules_doc, tuple(image_vars))

        if self.use_cache and is_initial and key in self._cache:
            entry = self._cache[key]
            return GenerationOutput(
                program=str(entry["program"]),
                planner_model=str(entry.get("planner_model", "cache")),
                raw_gen_ms=float(entry.get("raw_gen_ms", 0.0)),
                gen_ms=0.0,
                cache_hit=True,
            )

        prompt = build_prompt(question, modules_doc, image_vars=image_vars)
        if error_feedback and previous_program:
            prompt += (
                f"\n\nThe previous program failed:\n{previous_program}\n"
                f"Error: {error_feedback}\nFix it and return ONLY the valid program:"
            )

        t0 = time.perf_counter()
        prog, model_used = self._call_gemini(prompt)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if self.use_cache and is_initial:
            self._cache[key] = {
                "program": prog,
                "planner_model": model_used,
                "raw_gen_ms": round(elapsed_ms, 2),
            }
            self._save_cache()

        return GenerationOutput(
            program=prog,
            planner_model=model_used,
            raw_gen_ms=elapsed_ms,
            gen_ms=elapsed_ms,
            cache_hit=False,
        )

    def generate(
        self,
        question: str,
        image_vars: tuple[str, ...] = ("IMAGE",),
        error_feedback: str | None = None,
        previous_program: str | None = None,
    ) -> str:
        return self.generate_with_meta(
            question,
            image_vars=image_vars,
            error_feedback=error_feedback,
            previous_program=previous_program,
        ).program


class ProgramInterpreter:
    """Validates and executes DSL programs, rendering a stateless HTML Visual Rationale."""

    def __init__(self, registry: dict[str, BaseModule] | None = None) -> None:
        self.registry = registry if registry is not None else build_registry()

    def execute(
        self,
        program_text: str,
        initial_state: dict[str, Any],
        inspect: bool = True,
    ) -> ExecutionResult:
        state = dict(initial_state)
        steps = parse_program(program_text)
        validate_program(
            steps,
            self.registry,
            initial_vars=tuple(state.keys()),
        )

        trace_items: list[dict[str, Any]] = []
        step_times: list[tuple[str, float]] = []
        gen_candidates: list[Any] = []
        t0_all = time.perf_counter()
        last_out: Any = None

        for idx, s in enumerate(steps, start=1):
            mod = self.registry[s.op_name]
            resolved = {
                k: (state[v.name] if isinstance(v, VarRef) else v)
                for k, v in s.args.items()
            }
            t0 = time.perf_counter()
            last_out = mod.execute(resolved, state, s.target)
            ms = (time.perf_counter() - t0) * 1000.0
            state[s.target] = last_out
            step_times.append((s.op_name, ms))
            cands = mod.get_candidates()
            if cands:
                gen_candidates = cands
            if inspect:
                trace_items.append({
                    "idx": idx,
                    "raw": s.raw_line,
                    "ms": ms,
                    "html": mod.html(resolved, last_out, state, s.target),
                })

        exec_ms = (time.perf_counter() - t0_all) * 1000.0
        html_trace = render_trace_html(trace_items, exec_ms) if inspect else ""
        return ExecutionResult(
            final_output=last_out,
            state=state,
            program=program_text,
            html_trace=html_trace,
            exec_ms=exec_ms,
            total_ms=exec_ms,
            step_times_ms=step_times,
            generative_candidates=gen_candidates,
        )

    def run_with_self_correction(
        self,
        generator: ProgramGenerator,
        question: str,
        initial_state: dict[str, Any],
        max_retries: int = 2,
        inspect: bool = True,
    ) -> ExecutionResult:
        """Generate, validate, and execute with up to `max_retries` self-correction attempts."""
        reset_api_calls()
        image_vars = tuple(initial_state.keys())
        history: list[str] = []
        total_gen_ms = 0.0
        total_raw_gen_ms = 0.0
        planner_calls = 0

        def _call_gen(err: str | None = None, prev: str | None = None) -> GenerationOutput:
            nonlocal total_gen_ms, total_raw_gen_ms, planner_calls
            before = get_api_calls()
            out = generator.generate_with_meta(
                question,
                image_vars=image_vars,
                error_feedback=err,
                previous_program=prev,
            )
            planner_calls += get_api_calls() - before
            total_gen_ms += out.gen_ms
            total_raw_gen_ms += out.raw_gen_ms
            history.append(out.program)
            return out

        gen_out = _call_gen()
        last_err: Exception | None = None
        oom_retried = False

        for attempt in range(1, max_retries + 2):
            try:
                res = self.execute(gen_out.program, initial_state, inspect=inspect)
                total_calls = get_api_calls()
                res.planner_model = gen_out.planner_model
                res.cache_hit = gen_out.cache_hit and len(history) == 1
                res.raw_gen_ms = total_raw_gen_ms
                res.gen_ms = total_gen_ms
                res.total_ms = total_gen_ms + res.exec_ms
                res.attempts = attempt
                res.program_history = list(history)
                res.api_calls = total_calls
                res.perception_api_calls = max(0, total_calls - planner_calls)
                return res
            except Exception as exc:
                last_err = exc
                if _is_cuda_oom(exc):
                    # Hardware OOM: flush CUDA cache and retry the same program once without wasting an LLM call.
                    gc.collect()
                    _empty_cuda_cache()
                    if not oom_retried and attempt <= max_retries:
                        oom_retried = True
                        continue
                    break
                # DSL/runtime error: feed back the failed program and exception to the LLM planner.
                if attempt <= max_retries:
                    gen_out = _call_gen(err=str(exc), prev=gen_out.program)

        raise RuntimeError(f"Program failed after self-correction: {last_err}")
