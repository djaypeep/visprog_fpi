"""Gemini API client, HTTP timeout/retry fallback, and call counter."""

import re
import time
from typing import Any
from .config import settings

_EXHAUSTED_MODELS: set[str] = set()
_API_CALLS: int = 0
_MIN_INTERVAL_S: float | None = None
_LAST_CALL_MONOTONIC: float = 0.0
_RETRY_DELAY_RE = re.compile(
    r"(?:retry\s+in\s+|['\"]retryDelay['\"]\s*:\s*['\"])(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)


def set_min_interval(seconds: float | None) -> None:
    """Override the minimum interval (seconds) enforced between consecutive Gemini HTTP calls."""
    global _MIN_INTERVAL_S
    _MIN_INTERVAL_S = None if seconds is None else max(0.0, float(seconds))


def get_min_interval() -> float:
    """Return the active minimum interval (seconds) between consecutive Gemini HTTP calls."""
    if _MIN_INTERVAL_S is not None:
        return _MIN_INTERVAL_S
    return max(0.0, float(settings.planner_min_interval_s))


def _pace_api_call() -> None:
    """Sleep if needed so consecutive Gemini HTTP requests respect the configured pacing interval."""
    global _LAST_CALL_MONOTONIC
    min_gap = get_min_interval()
    now = time.monotonic()
    if min_gap > 0.0 and _LAST_CALL_MONOTONIC > 0.0:
        remaining = min_gap - (now - _LAST_CALL_MONOTONIC)
        if remaining > 0.0:
            time.sleep(remaining)
    _LAST_CALL_MONOTONIC = time.monotonic()


def _extract_retry_delay_s(raw_msg: str) -> float | None:
    """Extract server-suggested retry delay in seconds from a 429 error message."""
    match = _RETRY_DELAY_RE.search(raw_msg)
    return float(match.group(1)) if match else None


def reset_api_calls() -> None:
    """Reset the process-wide Gemini HTTP request counter."""
    global _API_CALLS
    _API_CALLS = 0


def get_api_calls() -> int:
    """Return the number of Gemini HTTP requests attempted since last reset."""
    return _API_CALLS


def _is_daily_quota_error(msg_upper: str) -> bool:
    """Identify hard per-day quota exhaustion errors for session-level skipping."""
    if "429" not in msg_upper and "RESOURCE_EXHAUSTED" not in msg_upper:
        return False
    return any(
        tok in msg_upper
        for tok in ("PERDAY", "PER_DAY", "REQUESTS PER DAY", "TOKENS PER DAY", "LIMIT: 0", "QUOTAVALUE': '0'")
    )


def build_genai_client(api_key: str, timeout_ms: int = 45_000) -> Any:
    """Create a Google GenAI client with an explicit HTTP timeout."""
    from google import genai
    from google.genai import types

    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))


def call_gemini_with_fallback(
    contents: Any,
    *,
    task_label: str,
    timeout_ms: int = 45_000,
    max_attempts: int = 2,
) -> tuple[str, str]:
    """Call `generate_content` across fallback models and return `(text, model_used)`."""
    global _API_CALLS

    if not settings.gemini_api_key:
        raise RuntimeError(f"GEMINI_API_KEY not configured for {task_label}.")

    client = build_genai_client(settings.gemini_api_key, timeout_ms=timeout_ms)
    errors: list[str] = []

    for model in settings.fallback_models:
        if model in _EXHAUSTED_MODELS:
            errors.append(f"{model}: daily quota exhausted in session (skipped)")
            continue
        attempt = 0
        limit = max_attempts
        while attempt < limit:
            attempt += 1
            _pace_api_call()
            _API_CALLS += 1
            try:
                resp = client.models.generate_content(model=model, contents=contents)
                return (resp.text or "").strip(), model
            except Exception as exc:
                raw_exc = str(exc)
                errors.append(f"{model}#t{attempt}: {exc}")
                msg = raw_exc.upper()
                first_line = (raw_exc.splitlines() or [""])[0][:120]
                print(
                    f"  [{task_label}] error in {model} (t{attempt}/{limit}): {first_line}",
                    flush=True,
                )
                if _is_daily_quota_error(msg):
                    # Session-level circuit breaker: skip this model on subsequent calls today.
                    _EXHAUSTED_MODELS.add(model)
                    print(
                        f"  [{task_label}] {model} marked exhausted today (skipping subsequent cases).",
                        flush=True,
                    )
                    break
                # Distinguish per-minute rate limits (respect server retryDelay) from 5xx/timeout backoff.
                is_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg
                if is_rate_limit:
                    limit = max(limit, 4)
                transient = is_rate_limit or any(
                    c in msg
                    for c in (
                        "503", "504", "UNAVAILABLE",
                        "DEADLINE_EXCEEDED", "TIMEOUT", "TIMED OUT",
                    )
                )
                if attempt < limit and transient:
                    if is_rate_limit:
                        parsed = _extract_retry_delay_s(raw_exc)
                        wait_s = min(max((parsed + 2.0) if parsed is not None else 15.0, 5.0), 65.0)
                        print(
                            f"  [{task_label}] RPM rate limit on {model}; sleeping {wait_s:.1f}s before retry...",
                            flush=True,
                        )
                    else:
                        wait_s = 1.5 * (2 ** (attempt - 1))
                    time.sleep(wait_s)
                    continue
                break

    raise RuntimeError(f"Gemini call failed in {task_label}:\n- " + "\n- ".join(errors))
