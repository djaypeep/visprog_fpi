"""Unit tests for LLM failover, HTTP call counting, persistent disk cache, and self-correction."""

from dataclasses import replace
from types import SimpleNamespace
from PIL import Image

import src.engine as engine_mod
import src.llm as llm_mod
from src.engine import ExecutionResult, GenerationOutput, ProgramGenerator, ProgramInterpreter
from src.ops import build_registry


def test_call_gemini_with_fallback_and_call_counting(monkeypatch) -> None:
    llm_mod._EXHAUSTED_MODELS.clear()
    llm_mod.reset_api_calls()
    monkeypatch.setattr(
        llm_mod,
        "settings",
        replace(llm_mod.settings, gemini_api_key="dummy-key", fallback_models=("m1", "m2", "m3")),
    )
    monkeypatch.setattr(llm_mod.time, "sleep", lambda _: None)

    seen: list[str] = []

    class FakeClient:
        class models:
            @staticmethod
            def generate_content(model, contents):
                seen.append(model)
                if model == "m1":
                    raise RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier")
                if model == "m2":
                    raise RuntimeError("503 UNAVAILABLE")
                return SimpleNamespace(text="ok-from-m3")

    monkeypatch.setattr(llm_mod, "build_genai_client", lambda api_key, timeout_ms=45_000: FakeClient())
    out, model_used = llm_mod.call_gemini_with_fallback("ping", task_label="test", max_attempts=2)
    assert out == "ok-from-m3"
    assert model_used == "m3"
    assert seen == ["m1", "m2", "m2", "m3"]
    assert llm_mod.get_api_calls() == 4

    seen.clear()
    llm_mod.reset_api_calls()
    out2, model_used2 = llm_mod.call_gemini_with_fallback("ping2", task_label="test", max_attempts=2)
    assert out2 == "ok-from-m3"
    assert model_used2 == "m3"
    assert seen == ["m2", "m2", "m3"]
    assert llm_mod.get_api_calls() == 3
    llm_mod._EXHAUSTED_MODELS.clear()


def test_program_generator_persistent_disk_cache_and_invalidation(monkeypatch, tmp_path) -> None:
    cache_file = tmp_path / "program_cache.json"
    reg = build_registry(include_vision=False)
    calls = 0

    def fake_gemini(prompt: str) -> tuple[str, str]:
        nonlocal calls
        calls += 1
        return "F = RESULT(var=IMAGE)", "gemini-3.8-flash"

    gen1 = ProgramGenerator(registry=reg, use_cache=True, cache_path=cache_file)
    monkeypatch.setattr(gen1, "_call_gemini", fake_gemini)
    out1 = gen1.generate_with_meta("Apply gray filter", ("IMAGE",))
    assert out1.cache_hit is False
    assert out1.planner_model == "gemini-3.8-flash"
    assert calls == 1
    assert cache_file.exists()

    # A brand-new ProgramGenerator instance hits the JSON disk cache with zero API calls
    gen2 = ProgramGenerator(registry=reg, use_cache=True, cache_path=cache_file)
    monkeypatch.setattr(gen2, "_call_gemini", lambda p: (_ for _ in ()).throw(AssertionError("API must not run")))
    out2 = gen2.generate_with_meta("Apply gray filter", ("IMAGE",))
    assert out2.cache_hit is True
    assert out2.program == "F = RESULT(var=IMAGE)"
    assert out2.planner_model == "gemini-3.8-flash"
    assert out2.raw_gen_ms >= 0.0
    assert out2.gen_ms == 0.0

    # Changing a module signature invalidates the SHA-256 key automatically
    reg_changed = build_registry(include_vision=False)
    reg_changed["RESULT"].signature = "RESULT(var: Any, changed: bool = False) -> Any"
    gen3 = ProgramGenerator(registry=reg_changed, use_cache=True, cache_path=cache_file)
    monkeypatch.setattr(gen3, "_call_gemini", fake_gemini)
    out3 = gen3.generate_with_meta("Apply gray filter", ("IMAGE",))
    assert out3.cache_hit is False
    assert calls == 2


def test_self_correction_tracks_attempts_and_api_calls(monkeypatch, tmp_path) -> None:
    reg = build_registry(include_vision=False)
    gen = ProgramGenerator(registry=reg, use_cache=False, cache_path=tmp_path / "unused.json")
    attempt_calls = 0

    def fake_call(prompt: str) -> tuple[str, str]:
        nonlocal attempt_calls
        attempt_calls += 1
        llm_mod._API_CALLS += 1
        if attempt_calls == 1:
            return "A = COUNT(region=MISSING)\nF = RESULT(var=A)", "gemini-4-hydrogen"
        return "A = COUNT(region=BOX0)\nF = RESULT(var=A)", "gemini-3.8-flash"

    monkeypatch.setattr(gen, "_call_gemini", fake_call)
    interp = ProgramInterpreter(registry=reg)
    from src.regions import Region

    res = interp.run_with_self_correction(
        gen,
        "how many?",
        {"IMAGE": Image.new("RGB", (20, 20)), "BOX0": [Region(box=(0, 0, 10, 10))]},
        max_retries=2,
    )
    assert res.final_output == 1
    assert res.attempts == 2
    assert len(res.program_history) == 2
    assert res.planner_model == "gemini-3.8-flash"
    assert res.api_calls == 2
    assert res.perception_api_calls == 0
    assert res.cache_hit is False


def test_call_gemini_respects_rpm_429_retry_delay(monkeypatch) -> None:
    llm_mod._EXHAUSTED_MODELS.clear()
    llm_mod.reset_api_calls()
    monkeypatch.setattr(
        llm_mod,
        "settings",
        replace(llm_mod.settings, gemini_api_key="dummy-key", fallback_models=("m1",)),
    )
    sleeps: list[float] = []
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: sleeps.append(s))

    attempts = 0

    class FakeClient:
        class models:
            @staticmethod
            def generate_content(model, contents):
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    raise RuntimeError(
                        "429 RESOURCE_EXHAUSTED GenerateRequestsPerMinutePerProjectPerModel-FreeTier. "
                        "Please retry in 17.5s."
                    )
                return SimpleNamespace(text="ok")

    monkeypatch.setattr(llm_mod, "build_genai_client", lambda api_key, timeout_ms=45_000: FakeClient())
    out, model_used = llm_mod.call_gemini_with_fallback("ping", task_label="test", max_attempts=2)
    assert (out, model_used) == ("ok", "m1")
    assert "m1" not in llm_mod._EXHAUSTED_MODELS
    assert sleeps == [19.5]
    assert llm_mod.get_api_calls() == 2


def test_cuda_oom_clears_cache_without_wasting_llm_retries(monkeypatch, tmp_path) -> None:
    reg = build_registry(include_vision=False)
    gen = ProgramGenerator(registry=reg, use_cache=False, cache_path=tmp_path / "unused.json")
    llm_calls = 0

    def fake_call(prompt: str) -> tuple[str, str]:
        nonlocal llm_calls
        llm_calls += 1
        llm_mod._API_CALLS += 1
        return "F = RESULT(var=IMAGE)", "gemini-3.5-flash-lite"

    monkeypatch.setattr(gen, "_call_gemini", fake_call)
    interp = ProgramInterpreter(registry=reg)

    cache_clears = 0
    monkeypatch.setattr(engine_mod, "_empty_cuda_cache", lambda: exec_inc())

    def exec_inc() -> None:
        nonlocal cache_clears
        cache_clears += 1

    exec_calls = 0

    def fake_execute(program_text: str, initial_state: dict, inspect: bool = True) -> ExecutionResult:
        nonlocal exec_calls
        exec_calls += 1
        if exec_calls == 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 118.00 MiB")
        return ExecutionResult(final_output="ok", state={}, program=program_text)

    monkeypatch.setattr(interp, "execute", fake_execute)
    res = interp.run_with_self_correction(
        gen,
        "check",
        {"IMAGE": Image.new("RGB", (20, 20))},
        max_retries=2,
        inspect=False,
    )
    assert res.final_output == "ok"
    assert llm_calls == 1
    assert res.api_calls == 1
    assert cache_clears == 1
    assert exec_calls == 2


def test_call_gemini_enforces_planner_pacing_interval(monkeypatch) -> None:
    llm_mod._EXHAUSTED_MODELS.clear()
    llm_mod.reset_api_calls()
    llm_mod._LAST_CALL_MONOTONIC = 0.0
    llm_mod.set_min_interval(3.0)
    monkeypatch.setattr(
        llm_mod,
        "settings",
        replace(llm_mod.settings, gemini_api_key="dummy-key", fallback_models=("m1",)),
    )
    now = [100.0]
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return now[0]

    def fake_sleep(s: float) -> None:
        sleeps.append(round(s, 3))
        now[0] += s

    monkeypatch.setattr(llm_mod.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(llm_mod.time, "sleep", fake_sleep)

    class FakeClient:
        class models:
            @staticmethod
            def generate_content(model, contents):
                return SimpleNamespace(text="ok")

    monkeypatch.setattr(llm_mod, "build_genai_client", lambda api_key, timeout_ms=45_000: FakeClient())
    try:
        llm_mod.call_gemini_with_fallback("p1", task_label="test")
        now[0] += 1.0  # only 1s elapsed since previous call; must sleep 2.0s
        llm_mod.call_gemini_with_fallback("p2", task_label="test")
        assert sleeps == [2.0]
    finally:
        llm_mod.set_min_interval(None)
        llm_mod._LAST_CALL_MONOTONIC = 0.0
