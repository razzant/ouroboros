"""Focused regression tests for FrontierHarness v1.1 & Ouroboros core/adapter improvements (S1–S6 + W1 fixes)."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_s1_fresh_install_keeps_low_on_first_save_and_continuation_while_existing_silent_file_keeps_max(tmp_path, monkeypatch):
    from ouroboros import composer_cognition, config as cfg, settings_integrity as si

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    settings_path = data_dir / "settings.json"
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir, raising=True)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path, raising=True)
    monkeypatch.delenv("OUROBOROS_CONTEXT_MODE", raising=False)
    monkeypatch.delenv("OUROBOROS_CONTEXT_MODE_AUTO_LOW", raising=False)
    cfg.reset_runtime_mode_baseline_for_tests()

    # 1. Brand-new install (no settings.json): Low across config, owner mode, Main cognition, and captured task cognition.
    loaded_fresh = cfg.load_settings()
    assert loaded_fresh["OUROBOROS_CONTEXT_MODE"] == "low"
    assert cfg.get_context_mode() == "low"
    assert cfg.get_owner_context_mode() == "low"
    main_cog = composer_cognition.main_cognition(loaded_fresh)
    assert main_cog["context_mode"] == "low"
    assert composer_cognition.new_room_cognition(main_cog)["context_mode"] == "max"

    with si.task_settings_scope(si.task_settings_snapshot(loaded_fresh, {})):
        assert cfg.get_context_mode() == "low"
        assert cfg.get_owner_context_mode() == "low"
        assert si.captured_cognition()["context_mode"] == "low"

    # 2. First generic save on a brand-new wizardless install keeps Low in force (Opus F1 + Astra #7).
    cfg.save_settings({**loaded_fresh, "TOTAL_BUDGET": 25})
    saved_first = json.loads(settings_path.read_text(encoding="utf-8"))
    assert saved_first["TOTAL_BUDGET"] == 25
    assert saved_first["OUROBOROS_CONTEXT_MODE"] == "low"
    assert saved_first["OUROBOROS_CONTEXT_MODE_AUTO_LOW"] == "false"
    assert cfg.get_context_mode() == "low"
    assert cfg.get_owner_context_mode() == "low"

    # 3. Pre-existing silent settings.json ({}): stays Max, and an unrelated save keeps silence silent.
    settings_path.write_text(json.dumps({"TOTAL_BUDGET": 50}), encoding="utf-8")
    loaded_existing = cfg.load_settings()
    assert loaded_existing["OUROBOROS_CONTEXT_MODE"] == "max"
    assert cfg.get_context_mode() == "max"
    assert cfg.get_owner_context_mode() == "max"
    assert composer_cognition.main_cognition(loaded_existing)["context_mode"] == "max"

    loaded_existing["TOTAL_BUDGET"] = 75
    cfg.save_settings(loaded_existing)
    saved = json.loads(settings_path.read_text(encoding="utf-8"))
    assert saved["TOTAL_BUDGET"] == 75
    assert "OUROBOROS_CONTEXT_MODE" not in saved
    assert "OUROBOROS_DESKTOP_KEEP_RUNNING" not in saved

    # 4. Unprivileged agent write trying to lower an existing silent file from Max -> Low is STILL refused.
    with pytest.raises(PermissionError, match="OUROBOROS_CONTEXT_MODE lowering refused"):
        cfg.save_settings({"OUROBOROS_CONTEXT_MODE": "low"})


def test_s2_resident_body_map_carries_design_pointer_for_external_folders():
    from ouroboros.reference_books import body_map, load_reference_book

    repo_root = Path(__file__).resolve().parent.parent
    rendered = body_map(load_reference_book(repo_root, "architecture"), load_reference_book(repo_root, "development"))[0].text
    assert "`docs/DESIGN.md`" in rendered
    assert "widgets in my design" in rendered
    assert "context_requires_self_body_docs=True" in rendered


def test_s3_main_two_clock_stream_completes_inside_reserve_and_cuts_at_deadline(tmp_path, monkeypatch):
    from ouroboros import deadline_utils, llm_stream, model_wait, usage_accounting as ua
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted

    clock = [100.0]
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(clock[0], timezone.utc))

    def iso(ts: float) -> str:
        return datetime.fromtimestamp(ts, timezone.utc).isoformat()

    # Main's two-clock kwargs: caller_deadline_ts = 300, caller_dispatch_deadline_ts = 180 (300 - 120 reserve).
    kw = deadline_utils.main_deadline_kwargs(300.0, 120.0, None)
    assert kw == {"caller_deadline_ts": 300.0, "caller_dispatch_deadline_ts": 180.0}

    class _DripResponse:
        status_code = 200
        headers = {"content-type": "text/event-stream"}

        def __init__(self, ticks: list[float]):
            self._ticks = ticks
            self.closed = False

        def iter_bytes(self):
            for idx, tick in enumerate(self._ticks):
                clock[0] = tick
                yield (
                    f'data: {{"id":"gen-1","choices":[{{"index":0,"delta":{{"content":"t{idx}"}}}}]}}\n\n'
                ).encode("utf-8")
            yield b'data: {"id":"gen-1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'

        async def aiter_bytes(self):
            for chunk in self.iter_bytes():
                yield chunk

        def close(self):
            self.closed = True

        async def aclose(self):
            self.closed = True

    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="t1", root_task_id="t1")):
        task = {"id": "t1", "root_task_id": "t1", "deadline_at": iso(300.0)}
        with model_wait.task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=None, worker_slot_held=False), \
                model_wait.calendar_scope(iso(kw["caller_deadline_ts"]), dispatch_only=False), \
                model_wait.calendar_scope(iso(kw["caller_dispatch_deadline_ts"]), dispatch_only=True):
            # Admitted before 180, finishes at 250 inside the 300 task deadline: succeeds cleanly!
            assembled = llm_stream.consume_stream(_DripResponse([120.0, 190.0, 250.0]))
            assert assembled.body["choices"][0]["message"]["content"] == "t0t1t2"

            # Drip past 300 cuts immediately with PhysicalDispatchInterrupted("deadline") on both sync & async.
            clock[0] = 100.0
            with pytest.raises(PhysicalDispatchInterrupted) as sync_exc:
                llm_stream.consume_stream(_DripResponse([120.0, 301.0]))
            assert sync_exc.value.control_reason == "deadline"

            clock[0] = 100.0
            with pytest.raises(PhysicalDispatchInterrupted) as async_exc:
                asyncio.run(llm_stream.consume_stream_async(_DripResponse([120.0, 305.0])))
            assert async_exc.value.control_reason == "deadline"


def test_s4_subagent_density_pinned_openrouter_probe_and_seed_capabilities(tmp_path, monkeypatch):
    from devtools.benchmarks.terminal_bench import container_task_runner, harbor_installed_agent as tb_agent
    from ouroboros import capability_evidence as ce, config as cfg, deadline_utils, pricing, response_limits
    from ouroboros.llm_pricing import _endpoint_pricing_schedule

    # 1. Subagent child inherits owner_turn witness, NOT sibling nanny witness, and own_wake stays isolated (Astra #11).
    ce.record_token_density(
        tmp_path, "z-ai/glm-5.3-flash", prompt_chars=120_000, prompt_tokens=45_000,
        route_fp="route-glm", basis=ce.MAIN_DENSITY_BASIS, view_kind="owner_turn",
    )
    ce.record_token_density(
        tmp_path, "z-ai/glm-5.3-flash", prompt_chars=120_000, prompt_tokens=54_000,
        route_fp="route-glm", basis=ce.MAIN_DENSITY_BASIS, view_kind="nanny",
    )
    child_density, child_source = ce.resolve_main_token_density(
        tmp_path, "route-glm", "z-ai/glm-5.3-flash", estimate_tokens=30_000, view_kind="child",
    )
    assert child_source == "fresh_route_usage" and child_density == pytest.approx(45_000 / 30_000)
    assert ce.resolve_main_token_density(
        tmp_path, "route-glm", "z-ai/glm-5.3-flash", estimate_tokens=30_000, view_kind="own_wake",
    ) == (1.0, "cold_estimate")

    # 2. Pinned OpenRouter `only` with `allow_fallbacks: false` is cache-only on hot path & flows through probe_response_limit (Astra #8, #10).
    fetch_calls = []
    fake_catalog = {
        "google-vertex/global": _endpoint_pricing_schedule({"prompt": "0.000001", "completion": "0.000004"}, {
            "endpoint_tag": "google-vertex/global", "max_completion_tokens": 943_718,
        }),
        "google-ai-studio": _endpoint_pricing_schedule({"prompt": "0.000001", "completion": "0.000004"}, {
            "endpoint_tag": "google-ai-studio", "max_completion_tokens": 65_536,
        }),
    }

    def _fake_read_catalog(model, allow_live_fetch=True):
        fetch_calls.append(allow_live_fetch)
        return fake_catalog

    monkeypatch.setattr(pricing, "_read_endpoint_catalog", _fake_read_catalog)
    target_vertex = {
        "provider": "openrouter", "model": "google/gemini-4-hydrogen",
        "provider_routing": {"only": ["google-vertex/global"], "allow_fallbacks": False},
    }
    probed = response_limits.probe_response_limit(
        tmp_path, SimpleNamespace(account_fingerprint=""),
        {"provider": "openrouter", "model": "google/gemini-4-hydrogen", "allow_fetch": False},
        target=target_vertex,
    )
    assert fetch_calls == [False]  # strictly cache-only when allow_fetch=False
    assert probed.max_output_tokens == 943_718 and probed.status == "confirmed"

    # 3. container_task_runner.seed_capabilities calls real record_owner_ack & record_response_ack with keyword args (Astra #1).
    seed_root = tmp_path / "seed-data"
    seed_root.mkdir()
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-synthetic")
    monkeypatch.setattr(cfg, "DATA_DIR", seed_root, raising=True)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", seed_root / "settings.json", raising=True)
    assert container_task_runner.seed_capabilities(
        data_dir=str(seed_root), src_dir="", model="z-ai/glm-5.3-flash",
        window_tokens=1_048_576, max_output_tokens=131_072,
    ) == 0
    lim_seeded = response_limits.resolve_response_limit(seed_root, provider="openrouter", model="z-ai/glm-5.3-flash", allow_fetch=False)
    assert lim_seeded.max_output_tokens == 131_072 and lim_seeded.source == "owner_ack"

    # 4. Adapter context_mode="low" pairs false tombstone, and review_deadline_reserve_exhausted reads contract too.
    agent_env = tb_agent.OuroborosTerminalBenchAgent(
        logs_dir=tmp_path / "tb-agent", context_mode="low", host_settings_path=str(tmp_path / "none.json"),
    )._container_env()
    assert agent_env["OUROBOROS_CONTEXT_MODE"] == "low" and agent_env["OUROBOROS_CONTEXT_MODE_AUTO_LOW"] == "false"
    monkeypatch.setenv("OUROBOROS_FINALIZATION_GRACE_SEC", "90")
    soon = datetime.fromtimestamp(time.time() + 45, timezone.utc).isoformat()
    assert deadline_utils.review_deadline_reserve_exhausted(
        SimpleNamespace(task_metadata={}, task_contract={"deadline_at": soon})
    ) is not None
