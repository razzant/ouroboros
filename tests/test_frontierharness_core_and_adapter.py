"""Focused regression tests for FrontierHarness v1.1 & Ouroboros core/adapter improvements (S1–S4)."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest


def test_s1_fresh_install_defaults_to_low_while_existing_silent_file_keeps_max(tmp_path, monkeypatch):
    from ouroboros import composer_cognition, config as cfg

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    settings_path = data_dir / "settings.json"
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir, raising=True)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path, raising=True)
    monkeypatch.delenv("OUROBOROS_CONTEXT_MODE", raising=False)
    monkeypatch.delenv("OUROBOROS_CONTEXT_MODE_AUTO_LOW", raising=False)
    cfg.reset_runtime_mode_baseline_for_tests()

    # 1. Brand-new install (no settings.json): Low across config, owner mode, and Main cognition; new rooms stay Max.
    loaded_fresh = cfg.load_settings()
    assert loaded_fresh["OUROBOROS_CONTEXT_MODE"] == "low"
    assert cfg.get_context_mode() == "low"
    assert cfg.get_owner_context_mode() == "low"
    main_cog = composer_cognition.main_cognition(loaded_fresh)
    assert main_cog["context_mode"] == "low"
    assert composer_cognition.new_room_cognition(main_cog)["context_mode"] == "max"

    # 2. Existing silent settings.json ({}): stays Max, and an unrelated save neither lowers nor raises PermissionError.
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

    # 3. Unprivileged agent write trying to lower an existing silent file from Max -> Low is STILL refused!
    with pytest.raises(PermissionError, match="OUROBOROS_CONTEXT_MODE lowering refused"):
        cfg.save_settings({"OUROBOROS_CONTEXT_MODE": "low"})


def test_s2_resident_body_map_carries_design_pointer_for_external_folders():
    from pathlib import Path
    from ouroboros.reference_books import body_map, load_reference_book

    repo_root = Path(__file__).resolve().parent.parent
    rendered = body_map(load_reference_book(repo_root, "architecture"), load_reference_book(repo_root, "development"))[0].text
    assert "`docs/DESIGN.md`" in rendered
    assert "widgets in my design" in rendered
    assert "context_requires_self_body_docs=True" in rendered


def test_s3_accepted_http_stream_cuts_at_caller_deadline_and_outlives_dispatch_window(tmp_path, monkeypatch):
    from ouroboros import deadline_utils, llm_stream, model_wait, usage_accounting as ua
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted

    clock = [100.0]
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(clock[0], timezone.utc))

    def iso(ts: float) -> str:
        return datetime.fromtimestamp(ts, timezone.utc).isoformat()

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
        # Helper dispatch window at 180 does NOT cut an accepted stream finishing at 250 inside task deadline 300.
        task = {"id": "t1", "root_task_id": "t1", "deadline_at": iso(300.0)}
        with model_wait.task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=None, worker_slot_held=False), \
                model_wait.calendar_scope(iso(180.0), dispatch_only=True):
            assembled = llm_stream.consume_stream(_DripResponse([120.0, 190.0, 250.0]))
            assert assembled.body["choices"][0]["message"]["content"] == "t0t1t2"

        # Caller's own deadline (or task deadline) DOES cut an accepted drip stream immediately on expiry (sync & async).
        clock[0] = 100.0
        with model_wait.calendar_scope(iso(180.0), dispatch_only=False):
            with pytest.raises(PhysicalDispatchInterrupted) as sync_exc:
                llm_stream.consume_stream(_DripResponse([120.0, 181.0, 220.0]))
            assert sync_exc.value.control_reason == "deadline"

        clock[0] = 100.0
        with model_wait.calendar_scope(iso(180.0), dispatch_only=False):
            with pytest.raises(PhysicalDispatchInterrupted) as async_exc:
                asyncio.run(llm_stream.consume_stream_async(_DripResponse([120.0, 185.0])))
            assert async_exc.value.control_reason == "deadline"


def test_s4_subagent_density_pinned_openrouter_limits_and_deadline_reserve_skip(tmp_path, monkeypatch):
    from devtools.benchmarks.terminal_bench import harbor_installed_agent as tb_agent
    from ouroboros import capability_evidence as ce, deadline_utils, pricing, response_limits
    from ouroboros.llm_pricing import _endpoint_pricing_schedule

    # 1. Subagent child/nanny inherits comparable owner_turn witness on the same route, while own_wake stays isolated.
    ce.record_token_density(
        tmp_path, "z-ai/glm-5.3-flash", prompt_chars=120_000, prompt_tokens=45_000,
        route_fp="route-glm", basis=ce.MAIN_DENSITY_BASIS, view_kind="owner_turn",
    )
    child_density, child_source = ce.resolve_main_token_density(
        tmp_path, "route-glm", "z-ai/glm-5.3-flash", estimate_tokens=30_000, view_kind="child",
    )
    assert child_source == "fresh_route_usage" and child_density == pytest.approx(45_000 / 30_000)
    assert ce.lowest_main_token_density(tmp_path, "route-glm", "z-ai/glm-5.3-flash", view_kind="child") == 1.0
    assert ce.resolve_main_token_density(
        tmp_path, "route-glm", "z-ai/glm-5.3-flash", estimate_tokens=30_000, view_kind="own_wake",
    ) == (1.0, "cold_estimate")

    # 2. Pinned OpenRouter `only` with `allow_fallbacks: false` proves endpoint-specific max_completion_tokens.
    fake_catalog = {
        "google-vertex/global": _endpoint_pricing_schedule({"prompt": "0.000001", "completion": "0.000004"}, {
            "endpoint_tag": "google-vertex/global", "max_completion_tokens": 943_718,
        }),
        "google-ai-studio": _endpoint_pricing_schedule({"prompt": "0.000001", "completion": "0.000004"}, {
            "endpoint_tag": "google-ai-studio", "max_completion_tokens": 65_536,
        }),
    }
    monkeypatch.setattr(pricing, "_read_endpoint_catalog", lambda _model: fake_catalog)
    lim = response_limits.ResponseLimit(
        max_output_tokens=65_536, status="confirmed", source="openrouter_catalog",
        observed_at=ce.utc_now_iso(), stale=False, route_fp="fp-h2",
    )
    target_vertex = {
        "provider": "openrouter", "model": "google/gemini-4-hydrogen",
        "provider_routing": {"only": ["google-vertex/global"], "allow_fallbacks": False},
    }
    target_studio = {
        "provider": "openrouter", "model": "google/gemini-4-hydrogen",
        "provider_routing": {"only": ["google-ai-studio"], "allow_fallbacks": False},
    }
    assert lim.proven(target_vertex) is True
    assert lim.proven_output_tokens(target_vertex) == 943_718
    assert lim.route_ceiling(131_072, target_vertex) == 131_072
    assert lim.proven_output_tokens(target_studio) == 65_536
    assert lim.route_ceiling(131_072, target_studio) == 65_536

    # 3. review_deadline_reserve_exhausted + adapter context_mode="low" false tombstone pairing.
    agent_env = tb_agent.OuroborosTerminalBenchAgent(
        logs_dir=tmp_path / "tb-agent", context_mode="low", host_settings_path=str(tmp_path / "none.json"),
    )._container_env()
    assert agent_env["OUROBOROS_CONTEXT_MODE"] == "low" and agent_env["OUROBOROS_CONTEXT_MODE_AUTO_LOW"] == "false"
    monkeypatch.setenv("OUROBOROS_FINALIZATION_GRACE_SEC", "90")
    soon = datetime.fromtimestamp(time.time() + 45, timezone.utc).isoformat()
    plenty = datetime.fromtimestamp(time.time() + 300, timezone.utc).isoformat()
    assert deadline_utils.review_deadline_reserve_exhausted(SimpleNamespace(task_metadata={"deadline_at": soon})) is not None
    assert deadline_utils.review_deadline_reserve_exhausted(SimpleNamespace(task_metadata={"deadline_at": plenty})) is None
