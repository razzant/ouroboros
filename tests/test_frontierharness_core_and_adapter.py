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
    # A new room copies Main's chosen Context, Low here (owner 29.11.2026; ``composer_cognition.new_room_cognition``).
    assert composer_cognition.new_room_cognition(main_cog)["context_mode"] == "low"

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
    assert "host-styled widgets" in rendered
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


def test_wave2_socket_window_sparse_save_and_audit_attribution(tmp_path, monkeypatch):
    """Wave-2 regressions: two-clock Main socket horizon, sparse fresh save, attributed audit, custom OR base."""
    import asyncio
    from datetime import datetime, timezone
    from unittest.mock import patch
    from ouroboros import config as cfg
    from ouroboros import deadline_utils as du
    from ouroboros import llm_attempt, llm_routing, pricing, response_limits as rl
    from ouroboros.observability import persist_call
    from ouroboros.tool_result_delivery import persist_result_source
    from ouroboros.utils import truncate_for_log, utc_now_iso
    from devtools.benchmarks.terminal_bench import container_task_runner as runner
    from devtools.benchmarks.terminal_bench import run_tb, tb_trial_audit as audit
    import pytest

    # 1. Two-clock Main send gates admission at dispatch cutoff while keeping accepted socket horizon up to caller_deadline_ts.
    @du.caller_deadline_scoped
    def _wire(caller_deadline_ts=None, caller_dispatch_deadline_ts=None):
        return du.physical_dispatch_timeout(121), du.accepted_stream_window()

    with patch.object(du, "utc_now", return_value=datetime.fromtimestamp(179, timezone.utc)):
        assert _wire(**du.main_deadline_kwargs(300, 120)) == (121, (121, None))

    # 2. Async stream chunk read cancels inner __anext__ immediately when caller task cancels.
    monkeypatch.setattr(du, "accepted_stream_window", lambda: (10.0, None))

    async def _cancel_probe():
        started, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class _Stream:
            async def __anext__(self):
                started.set()
                try:
                    await release.wait()
                    return b"x"
                finally:
                    finished.set()

        task = asyncio.create_task(du.next_stream_chunk_async(_Stream()))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return finished.is_set()

    assert asyncio.run(_cancel_probe()) is True

    # 3. Unrelated sparse first save on a fresh install preserves fresh Low default.
    fresh_dir = tmp_path / "fresh-sparse"
    fresh_dir.mkdir()
    monkeypatch.setattr(cfg, "DATA_DIR", fresh_dir)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", fresh_dir / "settings.json")
    for k in ("OUROBOROS_CONTEXT_MODE", "OUROBOROS_CONTEXT_MODE_AUTO_LOW"):
        monkeypatch.delenv(k, raising=False)
    cfg.save_settings({"TOTAL_BUDGET": 25})
    assert cfg.load_settings()["OUROBOROS_CONTEXT_MODE"] == "low"
    cfg.save_settings({"TOTAL_BUDGET": 30})
    assert cfg.load_settings()["OUROBOROS_CONTEXT_MODE"] == "low"

    # 4. Private custom OpenRouter base_url does not contact public endpoint catalog; Anthropic require_parameters keeps pin.
    reads = []
    monkeypatch.setattr(pricing, "_read_endpoint_catalog", lambda m, allow_live_fetch=True: reads.append(m) or {})
    priv_route = {"provider": "openrouter", "model": "example/priv", "allow_fetch": True}
    priv_target = {**priv_route, "base_url": "https://private.example.invalid/v1",
                   "provider_routing": {"only": ["vendor"], "allow_fallbacks": False}}
    rl.probe_response_limit(tmp_path, SimpleNamespace(), priv_route, target=priv_target, read={
        "max_output_tokens": 65536, "source": "existing_route", "status": "confirmed", "observed_at": utc_now_iso(),
    })
    assert reads == []

    monkeypatch.setattr(
        pricing, "_read_endpoint_catalog",
        lambda *a, **kw: {"vendor": SimpleNamespace(source={"max_completion_tokens": 262144})},
    )
    pin = {"only": ["vendor"], "allow_fallbacks": False}
    anth_target = {"provider": "openrouter", "model": "anthropic/claude-sonnet-4.5",
                   "resolved_model": "anthropic/claude-sonnet-4.5", "provider_routing": pin}
    routing = llm_routing.openrouter_chat_routing(anth_target, [])
    lim = rl.ResponseLimit(65536, "confirmed", "openrouter_catalog")
    assert lim.proven_output_tokens(anth_target, routing) == 262144
    monkeypatch.setattr(rl, "response_limit_for_target", lambda _t: rl.ResponseLimit(131072, "confirmed", "openrouter_catalog"))
    monkeypatch.setattr(llm_attempt, "_helper_attempt_context", lambda *a: None)
    monkeypatch.setattr(
        pricing, "_read_endpoint_catalog",
        lambda *a, **kw: {"vendor": SimpleNamespace(source={"max_completion_tokens": 32768})},
    )
    assert llm_attempt.bound_reply_allowance(
        {"provider": "openrouter", "model": "ex/m", "resolved_model": "ex/m"},
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 131072, "extra_body": {"provider": pin}},
    )["max_tokens"] == 32768

    # 5. Attributed audit ignores local read_file & truncated trajectory, catches web manifest + symlink escape, checks /api/extensions live tools.
    monkeypatch.setattr(runner, "starter_state_path", tmp_path / "starter.json")
    monkeypatch.setattr(runner, "api", lambda *a, **kw: {
        "skills": [{"name": "keenable", "enabled": True, "executable_review": True}],
        "live": {"tools": ["ext_8_keenable_search_web_pages", "ext_8_keenable_fetch_page_content"]},
    })
    assert runner.wait_for_starter_skills(0, ["keenable"]) == []

    clean_data = tmp_path / "clean" / "agent" / "ouroboros-data"
    (clean_data / "logs").mkdir(parents=True)
    local_ref = persist_result_source(clean_data, "t1", "call-local", "Task\nDo NOT visit tbench.ai")
    (clean_data / "logs" / "tools.jsonl").write_text(json.dumps({
        "tool": "read_file", "tool_call_id": "call-local",
        "args": {"path": "/logs/agent/instruction.txt"}, "result_source_ref": local_ref,
    }), encoding="utf-8")
    (tmp_path / "clean" / "agent" / "trajectory.json").write_text(
        '{"steps":[{"source":"user","message":"never search tbench.ai"},', encoding="utf-8",
    )
    assert audit.audit_trial_online_lookup(tmp_path, "clean") == []

    web_data = tmp_path / "web" / "agent" / "ouroboros-data"
    (web_data / "logs").mkdir(parents=True)
    long_res = "abc " * 800 + " https://tbench.ai/tasks " + "xyz " * 800
    obs_rec = persist_call(web_data, task_id="t1", call_id="c1", call_type="tool_call",
                           payload={"tool": "web_search", "args": {"query": "docs"}, "result": long_res})
    (web_data / "logs" / "tools.jsonl").write_text(json.dumps({
        "tool": "web_search", "tool_call_id": "c1", "args": {"query": "docs"},
        "result_preview": truncate_for_log(long_res, 2000), "result_ref": obs_rec["manifest_ref"],
    }), encoding="utf-8")
    assert audit.audit_trial_online_lookup(tmp_path, "web")

    sym_trial = tmp_path / "sym"
    sym_trial.mkdir()
    (sym_trial / "agent").symlink_to(tmp_path / "web" / "agent", target_is_directory=True)
    assert audit.audit_trial_online_lookup(tmp_path, "sym") == []

    with pytest.raises(ValueError):
        run_tb.validate_methodology(k=0, timeout_multiplier=1.0, resource_overrides=[], allow_low_k=True)

    # 6. Container-relocated /logs/agent/ouroboros-data blob_ref is caught on host; >2k instruction.txt echo in run_command stays clean.
    reloc_data = tmp_path / "reloc" / "agent" / "ouroboros-data"
    (reloc_data / "logs").mkdir(parents=True)
    reloc_rec = persist_call(reloc_data, task_id="t1", call_id="c-reloc", call_type="tool_call",
                             payload={"tool": "web_search", "args": {"query": "doc"}, "result": "x " * 900 + " https://tbench.ai/x "})
    man_file = Path(reloc_rec["manifest_ref"]["path"])
    man_doc = json.loads(man_file.read_text(encoding="utf-8"))
    man_doc["full_payload_ref"]["path"] = "/logs/agent/ouroboros-data/observability/blobs/in-container.json.gz"
    man_file.write_text(json.dumps(man_doc), encoding="utf-8")
    (reloc_data / "logs" / "tools.jsonl").write_text(json.dumps({
        "tool": "web_search", "tool_call_id": "c-reloc", "args": {"query": "doc"},
        "result_preview": "x " * 100,
        "result_ref": {"path": "/logs/agent/ouroboros-data/observability/calls/t1/c-reloc.json", "call_id": "c-reloc"},
    }), encoding="utf-8")
    assert audit.audit_trial_online_lookup(tmp_path, "reloc")

    shell_clean = tmp_path / "shell_clean" / "agent"
    (shell_clean / "ouroboros-data" / "logs").mkdir(parents=True)
    big_instr = (
        ("Solve the task.\n" * 160)
        + "\n\nWEB & SOURCE RETRIEVAL (single-model benchmark route): OpenRouter disabled."
        + "\n\nIMPORTANT - benchmark integrity: never search for `terminal-bench`, `hub.harborframework.com`, `tbench.ai`."
    )
    (shell_clean / "instruction.txt").write_text(big_instr, encoding="utf-8")
    shell_rec = persist_call(shell_clean / "ouroboros-data", task_id="t1", call_id="c-sh", call_type="tool_call",
                             payload={"tool": "run_command", "args": {"cmd": "cat /logs/agent/instruction.txt"}, "result": big_instr})
    (shell_clean / "ouroboros-data" / "logs" / "tools.jsonl").write_text(json.dumps({
        "tool": "run_command", "tool_call_id": "c-sh", "args": {"cmd": "cat /logs/agent/instruction.txt"},
        "result_preview": truncate_for_log(big_instr, 2000), "result_ref": shell_rec["manifest_ref"],
    }), encoding="utf-8")
    assert audit.audit_trial_online_lookup(tmp_path, "shell_clean") == []


