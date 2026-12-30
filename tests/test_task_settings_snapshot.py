"""Task admission freezes next-task reads (effort, context, review, catalog, custom keys), not owner writes,
live controls or the route keys (models, accounts, provider keys: ``route_choice``, read as the document is now)."""

import contextvars
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from ouroboros import config, model_wait, subagent_runtime
from ouroboros.settings_integrity import task_settings_snapshot
from tests._safety_fixtures import supervisor as supervisor
from tests._task_settings_helpers import isolated_runtime, save_owner, save_role_choices  # noqa: F401 -- fixture




def document(label, *, safety="full", enforcement="blocking"):
    # The review pool: one marked catalog row whose model and effort name the document.
    row = {"subagent_id": "critic", "recommended_use": "Reviews.", "review_eligible": True,
           "route": {"kind": "api_model", "target_id": f"openai::{label}"},
           "effort": "high" if label == "old" else "low"}
    return {
        "OUROBOROS_MODEL": f"openai::{label}",
        "OUROBOROS_MODEL_LIGHT": f"openai::{label}-light",
        "OUROBOROS_MODEL_FALLBACKS": "",
        "OPENAI_API_KEY": f"test-key-{label}",
        "OPENROUTER_API_KEY": f"test-router-{label}",
        "OUROBOROS_MODEL_ACCOUNTS": json.dumps({"main": f"account-{label}", "light": ""}),
        "OUROBOROS_MODEL_CONTEXT_WINDOWS": json.dumps({"main": 200000 if label == "old" else 400000}),
        "OUROBOROS_MODEL_PROCESSING_PREFERENCES": json.dumps({"main": "fast" if label == "old" else "economy"}),
        "OUROBOROS_EFFORT_TASK": "high" if label == "old" else "low",
        "OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": [row]}),
        "OUROBOROS_SAFETY_MODE": safety,
        "OUROBOROS_REVIEW_ENFORCEMENT": enforcement,
        "OUROBOROS_CONTEXT_MODE": "max" if label == "old" else "low",
        "OUROBOROS_CONTEXT_MODE_AUTO_LOW": False,
        "OUROBOROS_RETURN_REASONING": "",
        "OUROBOROS_PER_TASK_COST_USD": 11 if label == "old" else 22,
        "OUROBOROS_PROMPT_CACHE_TTL": "1h" if label == "old" else "5m",
        "CUSTOM_SERVICE_KEY": f"test-custom-{label}",
        "TOTAL_BUDGET": 100 if label == "old" else 300,
    }




def observe():
    from ouroboros.context_fit import _context_route
    from ouroboros.llm import LLMClient
    from ouroboros.model_slots import (
        MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, MODEL_PROCESSING_PREFERENCES_KEY, model_role_option,
    )
    from ouroboros.reviewer_slot_config import review_pool_rows
    from ouroboros.review_cycles import review_max_cycles
    from ouroboros.usage_accounting import current_usage_scope

    client = LLMClient()
    row = review_pool_rows()[0]
    route, settings = _context_route({})
    return {
        "model": client.default_model(), "light": config.get_light_model(),
        "key": client._resolve_remote_target("openai::probe")["api_key"],
        "router_key": client._resolve_remote_target("openrouter::probe")["api_key"],
        "account": model_role_option(MODEL_ACCOUNTS_KEY, "main"),
        "auto_account": model_role_option(MODEL_ACCOUNTS_KEY, "light"),
        "window": model_role_option(MODEL_CONTEXT_WINDOWS_KEY, "main"),
        "effort": config.resolve_effort("task"),
        "critic": (row.target_id, row.effort),
        "processing": model_role_option(MODEL_PROCESSING_PREFERENCES_KEY, "main"),
        "fit_model": route["model"], "fit_key": settings["OPENAI_API_KEY"],
        "context": config.get_context_mode(), "owner_context": config.get_owner_context_mode(),
        "return_reasoning": config.runtime_setting("OUROBOROS_RETURN_REASONING", "missing"),
        "fallbacks": config.get_fallback_models(), "ttl": config.resolve_prompt_cache_ttl(),
        "custom": config.runtime_settings()["CUSTOM_SERVICE_KEY"],
        "root_cap": getattr(current_usage_scope(), "root_limit_usd", None),
        "cycles": review_max_cycles(),
    }


# What ``observe`` reads through the route keys: live in every task, unlike the rest of the snapshot.
ROUTE_OBSERVATIONS = frozenset({"model", "light", "key", "router_key", "account", "auto_account", "window",
                                "fit_model", "fit_key", "fallbacks", "processing"})


def admitted_agent(body, events):
    from tests._agent_entry_helpers import task_entry_agent

    return task_entry_agent(config.DATA_DIR, body,
                            emit_log=lambda event, **facts: events.append((event, facts)))


def test_two_overlapping_real_task_entries_keep_readers_and_behavior(monkeypatch):
    from ouroboros import safety
    from ouroboros.skill_review_status import skill_review_gate

    calls = []
    monkeypatch.setattr(safety, "_run_llm_check", lambda *a: (calls.append(config.get_safety_mode()) or False, "checked"))
    monkeypatch.setattr(safety, "_emit_safety_mode_skip", lambda *a: None)
    old_ready, new_ready, finish = threading.Event(), threading.Event(), threading.Event()
    events = []
    save_owner(document("old"))
    config.initialize_runtime_mode_baseline("advanced")

    def old_body(task):
        initial = observe()
        old_ready.set()
        assert new_ready.wait(10)
        later = observe()
        decision = (safety.check_safety("run_command", {"cmd": ["touch", "example"]},
                    ctx=SimpleNamespace(task_metadata={"work_kind": "owner"}))[0],
                    skill_review_gate("blockers")["executable_review"])
        # The owner writer executes even inside an old task; its source stays LIVE.
        from ouroboros.gateway.owner_settings import _owner_update_settings
        _owner_update_settings(lambda live: dict(live, OWNER_NOTE=live["OUROBOROS_MODEL"]))
        finish.set()
        return initial, later, decision, config.get_runtime_mode()

    def new_body(task):
        value = observe()
        new_ready.set()
        assert finish.wait(10)
        decision = (safety.check_safety("run_command", {"cmd": ["touch", "example"]},
                    ctx=SimpleNamespace(task_metadata={"work_kind": "owner"}))[0],
                    skill_review_gate("blockers")["executable_review"])
        return value, decision

    with ThreadPoolExecutor(max_workers=2) as pool:
        old = pool.submit(admitted_agent(old_body, events).handle_task, {"id": "old-task"})
        try:
            if not old_ready.wait(10):
                old.result(timeout=1)  # disclose an entry failure instead of masking it as a readiness timeout
                pytest.fail("old task never reached its body")
            save_owner(document("new", safety="off", enforcement="advisory"))
            config.apply_settings_to_env(config.load_settings())  # Save-time publication.
            new = pool.submit(admitted_agent(new_body, events).handle_task, {"id": "new-task"})
            initial, later, old_decision, mode = old.result(timeout=15)
            new_value, new_decision = new.result(timeout=15)
        finally:
            new_ready.set()
            finish.set()
    # The route keys moved with the save (owner 1A, route_choice); everything else kept the entry snapshot.
    assert {k: v for k, v in later.items() if k not in ROUTE_OBSERVATIONS} == {k: v for k, v in initial.items() if k not in ROUTE_OBSERVATIONS}
    assert later["model"] == later["fit_model"] == "openai::new" and later["key"] == later["fit_key"] == "test-key-new"
    assert later["account"] == "account-new" and later["window"] == 400000 and later["light"] == "openai::new-light"
    assert later["processing"] == "economy"  # the pool row's processing resolves the live global preference
    assert initial["model"] == initial["fit_model"] == "openai::old"
    assert initial["key"] == initial["fit_key"] == "test-key-old"
    assert initial["account"] == "account-old" and initial["effort"] == "high"
    assert initial["critic"] == ("openai::old", "high") and initial["root_cap"] == 11
    assert new_value["model"] == new_value["fit_model"] == "openai::new"
    assert new_value["key"] == "test-key-new" and new_value["account"] == "account-new"
    assert new_value["critic"] == ("openai::new", "low") and new_value["root_cap"] == 22
    assert initial["processing"] == "fast" and new_value["processing"] == "economy"
    assert initial["return_reasoning"] == new_value["return_reasoning"] == "False"
    assert initial["fallbacks"] == new_value["fallbacks"] == []
    assert initial["auto_account"] == new_value["auto_account"] == ""
    assert initial["owner_context"] == "max" and new_value["owner_context"] == "low"
    # Safety follows each task's own snapshot; a skill with blockers runs in both (no setting vetoes it any more).
    assert old_decision == (False, True) and new_decision == (True, True)
    assert calls == ["full"] and mode == "advanced"
    assert config.load_settings()["OWNER_NOTE"] == "openai::new"
    assert not events  # Neither task metadata nor log facts carry the secret snapshot.
    assert model_wait.current_model_wait() is None
    assert config.runtime_setting("OUROBOROS_MODEL") == "openai::new"


def test_copy_context_and_review_context_keep_settings_but_not_main_capture():
    from ouroboros import usage_accounting as usage
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option

    save_owner(document("old"))
    snapshot = subagent_runtime.apply_task_start_settings()

    class Transport:
        @model_wait.model_waitable
        def chat(self, model, model_role, use_local=False, model_account_override=None,
                 model_poll_control=None):
            return {"model": model, "key": config.runtime_setting("OPENAI_API_KEY"),
                    "account": model_account_override, "effort": config.runtime_setting("OUROBOROS_EFFORT_TASK")}, {}

    with config.task_settings_scope(snapshot), model_wait.task_model_wait_scope(
            task={"id": "old"}, drive_root=config.DATA_DIR, event_queue=None,
            worker_slot_held=False, owner_control=lambda: "") as owner:
        owner.overrides["main"] = {"model": "claudexor::codex=override", "use_local": False,
                                   "model_account_override": ""}
        capture = object()
        token = usage._LAST_PHYSICAL_ATTEMPT.set(capture)
        predicate = lambda *a: None
        try:
            with usage.bind_physical_attempt_context(None, predicate):
                ordinary = contextvars.copy_context()
                review = model_wait.copy_wait_context()
        finally:
            usage._LAST_PHYSICAL_ATTEMPT.reset(token)
        save_owner(document("new"))
        subagent_runtime.apply_task_start_settings()
        with ThreadPoolExecutor(max_workers=2) as pool:
            for copied in (ordinary, review):
                result, facts = pool.submit(copied.run, Transport().chat,
                                            "openai::old", "main").result()
                # The copies keep the task's snapshot (effort) and share its live route keys (the saved key, pin).
                assert result == {"model": "claudexor::codex=override", "key": "test-key-new", "account": "", "effort": "high"}
                assert facts["model_role_route"]["credential_profile_id"] == ""
                assert copied.run(model_role_option, MODEL_ACCOUNTS_KEY, "main") == "account-new"
        assert ordinary.get(usage._LAST_PHYSICAL_ATTEMPT) is capture
        assert ordinary.run(usage.current_physical_attempt_predicate) is predicate
        assert review.get(usage._LAST_PHYSICAL_ATTEMPT) is None
        assert review.run(usage.current_physical_attempt_predicate) is None
        assert review.run(model_wait.current_model_wait) is owner
    assert owner.closed


def test_snapshot_preserves_document_empty_absence_and_live_effects(monkeypatch):
    from ouroboros.route_choice import ROUTE_SETTING_KEYS
    from ouroboros.settings_scales import IMMEDIATE_SETTINGS, RESTART_REQUIRED_SETTINGS

    saved = {"OPENAI_API_KEY": "old", "CUSTOM": {"rows": [1]}, "EMPTY": ""}
    env = {"OPENAI_API_KEY": "old", "OUROBOROS_RETURN_REASONING": ""}
    snapshot = task_settings_snapshot(saved, env)
    saved["CUSTOM"]["rows"].append(2)
    env["OPENAI_API_KEY"] = "modified"
    save_owner({"OPENAI_API_KEY": "new", "NEW_CUSTOM": "new", "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_FALLBACKS": ""})
    monkeypatch.setenv("OPENAI_API_KEY", "new")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACK", "new-legacy")
    config.initialize_runtime_mode_baseline("advanced")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    with config.task_settings_scope(snapshot):
        assert config.runtime_setting("OPENAI_API_KEY") == "new"  # a route key reads the saved document
        assert config.runtime_setting("OUROBOROS_RETURN_REASONING", "default") == ""
        assert config.runtime_setting("OUROBOROS_MODEL_LIGHT", "absent") == "absent"  # a saved blank stays absent
        assert config.get_fallback_models() == []
        assert config.get_runtime_mode() == "advanced"
        current = config.runtime_settings()
        assert current["CUSTOM"] == {"rows": [1]} and current["EMPTY"] == ""
        assert "NEW_CUSTOM" not in current
        current["CUSTOM"]["rows"].append(3)
        assert config.runtime_settings()["CUSTOM"] == {"rows": [1]}
        for key in (IMMEDIATE_SETTINGS | RESTART_REQUIRED_SETTINGS) - ROUTE_SETTING_KEYS:  # those read the document
            monkeypatch.setenv(key, "live")
            assert config.runtime_setting(key) == "live"
            assert config.runtime_environ()[key] == "live"
        child = config.runtime_environ()
        assert child["OPENAI_API_KEY"] == "new" and child["OUROBOROS_RETURN_REASONING"] == ""
        assert "OUROBOROS_MODEL_FALLBACK" not in child
        assert "OUROBOROS_MODEL_LIGHT" not in child


def test_shell_env_keeps_captured_settings_while_scrubbing_external_repo(tmp_path, monkeypatch):
    import os
    from ouroboros.tools.shell import _shell_env_for_cwd

    repo, ext = tmp_path / "repo", tmp_path / "external"
    (repo / "sub").mkdir(parents=True)
    ext.mkdir()
    ctx = SimpleNamespace(repo_dir=str(repo))
    from ouroboros import claudexor_runtime
    from ouroboros.route_choice import ROUTE_SETTING_KEYS

    # The driver Node is a fixed prepared fact, not this host's: an automatic selection carries its marker beside it.
    node = "/managed/node-24.22.3"
    monkeypatch.setattr(claudexor_runtime, "get_runtime_manager", lambda: SimpleNamespace(
        reviewed_node=lambda allow_install=False, prepared=False: node))
    for name in ("PLAYWRIGHT_NODEJS_PATH", "OUROBOROS_PLAYWRIGHT_NODE_SELECTED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(repo), str(ext)]))
    monkeypatch.setenv("OUROBOROS_EFFORT_TASK", "new-task-effort")
    snapshot = task_settings_snapshot(
        {"OUROBOROS_EFFORT_TASK": "admitted-effort"}, {"OUROBOROS_EFFORT_TASK": "admitted-effort"})
    with config.task_settings_scope(snapshot):
        inside = _shell_env_for_cwd(ctx, repo / "sub")
        outside = _shell_env_for_cwd(ctx, ext)
    assert inside["PYTHONPATH"] == os.environ["PYTHONPATH"]
    assert outside["PYTHONPATH"] == str(ext)
    assert inside["OUROBOROS_EFFORT_TASK"] == outside["OUROBOROS_EFFORT_TASK"] == "admitted-effort"
    assert os.environ["OUROBOROS_EFFORT_TASK"] == "new-task-effort"
    # Outside a task the shell sees the process environment, its route keys as the document reads now.
    plain = {k: v for k, v in _shell_env_for_cwd(ctx, repo / "sub").items() if k not in ROUTE_SETTING_KEYS}
    assert plain == {**{k: v for k, v in os.environ.items() if k not in ROUTE_SETTING_KEYS},
                     "PLAYWRIGHT_NODEJS_PATH": node, "OUROBOROS_PLAYWRIGHT_NODE_SELECTED": node}  # the only added pair


def test_task_snapshot_does_not_become_explicit_probe_settings(monkeypatch):
    from ouroboros.llm import LLMClient

    env = {"OPENAI_API_KEY": "legacy", "OPENAI_BASE_URL": "https://legacy.invalid/v1",
           "OPENAI_COMPATIBLE_BASE_URL": "https://compatible.invalid/v1", "OPENROUTER_API_KEY": "router"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    endpoint = "https://custom-router.invalid/v1"
    monkeypatch.setattr("ouroboros.openrouter_attribution.OPENROUTER_BASE_URL", endpoint)
    client = LLMClient()
    models = ("openai::model", "openai-compatible::model", "openrouter::model")
    before = [client._resolve_remote_target(model) for model in models]
    snapshot = task_settings_snapshot(env, env)
    monkeypatch.setenv("OPENAI_API_KEY", "new")
    monkeypatch.setenv("OPENROUTER_API_KEY", "new")
    with config.task_settings_scope(snapshot):
        assert [client._resolve_remote_target(model) for model in models] == before
        assert before[0]["base_url"] == "https://api.openai.com/v1"
        assert before[1]["api_key"] == ""  # one compatible pair: a dedicated URL never borrows the legacy key
        explicit = client._resolve_remote_target("openai-compatible::model", settings=env)
        assert explicit["api_key"] == ""  # Request-local probe pair semantics unchanged.
        explicit = client._resolve_remote_target("openrouter::model", settings=env)
        assert explicit["base_url"] == before[2]["base_url"] == endpoint
        assert LLMClient(api_key="explicit-key")._resolve_remote_target("openrouter::model")["api_key"] == "explicit-key"


def test_failed_reload_discloses_then_binds_previous_env_and_resets():
    save_owner(document("old"))
    old_snapshot = subagent_runtime.apply_task_start_settings()
    config.SETTINGS_PATH.write_text("{broken", encoding="utf-8")
    events = []

    def body(task):
        # An unreadable document makes a credential unavailable, never the mirrored old key (route_choice).
        assert config.runtime_setting("OPENAI_API_KEY") is None and config.runtime_setting("OUROBOROS_EFFORT_TASK") == "high"
        config.SETTINGS_PATH.unlink()  # repaired by moving it aside: a save never writes over an unreadable document
        save_owner(document("new"))
        subagent_runtime.apply_task_start_settings()
        assert config.runtime_setting("OPENAI_API_KEY") == "test-key-new"  # repaired: read at once
        assert config.runtime_setting("OUROBOROS_EFFORT_TASK") == "high"  # the task's own non-route view stays
        raise ValueError("task failed")

    with config.task_settings_scope(old_snapshot):
        with pytest.raises(ValueError, match="task failed"):
            admitted_agent(body, events).handle_task({"id": "failed-reload"})
        assert config.runtime_setting("OPENAI_API_KEY") == "test-key-new"
    assert config.runtime_setting("OPENAI_API_KEY") == "test-key-new"
    assert model_wait.current_model_wait() is None
    assert len(events) == 1 and events[0][0] == "task_start_settings_reload_failed"
    assert "SettingsDocumentUnknown" in events[0][1]["error"]
    assert "previously applied" in events[0][1]["message"]
    assert "document-only values" in events[0][1]["message"]
    assert "test-key" not in json.dumps(events)


def test_a_task_keeps_the_coverage_it_started_with_whatever_the_file_does_meanwhile():
    """A level the task's environment does not carry comes from the settings its admission captured, never from the
    live file: a new install's task keeps ``light`` after a first save of ``full``, and a task begun on a file that
    omits the level keeps ``full`` once that file is gone. Outside a task each reads the document as it is now."""
    from ouroboros.safety_config import get_safety_mode

    fresh = subagent_runtime.apply_task_start_settings()  # no settings file yet
    assert "OUROBOROS_SAFETY_MODE" not in fresh.environ
    save_owner({"OUROBOROS_SAFETY_MODE": "full"})  # saved, not projected into this process
    with config.task_settings_scope(fresh):
        assert (get_safety_mode(), get_safety_mode("consciousness")) == ("light", "full")
    assert get_safety_mode() == "full"
    config.SETTINGS_PATH.write_text("{}", encoding="utf-8")
    keyless = subagent_runtime.apply_task_start_settings()
    config.SETTINGS_PATH.unlink()
    with config.task_settings_scope(keyless):
        assert get_safety_mode() == "full"
    assert get_safety_mode() == "light"


RECHECK_TIER = "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING"
CONFIRMED = {"safety_recheck": ("openai::second", False)}


def work_with_a_fast_second_check(confirmed):
    config.SETTINGS_PATH.write_text(json.dumps({"OPENAI_API_KEY": "first", RECHECK_TIER: "fast",
                                                "OUROBOROS_MODEL_SAFETY_RECHECK": "openai::second"}), encoding="utf-8")
    save_role_choices(confirmed)
    return subagent_runtime.apply_task_start_settings()


def second_check_tier(work):
    from ouroboros.safety_evidence import resolve_safety_second_check

    with config.task_settings_scope(work):
        check = resolve_safety_second_check()
    assert check["active"] and ("processing_connection" in check) is (check["processing"] == "fast")
    return check["processing"]


@pytest.mark.parametrize(("started", "saved", "confirmed", "running", "following"), [
    ({}, {}, CONFIRMED, "", "fast"),
    ({}, {"OPENAI_API_KEY": "another"}, CONFIRMED, "", "fast"),
    (CONFIRMED, {"OPENAI_API_KEY": "another"}, CONFIRMED, "", "fast"),
    (CONFIRMED, {"TOTAL_BUDGET": 5}, CONFIRMED, "fast", "fast"),
    (CONFIRMED, {RECHECK_TIER: "standard"}, {}, "fast", "standard"),
], ids=["confirmed_since", "confirmed_since_on_another_key", "key_replaced_and_confirmed", "confirmed_again", "another_tier"])
def test_a_work_keeps_the_second_checks_fast_it_started_with_and_takes_none_confirmed_since(
        started, saved, confirmed, running, following):
    """The second checker waits for the next task whole: its tier together with the payer my human confirmed for it."""
    work = work_with_a_fast_second_check(started)
    save_role_choices(confirmed, **saved)
    assert second_check_tier(work) == running
    assert second_check_tier(subagent_runtime.apply_task_start_settings()) == following


def test_a_start_that_could_not_read_the_document_has_no_payer_for_the_second_checks_fast():
    work_with_a_fast_second_check(CONFIRMED)  # leaves its word in this process's environment
    document_bytes = config.SETTINGS_PATH.read_bytes()
    config.SETTINGS_PATH.write_text("{broken", encoding="utf-8")
    work = subagent_runtime.apply_task_start_settings_or_disclose("broken", lambda *a, **kw: None)
    config.SETTINGS_PATH.write_bytes(document_bytes)
    save_role_choices(CONFIRMED)
    assert work.settings[RECHECK_TIER] == "fast" and second_check_tier(work) == ""


@pytest.mark.parametrize("behind_the_read", [False, True], ids=["same_document", "confirmed_behind_the_read"])
def test_a_start_without_the_lock_takes_only_a_payer_of_the_document_it_read(monkeypatch, behind_the_read):
    """The strict read succeeds without the lock too, so a writer can confirm another key before the start keeps its payer."""
    from ouroboros import settings_integrity

    work_with_a_fast_second_check({} if behind_the_read else CONFIRMED)
    read = settings_integrity.read_settings_json_strict

    def read_then_confirmed(*args, **options):
        settings = read(*args, **options)
        if behind_the_read and options.get("snapshot_out") is not None:
            # Interleave once at the task's stamped read. The writer and the environment projection also read here.
            start.setattr(settings_integrity, "read_settings_json_strict", read)
            contextvars.Context().run(save_role_choices, CONFIRMED, OPENAI_API_KEY="another")
        return settings

    with monkeypatch.context() as start:
        start.setattr(config, "_acquire_settings_lock", lambda timeout=2.0: None)
        start.setattr(settings_integrity, "read_settings_json_strict", read_then_confirmed)
        work = subagent_runtime.apply_task_start_settings()
    assert (work.settings["OPENAI_API_KEY"], work.settings[RECHECK_TIER]) == ("first", "fast")
    assert second_check_tier(work) == ("" if behind_the_read else "fast")
    following = subagent_runtime.apply_task_start_settings()
    assert following.settings["OPENAI_API_KEY"] == ("another" if behind_the_read else "first")
    assert second_check_tier(following) == "fast"


def test_carried_presence_turn_decides_on_saved_settings_not_its_birth_environment(monkeypatch):
    # A Presence turn's gate and allowance decide in its carrier before its agent's own task start; a fresh carrier's
    # environment is its birth's (a forkserver child keeps the server's from the forkserver's start).
    from ouroboros import presence_carrier
    from ouroboros.runtime_limits import get_consciousness_daily_usd
    from supervisor.worker_process import _run_task_body

    seen, frames = [], []

    def carry(task, *args, **kwargs):  # another thread's publication mid-carry must not move the turn's own view
        seen.append(get_consciousness_daily_usd())
        monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "40")
        seen.append(get_consciousness_daily_usd())

    monkeypatch.setattr(presence_carrier, "carry_presence_turn", carry)
    endpoint = SimpleNamespace(put=frames.append)  # the turn's own event endpoint
    save_owner({"OUROBOROS_CONSCIOUSNESS_DAILY_USD": 160})
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "80")  # the allowance the carrier was born with
    task = {"id": "presence-raised", "_presence_turn": True}
    assert _run_task_body(SimpleNamespace(), task, str(config.DATA_DIR), endpoint) == []
    # An unreadable document never stops the turn: it runs on the environment it has, and says so on its endpoint.
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "80")
    config.SETTINGS_PATH.write_text("{broken", encoding="utf-8")
    _run_task_body(SimpleNamespace(), {"id": "presence-unreadable", "_presence_turn": True}, str(config.DATA_DIR), endpoint)
    assert seen == [160.0, 160.0, 80.0, 80.0]
    assert [(f["data"]["type"], f["data"]["task_id"]) for f in frames] == [
        ("task_start_settings_reload_failed", "presence-unreadable")]


def test_simultaneous_admission_cannot_capture_half_projected_credentials(monkeypatch):
    """Pause one publisher mid-projection and admit a task against absent disk keys."""
    entering, release, admission_started, captured = (threading.Event() for _ in range(4))
    config.SETTINGS_PATH.write_text("{}", encoding="utf-8")
    config.apply_settings_to_env(document("new"))

    class PausingDocument(dict):
        seen_credentials = 0

        def get(self, key, default=None):
            if key in {"OPENAI_API_KEY", "OPENROUTER_API_KEY"}:
                self.seen_credentials += 1
                if self.seen_credentials == 2:
                    entering.set()
                    assert release.wait(10)
            return super().get(key, default)

    original_lock = config._acquire_settings_lock

    def admission_lock():
        fd = original_lock()
        admission_started.set()
        return fd

    monkeypatch.setattr(config, "_acquire_settings_lock", admission_lock)

    def admit():
        result = subagent_runtime.apply_task_start_settings()
        captured.set()
        return result

    with ThreadPoolExecutor(max_workers=1) as publisher, ThreadPoolExecutor(max_workers=1) as tasks:
        write = publisher.submit(config.apply_settings_to_env, PausingDocument(document("old")))
        assert entering.wait(10)
        capture = tasks.submit(admit)
        try:
            assert admission_started.wait(10)
            assert not captured.wait(0.1)
        finally:
            release.set()
        write.result(timeout=10)
        snapshot = capture.result(timeout=10)
    # The capture waited for the complete projection. Neither mirror is an independent launch input.
    for key in ("OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        assert key not in snapshot.environ and snapshot.settings[key] == ""
    with config.task_settings_scope(snapshot):
        # The document on disk authors no key: the projection's mirror is this tree's own and never answers a
        # route read (route_choice); Main is absent on disk too, so the task reads the proposal for its access.
        assert config.runtime_setting("OPENAI_API_KEY") is None and config.runtime_setting("OPENROUTER_API_KEY") is None
        assert config.runtime_setting("OUROBOROS_MODEL") == config.SETTINGS_DEFAULTS["OUROBOROS_MODEL"]


def test_real_immediate_consumers_remain_live():
    from supervisor import state
    from ouroboros.loop_tool_execution import _get_tool_timeout
    from ouroboros.tools.github import github_token_from_env_or_settings
    from ouroboros.update_channels import get_update_channel

    save_owner(document("old"))
    snapshot = subagent_runtime.apply_task_start_settings()
    with config.task_settings_scope(snapshot):
        values = dict(document("new"), TOTAL_BUDGET=300,
                      OUROBOROS_TOOL_TIMEOUT_SEC=700, GITHUB_TOKEN="test-github-new",
                      GITHUB_REPO="new/repo", OUROBOROS_UPDATE_CHANNEL="development",
                      MCP_ENABLED=True, MCP_SERVERS=[{"name": "test", "command": "test-only"}],
                      MCP_TOOL_TIMEOUT_SEC=73)
        save_owner(values)
        config.apply_settings_to_env(config.load_settings())
        assert state.budget_remaining({}) == 300  # the saved document answers: no refresh step
        tools = SimpleNamespace(get_timeout=lambda _name: 30)
        assert _get_tool_timeout(tools, "repo_read") == 700
        assert github_token_from_env_or_settings() == "test-github-new"
        assert config.runtime_environ()["GITHUB_REPO"] == "new/repo"
        assert get_update_channel() == "development"
        assert config.get_mcp_servers() == values["MCP_SERVERS"]
        assert config.get_mcp_tool_timeout_sec() == 73
        assert config.runtime_setting("OUROBOROS_MODEL") == "openai::new"  # route keys are live too (route_choice)
        assert config.runtime_setting("OUROBOROS_EFFORT_TASK") == "high"  # the snapshot's own keys are not


@pytest.mark.parametrize("saved", ["test-github-new", ""])
def test_a_token_replaced_or_removed_while_a_task_runs_is_gone_from_its_next_act_on_github(saved):
    """Settings said "Saved", and the task went on with the token its own process had started with."""
    from ouroboros.tools.github import _acting_credential, _gh_env, github_token_from_env_or_settings

    save_owner(dict(document("old"), GITHUB_TOKEN="test-github-old"))
    with config.task_settings_scope(subagent_runtime.apply_task_start_settings()):
        save_owner(dict(document("old"), GITHUB_TOKEN=saved))  # the server's save: this process keeps its environment
        assert os.environ["GITHUB_TOKEN"] == "test-github-old"
        assert github_token_from_env_or_settings() == saved
        assert _acting_credential("github.com") == (saved, "settings GITHUB_TOKEN" if saved else "gh CLI host configuration")
        for child in (_gh_env(None), config.runtime_environ()):  # gh, and the shell's own gh or git
            assert child.get("GITHUB_TOKEN", "") == saved


def test_private_projection_uses_incoming_roster_and_keeps_empty_env(monkeypatch):
    """A task's frozen settings carry its catalog, so the review pool a task sees is
    the pool of ITS document even after the owner saves another; an empty string
    the owner saved stays an empty string in the projection."""
    from ouroboros.reviewer_slot_config import review_pool_rows

    def values(label):
        result = document(label)
        result["OUROBOROS_SUBAGENTS"] = json.dumps({"enabled": True, "items": [{
            "subagent_id": "actor", "name": "Actor", "recommended_use": "Review", "review_eligible": True,
            "route": {"kind": "api_model", "target_id": f"openai::{label}"}, "effort": "high"}]})
        return result

    save_owner(values("old"))
    monkeypatch.setenv("OUROBOROS_RETURN_REASONING", "")
    old = subagent_runtime.apply_task_start_settings()
    with config.task_settings_scope(old):
        assert config.runtime_setting("OUROBOROS_RETURN_REASONING", "missing") == ""
        save_owner(values("new"))
        new = subagent_runtime.apply_task_start_settings()
        assert [row.target_id for row in review_pool_rows()] == ["openai::old"]
        with config.task_settings_scope(new):
            assert [row.target_id for row in review_pool_rows()] == ["openai::new"]
            # The catalog is the task's own document value; it rides no environment.
            items = json.loads(config.runtime_settings()["OUROBOROS_SUBAGENTS"])["items"]
            assert items[0]["route"]["target_id"] == "openai::new"
            assert config.runtime_setting("OUROBOROS_SUBAGENTS") is None and "OUROBOROS_SUBAGENTS" not in new.environ
        assert [row.target_id for row in review_pool_rows()] == ["openai::old"]


def test_plugin_settings_reader_keeps_grants_and_reads_current_values(tmp_path):
    from ouroboros import extension_loader

    save_owner(document("old"))
    snapshot = subagent_runtime.apply_task_start_settings()
    def impl(granted):
        return extension_loader.PluginAPIImpl(extension_loader._PluginAPIConfig(
            skill_name="task-settings-only", permissions=["read_settings"],
            env_allowlist=["OPENAI_API_KEY", "CUSTOM_SERVICE_KEY"], state_dir=tmp_path,
            settings_reader=config.load_settings, granted_keys=granted))
    keys = ["OPENAI_API_KEY", "CUSTOM_SERVICE_KEY"]
    allowed, denied = impl(keys), impl([])
    save_owner(document("new"))
    with config.task_settings_scope(snapshot):
        # A skill's permitted configuration is current; the task's own reads keep the snapshot.
        assert allowed.get_settings(keys) == {"OPENAI_API_KEY": "test-key-new", "CUSTOM_SERVICE_KEY": "test-custom-new"}
        assert denied.get_settings(keys) == {}
        assert config.runtime_settings()["CUSTOM_SERVICE_KEY"] == "test-custom-old"
        assert observe()["key"] == "test-key-new" and observe()["effort"] == "high"


def test_script_and_companion_env_read_current_permitted_values(tmp_path):
    from ouroboros.extension_companion import companion_spawn_env
    from ouroboros.skill_loader import SkillReviewState, find_skill, save_enabled, save_review_state, save_skill_grants
    from ouroboros.tools import skill_exec
    from ouroboros.tools.registry import ToolContext

    skills, keys = tmp_path / "skills", ["CUSTOM_SERVICE_KEY", "OPENAI_API_KEY"]
    (skills / "envreader" / "scripts").mkdir(parents=True)
    (skills / "envreader" / "SKILL.md").write_text(
        "---\nname: envreader\ndescription: Prints its env.\nversion: 0.1.0\ntype: script\n"
        f"runtime: python3\nenv_from_settings: {json.dumps(keys)}\n"
        "scripts:\n  - name: show.py\n    description: Print env.\n---\nbody\n", encoding="utf-8")
    (skills / "envreader" / "scripts" / "show.py").write_text(
        f"import json, os\nprint(json.dumps({{k: os.environ.get(k) for k in {keys!r}}}))\n", encoding="utf-8")
    save_owner({**document("old"), "OUROBOROS_SKILLS_REPO_PATH": str(skills)})
    data = config.DATA_DIR
    loaded = find_skill(data, "envreader", repo_path=str(skills))
    save_review_state(data, "envreader", SkillReviewState(status="pass", content_hash=loaded.content_hash))
    save_enabled(data, "envreader", True)
    save_skill_grants(data, "envreader", keys, content_hash=loaded.content_hash,
                      requested_keys=keys, granted_permissions=[], requested_permissions=[])
    snapshot = subagent_runtime.apply_task_start_settings()
    save_owner({**document("new"), "OUROBOROS_SKILLS_REPO_PATH": str(skills)})
    with config.task_settings_scope(snapshot):
        raw = skill_exec._handle_skill_exec(ToolContext(repo_dir=tmp_path, drive_root=data),
                                            skill="envreader", script="scripts/show.py")
        printed = json.loads(json.loads(raw)["stdout"].strip().splitlines()[-1])
        # Both granted keys are current, the shared model key included.
        assert printed == {"CUSTOM_SERVICE_KEY": "test-custom-new", "OPENAI_API_KEY": "test-key-new"}
        # A key without a grant is still never forwarded.
        env = companion_spawn_env({"env": {}}, "token", env_allow=keys, granted_upper={"CUSTOM_SERVICE_KEY"},
                                  skill="envreader", skill_dir=None, state_dir=tmp_path / "state")
        assert env["CUSTOM_SERVICE_KEY"] == "test-custom-new" and "OPENAI_API_KEY" not in env
        assert config.runtime_settings()["CUSTOM_SERVICE_KEY"] == "test-custom-old"


def test_a_skill_its_script_and_its_companion_are_handed_provider_keys_clean(tmp_path, monkeypatch):
    """The document keeps a provider key as it was saved; whoever is given it, alone or in the added connections, gets
    it without outer whitespace. Every other secret goes as it is, for its spaces may be its own."""
    from ouroboros import extension_companion, extension_loader
    from ouroboros.tools import skill_exec

    padded, clean = "\t test-padded-key \r\n", "test-padded-key"
    row = {"kind": "gigachat", "name": "corp", "user": "u", "credentials": padded, "password": padded}
    kept = {"OPENAI_API_KEY": padded, "GIGACHAT_PASSWORD": padded, "CUSTOM_SERVICE_KEY": padded, "OUROBOROS_CONNECTIONS": [row]}
    handed = {**kept, "OPENAI_API_KEY": clean, "OUROBOROS_CONNECTIONS": [{**row, "credentials": clean}]}
    save_owner({**document("old"), **kept})
    assert {key: json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))[key] for key in kept} == kept
    api = extension_loader.PluginAPIImpl(extension_loader._PluginAPIConfig(
        skill_name="reader", permissions=["read_settings"], env_allowlist=list(kept), granted_keys=list(kept),
        state_dir=tmp_path, settings_reader=config.load_settings, plugin_api_generation="2.4"))
    assert api.get_settings(list(kept)) == api.get_settings_state(list(kept))["values"] == handed

    def environments():
        yield skill_exec._scrub_env(list(kept), tmp_path, "reader", granted_keys=list(kept))
        yield extension_companion.companion_spawn_env({"env": {}}, "token", env_allow=list(kept), granted_upper=set(kept),
                                                      skill="reader", skill_dir=None, state_dir=tmp_path)

    before = [{key: env[key] for key in kept} for env in environments()]
    assert before == [{key: str(value) for key, value in handed.items()}] * 2
    # A companion holds what its skill read, so neither that read nor the same key saved clean is a change to it.
    assert extension_companion._carries(before[1], {key: handed[key] for key in ("OPENAI_API_KEY", "CUSTOM_SERVICE_KEY")})
    save_owner({**document("old"), **handed})
    assert [{key: env[key] for key in kept} for env in environments()] == before
    # The launch gives them as text, the added connections as one JSON list, and this process exports them again as given.
    launched = {"OPENAI_API_KEY": padded, "GIGACHAT_PASSWORD": padded, "OUROBOROS_CONNECTIONS": json.dumps([row])}
    save_owner({key: value for key, value in document("old").items() if key not in kept})
    for key, value in launched.items():
        monkeypatch.setenv(key, value)
    config.apply_settings_to_env(config.load_settings())
    assert api.get_settings(list(launched)) == {key: handed[key] for key in launched}
    assert [{key: env[key] for key in launched} for env in environments()] == [{key: before[0][key] for key in launched}] * 2


def test_vision_child_gets_the_current_key_without_snapshot_in_ipc(monkeypatch):
    import pathlib
    from ouroboros.provider_connections import live_connection_account
    from ouroboros.settings_integrity import PROJECTED_SETTINGS_ENV, skill_environ
    from ouroboros.tools import shell, vision_process

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-operator")
    save_owner(document("old"))
    snapshot = subagent_runtime.apply_task_start_settings()
    save_owner(document("new"))
    subagent_runtime.apply_task_start_settings()
    revision = live_connection_account("openai::old")
    assert revision.startswith("api:openai#")

    class ReachedSpawn(Exception):
        pass

    def spawn(argv, **kwargs):
        env = kwargs["env"]
        assert env["OPENAI_API_KEY"] == "test-key-new"  # a model call in a child uses the current key
        assert env["OUROBOROS_EFFORT_TASK"] == "high"  # and the task's own snapshot otherwise
        assert "test-key" not in env[PROJECTED_SETTINGS_ENV]
        with config.task_settings_scope(task_settings_snapshot({}, env)):
            assert live_connection_account("openai::old") == revision
            launch = skill_environ()
            assert launch["ANTHROPIC_API_KEY"] == "test-key-operator" and "OPENAI_API_KEY" not in launch
        payload = pathlib.Path(argv[-1]).read_text()
        assert "test-key" not in payload and "test-custom" not in payload
        raise ReachedSpawn
    monkeypatch.setattr(shell, "_tracked_subprocess_run", spawn)
    with config.task_settings_scope(snapshot), pytest.raises(ReachedSpawn):
        vision_process.run_vision_child(child_timeout=2, subscription=False, prompt="test", model="openai::old")


def test_a_child_cannot_reuse_fast_or_revive_a_cleared_key_after_rotation():
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.provider_connections import live_processing_revision

    model = "openai::vision"
    config.SETTINGS_PATH.write_text(json.dumps({
        "OPENAI_API_KEY": "old", "OUROBOROS_MODEL_VISION": model,
        "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"vision": "fast"}}))
    old = save_role_choices({"vision": (model, False)})["vision"][-1]
    task = subagent_runtime.apply_task_start_settings()
    save_role_choices({}, OPENAI_API_KEY="new", OPENAI_API_SURFACE="chat_completions")
    with config.task_settings_scope(task):
        current = live_processing_revision(model)
        assert current.startswith("api:openai#") and current != old
        child = config.runtime_environ()
    with config.task_settings_scope(task_settings_snapshot({}, child)):
        assert live_processing_revision(model) == current
        assert json.loads(config.runtime_setting("OUROBOROS_MODEL_PROCESSING_PREFERENCES"))["vision"] == "fast"
        assert not resolve_processing_preference("vision", model=model, use_local=False, options={})
        save_role_choices({}, OPENAI_API_KEY="")
        assert config.runtime_setting("OPENAI_API_KEY") is None


def test_bundled_node_child_reads_projected_task_env():
    import subprocess
    import pathlib

    save_owner({"OPENAI_API_KEY": "old"})
    snapshot = subagent_runtime.apply_task_start_settings()
    with config.task_settings_scope(snapshot):
        node = str(pathlib.Path.home() / ".claudexor" / "node" / "bin" / "node") if (pathlib.Path.home() / ".claudexor" / "node" / "bin" / "node").exists() else "node"
        result = subprocess.run([node, "-e", "process.stdout.write(process.env.OPENAI_API_KEY)"],
                                env=config.runtime_environ(), text=True, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "old"


# --- the catalog rides no environment: its readers take the task's snapshot, else the document ----------------------

_TEXTS = {"ascii": "Reviews the change and names the risk. " * 90,
          "cyrillic": "Проверяет изменение и называет риск. " * 90,
          "astral": "🦊 сверяет 𝔘 каждую строку. " * 120}


def catalog_rows(text, count=50):
    """``count`` saved rows sharing one description: API and session rows with pins, efforts and access, every
    seventh switched off, every third marked Reviewer, the first (an API packet row) rechecking flags."""
    rows = []
    for i in range(count):
        session = i % 5 == 4
        route = ({"kind": "agent_session", "target_id": f"codex=gpt-row-{i}", "credential_profile_id": f"account-{i}"}
                 if session else {"kind": "api_model", "target_id": f"openai::row-{i}"})
        rows.append({"subagent_id": f"row-{i:02d}", "recommended_use": f"{i}: {text}", "route": route,
                     "effort": ("high", "low", "")[i % 3], "enabled": i % 7 != 6, "review_eligible": i % 3 == 0,
                     **({"access": "readonly"} if session else {"delivery": "packet" if i % 2 == 0 else "native"})})
    rows[0]["rechecks_flags"] = True
    return rows


def save_catalog(rows, **values):
    save_owner({**document("old"), **values, "OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": rows})})


def marked(rows):
    return [row["subagent_id"] for row in rows if row["enabled"] and row["review_eligible"]]


def catalog_readers():
    """What the four catalog readers see: the pool, its error, the configured routes Suggest offers."""
    from ouroboros.reviewer_slot_config import review_pool_rows, reviewer_slot_config_error
    from ouroboros.tools.control_models import known_models

    return ([row.slot_id for row in review_pool_rows()], reviewer_slot_config_error(),
            sorted(row["model"] for row in known_models() if "configured" in row["source"]))


@pytest.mark.parametrize("text", list(_TEXTS.values()), ids=list(_TEXTS))
def test_a_fifty_row_catalog_reaches_its_readers_whole_from_the_document_with_no_environment_copy(text):
    from ouroboros.composer_cognition import normalize_model_choice
    from ouroboros.configured_subagents import parse_configured_subagents
    from ouroboros.settings_integrity import projected_proposals

    rows = catalog_rows(text)
    save_catalog(rows)
    config.apply_settings_to_env(config.load_settings())  # a save's publication
    snapshot = subagent_runtime.apply_task_start_settings()
    with config.task_settings_scope(snapshot):
        child, inside, held = config.runtime_environ(), catalog_readers(), config.runtime_settings()
    for environ in (os.environ, snapshot.environ, child):
        assert "OUROBOROS_SUBAGENTS" not in environ and "OUROBOROS_SUBAGENTS" not in projected_proposals(environ)
        # Below one entry's portable ceiling: Windows counts UTF-16 units per variable, Linux bytes per string.
        assert max(len(f"{key}={value}".encode("utf-16-le")) // 2 for key, value in environ.items()) < 32767
    api = sorted(normalize_model_choice({"kind": "model", "model": row["route"]["target_id"]})["model"]
                 for row in rows if row["route"]["kind"] == "api_model")
    assert inside == catalog_readers() == (marked(rows), "", api)
    # Every row whole: ids, order, switches, routes, pins, efforts, access, delivery and the full text.
    assert parse_configured_subagents(held["OUROBOROS_SUBAGENTS"]).items == parse_configured_subagents(
        {"enabled": True, "items": rows}).items


def test_a_task_keeps_its_catalog_while_the_document_moves_and_a_new_task_reads_the_new_one():
    from ouroboros.settings_integrity import skill_settings
    from ouroboros.configured_subagents import parse_configured_subagents

    old, new = catalog_rows(_TEXTS["cyrillic"]), catalog_rows(_TEXTS["astral"], count=26)
    save_catalog(old)
    snapshot = subagent_runtime.apply_task_start_settings()
    save_catalog(new)
    with config.task_settings_scope(snapshot):
        assert catalog_readers()[0] == marked(old)
        assert [row.subagent_id for row in parse_configured_subagents(skill_settings()["OUROBOROS_SUBAGENTS"]).items] == [
            row["subagent_id"] for row in new]
        with config.task_settings_scope(subagent_runtime.apply_task_start_settings()):
            assert catalog_readers()[0] == marked(new)
        assert catalog_readers()[0] == marked(old)
    assert catalog_readers()[0] == marked(new)
    with config.task_settings_scope(subagent_runtime.apply_task_start_settings()):
        assert catalog_readers()[0] == marked(new)


def test_a_failed_reload_holds_a_catalog_only_where_one_is_still_available(monkeypatch):
    """The environment no longer remembers the last catalog, so a failed task-start reload keeps one only where a
    variable still carries it; otherwise its readers read the document strictly: unknown, never an empty pool."""
    from ouroboros.reviewer_slot_config import review_pool_rows, review_pool_slots, reviewer_slot_config_error
    from ouroboros.tools.control_models import known_models

    rows, operator = catalog_rows(_TEXTS["ascii"]), catalog_rows("Operator row.", count=3)
    save_catalog(rows)
    events = []
    disclose = lambda kind, **facts: events.append(kind)  # noqa: E731
    config.SETTINGS_PATH.write_text("{broken", encoding="utf-8")
    unknown = subagent_runtime.apply_task_start_settings_or_disclose("unknown", disclose)
    assert "OUROBOROS_SUBAGENTS" not in unknown.settings
    with config.task_settings_scope(unknown):
        with pytest.raises(ValueError, match="OUROBOROS_SUBAGENTS is unknown: settings document is not valid JSON"):
            review_pool_slots()
        assert reviewer_slot_config_error().startswith("OUROBOROS_SUBAGENTS is unknown")
        suggested = known_models()  # the other routes stay, the unknown catalog adds none
        assert suggested and not [row for row in suggested if "configured" in row["source"]]
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", json.dumps({"enabled": True, "items": operator}))
    with config.task_settings_scope(subagent_runtime.apply_task_start_settings_or_disclose("operator", disclose)):
        assert [row.slot_id for row in review_pool_rows()] == marked(operator)  # an operator's input stays usable
    monkeypatch.delenv("OUROBOROS_SUBAGENTS")
    config.SETTINGS_PATH.unlink()  # repaired by moving it aside, as an owner would
    save_catalog(rows)

    def boom():
        raise RuntimeError("reload failed elsewhere")

    monkeypatch.setattr(subagent_runtime, "apply_task_start_settings", boom)
    with config.task_settings_scope(subagent_runtime.apply_task_start_settings_or_disclose("readable", disclose)):
        assert [row.slot_id for row in review_pool_rows()] == marked(rows)  # the readable document answers
    assert events == ["task_start_settings_reload_failed"] * 3


@pytest.mark.parametrize("text", list(_TEXTS.values()), ids=list(_TEXTS))
@pytest.mark.parametrize("count", [26, 50])
def test_a_child_started_from_a_task_reads_the_whole_catalog_from_the_document(text, count):
    """The process boundary: the child's environment carries no catalog; the child reads the document."""
    import pathlib
    import subprocess
    import sys

    rows = catalog_rows(text, count=count)
    save_catalog(rows)
    with config.task_settings_scope(subagent_runtime.apply_task_start_settings()):
        env = config.runtime_environ()
    assert "OUROBOROS_SUBAGENTS" not in env
    code = ("import json, os, sys; sys.path.insert(0, sys.argv[1]); from ouroboros import config; "
            "from ouroboros.configured_subagents import parse_configured_subagents; "
            "items = parse_configured_subagents(config.load_settings(strict=True)['OUROBOROS_SUBAGENTS']).items; "
            "uses = [r.recommended_use for r in items]; "
            "print(json.dumps({'env': 'OUROBOROS_SUBAGENTS' in os.environ, 'uses': uses}))")
    run = subprocess.run([sys.executable, "-c", code, str(pathlib.Path(__file__).resolve().parents[1])], env=env,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr[-4000:]
    assert json.loads(run.stdout.strip().splitlines()[-1]) == {
        "env": False, "uses": [row["recommended_use"] for row in rows]}


@pytest.mark.parametrize("contents", ["null", "[]", '"settings"'])
def test_task_start_non_object_document_never_freezes_a_default_catalog(contents):
    from ouroboros.reviewer_slot_config import review_pool_slots
    from ouroboros.settings_integrity import SettingsDocumentUnknown

    save_catalog(catalog_rows(_TEXTS["ascii"]))
    held = subagent_runtime.apply_task_start_settings()
    config.SETTINGS_PATH.write_text(contents)
    with pytest.raises(SettingsDocumentUnknown):
        subagent_runtime.apply_task_start_settings()
    events = []
    with config.task_settings_scope(held):
        failed = subagent_runtime.apply_task_start_settings_or_disclose("broken", lambda *a, **kw: events.append(kw))
        with config.task_settings_scope(failed), pytest.raises(ValueError, match="OUROBOROS_SUBAGENTS is unknown"):
            review_pool_slots()
        assert catalog_readers()[0] == marked(catalog_rows(_TEXTS["ascii"]))
    assert len(events) == 1


def test_unknown_catalog_and_recovery_agree_across_facts_inspection_and_execution(monkeypatch):
    from ouroboros.reviewer_slot_config import review_pool_rows, review_pool_slots
    from ouroboros.settings_integrity import runtime_catalog_settings
    from ouroboros.subagent_inspection import inspect_subagent

    save_owner(document("old"))
    frozen = subagent_runtime.apply_task_start_settings()
    config.SETTINGS_PATH.write_text("{broken")
    failed = subagent_runtime.apply_task_start_settings_or_disclose("broken", lambda *a, **kw: None)
    assert "OUROBOROS_SUBAGENTS" not in failed.settings
    with config.task_settings_scope(failed):
        facts = json.loads(subagent_runtime.review_facts_block().split("\n\n", 1)[1])
        assert facts["source"] == "unknown" and not facts["pool_empty"] and not facts.get("main_self_review")
        catalog = subagent_runtime.current_model_visible_subagent_catalog()
        assert catalog["source"] == "unknown" and "not valid JSON" in catalog["error"]
        assert "not valid JSON" in subagent_runtime.subagent_catalog_section(catalog).operative_view
        with pytest.raises(Exception, match="unknown.*not valid JSON"):
            inspect_subagent("critic")
        with pytest.raises(ValueError, match="unknown.*not valid JSON"):
            review_pool_slots()
    # Recovery permits a real read, without retargeting an already valid frozen catalog
    # or replacing the failed task's other next-task settings with a new document's.
    config.SETTINGS_PATH.write_text(json.dumps(document("new")))
    for snapshot, model in ((failed, "openai::new"), (frozen, "openai::old")):
        with config.task_settings_scope(snapshot):
            [row] = review_pool_rows()
            assert row.target_id == model
            assert inspect_subagent("critic")["configured"]["route"]["target_id"] == model
            assert subagent_runtime.current_model_visible_subagent_catalog()["rows"][0]["requested_model"] == model
            facts = json.loads(subagent_runtime.review_facts_block().split("\n\n", 1)[1])
            assert facts["source"] == "structured" and facts["pool"][0]["model"] == model
            assert runtime_catalog_settings()["OUROBOROS_CONTEXT_MODE"] == snapshot.settings["OUROBOROS_CONTEXT_MODE"]


def test_safetys_second_check_finds_its_row_in_the_task_or_the_document_and_an_unknown_one_keeps_the_first(
        supervisor, monkeypatch):
    from ouroboros import safety
    from ouroboros.settings_integrity import runtime_catalog_settings

    monkeypatch.setattr(safety, "runtime_catalog_settings", runtime_catalog_settings)  # the real reader, not the stub
    save_catalog(catalog_rows(_TEXTS["cyrillic"]))
    snapshot = subagent_runtime.apply_task_start_settings()
    with config.task_settings_scope(snapshot):
        # The task kept its roster, but each check still needs a current mask.
        config.SETTINGS_PATH.write_text("{broken", encoding="utf-8")
        ok, message = safety.check_safety("write_remote", {"n": 1}, ctx=supervisor.ctx)
        assert not ok and "SAFETY_UNAVAILABLE" in message and "configured mask is unavailable" in message
        assert not supervisor.calls and not any(e["type"] == "safety_verdict" for e in supervisor.events)

        # Repair the document with a different roster. Only the snapshot has row-00.
        config.SETTINGS_PATH.write_text(json.dumps(document("new")), encoding="utf-8")
        supervisor.later()
        supervisor.replies.extend([{"status": "DANGEROUS", "reason": "first"}, {"status": "SAFE", "reason": "overturned"}])
        assert safety.check_safety("write_remote", {"n": 1}, ctx=supervisor.ctx)[0]
    assert len(supervisor.calls) == 2
    assert supervisor.calls[1]["model_role"] == "safety_recheck"
    assert supervisor.calls[1]["light_model"] == "openai::row-0"
    verdict = next(event for event in supervisor.events if event["type"] == "safety_verdict")
    assert verdict["verdicts"][1]["row_id"] == "row-00"  # the marked row, read with no environment copy

    # Without a snapshot, the roster read can fail while the first checker answers.
    model_call = safety._safety_model_call

    def corrupt_after_first(**kwargs):
        reply = model_call(**kwargs)
        config.SETTINGS_PATH.write_text("{broken", encoding="utf-8")
        return reply

    monkeypatch.setattr(safety, "_safety_model_call", corrupt_after_first)
    supervisor.replies.append({"status": "DANGEROUS", "reason": "first flag"})
    ok, message = safety.check_safety("write_remote", {"n": 2}, ctx=supervisor.ctx)
    assert not ok and "first: DANGEROUS — first flag" in message and len(supervisor.calls) == 3
    failed = [event for event in supervisor.events if event["type"] == "safety_second_check_failed"]
    assert len(failed) == 1 and "its roster is unreadable" in failed[0]["error"]
