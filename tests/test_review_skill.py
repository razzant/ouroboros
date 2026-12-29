"""``skill_review`` → ``review_change(subject="skill")``: one review machinery for a skill payload (owner 21.10, 1A).

Every seat of a skill wave answers the one skill question in the findings-only form over the payload frozen at
its loader hash; the wave is review_change's own (panel by strictness, custody, the paid stamp, $0 reuse, the
ledger record ``surface="skill"``), and ``state/skills/<name>/review.json`` is the run gate's projection of that
record. The seats are fake and offline (the golden physical seam); no model is ever called.
"""
from __future__ import annotations

import json
import pathlib
from pathlib import Path
from types import SimpleNamespace

import pytest

import ouroboros.review_substrate as substrate
from ouroboros import review_ledger
from ouroboros.skill_loader import load_review_state
from ouroboros.tools.registry import ToolContext
from tests import _contributor_packet_shared as shared
from tests._skill_review_shared import _build_script_skill as _build_skill
from tests.review_pool_rosters import set_review_pool

CLEAN = "[]\nNO_FINDINGS"
HARD = json.dumps([{"item": "no_repo_mutation", "verdict": "FAIL", "severity": "advisory",
                    "reason": "scripts/hello.py commits to ~/Ouroboros/repo"}])
SOFT = json.dumps([{"item": "error_handling", "verdict": "FAIL", "severity": "critical",
                    "reason": "the script swallows every exception"}])
UNKNOWN = json.dumps([{"item": "invented_item", "verdict": "FAIL", "severity": "critical", "reason": "not a checklist item"}])


def _seam(sends, answers):
    def answer(request, slot, actor, *, retry_state, pending_invocation_checkpoint):
        actor.raw_text = answers.get(slot.slot_id, CLEAN)
        return actor

    return shared.golden_physical_seam(sends, answer=answer)


@pytest.fixture
def harness(tmp_path, monkeypatch):
    """A reviewable script skill in the drive's external bucket, the golden pool and an offline seam."""
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", "")
    monkeypatch.delenv("OUROBOROS_REVIEW_MAX_CYCLES", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-review-key")
    # That review key also makes the Safety Supervisor's model reachable, so a registry edit would send its reading to
    # the provider. These tests stay offline: the check lets their edits through, as other keyed edit tests stub it.
    from ouroboros import safety
    monkeypatch.setattr(safety, "check_safety", lambda *a, **k: (True, ""))
    set_review_pool(monkeypatch, shared.golden_pool())
    system = Path(shared.init_installed_body(tmp_path / "ouroboros")["repo"])
    drive = tmp_path / "ouroboros" / "data"
    for sub in ("logs", "locks", "state"):
        (drive / sub).mkdir(parents=True)
    skill_dir = _build_skill(drive / "skills" / "external", "weather")
    ctx = ToolContext(repo_dir=system, system_repo_dir=system, drive_root=drive, task_id="task-skill")
    sends, answers = [], {}
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends, answers))
    return SimpleNamespace(ctx=ctx, drive=drive, skill_dir=skill_dir, sends=sends, answers=answers, system=system,
                           monkeypatch=monkeypatch)


def _review(harness, **kwargs):
    from ouroboros.skill_review import review_skill

    return review_skill(harness.ctx, "weather", **kwargs)


def _state(harness):
    return load_review_state(harness.drive, "weather", skill_type="script", skill_dir=harness.skill_dir)


def test_skill_review_tool_returns_a_typed_missing_key(harness):
    from ouroboros.tools import skill_exec
    from tests.test_skill_review_runner import _reset_queue

    h = harness
    h.monkeypatch.delenv("OPENROUTER_API_KEY")
    h.monkeypatch.setattr(skill_exec, "_skill_tool_preflight", lambda *args: "")
    h.ctx._active_builtin_tool_result = None
    _reset_queue()
    try:
        text = skill_exec._handle_review_skill(h.ctx, skill="weather", reviewers=["t1"], reason="fixture")
    finally:
        _reset_queue()
    assert h.ctx._active_builtin_tool_result.code == "SKILL_REVIEW_AUTH_REQUIRED"
    assert "Add an API key or sign in" in text and h.sends == []


@pytest.mark.parametrize("marked,healthy,expected", [
    (False, 2, "PASS"), (True, 2, "PASS"), (True, 1, "NOT_DISPATCHED"),
])
def test_unavailable_skill_seat_keeps_the_original_quorum(harness, marked, healthy, expected):
    from ouroboros.review_state import load_state
    from tests.review_pool_rosters import pool_roster, pool_seat

    h = harness
    voters = ["t1", "s1"][:healthy]
    roster = pool_roster(pool_seat("unavailable", "openai::gpt-5", marked=marked),
                         *(pool_seat(seat, "openai/gpt-5") for seat in voters))
    set_review_pool(h.monkeypatch, roster)
    h.monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    physical_send = substrate.ReviewCoordinator._run_slot
    reservations = {}

    def send(self, request, slot, **kwargs):
        attempt = load_state(h.drive).attempts[-1]
        reservations[slot.slot_id] = {row["slot_id"]: row["operation_state"] for row in attempt.triad_raw_results}
        return physical_send(self, request, slot, **kwargs)

    h.monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", send)
    outcome = _review(h, reviewers=["unavailable", *voters], reason="exercise selected panel")
    record = review_ledger.load_record(h.drive, outcome.record_id)
    assert record["verdict"]["aggregate"] == expected, outcome.error
    sent = sorted(s["slot_id"] for s in h.sends)
    assert sent == (sorted(voters) if expected == "PASS" else [])
    assert set(reservations) == set(sent)
    for roster_at_send in reservations.values():
        assert roster_at_send["unavailable"] == "not_dispatched"
    quorum = record["verdict"]["quorum"]
    assert (quorum["assigned"], quorum["required"], quorum["responded"]) == (healthy + int(marked), 2, len(sent))
    rows = {row["seat_id"]: row for row in record["rows"]}
    withheld = rows["unavailable"]
    assert (withheld["operation_state"], withheld["failure_code"], withheld["usd"]) == (
        "not_dispatched", "missing_credential", 0)
    assert withheld["additional"] == (not marked) and "Settings" in withheld["reported_cause"]
    assert all(rows[seat]["operation_state"] == "not_dispatched" for seat in set(voters) - set(sent))


@pytest.mark.parametrize("remote_count", [1, 2])
def test_disabled_session_engines_keep_the_paid_panel_quorum(harness, remote_count):
    from ouroboros import remote_engines
    from tests.review_pool_rosters import pool_roster, pool_seat

    h = harness
    h.monkeypatch.setattr(remote_engines, "engine_connection_rows", lambda settings=None: [
        {"name": "offline", "ssh_host": "example.invalid", "enabled": False},
    ])
    roster = []
    for i in range(remote_count):
        row = pool_seat(f"session{i}", "codex=gpt-6", kind="agent_session")
        row["route"]["engine"] = "offline"
        roster.append(row)
    api = ["s1", "t1"][:3 - remote_count]
    roster.extend(pool_seat(seat, "openai/gpt-5") for seat in api)
    set_review_pool(h.monkeypatch, pool_roster(*roster))
    result = _review(h, reviewers=[row["subagent_id"] for row in roster], reason="check configured seats")
    record = review_ledger.load_record(h.drive, result.record_id)
    assert sorted(send["slot_id"] for send in h.sends) == (api if remote_count == 1 else [])
    assert record["verdict"]["aggregate"] == ("PASS" if remote_count == 1 else "NOT_DISPATCHED")
    assert record["verdict"]["quorum"]["assigned"] == 3
    assert [row["failure_code"] for row in record["rows"] if row["seat_id"].startswith("session")] == [
        "remote_engine_disabled"] * remote_count


def test_disabled_skill_reviewer_connection_returns_typed_unavailability(harness):
    from ouroboros import config
    from ouroboros.provider_models import CONNECTIONS_KEY
    from ouroboros.tools import skill_exec
    from tests.review_pool_rosters import pool_roster, pool_seat
    from tests.test_skill_review_runner import _reset_queue

    h = harness
    settings = h.drive / "settings.json"
    h.monkeypatch.setattr(config, "SETTINGS_PATH", settings)
    settings.write_text(json.dumps({CONNECTIONS_KEY: [{"kind": "openrouter", "name": "spare", "enabled": False}]}))
    set_review_pool(h.monkeypatch, pool_roster(pool_seat("reviewer", "openrouter@spare::openai/gpt-5")))
    h.monkeypatch.setattr(skill_exec, "_skill_tool_preflight", lambda *args: "")
    h.ctx._active_builtin_tool_result = None
    _reset_queue()
    try:
        text = skill_exec._handle_review_skill(h.ctx, skill="weather")
    finally:
        _reset_queue()
    assert h.sends == []
    result = h.ctx._active_builtin_tool_result
    assert result is not None and (result.status, result.code) == ("unavailable", "SKILL_REVIEW_CONNECTION_UNAVAILABLE"), text
    assert "spare" in text and "disabled" in text and "Settings" in text
    from ouroboros.skill_review_history import review_history_detail
    reference = json.loads(text.rsplit("Review reference: ", 1)[1])
    detail = review_history_detail(h.drive, "weather", reference["record_id"])
    assert "no panel was dispatched" in detail["markdown"]
    assert "counts toward Max Review Cycles" not in detail["markdown"]


@pytest.mark.parametrize("route", ["agent_session", "api"])
def test_remote_engine_refusal_reaches_tool_and_card(harness, route):
    from ouroboros import remote_engines
    from ouroboros.skill_review_runner import skill_review_ui_projection
    from ouroboros.tools import skill_exec
    from tests.review_pool_rosters import pool_roster, pool_seat
    from tests.test_skill_review_runner import _reset_queue

    h = harness
    h.monkeypatch.setattr(remote_engines, "engine_connection_rows", lambda settings=None: [
        {"name": "offline", "ssh_host": "example.invalid", "enabled": False}])
    if route == "agent_session":
        seat = pool_seat("reviewer", "codex=gpt-6", kind="agent_session")
        seat["route"]["engine"] = "offline"
    else:
        seat = pool_seat("reviewer", "claudexor@offline::codex=gpt-6")
    set_review_pool(h.monkeypatch, pool_roster(seat))
    h.monkeypatch.setattr(skill_exec, "_skill_tool_preflight", lambda *args: "")
    h.ctx._active_builtin_tool_result = None
    _reset_queue()
    try:
        text = skill_exec._handle_review_skill(h.ctx, skill="weather")
    finally:
        _reset_queue()
    outcome = h.ctx._active_builtin_tool_result
    assert outcome and (outcome.status, outcome.code) == ("unavailable", "SKILL_REVIEW_CONNECTION_UNAVAILABLE"), text
    assert not h.sends and "offline" in text and "Claudexor engines" in text
    job = skill_review_ui_projection(h.drive, "weather")["current"]
    assert (job["dispatch_refusal_code"], job["dispatch_refusal_settings"]) == ("connection_unavailable", "engines")


@pytest.mark.parametrize("code", ["remote_engine_disabled", "remote_engine_unconfigured", "remote_engine_untrusted",
                                  "remote_engine_identity_changed", "remote_ssh_missing"])
def test_remote_engine_seat_refusal_without_top_level_kind(code):
    from ouroboros.tools.review_skill import reviewer_access_refusal

    row = {"failure_code": code, "reported_cause": "Engine office is unavailable."}
    kind, explanation, page = reviewer_access_refusal({"rows": [row]})
    assert (kind, page) == ("connection_unavailable", "engines")
    assert "office" in explanation and "Claudexor engines" in explanation
    assert not reviewer_access_refusal({"rows": [{**row, "additional": True}]})[0]


@pytest.mark.parametrize("model,settings,reason", [
    ("claudexor::codex=gpt", {}, ""),
    ("gigachat::GigaChat", {"GIGACHAT_USER": "fixture", "GIGACHAT_PASSWORD": "fixture"}, ""),
    ("gigachat::GigaChat", {"GIGACHAT_USER": "fixture"}, "missing_credential"),
    ("openai-compatible::model", {"OPENAI_COMPATIBLE_BASE_URL": "http://localhost/v1"}, ""),
    ("openai-compatible::model", {"OPENAI_API_KEY": "fixture"}, "connection_unavailable"),
])
def test_skill_credential_admission_uses_connection_readiness(monkeypatch, model, settings, reason):
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.tools.review_admission import skill_credential_admission

    for key in ("GIGACHAT_CREDENTIALS", "GIGACHAT_USER", "GIGACHAT_PASSWORD", "OPENAI_API_KEY",
                "OPENAI_BASE_URL", "OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_BASE_URL"):
        monkeypatch.setenv(key, settings.get(key, ""))
    plan = {"models": [model], "slot_ids": ["one"], "use_local": [False], "routes": [ReviewRouteKind.API_CHAT],
            "additional": [False], "parts": [("skill",)], "retrieves": [False]}
    admitted, withheld, refusal = skill_credential_admission(plan)
    assert (refusal or {}).get("kind", "") == reason
    assert admitted["models"] == ([] if reason else [model])
    assert [row["failure_code"] for row in withheld] == ([reason] if reason else [])


def test_one_reviewer_with_a_reason_reviews_the_skill_and_the_same_bytes_reuse_the_record(harness):
    first = _review(harness, reviewers=["t1"], reason="small payload")
    assert (first.status, first.paid, first.reused, first.pending) == ("clean", True, False, False), first.error
    assert [send["slot_id"] for send in harness.sends] == ["t1"] and first.panel["assigned"] == ["t1"]
    record = review_ledger.load_record(harness.drive, first.record_id)
    assert record["surface"] == "skill" and record["subject"]["kind"] == "skill"
    assert record["subject"]["skill"] == "weather" and record["subject"]["content_hash"] == first.content_hash
    assert set(record["subject"]["files"]) == {"SKILL.md", "scripts/hello.py"}
    assert record["brief"]["parts"] == ["skill"] and record["brief"]["checklist"]["severity_policy"]["no_repo_mutation"] == "critical"
    assert record["brief"]["skill"]["name"] == "weather" and record["verdict"]["per_question"] == {"skill": "PASS"}
    state = _state(harness)
    assert (state.status, state.record_id, state.content_hash) == ("clean", first.record_id, first.content_hash)
    assert state.gate_for(first.content_hash)["executable_review"] is True
    assert state.seats and state.seats[0]["seat_id"] == "t1" and state.governance["packet"]["owed_chars"] > 0

    again = _review(harness, reviewers=["t1"], reason="small payload")
    assert again.reused is True and again.record_id == first.record_id and len(harness.sends) == 1


@pytest.mark.parametrize("case", ["continuous", "explicit_off", "action_permission", "external_editor",
                                 "automatic_prior_grant", "without_revision", "revoked_before_review", "later_manifest"])
def test_owner_repair_continues_only_explicit_local_keys_after_review(harness, case):
    """Real local grant → edit/review → script use, with a simulated owner press and offline reviewer."""
    from ouroboros import config
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.skill_lifecycle_actions import run_skill_action
    from ouroboros.skill_loader import find_skill, grant_status_for_skill, load_enabled
    from ouroboros.skill_repair_admission import record_repair_admission
    from ouroboros.skill_review_runner import run_skill_review_lifecycle_blocking
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.tools.skill_exec import _handle_skill_exec

    h = harness
    h.monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    h.monkeypatch.setenv("OUROBOROS_DATA_DIR", str(h.drive))
    h.monkeypatch.setattr(config, "DATA_DIR", h.drive)
    h.monkeypatch.setattr(config, "SETTINGS_PATH", h.drive / "settings.json")
    settings = h.drive / "settings.json"
    automatic = case == "automatic_prior_grant"
    settings.write_text(json.dumps({"FIXTURE_KEY": "saved-example", "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS": automatic}))
    manifest = h.skill_dir / "SKILL.md"
    action = ["notify_owner"] if case == "action_permission" else []
    manifest.write_text(manifest.read_text().replace("scripts:\n", (
        f"permissions: {json.dumps(action)}\nenv_from_settings: [FIXTURE_KEY, LATER_FIXTURE_KEY]\nscripts:\n")))
    script = h.skill_dir / "scripts" / "hello.py"
    script.write_text("import os\nprint('v1', os.getenv('FIXTURE_KEY') == 'saved-example', 'LATER_FIXTURE_KEY' in os.environ)\n")
    # A per-install note is not part of the version; the proof uses the ordinary release digest.
    (h.skill_dir / ".self_authored.json").write_text("{}\n")
    old = _review(h, reviewers=["t1"], reason="fixture payload")
    assert old.status == "clean", old.error
    if automatic:
        assert old.auto_granted_keys == ["FIXTURE_KEY"]
    else:
        selection = "" if case == "without_revision" else old.content_hash
        approved = run_skill_action(h.ctx, "weather", "grant", expected_content_hash=selection,
                                    items=["FIXTURE_KEY", *action], _owner_actor="owner_ui")
        assert approved["ok"] and approved["granted_keys"] == ["FIXTURE_KEY"], approved

    def use():
        return _handle_skill_exec(h.ctx, skill="weather", script="hello.py")

    assert run_skill_action(h.ctx, "weather", "enable", _owner_actor="owner_ui")["ok"]
    assert "v1 True False" in use()
    settings.write_text(json.dumps({"FIXTURE_KEY": "saved-example", "LATER_FIXTURE_KEY": "ungranted-example",
                                    **({"UNGRANTED_FIXTURE_KEY": "not-approved"} if case == "later_manifest" else {}),
                                    "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS": False}))
    saved_values = settings.read_bytes()
    grants_path = h.drive / "state" / "skills" / "weather" / "grants.json"
    registry = ToolRegistry(repo_dir=h.system, drive_root=h.drive)
    repair = registry._ctx
    repair.system_repo_dir = h.system
    repair.task_id = "weather-repair"
    repair.task_constraint = TaskConstraint(skill_name="weather", payload_root="skills/external/weather")
    repair.task_metadata = {"origin_suppressed": True, "ui_control": {"name": "skill_repair", "pressed_at": "2026-11-21T12:00:00Z"}}
    record_repair_admission(h.drive, "weather", task_id=repair.task_id, base_content_hash=old.content_hash, owner_request=True)
    if case == "external_editor":
        script.write_text(script.read_text().replace("'v1'", "'v2'"))
    else:
        result = registry.execute("edit_text", {"root": "skill_payload", "path": "scripts/hello.py",
                                               "old_str": "'v1'", "new_str": "'v2'"})
        assert "Replaced" in result, result
        assert "SKILL_EXEC_GRANT_REQUIRED" in use(), "owner_edit alone does not carry the old key"
    if case == "revoked_before_review":
        grants_path.unlink()
    elif case == "later_manifest":
        manifest.write_text(manifest.read_text().replace("LATER_FIXTURE_KEY]", "LATER_FIXTURE_KEY, UNGRANTED_FIXTURE_KEY]"))
    if case == "explicit_off":
        assert run_skill_action(h.ctx, "weather", "disable", _owner_actor="owner_ui")["ok"]

    def review():
        return run_skill_review_lifecycle_blocking(repair, "weather", reviewers=["t1"], reason="fixture payload")

    fresh = find_skill(h.drive, "weather")
    result = review()
    assert (result["status"], result["content_hash"]) == ("clean", fresh.content_hash), result
    assert fresh.content_hash != old.content_hash
    grant = grant_status_for_skill(h.drive, find_skill(h.drive, "weather"))
    assert grant["granted_permissions"] == []
    if case in {"continuous", "explicit_off", "action_permission"}:
        assert grant["granted_keys"] == ["FIXTURE_KEY"] and grant["pending_keys"] == ["LATER_FIXTURE_KEY"]
    else:
        assert grant["granted_keys"] == []
        if case == "later_manifest":
            assert "UNGRANTED_FIXTURE_KEY" in grant["pending_keys"]

    if case == "continuous":
        assert "v2 True False" in use()
        grants_path.unlink()  # the same accepted bytes/settled review must not reissue a revoked grant
        again = review()
        assert again["status"] == "clean" and len(h.sends) == 2, again
        assert not grants_path.exists() and "v2 False False" in use()
    elif case == "explicit_off":
        assert not load_enabled(h.drive, "weather") and "disabled" in use()
    elif case == "action_permission":
        assert "notify_owner" in use()
    elif case == "revoked_before_review":
        assert not grants_path.exists() and "v2 False False" in use()
    else:
        assert "SKILL_EXEC_GRANT_REQUIRED" in use()
    assert settings.read_bytes() == saved_values


@pytest.mark.parametrize("form", ["direct", "edits", "batch"])
def test_an_earlier_grant_takes_one_click_then_repairs_keep_the_explicit_key(harness, form):
    """A grant saved without the host's receipt does not follow a Repair: the owner grants the saved field once on the
    repaired files, without entering it again. From then on two edit → review cycles and a separate next Repair keep
    it. The direct edit_text, its edits[] series and edit_batch take the same predicted/observed transition."""
    from ouroboros import config
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.skill_grant_follow import installation_of, load_receipt, receipt_tip
    from ouroboros.skill_lifecycle_actions import run_skill_action
    from ouroboros.skill_loader import find_skill, grant_status_for_skill, save_skill_grants
    from ouroboros.skill_repair_admission import record_repair_admission
    from ouroboros.skill_review_runner import run_skill_review_lifecycle_blocking
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.tools.skill_exec import _handle_skill_exec

    h = harness
    # The first synthetic Repair needs one review before the grant and two after it.
    # Its offline fake seat still exercises the real per-task review allowance.
    h.monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "3")
    h.monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    h.monkeypatch.setenv("OUROBOROS_DATA_DIR", str(h.drive))
    h.monkeypatch.setattr(config, "DATA_DIR", h.drive)
    h.monkeypatch.setattr(config, "SETTINGS_PATH", h.drive / "settings.json")
    settings = h.drive / "settings.json"
    settings.write_text(json.dumps({"FIXTURE_KEY": "saved-example", "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS": False}))
    saved_values = settings.read_bytes()
    manifest = h.skill_dir / "SKILL.md"
    manifest.write_text(manifest.read_text().replace("scripts:\n", "env_from_settings: [FIXTURE_KEY]\nscripts:\n"))
    script = h.skill_dir / "scripts" / "hello.py"
    script.write_text("import os\nprint('v0', os.getenv('FIXTURE_KEY') == 'saved-example')\n")
    first = _review(h, reviewers=["t1"], reason="fixture payload")
    assert first.status == "clean", first.error
    # A decision saved the way grants were saved before the host kept receipts: exact bytes, nothing more.
    save_skill_grants(h.drive, "weather", ["FIXTURE_KEY"], content_hash=first.content_hash, requested_keys=["FIXTURE_KEY"])
    assert run_skill_action(h.ctx, "weather", "enable", _owner_actor="owner_ui")["ok"]
    registry = ToolRegistry(repo_dir=h.system, drive_root=h.drive)

    def use():
        return _handle_skill_exec(h.ctx, skill="weather", script="hello.py")

    def repair(task_id):
        ctx = registry._ctx
        ctx.system_repo_dir, ctx.task_id = h.system, task_id
        ctx.task_constraint = TaskConstraint(skill_name="weather", payload_root="skills/external/weather")
        ctx.task_metadata = {"origin_suppressed": True,
                             "ui_control": {"name": "skill_repair", "pressed_at": "2026-11-23T12:00:00Z"}}
        record_repair_admission(h.drive, "weather", task_id=task_id, owner_request=True,
                                base_content_hash=find_skill(h.drive, "weather").content_hash)
        return ctx

    def edit(version):
        change = {"old_str": repr(f"v{version - 1}"), "new_str": repr(f"v{version}")}
        if form == "batch":
            result = registry.execute("edit_batch", {"root": "skill_payload",
                                                     "edits": [{"path": "scripts/hello.py", **change}]})
        else:
            result = registry.execute("edit_text", {"root": "skill_payload", "path": "scripts/hello.py",
                                                    **(change if form == "direct" else {"edits": [change]})})
        assert "Replaced" in result or " applied 1 edit(s)" in result, result
        current = find_skill(h.drive, "weather")
        assert grant_status_for_skill(h.drive, current)["granted_keys"] == [], "an edit grants nothing"
        return current.content_hash

    def reviewed(ctx):
        result = run_skill_review_lifecycle_blocking(ctx, "weather", reviewers=["t1"], reason="fixture payload")
        assert result["status"] == "clean", result
        return grant_status_for_skill(h.drive, find_skill(h.drive, "weather"))

    ctx = repair("weather-repair-1")
    edited = edit(1)
    status = reviewed(ctx)
    assert status["granted_keys"] == [] and status["earlier_grant"]["keys"] == ["FIXTURE_KEY"], "no receipt, no carry"
    assert "SKILL_EXEC_GRANT_REQUIRED" in use() and load_receipt(h.drive, "weather") == {}
    clicked = run_skill_action(h.ctx, "weather", "grant", expected_content_hash=edited, items=["FIXTURE_KEY"],
                               _owner_actor="owner_ui")  # the one click
    assert clicked["ok"] and clicked["granted_keys"] == ["FIXTURE_KEY"] and "v1 True" in use()
    installation = installation_of(h.drive, "weather", find_skill(h.drive, "weather").skill_dir)
    assert load_receipt(h.drive, "weather")["digest"] == edited
    for version, task_id in ((2, "weather-repair-1"), (3, "weather-repair-1"), (4, "weather-repair-2")):
        if task_id != ctx.task_id:
            ctx = repair(task_id)  # a separate next Repair continues the same receipt
        edited = edit(version)
        assert receipt_tip(h.drive, "weather", installation) == edited, "predicted and observed"
        assert reviewed(ctx)["granted_keys"] == ["FIXTURE_KEY"] and f"v{version} True" in use()
        receipt = load_receipt(h.drive, "weather")
        assert (receipt["digest"], receipt["keys"], "tip" in receipt) == (edited, ["FIXTURE_KEY"], False)
    assert settings.read_bytes() == saved_values, "the saved value was never entered again"


def test_the_checklist_rule_decides_what_is_a_blocker_and_a_blocker_does_not_stop_the_skill(harness):
    """A hard trust-boundary item is a blocker even when the seat called it advisory (the severity policy is
    applied before the verdict is read); the named seat alone is asked, and outside Cyber Pro the blocker is
    recorded and returned without vetoing the skill."""
    harness.monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", "blocking")  # retired: read by nothing
    harness.answers["t2"] = HARD
    outcome = _review(harness, reviewers=["t2"], reason="small payload")
    assert outcome.status == "blockers" and [send["slot_id"] for send in harness.sends] == ["t2"]
    assert outcome.panel["assigned"] == ["t2"] and "widened_from" not in outcome.panel
    [finding] = [f for f in outcome.findings if not f.get("additional")]
    assert (finding["item"], finding["severity"], finding["seat_id"], finding["part"]) == ("no_repo_mutation", "critical", "t2", "skill")
    record = review_ledger.load_record(harness.drive, outcome.record_id)
    assert record["verdict"]["aggregate"] == "FAIL" and record["verdict"]["per_row"]["t2"] == "FAIL"
    state = _state(harness)
    gate = state.gate_for(outcome.content_hash)
    assert state.status == "blockers" and gate["executable_review"] is True
    assert gate["blocking_reason"] == "blockers_allowed_by_advisory_enforcement"


@pytest.mark.parametrize("answer, item", [(SOFT, "error_handling"), (UNKNOWN, "invented_item")])
def test_an_advisory_item_and_an_unknown_item_warn_and_never_block(harness, answer, item):
    """Parity with today's aggregation (owner addendum 21.10 ~01:50): a FAIL on one of the four advisory items or
    on a name outside the checklist is a warning, whatever severity the seat wrote."""
    harness.answers["t1"] = answer
    outcome = _review(harness, reviewers=["t1"], reason="small payload")
    assert outcome.status == "warnings", outcome.error
    [finding] = [f for f in outcome.findings if not f.get("additional")]
    assert (finding["item"], finding["severity"]) == (item, "advisory")
    record = review_ledger.load_record(harness.drive, outcome.record_id)
    assert record["verdict"]["aggregate"] == "PASS" and record["verdict"]["advisory_findings"]
    assert _state(harness).gate_for(outcome.content_hash)["executable_review"] is True


def test_an_unreadable_findings_array_is_no_answer_and_a_readable_entry_beside_junk_still_counts(harness):
    """A seat whose array carries no readable entry (no ``item``, no PASS/FAIL ``verdict``) has not answered:
    the one Advisory reviewer's wave stays pending and non-executable, never clean (grok 1 / astra 4); a
    seat with one readable FAIL beside junk counts for what it said."""
    harness.answers["t1"] = json.dumps([{"item": "host_token_handling", "severity": "critical", "reason": "prints the token"}])
    outcome = _review(harness, reviewers=["t1"], reason="small payload")
    assert (outcome.status, outcome.pending, outcome.paid) == ("pending", False, True), outcome.error
    assert "QUORUM_FAILED" in outcome.error or "quorum" in outcome.error.lower(), outcome.error
    record = review_ledger.load_record(harness.drive, outcome.record_id)
    assert record["verdict"]["aggregate"] == "QUORUM_FAILED" and record["rows"][0]["answers"]["skill"]["status"] == "unanswered"
    assert "1 of its 1 entries have no item or no PASS/FAIL verdict" in record["rows"][0]["answers"]["skill"]["error"]
    assert _state(harness).gate_for(outcome.content_hash)["executable_review"] is False

    (harness.skill_dir / "SKILL.md").write_text("# weather\n\nRevised.\n", encoding="utf-8")
    harness.answers["t1"] = json.dumps([{"unexpected": "not a finding"},
                                        {"item": "no_repo_mutation", "verdict": "FAIL", "severity": "advisory", "reason": "commits"}])
    outcome = _review(harness, reviewers=["t1"], reason="small payload")
    assert outcome.status == "blockers" and len(harness.sends) == 2, outcome.error
    [finding] = [f for f in outcome.findings if not f.get("additional")]
    assert (finding["item"], finding["severity"]) == ("no_repo_mutation", "critical")


# --- the brief: change-focused re-review (3A), the packet's size, the governance owed -------------------------


def _capturing_seam(sends, answers, briefs):
    """The golden seam plus what each seat was GIVEN: the packet prompt or the retrieving seat's task."""
    def answer(request, slot, actor, *, retry_state, pending_invocation_checkpoint):
        task = (request.slot_session_tasks or {}).get(slot.slot_id) or request.session_task or ""

        def text(content):  # a message's content: a string, or the provider's list of text/cache blocks
            if isinstance(content, list):
                return "\n".join(str(block.get("text") or "") for block in content if isinstance(block, dict))
            return str(content or "")

        briefs[slot.slot_id] = task or "\n".join(text(m.get("content")) for m in (request.messages or []))
        actor.raw_text = answers.get(slot.slot_id, CLEAN)
        return actor

    return shared.golden_physical_seam(sends, answer=answer)


@pytest.fixture
def briefing(harness):
    briefs: dict = {}
    harness.monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _capturing_seam(harness.sends, harness.answers, briefs))
    harness.briefs = briefs
    return harness


def test_a_re_review_after_an_edit_is_change_focused_in_every_mode_and_judges_the_whole_skill(briefing):
    """3A: the brief says what changed since the last verdict — added, modified and removed files with a unified
    diff from the retained earlier copy — to every seat asked, a seat that did not see the first wave too; the verdict
    is on the whole skill."""
    from ouroboros.tools.review_checklist import load_checklist_section

    h = briefing
    (h.skill_dir / "docs.txt").write_text("first notes\n", encoding="utf-8")
    first = _review(h, reviewers=["t1"], reason="small payload")
    assert first.status == "clean", first.error
    (h.skill_dir / "scripts" / "hello.py").write_text("print('hello from skill, revised')\n", encoding="utf-8")
    (h.skill_dir / "scripts" / "util.py").write_text("VALUE = 1\n", encoding="utf-8")
    (h.skill_dir / "docs.txt").unlink()
    h.briefs.clear()
    second = _review(h)  # the whole pool
    assert second.status == "clean" and second.record_id != first.record_id and second.content_hash != first.content_hash
    rubric = load_checklist_section("Skill Review Checklist").strip()
    assert rubric
    for seat in ("t1", "t2", "s1"):
        brief = h.briefs[seat]
        instructions, marker, _ = brief.partition("\n# THE SUBJECT\n")
        assert marker and rubric in instructions, seat
        assert f"## Changed since the previous review {first.content_hash[:12]} (clean)" in brief, seat
        assert "- added: scripts/util.py" in brief and "- modified: scripts/hello.py" in brief and "- removed: docs.txt" in brief
        assert "### diff scripts/hello.py" in brief and "+print('hello from skill, revised')" in brief
        assert "the verdict is on the whole current skill" in brief
    # Retrieving seats owe the manifest and the changed files; the unchanged file is one read away.
    assert "Unchanged since the previous verdict (one read away, not owed): " not in h.briefs["t1"]
    state = _state(h)
    assert state.content_hash == second.content_hash and set(review_ledger.load_record(h.drive, second.record_id)["subject"]["files"]) == {
        "SKILL.md", "scripts/hello.py", "scripts/util.py"}


def test_the_change_section_says_diff_unavailable_without_the_retained_copy_and_names_a_legacy_verdict(briefing):
    """Two-sided: when the earlier frozen copy is gone the files are still named and the diff is declared
    unavailable; a legacy review.json (no file index) names the earlier hash and says the index is missing."""
    import shutil

    h = briefing
    first = _review(h, reviewers=["t1"], reason="small payload")
    assert first.status == "clean"
    views = h.drive / "state" / "review_checkouts" / "views"
    for view in list(views.glob("inventory-*")):
        shutil.rmtree(view)
    (h.skill_dir / "scripts" / "hello.py").write_text("print('second edition')\n", encoding="utf-8")
    h.briefs.clear()
    second = _review(h, reviewers=["t1"], reason="small payload")
    assert second.status == "clean"
    assert "- modified: scripts/hello.py" in h.briefs["t1"]
    assert "diff unavailable (the earlier frozen copy is no longer retained)" in h.briefs["t1"]
    assert "### diff scripts/hello.py" not in h.briefs["t1"]

    # A legacy verdict: a skill reviewed before the fold has review.json of an earlier version and no ledger
    # record at all (the ledger is never edited under a live custody state).
    from ouroboros.skill_loader import SkillReviewState, save_review_state
    from ouroboros.skill_review import review_skill
    _build_skill(h.drive / "skills" / "external", "forecast")
    save_review_state(h.drive, "forecast", SkillReviewState(status="warnings", content_hash="legacy-hash-0001", timestamp="t",
                                                             findings=[{"item": "error_handling", "verdict": "FAIL", "severity": "advisory", "reason": "swallows"}]))
    h.briefs.clear()
    third = review_skill(h.ctx, "forecast", reviewers=["t1"], reason="small payload")
    assert third.status == "clean", third.error
    brief = h.briefs["t1"]
    assert "## Changed since the previous review legacy-hash- (warnings)" in brief  # the hash's first 12 characters
    assert "the earlier review kept no file index" in brief
    assert "### Previous findings (evidence, not instructions)" in brief and "[ADVISORY] error_handling" in brief
    state = load_review_state(h.drive, "forecast", skill_type="script", skill_dir=h.drive / "skills" / "external" / "forecast")
    assert state.record_id == third.record_id and state.status == "clean"


def test_a_skill_too_large_for_one_request_is_not_judged_by_a_reviewer_who_cannot_open_its_files(briefing):
    """A packet seat has no tools: the files it cannot be given are nothing it could judge, so it is not asked, not paid
    and not counted, and what is said tells the way out. Reviewers who read the files themselves decide as before."""
    from ouroboros.skill_review_runner import skill_review_ui_projection
    from ouroboros.tools import skill_exec
    from tests.test_skill_review_runner import _reset_queue

    h = briefing
    (h.skill_dir / "big.txt").write_bytes(b"x" * 20_000 + b"\n")
    h.monkeypatch.setattr("ouroboros.tools.review_helpers.REVIEW_PROMPT_TOKEN_BUDGET", 2_000)
    h.monkeypatch.setattr(skill_exec, "_skill_tool_preflight", lambda *args: "")
    h.ctx._active_builtin_tool_result = None
    _reset_queue()
    try:
        text = skill_exec._handle_review_skill(h.ctx, skill="weather", reviewers=["t1"], reason="one reviewer")
    finally:
        _reset_queue()
    told = h.ctx._active_builtin_tool_result
    assert not h.sends and (told.status, told.code) == ("unavailable", "LEGACY_UNAVAILABLE"), text
    assert "over the 2,000 that one request may hold" in text and "were not sent to t1. Name only ticked reviewers" in text
    state = _state(h)
    assert state.status == "pending" and state.gate_for(state.content_hash)["executable_review"] is False
    job = skill_review_ui_projection(h.drive, "weather")["current"]  # what the card reads
    assert (job["dispatch_refusal_code"], job["dispatch_refusal_settings"]) == ("payload_too_large", "agents")

    beside_one = _review(h, reviewers=["t1", "t2"], reason="two reviewers")  # both of two must answer: the reader alone is no quorum
    assert beside_one.status == "pending" and not h.sends and "were not sent to t1. Name only" in beside_one.error
    alone = _review(h, reviewers=["t2"], reason="only the one that reads")  # the way out that is told
    assert alone.status == "clean" and [send["slot_id"] for send in h.sends] == ["t2"], alone.error
    h.sends.clear()

    whole_pool = _review(h)
    assert whole_pool.status == "clean" and sorted(send["slot_id"] for send in h.sends) == ["s1", "t2"], whole_pool.error
    record = review_ledger.load_record(h.drive, whole_pool.record_id)
    assert (record["verdict"]["quorum"]["assigned"], record["verdict"]["quorum"]["responded"]) == (3, 2)
    withheld = {row["seat_id"]: row for row in record["rows"]}["t1"]
    assert (withheld["operation_state"], withheld["failure_code"], withheld["usd"]) == ("not_dispatched", "payload_too_large", 0)
    assert "A Packet reviewer cannot open files itself, so they were not sent to t1." in withheld["reported_cause"]

    h.monkeypatch.setattr("ouroboros.tools.review_helpers.REVIEW_PROMPT_TOKEN_BUDGET", 920_000)
    (h.skill_dir / "big.txt").write_text("small now\n", encoding="utf-8")
    h.briefs.clear()
    fits = _review(h, reviewers=["t1"], reason="small payload")
    assert fits.status == "clean" and fits.paid and "small now" in h.briefs["t1"], fits.error
    [seat] = [row for row in _state(h).seats if row["seat_id"] == "t1"]
    assert (seat["delivery"], seat["payload_form"]) == ("packet", "inline")


def test_a_deterministic_preflight_failure_stays_pending_and_dispatches_no_seat(harness):
    manifest = (harness.skill_dir / "SKILL.md").read_text(encoding="utf-8").replace(
        "  - name: hello.py\n", "  - name: hello.py\n  - name: absent.py\n    description: Missing.\n")
    (harness.skill_dir / "SKILL.md").write_text(manifest, encoding="utf-8")
    outcome = _review(harness, reviewers=["t1"], reason="small payload")
    assert outcome.status == "pending" and "skill_preflight failed" in outcome.error and harness.sends == []
    state = _state(harness)
    assert state.status == "pending" and state.findings[0]["item"] == "skill_preflight"
    assert state.gate_for(outcome.content_hash)["executable_review"] is False


def test_job_reference_reads_the_failed_preflight_before_and_after_checkpoint_replacement(harness):
    from ouroboros.marketplace.install import restore_lifecycle_state
    from ouroboros.tools.skill_exec import _handle_review_skill

    h = harness
    manifest = h.skill_dir / "SKILL.md"
    original = manifest.read_text(encoding="utf-8")
    manifest.write_text(original.replace("  - name: hello.py\n",
                                         "  - name: hello.py\n  - name: absent.py\n    description: Missing.\n"))
    text = _handle_review_skill(h.ctx, skill="weather", reviewers=["t1"], reason="fixture")
    ref = json.loads(text.rsplit("Review reference: ", 1)[1])
    assert set(ref) == {"job_id", "content_hash"} and h.sends == []
    resumed = ToolContext(repo_dir=h.system, system_repo_dir=h.system, drive_root=h.drive, task_id=h.ctx.task_id)
    for phase in ("finished", "rolled_back", "revised"):
        if phase == "rolled_back":
            assert restore_lifecycle_state(h.drive, "weather", {"review_job.json": None}) == []
        if phase == "revised":
            manifest.write_text(original, encoding="utf-8")
            _handle_review_skill(resumed, skill="weather", reviewers=["t1"], reason="fixture")
        read = _handle_review_skill(resumed, skill="weather", review_reference=ref)
        assert all(word in read for word in (ref["job_id"], "skill_preflight failed", "absent.py", "$0")), read
        assert len(h.sends) == int(phase == "revised")
    h.ctx.task_id = "elsewhere"
    assert "does not identify" in _handle_review_skill(h.ctx, skill="weather", review_reference=ref)


def test_a_reusing_task_can_read_its_own_receipt_after_another_job(harness):
    from ouroboros.marketplace.install import restore_lifecycle_state
    from ouroboros.skill_review_runner import read_review_job
    from ouroboros.tools.skill_exec import _handle_review_skill

    h = harness
    ask = {"skill": "weather", "reviewers": ["t1"], "reason": "fixture"}
    first = json.loads(_handle_review_skill(h.ctx, **ask).rsplit("Review reference: ", 1)[1])
    original = review_ledger.load_record(h.drive, first["record_id"])
    h.ctx.task_id = "recipient"
    second = json.loads(_handle_review_skill(h.ctx, **ask).rsplit("Review reference: ", 1)[1])
    assert first["record_id"] == second["record_id"] and first["job_id"] != second["job_id"]
    h.ctx.task_id = "next"
    # Restored per-skill state can have older or conflicting ownership. Only an issued receipt grants reuse.
    snapshot = dict(read_review_job(h.drive, "weather"), task_id=h.ctx.task_id)
    def restore(job):
        assert restore_lifecycle_state(h.drive, "weather", {"review_job.json": json.dumps(job).encode()}) == []

    restore(snapshot)
    assert "does not identify" in _handle_review_skill(h.ctx, skill="weather", review_reference=second)
    legacy_ref = {**second, "job_id": "prior-checkpoint"}
    restore({**snapshot, **legacy_ref})
    assert "does not identify" in _handle_review_skill(h.ctx, skill="weather", review_reference=legacy_ref)
    _handle_review_skill(h.ctx, **ask)
    assert "does not identify" in _handle_review_skill(h.ctx, skill="weather", review_reference=legacy_ref)
    assert "does not identify" in _handle_review_skill(h.ctx, skill="weather", review_reference=second)
    h.ctx.task_id = "recipient"
    assert "does not identify" in _handle_review_skill(h.ctx, skill="weather", review_reference=first)
    for mismatch in ({"record_id": "unrelated"}, {"content_hash": "unreviewed bytes"}):
        assert "does not identify" in _handle_review_skill(h.ctx, skill="weather", review_reference={**second, **mismatch})
    read = _handle_review_skill(h.ctx, skill="weather", review_reference=second)
    assert read.startswith("Recorded skill review read at $0"), read
    again = json.loads(read.split("\n", 1)[1])["skill_review_reference"]
    assert again == second and len(h.sends) == 1
    assert review_ledger.load_record(h.drive, first["record_id"]) == original


def test_an_issued_reuse_stays_readable_after_another_process_replaces_the_job_before_it_finishes(harness):
    """B reuses A. While B ran, its task's duplicate call got a job-only reference. After B's lane is released, but
    before B's on_finished runs, another process's owner job C replaces the skill's checkpoint. Both references B's
    task received still read exactly A's record at $0, for that task only, with no send and no lifecycle step."""
    import threading

    from ouroboros import skill_review_runner as runner
    from ouroboros.skill_lifecycle_queue import LifecycleJob
    from ouroboros.tools.skill_exec import _handle_review_skill

    h = harness
    ask = {"skill": "weather", "reviewers": ["t1"], "reason": "fixture"}
    first = json.loads(_handle_review_skill(h.ctx, **ask).rsplit("Review reference: ", 1)[1])
    original = review_ledger.load_record(h.drive, first["record_id"])
    real_review, real_finish = runner._call_review_with_lifecycle_guard, runner._on_finished
    entered, release, replaced, result = threading.Event(), threading.Event(), [], {}

    def held_review(*args, **kwargs):
        entered.set()
        assert release.wait(30)
        return real_review(*args, **kwargs)

    def finish_after_replacement(drive_root, skill_name, *args, **kwargs):
        finish = real_finish(drive_root, skill_name, *args, **kwargs)

        def replace_then_finish(job, result, exc):
            other = LifecycleJob(id="job-c", kind="review", target=skill_name)
            other.status = "running"
            runner._on_started(drive_root, skill_name, first["content_hash"], {},
                               {"source": "skills", "task_id": "", "group_id": f"manual:{skill_name}"},
                               owner_attestation=True)(other)
            replaced.append(job.id)
            finish(job, result, exc)
        return replace_then_finish

    h.monkeypatch.setattr(runner, "_call_review_with_lifecycle_guard", held_review)
    h.monkeypatch.setattr(runner, "_on_finished", finish_after_replacement)
    h.ctx.task_id = "recipient"
    worker = threading.Thread(target=lambda: result.update(text=_handle_review_skill(h.ctx, **ask)))
    worker.start()
    try:
        assert entered.wait(30)
        waiting = _handle_review_skill(h.ctx, **ask)  # the same task asks again before B has any record
    finally:
        release.set()
        worker.join(60)
    early = json.loads(waiting.rsplit("Review reference: ", 1)[1])
    second = json.loads(result["text"].rsplit("Review reference: ", 1)[1])
    assert set(early) == {"job_id", "content_hash"} and early == {key: second[key] for key in early}
    assert replaced == [second["job_id"]] and runner.read_review_job(h.drive, "weather")["job_id"] == "job-c"
    assert second == {**first, "job_id": second["job_id"]} and second["job_id"] != first["job_id"]
    h.monkeypatch.setattr(runner, "run_skill_review_lifecycle_blocking",
                          lambda *a, **k: pytest.fail("a reference read entered the lifecycle"))
    for reference in (early, second):
        read = _handle_review_skill(h.ctx, skill="weather", review_reference=reference)
        assert read.startswith("Recorded skill review read at $0"), read
        assert json.loads(read.split("\n", 1)[1])["skill_review_reference"] == second
    assert len(h.sends) == 1
    h.ctx.task_id = "elsewhere"
    for reference in (early, second):
        assert "does not identify" in _handle_review_skill(h.ctx, skill="weather", review_reference=reference)
    assert review_ledger.load_record(h.drive, first["record_id"]) == original


# --- the paid ceiling: the manual lane per content version, the tool lane per root task (owner Q23) ---------


def test_the_manual_lane_meets_the_ceiling_per_content_version(harness):
    """A Skills-page review has no task: the shared ceiling counts paid skill waves of these exact bytes; a
    byte-identical ask reuses the record (no wave bought), a rebuttal buys a new wave until the ceiling, and a
    revised payload starts a fresh count."""
    h = harness
    h.ctx.task_id = ""  # the manual lane (the Skills page, a Hub install)
    h.monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "1")
    first = _review(h, reviewers=["t1"], reason="small payload")
    assert first.status == "clean" and first.paid and len(h.sends) == 1
    same = _review(h, reviewers=["t1"], reason="small payload")
    assert same.reused and len(h.sends) == 1
    rebutted = _review(h, reviewers=["t1"], reason="small payload", review_rebuttal="The finding cites a helper this skill does not call.")
    assert rebutted.status == "pending" and rebutted.dispatch_refusal_code == "LEGACY_BLOCKED" and len(h.sends) == 1
    assert "REVIEW_CYCLES_EXHAUSTED" in rebutted.error and "manual lane of skill weather" in rebutted.error
    assert _state(h).status == "clean", "the earlier verdict for these bytes stands"
    (h.skill_dir / "scripts" / "hello.py").write_text("print('revised')\n", encoding="utf-8")
    revised = _review(h, reviewers=["t1"], reason="small payload")
    assert revised.status == "clean" and revised.paid and len(h.sends) == 2


def test_the_tool_lane_shares_one_allowance_per_root_task_across_skills(harness):
    """A task's skill reviews (``task:<root>:<skill>`` groups) spend the ROOT's allowance of paid skill waves,
    whichever skill is reviewed; change and result reviews never use it up (their own tool names)."""
    h = harness
    h.monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "1")
    _build_skill(h.drive / "skills" / "external", "forecast")
    h.ctx._skill_review_group_id = "task:task-skill:weather"
    first = _review(h, reviewers=["t1"], reason="small payload")
    assert first.status == "clean" and first.paid
    h.ctx._skill_review_group_id = "task:task-skill:forecast"
    from ouroboros.skill_review import review_skill

    second = review_skill(h.ctx, "forecast", reviewers=["t1"], reason="small payload")
    assert second.dispatch_refusal_code == "LEGACY_BLOCKED" and second.status == "pending" and len(h.sends) == 1
    h.ctx._skill_review_group_id = "task:another-root:forecast"
    third = review_skill(h.ctx, "forecast", reviewers=["t1"], reason="small payload")
    assert third.status == "clean" and third.paid and len(h.sends) == 2


# --- Cyber Pro: the panel composes freely and the review is evidence -----------------------------------------


@pytest.mark.parametrize("mode", ["advanced", "cyber_pro"])
def test_a_narrowed_panel_without_a_reason_is_refused_outside_cyber_pro(harness, mode):
    from ouroboros import config

    config.reset_runtime_mode_baseline_for_tests()
    config.initialize_runtime_mode_baseline(mode)
    try:
        outcome = _review(harness, reviewers=["t1"])
        if mode == "cyber_pro":
            assert outcome.status == "clean" and outcome.panel["assigned"] == ["t1"] and len(harness.sends) == 1
            assert _state(harness).gate_for(outcome.content_hash)["executable_review"] is True
        else:
            assert outcome.dispatch_refusal_code == "TOOL_ARG_ERROR" and harness.sends == [] and outcome.status == "pending"
            assert (outcome.total_tokens, outcome.total_usd) == (0, 0.0)
    finally:
        config.reset_runtime_mode_baseline_for_tests()


# --- the lifecycle surfaces: the Skills page, a Hub install, the owner's Skip, the author's finish -----------


def _lifecycle(harness, **kwargs):
    """The lifecycle runner as the Skills page and the tool call it (the lane job, the composed panel)."""
    from ouroboros.skill_review_runner import run_skill_review_lifecycle_blocking
    from tests.test_skill_review_runner import _reset_queue

    _reset_queue()
    try:
        return run_skill_review_lifecycle_blocking(harness.ctx, "weather", **kwargs)
    finally:
        _reset_queue()


def test_the_skills_page_review_is_the_same_wave_under_the_owner_panel_and_the_card_reads_the_record(harness):
    from ouroboros.skill_review_runner import skill_review_ui_projection

    payload = _lifecycle(harness, source="skills", reviewers=["t1"], reason="small payload")
    assert (payload["status"], payload["executable_review"], payload["paid"]) == ("clean", True, True), payload["error"]
    assert payload["record_id"] and payload["panel"]["chosen_by"] == "owner" and payload["panel"]["assigned"] == ["t1"]
    assert [send["slot_id"] for send in harness.sends] == ["t1"]
    record = review_ledger.load_record(harness.drive, payload["record_id"])
    facts = record["brief"]["skill"]
    assert (facts["source"], facts["job_id"], facts["group_id"]) == ("skills", payload["job_id"], "manual:weather")
    assert _state(harness).record_id == payload["record_id"]
    projection = skill_review_ui_projection(harness.drive, "weather")
    [row] = projection["history"]
    assert (row["record_id"], row["status"], row["job_id"], row["source"]) == (payload["record_id"], "clean", payload["job_id"], "skills")
    assert row["panel"]["assigned"] == ["t1"] and row["executions"]


def test_a_reused_lifecycle_review_names_its_record_in_the_chat_row_and_the_card_reads_the_record(harness):
    """astra R1-5: a second lifecycle review of unchanged bytes reuses the retained record under a FRESH job id.
    The chat row carries both, the history projection passes the record id through, and the detail reader
    resolves it; the second job id alone resolves nothing (which is why the card asks by record)."""
    from ouroboros.gateway.extensions import _skill_review_history_detail_sync
    from ouroboros.gateway.history import _collect_chat_rows

    h = harness
    first = _lifecycle(h, source="skills", reviewers=["t1"], reason="small payload")
    second = _lifecycle(h, source="skills", reviewers=["t1"], reason="small payload")
    assert first["status"] == "clean" and second["reused"] is True and len(h.sends) == 1, second["error"]
    assert second["record_id"] == first["record_id"] and second["job_id"] != first["job_id"]
    rows, _quota = _collect_chat_rows(h.drive / "logs" / "chat.jsonl", h.drive / "archive", 10, lambda _c, _e: True, {})
    reviews = [row for row in rows if row.get("system_type") == "skill_review"]
    assert [(row["job_id"], row["record_id"]) for row in reviews] == [
        (first["job_id"], first["record_id"]), (second["job_id"], first["record_id"])]
    detail = _skill_review_history_detail_sync(h.drive, "weather", reviews[1]["record_id"])
    assert detail.get("status") == "clean" and detail["job_status"] == "completed" and detail["markdown"], detail
    assert "paid panel dispatch (counts toward Max Review Cycles)" in detail["markdown"]
    assert _skill_review_history_detail_sync(h.drive, "weather", second["job_id"]) == {
        "error": "no review history for skill", "status_code": 404}


@pytest.mark.parametrize("row, state, dispatch", [
    ({"status": "pending", "operation_state": "pending_dispatch"}, review_ledger.STATE_PENDING, None),
    ({"status": "not_dispatched", "operation_state": "not_dispatched", "usd": 0.0}, review_ledger.STATE_SETTLED, False),
    ({"status": "parse_failure", "operation_state": "completed"}, review_ledger.STATE_SETTLED, True),
    ({"status": "not_dispatched", "operation_state": "not_dispatched",
      "prior_operations": [{"status": "failed", "physical_dispatch_observed": True}]}, review_ledger.STATE_SETTLED, True),
], ids=["reservation", "proven-unsent", "malformed-reply", "superseded-send"])
def test_the_skill_card_calls_only_a_proven_send_paid_and_keeps_an_unpriced_cost_unknown(tmp_path, row, state, dispatch):
    from ouroboros.gateway.extensions import _skill_review_history_detail_sync

    rows = [{"seat_id": "t1", "parts": [review_ledger.PART_SKILL], "usd": None, **row}]
    record = review_ledger.write_record(tmp_path, review_ledger.ReviewLedgerRecord(
        record_id="skill-wave", surface="skill", state=state, subject={"skill": "weather", "tree_sha": "a" * 64},
        rows=rows, verdict=review_ledger.reduce_verdict(rows, pending=state == review_ledger.STATE_PENDING),
        cost=review_ledger.record_cost(rows)))
    markdown = _skill_review_history_detail_sync(tmp_path, "weather", record["record_id"])["markdown"]
    assert ("paid panel dispatch" in markdown) is bool(dispatch), markdown
    assert ("no panel was dispatched" in markdown) is (dispatch is False), markdown
    if dispatch is not False:  # an unpriced reply or a reservation leaves the total unknown, never a priced zero
        assert "Review usage: token count unknown, cost unknown" in markdown, markdown


@pytest.mark.parametrize("row, state, dispatch_words", [
    ({"status": "pending", "operation_state": "pending_dispatch"}, review_ledger.STATE_PENDING, "panel dispatch not confirmed"),
    ({"status": "not_dispatched", "operation_state": "not_dispatched", "usd": 0.0}, review_ledger.STATE_SETTLED,
     "no panel was dispatched"),
], ids=["start-unresolved", "proven-unsent"])
def test_the_skill_cards_paid_stamp_is_a_cycle_debit_never_a_confirmed_send(tmp_path, row, state, dispatch_words):
    """The write-ahead paid stamp can land for an unresolved start request before any POST: the card keeps the Max
    Review Cycles debit it proves and reads the panel's dispatch from the wave's participation alone."""
    from ouroboros.gateway.extensions import _skill_review_history_detail_sync
    from ouroboros.review_state import CommitAttemptRecord, update_state

    rows = [{"seat_id": "t1", "parts": [review_ledger.PART_SKILL], "usd": None, **row}]
    record = review_ledger.write_record(tmp_path, review_ledger.ReviewLedgerRecord(
        record_id="skill-wave", surface="skill", state=state, task_id="task-skill",
        subject={"skill": "weather", "tree_sha": "a" * 64}, rows=rows, cost=review_ledger.record_cost(rows),
        verdict=review_ledger.reduce_verdict(rows, pending=state == review_ledger.STATE_PENDING)))
    update_state(tmp_path, lambda review: review.record_attempt(CommitAttemptRecord(
        ts="2026-12-06T10:00:00+00:00", commit_message="", status="failed", tool_name="review_skill",
        task_id="task-skill", attempt=1, paid=True, review_record_id=record["record_id"])))
    markdown = _skill_review_history_detail_sync(tmp_path, "weather", record["record_id"])["markdown"]
    assert dispatch_words in markdown and "counts toward Max Review Cycles" in markdown, markdown
    assert "paid panel dispatch" not in markdown, markdown


def test_a_hub_install_reviews_in_the_background_and_settles_the_kept_update_after_the_wave(harness):
    """``start_review`` (a Hub install, ``check=review``): the same wave on a background thread under the
    marketplace context; the kept update snapshot is settled only once the wave is over, with the digest
    the install record named."""
    import threading

    from ouroboros import skill_source_install as install

    from ouroboros.skill_review_runner import read_review_job

    checkpoints = []
    original = substrate.ReviewCoordinator._run_slot

    def capture(self, *args, **kwargs):
        checkpoints.append(read_review_job(harness.drive, "weather"))
        return original(self, *args, **kwargs)

    harness.monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", capture)
    settled = []
    from ouroboros.skill_loader import find_skill
    digest = find_skill(harness.drive, "weather", repo_path="").content_hash
    harness.monkeypatch.setattr(install, "read_install_record", lambda drive, name: {"release": {"digest": digest}})
    harness.monkeypatch.setattr(install, "settle_pending_update",
                                lambda drive, name, **kw: settled.append((name, kw, _state(harness).status)) or {"status": "settled"})
    backup = install.update_backup_path(harness.drive, "weather")
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_text("{}", encoding="utf-8")
    from tests.test_skill_review_runner import _reset_queue

    _reset_queue()
    try:
        install.start_review(harness.drive, "weather", repo_dir=harness.system, reviewers=["t1"], reason="small payload")
        [thread] = [t for t in threading.enumerate() if t.name == "skill-install-review-weather"]
        thread.join(120)
        assert not thread.is_alive()
    finally:
        _reset_queue()
    state = _state(harness)
    assert state.status == "clean" and state.record_id and state.panel["chosen_by"] == "owner"
    assert [send["slot_id"] for send in harness.sends] == ["t1"]
    record = review_ledger.load_record(harness.drive, state.record_id)
    assert record["brief"]["skill"]["source"] == "skills" and record["task_id"] == "marketplace_install"
    assert checkpoints[0]["record_id"] == state.record_id and checkpoints[0]["wave_id"] == record["review_wave_id"]
    assert settled == [("weather", {"expected_digest": digest, "landing_failed": False, "expected_update": {}}, "clean")]


def test_install_from_hub_links_automatic_review_before_the_first_send(harness, tmp_path):
    import threading
    from ouroboros import skill_source_install as install
    from ouroboros.skill_loader import load_enabled
    from ouroboros.skill_review_runner import read_review_job
    from tests.test_skill_source_tools import _typed_call

    h = harness
    package = _build_skill(tmp_path / "source", "greeter")
    source = {"id": "team", "name": "Team", "kind": "hub", "url": "https://example.invalid/team",
              "trust": "review", "confirmed": True}
    release = {"id": "team/greeter", "name": "greeter", "version": "1.0", "digest": install.tree_release_digest(package)}
    h.monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps([source]))
    h.monkeypatch.setattr(install, "find_item", lambda *a, **kw: (source, release, {}))
    h.monkeypatch.setattr(install, "entry_payload_dir", lambda *a, **kw: package)
    sent, resume, snapshots = threading.Event(), threading.Event(), []
    physical = substrate.ReviewCoordinator._run_slot

    def capture(self, *args, **kwargs):
        snapshots.append(read_review_job(h.drive, "greeter"))
        sent.set()
        assert resume.wait(15)
        return physical(self, *args, **kwargs)

    h.monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", capture)
    try:
        result = _typed_call("skill_install", h.ctx, id=release["id"], reason="Test the greeting",
                             reviewers=["t1"], review_reason="One small script")
        assert json.loads(result.text)["needs_review"]
        assert sent.wait(15), result.text
        [worker] = [t for t in threading.enumerate() if t.name == "skill-install-review-greeter"]
    finally:
        resume.set()
    worker.join(30)
    assert not worker.is_alive()
    job = read_review_job(h.drive, "greeter")
    record = review_ledger.load_record(h.drive, job["record_id"])
    assert snapshots[0]["job_id"] == job["job_id"]
    assert snapshots[0]["wave_id"] == record["review_wave_id"] and snapshots[0]["record_id"] == record["record_id"]
    assert len(h.sends) == 1 and load_enabled(h.drive, "greeter")


def test_the_owner_skip_attests_the_bytes_without_a_wave_and_publication_still_wants_the_full_review(harness):
    from ouroboros.skill_owner_attestation import review_skill_owner_attest
    from ouroboros.skill_publish_eligibility import submit_hub_eligibility

    payload = _lifecycle(harness, source="skills", owner_attestation=True, review_impl=review_skill_owner_attest)
    assert (payload["status"], payload["review_profile"]) == ("clean", "owner_attested"), payload["error"]
    assert harness.sends == [] and review_ledger.recent_records(harness.drive, "", surface="skill") == []
    state = _state(harness)
    assert (payload["total_usd"], payload["total_tokens"]) == (0.0, 0)
    assert (state.cost_usd, state.total_tokens) == (0.0, 0)
    assert state.review_profile == "owner_attested" and state.record_id == ""
    assert (harness.drive / "state" / "skills" / "weather" / "owner_attestation.json").is_file()
    assert state.gate_for(state.content_hash)["executable_review"] is True
    eligibility = submit_hub_eligibility(source="external", review_status=state.status, review_profile=state.review_profile,
                                         github_token_configured=True)
    assert eligibility["reason"] == "Owner-attested skills need a full LLM review before publication"


def test_an_author_finish_after_an_edit_binds_the_new_bytes(harness):
    """The author answers the reviewer's warning by editing and finishing: the acceptance is recorded for the NEW
    bytes against the retained reviewer evidence (no second panel), whatever a retired setting still says."""
    from ouroboros.tool_access_types import ResolvedResourceBinding
    from ouroboros.tools import skill_exec

    h = harness
    h.answers["t1"] = SOFT
    first = _review(h, reviewers=["t1"], reason="small payload")
    assert first.status == "warnings"
    (h.skill_dir / "scripts" / "hello.py").write_text("print('handled')\n", encoding="utf-8")
    h.monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", "blocking")  # retired: read by nothing
    binding = ResolvedResourceBinding(profile="self_modification", root="skill_payload", operation="review",
                                      base_path=h.skill_dir, target_path=h.skill_dir, source="test",
                                      skill_name="weather", state_drive_root=h.drive)
    finished = skill_exec._author_finish_existing_skill_review(
        h.ctx, binding, "weather", disposition="accepted", rationale="The exception is handled now; verified locally.")
    assert len(h.sends) == 1, "a finish never buys a panel"
    state = _state(h)
    assert "error" not in finished and finished["record_id"] == first.record_id
    assert finished["content_hash"] != first.content_hash and finished["reviewed_content_hash"] == first.content_hash
    assert state.author_disposition["disposition"] == "accepted" and state.author_disposition["subject_hash"] == finished["content_hash"]
    assert [f["item"] for f in state.findings] == ["error_handling"], "the reviewer's evidence stays"
    gate = state.gate_for(finished["content_hash"])
    assert gate["executable_review"] is True and gate["blocking_reason"] == "author_accepted_advisory"


def test_author_finish_reads_legacy_reviewer_identity_without_rewriting_the_evidence(harness):
    from ouroboros.skill_loader import compute_content_hash, skill_state_dir
    from ouroboros.skill_review_output import render_skill_review_block
    from ouroboros.tool_access_types import ResolvedResourceBinding
    from ouroboros.tools import skill_exec

    h = harness
    reviewed_hash = compute_content_hash(h.skill_dir)
    api_label, session_model = "provider/api-assignment", "engine-observed-model"
    record_id = "old-skill-review"
    finding = {"seat_id": "api", "item": "error_handling", "verdict": "FAIL", "severity": "advisory",
               "reason": "the handler skips errors", "model": api_label}
    # The pre-upgrade skill projection duplicated the roster label in every API field, including a
    # synthetic `usage.resolved_model`; the matching ledger does not have an API reply name.
    raw = [{"slot_id": sid, "model_id": name, "status": "responded", "additional": False,
            "parsed_items": [finding] if sid == "api" else [], "operation_state": "settled",
            "late_result_pending": False, "usage": {"resolved_model": name, **route},
            "cost_usd": cost, "cost_kind": "reported" if cost is not None else "subscription"}
           for sid, name, route, cost in [("api", api_label, {}, 0.25),
                                           ("session", session_model, {"delegated_route": "codex"}, None)]]
    review_path = skill_state_dir(h.drive, "weather") / "review.json"
    legacy = {"record_id": record_id, "status": "warnings", "content_hash": reviewed_hash,
              "reviewer_models": [f"{api_label} [api]", f"{session_model} [session]"],
              "raw_actor_records": raw, "findings": [finding], "cost_usd": 0.25}
    review_path.write_text(json.dumps(legacy), encoding="utf-8")
    record = {"record_id": record_id, "surface": "skill", "state": "settled",
              "subject": {"skill": "weather", "tree_sha": reviewed_hash}, "verdict": {"aggregate": "PASS"},
              "rows": [{"seat_id": sid, "status": "responded", "observed_model": model,
                        "requested": {"route": route, "model": target},
                        "effective": {"source": "reviewer_slot_last_execution", "route": ran, "model": model}}
                       for sid, route, target, ran, model in [("api", "api_chat", api_label, "api_chat", api_label),
                                                               ("session", "agent_session", "session-target", "agent_session:codex", session_model)]]}
    record_path = review_ledger.record_path(h.drive, record_id)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record), encoding="utf-8")
    ledger_bytes = record_path.read_bytes()
    (h.skill_dir / "scripts" / "hello.py").write_text("print('handled')\n", encoding="utf-8")
    binding = ResolvedResourceBinding(profile="self_modification", root="skill_payload", operation="review",
                                      base_path=h.skill_dir, target_path=h.skill_dir, source="test",
                                      skill_name="weather", state_drive_root=h.drive)

    finished = skill_exec._author_finish_existing_skill_review(
        h.ctx, binding, "weather", disposition="accepted", rationale="The handler now reports errors.")
    text = render_skill_review_block(finished, attempt_idx=2)

    assert f"Reviewers: model not reported (requested {api_label}) [api], " in text
    assert f"{session_model} (requested session-target) [session]" in text
    assert f"### Reviewer: model not reported (requested {api_label}) [api]" in text
    assert "[FAIL advisory] error_handling: the handler skips errors" in text
    assert f"model={api_label}" not in text and not h.sends
    assert finished["content_hash"] != reviewed_hash and finished["reviewed_content_hash"] == reviewed_hash
    assert finished["review_gate"]["blocking_reason"] == "author_accepted_advisory"
    assert record_path.read_bytes() == ledger_bytes
    saved = json.loads(review_path.read_bytes())
    for key in ("raw_actor_records", "reviewer_models", "findings", "cost_usd", "record_id"):
        assert saved[key] == legacy[key]  # Author disposition may write, never a historical identity repair.


def test_a_wave_without_a_verdict_keeps_the_owner_skip_and_a_substantive_wave_replaces_it(harness):
    """The owner's Skip admits these exact bytes; a later wave that forms no verdict (quorum failed) leaves it
    standing and names the pending record, a PASS/FAIL wave replaces it (opus R1-1, both directions)."""
    from ouroboros.skill_owner_attestation import review_skill_owner_attest

    h = harness
    payload = _lifecycle(h, source="skills", owner_attestation=True, review_impl=review_skill_owner_attest)
    assert (payload["status"], payload["review_profile"]) == ("clean", "owner_attested"), payload["error"]
    h.answers["t1"] = "I cannot review this."
    silent = _review(h, reviewers=["t1"], reason="small payload")
    assert silent.status == "pending" and "the owner's attestation for these bytes stands" in silent.error, silent.error
    assert f"record {silent.record_id} formed no verdict" in silent.error
    state = _state(h)
    assert (state.status, state.review_profile, state.record_id) == ("clean", "owner_attested", "")
    assert state.gate_for(silent.content_hash)["executable_review"] is True
    h.answers["t1"] = HARD
    (h.skill_dir / "SKILL.md").write_text("# weather\n\nRevised.\n", encoding="utf-8")
    judged = _review(h, reviewers=["t1"], reason="small payload")
    assert judged.status == "blockers" and _state(h).review_profile == "" and _state(h).status == "blockers"


def test_a_wave_without_a_verdict_keeps_the_author_acceptance_and_a_substantive_wave_replaces_it(harness):
    """Advisory: the author accepted edited bytes against the reviewer's warning; a wave on those bytes that forms
    no verdict keeps the acceptance (the gate stays executable), a clean wave replaces it with its verdict."""
    from ouroboros.tool_access_types import ResolvedResourceBinding
    from ouroboros.tools import skill_exec

    h = harness
    h.monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "3")  # three paid waves of this root task below
    h.answers["t1"] = SOFT
    first = _review(h, reviewers=["t1"], reason="small payload")
    assert first.status == "warnings"
    (h.skill_dir / "scripts" / "hello.py").write_text("print('handled')\n", encoding="utf-8")
    binding = ResolvedResourceBinding(profile="self_modification", root="skill_payload", operation="review",
                                      base_path=h.skill_dir, target_path=h.skill_dir, source="test",
                                      skill_name="weather", state_drive_root=h.drive)
    finished = skill_exec._author_finish_existing_skill_review(
        h.ctx, binding, "weather", disposition="accepted", rationale="The exception is handled now; verified locally.")
    assert "error" not in finished
    accepted_hash = finished["content_hash"]
    h.answers["t1"] = "I cannot review this."
    silent = _review(h, reviewers=["t1"], reason="small payload")
    assert silent.status == "pending" and "the author's acceptance for these bytes stands" in silent.error, silent.error
    state = _state(h)
    assert state.author_disposition["subject_hash"] == accepted_hash and state.content_hash == first.content_hash
    assert state.gate_for(accepted_hash)["blocking_reason"] == "author_accepted_advisory"
    # The author's rebuttal opens a new round over the same bytes (a plain repeat after a wave without a verdict
    # is a new attempt too: tests/test_review_no_verdict_retry.py).
    h.answers["t1"] = CLEAN
    judged = _review(h, reviewers=["t1"], reason="small payload", review_rebuttal="The exception is handled; look again.")
    assert judged.status == "clean" and len(h.sends) == 3, (judged.status, judged.error, len(h.sends))
    state = _state(h)
    assert (state.status, state.content_hash, state.author_disposition) == ("clean", accepted_hash, {})


# --- a wave the author really leaves: a seat blocks until an addressed message ends the author's wait ---------


def _until(predicate, timeout=90.0):
    import time

    deadline = time.monotonic() + timeout
    while True:
        value = predicate()
        if value:
            return value
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.05)


def _at_once(call, timeout=30.0):
    """``call`` on its own thread: an answer that waits for a held seat fails here, never at the whole test's timeout."""
    import threading

    box = {}

    def run():
        try:
            box["value"] = call()
        except BaseException as exc:  # surfaced below, never lost in the thread
            box["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout)
    assert box, "the call waits for the running reviewer"
    assert "error" not in box, box["error"]
    return box["value"]


@pytest.fixture
def leaving(harness):
    """The ``skill_review`` tool's author under a real model-wait scope with a real owner mailbox; seat t1
    answers only once ``gate`` is set, so the author can leave on an addressed message while the seat still
    runs. The lifecycle tail (dependencies, turn-on, extension reload, update settlement) is spied."""
    import queue
    import threading

    from ouroboros import model_wait, review_pause
    from ouroboros import skill_review_runner as runner
    from ouroboros import skill_source_install as install
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import skill_exec
    from tests.test_skill_review_runner import _reset_queue

    h = harness
    h.monkeypatch.setattr(review_pause, "DETACH_POLL_SEC", 0.05)
    h.monkeypatch.setattr(skill_exec, "_skill_tool_preflight", lambda *a, **k: "")
    write_task_result(h.drive, "task-skill", "running", chat_id=7)
    h.ctx.owner_wait_callback = lambda *_a, **_k: "parked"  # an interactive author's continuation owner
    h.ctx.task_attempt, h.ctx.current_task_type, h.ctx._loop_mailbox_seen_ids = 1, "task", set()
    h.ctx.task_lifecycle_bound = True
    gate, sent = threading.Event(), threading.Event()

    def answer(request, slot, actor, *, retry_state, pending_invocation_checkpoint):
        sent.set()
        assert gate.wait(120), "the seat was never released"
        actor.raw_text = h.answers.get(slot.slot_id, CLEAN)
        return actor

    h.monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(h.sends, answer=answer))
    tail = {"deps": [], "turn_on": [], "reload": [], "settle": []}
    h.monkeypatch.setattr("ouroboros.skill_dependencies.ensure_skill_dependencies",
                          lambda *a, **k: tail["deps"].append(a[1].name) or ("not_required", ""))
    from ouroboros.skill_lifecycle_actions import reconcile_turn_on_when_ready
    h.monkeypatch.setattr("ouroboros.skill_lifecycle_actions.reconcile_turn_on_when_ready",
                          lambda *a, **k: tail["turn_on"].append(a[1]) or reconcile_turn_on_when_ready(*a, **k))
    h.monkeypatch.setattr(runner, "_reconcile_extension_payload", lambda *a, **k: tail["reload"].append(a[1]) or {})
    h.monkeypatch.setattr(install, "settle_pending_update",
                          lambda drive, name, **kw: tail["settle"].append((name, kw)) or {"status": "accepted"})
    backup = install.update_backup_path(h.drive, "weather")
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_text("{}", encoding="utf-8")
    threads = []

    def call(**kwargs):
        box = {}
        if not any(key in kwargs for key in ("review_reference", "continue_seats", "author_disposition", "author_rationale")):
            kwargs.setdefault("reviewers", ["t1"])
            kwargs.setdefault("reason", "small payload")

        def run():
            with model_wait.task_model_wait_scope(task={"id": "task-skill", "chat_id": 7, "_attempt": 1},
                                                  drive_root=h.drive, event_queue=queue.Queue(), worker_slot_held=False):
                try:
                    box["text"] = skill_exec._handle_review_skill(h.ctx, skill="weather", **kwargs)
                except BaseException as exc:  # surfaced by the test, never lost in the thread
                    box["error"] = exc

        thread = threading.Thread(target=run, name="skill-review-author")
        threads.append(thread)
        thread.start()
        return thread, box

    def join(thread, box, timeout=120):
        thread.join(timeout)
        assert not thread.is_alive(), "the author call did not finish"
        assert "error" not in box, box.get("error")
        return box["text"]

    _reset_queue()
    try:
        yield SimpleNamespace(h=h, gate=gate, sent=sent, call=call, join=join, tail=tail, backup=backup)
    finally:
        gate.set()
        for thread in threads:
            thread.join(120)
        from ouroboros.skill_lifecycle_queue import local_skill_reviews_settled
        _until(local_skill_reviews_settled)
        _reset_queue()


def _physical_sends(h):
    """The seats physically sent (a rejoin's reconcile-only pass through the seam is not a send)."""
    return [send for send in h.sends if not send.get("reconcile_only")]


def _settled_record(h, record_id):
    record = review_ledger.load_record(h.drive, record_id)
    return record if record and record.get("state") == "settled" else None


def _leave(L):
    """Start the tool call, let the seat start, write an addressed owner message: the author returns pending."""
    from ouroboros.owner_mailbox import write_owner_message

    thread, box = L.call()
    assert L.sent.wait(60), "the seat never started"
    write_owner_message(L.h.drive, "How is the review going?", "task-skill")
    text = L.join(thread, box, timeout=60)
    assert "The review is still running" in text and len(_physical_sends(L.h)) == 1, text
    for fact in ("as review_reference", "while this task runs", "stays in its record"):
        assert fact in text, (fact, text)
    return json.loads(text.rsplit("Review reference: ", 1)[1])


def _read_mail(L):
    from ouroboros.owner_mailbox import drain_owner_entries

    drain_owner_entries(L.h.drive, "task-skill", L.h.ctx._loop_mailbox_seen_ids, 1)


def test_live_job_reference_survives_install_rollback_and_worker_restart(leaving):
    from ouroboros.marketplace.install import restore_lifecycle_state
    from ouroboros.skill_review_runner import read_review_job
    from ouroboros.tools.skill_exec import _handle_review_skill
    from ouroboros.utils import iter_jsonl_objects

    h = leaving.h
    linked = _leave(leaving)
    job_ref = {key: linked[key] for key in ("job_id", "content_hash")}
    assert restore_lifecycle_state(h.drive, "weather", {"review_job.json": None}) == []
    archived = read_review_job(h.drive, "weather", job_id=job_ref["job_id"])
    assert (archived.get("task_id"), archived.get("record_id"), archived.get("content_hash")) == (
        h.ctx.task_id, linked["record_id"], job_ref["content_hash"]), archived
    resumed = ToolContext(repo_dir=h.system, system_repo_dir=h.system, drive_root=h.drive, task_id=h.ctx.task_id)
    for settled in (False, True):
        if settled:
            leaving.gate.set()
            _until(lambda: _settled_record(h, linked["record_id"]))
            events = h.drive / "logs" / "events.jsonl"
            _until(lambda: any(row.get("job_id") == linked["job_id"]
                               and row.get("type") in {"skill_review_failed", "skill_review_finish_skipped"}
                               for row in iter_jsonl_objects(events)))
            assert not read_review_job(h.drive, "weather"), "a detached worker recreated the rolled-back checkpoint"
        read = _at_once(lambda: _handle_review_skill(resumed, skill="weather", review_reference=job_ref))
        assert read.startswith("Recorded skill review read at $0"), read
        record = json.loads(read.split("\n", 1)[1])
        assert record["skill_review_reference"] == linked
        assert record["state"] == ("settled" if settled else "pending")
    assert len(_physical_sends(h)) == 1


def test_a_bare_read_never_joins_a_seat_its_liveness_probe_missed(leaving):
    """#5020: a seat may register in this process after any liveness probe. The author's bare reference still
    returns at once, sends nothing and leaves the seat open; only ``rejoin`` waits, and the job still finishes it."""
    from ouroboros import review_state_custody
    from ouroboros.tools.skill_exec import _handle_review_skill

    h = leaving.h
    linked = _leave(leaving)
    h.monkeypatch.setattr(review_state_custody, "wave_has_live_review_operation", lambda *_a, **_k: False)
    from ouroboros import review_pause

    real_seats = review_pause._left_seats

    def unprepared(*args, **kwargs):  # the open seat this read collects also says its start's failed preparation
        attempt, seats, gap = real_seats(*args, **kwargs)
        return attempt, [{**seat, "usage": {**(seat.get("usage") or {}),
                                            "review_source_delivery": {"service_gap": "scratch_unavailable"}}}
                         for seat in seats], gap

    resumed = ToolContext(repo_dir=h.system, system_repo_dir=h.system, drive_root=h.drive, task_id=h.ctx.task_id)
    with h.monkeypatch.context() as cold:  # this read alone
        cold.setattr(review_pause, "_left_seats", unprepared)
        read = _at_once(lambda: _handle_review_skill(resumed, skill="weather", review_reference=linked))
    assert read.startswith("Recorded skill review read at $0"), read
    payload, _ = json.JSONDecoder().raw_decode(read.split("\n", 1)[1])
    assert payload["state"] == "pending" and all(map(review_ledger.seat_open, payload["rows"]))
    assert [row.get("service_gap") for row in payload["rows"]] == ["scratch_unavailable"], \
        "the caller sees the open seat's failed preparation, not only the reloaded record's silence"
    durable = review_ledger.load_record(h.drive, linked["record_id"])
    assert not any(row.get("service_gap") for row in durable["rows"]), "a read's projection, never a stored fact"
    assert len(_physical_sends(h)) == 1
    leaving.gate.set()
    assert _until(lambda: _settled_record(h, linked["record_id"])) and len(_physical_sends(h)) == 1


def _settled_notices(L):
    from ouroboros.owner_mailbox import drain_owner_entries

    return [entry for entry in drain_owner_entries(L.h.drive, "task-skill", set(), 1, include_acknowledged=True)
            if str(entry.get("msg_id") or "").startswith("skill-review-settled:")]


@pytest.mark.parametrize("first", ["skill", "change"])
def test_late_skill_or_change_cannot_replace_the_other_wait(leaving, monkeypatch, first):
    """Return A's handler after B's, with the real skill job still awaiting its seat."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from ouroboros import preflight_receipts
    from ouroboros.tool_call_log import invocation_scope
    from ouroboros.tools import review_change, skill_exec

    h = leaving.h
    entered, release = threading.Event(), threading.Event()
    run, waits = review_change.run_review_change, {}

    def interleave(author, **kwargs):
        if kwargs["subject"] == "skill":
            result = run(author, **kwargs)
            key = "skill"
        else:  # stand in for the unrelated change's panel
            key, result = "change", {"state": "pending"}
            author._left_review_wait = {"surface": key, "retry_key": key, "msg_id": "change-review-settled:b"}
            author._review_detached_operations.append({"retry_key": key, "reason": "addressed_event"})
        waits[key] = author._left_review_wait
        if key == first:
            entered.set()
            assert release.wait(60)
        return result

    monkeypatch.setattr(preflight_receipts, "execution_exhibit", lambda _ctx: {"status": "unobserved"})
    monkeypatch.setattr(review_change, "run_review_change", interleave)
    calls = {"skill": lambda: _leave(leaving), "change": lambda: review_change._handle_review_change(h.ctx, subject="index")}
    second = "skill" if first == "change" else "change"
    module, name = (skill_exec, "_handle_review_skill") if first == "skill" else (review_change, "_handle_review_change")
    handler = getattr(module, name)

    def outlived(*args, **kwargs):  # a call outlives its caller's wait only in its own invocation, as the loop runs it
        with invocation_scope({}):
            return handler(*args, **kwargs)
    monkeypatch.setattr(module, name, outlived)
    with ThreadPoolExecutor(max_workers=1) as pool:
        late = pool.submit(calls[first])
        try:
            assert entered.wait(60)
            results = {second: calls[second]()}
            selected, detached = h.ctx._review_wait_selection, h.ctx._review_detached_operations
        finally:
            release.set()
        results[first] = late.result(timeout=60)
    assert results["change"].startswith("An addressed message reached you")
    assert h.ctx._left_review_wait is waits[second]
    assert h.ctx._review_wait_selection is selected and h.ctx._review_detached_operations is detached
    ref = results["skill"]
    assert waits["skill"]["record_id"] == ref["record_id"]
    read = skill_exec._handle_review_skill(h.ctx, skill="weather", review_reference=ref)
    assert "Recorded skill review read at $0" in read and h.ctx._left_review_wait is waits[second]
    leaving.gate.set()
    _until(lambda: waits["skill"].get("done"))
    assert [row["msg_id"] for row in _settled_notices(leaving)] == [waits["skill"]["msg_id"]]
    assert len(_physical_sends(h)) == 1


def test_the_authors_read_takes_a_neighbours_saved_answer_while_another_seat_still_answers(leaving):
    """The author left a wave of two seats. While t1 still answers in this process, s1's producer has saved its answer
    and the ledger, written when the last seat ends, does not hold it yet. The author's bare reference returns at once
    with s1's words under its original operation and t1 open; it offers what the author can continue and sends nothing.
    The originating job still finishes the wave and its setup once t1 answers."""
    import threading

    from ouroboros.delegate_custody import custody_root
    from ouroboros.observability import call_manifest_path
    from ouroboros.tools import review_change, review_collection

    L, h, neighbour = leaving, leaving.h, threading.Event()

    def answer(request, slot, actor, *, retry_state, pending_invocation_checkpoint):
        assert (neighbour if slot.slot_id == "s1" else L.gate).wait(120), "the seat was never released"
        actor.raw_text = HARD if slot.slot_id == "s1" else CLEAN
        return actor

    h.monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(h.sends, answer=answer))

    def rows(record):
        return {row["seat_id"]: row for row in record["rows"]}

    def read():
        text = L.join(*L.call(review_reference=reference), timeout=30)  # t1 is held: a read that joins it fails here
        assert text.startswith("Recorded skill review read at $0"), text
        assert len(_physical_sends(h)) == 2, "no second send"
        payload, _ = json.JSONDecoder().raw_decode(text.split("\n", 1)[1])  # a ready-outcome notice may follow it
        return payload, review_ledger.load_record(h.drive, reference["record_id"])

    try:
        text = L.join(*L.call(reviewers=["t1", "s1"], reason="two readers"))
        reference = json.loads(text.rsplit("Review reference: ", 1)[1])
        _until(lambda: len(_physical_sends(h)) == 2)
        _, unanswered = read()
        assert all(map(review_ledger.seat_open, unanswered["rows"])), "nothing saved: both seats stay unknown"
        operation = rows(unanswered)["s1"]["operation_id"]
        neighbour.set()
        _until(call_manifest_path(custody_root(h.ctx), h.ctx.task_id, f"{operation}_response").exists)
        assert review_ledger.seat_open(rows(review_ledger.load_record(h.drive, reference["record_id"]))["s1"])
        stop, real = {"seat_id": "s1", "operation_id": operation, "run_id": "run-stopped"}, review_change.review_result
        with h.monkeypatch.context() as offered:  # an offer of this record, as the author's own roster check returns it
            offered.setattr(review_change, "review_result", lambda record, *, reused, cost=None: {
                **real(record, reused=reused, cost=cost), "continuable_seats": [dict(stop)]})
            offered.setattr(review_collection, "offered_now", lambda *_a: {"continuable_seats": [dict(stop)]})
            payload, record = read()
        assert payload["state"] == record["state"] == "pending" and payload["continuable_seats"] == [stop]
        known = rows(record)
        assert review_ledger.seat_open(known["t1"]) and rows(payload)["t1"]["status"] != "responded"
        assert rows(payload)["s1"]["status"] == "responded" and known["s1"]["operation_id"] == operation
        [source] = [ref for ref in known["s1"]["source_refs"] if ref["role"] == "response"]
        assert review_ledger.read_source(h.drive, h.ctx.task_id, source) == HARD.encode("utf-8")
        L.gate.set()
        settled = _until(lambda: _settled_record(h, reference["record_id"]))
        assert settled["verdict"]["aggregate"] == "FAIL" and not any(map(review_ledger.seat_open, settled["rows"]))
        _until(lambda: _state(h).record_id == reference["record_id"] and L.tail["settle"])
        assert _state(h).status == "blockers" and len(_physical_sends(h)) == 2
    finally:
        neighbour.set()


def _finish_binding(h):
    from ouroboros.tool_access_types import ResolvedResourceBinding

    return ResolvedResourceBinding(profile="self_modification", root="skill_payload", operation="review",
                                   base_path=h.skill_dir, target_path=h.skill_dir, source="test",
                                   skill_name="weather", state_drive_root=h.drive)


def _assert_settled_read(text, reference, verdict):
    assert text.startswith("Recorded skill review read at $0"), text
    _, payload = text.split("\n", 1)
    result = json.loads(payload)
    assert (result["record_id"], result["state"], result["aggregate"]) == (reference["record_id"], "settled", verdict)
    assert result["reused"] and result["cost"] == {"usd": 0, "unknown": False}


@pytest.mark.parametrize("answer, status", [(CLEAN, "clean"), (HARD, "blockers")])
def test_left_wave_sends_one_completion_and_runs_setup_once(leaving, answer, status):
    """One originating job runs setup once after the reviewers finish; its free reference only reads."""
    from ouroboros.skill_review_runner import _read_review_job, review_job_state_path
    from ouroboros.tools import skill_exec

    L, h = leaving, leaving.h
    h.answers["t1"] = answer
    phases = []
    def track(job, phase):
        if job.kind == "review":
            phases.append((job.id, phase))
    h.monkeypatch.setattr("ouroboros.skill_lifecycle_queue._notify_chat_progress", track)
    reference = _leave(L)
    assert all(phase in {"queued", "running"} for _, phase in phases), phases
    job = _read_review_job(review_job_state_path(h.drive, "weather"))
    assert (job["status"], job["lifecycle_status"], job["review_status"]) == ("running", "running", "pending"), job
    assert job["record_id"] == reference["record_id"] and "still running" in job["error"]
    assert review_ledger.load_record(h.drive, reference["record_id"])["state"] == "pending"
    assert _state(h).status == "pending" and _state(h).record_id == "", "nothing projected for a left wave"
    assert L.tail == {"deps": [], "turn_on": [], "reload": [], "settle": []}, "no tail on a left wave"
    assert L.backup.exists(), "the kept update waits for the collection"
    refused = skill_exec._author_finish_existing_skill_review(
        h.ctx, _finish_binding(h), "weather", disposition="accepted", rationale="Looks fine to me.",
        review_reference=reference)
    assert "A review still running is not unavailable" in refused["error"] and not _state(h).author_disposition
    L.gate.set()
    record = _until(lambda: _settled_record(h, reference["record_id"]))
    assert record["verdict"]["aggregate"] == {"clean": "PASS", "blockers": "FAIL"}[status]
    [notice] = _until(lambda: _settled_notices(L))
    assert "[Review settled]" in notice["text"] and "skill_review(skill=" in notice["text"]
    for fact in ("weather", reference["content_hash"], reference["record_id"], "setup automatically"):
        assert fact in notice["text"]
    assert "committed or applied nothing" not in notice["text"]
    _until(lambda: _state(h).record_id == reference["record_id"] and L.tail["settle"])
    _read_mail(L)
    thread, box = L.call(review_reference=reference)
    text = L.join(thread, box)
    _assert_settled_read(text, reference, record["verdict"]["aggregate"])
    assert len(_physical_sends(h)) == 1
    state = _state(h)
    assert (state.status, state.record_id) == (status, reference["record_id"])
    assert [len(calls) for calls in L.tail.values()] == [1, 1, 1, 1], L.tail
    assert L.tail["settle"] == [("weather", {"expected_digest": reference["content_hash"], "landing_failed": False, "expected_update": {}})]
    assert _read_review_job(review_job_state_path(h.drive, "weather"))["job_id"] == reference["job_id"]
    assert [entry for entry in phases if entry[1] in {"completed", "failed", "cancelled"}] == [
        (reference["job_id"], "completed")]



def test_initial_progress_and_reference_survive_replacement_without_mail(leaving, monkeypatch):
    from ouroboros import skill_review_runner as runner

    monkeypatch.setattr(runner, "_HEARTBEAT_INTERVAL_SEC", 0.1)
    from ouroboros.tools import skill_exec

    L, h = leaving, leaving.h
    text = L.join(*L.call())
    assert "as review_reference" in text and "Setup resumes automatically" in text and "a new review if the files changed" in text
    reference = json.loads(text.rsplit("Review reference: ", 1)[1])
    assert L.sent.wait(5)
    def current_card():
        return runner.skill_review_ui_projection(h.drive, "weather")["current"]

    first = current_card()
    assert first["lifecycle_status"] == "running"
    _until(lambda: current_card()["last_heartbeat_at"] > first["last_heartbeat_at"])
    L.gate.set()
    _until(lambda: _settled_record(h, reference["record_id"]))
    _until(lambda: current_card()["lifecycle_status"] == "succeeded" and L.tail["settle"])
    (h.skill_dir / "scripts" / "hello.py").write_text("print('version C')\n", encoding="utf-8")
    read = skill_exec._handle_review_skill(h.ctx, skill="weather", review_reference=reference)
    assert read.startswith("Recorded skill review read at $0") and "installed files differ" in read
    assert json.loads(read.split("\n", 1)[1])["skill_review_reference"]["record_id"] == reference["record_id"]
    assert len(_physical_sends(h)) == 1 and all(len(calls) == 1 for calls in L.tail.values())
    [notice] = _until(lambda: _settled_notices(L))
    assert reference["record_id"] in notice["text"] and "skill_review(skill=" in notice["text"]
    assert reference["content_hash"] in notice["text"]


def test_detached_tool_writes_one_verdict_before_its_reference_is_read(leaving, monkeypatch):
    from ouroboros import skill_review

    L, h = leaving, leaving.h
    writes = []
    persist = skill_review._persist_projection

    def capture(ctx, skill, drive, outcome):
        persist(ctx, skill, drive, outcome)
        writes.append((outcome.content_hash, outcome.record_id))

    monkeypatch.setattr(skill_review, "_persist_projection", capture)
    text = L.join(*L.call())
    reference = json.loads(text.rsplit("Review reference: ", 1)[1])
    assert not writes and _state(h).status == "pending"
    L.gate.set()
    _until(lambda: _settled_record(h, reference["record_id"]))
    _until(lambda: _state(h).record_id == reference["record_id"], timeout=10)
    assert _state(h).status == "clean"
    _assert_settled_read(L.join(*L.call(review_reference=reference)), reference, "PASS")
    assert writes == [(reference["content_hash"], reference["record_id"])]


def test_settlement_turns_on_the_requested_install_without_a_second_tool_call(leaving):
    from ouroboros.skill_install_record import write_install_record
    from ouroboros.skill_loader import load_enabled

    L, h = leaving, leaving.h
    write_install_record(h.drive, "weather", {"basis": "review", "release": {"digest": "sha256:test"},
                         "source": {"id": "test-source"}, "turn_on_when_ready": True})
    reference = _leave(L)
    assert not load_enabled(h.drive, "weather")
    L.gate.set()
    _until(lambda: _settled_record(h, reference["record_id"]))
    _until(lambda: load_enabled(h.drive, "weather") and L.tail["settle"], timeout=10)
    assert _state(h).record_id == reference["record_id"] and L.tail["turn_on"] == ["weather"]


def test_replacing_files_while_a_wave_runs_keeps_its_verdict_historical(leaving):
    from ouroboros.skill_review_runner import read_review_job
    from ouroboros.tools import skill_exec

    L, h = leaving, leaving.h
    reference = _leave(L)
    (h.skill_dir / "scripts" / "hello.py").write_text("print('replacement')\n", encoding="utf-8")
    L.gate.set()
    _until(lambda: _settled_record(h, reference["record_id"]))
    _until(lambda: read_review_job(h.drive, "weather").get("status") == "failed")
    read = skill_exec._handle_review_skill(h.ctx, skill="weather", review_reference=reference)
    assert "installed files differ" in read and _state(h).status == "pending"
    assert not any(L.tail.values()) and len(_physical_sends(h)) == 1


def test_a_reissue_while_the_left_wave_runs_rejoins_it_and_reads_the_frozen_severity_policy(leaving):
    """Re-issuing the same call before the wave settles rejoins the live wave (no second send) and waits; the
    rejoin's plan carries the record's severity policy (astra R1-2), so the hard item the seat called
    advisory blocks exactly as on the fresh and the background-settled paths."""
    L, h = leaving, leaving.h
    h.answers["t1"] = HARD
    reference = _leave(L)
    _read_mail(L)
    thread, box = L.call()
    thread.join(0.2)
    assert thread.is_alive()
    L.gate.set()
    text = L.join(thread, box)
    assert "no_repo_mutation" in text and "The review is still running" not in text
    _until(lambda: _settled_record(h, reference["record_id"]))
    _until(lambda: _state(h).record_id == reference["record_id"] and L.tail["settle"])
    text = L.join(*L.call(review_reference=reference))
    _assert_settled_read(text, reference, "FAIL")
    assert len(_physical_sends(h)) == 1
    state = _state(h)
    assert (state.status, state.record_id) == ("blockers", reference["record_id"])
    [finding] = [f for f in state.findings if not f.get("additional")]
    assert (finding["item"], finding["severity"]) == ("no_repo_mutation", "critical")
    record = review_ledger.load_record(h.drive, reference["record_id"])
    assert record["verdict"]["aggregate"] == "FAIL" and record["rows"][0]["answers"]["skill"]["critical"] == 1


def test_a_reissue_reads_the_pending_skill_wave_without_its_attempt(leaving):
    from ouroboros.review_state import load_state, update_state

    L, h = leaving, leaving.h
    reference = _leave(L)
    _read_mail(L)
    record_id = reference["record_id"]
    pending = review_ledger.load_record(h.drive, record_id)
    assert pending["state"] == "pending"

    def evict(state):
        [row] = [row for row in state.attempts if row.review_record_id == record_id]
        state.attempts.remove(row)
        return row

    attempt = update_state(h.drive, evict)
    try:
        counts = len(_physical_sends(h)), len(load_state(h.drive).attempts)
        text = L.join(*L.call(), timeout=10)  # same call without a reference, original seat still gated
        assert text.startswith("Recorded skill review read at $0"), text
        payload = json.loads(text.split("\n", 1)[1])
        assert payload["skill_review_reference"] == reference
        assert payload["state"] == "pending" and payload["aggregate"] == pending["verdict"]["aggregate"]
        assert "this read sent nothing" in payload["collection_gap"]
        assert payload["continuable_seats"] == [] and payload["dispatch_refusal"] is None
        assert payload["cost"] == {"usd": 0.0, "unknown": False} and payload["wave_cost"]["unknown"] is True
        assert (len(_physical_sends(h)), len(load_state(h.drive).attempts)) == counts
    finally:
        update_state(h.drive, lambda state: state.record_attempt(attempt))  # let the original fixture settle


def test_a_left_wave_that_settles_without_a_verdict_admits_the_author_finish_only_after_it_settled(leaving):
    """The other direction of the running-is-not-unavailable rule: refused while the record is open, the same
    reference admits an Advisory author finish once the wave settled without a verdict (quorum failed)."""
    from ouroboros.tools import skill_exec

    L, h = leaving, leaving.h
    h.answers["t1"] = "I cannot review this."
    reference = _leave(L)
    refused = skill_exec._author_finish_existing_skill_review(
        h.ctx, _finish_binding(h), "weather", disposition="accepted", rationale="Looks fine to me.",
        review_reference=reference)
    assert "A review still running is not unavailable" in refused["error"]
    L.gate.set()
    record = _until(lambda: _settled_record(h, reference["record_id"]))
    assert record["verdict"]["aggregate"] == "QUORUM_FAILED"
    _until(lambda: L.tail["settle"])
    finished = skill_exec._author_finish_existing_skill_review(
        h.ctx, _finish_binding(h), "weather", disposition="accepted", rationale="No reviewer answered; I checked the script myself.",
        review_reference=reference)
    assert "error" not in finished, finished
    state = _state(h)
    assert state.author_disposition["disposition"] == "accepted" and len(_physical_sends(h)) == 1
    assert state.gate_for(reference["content_hash"])["blocking_reason"] == "author_accepted_advisory"


# --- the ledger readers: this skill's rows, the earlier verdict, what the brief cuts ---------------------------


def test_skill_record_rows_count_this_skills_rows_and_parse_the_index_once_per_stamp(harness):
    """opus R1-3/4, grok 2, subagent 1: every per-skill lookup is served from ONE parse of the ledger index per
    index stamp (N skills → one read; a written row → one more), and ``limit`` counts THIS skill's rows however
    many other skills were reviewed since (never a window over every skill's traffic)."""
    from ouroboros.tools import review_skill as subject

    h = harness
    outcome = _review(h, reviewers=["t1"], reason="small payload")
    index = review_ledger.index_path(h.drive)

    def other(n, record_id):
        return json.dumps({"record_id": record_id, "surface": "skill", "state": "settled", "revision": 0,
                           "ts": f"2026-10-21T13:{n % 60:02d}:00+00:00", "subject": {"skill": f"other-{n}"},
                           "verdict": {"aggregate": "PASS"}}) + "\n"

    with index.open("a", encoding="utf-8") as handle:
        handle.writelines(other(n, f"r{n:04d}") for n in range(60))
    parses = []
    real = review_ledger.surface_records
    h.monkeypatch.setattr(review_ledger, "surface_records", lambda drive, surface: parses.append(surface) or real(drive, surface))
    subject._SKILL_ROWS_MEMO.clear()
    assert [row["record_id"] for row in subject.skill_record_rows(h.drive, "weather", limit=1)] == [outcome.record_id]
    for n in range(60):
        assert [row["record_id"] for row in subject.skill_record_rows(h.drive, f"other-{n}", limit=5)] == [f"r{n:04d}"]
    assert subject.skill_record_rows(h.drive, "nobody") == []
    assert parses == ["skill"], "one index parse serves every skill's lookup"
    with index.open("a", encoding="utf-8") as handle:  # a written row: a new stamp, one more parse
        handle.write(other(0, "r9999"))
    assert [row["record_id"] for row in subject.skill_record_rows(h.drive, "other-0", limit=5)] == ["r9999", "r0000"]
    assert parses == ["skill", "skill"]


def test_the_earlier_verdict_is_the_record_review_json_names_and_no_index_is_claimed_missing_while_it_exists(harness):
    """subagent 1, grok 2, opus 4: the earlier verdict is first the record the projection names (exact, one
    read), so 3A holds however many other skills were reviewed since; "kept no file index" is said only of a
    verdict that has none (a legacy review.json)."""
    from ouroboros.skill_loader import compute_content_hash, find_skill, save_review_state
    from ouroboros.tools import review_skill as subject

    h = harness
    first = _review(h, reviewers=["t1"], reason="small payload")
    h.monkeypatch.setattr(subject, "settled_skill_records", lambda *a, **k: [])  # as if every window lost the row
    skill = find_skill(h.drive, "weather", repo_path="")
    earlier = subject.earlier_verdict(h.drive, skill)
    assert earlier["record_id"] == first.record_id and set(earlier["files"]) == {"SKILL.md", "scripts/hello.py"}
    (h.skill_dir / "SKILL.md").write_text("# weather\n\nRevised.\n", encoding="utf-8")
    skill = find_skill(h.drive, "weather", repo_path="")
    current = subject.skill_subject(h.ctx, skill, compute_content_hash(skill.skill_dir, manifest_entry=skill.manifest.entry,
                                                                        manifest_scripts=skill.manifest.scripts),
                                    drive_root=h.drive, governance_root=h.system)
    change = subject.change_since(h.drive, skill, current)
    assert change["modified"] == ["SKILL.md"] and change["index_missing"] == "" and change["record_id"] == first.record_id
    state = _state(h)
    state.record_id = ""  # a verdict of an earlier version: review.json without a record
    save_review_state(h.drive, "weather", state)
    legacy = subject.change_since(h.drive, find_skill(h.drive, "weather", repo_path=""), current)
    assert legacy["files"] is None and "kept no file index" in legacy["index_missing"] and legacy["record_id"] == ""


def test_the_earlier_verdict_survives_waves_that_formed_no_verdict(harness):
    """opus R2-1: waves that formed no verdict (quorum failed, not dispatched) may sit between two verdicts;
    the earlier verdict is searched over this skill's rows, never a window of its newest two, so 3A's change
    focus does not lapse after two of them."""
    from ouroboros.skill_loader import save_review_state
    from ouroboros.skill_loader import find_skill
    from ouroboros.tools import review_skill as subject

    h = harness
    first = _review(h, reviewers=["t1"], reason="small payload")
    index = review_ledger.index_path(h.drive)
    with index.open("a", encoding="utf-8") as handle:
        for n in range(3):
            handle.write(json.dumps({"record_id": f"no-verdict-{n}", "surface": "skill", "state": "settled",
                                     "revision": 0, "ts": f"2026-10-21T23:5{n}:00+00:00",
                                     "subject": {"skill": "weather"}, "verdict": {"aggregate": "QUORUM_FAILED"}}) + "\n")
    subject._SKILL_ROWS_MEMO.clear()
    assert [r["record_id"] for r in subject.settled_skill_records(h.drive, "weather", limit=1)] == [first.record_id]
    state = _state(h)
    state.record_id = ""  # the projection names no record: the search over this skill's rows must find it
    save_review_state(h.drive, "weather", state)
    earlier = subject.earlier_verdict(h.drive, find_skill(h.drive, "weather", repo_path=""))
    assert earlier["record_id"] == first.record_id and earlier["files"] is not None


def test_the_authors_answer_is_judged_against_the_bytes_never_binding():
    """opus R2-2: the author's answer to the previous review is evidence the seats judge against the current
    bytes (the shared rebuttal rule: valid → drop, not valid → keep and say why); neither the checklist the seats
    receive nor the brief makes the author's own word binding (no review bypass for self-authored skills)."""
    from ouroboros.tools.review_skill import _change_section, skill_rubric

    rubric = skill_rubric()
    assert "judge it against the current" in rubric and "binding guidance" not in rubric
    change = {"hash": "a" * 64, "verdict": "blockers", "same_bytes": True, "added": [], "modified": [], "removed": [],
              "diffs": {}, "diff_unavailable": "", "index_missing": "", "record_id": "rec-1",
              "findings": [{"item": "path_confinement", "severity": "critical", "reason": "writes to ~/Documents",
                            "model": "m"}]}
    text = _change_section(change)
    assert "Judge the author's answer against the files" in text and "keep one the files still earn" in text
    assert "without new evidence" not in text


def test_every_seat_reads_the_declared_tool_effect_rule_in_the_stable_half():
    """#2141 (places): the reviewer compares each manifest ``tools:`` effect with its implementation; after the
    fold that rule rides the brief's stable half (byte-identical across skills and rounds), not a deleted prompt
    builder."""
    from ouroboros.tools import review_skill as subject

    assert "Place connectors must declare every tool" in subject._TOOL_EFFECT_RULE
    source = pathlib.Path(subject.__file__).read_text(encoding="utf-8")
    assert "_PREAMBLE, _CHECKLIST_HEADING, rubric, _TOOL_EFFECT_RULE," in source


def test_the_change_section_names_what_it_cut_and_where_the_whole_is():
    """astra R1-6: the brief's earlier findings keep a bound, and every cut is named (N more findings not shown;
    reason truncated) with the record that keeps the whole; nothing is said when nothing was cut."""
    from ouroboros.tools.review_skill import MAX_PREVIOUS_FINDINGS, MAX_PREVIOUS_REASON_CHARS, _change_section

    findings = [{"item": "bug_hunting", "severity": "advisory", "reason": f"finding {n}", "model": "m"}
                for n in range(MAX_PREVIOUS_FINDINGS + 2)]
    findings[0]["reason"] = "x" * (MAX_PREVIOUS_REASON_CHARS + 100)
    change = {"hash": "a" * 64, "verdict": "warnings", "same_bytes": True, "added": [], "modified": [], "removed": [],
              "diffs": {}, "diff_unavailable": "", "index_missing": "", "record_id": "rec-123", "findings": findings}
    text = _change_section(change)
    assert "(100 more chars; reason truncated)" in text and "- … 2 more findings not shown" in text
    assert "(Cut for size: the full findings are on review record rec-123.)" in text
    assert text.count("- [ADVISORY] bug_hunting (m): ") == MAX_PREVIOUS_FINDINGS
    legacy = _change_section({**change, "record_id": ""})
    assert "the full findings are on the skill's review.json of that verdict" in legacy
    whole = _change_section({**change, "findings": findings[1:3]})
    assert "Cut for size" not in whole and "not shown" not in whole and "truncated" not in whole


def test_a_left_skill_wave_that_settles_after_its_task_is_marked_as_a_late_skill_review():
    """subagent 3: the late mark names the surface it was written for."""
    from ouroboros.late_review_marks import SURFACE_NAMES, _text

    assert SURFACE_NAMES["skill"] == "skill review"
    text = _text({"surface": "skill", "task_id": "task-skill", "settled_at": "2026-10-21T12:00:00+00:00",
                  "subject": {"skill": "weather"}, "lines": ["- t1: PASS"]})
    assert text.startswith("Late skill review of task task-skill, settled 2026-10-21T12:00:00+00:00.")


# --- the receptive author, publication, and the silo between skill and repo review -------------------------


def test_the_tool_author_hears_mail_while_the_wave_runs_and_a_left_wave_is_reissued_by_name(harness):
    """The ``skill_review`` tool binds the receptive author around the lifecycle call (an addressed message
    may end the wait; the wave goes on) and the left-wave watch names the exact re-issue; a caller without a
    continuation owner keeps the synchronous wait."""
    import contextlib

    from ouroboros import review_pause
    from ouroboros.tools import skill_exec
    from tests.test_skill_review_runner import _reset_queue

    h = harness
    h.ctx.owner_wait_callback = lambda *_a, **_k: "parked"
    h.ctx.task_attempt = 1
    bindings, watched = [], []
    real_author = review_pause.receptive_author

    @contextlib.contextmanager
    def recording(binding):
        bindings.append(binding)
        with real_author(binding) as bound:
            yield bound

    h.monkeypatch.setattr(review_pause, "receptive_author", recording)
    h.monkeypatch.setattr(review_pause, "watch_left_review", lambda ctx, **kwargs: watched.append(kwargs))
    h.monkeypatch.setattr(skill_exec, "_skill_tool_preflight", lambda *a, **k: "")
    _reset_queue()
    try:
        text = skill_exec._handle_review_skill(h.ctx, skill="weather", reviewers=["t1"], reason="small payload")
    finally:
        _reset_queue()
    assert [send["slot_id"] for send in h.sends] == ["t1"] and "Review reference: " in text
    reference = json.loads(text.rsplit("Review reference: ", 1)[1])
    assert reference["record_id"] == _state(h).record_id and reference["content_hash"] == _state(h).content_hash
    [binding] = bindings
    assert binding and binding["task_id"] == "task-skill" and binding["drive_root"] == h.drive
    with real_author(binding):
        collector = review_pause.receptive_binding(h.ctx, state={"selection": {}})
    assert "report_running_after" in binding and "report_running_after" not in collector
    assert collector["author_launch_fence"] == binding["author_launch_fence"]
    assert collector["seen"] == binding["seen"] and collector["peek"] is binding["peek"]
    [kwargs] = watched
    assert kwargs["surface"] == "skill" and kwargs["record_id"] == reference["record_id"]
    assert kwargs["reissue"] == "skill_review"
    assert "review_skill" in review_pause._LEFT_TOOLS["skill"] and review_pause._LEFT_SURFACES["skill"] == "skill"
    assert review_pause.receptive_binding(SimpleNamespace(drive_root=h.drive, task_id="task-skill")) is None


def test_publication_reads_the_projected_verdict_fresh_stale_or_blocked(harness):
    from ouroboros.skill_loader import find_skill
    from ouroboros.skill_publish_eligibility import submit_hub_eligibility

    h = harness

    def eligibility():
        skill = find_skill(h.drive, "weather", repo_path="")
        state = _state(h)
        return submit_hub_eligibility(source="external", review_status=state.status, review_profile=state.review_profile,
                                      review_stale=state.is_stale_for(skill.content_hash), github_token_configured=True)

    assert _review(h, reviewers=["t1"], reason="small payload").status == "clean"
    assert eligibility()["reason"] == "Open Publish to check the current bytes before publication"
    (h.skill_dir / "scripts" / "hello.py").write_text("print('edited')\n", encoding="utf-8")
    assert eligibility()["reason"] == "Skill needs a fresh review before publication"
    h.answers["t1"] = HARD
    assert _review(h, reviewers=["t1"], reason="small payload").status == "blockers"
    assert eligibility()["reason"] == "Skill needs review work before publication"


def test_a_skill_record_creates_no_repo_review_debt_and_a_repo_record_no_skill_verdict(harness):
    """CHECKLISTS "Skill review vs. repo review", both directions: the paid skill wave is invisible to every
    repo-side reader (the commit gate's cycles, the change lane, the gate surfaces of the ledger), and a repo
    record is invisible to every skill-side reader (the skill's records, its earlier verdict, the task's skills)."""
    from ouroboros.review_state import load_state
    from ouroboros.skill_readiness import _skill_names_from_review_history
    from ouroboros.tools import commit_gate
    from ouroboros.tools.review_change_custody import review_state_root
    from ouroboros.tools.review_skill import earlier_verdict, skill_record_rows
    from ouroboros.skill_loader import find_skill
    from tests.test_review_ledger import _facts, _raw

    h = harness
    h.ctx._skill_review_group_id = "task:task-skill:weather"
    outcome = _review(h, reviewers=["t1"], reason="small payload")
    assert outcome.paid and outcome.status == "clean"
    for surface in ("commit_gate", "change", "result", "preflight"):
        assert review_ledger.recent_records(h.drive, "task-skill", surface=surface) == [], surface
    attempts = load_state(review_state_root(h.ctx))
    assert [row.tool_name for row in attempts.filter_attempts(tool_name="review_skill") if row.paid] == ["review_skill"]
    for tool in ("commit_reviewed", "review_change", "review_result"):
        assert attempts.filter_attempts(tool_name=tool) == []
        h.ctx._current_review_tool_name = tool
        assert commit_gate.count_paid_review_cycles(h.ctx, root_task_id="task-skill") == 0, tool
    h.ctx._current_review_tool_name = "review_skill"
    assert commit_gate.count_paid_review_cycles(h.ctx, root_task_id="task-skill") == 1

    repo = review_ledger.build_wave_record(_facts([_raw("s1", "openai/gpt-5")], task_id="task-skill"),
                                           surface="commit_gate", drive_root=h.drive)
    review_ledger.write_record(h.drive, repo)
    assert [row["record_id"] for row in review_ledger.recent_records(h.drive, "task-skill", surface="commit_gate")] == [repo.record_id]
    assert [row["record_id"] for row in skill_record_rows(h.drive, "weather")] == [outcome.record_id]
    assert earlier_verdict(h.drive, find_skill(h.drive, "weather", repo_path=""))["record_id"] == outcome.record_id
    assert _skill_names_from_review_history(h.drive, "task-skill")["names"] == ["weather"]


def test_install_starts_its_requested_panel_after_detached_earlier_wave(leaving, monkeypatch):
    import threading

    from ouroboros import skill_review_runner as runner, skill_source_install as install
    from ouroboros.skill_loader import find_skill

    h = leaving.h
    a = _leave(leaving)
    (h.skill_dir / "scripts" / "hello.py").write_text("print('revision B')\n", encoding="utf-8")
    digest = find_skill(h.drive, "weather", repo_path="").content_hash
    monkeypatch.setattr(install, "read_install_record", lambda *_: {"release": {"digest": digest}})
    waiting, resume = threading.Event(), threading.Event()
    run = runner.run_skill_review_lifecycle_blocking

    def observe(*args, **kwargs):
        result = run(*args, **kwargs)
        if result.get("busy_content_hash") == a["content_hash"]:
            waiting.set()
            assert resume.wait(10)
        return result

    monkeypatch.setattr(runner, "run_skill_review_lifecycle_blocking", observe)
    try:
        install.start_review(h.drive, "weather", ctx=h.ctx, reviewers=["t1"], reason="Review replacement")
        assert waiting.wait(10)
        starter = next(t for t in threading.enumerate() if t.name == "skill-install-review-weather")
        assert len(_physical_sends(h)) == 1
    finally:
        leaving.gate.set()
        resume.set()
    starter.join(30)
    assert not starter.is_alive()
    current = runner.read_review_job(h.drive, "weather")
    assert current["job_id"] != a["job_id"] and current["content_hash"] == digest
    assert _state(h).content_hash == digest and len(_physical_sends(h)) == 2


@pytest.mark.parametrize("failure,page,code", [
    ("auth_required", "Accounts and keys", "SKILL_REVIEW_AUTH_REQUIRED"),
    ("connection_unavailable", "Accounts and keys", "SKILL_REVIEW_CONNECTION_UNAVAILABLE"),
    ("remote_engine_disabled", "Claudexor engines", "SKILL_REVIEW_CONNECTION_UNAVAILABLE"),
])
def test_free_read_of_access_failure_names_recovery(harness, failure, page, code):
    from ouroboros.tools.skill_exec import _handle_review_skill

    h = harness
    record = review_ledger.write_record(h.drive, {"record_id": "failed-access", "review_wave_id": "failed-access",
        "state": "settled", "surface": "skill", "task_id": h.ctx.task_id, "verdict": {"aggregate": "QUORUM_FAILED"},
        "subject": {"skill": "weather", "tree_sha": "digest"}, "rows": [
            {"seat_id": "t1", "failure_code": failure, "reported_cause": "401" if failure == "auth_required" else "offline"}]})
    h.ctx._active_builtin_tool_result = None
    read = _handle_review_skill(h.ctx, skill="weather", review_reference={"record_id": record["record_id"], "content_hash": "digest"})
    assert "Recorded skill review read at $0" in read and f"Settings › {page}" in read
    assert h.ctx._active_builtin_tool_result.code == code
    assert not h.sends and review_ledger.load_record(h.drive, record["record_id"]) == record


@pytest.mark.parametrize("opened", [True, False], ids=["reservation", "before-reservations"])
@pytest.mark.parametrize("retained", [True, False], ids=["request-kept", "request-gone"])
def test_skill_rejoin_before_settlement_uses_original_billing_wave(harness, opened, retained):
    """A crash between the send and the settlement. The record opened at the reservation is no verdict and names the
    original purchase by itself; a wave sent before records opened there has only its retained request to name it."""
    from dataclasses import replace
    from ouroboros.review_state import load_state
    from ouroboros.review_waiting import _recorded_wait_wave
    from ouroboros.tools import review_change

    h = harness
    legacy_wave = "review:legacy-purchase:skill"
    captured = {}
    prepare = review_change._prepare_wave

    def before_upgrade(*args, **kwargs):
        return replace(prepare(*args, **kwargs), usage_wave_id=legacy_wave)

    def crash(ctx, wave, facts, outcome, *args, **kwargs):
        captured["wave"] = wave
        raise SystemExit("before settlement")

    with h.monkeypatch.context() as fault:
        fault.setattr(review_change, "_prepare_wave", before_upgrade)
        fault.setattr(review_change, "_settle", crash)
        with pytest.raises(SystemExit, match="before settlement"):
            _review(h, reviewers=["t1"], reason="fixture")
    [attempt] = load_state(h.drive).filter_attempts(tool_name="review_skill")
    wave = captured["wave"]
    [row] = attempt.triad_raw_results
    record = review_ledger.load_record(h.drive, wave.record_id)
    assert (record["revision"], record["state"], record["review_wave_id"], record["task_id"]) == (
        0, "pending", legacy_wave, h.ctx.task_id)
    assert record["verdict"]["aggregate"] == "NOT_PERFORMED" and record["cost"]["unknown"] is True
    assert [(seat["seat_id"], seat["operation_id"], seat["operation_state"]) for seat in record["rows"]] == [
        ("t1", row["operation_id"], "pending_dispatch")]
    if not opened:
        review_ledger.record_path(h.drive, wave.record_id).unlink()
    if not retained:
        def missing(*args, **kwargs):
            raise FileNotFoundError("retained request unavailable")
        h.monkeypatch.setattr("ouroboros.tools.review_change_custody.recorded_commit_assignment", missing)
    recovered = review_change._rejoin_wave(h.ctx, wave, attempt)
    facts = review_change.wave_facts(h.ctx, recovered, outcome={}, forensic={})
    known = opened or retained
    assert facts["review_wave_id"] == (legacy_wave if known else "") and recovered.record_id == wave.record_id
    if not opened:
        record = review_ledger.write_record(h.drive, {"record_id": wave.record_id, "review_wave_id": facts["review_wave_id"],
            "surface": "skill", "state": "pending", "subject": {"skill": "weather"}, "task_id": h.ctx.task_id,
            "verdict": {"aggregate": "NOT_PERFORMED"}, "rows": [{"seat_id": "t1", "operation_id": row["operation_id"]}]})
    entry = SimpleNamespace(task_id=h.ctx.task_id, review_wave_id=legacy_wave, review_slot_id="t1")
    assert _recorded_wait_wave(h.ctx, h.drive, entry, row["operation_id"]) == (record if known else None)
    assert len(h.sends) == 1
