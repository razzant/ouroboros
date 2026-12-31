"""#5131: a finished contributor review reports the reviewers' own verdict apart from the readiness of its
evidence, and proves each seat's rights, model and settings from the records its run wrote."""

import hashlib
import json
import zipfile
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import config as host_config
from ouroboros import delegate_custody as custody
from ouroboros.configured_subagents import parse_configured_subagents
from ouroboros.delegate_registration_policy import INVESTIGATION_AUTHORITY
from ouroboros.gateways.claudexor import final_attempt_facts
from ouroboros.observability import persist_call
from ouroboros.review_checking import capture_seat_evidence, prepare_seat_area
from ouroboros.review_dispatch import invoke_review_paid_stamp
from ouroboros.review_execution import session_route_for_review_slot
from ouroboros.review_records import ReviewActorRecord, ReviewRequest, ReviewSlot
from ouroboros.review_session_preparation import prepare_review_session_request
from ouroboros.review_session_usage import session_usage_facts
from ouroboros.reviewer_slot_config import review_pool_rows
from ouroboros.settings_integrity import SETTINGS_INTEGRITY_ENV, SettingsIntegrityError, task_settings_scope
from ouroboros.subagents import delegated_run_shape, parse_subagent_harness
from ouroboros.task_results import write_task_result
from scripts import contributor_session_evidence as session_evidence, run_external_review as runner
from scripts.contributor_review_evidence import (
    bind_execution_receipts,
    finalize_contributor_outcome,
    review_verdict,
    verdict_summary,
    write_contributor_packet,
)
from tests import _contributor_packet_shared as shared
from tests._private_scratch import use_synthetic_temp_parent
from tests._review_session_route_shared import FakeGateway, fake_route  # noqa: F401 - imported pytest fixture
from tests._socket_seal import block_network_except_socketpair
from tests.review_pool_rosters import pool_roster, pool_seat

TASK, SURFACE, PROFILE, RUN = "review-task", "multi_model_review", "pinned", "run-1"
TRANSCRIPT = "[]\nREVIEW_EOF_SENTINEL"
CODEX = "codex=gpt-test"
CLAUDE, WINDOW = "claude-opus-5-5", "claude-opus-5-5[1m]"


def _subject(tmp_path):
    drive, target = tmp_path / "drive", tmp_path / "subject"
    drive.mkdir()
    target.mkdir()
    return drive, target


def _area(drive, target, operation):
    return prepare_seat_area(drive, TASK, operation, {"kind": "workspace", "root": str(target)})


def _custody(area, target):
    """The facts ``session_checking`` adds to a writable seat's start row."""
    return {"authority_source": INVESTIGATION_AUTHORITY, "execution_root": str(area), "target_root": str(target)}


def _body(access, target, *, model="gpt-test", harness="codex", area="", profile=PROFILE, git_tree=False):
    target_id = f"{harness}={model}"
    slot = ReviewSlot("critic", target_id, "high", route="agent_session", session_target=target_id,
                      session_profile=profile, session_access=access)
    invocation = SimpleNamespace(task_id=TASK, use_thread=False, output_schema={}, instructions="",
                                 timeout_sec=None, source_delivery={}, access=access)
    execution = None
    if area:
        execution = {"isolation": "live", "delegated": True, "workspaceRoot": str(area),
                     **({} if git_tree else {"workspaceKind": "directory"})}
    return prepare_review_session_request(invocation, session_route_for_review_slot(slot),
                                          prompt="Review the change.", root=str(target), thread_id="",
                                          schema_asked=False, execution=execution, capabilities={})


def _start(drive, slot, operation, body=None, *, run_id=RUN, checking=None, task=TASK, surface=SURFACE,
           payer=None, checkpoint=None, dispatch_stamp=None, engine_ref=None, invocation_id="", processing=None):
    """The seat's run through custody's own writers (its durable start when ``body`` is given), then settled."""
    invocation = (invocation_id or f"invocation-{operation}") if body is not None else ""
    payer, checking = payer or task, checking or {}
    harness = (body or {}).get("primaryHarness", "")
    place = {"engine_ref": engine_ref} if engine_ref else {}
    if body is not None:
        write_task_result(drive, task, "running", root_task_id=payer)
        assert custody.record_start_requested(
            drive, run_id="", task_id=task, root_task_id=payer, invocation_id=invocation,
            idempotency_key=invocation, operation_id=operation, max_seconds=0, request=body,
            **({"processing": processing, "row_processing": processing["requested"]} if processing else {}),
            route=harness, surface=surface, slot_id=slot, **checking, **place)
        # As in the session executor, the reserved wave is paid before its token is checkpointed.
        invoke_review_paid_stamp(dispatch_stamp)
        if callable(checkpoint):
            checkpoint(invocation)
    shape = delegated_run_shape(False, body["access"]) if body is not None else None
    facts = {key: getattr(shape, key) for key in ("access", "mode", "isolation", "delegated")} if shape else {}
    assert custody.record_started(drive, custody.RunCustody(
        run_id=run_id, task_id=task, invocation_id=invocation, idempotency_key=invocation, root_task_id=payer,
        route_id=harness, project_id=f"project-{operation}", project_owned=True, ledger_root=str(drive), **checking, **place),
        shape={"surface": surface, "slot_id": slot, **facts})
    for event in (custody.LEDGER_RECORDED, custody.PROJECT_RETIRED, custody.SETTLED):
        custody.emit(drive, event, {"run_id": run_id})
    custody._CUSTODY.clear()  # the persisted custody is what the packet reads
    return invocation


def _usage(drive, slot, *, access, harness="codex", observed="gpt-test", requested_model="", run_id=RUN,
           summary=None, transcript=TRANSCRIPT):
    attempt = {"attempt_id": "a01", "harness_id": harness, "observed_model": observed, "profile_id": PROFILE,
               **({"requested_model": requested_model} if requested_model else {})}
    path = drive / "engine" / run_id / slot / "final" / "telemetry.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": 2, "run_id": run_id, "final_attempt_id": "a01",
                                "attempts": [attempt]}), encoding="utf-8")
    observed_attempt = final_attempt_facts({"summary": {"runDir": str(path.parent.parent)}}, run_id)
    return {**session_usage_facts(run_id, requested_route=harness, observed_attempt=observed_attempt, summary=summary),
            "applied_profile": PROFILE, "applied_access": access, "custody_durable": True,
            "verdict_provenance": {"raw_transcript_chars": len(transcript),
                                   "raw_transcript_sha256": hashlib.sha256(transcript.encode()).hexdigest()}}


def _actor(drive, slot, operation, target_id, usage, *, target, access="readonly", identity=None):
    """The seat's ledger row with its prompt and response receipts, as the review persisted them."""
    dispatched = ReviewSlot(slot, target_id, "high", route="agent_session", subagent_id=slot,
                            session_target=target_id, session_profile=PROFILE, session_access=access,
                            processing_preference=identity)
    request = ReviewRequest(SURFACE, "Review.", task_id=TASK, session_root=str(target),
                            checking_source={"kind": "workspace", "root": str(target)})
    prompt = persist_call(drive, task_id=TASK, call_id=f"prompt-{slot}", call_type="prompt", payload={
        "request": asdict(request), "slot": asdict(dispatched)})
    response = {} if usage is None else persist_call(
        drive, task_id=TASK, call_id=f"response-{slot}", call_type="response",
        payload={"message": {"content": "[]", "session_transcript": TRANSCRIPT}, "usage": usage})
    return "pool", {"slot_id": slot, "status": "stopped" if usage is None else "responded",
                    "operation_id": operation, "prompt_ref": prompt, "response_ref": response}


def _config(slot, target_id, access=""):
    return {"pool_slots": [{"slot_id": slot, "subagent_id": slot, "effort": "high",
                            **({"access": access} if access else {}),
                            "route": {"kind": "agent_session", "target_id": target_id, "profile_id": PROFILE}}]}


def _bind(drive, actor, config):
    return bind_execution_receipts(actors=[actor], resolved_config=config, drive_root=drive, task_id=TASK)


def _packet(tmp_path, *, outcome, exit_code, review_record, receipts=(), mismatches=(), plan_reread_gap=""):
    code, final = finalize_contributor_outcome(outcome=outcome, exit_code=exit_code, mismatches=list(mismatches))
    output = tmp_path / "packet"
    output.mkdir()
    packet = write_contributor_packet(
        output_dir=output, snapshot={"base_sha": "a" * 40, "head_sha": "b" * 40},
        resolved_config={"pool_slots": []}, outcome=final, exit_code=code, evidence_refs=[], cost_report={},
        elapsed_sec=0, seats=[], review_record=review_record, execution_receipts=list(receipts),
        execution_mismatches=list(mismatches), session_transcripts=[], degraded_reasons=[],
        replacements=[(str(tmp_path), "$REVIEW_DRIVE")], plan_reread_gap=plan_reread_gap)
    with zipfile.ZipFile(packet) as archive:
        return code, final, json.loads(archive.read("review-evidence.json")), json.loads(archive.read("outcome.json"))


@pytest.mark.parametrize("stored,applied", [("standard", "standard"), ("fast", "")])
def test_the_freeze_keeps_each_seat_as_configured(monkeypatch, stored, applied):
    """The frozen catalog the review runs keeps every seat's catalog id, a session's rights and the effective
    processing; a catalog that lost them would run a session with the catalog's full default, so the freeze
    refuses it."""
    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", "")
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", pool_roster(
        pool_seat("writer", "codex=test", kind="agent_session", access="workspace_write", processing_preference=stored),
        pool_seat("reader", "codex=test", kind="agent_session", access="readonly"),
        pool_seat("native", "openrouter::openai/test", delivery="native", processing_preference="economy")))
    monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", "blocking")
    config = runner._resolved_review_config(profile="external_pr_readiness")
    frozen = runner._freeze_contributor_slots(config)

    rows = {row["slot_id"]: row for row in frozen["pool_slots"]}
    assert {slot: row.get("subagent_id") for slot, row in rows.items()} == {
        "writer": "writer", "reader": "reader", "native": "native"}
    assert (rows["writer"]["access"], rows["writer"].get("processing_preference", "")) == ("workspace_write", applied)
    assert rows["reader"]["access"] == "readonly" and "access" not in rows["native"]
    assert rows["native"]["processing_preference"] == "economy"
    with task_settings_scope(runner._review_view(catalog=runner._frozen_pool_catalog(frozen))):
        ran = {row.slot_id: row for row in review_pool_rows()}
    assert (ran["writer"].access, ran["writer"].processing_preference) == ("workspace_write", applied)
    assert ran["reader"].access == "readonly"

    lossless = runner._frozen_pool_catalog

    def lossy(resolved):
        catalog = json.loads(lossless(resolved))
        for item in catalog["items"]:
            item.pop("access", None)
        return json.dumps(catalog)

    monkeypatch.setattr(runner, "_frozen_pool_catalog", lossy)
    with pytest.raises(RuntimeError, match="freeze changed the resolved plan"):
        runner._freeze_contributor_slots(config)


def test_contributor_freeze_never_turns_a_default_into_a_session_choice(tmp_path, monkeypatch):
    from ouroboros.effort_evidence import session_processing_request
    from ouroboros.settings_integrity import task_settings_snapshot

    monkeypatch.delenv(SETTINGS_INTEGRITY_ENV, raising=False)
    options = dict(kind="agent_session", access="readonly", profile_id=PROFILE, effort="high")
    settings = {"OUROBOROS_SUBAGENTS": pool_roster(
        pool_seat("implicit", CODEX, **options),
        pool_seat("explicit", CODEX, **options, processing_preference="economy"))}
    view = task_settings_snapshot(settings, {"OUROBOROS_PROCESSING_PREFERENCE": "economy"})
    plan, launch = runner._contributor_pool(view)
    frozen = runner._freeze_contributor_slots(plan, launch=launch)
    assert frozen["slot_plan_sha256"] == runner._slot_plan_sha256(plan)
    assert [row["processing_preference"] for row in plan["pool_slots"]] == ["economy", "economy"]
    implicit, explicit = review_pool_rows(launch.settings)
    assert implicit.row_processing == {}
    assert explicit.row_processing == {"processing_preference": "economy"}

    drive, target = _subject(tmp_path)
    actors = []
    for row in (implicit, explicit):
        sid, run = row.slot_id, f"run-{row.slot_id}"
        body, processing = session_processing_request(
            _body("readonly", target), route_id="codex", preference=row.row_processing.get("processing_preference", ""),
            capabilities={"harnesses": [{"id": "codex", "processingPreferences": ["economy"]}]})
        _start(drive, sid, f"op-{sid}", body, run_id=run, processing=processing)
        usage = _usage(drive, sid, access="readonly", run_id=run)
        usage["review_source_delivery"] = {"processing": {"requested": "fast", "submitted": "fast", "observed": "fast"}}
        usage["attempt_execution"] = [{"attemptId": attempt, "processing": {"observed": "fast"}}
                                      for attempt in (["previous"] if sid == "implicit" else ["a01", "a01"])]
        actors.append(_actor(drive, sid, f"op-{sid}", CODEX, usage, target=target, identity="economy"))
    receipts, gaps, _ = bind_execution_receipts(actors=actors, resolved_config=plan, drive_root=drive, task_id=TASK)
    assert not gaps
    for receipt, tier in zip(receipts, ("", "economy"), strict=True):
        assert receipt["configured"]["processing_preference"] == "economy"
        assert receipt["identity"] == {"processing_preference": "economy"}
        assert receipt["requested"]["processing_preference"] == tier
        assert receipt["dispatched"]["processing_preference"] == (tier or None)
        assert "processing_preference" not in receipt["observed"]


def test_contributor_freeze_preserves_only_document_confirmed_fast(tmp_path, monkeypatch):
    from ouroboros.remote_placement import AGENT_FAST, bind_agent_fast
    from ouroboros.settings_integrity import settings_read_environ

    roster = "OUROBOROS_SUBAGENTS"
    raw = pool_roster(*(pool_seat(key, CODEX, kind="agent_session", access="readonly",
                                  processing_preference="fast", marked=key != "adviser")
                        for key in ("reader", "legacy", "adviser")))
    document = {roster: raw}
    bind_agent_fast(document, "reader", {})
    bind_agent_fast(document, "adviser", {})
    choice = document[AGENT_FAST]["reader"]
    document[AGENT_FAST]["legacy"] = choice  # stale companion beside a bare Fast
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(host_config, "SETTINGS_PATH", settings)
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(settings))
    monkeypatch.setenv(SETTINGS_INTEGRITY_ENV, hashlib.sha256(settings.read_bytes()).hexdigest())
    monkeypatch.setenv(roster, raw)
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "max")
    monkeypatch.setenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", "0")
    monkeypatch.setattr(runner, "isolate_review_data", lambda **kw: shared.isolation_record(tmp_path / "drive"))
    monkeypatch.setattr(runner, "_contributor_proposal", lambda *args: {})
    monkeypatch.setattr(runner, "_keys_file", lambda: None)
    args = SimpleNamespace(contributor=True, drive_root="", run_cap_usd=5, attach_host_engine=True,
                           base_ref="base", head_ref="proposal")
    _, plan, launch, _ = runner._prepare_review_configuration(args)
    assert [(row["slot_id"], row.get("processing_preference", "")) for row in plan["pool_slots"]] == [
        ("reader", "fast"), ("legacy", "")]
    assert launch.settings[AGENT_FAST] == {"reader": {"processing_chosen_on": choice["processing_chosen_on"]}}
    assert json.loads(launch.settings[roster])["items"][0]["processing_preference"] == ""
    with task_settings_scope(launch), settings_read_environ(launch.environ):
        assert [(row.slot_id, row.processing_preference) for row in review_pool_rows()] == [
            ("reader", "fast"), ("legacy", "")]
    public = json.dumps(plan) + runner._frozen_pool_catalog(plan)
    assert all(key not in public for key in (AGENT_FAST, "processing_chosen_on", "choice_id", choice["choice_id"]))


def test_external_review_catalog_overlay_cannot_borrow_fast(tmp_path, monkeypatch):
    from ouroboros.remote_placement import AGENT_FAST, bind_agent_fast

    roster = "OUROBOROS_SUBAGENTS"
    document = {roster: pool_roster(pool_seat("reader", CODEX, kind="agent_session", processing_preference="fast"))}
    bind_agent_fast(document, "reader", {})
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(host_config, "SETTINGS_PATH", settings)
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(settings))
    monkeypatch.delenv(SETTINGS_INTEGRITY_ENV, raising=False)
    monkeypatch.delenv(roster, raising=False)
    original = runner._review_view()
    assert review_pool_rows(original.settings)[0].processing_preference == "fast"
    overlay = runner._review_view(original, catalog=document[roster])
    monkeypatch.setenv(roster, document[roster])
    monkeypatch.setenv(AGENT_FAST, json.dumps(document[AGENT_FAST]))
    shell = runner._review_view()
    monkeypatch.delenv(roster)
    other = tmp_path / "other.json"
    other.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(other))
    for view in (overlay, shell, runner._review_view()):
        assert AGENT_FAST not in view.settings
        assert not review_pool_rows(view.settings)[0].processing_preference
    forged = runner._resolved_review_config(profile=runner._CONTRIBUTOR_PROFILE, view=overlay)
    forged["pool_slots"][0].update(processing_preference="fast", **document[AGENT_FAST]["reader"])
    with pytest.raises(RuntimeError, match="freeze changed the resolved plan"):
        runner._freeze_contributor_slots(forged, view=overlay)


def test_a_session_seats_engine_rides_its_frozen_catalog_row():
    resolved = {"pool_slots": [{"slot_id": "remote", "subagent_id": "remote", "effort": "high", "access": "full",
                                "route": {"kind": "agent_session", "target_id": "codex=test", "engine": "studio"}}]}
    catalog = runner._frozen_pool_catalog(resolved)
    assert json.loads(catalog)["items"][0]["route"] == {
        "kind": "agent_session", "target_id": "codex=test", "engine": "studio"}
    row = parse_configured_subagents(catalog).items[0]
    assert (row.route.engine, row.access) == ("studio", "full")


def test_pinned_local_pool_keeps_session_literal_despite_shell_overrides(tmp_path, monkeypatch):
    from ouroboros.reviewer_slot_config import review_pool_slots
    from ouroboros.settings_integrity import settings_read_environ

    settings = tmp_path / "settings.json"
    catalog = pool_roster(pool_seat("reader", "owner-local", delivery="native", processing_preference="economy"),
                          pool_seat("session", f"claude={WINDOW}", kind="agent_session", access="readonly"))
    settings.write_text(json.dumps({"OUROBOROS_SUBAGENTS": catalog, "USE_LOCAL_MAIN": True,
                                    "OUROBOROS_MODEL": "owner-local"}), encoding="utf-8")
    monkeypatch.setattr(host_config, "SETTINGS_PATH", settings)
    monkeypatch.setenv(SETTINGS_INTEGRITY_ENV, hashlib.sha256(settings.read_bytes()).hexdigest())
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "max")
    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", "fast")
    monkeypatch.setenv("OUROBOROS_SUBAGENT_COMPUTERS", '{"session":"studio"}')
    view = runner._pinned_default_panel_view(runner._CONTRIBUTOR_PROFILE)
    config = runner._resolved_review_config(profile=runner._CONTRIBUTOR_PROFILE, view=view)
    frozen = runner._freeze_contributor_slots(config, view=view)
    view = runner._review_view(view, catalog=runner._frozen_pool_catalog(frozen))
    assert frozen["pool_models"] == ["owner-local (local)", f"claude={WINDOW}"]
    with task_settings_scope(view), settings_read_environ(view.environ):
        local, session = review_pool_slots()
    assert local.use_local and local.processing_preference == "economy"
    assert session.session_target == f"claude={WINDOW}" and session.session_access == "readonly"
    assert not session.engine and not session.processing_preference


@pytest.mark.parametrize("has_fallback", [False, True])
def test_contributor_fallback_does_not_change_other_seats(tmp_path, monkeypatch, has_fallback):
    from ouroboros.reviewer_slot_config import compose_review_panel
    from ouroboros.settings_integrity import settings_read_environ

    settings, keys = tmp_path / "settings.json", tmp_path / "keys.txt"
    cloud = "openrouter::openai/fixture-reviewer"
    settings.write_text(json.dumps({
        "USE_LOCAL_MAIN": True, "LOCAL_MODEL_SOURCE": "fixture/local.gguf", "OUROBOROS_MODEL": "owner-local",
        "OUROBOROS_SUBAGENTS": pool_roster(
            pool_seat("cloud", cloud, delivery="packet"),
            pool_seat("bare", "owner-local", delivery="native"),
            pool_seat("local", f"{cloud} (local)", delivery="native"),
            pool_seat("session", "codex=fixture", kind="agent_session", access="readonly")),
    }), encoding="utf-8")
    keys.write_text("openrouter_backup: fixture-key\n" if has_fallback else "", encoding="utf-8")
    monkeypatch.setattr(host_config, "SETTINGS_PATH", settings)
    monkeypatch.setattr(runner, "_keys_file", lambda: keys)
    monkeypatch.setenv(SETTINGS_INTEGRITY_ENV, hashlib.sha256(settings.read_bytes()).hexdigest())
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "max")
    profile = runner._CONTRIBUTOR_PROFILE
    view = runner._pinned_default_panel_view(profile, {})
    frozen = runner._freeze_contributor_slots(runner._resolved_review_config(profile=profile, view=view), view=view)
    launch = runner._review_view(view, catalog=runner._frozen_pool_catalog(frozen))

    def read_panel(_ctx, **kwargs):
        # Read the composed panel at the CLI's actual handoff. B8 lets the runtime compose it.
        rows = (kwargs.get("_panel") or compose_review_panel(surface="own_body")).seats
        assert [row.slot.slot_id for row in rows] == ["cloud", "bare", "local", "session"]
        assert [row.slot.use_local for row in rows[:3]] == [not has_fallback, True, True]
        assert [tuple(row.parts) for row in rows] == [
            ("change",), ("change", "coupling"), ("change", "coupling"), ("change", "coupling"),
        ]
        assert rows[-1].slot.session_target == "codex=fixture" and rows[-1].slot.session_access == "readonly"
        assert [row.slot.model for row in rows] == frozen["pool_models"]
        assert not launch.environ.get("OPENROUTER_API_KEY")
        return {}, {"status": "blocked", "block_reason": "fixture", "message": "panel read before dispatch"}

    monkeypatch.setattr(runner, "_contributor_tests_preflight", lambda *_a, **_kw: ({}, {}))
    monkeypatch.setattr(runner, "_call_review_change", read_panel)
    monkeypatch.setattr(runner, "emit_contributor_packet", lambda **kw: kw["exit_code"])
    with task_settings_scope(launch), settings_read_environ(launch.environ):
        assert runner._contributor_lane(
            SimpleNamespace(), SimpleNamespace(task_id="fixture"), dict(base_sha="base", head_sha="head", head_tree_sha="tree"),
            resolved_config=frozen, goal="", scope="", output_dir=tmp_path, review_drive_root=tmp_path,
            launch=launch, operator_env={},
        ) == 3


@pytest.mark.parametrize("access", ["workspace_write", "full"])
def test_a_writable_seat_is_proven_by_its_own_start_in_its_private_copy(tmp_path, access):
    """A seat configured to write is judged by the rights it was given, proven by the start its own operation
    recorded in its own checking copy of the reviewed root, never against read-only."""
    drive, target = _subject(tmp_path)
    area = _area(drive, target, "op-w1")
    _start(drive, "w1", "op-w1", _body(access, target, area=area), checking=_custody(area, target))
    usage = {**_usage(drive, "w1", access=access), "checking_evidence": capture_seat_evidence(drive, TASK, "op-w1")}
    assert usage["checking_evidence"]["status"] == "retained"
    actor = _actor(drive, "w1", "op-w1", CODEX, usage, target=target, access=access)

    receipts, mismatches, _ = _bind(drive, actor, _config("w1", CODEX, access))

    assert mismatches == []
    assert receipts[0]["access_verification"] == "private_checking_copy"
    assert receipts[0]["checking_capture"] == {"status": "retained", "gap_count": 0}


@pytest.mark.usefixtures("fake_route")
def test_the_real_writer_binds_a_full_access_auto_seat_until_its_scope_is_redirected_to_the_copy(
        tmp_path, monkeypatch):
    """#5131: a writable seat's proof is not a start package the tests assemble. The real writer
    (``run_delegated_review_session``, only the transport substituted) records its own durable start and
    checking receipt, and the real consumer (``bind_execution_receipts`` -> ``bind_session_execution``)
    proves a full-access seat with no pinned profile (Auto) from that record alone. A start whose scope
    was redirected onto the checking copy and whose target_root was dropped stays unproven: the reviewed
    root itself is the only scope a seat may claim."""
    import subprocess

    from ouroboros import claudexor_daemon, delegate_invocation, review_checking, session_scratch, session_scratch_allocation
    from ouroboros.gateways import claudexor as gateway_module
    from ouroboros.review_execution import (
        SessionInvocation,
        run_delegated_review_session,
    )

    use_synthetic_temp_parent(tmp_path, monkeypatch)
    temp = (tmp_path / "temp").resolve()
    stage = session_scratch_allocation.stage_scratch

    def stage_in_test(parent, *args, **kwargs):
        assert parent == temp, "a test must not allocate its seat scratch outside tmp_path"
        return stage(parent, *args, **kwargs)

    monkeypatch.setattr(session_scratch_allocation, "stage_scratch", stage_in_test)
    repo = tmp_path / "repo"
    repo.mkdir()
    for args in (("init", "-q"), ("config", "user.email", "a@b"), ("config", "user.name", "a")):
        subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True)
    (repo / "f.txt").write_text("v0\n")
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=str(repo), check=True, capture_output=True)
    (repo / "f.txt").write_text("A staged\n")
    subprocess.run(["git", "add", "f.txt"], cwd=str(repo), check=True, capture_output=True)
    (repo / "f.txt").write_text("A staged\nB unstaged\n")

    # Only the transport is substituted (fake_route pins the route and the gateway); the engine answers
    # as a real one does: the run took full access and, with no profile pinned, picked an account itself.
    original_init = FakeGateway.__init__

    def writable(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.engine_version = "3.22.0"
        self.trust = []
        self.ensure_full_access = lambda root: self.trust.append(root) or {"allowFullAccess": True}

    FakeGateway.catalog_entry["accessProfilesSupported"] = ["readonly", "workspace_write", "full"]
    FakeGateway.catalog_entry["processingPreferences"] = ["fast"]
    FakeGateway.detail["attemptExecution"] = [
        {"attemptId": attempt, "processing": {"observed": tier}, "processingCostBasis": {"kind": "included"},
         "usageCost": {"cashUsd": 0, "cashKnowledge": "exact"}} for attempt, tier in (
            ("earlier", "fast"), ("a01", "standard"))]
    monkeypatch.setattr(FakeGateway, "__init__", writable)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: gateway_module.ClaudexorGateway())
    FakeGateway.detail["summary"]["effectiveAccess"] = "full"
    FakeGateway.telemetry = {"run_id": "run-1", "final_attempt_id": "a01", "attempts": [
        {"attempt_id": "a01", "harness_id": "fake-review", "observed_model": "fake-small",
         "profile_id": "auto-1"}]}

    target_id = "fake-review=fake-small"
    dispatched = ReviewSlot("w7", target_id, "high", route="agent_session", subagent_id="w7",
                            session_target=target_id, session_access="full", processing_preference="fast",
                            row_processing={"processing_preference": "fast",
                                            "processing_chosen_on": ["claudexor::fake-review=fake-small", False]})
    drive = tmp_path / "drive"
    source = review_checking.freeze_checking_source(repo, data_root=drive, subject=review_checking.SUBJECT_INDEX)
    facts = run_delegated_review_session(
        prompt="Review the change.", root=str(repo), custody_drive=drive,
        invocation=SessionInvocation(task_id=TASK, surface=SURFACE, slot_id="w7", timeout_sec=60.0,
                                     operation_id="op-w7", session_route=session_route_for_review_slot(dispatched),
                                     retry_state={}, access=dispatched.session_access, checking_source=source,
                                     row_processing=dispatched.row_processing))
    seat = FakeGateway.instances[-1]
    body = seat.start_requests[0]
    assert body["scope"]["root"] == str(repo) and "credentialProfileId" not in body  # Auto: no pinned profile
    start = custody.invocation_record(drive, seat.start_keys[0])
    assert body["processingPreference"] == "fast" and start["processing"]["choice"]["processing_chosen_on"]
    assert start["target_root"] == str(repo) and start["execution_root"] == body["execution"]["workspaceRoot"]
    assert facts["requested_access"] == "full" and facts["applied_access"] == "full"
    assert facts["applied_profile"] == "auto-1" and facts["checking_evidence"]["status"] == "retained"
    [scratch_record] = (drive / "state" / "custody_trash").rglob("scratch.json")
    scratch = session_scratch.recorded_scratch(scratch_record)
    assert scratch.parent == temp and scratch.is_dir()

    # The panel's receipts of that real run, as review_operation persists them: the dispatched slot, the
    # request it rode, and the usage the writer returned (its checking receipt and provenance included).
    text = facts["text"]
    usage = {**facts["usage"], "settlement": facts["settlement"], "requested_access": facts["requested_access"],
             "applied_profile": facts["applied_profile"], "applied_access": facts["applied_access"],
             "custody_durable": facts["custody_durable"], "checking_evidence": facts["checking_evidence"],
             "verdict_provenance": {"raw_transcript_chars": len(text),
                                    "raw_transcript_sha256": hashlib.sha256(text.encode()).hexdigest()}}
    request = ReviewRequest(SURFACE, "Review the change.", task_id=TASK, session_root=str(repo),
                            checking_source=source)
    prompt = persist_call(drive, task_id=TASK, call_id="prompt-w7", call_type="prompt",
                         payload={"request": asdict(request), "slot": asdict(dispatched)})
    response = persist_call(drive, task_id=TASK, call_id="response-w7", call_type="response",
                            payload={"message": {"content": "[]", "session_transcript": text},
                                     "usage": usage})
    actor = ("pool", {"slot_id": "w7", "status": "responded", "operation_id": "op-w7",
                      "prompt_ref": prompt, "response_ref": response})
    config = {"pool_slots": [{"slot_id": "w7", "subagent_id": "w7", "effort": "high", "access": "full",
                              "processing_preference": "fast",
                              "route": {"kind": "agent_session", "target_id": target_id}}]}

    receipts, mismatches, _ = _bind(drive, actor, config)  # the untampered record proves the seat
    assert mismatches == [] and receipts[0]["access_verification"] == "private_checking_copy"
    assert receipts[0]["checking_capture"]["status"] == "retained"
    [receipt] = receipts
    assert [receipt[key]["processing_preference"] for key in ("requested", "dispatched", "observed")] == [
        "fast", "fast", "standard"]
    _, _, packet, _ = _packet(tmp_path, outcome={"status": "passed"}, exit_code=0, review_record={}, receipts=receipts)
    assert packet["review_execution"]["receipts"][0]["observed"]["processing_preference"] == "standard"
    assert "processing_chosen_on" not in json.dumps(packet)

    recorded = delegate_invocation.operation_record

    def redirected(*args, **kwargs):  # the start claims the checking copy as its scope and names no target
        row = recorded(*args, **kwargs)
        if not row:
            return row
        return {**{key: value for key, value in row.items() if key != "target_root"},
                "request": {**row["request"],
                            "scope": {**row["request"]["scope"], "root": row["execution_root"]}}}

    monkeypatch.setattr(delegate_invocation, "operation_record", redirected)
    receipts, mismatches, _ = _bind(drive, actor, config)
    assert mismatches == ["writable_access_unproven:pool:w7:target_differs"]
    assert "access_verification" not in receipts[0]
    assert "requested" not in receipts[0]
    assert all("processing_preference" not in receipts[0][key] for key in ("dispatched", "observed"))


@pytest.mark.parametrize("fault,gap", [
    ("no_start", "run_unbound"),  # a responded status names no start
    ("no_copy", "checking_copy_unrecorded"),  # started, but the host never made a copy for it
    ("swapped", "checking_copy_foreign"),  # it ran in another operation's copy
    ("in_target", "request_root_differs"),  # its request ran in the reviewed root itself
    ("other_target", "target_differs"),  # its copy was of another root
    ("readonly_start", "start_shape_differs"),  # its start asked for read-only rights
    ("no_capture", "checking_capture_unproven"),
    ("foreign_payer", "start_foreign"),
])
def test_a_writable_seat_without_its_own_started_copy_stays_unproven(tmp_path, fault, gap):
    drive, target = _subject(tmp_path)
    area = str(drive / "unrecorded") if fault == "no_copy" else _area(drive, target, "op-w1")
    ran_in, root = area, target
    if fault == "swapped":
        ran_in = _area(drive, target, "op-w2")
    elif fault == "other_target":
        root = tmp_path / "elsewhere"
    body = _body("readonly" if fault == "readonly_start" else "workspace_write", root,
                 area=str(target) if fault == "in_target" else ran_in)
    if fault == "readonly_start":
        body.pop("execution")
    if fault == "foreign_payer":
        write_task_result(drive, "foreign", "running", root_task_id="foreign")
    _start(drive, "w1", "op-w1", None if fault == "no_start" else body, payer="foreign" if fault == "foreign_payer" else TASK,
           checking=_custody(ran_in, root) if fault != "readonly_start" else None)
    actor = _actor(drive, "w1", "op-w1", CODEX, _usage(drive, "w1", access="workspace_write"), target=target,
                   access="workspace_write")

    receipts, mismatches, _ = bind_execution_receipts(
        actors=[actor], resolved_config=_config("w1", CODEX, "workspace_write"), drive_root=drive,
        task_id=TASK, root_task_id=TASK)

    assert mismatches == [f"writable_access_unproven:pool:w1:{gap}"]
    assert "access_verification" not in receipts[0]


@pytest.mark.parametrize("fault,gap", [
    ("scope", "target_differs"), ("marker", "checking_evidence_unreadable:ValueError"),
    ("path", "start_unreadable:RuntimeError"),
])
def test_bad_copy_evidence_does_not_hide_the_verdict(tmp_path, monkeypatch, fault, gap):
    from ouroboros.review_checking import seat_dir

    drive, target = _subject(tmp_path)
    area = _area(drive, target, "op-w1")
    body = _body("full", target, area=area)
    _start(drive, "w1", "op-w1", body, checking=_custody(area, target))
    actor = _actor(drive, "w1", "op-w1", CODEX, _usage(drive, "w1", access="full"), target=target, access="full")
    if fault == "scope":
        from ouroboros import delegate_invocation

        read = delegate_invocation.operation_record

        def bad_scope(*args, **kwargs):
            start = read(*args, **kwargs)
            return {**start, "request": {**start["request"], "scope": ["not a scope object"]}}

        monkeypatch.setattr(delegate_invocation, "operation_record", bad_scope)
    elif fault == "marker":
        (seat_dir(drive, TASK, "op-w1") / "checking.json").write_text("[]", encoding="utf-8")
    else:
        def unreadable(*_args):
            raise RuntimeError("cannot resolve the recorded path")

        monkeypatch.setattr(session_evidence, "_same_path", unreadable)
    receipts, mismatches, _ = _bind(drive, actor, _config("w1", CODEX, "full"))
    record = {"record_id": "rec-1", "available": True, "state": "settled", "aggregate": "PASS"}
    code, _final, _evidence, saved = _packet(tmp_path, outcome={"status": "passed"}, exit_code=0,
                                            review_record=record, receipts=receipts, mismatches=mismatches)
    assert mismatches == [f"writable_access_unproven:pool:w1:{gap}"]
    assert (code, saved["result"], saved["review_verdict"]) == (3, "INCOMPLETE", record)


@pytest.mark.parametrize("configured,applied,expected", [
    ("workspace_write", "readonly", "access_mismatch:pool:w1:workspace_write->readonly"),
    ("full", "workspace_write", "access_mismatch:pool:w1:full->workspace_write"),
    ("readonly", "full", "readonly_access_unproven:pool:w1"),
])
def test_a_seat_that_ran_with_other_rights_is_a_disagreement(tmp_path, configured, applied, expected):
    drive, target = _subject(tmp_path)
    _start(drive, "w1", "op-w1")
    actor = _actor(drive, "w1", "op-w1", CODEX, _usage(drive, "w1", access=applied), target=target, access=configured)

    _receipts, mismatches, _ = _bind(drive, actor, _config("w1", CODEX, configured))

    assert mismatches == [expected]


@pytest.mark.parametrize("definite", [True, False])
def test_attempt_two_can_use_its_own_start_only_after_a_definite_failure(tmp_path, definite):
    """The operation index keeps the first request; only a settled non-start lets a retry's own start speak."""
    drive, target = _subject(tmp_path)
    wire = _body("readonly", target, model=WINDOW, harness="claude")
    write_task_result(drive, TASK, "running", root_task_id=TASK)
    assert custody.record_start_requested(drive, run_id="", task_id=TASK, root_task_id=TASK,
                                         invocation_id="first", idempotency_key="first", operation_id="op-c1",
                                         max_seconds=0, request=wire, route="claude", surface=SURFACE, slot_id="c1")
    if definite:
        custody.emit(drive, custody.START_FAILED, {"invocation_id": "first", "task_id": TASK, "definite": True})
    _start(drive, "c1", "op-c1", wire, invocation_id="second",
           processing={"requested": "fast", "submitted": None, "reason": "processing_not_submitted"})
    usage = _usage(drive, "c1", access="readonly", harness="claude", observed=CLAUDE, requested_model=WINDOW)
    actor = _actor(drive, "c1", "op-c1", f"claude={WINDOW}", usage, target=target)
    receipts, mismatches, _ = _bind(drive, actor, _config("c1", f"claude={WINDOW}", "readonly"))
    if definite:
        assert not mismatches and receipts[0]["model_verification"] == "requested_window_unverified"
        assert receipts[0]["requested"]["processing_preference"] == "fast"
        assert receipts[0]["dispatched"]["processing_preference"] is None
    else:
        assert "session_binding_unproven:pool:c1:start_unbound" in mismatches
        assert "requested" not in receipts[0]
        assert receipts[0]["model_verification"] == "mismatch"


@pytest.mark.parametrize("variant", [
    "asked_window", "attempt_unrecorded", "other_attempt", "another_run", "start_bare", "no_start", "display_label"])
def test_a_claude_seats_1m_window_is_credited_only_on_its_own_recorded_requests(tmp_path, variant):
    """Claude Code reports the bare model for a seat asked for ``<model>[1m]``: the seat is credited only when its
    own started request and the final attempt of that same run both asked for that literal model, and the
    window itself stays a disclosed gap. A display label, another run or a missing request proves nothing."""
    drive, target = _subject(tmp_path)
    body = _body("readonly", target, model=CLAUDE if variant == "start_bare" else WINDOW, harness="claude")
    _start(drive, "c1", "op-c1", None if variant == "no_start" else body,
           run_id="run-0" if variant == "another_run" else RUN)
    usage = _usage(drive, "c1", access="readonly", harness="claude",
                   observed="Claude Opus 5.5" if variant == "display_label" else CLAUDE,
                   requested_model="" if variant == "attempt_unrecorded" else WINDOW)
    if variant == "other_attempt":
        usage["claudexor"]["observed_attempt"]["attempt_id"] = "a00"
    actor = _actor(drive, "c1", "op-c1", f"claude={WINDOW}", usage, target=target)

    receipts, mismatches, _ = _bind(drive, actor, _config("c1", f"claude={WINDOW}"))

    if variant == "asked_window":
        assert mismatches == [] and receipts[0]["model_verification"] == "requested_window_unverified"
        code, _final, evidence, saved = _packet(tmp_path, outcome={"status": "passed"}, exit_code=0,
                                                review_record={}, receipts=receipts)
        assert (code, saved["result"]) == (0, "READY_FOR_INTEGRATION")
        assert evidence["review_execution"]["telemetry_limitations"] == ["pool:c1:requested_context_window_unverified"]
    elif variant == "display_label":
        assert receipts[0]["model_verification"] == "observed_display_label"
        assert f"model_identity_unverified:pool:c1:{WINDOW}->Claude Opus 5.5" in mismatches
    else:
        assert receipts[0]["model_verification"] == "mismatch"
        assert f"model_mismatch:pool:c1:{WINDOW}->{CLAUDE}" in mismatches


FINDING = {"item": "tests", "severity": "critical", "text": "The new branch has no test."}


@pytest.mark.parametrize("aggregate,outcome,exit_code,gaps", [
    ("FAIL", {"status": "blocked", "block_reason": "critical_findings", "message": "One critical finding."}, 1, []),
    ("PASS", {"status": "passed"}, 0, ["harness_mismatch:pool:c1:claude->absent"]),
])
def test_the_recorded_verdict_is_reported_apart_from_readiness(tmp_path, aggregate, outcome, exit_code, gaps):
    """Two finished panels, a FAIL and a PASS whose evidence has a gap: each names what the reviewers concluded
    (record, aggregate, answers, findings) beside the packet's readiness, never in its place."""
    record = {"record_id": "rec-1", "available": True, "state": "settled", "aggregate": aggregate,
              "per_question": {"change": aggregate, "coupling": "PASS"},
              "critical_findings": [FINDING] if aggregate == "FAIL" else [], "advisory_findings": [],
              "additional_findings": []}
    code, final, evidence, saved = _packet(tmp_path, outcome={**outcome, "record_id": "rec-1", "aggregate": aggregate},
                                           exit_code=exit_code, review_record=record, mismatches=gaps)

    result = "BLOCKED" if aggregate == "FAIL" else "INCOMPLETE"
    assert (code, saved["exit_code"], saved["result"], evidence["result"]) == (3 if gaps else 1, code, result, result)
    assert saved["review_verdict"] == record
    verdict, readiness = verdict_summary(review_verdict(record, final), final, code).splitlines()
    assert verdict == (f"Review verdict: {aggregate} (record rec-1, settled; change {aggregate}, coupling PASS; "
                       f"findings: {1 if aggregate == 'FAIL' else 0} critical, 0 advisory, 0 additional).")
    assert readiness == ("Readiness: BLOCKED, exit 1 (critical_findings)." if aggregate == "FAIL" else
                         "Readiness: INCOMPLETE, exit 3 (execution_receipt_mismatch); "
                         "1 execution-receipt gap(s) in review_execution.mismatches.")


def test_a_seat_stopped_before_its_answer_keeps_the_original_headline(tmp_path):
    """#1568: a review that stopped before a writable seat answered keeps its own cause; the seat's absent rights
    are a gap beside it, never assumed, and the record stays named."""
    drive, target = _subject(tmp_path)
    area = _area(drive, target, "op-w1")
    _start(drive, "w1", "op-w1", _body("workspace_write", target, area=area), checking=_custody(area, target))
    actor = _actor(drive, "w1", "op-w1", CODEX, None, target=target, access="workspace_write")
    _receipts, mismatches, _ = _bind(drive, actor, _config("w1", CODEX, "workspace_write"))
    assert "response_receipt_absent:pool:w1" in mismatches
    stopped = {"status": "blocked", "block_reason": "review_late_result_pending", "record_id": "rec-2",
               "message": "A seat stopped before it answered."}
    record = {"record_id": "rec-2", "available": True, "state": "pending", "aggregate": None}

    code, final, _evidence, saved = _packet(tmp_path, outcome=stopped, exit_code=3, review_record=record,
                                            mismatches=mismatches)

    assert (code, final["block_reason"], saved["result"]) == (3, "review_late_result_pending", "INCOMPLETE")
    assert final["message"].startswith("A seat stopped before it answered.")
    assert saved["review_verdict"] == record
    assert verdict_summary(review_verdict(record, final), final, code).splitlines()[1].startswith(
        "Readiness: INCOMPLETE, exit 3 (review_late_result_pending)")


def test_packet_verdict_redacts_findings_and_does_not_credit_a_foreign_record(tmp_path):
    record = {"record_id": "rec-1", "available": True, "state": "settled", "aggregate": "FAIL",
              "critical_findings": [{**FINDING, "path": str(tmp_path / "private"), "api_key": "private-key-value"}]}
    _code, _final, evidence, saved = _packet(tmp_path, exit_code=1, review_record=record,
        outcome={"status": "blocked", "block_reason": "critical_findings"})
    [finding] = saved["review_verdict"]["critical_findings"]
    assert finding["path"] == "$REVIEW_DRIVE/private" and finding["text"] == FINDING["text"]
    assert finding == evidence["review_record"]["critical_findings"][0]
    assert "private-key-value" not in json.dumps(saved) and str(tmp_path) not in json.dumps(saved)
    foreign = review_verdict(record, {"subject_mismatches": ["head differs"]})
    assert foreign == {"available": True, "state": "settled", "record_id": "rec-1", "subject_mismatches": ["head differs"]}


def test_a_deferred_landing_obligation_keeps_the_verdict_beside_readiness():
    finding = {"item": "version_bump", "severity": "critical"}
    blocked = {"status": "blocked", "block_reason": "critical_findings", "record_id": "rec-9", "aggregate": "FAIL",
               "per_question": {"change": "FAIL"}, "combined_findings": [finding]}
    deferred = runner._apply_contributor_landing_obligations(blocked)
    assert deferred["status"] == "passed"
    assert {key: deferred[key] for key in ("record_id", "aggregate", "per_question")} == {
        "record_id": "rec-9", "aggregate": "FAIL", "per_question": {"change": "FAIL"}}
    record = {"record_id": "rec-9", "available": True, "state": "settled", "aggregate": "FAIL",
              "per_question": {"change": "FAIL"}, "critical_findings": [finding]}

    assert verdict_summary(review_verdict(record, deferred), deferred, 0) == (
        "Review verdict: FAIL (record rec-9, settled; change FAIL; findings: 1 critical, 0 advisory, 0 additional).\n"
        "Readiness: READY_FOR_INTEGRATION, exit 0; deferred to the maintainers' landing: version_bump.")
    unavailable = {"status": "blocked", "block_reason": "review_operation_failed"}
    assert verdict_summary(review_verdict({"record_id": None, "available": False}, unavailable), unavailable, 3) == (
        "Review verdict: none, no review record is available.\nReadiness: INCOMPLETE, exit 3 (review_operation_failed).")


def test_a_settings_reread_that_fails_after_the_verdict_is_disclosed_never_called_drift(tmp_path, monkeypatch):
    pinned = {"slot_plan_sha256": "a" * 64, "pool_slots": []}

    def unreadable(**_kwargs):
        raise SettingsIntegrityError("settings snapshot is unreadable")

    monkeypatch.setattr(runner, "_resolved_review_config", unreadable)
    reread = runner._slot_plan_reread(pinned)
    assert reread == ("", "SettingsIntegrityError")
    assert bind_execution_receipts(actors=[], resolved_config=pinned, drive_root=tmp_path,
                                   live_plan_sha256=reread[0], plan_reread_gap=reread[1])[1] == []
    code, _final, evidence, saved = _packet(tmp_path, outcome={"status": "passed"}, exit_code=0, review_record={},
                                            plan_reread_gap=reread[1])
    assert (code, saved["result"]) == (0, "READY_FOR_INTEGRATION")
    assert evidence["review_execution"]["telemetry_limitations"] == [
        "slot_plan_reread_unverified:SettingsIntegrityError"]

    monkeypatch.setattr(runner, "_resolved_review_config", lambda **_kwargs: {"pool_slots": [{"slot_id": "edited"}]})
    live, gap = runner._slot_plan_reread(pinned)  # a plan that reads back different is drift
    assert gap == "" and bind_execution_receipts(actors=[], resolved_config=pinned, drive_root=tmp_path,
                                                  live_plan_sha256=live)[1] == [
        f"slot_plan_drift:{'a' * 64}->{live}"]


def test_a_settings_edit_before_launch_is_a_typed_refusal_that_dispatches_nothing(tmp_path, monkeypatch, capsys):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"OUROBOROS_REVIEW_ENFORCEMENT": "blocking"}), encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(settings))
    monkeypatch.setattr(host_config, "SETTINGS_PATH", settings)
    monkeypatch.setenv(SETTINGS_INTEGRITY_ENV, hashlib.sha256(b"the document that was pinned").hexdigest())
    args = SimpleNamespace(contributor=True, output=str(tmp_path / "out"), drive_root=str(tmp_path / "drive"),
                           frames_manifest="")
    monkeypatch.setattr(runner, "_parse_args", lambda: args)
    monkeypatch.setattr(runner, "_prepare_review_configuration",
                        lambda _args: ({"patch": "", "head_sha": "b" * 40}, {"pool_slots": []}, None, None))
    monkeypatch.setattr(runner, "_build_review_request", lambda **_kwargs: ("message", "goal", "scope"))
    launched = []
    monkeypatch.setattr(runner, "_contributor_lane", lambda *a, **kw: launched.append(kw) or 0)

    assert runner.main() == 3 and launched == []
    said = capsys.readouterr().err
    assert "before the review launched (settings snapshot" in said and "no reviewer was dispatched" in said


@pytest.mark.parametrize("fault", ["none", "settlement_write", "settlement_redacted", "ledger_read", "test_attachment",
                                  "settings_during_tests", "archive_path", "archive_existing", "archive_sidecar", "cold_rejoin"])
def test_contributor_entrypoint_binds_the_final_session_and_reuses_only_the_same_review(tmp_path, monkeypatch, capsys, fault):
    """Real main(), range review, seat serialization, durable custody and reuse; no provider or test runner."""
    from ouroboros import review_ledger, review_substrate
    from ouroboros.execution_domain import REMOTE_ENGINE
    from ouroboros.observability import read_call_payload
    from ouroboros.review_custody import finalize_review_actor
    from ouroboros.review_dispatch import review_operation_binding
    from ouroboros.review_state import load_state
    from ouroboros.tools import review_change, review_helpers

    fixture = shared.init_installed_body(tmp_path)
    repo, drive, out = Path(fixture["repo"]), (tmp_path / "drive").resolve(), tmp_path / "out"
    settings = tmp_path / "settings.json"
    monkeypatch.setattr(runner, "REPO", repo)
    monkeypatch.setattr(runner, "isolate_review_data", lambda **kw: shared.isolation_record(Path(kw["drive_root"])))
    monkeypatch.setattr(runner, "_load_settings_into_env", lambda *_args: None)
    monkeypatch.setattr(host_config, "SETTINGS_PATH", settings)
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(settings))
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "max")
    monkeypatch.setenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", "0")
    def passing_tests(*args, **kwargs):
        proof = shared.passing_test_runner(*args, **kwargs)
        if fault == "settings_during_tests":
            settings.write_text("{}", encoding="utf-8")
        return proof

    monkeypatch.setattr(review_helpers, "_run_review_preflight_tests", passing_tests)
    monkeypatch.setattr(runner, "_select_healthy_openrouter_key", lambda **kw: pytest.fail("unexpected paid probe"))
    block_network_except_socketpair(monkeypatch, lambda *_a, **_kw: pytest.fail("unexpected network call"))
    from ouroboros import reviewer_window
    from ouroboros.tools import scope_window

    def fixture_window(model_id, **kwargs):
        return reviewer_window.ReviewerWindow(
            window_tokens=reviewer_window.REVIEWER_FULL_WINDOW,
            model=model_id,
            use_local=kwargs.get("use_local"),
        )

    monkeypatch.setattr(reviewer_window, "resolve_reviewer_window", fixture_window)
    monkeypatch.setattr(scope_window, "_resolve_reviewer_window", fixture_window)
    sends = []

    def busy(*_args, **_kwargs):
        raise OSError("local ledger write lock unavailable")

    unread = []
    revise, attach_tests = review_change.revise_record, review_ledger.attach_tests_evidence
    marker = "b6-synthetic-marker"
    transcript = TRANSCRIPT + "\nFixture?token=" + marker + " only" if fault == "settlement_redacted" else TRANSCRIPT
    if fault in {"settlement_write", "settlement_redacted"}:
        monkeypatch.setattr(review_change, "revise_record", busy)
        monkeypatch.setattr(review_ledger, "attach_tests_evidence", lambda *_a, **_kw: pytest.fail("not settled"))
    elif fault == "test_attachment":
        monkeypatch.setattr(review_ledger, "attach_tests_evidence", busy)
    elif fault == "ledger_read":
        call, read = runner._call_review_change, review_ledger.load_record

        def settled(*args, **kwargs):
            result, refusal = call(*args, **kwargs)
            assert result["durable"] is True and not refusal
            unread.append(result["record_id"])
            return result, refusal

        def read_once_unavailable(root, record_id):
            if unread and unread[0] == record_id:
                unread.pop()
                raise OSError("briefly unable to reread the saved ledger")
            return read(root, record_id)

        monkeypatch.setattr(runner, "_call_review_change", settled)
        monkeypatch.setattr(review_ledger, "load_record", read_once_unavailable)
        monkeypatch.setattr(review_ledger, "attach_tests_evidence", lambda *_a, **_kw: pytest.fail("record not read"))

    def send(self, request, slot, *, operation_id, pending_invocation_checkpoint=None, **_kw):
        binding = review_operation_binding(request, slot, operation_id)
        target, access = request.session_root, slot.session_access
        assert request.task_id == "multi_model_review" and target != str(repo)
        parsed = parse_subagent_harness(slot.session_target)
        area = prepare_seat_area(drive, request.task_id, operation_id, request.checking_source) if access != "readonly" else ""
        run_id = f"run-{len(sends)}"
        engine = {"kind": REMOTE_ENGINE, "connection": slot.engine, "store": "store-fixture"} if slot.engine else {}
        invocation = _start(drive, slot.slot_id, operation_id, _body(access, target, area=area,
                            harness=parsed.route_id, model=parsed.model, profile=slot.session_profile, git_tree=True), run_id=run_id,
                            checking=_custody(area, target) if area else None, task=request.task_id,
                            surface=request.surface, payer=binding["root_task_id"], engine_ref=engine,
                            checkpoint=pending_invocation_checkpoint, dispatch_stamp=self._review_paid_stamp)
        sends.append((access, slot.engine, operation_id))
        answer = json.loads(shared.ANSWERS["t2"])
        if fault in {"settlement_write", "ledger_read"}:
            answer["change"] = [{"item": "code_quality", "severity": "critical", "verdict": "FAIL",
                                 "reason": "Definite reviewer finding from this attempt."}]
        actor = ReviewActorRecord(slot_id=slot.slot_id, model=slot.model, status="ok", raw_text=json.dumps(answer))
        actor.usage = _usage(drive, slot.slot_id, access=access, harness=parsed.route_id, observed=CLAUDE,
                             requested_model=WINDOW, run_id=run_id, summary={"spendUsd": 0.125}, transcript=transcript)
        if area:
            actor.usage["checking_evidence"] = capture_seat_evidence(drive, request.task_id, operation_id)
            assert actor.usage["checking_evidence"]["status"] == "retained"
        actor.recovery_binding = {**binding, "pending_invocation_id": invocation}
        actor.prompt_ref = persist_call(drive, task_id=request.task_id, call_id=f"{operation_id}_prompt",
            call_type="multi_model_review_prompt", payload={"request": asdict(request), "slot": asdict(slot)},
            manifest={"review_operation_binding": binding})
        finalize_review_actor(actor, operation_id=operation_id)
        actor.response_ref = self._persist_producer_outcome(request, actor, operation_id, "multi_model_review", {
            "message": {"content": actor.raw_text, "session_transcript": transcript}, "usage": actor.usage})
        return actor

    run_id = "run-contributor-cold-rejoin"
    if fault == "cold_rejoin":
        # Replace only physical execution: _run_slot writes its own prompt, and the review writes its paid row.
        def pending(assignment, *, executor, **_kw):
            request, slot, operation = assignment.request, assignment.slot, assignment.call_id
            assert not sends and request.task_id == "multi_model_review"
            parsed = parse_subagent_harness(slot.session_target)
            invocation = _start(drive, slot.slot_id, operation, _body(
                slot.session_access, request.session_root, harness=parsed.route_id, model=parsed.model,
                profile=slot.session_profile),
                run_id=run_id, task=request.task_id, surface=request.surface,
                payer=request.reconciliation_identity["root_task_id"], checkpoint=executor._pending_invocation_checkpoint,
                dispatch_stamp=assignment.dispatch_stamp)
            sends.append(operation)
            return SimpleNamespace(message=None, raw_text="", usage={"pending_invocation_id": invocation,
                "delegated_run_id": run_id, "earlier_answer_read_pending": True})

        monkeypatch.setattr(review_substrate, "_execute_slot_attempt", pending)
    else:
        monkeypatch.setattr(review_substrate.ReviewCoordinator, "_run_slot", send)

    def run(access="full", engine="", goal="same review", *, expect_packet=True):
        catalog = pool_roster(pool_seat("critic", f"claude={CLAUDE if fault == 'cold_rejoin' else WINDOW}",
                                      kind="agent_session", effort="high",
                                      profile_id=PROFILE, access=access, processing_preference="standard"))
        settings.write_text(json.dumps({"OUROBOROS_SUBAGENTS": catalog, "OUROBOROS_CONTEXT_MODE": "max",
                                       "OUROBOROS_SUBAGENT_COMPUTERS": {"critic": engine} if engine else {}}),
                            encoding="utf-8")
        monkeypatch.setenv(SETTINGS_INTEGRITY_ENV, hashlib.sha256(settings.read_bytes()).hexdigest())
        monkeypatch.setattr(runner.sys, "argv", ["run_external_review.py", "--contributor", "--base-ref=base",
            f"--head-ref={fixture['head_sha']}", f"--drive-root={drive}", f"--output={out}", "--run-cap-usd=5",
            "--attach-host-engine", f"--goal={goal}"])
        code = runner.main()
        if not expect_packet:
            return code, json.loads((out / "outcome.json").read_text(encoding="utf-8")), None
        with zipfile.ZipFile(out / "review-packet.zip") as packet:
            report = json.loads(packet.read("review-evidence.json"))
            outcome = json.loads(packet.read("outcome.json"))
        return code, outcome, report

    if fault == "cold_rejoin":
        from ouroboros import review_custody
        from ouroboros.usage_accounting import record_subscription_session
        from tests._usage_store_testing import ledger_rows
        from tests.test_review_operation_collection import _observe

        code, outcome, _report = run(access="readonly")
        assert code == 3 and outcome["review_verdict"]["state"] == "pending", outcome
        review_id = outcome["review_verdict"]["record_id"]
        [operation] = sends
        task = "multi_model_review"
        _manifest, request, prompt_ref = read_call_payload(drive, task_id=task, call_id=f"{operation}_prompt")
        payer = request["request"]["reconciliation_identity"]["root_task_id"]
        assert review_ledger.load_record(drive, review_id)["task_id"] == ""  # custody address is not the logical task
        record_subscription_session(run_id, drive_root=drive, route="claudexor:claude", model=CLAUDE,
                                    task_id=task, root_task_id=payer, spend_usd=0.125)
        before = ledger_rows(drive)
        [attempt] = [attempt for attempt in load_state(drive).attempts if attempt.paid]
        [held] = attempt.triad_raw_results
        assert attempt.review_record_id == review_id and held["operation_id"] == operation
        assert held["operation_state"] == "in_flight" and held["pending_invocation_id"] == f"invocation-{operation}"
        _usage(drive, "critic", access="readonly", harness="claude", observed=CLAUDE, run_id=run_id)
        calls = _observe(monkeypatch, {
            "summary": {"state": "succeeded", "effectiveAccess": "readonly", "spendUsd": 0.125,
                        "runDir": str(drive / "engine" / run_id / "critic")},
            "primaryOutput": {"text": shared.ANSWERS["t2"], "truncated": False},
        })
        # Fresh CLI context and the same drive, with no in-memory actor to bypass the cold collector.
        monkeypatch.setattr(review_custody, "_ACTIVE", {})
        code, recovered, report = run(access="readonly")
        assert (code, recovered["review_verdict"]["aggregate"]) == (0, "PASS"), report["review_execution"]
        assert recovered["review_verdict"]["record_id"] == review_id
        [seat] = review_ledger.load_record(drive, review_id)["rows"]
        refs = {ref["role"]: ref["ref"] for ref in seat["source_refs"]}
        assert seat["operation_id"] == operation and refs["observability_prompt"] == prompt_ref
        response_manifest, _, response_ref = read_call_payload(
            drive, task_id=task, call_id=f"{operation}_response")
        assert refs["observability_response"] == {**response_ref, "redaction": response_manifest["redaction"]}
        [receipt] = report["review_execution"]["receipts"]
        assert (receipt["dispatched"]["session_access"], receipt["observed"]["access"], receipt["observed"]["model"],
                receipt["observed"]["profile_id"], receipt["observed"]["delegated_run_id"]) == (
                    "readonly", "readonly", CLAUDE, PROFILE, run_id)
        assert not report["review_execution"]["mismatches"] and sends == [operation]
        assert calls == [("handshake",), ("get_run", run_id), ("close",)]
        assert ledger_rows(drive) == before and len([attempt for attempt in load_state(drive).attempts if attempt.paid]) == 1
        return
    if fault in {"archive_path", "archive_existing", "archive_sidecar"}:
        packet = out / "review-packet.zip"
        if fault == "archive_path":
            packet.mkdir(parents=True)  # fails the real publication rename
        else:
            assert run()[0] == 0
            if fault == "archive_sidecar":
                with zipfile.ZipFile(packet, "a") as archive:
                    archive.comment = b"previous packet"
                old_output = out / "full-output.txt"
                old_output.write_text("previous unique output", encoding="utf-8")
                sidecar = out / "review-evidence.json"
                sidecar.unlink()
                sidecar.mkdir()  # a real rename failure after writing the preceding sidecar
                (sidecar / "keep.txt").write_text("keep me", encoding="utf-8")
            else:
                def fail_zip(*_a, **_kw):
                    raise OSError("Archive device unavailable")

                monkeypatch.setattr(zipfile.ZipFile, "write", fail_zip)
            before = packet.read_bytes()
            capsys.readouterr()  # the previous attempt did print READY
        code, outcome, _report = run(expect_packet=False)
        assert (code, outcome["exit_code"], outcome["result"], outcome["review_verdict"]["aggregate"]) == (3, 3, "INCOMPLETE", "PASS")
        assert outcome["outcome"]["block_reason"] == "packet_write_failed" and len(sends) == 1
        console = capsys.readouterr().err
        assert "READY_FOR_INTEGRATION" not in console and "Shareable packet:" not in console
        assert "Review verdict: PASS" in console and "Could not publish the review packet" in console
        if fault == "archive_path":
            assert packet.is_dir() and not (out / "review-evidence.json").exists()
        else:
            assert packet.read_bytes() == before
            if fault == "archive_sidecar":
                assert "review-evidence.json" in console
                assert (sidecar / "keep.txt").read_text(encoding="utf-8") == "keep me"
                assert old_output.read_text(encoding="utf-8") == "previous unique output"
            else:
                assert "Archive device unavailable" in console
        return
    code, outcome, report = run()
    if fault != "none":
        assert (code, outcome["result"]) == (3, "INCOMPLETE"), report
        verdict, cause = outcome["review_verdict"], outcome["outcome"]
        console = capsys.readouterr().err
        if fault in {"settlement_write", "settlement_redacted"}:
            redacted = fault == "settlement_redacted"
            aggregate = "PASS" if redacted else "FAIL"
            assert len(sends) == 1 and cause["block_reason"] == "review_settlement_unwritten"
            assert verdict["aggregate"] == aggregate and verdict["source"] == "operation_result"
            assert verdict["durable"] is False and not verdict["available"]
            if not redacted:
                assert "Definite reviewer finding from this attempt" in json.dumps(verdict["critical_findings"])
            assert f"Review verdict: {aggregate}" in console and "not durably settled" in console
            [(_, _, operation)] = sends
            [attempt] = [attempt for attempt in load_state(drive).get_active_attempts() if attempt.paid]
            assert attempt.review_record_id == verdict["record_id"]
            assert [row["operation_id"] for row in attempt.triad_raw_results] == [operation]
            assert review_ledger.load_record(drive, attempt.review_record_id)["state"] == "pending"
            task = "multi_model_review"
            manifest, payload, ref = read_call_payload(drive, task_id=task, call_id=f"{operation}_response")
            if redacted:
                assert report["review_record"]["cost"]["usd"] == 0.125
                again_code, again, again_report = run()
                again_verdict = again["review_verdict"]
                assert (again_code, again["result"]) == (3, "INCOMPLETE"), again_report
                assert again["outcome"]["block_reason"] == "review_settlement_unwritten"
                assert again_verdict["record_id"] == verdict["record_id"]
                assert again_verdict["aggregate"] == aggregate
                assert again_verdict["source"] == "operation_result"
                assert again_verdict["durable"] is False and not again_verdict["available"]
                assert len(sends) == 1 and sends[0][2] == operation
                assert again_report["cost_report"]["reported_actor_cost_usd"] == 0.125
                assert again_report["review_record"]["cost"] == {"usd": 0.125, "unknown": True}
            # The paid producer holds the answer; removing the injected write fault must not buy it again.
            monkeypatch.setattr(review_change, "revise_record", revise)
            monkeypatch.setattr(review_ledger, "attach_tests_evidence", attach_tests)
            repeat_code, repeated, repeat_report = run()
            assert len(sends) == 1, "a failed final settlement bought a second physical review"
            recovered = repeated["review_verdict"]
            assert repeat_code == (0 if redacted else 1) and recovered["available"] and recovered["aggregate"] == aggregate, repeat_report
            assert recovered["record_id"] == verdict["record_id"]
            assert recovered["critical_findings"] == verdict["critical_findings"]
            [seat] = review_ledger.load_record(drive, recovered["record_id"])["rows"]
            assert seat["operation_id"] == operation
            assert next(row["ref"] for row in seat["source_refs"] if row["role"] == "observability_response") == {
                **ref, "redaction": manifest["redaction"]}
            if redacted:
                saved = payload["message"]["session_transcript"]
                assert saved == transcript.replace(marker, "***REDACTED***")
                assert {"path": "$.message.session_transcript", "rule": "secret_query_parameter"} in manifest["redaction"]["rules"]
                execution = repeat_report["review_execution"]
                assert not execution["mismatches"] and repeated["result"] == "READY_FOR_INTEGRATION"
                [shown] = execution["session_transcript_artifacts"]
                assert shown["source_redacted"] is True and shown["source_provenance_verified"] is False
                assert shown["chars"] == len(saved) and shown["sha256"] == hashlib.sha256(saved.encode()).hexdigest()
                assert repeat_report["cost_report"]["reported_actor_cost_usd"] == 0.125
                assert repeat_report["review_record"]["cost"]["usd"] == 0.125
                with zipfile.ZipFile(out / "review-packet.zip") as packet:
                    output = packet.read("full-output.txt").decode("utf-8")
                assert "Fixture?token=***REDACTED*** only" in output and marker not in output
            assert not load_state(drive).get_active_attempts()
        elif fault == "ledger_read":
            assert not unread and len(sends) == 1 and cause["block_reason"] == "review_record_unavailable"
            assert verdict["aggregate"] == "FAIL" and verdict["source"] == "operation_result"
            assert verdict["durable"] is True and not verdict["available"]
            assert "Definite reviewer finding from this attempt" in json.dumps(verdict["critical_findings"])
            assert review_ledger.load_record(drive, verdict["record_id"])["verdict"]["aggregate"] == "FAIL"
            assert "Review verdict: FAIL" in console and "ledger could not be reread" in console
        elif fault == "test_attachment":
            assert len(sends) == 1 and cause["block_reason"] == "tests_evidence_unavailable"
            assert cause["tests_evidence_gap"] == "tests_attachment_failed:OSError"
            assert verdict["available"] and verdict["aggregate"] == "PASS" and "Review verdict: PASS" in console
        else:
            assert not sends and cause["block_reason"] == "review_settings_unverified"
            assert not verdict["available"] and not report["review_execution"]["mismatches"]
        return
    assert (code, outcome["result"], outcome["review_verdict"]["aggregate"]) == (0, "READY_FOR_INTEGRATION", "PASS"), report
    [seat] = report["review_execution"]["receipts"]
    assert (seat["dispatched"]["subagent_id"], seat["identity"]["processing_preference"], seat["access_verification"],
            seat["model_verification"]) == ("critic", "standard", "private_checking_copy", "requested_window_unverified")
    assert "requested" not in seat and "processing_preference" not in seat["dispatched"]  # legacy START
    first = outcome["review_verdict"]["record_id"]
    assert report["cost_report"]["reported_actor_cost_usd"] == 0.125
    assert report["cost_report"]["reported_cost_slots"] == ["critic"]
    assert seat["observed"]["delegated_run_id"] == "run-0"
    assert first and report["review_record"]["record_id"] == first
    assert len(sends) == 1
    code, saved, repeat = run()
    assert code == 0 and saved["review_verdict"] == outcome["review_verdict"]
    assert repeat["cost_report"]["reported_actor_cost_usd"] == 0.125
    assert repeat["review_record"]["reused"] and repeat["review_execution"]["receipts"] == [seat] and len(sends) == 1

    # The wrapper receives a result for the original panel (as a rejoin can do after a Settings edit).
    # Only the operation's return is stubbed here, not its persisted prompt, answer, or custody.
    with monkeypatch.context() as m:
        original = review_change.review_result(review_ledger.load_record(drive, first), reused=True)
        m.setattr(runner, "run_review_change", lambda *_a, **_kw: original)
        code, shown, older = run(access="readonly")
        assert (code, shown["result"], shown["review_verdict"]) == (3, "INCOMPLETE", outcome["review_verdict"])
        [recorded] = older["review_execution"]["receipts"]
        assert recorded["configured"]["access"] == "readonly" and recorded["dispatched"]["session_access"] == "full"
        assert "dispatch_session_access_mismatch:pool:critic:readonly->full" in older["review_execution"]["mismatches"]
        assert len(sends) == 1

    # Historical thin ledger row: the recorded conclusion remains reusable, but no invented operation binding.
    def thin(record):
        record["rows"][0].pop("operation_id")
        return record

    review_ledger.revise_record(drive, first, thin)
    code, previous, report = run()
    assert (code, previous["result"], previous["review_verdict"]) == (3, "INCOMPLETE", outcome["review_verdict"])
    assert report["cost_report"]["reported_actor_cost_usd"] == 0.125
    assert report["review_record"]["reused"] and len(sends) == 1
    assert "writable_access_unproven:pool:critic:binding_absent" in report["review_execution"]["mismatches"]
    assert f"Review verdict: PASS (record {first}" in capsys.readouterr().err

    for count, changed in enumerate(({"access": "readonly"}, {"engine": "studio"}, {"goal": "another intent"}), 2):
        code, different, report = run(**changed)
        assert code == 0, report
        assert different["review_verdict"]["record_id"] != first and not report["review_record"]["reused"]
        assert len(sends) == count


@pytest.mark.parametrize("case", [
    "keys_file_plan", "named_pool_with_no_document", "whitespace_named", "pinned_named", "mirrored_named",
    "mirrored_literal", "mirrored_other_named", "operator_override",
    "pinned_disabled", "unpinned_disabled", "budget", "accounting", "archive", "settlement",
])
def test_api_contributor_rereads_the_plan_and_probes_only_a_new_wave(tmp_path, monkeypatch, case):
    """Real CLI, final plan check, paid-wave identity and collection; only physical provider I/O and test execution are faked."""
    import httpx

    from ouroboros import llm_probe, review_substrate, reviewer_window
    from ouroboros.llm import LLMClient
    from ouroboros.local_model_server import LOCAL_WIRE_MODEL
    from ouroboros.provider_models import ROUTE_CREDENTIAL_SETTING_KEYS
    from ouroboros.review_run_isolation import REVIEW_RUN_CAP_ENV
    from ouroboros.review_state import load_state
    from ouroboros.settings_integrity import PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV
    from ouroboros.tools import review_change, review_helpers, scope_window
    from ouroboros.usage_accounting import BudgetExceeded, UsageAccountingError

    fixture = shared.init_installed_body(tmp_path)
    repo, drive, out = Path(fixture["repo"]), tmp_path / "drive", tmp_path / "out"
    settings, keys = tmp_path / "settings.json", tmp_path / "keys.txt"
    key, backup = "fixture-primary-credential", "fixture-backup-credential"
    model = "openai/fixture-reviewer"
    route = "openrouter@default" if case == "pinned_named" else "openrouter"
    bare = case in {"mirrored_literal", "mirrored_other_named", "operator_override"}
    target = model if bare else f"{route}::{model}"
    document = {"OUROBOROS_SUBAGENTS": pool_roster(pool_seat("api", target, delivery="native", effort="high"))}
    unpinned = bare or case in {"named_pool_with_no_document", "whitespace_named", "mirrored_named", "unpinned_disabled"}
    disabled = case in {"pinned_disabled", "unpinned_disabled"}
    local_seat = case == "mirrored_other_named"
    local_main = unpinned or case in {"keys_file_plan", "pinned_named", "pinned_disabled"}
    if local_main:
        document.update(USE_LOCAL_MAIN=True, LOCAL_MODEL_SOURCE="owner/local.gguf", OUROBOROS_MODEL="owner-local")
    else:
        document["OPENROUTER_API_KEY"] = key
    if disabled:
        document["OUROBOROS_CONNECTIONS"] = [{"kind": "openrouter", "name": "default", "enabled": False}]
    settings.write_text(json.dumps(document), encoding="utf-8")
    primary = f"openrouter: {key}\n" if not local_main or case in {"keys_file_plan", "mirrored_literal"} else ""
    keys.write_text(primary + f"openrouter_backup: {backup}\n", encoding="utf-8")
    for name in sorted(ROUTE_CREDENTIAL_SETTING_KEYS | {PROJECTED_SETTINGS_ENV, PROJECTED_PROPOSALS_ENV, REVIEW_RUN_CAP_ENV}):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(settings))
    monkeypatch.setenv(SETTINGS_INTEGRITY_ENV, hashlib.sha256(settings.read_bytes()).hexdigest())
    if unpinned:  # no saved settings: only genuine environment inputs and the keys file govern
        settings.unlink()
        monkeypatch.delenv(SETTINGS_INTEGRITY_ENV)
        for name, value in document.items():
            monkeypatch.setenv(name, json.dumps(value) if isinstance(value, list) else "1" if value is True else value)
    if case == "whitespace_named":
        monkeypatch.setenv("OPENROUTER_API_KEY", " \t ")
    if case in {"mirrored_named", "mirrored_literal", "mirrored_other_named", "operator_override"}:
        variable = "OPENAI_API_KEY" if local_seat else "OPENROUTER_API_KEY"
        old = "fixture-stale-credential"
        previous = {}
        host_config.apply_settings_to_env({variable: old}, environ=previous)
        monkeypatch.setenv(variable, key if case == "operator_override" else old)
        monkeypatch.setenv(PROJECTED_SETTINGS_ENV, previous[PROJECTED_SETTINGS_ENV])
    monkeypatch.setenv("OUROBOROS_KEYS_FILE", str(keys))
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "max")
    monkeypatch.setenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", "0")
    monkeypatch.setattr(host_config, "SETTINGS_PATH", settings)
    monkeypatch.setattr(runner, "REPO", repo)
    monkeypatch.setattr(runner, "isolate_review_data", lambda **kw: shared.isolation_record(Path(kw["drive_root"])))
    monkeypatch.setattr(review_helpers, "_run_review_preflight_tests", shared.passing_test_runner)
    block_network_except_socketpair(monkeypatch, lambda *_a, **_kw: pytest.fail("unexpected network call"))

    def full_window(model_id, **kwargs):
        return reviewer_window.ReviewerWindow(window_tokens=reviewer_window.REVIEWER_FULL_WINDOW,
                                              model=model_id, use_local=kwargs.get("use_local"))

    monkeypatch.setattr(reviewer_window, "resolve_reviewer_window", full_window)
    monkeypatch.setattr(scope_window, "_resolve_reviewer_window", full_window)
    remaining = {key: 1 if case == "keys_file_plan" else 100, backup: 100}
    physical = []

    def read_balance(url, *, headers, **_kwargs):
        assert url == runner.PUBLIC_OPENROUTER_BASE_URL + "/key"
        token = headers["Authorization"].removeprefix("Bearer ")
        physical.append(("balance", token))
        return httpx.Response(200, json={"data": {"limit": 100, "limit_remaining": remaining[token]}})

    def probe(url, *, headers, json, **_kwargs):
        assert url == runner.PUBLIC_OPENROUTER_BASE_URL + "/chat/completions"
        assert json["max_tokens"] == 1 and json["model"] == model
        physical.append(("probe", headers["Authorization"].removeprefix("Bearer ")))
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "p"}}]})

    class TransportReached(Exception):
        pass

    receipt = {}

    def transport(_client, target, **_kwargs):
        assert target["provider"] == "openrouter" and target["connection"] == ""
        assert target["resolved_model"] == model and runner.is_public_openrouter_api(target["base_url"])
        physical.append(("review", target["api_key"]))
        receipt.update(provider=target["provider"], resolved_model=target["resolved_model"])
        raise TransportReached

    def local_transport(*_args, **_kwargs):
        physical.append(("local", LOCAL_WIRE_MODEL))
        receipt.update(provider="local", resolved_model=LOCAL_WIRE_MODEL)
        raise TransportReached

    def review(assignment, **_kwargs):
        slot = assignment.slot
        assert slot.use_local is local_seat, slot
        invoke_review_paid_stamp(assignment.dispatch_stamp)
        with pytest.raises(TransportReached):
            LLMClient().chat(model=slot.model, use_local=slot.use_local, no_proxy=True,
                             messages=[{"role": "user", "content": "fixture"}])
        return SimpleNamespace(raw_text=shared.ANSWERS["s1"], message={"content": shared.ANSWERS["s1"]}, usage={
            **receipt, "cost": 0.0 if local_seat else 0.125})

    monkeypatch.setattr(httpx, "get", read_balance)
    monkeypatch.setattr(httpx, "post", probe)
    monkeypatch.setattr(LLMClient, "_make_no_proxy_client", transport)
    monkeypatch.setattr(LLMClient, "_chat_local", local_transport)
    monkeypatch.setattr(review_substrate, "_execute_slot_attempt", review)
    if case in {"budget", "accounting"}:
        monkeypatch.setenv(REVIEW_RUN_CAP_ENV, "5")

        def refused_probe(*_args, **_kwargs):
            if case == "budget":
                raise BudgetExceeded("fixture: cap reached")
            raise UsageAccountingError("fixture: usage unavailable")

        monkeypatch.setattr(llm_probe, "accounted_one_shot", refused_probe)

    def run(head=fixture["head_sha"]):
        monkeypatch.setattr(runner.sys, "argv", ["run_external_review.py", "--contributor", "--base-ref=base",
            f"--head-ref={head}", f"--drive-root={drive}", f"--output={out}", "--run-cap-usd=5"])
        code = runner.main()
        return code, json.loads((out / "outcome.json").read_text(encoding="utf-8"))

    packet = out / "review-packet.zip"
    with monkeypatch.context() as m:
        if case == "archive":
            packet.mkdir(parents=True)  # the archive cannot replace a directory
        elif case == "settlement":
            def busy(*_a, **_kw):
                raise OSError("fixture: the final ledger revision could not be written")

            m.setattr(review_change, "revise_record", busy)
        code, first = run()
    if disabled or case in {"budget", "accounting"}:
        reason = {"budget": "review_probe_budget_exhausted", "accounting": "review_probe_accounting_failed"}.get(
            case, "connection_unavailable")
        assert (code, first["result"], first["outcome"]["block_reason"]) == (3, "INCOMPLETE", reason), first
        assert not first["review_verdict"]["available"]
        assert physical == ([] if disabled else [("balance", key)])
        assert not load_state(drive).get_active_attempts()
        with zipfile.ZipFile(packet) as archive:
            execution = json.loads(archive.read("review-evidence.json"))["review_execution"]
        assert execution["receipts"] == execution["mismatches"] == []
        return
    if local_main:
        assert (code, first["result"], first["review_verdict"]["aggregate"]) == (0, "READY_FOR_INTEGRATION", "PASS"), first
        with zipfile.ZipFile(packet) as archive:
            execution = json.loads(archive.read("review-evidence.json"))["review_execution"]
        assert execution["mismatches"] == execution["telemetry_limitations"] == []
        prefix = [("balance", key)] if case == "keys_file_plan" else []
        selected = key if case in {"mirrored_literal", "operator_override"} else backup
        assert physical == ([("local", LOCAL_WIRE_MODEL)] if local_seat else
                            [*prefix, ("balance", selected), ("probe", selected), ("review", selected)])
        return

    reason = "packet_write_failed" if case == "archive" else "review_settlement_unwritten"
    assert (code, first["outcome"]["block_reason"], first["review_verdict"]["aggregate"]) == (3, reason, "PASS"), first
    assert physical == [("balance", key), ("probe", key), ("review", key)]
    if case == "archive":
        packet.rmdir()
    else:
        assert len([attempt for attempt in load_state(drive).get_active_attempts() if attempt.paid]) == 1
    remaining[key] = 1  # the fixed key no longer passes, but the unrelated backup could pay
    code, resumed = run()
    assert (code, resumed["result"], resumed["review_verdict"]["aggregate"]) == (0, "READY_FOR_INTEGRATION", "PASS"), resumed
    assert resumed["review_verdict"]["record_id"] == first["review_verdict"]["record_id"]
    with zipfile.ZipFile(packet) as archive:
        evidence = json.loads(archive.read("review-evidence.json"))
    if case == "archive":
        assert evidence["review_record"]["reused"]
    assert physical == [("balance", key), ("probe", key), ("review", key)]
    assert not load_state(drive).get_active_attempts()

    # Same drive and even the same tree/diff, but a different proposed commit is not a readback.
    foreign = shared.git(repo, "commit-tree", fixture["head_tree_sha"], "-p", fixture["base_sha"], "-m", "different head")
    code, refused = run(foreign)
    assert (code, refused["outcome"]["block_reason"]) == (3, "review_key_preflight_failed"), refused
    assert not refused["review_verdict"]["available"] and not load_state(drive).get_active_attempts()
    assert physical == [("balance", key), ("probe", key), ("review", key), ("balance", key)]
