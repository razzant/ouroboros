"""Prepared intent survives crashes without an automatic second execution."""

import json
from types import SimpleNamespace

import pytest

from ouroboros.promotion_intent import prepare_promotion_intent, claim_promotion_intent, reconcile_promotion_intents
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.tools.control_events import send_act
from tests.test_startup_terminal_files import roots  # noqa: F401


def event():
    return {"type": "promote_chat_to_task", "task_id": "new", "routing_token": "stable-token",
            "objective": "Separate work", "title": "Separate", "project_id": "", "source_text": "owner words",
            "source_ref": {"chat_id": 1, "client_message_id": "original"}, "attachment_uploads": [{"ref": "upload"}],
            "owner_source": "row:1@2024-04-08T13:45:00+00:00#0123456789ab"}


def test_complete_intent_precedes_emit(tmp_path, monkeypatch):
    evt = event()
    emitted = []
    def emit(ctx, actual):
        stored = load_task_result(tmp_path, "new", strict=True)
        assert stored["promotion_intent"] == evt
        assert stored["promotion_admission"]["routing_token"] == evt["routing_token"]
        emitted.append(actual)
        return "deferred"
    monkeypatch.setattr("ouroboros.tools.control_events._emit_control_event", emit)
    ctx = SimpleNamespace(drive_root=tmp_path, unconfirmed_routing_acts=[])
    assert send_act(ctx, evt) == {"status": "queued"}
    assert emitted == [evt] and ctx.unconfirmed_routing_acts[0]["target"] == "new"


def test_failed_write_prevents_emission(tmp_path, monkeypatch):
    monkeypatch.setattr("ouroboros.promotion_intent.write_task_result",
                        lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full")))
    ctx = SimpleNamespace(drive_root=tmp_path, pending_events=[])
    receipt = send_act(ctx, event())
    assert (receipt["status"], receipt["reason"]) == ("rejected", "intent_persist_failed") and "disk full" in receipt["detail"]
    assert ctx.pending_events == []


@pytest.mark.parametrize("phase", ["prepared", "possible", "admitted"])
def test_boot_distinguishes_proof_and_never_enqueues(tmp_path, phase):
    evt = event()
    prepare_promotion_intent(tmp_path, evt)
    if phase != "prepared":
        claim_promotion_intent(tmp_path, evt)
    if phase == "possible":
        write_task_result(tmp_path, "new", "requested", admitted_dispatch="possible")
    if phase == "admitted":
        write_task_result(tmp_path, "new", "scheduled", promotion_admission={
            "status": "scheduled", "routing_token": "stable-token"})
    report = reconcile_promotion_intents(tmp_path, protected=set())
    stored = load_task_result(tmp_path, "new", strict=True)
    assert stored["promotion_intent"] == evt
    if phase == "prepared":
        from ouroboros.promotion_intent import promotion_intent_notice

        assert report["not_started"] == ["new"]
        assert stored["promotion_admission"]["status"] == "not_started"
        assert stored["promotion_admission"]["retry_available"] is True
        assert "Retry explicitly" in stored["result"]
        # The explicit retry names the owner message the start answered, as the first call did.
        assert '"owner_source": "row:1@2024-04-08T13:45:00+00:00#0123456789ab"' in promotion_intent_notice("new", stored)
    elif phase == "admitted":
        assert stored["status"] == "scheduled" and report == {"not_started": [], "held": []}
    else:
        assert report["held"] == ["new"] and stored["status"] == "requested"
        assert stored["promotion_admission"]["retry_available"] is False


def test_live_or_saved_custody_is_preserved(tmp_path):
    prepare_promotion_intent(tmp_path, event())
    assert reconcile_promotion_intents(tmp_path, protected={"new"}) == {"not_started": [], "held": []}
    assert load_task_result(tmp_path, "new")["promotion_admission"]["phase"] == "prepared"


@pytest.mark.parametrize("error", ["malformed", "store_busy"])
def test_boot_holds_an_unreadable_binding_without_blocking_another_start(tmp_path, monkeypatch, error):
    from ouroboros import obligations, projects_registry
    from ouroboros.gateway.routing_decision import PICKER_DEBT
    from ouroboros.promotion_intent import promotion_intent_notice
    from ouroboros.store import StoreBusy

    damaged = {**event(), "project_id": "provisional", "project_name": "Garden",
               "objective_author": {"kind": "task", "task_id": "sender"}}
    prepare_promotion_intent(tmp_path, damaged)
    claim_promotion_intent(tmp_path, damaged)
    write_task_result(tmp_path, "new", "requested", project_id="provisional")  # older projection
    prepared = {**event(), "task_id": "pending-picker", "routing_token": "picker-token"}
    prepare_promotion_intent(tmp_path, prepared, claim_id="picker-claim")
    calls = []

    def unreadable(root, tid, *, strict):
        calls.append((root, tid, strict))
        raise (ValueError if error == "malformed" else StoreBusy)("broken binding")

    monkeypatch.setattr(projects_registry, "project_binding_for_task", unreadable)
    assert reconcile_promotion_intents(tmp_path, protected=set(), debt=PICKER_DEBT) == {
        "not_started": ["pending-picker"], "held": ["new"]}
    assert calls == [(tmp_path, "new", True)]
    held = load_task_result(tmp_path, "new", strict=True)
    receipt = held["promotion_admission"]
    assert held["promotion_intent"] == damaged and held["status"] == "requested" and not held["project_id"]
    assert (receipt["status"], receipt["reason"], receipt["retry_available"]) == (
        "unconfirmed", "project_binding_read_failed", False)
    assert "broken binding" in receipt["detail"] and "could not be read" in promotion_intent_notice("new", held)
    letter = obligations.members(tmp_path, obligations.SENT_NOTES)["stable-token"]["letter"]
    assert "broken binding" in letter and "provisional" not in letter
    assert obligations.members(tmp_path, PICKER_DEBT) == {"pending-picker": {"claim_id": "picker-claim"}}


@pytest.mark.parametrize("claimed", [False, True])
def test_startup_recovers_intent_only_after_worker_custody_proof(roots, monkeypatch, claimed):  # noqa: F811
    from ouroboros import server_maintenance
    from ouroboros.startup_migrations import prepare_startup_state
    from ouroboros.tools.control_task_results import _get_task_result
    from supervisor import queue

    root, repo = roots
    prepare_startup_state(root)
    evt = event()
    prepare_promotion_intent(root, evt)
    if claimed:
        claim_promotion_intent(root, evt)
    monkeypatch.setattr(queue, "enqueue_task", lambda *a, **k: pytest.fail("boot must not enqueue new work"))
    unknown = server_maintenance._run_startup_task_recovery(root, repo, skip_live_data=False)
    assert unknown["errors"] == ["prior_worker_ownership_unconfirmed"] and "prior_workers_ended" not in unknown
    assert load_task_result(root, "new")["promotion_admission"]["status"] == "emitted"
    report = server_maintenance._run_startup_task_recovery(root, repo, skip_live_data=False, prior_worker_pids={})
    assert report["errors"] == [] and report["prior_workers_ended"] is True, "the PID check passed: said positively"
    stored = load_task_result(root, "new")
    assert stored["promotion_admission"]["status"] == ("unconfirmed" if claimed else "not_started")
    result = _get_task_result(SimpleNamespace(drive_root=root, budget_drive_root=root), "new")
    assert ("held for reconciliation" if claimed else "explicit retry is available: start_task(") in result
    assert queue.PENDING == [] and queue.RUNNING == {}


@pytest.mark.parametrize("selected", ["by_name", "by_id", "older"])
def test_the_explicit_retry_names_the_room_as_the_start_chose_it(tmp_path, monkeypatch, selected):
    """A start by name repeats the name alone, one by id keeps its exact room. An older record saved both and never
    said which chose the room: its retry says so and names neither. No binding decides a start that never began."""
    from ouroboros import store_bindings
    from ouroboros.promotion_intent import promotion_intent_notice
    from ouroboros.store import StoreBusy

    def busy(*_args, **_kwargs):
        raise StoreBusy("reading the bindings")

    chosen = {} if selected == "older" else {"project_by_name": selected == "by_name"}
    prepare_promotion_intent(tmp_path, {**event(), "project_id": "garden", "project_name": "Garden", **chosen})
    if selected == "older":
        write_task_result(tmp_path, "new", "requested", project_id="garden")  # as older versions saved it
    else:
        assert not load_task_result(tmp_path, "new", strict=True).get("project_id")
    with monkeypatch.context() as unreadable:
        for reader in ("task_row", "_read", "_current"):
            unreadable.setattr(store_bindings, reader, busy)
        assert reconcile_promotion_intents(tmp_path, protected=set()) == {"not_started": ["new"], "held": []}
    stored = load_task_result(tmp_path, "new", strict=True)
    assert not stored.get("project_id") and stored["promotion_intent"]["project_id"] == "garden"
    notice = promotion_intent_notice("new", stored)
    said, _, call = notice.partition("start_task(")
    call = json.loads(call.partition("). Nothing restarts")[0])
    assert {key: call[key] for key in ("project_id", "project_name") if key in call} == {
        "by_name": {"project_name": "Garden"}, "by_id": {"project_id": "garden", "project_name": "Garden"}, "older": {},
    }[selected]
    assert all(word in said for word in ('project_name="Garden"', 'project_id="garden"')) is (selected == "older")


@pytest.mark.parametrize("asked", [
    {"project_id": "garden", "project_name": "Garden", "project_by_name": True},
    {"project_id": "", "project_name": "", "source": "/orchard/garden"},
], ids=["by_name", "source_only"])
def test_recovery_of_an_uncertain_start_keeps_its_real_binding(tmp_path, asked):
    """A start by its source alone saved no room: the one it was bound to before the crash is its binding's."""
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.promotion_intent import promotion_intent_notice

    evt = {**event(), **asked}
    prepare_promotion_intent(tmp_path, evt)
    claim_promotion_intent(tmp_path, evt)
    room = create_project(tmp_path, "garden", name="Garden")
    bind_task_to_project(tmp_path, "new", "garden", room["chat_id"], origin={"absent": "system"})
    assert reconcile_promotion_intents(tmp_path, protected=set()) == {"not_started": [], "held": ["new"]}
    stored = load_task_result(tmp_path, "new", strict=True)
    assert stored["project_id"] == "garden" and not stored["promotion_admission"]["retry_available"]
    notice = promotion_intent_notice("new", stored)
    assert "held for reconciliation" in notice and "start_task(" not in notice


def test_the_explicit_retry_keeps_a_declaration_of_own_work(tmp_path):
    """A start declared the mind's own (``mine``) is retried as its own; an undeclared one names no ``mine``."""
    from ouroboros.promotion_intent import promotion_intent_notice

    for declared in (True, False):
        evt = {**event(), "task_id": f"new-{declared}", **({"own_declared": True, "initiator": "consciousness"}
                                                           if declared else {})}
        prepare_promotion_intent(tmp_path, evt)
        reconcile_promotion_intents(tmp_path, protected=set())
        notice = promotion_intent_notice(evt["task_id"], load_task_result(tmp_path, evt["task_id"], strict=True))
        assert ('"mine": true' in notice) is declared, notice
