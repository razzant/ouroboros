"""A never-started Continue may name its predecessor's exact unbound read-only start (owner, 24 Nov).

Real custody rows (``delegate_custody``), the real Continue admission, the real owner Resume door over HTTP (both
of its held-Continue seams: the writer hold and the owner Pause's fence), the real census and the real recovered
start binding run here; no engine, model or network is involved and every identity is fictional. The episode ends
as a real owner Restart records it (``_stop_record``). The choice is offered only when the whole predecessor
census is such starts and custody proves each inherited grant read-only, back to the first run. Only a Resume
addressed alone (the owner's, or one ``resume_task`` naming it) can take the choice, never a list or Panic row.
It is recorded for that successor and its current stop only; retries of the old request only look it up
(its handshake never becomes an admitting receipt), and the start becomes the successor's own custody. Its own
Continue inherits no decision: only that Continue's own addressed Resume, through the verified chain, names the start
again. The first proof of the old run's activity holds each successor that named it again under its launch lock (an
answered one while its tree still runs), never waits for that lock, and leaves the proof owed when it cannot read them.
Once that successor has worked, a Quit's saved work returns on its own addressed Resume past exactly the start it
chose, proven again from custody, with nothing offered, recorded or sent again (owner, 30 Nov); anything else stays.
"""
from __future__ import annotations

import contextlib
import json
from urllib.parse import quote

import pytest

from ouroboros import delegate_custody as dc
from tests._budget_pause_exact_helpers import _install_queue, _loop_ctx
from tests._owner_continue_helpers import NONCE, _running_predecessor
from tests._owner_pause_ended_helpers import _resume, _tick

PRED = "pred-1"  # the interrupted episode, ended by a real owner Restart (``_stop_record``)
LOST = "inv-lost"  # its helper's continuation request whose reply was never confirmed
HEAD = "run-head"  # the finished read-only run that request continues
STORE = "store-fictional"
BODY = {"prompt": "Keep reading the code.", "instructions": "Read only; report findings.",
        "authPreference": "subscription", "mode": "ask", "scope": {"kind": "project", "root": "/fictional/checkout"},
        "harnesses": ["codex"], "primaryHarness": "codex", "access": "readonly"}
CREDIT_FIELD = {"creditApproval": {"client": "ouroboros-" + "a" * 32, "revisions": ["fictional-revision"]}}


def _stop_record(task_id, source="owner_restart", **extra):
    """What a settled cancel records on the work a stop ended, from its own producers: the cancel intent the stop mints
    (a real owner Restart's: ``server_restart`` calls ``request_cancel(source="owner_restart", requested_by="owner")``,
    its id included) as ``cancel_publication._intent_outcome_fields`` keeps it."""
    from supervisor.cancel_publication import _intent_outcome_fields

    return _intent_outcome_fields({"request_id": "ci_0a1b2c3d4e5f", "task_id": task_id, "state": "requested",
                                   "reason": "Owner restart", "source": source, "requested_by": "owner",
                                   "requested_at": "2026-11-20T09:00:00+00:00", "generation": 0, "scope": "single",
                                   **extra})


def _head(root, *, access="readonly", tree=PRED, store=STORE, execution=None, body=None):
    """The run the lost request continues: requested and bound with ``access`` (and its own ``execution`` group, when
    it sent one) in ``tree``'s custody, then settled."""
    if tree != PRED:
        _running_predecessor(root, tree)  # another task's own tree, with its own billing authority
    request = {**BODY, "access": access, **({"execution": execution} if execution else {}), **(body or {})}
    route = request["primaryHarness"]
    assert dc.record_start_requested(
        root, task_id=tree, root_task_id=tree, invocation_id="inv-head", idempotency_key="inv-head",
        request=request, route=route,
        project_id="", project_owned=False,
        daemon_store_id=store, store_identity_unproven=False, effective_access=access, execution_mode="ask")
    assert dc.record_started(root, dc.RunCustody(
        run_id=HEAD, task_id=tree, root_task_id=tree, invocation_id="inv-head", route_id=route, model=request.get("model", "m"),
        ledger_root=str(root), daemon_store_id=store), shape={"access": access, "mode": "ask", "isolation": "",
                                                             "delegated": False})
    assert dc.emit(root, dc.SETTLED, {"run_id": HEAD, "task_id": tree, "route": route, "model": request.get("model", "m"),
                                      "state": "succeeded"})


def _lost(root, *, starter=PRED, body=None, drop=(), **facts):
    """The pending continuation request as the incident recorded it: hash-addressed body plus the host's own facts,
    with no admitting-store receipt (``daemon_store_id`` empty, unproven), only the store its handshake saw."""
    request = {**BODY, "continueFrom": HEAD, **(body or {})}
    for key in drop:
        request.pop(key, None)
    fields = {"daemon_store_id": "", "handshake_store_id": STORE, "store_identity_unproven": True,
              "continuation_of": HEAD, "effective_access": "readonly", "execution_mode": "ask", **facts}
    assert dc.record_start_requested(
        root, task_id=starter, root_task_id=starter, invocation_id=LOST, idempotency_key=LOST, request=request,
        route=request.get("primaryHarness", "codex"), project_id="", project_owned=False,
        **{k: v for k, v in fields.items() if v is not None})


def _held_continue(root, monkeypatch, *, head=None, lost=None, before=None):
    """The incident's shape: the episode made one unconfirmed read-only start (``before``: what else it did meanwhile),
    a real owner Restart cut it (``_stop_record``), and its Continue waits for that start."""
    from ouroboros.task_results import STATUS_CANCELLED, write_task_result
    from supervisor import budget_resume
    from supervisor.continuation_admission import admit_continuation

    queue, state, workers = _install_queue(root, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    # The work's money authority has its own case below (``test_the_choice_meets_the_grants_money_refusal``).
    monkeypatch.setattr(budget_resume, "_root_money_refusal", lambda *_a, **_k: None)
    _running_predecessor(root, PRED)
    _head(root, **(head or {}))
    _lost(root, **(lost or {}))
    if before is not None:
        before(root)
    write_task_result(root, PRED, STATUS_CANCELLED, result="interrupted", **_stop_record(PRED))
    dc._CUSTODY.clear()
    ack = admit_continuation(PRED, action_nonce=NONCE)
    assert ack["ok"] and ack["held"], ack
    return queue, workers, ack["successor_task_id"]


def _decisions(root):
    return dc.invocation_record(root, LOST).get("resume_decisions") or {}


def _rows(root, kind):
    return [row for row in dc.custody_rows(root) if row["type"] == kind and row.get("invocation_id") == LOST]


def _own_earlier_choice(root):
    """The episode's own earlier lookup-only decision about the same start (resuming the episode itself), taken before
    the Restart cut it: no choice is recorded over a root a recorded stop ended (``still_pending``)."""
    from ouroboros.delegate_resume import _record, address

    start = address({"task_id": PRED, "root_task_id": PRED, "invocation_id": LOST})
    assert _record(root, start, PRED, {"actor": "owner"}, "earlier choice", choice_id=start["choice_id"] + f"/{PRED}//")


def _strict_cursor_body():
    return {"harnesses": ["cursor"], "primaryHarness": "cursor", "model": "context/1m/gemini-4-neon-xhigh",
            "effort": "xhigh", "strictModel": True}


@pytest.mark.parametrize("head_body,lost_body", [
    (None, None),
    (None, CREDIT_FIELD),
    (_strict_cursor_body(), _strict_cursor_body()),
    (_strict_cursor_body(), {"harnesses": ["cursor"], "primaryHarness": "cursor", "models": {}, "strictModel": False}),
], ids=["subscription", "credit-approval", "strict-cursor", "engine-default-after-strict"])
def test_the_successor_names_the_proven_read_only_start_once_and_carries_it(tmp_path, monkeypatch, head_body, lost_body):
    from ouroboros.delegate_resume import LOOKUP_ONLY, StartHeld, _admit_start
    from ouroboros.task_results import load_task_result
    from ouroboros.work_stop import hold_fact
    from supervisor.continuation_admission import CONTINUE_PURPOSE, conflicting_writers

    queue, workers, successor = _held_continue(tmp_path, monkeypatch, before=_own_earlier_choice,
                                               head={"body": head_body}, lost={"body": lost_body})
    refusal = _resume("owner", selected=successor)
    assert refusal["error"] == "predecessor_writers_unsettled" and "action" not in refusal, refusal
    choice, = refusal["acceptable_unknown"]
    assert choice.startswith(f"delegate_start:{PRED}/{PRED}/{LOST}/{quote(successor, safe='')}///hold"), choice
    blocker, = refusal["blockers"]
    assert blocker["read_only"] is True and blocker["choice_id"] == choice
    assert set(_decisions(tmp_path)) == {PRED}, "the episode's own earlier decision grants its successor nothing"

    ok = _resume("owner", [choice], selected=successor)
    assert ok["ok"] and ok["selection"] == "budget_hold_released", ok
    risk, = ok["accepted_start_risks"]
    assert (risk["successor_of"], risk["resuming_task_id"], risk["creation"]) == (PRED, successor, "lookup_only")
    assert risk["spend"] == "unknown"
    row = next(item for item in workers.PENDING if item["id"] == successor)
    assert hold_fact(row) is None, "released from its writer hold"
    assert set(_decisions(tmp_path)) == {PRED, successor} and len(_rows(tmp_path, dc.START_RISK_ACCEPTED)) == 2
    stored = load_task_result(tmp_path, successor)
    assert stored["accepted_predecessor_starts"] == {LOST: {"root_task_id": PRED, "task_id": PRED, "invocation_id": LOST}}
    notice, = [note for key, note in stored["pause_notices"].items() if key.endswith(choice)]
    from ouroboros.pause_notices import notice_text
    assert "earlier request was read-only" in notice_text(notice) and "changing files" not in notice_text(notice)
    with pytest.raises(StartHeld) as held:
        with _admit_start(tmp_path, PRED, LOST):
            pytest.fail("the old request is never sent again")
    assert held.value.args[0] == LOOKUP_ONLY
    from ouroboros.delegate_pending import replay_store_unproven
    record = dc.invocation_record(tmp_path, LOST)
    assert (record["state"], record["daemon_store_id"], record["handshake_store_id"], record["store_identity_unproven"]) \
        == ("pending", "", STORE, True), "the handshake stays a handshake: no admitting receipt was minted"
    assert replay_store_unproven(record, STORE), "an unproven admission is still never replayed"
    assert not any(key in risk for key in ("daemon_store_id", "handshake_store_id")), risk
    # While the old start stays unknown it is this successor's own accepted custody; its own Continue inherits nothing.
    own = conflicting_writers(queue, successor, drive_root=tmp_path)
    assert not any(b.get("invocation_id") == LOST for b in own), own
    later = conflicting_writers(queue, successor, drive_root=tmp_path, purpose=CONTINUE_PURPOSE)
    assert any(b.get("invocation_id") == LOST and b["stop_outcome"] == "pending_invocation_unbound" for b in later)


def test_the_waiting_continue_offers_resume_as_a_check_and_only_the_confirmed_press_records_the_choice(
        tmp_path, monkeypatch):
    """The real census and work projection of the held Continue offer its addressed Resume, because the wait records
    only this unconfirmed start; the real door then answers that press with the choice. The choice records nothing
    until it comes back with a reason, so a press the owner cancels leaves no decision and the next one asks again."""
    from ouroboros.work_stop import hold_fact
    from tests.test_resume_attempt_history import _work

    _queue, workers, successor = _held_continue(tmp_path, monkeypatch)
    work = _work(tmp_path, successor)
    assert (work["activity"], work["because"][0]["code"]) == ("waiting", "earlier_work_unconfirmed")
    assert {"action": "resume", "target": successor} in work["controls"]
    assert not any(control["action"] == "pause" for control in work["controls"]), "a wait is never Paused from here"

    asked = _resume("owner", selected=successor)  # the press: the door counts afresh and offers the choice
    choice, = asked["acceptable_unknown"]
    assert asked["blockers"][0]["read_only"] is True and asked["blockers"][0]["choice_id"] == choice
    assert not _decisions(tmp_path) and not _rows(tmp_path, dc.START_RISK_ACCEPTED), "asking records nothing"
    assert _resume("owner", selected=successor)["acceptable_unknown"] == [choice], "a cancelled press asks again"
    assert not _decisions(tmp_path)

    ok = _resume("owner", [choice], selected=successor)  # Resume anyway: the owner's reason travels with the id
    assert ok["ok"] and ok["selection"] == "budget_hold_released", ok
    assert set(_decisions(tmp_path)) == {successor}
    assert hold_fact(next(item for item in workers.PENDING if item["id"] == successor)) is None


def _unconfirmed(tails):
    """The ids a work's or a roster row's tails name as runs nobody can confirm."""
    return [run for tail in tails or () if tail["state"] == "unknown" for run in tail["ids"]]


def _stop(task_id):
    """The owner's cascade Stop through the real door, as a work row sends it."""
    from ouroboros.gateway.router import collect_routes
    from starlette.applications import Starlette
    from starlette.testclient import TestClient
    from supervisor import queue

    with TestClient(Starlette(routes=collect_routes(data_dir=queue.DRIVE_ROOT))) as client:
        return client.post(f"/api/tasks/{task_id}/cancel", json={"cascade": True})


def test_a_listed_continue_says_the_start_it_carries_and_an_ended_one_lists_nothing(tmp_path, monkeypatch):
    """The released Continue's work is listed for its own queue row, so it says the start its Resume accepted: the
    fact the Stop confirmation reads and one unconfirmed tail (the start's own tree and the Continue both carry it).
    The start adds no Stop target, and the Continue's own Stop works. Once that Continue ended too, the start lists
    nothing in Activity or the roster, and no tree takes a Stop for it."""
    from ouroboros.live_works import live_works_present
    from tests._owner_pause_ended_helpers import _snapshot

    queue, _workers, successor = _held_continue(tmp_path, monkeypatch)
    choice, = _resume("owner", selected=successor)["acceptable_unknown"]
    assert _resume("owner", [choice], selected=successor)["ok"]
    [work] = _snapshot(tmp_path)[1]["works"]
    assert (work["work_id"], work["episode"]["task_id"], work.get("unbound_start")) == (PRED, successor, True), work
    assert _unconfirmed(work["tails"]) == [LOST], "two trees of the work carry the start: it is said once"
    assert {control["target"] for control in work["controls"] if control["action"] in {"stop", "stop_earlier"}} == {
        successor}, "an accepted start is no Stop target: the earlier tree takes none for it"

    assert _stop(successor).status_code == 200
    _census, ended = _snapshot(tmp_path)
    assert (ended["works"], ended["works_complete"], ended["works_gaps"]) == ([], True, [])
    assert queue.persist_queue_snapshot(reason="the roster reads the queue snapshot")
    roster = live_works_present(tmp_path)
    assert (roster["works"], roster.get("other_live_work"), roster["incomplete"]) == ([], None, False), roster
    assert [_stop(task_id).status_code for task_id in (PRED, successor)] == [404, 404]


def test_a_held_continue_says_the_start_its_predecessor_accepted_for_itself(tmp_path, monkeypatch):
    """A Continue still held, with no choice of its own, over a start its predecessor accepted for itself: the start
    sits on the earlier tree alone, and the listed work says it."""
    from tests._owner_pause_ended_helpers import _snapshot

    _queue, _workers, successor = _held_continue(tmp_path, monkeypatch, before=_own_earlier_choice)
    [work] = _snapshot(tmp_path)[1]["works"]
    assert (work["episode"]["task_id"], work["activity"], work.get("unbound_start")) == (successor, "waiting", True), work
    assert _unconfirmed(work["tails"]) == [LOST]
    assert {control["target"] for control in work["controls"] if control["action"] == "stop"} == {successor}


def test_the_roster_says_the_carried_start_on_the_waiting_continue_never_on_its_ended_predecessor(tmp_path, monkeypatch):
    """The mind's roster reads the same custody: the Continue that accepted the start and still waits names it in
    its own row's tails, and the ended predecessor draws no row for it."""
    from ouroboros.live_works import live_works_present

    queue, _workers, successor = _held_continue(tmp_path, monkeypatch)
    choice, = _resume("owner", selected=successor)["acceptable_unknown"]
    publish, failures = queue.publish_queue_snapshot, iter([True])
    with monkeypatch.context() as torn:  # the choice is recorded, its release fails: the Continue still waits
        torn.setattr(queue, "publish_queue_snapshot",
                     lambda *a, **k: False if next(failures, False) else publish(*a, **k))
        assert _resume("owner", [choice], selected=successor).get("error") == "snapshot_not_persisted"
    assert set(_decisions(tmp_path)) == {successor}
    assert queue.persist_queue_snapshot(reason="the roster reads the queue snapshot")
    roster = live_works_present(tmp_path)
    [row] = roster["works"]
    assert row["task_id"] == successor and row["waiting"], row
    assert _unconfirmed(row.get("tails")) == [LOST], row
    assert "other_live_work" not in roster, roster


def _snapshot_without_pred(root, monkeypatch, bindings=None):
    """The works projection of one pass on which the first episode's own record cannot be read (a busy store)."""
    from ouroboros import task_results
    from ouroboros.gateway import work_projection
    from ouroboros.gateway.state import _chat_activities_snapshot_safe

    raw, owners = {}, []
    _chat_activities_snapshot_safe(root, bindings, work_facts=raw, decision_owners=owners)
    work_projection._RESULTS.clear()
    real = task_results.load_task_result

    def refused(drive, task_id, *args, **kwargs):
        if str(task_id) == PRED:
            raise RuntimeError("store busy")
        return real(drive, task_id, *args, **kwargs)

    monkeypatch.setattr("ouroboros.task_results.load_task_result", refused)
    return work_projection.works_snapshot(root, owners, raw, bindings=bindings)


@pytest.mark.parametrize("ended,in_project", [
    pytest.param(False, False, id="live_continue"), pytest.param(True, False, id="ended_continue_with_its_own_run"),
    pytest.param(False, True, id="live_continue_in_a_project"),
    pytest.param(True, True, id="ended_continue_with_its_own_run_in_a_project")])
def test_the_start_tree_that_is_the_works_own_id_attaches_without_reading_it(
        tmp_path, monkeypatch, ended, in_project):
    """The work of a released Continue is keyed by its first episode, the start's tree: that tree is the work, so an
    unreadable record of it neither defers the work nor leaves an unnamed incompleteness. Ended, the Continue's own
    open run still lists the work under the first episode's id, with the Stop on the Continue's tree.

    Only in Main is the record needed to prove conversion. A Project needs no such proof."""
    from ouroboros.task_results import STATUS_FAILED, write_task_result

    _queue, workers, successor = _held_continue(tmp_path, monkeypatch)
    choice, = _resume("owner", selected=successor)["acceptable_unknown"]
    assert _resume("owner", [choice], selected=successor)["ok"]
    if ended:  # its own run survives the provider failure that ended it
        assert dc.record_started(tmp_path, dc.RunCustody(run_id="run-own", task_id=successor, root_task_id=successor,
                                                         route_id="codex", model="m", ledger_root=str(tmp_path)))
        workers.PENDING[:] = [row for row in workers.PENDING if row["id"] != successor]
        write_task_result(tmp_path, successor, STATUS_FAILED, result="provider failure")
    bindings = None
    if in_project:  # the census's task-to-Project map, as the real binding of this Continue writes it
        from ouroboros import projects_registry

        project = projects_registry.create_project(tmp_path, "held-continue", name="Held Continue", origin="owner_ui")
        projects_registry.bind_task_to_project(tmp_path, successor, project["id"], origin={"absent": "system"})
        bindings = projects_registry.all_task_project_bindings(tmp_path)
        assert (bindings.get(successor) or {}).get("project_id") == project["id"]
    snapshot = _snapshot_without_pred(tmp_path, monkeypatch, bindings)
    [work] = snapshot["works"]
    assert (work["work_id"], work.get("unbound_start"), work["confirmed"]) == (PRED, True, True), work
    assert LOST in _unconfirmed(work["tails"]), work["tails"]
    assert {control["target"] for control in work["controls"] if control["action"] in {"stop", "stop_earlier"}} == {
        successor}, work["controls"]
    assert work["convertible_to_project"] is False and not work.get("gaps"), work
    if in_project:
        assert work["project_id"] == project["id"]
        assert (snapshot["works_complete"], snapshot["works_gaps"]) == (True, []), snapshot["works_gaps"]
    else:
        assert (snapshot["works_complete"], snapshot["works_gaps"]) == (
            False, [{"reason": "conversion_rooms_unavailable", "task_id": successor}]), snapshot["works_gaps"]


@pytest.mark.parametrize("case", [
    "mode_absent", "agent_mode", "writable_execution", "thread_turn", "project_input", "continue_unrecorded",
    "host_access_missing", "store_unproven", "head_writer", "head_other_tree", "head_other_store", "running_leaf",
    "credit_malformed", "credit_other_harness", "credit_head_writer",
])
def test_without_positive_no_write_proof_the_predecessor_refusal_stays(tmp_path, monkeypatch, case):
    lost = {"mode_absent": {"drop": ("mode",)},
            "agent_mode": {"body": {"mode": "agent"}},
            "writable_execution": {"body": {"execution": {"isolation": "live", "delegated": True,
                                                          "workspaceRoot": "/fictional/checkout"}}},
            "thread_turn": {"body": {"_thread_id": "thread-fictional"}},
            "project_input": {"body": {"projectId": "project-fictional"}},
            "continue_unrecorded": {"continuation_of": None},
            "host_access_missing": {"effective_access": None},
            "store_unproven": {"daemon_store_id": "", "handshake_store_id": ""}}.get(case)  # no store fact at all
    head = {"head_writer": {"access": "workspace_write"}, "head_other_tree": {"tree": "other-root"},
            "head_other_store": {"store": "store-other"}}.get(case)
    if case.startswith("credit_"):
        body = dict(CREDIT_FIELD)
        if case == "credit_malformed":
            body["creditApproval"] = {**body["creditApproval"], "unexpected": True}
        elif case == "credit_other_harness":
            body.update(primaryHarness="claude", harnesses=["claude"])
        else:
            head = {"access": "workspace_write"}
        lost = {"body": body}

    def leaf(root):
        assert dc.record_started(root, dc.RunCustody(run_id="run-leaf", task_id=PRED, root_task_id=PRED,
                                                     route_id="codex", model="m", ledger_root=str(root)))

    _queue, _workers, successor = _held_continue(tmp_path, monkeypatch, head=head, lost=lost,
                                                 before=leaf if case == "running_leaf" else None)
    refusal = _resume("owner", selected=successor)
    assert refusal["error"] == "predecessor_writers_unsettled", refusal
    assert "acceptable_unknown" not in refusal and not any(b.get("choice_id") for b in refusal["blockers"])
    assert not _decisions(tmp_path)


def test_the_choice_meets_the_grants_money_refusal(tmp_path, monkeypatch):
    from supervisor import budget_resume

    _queue, _workers, successor = _held_continue(tmp_path, monkeypatch)
    monkeypatch.setattr(budget_resume, "_root_money_refusal",
                        lambda *_a, **_k: {"ok": False, "error": "root_hard_cap_exhausted",
                                           "action": "increase_budget_then_resume"})
    refusal = _resume("owner", selected=successor)
    assert refusal["error"] == "root_hard_cap_exhausted" and "acceptable_unknown" not in refusal, refusal
    assert not _decisions(tmp_path)


def test_the_owner_paused_successor_binds_its_choice_to_that_pause_and_a_new_pause_asks_again(tmp_path, monkeypatch):
    from ouroboros import owner_pause
    from supervisor.owner_pause_control import request_owner_pause

    queue, _workers, successor = _held_continue(tmp_path, monkeypatch)
    by = {"actor": "owner", "text": "", "at": "2026-11-25T00:00:00+00:00"}
    assert request_owner_pause(successor, request_id="pause-1", by=by)["ok"]
    fence = owner_pause.read_fence(tmp_path, successor)
    first, = _resume("owner", selected=successor)["acceptable_unknown"]
    assert first.startswith(f"delegate_start:{PRED}/{PRED}/{LOST}/{quote(successor, safe='')}/{fence['fence_id']}/")
    ok = _resume("owner", [first], selected=successor)
    assert ok["ok"] and ok["owner_pause_released"] and ok["never_started"], ok
    assert not owner_pause.fence_closed(owner_pause.read_fence(tmp_path, successor))

    assert request_owner_pause(successor, request_id="pause-2", by=by)["ok"]
    _tick(queue)
    second, = _resume("owner", selected=successor)["acceptable_unknown"]
    assert second != first, "a newer Pause needs its own decision on the same unknown start"
    assert len(_rows(tmp_path, dc.START_RISK_ACCEPTED)) == 1


def test_a_failed_release_reuses_its_recorded_choice_for_the_same_hold(tmp_path, monkeypatch):
    queue, _workers, successor = _held_continue(tmp_path, monkeypatch)
    choice, = _resume("owner", selected=successor)["acceptable_unknown"]
    publish = queue.publish_queue_snapshot
    failures = iter([True])

    def flaky(*args, **kwargs):
        return False if next(failures, False) else publish(*args, **kwargs)

    with monkeypatch.context() as torn:
        torn.setattr(queue, "publish_queue_snapshot", flaky)
        refused = _resume("owner", [choice], selected=successor)
    assert refused.get("error") == "snapshot_not_persisted", refused
    assert len(_rows(tmp_path, dc.START_RISK_ACCEPTED)) == 1, "the choice was recorded before the release failed"
    ok = _resume("owner", [choice], selected=successor)
    assert ok["ok"], ok
    assert len(_rows(tmp_path, dc.START_RISK_ACCEPTED)) == 1, "the same hold's retry records nothing twice"


def _list_row(root, successor, ids=()):
    """One row of the mind's list Resume (``resume_task(task_ids=[...])``): the call's named ids ride every row."""
    from ouroboros.task_results import write_task_result
    from supervisor.events_mind_controls import _apply

    write_task_result(root, "mind-root", "running", root_task_id="mind-root")  # the list call's live sender
    return _apply({"task_id": successor, "action": "resume_task", "actor_task_id": "mind-root",
                   "action_nonce": "bulk-row", "reason": "resume the listed works", "accept_unknown": list(ids),
                   "list_call": "call-bulk", "general": True})


@pytest.mark.parametrize("bulk", ["shown_key", "saved_choice"])
def test_a_list_or_panic_resume_never_offers_records_or_reuses_the_successors_choice(tmp_path, monkeypatch, bulk):
    from ouroboros.control_actor import accepting_unknown, owner_door
    from ouroboros.delegate_resume import predecessor_starts, with_resume_decisions
    from ouroboros.work_stop import hold_fact
    from supervisor.budget_resume_unstarted import accept_predecessor_starts
    from supervisor.continuation_admission import CONTINUE_PURPOSE, conflicting_writers

    queue, workers, successor = _held_continue(tmp_path, monkeypatch)
    choice, = _resume("owner", selected=successor)["acceptable_unknown"]
    if bulk == "saved_choice":  # an addressed press recorded it, then its release failed: the choice stays saved
        publish = queue.publish_queue_snapshot
        failures = iter([True])
        with monkeypatch.context() as torn:
            torn.setattr(queue, "publish_queue_snapshot",
                         lambda *a, **k: False if next(failures, False) else publish(*a, **k))
            assert _resume("owner", [choice], selected=successor).get("error") == "snapshot_not_persisted"
    saved = len(_rows(tmp_path, dc.START_RISK_ACCEPTED))
    assert saved == (1 if bulk == "saved_choice" else 0)

    keys = [choice] if bulk == "shown_key" else []
    row = next(item for item in workers.PENDING if item["id"] == successor)
    writers = conflicting_writers(queue, PRED, drive_root=tmp_path, purpose=CONTINUE_PURPOSE)
    proof = predecessor_starts(tmp_path, PRED, successor, writers)
    assert proof == {LOST: PRED}, "an individual Resume could consider this exact evidence"
    listed = _list_row(tmp_path, successor, keys)
    # The Panic sheet's HTTP shape and unblocked path have their own gateway tests. Exercise
    # the shared consumer with its group marker even if it already has the predecessor facts.
    with owner_door("api_task_resume"), accepting_unknown(keys, "Choose one saved work"):
        panic = with_resume_decisions(successor, lambda: accept_predecessor_starts(
            row, {"predecessor_starts": proof}, writers, tmp_path, fence_id=""), panic_selection=True)
    for refused in (listed, panic):
        assert refused.get("ok") is False and refused["error"] == "predecessor_writers_unsettled", refused
        assert not refused.get("acceptable_unknown") and not any(b.get("choice_id") for b in refused.get("blockers", ()))
    assert len(_rows(tmp_path, dc.START_RISK_ACCEPTED)) == saved, "a group row records no choice"
    assert hold_fact(row) is not None, "no group row reuses a saved choice to release it"

    ok = _resume("mind", [choice], selected=successor)  # one ordinary resume_task(task_id=...) with the key and a reason
    assert ok["ok"], ok
    assert len(_rows(tmp_path, dc.START_RISK_ACCEPTED)) == 1


def _bind_late(root, state="running"):
    """A later lookup finds the old request accepted after all: one exact run, bound with its first state."""
    from ouroboros.delegate_accepted import bind_started

    entry = dc.RunCustody(run_id="run-late", task_id=PRED, root_task_id=PRED, invocation_id=LOST, route_id="codex",
                          model="m", ledger_root=str(root), daemon_store_id=STORE)
    return bind_started(root, entry, observed_state=state)


@pytest.mark.parametrize("own_choice,first_state", [(False, "running"), (True, "running"), (False, "")],
                         ids=["successor_only", "with_the_episodes_own_choice", "bound_unknown_then_observed"])
def test_late_activity_holds_the_successor_under_its_launch_lock_until_the_old_run_settles(
        tmp_path, monkeypatch, own_choice, first_state):
    from ouroboros import delegate_resume, owner_pause
    from ouroboros.delegate_custody_current import run
    from ouroboros.store_hot_facts import recovered_owner_pause_roots
    from supervisor.continuation_admission import CONTINUE_PURPOSE, conflicting_writers

    queue, _workers, successor = _held_continue(tmp_path, monkeypatch, before=_own_earlier_choice if own_choice else None)
    choice, = _resume("owner", selected=successor)["acceptable_unknown"]
    assert _resume("owner", [choice], selected=successor)["ok"]

    order, real_lock = [], owner_pause.launch_lock

    @contextlib.contextmanager
    def recorded(root, root_task_id, **kwargs):
        order.append(str(root_task_id))
        with real_lock(root, root_task_id, **kwargs):
            yield

    with monkeypatch.context() as locks:
        locks.setattr(owner_pause, "launch_lock", recorded)
        assert _bind_late(tmp_path, first_state).durable
        if not first_state:  # bound with no state yet: no hold and no lock until its first actual status
            assert not order and not owner_pause.fence_closed(owner_pause.read_fence(tmp_path, successor))
            assert delegate_resume.observe_bound_state(tmp_path, run(tmp_path, "run-late"), "running") is True
            assert len(_rows(tmp_path, dc.START_STATE_OBSERVED)) == 1
    assert order[:2] == [PRED, successor], "the tree's launch lock, then the successor's, before the write"

    fence = owner_pause.read_fence(tmp_path, successor)
    start = fence["active_delegated_start"]
    assert owner_pause.fence_closed(fence) and fence["observe_only"], fence
    assert (start["holder_task_id"], start["root_task_id"], start["invocation_id"], start["run_id"]) == (
        successor, PRED, LOST, "run-late")
    assert not owner_pause.fence_closed(owner_pause.read_fence(tmp_path, PRED)), \
        "the Restart's own stop owns what the ended tree left: no choice mints a control on it"
    assert successor in recovered_owner_pause_roots(tmp_path), "boot rediscovers the successor's fence"
    ctx, _limit = _loop_ctx(tmp_path, successor)
    with pytest.raises(owner_pause.OwnerPauseRefused):
        owner_pause.run_operation(ctx, lambda: pytest.fail("the successor launched past the old run's activity"))
    for purpose in ("", CONTINUE_PURPOSE):  # its own Resume and its own Continue both wait for the exact old run
        census = conflicting_writers(queue, successor, drive_root=tmp_path, purpose=purpose)
        assert any(b.get("run_id") == "run-late" and b["state"] == "running" for b in census), census

    _tick(queue)
    waiting = _resume("owner", selected=successor)
    assert waiting["ok"] and waiting.get("held"), waiting
    assert any(b.get("run_id") == "run-late" for b in waiting["blockers"])

    woken = []
    monkeypatch.setattr(delegate_resume, "recovered_writer_changed", lambda _root, tree: woken.append(tree) or True)
    assert dc.emit(tmp_path, dc.SETTLED, {"run_id": "run-late", "task_id": PRED, "route": "codex", "model": "m",
                                          "state": "completed"})
    assert successor in woken and PRED in woken, woken
    dc._CUSTODY.clear()
    assert not any(b.get("run_id") == "run-late"
                   for b in conflicting_writers(queue, successor, drive_root=tmp_path, purpose=CONTINUE_PURPOSE))


def test_activity_without_the_successors_launch_lock_lands_nothing(tmp_path, monkeypatch):
    from ouroboros import delegate_resume, owner_pause

    _queue, _workers, successor = _held_continue(tmp_path, monkeypatch)
    choice, = _resume("owner", selected=successor)["acceptable_unknown"]
    assert _resume("owner", [choice], selected=successor)["ok"]

    @contextlib.contextmanager
    def tree_only(root, event):
        with owner_pause.launch_lock(root, event.get("root_task_id") or event["task_id"]):
            yield ()

    monkeypatch.setattr(delegate_resume, "publication_lock", tree_only)
    assert not _bind_late(tmp_path).durable, "no activity row lands outside the successor's launch lock"
    assert dc.invocation_record(tmp_path, LOST)["state"] == "pending"
    assert not owner_pause.fence_closed(owner_pause.read_fence(tmp_path, successor))


def test_boot_discovery_reads_a_successor_fence_by_its_holder():
    from ouroboros.store_hot_facts import _recovered_start_root

    fence = {"state": "requested", "active_delegated_start": {"root_task_id": "pred-x", "holder_task_id": "succ-x"}}
    row = {"control_valid": 1, "owner_pause_state": "requested", "owner_pause_facts": json.dumps(fence)}
    assert _recovered_start_root({**row, "task_id": "succ-x"}) == "succ-x"
    assert _recovered_start_root({**row, "task_id": "pred-x"}) == "pred-x"
    assert _recovered_start_root({**row, "task_id": "other-x"}) == ""


@pytest.mark.parametrize("source,extra,ended", [
    ("owner_restart", {}, False), ("snapshot_restore", {"reason": "server_shutdown"}, False),
    ("server_shutdown", {"reason": "server_shutdown"}, False), ("http_single", {"reason": "Stopped"}, True),
    ("panic", {"reason": "Panic"}, True), ("unrecorded_cause", {"reason": "Stopped"}, True)])
def test_a_stop_is_read_by_its_recorded_class_never_by_its_intents_id(source, extra, ended):
    """Every one of these records carries its intent's id; only my human's Stop or Panic (or a cause Continue would
    not recognize) ends a chain's root for a later choice, never the technical interruption a Continue resumes."""
    from ouroboros.delegate_resume import _owner_ended
    from ouroboros.owner_pause import owner_stopped

    row = {"status": "cancelled", **_stop_record(PRED, source, **extra)}
    assert owner_stopped(row), "the bare id check alone would take each of them for a Stop"
    assert _owner_ended(row) is ended


@pytest.mark.parametrize("ended_by,recorded", [("owner_restart", True), ("http_single", False), ("panic", False)])
def test_the_write_takes_a_successor_choice_only_over_its_own_lineage_and_never_past_a_stop(
        tmp_path, monkeypatch, ended_by, recorded):
    """The one authoritative check of the addressed POST, in the choice's own write (``still_pending``): the chain from
    the start's tree to the choosing Continue verified hop by hop, its earlier roots read by the class of their stop."""
    from ouroboros import store
    from ouroboros.delegate_resume import predecessor_starts, still_pending
    from ouroboros.task_results import STATUS_CANCELLED, write_task_result
    from supervisor.continuation_admission import CONTINUE_PURPOSE, conflicting_writers

    queue, _workers, successor = _held_continue(tmp_path, monkeypatch)
    blockers = conflicting_writers(queue, PRED, drive_root=tmp_path, purpose=CONTINUE_PURPOSE)
    assert predecessor_starts(tmp_path, PRED, successor, blockers) == {LOST: PRED}
    assert predecessor_starts(tmp_path, PRED, "rogue-root", blockers) == {}, "no verified Continue reaches it"
    assert predecessor_starts(tmp_path, "rogue-root", successor, blockers) == {}, "nor a start it never carried"
    if ended_by != "owner_restart":  # synthetic: the same ended row, as my human's own stop would have recorded it
        write_task_result(tmp_path, PRED, STATUS_CANCELLED, result="interrupted",
                          **_stop_record(PRED, ended_by, reason="Stopped", request_id="ci_5f4e3d2c1b0a"))

    def event(selected):
        return {"root_task_id": PRED, "task_id": PRED, "invocation_id": LOST, "resuming_task_id": selected,
                "decision": {"successor_of": PRED, "fence_id": "", "pause_id": ""}}

    with store.open_store(tmp_path, write=False) as txn:
        assert still_pending(txn, event(successor)) is recorded
        assert not still_pending(txn, event("rogue-root"))


@pytest.mark.parametrize("case", [
    "omitted", "empty", "explicit", "explicit-no-aux", "old-writer", "prior-body-unavailable", "strict-not-boolean",
    "arbitrary-model-map",
])
def test_old_start_proof_does_not_infer_a_whole_group_override(tmp_path, monkeypatch, case):
    """The saved transport's build is unproven: the read-only chain must stand even if it inherited execution."""
    from ouroboros import delegate_pending

    group = {"isolation": "envelope", "delegated": False, "auxiliaryWritableRoots": []}
    execution = {key: value for key, value in group.items() if key != "auxiliaryWritableRoots"}
    sent = {"empty": {}, "explicit-no-aux": execution, "old-writer": execution}.get(case, group)
    lost = None if case == "omitted" else {"body": {"execution": sent}}
    head = {"execution": group}
    if case == "old-writer":
        head.update(access="workspace_write", execution={"isolation": "live", "delegated": True})
    if case == "strict-not-boolean":
        head["body"] = _strict_cursor_body()
        lost["body"].update({**_strict_cursor_body(), "strictModel": 1})
    if case == "arbitrary-model-map":
        lost["body"]["models"] = {"cursor": "another-model"}
    _queue, _workers, successor = _held_continue(tmp_path, monkeypatch, head=head, lost=lost)
    if case == "prior-body-unavailable":
        materialize = delegate_pending.request_body
        monkeypatch.setattr(delegate_pending, "request_body", lambda root, row, **kw: (
            None if row.get("invocation_id") == "inv-head" else materialize(root, row, **kw)))
    refusal = _resume("owner", selected=successor)
    assert refusal["error"] == "predecessor_writers_unsettled", refusal
    if case in ("omitted", "empty", "explicit", "explicit-no-aux"):
        blocker, = refusal["blockers"]
        assert blocker["read_only"] is True and refusal["acceptable_unknown"] == [blocker["choice_id"]]
    else:
        assert "acceptable_unknown" not in refusal and not any(b.get("choice_id") for b in refusal["blockers"])


@pytest.mark.parametrize("same_family", [True, False], ids=["recorded-continue", "different-work"])
def test_read_only_proof_reuses_the_owner_continue_binding(tmp_path, monkeypatch, same_family):
    from ouroboros.delegate_resume import _read_only_chain
    from ouroboros.task_results import STATUS_CANCELLED, write_task_result
    from supervisor.continuation_admission import admit_continuation

    _install_queue(tmp_path, monkeypatch)
    _running_predecessor(tmp_path, PRED)
    _head(tmp_path)
    write_task_result(tmp_path, PRED, STATUS_CANCELLED, result="interrupted", **_stop_record(PRED))
    admitted = admit_continuation(PRED, action_nonce=NONCE)
    assert admitted["ok"] and not admitted.get("held"), admitted
    starter = admitted["successor_task_id"] if same_family else "another-work"
    _running_predecessor(tmp_path, starter)
    _lost(tmp_path, starter=starter)
    assert _read_only_chain(tmp_path, starter, LOST) is same_family


@pytest.mark.parametrize("case", ["at-limit", "too-long", "cycle", "unreadable"])
def test_the_resume_proof_has_the_same_member_bound_as_admission(case):
    from ouroboros.delegate_resume import _chain
    from ouroboros.owner_continue import WORK_CHAIN_MAX_HOPS, binding_sha

    limit = WORK_CHAIN_MAX_HOPS
    roots = [f"episode-{i}" for i in range(limit + (case in {"too-long", "unreadable"}))]
    rows = {tid: {} for tid in roots}
    links = roots[1:] + ([roots[0]] if case == "cycle" else [])
    for predecessor, successor in zip(roots, links):
        binding = {"verb": "continue", "predecessor_task_id": predecessor,
                   "successor_task_id": successor, "action_nonce": "nonce-fixture"}
        identity = {"binding": binding, "binding_sha256": binding_sha(binding)}
        rows[predecessor]["continued_by"] = {**identity, "successor_task_id": successor, "state": "admitted"}
        rows[successor]["continuation_admission"] = identity
    selected = roots[-1] if case != "cycle" else "not-reached"
    if case == "unreadable":
        del rows[selected]
    found, evidence, gap = _chain(rows.get, roots[0], selected)
    if case == "at-limit":
        assert len(found) == 64 and found == roots and evidence == rows and not gap
    else:
        assert not found and not evidence
        assert gap == {"too-long": "episode_chain_depth_exceeded", "cycle": "episode_chain_cycle",
                       "unreadable": "episode_record_unavailable"}[case]


@pytest.mark.parametrize("door", ["writer_hold", "owner_pause"])
def test_the_next_continue_names_the_carried_start_afresh_and_its_late_activity_holds_it(tmp_path, monkeypatch, door):
    """The successor named the start, ran and a Restart cut it; its own Continue inherits no decision. Only that
    Continue's own addressed Resume, through the verified chain and the successor's recorded choice, names the start
    again: a new exact choice bound to its own stop, never sent again. The old run's activity then holds it, and the
    run's money stays with the old tree."""
    from ouroboros import owner_pause
    from ouroboros.delegate_custody_current import run
    from ouroboros.task_results import STATUS_CANCELLED, load_task_result, write_task_result
    from supervisor.continuation_admission import admit_continuation, conflicting_writers
    from supervisor.owner_pause_control import request_owner_pause
    from tests.test_resume_attempt_history import _work

    queue, workers, successor = _held_continue(tmp_path, monkeypatch)
    choice, = _resume("owner", selected=successor)["acceptable_unknown"]
    assert _resume("owner", [choice], selected=successor)["ok"]
    workers.PENDING[:] = [row for row in workers.PENDING if row["id"] != successor]  # it ran, then a Restart cut it
    write_task_result(tmp_path, successor, STATUS_CANCELLED, result="interrupted",
                      **_stop_record(successor, request_id="ci_6a7b8c9d0e1f"))
    ack = admit_continuation(successor, action_nonce="press-0002-abcdef")
    assert ack["ok"] and ack["held"], ack
    second = ack["successor_task_id"]
    assert set(_decisions(tmp_path)) == {successor}, "no decision passes to the next episode by itself"
    work = _work(tmp_path, second)
    assert (work["activity"], work["because"][0]["code"]) == ("waiting", "earlier_work_unconfirmed")
    assert {"action": "resume", "target": second} in work["controls"], "the carried start is still owned by PRED"
    listed = _list_row(tmp_path, second)
    assert listed.get("ok") is False and not listed.get("acceptable_unknown"), listed
    fence_id = ""
    if door == "owner_pause":
        by = {"actor": "owner", "text": "", "at": "2026-11-25T00:00:00+00:00"}
        assert request_owner_pause(second, request_id="pause-second", by=by)["ok"]
        fence_id = owner_pause.read_fence(tmp_path, second)["fence_id"]
    refusal = _resume("owner", selected=second)
    again, = refusal["acceptable_unknown"]
    assert again.startswith(f"delegate_start:{PRED}/{PRED}/{LOST}/{quote(second, safe='')}/{fence_id}/"), again
    assert refusal["blockers"][0]["read_only"] is True

    ok = _resume("owner", [again], selected=second)
    assert ok["ok"], ok
    risk, = ok["accepted_start_risks"]
    assert (risk["successor_of"], risk["resuming_task_id"], risk["creation"]) == (PRED, second, "lookup_only")
    assert set(_decisions(tmp_path)) == {successor, second} and len(_rows(tmp_path, dc.START_RISK_ACCEPTED)) == 2
    assert load_task_result(tmp_path, second)["accepted_predecessor_starts"] == {
        LOST: {"root_task_id": PRED, "task_id": PRED, "invocation_id": LOST}}
    assert dc.invocation_record(tmp_path, LOST)["state"] == "pending", "the old request is only looked up"

    assert _bind_late(tmp_path).durable
    fence = owner_pause.read_fence(tmp_path, second)
    assert owner_pause.fence_closed(fence) and fence["active_delegated_start"]["holder_task_id"] == second, fence
    assert not owner_pause.fence_closed(owner_pause.read_fence(tmp_path, successor)), \
        "the Restart's own stop owns what the cut successor left"
    assert any(b.get("run_id") == "run-late" for b in conflicting_writers(queue, second, drive_root=tmp_path))
    late = run(tmp_path, "run-late")
    assert (late.task_id, late.root_task_id) == (PRED, PRED)
    assert late.billing_group.get("billing_group_id") not in {successor, second}, late.billing_group


@pytest.mark.parametrize("tail", ["child", "review", "upkeep", "closed-absent", "none"])
def test_an_answered_successor_is_held_again_only_while_its_tree_still_runs(tmp_path, monkeypatch, tail):
    """Late activity holds unanswered ownership of the successor, not merely a persisted run id."""
    from ouroboros import owner_pause, review_operation
    from ouroboros.task_results import STATUS_COMPLETED, STATUS_RUNNING, write_task_result

    _queue, workers, successor = _held_continue(tmp_path, monkeypatch)
    choice, = _resume("owner", selected=successor)["acceptable_unknown"]
    assert _resume("owner", [choice], selected=successor)["ok"]
    workers.PENDING[:] = [row for row in workers.PENDING if row["id"] != successor]
    upkeep = {"root_phase_checkpoint": {"post_task_synthesis": "pending_once"}} if tail == "upkeep" else {}
    write_task_result(tmp_path, successor, STATUS_COMPLETED, result="The report is ready.", **upkeep)
    if tail == "child":
        write_task_result(tmp_path, "child-1", STATUS_RUNNING, root_task_id=successor, parent_task_id=successor)
    elif tail == "review":
        review_operation._update_operations(tmp_path, successor, lambda rows: {
            **rows, "review-fixture": {"state": review_operation.OPERATION_PREPARING}}, create=True)
        monkeypatch.setattr(review_operation, "controller_state",
                            lambda *_: pytest.fail("late custody write must not probe a controller"))
    elif tail == "closed-absent":
        assert dc.record_started(tmp_path, dc.RunCustody(
            run_id="run-absent", task_id=successor, root_task_id=successor, route_id="codex", model="m",
            ledger_root=str(tmp_path)))
        assert dc.emit(tmp_path, dc.CLOSED_ABSENT, {"run_id": "run-absent", "task_id": successor})
    assert _bind_late(tmp_path).durable
    fence = owner_pause.read_fence(tmp_path, successor)
    live = tail in {"child", "review", "upkeep"}
    assert owner_pause.fence_closed(fence) is live, fence
    if live:
        assert fence["observe_only"] and fence["active_delegated_start"]["holder_task_id"] == successor
    if tail == "child":
        ctx, _limit = _loop_ctx(tmp_path, "child-1")
        ctx.root_task_id = successor  # the child's own launch gate reads its tree's fence
        with pytest.raises(owner_pause.OwnerPauseRefused):
            owner_pause.run_operation(ctx, lambda: pytest.fail("the child launched past the old run's activity"))


def test_unread_or_busy_successors_leave_the_activity_owed_and_are_never_waited_for(tmp_path, monkeypatch):
    """Successors that cannot be read under the old tree's lock are unknown, never none; a successor's busy lock is
    tried, never waited for (a Stop's or Panic's own read-back publishes here). Either way nothing lands and the
    proof of activity stays owed, until a later one lands it with the successor's lock in the same order."""
    from ouroboros import delegate_resume, owner_pause, store

    _queue, _workers, successor = _held_continue(tmp_path, monkeypatch)
    choice, = _resume("owner", selected=successor)["acceptable_unknown"]
    assert _resume("owner", [choice], selected=successor)["ok"]
    real_holders, real_lock, taken, state = delegate_resume.resume_holders, owner_pause.launch_lock, [], {}

    def holders(record, tree):
        if state.pop("unread", False):
            raise store.StoreBusy("held by another writer", reason="contention")
        return real_holders(record, tree)

    @contextlib.contextmanager
    def lock(root, root_task_id, **kwargs):
        taken.append((str(root_task_id), kwargs.get("wait", True)))
        if state.get("busy") and root_task_id == successor:
            raise owner_pause.LaunchBusy("contention")
        with real_lock(root, root_task_id, **kwargs):
            yield

    def owed():
        return (dc.invocation_record(tmp_path, LOST)["state"] == "pending"
                and not owner_pause.fence_closed(owner_pause.read_fence(tmp_path, successor)))

    monkeypatch.setattr(delegate_resume, "resume_holders", holders)
    monkeypatch.setattr(owner_pause, "launch_lock", lock)
    state["unread"] = True
    assert not _bind_late(tmp_path).durable and owed()
    assert successor not in [name for name, _wait in taken], "no successor lock is taken while they are unread"
    state["busy"], taken[:] = True, []
    dc._CUSTODY.clear()
    assert not _bind_late(tmp_path).durable and owed()
    assert (successor, False) in taken, taken
    state["busy"] = False
    dc._CUSTODY.clear()
    assert _bind_late(tmp_path).durable
    assert owner_pause.fence_closed(owner_pause.read_fence(tmp_path, successor))


def test_a_failed_successor_read_orders_the_deferred_fence_discovery(tmp_path, monkeypatch):
    """The body wakes each recovered start's tree and its successors from one read per listing; a read that fails still
    wakes the trees and orders the existing deferred discovery, which finds a successor's fence by its holder, so a
    successor is never lost to the body's memo of an unchanged row (``BodyRuntime._held``)."""
    from ouroboros import delegate_resume, store
    from supervisor import owner_pause_control, queue

    deferred, woken = [], []
    monkeypatch.setattr(queue, "owns_live_queue", lambda _root: True)
    monkeypatch.setattr(owner_pause_control, "defer_failed_recovery_discovery", deferred.append)
    monkeypatch.setattr(delegate_resume, "recovered_writer_changed", lambda _root, tree: woken.append(tree) or True)

    @contextlib.contextmanager
    def unreadable(*_args, **_kwargs):
        raise store.StoreBusy("held by another writer", reason="contention")
        yield  # never reached: a store read that never opens

    monkeypatch.setattr(store, "open_store", unreadable)
    entries = [dc.RunCustody(run_id=f"run-{n}", task_id=PRED, root_task_id=PRED, invocation_id=f"inv-{n}",
                             route_id="codex", model="m", ledger_root=str(tmp_path)) for n in (1, 2)]
    delegate_resume.recovered_writers_changed(tmp_path, entries)
    assert woken == [PRED] and deferred == [queue.DRIVE_ROOT], (woken, deferred)


def test_the_census_reads_only_the_carried_invocation_ids(tmp_path, monkeypatch):
    """Read only the two addressed invocations, not every run their starter ever owned."""
    from ouroboros import delegate_invocation, delegate_pending
    from ouroboros.delegate_resume import carried_start_writers

    _running_predecessor(tmp_path, PRED)
    _head(tmp_path)
    _lost(tmp_path)
    for iid in ("inv-b", "inv-other"):
        assert dc.record_start_requested(tmp_path, task_id=PRED, root_task_id=PRED, invocation_id=iid,
                                         idempotency_key=iid, request=BODY, route="codex")
    assert dc.record_started(tmp_path, dc.RunCustody(run_id="run-b", task_id=PRED, root_task_id=PRED,
                                                     invocation_id="inv-b", route_id="codex", model="m",
                                                     ledger_root=str(tmp_path)))
    reads, bound_runs = [], delegate_invocation.bound_runs

    def observed(txn, iid):
        reads.append(iid)
        return bound_runs(txn, iid)

    monkeypatch.setattr(delegate_invocation, "bound_runs", observed)
    monkeypatch.setattr(delegate_pending, "request_body", lambda *_: pytest.fail("liveness needs no body"))
    carried = {iid: {"root_task_id": PRED, "task_id": PRED, "invocation_id": iid} for iid in (LOST, "inv-b")}
    rows = carried_start_writers(tmp_path, carried, unbound=True)
    assert reads == sorted(carried) and {r["invocation_id"]: r["run_id"] for r in rows} == {LOST: "", "inv-b": "run-b"}
    assert [row["run_id"] for row in carried_start_writers(tmp_path, carried, unbound=False)] == ["run-b"]
    carried["inv-b"]["task_id"] = "wrong-task"
    assert carried_start_writers(tmp_path, carried, unbound=False) == [
        {"kind": "custody_unreadable", "task_id": "wrong-task", "invocation_id": "inv-b"}]


SAVED = "Read before the app stopped: the fictional skills index lists loom-7."  # the saved attempt's observation


def _queued_row(workers, task_id):
    return next(item for item in workers.PENDING if item["id"] == task_id)


def _chosen(root, monkeypatch, *, sent=True):
    """The incident after its first repair: the owner's addressed Resume chose the old read-only start for this
    Continue (24 Nov) and released it. ``sent``: the real assignment pass then handed it to a worker; otherwise its
    grant is only queued. Only the worker process is doubled: its slot, which never had one, is gone before a stop."""
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from tests.test_budget_pause_holds import _idle_worker

    queue, workers, successor = _held_continue(root, monkeypatch)
    choice, = _resume("owner", selected=successor)["acceptable_unknown"]
    assert _resume("owner", [choice], selected=successor)["ok"]
    if sent:
        launched = []
        _idle_worker(workers, launched)
        workers.assign_tasks()
        assert [task["id"] for task in launched] == [successor], "admitted and handed to a worker"
        write_task_result(root, successor, STATUS_RUNNING, task_attempt=1)
        monkeypatch.setattr(workers, "WORKERS", {})
    return queue, workers, successor, choice


def _chosen_then_stopped(root, monkeypatch, *, worked=True):
    """That Continue when the application stopped (a Quit: the real teardown, snapshot and boot of ``_stop_and_boot``),
    so the next boot holds it under ``saved_work_hold``. ``worked``: its attempt had saved its working state; otherwise
    its grant was only queued."""
    from types import SimpleNamespace

    from ouroboros import working_checkpoint
    from ouroboros.work_stop import hold_fact
    from tests.test_context_fit_v664 import _plan
    from tests.test_restart_saved_work import _stop_and_boot
    from tests.test_working_checkpoint import _registry

    queue, workers, successor, choice = _chosen(root, monkeypatch, sent=worked)
    if worked:
        call = {"id": "read-index", "type": "function", "function": {"name": "repo_read", "arguments": "{}"}}
        batch = [{"role": "assistant", "content": "", "tool_calls": [call]},
                 {"role": "tool", "tool_call_id": "read-index", "content": SAVED}]
        limit = SimpleNamespace(tools=_registry(root, monkeypatch, successor, 1), llm_trace={"tool_calls": []},
                                messages=_plan().messages_for("max") + batch, accumulated_usage={"cost": 0.0},
                                round_idx=2, tool_schemas=[], owner_msg_seen=set(), budget_tail="tool")
        assert working_checkpoint.save_round(limit, "post_batch"), "its attempt saved that batch before the stop"
    assert _stop_and_boot(queue, workers) == 1
    row = _queued_row(workers, successor)
    hold = hold_fact(row)
    assert (hold["reason"], hold["door"], "_working_recovery" in row) == ("saved_work_hold", "app_stop", worked), row
    dc._CUSTODY.clear()
    return workers, successor, choice


@pytest.mark.parametrize("door", ["owner", "mind"])
def test_a_worked_continue_returns_from_its_saved_place_past_only_its_chosen_start(tmp_path, monkeypatch, door):
    """The owner chose the old read-only start for this Continue (24 Nov); it worked, and an application stop held its
    saved work. Its own addressed Resume (the owner's, or one ``resume_task`` naming it) proves that exact start still
    unbound and read-only from custody and returns the same task to its next attempt from the saved place: nothing is
    offered, recorded or sent again, and the old request's outcome and spend stay unknown (owner, 30 Nov). Its release
    still holds the starter's decision lock when it publishes and frees it when the Resume ends. That attempt's first
    step runs the real loop through the checkpoint reader, only its provider a local script: it reads the observation
    saved before the stop and never creates the old request again. A list row and the host's own re-check of waiting
    Continues release nothing; a later episode keeps its own contract
    (``test_the_next_continue_names_the_carried_start_afresh_and_its_late_activity_holds_it``)."""
    from ouroboros import loop, working_checkpoint as wc
    from ouroboros.delegate_resume import LOOKUP_ONLY, StartHeld, _admit_start
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from ouroboros.work_stop import hold_fact
    from supervisor import queue
    from supervisor.continuation_admission import recheck_held_continuations
    from tests.test_budget_pause_holds import _idle_worker
    from tests.test_loop_transport_wait import _loop_kwargs
    from tests.test_resume_attempt_history import _events
    from tests.test_working_checkpoint import _registry

    workers, successor, _choice = _chosen_then_stopped(tmp_path, monkeypatch)
    saved = _queued_row(workers, successor)["_working_recovery"]["source_ref"]
    history = [row["type"] for row in dc.custody_rows(tmp_path) if row.get("invocation_id") == LOST]
    listed = _list_row(tmp_path, successor)
    assert listed.get("ok") is False and listed["error"] == "predecessor_writers_unsettled", listed
    assert not listed.get("acceptable_unknown") and recheck_held_continuations() == []
    assert hold_fact(_queued_row(workers, successor))["reason"] == "saved_work_hold"

    publish, at_publication = queue.publish_queue_snapshot, []

    def published(reason=""):  # the release's own publication: is its starter's decision lock still held?
        if reason == "budget_hold_selected":
            try:
                with dc.actor_decision_lock(tmp_path, PRED, wait=False):
                    at_publication.append("free")
            except dc.ActorDecisionLockUnavailable:
                at_publication.append("held")
        return publish(reason=reason)

    with monkeypatch.context() as probe:
        probe.setattr(queue, "publish_queue_snapshot", published)
        ok = _resume(door, selected=successor)
    assert ok["ok"] and not ok.get("acceptable_unknown") and not ok.get("accepted_start_risks"), ok
    assert at_publication == ["held"], "the start it read again stays locked through the release's publication"
    with dc.actor_decision_lock(tmp_path, PRED, wait=False):
        pass  # free again once that Resume has ended
    assert hold_fact(_queued_row(workers, successor)) is None
    assert [row["type"] for row in dc.custody_rows(tmp_path) if row.get("invocation_id") == LOST] == history, \
        "no choice is recorded and the old request is not sent again"
    assert set(_decisions(tmp_path)) == {successor} and dc.invocation_record(tmp_path, LOST)["state"] == "pending"
    with pytest.raises(StartHeld) as held:
        with _admit_start(tmp_path, PRED, LOST):
            pytest.fail("the old request is never sent again")
    assert held.value.args[0] == LOOKUP_ONLY
    assert _events(tmp_path, "budget_hold_selected")[-1].get("chosen_starts") == [LOST]
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    workers.assign_tasks()
    assert [(task["id"], task["_attempt"]) for task in sent] == [(successor, 2)], "it starts once, its next attempt"
    assert sent[0]["_working_recovery"]["source_ref"] == saved, "from its saved place, not from the beginning"

    write_task_result(tmp_path, successor, STATUS_RUNNING, task_attempt=2)  # its worker's own start of that attempt
    registry = _registry(tmp_path, monkeypatch, successor, 2)
    registry._ctx.working_recovery = sent[0]["_working_recovery"]  # what that worker was handed
    created, seen = sum(row["type"] == dc.START_REQUESTED for row in dc.custody_rows(tmp_path)), []

    def dispatch(call, disposition, *, candidate_predicate=None, **kwargs):
        seen.extend(call.messages)  # the deterministic local provider: one final answer, no tool call
        return {"role": "assistant", "content": "Continued from the saved place", "tool_calls": []}, 0.0

    monkeypatch.setattr("ouroboros.llm.LLMClient.chat", lambda *a, **k: pytest.fail("no provider call"))
    monkeypatch.setattr("ouroboros.gateways.claudexor.ClaudexorGateway.start_run",
                        lambda *a, **k: pytest.fail("the old request is never created again"))
    monkeypatch.setattr(registry, "execute_result", lambda *a, **k: pytest.fail("no tool runs"), raising=False)
    monkeypatch.setattr(loop, "_dispatch_round_model", dispatch)
    result, _usage, _trace = loop.run_llm_loop(**{**_loop_kwargs(tmp_path, registry, []), "task_id": successor})
    contents = [str(row.get("content") or "") for row in seen]
    assert result == "Continued from the saved place" and SAVED in contents, contents
    assert registry._ctx.working_recovery is None and not wc.checkpoint_path(tmp_path, successor, 1).exists()
    assert [row["type"] for row in dc.custody_rows(tmp_path) if row.get("invocation_id") == LOST] == history
    assert sum(row["type"] == dc.START_REQUESTED for row in dc.custody_rows(tmp_path)) == created


@pytest.mark.parametrize("case", ["unchosen_start", "running_leaf", "changed_claim", "evidence_unreadable", "panic",
                                  "owner_restart", "sleep", "money", "late_activity", "queued_grant"])
def test_any_other_or_changed_obstacle_keeps_the_saved_continues_earlier_answer(tmp_path, monkeypatch, case):
    """Only exactly that is restored. Its predecessor's start it never chose, another writer beside its own, a changed
    carried claim, read-only evidence that cannot be read, another stop's hold of the same saved work (Panic's, the
    owner's Restart's, a sleep's), the grant's money refusal, or activity binding the old request between the
    observation and the release keep the earlier answer: nothing is offered, recorded or released. What was unreadable
    or unpaid for a moment is read afresh by the next press; the money's own latch over its tree then binds that
    press's selection, as any held row's, and releases nothing else. A grant only queued when the application stopped
    has no working state: its new hold asks for its own choice again, as any newer hold does
    (``test_the_owner_paused_successor_binds_its_choice_to_that_pause_and_a_new_pause_asks_again``). The owner's later
    Pause has its own test below."""
    from ouroboros import delegate_pending, owner_pause
    from ouroboros.task_results import STATUS_SCHEDULED, load_task_result, write_task_result
    from ouroboros.work_stop import hold_fact
    from supervisor import budget_resume, events_budget, queue
    from tests._owner_pause_ended_helpers import _pending

    def unreadable(*_args, **_kwargs):
        raise OSError("the request's stored body cannot be read")

    workers, successor, first = _chosen_then_stopped(tmp_path, monkeypatch, worked=case != "queued_grant")
    row = _queued_row(workers, successor)
    if case == "unchosen_start":
        _pending(tmp_path, PRED, "inv-other", tree=PRED)
    elif case == "running_leaf":
        assert dc.record_started(tmp_path, dc.RunCustody(run_id="run-leaf", task_id=PRED, root_task_id=PRED,
                                                         route_id="codex", model="m", ledger_root=str(tmp_path)))
    elif case == "changed_claim":
        claim = load_task_result(tmp_path, successor)["accepted_predecessor_starts"][LOST]
        write_task_result(tmp_path, successor, STATUS_SCHEDULED,
                          accepted_predecessor_starts={LOST: {**claim, "root_task_id": "other-root"}})
    elif case in {"panic", "owner_restart"}:  # the hold that door's own boot writes for the same saved work
        row["_budget_pause_hold"] = {**row["_budget_pause_hold"], "door": case}
    elif case == "sleep":
        row["_budget_pause_hold"] = {**row["_budget_pause_hold"], "reason": "saved_sleep_recovery", "door": ""}
    elif case == "money":  # the cap that refuses below has latched its tree, as a reached cap does
        with queue._queue_lock:
            latch = events_budget._set_root_budget_pause_locked(successor, {})
    elif case == "late_activity":
        observe = events_budget.observe_held_budget_selection

        def observed_then_bound(q, task_id, *picked):
            observation = observe(q, task_id, *picked)
            assert observation.get("chosen_starts") == {LOST: PRED}, observation
            assert _bind_late(tmp_path).durable, "the old request is bound and seen running before the release"
            return observation

        monkeypatch.setattr(events_budget, "observe_held_budget_selection", observed_then_bound)
    held, decisions = dict(hold_fact(row)), _decisions(tmp_path)
    with monkeypatch.context() as gap:
        if case == "evidence_unreadable":
            gap.setattr(delegate_pending, "request_body", unreadable)
        elif case == "money":
            gap.setattr(budget_resume, "_root_money_refusal", lambda *_a, **_k: {
                "ok": False, "error": "root_hard_cap_exhausted", "action": "increase_budget_then_resume"})
        refused = _resume("owner", selected=successor)
    assert not refused.get("ok") and refused["error"] == {
        "money": "root_hard_cap_exhausted", "late_activity": "selection_authority_changed",
    }.get(case, "predecessor_writers_unsettled"), refused
    assert _decisions(tmp_path) == decisions, "nothing is recorded"
    assert hold_fact(_queued_row(workers, successor)) == held, "it stays held"
    if case == "queued_grant":
        again, = refused["acceptable_unknown"]
        assert again != first and again.startswith(f"delegate_start:{PRED}/{PRED}/{LOST}/{quote(successor, safe='')}/")
        return
    assert not refused.get("acceptable_unknown"), refused
    fence = owner_pause.read_fence(tmp_path, successor)
    assert bool(owner_pause.fence_closed(fence)) == (case == "late_activity"), fence
    if case == "late_activity":
        start = fence["active_delegated_start"]
        assert (start["holder_task_id"], start["invocation_id"], start["run_id"]) == (successor, LOST, "run-late")
    if case in {"evidence_unreadable", "money"}:
        assert _resume("owner", selected=successor)["ok"], "the next press checks everything again"
    if case == "money":  # bound to that latch, as any held row's selection; the latch still holds the rest of its tree
        assert (events_budget.budget_fence_selected(_queued_row(workers, successor), latch)
                and queue.BUDGET_ROOT_FENCES[successor] == latch), queue.BUDGET_ROOT_FENCES


def test_the_app_stop_exception_never_chooses_for_or_lifts_a_later_owner_pause(tmp_path, monkeypatch):
    """The owner's later Pause of the same saved work is no application stop's hold: the exception classifies nothing
    for it (no ``chosen_starts``), records no choice, and nothing lifts that Pause by itself. What the owner's own
    Resume of a paused Continue that has worked should do is a separate open question; its answer is not pinned here."""
    from ouroboros import owner_pause
    from supervisor import events_budget
    from supervisor.continuation_admission import recheck_held_continuations
    from supervisor.owner_pause_control import request_owner_pause
    from tests.test_resume_attempt_history import _events

    _workers, successor, _choice = _chosen_then_stopped(tmp_path, monkeypatch)
    assert request_owner_pause(successor, request_id="pause-after-stop", by={
        "actor": "owner", "text": "", "at": "2026-11-30T15:00:00+00:00"})["ok"]
    decisions, risks = _decisions(tmp_path), len(_rows(tmp_path, dc.START_RISK_ACCEPTED))
    assert recheck_held_continuations() == []
    assert owner_pause.fence_closed(owner_pause.read_fence(tmp_path, successor)), "nothing lifted it by itself"
    observe, observed = events_budget.observe_held_budget_selection, []
    monkeypatch.setattr(events_budget, "observe_held_budget_selection",
                        lambda *args: observed.append(observe(*args)) or observed[-1])
    _resume("owner", selected=successor)  # its answer belongs to that open question, not to this exception
    assert observed and not any("chosen_starts" in observation for observation in observed), observed
    assert _decisions(tmp_path) == decisions and len(_rows(tmp_path, dc.START_RISK_ACCEPTED)) == risks
    assert not any("chosen_starts" in event for event in _events(tmp_path, "budget_hold_selected"))


def test_the_release_reads_its_chosen_start_again_and_an_uncollected_result_waits_like_any_writer(tmp_path, monkeypatch):
    """The observation's proof is read again by its exact id where the release commits (``starts_standing``; a release
    that succeeds holds it through its publication, as the worked Continue's test above shows). Nothing is waited for:
    a busy decision lock refuses that press alone. A result the old request left and nobody collected yet is an
    ordinary earlier writer; collected, the next press is an ordinary Resume."""
    from ouroboros.delegate_resume import starts_standing
    from ouroboros.work_stop import hold_fact
    from supervisor import queue
    from supervisor.continuation_admission import CONTINUE_PURPOSE, conflicting_writers

    workers, successor, _choice = _chosen_then_stopped(tmp_path, monkeypatch)
    held = dict(hold_fact(_queued_row(workers, successor)))
    rows = conflicting_writers(queue, PRED, drive_root=tmp_path, purpose=CONTINUE_PURPOSE)
    with dc.actor_decision_lock(tmp_path, PRED):
        with starts_standing(tmp_path, rows, successor) as standing:
            assert standing is False
        busy = _resume("owner", selected=successor)
    assert busy["error"] == "selection_authority_changed" and hold_fact(_queued_row(workers, successor)) == held, busy

    assert _bind_late(tmp_path, "succeeded").durable
    with starts_standing(tmp_path, rows, successor) as standing:
        assert standing is False
    waiting = _resume("owner", selected=successor)
    assert waiting["error"] == "predecessor_writers_unsettled" and not waiting.get("acceptable_unknown"), waiting
    assert [(row["run_id"], row["state"], row["stop_outcome"]) for row in waiting["blockers"]] == [
        ("run-late", "terminal", "awaiting_collection")]
    assert hold_fact(_queued_row(workers, successor)) == held, "it stays held"
    assert dc.emit(tmp_path, dc.SETTLED, {"run_id": "run-late", "task_id": PRED, "route": "codex", "model": "m",
                                          "state": "succeeded"})
    dc._CUSTODY.clear()
    assert _resume("owner", selected=successor)["ok"]
    assert len(_rows(tmp_path, dc.START_RISK_ACCEPTED)) == 1


def test_a_worked_continue_whose_restart_wait_was_unreadable_is_offered_its_start_afresh(tmp_path, monkeypatch):
    """A planned restart hands a question wait over (``_owner_wait_resume``) and its boot cannot read it for a moment.
    No working checkpoint came with it. Once the wait is readable, the owner is offered a fresh choice, as before
    the app-stop exception. The offer records nothing."""
    from ouroboros import owner_wait
    from ouroboros.work_stop import continuation_refusal
    from supervisor.restart_retention import prepare_restart_returns
    from tests.test_restart_saved_work import _ack
    from tests.test_working_checkpoint import _registry

    queue, workers, successor, first = _chosen(tmp_path, monkeypatch)
    ctx = _registry(tmp_path, monkeypatch, successor, 1)._ctx
    ctx._owner_wait_requested = "quiz-1"
    wait = owner_wait.checkpoint_owner_wait(ctx, [{"role": "user", "content": "asked the owner"}], {"tool_calls": []},
                                            {"cost": 0.0}, 2, [], set())
    owner_wait.set_owner_wait(tmp_path, successor, {**wait, "state": "waiting"})
    waiting = owner_wait.prepare_owner_wait_handoffs(tmp_path, workers.RUNNING, "tx-wait")
    assert waiting == {successor}
    prepare_restart_returns(tmp_path, workers.RUNNING, [], transaction_id="tx-wait", owner_wait_ids=waiting)
    assert workers.kill_workers(terminal_status="cancelled", result_reason="Planned restart", preserve_pending=True,
                                preserve_running_task_ids=waiting, reconcile_delegate_custody=False,
                                archive_service_logs=False, retain_saved_work=True)
    _ack(tmp_path, "tx-wait")
    workers.PENDING[:] = []

    def unreadable(*_args, **_kwargs):
        raise OSError("the wait's source cannot be read")

    with monkeypatch.context() as gap:
        gap.setattr(owner_wait, "restore_owner_wait_allowed", unreadable)
        assert queue.restore_pending_from_snapshot() == 1
    dc._CUSTODY.clear()
    row, decisions = _queued_row(workers, successor), _decisions(tmp_path)
    assert row["_owner_wait_resume"]["wait_id"] == wait["wait_id"] and "_working_recovery" not in row
    assert continuation_refusal(row)["reason"] == "restore_refused:owner_wait_source_unavailable"
    refused = _resume("owner", selected=successor)
    assert refused["error"] == "predecessor_writers_unsettled", refused
    again, = refused["acceptable_unknown"]
    assert again != first and again.startswith(f"delegate_start:{PRED}/{PRED}/{LOST}/{quote(successor, safe='')}/")
    assert _decisions(tmp_path) == decisions and len(_rows(tmp_path, dc.START_RISK_ACCEPTED)) == 1


@pytest.mark.parametrize("case", ["quit", "read_gap", "source_read_gap", "damaged_source", "owner_restart"])
def test_a_continue_resumed_and_stopped_again_before_its_worker_keeps_its_saved_place(tmp_path, monkeypatch, case):
    """Resumed, it still waits for a worker when the application stops again, and the next boot reads a stale snapshot.
    The dispatch mark its row carries is the earlier attempt's: the proven saved step is that application stop's saved
    work once more (``_retain_snapshot_pending``), and its own Resume returns past the same start. A boot that could
    not verify the launch record or source bytes keeps that stop beside the refusal. A press still refuses until
    both verify. A damaged source cannot dispatch; the owner's Restart keeps its own technical refusal."""
    import functools

    from ouroboros import artifacts, delegate_recovery, task_results
    from ouroboros.work_stop import continuation_refusal, hold_fact
    from supervisor import queue, restart_retention, task_admission
    from supervisor.task_admission import revalidate_project_holds
    from tests.test_budget_pause_holds import _idle_worker
    from tests.test_restart_saved_work import _stop_and_boot

    def unreadable(*_args, **_kwargs):
        raise OSError("not readable right now")

    workers, successor, _choice = _chosen_then_stopped(tmp_path, monkeypatch)
    assert _resume("owner", selected=successor)["ok"]
    with queue._queue_lock:
        revalidate_project_holds()  # the tick proves the accepted row's scope; no worker is free yet
    row = _queued_row(workers, successor)
    saved, decisions = row["_working_recovery"]["source_ref"], _decisions(tmp_path)
    assert row["admitted_dispatch"] == "possible" and not row.get("_project_admission_restore_hold"), row
    if case == "damaged_source":
        from tests._source_store_helpers import corrupt_retained_source

        corrupt_retained_source(tmp_path, successor, saved, b"broken")
    elif case == "owner_restart":
        delegate_recovery.prepare_owner_restart(tmp_path, legacy=True)
    restore = functools.partial(queue.restore_pending_from_snapshot, max_age_sec=-1)
    observed_reads = []

    def restore_with_gap():
        read, step = task_results.load_task_result, restart_retention.saved_step_refusal
        with monkeypatch.context() as gap:
            def read_result(drive, task_id, *args, **kwargs):
                if task_id == successor and kwargs.get("strict"):
                    observed_reads.append(task_id)
                    return unreadable()
                return read(drive, task_id, *args, **kwargs)

            def read_at_boot(task, root):
                if case == "read_gap":  # the same missing result at the saved-step and final restore reads
                    gap.setattr(task_admission, "load_task_result", read_result)
                    gap.setattr(task_results, "load_task_result", read_result)
                else:
                    gap.setattr(artifacts, "read_actor_source_bytes", unreadable)
                return step(task, root)

            if case in {"read_gap", "source_read_gap"}:
                gap.setattr(restart_retention, "saved_step_refusal", read_at_boot)
            return restore()

    monkeypatch.setattr(queue, "restore_pending_from_snapshot", restore_with_gap)
    assert _stop_and_boot(queue, workers) == 1
    dc._CUSTODY.clear()
    row = _queued_row(workers, successor)
    assert not row.get("_terminalization_retry")
    if case == "read_gap":
        assert len(observed_reads) >= 2 and not row.get("project_id")
    stop, refusal = hold_fact(row) or {}, continuation_refusal(row)
    assert (stop.get("reason"), stop.get("door"), refusal.get("reason"), refusal.get("refusal_basis")) == {
        "quit": ("saved_work_hold", "app_stop", None, None),
        "read_gap": ("saved_work_hold", "app_stop", "dispatch_outcome_unknown", "resume_evidence_unavailable"),
        "source_read_gap": ("saved_work_hold", "app_stop", "dispatch_outcome_unknown", "saved_work_unverified"),
        "damaged_source": ("saved_work_hold", "app_stop", "dispatch_outcome_unknown", "saved_work_unverified"),
        "owner_restart": (None, None, "dispatch_outcome_unknown", "dispatch_unconfirmed")}[case], row
    if case in {"read_gap", "source_read_gap"}:  # an unreadable source still refuses and changes nothing
        with monkeypatch.context() as gap:
            gap.setattr(artifacts, "read_actor_source_bytes", unreadable)
            still = _resume("owner", selected=successor)
        row = _queued_row(workers, successor)
        assert (still["error"], still["refusal_basis"]) == ("dispatch_outcome_unknown", "saved_work_unverified"), still
        assert not still.get("acceptable_unknown"), still
        assert (hold_fact(row), continuation_refusal(row)) == (stop, refusal), row
    answer = _resume("owner", selected=successor)
    assert not answer.get("acceptable_unknown") and _decisions(tmp_path) == decisions, answer
    assert len(_rows(tmp_path, dc.START_RISK_ACCEPTED)) == 1, "nothing is chosen a second time"
    if case == "damaged_source":
        assert (answer["error"], answer["refusal_basis"]) == ("dispatch_outcome_unknown", "saved_work_unverified"), answer
        return
    if case == "owner_restart":
        assert answer["error"] == "predecessor_writers_unsettled", answer
        return
    assert answer["ok"], answer
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    workers.assign_tasks()
    assert [(task["id"], task["_attempt"], task["_working_recovery"]["source_ref"]) for task in sent] == [
        (successor, 2, saved)], "once, its next attempt, from the same saved place"
