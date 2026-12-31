"""After an accepted Resume, the Project hold it did not lift is said apart from the Pause it lifted.

Three holds read differently (``project_hold_fact``): an authority read that is retried until it answers, an original
assignment nothing on record proves (no reread releases it), and a previous run not confirmed unsent (no safe retry
is promised). Resume's answer (through the owner's real HTTP door, accepted or refused), the row's detail, a lead's
``peek_task`` and a waiting parent say the same hold; nothing restarts by itself that did not before. Real promotion,
restore, revalidation and Resume over synthetic Project records.
"""

from __future__ import annotations

from typing import get_type_hints

import pytest

from ouroboros.gateway.client_contracts import TaskResumeResponse
from ouroboros.gateway.schema import validate_ingress
from ouroboros.project_admission import ASSIGNMENT_UNPROVEN, ENDING_LABEL, hold_after_resume, project_hold_fact
from ouroboros.task_results import load_task_result
from ouroboros.tools.registry import ToolContext
from ouroboros.work_stop import resume_outcome
from supervisor import queue, workers
from tests.test_project_hold_recovery import accepted, restore_unreadable, worker
from tests.test_swarm_host_admission import host  # noqa: F401

TEMPORARY = ("Waiting for Project verification", " Ouroboros checks it again by itself.")
UNPROVEN = ("Held: original Project not recorded",
            " Nothing on record proves its original Project, so it does not start by itself: it waits until you stop"
            " it or its deadline passes. To go on, stop it and give again only what it has not finished.")
UNCONFIRMED = ("Waiting: previous run unconfirmed", "")


@pytest.mark.parametrize(("reason", "said"), [("project_routing_fence_lookup_failed", TEMPORARY),
                                              (ASSIGNMENT_UNPROVEN, UNPROVEN),
                                              ("project_dispatch_unconfirmed", UNCONFIRMED)])
def test_each_project_hold_is_said_apart_after_a_resume(reason, said):
    fact = project_hold_fact({"_project_admission_restore_hold": {"reason": reason, "detail": "recorded detail"}})
    assert fact == {"reason": reason, "detail": "recorded detail", "label": said[0]}
    assert hold_after_resume(fact) == f" {said[0]}.{said[1]}"
    answer = resume_outcome({"ok": True, "project_admission_hold": fact})
    assert answer["message"] == f"Resume accepted. {said[0]}.{said[1]}"
    assert answer["project_admission_hold"] == {**fact, "explanation": f"{said[0]}.{said[1]}"}


@pytest.mark.parametrize("reason", ["project_dispatch_unconfirmed", ASSIGNMENT_UNPROVEN])
def test_an_ending_being_recorded_is_said_as_no_new_start_and_no_project_check(reason):
    """A held row whose failure or cancellation its host is still recording: the Resume answer says no new start and
    no further Project check, never that nothing happens to it (its record is still retried) and nothing about what
    an earlier attempt may have done; the hold it was held for is not said in its place."""
    row = {"_project_admission_restore_hold": {"reason": reason, "detail": "recorded detail"},
           "_terminalization_retry": {"status": "failed"}}
    fact = project_hold_fact(row)
    assert fact == {"reason": reason, "detail": "recorded detail", "label": ENDING_LABEL, "ending": "failed"}
    said = f"{ENDING_LABEL}. Ouroboros is still recording its outcome; it gets no new start and no further Project check."
    assert hold_after_resume(fact) == f" {said}"
    answer = resume_outcome({"ok": True, "project_admission_hold": fact})
    assert answer["message"] == f"Resume accepted. {said}"
    assert answer["project_admission_hold"] == {**fact, "explanation": said}


def test_a_hold_read_from_a_stale_queue_snapshot_asks_for_no_stop_or_new_order():
    fact = {**project_hold_fact({"_project_admission_restore_hold": {"reason": ASSIGNMENT_UNPROVEN}}),
            "queue_freshness": "stale"}
    said = f"{UNPROVEN[0]}. This is an old queue reading: the row may have changed since, so read it again."
    assert hold_after_resume(fact) == f" {said}"
    assert hold_after_resume({**fact, "queue_freshness": None}) == f" {UNPROVEN[0]}.{UNPROVEN[1]}"


def test_a_resume_with_no_project_hold_says_nothing_more():
    assert hold_after_resume({}) == hold_after_resume(None) == ""
    assert resume_outcome({"ok": True}) == {"ok": True}


def _peek(host):  # noqa: F811
    from ouroboros.tools.join_ledger import _peek_task

    return _peek_task(ToolContext(repo_dir=host.root, drive_root=host.root, task_id="lead"), "held")


def _resume_over_http(task_id):
    """The owner's real Resume door (``api_task_resume``): the status and body its HTTP answer carries."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.tasks import api_task_resume

    app = Starlette(routes=[Route("/api/tasks/{task_id}/resume", api_task_resume, methods=["POST"])])
    with TestClient(app) as client:
        response = client.post(f"/api/tasks/{task_id}/resume")
    return response.status_code, response.json()


def test_a_resume_names_a_temporary_hold_and_the_reread_releases_it(host, tmp_path, monkeypatch):  # noqa: F811
    accepted(host, tmp_path)
    path, original = restore_unreadable(host)
    sent = worker(host, monkeypatch)
    workers.assign_tasks()

    status, answer = _resume_over_http("held")  # what the owner's press receives
    assert status == 200 and answer["ok"] and answer["project_admission_hold"]["label"] == TEMPORARY[0]
    assert answer["message"] == f"Resume accepted. {TEMPORARY[0]}.{TEMPORARY[1]}"
    assert answer["project_admission_hold"]["explanation"] == f"{TEMPORARY[0]}.{TEMPORARY[1]}"
    assert "project_admission_hold" in get_type_hints(TaskResumeResponse)  # the HTTP answer's declared field
    assert not validate_ingress(answer, TaskResumeResponse)
    assert f'"label": "{TEMPORARY[0]}"' in _peek(host)
    path.write_bytes(original)
    workers.assign_tasks()
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["held"]


def test_a_resume_names_an_unproven_assignment_that_never_starts_by_itself(host, tmp_path, monkeypatch):  # noqa: F811
    accepted(host, tmp_path)
    path, original = restore_unreadable(host)
    row = host.pending[0]
    row.pop("_project_admission")  # a row from before the basis existed
    path.write_bytes(original)
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert row["_project_admission_restore_hold"]["reason"] == ASSIGNMENT_UNPROVEN

    answer = queue.resume_budget_paused_task("held")
    assert answer["ok"] and answer["message"] == f"Resume accepted. {UNPROVEN[0]}.{UNPROVEN[1]}"
    peeked = _peek(host)
    assert "[scheduled]" in peeked and f'"reason": "{ASSIGNMENT_UNPROVEN}"' in peeked
    for _ in range(3):
        workers.assign_tasks()
    assert not sent and row["_project_admission_restore_hold"]["reason"] == ASSIGNMENT_UNPROVEN
    assert row.get("_project_admission") is None and not row.get("_terminalization_retry")  # nothing recaptured
    assert load_task_result(host.root, "held")["status"] == "scheduled"


@pytest.mark.parametrize("reason", [ASSIGNMENT_UNPROVEN, "project_dispatch_unconfirmed"])
def test_a_check_that_cannot_finish_keeps_a_hold_that_promises_no_start(
        host, tmp_path, monkeypatch, reason):  # noqa: F811
    """A pass that cannot read the Project records says nothing new about an unproven assignment or a possible
    earlier dispatch: the hold keeps its own reason and words, never the temporary one that promises a recheck."""
    accepted(host, tmp_path)
    restore_unreadable(host)  # the Project records stay torn through the next pass
    [row] = host.pending
    row["_project_admission_restore_hold"] = {"reason": reason, "detail": "recorded detail"}
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert row["_project_admission_restore_hold"] == {"reason": reason, "detail": "recorded detail"}
    assert project_hold_fact(row)["label"] != TEMPORARY[0] and not sent and not row.get("_terminalization_retry")


def test_a_resume_of_a_held_row_with_no_pause_keeps_its_refusal_and_says_what_holds_it(host):  # noqa: F811
    admitted = queue.enqueue_task({"id": "plain", "type": "task", "chat_id": 0, "text": "work"})
    assert not admitted.get("_admission_blocked"), admitted
    plain = queue.resume_budget_paused_task("plain")
    assert plain["ok"] is False and plain["error"] == "task_not_budget_paused"
    assert not plain.get("project_admission_hold")
    admitted["_project_admission_restore_hold"] = {"reason": ASSIGNMENT_UNPROVEN, "detail": "recorded detail"}

    again = queue.resume_budget_paused_task("plain")
    assert again["error"] == "task_not_budget_paused" and not again.get("ok")
    assert again["message"] == ("Resume refused: it has no pause that Resume can lift now. Check its current state. "
                                f"{UNPROVEN[0]}.{UNPROVEN[1]}")
    assert again["project_admission_hold"]["label"] == UNPROVEN[0]
    status, body = _resume_over_http("plain")  # the same refusal reaches the owner's press whole, a conflict
    assert status == 409 and body["error"] == "task_not_budget_paused" and body["message"] == again["message"]
    assert body["project_admission_hold"] == again["project_admission_hold"]
    assert body["project_admission_hold"]["explanation"] == f"{UNPROVEN[0]}.{UNPROVEN[1]}"


def test_a_parents_wait_shows_a_childs_project_hold_once_beside_its_stop_and_then_waits():
    """A child no start reaches by itself (``HOLD_LABELS``) is shown to a waiting parent once, as a fact apart from
    any stop (never in its place); once that view is delivered the same wait waits, and a change of either is new.
    A lookup the host retries by itself and a settled child interrupt no wait."""
    import json
    from types import SimpleNamespace

    from ouroboros import model_sleep

    parent = SimpleNamespace(task_id="lead")
    hold = project_hold_fact({"_project_admission_restore_hold": {"reason": ASSIGNMENT_UNPROVEN, "detail": "recorded"}})
    child = {"status": "scheduled", "project_admission_hold": hold}
    shown, = model_sleep.unshown_holds(parent, {"child": child})
    assert shown["project_admission_hold"] == {**hold, "explanation": f"{UNPROVEN[0]}.{UNPROVEN[1]}"}
    assert "state" not in shown and shown["task_id"] == "child"  # no stop is said where none stands
    model_sleep.acknowledge_hold_delivery(parent, json.dumps({"reason": "dependency_held", "held": [shown]}))
    assert model_sleep.unshown_holds(parent, {"child": child}) == []  # seen: the same wait now waits
    stop = {"state": "held", "cause": "pause", "scope": "member", "release": "owner", "identity": "0123456789abcdef"}
    both, = model_sleep.unshown_holds(parent, {"child": {**child, "current_stop": stop}})  # a new stop is new
    assert {key: both[key] for key in stop} == stop  # the stop keeps its own words, its identity among them
    assert both["project_admission_hold"]["reason"] == ASSIGNMENT_UNPROVEN
    # Seen once apart from that identity: the key of what was shown, a stop's identity beside its Project hold.
    assert "identity" not in shown and shown["observation_key"] == "project:" + ASSIGNMENT_UNPROVEN
    assert both["observation_key"] == stop["identity"] + "|project:" + ASSIGNMENT_UNPROVEN
    model_sleep.acknowledge_hold_delivery(parent, json.dumps({"held": [both]}))
    assert model_sleep.unshown_holds(parent, {"child": {**child, "current_stop": stop}}) == []
    alone, = model_sleep.unshown_holds(parent, {"child": {"status": "scheduled", "current_stop": stop}})
    assert alone == {"task_id": "child", **stop}  # a stop's own words alone, as before any Project hold was shown
    model_sleep.acknowledge_hold_delivery(parent, json.dumps({"held": [alone]}))
    assert model_sleep.unshown_holds(parent, {"child": {"status": "scheduled", "current_stop": stop}}) == []
    fresh = SimpleNamespace(task_id="lead")
    retried = project_hold_fact({"_project_admission_restore_hold": {"reason": "project_routing_fence_lookup_failed"}})
    assert model_sleep.unshown_holds(fresh, {"child": {**child, "project_admission_hold": retried}}) == []
    assert model_sleep.unshown_holds(fresh, {"child": {**child, "status": "completed"}}) == []
    # Its host already records its ending (the reaper kept the hold it was held for): the wait waits for that result,
    # and an independent stop standing beside it is still shown, alone.
    ending = project_hold_fact({"_project_admission_restore_hold": {"reason": ASSIGNMENT_UNPROVEN},
                                "_terminalization_retry": {"status": "failed"}})
    assert model_sleep.unshown_holds(fresh, {"child": {**child, "project_admission_hold": ending}}) == []
    stopped = {**child, "project_admission_hold": ending, "current_stop": stop}
    assert model_sleep.unshown_holds(fresh, {"child": stopped}) == [{"task_id": "child", **stop}]
