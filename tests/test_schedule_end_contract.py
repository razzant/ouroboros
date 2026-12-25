"""Where a schedule's end (``until``) enters: the CLI, the owner's HTTP doors and the agent tools.

Each door either keeps the end its caller asked for or refuses before any effect; none drops it in silence. The CLI
asks the core's own published contract (``GET /api/contract``) whether ``POST /api/schedules`` takes ``until`` before
sending one, since an older core ignores a field it does not know and would run the series without its end.
"""
from __future__ import annotations

import copy
import json
import re

import pytest

from tests._schedule_inputs import _clock, _gateway, _once_row, _owner_root, _write, q as _q

q = _q
END = "2099-01-01T13:00:00+00:00"
BODY = {"id": "report", "name": "Status report", "trigger": {"type": "cron", "expr": "*/5 * * * *"}, "timezone": "UTC",
        "task": {"type": "task", "text": "Write the status report"}}
ADD = ["schedule", "add", "--name", "report", "--cron", "*/5 * * * *"]


def _row(root, schedule_id="report"):
    from supervisor.queue_schedules import load_schedule_store

    return next(row for row in load_schedule_store(root)["tasks"] if row["id"] == schedule_id)


@pytest.mark.parametrize("new_end", ["2099-01-01T14:00:00+00:00", ""])
@pytest.mark.parametrize("cadence", ["*/5 * * * *", "*/2 * * * *"])
def test_http_omitting_enabled_keeps_a_bounded_series_paused_when_editing_its_end(q, new_end, cadence):
    client = _gateway(q.root)
    assert client.post("/api/schedules", json={**BODY, "until": END}).status_code == 200
    assert _row(q.root)["enabled"] is True
    assert client.post("/api/schedules/report/action", json={"action": "disable", "reason": "pause"}).json()["ok"]
    edit = {**BODY, "trigger": {"type": "cron", "expr": cadence}, "until": new_end}
    response = client.post("/api/schedules", json=edit)
    assert response.status_code == 200 and _row(q.root)["enabled"] is False
    assert _row(q.root).get("until", "") == new_end and _row(q.root)["trigger"] == edit["trigger"]
    if new_end == "":  # duplicate save after the persisted end is already absent
        repeated = client.post("/api/schedules", json=edit)
        assert repeated.status_code == 200 and _row(q.root)["enabled"] is False
    assert client.post("/api/schedules", json={**BODY, "until": new_end, "enabled": None}).status_code == 400
    assert _row(q.root)["enabled"] is False
    assert client.post("/api/schedules", json={**BODY, "until": new_end, "enabled": True}).status_code == 200
    assert _row(q.root)["enabled"] is True


def test_http_unbounded_edits_keep_the_old_enabled_default_and_explicit_false_stays_effective(q):
    client = _gateway(q.root)
    assert client.post("/api/schedules", json={**BODY, "enabled": False}).status_code == 200
    assert _row(q.root)["enabled"] is False
    assert client.post("/api/schedules", json=BODY).status_code == 200
    assert _row(q.root)["enabled"] is True
    assert client.post("/api/schedules", json={**BODY, "until": END, "enabled": False}).status_code == 200
    assert _row(q.root)["until"] == END and _row(q.root)["enabled"] is False


@pytest.mark.parametrize("enabled", [{}, {"enabled": False}])
def test_http_consumed_one_shot_can_be_rearmed_as_a_bounded_series(q, enabled):
    _write(q.root, [_once_row(id=BODY["id"])])
    client = _gateway(q.root)
    assert client.get("/api/schedules").json()["tasks"][0]["status"] == "consumed"
    response = client.post("/api/schedules", json={**BODY, "until": END, **enabled})
    assert response.status_code == 200, response.json()
    row = _row(q.root)
    assert row["until"] == END and row["trigger"] == BODY["trigger"]
    assert row["enabled"] is enabled.get("enabled", True)
    assert "completed_at" not in row
    assert client.get("/api/schedules").json()["tasks"][0]["status"] == ("disabled" if enabled else "active")


def _published():
    """The document this core serves at ``GET /api/contract``, as clients read it."""
    from ouroboros.gateway.schema import contract_document

    return copy.deepcopy(contract_document())


def _older_core():
    """The same document from a core whose schedule request has no ``until``."""
    document = _published()
    [entry] = [item for item in document["http"] if (item["method"], item["path"]) == ("POST", "/api/schedules")]
    for name in entry["request"]["schemas"]:
        document["schemas"][name]["properties"].pop("until")
    return document


def _cli(monkeypatch, contract):
    """``ouroboros.cli`` on a fake client; ``contract`` answers ``GET /api/contract`` (an exception is raised)."""
    from ouroboros import cli

    sent = []

    def request(method, path, body=None):
        sent.append((method, path, body))
        if (method, path) == ("GET", "/api/contract"):
            if isinstance(contract, Exception):
                raise contract
            return contract
        return {"ok": True}

    monkeypatch.setattr(cli, "_client", lambda args: type("Client", (), {"request": staticmethod(request)})())
    return cli, sent


def test_the_cli_sends_an_end_only_to_a_core_that_publishes_it(monkeypatch, capsys):
    cli, sent = _cli(monkeypatch, _published())
    assert cli.main([*ADD, "--until", END, "Write the status report"]) == 0
    assert [(method, path) for method, path, _ in sent] == [("GET", "/api/contract"), ("POST", "/api/schedules")]
    assert sent[-1][2]["until"] == END and sent[-1][2]["trigger"] == {"type": "cron", "expr": "*/5 * * * *"}


@pytest.mark.parametrize(("contract", "words"), [
    (_older_core(), "takes no until"),
    (None, "could not confirm"),  # an answer that is no contract
    ({"http": [], "schemas": {}}, "could not confirm"),  # a contract without the schedule request
    (RuntimeError("HTTP 404: Not Found"), "could not confirm"),  # a core older than the published contract
])
def test_the_cli_refuses_an_end_an_older_or_unknown_core_would_drop(monkeypatch, capsys, contract, words):
    cli, sent = _cli(monkeypatch, contract)
    assert cli.main([*ADD, "--until", END, "Write the status report"]) == 2
    error = capsys.readouterr().err
    assert words in error and "nothing was sent" in error and "leave the end out" not in error
    assert [method for method, _, _ in sent if method == "POST"] == [], "zero POST"


def test_the_cli_adds_an_endless_series_without_asking(monkeypatch):
    cli, sent = _cli(monkeypatch, RuntimeError("an unwanted GET /api/contract"))
    assert cli.main([*ADD, "Write the status report"]) == 0
    assert [(method, path, body["until"]) for method, path, body in sent] == [("POST", "/api/schedules", "")]


@pytest.mark.parametrize("fields", [
    {"until": None}, {"until": 5},
    {"trigger": {"type": "once", "run_at": "2099-01-01T12:00:00+00:00", "until": END}},
    {"trigger": {"type": "watch", "max_runs": 3, "until": END}},
    {"trigger": {"type": "watch", "max_runs": 3}, "until": END},
    {"trigger": {"type": "once", "run_at": "2099-01-01T12:00:00+00:00"}, "until": END},
    {"trigger": {"type": "watch", "max_runs": 3}, "until": ""},
    {"trigger": {"type": "once", "run_at": "2099-01-01T12:00:00+00:00"}, "until": ""},
    {"until": "2099-01-01T12:00:00-02:90"},
    {"until": "2099-01-01T12:00:00.1234567Z"},
])
def test_the_http_door_refuses_invalid_ends_before_the_write_path(q, fields):
    client = _gateway(q.root)
    assert client.post("/api/schedules", json={**BODY, "until": END}).json()["schedule"]["until"] == END
    before = _row(q.root)
    answer = client.post("/api/schedules", json={**BODY, **fields})
    assert answer.status_code == 400 and "operation_id" not in answer.json(), answer.json()
    assert _row(q.root) == before


@pytest.mark.parametrize("digits", ["1", "12", "123", "1234", "12345", "123456"])
def test_absolute_end_preserves_all_supported_fractional_digits(digits):
    from ouroboros.schedule_contract import normalize_until

    suffix = digits.ljust(6, "0")
    assert normalize_until(f"2099-01-01T12:00:00.{digits}+03:30") == f"2099-01-01T08:30:00.{suffix}+00:00"
    assert normalize_until(f"2099-01-01T12:00:00.{digits}Z") == f"2099-01-01T12:00:00.{suffix}+00:00"


def test_an_http_action_refuses_an_end_and_changes_nothing(q):
    client = _gateway(q.root)
    assert client.post("/api/schedules", json=BODY).status_code == 200
    assert client.post("/api/schedules/report/action", json={"action": "disable", "reason": "pause"}).status_code == 200
    refused = client.post("/api/schedules/report/action", json={"action": "restore", "reason": "go on", "until": END})
    assert refused.status_code == 400 and "give the end there first, then restore" in refused.json()["error"]
    row = _row(q.root)
    assert row["enabled"] is False and "until" not in row


def test_history_only_is_an_optional_boolean_in_the_published_action_contract():
    document = _published()
    [entry] = [item for item in document["http"] if (item["method"], item["path"]) ==
               ("POST", "/api/schedules/{schedule_id}/action")]
    schema = document["schemas"][entry["request"]["schemas"][0]]
    assert schema["properties"]["history_only"]["type"] == "boolean"
    assert "history_only" not in schema.get("required", [])


@pytest.mark.parametrize("fields", [{"history_only": "true"}, {"history_only": None},
                                   {"history_only": True, "action": "delete"},
                                   {"history_only": True, "relation": "independent"}])
def test_http_refuses_an_invalid_history_only_request_without_a_write(q, fields):
    client = _gateway(q.root)
    assert client.post("/api/schedules", json={**BODY, "until": END}).json()["ok"]
    before = _row(q.root)
    answer = client.post("/api/schedules/report/action", json={"action": "restore", "reason": "review", **fields})
    assert answer.status_code == 400 and "history_only" in answer.json()["error"], answer.json()
    assert _row(q.root) == before


@pytest.mark.parametrize("held", [False, True], ids=["withdrawal", "exact-hold"])
@pytest.mark.parametrize("extend", [False, True], ids=["still-ended", "extended-after-reading"])
def test_history_only_restore_rechecks_the_current_offer_at_the_http_door(q, held, extend):
    from ouroboros.task_results import write_task_result
    from supervisor.followup_policy import _hold_id

    ended = "2000-01-01T00:00:00+00:00"
    row = {**BODY, "enabled": False, "until": ended}
    body = {"action": "restore", "reason": "review", "history_only": True}
    if held:
        origin = "fictional-report-root"
        billing = {"billing_group_id": origin, "billing_group_limit_usd": 10.0,
                   "billing_group_limit_source": "initial_task_admission", "billing_group_limit_revision": "fictional"}
        stop = {"control_id": "fictional-stop", "source": "http_single", "requested_at": ended}
        write_task_result(q.root, origin, "cancelled", root_task_id=origin, followup_stop=stop, billing_group=billing)
        row.update(source="task_followup", followup_origin={"task_id": origin, "root_task_id": origin},
                   followup_relation={"kind": "related", "billing_group": billing, "revision": "fictional"})
        controls = {f"stop:{origin}": stop["control_id"]}
        body["expected_hold_id"] = _hold_id(row, controls)
        row["followup_hold"] = {"hold_id": body["expected_hold_id"], "reason": "origin_stopped", "controls": controls}
    else:
        row["delete_requested_at"] = ended
    _write(q.root, [row])
    first, second = _gateway(q.root), _gateway(q.root)
    [old] = first.get("/api/schedules").json()["tasks"]
    assert old["status"] == ("consumed" if held else "delete_pending"), old
    if held:
        assert old["hold_persisted"] and old["followup_hold"]["hold_id"] == body["expected_hold_id"]
    else:
        assert old["withdrawal"]["ended"] and old["withdrawal"]["restorable"]
    if extend:
        edited = second.post("/api/schedules", json={**BODY, "until": END, "enabled": True})
        assert edited.status_code == 200 and edited.json()["ok"], edited.json()
    before = _row(q.root)
    url = "/api/schedules/report/action"
    response = first.post(url, json=body)
    assert response.status_code == 200
    result = response.json()
    if extend:
        assert (result["ok"], result["changed"], result["status"], result["audit"]) == (
            False, False, "restore_offer_changed", "not_written"), result
        assert _row(q.root) == before and "operation_id" not in result
        body.pop("history_only")  # explicitly choose the different, now-live action
        result = first.post(url, json=body).json()
    assert result["ok"] and result["status"] == ("hold_released" if held else "updated"), result
    [after] = first.get("/api/schedules").json()["tasks"]
    assert after["status"] == ("active" if extend else "consumed"), after
    assert after["enabled"] is extend and bool(after.get("next_run_at")) is extend, after


def _tools(tmp_path):
    from ouroboros.tools.followup import _handle_schedule_followup, _manage_schedules

    ctx = _owner_root(tmp_path, {"owner_ingress": True})
    ctx.current_chat_id, ctx.is_direct_chat = 1, True

    def create(**fields):
        return _handle_schedule_followup(ctx, **{"relation": "independent", "objective": "Write the status report",
                                                 "cron": "*/5 * * * *", "timezone": "UTC", **fields})

    def manage(action, **fields):
        return _manage_schedules(ctx, action=action, **fields)

    return create, manage


@pytest.mark.parametrize("action", ["restore", "disable", "delete"])
def test_a_lifecycle_action_refuses_an_end_before_any_effect(q, tmp_path, action):
    create, manage = _tools(tmp_path)
    assert create().startswith("FOLLOWUP_SCHEDULED")
    [row] = json.loads(manage("list"))["tasks"]
    if action == "restore":
        manage("disable", schedule_id=row["id"], reason="pause")
    before = _row(tmp_path / "data", row["id"])
    refused = manage(action, schedule_id=row["id"], reason="the human asked", until=END)
    assert "until is set by update" in refused and "update with until, then restore" in refused
    assert "Nothing changed" in refused and _row(tmp_path / "data", row["id"]) == before


def test_a_paused_endless_series_gets_its_end_by_update_then_restore(q, tmp_path):
    create, manage = _tools(tmp_path)
    create()
    [row] = json.loads(manage("list"))["tasks"]
    sid = row["id"]
    manage("disable", schedule_id=sid, reason="pause")
    assert json.loads(manage("update", schedule_id=sid, reason="for an hour", until=END))["schedule"]["until"] == END
    restored = json.loads(manage("restore", schedule_id=sid, reason="go on"))
    assert restored["changed"] is True
    row = _row(tmp_path / "data", sid)
    assert row["enabled"] is True and row["until"] == END


def test_an_update_refuses_an_end_beside_a_one_time_instant(q, tmp_path):
    create, manage = _tools(tmp_path)
    create(until=END)
    [row] = json.loads(manage("list"))["tasks"]
    refused = manage("update", schedule_id=row["id"], reason="r", until=END, cron="", run_at="2099-01-02T00:00:00Z")
    assert "FOLLOWUP_UNTIL_NOT_RECURRING" in refused and "Nothing changed" in refused
    assert _row(tmp_path / "data", row["id"])["trigger"]["type"] == "cron"


@pytest.mark.parametrize("notify", [False, True])
def test_create_receipt_counts_only_unfinished_followups_before_sweep(q, monkeypatch, tmp_path, notify):
    clock = _clock(monkeypatch)
    create, manage = _tools(tmp_path)
    end = "2026-09-27T12:10:00+00:00"
    first = create(until=end, notify=notify)
    assert re.search(r"pending follow-ups for this task: 1\b", first, re.I), first
    [stored] = json.loads(manage("list"))["tasks"]

    clock.instant = clock.fromisoformat(end)
    expired = _row(q.root, stored["id"])
    assert expired["enabled"] is True and not expired.get("completed_at")  # no sweep has written retirement
    second = create(notify=notify)
    assert re.search(r"pending follow-ups for this task: 1\b", second, re.I), second


def test_a_series_past_its_end_waits_for_no_own_time(monkeypatch, tmp_path):
    from supervisor import consciousness_carriers
    from ouroboros.tools.followup import _own_time_status

    monkeypatch.setattr(consciousness_carriers, "observe_own_time", lambda root: "off")
    row = {"id": "mind", "enabled": True, "trigger": {"type": "cron", "expr": "*/5 * * * *"}}
    assert _own_time_status(tmp_path, row, True) == "off"
    assert _own_time_status(tmp_path, {**row, "until": "2020-01-01T00:00:00+00:00"}, True) is None
