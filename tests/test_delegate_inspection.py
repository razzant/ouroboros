"""What a supervisor sees of a live run's actions when it looks (``delegate_progress.observed_activity``).

The engine's own rows (``fixtures/claudexor_timeline_facts``: one fictitious run read plain and with
``includeTimelineFacts=true``, its provenance beside it) and invented rows are served by fake engines to the real
addressed read (``tools.delegate._read_run``) of a wake published by the real ``delegate_supervision._publish``.
Each guard sits beside the case it lets through: one read, typed facts only where the catalog announces them,
counts of one bounded snapshot and never a zero for the unreported, no command or output text in the new fields,
a question never yields to the activity, and an inspection keeps what its read said (a refusal included).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from datetime import datetime, timedelta, timezone

import pytest

from ouroboros import delegate_progress
from ouroboros.delegate_progress import activity_source, observed_activity
from ouroboros.gateways.claudexor import ClaudexorGateway  # the class, bound before this suite's stub
from ouroboros.remote_engines import RemoteEngineGateway
from tests._run_wait_shared import _nanny, _run
from tests._stub_delegate_engines import stub_delegate_engines as stub_delegate_engines  # noqa: F401

_SECRET = "sk-invented-0000SECRETVALUE"
_FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "claudexor_timeline_facts"
_OPT_IN = ("harnessEventType", "toolStatus", "toolExitCode", "contextKind")
_CATALOG = [{"id": "get:runs.id", "method": "GET", "path": "/v2/runs/:id",
             "parameters": [{"name": "includeTimelineFacts", "location": "query"}]}]


def _recorded(kind):
    return json.loads((_FIXTURE / f"timeline-{kind}.json").read_text(encoding="utf-8"))


def _row(kind, *, tool=None, status=None, exit_code=None, context=None, attempt="a01"):
    """One typed timeline row as the engine serves it; title/detail/target/errorSummary carry an invented secret."""
    return {"type": "harness.event", "ts": "2026-12-04T00:00:00Z", "harnessId": "codex", "attemptId": attempt,
            "title": f"{tool or kind} {_SECRET}", "detail": f"stdout {_SECRET}", "severity": "info",
            "toolName": tool, "target": f"curl -H 'Authorization: {_SECRET}'", "errorSummary": f"failed {_SECRET}",
            "harnessEventType": kind, "toolStatus": status, "toolExitCode": exit_code, "contextKind": context}


def _typed_rows():
    return [_row("tool_call", tool="shell"), _row("tool_result", tool="shell", status="ok", exit_code=0),
            _row("tool_call", tool="read_file"), _row("tool_result", tool="read_file", status="error"),
            _row("status", context="compaction_completed"), _row("tool_call", tool="shell"),
            _row("tool_result", tool="shell", status=None), _row("context", context="compaction_completed")]


def _legacy(tool=None, severity="info", **typed):
    """An older engine's row: no typed fact unless given; its title, target and error text secret."""
    return {"type": "harness.event", "harnessId": "codex", "attemptId": "a01", "toolName": tool, "severity": severity,
            "title": f"{tool} {_SECRET}", "detail": f"stdout {_SECRET}", "target": f"cat ~/.env {_SECRET}",
            "errorSummary": f"denied {_SECRET}", **typed}


def _question(iid="int-1", text="Which port should the server use?"):
    return {"interactionId": iid, "runId": "run-1", "attemptId": "a01", "harnessId": "claude",
            "sourceTool": "AskUserQuestion", "requestedAt": "2026-12-04T10:00:00Z", "timeoutAt": "2026-12-04T10:15:00Z",
            "questions": [{"id": "q1", "question": text, "header": "Port", "multi_select": False,
                           "options": [{"label": "8080", "description": "the default"}]}]}


class _Engine:
    """A fake engine that answers plain detail reads and nothing else (no journal, no window, no catalog)."""

    engine_version = "9.9.9"

    def __init__(self, rows, last_seq=6, state="running", pending=()):
        self.detail = {"summary": {"runId": "run-1", "state": state, "waitingOnUser": bool(pending)},
                       "lastSeq": last_seq, "timeline": rows, "pendingInteractions": list(pending)}
        self.reads = []

    def get_run(self, run_id, *, timeout_sec=None):
        self.reads.append("plain")
        return json.loads(json.dumps(self.detail))

    def open_run_events(self, *_a, **_kw):
        pytest.fail("a wake's read must not read the run's journal")

    def close(self):
        pass

    def __getattr__(self, _name):
        return lambda *_a, **_k: {}


class _Announced(_Engine):
    """An engine whose catalog announces the run detail's typed-facts opt-in."""

    def operations(self, *, timeout_sec=None):
        self.reads.append("catalog")
        return _CATALOG

    def get_run_with_timeline_facts(self, run_id, *, timeout_sec=None):
        self.reads.append("facts")
        return json.loads(json.dumps(self.detail))


@pytest.fixture
def engine(monkeypatch):
    from ouroboros import delegate_supervision as ds

    holder = {}
    monkeypatch.setattr(ds, "_loop_gateway", lambda _entry=None: holder["engine"])
    return holder


def _ctx(tmp_path):
    ctx, _limit = _nanny(tmp_path)
    _run(tmp_path, "run-1")
    return ctx


def _publish(ctx, *, woke_by="", checkpoint="", since_seq=None):
    from ouroboros import delegate_supervision as ds

    descriptor = {"tool": "delegate_wait", "runs": ["run-1"],
                  **({"checkpoint": {"reason": checkpoint}} if checkpoint else {}),
                  **({"since_seq": since_seq} if since_seq is not None else {})}
    return json.loads(ds._publish(ctx, descriptor, woke_by).text)


def _source(ctx, ref):
    from ouroboros.artifacts import read_actor_source_bytes, task_id_for_artifacts

    return json.loads(read_actor_source_bytes(pathlib.Path(ctx.drive_root), task_id_for_artifacts(ctx), ref))


def test_the_engines_recorded_rows_give_counts_and_codes_only_with_the_opt_in():
    provenance = json.loads((_FIXTURE / "provenance.json").read_text(encoding="utf-8"))
    for name, digest in provenance["files"].items():
        assert hashlib.sha256((_FIXTURE / name).read_bytes()).hexdigest() == digest, f"{name} is the recorded bytes"
    typed, plain = _recorded("true"), _recorded("plain")
    assert [{k: v for k, v in row.items() if k not in _OPT_IN} for row in typed] == plain, "the opt-in adds facts only"
    call, base = {"type": "tool_call", "tool": "command", "attempt": "a01"}, {"tool": "command", "attempt": "a01"}
    assert observed_activity({"timeline": typed}, facts="requested") == {
        "extent": "run_detail_timeline_snapshot", "rows": 9, "earlier_rows": "not_reported_in_snapshot",
        "tool_call_rows": 2, "tool_result_rows": 2, "result_status_rows": {"error": 1, "ok": 1},
        "tool_rows": [{**call, "severity": "info"}, {**call, "type": "tool_result", "status": "ok", "severity": "info",
                                                     "exit_code": 0},
                      {**call, "severity": "info"}, {**call, "type": "tool_result", "status": "error",
                                                     "severity": "error", "exit_code": 2}],
        "compaction_completed_rows": 1}, "a missing toolStatus is never ok; no status is read from text or code"
    released = observed_activity({"timeline": plain}, facts="not_announced")
    assert released == {"extent": "run_detail_timeline_snapshot", "rows": 9,
                        "earlier_rows": "not_reported_in_snapshot", "typed_fields": "not_announced",
                        "untyped_tool_rows": 4, "tool_rows": [{**base, "severity": severity} for severity in
                                                              ("info", "info", "info", "error")]}, "no zero counts"
    assert observed_activity({"timeline": plain}, facts="requested")["typed_fields"] == "not_reported_in_snapshot"
    text = json.dumps([observed_activity({"timeline": typed}), released])
    assert "fixture-tool" not in text and "fixture check failed" not in text, "no command or output text"


def test_typed_rows_are_shown_one_by_one_and_counted_per_snapshot():
    activity = observed_activity({"timeline": _typed_rows()})
    assert activity["extent"] == "run_detail_timeline_snapshot" and activity["rows"] == 8
    assert activity["tool_call_rows"] == 3 and activity["tool_result_rows"] == 3
    assert activity["result_status_rows"] == {"error": 1, "ok": 1, "unreported": 1}
    assert activity["compaction_completed_rows"] == 2
    assert activity["tool_rows"][:2] == [{"type": "tool_call", "tool": "shell", "severity": "info", "attempt": "a01"},
                                         {"type": "tool_result", "tool": "shell", "status": "ok", "severity": "info",
                                          "attempt": "a01", "exit_code": 0}]
    assert _SECRET not in json.dumps(activity), "no title, detail, target, error summary or output is copied"


def test_untyped_rows_keep_tool_and_severity_and_say_why_nothing_else_is_counted():
    """Before: a row whose harnessEventType was null or empty was counted as typed, so it reported zero calls."""
    rows = [_legacy("Read"), _legacy("Read", "error", harnessEventType=None), _legacy(harnessEventType=""),
            _legacy("Bash", harnessEventType="", toolStatus=None)]
    for facts, why in (("not_announced", "not_announced"), ("catalog_unread", "catalog_unread"),
                       ("requested", "not_reported_in_snapshot"), ("", "not_reported_in_snapshot")):
        activity = observed_activity({"timeline": rows}, facts=facts)
        assert activity == {"extent": "run_detail_timeline_snapshot", "rows": 4,
                            "earlier_rows": "not_reported_in_snapshot", "typed_fields": why, "untyped_tool_rows": 3,
                            "tool_rows": [{"tool": "Read", "severity": "info", "attempt": "a01"},
                                          {"tool": "Read", "severity": "error", "attempt": "a01"},
                                          {"tool": "Bash", "severity": "info", "attempt": "a01"}]}, facts
    mixed = observed_activity({"timeline": [_legacy("Read", "error")] + _typed_rows()[:2]})
    assert (mixed["tool_call_rows"], mixed["tool_result_rows"], mixed["untyped_tool_rows"]) == (1, 1, 1)
    assert "compaction_completed_rows" not in mixed and _SECRET not in json.dumps(mixed)
    assert observed_activity({"timeline": []})["typed_fields"] == "no_rows"
    assert observed_activity({}) == {"extent": "run_detail_timeline_snapshot", "timeline": "absent"}


def test_a_long_snapshot_shows_its_last_rows_and_keeps_the_whole_set_readable(tmp_path):
    """Before: a shown row and its name were cut to a fixed length and the rows before them were only counted."""
    ctx, long_name = _ctx(tmp_path), "mcp__invented__" + "n" * 2000
    rows = [_row("tool_call", tool=f"t{i}") for i in range(29)] + [_row("tool_call", tool=long_name)]
    activity = observed_activity({"timeline": rows}, stage=activity_source(ctx, "run-1"))
    assert activity["tool_call_rows"] == 30 and len(activity["tool_rows"]) == 12 and activity["tool_rows_omitted"] == 18
    shown = activity["tool_rows"][-1]["tool"]
    assert shown.startswith("mcp__invented__nnn") and shown != long_name, "a long value shows under the bound"
    source = _source(ctx, activity["tool_rows_source"])
    assert [row["tool"] for row in source["tool_rows"]] == [f"t{i}" for i in range(29)] + [long_name], "exact, whole"
    assert _SECRET not in json.dumps(source)
    assert "tool_rows_source" not in observed_activity({"timeline": rows[:3]}, stage=lambda _t: pytest.fail("staged"))
    assert observed_activity({"timeline": rows})["tool_rows_source"] == {"state": "not_staged"}
    broken = observed_activity({"timeline": rows}, stage=lambda _t: 1 / 0)
    assert broken["tool_rows_source"] == {"state": "unavailable", "reason": "ZeroDivisionError"}


def test_the_activity_takes_only_the_room_left():
    """Before: with no room even for its state the key was dropped, and a timer inspection then called the answered
    snapshot missing; now the state stays past the limit (the wake then spills whole to its source)."""
    payload = {"question": "q" * 100}
    whole, compact, kept = {"tool_rows": ["w" * 400]}, {"rows": 1, "tool_rows_source": "s" * 100}, {"state": "there"}

    def size(activity):
        return len(json.dumps({**payload, **({"observed_activity": activity} if activity else {})}, indent=2))

    for limit, shown in ((size(whole), whole), (size(whole) - 1, compact), (size(compact) - 1, kept),
                         (size(kept) - 1, kept)):
        out = dict(payload)
        delegate_progress.fit_activity(out, whole, lambda: compact, limit, "there")
        assert out.get("observed_activity") == shown and out["question"] == payload["question"], limit


class _Wire:
    """One engine behind the real client (``ClaudexorGateway`` on ``httpx.MockTransport``): each request's method,
    path and query recorded; the run detail served plain or, asked, with its typed facts (the recorded fixture)."""

    def __init__(self, tmp_path, catalog):
        from uuid import uuid4

        from ouroboros.gateways.claudexor import DaemonEndpoint
        from ouroboros.gateways.claudexor_metadata import descriptor_stamp

        descriptor = tmp_path / "control-api.json"
        descriptor.write_text("{}", encoding="utf-8")
        self.endpoint = DaemonEndpoint("127.0.0.1", 1, "fixture-token", descriptor_path=str(descriptor),
                                       descriptor_identity=descriptor_stamp(descriptor))
        self.catalog, self.urls, self.sha = catalog, [], uuid4().hex  # a build no other suite's memo answers for

    def respond(self, request):
        import httpx

        from ouroboros.gateways.claudexor import CLAUDEXOR_MIN_VERSION, CLAUDEXOR_PROTOCOL_MAJOR

        path = request.url.path
        self.urls.append((request.method, request.url.raw_path.decode()))
        if path == "/v2/handshake":
            return httpx.Response(200, json={"compatible": True, "protocolMajor": CLAUDEXOR_PROTOCOL_MAJOR,
                                             "engine": {"version": CLAUDEXOR_MIN_VERSION, "sha": self.sha}})
        if path == "/v2/agent-capabilities":
            return httpx.Response(200, json={"harnesses": [{"id": "route", "liveInput": "none"}]})
        if path == "/v2/operations":
            return (httpx.Response(200, json={"operations": self.catalog}) if self.catalog is not None else
                    httpx.Response(503, json={"code": "catalog_unavailable", "message": "invented"}))
        assert path == "/v2/runs/run-1", path
        typed = request.url.params.get("includeTimelineFacts") == "true"
        return httpx.Response(200, json={"summary": {"runId": "run-1", "state": "running"}, "lastSeq": 11,
                                         "timeline": _recorded("true" if typed else "plain")})

    def gateway(self):
        import httpx

        gateway = ClaudexorGateway(self.endpoint)
        gateway._client.close()
        gateway._client = httpx.Client(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(self.respond))
        return gateway


_SILENT = [{**_CATALOG[0], "parameters": [{"name": "includeEarlierAssistantOutput", "location": "query"}]}]


@pytest.mark.parametrize("catalog,query,typed_fields", [(_CATALOG, "?includeTimelineFacts=true", None),
                                                        (_SILENT, "", "not_announced"),
                                                        (None, "", "catalog_unread")])
def test_a_cold_inspection_reads_only_the_run_and_a_catalog_already_read_decides_the_opt_in(
        tmp_path, engine, catalog, query, typed_fields):
    """Before: a wake on a cold worker sent GET /v2/operations ahead of the one run read it was asked for (the old
    suite filtered that call out). Now the read uses only the catalog this process already read for the engine's
    descriptor generation, here warmed by an ordinary route question (``route_listed``) between wakes, else
    reads plain and says why. Every request of each wake is listed: the cold one, a timer look at the cursor, then
    an ordinary wake."""
    from ouroboros import delegate_supervision as ds
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.gateways.claudexor_run_events import RUN_EVENTS_OPERATION, route_listed

    ctx, wire = _ctx(tmp_path), _Wire(tmp_path, catalog)
    engine["engine"] = wire.gateway()
    cold = _publish(ctx)
    assert wire.urls == [("GET", "/v2/agent-capabilities"), ("POST", "/v2/handshake"), ("GET", "/v2/runs/run-1")]
    assert cold["observed_activity"]["typed_fields"] == "catalog_unread" and cold["observed_activity"]["rows"] == 9
    assert cold["timeline_tail"][4]["title"] == "tool_result: error: fixture check failed: 1 item", "as before"
    assert ds.acknowledge_pending_wake(ctx, cold)
    wire.urls.clear()
    reader = wire.gateway()
    reader.handshake(timeout_sec=5)
    try:
        route_listed(reader, RUN_EVENTS_OPERATION, timeout_sec=5)
    except ClaudexorUnavailable:
        assert catalog is None, "an unanswered catalog propagates typed, as the route question always did"
    reader.close()
    assert wire.urls == [("POST", "/v2/handshake"), ("GET", "/v2/operations")], "the route question's own reads"
    for woke_by, checkpoint in (("timeout", "is it moving"), ("", "")):
        wire.urls.clear()
        engine["engine"] = wire.gateway()
        wake = _publish(ctx, woke_by=woke_by, checkpoint=checkpoint, since_seq=11)
        assert wire.urls == [*([("GET", "/v2/agent-capabilities")] if checkpoint else []), ("POST", "/v2/handshake"),
                             ("GET", f"/v2/runs/run-1{query}")], (checkpoint, wire.urls)
        assert wake["status"] == ("inspection_checkpoint" if checkpoint else "no_progress"), wake["status"]
        assert wake["last_seq"] == 11 and (wake.get("observed_status") == "no_progress") is bool(checkpoint)
        activity = wake["observed_activity"]
        if typed_fields is None:
            counts = (activity["tool_call_rows"], activity["tool_result_rows"], activity["compaction_completed_rows"])
            assert counts == (2, 2, 1) and "fixture" not in json.dumps(activity)
        else:
            assert activity["typed_fields"] == typed_fields and "tool_call_rows" not in activity
        assert ds.acknowledge_pending_wake(ctx, wake)


def test_a_released_engines_wake_reads_plain_and_says_why_nothing_is_typed(tmp_path, engine):
    ctx = _ctx(tmp_path)
    engine["engine"] = _Engine(_recorded("plain"), last_seq=11)
    wake = _publish(ctx)
    assert engine["engine"].reads == ["plain"] and wake["observed_activity"]["typed_fields"] == "not_announced"
    assert "tool_call_rows" not in wake["observed_activity"] and "compaction_completed_rows" not in wake["observed_activity"]
    assert wake["timeline_tail"][4]["title"] == "tool_result: error: fixture check failed: 1 item"


def test_a_one_shot_inspection_keeps_its_reads_facts_and_no_timeline_text(tmp_path, engine):
    """Before: the checkpoint replaced the read with its reason and last_seq; the snapshot was read and dropped."""
    ctx = _ctx(tmp_path)
    engine["engine"] = _Engine(_typed_rows(), last_seq=6)
    wake = _publish(ctx, woke_by="timeout", checkpoint="is the patch moving")
    assert wake["status"] == "inspection_checkpoint" and wake["reason"] == "is the patch moving"
    assert wake["observed_status"] == "progress" and wake["state"] == "running" and wake["last_seq"] == 6
    assert wake["observed_activity"]["tool_call_rows"] == 3
    assert wake["observed_activity"]["compaction_completed_rows"] == 2
    assert "timeline_tail" not in wake and _SECRET not in json.dumps(wake), "no text the old inspection never showed"


def test_a_zero_last_seq_is_not_replaced_by_the_cursor(tmp_path, engine):
    """Before: ``int(last_seq or cursor)`` turned a read's 0 into the wake's cursor, 6."""
    ctx = _ctx(tmp_path)
    engine["engine"] = _Engine(_typed_rows(), last_seq=0)
    wake = _publish(ctx, woke_by="timeout", checkpoint="look", since_seq=6)
    assert (wake["status"], wake["observed_status"], wake["last_seq"]) == ("inspection_checkpoint", "no_progress", 0)


def test_a_quiet_inspection_keeps_the_reads_own_reason(tmp_path, engine):
    from ouroboros import delegate_supervision as ds

    ctx = _ctx(tmp_path)
    engine["engine"] = _Engine(_typed_rows(), last_seq=6)
    assert ds.acknowledge_pending_wake(ctx, _publish(ctx))
    wake = _publish(ctx, woke_by="timeout", checkpoint="look")  # the journal did not move past the cursor
    assert wake["observed_status"] == "no_progress"
    assert wake["observed_reason"] == "non_terminal_and_no_new_session_events_since_cursor"
    assert wake["observed_activity"]["rows"] == 8, "the same bounded snapshot, said as a snapshot"


def test_an_inspection_whose_read_did_not_answer_says_the_snapshot_is_missing(tmp_path, engine):
    """Before: the inspection carried the read's waited_sec, a quiet fact every other quiet wake drops."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    class Silent(_Engine):
        def get_run(self, run_id, **_kw):
            raise ClaudexorUnavailable("daemon_unreachable", "invented: nothing answered",
                                       observation_timeout=True, observation_reason="daemon_unreachable")

    ctx = _ctx(tmp_path)
    engine["engine"] = Silent([])
    wake = _publish(ctx, woke_by="timeout", checkpoint="look")
    assert wake["status"] == "inspection_checkpoint" and wake["observed_status"] == "observation_pending"
    assert wake["observed_reason"] == "daemon_unreachable" and wake["observed_activity"] == {"extent": "missing"}
    assert "waited_sec" not in wake and "quiet_for_sec" not in wake


def test_an_inspection_of_a_run_paused_on_a_shown_question_keeps_the_paused_note(tmp_path, engine, monkeypatch):
    from ouroboros import delegate_interactions
    from ouroboros.delegate_progress import paused_note

    ctx = _ctx(tmp_path)
    engine["engine"] = _Engine(_typed_rows(), pending=[_question()])
    monkeypatch.setitem(delegate_interactions._REPORTED_INTERACTIONS, "run-1", frozenset({"int-1"}))  # seen before
    wake = _publish(ctx, woke_by="timeout", checkpoint="still paused?")
    assert wake["status"] == "inspection_checkpoint" and wake["waiting_on_user"] is True
    assert wake["note"] == paused_note(wake["pending_interactions"], async_only=False) and "PAUSED" in wake["note"]


@pytest.mark.parametrize("woke_by,consumed", [("timeout", "scheduled_checkpoint"), ("", "real_event")])
def test_a_refused_read_stays_whole_and_the_timer_says_it_was_the_look(tmp_path, engine, woke_by, consumed):
    """Before: the timer replaced a refused read with a bare checkpoint: no status, ok, host_code or detail."""
    from ouroboros import delegate_custody as custody
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    class Refusing(_Engine):
        def get_run(self, run_id, **_kw):
            raise ClaudexorUnavailable("daemon_not_discovered", "invented: no engine answered")

    ctx = _ctx(tmp_path)
    engine["engine"] = Refusing([])
    wake = _publish(ctx, woke_by=woke_by, checkpoint="look")
    assert (wake["status"], wake["ok"], wake["reason"]) == ("refused", False, "daemon_not_discovered")
    assert wake["detail"] == "invented: no engine answered" and wake["host_code"]
    assert wake.get("inspection_checkpoint") == ({"reason": "look"} if consumed == "scheduled_checkpoint" else None)
    events = [json.loads(line) for line in
              custody.event_log_path(custody.custody_root(ctx)).read_text(encoding="utf-8").splitlines()]
    [event] = [event for event in events if event["type"] == "delegate_supervision_checkpoint_consumed"]
    assert (event["consumed_by"], event["reason"]) == (consumed, "look")


def test_a_new_question_wake_carries_the_activity_beside_the_whole_question(tmp_path, engine):
    ctx = _ctx(tmp_path)
    engine["engine"] = _Engine(_typed_rows(), pending=[_question()])
    wake = _publish(ctx)
    assert wake["status"] == "waiting_on_user" and engine["engine"].reads == ["plain"]
    assert wake["pending_interactions"][0]["questions"][0]["question"] == "Which port should the server use?"
    assert wake["observed_activity"]["tool_result_rows"] == 3 and len(wake["observed_activity"]["tool_rows"]) == 6


def _question_payloads(ctx, detail):
    from ouroboros import delegate_interactions
    from ouroboros.gateways.claudexor import pending_interactions

    pending = pending_interactions(detail)
    before = delegate_interactions._waiting_on_user_payload(ctx, "run-1", "running", 6, pending)
    after = delegate_interactions._waiting_on_user_payload(ctx, "run-1", "running", 6, pending, detail=detail,
                                                           facts="requested")
    return json.loads(before), json.loads(after)


def _room():
    from ouroboros.delegate_interactions import _PAYLOAD_ENVELOPE_HEADROOM
    from ouroboros.tool_capabilities import tool_result_limit

    return tool_result_limit("delegate_wait") - _PAYLOAD_ENVELOPE_HEADROOM


def test_a_spilled_question_set_keeps_its_preview_and_its_artifact_holds_the_activity(tmp_path):
    ctx = _ctx(tmp_path)
    detail = {"summary": {"state": "running", "waitingOnUser": True},
              "timeline": [_row("tool_call", tool=f"t{i}") for i in range(30)],
              "pendingInteractions": [_question(f"int-{i}", f"Part {i}? " + "x" * 900) for i in range(24)]}
    before, after = _question_payloads(ctx, detail)
    assert after["pending_interactions"] == before["pending_interactions"], "no question row yields to the activity"
    assert after["interactions_omitted"] == before["interactions_omitted"] > 0
    staged = json.loads(pathlib.Path(after["interactions_delivery"]["artifact"]["abs_path"]).read_text(encoding="utf-8"))
    assert len(staged["pending_interactions"]) == 24
    assert staged["observed_activity"] == observed_activity(detail, facts="requested", stage=activity_source(ctx, "run-1"))
    inline = after["observed_activity"]
    assert inline == {"state": "in_interactions_artifact"} or (
        inline.get("tool_rows_source") == staged["observed_activity"]["tool_rows_source"]), inline
    assert len(json.dumps(after, ensure_ascii=False, indent=2)) <= _room()


@pytest.mark.parametrize("left", [150, 0])
def test_whole_questions_near_the_limit_keep_every_byte_and_the_activity_at_its_address(tmp_path, left):
    from ouroboros.delegate_interactions import _PAYLOAD_ENVELOPE_HEADROOM

    ctx = _ctx(tmp_path)
    detail = {"summary": {"state": "running", "waitingOnUser": True}, "timeline": _typed_rows()}
    detail["pendingInteractions"] = [_question(text="x" * 1000)]
    probe, _ = _question_payloads(ctx, detail)
    plain_size = len(json.dumps(probe, ensure_ascii=False, indent=2))
    detail["pendingInteractions"] = [_question(text="x" * (1000 + _room() - left - plain_size))]
    before, after = _question_payloads(ctx, detail)
    assert "interactions_delivery" not in before and len(json.dumps(before, ensure_ascii=False, indent=2)) == _room() - left
    assert {k: v for k, v in after.items() if k != "observed_activity"} == before, "the question and its ids first"
    assert after["pending_interactions"][0]["interaction_id"] == "int-1"
    kept = after["observed_activity"]
    assert kept["state"] == "withheld_for_the_questions" and kept["source"]["kind"] == "task_source"
    staged = _source(ctx, kept["source"])
    assert staged["observed_activity"] == observed_activity(detail, facts="requested", stage=activity_source(ctx, "run-1"))
    assert staged["observed_activity"]["compaction_completed_rows"] == 2 and staged["run_id"] == "run-1"
    assert len(json.dumps(after, ensure_ascii=False, indent=2)) <= _room() + _PAYLOAD_ENVELOPE_HEADROOM // 2


def test_a_withheld_activity_that_could_not_be_kept_says_so(tmp_path, monkeypatch):
    import ouroboros.artifacts as artifacts

    ctx = _ctx(tmp_path)
    detail = {"summary": {"state": "running", "waitingOnUser": True}, "timeline": _typed_rows()}
    detail["pendingInteractions"] = [_question(text="x" * 1000)]
    probe, _ = _question_payloads(ctx, detail)
    detail["pendingInteractions"] = [_question(text="x" * (1000 + _room() - 150 - len(json.dumps(probe, indent=2))))]

    def refuse(*_a, **_kw):
        raise OSError("invented: the store refused")

    monkeypatch.setattr(artifacts, "store_actor_source_bytes", refuse)
    before, after = _question_payloads(ctx, detail)
    assert {k: v for k, v in after.items() if k != "observed_activity"} == before
    assert after["observed_activity"] == {"state": "withheld_for_the_questions",
                                          "source": {"state": "unavailable", "reason": "OSError"}}


def test_the_saved_delivery_publishes_once_and_replays_exactly(tmp_path, engine):
    from ouroboros import delegate_supervision as ds

    ctx = _ctx(tmp_path)
    engine["engine"] = _Engine(_typed_rows())
    past = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    descriptor = {"tool": "delegate_wait", "runs": ["run-1"], "wake_at": past,
                  "checkpoint": {"reason": "check the patch", "after_sec": 1}}
    text, _meta = ds.owed_wake(ctx, descriptor)  # the owed result of a sleep the checkpoint time woke
    delivered = json.loads(text)
    assert delivered["status"] == "inspection_checkpoint" and delivered["observed_status"] == "progress"
    assert delivered["observed_activity"]["compaction_completed_rows"] == 2
    again, _meta = ds.owed_wake(ctx, descriptor)  # a held retry renders the wake it already published
    assert json.loads(again) == delivered and engine["engine"].reads == ["plain"]
    replay = json.loads(ds.run_wait(ctx, "run-1").text)  # unacknowledged: replayed before any sleep or read
    assert replay.pop("replay_of")["fresh_observation"] is False and replay == delivered
    assert engine["engine"].reads == ["plain"]


def test_a_saved_inspection_at_the_cursor_shows_an_older_engines_tool_rows(tmp_path, engine):
    """Before: read at the cursor (so no tail), the inspection showed neither the Read nor the severity served."""
    from ouroboros import delegate_supervision as ds

    ctx = _ctx(tmp_path)
    engine["engine"] = _Engine([_legacy("Read"), _legacy("Read", "error")], last_seq=6)
    past = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    text, _meta = ds.owed_wake(ctx, {"tool": "delegate_wait", "runs": ["run-1"], "wake_at": past, "since_seq": 6,
                                     "checkpoint": {"reason": "is it reading", "after_sec": 1}})
    wake = json.loads(text)
    assert (wake["status"], wake["observed_status"], wake["last_seq"]) == ("inspection_checkpoint", "no_progress", 6)
    assert "timeline_tail" not in wake and engine["engine"].reads == ["plain"]
    assert [(row["tool"], row["severity"]) for row in wake["observed_activity"]["tool_rows"]] == [
        ("Read", "info"), ("Read", "error")]
    assert _SECRET not in text


def test_the_read_asks_for_typed_facts_only_where_a_catalog_already_read_announces_them(monkeypatch):
    from ouroboros.gateways.peer import PeerGateway

    class Catalog(_Announced):
        def operations(self, *, timeout_sec=None):
            pytest.fail("the inspection reads no catalog")

    assert delegate_progress.timeline_facts_request(Catalog([])) == "catalog_unread", "no descriptor generation"
    remote = RemoteEngineGateway.__new__(RemoteEngineGateway)
    monkeypatch.setattr(remote, "_request", lambda *_a, **_k: pytest.fail("no request"), raising=False)
    assert delegate_progress.timeline_facts_request(remote) == "catalog_unread"
    monkeypatch.setattr(PeerGateway, "operations", lambda *_a, **_k: pytest.fail("no catalog read for the peer"))
    assert delegate_progress.timeline_facts_request(PeerGateway.__new__(PeerGateway)) == "not_announced"
    assert delegate_progress.timeline_facts_request(_Engine([])) == "not_announced"


def test_the_typed_facts_read_is_the_same_get_with_the_opt_in(monkeypatch):
    from ouroboros.execution_domain import _work_gateway_class
    from ouroboros.gateways import claudexor

    monkeypatch.setattr(claudexor, "ClaudexorGateway", ClaudexorGateway)  # this suite's stub replaced the class
    for cls in (ClaudexorGateway, _work_gateway_class(), RemoteEngineGateway):
        gateway, asked = cls.__new__(cls), []
        monkeypatch.setattr(gateway, "_request", lambda method, path, **_kw: asked.append((method, path)) or {
            "summary": {"runId": "run-1", "state": "running"}, "timeline": []})
        gateway.get_run_with_timeline_facts("run-1", timeout_sec=5)
        gateway.get_run("run-1", timeout_sec=5)
        assert asked == [("GET", "/v2/runs/run-1?includeTimelineFacts=true"), ("GET", "/v2/runs/run-1")], cls


def test_the_engines_extent_sentinels_ride_from_anywhere_in_the_snapshot():
    """A sentinel the display tail drops (it heads a long snapshot) still states the snapshot's extent."""
    sentinels = [{"type": "timeline.truncated", "title": "older rows omitted"},
                 {"type": "timeline.evidence_incomplete", "title": "some evidence unreadable"}]
    rows = sentinels + [_row("tool_call", tool=f"t{i}") for i in range(20)]
    rows.append(_row("status", context="compaction_completed"))
    activity = observed_activity({"timeline": rows})
    assert activity["extent_markers"] == ["timeline.truncated", "timeline.evidence_incomplete"]
    assert "earlier_rows" not in activity and activity["rows"] == 21, "sentinels are extent, not observed rows"
    assert activity["compaction_completed_rows"] == 1
    only = observed_activity({"timeline": [{"type": "timeline.evidence_unavailable"}]})
    assert only == {"extent": "run_detail_timeline_snapshot", "rows": 0,
                    "extent_markers": ["timeline.evidence_unavailable"], "typed_fields": "no_rows"}


def test_a_timer_look_beside_shown_questions_that_fill_its_result_keeps_the_read_at_its_address(
        tmp_path, engine, monkeypatch):
    """Before: shown questions fitted to the whole budget left the activity no room; its key vanished and the
    inspection called the answered snapshot missing, with nothing to read."""
    from ouroboros import delegate_interactions, delegate_supervision as ds

    ctx, ids = _ctx(tmp_path), [f"int-{i}" for i in range(60)]
    engine["engine"] = _Engine(_typed_rows(), pending=[_question(iid, f"Which port for {iid}?") for iid in ids])
    monkeypatch.setitem(delegate_interactions._REPORTED_INTERACTIONS, "run-1", frozenset(ids))  # shown before
    wake = _publish(ctx, woke_by="timeout", checkpoint="still paused?")
    canonical = ds._load_state(ctx, "run-1")["pending_wake"]["payload"]
    assert canonical["status"] == "inspection_checkpoint" and canonical["interactions_omitted"] > 0
    kept = canonical["observed_activity"]
    assert kept["state"] == "withheld_for_room" and kept["source"]["kind"] == "task_source"
    assert _source(ctx, kept["source"])["observed_activity"] == observed_activity(
        engine["engine"].detail, facts="not_announced", stage=activity_source(ctx, "run-1"))
    assert wake["observed_activity"] != {"extent": "missing"}
    assert wake["pending_interactions"][0]["interaction_id"] == "int-0", "the question and its ids stay inline"


@pytest.mark.parametrize("chars", [11_000, 13_500])
def test_a_spilled_wake_keeps_its_question_and_answer_ids_before_the_activity(tmp_path, chars):
    """Before: a wake the parent's context pushed past the result kept twelve tool rows inline and dropped the
    question, its text and its answer ids, so the supervisor had to open the source to learn what it was asked."""
    from ouroboros import delegate_supervision as ds
    from ouroboros.tool_capabilities import tool_result_limit

    ctx = _ctx(tmp_path)
    activity = observed_activity({"timeline": _typed_rows() * 2}, facts="requested")
    asked = {"interaction_id": "int-1", "questions": [{"question_id": "q1", "question": "x" * chars}]}
    payload = {"status": "waiting_on_user", "run_id": "run-1", "pending_interactions": [asked],
               "observed_activity": activity, "supervision_wake_id": "wake-1",
               "coordination_context": {"observed_at": "t", "root_task_id": "nanny", "children": ["c" * 3_000]}}
    wake = json.loads(ds._render_wake_payload(ctx, payload).text)
    assert len(json.dumps(wake, ensure_ascii=False, indent=2)) <= tool_result_limit("delegate_wait")
    assert wake["pending_interactions"] == [asked] and "interactions_omitted" not in wake
    shown = wake["observed_activity"]
    assert "tool_rows" not in shown and (shown == {"state": "in_full_wake_source"} or (
        shown["tool_call_rows"] == 6 and shown["tool_rows_source"] == {"state": "in_full_wake_source"})), shown
    assert _source(ctx, wake["wake_delivery"]["source"]) == payload, "the exact wake, its activity whole"


@pytest.mark.parametrize("refused", [True, False])
def test_a_long_checkpoint_reason_is_exact_at_the_wake_source_and_bounded_inline(tmp_path, engine, refused):
    """Before: a refused look carried its nested checkpoint reason whole through both spill envelopes, past the
    result's limit by itself."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.tool_capabilities import tool_result_limit

    class Refusing(_Engine):
        def get_run(self, run_id, **_kw):
            raise ClaudexorUnavailable("daemon_not_discovered", "invented: no engine answered")

    ctx, reason = _ctx(tmp_path), "is the long patch moving? " + "r" * 20_000
    engine["engine"] = (Refusing if refused else _Engine)(_typed_rows())
    wake = _publish(ctx, woke_by="timeout", checkpoint=reason)
    assert len(json.dumps(wake, ensure_ascii=False, indent=2)) <= tool_result_limit("delegate_wait")
    exact = _source(ctx, wake["wake_delivery"]["source"])
    if refused:
        assert (wake["status"], wake["ok"], wake["reason"]) == ("refused", False, "daemon_not_discovered")
        assert wake["host_code"] == exact["host_code"] and exact["inspection_checkpoint"]["reason"] == reason
        shown = wake["inspection_checkpoint"]["reason"]
        assert shown.startswith(reason[:600]) and f"original length {len(reason)}" in shown
    else:
        assert wake["status"] == "inspection_checkpoint" and exact["reason"] == reason
        assert wake["reason"] == reason[:600] and wake["observed_activity"]["tool_call_rows"] == 3


def _wide_question(escaped):
    """One reachable already-shown question set at its bound: three questions, twelve options each, every label
    ``escaped`` newlines long (each costs two characters of JSON), a long header and question."""
    return {"interactionId": "int-1", "runId": "run-1", "attemptId": "a01", "harnessId": "claude",
            "sourceTool": "AskUserQuestion", "requestedAt": "2026-12-04T10:00:00Z", "timeoutAt": "2026-12-04T10:15:00Z",
            "questions": [{"id": f"q{i}", "question": "Which layout?" + " w" * 300, "header": "H" * 200,
                           "multi_select": False, "options": [{"label": f"opt{i}-{j} " + "\n" * escaped,
                                                               "description": "d"} for j in range(12)]}
                          for i in range(3)]}


@pytest.mark.parametrize("checkpoint", ["is it still paused?", ""], ids=["timer-look", "ordinary-wake"])
@pytest.mark.parametrize("escaped", [76, 88, 98])
def test_a_shown_question_that_fit_the_result_before_still_reaches_the_delivered_wake(
        tmp_path, engine, monkeypatch, checkpoint, escaped):
    """Paired with the trees before: the original fitted shown questions to the whole result, then a timer look named
    the answered read missing and an ordinary wake that spilled lost the question; the previous candidate fitted
    them to 13 000 and dropped this one. The question keeps the whole result, as it always did; the activity takes
    only spare room, else names where this read keeps it, and the delivered wake shows the question first."""
    from ouroboros import delegate_interactions, delegate_supervision as ds
    from ouroboros.tool_capabilities import tool_result_limit

    ctx = _ctx(tmp_path)
    rows = [{"type": "harness.event", "harnessId": "claude", "attemptId": "a01", "toolName": "shell",
             "harnessEventType": kind, "toolStatus": "ok" if kind == "tool_result" else None}
            for kind in ("tool_call", "tool_result") * 15]
    engine["engine"] = _Engine(rows, pending=[_wide_question(escaped)])
    monkeypatch.setitem(delegate_interactions._REPORTED_INTERACTIONS, "run-1", frozenset({"int-1"}))  # shown before
    present, read = delegate_progress.present_payload, []
    monkeypatch.setattr(delegate_progress, "present_payload", lambda **kw: read.append(present(**kw)) or read[-1])
    wake = _publish(ctx, woke_by="timeout" if checkpoint else "", checkpoint=checkpoint)
    canonical = ds._load_state(ctx, "run-1")["pending_wake"]["payload"]
    without = {key: value for key, value in read[0].items() if key != "observed_activity"}
    assert 13_000 < len(json.dumps(without, ensure_ascii=False, indent=2)) <= tool_result_limit("delegate_wait"), (
        "the read's questions sit between the old 13 000 room and the result, leaving the activity no spare room")
    [asked] = canonical["pending_interactions"]
    assert "interactions_omitted" not in canonical and [q["question_id"] for q in asked["questions"]] == ["q0", "q1",
                                                                                                          "q2"]
    assert len(json.dumps(wake, ensure_ascii=False, indent=2)) <= tool_result_limit("delegate_wait")
    assert wake["pending_interactions"] == [asked] and "interactions_omitted" not in wake, "ids and labels whole"
    kept = canonical["observed_activity"]
    assert kept["state"] == "withheld_for_room" and kept["source"]["kind"] == "task_source"
    assert _source(ctx, kept["source"])["observed_activity"] == observed_activity(
        engine["engine"].detail, facts="not_announced", stage=activity_source(ctx, "run-1"))
    assert wake["observed_activity"] in (kept, {"state": "in_full_wake_source"}), "never the missing default"
    if "wake_delivery" in wake:
        assert _source(ctx, wake["wake_delivery"]["source"]) == canonical


def test_a_full_wake_source_the_store_refuses_stays_pending_and_replays_exactly_once_stored(
        tmp_path, engine, monkeypatch):
    """Distinct from a refused run read and from the activity view's own source: the oversized wake's exact source
    is not written. No source, receipt or partial view is invented (the exact wake is returned whole, for the
    loop's own bounding to refuse its acknowledgement); the wake stays pending, and once the store answers its
    replay spills the same canonical wake, without a second read of the run."""
    from ouroboros import artifacts, delegate_custody as custody, delegate_supervision as ds

    real, refusing = artifacts.store_actor_source_bytes, [True]

    def store(root, task_id, *, source_id, **kw):
        if refusing[0] and source_id.startswith("delegate-wake-"):
            raise OSError("invented: the drive refused the wake")
        return real(root, task_id, source_id=source_id, **kw)

    monkeypatch.setattr(artifacts, "store_actor_source_bytes", store)
    ctx = _ctx(tmp_path)
    engine["engine"] = _Engine(_typed_rows())
    descriptor = {"tool": "delegate_wait", "runs": ["run-1"], "checkpoint": {"reason": "look " + "r" * 20_000}}
    first = ds._publish(ctx, dict(descriptor), "timeout")
    pending = ds._load_state(ctx, "run-1")["pending_wake"]
    assert json.loads(first.text) == pending["payload"] and "wake_delivery" not in first.text
    assert "wake_source" not in (first.meta or {}) and first.meta["supervision_wake_id"] == pending["wake_id"]
    events = [json.loads(line) for line in
              custody.event_log_path(custody.custody_root(ctx)).read_text(encoding="utf-8").splitlines()]
    assert [e["wake_id"] for e in events if e["type"] == "delegate_supervision_wake_source_failed"] == [
        pending["wake_id"]]
    assert not ds._load_state(ctx, "run-1")["pending_wake"].get("acknowledged_at"), "nothing delivered, no ACK"
    refusing[0] = False
    replay = ds._publish(ctx, dict(descriptor), "timeout")
    shown = json.loads(replay.text)
    assert shown["replay_of"]["fresh_observation"] is False and shown["supervision_wake_id"] == pending["wake_id"]
    assert replay.meta["wake_source"] == shown["wake_delivery"]["source"]
    assert _source(ctx, replay.meta["wake_source"]) == pending["payload"], "the same exact wake"
    assert engine["engine"].reads == ["plain"], "a replay never reads the run again"
