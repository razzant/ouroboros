"""Gaps of the planning organ found while the retired engine was deleted (W2, 2026-10-15),
each fixed at the seam where it lived and pinned in both directions through the real
ToolContext, the real plan record, the real ledger and the organ's own delivery builders
(the review substrate is the fake of ``tests/test_plan_task_tool.py``)."""
from __future__ import annotations

import json

from ouroboros import dialogue_store, plan_record
from ouroboros.review_records import ReviewActorRecord
from ouroboros.tools import plan_ask, plan_packet
from tests.test_plan_task_tool import CLEAN, _call, _record, _reply, _slots, _user_text, _write, harness as _harness

harness = _harness  # noqa: F811 - pytest fixture re-export

GOAL_TEXT = "Weigh the plan — an intention, not a verdict — before the work starts."
COACH = ('delegated review session run-e23 ended failed: {"nextActions": ["Retry the run", "Inspect the run"], '
         '"safeMessage": "harness_error"}')
CAUSE = "the harness could not start a session for this profile"


def _room(harness, ctx):
    ctx.current_chat_id = 1
    dialogue_store.append(harness.drive, "chat", {"direction": "in", "chat_id": 1, "ts": "2026-10-15T10:00:00Z",
                                                  "text": "Use the agreed outline"})
    dialogue_store.append(harness.drive, "chat", {"direction": "out", "chat_id": 1, "ts": "2026-10-15T10:01:00Z",
                                                  "text": "Option A is faster"})


def _frames(harness, ask_id):
    from ouroboros.owner_mailbox import _mailbox_path, mailbox_lines

    path = _mailbox_path(harness.drive, "task-1")
    rows = [json.loads(line) for line in mailbox_lines(path.read_text(encoding="utf-8"))] if path.exists() else []
    return [str(m.get("text") or "") for m in rows if f"Plan ask {ask_id}" in str(m.get("text") or "")]


# ---------------------------------------------------------------- (b) the body pack reaches a continued seat

def test_the_body_pack_reaches_a_continued_packet_participant_when_the_plan_becomes_a_body_plan(harness):
    sub = harness.install({"s1": CLEAN, "s2": CLEAN, "s3": CLEAN})
    ctx = harness.make_ctx()
    _write(ctx, ask="council")  # revision 1: no files, not a body plan
    first = sub.calls[0]["request"]
    assert first.goal == GOAL_TEXT and "plan spec" not in first.goal  # (i)
    assert "## BIBLE.md (constitution" not in _user_text(first.slot_messages["s1"][0]["content"])

    _write(ctx, affected_paths=[str(harness.system / "ouroboros" / "loop.py")], ask="council")  # revision 2: a body plan
    record = _record(harness)
    assert record["revisions"][1]["body"] is True and record["asks"][1]["participants"][0]["continued"] is True
    messages = sub.calls[1]["request"].slot_messages["s1"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"], "the seat is continued, not restarted"
    system = _user_text(messages[0]["content"])
    assert "## BIBLE.md (constitution" in system and "## Principle 0: Agency" in system and "the loop." in system
    assert "Outline first, then draft each slide." in _user_text(messages[1]["content"]) and messages[2]["content"] == CLEAN
    assert "Changes since revision 1" in _user_text(messages[3]["content"])

    _write(ctx, affected_paths=[], ask="council")  # revision 3: no files again — the pack leaves with the body
    third = sub.calls[2]["request"].slot_messages["s1"]
    assert [m["role"] for m in third] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert "## BIBLE.md (constitution" not in _user_text(third[0]["content"]) and "Plan Review Checklist" in _user_text(third[0]["content"])


# ---------------------------------------------------------------- (c) + (C) the room snapshot

def test_the_room_snapshot_offers_prose_not_a_retired_channel_and_its_locator_resolves(harness):
    sub = harness.install({"s1": CLEAN, "s2": CLEAN, "s3": CLEAN})
    ctx = harness.make_ctx()
    _room(harness, ctx)
    _write(ctx, ask="council")
    content = _user_text(sub.calls[0]["request"].slot_messages["s1"][1]["content"])
    assert "need_evidence" not in content
    assert "asks for lines in prose" in content and "the mind reads every reply" in content
    assert "## RELATED ROOMS (pointers only; ask in prose for a room you need" in content
    carrier = _record(harness)["asks"][0]["dialogue_ref"]
    assert carrier["chat_id"] == 1 and len(carrier["sha256"]) == 64 and carrier["ref"]["path"]
    locator = f"chat:1@{carrier['sha256']}"
    assert f"`{locator}`" in content, "the footer names the exact snapshot the council saw"

    from ouroboros.tools.plan_dialogue import plan_chat_reader

    read = plan_chat_reader(harness.drive, "task-1")
    assert "Use the agreed outline" in read(f"1@{carrier['sha256']}")["text"]
    assert read("1@" + "0" * 64) is None  # a snapshot nobody recorded stays not found
    # The mind attaches the exact lines a participant named: the next ask carries them.
    _call(ctx, ask="council", attach=[f"{locator}::lines=2-2"])
    second = sub.calls[1]["request"].slot_messages["s1"]
    attached = _user_text(second[-1]["content"])
    assert "Use the agreed outline" in attached.split("## ATTACHED EVIDENCE")[-1] and "chat_not_found" not in attached
    assert _record(harness)["asks"][1]["omissions"] == []
    # The source closure follows the carrier, so promotion and cleanup keep the snapshot.
    from ouroboros.review_source_closure import source_carrier

    assert source_carrier({}, "dialogue_ref", "plan_asks") == "plan_source_entry"
    assert source_carrier({}, "ref", "plan_source_entry") == "metadata"


def test_a_task_without_a_room_records_no_snapshot_carrier(harness):
    harness.install({"s1": CLEAN, "s2": CLEAN, "s3": CLEAN})
    _write(harness.make_ctx(), ask="council")
    assert "dialogue_ref" not in _record(harness)["asks"][0]


# ---------------------------------------------------------------- (j) the settled frame tells the truth

def test_the_settled_frame_names_an_unresolved_seat_instead_of_calling_everyone_settled(harness):
    rows = [{"seat_id": "s1", "status": "answered"}, {"seat_id": "s2", "status": "failed"},
            {"seat_id": "s3", "status": "pending", "unresolved": True}]
    text = plan_packet.settled_frame("a1", rows, [])
    assert text == ("Plan ask a1: custody has nothing more to deliver — 1 answered, 1 failed, 1 unresolved (s3: outcome unknown — "
                    "neither a failure nor a reply; nothing waits on it, a new ask may pay twice); no open objection from this ask. "
                    "plan_task() reads the answers.")
    clean = plan_packet.settled_frame("a1", [{"seat_id": "s1", "status": "answered"}, {"seat_id": "s2", "status": "answered"}],
                                   [{"ask_id": "a1", "id": "o1"}, {"ask_id": "a0", "id": "old"}])
    assert clean == "Plan ask a1: every participant settled — 2 answered; 1 open objection from this ask. plan_task() reads the answers."
    # Through the custody hook: the lost seat stays pending and unresolved in the record, and the frame says so.
    pending = {"status": "pending", "raw_text": "", "operation_state": "pending_dispatch", "late_result_pending": True}
    sub = harness.install({"s1": CLEAN, "s2": pending, "s3": CLEAN})
    ctx = harness.make_ctx()
    _write(ctx, ask="council")
    request, slots = sub.calls[0]["request"], {s.slot_id: s for s in sub.calls[0]["slots"]}
    lost = ReviewActorRecord(slot_id="s2", model="m/b", status="error", error="custody lost after the barrier",
                             operation_id="op-s2-1", operation_state="custody_lost")
    plan_ask.settle_released_reply(ctx, request=request, task_id="task-1", actor=lost, slot=slots["s2"],
                                   settled_wave={"s1": "ok", "s2": "custody_lost", "s3": "ok"}, roster_size=3)
    seat = _record(harness)["asks"][0]["participants"][1]
    assert seat["status"] == "pending" and seat["unresolved"] is True
    frames = _frames(harness, "a1")
    assert len(frames) == 1 and "custody has nothing more to deliver — 2 answered, 1 unresolved (s2: outcome unknown" in frames[0]
    assert "every participant settled" not in frames[0]


# ---------------------------------------------------------------- (e) + (B) honest records

def _failed_row(**over):
    row = {"status": "error", "error": COACH, "failure_code": "run_failed", "reported_cause": CAUSE, "http_status": 503,
           "transport_status": "unavailable", "reset_at": "2026-10-16T00:00:00+00:00",
           "usage": {"capability_delta": [{"kind": "capability_delta", "reason": "session_route_resolves_its_own_model"}],
                     "profile_continuity_receipt": {"verdict": "same_profile", "expected": "acct-1", "observed": "acct-1"},
                     "auth_route_receipt": {"route": "oauth", "profile": "acct-1"}, "resolved_model": "", "cost": 0.0}}
    row.update(over)
    return row


def test_a_failed_seats_typed_facts_and_receipts_reach_the_record_the_ledger_and_the_read_view(harness):
    from ouroboros.review_ledger import UNKNOWN, load_record

    harness.state["slots"] = _slots(("s1", "m/a"), ("s2", "m/b", "session"), ("s3", "m/c"))
    harness.install({"s1": CLEAN, "s2": _failed_row(), "s3": CLEAN})
    ctx = harness.make_ctx()
    _write(ctx, ask="council")
    record = _record(harness)
    seat = record["asks"][0]["participants"][1]
    assert seat["status"] == "failed" and seat["failure_code"] == "run_failed" and seat["reported_cause"] == CAUSE
    assert seat["http_status"] == 503 and seat["transport_status"] == "unavailable"
    assert seat["capability_delta"] == [{"kind": "capability_delta", "reason": "session_route_resolves_its_own_model"}]
    assert seat["profile_continuity_receipt"]["verdict"] == "same_profile" and seat["auth_route_receipt"]["route"] == "oauth"
    ledger = {r["seat_id"]: r for r in load_record(harness.drive, record["asks"][0]["record_id"])["rows"]}
    assert ledger["s2"]["capability_delta"] == seat["capability_delta"] and ledger["s2"]["status"] == "error"
    assert ledger["s2"]["receipts"]["profile_continuity_receipt"]["verdict"] == "same_profile"
    assert ledger["s2"]["receipts"]["auth_route_receipt"]["route"] == "oauth"
    assert ledger["s2"]["observed_model"] == UNKNOWN, "a session that reported no resolved model is not dressed up as its request"
    assert ledger["s1"]["requested"]["model"] == "m/a" and ledger["s1"]["observed_model"] == UNKNOWN and ledger["s1"]["capability_delta"] == [] and "receipts" in ledger["s1"]
    # The read view: typed code, reported cause and reset — never the engine's retry coach.
    text, _ = _call(ctx)
    assert f's2 (requested m/b): failed[run_failed] — reported cause: "{CAUSE}" (reset at 2026-10-16T00:00:00+00:00)' in text
    for coach in ("nextActions", "Retry the run", "Inspect the run", "safeMessage", "harness_error"):
        assert coach not in text, coach


def test_a_session_that_resolved_its_model_is_observed_as_that_model_and_a_wordless_failure_keeps_a_bounded_line(harness):
    from ouroboros.review_ledger import load_record

    harness.state["slots"] = _slots(("s1", "m/a"), ("s2", "m/b", "session"))
    resolved = {"usage": {"cost": 0.01, "resolved_model": "openai/gpt-6-astra", "applied_profile": "acct-9",
                          "capability_delta": [{"kind": "capability_delta", "reason": "session_route_resolves_its_own_model"}]}}
    harness.install({"s1": _failed_row(reported_cause="", usage={"cost": 0.0}), "s2": resolved})
    ctx = harness.make_ctx()
    text, _ = _write(ctx, ask="council")
    record = _record(harness)
    ledger = {r["seat_id"]: r for r in load_record(harness.drive, record["asks"][0]["record_id"])["rows"]}
    assert ledger["s2"]["observed_model"] == "openai/gpt-6-astra" and ledger["s2"]["effective"]["profile_id"] == "acct-9"
    assert ledger["s2"]["capability_delta"][0]["reason"] == "session_route_resolves_its_own_model"
    assert record["asks"][0]["participants"][1]["resolved_model"] == "openai/gpt-6-astra"
    # The other direction: no reported cause → the first line of the error, bounded, and no "reported cause".
    tag = plan_packet.failure_tag(record["asks"][0]["participants"][0])
    assert tag.startswith("failed[run_failed] — delegated review session run-e23 ended failed:") and "reported cause" not in tag
    assert len(tag) < 260 and "(reset at 2026-10-16T00:00:00+00:00)" in tag
    assert "s1 (requested m/a): failed[run_failed] — delegated review session" in text


def test_a_participant_the_work_wrote_to_meanwhile_is_named_beside_its_answer(harness):
    wrote = {"raw_text": CLEAN, "usage": {"cost": 0.0, "capability_delta": [{"kind": "capability_delta", "author_wrote_to_it": 1}]}}
    harness.install({"s1": CLEAN, "s2": wrote, "s3": CLEAN})
    text, _ = _write(harness.make_ctx(), ask="council")
    assert text.count("; the work under review wrote to it meanwhile") == 1
    assert "s2 (model not reported; requested m/b): answered; the work under review wrote to it meanwhile" in text


# ---------------------------------------------------------------- (E) the «runs as» row of a settled seat

def test_a_seat_that_settles_after_the_barrier_gets_its_runs_as_row(harness):
    from ouroboros.review_seat_outcome import publish_seat_execution
    from ouroboros.reviewer_slot_config import reviewer_slot_last_executions

    harness.monkeypatch.setattr("ouroboros.reviewer_slot_config._last_execution_path", lambda: harness.drive / "last.json")
    harness.state["slots"] = _slots(("runs-as-seat", "m/r"))
    pending = {"status": "pending", "raw_text": "", "operation_state": "pending_dispatch", "late_result_pending": True}
    sub = harness.install({"runs-as-seat": pending})
    ctx = harness.make_ctx()
    _write(ctx, ask="council")
    assert "runs-as-seat" not in reviewer_slot_last_executions(), "released at the barrier: nothing ran yet"
    record = _record(harness)
    pending = plan_record.read_view(record)["asks"][0]["participants"][0]
    assert pending["status"] == "pending" and pending["request_model"] == "m/r" and not pending["reported_model"]
    request, slots = sub.calls[0]["request"], {s.slot_id: s for s in sub.calls[0]["slots"]}
    actor = ReviewActorRecord(slot_id="runs-as-seat", model="m/r", status="ok", raw_text=_reply("Late answer."),
                              operation_id=record["asks"][0]["participants"][0]["operation_id"], operation_state="late_settled",
                              usage={"cost": 0.02, "resolved_model": "m/r", "reported_model": "m/served",
                                     "verdict_method": "plan_reply"})
    # This fixture replaces the substrate. Publish as its worker does before the Plan hook runs.
    publish_seat_execution(request, slots["runs-as-seat"], actor, ctx)
    plan_ask.settle_released_reply(ctx, request=request, task_id="task-1", actor=actor, slot=slots["runs-as-seat"],
                                   settled_wave={"runs-as-seat": "ok"}, roster_size=1)
    row = reviewer_slot_last_executions()["runs-as-seat"]
    assert row["surface"] == "plan_review" and row["status"] == "ok"
    assert row["effective"]["model"] == "m/served" and row["effective"]["verdict_method"] == "plan_reply"
    from ouroboros.review_ledger import load_record
    from ouroboros.review_projection import ledger_record_panel

    ask = _record(harness)["asks"][0]
    assert row["review_record_id"] == ask["record_id"]
    assert ask["participants"][0]["status"] == "answered"
    panel = ledger_record_panel(load_record(harness.drive, ask["record_id"]))
    assert panel["actors"][0]["observed_model"] == "m/served" and panel["actors"][0]["requested_model"] == "m/r"
    assert panel["panel_answers"]["known_answer_models"] == 1
    assert panel["aggregate_signal"] == "NOT_PERFORMED" and panel["reason"] == "intention_no_verdict_question"
    expected = "runs-as-seat (m/served; requested m/r)"
    assert expected + ": answered" in _call(ctx)[0]
    assert any(expected + " answered" in line for line in harness.progress)
    history = plan_record.record_history(harness.drive, "task-1", _record(harness))
    assert history["rounds"][0]["reviewers"][0]["reported_model"] == "m/served"
    assert history["rounds"][0]["reviewers"][0]["request_model"] == "m/r"
    harness.state["slots"] = _slots(("runs-as-seat", "m/r"), ("peer", "m/peer"))
    _call(ctx, ask=["peer"])
    assert expected + " answered:" in str(sub.calls[-1]["request"].slot_messages["peer"])


def test_plan_live_and_late_raw_bills_share_the_same_cost_projection(harness):
    from ouroboros import capability_evidence as ce
    from ouroboros.plan_intention_ledger import settle_ledger_seat
    from ouroboros.review_ledger import load_record
    from ouroboros.review_projection import ledger_record_panel
    from ouroboros.tools import plan_review_runtime

    raw = "claudexor::codex=raw-council"
    harness.monkeypatch.setattr(ce, "probe", lambda _root, **route: ce.CapabilityEvidence(
        872_000, ce.STATUS_CONFIRMED, ce.SOURCE_PROVIDER_METADATA, ce.route_fingerprint(**{
            key: route[key] for key in ("provider", "base_url", "model", "options")}),
        model=route["model"], provider=route["provider"], ts=ce.utc_now_iso()))
    harness.monkeypatch.setattr(plan_review_runtime, "plan_panel_health_snapshot", lambda *_: {})
    hull = {"provider": "claudexor", "physical_dispatch_observed": True, "reported_model": "raw-council"}
    credit = {"credit_operation_id": "physical-1", "credit_admissions": [
        {"client": "ouroboros", "harnessId": "codex", "profileId": "account", "payerId": "wallet"}]}
    harness.state["slots"] = _slots(("live", raw), ("late", raw), ("included", raw), ("paid-api", "m/a"))
    sub = harness.install({
        "live": {"raw_text": CLEAN, "usage": {**hull, **credit, "cost": 0.37, "cost_final": True}},
        "late": {"status": "pending", "operation_state": "pending_dispatch", "late_result_pending": True, "usage": {}},
        "included": {"raw_text": CLEAN, "usage": {**hull, "cost": None, "cost_final": False}},
        "paid-api": {"raw_text": CLEAN, "usage": {"provider": "example", "cost": 0.42, "cost_final": True}},
    })
    ctx = harness.make_ctx()
    _write(ctx, ask="council")
    ask = _record(harness)["asks"][0]
    pending = next(seat for seat in ask["participants"] if seat["seat_id"] == "late")

    def verify(*, after):
        seats = {seat["seat_id"]: seat for seat in _record(harness)["asks"][0]["participants"]}
        panel = ledger_record_panel(load_record(harness.drive, ask["record_id"]))
        costs = {actor["slot_id"]: actor["cost"] for actor in panel["actors"]}
        assert panel["cost"]["usd"] == 0.79
        assert costs["live"] == {"kind": "usd", "usd": 0.37}
        assert costs["included"] == {"kind": "subscription", "usd": None}
        assert seats["live"]["cost_kind"] == "measured"
        assert costs["late"] == ({"kind": "usd", "usd": 0.0} if after else {"kind": "subscription", "usd": None})
        assert seats["late"]["cost_kind"] == ("measured" if after else "subscription")

    verify(after=False)
    request = sub.calls[0]["request"]
    slot = next(slot for slot in sub.calls[0]["slots"] if slot.slot_id == "late")
    actor = ReviewActorRecord("late", raw, "ok", raw_text=CLEAN, operation_id=pending["operation_id"],
                              operation_state="late_settled", usage={**hull, **credit, "credit_operation_id": "physical-2",
                                                                       "cost": 0.0, "cost_final": True})
    plan_ask.settle_released_reply(ctx, request=request, task_id="task-1", actor=actor, slot=slot,
                                   settled_wave={"late": "ok"}, roster_size=4)
    verify(after=True)

    # The same known zero must survive a later same-operation projection with only a subtotal.
    settle_ledger_seat(harness.drive, "task-1", ask["record_id"], "late", {
        "status": "answered", "operation_id": actor.operation_id, "operation_state": "late_settled",
        "cost": None, "cost_kind": "unknown", "cost_incomplete": True, "reply": json.loads(CLEAN),
    })
    _call(ctx)
    verify(after=True)
    assert len(sub.calls) == 1, "collection is read/settlement only, never a second Plan dispatch"


def test_unparseable_plan_reply_reached_the_host_without_casting_a_vote(harness):
    from ouroboros.review_ledger import load_record, read_source
    from ouroboros.review_projection import ledger_record_panel

    raw = "The plan is fine, but not a structured answer."
    harness.state["slots"] = _slots(("malformed", "m/target"))
    harness.install({"malformed": {"raw_text": raw, "usage": {"reported_model": "m/speaker", "cost": 0.03}}})
    text, _ = _write(harness.make_ctx(), ask="council")
    ask = _record(harness)["asks"][0]
    saved, = ask["participants"]
    record = load_record(harness.drive, ask["record_id"])
    assert saved["status"] == "unparseable" and saved["reported_model"] == "m/speaker"
    assert "malformed (m/speaker; requested m/target): unparseable" in text
    assert read_source(harness.drive, "task-1", saved["reply_ref"]).decode() == raw
    assert record["rows"][0]["usd"] == 0.03 and not record["panel"]["not_reached"]
    assert record["verdict"]["quorum"] == {"required": 0, "responded": 0, "assigned": 1}
    record["panel"]["not_reached"] = [{"seat_id": "malformed", "cause": "settled"}]  # stale earlier projection
    record["rows"][0]["status"] = "responded"  # legacy writer, with the parse_error preserved
    record["verdict"]["quorum"]["responded"] = 1
    panel = ledger_record_panel(record)
    assert panel["panel_facts"]["not_reached"] == [] and panel["actors"][0]["parse_status"] == "malformed"
    assert panel["panel_answers"]["counted_answers"] == 0 and panel["aggregate_signal"] == "NOT_PERFORMED"
    assert panel["quorum"] == {"required": 0, "contributed": 0, "configured": 1}


def test_plan_counts_the_marked_reply_but_keeps_the_advisers_reply_visible(harness):
    from ouroboros.review_ledger import load_record
    from ouroboros.review_projection import ledger_record_panel

    critic = _slots(("critic", "m/critic"))[0]
    harness.monkeypatch.setattr("ouroboros.reviewer_slot_config.catalog_review_row", lambda *_: critic)
    harness.monkeypatch.setattr("ouroboros.reviewer_slot_config._delivery_slot", lambda *_a, **_kw: critic)
    harness.install({"s2": CLEAN, "critic": _reply("Advice.", objections=[("c", "What about the alternative?")])})
    _write(harness.make_ctx(), ask=["s2", "critic"])
    record = load_record(harness.drive, _record(harness)["asks"][0]["record_id"])
    assert record["verdict"]["quorum"] == {"required": 0, "responded": 1, "assigned": 1}
    assert plan_record.open_objections(_record(harness))[0]["owner_marked"] is False

    record["verdict"]["quorum"]["responded"] = 2  # an old record may already have been saved like this
    shown = ledger_record_panel(record)
    assert shown["quorum"] == {"required": 0, "contributed": 1, "configured": 1}
    assert shown["panel_answers"]["counted_answers"] == 1
    assert shown["panel_answers"]["adviser_answers"] == 1
    assert shown["aggregate_signal"] == "NOT_PERFORMED"
