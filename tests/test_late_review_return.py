"""#3813: a review its author stopped waiting for comes back to the author's room.

The author's task ended while its paid review wave was still out. The ordinary after-end pass
(``late_review_marks.replay_owed_late_reviews``) collects what the reviewers left, at no new cost, and leaves their
own words in the room the task lived in. Each test builds the state the product leaves behind: one paid attempt held
in flight, its ledger record or none, the producers' prompts and receipts in an earlier body's XZ pack
(``tests/_legacy_packs.py``), a delegated run's terminal snapshot in its custody record. It reads the result as the
next turn of each room reads it (``room_text`` and ``memory_read``). The engine stays unreachable; network I/O, engine
admission, a new delegated start or a new purchase fails the test."""
from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from tests._memory_view_context import room_text
from tests.test_review_ledger import _facts, _plan, _raw

TASK, WAVE, RECORD = "late-return-author", "late-return-wave", "rl-late-return-wave"
SUBJECT = "a" * 64
BOUNDS = {"subject_hash": SUBJECT, "review_contract": "b" * 64, "roster_hash": "c" * 64, "root_task_id": TASK}
WHEN = "2026-12-01T10:00:00+00:00"
SECRET = "sk-invented-0000LATEREVIEWSECRET"
POINTER = "memory_read(source_ref="
WORDS = {
    "s1": "the first reviewer found the retry sound",
    "s2": "the second reviewer found the retry path broken",
    "s3": "the third reviewer answered after its author left",
    "cpl": "the coupling reviewer checked every caller",
    "t1": "the delegated reviewer left these words only in its run snapshot",
}
TAIL = "and here the delegated answer ends"  # only the whole snapshot carries it: an excerpt or a preview stops before
CLOSED_CAS = {"op-s1_prompt", "op-s1_response", "op-s2_prompt", "op-s2_response"}


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _seat(slot_id, part="change", *, verdict="PASS", session=False, waiting=False, reason=""):
    """One reviewer as its dispatch recorded it: the attempt's in-flight row, the bound assignment, and the answer it
    gives to its ``part`` question (``reason``: the reviewer's own words, ``WORDS`` by default)."""
    from ouroboros.review_dispatch import review_operation_binding
    from ouroboros.review_records import ReviewActorRecord, ReviewRequest, ReviewRouteKind, ReviewSlot
    from ouroboros.tools.scope_review_contract import SCOPE_REQUIRED_ITEMS

    route = ReviewRouteKind("agent_session" if session else "api_chat")
    slot = ReviewSlot(slot_id=slot_id, model=f"model-{slot_id}", route=route)
    request = ReviewRequest(surface="scope_review" if part == "coupling" else "multi_model_review", goal="synthetic",
                            task_id=TASK, retry_key=WAVE, policy={"parts": [part]},
                            reconciliation_identity=dict(BOUNDS), resolved_wave_id=WAVE)
    operation = f"op-{slot_id}"
    binding = review_operation_binding(request, slot, operation)
    row = {"slot_id": slot_id, "model_id": slot.model, "route": route.value, "effort": "", "status": "error",
           "operation_id": operation, "operation_state": "in_flight", "late_result_pending": True,
           "review_plan": {"parts": [part]}}
    if session:
        binding["pending_invocation_id"] = row["pending_invocation_id"] = f"inv-{slot_id}"
    else:
        row["recovery_binding"] = binding
    if waiting:  # its call is still out (the author's wait timed out): the sending controller is alive, birth unrecorded
        row["usage"] = {"review_controller": {"pid": os.getppid(), "birth": ""}}

    def finding(item):
        return {"item": item, "verdict": verdict, "severity": "critical" if verdict == "FAIL" else "advisory",
                "reason": reason or WORDS[slot_id]}

    body = ({"coupling": [finding(item) for item in sorted(SCOPE_REQUIRED_ITEMS)]} if part == "coupling"
            else [finding("late-return")])
    text = _encoded(body).decode()
    actor = ReviewActorRecord(slot_id=slot_id, model=slot.model, status="ok", raw_text=text, operation_id=operation,
                              operation_state="settled", recovery_binding=binding)
    return SimpleNamespace(slot_id=slot_id, part=part, request=request, slot=slot, operation=operation, row=row,
                           binding=binding, actor=actor, text=text, answered=not (session or waiting))


def _receipt(seat):
    """The completed producer's receipt as the review substrate keeps it (``_persist_producer_outcome``)."""
    outcome = {key: value for key, value in asdict(seat.actor).items()
               if key not in {"raw_text", "usage", "prompt_ref", "response_ref"}}
    return {"message": {"content": seat.text}, "usage": {}, "producer_outcome": outcome}


def _receipt_manifest(seat):
    return {"surface": seat.request.surface, "slot_id": seat.slot_id, "model": seat.slot.model,
            "producer_complete": True, "review_operation_binding": seat.binding}


def _write_record(root, seats):
    """The wave's pending ledger record as its dispatch writes it: every seat in flight under its operation."""
    from ouroboros import review_ledger as rl

    raws = [_raw(seat.slot_id, seat.slot.model, "pending", parts=(seat.part,), operation_id=seat.operation,
                 operation_state="in_flight", late_result_pending=True) for seat in seats]
    plans = [_plan(seat.slot_id, seat.slot.model, route=seat.slot.route.value, parts=(seat.part,)) for seat in seats]
    facts = _facts(raws, rows=plans, task_id=TASK, pending=True, retry_key=WAVE, review_wave_id=WAVE,
                   binding_fingerprint=SUBJECT, review_contract_fingerprint=BOUNDS["review_contract"])
    rl.write_record(root, rl.build_wave_record(facts, surface="change", record_id=RECORD, drive_root=root))


def _purchases(root):
    from ouroboros.review_state import load_state
    from tests._usage_store_testing import ledger_rows

    return [(at.task_id, at.review_retry_key, at.attempt, at.paid) for at in load_state(root).attempts], ledger_rows(root)


def _world(tmp_path, monkeypatch, seats, *, record=True):
    """A ``review_change`` wave whose author task ended: ``seats`` in flight on its one paid attempt, every prompt (and
    the receipt of each seat that answered) packed by an earlier body, the task bound to project ``alpha`` although it
    began in Main, the engine unreachable. ``record``: the wave's pending ledger record already exists."""
    from ouroboros import claudexor_daemon, delegate_custody, evidence_packs, review_state
    from ouroboros.observability import write_call_manifest
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.task_results import write_task_result
    from tests._legacy_packs import index, member, write_pack

    root = tmp_path / "data"
    for sub in ("logs", "locks", "state"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "settings.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("ouroboros.config.DATA_DIR", root)
    monkeypatch.delenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", raising=False)
    rooms = {name: create_project(root, name, name=f"Late return {name}") for name in ("alpha", "beta")}
    opening = "Review this synthetic change"
    origin = build_owner_message_ref(chat_id=1, client_message_id="late-return-origin", ts=WHEN, text=opening)
    bind_task_to_project(root, TASK, rooms["alpha"]["id"],
                         origin={"ref": origin, "text": opening, "snapshot": {"projectable": True}})
    write_task_result(root, TASK, "completed", chat_id=1)

    labels, members, manifests = {}, [], {}
    for seat in seats:
        calls = [("prompt", {"request": asdict(seat.request), "slot": asdict(seat.slot)},
                  {"surface": seat.request.surface, "slot_id": seat.slot_id, "review_operation_binding": seat.binding})]
        if seat.answered:
            calls.append(("response", _receipt(seat), _receipt_manifest(seat)))
        for kind, payload, manifest in calls:
            raw = member(_encoded(payload))
            call = f"{seat.operation}_{kind}"
            members.append(raw)
            labels[raw["sha256"]] = call
            manifests[call] = {"call_type": f"{seat.request.surface}_review_{kind}", **manifest, "full_payload_ref": {
                "kind": "json", "encoding": "gzip", "sha256": raw["sha256"], "size": raw["size"]}}
    pack, sidecar = write_pack(root, TASK, 1, members)
    index(root, pack, sidecar)
    for call, manifest in manifests.items():
        write_call_manifest(root, task_id=TASK, call_id=call, manifest=manifest)
    if record:
        _write_record(root, seats)
    scope = [seat.row for seat in seats if seat.part == "coupling"]
    review_state.save_state(root, review_state.AdvisoryReviewState(attempts=[review_state.CommitAttemptRecord(
        ts=WHEN, commit_message="synthetic change", status="reviewing", attempt=1, phase="review", paid=True,
        late_result_pending=True, task_id=TASK, root_task_id=TASK, tool_name="review_change",
        pre_review_fingerprint=SUBJECT, repo_key="/synthetic-late-return-repo", review_retry_key=WAVE,
        review_record_id=RECORD, review_contract_fingerprint=BOUNDS["review_contract"],
        triad_raw_results=[seat.row for seat in seats if seat.part != "coupling"],
        scope_raw_result=scope[0] if scope else {})]))

    def unreachable(*_args, **_kwargs):
        raise OSError("the engine does not answer now")

    def no_new_work(*_args, **_kwargs):
        pytest.fail("the after-end pass admitted engine work or started a delegated run")

    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", unreachable)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", no_new_work)
    monkeypatch.setattr(delegate_custody, "record_start_requested", no_new_work)
    reads, member_bytes = [], evidence_packs.member_bytes

    def counted(pack_path, packed, **kwargs):  # every XZ member a pass unpacks, named by the call it belongs to
        reads.append(labels.get(packed["sha256"], packed["sha256"]))
        return member_bytes(pack_path, packed, **kwargs)

    monkeypatch.setattr(evidence_packs, "member_bytes", counted)
    chats = {"alpha": int(rooms["alpha"]["chat_id"]), "beta": int(rooms["beta"]["chat_id"]), "main": 1}
    return SimpleNamespace(root=root, chats=chats, reads=reads, purchases=_purchases(root))


def _snapshot_run(root, seat, *, variant="", state="succeeded"):
    """The delegated seat's run as an earlier body left it: its invocation started, its custody closed in ``state``
    with the engine's terminal document as ``terminal_source``, and no producer receipt. ``variant`` makes the
    snapshot not this seat's answer: ``another_run`` (the document is another run's), ``another_operation`` (the start
    the row names was for an earlier wave's operation), ``preview`` (a truncated preview of the output)."""
    from ouroboros import delegate_custody_current as current
    from ouroboros import delegate_invocation as inv
    from ouroboros import store
    from ouroboros.artifacts import store_actor_source_bytes

    token, run = seat.row["pending_invocation_id"], f"run-{seat.slot_id}"
    shown = seat.text[:seat.text.index(WORDS[seat.slot_id]) + len(WORDS[seat.slot_id])] if variant == "preview" else seat.text
    document = {"lastSeq": 4, "summary": {"runId": "run-elsewhere" if variant == "another_run" else run,
                                          "state": state, "outputConformance": "passed"},
                "primaryOutput": {"text": shown, "bytes": len(seat.text.encode()), "truncated": variant == "preview"}}
    ref = store_actor_source_bytes(root, TASK, category="tool_results", source_id=f"delegated-terminal-{run}",
                                   data=_encoded(document), extension="json")
    operation = "op-t1-of-an-earlier-wave" if variant == "another_operation" else seat.operation
    request = {"ts": WHEN, "invocation_id": token, "task_id": TASK, "root_task_id": TASK, "surface": "multi_model_review",
               "slot_id": seat.slot_id, "operation_id": operation, "source": "review_substrate", "category": "review",
               "request": {"prompt": "synthetic"}}
    with store.open_store(root, write=True) as txn:
        txn.put_row(inv.INVOCATIONS, token, {"state": "started", "run_id": run, "request": request,
                                             "request_ordinal": 1, "started_ordinal": 2})
        txn.put_custody(run, {"run_id": run, "task_id": TASK, "root_task_id": TASK, "route_id": "synthetic",
                              "source": "review_substrate", "category": "review", "invocation_id": token,
                              "settled": True, "terminal_state": state, "terminal_source": {**ref, "task_id": TASK},
                              "_invocation_started_ordinal": 2}, state=current.CLOSED)
    return run


def _pass(world):
    """One after-end pass, as the host runs it after a task ends and again later: the XZ members it unpacked."""
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from tests.launcher_network_guard import deny_real_network

    del world.reads[:]
    with deny_real_network() as attempts:
        world.report = replay_owed_late_reviews(world.root)
    assert not attempts, f"the after-end pass tried network I/O: {attempts}"
    return list(world.reads)


def _late_marks(root):
    from ouroboros.chronicle_store import ChronicleStore, is_late_review_mark

    return [mark for mark in ChronicleStore(root).active_marks(None) if is_late_review_mark(mark)]


def _outcome(mark):
    return (mark.get("review") or {}).get("outcome") or {}


def _record(root):
    from ouroboros import review_ledger as rl

    return rl.load_record(root, RECORD)


def _seat_verdicts(root):
    from ouroboros import review_ledger as rl

    record = _record(root)
    return None if record is None else {row["seat_id"]: rl.row_verdict(row) for row in record["rows"]}


def _held_and_waiting(root):
    """Whether the attempt still holds the wave, and which of its seats it still keeps open."""
    from ouroboros.review_custody import _row_is_pending
    from ouroboros.review_state import _attempt_has_active_review_custody, _attempt_review_roster_rows, load_state

    [attempt] = load_state(root).attempts
    return (_attempt_has_active_review_custody(attempt),
            {row["slot_id"] for row in _attempt_review_roster_rows(attempt) if _row_is_pending(row)})


def _pointers(text):
    refs = []
    for line in text.splitlines():
        for tail in line.split(POINTER)[1:]:
            try:
                ref, _end = json.JSONDecoder().raw_decode(tail)
            except ValueError:
                continue
            if isinstance(ref, dict) and ref.get("task_id") == TASK:
                refs.append(ref)
    return refs


def _whole_source(root, chat, ref):
    """The whole source a pointer names, window by window, as that room's next turn reads it with ``memory_read``."""
    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.registry import ToolContext

    ctx = ToolContext(repo_dir=root, drive_root=root, task_id=f"next-turn-{chat}", current_chat_id=chat)
    chunks, offset = [], 0
    for _ in range(64):
        reply = _memory_read(ctx, source_ref=ref, start=offset)
        _head, window, chars = (reply.split("\n", 2) + ["", ""])[:3]
        found = re.match(r"chars (\d+)–(\d+) of (\d+);", window)
        assert found, reply[:400]
        start, end, total = map(int, found.groups())
        assert start == offset and end - start == len(chars) and (end > start or end == total), reply[:400]
        chunks.append(chars)
        if end >= total:
            return "".join(chunks)
        offset = end
    pytest.fail(f"the source behind {ref} does not end")


def _seen(world):
    """Each room's block as its next turn reads it, and the whole sources its review pointers name."""
    texts = {name: room_text(world.root, {"id": f"next-turn-{name}", "chat_id": chat}) for name, chat in world.chats.items()}
    sources = {name: [_whole_source(world.root, world.chats[name], ref) for ref in _pointers(texts[name])]
               for name in texts}
    return texts, sources


def _shown(texts, sources, room="alpha"):
    return "\n".join([texts[room], *sources[room]])


def _nothing_elsewhere(texts, slots):
    for name in ("beta", "main"):
        assert not _pointers(texts[name]), f"{name} points at the review"
        assert [slot for slot in slots if WORDS[slot] in texts[name]] == [], name


def _no_secret(texts, sources):
    assert all(SECRET not in text for text in [*texts.values(), *(body for found in sources.values() for body in found)])


def _holds_masked(body, text):
    """Whether ``body`` holds the whole ``text`` with its one key masked and everything around the key kept to the last
    character, as written or as a JSON string value."""
    head, tail = text.split(SECRET)
    head, tail = head.rstrip(), tail.lstrip()
    for left, right in ((head, tail), (json.dumps(head)[1:-1], json.dumps(tail)[1:-1])):
        for found in re.finditer(re.escape(left) + r"([^\n]{1,80}?)" + re.escape(right), body):
            if "REDACTED" in found.group(1) and SECRET not in found.group(1):
                return True
    return False


@pytest.mark.parametrize(("raw", "has_finding"), [("[]", True), (" [ \n ] ", True), ("", True), ("[]", False)])
def test_a_closed_packet_seats_typed_finding_reaches_the_room_with_its_settled_verdict(
        tmp_path, monkeypatch, raw, has_finding):
    from ouroboros import review_ledger
    from tests.test_review_ledger import CRITICAL

    old = _seat("s2")
    finding = {**{k: v for k, v in CRITICAL.items() if k != "severity"}, "reason": WORDS["s2"], "seat_id": "s2"}
    old.answered = False  # the attempt row, rather than a live producer, carries this result
    old.row.update(status="responded", operation_state="settled", late_result_pending=False, raw_text=raw,
                   critical_findings=[finding] if has_finding else [])
    world = _world(tmp_path, monkeypatch, [_seat("s1"), old, _seat("s3"), _seat("cpl", "coupling")])
    review_ledger.revise_record(world.root, RECORD, lambda payload: {**payload, "rows": [
        {k: v for k, v in row.items() if k != "answers"} if row["seat_id"] == "s2" else row
        for row in payload["rows"]]})

    assert not any(read.startswith("op-s2_") for read in _pass(world))
    expected = "FAIL" if has_finding else "PASS"
    record = _record(world.root)
    assert (record["state"], _seat_verdicts(world.root)["s2"], record["verdict"]["aggregate"]) == (
        "settled", expected, expected)
    [mark] = _late_marks(world.root)
    assert mark["room_id"] == str(world.chats["alpha"])
    assert (_outcome(mark)["verdict"], _outcome(mark)["critical"]) == (expected, int(has_finding))
    texts, sources = _seen(world)
    [source] = [json.loads(body) for body in sources["alpha"] if '"kind": "left_review_settlement"' in body]
    kept = next(seat for seat in source["seats"] if seat["slot_id"] == "s2")
    assert kept["operation_id"] == old.operation and kept["raw_text"] == raw
    assert kept.get("critical_findings", []) == ([finding] if has_finding else [])
    assert source["verdict"]["critical_findings"] == ([{**finding, "part": "change", "severity": "critical"}] if has_finding else [])
    _nothing_elsewhere(texts, ("s2",))
    assert _pass(world) == [] and _purchases(world.root) == world.purchases


def test_a_pass_that_dies_between_its_settled_record_and_its_mark_still_returns_the_review_after_the_repair(
        tmp_path, monkeypatch):
    """The first pass collects every answer from the archive, settles the record and dies as it publishes the mark
    (the process ends: a BaseException passes every product fallback, at the chronicle's one writer). The background
    checkout pass then repairs the held attempt from that settled record (``repair_held_attempts``, as
    ``review_checking_prune`` runs it). The duty outlives the dead pass: the next pass leaves ONE mark, in the author's
    room, with every reviewer's words and the record's verdict, and a later pass adds nothing. Base: the derived duty
    lived only in memory, so after the repair nothing names the wave and no mark ever comes."""
    from ouroboros.chronicle_store import ChronicleStore, is_late_review_mark
    from ouroboros.review_state import load_state
    from ouroboros.tools.review_change_custody import repair_held_attempts

    class _Died(BaseException):
        """The process ends here; nothing after this point of the pass runs."""

    world = _world(tmp_path, monkeypatch, [_seat("s1"), _seat("s2", verdict="FAIL"), _seat("cpl", "coupling")])
    publish = ChronicleStore.publish

    def dies_at_the_mark(self, records, *args, **kwargs):
        records = list(records)
        if any(is_late_review_mark(record) for record in records):
            raise _Died()
        return publish(self, records, *args, **kwargs)

    with monkeypatch.context() as dying:
        dying.setattr(ChronicleStore, "publish", dies_at_the_mark)
        with pytest.raises(_Died):
            _pass(world)
    assert _late_marks(world.root) == []
    repair_held_attempts(world.root, load_state(world.root))
    _pass(world)
    marks = _late_marks(world.root)
    assert len(marks) == 1, "the duty died with the pass: after the repair nothing names the wave"
    [mark] = marks
    texts, sources = _seen(world)
    assert mark["room_id"] == str(world.chats["alpha"])
    assert [slot for slot in ("s1", "s2", "cpl") if WORDS[slot] not in _shown(texts, sources)] == []
    _nothing_elsewhere(texts, ("s1", "s2", "cpl"))
    record = _record(world.root)
    assert record["state"] == "settled" and _outcome(mark).get("verdict") == record["verdict"]["aggregate"] == "FAIL"
    assert _held_and_waiting(world.root) == (False, set())
    assert _pass(world) == [] and [found["id"] for found in _late_marks(world.root)] == [mark["id"]]
    assert _purchases(world.root) == world.purchases


def test_a_settled_record_whose_answer_does_not_read_after_the_crash_keeps_the_same_read_owed(tmp_path, monkeypatch):
    """#3813 R3(2): the first pass settles the record from every packed answer and dies as it publishes the mark. On the
    next pass s2's receipt does not read for now: an unread gap under a record that already settled on that answer.
    Nothing is published and nothing is closed lost; the attempt keeps s2 held. Once the receipt reads, the same lookup
    returns s2's answer and ONE mark carries every reviewer's words and the record's verdict (base: the mark told s2's
    outcome unknown and the attempt row closed s2 lost, for good)."""
    from ouroboros import observability
    from ouroboros.chronicle_store import ChronicleStore, is_late_review_mark

    class _Died(BaseException):
        """The process ends here; nothing after this point of the pass runs."""

    world = _world(tmp_path, monkeypatch, [_seat("s1"), _seat("s2", verdict="FAIL"), _seat("cpl", "coupling")])
    publish, read = ChronicleStore.publish, observability.read_call_payload

    def dies_at_the_mark(self, records, *args, **kwargs):
        records = list(records)
        if any(is_late_review_mark(record) for record in records):
            raise _Died()
        return publish(self, records, *args, **kwargs)

    def s2_does_not_read(root, *args, **kwargs):
        if kwargs.get("call_id") == "op-s2_response":
            raise OSError("synthetic: the packed receipt does not read for now")
        return read(root, *args, **kwargs)

    with monkeypatch.context() as dying:
        dying.setattr(ChronicleStore, "publish", dies_at_the_mark)
        with pytest.raises(_Died):
            _pass(world)
    assert _record(world.root)["state"] == "settled" and _late_marks(world.root) == []
    with monkeypatch.context() as unread:
        unread.setattr(observability, "read_call_payload", s2_does_not_read)
        _pass(world)
    assert world.report["waiting"] == 1 and world.report["failed"] == 0, world.report
    assert _late_marks(world.root) == [] and _held_and_waiting(world.root) == (True, {"s2"})
    assert "op-s2_response" in _pass(world)
    [mark] = _late_marks(world.root)
    texts, sources = _seen(world)
    assert mark["room_id"] == str(world.chats["alpha"])
    assert [slot for slot in ("s1", "s2", "cpl") if WORDS[slot] not in _shown(texts, sources)] == []
    assert "outcome unknown" not in texts["alpha"] and _outcome(mark).get("verdict") == "FAIL"
    _nothing_elsewhere(texts, ("s1", "s2", "cpl"))
    assert _held_and_waiting(world.root) == (False, set())
    assert _pass(world) == [] and [found["id"] for found in _late_marks(world.root)] == [mark["id"]]
    assert _purchases(world.root) == world.purchases


@pytest.mark.parametrize("when", ["after_settlement", "while_composing"])
def test_stop_after_the_record_settles_publishes_nothing_and_keeps_the_duty_owed(tmp_path, monkeypatch, when):
    """Stop turns on once the final pass has settled the record (``after_settlement``) or as it composes the mark
    (``while_composing``). Nothing is published and nothing is closed: the duty stays owed and the attempt keeps every
    seat. The next pass leaves ONE mark with every reviewer's words and the record's verdict."""
    from ouroboros import review_pause, store
    from ouroboros.late_review_marks import OWED_SET, replay_owed_late_reviews
    from tests.launcher_network_guard import deny_real_network

    world = _world(tmp_path, monkeypatch, [_seat("s1"), _seat("s2", verdict="FAIL"), _seat("cpl", "coupling")])
    name = "_settle_left_record" if when == "after_settlement" else "_left_review_mark"
    step, asked = getattr(review_pause, name), []

    def then_stop(*args, **kwargs):
        if when == "while_composing":
            asked.append(name)
        found = step(*args, **kwargs)
        if when == "after_settlement":
            asked.append(name)
        return found

    with monkeypatch.context() as stopping, deny_real_network() as attempts:
        stopping.setattr(review_pause, name, then_stop)
        report = replay_owed_late_reviews(world.root, stop=lambda: bool(asked))
    assert not attempts and asked == [name] and report["waiting"] == 1 and report["failed"] == 0, (asked, report)
    assert _late_marks(world.root) == [] and _record(world.root)["state"] == "settled"
    with store.open_store(world.root, write=False) as txn:
        [duty] = txn.set_rows(OWED_SET).values()
    assert duty["left_review"]["retry_key"] == WAVE and _held_and_waiting(world.root) == (True, {"s1", "s2", "cpl"})
    _pass(world)
    [mark] = _late_marks(world.root)
    texts, sources = _seen(world)
    assert [slot for slot in ("s1", "s2", "cpl") if WORDS[slot] not in _shown(texts, sources)] == []
    assert _outcome(mark).get("verdict") == _record(world.root)["verdict"]["aggregate"] == "FAIL"
    assert _held_and_waiting(world.root) == (False, set()) and _purchases(world.root) == world.purchases


@pytest.mark.parametrize("record", ["never", "later"])
def test_a_wave_still_waiting_keeps_its_ready_answers_and_unpacks_nothing_again_until_its_last_answer_arrives(
        tmp_path, monkeypatch, record):
    """Two reviewers answered before the author left, the third is still out (its call alive in another process) and
    the wave has no ledger record: ``never`` gets one, ``later`` gets its dispatch record after the second pass. The
    first pass unpacks the two answers from the archive and keeps them on the attempt; an unchanged pass unpacks
    nothing again, the waiting seat's confirmed prompt included (base: every pass unpacks all five members again,
    because a recordless wait persists nothing). The record that arrives later takes the kept answers without
    unpacking them. When the third answer arrives, ONE mark carries all three reviewers' words to the author's room;
    without a record it states no panel verdict, with one it states the record's."""
    s1, s2, s3 = _seat("s1"), _seat("s2", verdict="FAIL"), _seat("s3", waiting=True)
    world = _world(tmp_path, monkeypatch, [s1, s2, s3], record=False)
    first = _pass(world)
    after_first = _held_and_waiting(world.root), _late_marks(world.root)
    second = _pass(world)
    assert second == [], f"an unchanged wait unpacked confirmed material again: {second}"
    assert {"op-s1_response", "op-s2_response"} <= set(first), first
    assert after_first == ((True, {"s3"}), []), "the two ready answers are kept on the attempt; no mark yet"
    assert _held_and_waiting(world.root) == (True, {"s3"}) and _late_marks(world.root) == []
    if record == "later":
        _write_record(world.root, [s1, s2, s3])
        arrived_record = _pass(world)
        assert not CLOSED_CAS & set(arrived_record), arrived_record
        assert _record(world.root)["state"] == "pending"
        assert _seat_verdicts(world.root) == {"s1": "PASS", "s2": "FAIL", "s3": "pending"}
        assert _held_and_waiting(world.root) == (True, {"s3"}) and _late_marks(world.root) == []

    from ouroboros.observability import persist_call

    persist_call(world.root, task_id=TASK, call_id=f"{s3.operation}_response", call_type="multi_model_review_response",
                 payload=_receipt(s3), manifest=_receipt_manifest(s3))  # the third producer completes, as it writes it
    arrived = _pass(world)
    assert not CLOSED_CAS & set(arrived), arrived
    marks = _late_marks(world.root)
    assert len(marks) == 1, marks
    [mark] = marks
    texts, sources = _seen(world)
    assert mark["room_id"] == str(world.chats["alpha"])
    assert [slot for slot in ("s1", "s2", "s3") if WORDS[slot] not in _shown(texts, sources)] == []
    _nothing_elsewhere(texts, ("s1", "s2", "s3"))
    if record == "never":
        assert _record(world.root) is None and not _outcome(mark).get("verdict"), "no record, no panel verdict"
    else:
        settled = _record(world.root)
        assert settled["state"] == "settled"
        assert _seat_verdicts(world.root) == {"s1": "PASS", "s2": "FAIL", "s3": "PASS"}
        assert _outcome(mark).get("verdict") == settled["verdict"]["aggregate"] != "PASS"
    assert _held_and_waiting(world.root) == (False, set())
    assert _pass(world) == [] and [found["id"] for found in _late_marks(world.root)] == [mark["id"]]
    assert _purchases(world.root) == world.purchases


def _delegated_wave(tmp_path, monkeypatch, variant="", *, state="succeeded", verdict="PASS", extra=(), record=True):
    """A delegated run with terminal words (the snapshot carries a synthetic key, then ``TAIL``), beside a packed
    coupling answer (and ``extra`` seats); ``record`` as ``_world`` takes it."""
    t1 = _seat("t1", session=True, reason=f"{WORDS['t1']} {SECRET} {TAIL}", verdict=verdict)
    world = _world(tmp_path, monkeypatch, [t1, _seat("cpl", "coupling"), *extra], record=record)
    world.run = _snapshot_run(world.root, t1, variant=variant, state=state)
    world.seat = t1
    return world


@pytest.mark.parametrize("state", ["succeeded", "cancelled", "failed", "interrupted"])
def test_a_terminal_runs_snapshot_reaches_the_authors_room_masked_while_the_engine_is_down_and_votes_nothing(
        tmp_path, monkeypatch, state):
    """The engine is unreachable, so the run's answer cannot be collected; its custody record still holds the
    engine's terminal document, bound to this seat's start. The author's room shows those words, masked, and the
    source it opens holds the whole answer to its last words; nothing else does. The snapshot is no producer outcome:
    the seat stays open, its row and the wave stay unapproved, and a repeated pass unpacks nothing again. Base: the
    seat is only deferred, and the room shows nothing."""
    from ouroboros import review_seat_outcome
    from ouroboros.redaction import redact_projection

    world = _delegated_wave(tmp_path, monkeypatch, state=state)
    assert SECRET not in redact_projection({"text": world.seat.text}).value["text"], "the fixture's key is masked"
    _pass(world)
    texts, sources = _seen(world)
    assert WORDS["t1"] in _shown(texts, sources), "the run's own words reach the author's room while the engine is down"
    assert any(_holds_masked(body, world.seat.text) for body in sources["alpha"]), (
        "the source the author's room opens holds the run's whole answer, masked, to its last words", sources["alpha"])
    _no_secret(texts, sources)
    _nothing_elsewhere(texts, ("t1", "cpl"))
    marks = _late_marks(world.root)
    assert {mark["room_id"] for mark in marks} <= {str(world.chats["alpha"])}
    [snapshot] = marks
    from ouroboros.late_review_marks import mark_landing, mark_outcome

    assert snapshot["review"]["subject"]["run_state"] == state and snapshot["review"]["subject"]["record_id"] == RECORD
    assert ("terminal" if state == "succeeded" else "partial") in snapshot["text"]  # what the words are, not a vote
    assert _record(world.root)["state"] == "pending"  # collection was still pending when the words were observed
    assert mark_outcome(snapshot, world.root)["votes"] is False and not mark_outcome(snapshot, world.root)["verdict"]
    assert mark_landing({**snapshot, "review": {**snapshot["review"], "surface": "commit_gate"}}, world.root) != {"unread": True}
    assert all(_outcome(mark).get("verdict") != "PASS" for mark in marks)
    assert _seat_verdicts(world.root)["t1"] != "PASS" and _record(world.root)["verdict"]["aggregate"] != "PASS"
    assert _held_and_waiting(world.root) == (True, {"t1"}), "the snapshot settles nothing: the seat stays collectable"
    def reread(*_args):
        pytest.fail("the same already published terminal observation was read again")

    monkeypatch.setattr(review_seat_outcome, "read_terminal_answer", reread)
    again = _pass(world)
    assert again == [], f"an unchanged wait unpacked confirmed material again: {again}"
    assert sorted(mark["id"] for mark in _late_marks(world.root)) == sorted(mark["id"] for mark in marks)
    assert _held_and_waiting(world.root) == (True, {"t1"})
    assert _purchases(world.root) == world.purchases


def test_a_run_observed_for_a_wave_that_names_no_record_has_no_landing_never_an_unread_record(
        tmp_path, monkeypatch):
    """#3813 R3(5), round 4: the wave formed no record and its attempt names none, so its duty names the attempt alone.
    The run's words observed while the engine is down reach the room as a mark that votes nothing and names no record.
    Read as a commit review's landing it has none (``None``: nothing landed under it, its task is not read), never that
    a record could not be read; a mark that names a record it cannot read, or one whose words may vote, still says
    unread (base: every such observation read "what landed could not be read")."""
    from ouroboros.late_review_marks import mark_landing, mark_outcome
    from ouroboros.review_state import update_state

    world = _delegated_wave(tmp_path, monkeypatch, record=False)
    update_state(world.root, lambda state: setattr(state.attempts[-1], "review_record_id", ""))
    _pass(world)
    [snapshot] = _late_marks(world.root)
    assert not snapshot["review"]["subject"].get("record_id") and mark_outcome(snapshot, world.root)["votes"] is False
    as_commit = {**snapshot, "review": {**snapshot["review"], "surface": "commit_gate"}}
    assert mark_landing(as_commit, world.root) is None
    named = {**as_commit["review"], "subject": {**as_commit["review"]["subject"], "record_id": RECORD}}
    assert mark_landing({**as_commit, "review": named}, world.root) == {"unread": True}
    unknown = {**as_commit, "review": {**as_commit["review"], "outcome": None}}
    assert mark_landing(unknown, world.root) == {"unread": True}
    assert _held_and_waiting(world.root) == (True, {"t1"}) and _purchases(world.root) == world.purchases


def test_the_official_answer_that_arrives_after_the_snapshot_still_settles_the_wave_with_its_ordinary_mark(
        tmp_path, monkeypatch):
    """After a pass with the engine down, the run's answer is retained the way the attach-only observation retains it
    (``retain_collected_outcome``). The next pass collects that official answer, settles the wave on it and leaves
    the ordinary mark with its verdict, in the author's room and masked; a snapshot notice before it never closes the
    seat as lost."""
    world = _delegated_wave(tmp_path, monkeypatch)
    _pass(world)
    _retain_collected_answer(world)
    _pass(world)
    record = _record(world.root)
    assert record["state"] == "settled" and _seat_verdicts(world.root) == {"t1": "PASS", "cpl": "PASS"}
    assert record["verdict"]["aggregate"] == "PASS"
    marks = _late_marks(world.root)
    final = [mark for mark in marks if _outcome(mark).get("verdict")]
    assert len(final) == 1 and _outcome(final[0])["verdict"] == "PASS" and len(marks) <= 2, marks
    from ouroboros.late_review_marks import clean_pass, mark_outcome

    [snapshot] = [mark for mark in marks if mark not in final]  # read with the data root, after the wave settled PASS
    assert mark_outcome(snapshot, world.root)["votes"] is False and not clean_pass(mark_outcome(snapshot, world.root))
    assert {mark["room_id"] for mark in marks} == {str(world.chats["alpha"])}
    texts, sources = _seen(world)
    assert [slot for slot in ("t1", "cpl") if WORDS[slot] not in _shown(texts, sources)] == []
    _no_secret(texts, sources)
    _nothing_elsewhere(texts, ("t1", "cpl"))
    assert _held_and_waiting(world.root) == (False, set())
    assert _pass(world) == [] and sorted(m["id"] for m in _late_marks(world.root)) == sorted(m["id"] for m in marks)
    assert _purchases(world.root) == world.purchases


def _retain_collected_answer(world):
    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.review_seat_outcome import retain_collected_outcome

    seat = world.seat
    actor = ReviewActorRecord(slot_id=seat.slot_id, model=seat.slot.model, status="ok", raw_text=seat.text,
                              operation_id=seat.operation, operation_state="late_settled", recovery_binding=dict(seat.binding),
                              usage={"invocation_id": seat.row["pending_invocation_id"], "delegated_run_id": world.run,
                                     "collection": "attach_only_observation", "run_state": "succeeded"})
    assert retain_collected_outcome(world.root, seat.request, seat.slot, actor, transcript=seat.text) is not None


def test_boot_between_collection_and_ledger_settlement_keeps_the_paid_review_recoverable(tmp_path, monkeypatch):
    """The last START still protects the attempt if the collector dies immediately before the ledger write."""
    from ouroboros import platform_layer, review_ledger, review_state
    from ouroboros.review_owner_custody import reconcile_review_custody_on_process_start

    class CollectorDied(BaseException):
        pass

    def dies_before_ledger(*_args, **_kwargs):
        raise CollectorDied()

    world = _delegated_wave(tmp_path, monkeypatch)
    _retain_collected_answer(world)
    [attempt] = review_state.load_state(world.root).attempts
    attempt.review_owner_pid, attempt.review_owner_session_id = 987654, "previous-server"
    review_state.save_state(world.root, review_state.AdvisoryReviewState(attempts=[attempt]))

    with monkeypatch.context() as dying:
        dying.setattr(review_ledger, "settle_from_collected", dies_before_ledger)
        with pytest.raises(CollectorDied):
            _pass(world)
    assert _record(world.root)["state"] == "pending" and _late_marks(world.root) == []
    monkeypatch.setattr(platform_layer, "pid_is_alive", lambda pid: pid != 987654)
    reconcile_review_custody_on_process_start(world.root)
    [after_boot] = review_state.load_state(world.root).attempts
    assert after_boot.status == "reviewing" and after_boot.review_record_id == RECORD
    [row] = after_boot.triad_raw_results
    assert row["pending_invocation_id"] == world.seat.row["pending_invocation_id"]

    _pass(world)
    [final] = review_state.load_state(world.root).attempts
    [mark] = _late_marks(world.root)
    assert final.status == "reviewed" and final.review_record_id == RECORD
    assert _record(world.root)["state"] == "settled" and _outcome(mark)["verdict"] == "PASS"
    assert _held_and_waiting(world.root) == (False, set())
    assert _purchases(world.root) == world.purchases


@pytest.mark.parametrize("write", ["fails", "succeeds"])
def test_a_record_write_that_fails_after_the_last_answer_keeps_that_seats_start_held_through_a_restart(
        tmp_path, monkeypatch, write):
    """The non-final settlement (``_settled_aggregate``) collects the last open seat's retained answer and the record
    write fails with an ordinary error, which that settlement survives. The attempt keeps that seat's start held, since
    a pending or absent record never releases the last recoverable row (``review_change_custody._settled_row``): a
    restart that finds the owner dead leaves the attempt reviewing in ``late_wait`` with the seat's start token, and
    once the record writes the next pass reviews it. When the write succeeds, the same settlement reviews the attempt
    at once (base without that guard: the failed write's checkpoint dropped the token, and the restart closed the paid
    attempt as an infrastructure failure)."""
    from ouroboros import platform_layer, review_ledger, review_pause, review_state
    from ouroboros.review_owner_custody import reconcile_review_custody_on_process_start

    def refused(*_args, **_kwargs):
        raise RuntimeError("synthetic: the record write fails")

    world = _delegated_wave(tmp_path, monkeypatch)
    _retain_collected_answer(world)
    [attempt] = review_state.load_state(world.root).attempts
    attempt.review_owner_pid, attempt.review_owner_session_id = 987654, "previous-server"
    review_state.save_state(world.root, review_state.AdvisoryReviewState(attempts=[attempt]))
    token = world.seat.row["pending_invocation_id"]
    duty = {"surface": "change", "task_id": TASK, "retry_key": WAVE, "record_id": RECORD,
            "drive_root": str(world.root), "left": "unwaited"}
    with monkeypatch.context() as writing:
        if write == "fails":
            writing.setattr(review_ledger, "settle_from_collected", refused)
        assert review_pause._settled_aggregate(duty) == ("" if write == "fails" else "PASS")
    [held] = review_state.load_state(world.root).attempts
    if write == "succeeds":
        assert held.status == "reviewed" and _record(world.root)["state"] == "settled"
        assert _held_and_waiting(world.root) == (False, set())
        return
    assert _record(world.root)["state"] == "pending" and held.status == "reviewing" and _late_marks(world.root) == []
    assert [row.get("pending_invocation_id") for row in held.triad_raw_results] == [token]
    monkeypatch.setattr(platform_layer, "pid_is_alive", lambda pid: pid != 987654)
    reconcile_review_custody_on_process_start(world.root)
    [after_boot] = review_state.load_state(world.root).attempts
    assert (after_boot.status, after_boot.phase) == ("reviewing", "late_wait") and after_boot.review_record_id == RECORD
    assert [row.get("pending_invocation_id") for row in after_boot.triad_raw_results] == [token]
    _pass(world)
    [final] = review_state.load_state(world.root).attempts
    [mark] = _late_marks(world.root)
    assert final.status == "reviewed" and _record(world.root)["state"] == "settled"
    assert _outcome(mark)["verdict"] == "PASS" and _held_and_waiting(world.root) == (False, set())
    assert _purchases(world.root) == world.purchases


def test_first_gateway_recovery_masks_the_room_source_including_the_nested_finding(tmp_path, monkeypatch):
    """No producer receipt is prewritten. The same pass sees the gateway's unmasked answer and publishes its finding."""
    from ouroboros import claudexor_daemon
    from tests._terminal_answer_pair import PairEngine, SILENT, detail

    world = _delegated_wave(tmp_path, monkeypatch, verdict="FAIL")
    calls = []

    class Engine(PairEngine):
        def get_run(self, run_id, *, timeout_sec=None):
            calls.append(run_id)
            return self.answer

        def close(self):
            pass

    response = detail(world.seat.text, run=world.run)
    response["summary"]["outputConformance"] = "passed"
    assert SECRET in response["primaryOutput"]["text"]
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda *, timeout_sec=None: Engine(response, catalog=SILENT))
    _pass(world)
    assert calls == [world.run]
    [mark] = _late_marks(world.root)
    texts, sources = _seen(world)
    [body] = map(json.loads, sources["alpha"])
    assert body["kind"] == "left_review_settlement" and _outcome(mark)["verdict"] == "FAIL"
    [seat] = [row for row in body["seats"] if row["slot_id"] == world.seat.slot_id]
    assert all(word in seat["raw_text"] for word in (WORDS["t1"], "REDACTED", TAIL))
    findings = json.dumps(body["verdict"]["critical_findings"])
    assert all(word in findings for word in (WORDS["t1"], "REDACTED", TAIL))
    _no_secret(texts, sources)
    _nothing_elsewhere(texts, ("t1", "cpl"))
    assert _held_and_waiting(world.root) == (False, set())


@pytest.mark.parametrize("missing", ["read_error", "no_words"])
def test_observation_with_no_readable_words_is_retried_under_the_same_identity(tmp_path, monkeypatch, missing):
    from ouroboros import review_seat_outcome

    world = _delegated_wave(tmp_path, monkeypatch)
    with monkeypatch.context() as temporary:
        def unavailable(_root, _candidate):
            if missing == "read_error":
                raise OSError("temporary read failure")
            return "", {}

        temporary.setattr(review_seat_outcome, "read_terminal_answer", unavailable)
        _pass(world)
    assert _late_marks(world.root) == [] and _held_and_waiting(world.root) == (True, {"t1"})
    assert _pass(world) == []  # the usable observation is retried, not the verified packed assignment
    [mark] = _late_marks(world.root)
    assert not _outcome(mark).get("verdict") and mark["room_id"] == str(world.chats["alpha"])
    assert WORDS["t1"] in _shown(*_seen(world))


def test_foreign_controller_wait_reuses_the_verified_assignment_without_polling(tmp_path, monkeypatch):
    from ouroboros import review_operation, review_pause
    from ouroboros.late_review_marks import owe_after_end

    world = _delegated_wave(tmp_path, monkeypatch)
    duty = {"surface": "change", "task_id": TASK, "retry_key": WAVE, "record_id": RECORD,
            "drive_root": str(world.root), "left": "unwaited"}
    assert owe_after_end(world.root, review_pause._left_mark_id(duty), {
        "left_review": duty, "controller": {"pid": 987654, "birth": "unknown"}})
    monkeypatch.setattr(review_operation, "controller_state", lambda _identity: "unknown")

    def poll(*_args, **_kwargs):
        pytest.fail("the foreign-controller probe polled its run")

    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", poll)
    assert "op-t1_prompt" in _pass(world)
    assert _pass(world) == [], "a second foreign-controller check unpacked the confirmed prompt again"
    assert _late_marks(world.root) == [] and _record(world.root)["state"] == "pending"


def test_a_foreign_controller_check_opens_a_completed_receipt_once_while_a_later_seat_is_still_out(tmp_path, monkeypatch):
    """s1's producer completed (its receipt packed), s2 has none yet; the check reads s1's body once, then its manifest."""
    from ouroboros import review_operation, review_pause
    from ouroboros.late_review_marks import owe_after_end

    world = _world(tmp_path, monkeypatch, [_seat("s1"), _seat("s2", waiting=True)])
    duty = {"surface": "change", "task_id": TASK, "retry_key": WAVE, "record_id": RECORD,
            "drive_root": str(world.root), "left": "unwaited"}
    assert owe_after_end(world.root, review_pause._left_mark_id(duty), {
        "left_review": duty, "controller": {"pid": 987654, "birth": "unknown"}})
    monkeypatch.setattr(review_operation, "controller_state", lambda _identity: "unknown")
    passes = [_pass(world) for _ in range(3)]
    assert sum(found.count("op-s1_response") for found in passes) == 1, passes
    assert passes[1:] == [[], []] and _late_marks(world.root) == [] and _record(world.root)["state"] == "pending"
    assert _purchases(world.root) == world.purchases


def test_a_new_continuation_between_observation_and_the_ledger_lock_keeps_the_older_duty_owed(tmp_path, monkeypatch):
    """An older duty covers this wave, but a read begun before a new operation cannot settle its generation."""
    from ouroboros import review_ledger, store
    from ouroboros.late_review_marks import OWED_SET
    from ouroboros.review_continuation import _reopen, successor_operation_id

    s1, s2 = _seat("s1"), _seat("s2", verdict="FAIL")
    world = _world(tmp_path, monkeypatch, [s1, s2])
    collect = review_ledger.settle_from_collected
    successor = successor_operation_id(RECORD, s1.slot_id, s1.operation)

    def concurrent_choice(root, record_id, raws, *, writer=None, accept=None, matches=None):
        def advance(record):
            seat = next(row for row in record["rows"] if row["seat_id"] == s1.slot_id)
            seat.update(status="error", operation_state="settled")
            _reopen(seat, {"operation_id": successor, "supersedes": s1.operation})
            return record
        review_ledger.revise_record(root, record_id, advance)
        return collect(root, record_id, raws, writer=writer, accept=accept, matches=matches)

    monkeypatch.setattr(review_ledger, "settle_from_collected", concurrent_choice)
    _pass(world)
    assert world.report["waiting"] == 1 and world.report["failed"] == 0, world.report
    seats = {row["seat_id"]: row for row in _record(world.root)["rows"]}
    assert seats["s1"]["operation_id"] == successor and all(map(review_ledger.seat_open, seats.values()))
    assert _late_marks(world.root) == [] and _held_and_waiting(world.root) == (True, {"s1", "s2"})
    with store.open_store(world.root, write=False) as txn:
        [duty] = txn.set_rows(OWED_SET).values()
    assert duty["left_review"]["record_id"] == RECORD and not duty["left_review"].get("continued")


@pytest.mark.parametrize("variant", ["another_run", "another_operation", "preview"])
def test_a_snapshot_of_another_run_another_operation_or_only_a_preview_is_not_shown_as_this_seats_answer(
        tmp_path, monkeypatch, variant):
    """The custody record holds a terminal document that is not this seat's answer: another run's document, a start
    made for an earlier wave's operation, or a truncated preview. None of its words reach any room, nothing is approved
    on it. A foreign START proves a binding conflict before the snapshot is consulted. A bad document on a
    correctly bound START leaves the engine answer collectable."""
    world = _delegated_wave(tmp_path, monkeypatch, variant)
    for _ in range(2):
        _pass(world)
        texts, sources = _seen(world)
        assert all(WORDS["t1"] not in text for text in [*texts.values(), *(b for found in sources.values() for b in found)])
        assert all(_outcome(mark).get("verdict") != "PASS" for mark in _late_marks(world.root))
        assert _seat_verdicts(world.root)["t1"] != "PASS" and _record(world.root)["verdict"]["aggregate"] != "PASS"
        if variant == "another_operation":
            seat = next(row for row in _record(world.root)["rows"] if row["seat_id"] == "t1")
            assert seat["operation_state"] == "custody_lost" and seat["operation_id"] == world.seat.operation
            assert _held_and_waiting(world.root) == (False, set())
        else:
            assert _held_and_waiting(world.root) == (True, {"t1"}), "a bad snapshot cannot close the bound run"
    assert _purchases(world.root) == world.purchases


@pytest.mark.parametrize("partial", ["words", "gap"])
@pytest.mark.parametrize("when", ["online", "stop_before_mark", "open_wave"])
def test_cancelled_online_producers_partial_words_reach_the_room_masked_marked_partial_and_failed(
        tmp_path, monkeypatch, when, partial):
    """#3813 A3: the engine answers and the run was cancelled after writing part of its answer (``gap``: that part
    could not be read, its named gap). The collection reads it once and its receipt keeps it as before; the actor
    carries only a masked copy, explicitly partial, so no attempt row ever holds an unmasked word. The wave settles
    with the seat failed, and the source the author's room opens carries the partial words masked (or their gap),
    voting nothing. ``stop_before_mark``: Stop comes after the collection; the next pass takes the same receipt as
    read, asks no engine and publishes the same. ``open_wave``: another seat is still out, so the collected seat waits
    on the attempt row; the mark that follows its last answer carries the same evidence without an engine (base: only
    the stop's error reached the room)."""
    from ouroboros import claudexor_daemon, review_session_custody
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from ouroboros.observability import persist_call, read_call_payload
    from ouroboros.review_state import load_state
    from tests._terminal_answer_pair import SILENT, PairEngine, detail

    out = _seat("s3", waiting=True)
    world = _delegated_wave(tmp_path, monkeypatch, state="cancelled", verdict="FAIL", extra=[out] if when == "open_wave" else [])

    class Engine(PairEngine):
        def get_run(self, run_id, *, timeout_sec=None):
            return self.answer

        def close(self):
            pass

    response = detail(world.seat.text, run=world.run)
    response["summary"]["state"] = "cancelled"
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda *, timeout_sec=None: Engine(response, catalog=SILENT))
    if partial == "gap":
        def unreadable(*_args, **_kwargs):
            raise RuntimeError(f"the partial output could not be read near api_key={SECRET}")

        monkeypatch.setattr(review_session_custody, "full_session_text", unreadable)

    def receipt():
        try:
            return read_call_payload(world.root, task_id=TASK, call_id=f"{world.seat.operation}_error")[1]
        except FileNotFoundError:
            return None

    def attempt_row():
        [attempt] = load_state(world.root).attempts
        return json.dumps(asdict(attempt), default=str)

    def no_engine(*_args, **_kwargs):
        pytest.fail("the collected stop's receipt already holds what the mark needs")

    if when == "stop_before_mark":
        replay_owed_late_reviews(world.root, stop=lambda: receipt() is not None)
        assert receipt() is not None and _late_marks(world.root) == [] and _held_and_waiting(world.root)[0]
        monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", no_engine)
    if when == "open_wave":
        _pass(world)
        assert _late_marks(world.root) == [] and _held_and_waiting(world.root) == (True, {"s3"})
        row = attempt_row()
        assert SECRET not in row and "partial_output" in row and "REDACTED" in row  # the gap's secret is masked too
        monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", no_engine)
        persist_call(world.root, task_id=TASK, call_id=f"{out.operation}_response", call_type="multi_model_review_response",
                     payload=_receipt(out), manifest=_receipt_manifest(out))  # the last reviewer answers
    _pass(world)
    [mark] = _late_marks(world.root)
    texts, sources = _seen(world)
    [body] = map(json.loads, sources["alpha"])
    [seat] = [row for row in body["seats"] if row["slot_id"] == world.seat.slot_id]
    kept = seat["usage"]["partial_output"]
    assert (kept["partial"], kept["votes"]) == (True, False)
    if partial == "words":
        assert all(word in kept["text"] for word in (WORDS["t1"], "REDACTED", TAIL))
    else:
        assert "text" not in kept and "could not be read" in kept["gap"] and WORDS["t1"] not in _shown(texts, sources)
        assert SECRET not in kept["gap"]
    assert seat["status"] == "error" and seat["failure_code"] == "review_run_cancelled" and not seat.get("raw_text")
    assert _seat_verdicts(world.root)["t1"] not in ("PASS", "FAIL") and _outcome(mark).get("verdict") != "FAIL"
    assert "partial" in texts["alpha"]
    stored = receipt()  # the stop's receipt keeps what was read once, in its message, and no copy in its usage
    assert "partial_output" not in stored["usage"]
    assert (WORDS["t1"] in stored["message"]["session_transcript"]) == (partial == "words")
    assert SECRET not in attempt_row() and _held_and_waiting(world.root) == (False, set())
    _no_secret(texts, sources)
    _nothing_elsewhere(texts, ("t1", "cpl"))
    assert _purchases(world.root) == world.purchases


@pytest.mark.parametrize("run", ["finished_unread_verdict", "cancelled", "failed_online"])
def test_only_a_stopped_runs_words_become_its_masked_partial_output(run):
    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.review_seat_outcome import stopped_partial

    code = {"finished_unread_verdict": "provider_outcome_unknown", "cancelled": "review_run_cancelled"}.get(run, "run_x")
    actor = ReviewActorRecord("t1", "opus", "error", failure_code=code,
                              usage={"review_run_state": "failed"} if run == "failed_online" else {})
    stopped_partial(actor, {"content": "", "session_transcript": f"{WORDS['t1']} {SECRET}"})
    kept = actor.usage.get("partial_output")
    if run == "finished_unread_verdict":  # a finished run's whole answer, its verdict unread, stays out of "partial"
        assert kept is None
    else:
        assert kept["partial"] is True and kept["votes"] is False
        assert WORDS["t1"] in kept["text"] and SECRET not in kept["text"]


@pytest.mark.parametrize(("partial", "fault"), [("words", ""), ("gap", ""), ("words", "eio"), ("words", "stop")])
def test_a_stop_closed_before_its_words_were_kept_reads_them_once_from_its_own_receipt(tmp_path, monkeypatch, partial, fault):
    """#3813 R3(4): an earlier version collected the cancelled run, kept its words (or their named gap) in the stop's
    receipt and closed the seat on the attempt row without their masked copy, while another reviewer was still out
    when the author left. When that last answer arrives, the mark reads the stop's own receipt once and asks no engine:
    the source the author's room opens carries the partial words masked (or their gap) beside the seat's failure,
    voting nothing; the attempt row gains no word and a repeated pass reads nothing (base: only the stop's error
    reached the room). K5: later passes recheck the verified prompt manifest without unpacking the body. An I/O
    failure leaves the exact duty owed and its roster pinned, even after the attempt's ledger settles. Stop immediately
    after the manifest check reads no receipt and publishes nothing."""
    import errno

    from ouroboros import claudexor_daemon, observability, review_session_custody, store
    from ouroboros.late_review_marks import OWED_SET, replay_owed_late_reviews
    from ouroboros.observability import persist_call
    from ouroboros.review_state import load_state, update_state
    from tests._terminal_answer_pair import SILENT, PairEngine, detail
    from tests.launcher_network_guard import deny_real_network

    out = _seat("s3", waiting=True)
    world = _delegated_wave(tmp_path, monkeypatch, state="cancelled", verdict="FAIL", extra=[out])

    class Engine(PairEngine):
        def get_run(self, run_id, *, timeout_sec=None):
            return self.answer

        def close(self):
            pass

    response = detail(world.seat.text, run=world.run)
    response["summary"]["state"] = "cancelled"
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda *, timeout_sec=None: Engine(response, catalog=SILENT))
    if partial == "gap":
        def unreadable(*_args, **_kwargs):
            raise RuntimeError(f"the partial output could not be read near api_key={SECRET}")

        monkeypatch.setattr(review_session_custody, "full_session_text", unreadable)
    _pass(world)
    assert _late_marks(world.root) == [] and _held_and_waiting(world.root) == (True, {"s3"})

    def as_an_earlier_version_kept_it(state):  # the closed stop's row before it kept a masked copy of its words
        for row in state.attempts[-1].triad_raw_results:
            (row.get("usage") or {}).pop("partial_output", None)

    update_state(world.root, as_an_earlier_version_kept_it)
    [attempt] = load_state(world.root).attempts
    assert "partial_output" not in json.dumps(asdict(attempt), default=str)
    read, receipts, prompt = observability.read_call_payload, [], f"{world.seat.operation}_prompt"
    read_manifest, manifests = observability.read_call_manifest, []
    stop_receipt, faults = f"{world.seat.operation}_error", []

    def counted(root, *args, **kwargs):
        receipts.append(kwargs.get("call_id"))
        if fault == "eio" and kwargs.get("call_id") == stop_receipt and not faults:
            faults.append(stop_receipt)
            raise OSError(errno.EIO, "the stop receipt does not read now")
        return read(root, *args, **kwargs)

    def counted_manifest(root, *args, **kwargs):
        found = read_manifest(root, *args, **kwargs)
        manifests.append(kwargs.get("call_id"))
        return found

    def no_engine(*_args, **_kwargs):
        pytest.fail("the stop's own receipt already holds what the mark needs")

    monkeypatch.setattr(observability, "read_call_payload", counted)
    monkeypatch.setattr(observability, "read_call_manifest", counted_manifest)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", no_engine)
    persist_call(world.root, task_id=TASK, call_id=f"{out.operation}_response", call_type="multi_model_review_response",
                 payload=_receipt(out), manifest=_receipt_manifest(out))  # the last reviewer answers
    if fault:
        with store.open_store(world.root, write=False) as txn:
            [duty_id] = txn.set_rows(OWED_SET)
        with deny_real_network() as attempts:
            report = replay_owed_late_reviews(world.root, stop=(lambda: prompt in manifests) if fault == "stop" else None)
        assert not attempts and _late_marks(world.root) == [], report
        with store.open_store(world.root, write=False) as txn:
            [(kept_id, duty)] = txn.set_rows(OWED_SET).items()
        assert kept_id == duty_id and duty["left_review"]["retry_key"] == WAVE
        [held] = load_state(world.root).attempts
        assert held.owed_roster_publication, "the outstanding task still needs the stopped seat's roster"
        assert report["failed" if fault == "eio" else "waiting"] == 1 and prompt in manifests, (report, manifests)
        assert prompt not in receipts, receipts
        assert receipts.count(stop_receipt) == (fault == "eio"), receipts
        manifests.clear()
    _pass(world)
    [mark] = _late_marks(world.root)
    texts, sources = _seen(world)
    [body] = map(json.loads, sources["alpha"])
    [seat] = [row for row in body["seats"] if row["slot_id"] == world.seat.slot_id]
    kept = seat["usage"]["partial_output"]
    assert (kept["partial"], kept["votes"]) == (True, False), receipts
    assert receipts.count(stop_receipt) == 1 + (fault == "eio"), receipts
    assert prompt in manifests and prompt not in receipts, (manifests, receipts)
    if partial == "words":
        assert all(word in kept["text"] for word in (WORDS["t1"], "REDACTED", TAIL))
    else:
        assert "text" not in kept and "could not be read" in kept["gap"] and SECRET not in kept["gap"]
        assert WORDS["t1"] not in _shown(texts, sources)
    assert seat["status"] == "error" and seat["failure_code"] == "review_run_cancelled" and not seat.get("raw_text")
    assert "partial" in texts["alpha"] and _outcome(mark).get("verdict") != "FAIL"
    [attempt] = load_state(world.root).attempts
    assert SECRET not in json.dumps(asdict(attempt), default=str) and _held_and_waiting(world.root) == (False, set())
    _no_secret(texts, sources)
    _nothing_elsewhere(texts, ("t1", "cpl", "s3"))
    del receipts[:]
    assert _pass(world) == [] and stop_receipt not in receipts
    assert [found["id"] for found in _late_marks(world.root)] == [mark["id"]]
    assert _purchases(world.root) == world.purchases


def test_a_pair_an_earlier_version_kept_as_a_parse_failure_reaches_the_room_with_both_its_texts(tmp_path, monkeypatch):
    """#3813 K2: the delegated run answered in prose ("Tests: 14 passed.") beside an earlier answer, so its pair has no
    combined verdict; an earlier version projected that seat's row as the parser left it (``parse_failure``, no text,
    no ``paired_output``) while another reviewer was still out. When that last answer arrives, the mark reads the
    seat's own receipt once and its room's source shows both texts masked, voting nothing; the seat's vote is what it
    was (base: only stopped seats were recovered, so both texts stayed hidden)."""
    from ouroboros import claudexor_daemon
    from ouroboros.observability import persist_call
    from ouroboros.review_state import load_state, update_state
    from tests._terminal_answer_pair import A_PATH, PairEngine, detail, meta, opted

    out = _seat("s3", waiting=True)
    world = _delegated_wave(tmp_path, monkeypatch, extra=[out])
    final, earlier = "Tests: 14 passed.", f"The latch is missing (critical). api_key={SECRET}"
    response = detail(final, run=world.run)
    response["summary"]["outputConformance"] = "passed"

    class Engine(PairEngine):
        def get_run(self, run_id, *, timeout_sec=None):
            return response

        def close(self):
            pass

    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway",
                        lambda *, timeout_sec=None: Engine(opted(response, meta(A_PATH, earlier))))
    _pass(world)
    assert _late_marks(world.root) == [] and _held_and_waiting(world.root) == (True, {"s3"})
    [attempt] = load_state(world.root).attempts
    [row] = [row for row in attempt.triad_raw_results if row.get("slot_id") == "t1"]
    assert row["usage"]["paired_output"]["votes"] is False, row  # what this version keeps

    def as_an_earlier_version_kept_it(state):
        for kept in state.attempts[-1].triad_raw_results:
            if kept.get("slot_id") == "t1":
                kept.update(status="parse_failure", raw_text="")
                kept["usage"].pop("paired_output")

    update_state(world.root, as_an_earlier_version_kept_it)
    verdict = _record(world.root)["verdict"]
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda *_a, **_k: pytest.fail("no engine is asked"))
    persist_call(world.root, task_id=TASK, call_id=f"{out.operation}_response", call_type="multi_model_review_response",
                 payload=_receipt(out), manifest=_receipt_manifest(out))  # the last reviewer answers
    _pass(world)
    [mark] = _late_marks(world.root)
    texts, sources = _seen(world)
    [body] = map(json.loads, sources["alpha"])
    [seat] = [row for row in body["seats"] if row["slot_id"] == "t1"]
    shown = seat["usage"]["paired_output"]
    assert shown["votes"] is False and shown["final"] == {"text": final}, shown
    assert "The latch is missing (critical)." in shown["earlier"]["text"] and SECRET not in shown["earlier"]["text"]
    assert seat["status"] == "parse_failure" and not seat.get("raw_text")
    after = _record(world.root)["verdict"]
    assert after["per_row"]["t1"] == verdict["per_row"]["t1"] == "unanswered" and _outcome(mark).get("verdict") == after["aggregate"]
    _no_secret(texts, sources)
    assert _held_and_waiting(world.root) == (False, set()) and _purchases(world.root) == world.purchases


def _answered_left_wave(tmp_path, monkeypatch, *, checkpoint="verified", reviewed=None, preview=False, row=None):
    """``test_review_session_delivery._answered_wave`` left by its author: the seat closed ``provider_outcome_unknown``
    while its run succeeded, the author's task ended and its late duty is owed. Every call payload read is named in
    ``reads``; every late mark published is in ``marks``. ``preview``: the run kept only a truncated preview;
    ``row``: identity facts the attempt row's own seat records."""
    from ouroboros import late_review_marks, observability, review_pause
    from ouroboros.task_results import write_task_result
    from tests.test_review_session_delivery import _MASKABLE, _RETRY, _SUBJECT, _TASK, _answered_wave, _no_send

    root, repo = tmp_path / "data", tmp_path / "repo"
    root.mkdir(), repo.mkdir()
    primary = {"text": _MASKABLE[:12], "truncated": True, "path": "review.md", "bytes": len(_MASKABLE)} if preview else None
    record, attempt, ctx = _answered_wave(root, repo, text=_MASKABLE, checkpoint=checkpoint, outcome="unknown",
                                          reviewed=reviewed or _SUBJECT, primary=primary)
    if row:
        from ouroboros.review_state import update_state

        update_state(root, lambda state: state.attempts[-1].triad_raw_results[0].update(row))
    write_task_result(root, _TASK, "completed", chat_id=1)
    _no_send(monkeypatch)
    duty = {"surface": "change", "task_id": _TASK, "retry_key": _RETRY, "record_id": record["record_id"], "attempt": 1,
            "drive_root": str(root), "left": "uncollected", "reason": "task_ended"}
    assert late_review_marks.owe_after_end(root, review_pause._left_mark_id(duty), {"left_review": duty, "controller": {}})
    world = SimpleNamespace(root=root, record=record, attempt=attempt, ctx=ctx, task=_TASK, text=_MASKABLE, reads=[],
                            marks=[], fail=None)
    read, publish = observability.read_call_payload, late_review_marks.publish_late_review

    def counted(*args, **kwargs):
        world.reads.append(kwargs.get("call_id"))
        if world.fail is not None and world.fail[0] == kwargs.get("call_id"):
            error, world.fail = world.fail[1], None
            raise error
        return read(*args, **kwargs)

    monkeypatch.setattr(observability, "read_call_payload", counted)
    monkeypatch.setattr(late_review_marks, "publish_late_review", lambda at, mark: world.marks.append(mark) or publish(at, mark))
    return world


def _published_seat(world):
    from ouroboros.artifacts import read_actor_source_bytes

    [mark] = world.marks
    body = read_actor_source_bytes(world.root, world.task, mark["source_ref"]).decode()
    [seat] = json.loads(body)["seats"]
    return seat, body


_CONFLICTS = {"conflicting_row_token": {"pending_invocation_id": "inv-other"},
              "conflicting_row_run": {"delegated_run_id": "run-other"}}


@pytest.mark.parametrize("case", ["legacy_receipt", "verified_checkpoint", "other_attempt_subject", *_CONFLICTS])
def test_late_unparsed_closed_seat_publishes_its_original_run_answer_once(tmp_path, monkeypatch, case):
    """#3813 A4: the late-review source of a seat closed ``provider_outcome_unknown`` whose run's answer a bound legacy
    receipt or a verified checkpoint kept now carries the masked words the ordinary reference reads, beside the seat's
    own failed outcome and the record's unchanged verdict. The packed assignment and the answer's own evidence are read
    once (the legacy receipt's check reuses the assignment already read), and a repeated pass reads nothing. An attempt
    that reviewed another subject than its record shows no words, as that reference shows none, and reads nothing for
    them. An attempt row whose seat names another invocation or run than its binding shows none either, and no seat
    without words claims its full answer is kept (base: the source claimed the full answer was retained and kept only
    the producer's error line)."""
    from ouroboros import late_review_marks
    from ouroboros import review_ledger as ledger

    world = _answered_left_wave(tmp_path, monkeypatch, checkpoint="none" if case == "legacy_receipt" else "verified",
                                reviewed="other-subject" if case == "other_attempt_subject" else None,
                                row=_CONFLICTS.get(case))
    late_review_marks.replay_owed_late_reviews(world.root)
    first = list(world.reads)
    late_review_marks.replay_owed_late_reviews(world.root)
    seat, body = _published_seat(world)
    assert world.reads == first, "a repeated pass read the published answer's evidence again"
    assert (seat["status"], seat["failure_code"]) == ("error", "provider_outcome_unknown")
    assert ledger.load_record(world.root, world.record["record_id"])["verdict"] == world.record["verdict"]
    evidence = {"op-answer_prompt", "op-answer_error", "op-answer_review_session_answer"}
    if case == "other_attempt_subject" or case in _CONFLICTS:
        assert "original_run_answer" not in seat and world.text.split("=")[0] not in body
        said = json.dumps(world.marks[0]["lines"])  # a failed producer whose original output is named unavailable
        assert "not available" in said and "full answer" not in said, said
        assert case in _CONFLICTS or not evidence & set(first), first
        return
    answer = seat["original_run_answer"]
    assert answer["text"] == world.text.replace("compute_digest(payload)", "***REDACTED***")
    assert answer["provenance"] == "redacted_copy" and "compute_digest(payload)" not in body
    read_once = {"op-answer_prompt", "op-answer_error" if case == "legacy_receipt" else "op-answer_review_session_answer"}
    assert {call: first.count(call) for call in read_once} == dict.fromkeys(read_once, 1), first


@pytest.mark.parametrize("error", ["evidence", "store"])
def test_late_unparsed_closed_seat_whose_answer_does_not_read_now_keeps_its_duty_owed(tmp_path, monkeypatch, error):
    """A read of that answer that fails for now (its packed assignment, or the store behind its run's invocation) fails
    the pass: no mark claims the answer, the duty stays owed, and the next pass publishes the words."""
    from ouroboros import delegate_invocation, late_review_marks
    from ouroboros.store import StoreBusy

    world = _answered_left_wave(tmp_path, monkeypatch)
    if error == "evidence":
        world.fail = ("op-answer_prompt", OSError("the evidence pack cannot be read now"))
    else:
        lookup, busy = delegate_invocation.invocation_record, [StoreBusy("the store is busy now", reason="contention")]
        monkeypatch.setattr(delegate_invocation, "invocation_record",
                            lambda *a, **k: (_ for _ in ()).throw(busy.pop()) if busy else lookup(*a, **k))
    report = late_review_marks.replay_owed_late_reviews(world.root)
    assert world.marks == [] and report["failed"] == 1, report
    late_review_marks.replay_owed_late_reviews(world.root)
    seat, _body = _published_seat(world)
    assert seat["original_run_answer"]["text"] == world.text.replace("compute_digest(payload)", "***REDACTED***")


def test_late_unparsed_closed_seat_with_only_a_preview_publishes_without_opening_a_gateway(tmp_path, monkeypatch):
    """A4: the run kept only a truncated preview, so an ordinary reader may ask the engine for the whole answer. The
    background publication reads only what this host keeps (``_no_send`` fails any gateway): the seat's answer stays
    named unavailable, with no words, and the duty settles (base: the pass opened the owned gateway)."""
    from ouroboros import late_review_marks

    world = _answered_left_wave(tmp_path, monkeypatch, checkpoint="none", preview=True)
    report = late_review_marks.replay_owed_late_reviews(world.root)
    seat, _body = _published_seat(world)
    assert report["failed"] == 0 and (seat["status"], seat["failure_code"]) == ("error", "provider_outcome_unknown")
    assert "text" not in seat.get("original_run_answer", {}), seat.get("original_run_answer")


def test_late_unparsed_closed_seat_reads_back_the_source_its_ordinary_reference_kept(tmp_path, monkeypatch):
    """A4: the ordinary reference already kept the run's masked answer as the record's source. The publication reads
    that source back once, under the same subject and operation, and reopens no prompt, producer, checkpoint or
    engine (base: it re-derived the answer from the original run's evidence)."""
    from ouroboros import late_review_marks, review_operation
    from tests.test_review_session_delivery import _read

    world = _answered_left_wave(tmp_path, monkeypatch)
    kept = _read(world.ctx, world.record, world.attempt)["rows"][0]["original_run_answer"]
    assert kept["source"]["role"] == "redacted_run_answer"
    world.reads.clear()
    monkeypatch.setattr(review_operation, "retained_original_run_answer",
                        lambda *_a, **_k: pytest.fail("a kept source was re-derived from the run"))
    late_review_marks.replay_owed_late_reviews(world.root)
    seat, body = _published_seat(world)
    assert seat["original_run_answer"]["text"] == kept["text"] and "compute_digest(payload)" not in body
    assert not {"op-answer_prompt", "op-answer_error", "op-answer_review_session_answer"} & set(world.reads), world.reads


class _StopEngine:
    """The owned engine as a stop's late read sees it: reads only, its artifact reads served in turn from ``served``."""

    engine_ref = None
    store_identity = ""

    def __init__(self, detail, served):
        self.detail, self.served, self.calls = detail, list(served), []

    def get_run(self, run_id, *, timeout_sec=None):
        self.calls.append(("get_run", run_id))
        return {**self.detail, "summary": {**self.detail["summary"], "id": run_id}}

    def get_run_artifact(self, run_id, path):
        self.calls.append(("artifact", run_id))
        outcome = self.served.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def close(self):
        self.calls.append(("close",))

    def __getattr__(self, name):
        pytest.fail(f"the stop's late read called gateway.{name}")


def _stopped_seat_receipt(root, seat, engine, run_id, usage):
    """The stop's receipt as the live producer writes it (``review_substrate``'s exception path): the engine stopped
    the run and its whole output did not read in time (``stopped_review_failure``), kept as a transient gap."""
    from ouroboros import delegate_custody as custody
    from ouroboros.review_custody import finalize_review_actor
    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.review_seat_outcome import finalize_seat_outcome
    from ouroboros.review_session_custody import stopped_review_failure
    from ouroboros.review_substrate import ReviewCoordinator

    detail = engine.get_run(run_id)
    failure = stopped_review_failure(engine, run_id, detail, custody.summary_of(detail))
    assert failure.review_partial_output_retry == "transient", "the fixture's first read must not read in time"
    token = seat.row["pending_invocation_id"]
    actor = ReviewActorRecord(slot_id=seat.slot_id, model=seat.slot.model, status="error", error=str(failure),
                              failure_code="review_run_cancelled", usage=usage, operation_state="settled",
                              recovery_binding={**seat.binding, "pending_invocation_id": token})
    finalize_review_actor(actor, operation_id=seat.operation)
    finalize_seat_outcome(seat.request, seat.slot, actor)
    partial = {"session_transcript_gap": failure.review_partial_output_gap, "session_transcript_retry": "transient"}
    ReviewCoordinator._persist_producer_outcome(
        SimpleNamespace(_custody_drive_root=lambda: root), seat.request, actor, seat.operation,
        f"{seat.request.surface}_review", {"error_type": type(failure).__name__, "error": actor.error,
                                           "message": {"content": "", **partial}})
    engine.calls.clear()
    return actor


def _started_runs(root, seat, runs, *, foreign="", store_id=""):
    """The seat's start bound to its first run, each later run a legacy Continue successor recorded under it
    (``join_recorded_review_continuation``), every one closed; ``foreign``: a run bound to another task."""
    from ouroboros import delegate_custody, store
    from ouroboros import delegate_custody_current as current
    from ouroboros import delegate_invocation as inv

    token = seat.row["pending_invocation_id"]
    request = {"ts": WHEN, "invocation_id": token, "task_id": TASK, "root_task_id": TASK,
               "surface": seat.request.surface, "slot_id": seat.slot_id, "operation_id": seat.operation,
               "source": "review_substrate", "category": "review", "request": {"prompt": "synthetic"},
               **({"daemon_store_id": store_id} if store_id else {})}
    facts = {"task_id": TASK, "root_task_id": TASK, "route_id": "synthetic", "source": "review_substrate",
             "category": "review", "settled": True, "terminal_state": "cancelled", "_invocation_started_ordinal": 2,
             **({"daemon_store_id": store_id} if store_id else {})}
    with store.open_store(root, write=True) as txn:
        txn.put_row(inv.INVOCATIONS, token, {"state": "started", "run_id": runs[0], "request": request,
                                             "request_ordinal": 1, "started_ordinal": 2})
        bound, before = token, ""
        for ordinal, run in enumerate(runs):
            if before:  # its own START under the stopped run, as ``join_recorded_review_continuation`` reads it
                bound = delegate_custody.idempotency_key("review_continue", bound, before)
                txn.put_row(inv.INVOCATIONS, bound, {
                    "state": "started", "run_id": run, "request_ordinal": 2 * ordinal + 1,
                    "started_ordinal": 2 * ordinal + 2,
                    "request": {**request, "invocation_id": bound, "request": {"continueFrom": before}}})
            txn.put_custody(run, {**facts, "run_id": run, "invocation_id": bound, "continuation_of": before},
                            state=current.CLOSED)
            before = run
        if foreign:
            claimed = delegate_custody.idempotency_key("review_continue", token, runs[0])
            txn.put_custody(foreign, {**facts, "run_id": foreign, "task_id": "another-task", "invocation_id": claimed,
                                      "continuation_of": runs[0]}, state=current.CLOSED)


@pytest.mark.parametrize("binding", ["first_start", "legacy_successor", "foreign", "stop"])
def test_a_stops_words_that_did_not_read_in_time_are_read_again_from_its_own_run_and_reach_its_room(
        tmp_path, monkeypatch, binding):
    """#3813 C3: a delegated reviewer was stopped after writing its findings; the live producer kept its receipt with
    the whole output's read still owed (its artifact GET timed out: ``retry: transient``). Its author ended, and the
    after-end pass collects the stop from that receipt at $0. The first late read still times out: the duty stays
    owed, nothing is published and the seat's gap is kept as it was. The next pass reads the same artifact from the
    run the receipt proves (its first start's run, or a legacy Continue successor recorded under it, never by the
    first START alone) and its masked words reach the author's room once, voting nothing; nothing is sent, started or
    bought, and the seat's prompt is read once. ``foreign``: the receipt names a run its own start does not prove
    (bound to another task), so its room gets a named gap and never that run's words. ``stop``: Stop between the run's
    detail and its artifact reads no artifact (base: the late read restored the first START's run and re-read the
    START, and a read that did not answer was published as the stop's final words)."""
    from ouroboros import claudexor_daemon
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from tests._terminal_answer_pair import B_PATH, meta, transient
    from tests.launcher_network_guard import deny_real_network

    whole = f"{WORDS['t1']}: auth_token = {SECRET} near lock.py:2. " + "Other notes stay advisory. " * 12 + TAIL
    first, successor, elsewhere = "run-t1", "run-t1-continued", "run-elsewhere"
    final = {"first_start": first, "stop": first, "legacy_successor": successor, "foreign": elsewhere}[binding]
    t1 = _seat("t1", session=True, reason=WORDS["t1"])
    world = _world(tmp_path, monkeypatch, [t1, _seat("cpl", "coupling")])
    _started_runs(world.root, t1, [first, successor] if binding == "legacy_successor" else [first],
                  foreign=elsewhere if binding == "foreign" else "")
    detail = {"summary": {"state": "cancelled", "outputConformance": "",
                          "failure": {"code": "run_cancelled", "safeMessage": "The run was cancelled"}},
              "primaryOutput": meta(B_PATH, whole, preview=whole[:40])}
    engine = _StopEngine(detail, [transient("the stop's artifact"), transient("the stop's artifact"), whole.encode()])
    steps = [{"from_run_id": first, "run_id": final, "resumable": {}}] if final != first else []
    _stopped_seat_receipt(world.root, t1, engine, final, {
        "delegated_run_started": True, "delegated_run_id": final, **({"review_continuations": steps} if steps else {})})
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_: engine)
    if binding == "stop":
        with deny_real_network() as attempts:
            report = replay_owed_late_reviews(world.root, stop=lambda: ("get_run", final) in engine.calls)
        assert not attempts and report["waiting"] == 1 and _late_marks(world.root) == [], report
        assert ("artifact", final) not in engine.calls, "Stop before the artifact read reads no artifact"
        engine.calls.clear()
    if binding != "foreign":
        reads = _pass(world)
        assert world.report["failed"] == 1 and _late_marks(world.root) == [], world.report
        assert [call for call in engine.calls if call[0] != "close"] == [("get_run", final), ("artifact", final)]
    else:
        reads = []
    reads += _pass(world)
    [mark] = _late_marks(world.root)
    texts, sources = _seen(world)
    [body] = map(json.loads, sources["alpha"])
    [seat] = [row for row in body["seats"] if row["slot_id"] == "t1"]
    assert all(run in (first, final) for call in engine.calls if call[0] != "close" for run in call[1:]), engine.calls
    if binding == "foreign":  # its collection refuses the receipt (``validate_producer_invocation``): no run is read
        assert "partial_output" not in seat["usage"] and "run mismatch" in seat["error"] and engine.calls == [], seat
        assert WORDS["t1"] not in _shown(texts, sources)
    else:
        kept = seat["usage"]["partial_output"]
        assert (kept["partial"], kept["votes"]) == (True, False) and "retry" not in kept, kept
        assert seat["status"] == "error" and seat["failure_code"] == "review_run_cancelled" and not seat.get("raw_text")
        assert kept["text"].startswith(WORDS["t1"]) and kept["text"].endswith(TAIL) and "REDACTED" in kept["text"]
        assert engine.calls.count(("artifact", final)) == 2 and engine.served == [], engine.calls
    # The collecting pass unpacks the prompt once; retries still verify its manifest.
    assert reads.count("op-t1_prompt") == 1, reads
    assert _outcome(mark).get("verdict") != "FAIL" and _held_and_waiting(world.root) == (False, set())
    _no_secret(texts, sources)
    _nothing_elsewhere(texts, ("t1", "cpl"))
    calls = list(engine.calls)
    assert _pass(world) == [] and engine.calls == calls
    assert [found["id"] for found in _late_marks(world.root)] == [mark["id"]]
    assert _purchases(world.root) == world.purchases


@pytest.mark.parametrize('handoff', ['accepted', 'refused'])
def test_a_closed_commit_wave_preserves_an_unread_stop_until_its_duty_takes_the_roster(tmp_path, monkeypatch, handoff):
    from ouroboros import claudexor_daemon, review_ledger, review_pause, review_state, store
    from ouroboros.late_review_marks import OWED_SET
    from ouroboros.tools import git
    from ouroboros.tools.commit_gate import _return_commit_feedback
    from ouroboros.tools.registry import ToolContext
    from tests._terminal_answer_pair import B_PATH, meta, transient

    stopped, answered = _seat('t1', session=True), _seat('s1')
    world = _world(tmp_path, monkeypatch, [stopped, answered])
    root, run_id = world.root, 'run-t1'
    store_id = 'commit-test-store'
    _started_runs(root, stopped, [run_id], store_id=store_id)
    whole = 'Recovered before the registration was released. ' * 6 + TAIL
    engine = _StopEngine({'context': {'storeId': store_id},
                          'summary': {'state': 'cancelled', 'failure': {'code': 'run_cancelled'}},
                          'primaryOutput': meta(B_PATH, whole, preview=whole[:40])},
                         [transient('first artifact'), whole.encode()])
    engine.store_identity = store_id
    actor = _stopped_seat_receipt(root, stopped, engine, run_id, {'delegated_run_started': True, 'delegated_run_id': run_id})
    monkeypatch.setattr(claudexor_daemon, 'read_owned_gateway', lambda **_: engine)
    repo = root / 'repo'
    state = review_state.load_state(root)
    [attempt] = state.attempts
    attempt.repo_key, attempt.tool_name = review_state.make_repo_key(repo), 'commit_reviewed'
    review_state.save_state(root, state)
    rows = [{**asdict(actor), 'usage': {**actor.usage, 'partial_output': {
        'partial': True, 'votes': False, 'retry': 'transient'}}}, asdict(answered.actor)]
    settled = review_ledger.revise_record(root, RECORD, lambda old: {**old, 'state': 'settled', 'rows': [
        {**row, 'operation_state': 'settled', 'status': 'error' if row['seat_id'] == 't1' else 'responded'}
        for row in old['rows']]})
    verdict = settled.get('verdict')
    ctx = ToolContext(repo_dir=repo, drive_root=root, task_id=TASK)
    ctx._last_triad_raw_results, ctx._current_review_attempt_number = rows, 1
    ctx._current_review_retry_key, ctx._current_review_record_id = WAVE, RECORD
    staged = []
    monkeypatch.setattr(git, '_settle_own_staging', lambda _ctx, **terms: staged.append(terms) or '')
    write_duty = review_pause.owe_unwaited_review

    def owe(*args, **kw):
        [closed] = review_state.load_state(root).attempts
        assert review_state._stop_read_held(closed) and closed.attempt == 1
        assert (closed.status, closed.phase) == ('reviewed', 'review_only')
        return write_duty(*args, **kw) if handoff == 'accepted' else False

    monkeypatch.setattr(review_pause, 'owe_unwaited_review', owe)
    feedback = _return_commit_feedback(ctx, attempt.commit_message, 0, {'fingerprint': SUBJECT}, {'fingerprint': SUBJECT})
    assert feedback['status'] == 'reviewed' and staged == [{'retain': False, 'collected_wave': True}]
    assert _held_and_waiting(root) == (handoff == 'refused', set())
    with store.open_store(root, write=False) as txn:
        assert bool(txn.set_rows(OWED_SET)) == (handoff == 'accepted')
    _pass(world)
    assert _held_and_waiting(root) == (False, set()) and review_ledger.load_record(root, RECORD).get('verdict') == verdict
    [mark] = _late_marks(root)
    texts, sources = _seen(world)
    assert TAIL in _shown(texts, sources) and _outcome(mark).get('verdict') != 'FAIL'
    assert [call for call in engine.calls if call[0] != 'close'] == [('get_run', run_id), ('artifact', run_id)]
    assert _purchases(root) == world.purchases
    _pass(world)
    assert [seen['id'] for seen in _late_marks(root)] == [mark['id']]


def test_a_wave_that_returned_whole_with_a_stops_words_still_unread_owes_that_read_to_its_room(tmp_path, monkeypatch):
    """#3813 C3: the author waited and its wave returned whole, but a stopped seat's words did not read in time
    (``retry: transient``). That one read is owed to its room after its author ends (``left="stop_read"``); a wave
    whose stops kept their words owes nothing, and a mail-left duty already owed for the wave is not replaced (base:
    a whole return owed nothing, so those words never reached any room)."""
    from ouroboros import review_pause, store
    from ouroboros.late_review_marks import OWED_SET

    root = tmp_path / "data"
    (root / "state").mkdir(parents=True)
    monkeypatch.setattr("ouroboros.config.DATA_DIR", root)
    owed = {"partial": True, "votes": False, "retry": "transient", "gap": "the artifact did not answer"}
    kept = {"partial": True, "votes": False, "text": "The latch fails."}

    def settle(rows, record_id):
        ctx = SimpleNamespace(task_id=TASK, drive_root=root, _review_detached_operations=[])
        review_pause.bind_wave_settlement(ctx, {"record_id": record_id, "state": "settled"}, surface="change",
                                          retry_key=WAVE, durable=True, seats=rows)

    def duties():
        with store.open_store(root, write=False) as txn:
            return {key: row["left_review"].get("left") for key, row in txn.set_rows(OWED_SET).items()}

    settle([{"slot_id": "t1", "usage": {"partial_output": kept}}], "rl-kept")
    assert duties() == {}
    settle([{"slot_id": "s1", "status": "responded"}, {"slot_id": "t1", "usage": {"partial_output": owed}}], RECORD)
    assert list(duties().values()) == ["stop_read"]


def test_a_late_read_of_a_stop_reads_only_a_run_its_own_start_proves(tmp_path, monkeypatch):
    """#3813 C3, the late read alone (``reread_stopped_output``) for a seat an earlier version closed: a receipt
    naming a run its own start does not prove (bound to another task) gets a named gap and no engine read; one with
    no started run of its own likewise; its own first run reads under the seat's verified wait, and Stop asked before
    the artifact reads none (base: the late read restored no proof and asked no Stop before the artifact)."""
    from ouroboros import claudexor_daemon, review_pause
    from ouroboros.review_session_custody import reread_stopped_output
    from tests._terminal_answer_pair import B_PATH, meta

    whole = f"{WORDS['t1']} " + "Other notes stay advisory. " * 12 + TAIL
    t1 = _seat("t1", session=True)
    world = _world(tmp_path, monkeypatch, [t1, _seat("cpl", "coupling")])
    _started_runs(world.root, t1, ["run-t1"], foreign="run-elsewhere")
    detail = {"summary": {"state": "cancelled", "outputConformance": ""},
              "primaryOutput": meta(B_PATH, whole, preview=whole[:40])}
    engine = _StopEngine(detail, [whole.encode(), whole.encode()])
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_: engine)
    outcome = {"operation_id": t1.operation, "slot_id": "t1", "failure_code": "review_run_cancelled",
               "recovery_binding": {"pending_invocation_id": "inv-t1"}, "usage": {"delegated_run_id": "run-elsewhere"}}
    assert "does not prove" in reread_stopped_output(world.root, outcome)["gap"] and engine.calls == []
    unbound = {**outcome, "recovery_binding": {}}
    assert "no started run" in reread_stopped_output(world.root, unbound)["gap"] and engine.calls == []
    own, wait = {**outcome, "usage": {"delegated_run_id": "run-t1"}}, {}
    with pytest.raises(review_pause._StopAsked):
        reread_stopped_output(world.root, own, wait=wait, stop=lambda: True)
    assert ("artifact", "run-t1") not in engine.calls and ("get_run", "run-t1") in engine.calls
    words = reread_stopped_output(world.root, own, wait=wait)
    assert words["text"].endswith(TAIL) and (words["partial"], words["votes"]) == (True, False), words
    assert engine.calls.count(("artifact", "run-t1")) == 1 and engine.served == [whole.encode()]


# R5 findings 1 and 8 (#3813), after Astra's reproductions: a whole wave whose stopped seat's run output did not read
# in time keeps that read owed through a refused handoff, an exact repair and a Continue, and the after-end pass
# publishes the stop's own words at no new cost. Fixtures are taken by name; the shared gateway pin is applied in the
# test, so no autouse fixture of another module reaches this one's tests.
from tests.test_review_explicit_continuation import author as _k8_author, fake_route as _k8_route, stopped_wave as _k8_stopped_wave  # noqa: E402

author, fake_route, stopped_wave = _k8_author, _k8_route, _k8_stopped_wave


def _k8_offline(monkeypatch):
    """No catalog and no real connection for the whole test. The event loop's own loopback self-pipe still pairs (on
    Windows ``socketpair`` connects); every other connect, connect_ex or HTTP(S) open is refused and recorded."""
    import http.client

    import requests

    from ouroboros import claudexor_daemon
    from ouroboros.gateways import claudexor as gateway_module
    from tests._socket_seal import block_network_except_socketpair

    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: gateway_module.ClaudexorGateway())

    def offline(*_args, **_kwargs):
        raise requests.ConnectionError("no catalog for simulated reviews")

    attempts = []

    def denied(*args, **_kwargs):
        attempts.append(repr(args[1:]))
        raise AssertionError("a simulated review attempted real HTTP/socket I/O")

    monkeypatch.setattr(requests, "get", offline)
    for connection in (http.client.HTTPConnection, http.client.HTTPSConnection):
        monkeypatch.setattr(connection, "connect", denied)
    block_network_except_socketpair(monkeypatch, denied)
    return attempts


@pytest.mark.parametrize("stopped_wave,mode", [
    (False, "refusal"), (False, "choice_refusal"), (False, "continue"), (False, "mail"), (False, "mail_first"),
    ("two-sessions", "mail"), ("two-sessions", "mail_first"), ("two-sessions", "mail_gap"),
], indirect=["stopped_wave"])
def test_k8_a_stop_owed_its_words_keeps_them_through_refusal_and_continue(stopped_wave, fake_route, monkeypatch, mode):
    from ouroboros import claudexor_daemon, late_review_marks, review_ledger, review_pause, review_state, review_state_custody
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.review_continuation import successor_operation_id
    from ouroboros.task_results import write_task_result
    from tests import test_review_explicit_continuation as continuation
    from tests._shared import offline_provider_catalog
    from tests._terminal_answer_pair import B_PATH, meta, permanent, transient
    from tests.test_receptive_commit_review import _join, _notices, until
    from tests.test_review_owner_loss_collection import _owed

    a, words = stopped_wave, "Original unmet finding in delegate X, protect the writer in handler Y. " * 5
    running, release = threading.Event(), threading.Event()
    mail = mode.startswith("mail")
    two = a.engine.fates.get("run-2") == "stop"
    successor = "run-3" if two else "run-2"
    stopped_runs = ("run-1", "run-2") if two else ("run-1",)
    original = a.engine.detail

    def detail(gateway, run):
        if mail and run == successor and not release.is_set():
            running.set()
            return continuation._terminal_detail("", state="running")
        result = original(gateway, run)
        if run in stopped_runs:
            result["primaryOutput"] = meta(B_PATH, words, preview=words[:35])
        return result

    monkeypatch.setattr(a.engine, "detail", detail)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kwargs: fake_route())
    net = _k8_offline(monkeypatch)
    fake_route.artifact_error = transient()
    with offline_provider_catalog(monkeypatch):
        with monkeypatch.context() as scoped:
            if mode in {"refusal", "choice_refusal"}:  # the exact stop-read handoff is refused within the wave
                scoped.setattr(late_review_marks, "owe_after_end", lambda *_args, **_kwargs: False)
            first = continuation._wave(a)
        offers = {item["run_id"]: item for item in first["continuable_seats"]}
        assert offers.keys() == set(stopped_runs)
        offer = offers["run-1"]
        assert first["state"] == "settled"
        held = review_state.load_state(a.data).attempts[-1]
        assert review_pause._owes_stop_read(held.triad_raw_results)
        if mode in {"refusal", "choice_refusal"}:  # the row itself stays held for the derived pass
            assert not _owed(a.data) and held.late_result_pending and not held.owed_roster_publication
            if mode == "choice_refusal":
                prior = review_ledger.load_record(a.data, first["record_id"])
                sid = offer["seat_id"]
                op = successor_operation_id(prior["record_id"], sid, offer["operation_id"])
                choice = SimpleNamespace(seat_id=sid, rejoin=None, entry={"operation_id": op})

                def refuse_choice(*_args):
                    from ouroboros.review_checking_prune import _review_rounds
                    from ouroboros.tools.review_change_custody import settled_seats
                    from ouroboros.tools.review_subject import checkout_token

                    saved = review_state.load_state(a.data).attempts[-1]
                    assert saved.late_result_pending and saved.owed_roster_publication
                    [prechoice] = _owed(a.data).values()
                    assert prechoice["left_review"]["selected_operations"] == [op]
                    assert settled_seats(a.data, saved)[1]  # this repair has proven seats to checkpoint
                    active, _owners = _review_rounds(a.data, repair=True)
                    assert checkout_token(saved.review_retry_key, task_id=saved.task_id) in active
                    raise RuntimeError("synthetic refused ledger write")

                with pytest.raises(RuntimeError, match="synthetic refused ledger write"):
                    review_state_custody.record_explicit_selection(
                        a.ctx, a.data, prior, SimpleNamespace(task_id=a.ctx.task_id, retry_key=held.review_retry_key),
                        [choice], refuse_choice,
                    )
                retained = review_state.load_state(a.data).attempts[-1]
                assert not _owed(a.data) and not retained.owed_roster_publication
                assert review_state_custody._stop_read_held(retained)
        else:  # the durable pinned handoff released the hold: no extra duty, no extra hold
            assert _owed(a.data) and held.owed_roster_publication and not held.late_result_pending
            args = {"review_reference": first["review_reference"], "continue_seats": continuation._selected(offer)}
            if mail:
                outcome = {}
                thread = continuation._change(a, outcome, **args)
                try:
                    assert running.wait(20), outcome
                    write_owner_message(a.data, "Please respond before review finishes", a.ctx.task_id)
                    _join(thread)
                    assert continuation._review_json(outcome["result"])["state"] == "pending"
                    assert any(row["reason"] == review_pause.ADDRESSED_EVENT for row in a.ctx._review_detached_operations)
                    assert len(_owed(a.data)) == 2  # stop_read and an actual addressed generation, neither staged by the test
                finally:
                    release.set()
                until(lambda: _notices(a, surface="change"), timeout=30)
            else:
                assert continuation._call(a, **args)["state"] == "settled"
        fake_route.artifact_error, fake_route.artifact_bytes = None, words.encode()
        if mode == "mail_gap":
            get_artifact = fake_route.get_run_artifact

            def get_with_final_gap(gateway, run_id, path):
                if (run_id, path) == ("run-2", B_PATH):
                    gateway.artifact_gets.append((run_id, path))
                    raise permanent("the second stopped output")
                return get_artifact(gateway, run_id, path)

            monkeypatch.setattr(fake_route, "get_run_artifact", get_with_final_gap)
        write_task_result(a.data, a.ctx.task_id, "completed", chat_id=7)
        posts = len(a.engine.posts)

        def reads(run_id):
            return sum((run, path) == (run_id, B_PATH) for gateway in fake_route.instances for run, path in gateway.artifact_gets)

        old_reads = {run: reads(run) for run in stopped_runs}
        if mail:
            duties = sorted(_owed(a.data).items(), key=lambda item: (item[1]["left_review"].get("left") == "stop_read")
                            == (mode == "mail_first"))
            for duty_id, duty in duties:  # same after-end entry point, with the other permissible replay order
                assert late_review_marks._settle_owed(a.data, duty_id, duty) == "settled"
        else:
            late_review_marks.replay_owed_late_reviews(a.data)
        late_review_marks.replay_owed_late_reviews(a.data)  # no repeated material read on the second pass
        assert not net and len(a.engine.posts) == posts  # no new generation bought
        assert all(reads(run) == old_reads[run] + 1 for run in stopped_runs) and not _owed(a.data)
        sources = [json.loads(read_actor_source_bytes(a.data, a.ctx.task_id, mark["target_ref"])) for mark in _late_marks(a.data)]
        [old] = [seat for source in sources for seat in source["seats"] if seat.get("operation_id") == offer["operation_id"]
                 and ((seat.get("usage") or {}).get("partial_output") or {}).get("text") == words]
        assert old["usage"]["partial_output"]["votes"] is False
        if mail:
            [generation] = [source for source in sources if source.get("left") != "stop_read"]
            assert any(seat.get("operation_id") != offer["operation_id"] and continuation.SESSION_ANSWER in seat.get("raw_text", "")
                       for seat in generation["seats"])
        if two:
            second_op = offers["run-2"]["operation_id"]
            [base] = [source for source in sources if source.get("left") == "stop_read"]
            [kept] = [(seat.get("usage") or {})["partial_output"] for seat in base["seats"]
                      if seat.get("operation_id") == second_op]
            assert kept["votes"] is False and (kept.get("gap") and not kept.get("retry") if mode == "mail_gap"
                                               else kept.get("text") == words)
            [unchanged] = [seat for seat in generation["seats"] if seat.get("operation_id") == second_op]
            assert unchanged["status"] in {"error", "interrupted"} and not (unchanged.get("usage") or {}).get("partial_output")
        latest = review_state.load_state(a.data).attempts[-1]
        assert not latest.late_result_pending and not latest.owed_roster_publication


def _k8_stop(operation):
    return {"slot_id": "t1", "operation_id": operation, "status": "error", "failure_code": "review_session_stopped",
            "usage": {"partial_output": {"partial": True, "votes": False, "retry": "transient"}}}


def _k8_continued(monkeypatch, *, current_lineage=None, starts=None, successor=None):
    """One seat continued twice: two exact stopped rows kept by their decisions, the current roster row the last
    successor. Each keyword breaks exactly one proof ``frozen_rows`` asks for."""
    from ouroboros import delegate_invocation, review_pause
    from ouroboros import review_continuation as rc

    first = rc.successor_operation_id(RECORD, "t1", "op-t1")
    second = rc.successor_operation_id(RECORD, "t1", first)
    entries = [{"supersedes": "op-t1", "operation_id": first, "surface": "multi_model_review",
                "predecessor_invocation_id": "start-0", "stopped_row": _k8_stop("op-t1")},
               {"supersedes": first, "operation_id": successor or second, "surface": "multi_model_review",
                "predecessor_invocation_id": "start-1", "stopped_row": _k8_stop(first)}]
    record = {"record_id": RECORD, "task_id": TASK, "rows": [{"seat_id": "t1", "operation_id": second,
                                                             "superseded_operation_ids": ["op-t1", first],
                                                             "continuations": entries}]}
    known = {"start-0": {"task_id": TASK, "slot_id": "t1", "operation_id": "op-t1", "surface": "multi_model_review"},
             "start-1": {"task_id": TASK, "slot_id": "t1", "operation_id": first, "surface": "multi_model_review"},
             **(starts or {})}
    current = {"slot_id": "t1", "operation_id": second, "operation_state": "settled", "status": "ok",
               "superseded_operation_ids": ["op-t1", first] if current_lineage is None else current_lineage}
    monkeypatch.setattr(delegate_invocation, "invocation_state", lambda _root, token: known.get(token))
    monkeypatch.setattr(review_pause, "_left_rows", lambda _attempt: iter([("multi_model_review", "t1", current)]))
    return record, current, first


def test_k8_every_stop_a_continue_superseded_is_frozen_evidence_and_never_the_roster(monkeypatch):
    from ouroboros import review_continuation as rc

    record, current, first = _k8_continued(monkeypatch)
    before = json.dumps(current, sort_keys=True)
    frozen = list(rc.frozen_rows(None, record, object()))
    assert [row["operation_id"] for _surface, _slot, row in frozen] == ["op-t1", first]  # one slot, two stops kept
    assert all(row["frozen_by"] and row["usage"]["partial_output"]["votes"] is False for _s, _k, row in frozen)
    assert json.dumps(current, sort_keys=True) == before and current["operation_id"] != first  # the roster as it was
    assert list(rc.frozen_rows(None, record, None)) == []  # no attempt row: no lineage, nothing proven


@pytest.mark.parametrize("broken", ["roster_lineage", "start_other_operation", "start_missing", "successor_id"])
def test_k8_an_unproven_historical_operation_of_the_same_slot_is_not_surfaced(monkeypatch, broken):
    from ouroboros import review_continuation as rc

    changes = {"roster_lineage": {"current_lineage": ["op-t1"]},
               "start_other_operation": {"starts": {"start-1": {"task_id": TASK, "slot_id": "t1", "operation_id": "op-x",
                                                                "surface": "multi_model_review"}}},
               "start_missing": {"starts": {"start-1": None}},
               "successor_id": {"successor": "op-forged"}}[broken]
    record, _current, _first = _k8_continued(monkeypatch, **changes)
    assert [row["operation_id"] for _s, _k, row in rc.frozen_rows(None, record, object())] == ["op-t1"]
