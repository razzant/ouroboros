"""Pending inventories use typed facts; replay and one-time legacy backfill read exact bodies. The same job reads the
journal back for what an older build sent again."""
import json

import pytest

from ouroboros import delegate_custody as custody, delegate_pending, maintenance, process_custody, store
from ouroboros import delegate_custody_current as current, delegate_invocation as inv
from ouroboros.jsonl_tail import JsonlChainSnapshot
from ouroboros.observability import write_blob


def request(root, identity):
    return {"type": custody.START_REQUESTED, "task_id": "owner", "invocation_id": identity,
            "request_ref": write_blob(root, {"prompt": "exact assignment", "model": "original",
                                             "access": "readonly", "mode": "ask"}, kind="json")}


def test_start_publication_keeps_request_facts_until_start_or_definite_refusal(tmp_path, monkeypatch):
    for identity in ("started", "refused", "uncertain"):
        event = request(tmp_path, identity)
        assert custody.emit(tmp_path, custody.START_REQUESTED, event)
    monkeypatch.setattr(delegate_pending, "request_body", lambda *a: pytest.fail("inventory read history"))
    assert all(row["request"] is None and row["request_ref"] for row in custody.pending_invocations(tmp_path))
    assert custody.emit(tmp_path, custody.STARTED, {"invocation_id": "started", "run_id": "run", "task_id": "owner"})
    assert custody.emit(tmp_path, custody.START_FAILED, {"invocation_id": "refused", "definite": True})
    assert custody.emit(tmp_path, custody.START_FAILED, {"invocation_id": "uncertain", "definite": False})
    assert [row["invocation_id"] for row in custody.pending_invocations(tmp_path)] == ["uncertain"]


@pytest.mark.parametrize("cached", [False, True])
def test_legacy_backfill_reads_only_open_requests_once_and_preserves_an_unreadable_source(tmp_path, monkeypatch, cached):
    from ouroboros.delegate_registration_policy import independent_review_without_apply

    events = [{**request(tmp_path, identity), "source": "review_substrate"}
              for identity in ("open", "closed", "unknown")]
    events[-1]["request_ref"]["sha256"] = "0" * 64
    events.append({"type": custody.STARTED, "invocation_id": "closed", "run_id": "closed"})
    with store.open_store(tmp_path, write=True) as txn:
        current.write_fold(txn, current.fold(events), replace=True)
        if cached:
            for key, facts in txn.set_rows("custody_open").items():
                txn.put_row("custody_open", key, {**facts, "pending": delegate_pending.pending_invocations(
                    tmp_path, [facts["request"]], materialize=False)})
            txn.set_meta("job:pending_invocations", {"state": "done"})
    original, read = delegate_pending.pending_invocations, []
    def observe(root, rows=None, **kwargs):
        if rows is not None:
            read.extend(row["invocation_id"] for row in rows)
        return original(root, rows, **kwargs)
    monkeypatch.setattr(delegate_pending, "pending_invocations", observe)
    resolve = delegate_pending.request_body
    monkeypatch.setattr(delegate_pending, "request_body", lambda *a: pytest.fail("inventory read a blob"))
    assert {row["invocation_id"] for row in custody.pending_invocations(tmp_path)} == {"open", "unknown"}
    read.clear()  # a legacy reader may project the same typed identity, without a body read
    bodies = []
    def resolve_once(root, row, **options):
        bodies.append(row["invocation_id"])
        return resolve(root, row, **options)
    monkeypatch.setattr(delegate_pending, "request_body", resolve_once)
    assert maintenance.run_job(tmp_path, "pending_invocations")["items"] == 2
    assert sorted(read) == ["open", "unknown"]
    assert sorted(bodies) == ["open", "unknown"]
    monkeypatch.setattr(delegate_pending, "request_body", lambda *a: pytest.fail("completed backfill/inventory read a blob"))
    assert maintenance.run_job(tmp_path, "pending_invocations") is None
    rows = {row["invocation_id"]: row for row in custody.pending_invocations(tmp_path)}
    assert rows["open"]["request"] is None and resolve(tmp_path, rows["open"])["model"] == "original"
    assert rows["unknown"]["request"] is None and rows["unknown"]["request_ref"]
    assert resolve(tmp_path, rows["unknown"]) is None
    assert independent_review_without_apply(rows["open"]) is True
    assert independent_review_without_apply(rows["unknown"]) is False
    assert sorted(read) == ["open", "unknown"]


def test_backfill_cannot_resurrect_a_start_that_wins_during_source_read(tmp_path, monkeypatch):
    with store.open_store(tmp_path, write=True) as txn:
        txn.put_row("custody_open", "invocation:racing", {"request": request(tmp_path, "racing")})
    original = delegate_pending.pending_invocations
    def racing(root, rows=None, **kwargs):
        body = original(root, rows, **kwargs)
        custody.emit(root, custody.STARTED, {"invocation_id": "racing", "run_id": "run"})
        return body
    monkeypatch.setattr(delegate_pending, "pending_invocations", racing)
    maintenance.run_job(tmp_path, "pending_invocations")
    assert custody.pending_invocations(tmp_path) == []


def test_backfill_does_not_mark_a_racing_import_done(tmp_path, monkeypatch):
    with store.open_store(tmp_path, write=True) as txn:
        current.write_fold(txn, current.fold([request(tmp_path, "first")]), replace=True)
    original, raced = delegate_pending.pending_invocations, []
    def arriving(root, rows=None, **kwargs):
        if not raced:
            raced.append(True)
            with store.open_store(root, write=True) as txn:
                current.write_fold(txn, current.fold([request(root, "arriving")]), replace=False)
        return original(root, rows, **kwargs)
    monkeypatch.setattr(delegate_pending, "pending_invocations", arriving)
    assert maintenance.run_job(tmp_path, "pending_invocations")["state"] == "pending"
    assert maintenance.run_job(tmp_path, "pending_invocations")["state"] == "done"
    assert {row["invocation_id"] for row in custody.pending_invocations(tmp_path)} == {"first", "arriving"}


def test_backfill_leaves_a_request_that_changed_meanwhile_to_its_next_run(tmp_path, monkeypatch):
    with store.open_store(tmp_path, write=True) as txn:
        txn.put_row("custody_open", "invocation:changing", {"request": request(tmp_path, "changing")})
    original, raced = delegate_pending.pending_invocations, []
    def changing(root, rows=None, **kwargs):
        if not raced:
            raced.append(True)
            with store.open_store(root, write=True) as txn:
                facts = txn.get_row("custody_open", "invocation:changing")
                txn.put_row("custody_open", "invocation:changing", {**facts, "start_lookup": {"reason": "asked"}})
        return original(root, rows, **kwargs)
    monkeypatch.setattr(delegate_pending, "pending_invocations", changing)
    assert maintenance.run_job(tmp_path, "pending_invocations") == {"state": "pending", "items": 0}
    assert maintenance.run_job(tmp_path, "pending_invocations") == {"state": "done", "items": 1}
    with store.open_store(tmp_path, write=False) as txn:
        facts = txn.get_row("custody_open", "invocation:changing")
    assert facts["start_lookup"] == {"reason": "asked"} and "request_shape" in facts["pending"][0]


def requested(root, *identities):
    """These starts are requested, in this order; returns the ordinal of each."""
    assert all(custody.emit(root, custody.START_REQUESTED, request(root, identity)) for identity in identities)
    rows = {row["invocation_id"]: row["custody_ordinal"] for row in custody.custody_rows(root)}
    return [rows[identity] for identity in identities]


def older(root, monkeypatch, kind, identity, **facts):
    """An older build records this of a start and marks nothing."""
    advance = inv.advance
    with monkeypatch.context() as body:
        body.setattr(inv, "advance", lambda *a: {key: fact for key, fact in advance(*a).items() if key != inv.REPLAYED})
        assert custody.emit(root, kind, {"invocation_id": identity, "task_id": "owner", "run_id": "", **facts})


def rotate(root, name):
    """What the log's own rotation does to the live journal."""
    (root / "archive").mkdir(exist_ok=True)
    custody.event_log_path(root).rename(root / "archive" / f"events_{name}.jsonl")


def known(root, *ordinals):
    with store.open_store(root, write=False) as txn:
        return [delegate_pending.replays_read(txn, ordinal) for ordinal in ordinals]


def marked(root):
    with store.open_store(root, write=False) as txn:
        return {identity for identity, record in txn.set_rows(inv.INVOCATIONS).items() if record.get(inv.REPLAYED)}


@pytest.fixture
def reads(monkeypatch):
    """The journal segments the job reads, by number; ``reads.on`` answers each read first."""
    class Reads(list):
        on = staticmethod(lambda _number: None)
    seen, segment = Reads(), JsonlChainSnapshot.segment
    def counted(self, index):
        seen.append(index)
        seen.on(len(seen))
        return segment(self, index)
    monkeypatch.setattr(JsonlChainSnapshot, "segment", counted)
    return seen


def test_one_journal_read_marks_every_open_start_an_older_build_sent_again(tmp_path, monkeypatch, reads):
    """What the outbox still holds counts too. A read that nobody asked for opens no journal."""
    names = ["first", "requested", "unreachable", "queued", "refused", "unproven", "retired", "parked", "only looked up",
             "bound", "last"]
    ordinals = requested(tmp_path, *names)
    older(tmp_path, monkeypatch, custody.START_REQUESTED, "requested")
    older(tmp_path, monkeypatch, custody.RECONCILED, "unreachable", action="recovery_unreachable")
    older(tmp_path, monkeypatch, custody.RECONCILED, "queued", action="recovery_pending")
    older(tmp_path, monkeypatch, custody.START_FAILED, "refused", reason="recovery_refused_busy", definite=False)
    older(tmp_path, monkeypatch, custody.RECONCILED, "unproven", action="invocation_retained", reason="start_refusal_unproven")
    older(tmp_path, monkeypatch, custody.RECONCILED, "retired", action="invocation_retired")
    older(tmp_path, monkeypatch, custody.RECONCILED, "only looked up", action="invocation_retained", reason="accepted_start_not_found")
    older(tmp_path, monkeypatch, custody.RECONCILED, "bound", action="recovery_unreachable")
    assert custody.emit(tmp_path, custody.STARTED, {"invocation_id": "bound", "run_id": "run", "task_id": "owner"})
    with monkeypatch.context() as cut:
        cut.setattr(current, "flush_outbox", lambda _root: 0)
        older(tmp_path, monkeypatch, custody.RECONCILED, "parked", action="recovery_unreachable")
    assert maintenance.run_job(tmp_path, "pending_invocations")["state"] == "done" and not reads
    assert known(tmp_path, *ordinals) == [False] * 11 and marked(tmp_path) == set()
    delegate_pending.ask_replays(tmp_path, ordinals[5])  # one read serves every open start, and those still to come
    delegate_pending.ask_replays(tmp_path, ordinals[0])
    assert known(tmp_path, *ordinals) == [False] * 11
    assert maintenance.run_job(tmp_path, "pending_invocations")["state"] == "done" and reads == [0]
    assert known(tmp_path, *ordinals) == [True] * 11
    assert marked(tmp_path) == {"requested", "unreachable", "queued", "refused", "unproven", "retired", "parked"}
    delegate_pending.ask_replays(tmp_path, ordinals[3])
    assert maintenance.run_job(tmp_path, "pending_invocations") is None and known(tmp_path, *requested(tmp_path, "new")) == [True]
    monkeypatch.setattr(process_custody, "_SESSION_ID", "the next server process")
    assert known(tmp_path, *ordinals) == [False] * 11


@pytest.mark.parametrize("lost", [None, "delegate_terminal_custody_reconciled", "delegated_runs_unreconciled",
                                  "delegate_supervision_wait_entered"])
def test_rows_of_every_type_are_met_and_any_lost_one_leaves_the_start_unknown(tmp_path, lost):
    """These production types say nothing of a start. The index names no type, so a lost row may have been a replay's."""
    from types import SimpleNamespace

    from ouroboros import delegate_supervision, delegate_terminal

    [own] = requested(tmp_path, "own")
    audited = {"task_id": "another", "trigger": "finalization", "audit_status": "ok", "outcomes": [], "unreconciled": []}
    delegate_terminal._emit_audit_evidence(tmp_path, audited)
    delegate_terminal._emit_audit_evidence(tmp_path, {**audited, "unreconciled": ["run-9"]})
    assert delegate_supervision._emit(SimpleNamespace(drive_root=tmp_path, task_id="another"),
                                      "delegate_supervision_wait_entered", {"run_id": "run-9", "wait_id": "wait-1"})
    log = custody.event_log_path(tmp_path)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    if lost:
        assert [row["type"] for row in rows].count(lost) == 1
        log.write_text("".join(json.dumps(row) + "\n" for row in rows if row["type"] != lost))
    delegate_pending.ask_replays(tmp_path, own)
    assert maintenance.run_job(tmp_path, "pending_invocations")["state"] == "done"
    assert known(tmp_path, own) == [lost is None] and marked(tmp_path) == set()


REPLAY = {"ts": "then", "type": custody.RECONCILED, "event_id": "of 7.7.0", "invocation_id": "own", "action": "recovery_pending"}


@pytest.mark.parametrize(("left", "colon"), [
    (REPLAY, ": "), ({**REPLAY, "event_id": None}, ": "), ({"ts": "then", "type": custody.START_REQUESTED, "invocation_id": "own"}, ":"),
    ({"ts": "then", "type": custody.STARTED, "run_id": "run-1", "invocation_id": "own"}, ": "),
    ({"ts": "then", "type": custody.START_FAILED, "invocation_id": "own", "definite": False, "reason": "recovery_refused_busy"}, ":"),
    ({"ts": "then", "type": custody.START_FAILED, "invocation_id": "own", "definite": True, "reason": "recovery_refused_busy"}, ": "),
    ({**REPLAY, "action": "invocation_retired"}, ": "),
], ids=["a replay in no index", "a replay without an id", "a second request", "a run", "a refused replay",
        "a refusal taken for the end", "a start called retired"])
def test_later_copies_of_all_that_is_owed_do_not_end_the_read_before_an_older_replay(tmp_path, monkeypatch, reads, left, colon):
    """Two flushes that overlap append a start's request and what follows it once more, behind a row that no index knows:
    request and answer, replay, request and answer. Nothing was recorded before that request. Builds differ in what they
    wrote after a colon."""
    [own] = requested(tmp_path, "own")
    older(tmp_path, monkeypatch, custody.RECONCILED, "own", action="invocation_retained", reason="accepted_start_not_found")
    log = custody.event_log_path(tmp_path)
    copies = log.read_bytes()
    assert copies.count(b"\n") == 2
    rotate(tmp_path, 1)
    row = {name: said for name, said in left.items() if said is not None}
    log.write_text(json.dumps(row, separators=(",", colon)) + "\n")
    rotate(tmp_path, 2)
    log.write_bytes(copies)
    delegate_pending.ask_replays(tmp_path, own)
    assert maintenance.run_job(tmp_path, "pending_invocations")["state"] == "done"
    assert marked(tmp_path) == {"own"} and reads == [2, 1, 0] and known(tmp_path, own) == [True]


CUT = '{"ts": "then", "type": "delegate_run_%s", '


@pytest.mark.parametrize(("cut", "holds"), [
    (CUT % "reconciled" + '"invocation_id": "own", "act', {"after": True, "before": True}),
    (CUT % "reconciled" + '"invocation_id": "another", "act', {"after": False, "before": False}),
    (CUT % "started" + '"run_id": "run-1", "proj', {"after": True, "before": False}),
    ('{"ts": "then", "type": "llm_usage", "invocation_id": "own", "co', {"after": False, "before": False}),
    ('{"ts": "then", "type": "llm_us' + json.dumps(REPLAY), {"after": True, "before": True}),
], ids=["it names the start", "it names another", "it names none", "of another type", "a replay behind one on its line"])
@pytest.mark.parametrize("stands", ["after", "before"])
def test_a_row_cut_short_is_not_taken_for_a_clean_one(tmp_path, monkeypatch, reads, stands, cut, holds):
    """One that names no start may be about any requested before it. The read is stopped behind it and goes on later."""
    monkeypatch.setattr(delegate_pending, "_READ_BYTES", 1)
    log = custody.event_log_path(tmp_path)
    log.parent.mkdir(parents=True)
    ordinals = []
    for number, segment in enumerate(["own", cut, "last"] if stands == "after" else ["first", cut, "own"]):
        if segment is cut:
            log.write_text(cut + "\n")
        else:
            ordinals += requested(tmp_path, segment)
        rotate(tmp_path, number)
    delegate_pending.ask_replays(tmp_path, ordinals[0])
    assert maintenance.run_job(tmp_path, "pending_invocations", should_stop=lambda: len(reads) == 2)["state"] == "pending"
    assert maintenance.run_job(tmp_path, "pending_invocations")["state"] == "done" and reads == [2, 1, 0]
    older_start = {"first"} if stands == "before" and holds["after"] and "own" not in cut else set()
    assert marked(tmp_path) == ({"own"} if holds[stands] else set()) | older_start
    assert known(tmp_path, *ordinals) == [True, True]


@pytest.mark.parametrize("again", [True, False], ids=["appended whole again", "never again"])
@pytest.mark.parametrize("kind", ["its request", "its answer"])
def test_an_indexed_row_cut_short_is_owed_whole(tmp_path, monkeypatch, kind, again):
    [own] = requested(tmp_path, "own")
    older(tmp_path, monkeypatch, custody.RECONCILED, "own", action="invocation_retained", reason="accepted_start_not_found")
    log = custody.event_log_path(tmp_path)
    lines = log.read_bytes().splitlines(keepends=True)
    whole = lines[kind == "its answer"]
    lines[kind == "its answer"] = whole[:-20] + b"\n"
    log.write_bytes(b"".join([*lines, whole] if again else lines))
    delegate_pending.ask_replays(tmp_path, own)
    assert maintenance.run_job(tmp_path, "pending_invocations")["state"] == "done"
    assert known(tmp_path, own) == [again] and marked(tmp_path) == set()


def test_a_row_still_being_written_is_read_once_it_is_whole(tmp_path, reads):
    [own] = requested(tmp_path, "own")
    log = custody.event_log_path(tmp_path)
    row = json.dumps(REPLAY) + "\n"
    for end, state in ((40, "pending"), (len(row), "done")):
        with log.open("a", encoding="utf-8") as live:
            live.write(row[:40] if end == 40 else row[40:])
        if end == 40:
            delegate_pending.ask_replays(tmp_path, own)
        assert maintenance.run_job(tmp_path, "pending_invocations")["state"] == state
        assert (known(tmp_path, own), marked(tmp_path)) == (([True], {"own"}) if state == "done" else ([False], set()))


@pytest.mark.parametrize("ends", ["killed", "stopped"])
@pytest.mark.parametrize("after", [1, 3, 5])
def test_a_journal_read_that_was_cut_off_goes_on_from_its_kept_place(tmp_path, monkeypatch, reads, after, ends):
    """Rows of one segment stand out of their order here, and the live log is rotated before the read goes on. The two
    oldest segments owe nothing, for their starts have ended, and are read all the same."""
    monkeypatch.setattr(delegate_pending, "_READ_BYTES", 1)
    names, ordinals = [f"start {number}" for number in range(6)], []
    for number, name in enumerate(names):
        ordinals += requested(tmp_path, name)
        if number < 2:
            assert custody.emit(tmp_path, custody.START_FAILED, {"invocation_id": name, "definite": True})
        if number == 3:
            older(tmp_path, monkeypatch, custody.RECONCILED, "start 2", action="recovery_pending")
        if number < 5:
            rotate(tmp_path, number)
    second, fourth = (tmp_path / "archive" / f"events_{number}.jsonl" for number in (2, 4))
    second.rename(tmp_path / "aside"), fourth.rename(second), (tmp_path / "aside").rename(fourth)
    delegate_pending.ask_replays(tmp_path, ordinals[3])
    if ends == "killed":
        def on(number):
            if number == after + 1:
                raise KeyboardInterrupt
        reads.on = on
        with pytest.raises(KeyboardInterrupt):
            maintenance.run_job(tmp_path, "pending_invocations")
        assert reads.pop() == 5 - after
    else:
        assert maintenance.run_job(tmp_path, "pending_invocations", should_stop=lambda: len(reads) == after)["state"] == "pending"
    assert reads == [5, 4, 3, 2, 1, 0][:after] and known(tmp_path, *ordinals) == [False] * 6
    reads.on = lambda _number: None
    rotate(tmp_path, 5)
    requested(tmp_path, "of the new log")
    assert maintenance.run_job(tmp_path, "pending_invocations")["state"] == "done"
    rest = [5, 4, 3, 2, 1, 0][after:]  # the live log had been read alone: under its new name it is read once more
    assert reads[after:] == ([5, *rest] if after == 1 else rest)
    assert known(tmp_path, *ordinals) == [False, False, True, True, True, True] and marked(tmp_path) == {"start 2"}


def test_a_row_the_journal_lost_leaves_the_starts_up_to_it_unknown_and_is_looked_for_once(tmp_path, monkeypatch, reads):
    ordinals = []
    for number, name in enumerate(["first", "lost", "later", "last"]):
        ordinals += requested(tmp_path, name)
        rotate(tmp_path, number)
    (tmp_path / "archive" / "events_1.jsonl").unlink()
    delegate_pending.ask_replays(tmp_path, ordinals[3])
    assert maintenance.run_job(tmp_path, "pending_invocations")["state"] == "done"
    assert known(tmp_path, *ordinals) == [False, False, True, True] and reads == [2, 1, 0]
    for session in (process_custody._SESSION_ID, "the next server process"):
        monkeypatch.setattr(process_custody, "_SESSION_ID", session)
        for ordinal in ordinals[:2]:
            delegate_pending.ask_replays(tmp_path, ordinal)
        assert maintenance.run_job(tmp_path, "pending_invocations") is None
    delegate_pending.ask_replays(tmp_path, ordinals[3])
    assert maintenance.run_job(tmp_path, "pending_invocations")["state"] == "done"
    assert known(tmp_path, *ordinals) == [False, False, True, True] and reads == [2, 1, 0] * 2


def test_a_read_that_the_next_server_process_asked_for_anew_meanwhile_proves_nothing(tmp_path, monkeypatch, reads):
    """The job's row changed under the read: what was read for the ask it replaced is not kept."""
    ordinals = []
    for number, name in enumerate(["first", "second", "third"]):
        ordinals += requested(tmp_path, name)
        rotate(tmp_path, number)
    older(tmp_path, monkeypatch, custody.RECONCILED, "third", action="recovery_unreachable")
    delegate_pending.ask_replays(tmp_path, ordinals[2])
    def asked_again(number):
        if number == 1:
            monkeypatch.setattr(process_custody, "_SESSION_ID", "the next server process")
            delegate_pending.ask_replays(tmp_path, ordinals[2])
    reads.on = asked_again
    assert maintenance.run_job(tmp_path, "pending_invocations")["state"] == "pending"
    assert known(tmp_path, *ordinals) == [False] * 3 and marked(tmp_path) == set()
    assert maintenance.run_job(tmp_path, "pending_invocations")["state"] == "done"
    assert known(tmp_path, *ordinals) == [True] * 3 and marked(tmp_path) == {"third"}


def test_a_read_that_an_earlier_server_process_asked_for_is_not_made(tmp_path, monkeypatch, reads):
    """It would prove nothing to the next one. The maintenance child is told whose it is: its own server's request alone
    has it read the journal, while the ordinary pass over the open requests goes on as before."""
    import os

    ordinals = requested(tmp_path, "sent again", "last")
    older(tmp_path, monkeypatch, custody.RECONCILED, "sent again", action="recovery_unreachable")
    delegate_pending.ask_replays(tmp_path, ordinals[0])
    asked_by = process_custody._SESSION_ID
    monkeypatch.setenv("OUROBOROS_DATA_DIR", os.environ.get("OUROBOROS_DATA_DIR", ""))
    monkeypatch.setattr(process_custody, "_SESSION_ID", asked_by)  # both are put back after the child's own ``main``
    monkeypatch.setattr(process_custody, "start_parent_lifeline", lambda **_kw: None)
    monkeypatch.setattr(maintenance, "_lower_priority", lambda: None)
    monkeypatch.setattr(maintenance, "lane_jobs", lambda _lane: ("pending_invocations",))
    def child(session):
        assert maintenance.main(["--data-root", str(tmp_path), "--custody-session", session]) == 0
        with store.open_store(tmp_path, write=False) as txn:
            return txn.meta("job:pending_invocations")
    after = child("the next server process")
    assert (after["state"], after["items"], "owed" in after["replays"]) == ("done", 2, True) and not reads
    assert maintenance.run_job(tmp_path, "pending_invocations") is None  # and it is due no more
    assert known(tmp_path, *ordinals) == [False] * 2 and marked(tmp_path) == set()
    assert "owed" not in child(asked_by)["replays"] and reads == [0]
    assert known(tmp_path, *ordinals) == [True] * 2 and marked(tmp_path) == {"sent again"}


@pytest.mark.parametrize("inline", [None, {}])
def test_an_old_cached_body_never_replaces_the_canonical_reference(tmp_path, monkeypatch, inline):
    from pathlib import Path

    source = {**request(tmp_path, "old-cache"), "request": inline}
    cached = delegate_pending.pending_invocations(tmp_path, [source])
    assert cached[0]["request"]["prompt"] == "exact assignment"
    with store.open_store(tmp_path, write=True) as txn:
        txn.put_row("custody_open", "invocation:old-cache", {"request": source, "pending": cached})
    resolve = delegate_pending.request_body
    monkeypatch.setattr(delegate_pending, "request_body", lambda *a: pytest.fail("inventory resolved history"))
    [pending] = custody.pending_invocations(tmp_path)
    assert pending["request"] is None and pending["request_ref"] == source["request_ref"]
    assert resolve(tmp_path, pending)["prompt"] == "exact assignment"
    Path(source["request_ref"]["path"]).unlink()
    [pending] = custody.pending_invocations(tmp_path)
    assert pending["request"] is None and resolve(tmp_path, pending) is None
