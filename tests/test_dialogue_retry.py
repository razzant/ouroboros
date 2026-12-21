"""Real rollback-journal contention must not delay live dialogue or multiply rows."""
import contextlib
import sqlite3
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_retry as retry, dialogue_store as ds, store, task_activity_facts as cards, utils
from ouroboros.chat_references import projection_fields
from ouroboros.task_results import load_task_result, write_task_result
from supervisor import message_bus as bus
from tests._dialogue import chat_rows, progress_rows


@pytest.fixture(autouse=True)
def isolated_retry(monkeypatch):
    # Isolate both retry state and the card facts updated after a successful drain.
    for name, value in (
        ("_rows", OrderedDict()), ("_bytes", 0), ("_counts", dict.fromkeys(retry._counts, 0)),
        ("_in_flight", None), ("_wake", None), ("_requested", threading.Event()),
        ("_retry_after", 0.0), ("_eviction_burst", False),
    ):
        monkeypatch.setattr(retry, name, value)
    for name, value in (("_newest", OrderedDict()), ("_owed", OrderedDict()), ("_late", {}), ("_arrivals", 0)):
        monkeypatch.setattr(cards, name, value)
    frames = []
    monkeypatch.setattr(utils, "_log_sink", frames.append)
    return frames


def seed(root, monkeypatch, mode="PERSIST"):
    monkeypatch.setattr(store, "_journal_mode", lambda *_: mode)
    ds.append(root, "chat", {"ts": "seed", "chat_id": 1, "text": "seed"})
    ds._plan_first(root)
    with ds.transaction(root, write=False) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == mode.lower()
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2


@contextlib.contextmanager
def pinned(root, *, writer=False):
    conn = sqlite3.connect(ds.path(root), isolation_level=None)
    conn.execute("BEGIN IMMEDIATE" if writer else "BEGIN")
    conn.execute("SELECT * FROM dialogue").fetchall()
    try:
        yield conn
    finally:
        conn.rollback()
        conn.close()


def bridge(root, monkeypatch):
    frames = []
    transport = bus.LocalChatBridge({})
    transport._broadcast_fn = frames.append
    monkeypatch.setattr(bus, "DATA_DIR", root)
    monkeypatch.setattr(bus, "load_state", lambda: {"owner_id": 1})
    monkeypatch.setattr(bus, "get_bridge", lambda: transport)
    monkeypatch.setattr(bus, "publish_event", lambda *_a, **_k: None)
    return frames


@pytest.mark.parametrize("mode", ["PERSIST", "WAL"])
def test_progress_precedes_a_two_second_reader_and_retries_without_live_copy(tmp_path, monkeypatch, mode):
    seed(tmp_path, monkeypatch, mode)
    frames = bridge(tmp_path, monkeypatch)
    ready = threading.Event()

    def reader():
        with pinned(tmp_path):
            ready.set()
            threading.Event().wait(2)

    thread = threading.Thread(target=reader)
    thread.start()
    assert ready.wait(2)
    try:
        started = time.monotonic()
        bus.send_with_budget(1, "Working", is_progress=True, ts="2026-10-20T00:00:01Z")
        assert time.monotonic() - started < .2
        assert len(frames) == 1 and thread.is_alive()
        assert retry.snapshot()["rows"] == (1 if mode == "PERSIST" else 0)
        if mode == "PERSIST":
            assert progress_rows(tmp_path) == []
            assert "row_address" not in frames[0]
        else:
            assert frames[0]["row_address"] == projection_fields(progress_rows(tmp_path)[0])["row_address"]
    finally:
        thread.join(3)
    retry.drain()
    assert len(progress_rows(tmp_path)) == 1 and len(frames) == 1
    assert progress_rows(tmp_path)[0]["ts"] == frames[0]["ts"]
    assert retry.snapshot()["rows"] == 0


def test_uncertain_commit_is_deduped_in_the_write_transaction(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch)
    row = {"chat_id": 1, "ts": "same", "type": "send_message", "text": "landed"}
    frames = []
    monkeypatch.setattr(utils, "_log_sink", frames.append)
    real_commit = store.commit

    def uncertain(conn, *args, **kwargs):
        real_commit(conn, *args, **kwargs)
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patch:
        patch.setattr(store, "commit", uncertain)
        assert ds.append_quietly(tmp_path, "progress", row) is None
    assert len(progress_rows(tmp_path)) == 1 and len(frames) == 1
    assert retry.drain() == 1
    assert progress_rows(tmp_path) == [row] and frames == [row]
    # Content, stream and chat are part of the identity, not just the timestamp.
    for changed in ({**row, "text": "different"}, {**row, "chat_id": 2}):
        ds.append(tmp_path, "progress", changed, idempotent=True)
    assert len(progress_rows(tmp_path)) == 3


@pytest.mark.parametrize(("bound", "mode"), [("rows", "WAL"), ("bytes", "PERSIST")])
def test_overflow_evicts_oldest_counts_every_row_and_keeps_live_producers(tmp_path, monkeypatch, caplog, mode, bound):
    seed(tmp_path, monkeypatch, mode)
    monkeypatch.setattr(retry, "MAX_ROWS", 3 if bound == "rows" else 100)
    monkeypatch.setattr(retry, "MAX_BYTES", 900 if bound == "bytes" else 100_000)
    frames = []
    monkeypatch.setattr(utils, "_log_sink", frames.append)
    with pinned(tmp_path, writer=True), caplog.at_level("INFO", logger=retry.__name__):
        started = time.monotonic()
        for n in range(20):
            ds.append_quietly(tmp_path, "progress", {"chat_id": 1, "ts": str(n), "text": "x" * 80})
            fact = retry.snapshot()
            assert fact["rows"] <= fact["max_rows"] and fact["bytes"] <= fact["max_bytes"]
        assert time.monotonic() - started < .5 and len(frames) == 20
        fact = retry.snapshot()
        assert fact["appended"] == 20 and fact["evicted"] == 20 - fact["rows"] > 0
    assert len([r for r in caplog.records if "capacity exceeded" in r.message]) == 1
    retained = fact["rows"]
    assert retry.drain() == retained
    assert sorted(int(r["ts"]) for r in progress_rows(tmp_path)) == list(range(20 - retained, 20))
    assert len(frames) == 20 and retry.snapshot()["retried_ok"] == retained


def test_worker_next_append_drains_and_exit_discloses_remaining_rows(tmp_path, monkeypatch, caplog):
    seed(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_IN_WORKER", "1")
    first = {"chat_id": 1, "ts": "first", "text": "worker"}
    with pinned(tmp_path):
        assert ds.append_quietly(tmp_path, "chat", first) is None
    assert ds.append_quietly(tmp_path, "chat", {**first, "ts": "next"}) is not None
    assert retry.snapshot()["retried_ok"] == 1 and retry.snapshot()["rows"] == 0
    assert len(chat_rows(tmp_path)) == 3
    with pinned(tmp_path), caplog.at_level("INFO", logger=retry.__name__):
        ds.append_quietly(tmp_path, "chat", {**first, "ts": "exit"})
        retry.finish()
    assert retry.snapshot()["lost_at_exit"] == 1 and retry.snapshot()["rows"] == 0
    assert "process exit lost 1" in caplog.text


def test_ordinary_outbound_retries_but_required_and_inbound_fail_loudly(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch)
    frames = bridge(tmp_path, monkeypatch)
    with pinned(tmp_path):
        bus.send_with_budget(1, "ordinary", ts="ordinary")
        assert len(frames) == 1 and retry.snapshot()["rows"] == 1
        started = time.monotonic()
        # A required notice keeps its producer's wait (here a short one) and fails loudly to that producer.
        with store.acquisition_budget(0.25), pytest.raises(RuntimeError, match="could not be persisted"):
            bus.send_with_budget(1, "required", ts="required", require_write=True)
        assert .2 <= time.monotonic() - started < 2.0  # the producer's short wait, not the store's own (CI runners are slow)
        assert len(frames) == 1 and retry.snapshot()["rows"] == 1
        with store.acquisition_budget(0), pytest.raises(RuntimeError, match="could not be persisted"):
            bus.accept_chat(1, 1, "inbound", client_message_id="inbound")
    assert retry.drain() == 1
    assert len(chat_rows(tmp_path)) == 2
    bus.send_with_budget(1, "required", ts="required", require_write=True)
    bus.send_with_budget(1, "required", ts="required", require_write=True)
    assert len(chat_rows(tmp_path)) == 3


def test_buffer_copies_original_row_bytes_and_wakes_existing_owner(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch)
    wake = []
    retry.bind_wake(lambda: wake.append(True))
    row = {"chat_id": 1, "ts": "original", "nested": {"text": "original"}}
    with pinned(tmp_path):
        ds.append_quietly(tmp_path, "chat", row)
    row["nested"]["text"] = "mutated"
    assert wake == [True]
    assert retry.drain() == 1
    assert any(r.get("nested") == {"text": "original"} for r in chat_rows(tmp_path))
    assert retry.snapshot()["bytes"] == 0


def test_document_labels_keep_distinct_identities_across_dialogue_retry(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch)
    rows = [{"chat_id": 1, "ts": "same", "direction": "out", "type": "document", "filename": name, "text": "Caption"}
            for name in ("report-\udcff.txt", r"report-\udcff.txt")]
    for row in rows:
        retry.retain(tmp_path, "chat", row)
    assert retry.snapshot()["rows"] == 2
    assert retry.drain() == 2
    assert [row for row in chat_rows(tmp_path) if row.get("type") == "document"] == rows


@pytest.mark.parametrize("numbered_first", [True, False], ids=["numbered, then unnumbered", "unnumbered, then numbered"])
def test_an_idempotent_append_is_one_row_with_or_without_the_attempt_a_reply_recorded(tmp_path, monkeypatch,
                                                                                        numbered_first):
    """The attempt a reply recorded (``reply_attempt``) is not its content: one outgoing row written once with it and
    once without (a row an older body appended and this one replays) is one row, kept as first written. Two rows
    differing in anything else are still two."""
    seed(tmp_path, monkeypatch)
    row = {"chat_id": 1, "ts": "2026-12-01T10:00:00+00:00", "direction": "out", "task_id": "t", "text": "One answer."}
    first, again = ({**row, "reply_attempt": 1}, row) if numbered_first else (row, {**row, "reply_attempt": 1})
    receipt = ds.append(tmp_path, "chat", first, idempotent=True)
    replayed = ds.append(tmp_path, "chat", again, idempotent=True)
    assert replayed.duplicate and replayed.seq == receipt.seq
    assert [r for r in chat_rows(tmp_path) if r.get("task_id") == "t"] == [first]
    for other in ({**again, "text": "Another answer."}, {**again, "direction": "system"}):
        assert not ds.append(tmp_path, "chat", other, idempotent=True).duplicate
    assert len([r for r in chat_rows(tmp_path) if r.get("task_id") == "t"]) == 3


def test_retry_probe_uses_room_time_index(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch)
    statements = []
    with ds.transaction(tmp_path, write=False) as conn:
        conn.set_trace_callback(statements.append)
    ds.append(tmp_path, "chat", {"chat_id": 1, "ts": "indexed"}, idempotent=True)
    assert any("INDEXED BY dialogue_room_ts" in sql for sql in statements)
    assert statements.index("BEGIN IMMEDIATE") < next(i for i, sql in enumerate(statements) if "INDEXED BY dialogue_room_ts" in sql)


def test_worker_checkpoint_publishes_once_during_contention_then_drains(tmp_path, monkeypatch):
    import queue
    from ouroboros.loop_messages import _emit_checkpoint_event
    from tests.test_producer_checkpoints import SYSTEM_ROW

    seed(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_IN_WORKER", "1")
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    bus = queue.Queue()
    with pinned(tmp_path):
        started = time.monotonic()
        _emit_checkpoint_event(bus, "worker", logs, SYSTEM_ROW)
        assert time.monotonic() - started < .25
    frame = bus.get_nowait()
    assert bus.empty() and not progress_rows(tmp_path) and retry.snapshot()["rows"] == 1
    retry.drain()
    assert progress_rows(tmp_path) == [frame["data"]] and bus.empty()


def test_a_summary_row_without_a_projection_owner_waits_in_the_buffer(tmp_path, monkeypatch):
    """Host task facts have no retry owner but the buffer; a projection-owned row is retried by its owner."""
    from ouroboros.project_dialogue import append_canonical_task_summary

    seed(tmp_path, monkeypatch)
    facts = {"ts": "facts", "chat_id": 1, "direction": "system", "type": "task_summary", "text": "",
             "summary_kind": "host_task_facts", "summary_id": "task-facts:t1", "task_id": "t1"}
    owned = {**facts, "ts": "owned", "summary_kind": "task_terminal", "summary_id": "task-terminal:t1"}
    with pinned(tmp_path):
        assert append_canonical_task_summary(tmp_path, facts, retained=True) is False
        assert append_canonical_task_summary(tmp_path, owned) is False  # the projection appends it again
        assert retry.snapshot()["rows"] == 1
    assert retry.drain() == 1
    assert [row["summary_id"] for row in chat_rows(tmp_path) if row.get("summary_id")] == ["task-facts:t1"]
    assert append_canonical_task_summary(tmp_path, owned) is True


def test_a_childs_terminal_row_waits_in_the_buffer_and_lands_once(tmp_path, monkeypatch):
    """A child mints no readiness, so nothing settles it again: its terminal row is retained, not dropped."""
    from ouroboros.project_dialogue import append_terminal_task_projection
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result

    seed(tmp_path, monkeypatch)
    stored = write_task_result(tmp_path, "child-1", STATUS_COMPLETED, parent_task_id="root-1",
                               root_task_id="root-1", delegation_role="subagent")
    child = {"id": "child-1", "parent_task_id": "root-1", "root_task_id": "root-1",
             "delegation_role": "subagent", "chat_id": 41}
    done = {"chat_id": 41, "status": "completed", "outcome_axes": {"execution": {"status": "ok"}}}
    with pinned(tmp_path):
        assert not append_terminal_task_projection(tmp_path, "child-1", child, stored, done)
        assert retry.snapshot()["rows"] == 1
    assert retry.drain() == 1
    rows = [row for row in chat_rows(tmp_path) if row.get("task_id") == "child-1" and row.get("type") == "task_summary"]
    assert len(rows) == 1


@pytest.mark.parametrize("mode", ["PERSIST", "WAL"])
def test_an_idle_probe_lands_what_it_can_and_reports_the_rest_without_dropping_it(tmp_path, monkeypatch, mode):
    """The idle answer carries what still cannot land; the worker keeps it (a kept spare retries it at its
    next append), and only the server's retirement of that worker counts it lost (``worker_retired``)."""
    from supervisor.worker_process import _retained_rows_after_drain

    seed(tmp_path, monkeypatch, mode)
    held = {"chat_id": 1, "ts": "2026-10-20T00:00:01Z", "text": "cannot land now"}
    retry.retain(tmp_path, "progress", held)
    with pinned(tmp_path, writer=mode == "WAL"):
        assert _retained_rows_after_drain() == 1
    assert retry.snapshot()["rows"] == 1 and retry.snapshot()["lost_at_exit"] == 0 and progress_rows(tmp_path) == []
    assert _retained_rows_after_drain() == 0
    assert retry.snapshot()["retried_ok"] == 1 and progress_rows(tmp_path) == [held]


def test_a_drained_narration_restores_its_card_line_and_a_blocked_head_holds_back_no_card_line(tmp_path, monkeypatch):
    from ouroboros import task_activity_facts as facts
    from ouroboros.task_results import load_task_result, write_task_result
    from tests.test_admission_contention import database_reader

    for name, value in (("_newest", OrderedDict()), ("_owed", OrderedDict()), ("_late", {}), ("_arrivals", 0)):
        monkeypatch.setattr(facts, name, value)
    seed(tmp_path, monkeypatch)
    write_task_result(tmp_path, "work", "running")
    wake = []
    retry.bind_wake(lambda: wake.append(True))
    row = {"chat_id": 1, "ts": "2026-12-17T10:00:00+00:00", "task_id": "work", "narration": True, "text": "💬 Saved"}
    with pinned(tmp_path, writer=True):
        assert ds.append_quietly(tmp_path, "progress", row) is None
    assert retry.drain() == 1  # its first write failed, so its card line was never written: the drain writes it
    assert load_task_result(tmp_path, "work")["last_line"] == "Saved"
    with database_reader(tmp_path, write=True):
        facts.record_narration(tmp_path, {**row, "text": "Owed", "ts": "2026-12-17T10:00:01+00:00"}, seq=10**6)
    with pinned(tmp_path, writer=True):
        ds.append_quietly(tmp_path, "chat", {"chat_id": 1, "ts": "head", "text": "head"})
        wake.clear()
        assert retry.drain(wait_sec=0) == 0 and retry.snapshot()["rows"] == 1
    assert load_task_result(tmp_path, "work")["last_line"] == "Owed" and not facts._owed
    assert wake == []  # a card line's refusal or success requests no further drain


# Addressed progress retries preserve FIFO without repeating a live emission.


def _row(text, **fields):
    return {"chat_id": 1, "ts": "2026-12-17T10:00:00+00:00", "task_id": "work", "text": text, **fields}


@pytest.mark.parametrize("phase", ["acquire", "commit"])
def test_committed_duplicate_bytes_do_not_collapse_two_distinct_offers(tmp_path, monkeypatch, isolated_retry, phase):
    seed(tmp_path, monkeypatch)
    original = _row("same", detail={"x": "kept"})
    ds.append_progress(tmp_path, original)
    with contextlib.closing(sqlite3.connect(ds.path(tmp_path), isolation_level=None)) as blocker:
        blocker.execute("BEGIN IMMEDIATE" if phase == "acquire" else "BEGIN")
        blocker.execute("SELECT * FROM dialogue").fetchall()
        try:
            positions = []
            for _ in range(2):
                with store.acquisition_budget(0), pytest.raises(store.StoreBusy) as busy:
                    ds.append_progress(tmp_path, original)
                assert busy.value.store_phase == phase and retry.retryable_progress_error(busy.value)
                positions.append(retry.retain_progress(tmp_path, original))
            assert 0 < positions[0] < positions[1]
            assert retry.drain(wait_sec=0) == 0
            assert retry.pending_progress(tmp_path, {"work"}, through=positions[0]) == positions[0]
        finally:
            blocker.execute("ROLLBACK")
    original["detail"]["x"] = "mutated"
    assert retry.drain() == 2
    assert progress_rows(tmp_path) == [_row("same", detail={"x": "kept"})] * 3
    roots = frozenset({retry.dialogue_root(tmp_path).key})
    assert isolated_retry == [] and retry.pending_across(roots, frozenset({"work"})) == 0


def test_barrier_and_exact_reader_use_only_their_own_ids_and_store(tmp_path, monkeypatch):
    root, other = retry.dialogue_root(tmp_path), retry.dialogue_root(tmp_path / "other")
    roots = frozenset({root.key})
    first = retry.retain_progress(root, _row("known", parent_task_id="parent", root_task_id="root",
                                            subagent_task_id="leaf"), lineage=("higher",))
    unknown = retry.retain_progress(root, _row("unknown", task_id=""))
    unresolved = retry.retain_progress(root, _row("unresolved", task_id="visible"), lineage=None)
    foreign = retry.retain_progress(other, _row("foreign"))
    with monkeypatch.context() as patch:
        def forbidden(*_a, **_k):
            pytest.fail("an in-memory barrier must not resolve a path or read a dialogue store")

        patch.setattr(retry, "os", SimpleNamespace(path=SimpleNamespace(realpath=forbidden)))
        patch.setattr(ds, "transaction", forbidden)
        for task_id in ("work", "parent", "root", "leaf"):
            assert retry.pending_across(roots, frozenset({task_id})) == first
            assert retry.pending_progress(root, {task_id}, through=first) == first
        assert retry.pending_across(roots, frozenset({"higher", "unrelated"})) == 0
        assert retry.pending_across(roots, frozenset({"visible"})) == unresolved
        assert retry.pending_progress(root, {"higher"}, through=first) == first
        assert retry.pending_progress(root, {"unrelated"}, through=first) == 0
        assert retry.pending_progress(root, {"unrelated"}, through=unknown) == unknown
        assert retry.pending_progress(root, {"unrelated"}) == unresolved
        assert retry.pending_progress(root, None, through=0) == 0
        assert retry.pending_progress(root, None) == unresolved
        assert retry.pending_progress(other, None) == foreign


@pytest.mark.parametrize("cap", ["rows", "bytes"])
def test_overflow_keeps_the_physically_writing_debt(tmp_path, monkeypatch, cap):
    seed(tmp_path, monkeypatch)
    roots = frozenset({retry.dialogue_root(tmp_path).key})
    a = retry.retain_progress(tmp_path, _row("a", task_id="a"))
    b = retry.retain_progress(tmp_path, _row("b", task_id="b"))
    if cap == "bytes":
        monkeypatch.setattr(retry, "MAX_BYTES", retry.snapshot()["bytes"])
    else:
        monkeypatch.setattr(retry, "MAX_ROWS", 2)
    entered, release = threading.Event(), threading.Event()
    commit = store.commit

    def held_commit(conn):
        entered.set()
        assert release.wait(5)
        commit(conn)

    with monkeypatch.context() as patch:
        patch.setattr(store, "commit", held_commit)
        with ThreadPoolExecutor(max_workers=1) as pool:
            draining = pool.submit(retry.drain)
            try:
                assert entered.wait(5)
                if cap == "bytes":
                    assert retry.retain_progress(tmp_path, _row("!" * retry.MAX_BYTES, task_id="!")) == 0
                    assert retry.pending_progress(tmp_path, {"b"}) == b
                c = retry.retain_progress(tmp_path, _row("c", task_id="c"))
                facts = retry.snapshot()
                assert 0 < a < b < c and facts["rows"] == 2 and facts["bytes"] <= facts["max_bytes"]
                assert retry.pending_progress(tmp_path, {"a", "b", "c"}, through=a) == a
                assert retry.pending_across(roots, frozenset({"a"})) == a
                assert retry.pending_across(roots, frozenset({"b"})) == 0
                assert facts["evicted"] == 1 + (cap == "bytes")
                assert retry.drain(wait_sec=0) == 0  # another consumer cannot discharge the claimed head
            finally:
                release.set()
            assert draining.result(5) == 1  # this pass did not absorb the new offer
    assert retry.pending_progress(tmp_path, None) == c
    assert retry.pending_across(roots, frozenset({"a"})) == 0
    assert retry.drain() == 1 and [row["text"] for row in progress_rows(tmp_path)] == ["a", "c"]


def test_related_legacy_progress_waits_and_remains_idempotent_while_card_uses_slot_receipt(
    tmp_path, monkeypatch, isolated_retry,
):
    seed(tmp_path, monkeypatch)
    write_task_result(tmp_path, "work", "running")
    isolated_retry.clear()  # first use of current.sqlite publishes an import event during setup
    prior = _row("💬 Earlier", narration=True)
    first = ds.append_progress(tmp_path, prior)
    cards.record_narration(tmp_path, prior, seq=first.seq)
    ordered = _row("💬 Ordered", narration=True)
    later_legacy = _row("💬 Legacy", narration=True)
    retry.retain_progress(tmp_path, ordered)
    assert ds.append_quietly(tmp_path, "progress", prior) is None
    assert ds.append_quietly(tmp_path, "progress", later_legacy) is None
    independent = _row("Independent", task_id="other")
    assert ds.append_quietly(tmp_path, "progress", independent) is not None
    assert progress_rows(tmp_path) == [prior, independent]
    assert retry.drain() == 3
    assert progress_rows(tmp_path) == [prior, independent, ordered, later_legacy]
    # Same timestamp and a previous sequenced line: a retry ranked _LATE would leave "Earlier".
    assert load_task_result(tmp_path, "work")["last_line"] == "Ordered"
    assert isolated_retry == [prior, later_legacy, independent]


def test_legacy_progress_has_a_fixed_cut_and_an_exact_physical_claim(tmp_path, monkeypatch, isolated_retry):
    seed(tmp_path, monkeypatch)
    legacy = _row("child done", task_id="child", parent_task_id="parent")
    with pinned(tmp_path, writer=True):
        assert ds.append_quietly(tmp_path, "progress", legacy) is None
    cut = retry.pending_progress(tmp_path, {"parent"})
    assert cut > 0
    retry.retain(tmp_path, "progress", dict(legacy))  # same content, same place, no extra live frame
    newer = retry.retain_progress(tmp_path, _row("later", task_id="child"), lineage=("unprojected",))
    roots = frozenset(retry.dialogue_root(root).key for root in (tmp_path, tmp_path / "other"))
    wanted = frozenset({"child"})
    assert newer > cut and retry.pending_across(roots, wanted) == newer
    assert retry.pending_across(roots, wanted, through=cut) == cut
    assert retry.pending_across(roots, wanted, in_flight_only=True) == 0
    assert retry.pending_across(roots, frozenset({"unprojected"})) == 0

    original = ds.append

    def check_legacy(*args, **kwargs):
        row = args[2]
        active = cut if row == legacy else newer
        assert retry.pending_across(roots, wanted, in_flight_only=True) == active
        assert retry.pending_across(roots, wanted, through=cut, in_flight_only=True) == (cut if active == cut else 0)
        return original(*args, **kwargs)

    monkeypatch.setattr(ds, "append", check_legacy)
    assert retry.drain() == 2
    assert retry.pending_across(roots, wanted) == 0
    assert [row["text"] for row in progress_rows(tmp_path)] == ["child done", "later"]
    assert isolated_retry == [legacy]


@pytest.mark.parametrize("failure", ["full", "ioerr", "os", "lost"])
def test_proven_storage_refusal_keeps_the_head_until_recovery(tmp_path, monkeypatch, failure):
    seed(tmp_path, monkeypatch)
    a = retry.retain_progress(tmp_path, _row("head"))
    b = retry.retain_progress(tmp_path, _row("tail"))

    def refuse(*_a, **_k):
        if failure == "os":
            raise OSError("could not open storage")
        if failure == "lost":
            raise store.StoreLost("database temporarily unavailable")
        raise sqlite3.OperationalError("database or disk is full" if failure == "full" else "disk I/O error")

    with monkeypatch.context() as patch:
        patch.setattr(ds, "insert_row", refuse)
        assert retry.drain(wait_sec=0) == 0
    assert retry.pending_progress(tmp_path, {"work"}, through=a) == a
    assert retry.pending_progress(tmp_path, {"work"}, through=b) == b
    assert retry.drain() == 2
    assert [row["text"] for row in progress_rows(tmp_path)] == ["head", "tail"]


@pytest.mark.parametrize("bad", [None, sqlite3.IntegrityError, sqlite3.DataError,
                                 sqlite3.InterfaceError, sqlite3.ProgrammingError],
                         ids=["binding", "constraint", "data", "interface", "programming"])
@pytest.mark.parametrize("ordered", [True, False], ids=["ordered", "legacy"])
def test_refused_row_cannot_poison_the_next_offer(tmp_path, monkeypatch, bad, ordered):
    seed(tmp_path, monkeypatch)
    poison, good = _row("bad", chat_id=10**30 if bad is None else 1), _row("good")
    if ordered:
        retry.retain_progress(tmp_path, poison)
        retry.retain_progress(tmp_path, good)
    else:
        retry.retain(tmp_path, "progress", poison)
        retry.retain(tmp_path, "progress", good)
    insert = ds.insert_row

    def checked(conn, stream, seq, row, *args, **kwargs):
        if bad is not None and row["text"] == "bad":
            raise bad("bad row")
        insert(conn, stream, seq, row, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ds, "insert_row", checked)
        assert retry.drain() == 1
    assert retry.held_rows(tmp_path, "progress") == []
    assert progress_rows(tmp_path) == [good]
    assert retry.snapshot()["retry_refused"] == 1


@pytest.mark.parametrize("message", ["database is locked", "database or disk is full"])
def test_unknown_commit_is_not_replayed_after_a_failed_readback(tmp_path, monkeypatch, message):
    seed(tmp_path, monkeypatch)
    retry.retain_progress(tmp_path, _row("effect already landed"))
    retry.retain_progress(tmp_path, _row("later"))
    commit, transaction = store.commit, ds.transaction
    readbacks = []

    def refuse_readback(*args, **kwargs):
        if kwargs.get("existing_only") and not kwargs.get("write"):
            readbacks.append(True)
            raise store.StoreBusy("readback failed", reason="contention")
        return transaction(*args, **kwargs)

    with monkeypatch.context() as patch:
        def unknown(conn):
            patch.setattr(store, "commit", commit)
            commit(conn)
            patch.setattr(ds, "transaction", refuse_readback)
            raise sqlite3.OperationalError(message)

        patch.setattr(store, "commit", unknown)
        assert retry.drain() == 1  # only the later row's outcome was confirmed
    assert retry.pending_progress(tmp_path, None) == 0
    assert retry.drain() == 0
    assert readbacks == [True]
    assert retry.snapshot()["retry_unknown"] == 1
    assert progress_rows(tmp_path) == [_row("effect already landed"), _row("later")]


def test_refused_head_yields_until_next_tick_but_explicit_drain_wakes(tmp_path, monkeypatch):
    now = 100.0
    monkeypatch.setattr(retry, "time", SimpleNamespace(monotonic=lambda: now))
    calls = []

    def wake():
        calls.append(now)

    retry.bind_wake(wake)
    retry.retain_progress(tmp_path, _row("blocked"))
    assert calls == [now]

    def busy(*_a):
        refusal = store.StoreBusy("held", reason="contention")
        refusal.rollback_confirmed = True
        raise refusal

    monkeypatch.setattr(ds, "append_progress", busy)
    assert retry.drain(wait_sec=0) == 0
    retry.bind_wake(wake)
    retry.retain_progress(tmp_path, _row("also owed"))
    assert calls == [now]
    retry.request_drain()
    assert calls == [now, now]
    retry._requested.clear()  # the serving duty consumes the explicit request
    now += retry.ACQUISITION_SLICE_SEC
    retry.bind_wake(wake)
    assert calls == [100.0, 100.0, now]
