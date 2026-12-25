"""Interleaved waits, deliveries and migration preserve each selected run."""
from types import SimpleNamespace
import json
import errno
import os

import pytest

from ouroboros import delegate_supervision as supervision
from ouroboros import delegate_supervision_state as checkpoints
from ouroboros.delegate_shared import delegate_payload
from tests._run_wait_shared import acknowledged_wakes, disk_full, held_run, supervision_rows, wake_now


def context(root):
    return SimpleNamespace(task_id="nanny", task_attempt=1, drive_root=root, budget_drive_root=root, task_metadata={})


def wake(ctx, run_id, sequence=1):
    return wake_now(ctx, run_id, wait_once=lambda _ctx, rid, *_a, **_k: json.dumps({
        "status": "waiting_on_user", "run_id": rid, "last_seq": sequence,
        "pending_interactions": [{"interaction_id": f"q-{rid}"}]}))


def test_interleaved_runs_ack_only_the_wakes_delivered(tmp_path):
    ctx = context(tmp_path)
    a, b = delegate_payload(wake(ctx, "a", 11)), delegate_payload(wake(ctx, "b", 23))
    assert supervision.acknowledge_pending_wake(ctx, a)
    state = supervision.supervision_checkpoint(ctx)
    assert not state["runs"]["a"]["pending_wake"]
    assert state["runs"]["b"]["pending_wake"]["wake_id"] == b["supervision_wake_id"]
    assert state["runs"]["a"]["interaction_acknowledged_ids"] == ["q-a"]
    assert state["runs"]["b"].get("interaction_acknowledged_ids", []) == []
    assert supervision.acknowledge_pending_wake(ctx, {"wakes": [b]})
    assert {key: item["journal_cursor"] for key, item in supervision.supervision_checkpoint(ctx)["runs"].items()} == {"a": 11, "b": 23}


def test_one_snapshot_of_forty_runs_serves_a_delivery_and_one_its_acknowledgement(tmp_path, monkeypatch):
    """#2992: neither re-reads the record for each run, and only the wakes the delivery held are credited as shown. Each
    acknowledgement still merges into its own fresh read under the lock."""
    ctx = context(tmp_path)
    wakes = [{"run_id": f"run-{n}", "supervision_wake_id": f"wake-{n}"} for n in range(40)]
    path = supervision._state_path(ctx)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema": 2, "runs": {item["run_id"]: {"status": "wake_pending", "pending_wake": {
        "wake_id": item["supervision_wake_id"], "payload": item}} for item in wakes}}))
    normalized, normalize = [], checkpoints.normalize
    monkeypatch.setattr(checkpoints, "normalize", lambda data: normalized.append(1) or normalize(data))

    def cost(step, delivered):
        normalized.clear()
        return step(ctx, delivered), len(normalized)

    two = {"wakes": wakes[:2]}
    assert cost(supervision.stage_pending_wake_exposure, two) == (None, 1)
    assert ctx._shown_wakes == {"run-0": "wake-0", "run-1": "wake-1"}
    assert cost(supervision.acknowledge_pending_wake, "{") == (False, 1)
    assert len(supervision_rows(tmp_path, "wake_ack_refused")) == 40, "an unreadable delivery names every wake it left"
    assert cost(supervision.acknowledge_pending_wake, two) == (True, 3)
    assert acknowledged_wakes(tmp_path) == ["wake-0", "wake-1"]


def test_stale_views_merge_only_their_run_and_changed_task_fields(tmp_path):
    ctx = context(tmp_path)
    a, b = supervision._load_state(ctx, "a"), supervision._load_state(ctx, "b")
    a.update(journal_cursor=4, coordination_cursor={"children": {"one": "done"}})
    b.update(journal_cursor=9, coordination_cursor={"children": {"two": "done"}})
    supervision._save_state(ctx, a)
    supervision._save_state(ctx, b)
    state = supervision.supervision_checkpoint(ctx)
    assert state["coordination_cursor"] == {"children": {"one": "done", "two": "done"}}
    assert state["runs"]["a"]["journal_cursor"] == 4 and state["runs"]["b"]["journal_cursor"] == 9


@pytest.mark.parametrize("b_reads_at", [
    "2026-12-23T02:00:01+00:00", "2026-12-23T02:00:00+00:00", "2026-12-23T01:59:59+00:00",
], ids=["older-read", "tied-reads", "clock-stepped-back"])
def test_late_ack_does_not_reopen_a_child_or_rewind_attention(tmp_path, monkeypatch, b_reads_at):
    from ouroboros import task_results, task_tree_ledger

    ctx = context(tmp_path)
    then, later = "2026-12-23T02:00:00+00:00", "2026-12-23T02:00:01+00:00"
    now = [then]
    monkeypatch.setattr(supervision, "utc_now_iso", lambda: now[0])
    monkeypatch.setattr(task_tree_ledger, "utc_now_iso", lambda: now[0])
    monkeypatch.setattr(task_results, "utc_now_iso", lambda: now[0])
    child = {"root_task_id": "nanny", "parent_task_id": "nanny", "delegation_role": "subagent"}
    task_results.write_task_result(tmp_path, "child", "running", **child)
    assert task_tree_ledger.tree_ledger_append("nanny", "blocker", "first", task_id="child",
                                              data_root=tmp_path).startswith("OK:")
    a = wake(ctx, "a").text
    assert not any(row["type"] == "child_terminal" for row in json.loads(a)["wake_events"])

    # A different run can take the first beacon before the delayed A is read; B then
    # alone publishes a new beacon and the child's completion from the shared cursor.
    assert supervision.acknowledge_pending_wake(ctx, wake(ctx, "intermediate").text)
    now[0] = later
    assert task_tree_ledger.tree_ledger_append("nanny", "blocker", "second", task_id="child",
                                              data_root=tmp_path).startswith("OK:")
    now[0] = b_reads_at
    task_results.write_task_result(tmp_path, "child", "completed", result="the child finished", **child)
    b = wake(ctx, "b").text
    assert [row["type"] for row in json.loads(b)["wake_events"]] == ["child_attention_beacon", "child_terminal"]
    assert supervision.acknowledge_pending_wake(ctx, b)
    after_b = supervision.supervision_checkpoint(ctx)["coordination_cursor"]
    assert after_b["children"]["child"]["status"] == "completed" and after_b["attention_after_ts"] == later
    assert supervision.acknowledge_pending_wake(ctx, a)
    assert supervision.run_wait_reason(ctx, ["b"]) == "", "already heard the child's completion"
    after_a = supervision.supervision_checkpoint(ctx)["coordination_cursor"]
    assert after_a["children"]["child"] == after_b["children"]["child"]
    assert after_a["attention_after_ts"] == later and after_a["attention_seen"] == after_b["attention_seen"]


def test_a_child_running_again_after_a_shown_end_is_open_until_it_really_ends(tmp_path, monkeypatch):
    """After a worker restart a read projects a child that nothing holds as failed; once the queue returns it, that
    same child runs on, its row untouched. The wake that reads it running opens it again although every clock reading
    is tied, so its real end wakes the nanny, once. A wake from before the restart, dated after them all, is read last
    and changes nothing."""
    from ouroboros.task_results import write_task_result
    from ouroboros.utils import append_jsonl, utc_now_iso
    from tests._shared import write_queue_document

    ctx = context(tmp_path)
    now = ["2026-12-23T03:00:00+00:00"]
    monkeypatch.setattr(supervision, "utc_now_iso", lambda: now[0])
    child = {"root_task_id": "nanny", "parent_task_id": "nanny", "delegation_role": "subagent"}

    def queue_holds(*running):
        write_queue_document(tmp_path / "state" / "queue_snapshot.json", {
            "ts": utc_now_iso(), "pending": [],
            "running": [{"id": task_id, "task": {"id": task_id, **child}} for task_id in running]})

    def ends_shown(run_id):
        text = wake(ctx, run_id).text
        assert supervision.acknowledge_pending_wake(ctx, text)
        return [row["status"] for row in json.loads(text).get("wake_events", []) if row["type"] == "child_terminal"]

    write_task_result(tmp_path, "child", "running", ts="2020-01-01T00:00:00+00:00", **child)
    queue_holds("child")
    before = wake(ctx, "before").text
    now[0] = "2026-12-23T02:00:00+00:00"
    append_jsonl(tmp_path / "logs" / "events.jsonl", {"ts": utc_now_iso(), "type": "worker_boot"})
    queue_holds()
    assert ends_shown("a") == ["failed"] and supervision.run_wait_reason(ctx, ["a"]) == ""
    queue_holds("child")
    assert ends_shown("b") == [] and supervision.run_wait_reason(ctx, ["b"]) == ""
    write_task_result(tmp_path, "child", "completed", result="the child finished", **child)
    assert supervision.run_wait_reason(ctx, ["b"]) == "coordination:child", "its real end is news"
    assert ends_shown("c") == ["completed"]
    assert supervision.acknowledge_pending_wake(ctx, before)
    assert supervision.run_wait_reason(ctx, ["c"]) == "", "already heard the child's completion"


@pytest.mark.parametrize("saved,late", [
    (("completed", "2", 1), ("running", "1", 1)), (("running", "1", 1), ("completed", "2", 1)),
    (("running", "1", None), ("completed", "2", None)), (("completed", "2", 1), ("running", "9", None)),
], ids=["overlapping-older-row", "overlapping-newer-row", "both-unnumbered", "unnumbered-after-numbered"])
def test_a_childs_own_row_orders_only_reads_no_publication_number_tells_apart(saved, late):
    """Publications that overlapped share a number, and a wake published before they were numbered has none."""
    saved, late = ({"children": {"child": {
        "status": status, "updated_at": at, **({"publication": number} if number else {})}}}
        for status, at, number in (saved, late))
    assert checkpoints.merge_cursor(saved, saved, late)["children"]["child"]["status"] == "completed"


@pytest.mark.parametrize("concurrent", [False, True])
def test_same_run_publish_preserves_the_first_undelivered_wake(tmp_path, concurrent):
    ctx = context(tmp_path)
    first, second = supervision._load_state(ctx, "a"), supervision._load_state(ctx, "a")
    first.update(journal_cursor=4, pending_wake={"wake_id": "first"})
    second.update(journal_cursor=9, pending_wake={"wake_id": "second"})
    if concurrent:
        supervision._save_state(ctx, first)
    supervision._save_state(ctx, second)
    saved = supervision.supervision_checkpoint(ctx)["runs"]["a"]
    assert saved["pending_wake"] == second["pending_wake"] == {"wake_id": "first" if concurrent else "second"}
    assert saved["journal_cursor"] == (4 if concurrent else 9)


def test_failed_ack_persistence_never_marks_an_unseen_sibling(tmp_path, monkeypatch):
    from ouroboros.delegate_interactions import _REPORTED_INTERACTIONS

    ctx = context(tmp_path)
    a, b = delegate_payload(wake(ctx, "a")), delegate_payload(wake(ctx, "b"))
    _REPORTED_INTERACTIONS.clear()
    save = checkpoints.atomic_write_json
    monkeypatch.setattr(checkpoints, "atomic_write_json", disk_full)
    with pytest.raises(OSError):
        supervision.acknowledge_pending_wake(ctx, a)
    assert not _REPORTED_INTERACTIONS
    assert all(item["pending_wake"] for item in supervision.supervision_checkpoint(ctx)["runs"].values())
    refusal, = supervision_rows(tmp_path, "wake_ack_refused")
    assert (refusal["run_id"], refusal["wake_id"]) == ("a", a["supervision_wake_id"]), "the sibling was not refused"
    assert acknowledged_wakes(tmp_path) == []
    monkeypatch.setattr(checkpoints, "atomic_write_json", save)
    assert supervision.acknowledge_pending_wake(ctx, a)
    assert "b" not in _REPORTED_INTERACTIONS
    assert supervision.acknowledge_pending_wake(ctx, b)
    assert _REPORTED_INTERACTIONS["b"] == {"q-b"}
    assert acknowledged_wakes(tmp_path) == [a["supervision_wake_id"], b["supervision_wake_id"]]


@pytest.mark.parametrize("left,reason", [
    ("landed", ""), ("landed_before_a_newer_wake", ""),
    ("nothing", "acknowledgement_state_unsaved"), ("torn", "acknowledgement_state_unknown"),
], ids=["landed", "landed_before_a_newer_wake", "nothing", "torn"])
def test_an_acknowledgement_whose_save_raised_is_what_the_saved_record_says(tmp_path, monkeypatch, left, reason):
    """A failure between the atomic write and its return does not say whether the write landed; the record does. This
    acknowledgement there is one, its row naming the error. This wake still pending there is none, and a record that
    cannot be read proves neither: both are refused with the same facts, and the save's own error leaves the call."""
    from ouroboros.delegate_interactions import _REPORTED_INTERACTIONS

    ctx = context(tmp_path)
    a, b = delegate_payload(wake(ctx, "a")), delegate_payload(wake(ctx, "b"))
    _REPORTED_INTERACTIONS.clear()
    write = checkpoints.atomic_write_json

    def write_then_raise(target, data):
        if left == "landed_before_a_newer_wake":
            data["runs"]["a"]["pending_wake"] = {"wake_id": "newer"}
        if left.startswith("landed"):
            write(target, data)
        if left == "torn":
            target.write_text("{", encoding="utf-8")
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    with monkeypatch.context() as failing:
        failing.setattr(checkpoints, "atomic_write_json", write_then_raise)
        if reason:
            with pytest.raises(OSError) as raised:
                supervision.acknowledge_pending_wake(ctx, a)
            assert raised.value.errno == errno.EIO, "never the failure of the read that settles it"
        else:
            assert supervision.acknowledge_pending_wake(ctx, a)
    acknowledged, refused = (supervision_rows(tmp_path, kind) for kind in ("wake_acknowledged", "wake_ack_refused"))
    row, = refused if reason else acknowledged
    assert not (acknowledged if reason else refused)
    assert (row["run_id"], row["wake_id"], row["attempt_key"], row.get("reason", "")) == (
        "a", a["supervision_wake_id"], "1", reason)
    assert (row["stage"], row["error_type"], row["errno"]) == ("wake_acknowledgement", "OSError", errno.EIO)
    assert _REPORTED_INTERACTIONS == ({} if reason else {"a": {"q-a"}})
    if left != "torn":
        sibling = supervision.supervision_checkpoint(ctx)["runs"]["b"]
        assert sibling["pending_wake"]["wake_id"] == b["supervision_wake_id"]


def _others_save_first(monkeypatch, ctx, others, then=None):
    """The next save (or ``then``, in its place) meets a record ``others`` moved on after the saver read it. Returns
    the bytes they left."""
    save, left = supervision._save_state, []

    def late(saver, view, *stage):
        monkeypatch.setattr(supervision, "_save_state", save)
        others()
        left.append(supervision._state_path(ctx).read_bytes())
        return (then or save)(saver, view, *stage)

    monkeypatch.setattr(supervision, "_save_state", late)
    return left


@pytest.mark.parametrize("meanwhile,then", [
    ("acknowledged", None), ("acknowledged", disk_full), ("newer_pending", None), ("newer_acknowledged", None),
], ids=["acknowledged", "acknowledged_while_unsaveable", "newer_pending", "newer_acknowledged"])
def test_a_late_acknowledgement_writes_nothing_over_a_record_past_its_wake(tmp_path, monkeypatch, meanwhile, then):
    """Another writer acknowledged this wake, and may have published and acknowledged the next one, after this
    acknowledgement read the record. None of its older facts are written and only a commit gets a row. The wake counts
    as acknowledged while the record still names it; past that, its refusal names it and nothing newer."""
    ctx = context(tmp_path)
    first = delegate_payload(wake(ctx, "a"))
    committed = [first["supervision_wake_id"]]

    def others():
        assert supervision.acknowledge_pending_wake(ctx, first)
        if meanwhile != "acknowledged":
            newer = delegate_payload(wake(ctx, "a", 2))
            if meanwhile == "newer_acknowledged":
                assert supervision.acknowledge_pending_wake(ctx, newer)
                committed.append(newer["supervision_wake_id"])

    left = _others_save_first(monkeypatch, ctx, others, then)
    late = supervision.acknowledge_pending_wake(ctx, first)
    assert supervision._state_path(ctx).read_bytes() == left[0]
    assert acknowledged_wakes(tmp_path) == committed
    refused = [(row["wake_id"], row["reason"]) for row in supervision_rows(tmp_path, "wake_ack_refused")]
    assert (late, refused) == ((False, [(committed[0], "acknowledgement_state_unknown")])
                               if meanwhile == "newer_acknowledged" else (True, []))


@pytest.mark.parametrize("meanwhile", ["nothing", "newer_pending", "newer_acknowledged"])
def test_another_attempts_quiet_wake_retires_without_a_row_and_never_over_a_newer_one(tmp_path, monkeypatch, meanwhile):
    """An earlier attempt's quiet wake owes no replay: the next attempt's wait retires it, claims no reading of it and
    observes. If the earlier attempt acknowledged it and published the next wake meanwhile, that retirement writes
    nothing: the wait returns the newer wake while it is pending, and keeps its acknowledgement once it is not."""
    def quiet(ctx, sequence):
        return delegate_payload(wake_now(ctx, "a", wait_once=lambda *_a: json.dumps(
            {"status": "no_progress", "run_id": "a", "last_seq": sequence})))["supervision_wake_id"]

    earlier, ctx = context(tmp_path), context(tmp_path)
    ctx.task_attempt = 2
    stale, newer, committed = quiet(earlier, 1), [], []

    def others():
        assert supervision.acknowledge_pending_wake(earlier, {"supervision_wake_id": stale})
        newer.append(quiet(earlier, 2))
        committed.append(stale)
        if meanwhile == "newer_acknowledged":
            assert supervision.acknowledge_pending_wake(earlier, {"supervision_wake_id": newer[0]})
            committed.extend(newer)

    left = [] if meanwhile == "nothing" else _others_save_first(monkeypatch, earlier, others)
    woke = quiet(ctx, 3)
    saved = supervision.supervision_checkpoint(ctx)["runs"]["a"]
    assert saved["pending_wake"]["wake_id"] == woke and (woke in newer) is (meanwhile == "newer_pending")
    assert acknowledged_wakes(tmp_path) == committed and supervision_rows(tmp_path, "wake_ack_refused") == []
    last = saved["last_acknowledged_wake"]
    if meanwhile == "nothing":
        assert last["wake_id"] == stale and last["acknowledged_at"]
    else:
        theirs = json.loads(left[0])["runs"]["a"]
        assert last == theirs["last_acknowledged_wake"]
        assert meanwhile == "newer_acknowledged" or saved == theirs, "a pending wake's record is as its writer left it"


def test_plural_wait_wakes_on_any_selected_run_without_acking_others(tmp_path):
    """The wake of a plural wait speaks for the selected run whose terminal the body recorded, read once; the
    quiet sibling is neither read nor given a wake."""
    from ouroboros import model_sleep

    ctx = context(tmp_path)
    held_run(tmp_path, "a", "nanny")
    held_run(tmp_path, "b", "nanny", ended="succeeded")
    observed = []

    def observer(_ctx, run, *_args, **_kwargs):
        observed.append(run)
        return json.dumps({"status": "terminal" if run == "b" else "progress", "run_id": run, "last_seq": 1})

    woke_by = model_sleep.wake_reason(ctx, supervision._choice({"runs": ["a", "b"]}))
    assert woke_by == "run:b"
    result = delegate_payload(wake_now(ctx, ["a", "b"], wait_once=observer, woke_by=woke_by))
    assert result["run_id"] == "b" and observed == ["b"]
    assert supervision.supervision_checkpoint(ctx)["runs"].get("a", {}).get("pending_wake") is None
    assert delegate_payload(supervision.delegate_wait_entry(ctx, "a", runs=["b"]))["reason"] == "run_selector_conflict"


def test_singleton_migration_is_read_only_until_next_mutation(tmp_path):
    ctx = context(tmp_path)
    path = supervision._state_path(ctx)
    path.parent.mkdir(parents=True)
    original = json.dumps({"schema": 1, "run_id": "a", "journal_cursor": 7,
                           "pending_wake": {"wake_id": "held"}, "unknown_provider_hold": {"run_id": "a"}})
    path.write_text(original)
    assert supervision._load_state(ctx, "a")["journal_cursor"] == 7
    assert path.read_text() == original
    b = supervision._load_state(ctx, "b")
    b["journal_cursor"] = 10
    supervision._save_state(ctx, b)
    saved = json.loads(path.read_text())
    assert saved["schema"] == 2 and set(saved["runs"]) == {"a", "b"}
    assert saved["runs"]["a"]["pending_wake"] == {"wake_id": "held"}
    path.write_text('{"schema":2,"runs":null}')
    refused = delegate_payload(supervision.run_wait(ctx, "a"))
    assert refused["reason"] == "supervision_state_unknown" and not getattr(ctx, "_pending_task_wait", None)


@pytest.mark.parametrize("corrupt", [False, True])
def test_unknown_hold_latch_never_replaces_unreadable_run_checkpoints(tmp_path, monkeypatch, corrupt):
    from ouroboros import delegate_hold
    from tests.test_delegate_hold import _configured_registry

    registry = _configured_registry(tmp_path)
    ctx = registry._ctx
    path = supervision._state_path(ctx)
    path.parent.mkdir(parents=True, exist_ok=True)
    original = '{"schema":2,"runs":null}' if corrupt else '{"schema":2,"runs":{}}'
    path.write_text(original)
    monkeypatch.setattr(delegate_hold, "_eligible_live_runs", lambda _ctx: ["a", "b"])
    latched = delegate_hold.latch_after_unknown(registry, error_kind="provider_outcome_unknown",
        drive_logs=tmp_path, task_id=ctx.task_id, emit_progress=lambda *_a: None)
    assert latched is not corrupt
    if corrupt:
        assert path.read_text() == original
    else:
        assert supervision.read_unknown_hold(ctx)["run_ids"] == ["a", "b"]


def test_child_projection_reads_each_runs_own_observation(tmp_path):
    """Each run's cursor comes from the child's own record and each run's observation from the body's record of it."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.tools.control_task_results import _delegated_run_facts
    from tests.test_wait_child_projection_and_window import _observed, _seed_child, CHILD

    _seed_child(tmp_path, record={"schema": 2, "runs": {"run-a": {"journal_cursor": 11}, "run-b": {"journal_cursor": 23}}},
                runs=("run-a", "run-b"))
    _observed(tmp_path, "run-a")
    _observed(tmp_path, "run-b", error=ClaudexorUnavailable(
        "daemon_unreachable", "nothing answered", observation_timeout=True, observation_reason="daemon_unreachable"))
    facts = {item["run_id"]: item for item in _delegated_run_facts(tmp_path, CHILD)}
    assert facts["run-a"]["supervision"] == {"journal_cursor": 11} and facts["run-a"]["observation"]["observation_failure"] == ""
    assert facts["run-b"]["supervision"] == {"journal_cursor": 23}
    assert facts["run-b"]["observation"]["observation_failure"] == "daemon_unreachable"


def test_unsaved_wake_names_its_stage_and_platform_cause_without_deciding_custody(tmp_path, monkeypatch):
    """#3051 on the sleep: the wake publication is the wait's one save (the entry and quiet-renewal saves went with
    the tick); its failure names the stage and the platform cause, returns the observation already produced, writes no
    custody fact and leaves nothing pending, so a later wait publishes the same facts."""
    from ouroboros import delegate_custody as custody
    from ouroboros.gateways import claudexor as cx
    from tests._run_wait_shared import scripted_reads
    from tests.test_builtin_refusal_results import _delegate_registry
    from tests.test_delegate_body_collection import started

    registry = _delegate_registry(tmp_path, monkeypatch)
    entry = started(tmp_path, tid=registry._ctx.task_id, daemon_store_id="store-a")
    held_run(tmp_path, entry.run_id, registry._ctx.task_id, asks="q-1")  # a question already in custody: ready at once
    monkeypatch.setattr(cx, "ClaudexorGateway", lambda *a, **k: pytest.fail("reached real engine"))
    monkeypatch.setattr(supervision, "_loop_gateway", lambda *a: SimpleNamespace(close=lambda: None))

    def observe(_ctx, rid, *_a, **_k):
        return json.dumps({"status": "waiting_on_user", "run_id": rid, "last_seq": 5,
                           "pending_interactions": [{"interaction_id": "q-1"}]})

    scripted_reads(monkeypatch, observe)
    before = [row["type"] for row in custody.custody_rows(tmp_path)]
    real_save, real_open, armed, fired = checkpoints.save_view, os.open, [], []

    def create(path, flags, *args, **kwargs):
        if (armed and "delegate_actor_claims" in str(path) and str(path).endswith(".lock")
                and flags & os.O_CREAT and flags & os.O_EXCL):
            fired.append(armed.pop())
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(path))
        return real_open(path, flags, *args, **kwargs)

    def save(path, drive, task_id, view, *rest):
        if view.get("status") == "wake_pending" and not fired and not armed:
            armed.append("wake_publication")
        return real_save(path, drive, task_id, view, *rest)

    monkeypatch.setattr(os, "open", create)
    monkeypatch.setattr(checkpoints, "save_view", save)
    text = registry.execute("delegate_wait", {"run_id": entry.run_id})
    assert fired == ["wake_publication"]
    assert "errno 28 ENOSPC" in text and os.strerror(errno.ENOSPC) in text, text
    assert "supervision_state_unsaved" in text and "The wake_publication save did not land" in text, text
    assert "Nothing was cancelled" not in text
    assert '"observed_payload"' in text and '"waiting_on_user"' in text
    saved = supervision.supervision_checkpoint(registry._ctx)["runs"].get(entry.run_id, {})
    assert not saved.get("pending_wake") and int(saved.get("journal_cursor") or 0) == 0
    after = [row["type"] for row in custody.custody_rows(tmp_path)]
    assert after[:len(before)] == before
    assert all(kind.startswith("delegate_supervision_") for kind in after[len(before):])
    assert not custody.replay(tmp_path)[entry.run_id].settled
    again = registry.execute("delegate_wait", {"run_id": entry.run_id})
    assert "waiting_on_user" in again and "supervision_wake_id" in again, again
    assert "supervision_state_unsaved" not in again
