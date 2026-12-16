"""Retry result consumers retain each materializer's admission and durable debt."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import threading

import pytest

from ouroboros import delegate_custody as custody
from ouroboros.task_results import load_task_result, write_task_result
from tests.test_delegate_retry_consumers import (
    bind_gateway, call, durable_run, queue_snapshot, retry_context,
    isolated_retry_state as isolated_retry_state,  # re-export the autouse pytest fixture
)
from tests.test_delegated_directory import (CREATED, FOLDER, LAST, NEW3, OLD3, PARTIAL, DirectoryEngine,
                                          RefusingEngine, older_key)
from tests._store_shared import result_signature




def directory_result(tmp_path, monkeypatch, *, chain=("retry-a", "retry-b"),
                     owner="retry-a", strategy="copy", lost_apply=False, captured=True):
    ctx = retry_context(tmp_path, monkeypatch, chain=chain)
    # The authority a real writable folder start records for this root's external
    # workspace. #1609: the first-wins authority source is what separates a writable
    # run from an evidence-only investigation, and a source-less direct run (no
    # snapshot, no engine copy) reads as one with nothing to integrate.
    entry = durable_run(ctx, owner=owner, run_id="directory-run", access="workspace_write",
                        authority_source="external_workspace_root",
                        resource_ref={"workspace_kind": "directory", "strategy": strategy,
                                      "scopePaths": ["."]})
    engine = DirectoryEngine(Path(ctx.workspace_root), strategy, lost_apply=lost_apply)
    bind_gateway(monkeypatch, engine)
    from ouroboros import claudexor_daemon

    @contextmanager
    def owned():
        yield engine

    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", owned)
    if captured:  # the body's capture, before decisions (#1969); False keeps capture-at-disposition
        from ouroboros.delegate_directory import capture_directory_result

        capture_directory_result(custody.custody_root(ctx), entry, engine)
        custody._CUSTODY.clear()
    return ctx, entry, engine


@pytest.mark.parametrize("owner", ["retry-a", "retry-b"])
def test_directory_disposition_clears_current_inherited_debt_only(tmp_path, monkeypatch, owner):
    from ouroboros.task_status import effective_task_result

    chain = ("retry-a", "retry-b", "retry-c")
    ctx, entry, engine = directory_result(tmp_path, monkeypatch, chain=chain, owner=owner)
    drive = custody.custody_root(ctx)
    original = {}
    for task_id in chain:
        row = load_task_result(drive, task_id)
        write_task_result(drive, task_id, row["status"],
                          reason_code="idle_timeout", result="historical answer",
                          accounted_usd=1.25, delegated_runs_started=7,
                          delegated_runs_settled=0, review_verdict="blockers",
                          delegated_runs_unreconciled=[entry.run_id, "patch:" + entry.run_id,
                                                       "patch:another-run"],
                          delegate_terminal_reconciliation={
                              "audit_status": "ok", "task_id": task_id,
                              "open_run_ids": [entry.run_id],
                              "undisposed_patch_run_ids": [entry.run_id, "another-run"],
                              "unreconciled": [entry.run_id, "patch:" + entry.run_id,
                                                "patch:another-run"],
                          })
        original[task_id] = load_task_result(drive, task_id)
    result = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="apply")
    assert result.text.startswith("{"), result.text
    assert json.loads(result.text)["status"] == "applied", result.text
    assert len(engine.applies) == 1
    for task_id in chain:
        row = load_task_result(drive, task_id)
        assert entry.run_id not in row["delegated_runs_unreconciled"]
        assert "patch:" + entry.run_id not in row["delegated_runs_unreconciled"]
        assert "patch:another-run" in row["delegated_runs_unreconciled"]
        assert entry.run_id not in row["delegate_terminal_reconciliation"]["open_run_ids"]
        assert entry.run_id not in row["delegate_terminal_reconciliation"]["undisposed_patch_run_ids"]
        for key in ("status", "reason_code", "result", "accounted_usd", "delegated_runs_started",
                    "delegated_runs_settled", "review_verdict"):
            assert row[key] == original[task_id][key]
    effective = effective_task_result(drive, load_task_result(drive, chain[0]))
    assert effective["delegated_runs_unreconciled"] == ["patch:another-run"]
    rows = custody.custody_rows(drive)
    disposed = [row for row in rows if row["type"] == custody.PATCH_DISPOSED]
    assert len(disposed) == 1 and disposed[0]["task_id"] == owner
    assert disposed[0]["disposed_by_task_id"] == "retry-c"


def test_concurrent_registered_directory_disposition_materializes_once(tmp_path, monkeypatch):
    ctx, entry, engine = directory_result(tmp_path, monkeypatch)
    entered, release = threading.Event(), threading.Event()
    apply = engine.apply_run

    def hold_apply(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return apply(*args, **kwargs)

    monkeypatch.setattr(engine, "apply_run", hold_apply)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(call, copy(ctx), "integrate_delegated_patch", run_id=entry.run_id)
        assert entered.wait(5)
        second = pool.submit(call, copy(ctx), "integrate_delegated_patch", run_id=entry.run_id)
        release.set()
        results = [first.result(timeout=10).text, second.result(timeout=10).text]
    assert sum('"status": "applied"' in result for result in results) == 1, results
    assert any("ALREADY_DISPOSED" in result for result in results), results
    assert len(engine.applies) == 1


def effects(result):
    """What the turn's structured effect signal reads of one integrate_delegated_patch call, as the loop records it."""
    from ouroboros.loop_tool_execution import _typed_result_metadata
    from ouroboros.outcomes import reviewable_effect_projection

    error = result.status != "ok"
    facts = _typed_result_metadata("integrate_delegated_patch", result.text, error, result)
    return reviewable_effect_projection({"tool_calls": [{"tool": "integrate_delegated_patch", "is_error": error,
                                                         "result": result.text, **facts}]}, observed_only=True)


def test_directory_retry_keeps_unknown_intent_and_original_path_selection(tmp_path, monkeypatch):
    ctx, entry, engine = directory_result(tmp_path, monkeypatch, lost_apply=True)
    first = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=["out.bin"])
    assert "APPLY_UNCONFIRMED" in first.text and "acknowledged reject" in first.text, first.text
    assert not effects(first)  # no answer claims no effect
    blocked = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="reject")
    assert "APPLY_AMBIGUOUS" in blocked.text and not engine.decisions
    changed = call(ctx, "integrate_delegated_patch", run_id=entry.run_id,
                   acknowledge_ambiguous=True, paths=["other.bin"])
    assert "APPLY_AMBIGUOUS" in changed.text
    finished = call(ctx, "integrate_delegated_patch", run_id=entry.run_id,
                    acknowledge_ambiguous=True, paths=["out.bin"])
    assert json.loads(finished.text)["status"] == "applied", finished.text
    assert len(engine.applies) == 2 and engine.applies[0] == engine.applies[1]
    # The resent key's receipt names its attempt's write, made on either send: an effect, never a fresh one.
    assert finished.meta["files_attempted"] == 1 and finished.meta["files_changed"] is None
    assert finished.meta["target_files_changed"] is True and len(effects(finished)) == 1


def refusing_result(tmp_path, monkeypatch, **options):
    """A captured folder copy of three changes whose engine journals applies and runs out of room."""
    ctx = retry_context(tmp_path, monkeypatch)
    entry = durable_run(ctx, owner="retry-a", run_id="directory-run", access="workspace_write",
                        authority_source="external_workspace_root",
                        resource_ref={"workspace_kind": "directory", "strategy": "copy", "scopePaths": ["."]})
    engine = RefusingEngine(Path(ctx.workspace_root), **options)  # before any gateway class is bound
    bind_gateway(monkeypatch, engine)
    from ouroboros import claudexor_daemon
    from ouroboros.delegate_directory import capture_directory_result

    @contextmanager
    def owned():
        yield engine

    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", owned)
    capture_directory_result(custody.custody_root(ctx), entry, engine)
    custody._CUSTODY.clear()
    return ctx, entry, engine


def finish_after_room(ctx, entry, engine):
    """The cause is gone: the next explicit apply sends only what no refused attempt wrote."""
    engine.room = 5
    applied = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert json.loads(applied.text)["status"] == "applied", applied.text
    assert engine.apply_requests[-1]["paths"] == ["later/last.txt"] and engine.applies[-1] != engine.applies[0]
    assert dict(engine.writes) == {"edited.txt": 1, "created.txt": 1, "later/last.txt": 1}
    assert applied.meta["target_files_changed"] is True and applied.meta["files_changed"] == 1


@pytest.mark.parametrize("change", ["kept", "reverted", "deleted"])
def test_a_partial_refusal_survives_restart_and_its_writes_are_never_sent_again(tmp_path, monkeypatch, change):
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch)
    drive, target = custody.custody_root(ctx), Path(ctx.workspace_root)
    refused = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "INTEGRATE_DELEGATED_APPLY_REFUSED" in refused.text and refused.status != "ok", refused.text
    # The files it wrote before stopping reach the effect signal; the apply itself did not succeed.
    assert refused.meta["target_files_changed"] is True and refused.meta["files_changed"] == 2
    assert len(effects(refused)) == 1
    resolved = [row for row in custody.custody_rows(drive) if row["type"] == custody.PATCH_APPLY_RESOLVED]
    assert [(row["reason"], row["applied_paths"], row["apply_idempotency_key"]) for row in resolved] == [
        ("engine_refused", ["edited.txt", "created.txt"], engine.applies[0])]
    assert resolved[0]["engine_receipt"]["refusal"]["paths"] == ["later/last.txt"]
    custody._CUSTODY.clear()  # a restart keeps only the saved log
    current = custody.replay(drive)[entry.run_id]
    assert current.patch_applied_paths == ["created.txt", "edited.txt"] and not current.patch_apply_pending
    if change == "reverted":
        (target / "edited.txt").write_bytes(OLD3[0])
    elif change == "deleted":
        (target / "created.txt").unlink()
    finish_after_room(ctx, entry, engine)
    assert (target / "edited.txt").read_bytes() == (OLD3 if change == "reverted" else NEW3)[0]
    assert (target / "created.txt").exists() is (change != "deleted")


def test_a_lost_partial_refusal_answers_under_its_original_request_before_a_new_attempt(tmp_path, monkeypatch):
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch)
    drive, engine.lose_reply = custody.custody_root(ctx), True
    lost = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "APPLY_UNCONFIRMED" in lost.text, lost.text
    custody._CUSTODY.clear()
    assert custody.replay(drive)[entry.run_id].patch_apply_pending
    assert "APPLY_AMBIGUOUS" in call(ctx, "integrate_delegated_patch", run_id=entry.run_id).text
    answered = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, acknowledge_ambiguous=True)
    assert "INTEGRATE_DELEGATED_APPLY_REFUSED" in answered.text, answered.text
    assert answered.meta["files_attempted"] == 2 and answered.meta["files_changed"] is None and effects(answered)
    assert engine.applies == [engine.applies[0]] * 2 and len(engine.apply_requests) == 1
    custody._CUSTODY.clear()
    assert custody.replay(drive)[entry.run_id].patch_applied_paths == ["created.txt", "edited.txt"]
    finish_after_room(ctx, entry, engine)


def test_an_unrecorded_refusal_leaves_only_its_original_key_after_restart(tmp_path, monkeypatch):
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch)
    drive, emit = custody.custody_root(ctx), custody.emit
    monkeypatch.setattr(custody, "emit", lambda root, kind, payload, **options: (
        kind != custody.PATCH_APPLY_RESOLVED and emit(root, kind, payload, **options)))
    unrecorded = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "could not be saved" in unrecorded.text, unrecorded.text
    assert unrecorded.meta["files_changed"] == 2 and len(effects(unrecorded)) == 1  # an unsaved record keeps the effect
    monkeypatch.setattr(custody, "emit", emit)
    custody._CUSTODY.clear()
    current = custody.replay(drive)[entry.run_id]
    assert current.patch_apply_pending and not current.patch_applied_paths
    assert current.patch_apply_key == engine.applies[0]
    assert "APPLY_AMBIGUOUS" in call(ctx, "integrate_delegated_patch", run_id=entry.run_id).text
    answered = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, acknowledge_ambiguous=True)
    assert "INTEGRATE_DELEGATED_APPLY_REFUSED" in answered.text and "could not be saved" not in answered.text
    assert answered.meta["files_attempted"] == 2 and answered.meta["files_changed"] is None  # not a second write
    assert engine.applies == [engine.applies[0]] * 2 and len(engine.apply_requests) == 1
    finish_after_room(ctx, entry, engine)


def test_an_unrecorded_partial_delivery_stays_open_after_restart(tmp_path, monkeypatch):
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, room=5)
    drive, emit = custody.custody_root(ctx), custody.emit
    monkeypatch.setattr(custody, "emit", lambda root, kind, payload, **options: (
        kind != custody.PATCH_APPLY_RESOLVED and emit(root, kind, payload, **options)))
    unrecorded = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=["edited.txt"])
    assert "INTEGRATE_DISPOSITION_UNWRITTEN" in unrecorded.text and "stays open" in unrecorded.text, unrecorded.text
    assert unrecorded.meta["files_changed"] == 1 and len(effects(unrecorded)) == 1
    monkeypatch.setattr(custody, "emit", emit)
    custody._CUSTODY.clear()  # a restart keeps only the saved log
    assert custody.replay(drive)[entry.run_id].patch_apply_pending
    for options in ({"decision": "reject"}, {"paths": ["created.txt"], "acknowledge_ambiguous": True}):
        refused = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, **options)
        assert "INTEGRATE_DELEGATED_APPLY_AMBIGUOUS" in refused.text, refused.text
    answered = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, acknowledge_ambiguous=True,
                    paths=["edited.txt"])
    assert json.loads(answered.text)["status"] == "partially_applied", answered.text
    assert answered.meta["files_attempted"] == 1 and answered.meta["files_changed"] is None
    assert custody.replay(drive)[entry.run_id].patch_applied_paths == ["edited.txt"]
    assert engine.decisions == [] and len(engine.apply_requests) == 1 and dict(engine.writes) == {"edited.txt": 1}


def test_an_interrupted_apply_closes_only_by_a_confirmed_discard(tmp_path, monkeypatch):
    """The engine restarted during a delivery, so that key answers delivery_interrupted for good: an acknowledged
    reject is the exit, and only the engine's confirmed discard closes the copy. A lost reply, an unconfirmed
    answer or a refused discard (an apply ahead of it finished) keeps the intent; the reject keeps what the
    interrupted apply wrote and claims no file effect of its own. A lost reply, an undocumented 200 and a bare 409
    prove nothing, so every reject asks again under the same key."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, room=1)
    drive, target, deliver, started = custody.custody_root(ctx), Path(ctx.workspace_root), engine.apply_run, set()

    def restarted_mid_delivery(rid, request, *, idempotency_key):
        if idempotency_key not in started:  # it wrote edited.txt, then the engine restarted
            started.add(idempotency_key)
            deliver(rid, request, idempotency_key=idempotency_key)
        raise ClaudexorUnavailable("delivery_interrupted", "delivery outcome is unknown after daemon restart",
                                   status_code=409)

    answers = [OSError("reply lost"), {"accepted": False, "status": "refused"},
               ClaudexorUnavailable("http_409", "Only an unapplied copied files result can be discarded", status_code=409)]

    def decide(rid, request, *, idempotency_key):
        engine.decisions.append((request, idempotency_key))
        answer = answers.pop(0) if answers else {"accepted": True, "status": "discarded"}
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(engine, "apply_run", restarted_mid_delivery)
    monkeypatch.setattr(engine, "decide_run", decide)
    for options in ({}, {"acknowledge_ambiguous": True}):
        unknown = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, **options)
        assert "APPLY_UNCONFIRMED" in unknown.text and "acknowledged reject" in unknown.text, unknown.text
        assert not effects(unknown)
    assert len(started) == 1 and dict(engine.writes) == {"edited.txt": 1}
    assert "APPLY_AMBIGUOUS" in call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="reject").text
    for _ in range(3):
        kept = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="reject", acknowledge_ambiguous=True)
        assert "INTEGRATE_DELEGATED_DISCARD_UNCONFIRMED" in kept.text, kept.text
        custody._CUSTODY.clear()
        current = custody.replay(drive)[entry.run_id]
        assert current.patch_apply_pending and not current.patch_disposed
    rejected = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="reject", acknowledge_ambiguous=True)
    answer = json.loads(rejected.text)
    assert answer["status"] == "rejected" and "outcome is not recorded" in answer["note"], rejected.text
    assert rejected.meta["target_files_changed"] is False and not effects(rejected)
    assert len(engine.decisions) == 4 and len({key for _request, key in engine.decisions}) == 1
    custody._CUSTODY.clear()
    closed = custody.replay(drive)[entry.run_id]
    assert closed.patch_disposed == "rejected" and not closed.patch_apply_pending
    assert (target / "edited.txt").read_bytes() == NEW3[0] and dict(engine.writes) == {"edited.txt": 1}


def test_resent_keys_report_their_attempts_writes_and_empty_receipts_claim_none(tmp_path, monkeypatch):
    """A same-key retry's receipt names its keyed attempt's writes, which either send may have made: they reach
    the effect signal as that attempt's (files_attempted), never as a second write of this call (files_changed
    null). A receipt that wrote nothing claims no effect, resent or fresh."""
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, room=5)
    target, emit = Path(ctx.workspace_root), custody.emit
    engine.lose_reply = True
    lost = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=["edited.txt"])
    assert "APPLY_UNCONFIRMED" in lost.text and not effects(lost), lost.text
    resent = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=["edited.txt"], acknowledge_ambiguous=True)
    assert json.loads(resent.text)["status"] == "partially_applied", resent.text
    assert resent.meta["files_attempted"] == 1 and resent.meta["files_changed"] is None and len(effects(resent)) == 1
    assert dict(engine.writes) == {"edited.txt": 1}  # one write, whichever send made it
    (target / "created.txt").write_bytes(CREATED[0])  # the target already holds this result: nothing is written
    held = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=["created.txt"])
    assert json.loads(held.text)["status"] == "partially_applied", held.text
    assert held.meta["target_files_changed"] is False and not effects(held)
    (target / "later").mkdir()
    (target / "later/last.txt").write_bytes(b"the owner's own file\n")  # a stale preimage: refused before any write
    monkeypatch.setattr(custody, "emit", lambda root, kind, payload, **options: (
        kind != custody.PATCH_APPLY_RESOLVED and emit(root, kind, payload, **options)))
    stale = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=["later/last.txt"])
    assert "APPLY_REFUSED" in stale.text and stale.meta["target_files_changed"] is False and not effects(stale)
    monkeypatch.setattr(custody, "emit", emit)
    again = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=["later/last.txt"], acknowledge_ambiguous=True)
    assert "APPLY_REFUSED" in again.text and again.meta["target_files_changed"] is False and not effects(again)
    assert dict(engine.writes) == {"edited.txt": 1} and len(engine.apply_requests) == 3


EXTRA = ("notes/extra.txt", None, (b"never selected\n", 0o644))


def older_history(ctx, entry, engine, later, *, room, pending):
    """An older host's history of this copy: it applied A (edited.txt), then sent LATER under a later key with
    ROOM writes (``None``: never sent), and the owner put A back. Its reducer kept only that later key, PENDING
    or resolved."""
    from ouroboros import store

    drive, target = custody.custody_root(ctx), Path(ctx.workspace_root)
    earlier = {"target": {"kind": "original_project"}, "mode": "apply", "paths": ["edited.txt"]}
    engine.apply_run(entry.run_id, earlier, idempotency_key=older_key(entry, engine, earlier))
    if room is not None:
        engine.room = room
        engine.apply_run(entry.run_id, later, idempotency_key=older_key(entry, engine, later))
    (target / "edited.txt").write_bytes(OLD3[0])
    with store.open_store(drive, write=True) as txn:
        older = {name: value for name, value in txn.custody_row(entry.run_id).items()
                 if name not in ("patch_applied_paths", "patch_apply_refusals", "patch_apply_unknown")}
        txn.put_custody(entry.run_id, {**older, "patch_apply_key": older_key(entry, engine, later),
                                       "patch_apply_pending": pending}, state="held")
    custody._CUSTODY.clear()


def custody_row(ctx, entry):
    from ouroboros import store

    with store.open_store(custody.custody_root(ctx), write=False) as txn:
        return txn.custody_row(entry.run_id)


@pytest.mark.parametrize("last", ["refused", "lost", "unsent"])
def test_an_older_copy_with_a_later_key_after_a_restored_file_sends_nothing(tmp_path, monkeypatch, last):
    """An older host applied A (edited.txt), then B and C under a later key; its reducer kept only that key, and
    the owner put A back. ``refused``: that apply wrote B and ran out of room; ``lost``: it wrote B and C and its
    reply was lost; ``unsent``: it never reached the engine. No call sends an apply, even with B and C, the exact
    last selection, acknowledged or not; the row is not rewritten; an ordinary write and a fresh process keep the
    copy stopped; the run's bytes read back through the refusal's own handles; reject keeps every file as it is."""
    from ouroboros.delegate_custody_current import run

    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, files=[*PARTIAL, EXTRA], room=5)
    drive, target = custody.custody_root(ctx), Path(ctx.workspace_root)
    later = {"target": {"kind": "original_project"}, "mode": "apply", "paths": ["created.txt", "later/last.txt"]}
    older_history(ctx, entry, engine, later, room={"refused": 1, "lost": 5}.get(last), pending=last != "refused")
    kept, sent, engine.room = custody_row(ctx, entry), len(engine.apply_requests), 5
    for options in ({"paths": later["paths"]}, {"paths": later["paths"], "acknowledge_ambiguous": True}, {},
                    {"acknowledge_ambiguous": True}, {"paths": ["edited.txt"], "acknowledge_ambiguous": True}):
        stopped = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, **options)
        assert "INTEGRATE_DELEGATED_APPLY_AMBIGUOUS" in stopped.text and not effects(stopped), stopped.text
    assert custody_row(ctx, entry) == kept and len(engine.apply_requests) == sent == (1 if last == "unsent" else 2)
    assert custody.emit(drive, custody.OUTPUT_CONSUMED, {"run_id": entry.run_id, "task_id": entry.task_id})
    custody._CUSTODY.clear()  # that ordinary write rewrote the row; a fresh process decodes it
    assert custody_row(ctx, entry)["patch_apply_unknown"] is True and run(drive, entry.run_id).patch_apply_unknown
    stopped = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=later["paths"], acknowledge_ambiguous=True)
    assert stopped.text.startswith("⚠️ INTEGRATE_DELEGATED_APPLY_AMBIGUOUS: an older Ouroboros"), stopped.text
    projection, _end = json.JSONDecoder().raw_decode(stopped.text, stopped.text.index("\n{") + 1)
    manifest = call(ctx, "read_file", **projection["manifest_read"])
    assert manifest.status == "ok" and "engine_directory" in manifest.text, manifest.text
    for path, body in (("created.txt", CREATED[0]), ("later/last.txt", LAST[0]), ("edited.txt", NEW3[0])):
        after, = [item for item in projection["file_outputs"] if item.get("source_path") == path and item["side"] == "after"]
        read = call(ctx, "read_file", root="artifact_store", path=after["path"])
        assert read.status == "ok" and body.decode() in read.text, read.text
    rejected = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="reject",
                    acknowledge_ambiguous=last != "refused")
    answer = json.loads(rejected.text)
    assert answer["status"] == "rejected" and "outcome is not recorded" in answer["note"], rejected.text
    assert rejected.meta["target_files_changed"] is False and len(engine.decisions) == 1
    assert (target / "edited.txt").read_bytes() == OLD3[0] and len(engine.apply_requests) == sent
    assert (target / "created.txt").exists() is (last != "unsent") and (target / "later/last.txt").exists() is (last == "lost")
    assert dict(engine.writes) == {"edited.txt": 1, **({} if last == "unsent" else {"created.txt": 1}),
                                   **({"later/last.txt": 1} if last == "lost" else {})}


@pytest.mark.parametrize("observed", ["whole", "replayed", "other_manifest", "other_run", "no_work_product",
                                      "lost_discard", "discard_5xx", "discard_not_accepted", "discard_other_409"])
def test_an_older_open_intent_the_engine_wholly_applied_closes_only_on_its_own_record(tmp_path, monkeypatch, observed):
    """An older host's open intent covered the whole result and its reply was lost, so no apply is ever sent and
    the engine refuses the discard: it holds nothing left. An acknowledged reject closes the copy as already
    applied only on both engine facts: that definite refusal (as first answered or replayed under its key) and the
    run's own detail naming this run, this captured manifest and its applied state. It writes nothing and the file
    the owner put back keeps the owner's bytes. Another manifest or run, no work product, a lost reply, a 5xx, an
    unaccepted answer or another 409 confirms no such thing and keeps the copy held."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, room=5)
    later = {"target": {"kind": "original_project"}, "mode": "apply", "paths": ["created.txt", "later/last.txt"]}
    older_history(ctx, entry, engine, later, room=5, pending=True)  # that apply covered the rest; its reply was lost
    kept, sent, detail = custody_row(ctx, entry), len(engine.apply_requests), engine.get_run
    stopped = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=later["paths"], acknowledge_ambiguous=True)
    assert "an older Ouroboros" in stopped.text, stopped.text

    def observe(rid):  # the published run detail names its run; each other observation is no record of the delivery
        found = detail(rid)
        found["summary"]["runId"] = "another-run" if observed == "other_run" else rid
        if observed == "other_manifest":
            found["workProduct"]["meta"]["manifest_sha256"] = "sha256:" + "0" * 64
        elif observed == "no_work_product":
            del found["workProduct"]
        return found

    nothing = ("Only an unapplied copied files result or a kept stopped run can be discarded; "
               "direct effects remain in place")  # the released discard route's own refusal
    answers = {"replayed": ClaudexorUnavailable("delivery_failed", nothing, status_code=409),
               "lost_discard": OSError("reply lost"),
               "discard_5xx": ClaudexorUnavailable("internal_error", nothing, status_code=500),
               "discard_not_accepted": {"accepted": False, "status": "refused"},
               "discard_other_409": ClaudexorUnavailable("invalid_request", "EACCES: permission denied", status_code=409)}

    def decide(rid, request, *, idempotency_key):  # what this discard answered instead of the first refusal
        engine.decisions.append((request, idempotency_key))
        answer = answers[observed]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(engine, "get_run", observe)
    if observed in answers:
        monkeypatch.setattr(engine, "decide_run", decide)
    rejected = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="reject", acknowledge_ambiguous=True)
    assert len(engine.apply_requests) == sent and len(engine.decisions) == 1 and not effects(rejected), rejected.text
    assert (Path(ctx.workspace_root) / "edited.txt").read_bytes() == OLD3[0] and dict(engine.writes) == {
        "edited.txt": 1, "created.txt": 1, "later/last.txt": 1}
    if observed not in ("whole", "replayed"):
        assert "INTEGRATE_DELEGATED_DISCARD_UNCONFIRMED" in rejected.text, rejected.text
        assert custody_row(ctx, entry) == kept  # none of these proves its key spent: nothing is recorded
        return
    answer = json.loads(rejected.text)
    assert answer["status"] == "applied" and answer["engine_receipt"]["source"] == "engine_run_detail", rejected.text
    assert answer["engine_receipt"]["discard"]["nothing_held"] is True and "No apply was sent" in answer["note"]
    assert rejected.meta["target_files_changed"] is False
    custody._CUSTODY.clear()  # what the next call reads is the saved log
    closed = custody.replay(custody.custody_root(ctx))[entry.run_id]
    assert closed.patch_disposed == "applied" and not closed.patch_apply_pending


def test_a_reject_after_a_partial_refusal_says_what_stays(tmp_path, monkeypatch):
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch)
    assert "INTEGRATE_DELEGATED_APPLY_REFUSED" in call(ctx, "integrate_delegated_patch", run_id=entry.run_id).text
    rejected = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="reject")
    answer = json.loads(rejected.text)
    assert answer["status"] == "rejected", rejected.text
    assert "removes or restores no file earlier applies delivered: created.txt, edited.txt." in answer["note"], answer
    assert rejected.meta["target_files_changed"] is False and not effects(rejected)
    assert dict(engine.writes) == {"edited.txt": 1, "created.txt": 1}


def test_a_delivered_subset_and_a_refusal_compose_and_neither_is_sent_again(tmp_path, monkeypatch):
    """A delivered subset, then a refusal over the next files, then the owner restores the first file: the whole
    remainder sends only what neither earlier apply wrote, so the restored file keeps the owner's bytes."""
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, room=5)
    target = Path(ctx.workspace_root)
    subset = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=["edited.txt"])
    assert json.loads(subset.text)["status"] == "partially_applied", subset.text
    engine.room = 1
    refused = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=["created.txt", "later/last.txt"])
    assert "INTEGRATE_DELEGATED_APPLY_REFUSED" in refused.text, refused.text
    (target / "edited.txt").write_bytes(OLD3[0])
    custody._CUSTODY.clear()  # what the next call reads is the saved log
    assert custody.replay(custody.custody_root(ctx))[entry.run_id].patch_applied_paths == ["created.txt", "edited.txt"]
    finish_after_room(ctx, entry, engine)
    assert (target / "edited.txt").read_bytes() == OLD3[0]


def test_a_folder_entry_above_a_refused_write_stays_unsent_and_the_rest_applies(tmp_path, monkeypatch):
    """The engine applies a selected folder entry with everything under it, so a folder entry above a file an earlier
    apply delivered is kept and named, never sent; the whole result's apply sends the rest and says what it kept."""
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, files=FOLDER, room=1, folder="later")
    refused = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=["later/a.txt", "later/b.txt"])
    assert "INTEGRATE_DELEGATED_APPLY_REFUSED" in refused.text, refused.text
    engine.room = 5
    whole = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    answer = json.loads(whole.text)
    assert answer["status"] == "partially_applied", whole.text
    assert "Kept for comparison, never sent: later (a new folder an earlier apply may have made" in answer["note"], answer
    assert engine.apply_requests[-1]["paths"] == ["later/b.txt"]
    assert dict(engine.writes) == {"later/a.txt": 1, "later/b.txt": 1}
    for selection in ({}, {"paths": ["later"]}):  # only the folder entry remains
        rest = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, **selection)
        assert "TOOL_ARG_ERROR" in rest.text and "Kept for comparison, never sent: later" in rest.text, rest.text
        assert "reject discards what remains" in rest.text
    assert len(engine.apply_requests) == 2


NOTES = (b"the owner's notes\n", 0o644)
# The run replaced the file box/notes with a folder holding a.txt and changed box's mode; two independent files beside.
EXCHANGE = [("box", ("dir", 0o755), ("dir", 0o700)), ("box/notes", NOTES, ("dir", 0o755)),
            ("box/notes/a.txt", None, (b"a\n", 0o644)), ("created.txt", None, CREATED), ("later/last.txt", None, LAST)]


@pytest.mark.parametrize("typed", [True, False])
def test_a_half_made_exchange_stays_for_comparison_and_the_rest_applies(tmp_path, monkeypatch, typed):
    """An apply removed the file box/notes, then could not make the folder in its place: for want of room the engine
    names that path, after a permission error it names none. That change, every change under it and the folder entry
    above it are never sent again, through a restart too, so the file the owner put back keeps the owner's bytes; every
    independent change still applies, and reject restores nothing that apply left."""
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, files=EXCHANGE, room=5)
    drive, target = custody.custody_root(ctx), Path(ctx.workspace_root)
    engine.half, engine.half_typed = "box/notes", typed
    refused = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=["box/notes", "created.txt"])
    assert "INTEGRATE_DELEGATED_APPLY_REFUSED" in refused.text and "box/notes changed but incomplete" in refused.text
    assert ("The engine named no stop" in refused.text) is not typed, refused.text
    assert not (target / "box/notes").exists() and (target / "created.txt").read_bytes() == CREATED[0]
    assert refused.meta["target_files_changed"] is True and len(effects(refused)) == 1
    (target / "box/notes").write_bytes(NOTES[0])  # the owner put the original back
    custody._CUSTODY.clear()  # a restart keeps only the saved log
    assert custody.replay(drive)[entry.run_id].patch_delivery["uncertain"] == ["box/notes"]
    engine.half = ""
    for selection in (["box/notes"], ["box/notes/a.txt"], ["box"]):
        kept = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=selection)
        assert "TOOL_ARG_ERROR" in kept.text and "Kept for comparison, never sent" in kept.text, kept.text
    whole = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    answer = json.loads(whole.text)
    assert answer["status"] == "partially_applied" and engine.apply_requests[-1]["paths"] == ["later/last.txt"], whole.text
    for named in ("box/notes (an earlier apply may have left it", "box/notes/a.txt (it lies under", "box (a folder entry"):
        assert named in answer["note"], answer
    assert (target / "box/notes").read_bytes() == NOTES[0] and (target / "later/last.txt").read_bytes() == LAST[0]
    assert dict(engine.writes) == {"created.txt": 1, "later/last.txt": 1} and len(engine.apply_requests) == 2
    rejected = json.loads(call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="reject").text)
    assert rejected["status"] == "rejected" and "may have left box/notes changed but incomplete" in rejected["note"]
    assert (target / "box/notes").read_bytes() == NOTES[0]


def test_a_stop_before_any_write_or_at_a_staged_file_holds_nothing_back(tmp_path, monkeypatch):
    """A refusal that changed nothing, and one that stopped while writing a file's bytes (staged beside it, renamed into
    place), left no path half made: after the cause is gone the next apply sends every owed change, the exchange of a
    folder and a file it never reached included, and the copy completes with each change written once."""
    files = [("box/notes", NOTES, ("dir", 0o755)), ("box/notes/a.txt", None, (b"a\n", 0o644)), *PARTIAL]
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, files=files, room=0)
    target = Path(ctx.workspace_root)
    nothing = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "INTEGRATE_DELEGATED_APPLY_REFUSED" in nothing.text and not effects(nothing), nothing.text
    engine.room = 1
    one = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)  # writes edited.txt, stops writing created.txt
    assert "INTEGRATE_DELEGATED_APPLY_REFUSED" in one.text and "changed but incomplete" not in one.text, one.text
    engine.room = 9
    done = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert json.loads(done.text)["status"] == "applied", done.text
    assert engine.apply_requests[-1]["paths"] == ["box/notes", "box/notes/a.txt", "created.txt", "later/last.txt"]
    assert dict(engine.writes) == {path: 1 for path, _before, _after in files}
    assert (target / "box/notes/a.txt").read_bytes() == b"a\n"


def test_a_delivered_selection_keeps_what_it_found_in_place_and_a_later_removal_stays(tmp_path, monkeypatch):
    """A selected change the target already held is delivered with no write; the owner removes that file afterwards,
    and after a restart the whole result's apply sends only the rest: the removal stays."""
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, room=5)
    drive, target = custody.custody_root(ctx), Path(ctx.workspace_root)
    (target / "created.txt").write_bytes(CREATED[0])  # already holding the run's result
    held = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=["created.txt"])
    assert json.loads(held.text)["status"] == "partially_applied" and held.meta["target_files_changed"] is False
    (target / "created.txt").unlink()  # the owner removes it
    custody._CUSTODY.clear()
    assert custody.replay(drive)[entry.run_id].patch_applied_paths == ["created.txt"]
    rest = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert json.loads(rest.text)["status"] == "applied", rest.text
    assert engine.apply_requests[-1]["paths"] == ["edited.txt", "later/last.txt"]
    assert not (target / "created.txt").exists() and dict(engine.writes) == {"edited.txt": 1, "later/last.txt": 1}


@pytest.mark.parametrize("record", ["read", "unavailable", "too_large", "other_manifest", "renamed", "short"])
def test_a_partial_refusal_keeps_what_it_found_in_place_by_the_engines_record(tmp_path, monkeypatch, record):
    """A refused apply wrote one change and found another already in place, which no answer names; the engine's own
    delivery record does. The next apply sends only what that record leaves owed, so the file found in place and
    removed since stays removed. While that record cannot be read, the run detail binds another manifest, or the
    record names a path that is no deliverable change of this manifest (a name the route's masking rewrote) or leaves
    out one this copy's answers named delivered, nothing is sent; once it reads whole, the rest applies."""
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, room=1)
    target, detail = Path(ctx.workspace_root), engine.get_run
    (target / "created.txt").write_bytes(CREATED[0])  # in place before the apply
    refused = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)  # writes edited.txt, stops at later/last.txt
    assert "first reading from the engine's delivery record" in refused.text, refused.text
    (target / "created.txt").unlink()  # the owner removes the file that apply found in place
    engine.room = 5
    if record != "read":
        if record == "other_manifest":
            def other(rid):
                found = detail(rid)
                found["workProduct"]["meta"]["manifest_sha256"] = "sha256:" + "0" * 64
                return found
            monkeypatch.setattr(engine, "get_run", other)
        else:
            engine.faults["final/delivery_state.yaml"] = record
        unread = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
        assert "INTEGRATE_DELEGATED_DELIVERY_UNREAD" in unread.text and not effects(unread), unread.text
        assert len(engine.apply_requests) == 1
        engine.faults.clear()
        monkeypatch.setattr(engine, "get_run", detail)
    final = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert json.loads(final.text)["status"] == "applied" and engine.apply_requests[-1]["paths"] == ["later/last.txt"]
    assert not (target / "created.txt").exists() and dict(engine.writes) == {"edited.txt": 1, "later/last.txt": 1}


# Ordinary file names a YAML 1.1 reader types: a boolean, a date, an integer and its value key.
TYPED = [("ON", OLD3, NEW3), ("2026-11-29", None, CREATED), ("1_000", None, LAST), ("=", None, (b"=\n", 0o644))]


def test_names_the_engines_record_writes_plain_are_read_as_those_names(tmp_path, monkeypatch):
    """The tagged producer writes such names plain in its delivery record (YAML 1.2 core schema). Read as the paths
    they name, that record settles what a refused apply found in place, so the next apply sends only the rest and the
    file the owner removed since stays removed."""
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, files=TYPED, room=1)
    target, engine.plain_record = Path(ctx.workspace_root), True
    (target / "2026-11-29").write_bytes(CREATED[0])  # in place before the apply
    refused = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)  # writes ON, stops at 1_000
    assert "first reading from the engine's delivery record" in refused.text, refused.text
    (target / "2026-11-29").unlink()  # the owner removes the file that apply found in place
    engine.room = 5
    final = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert '"status": "applied"' in final.text and engine.apply_requests[-1]["paths"] == ["1_000", "="], final.text
    assert not (target / "2026-11-29").exists() and dict(engine.writes) == {"ON": 1, "1_000": 1, "=": 1}


NAMES = ["ON", "yes", "Off", "true", "null", "123", "1.5", "1_000", "0b101", "1:20", "1_0.5", "2026-11-29",
         "2026-11-29T10:00:00Z", "<<", "=", ".inf"]
# Verbatim from the tagged producer (6.6.0), each beside what its own reader (yaml 2.9.1 ``parse``) reads as
# appliedPaths. "names": the record it writes after a partial delivery of NAMES (``markRunApplyState``:
# ``RunDeliveryState.parse``, then ``stringify``). "typed": its serializer's spelling of a null, a boolean and two
# numbers beside ON, a record its own schema refuses to write; wrongly read as text, each would name a path of NAMES.
# "tab": the record after an apply that wrote ON and found a<TAB>b.txt in place, the tab one literal byte in a plain
# scalar, which PyYAML's own scanner refuses; read as a space, it would name the other path a b.txt.
# "nel": the same after it found a<NEL>b.txt in place, the NEL one literal character inside the double quotes its
# serializer gives a C1 control (``JSON.stringify`` leaves U+0085 as it is); read as PyYAML's line break, it folds into
# a space and names a b.txt. "ls": a<LS>b.txt (U+2028), written plain; read as a break, it ends the scalar and the
# record does not parse.
PRODUCER_RECORDS = {
    "tab": ("applyState: not_applied\nappliedPaths:\n  - ON\n  - a\tb.txt\ndeliveredAt: null\nrevertAnchorId: null\n"
            "postTurnSha: null\n", ["ON", "a\tb.txt"]),
    "nel": ('applyState: not_applied\nappliedPaths:\n  - ON\n  - "a\x85b.txt"\ndeliveredAt: null\n'
            "revertAnchorId: null\npostTurnSha: null\n", ["ON", "a\x85b.txt"]),
    "ls": ("applyState: not_applied\nappliedPaths:\n  - ON\n  - a\u2028b.txt\ndeliveredAt: null\n"
           "revertAnchorId: null\npostTurnSha: null\n", ["ON", "a\u2028b.txt"]),
    "names": ('applyState: not_applied\nappliedPaths:\n  - ON\n  - yes\n  - Off\n  - "true"\n  - "null"\n  - "123"\n'
              '  - "1.5"\n  - 1_000\n  - 0b101\n  - 1:20\n  - 1_0.5\n  - 2026-11-29\n  - 2026-11-29T10:00:00Z\n  - <<\n'
              '  - =\n  - ".inf"\ndeliveredAt: null\nrevertAnchorId: null\npostTurnSha: null\n', NAMES),
    "typed": ("appliedPaths:\n  - ON\n  - null\n  - true\n  - 123\n  - 1.5\napplyState: not_applied\ndeliveredAt: null\n"
              "revertAnchorId: null\npostTurnSha: null\n", ["ON", None, True, 123, 1.5]),
}


@pytest.mark.parametrize("record", sorted(PRODUCER_RECORDS))
def test_the_engines_delivery_record_reads_as_its_producer_reads_it(record):
    """Each name the producer wrote is the path it names, quoted or plain, a tab, NEL or LS inside one included, on
    every platform. A null, a boolean or a number its serializer spells names no path, so a record holding one is no
    record, as before: whole or none."""
    from types import SimpleNamespace
    from ouroboros.delegate_directory import engine_delivered

    text, read = PRODUCER_RECORDS[record]
    digest, after = "ab" * 32, {"kind": "file", "sha256": "sha256:" + "cd" * 32, "sizeBytes": 1, "mode": 0o644}

    class Engine:
        def get_run(self, rid):  # the run detail binding this run and manifest (``_engine_detail``)
            return {"summary": {"runId": rid}, "workProduct": {"kind": "files", "meta": {"manifest_sha256": f"sha256:{digest}"}}}

        def get_run_artifact(self, rid, path):
            assert (rid, path) == ("directory-run", "final/delivery_state.yaml")
            return text

    names = [*NAMES, "a\tb.txt", "a b.txt", "a\x85b.txt", "a\u2028b.txt"]
    rows = [{"path": name, "before": None, "after": after} for name in names]
    held = SimpleNamespace(run_id="directory-run", patch_applied_paths=["ON"])
    found = engine_delivered(Engine(), held, {"engine_manifest_sha256": digest}, rows)
    assert found == (frozenset(read) if all(isinstance(name, str) for name in read) else None)


@pytest.mark.parametrize("record", [
    pytest.param("tab", marks=pytest.mark.skipif(sys.platform == "win32",
                                                 reason="a Windows file name cannot hold a tab")),
    "nel"])
def test_a_name_the_engines_record_writes_beside_a_b_txt_stays_that_name(tmp_path, monkeypatch, record):
    """A refused apply wrote ON and found a<TAB>b.txt or a<NEL>b.txt already in place, which only the engine's delivery
    record names, served as the producer wrote it ("tab", "nel" above). Read as exactly that name, never the independent
    a b.txt beside it, the record settles the next apply: it sends a b.txt alone, and the file the owner removed since
    stays removed."""
    text, named = PRODUCER_RECORDS[record]
    found = named[1]
    files = [(found, None, CREATED), ("ON", OLD3, NEW3), ("a b.txt", None, LAST)]
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, files=files, room=1)
    target = Path(ctx.workspace_root)
    (target / found).write_bytes(CREATED[0])  # in place before the apply
    refused = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)  # writes ON, stops at a b.txt
    assert "first reading from the engine's delivery record" in refused.text, refused.text
    engine.record = text
    assert engine.delivered == set(named)  # the record of exactly this delivery, in the producer's own bytes
    (target / found).unlink()  # the owner removes the file that apply found in place
    engine.room = 5
    final = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert '"status": "applied"' in final.text and engine.apply_requests[-1]["paths"] == ["a b.txt"], final.text
    assert not (target / found).exists() and (target / "a b.txt").read_bytes() == LAST[0]
    assert dict(engine.writes) == {"ON": 1, "a b.txt": 1}


def test_a_discard_without_an_answer_asks_again_under_its_key_and_a_final_answer_renews_it(tmp_path, monkeypatch):
    """The engine journals a discard under its key. Only a proven final answer renews it, once recorded: an interrupted
    command, a failed one's replay (HTTP 500 delivery_failed), a documented decision result. A lost reply, a command
    in progress or with an unsaved receipt, an engine code of its own (a 400 EACCES, then a 500 EACCES that may be its
    replay or a refusal before the journal took it) and an unparsed 200 keep the same key, as does a final answer
    whose record could not be saved. Across a restart too; the copy closes on the engine's confirmed discard."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, room=5)
    drive, emit = custody.custody_root(ctx), custody.emit
    eacces = "EACCES: permission denied, rename 'final/delivery_state.yaml.tmp'"
    answers = iter([
        (OSError("reply lost"), "same key"),
        (ClaudexorUnavailable("delivery_in_progress", "delivery with this Idempotency-Key is already in progress",
                              status_code=409), "same key"),
        (ClaudexorUnavailable("delivery_receipt_unavailable", "delivery completed but its durable receipt could not "
                              "be saved", status_code=500), "same key"),
        (ClaudexorUnavailable("delivery_interrupted", "delivery outcome is unknown after daemon restart; inspect "
                              "before retrying", status_code=409), "final for its key: another reject"),
        (ClaudexorUnavailable("EACCES", eacces, status_code=400), "same key"),
        (ClaudexorUnavailable("EACCES", eacces, status_code=500), "same key"),  # its replay or not: no proof either way
        (ClaudexorUnavailable("delivery_failed", eacces, status_code=500), "could not be saved"),
        (ClaudexorUnavailable("delivery_failed", eacces, status_code=500), "final for its key: another reject"),
        ({}, "same key"),  # an unparsed 200 is no decision result
        ({"accepted": False, "status": "rejected"}, "final for its key: another reject"),  # a documented result
    ])
    expected = []

    def decide(rid, request, *, idempotency_key):
        engine.decisions.append((request, idempotency_key))
        answer, step = next(answers, ({"accepted": True, "status": "discarded"}, ""))
        expected.append(step)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(engine, "decide_run", decide)
    for index in range(10):
        if index == 6:  # the first delivery_failed is final, but its record does not land
            monkeypatch.setattr(custody, "emit", lambda root, kind, payload, **options: (
                kind != custody.PATCH_DISCARD_REFUSED and emit(root, kind, payload, **options)))
        kept = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="reject")
        assert "INTEGRATE_DELEGATED_DISCARD_UNCONFIRMED" in kept.text and expected[-1] in kept.text, kept.text
        monkeypatch.setattr(custody, "emit", emit)
        if index == 3:
            custody._CUSTODY.clear()  # a restart keeps only the saved log
    rejected = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="reject")
    assert json.loads(rejected.text)["status"] == "rejected", rejected.text
    base, keys = engine.decisions[0][1], [key for _request, key in engine.decisions]
    assert keys == [base] * 4 + [base + ":1"] * 4 + [base + ":2"] * 2 + [base + ":3"]
    custody._CUSTODY.clear()
    closed = custody.replay(drive)[entry.run_id]
    assert closed.patch_disposed == "rejected" and closed.patch_delivery["discards"] == 3 and not engine.apply_requests


def test_an_open_intent_whose_folder_was_removed_is_not_sent_again(tmp_path, monkeypatch):
    """docs/a.txt was delivered, docs made on the way. The next apply's request (docs/b.txt, solo.txt) needed docs
    standing and was lost before the engine read it; then the owner removed docs. The acknowledged repeat sends
    nothing, since that request would make docs again, and its request and key stay recorded as they were; once the
    owner makes docs again, the repeat sends the same request under the same key."""
    import shutil

    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, files=DOCS, room=5)
    drive, target = custody.custody_root(ctx), Path(ctx.workspace_root)
    first = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=["docs/a.txt"])
    assert json.loads(first.text)["status"] == "partially_applied", first.text
    engine.lose_request = True
    lost = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "INTEGRATE_DELEGATED_APPLY_UNCONFIRMED" in lost.text and len(engine.apply_requests) == 1, lost.text
    shutil.rmtree(target / "docs")  # the owner's own undo, while that apply's outcome is unknown
    custody._CUSTODY.clear()
    open_intent = custody.replay(drive)[entry.run_id]
    request, key = open_intent.patch_delivery["request"], open_intent.patch_apply_key
    assert request["paths"] == ["docs/b.txt", "solo.txt"] and open_intent.patch_delivery["standing"] == ["docs"]
    held = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, acknowledge_ambiguous=True)
    assert "INTEGRATE_DELEGATED_APPLY_AMBIGUOUS" in held.text and "would make again docs" in held.text, held.text
    assert engine.applies == [engine.applies[0], key] and not (target / "docs").exists()
    custody._CUSTODY.clear()
    still = custody.replay(drive)[entry.run_id]
    assert still.patch_apply_pending and still.patch_apply_key == key and still.patch_delivery["request"] == request
    (target / "docs").mkdir()  # the owner makes it again
    resent = json.loads(call(ctx, "integrate_delegated_patch", run_id=entry.run_id, acknowledge_ambiguous=True).text)
    assert resent["status"] == "partially_applied" and engine.applies[-1] == key, resent
    assert engine.apply_requests[-1] == request and (target / "docs/b.txt").read_bytes() == B[0]


@pytest.mark.parametrize("selection", [None, ["edited.txt"]])
def test_an_apply_whose_receipt_was_never_saved_closes_on_the_engines_record_of_the_whole_result(
        tmp_path, monkeypatch, selection):
    """This host's apply delivered and the engine recorded the run's state, but the command's receipt was never saved:
    its key answers only that it is still in progress. An acknowledged reject closes the copy as applied when the engine
    holds nothing left and its record shows this manifest wholly applied, sending no apply and writing nothing; after a
    narrower delivery the engine still holds the rest, which it discards, and what that apply wrote stays."""
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, room=5)
    chosen = {"paths": selection} if selection else {}
    engine.receipt_lost = True
    lost = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, **chosen)
    assert "INTEGRATE_DELEGATED_APPLY_UNCONFIRMED" in lost.text and not effects(lost), lost.text
    again = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, acknowledge_ambiguous=True, **chosen)
    assert "INTEGRATE_DELEGATED_APPLY_UNCONFIRMED" in again.text and "in progress" in again.text, again.text
    rejected = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="reject", acknowledge_ambiguous=True)
    answer = json.loads(rejected.text)
    if selection is None:
        assert answer["status"] == "applied" and answer["engine_receipt"]["source"] == "engine_run_detail", answer
        assert "No apply was sent" in answer["note"]
    else:
        assert answer["status"] == "rejected" and "outcome is not recorded" in answer["note"], answer
    assert rejected.meta["target_files_changed"] is False and len(engine.apply_requests) == 1
    assert dict(engine.writes) == ({"edited.txt": 1} if selection else {path: 1 for path, _b, _a in PARTIAL})


def test_an_engine_that_could_not_record_the_runs_state_reports_the_writes_and_keeps_the_key(tmp_path, monkeypatch):
    """The engine journaled this apply's receipt but could not record the run's state (HTTP 500
    delivery_state_unavailable): its bounded facts reach the effect signal as that attempt's writes, custody records
    nothing from the cut list and the intent stays open; the same selection, acknowledged, gets the journaled receipt
    and records it, nothing written twice."""
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, room=5)
    drive, selection = custody.custody_root(ctx), ["edited.txt", "created.txt"]
    engine.state_unrecorded = True
    first = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=selection)
    assert "INTEGRATE_DELEGATED_APPLY_UNCONFIRMED" in first.text and "delivery_state_unavailable" in first.text, first.text
    assert first.meta["target_files_changed"] is True and first.meta["files_attempted"] == 1
    assert first.meta["files_changed"] is None and len(effects(first)) == 1
    custody._CUSTODY.clear()
    current = custody.replay(drive)[entry.run_id]
    assert current.patch_apply_pending and current.patch_applied_paths == []
    assert "INTEGRATE_DELEGATED_APPLY_AMBIGUOUS" in call(ctx, "integrate_delegated_patch", run_id=entry.run_id).text
    answered = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=selection, acknowledge_ambiguous=True)
    assert json.loads(answered.text)["status"] == "partially_applied", answered.text
    assert answered.meta["files_attempted"] == 2 and answered.meta["files_changed"] is None
    assert custody.replay(drive)[entry.run_id].patch_applied_paths == ["created.txt", "edited.txt"]
    assert len(engine.apply_requests) == 1 and dict(engine.writes) == {"edited.txt": 1, "created.txt": 1}


def test_an_open_intent_is_resent_as_recorded_whatever_the_engine_record_reads_now(tmp_path, monkeypatch):
    """An apply after a partial refusal read the engine's delivery record to choose what it sends; its reply was lost
    after the engine delivered it. The acknowledged repeat, after a restart, resends the recorded request under its key
    without reading that record again (it would now name more), so the engine answers from its journal."""
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, room=1)
    assert "INTEGRATE_DELEGATED_APPLY_REFUSED" in call(ctx, "integrate_delegated_patch", run_id=entry.run_id).text
    engine.room, engine.lose_reply = 5, True
    lost = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "INTEGRATE_DELEGATED_APPLY_UNCONFIRMED" in lost.text, lost.text
    reads = engine.requests.count("final/delivery_state.yaml")
    custody._CUSTODY.clear()
    final = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, acknowledge_ambiguous=True)
    assert json.loads(final.text)["status"] == "applied", final.text
    assert engine.requests.count("final/delivery_state.yaml") == reads == 1
    first, sent, resent = engine.applies
    assert resent == sent != first and engine.apply_requests[-1]["paths"] == ["created.txt", "later/last.txt"]


A, B, SOLO = (b"a\n", 0o644), (b"b\n", 0o644), (b"independent\n", 0o644)
DOCS = [("docs", None, ("dir", 0o755)), ("docs/a.txt", None, A), ("docs/b.txt", None, B), ("solo.txt", None, SOLO)]


def test_a_folder_an_earlier_apply_delivered_and_the_owner_removed_is_never_made_again(tmp_path, monkeypatch):
    """docs/a.txt was delivered, its new folder docs made on the way; the owner removed docs by hand. The whole
    result's apply sends the independent file and holds docs/b.txt, whose writing would make docs again, naming it
    for comparison; once the owner makes docs again, the next apply delivers docs/b.txt into it."""
    import shutil

    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, files=DOCS, room=5)
    target = Path(ctx.workspace_root)
    first = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=["docs/a.txt"])
    assert json.loads(first.text)["status"] == "partially_applied" and (target / "docs/a.txt").exists(), first.text
    shutil.rmtree(target / "docs")  # the owner's own undo
    held = json.loads(call(ctx, "integrate_delegated_patch", run_id=entry.run_id).text)
    assert held["status"] == "partially_applied" and engine.apply_requests[-1]["paths"] == ["solo.txt"], held
    assert "docs/b.txt (a folder above it that an earlier apply delivered or may have made is missing now" in held["note"]
    assert not (target / "docs").exists() and (target / "solo.txt").read_bytes() == SOLO[0]
    (target / "docs").mkdir()  # the owner makes it again
    again = json.loads(call(ctx, "integrate_delegated_patch", run_id=entry.run_id).text)
    assert again["status"] == "partially_applied" and engine.apply_requests[-1]["paths"] == ["docs/b.txt"], again
    assert (target / "docs/b.txt").read_bytes() == B[0] and not (target / "docs/a.txt").exists()
    assert dict(engine.writes) == {"docs/a.txt": 1, "solo.txt": 1, "docs/b.txt": 1}


# The run turned the file box into a folder holding child, made photos holding a.jpg, wrote docs/new.txt into a folder
# that stood unchanged, and solo.txt beside them.
SIBLINGS = [("box", NOTES, ("dir", 0o755)), ("box/child", None, A), ("docs", ("dir", 0o755), ("dir", 0o755)),
            ("docs/new.txt", None, B), ("photos", None, ("dir", 0o755)), ("photos/a.jpg", None, CREATED),
            ("solo.txt", None, SOLO)]


def test_a_change_under_a_folder_that_replaced_a_file_never_stops_its_independent_neighbours(tmp_path, monkeypatch):
    """A first apply turned the file box into a folder and made photos, then ran out of room at box/child. The engine
    checks a request on a copy of the original, where box is still that file, so box/child sent without box refuses
    the whole request, and box sent again would select every path under it. The whole result's apply holds box/child
    for comparison and sends every independent change: into the folder that stood unchanged (docs), into the folder the
    first apply made and that still stands (photos), and beside them (solo.txt). Once only box/child is left, nothing
    is sent, with or without its folder named."""
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, files=SIBLINGS, room=2)
    target = Path(ctx.workspace_root)
    refused = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=["box", "photos"])
    assert "INTEGRATE_DELEGATED_APPLY_REFUSED" in refused.text and (target / "box").is_dir(), refused.text
    engine.room = 9
    whole = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert '"status": "partially_applied"' in whole.text, whole.text
    assert engine.apply_requests[-1]["paths"] == ["docs/new.txt", "photos/a.jpg", "solo.txt"]
    note = json.loads(whole.text)["note"]
    assert "Kept for comparison, never sent: box/child (a folder above it replaced a file or link" in note, note
    for selection in ({}, {"paths": ["box"]}):
        rest = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, **selection)
        assert "TOOL_ARG_ERROR" in rest.text and "Kept for comparison, never sent: box/child" in rest.text, rest.text
    assert len(engine.apply_requests) == 2 and not (target / "box/child").exists()
    assert (target / "photos/a.jpg").read_bytes() == CREATED[0] and (target / "solo.txt").read_bytes() == SOLO[0]
    assert dict(engine.writes) == {"box": 1, "photos": 1, "docs/new.txt": 1, "photos/a.jpg": 1, "solo.txt": 1}


# The run made the link album of the original a folder holding a.jpg, inside media, whose mode it changed; it wrote
# media/notes.txt beside album, and edited.txt and report.txt at the top.
LINKED = [("edited.txt", OLD3, NEW3), ("media", ("dir", 0o755), ("dir", 0o700)),
          ("media/album", ("link", "old-album"), ("dir", 0o755)), ("media/album/a.jpg", None, CREATED),
          ("media/notes.txt", None, B), ("report.txt", None, SOLO)]


def test_a_repeat_after_a_refused_apply_holds_a_link_the_run_made_a_folder_and_sends_the_rest(tmp_path, monkeypatch):
    """The first apply sends the whole result as asked. The owner had removed the link from the folder, so the engine
    reads the target, but its check on a copy of the original still holds media/album and reads no path through it:
    it refuses that request whole and writes nothing. The repeat, after that recorded refusal, holds the link's branch
    for comparison, media/album/a.jpg with media/album and media, selectors that would send it again, and the
    independent files go, inside media and beside it; once only the branch is left, nothing is sent."""
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, files=LINKED, room=9)
    target = Path(ctx.workspace_root)
    engine.links.clear()  # the owner removed the link from the folder; the engine's copy of the original keeps it
    first = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "INTEGRATE_DELEGATED_APPLY_REFUSED" in first.text and not engine.writes, first.text
    assert engine.apply_requests == [{"target": {"kind": "original_project"}, "mode": "apply"}]  # as asked
    second = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert '"status": "partially_applied"' in second.text, second.text
    assert engine.apply_requests[-1]["paths"] == ["edited.txt", "media/notes.txt", "report.txt"]
    note = json.loads(second.text)["note"]
    assert ("Kept for comparison, never sent: media/album/a.jpg (a folder above it replaced a link" in note
            and "; media, media/album (a folder entry the engine applies with everything under it" in note), note
    rest = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "TOOL_ARG_ERROR" in rest.text and "never sent: media/album/a.jpg (" in rest.text, rest.text
    assert len(engine.apply_requests) == 2 and not (target / "media/album").exists()
    assert (target / "report.txt").read_bytes() == SOLO[0] and (target / "media/notes.txt").read_bytes() == B[0]
    assert dict(engine.writes) == {"edited.txt": 1, "media/notes.txt": 1, "report.txt": 1}


@pytest.mark.parametrize("removed", [False, True])
def test_a_new_folder_made_before_its_mode_failed_is_held_and_never_made_again(tmp_path, monkeypatch, removed):
    """An apply made the new folder box, then could not set its mode: a permission error, so the engine names no
    stop and anything unwritten may be where it stopped. box's own entry is never sent again; the file under it goes
    into box while box stands, and the independent file goes either way; once the owner removed box, the file under
    it is held too and box is never made again."""
    import shutil

    files = [("box", None, ("dir", 0o700)), ("box/x.txt", None, (b"x\n", 0o644)), ("solo.txt", None, SOLO)]
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, files=files, room=5)
    target = Path(ctx.workspace_root)
    engine.chmod_fails = "box"
    refused = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "INTEGRATE_DELEGATED_APPLY_REFUSED" in refused.text and "The engine named no stop" in refused.text
    assert "It may have made box" in refused.text and (target / "box").is_dir(), refused.text
    engine.chmod_fails = ""
    if removed:
        shutil.rmtree(target / "box")
    answer = json.loads(call(ctx, "integrate_delegated_patch", run_id=entry.run_id).text)
    assert answer["status"] == "partially_applied" and "box (a new folder an earlier apply may have made" in answer["note"]
    assert engine.apply_requests[-1]["paths"] == (["solo.txt"] if removed else ["box/x.txt", "solo.txt"]), answer
    assert (target / "box").is_dir() is not removed and (target / "box/x.txt").exists() is not removed


def test_room_that_ran_out_making_a_parent_holds_the_file_until_that_folder_stands(tmp_path, monkeypatch):
    """The apply wrote edited.txt and ran out of room at later/last.txt before its folder later stood: whether it
    made later and the owner removed it, or never made it, 6.6.0 does not say. That file is held, named for
    comparison; once the owner makes later, the next apply delivers it."""
    files = [("edited.txt", OLD3, NEW3), ("later/last.txt", None, LAST)]
    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, files=files, room=1)
    target = Path(ctx.workspace_root)
    engine.parent_full = True
    refused = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "INTEGRATE_DELEGATED_APPLY_REFUSED" in refused.text and not (target / "later").exists(), refused.text
    engine.room = 5
    held = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "TOOL_ARG_ERROR" in held.text and "later/last.txt (a folder above it" in held.text, held.text
    assert len(engine.apply_requests) == 1
    (target / "later").mkdir()  # the owner makes the folder
    final = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert json.loads(final.text)["status"] == "applied" and (target / "later/last.txt").read_bytes() == LAST[0]
    assert dict(engine.writes) == {"edited.txt": 1, "later/last.txt": 1}


def test_a_copys_capture_states_what_it_keeps_never_a_delivery(tmp_path, monkeypatch):
    """A folder copy's capture projection names the files it keeps, how to compare them and the gaps it could not
    keep, never that the copy is not applied: a capture an earlier host saved with that note reads the same, before
    and after an apply wrote part of the copy."""
    from ouroboros.delegate_collection import capture_projection

    ctx, entry, engine = refusing_result(tmp_path, monkeypatch, room=1)
    drive = custody.custody_root(ctx)
    cap = custody.delegated_capture_dir(drive, entry.task_id, entry.run_id) / "workspace_patch.json"
    saved = json.loads(cap.read_text(encoding="utf-8"))
    assert "not applied" not in saved["note"] and "keeps only the files listed in file_outputs" in saved["note"]
    older = "The engine copy is not applied. Inspect the complete manifest and files before disposition."
    gap = {"path": "later/last.txt", "side": "after", "reason": "installation_settings", "size": 16}
    for applied in (False, True):
        if applied:
            assert "INTEGRATE_DELEGATED_APPLY_REFUSED" in call(ctx, "integrate_delegated_patch", run_id=entry.run_id).text
        for stored in ({"note": older}, {"note": older, "status": "partial", "gaps": [gap]}):
            cap.write_text(json.dumps({**saved, **stored}), encoding="utf-8")
            note = capture_projection(drive, custody.replay(drive)[entry.run_id])["note"]
            assert "The engine copy is not applied" not in note and "keeps only the files listed in file_outputs" in note
            assert "the capture's history, never this copy's delivery" in note, note
            assert ("Entries listed in gaps (1)" in note) is ("gaps" in stored)
    cap.write_text(json.dumps(saved), encoding="utf-8")  # a capture saved by this version: nothing historical to name
    assert "history" not in capture_projection(drive, custody.replay(drive)[entry.run_id])["note"]


@pytest.mark.parametrize("decision", ["apply", "reject"])
def test_stale_starter_cannot_dispose_after_host_retry(tmp_path, monkeypatch, decision):
    ctx, entry, engine = directory_result(tmp_path, monkeypatch)
    stale = copy(ctx)
    stale.task_id = entry.task_id
    result = call(stale, "integrate_delegated_patch", run_id=entry.run_id, decision=decision)
    assert "NOT_OWNED" in result.text
    assert engine.applies == engine.decisions == []


def test_successor_directory_apply_keeps_exact_target(tmp_path, monkeypatch):
    ctx, entry, engine = directory_result(tmp_path, monkeypatch)
    ctx.workspace_root = tmp_path / "another-project"
    ctx.workspace_root.mkdir()
    result = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "TARGET_MISMATCH" in result.text
    assert engine.applies == []


def captured_result(tmp_path, monkeypatch, kind, *, clean=False, prepared=None):
    from ouroboros.subagent_worktrees import provision_execution_snapshot, provision_payload_snapshot
    from ouroboros.tools.delegate_integration import capture_terminal_patch_for_drive
    from tests.test_delegated_run_isolation import _git, _seed_target
    from tests.test_delegated_skill_payload import _seed_skill

    ctx = retry_context(tmp_path, monkeypatch, chain=("retry-a", "retry-b", "retry-c"), split=True,
                        fixed_ownership_clock=True)
    data = custody.custody_root(ctx)
    if kind == "git":
        seed = tmp_path / "git-project"
        seed.mkdir()
        target = _seed_target(seed)
        if clean:
            _git(target, "config", "core.autocrlf", "false")
            (target / ".gitignore").write_bytes(b".env\n")
            _git(target, "add", "--", "tracked.txt", "staged.txt", "untracked.txt", ".gitignore")
            _git(target, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "clean dispatch")
        if prepared is not None:
            path = target / "tracked.txt"
            original = path.read_bytes()
            path.write_bytes(prepared.encode())
            _git(target, "add", "--", "tracked.txt")
            path.write_bytes(original)
            assert _git(target, "show", ":tracked.txt").stdout == prepared
        handle = provision_execution_snapshot(target_root=target, task_id="retry-a", snapshot_id="retry-snapshot")
        assert handle.clean_dispatch is clean
        authority, resource_ref = "external_workspace_root", {}
        changed_path, body = "tracked.txt", "one\ntwo\nCHILD-EDIT\n"
    else:
        target = _seed_skill(data)
        handle = provision_payload_snapshot(target_root=target, task_id="retry-a", snapshot_id="retry-snapshot")
        authority = "skill_payload"
        resource_ref = {"root": "skill_payload", "source": "external", "skill_name": "alpha",
                        "target_root": str(target.resolve()), "payload_hash": handle.payload_hash}
        changed_path, body = "notes.txt", "COMPLETE CHILD RESULT\n"
    ctx.workspace_root = target
    entry = durable_run(ctx, execution_root=handle.path, snapshot_id=handle.snapshot_id,
                        baseline_sha=handle.baseline_sha, authority_source=authority,
                        resource_ref=resource_ref, access="workspace_write")
    (Path(handle.path) / changed_path).write_text(body, encoding="utf-8", newline="\n")  # LF: the tests compare bytes
    if clean:
        (Path(handle.path) / "staged.txt").write_bytes(b"neighbour edit\n")
    block = capture_terminal_patch_for_drive(data, entry)
    assert block["status"] == "ready_with_changes", block
    if kind == "payload":
        ctx.workspace_root, ctx.workspace_mode = None, ""
    return ctx, entry, target, changed_path, body


@pytest.mark.parametrize("kind", ["git", "payload"])
@pytest.mark.parametrize("decision", ["apply", "reject"])
def test_registered_successor_materializes_or_rejects_exact_capture(tmp_path, monkeypatch, kind, decision):
    from tests.test_delegated_run_isolation import _git

    ctx, entry, target, changed_path, body = captured_result(tmp_path, monkeypatch, kind)
    before = (target / changed_path).read_text()
    result = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision=decision)
    assert result.status == "ok", result.text
    assert (target / changed_path).read_text() == (body if decision == "apply" else before)
    if kind == "git" and decision == "apply":
        assert changed_path in _git(target, "diff", "--cached", "--name-only").stdout
    if kind == "payload":
        assert not (target / ".git").exists()
    # Deliberately keep a stale in-process object after the durable disposition.
    custody._CUSTODY[entry.run_id] = entry
    repeated = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision=decision)
    assert "ALREADY_DISPOSED" in repeated.text, repeated.text
    disposed = [row for row in custody.custody_rows(custody.custody_root(ctx))
                if row["type"] == custody.PATCH_DISPOSED]
    assert len(disposed) == 1 and disposed[0]["disposed_by_task_id"] == "retry-c"


@pytest.mark.parametrize("kind", ["git", "payload"])
def test_successor_materializer_keeps_target_drift_and_reject_exit(tmp_path, monkeypatch, kind):
    ctx, entry, target, changed_path, _ = captured_result(tmp_path, monkeypatch, kind)
    (target / changed_path).write_text("OWNER'S NEWER EDIT\n")
    result = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "CONFLICT" in result.text or "DRIFT" in result.text, result.text
    assert (target / changed_path).read_text() == "OWNER'S NEWER EDIT\n"
    assert not custody.replay(custody.custody_root(ctx))[entry.run_id].patch_disposed
    rejected = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="reject")
    assert rejected.status == "ok", rejected.text


@pytest.mark.parametrize("pin", ["readable", "unreadable", "manifest_unreadable"])
def test_unreceipted_ready_git_capture_is_published_never_captured_over(tmp_path, monkeypatch, pin):
    from ouroboros.delegate_custody_current import run
    from ouroboros.subagent_worktrees import provision_execution_snapshot
    from ouroboros.tools.delegate_integration import capture_terminal_patch_for_drive
    from tests.test_delegated_run_isolation import _seed_target

    ctx = retry_context(tmp_path, monkeypatch, chain=("retry-a", "retry-b", "retry-c"), split=True,
                        fixed_ownership_clock=True)
    data = custody.custody_root(ctx)
    (tmp_path / "git-project").mkdir()
    target = _seed_target(tmp_path / "git-project")
    handle = provision_execution_snapshot(target_root=target, task_id="retry-a", snapshot_id="retry-snapshot")
    ctx.workspace_root = target
    entry = durable_run(ctx, execution_root=handle.path, snapshot_id=handle.snapshot_id, baseline_sha=handle.baseline_sha,
                        authority_source="external_workspace_root", resource_ref={}, access="workspace_write")
    (Path(handle.path) / "tracked.txt").write_text("one\ntwo\nCHILD-EDIT\n", encoding="utf-8")
    emit = custody.emit
    with monkeypatch.context() as unavailable:  # the capture's own receipt row does not land
        unavailable.setattr(custody, "emit", lambda root, event, row, **kw:
                            event != custody.PATCH_CAPTURED and emit(root, event, row, **kw))
        first = capture_terminal_patch_for_drive(data, entry)
    assert (first["status"], first["retry"]) == ("failed", "transient"), first
    manifest, patch = Path(first["manifest_artifact"]), Path(first["patch_artifact"])
    declared = manifest.read_bytes(), patch.read_bytes()
    custody._CUSTODY.clear()
    with monkeypatch.context() as reopened:
        reopened.setattr("ouroboros.tools.delegate_integration._write_result_commit_artifacts",
                         lambda *_a, **_k: pytest.fail("a later capture wrote over bytes already shown"))
        if pin == "unreadable":
            reopened.setattr("ouroboros.subagent_worktrees.find_execution_snapshot",
                             lambda *_a, **_k: (_ for _ in ()).throw(OSError("snapshot record unavailable")))
        if pin == "manifest_unreadable":  # the saved manifest exists, but this read of it fails
            read = Path.read_bytes
            reopened.setattr(Path, "read_bytes", lambda self: (_ for _ in ()).throw(OSError("read failed"))
                             if self == manifest else read(self))
        second = capture_terminal_patch_for_drive(data, run(data, entry.run_id))
    assert (manifest.read_bytes(), patch.read_bytes()) == declared
    rows = [row for row in custody.custody_rows(data) if row["type"] == custody.PATCH_CAPTURED]
    if pin == "readable":
        assert second["status"] == "ready_with_changes" and second["sha256"] == first["sha256"], second
        receipt, = rows
        assert receipt["manifest_sha256"] == hashlib.sha256(declared[0]).hexdigest()
        assert run(data, entry.run_id).patch_manifest_sha == receipt["manifest_sha256"]
    elif pin == "unreadable":
        assert (second["status"], second["retry"]) == ("failed", "transient"), second
        assert "neither published nor captured over" in second["note"] and not rows
        assert second["patch_read"] and second["manifest_read"]  # the kept files stay readable
    else:
        assert (second["status"], second["retry"]) == ("failed", "transient"), second
        assert "nothing is captured over it" in second["note"] and not rows


@pytest.mark.parametrize("case", ["older_prepared", "older_unprepared", "modern_unpinned", "record_unreadable"])
def test_declared_capture_proof_accepts_an_older_copy_only_from_its_own_prepared_result(tmp_path, monkeypatch, case):
    from ouroboros import delegate_capture_job as job
    from ouroboros.tools.delegate_integration import _declared_capture_gap

    capture = tmp_path / "capture"
    capture.mkdir()
    (capture / "workspace.patch").write_bytes(b"--- a/r.txt\n+++ b/r.txt\n@@ -1 +1 @@\n-old\n+new\n")
    manifest = {"status": "ready_with_changes", "patch_size": 44,  # an older capture names no result commit
                "sha256": hashlib.sha256((capture / "workspace.patch").read_bytes()).hexdigest()}
    raw = json.dumps(manifest).encode("utf-8")
    entry = custody.RunCustody(run_id="older-run", task_id="t", route_id="r", model="m", snapshot_id="older-copy",
                               execution_root=str(tmp_path / "copy"), baseline_sha="b" * 40)
    if case != "older_unprepared":  # this run's own bound child result names exactly these manifest bytes
        entry.capture_job = {"state": "ready", "binding": job.identity(entry),
                             "manifest_sha256": hashlib.sha256(raw).hexdigest()}

    def record(_snapshot_id):
        if case == "record_unreadable":
            raise OSError("snapshot record unavailable")
        return {} if case == "modern_unpinned" else {"file_baseline": {}}

    monkeypatch.setattr("ouroboros.subagent_worktrees.find_execution_snapshot", record)
    gap, retry = _declared_capture_gap(entry, capture, raw, manifest)
    if case == "older_prepared":
        assert (gap, retry) == ("", "")
    else:  # no older-copy record, no own prepared result, or an unreadable record: no publication
        assert gap and retry == ("transient" if case == "record_unreadable" else ""), (gap, retry)


def test_git_apply_keeps_its_typed_effect_when_native_and_verdict_file_writes_fail(tmp_path, monkeypatch):
    from ouroboros.delegate_custody_current import run
    from ouroboros.tools import subagent_integration as integration

    ctx, entry, target, changed_path, expected = captured_result(tmp_path, monkeypatch, "git")
    receipts, unavailable, applies, apply = [], [True], [], integration._locked_apply

    def native(_root, current, outcome):  # this test's own synthetic native receipt write
        if unavailable[0]:
            raise OSError("native journal unavailable")
        receipts.append((current.patch_apply_key, outcome["proc"].returncode, outcome["unindexed"]))

    monkeypatch.setattr("ouroboros.headless.record_native_capture_effect", native)
    monkeypatch.setattr(integration, "_locked_apply", lambda *a, **kw: applies.append(a[1]) or apply(*a, **kw))
    monkeypatch.setattr("ouroboros.tools.patch_verdict.task_artifact_dir_path",
                        lambda *_a, **_k: (_ for _ in ()).throw(OSError("artifact folder unavailable")))
    monkeypatch.setattr("ouroboros.tools.subagent_integration_delegated.recovery_path_apply_refusal",
                        lambda *_: pytest.fail("a patch without recovery rows entered the recovery check"))
    first = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, reason="apply")
    assert (first.status, first.code) == ("blocked", "INTEGRATION_BLOCKED") and (target / changed_path).read_text() == expected, first.text
    facts = {key: first.meta[key] for key in ("target_files_changed", "files_changed", "unindexed",
                                              "disposition_recorded", "native_capture_effect")}
    assert facts == {"target_files_changed": True, "files_changed": 1, "unindexed": [], "disposition_recorded": False,
                     "native_capture_effect": "unknown"}, first.meta
    assert Path(first.meta["target_root"]).resolve() == target.resolve()
    assert "records this apply without changing a file" in first.text, first.text
    key = run(custody.custody_root(ctx), entry.run_id).patch_apply_key

    for healthy in (False, True):  # a repeated native failure keeps the intent; a later write only appends
        custody._CUSTODY.clear()
        unavailable[0] = not healthy
        again = call(copy(ctx), "integrate_delegated_patch", run_id=entry.run_id)
        assert again.meta.get("target_files_changed") is not True and "ALREADY_DISPOSED" not in again.text, again.text
        assert len(applies) == 1 and (target / changed_path).read_text() == expected
        current = run(custody.custody_root(ctx), entry.run_id)
        assert (again.status == "ok") == healthy and current.patch_apply_key == key, again.text
        assert (current.patch_disposed, current.patch_apply_pending) == (("applied", False) if healthy else ("", True))
    assert receipts == [(key, 0, [])]
    rows = [row for row in custody.custody_rows(custody.custody_root(ctx)) if row["type"] == custody.PATCH_DISPOSED]
    assert len(rows) == 1 and rows[0]["reason"] == "apply"


@pytest.mark.parametrize("refresh", ["native_owner", "owner_read"])
def test_git_effect_survives_a_failed_refresh_after_its_unwritten_disposition(tmp_path, monkeypatch, refresh):
    from contextlib import contextmanager as owned
    from ouroboros.delegate_custody_current import run
    from ouroboros.loop_tool_execution import _typed_result_metadata
    from ouroboros.outcomes import reviewable_effect_projection
    from ouroboros.tools import subagent_integration as integration
    from tests.test_delegated_run_isolation import _git

    ctx, entry, target, changed_path, expected = captured_result(tmp_path, monkeypatch, "git")
    drive, rid, index = custody.custody_root(ctx), entry.run_id, target / ".git" / "index"
    apply, emit, applied = integration._locked_apply, custody.emit, []
    monkeypatch.setattr(integration, "_locked_apply", lambda *a, **kw: applied.append(a[1]) or apply(*a, **kw))
    with monkeypatch.context() as down:  # the custody store refuses the disposition, then the refresh fails
        down.setattr(custody, "emit", lambda root, event, row, **kw: event != custody.PATCH_DISPOSED
                     and emit(root, event, row, **kw))
        unavailable = lambda *_a, **_k: (_ for _ in ()).throw(OSError("task result store unavailable"))
        if refresh == "native_owner":  # this run's copy is a registered native write root
            def native_owner(*_a):
                yield {"id": entry.task_id}

            down.setattr("ouroboros.headless.native_capture_custody", owned(native_owner))
            down.setattr("ouroboros.headless.refresh_native_capture", unavailable)
        else:
            down.setattr(integration, "load_task_result", unavailable)
        first = call(ctx, "integrate_delegated_patch", run_id=rid, reason="apply")
    assert (first.status, first.code) == ("blocked", "INTEGRATION_BLOCKED"), first.text
    assert "INTEGRATE_DISPOSITION_UNWRITTEN" in first.text and "records this apply without changing a file" in first.text
    assert ((f"Native capture publication is still owed: task {entry.task_id}'s capture was not refreshed"
             if refresh == "native_owner" else f"Whether task {entry.task_id}'s native capture needs a refresh is unknown")
            in first.text), first.text
    assert "task result store unavailable" in first.text, first.text
    facts = {key: first.meta[key] for key in ("target_files_changed", "files_changed", "unindexed", "disposition_recorded")}
    assert facts == {"target_files_changed": True, "files_changed": 1, "unindexed": [], "disposition_recorded": False}
    typed = _typed_result_metadata("integrate_delegated_patch", first.text, True, first)
    assert len(reviewable_effect_projection({"tool_calls": [{"tool": "integrate_delegated_patch", "is_error": True,
                                                             "result": first.text, **typed}]}, observed_only=True)) == 1
    assert (target / changed_path).read_text() == expected and _git(target, "show", f":{changed_path}").stdout == expected
    before = hashlib.sha256(index.read_bytes()).hexdigest()
    custody._CUSTODY.clear()  # the store recovers; an ordinary retry records the apply once, changing no file
    second = call(copy(ctx), "integrate_delegated_patch", run_id=rid)
    assert second.status == "ok" and second.meta["target_files_changed"] is False, second.text
    assert len(applied) == 1 and hashlib.sha256(index.read_bytes()).hexdigest() == before
    receipt, = [row for row in custody.custody_rows(drive) if row["type"] == custody.PATCH_DISPOSED]
    assert receipt["reason"] == "apply" and run(drive, rid).patch_disposed == "applied"


def legacy_result(tmp_path, monkeypatch, exclusions=(), *, raw_projection=None):
    """A copy recorded before result commits, with a copied file input, whose capture row did not land."""
    from ouroboros.subagent_worktrees import _update_record, provision_execution_snapshot
    from ouroboros.tools.delegate_integration import capture_terminal_patch_for_drive
    from ouroboros.workspace_file_outputs import _side
    from tests.test_delegated_run_isolation import _git, _seed_target

    ctx = retry_context(tmp_path, monkeypatch, chain=("retry-a", "retry-b", "retry-c"), split=True,
                        fixed_ownership_clock=True)
    data = custody.custody_root(ctx)
    (tmp_path / "git-project").mkdir()
    target = _seed_target(tmp_path / "git-project")
    if raw_projection:
        _git(target, "config", "core.autocrlf", "false")
        (target / "phantom.txt").write_bytes(b"same raw bytes\r\n")
        _git(target, "add", "--", "phantom.txt")
        _git(target, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "raw CR blob")
    handle = provision_execution_snapshot(target_root=target, task_id="retry-a", snapshot_id="retry-snapshot")
    copy_root = Path(handle.path)
    for root in (target, copy_root):  # an input copied beside Git, as such copies received it
        (root / "input.dat").write_bytes(b"input before\n")
    _update_record(handle.path, lambda row: {**row, "file_baseline": {"input.dat": _side(copy_root / "input.dat")}},
                   op="test")
    ctx.workspace_root = target
    entry = durable_run(ctx, execution_root=handle.path, snapshot_id=handle.snapshot_id, baseline_sha=handle.baseline_sha,
                        authority_source="external_workspace_root", resource_ref={}, access="workspace_write")
    (copy_root / "tracked.txt").write_text("one\ntwo\nCHILD-EDIT\n", encoding="utf-8")
    (copy_root / "input.dat").write_bytes(b"input after\n")
    if raw_projection:
        import os

        (target / ".git" / "info" / "attributes").write_bytes(b"phantom.txt text eol=lf\n")
        phantom = copy_root / "phantom.txt"
        assert phantom.read_bytes() == b"same raw bytes\r\n"
        stat = phantom.stat()
        os.utime(phantom, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**10))
    for kind in exclusions:  # inert files the current writer excludes by policy
        if kind == "evidence":
            evidence = copy_root / ".review-evidence"
            evidence.mkdir(parents=True, exist_ok=True)
            (evidence / "probe-evidence.txt").write_bytes(b"inert evidence\n")
        elif kind == "lockfile":
            (copy_root / "package-lock.json").write_bytes(b'{"name": "demo", "lockfileVersion": 3}\n')
        elif kind == "backslash":
            (copy_root / r"a\b").write_bytes(b"literal\x00file")
    emit = custody.emit
    with monkeypatch.context() as unavailable:  # the capture saves its files; its receipt row does not land
        if raw_projection == "old":  # Model the old writer independently: no raw-proof filter, no marker.
            unavailable.setattr("ouroboros.workspace_patch_capture.raw_unchanged_paths", lambda *_, **_kw: set())
        unavailable.setattr(custody, "emit", lambda root, event, row, **kw:
                            event != custody.PATCH_CAPTURED and emit(root, event, row, **kw))
        first = capture_terminal_patch_for_drive(data, entry)
    assert (first["status"], first["retry"]) == ("failed", "transient"), first
    manifest_path = Path(first["manifest_artifact"])
    manifest = json.loads(manifest_path.read_bytes())
    if raw_projection == "old":
        manifest.pop("raw_capture_version", None)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert "result_commit" not in manifest and [row["path"] for row in manifest["file_output_changes"]] == ["input.dat"]
    custody._CUSTODY.clear()
    return ctx, entry, target, copy_root, Path(first["manifest_artifact"]).parent


@pytest.mark.parametrize("projection", ["old", "new", "changed-old"])
def test_unreceipted_legacy_capture_replays_its_raw_projection(tmp_path, monkeypatch, projection):
    from ouroboros.tools.delegate_integration import capture_terminal_patch_for_drive
    from tests.test_delegated_run_isolation import _git

    old = projection != "new"
    ctx, entry, _target, clone, cap_dir = legacy_result(tmp_path, monkeypatch, raw_projection="old" if old else "new")
    saved = {path: path.read_bytes() for path in cap_dir.iterdir() if path.is_file()}
    manifest = json.loads(saved[cap_dir / "workspace_patch.json"])
    patch = saved[cap_dir / "workspace.patch"]
    plain = _git(clone, "--no-optional-locks", "diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color",
                 entry.baseline_sha, "--", "phantom.txt", "tracked.txt").stdout
    assert "tracked.txt" in manifest["tracked_changed"] and b"CHILD-EDIT" in patch
    assert ("phantom.txt" in manifest["tracked_changed"]) is old
    assert (b"diff --git a/phantom.txt" in patch) is old and "a/phantom.txt" in plain
    assert manifest.get("raw_capture_version") == (None if old else 1)
    if projection == "changed-old":
        (clone / "phantom.txt").write_bytes(b"genuinely different\r\n")
    drive = custody.custody_root(ctx)
    observed = capture_terminal_patch_for_drive(drive, entry)
    receipts = [row for row in custody.custody_rows(drive) if row["type"] == custody.PATCH_CAPTURED]
    if projection == "changed-old":
        assert observed["status"] == "failed" and "does not yield these bytes" in observed["note"]
        assert not receipts
    else:
        assert observed["status"] == "ready_with_changes", observed
        receipt, = receipts
        assert receipt["manifest_sha256"] == hashlib.sha256(saved[cap_dir / "workspace_patch.json"]).hexdigest()
    assert {path: path.read_bytes() for path in saved} == saved


_RULES_REFUSED = ("rules_unknown", "rules_missing", "rules_711_exclusion_changed", "rules_711_copy_changed",
                  "rules_711_path_drift_apply", "rules_711_path_drift_reject")
# 7.11's writer (rules version 3) spelled these two exclusion reasons differently.
_RULES_711_RENAMES = {
    "named evidence, see the host's retention record": "named evidence, retained separately by its host",
    "incidental lockfile: no matching changed manifest found": "incidental lockfile without sibling manifest change",
}
_LEGACY_RENAME_CASES = {
    "rules_711_evidence_apply": ("evidence",),
    "rules_711_evidence_reject": ("evidence",),
    "rules_711_lockfile_apply": ("lockfile",),
    "rules_711_lockfile_reject": ("lockfile",),
    "rules_711_path_drift_apply": ("evidence", "lockfile"),
    "rules_711_path_drift_reject": ("evidence", "lockfile"),
}


@pytest.mark.parametrize("case", ["apply", "reject", "copy_changed", "copy_gone", "member_mismatch",
                                  "diffstat_only_apply", "diffstat_only_reject", "rules_711_apply", "rules_711_reject",
                                  "rules_711_evidence_apply", "rules_711_evidence_reject",
                                  "rules_711_lockfile_apply", "rules_711_lockfile_reject",
                                  *_RULES_REFUSED])
def test_saved_legacy_capture_is_decided_only_on_its_own_copy_captured_again(tmp_path, monkeypatch, case):
    import shutil
    from ouroboros import workspace_patch_capture
    from ouroboros.delegate_custody_current import run
    from tests.test_delegated_run_isolation import _git

    ctx, entry, target, copy_root, cap_dir = legacy_result(
        tmp_path, monkeypatch, exclusions=_LEGACY_RENAME_CASES.get(case, ()))
    drive, rid = custody.custody_root(ctx), entry.run_id
    restyled: list[str] = []
    if case.startswith("diffstat_only"):  # only --stat text re-renders; the patch bytes come from another command
        stat = workspace_patch_capture._git_stdout

        def reformat(cmd, cwd, **kw):
            out = stat(cmd, cwd, **kw)
            if "--stat" in cmd:
                out = "".join(f"  {line}\n" for line in out.splitlines())
                restyled.append(out)
            return out

        monkeypatch.setattr(workspace_patch_capture, "_git_stdout", reformat)
    if case.startswith("rules_"):  # 7.11's writer stamped rules version 3 on these same fields; or another label
        manifest_path = cap_dir / "workspace_patch.json"
        manifest = json.loads(manifest_path.read_bytes())
        assert manifest["exclude_rules_version"] == 4
        manifest["exclude_rules_version"] = 2 if case == "rules_unknown" else 3
        if case == "rules_missing":
            del manifest["exclude_rules_version"]
        if case == "rules_711_exclusion_changed":  # the label matches 7.11's, but not what was held out
            manifest["untracked_excluded"] = [*manifest["untracked_excluded"], {"path": "out.log", "reason": "log file"}]
            manifest["counts"]["untracked_excluded"] += 1
        if case in _LEGACY_RENAME_CASES:  # 7.11's writer spelled these two reasons differently
            manifest["untracked_excluded"] = [
                {**row, "reason": _RULES_711_RENAMES.get(row.get("reason"), row.get("reason"))}
                for row in manifest["untracked_excluded"]]
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if case.startswith("rules_711_path_drift"):
        # the same number of excluded rows, but a different path: the refusal is about the path
        evidence = copy_root / ".review-evidence"
        (evidence / "probe-evidence.txt").rename(evidence / "probe-evidence-2.txt")
    if case in ("copy_changed", "rules_711_copy_changed"):  # the copy no longer holds what the saved bytes name
        (copy_root / "tracked.txt").write_text("one\ntwo\nANOTHER EDIT\n", encoding="utf-8")
    elif case == "copy_gone":
        shutil.rmtree(copy_root)
    elif case == "member_mismatch":  # an archive whose own record agrees, but whose member is not the named bytes
        import zipfile
        manifest_path = cap_dir / "workspace_patch.json"
        manifest = json.loads(manifest_path.read_bytes())
        record, = [row for row in manifest["file_outputs"] if str(row["name"]).endswith(".zip")]
        with zipfile.ZipFile(cap_dir / record["name"], "w") as zipped:
            zipped.writestr("input.dat", b"other bytes\n")
        record.update(size=(cap_dir / record["name"]).stat().st_size,
                      sha256=hashlib.sha256((cap_dir / record["name"]).read_bytes()).hexdigest())
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    saved = {path.name: path.read_bytes() for path in cap_dir.iterdir() if path.is_file()}
    before = {name: (target / name).read_bytes() for name in ("tracked.txt", "input.dat")}
    receipts = lambda: [row for row in custody.custody_rows(drive) if row["type"] == custody.PATCH_CAPTURED]
    first = call(ctx, "integrate_delegated_patch", run_id=rid,
                 decision="reject" if case.endswith("reject") else "apply")
    current = {name: (target / name).read_bytes() for name in before}
    if case in ("copy_changed", "copy_gone", "member_mismatch", *_RULES_REFUSED):
        refused = [first, call(copy(ctx), "integrate_delegated_patch", run_id=rid, decision="reject")]
        for result in refused:
            assert "INTEGRATE_DELEGATED_CAPTURE_FAILED" in result.text and "LOST" not in result.text, result.text
            assert {"copy_gone": "no longer present whole", "member_mismatch": "retained file result differs"}.get(
                case, "does not yield these bytes") in result.text, result.text
        assert not receipts() and not run(drive, rid).patch_disposed and current == before
    elif case.endswith("reject"):
        assert first.status == "ok" and "Rejected" in first.text, first.text
        assert run(drive, rid).patch_disposed == "rejected" and current == before
        if case in _LEGACY_RENAME_CASES:  # the proven legacy capture is recorded once, as on apply
            receipt, = receipts()
            assert receipt["manifest_sha256"] == hashlib.sha256(saved["workspace_patch.json"]).hexdigest()
    else:
        assert "INTEGRATE_DELEGATED_INSPECT_CAPTURE" in first.text and current == before, first.text
        receipt, = receipts()
        assert receipt["manifest_sha256"] == hashlib.sha256(saved["workspace_patch.json"]).hexdigest()
        second = call(copy(ctx), "integrate_delegated_patch", run_id=rid)
        assert second.status == "ok" and second.meta["target_files_changed"] is True, second.text
        assert (target / "tracked.txt").read_text() == "one\ntwo\nCHILD-EDIT\n"
        assert (target / "input.dat").read_bytes() == b"input after\n"
        assert "tracked.txt" in _git(target, "diff", "--cached", "--name-only").stdout
    if case.startswith("diffstat_only"):  # the stat-only drift was real, and it was not a reason to refuse
        assert restyled and restyled[-1] != json.loads(saved["workspace_patch.json"])["diffstat"]
    assert {name: (cap_dir / name).read_bytes() for name in saved} == saved  # advertised bytes are never replaced


@pytest.mark.skipif(os.name == "nt", reason="literal backslash is a POSIX filename")
@pytest.mark.parametrize("decision", ["apply", "reject", "corrupt"])
def test_legacy_backslash_recovery_lives_beside_published_patch(tmp_path, monkeypatch, decision):
    from ouroboros.delegate_custody_current import run
    from ouroboros.workspace_file_outputs import unapplied_file_artifacts

    ctx, entry, target, copy_root, cap_dir = legacy_result(tmp_path, monkeypatch, exclusions=("backslash",))
    [recovery] = unapplied_file_artifacts(json.loads((cap_dir / "workspace_patch.json").read_bytes()))
    blob = cap_dir / recovery["name"]
    if decision == "corrupt":
        blob.write_bytes(b"damaged bytes")
    result = call(ctx, "integrate_delegated_patch", run_id=entry.run_id,
                  decision="apply" if decision == "corrupt" else decision)
    if decision == "apply":
        assert "INTEGRATE_DELEGATED_INSPECT_CAPTURE" in result.text
        result = call(copy(ctx), "integrate_delegated_patch", run_id=entry.run_id, decision="apply")
    disposed = run(custody.custody_root(ctx), entry.run_id).patch_disposed
    assert not (target / r"a\b").exists() and not (target / "a/b").exists()
    if decision == "corrupt":
        assert "INTEGRATE_DELEGATED_CAPTURE_FAILED" in result.text and not disposed
        assert (copy_root / r"a\b").read_bytes() == b"literal\x00file"
    else:
        assert result.status == "ok" and recovery["name"] in result.text, result.text
        assert disposed == ("applied" if decision == "apply" else "rejected")
        assert blob.read_bytes() == b"literal\x00file"


def _retry_disjoint_recovery_receipt(ctx, drive, target, rid, monkeypatch):
    from ouroboros.delegate_custody_current import run
    from ouroboros.tools import subagent_integration as integration
    from ouroboros.tools import subagent_integration_delegated as delegated
    from tests._workspace_git import RECOVERY_LITERAL, recovery_target_state

    guard = delegated.recovery_path_apply_refusal
    checked = []

    def check_recovery(root, saved, paths):
        checked.append((root, [row["path"] for row in saved["untracked_excluded"]], set(paths)))
        return guard(root, saved, paths)

    def native_unavailable(*_args):
        raise OSError("native journal unavailable")

    with monkeypatch.context() as first_call:
        first_call.setattr(delegated, "recovery_path_apply_refusal", check_recovery)
        first_call.setattr("ouroboros.headless.record_native_capture_effect", native_unavailable)
        first = call(ctx, "integrate_delegated_patch", run_id=rid, reason="apply with recovery")

    assert checked == [(target, [RECOVERY_LITERAL], {"code.txt", "same/path"})]
    assert (first.status, first.code) == ("blocked", "INTEGRATION_BLOCKED"), first.text
    assert first.meta["target_files_changed"] is True and first.meta["disposition_recorded"] is False
    assert first.meta["native_capture_effect"] == "unknown"
    after_apply = recovery_target_state(target)
    custody._CUSTODY.clear()
    pending = run(drive, rid)
    assert pending.patch_apply_pending and pending.patch_apply_key and not pending.patch_disposed

    def no_fresh_apply(*_args, **_kwargs):
        pytest.fail("a receipt-only retry entered the fresh Git apply path")

    monkeypatch.setattr(delegated, "recovery_path_apply_refusal", no_fresh_apply)
    monkeypatch.setattr(integration, "_locked_apply", no_fresh_apply)
    result = call(copy(ctx), "integrate_delegated_patch", run_id=rid, reason="retry only")
    assert result.status == "ok" and result.meta["disposition_recorded"] is True, result.text
    assert recovery_target_state(target) == after_apply
    custody._CUSTODY.clear()
    settled = run(drive, rid)
    assert not settled.patch_apply_pending and settled.patch_apply_key == pending.patch_apply_key
    rows = [row for row in custody.custody_rows(drive)
            if row.get("run_id") == rid and row["type"] == custody.PATCH_DISPOSED]
    assert [(row["disposition"], row["reason"], row["apply_idempotency_key"]) for row in rows] == [
        ("applied", "apply with recovery", pending.patch_apply_key),
    ]
    return result


@pytest.mark.skipif(os.name == "nt", reason="literal backslash is a POSIX filename")
@pytest.mark.parametrize("case", [
    "exact", "disjoint", "disjoint_receipt_retry", "alias", "distinct", "hardlink", "unverifiable", "regular_parent",
    "restored_alias", "ambiguous_disjoint", "ambiguous_overlap",
])
def test_delegated_saved_recovery_path_cannot_also_be_applied(tmp_path, monkeypatch, case):
    from ouroboros.delegate_custody_current import run
    from ouroboros.subagent_worktrees import _update_record, provision_execution_snapshot
    from tests._workspace_git import (
        RECOVERY_BYTES, RECOVERY_LITERAL, RECOVERY_READER_REFUSALS, git, prepare_recovery_reader_target,
        recovery_reader_target, recovery_target_state, restore_recovery_at_git_lock, saved_recovery_capture,
    )

    receipt_retry = case == "disjoint_receipt_retry"
    if receipt_retry:
        case = "disjoint"
    code_only = case == "ambiguous_disjoint"
    ctx = retry_context(tmp_path, monkeypatch, chain=("retry-a",), fixed_ownership_clock=True)
    target, indexed = recovery_reader_target(tmp_path / "git-target", case)
    ctx.workspace_root = target
    drive = custody.custody_root(ctx)
    handle = provision_execution_snapshot(target_root=target, task_id=ctx.task_id, snapshot_id="old-copy")
    _update_record(handle.path, lambda row: {**row, "file_baseline": {}}, op="test")
    entry = durable_run(ctx, execution_root=handle.path, snapshot_id=handle.snapshot_id,
                        baseline_sha=handle.baseline_sha, authority_source="external_workspace_root",
                        resource_ref={}, access="workspace_write")
    rid = entry.run_id
    folder = custody.delegated_capture_dir(drive, entry.task_id, custody.capture_key(entry))
    _, manifest = saved_recovery_capture(
        Path(handle.path), folder, overlap=not code_only and case not in {"disjoint", "unverifiable", "regular_parent"},
        indexed=indexed, regular_parent=case == "regular_parent", code_only=code_only)
    if case == "regular_parent":
        assert manifest["untracked_excluded"][0]["path"] == r"out/a\b"
    saved_manifest = (folder / "workspace_patch.json").read_bytes()
    assert custody.record_patch_captured(
        drive, entry, status=manifest["status"], sha256=manifest["sha256"], patch_size=manifest["patch_size"],
        capture_dir=str(folder), manifest_sha256=hashlib.sha256(saved_manifest).hexdigest(),
    )
    custody._CUSTODY.clear()
    recovery = manifest["untracked_excluded"][0]["unapplied_postimage"]["name"]
    prepare_recovery_reader_target(target, indexed, case, monkeypatch)
    refusal = RECOVERY_READER_REFUSALS.get(case)
    git(target, "apply", "--check", str(folder / "workspace.patch"))
    before = recovery_target_state(target)
    if case == "exact":  # A busy first attempt has no intent to resolve. Retry this very capture below.
        def busy(_ctx, *, repo_dir):
            assert repo_dir == target
            raise TimeoutError("test Git lock held")

        def unexpected(*_args, **_kwargs):
            pytest.fail("a busy target reached recovery validation or native capture publication")

        with monkeypatch.context() as held:
            held.setattr("ouroboros.tools.git._acquire_git_lock", busy)
            held.setattr("ouroboros.tools.subagent_integration_delegated.recovery_path_apply_refusal", unexpected)
            held.setattr("ouroboros.headless.begin_native_capture_update", unexpected)
            held.setattr("ouroboros.headless.record_native_capture_effect", unexpected)
            blocked = call(ctx, "integrate_delegated_patch", run_id=rid)
        assert blocked.status != "ok" and "INTEGRATE_NOT_STARTED" in blocked.text, blocked.text
        assert "test Git lock held" in blocked.text and "Retry later" in blocked.text
        assert recovery_target_state(target) == before
        custody._CUSTODY.clear()
        # Retaining named evidence is independent of applying it.
        apply_events = (custody.PATCH_APPLY_STARTED, custody.PATCH_APPLY_RESOLVED, custody.PATCH_DISPOSED)
        assert not any(r.get("run_id") == rid and r["type"] in apply_events for r in custody.custody_rows(drive))
        row = run(drive, rid)
        assert row.patch_captured and not (row.patch_apply_pending or row.patch_disposed)
    if case == "restored_alias":
        parked = restore_recovery_at_git_lock(target, indexed, monkeypatch)
    if receipt_retry:
        result = _retry_disjoint_recovery_receipt(ctx, drive, target, rid, monkeypatch)
    else:
        result = call(ctx, "integrate_delegated_patch", run_id=rid)
    if case == "restored_alias":
        assert not parked.exists(), "the preimage was restored at the real target Git lock"
    if refusal:
        assert result.status != "ok" and refusal in result.text, result.text
        assert "workspace.patch" in result.text and "workspace_patch.json" in result.text
        assert ("injected target directory listing failure" if case == "unverifiable" else repr(indexed)) in result.text
        assert recovery_target_state(target) == before
        row = run(drive, rid)
        assert row.patch_captured and not (row.patch_apply_pending or row.patch_disposed)
        assert not any(row["run_id"] == rid and row["type"] in (custody.PATCH_APPLY_STARTED, custody.PATCH_DISPOSED)
                       for row in custody.custody_rows(drive))
        rejected = call(ctx, "integrate_delegated_patch", run_id=rid, decision="reject")
        assert rejected.status == "ok" and recovery in rejected.text, rejected.text
        assert run(drive, rid).patch_disposed == "rejected"
        assert recovery_target_state(target) == before
    else:
        assert result.status == "ok" and result.meta["target_files_changed"] is (not receipt_retry), result.text
        assert run(drive, rid).patch_disposed == "applied"
        assert git(target, "show", ":code.txt") == (target / "code.txt").read_bytes() == b"after\n"
        if code_only:
            assert git(target, "diff", "--cached", "--name-only", "-z") == b"code.txt\0"
            assert git(target, "show", f":{indexed}") == before[0][indexed]
            assert (target / "backup.bin").samefile(target / indexed)
        else:
            assert git(target, "show", ":same/path") == (target / "same/path").read_bytes() == b"portable\n"
        if not code_only and indexed == RECOVERY_LITERAL:
            assert git(target, "show", f":{RECOVERY_LITERAL}") == before[0][RECOVERY_LITERAL]
        elif not code_only:
            assert not (target / indexed).exists()
            assert indexed.encode() not in git(target, "ls-files", "-z").split(b"\0")
        assert (target / RECOVERY_LITERAL).read_bytes() == before[0][RECOVERY_LITERAL]
        if case == "regular_parent":
            assert git(target, "show", ":out") == (target / "out").read_bytes() == before[0]["out"] == b"owner file\n"

    assert (folder / "workspace_patch.json").read_bytes() == saved_manifest
    assert (folder / recovery).read_bytes() == RECOVERY_BYTES


@pytest.mark.parametrize("kind", ["clean", "recovery_only", "mixed"])
def test_wrap_up_distinguishes_legacy_recovery_files_from_a_clean_modern_capture(tmp_path, monkeypatch, kind):
    from ouroboros import owner_stop_receipt
    from ouroboros.delegate_custody_current import run
    from ouroboros.subagent_worktrees import _update_record, provision_execution_snapshot
    from ouroboros.tools.delegate_integration import capture_terminal_patch_for_drive
    from ouroboros.workspace_file_outputs import unapplied_file_artifacts
    from tests._workspace_git import seeded_repository
    from tests._wrap_up_fixtures import _capture, _client, _download, _wrap_up

    if kind != "clean" and os.name == "nt":
        pytest.skip("literal backslash is a POSIX filename")
    ctx = retry_context(tmp_path, monkeypatch, chain=("retry-a",))
    drive = custody.custody_root(ctx)
    parent = tmp_path / "git-project"
    parent.mkdir()
    target = ctx.workspace_root = seeded_repository(parent / "target", {"tracked.txt": b"one\ntwo\n"})
    handle = provision_execution_snapshot(target_root=target, task_id=ctx.task_id, snapshot_id="wrap-snapshot")
    copy_root = Path(handle.path)
    before = (target / "tracked.txt").read_bytes()
    payload = b"literal\x00file"
    if kind != "clean":
        _update_record(handle.path, lambda row: {**row, "file_baseline": {}}, op="test")
        (copy_root / r"a\b").write_bytes(payload)
    if kind == "mixed":
        (copy_root / "tracked.txt").write_bytes(b"portable edit\n")
    entry = durable_run(ctx, execution_root=handle.path, snapshot_id=handle.snapshot_id, baseline_sha=handle.baseline_sha,
                        authority_source="external_workspace_root", resource_ref={}, access="workspace_write")
    captured = capture_terminal_patch_for_drive(drive, entry)
    assert captured["status"] == ("ready_with_changes" if kind == "mixed" else "ready_no_changes"), captured
    assert run(drive, entry.run_id).patch_disposed == (custody.NO_CHANGES if kind == "clean" else "")

    _, stop = _wrap_up(drive, ctx.task_id)
    audit = _capture(drive, ctx.task_id, stop=stop)
    event = owner_stop_receipt.retained_work_fields({"delegate_terminal_reconciliation": audit})
    card = event[owner_stop_receipt.EVENT_FIELD]["text"]
    _, download = _download(_client(drive), task_id=ctx.task_id)
    assert download.status_code == 200
    document = download.text
    if kind == "clean":
        assert "no file changes" in card and "no file changes" in document and "separately for recovery" not in card
        return
    assert "no file changes" not in card and "separately for recovery only" in card
    assert ("file changes captured, not applied" in card) is (kind == "mixed")
    [row] = audit[owner_stop_receipt.FIELD]["runs"]
    block = row["patch"]["capture"]
    assert block["has_unapplied_file_outputs"] and "note" not in block
    reader = block["manifest_read"]
    assert reader["path"] in document and reader["path"] not in card
    manifest_result = call(ctx, "read_file", **reader)
    assert manifest_result.status == "ok" and "unapplied_postimage" in manifest_result.text
    manifest = Path(reader["path"])
    [blob] = unapplied_file_artifacts(json.loads(manifest.read_bytes()))
    raw = manifest.with_name(blob["name"]).read_bytes()
    assert raw == payload and hashlib.sha256(raw).hexdigest() == blob["sha256"]
    assert (target / "tracked.txt").read_bytes() == before
    assert not (target / r"a\b").exists() and not (target / "a/b").exists()


def test_legacy_exclusion_rows_tolerate_only_a_confirmed_rename_of_a_string_reason():
    """A saved exclusion label is tolerated only as one of the confirmed strings: a non-string one is
    an ordinary mismatch (never an exception), and an unknown one is not a rename either."""
    from ouroboros.workspace_patch_rules import NAMED_EVIDENCE_EXCLUSION, legacy_manifest_mismatch

    current = {"path": ".review-evidence/x", "reason": NAMED_EVIDENCE_EXCLUSION}
    fresh = {"exclude_rules_version": 4, "untracked_excluded": [current]}
    renamed = {**current, "reason": _RULES_711_RENAMES[NAMED_EVIDENCE_EXCLUSION]}
    assert legacy_manifest_mismatch(fresh, {"exclude_rules_version": 3, "untracked_excluded": [renamed]}) is False
    for label in (None, 7, [renamed["reason"]], {renamed["reason"]: True}):
        saved = {"exclude_rules_version": 3, "untracked_excluded": [{**renamed, "reason": label}]}
        assert legacy_manifest_mismatch(fresh, saved) is True, label
    assert legacy_manifest_mismatch(  # a confirmed old label is tolerated only with exactly its new spelling
        {"exclude_rules_version": 4, "untracked_excluded": [{**current, "reason": "named evidence"}]},
        {"exclude_rules_version": 3, "untracked_excluded": [renamed]}) is True
    assert legacy_manifest_mismatch(  # an unknown string label is no rename either, even with no reason at all
        {"exclude_rules_version": 4, "untracked_excluded": [{"path": "out.log"}]},
        {"exclude_rules_version": 3, "untracked_excluded": [{"path": "out.log", "reason": "log file"}]}) is True


def test_legacy_manifest_mismatch_tolerates_only_the_confirmed_rules_transition():
    """The stamped version is tolerated only inside the confirmed 3 → 4 pair: another pair stays a
    mismatch even with the very same rows, and even with the rows that pair would have tolerated."""
    from ouroboros.workspace_patch_rules import NAMED_EVIDENCE_EXCLUSION, legacy_manifest_mismatch

    current = {"path": ".review-evidence/x", "reason": NAMED_EVIDENCE_EXCLUSION}
    renamed = {**current, "reason": _RULES_711_RENAMES[NAMED_EVIDENCE_EXCLUSION]}
    assert legacy_manifest_mismatch({"exclude_rules_version": 4, "untracked_excluded": [current]},
                                    {"exclude_rules_version": 3, "untracked_excluded": [renamed]}) is False
    for (saved_version, fresh_version), saved_rows in (((3, 5), [current]), ((3, 5), [renamed]),
                                                       ((2, 4), [renamed])):
        assert legacy_manifest_mismatch({"exclude_rules_version": fresh_version, "untracked_excluded": [current]},
                                        {"exclude_rules_version": saved_version,
                                         "untracked_excluded": saved_rows}) is True, (saved_version, fresh_version)


def test_staged_postimage_reads_the_head_basis_and_only_the_touched_index_entries(tmp_path, monkeypatch):
    from ouroboros import workspace_preflight
    from ouroboros.tools.patch_staging import index_entries, staged_postimage
    from tests.test_delegated_run_isolation import _git

    repo = tmp_path / "new-repo"
    (repo / "dir").mkdir(parents=True)
    _git(repo, "init", "--quiet")
    for name in ("a.txt", "dir/b.txt", "dir/c.txt"):
        (repo / name).write_text(f"{name}\n", encoding="utf-8")
    _git(repo, "add", "--", "a.txt", "dir/b.txt", "dir/c.txt")
    assert set(index_entries(repo, ["a.txt", "dir"])) == {"a.txt"}  # a folder's name lists none of its entries
    assert set(index_entries(repo, ["dir/b.txt", "missing.txt"])) == {"dir/b.txt"}
    unborn = staged_postimage(repo, ["a.txt"])  # a new repository's branch is positively unborn
    assert len(unborn) == 64 and staged_postimage(repo, ["a.txt"]) == unborn
    _git(repo, "symbolic-ref", "HEAD", "refs/heads/another-unborn")  # still unborn, another branch
    other = staged_postimage(repo, ["a.txt"])
    assert other not in ("", unborn)  # an unborn HEAD is identified by the branch it names
    _git(repo, "update-index", "--skip-worktree", "a.txt")
    assert staged_postimage(repo, ["a.txt"]) not in ("", other)  # an index flag is part of the state
    monkeypatch.setattr(workspace_preflight, "git_head_basis", lambda _root: ("", "unknown"))
    assert staged_postimage(repo, ["a.txt"]) == ""  # an unreadable HEAD is no proof


def test_index_entries_keeps_nfd_paths_and_flags_under_precomposeunicode(tmp_path):
    import subprocess
    from ouroboros.tools.patch_staging import index_entries, stage_applied, staged_postimage

    repo = tmp_path / "nfd-repo"
    repo.mkdir()

    def git(*args: str) -> bytes:
        return subprocess.run(["git", *args], cwd=str(repo), capture_output=True, check=True).stdout

    git("init", "--quiet")
    git("config", "core.precomposeunicode", "true")
    tracked, intent = "cafe\u0301.txt", "resume\u0301.txt"
    (repo / tracked).write_text("v1\n", encoding="utf-8", newline="\n")
    git("-c", "core.precomposeunicode=false", "add", "--", tracked)
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "--quiet", "-m", "seed")
    (repo / intent).write_text("draft\n", encoding="utf-8", newline="\n")
    git("-c", "core.precomposeunicode=false", "add", "-N", "--", intent)
    raw_index = git("ls-files", "-z").split(b"\0")
    assert tracked.encode("utf-8") in raw_index and intent.encode("utf-8") in raw_index

    before = index_entries(repo, [tracked, intent])
    assert set(before) == {tracked, intent}
    assert len(before[tracked]) == 1 and before[tracked][0].startswith("100644 ")
    assert "+intent-to-add" in before[intent]

    (repo / tracked).write_text("v2\n", encoding="utf-8", newline="\n")
    assert stage_applied(repo, [tracked], before) == ("", [])
    after_plain = index_entries(repo, [tracked])
    assert set(after_plain) == {tracked} and after_plain[tracked][0] != before[tracked][0]
    assert git("cat-file", "blob", after_plain[tracked][0].split()[1]) == b"v2\n"
    post_plain = staged_postimage(repo, [tracked])
    assert len(post_plain) == 64

    git("-c", "core.precomposeunicode=false", "update-index", "--assume-unchanged", "--", tracked)
    git("-c", "core.precomposeunicode=false", "update-index", "--skip-worktree", "--", tracked)
    flagged = index_entries(repo, [tracked, intent])
    assert {"+assume-unchanged", "+skip-worktree"}.issubset(flagged[tracked])
    assert "+intent-to-add" in flagged[intent]
    post_flagged = staged_postimage(repo, [tracked])
    assert len(post_flagged) == 64 and post_flagged != post_plain

    (repo / tracked).write_text("v3\n", encoding="utf-8", newline="\n")
    assert stage_applied(repo, [tracked], flagged) == ("", [])
    after_flagged = index_entries(repo, [tracked])
    assert set(after_flagged) == {tracked} and after_flagged[tracked][0] != flagged[tracked][0]
    assert {"+assume-unchanged", "+skip-worktree"}.issubset(after_flagged[tracked])
    assert git("cat-file", "blob", after_flagged[tracked][0].split()[1]) == b"v3\n"
    post_after = staged_postimage(repo, [tracked])
    assert len(post_after) == 64 and post_after != post_flagged
    assert git("config", "--get", "core.precomposeunicode").strip() == b"true"


_RECORDED = ("unchanged", "successor", "verdict_folder_unavailable", "native_unwritten", "busy", "kept-index")
_AMBIGUOUS = ("index_drift", "head_moved", "other_apply_key", "verdict_unwritten", "postimage_unreadable")


@pytest.mark.parametrize("released", [False, True])
def test_clean_delegated_dispatch_refuses_late_split_then_retries_whole_patch(tmp_path, monkeypatch, released):
    from ouroboros.delegate_custody_current import run
    from ouroboros.subagent_worktrees import find_execution_snapshot, release_snapshot_checkout
    from tests.test_delegated_run_isolation import _git

    ctx, entry, target, path, expected = captured_result(tmp_path, monkeypatch, "git", clean=True)
    drive = custody.custody_root(ctx)
    snapshot = find_execution_snapshot(entry.snapshot_id)
    assert snapshot["clean_dispatch"] is True and snapshot["target_head"] != entry.baseline_sha
    cap_dir = custody.delegated_capture_dir(drive, entry.task_id, custody.capture_key(entry))
    original = (cap_dir / "workspace_patch.json").read_bytes()
    assert json.loads(original)["clean_dispatch"] is True
    if released:
        assert release_snapshot_checkout(entry.snapshot_id)
        assert not Path(snapshot["path"]).exists()
    chosen = "staged after dispatch\n"
    selected = target / path
    starting = selected.read_bytes()
    selected.write_bytes(chosen.encode()); _git(target, "add", "--", path); selected.write_bytes(starting)
    first = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "INTEGRATE_CONFLICT" in first.text and path in first.text, first.text
    assert selected.read_bytes() == starting and _git(target, "show", f":{path}").stdout == chosen
    assert (target / "staged.txt").read_bytes() == b"staged\n"
    assert _git(target, "show", ":staged.txt").stdout == "staged\n"
    assert (cap_dir / "workspace_patch.json").read_bytes() == original
    custody._CUSTODY.clear()
    assert not run(drive, entry.run_id).patch_disposed
    _git(target, "reset", "--quiet", "HEAD", "--", path)
    retry = call(copy(ctx), "integrate_delegated_patch", run_id=entry.run_id)
    assert retry.status == "ok", retry.text
    assert selected.read_bytes() == expected.encode() and _git(target, "show", f":{path}").stdout == expected
    assert (target / "staged.txt").read_bytes() == b"neighbour edit\n"


@pytest.mark.parametrize("state", [*_RECORDED, *_AMBIGUOUS, "unadmitted"])
def test_git_disposition_write_failure_preserves_effect_and_never_applies_twice(tmp_path, monkeypatch, state):
    from ouroboros.delegate_custody_current import run
    from ouroboros.loop_tool_execution import _typed_result_metadata
    from ouroboros.outcomes import reviewable_effect_projection
    from ouroboros.subagent_worktrees import find_execution_snapshot
    from ouroboros.tools import subagent_integration as integration
    from tests.test_delegate_retry_consumers import queue_snapshot
    from tests.test_delegated_run_isolation import _git

    prepared = "owner's separate index choice\n" if state == "kept-index" else None
    ctx, entry, target, changed_path, expected = captured_result(tmp_path, monkeypatch, "git", prepared=prepared)
    drive, rid = custody.custody_root(ctx), entry.run_id
    cap_dir = custody.delegated_capture_dir(drive, entry.task_id, custody.capture_key(entry))
    pinned = find_execution_snapshot(entry.snapshot_id)["result_ref"]
    index = target / ".git" / "index"
    if prepared:
        assert (target / changed_path).read_bytes() == b"one\ntwo\n"
        assert "clean_dispatch" not in json.loads((cap_dir / "workspace_patch.json").read_bytes())
    reason = "original apply: " + " ".join(f"kept whole {n}" for n in range(60))  # longer than a row's 600
    apply, emit, applied, attempted = integration._locked_apply, custody.emit, [], []
    monkeypatch.setattr(integration, "_locked_apply", lambda *a, **kw: applied.append(a[1]) or apply(*a, **kw))
    if state == "native_unwritten":  # the native copy's journal refuses every write of this test
        monkeypatch.setattr("ouroboros.headless.record_native_capture_effect",
                            lambda *_a, **_k: (_ for _ in ()).throw(OSError("native journal unavailable")))

    def fail(root, event, row, **kw):
        if event == custody.PATCH_DISPOSED:
            attempted.append(row)
            return False
        if state == "verdict_unwritten" and event == "delegate_run_patch_verdict":
            return False
        return emit(root, event, row, **kw)

    def effects(result, error):
        facts = _typed_result_metadata("integrate_delegated_patch", result.text, error, result)
        return reviewable_effect_projection({"tool_calls": [{"tool": "integrate_delegated_patch",
                                                "is_error": error, "result": result.text, **facts}]}, observed_only=True)

    with monkeypatch.context() as unavailable:
        unavailable.setattr(custody, "emit", fail)
        if state == "postimage_unreadable":
            unavailable.setattr("ouroboros.tools.subagent_integration_delegated.staged_postimage", lambda *_: "")
        if state == "verdict_folder_unavailable":  # the optional verdict file's folder cannot be prepared
            unavailable.setattr("ouroboros.tools.patch_verdict.task_artifact_dir_path",
                                lambda *_a, **_k: (_ for _ in ()).throw(OSError("artifact folder unavailable")))
        first = call(ctx, "integrate_delegated_patch", run_id=rid, reason=reason)
    # A proven apply whose native receipt failed withholds its disposition instead of closing it unreceipted.
    assert len(attempted) == (state != "native_unwritten") and len(applied) == 1
    # The published code is the INTEGRATE_ family's answer: only the receipt is missing,
    # and the failure must keep counting in the verification ledger (not TOOL_REPORTED_FAILURE).
    assert (first.status, first.code) == ("blocked", "INTEGRATION_BLOCKED")
    assert "INTEGRATE_DISPOSITION_UNWRITTEN" in first.text and "staging completed" in first.text
    # The transfer stays a typed effect: where, how many files and which were delivered unstaged.
    assert first.meta["target_files_changed"] is True and first.meta["disposition_recorded"] is False
    assert Path(first.meta["target_root"]).resolve() == target.resolve()
    assert (first.meta["files_changed"], first.meta["unindexed"]) == (1, [])
    assert len(effects(first, True)) == 1
    assert ("native copy's capture could not record" in first.text) == (state == "native_unwritten")
    assert (target / changed_path).read_bytes() == expected.encode()
    assert _git(target, "show", f":{changed_path}").stdout == (prepared or expected)
    if prepared:
        assert first.meta["index_preserved_count"] == 1
        assert f"Index left unchanged for {changed_path} (staged version)" in first.text
    custody._CUSTODY.clear()  # later call uses a fresh registry and reconstructs from committed custody
    pending = run(drive, rid)
    assert pending.patch_apply_pending and pending.patch_apply_key and not pending.patch_disposed
    assert pending.patch_apply_by == ctx.task_id
    has_proof = state not in {"verdict_unwritten", "postimage_unreadable"}
    assert ("records this apply without changing a file" in first.text) == has_proof, first.text
    assert ("refuses as ambiguous instead of applying again" in first.text) == (not has_proof), first.text
    assert "acknowledge_ambiguous" not in first.text
    caller = copy(ctx)
    if state == "index_drift":
        _git(target, "reset", "--quiet", "HEAD", "--", changed_path)
        assert _git(target, "show", f":{changed_path}").stdout != expected
    elif state == "head_moved":  # HEAD alone moves: same tree, same index and files
        moved = _git(target, "-c", "user.email=t@t", "-c", "user.name=t", "commit-tree", "HEAD^{tree}", "-p", "HEAD",
                     "-m", "moved").stdout.strip()
        _git(target, "update-ref", "HEAD", moved)
    elif state == "other_apply_key":  # an intent that names no author
        assert custody.record_patch_apply_started(drive, pending, target_root=str(target), apply_idempotency_key="other")
    elif state == "successor":  # the host confirms retry-d as retry-c's successor
        fields = {"root_task_id": "retry-a", "parent_task_id": "", "delegation_role": "root"}
        write_task_result(drive, "retry-c", "interrupted", reason_code="idle_timeout", supersedes_task_id="retry-b",
                          original_task_id="retry-b", timeout_retry_from="retry-b", superseded_by="retry-d",
                          retry_task_id="retry-d", **fields)
        write_task_result(drive, "retry-d", "running", supersedes_task_id="retry-c", original_task_id="retry-c",
                          timeout_retry_from="retry-c", **fields)
        caller.task_id = "retry-d"
        queue_snapshot(caller, ["retry-d"])
    elif state == "unadmitted":
        caller.task_id = "unrelated-task"
    before = hashlib.sha256(index.read_bytes()).hexdigest()
    if state == "unchanged":
        with monkeypatch.context() as unavailable:
            unavailable.setattr(custody, "emit", fail)
            unrecorded = call(copy(caller), "integrate_delegated_patch", run_id=rid)
        assert (unrecorded.status, unrecorded.code) == ("blocked", "INTEGRATION_BLOCKED")
        assert "INTEGRATE_DISPOSITION_UNWRITTEN" in unrecorded.text
        assert unrecorded.meta["target_files_changed"] is False and not effects(unrecorded, True)
        assert hashlib.sha256(index.read_bytes()).hexdigest() == before
    if state == "busy":  # a busy target is retried later; the intent stays and nothing changes
        with monkeypatch.context() as held:
            held.setattr("ouroboros.tools.git._acquire_git_lock",
                         lambda *_a, **_k: (_ for _ in ()).throw(TimeoutError("git lock held")))
            later = call(copy(caller), "integrate_delegated_patch", run_id=rid)
        assert "INTEGRATE_NOT_STARTED" in later.text and "Retry later" in later.text, later.text
        assert "acknowledge_ambiguous" not in later.text and run(drive, rid).patch_apply_pending
    if state == "native_unwritten":  # while the native write still fails, nothing is disposed or applied
        held = call(copy(caller), "integrate_delegated_patch", run_id=rid)
        assert (held.status, held.code) == ("blocked", "INTEGRATION_BLOCKED")
        assert "INTEGRATE_DISPOSITION_UNWRITTEN" in held.text, held.text
        assert "native copy's capture could not record" in held.text and held.meta["target_files_changed"] is False
        assert run(drive, rid).patch_apply_pending and not run(drive, rid).patch_disposed
        monkeypatch.setattr("ouroboros.headless.record_native_capture_effect", lambda *_a, **_k: None)
    second = call(copy(caller), "integrate_delegated_patch", run_id=rid)
    assert len(applied) == 1 and hashlib.sha256(index.read_bytes()).hexdigest() == before
    assert (target / changed_path).read_bytes() == expected.encode()
    rows = [row for row in custody.custody_rows(drive) if row["type"] == custody.PATCH_DISPOSED]
    final = run(drive, rid)
    if state in _RECORDED:
        assert second.status == "ok", second.text
        assert second.meta["target_files_changed"] is False and effects(second, False) == []
        assert "native copy's capture could not record" not in second.text
        receipt, = rows
        assert receipt["reason"] == reason and receipt["apply_idempotency_key"] == pending.patch_apply_key
        assert receipt["disposed_by_task_id"] == caller.task_id
        assert final.patch_disposed == "applied" and not final.patch_apply_pending
        if prepared:
            assert f"Index left unchanged for {changed_path} (staged version)" in second.text
            _git(target, "-c", "user.email=fixture@example.invalid", "-c", "user.name=Fixture", "commit", "-qm", "plain commit")
            assert _git(target, "show", f"HEAD:{changed_path}").stdout == prepared
            assert (target / changed_path).read_bytes() == expected.encode()
    else:
        assert second.status == "blocked", second.text
        assert ("INTEGRATE_DELEGATED_NOT_OWNED" if state == "unadmitted"
                else "INTEGRATE_DELEGATED_APPLY_AMBIGUOUS") in second.text, second.text
        assert second.meta.get("target_files_changed") is not True and effects(second, True) == []
        assert not rows and final.patch_apply_pending and not final.patch_disposed
        assert (cap_dir / "workspace.patch").is_file()
        assert _git(target, "rev-parse", "--verify", pinned).stdout.strip()


@pytest.mark.parametrize("kind", ["git", "payload"])
def test_successor_keeps_ambiguous_intent_until_explicit_acknowledgment(tmp_path, monkeypatch, kind):
    ctx, entry, target, changed_path, _ = captured_result(tmp_path, monkeypatch, kind)
    assert custody.record_patch_apply_started(custody.custody_root(ctx), entry, target_root=str(target))
    before = (target / changed_path).read_bytes()
    blocked = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="reject")
    assert "APPLY_AMBIGUOUS" in blocked.text
    rejected = call(ctx, "integrate_delegated_patch", run_id=entry.run_id,
                    decision="reject", acknowledge_ambiguous=True)
    assert rejected.status == "ok", rejected.text
    assert (target / changed_path).read_bytes() == before


@pytest.mark.parametrize("kind", ["git", "payload", "directory"])
def test_registered_readonly_retry_never_gets_apply(tmp_path, monkeypatch, kind):
    if kind == "directory":
        ctx, entry, engine = directory_result(tmp_path, monkeypatch)
        before = list(engine.applies)
    else:
        ctx, entry, target, changed_path, _ = captured_result(tmp_path, monkeypatch, kind)
        before = (target / changed_path).read_bytes()
    ctx.task_constraint = {"mode": "local_readonly_subagent"}
    result = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert result.status != "ok", result.text
    if kind == "directory":
        assert engine.applies == before
    else:
        assert (target / changed_path).read_bytes() == before


def test_successor_payload_rebind_refuses_moved_target_but_can_reject(tmp_path, monkeypatch):
    ctx, entry, target, _, _ = captured_result(tmp_path, monkeypatch, "payload")
    target.rename(target.with_name("renamed-alpha"))
    result = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "payload_target_unresolved" in result.text, result.text
    rejected = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="reject")
    assert rejected.status == "ok", rejected.text


def test_directory_partial_apply_retains_remaining_capture_then_discards(tmp_path, monkeypatch):
    ctx, entry, engine = directory_result(tmp_path, monkeypatch)
    get_run = engine.get_run

    def partial(run_id):
        detail = get_run(run_id)
        detail["summary"]["result"]["applyState"] = "partially_applied"
        return detail

    monkeypatch.setattr(engine, "get_run", partial)
    result = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=["out.bin"])
    assert json.loads(result.text)["status"] == "partially_applied", result.text
    current = custody.replay(custody.custody_root(ctx))[entry.run_id]
    assert current.patch_disposed == "" and not current.patch_apply_pending
    assert (custody.delegated_capture_dir(custody.custody_root(ctx), entry.task_id, entry.run_id)
            / "workspace_patch.json").exists()
    rejected = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="reject")
    assert json.loads(rejected.text)["status"] == "rejected", rejected.text
    assert (Path(ctx.workspace_root) / "out.bin").read_bytes() == engine.body


def supersede(ctx):
    drive = custody.custody_root(ctx)
    write_task_result(drive, ctx.task_id, "interrupted", superseded_by="retry-d", retry_task_id="retry-d")
    write_task_result(drive, "retry-d", "running", root_task_id="retry-a", parent_task_id="",
                      delegation_role="root", original_task_id=ctx.task_id, timeout_retry_from=ctx.task_id,
                      supersedes_task_id=ctx.task_id)
    queue_snapshot(ctx, ["retry-d"])


@pytest.mark.parametrize("decision", ["apply", "reject"])
def test_directory_superseded_during_capture_never_submits_effect(tmp_path, monkeypatch, decision):
    ctx, entry, engine = directory_result(tmp_path, monkeypatch, captured=False)
    get_run = engine.get_run

    def superseding_capture(run_id):
        detail = get_run(run_id)
        supersede(ctx)
        return detail

    monkeypatch.setattr(engine, "get_run", superseding_capture)
    result = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision=decision)
    assert "NOT_OWNED" in result.text, result.text
    assert engine.applies == engine.decisions == []
    assert not custody.replay(custody.custody_root(ctx))[entry.run_id].patch_disposed


@pytest.mark.parametrize("kind", ["git", "payload"])
def test_superseded_during_materializer_preparation_never_applies(tmp_path, monkeypatch, kind):
    ctx, entry, target, changed_path, _ = captured_result(tmp_path, monkeypatch, kind)
    before = (target / changed_path).read_bytes()
    if kind == "git":
        from ouroboros.tools import subagent_integration as si

        baseline = si._baseline_drifted_paths

        def superseding_baseline(*args, **kwargs):
            result = baseline(*args, **kwargs)
            supersede(ctx)
            return result

        monkeypatch.setattr(si, "_baseline_drifted_paths", superseding_baseline)
    else:
        from ouroboros.tools import delegate_integration as di

        payload_hash = di.payload_content_hash

        def superseding_hash(*args, **kwargs):
            result = payload_hash(*args, **kwargs)
            supersede(ctx)
            return result

        monkeypatch.setattr(di, "payload_content_hash", superseding_hash)
    result = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "NOT_OWNED" in result.text, result.text
    assert (target / changed_path).read_bytes() == before
    current = custody.replay(custody.custody_root(ctx))[entry.run_id]
    assert not current.patch_disposed and not current.patch_apply_pending


def test_disposition_retry_heals_failed_debt_write_without_reapplying(tmp_path, monkeypatch):
    from ouroboros import task_results

    ctx, entry, engine = directory_result(tmp_path, monkeypatch)
    drive = custody.custody_root(ctx)
    write_task_result(drive, entry.task_id, "interrupted",
                      delegated_runs_unreconciled=["patch:" + entry.run_id])
    with monkeypatch.context() as patch:
        patch.setattr(task_results, "write_task_result", lambda *args, **kwargs: {})
        applied = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert json.loads(applied.text)["status"] == "applied", applied.text
    assert load_task_result(drive, entry.task_id)["delegated_runs_unreconciled"] == ["patch:" + entry.run_id]
    repeated = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "ALREADY_DISPOSED" in repeated.text
    assert load_task_result(drive, entry.task_id)["delegated_runs_unreconciled"] == []
    assert len(engine.applies) == 1
    retained = result_signature(drive, entry.task_id)
    call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert result_signature(drive, entry.task_id) == retained, "already-current disclosure must not churn"


def test_unwritten_disposition_never_clears_current_debt(tmp_path, monkeypatch):
    ctx, entry, engine = directory_result(tmp_path, monkeypatch)
    drive = custody.custody_root(ctx)
    write_task_result(drive, entry.task_id, "interrupted",
                      delegated_runs_unreconciled=["patch:" + entry.run_id])
    emit = custody.emit

    def unwritten(root, kind, payload):
        return False if kind == custody.PATCH_DISPOSED else emit(root, kind, payload)

    monkeypatch.setattr(custody, "emit", unwritten)
    result = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "DISPOSITION_UNWRITTEN" in result.text
    assert len(engine.applies) == 1
    assert load_task_result(drive, entry.task_id)["delegated_runs_unreconciled"] == ["patch:" + entry.run_id]
    assert custody.replay(drive)[entry.run_id].patch_apply_pending


def test_direct_directory_reject_does_not_claim_undo(tmp_path, monkeypatch):
    ctx, entry, engine = directory_result(tmp_path, monkeypatch, strategy="direct")
    (Path(ctx.workspace_root) / "out.bin").write_bytes(engine.body)
    rejected = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="reject")
    assert "ALREADY_APPLIED" in rejected.text
    assert (Path(ctx.workspace_root) / "out.bin").read_bytes() == engine.body
    applied = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert json.loads(applied.text)["status"] == "applied", applied.text
    assert engine.applies == engine.decisions == []


@pytest.mark.parametrize("kind", ["git", "payload", "directory"])
def test_superseded_while_recording_intent_never_materializes(tmp_path, monkeypatch, kind):
    if kind == "directory":
        ctx, entry, engine = directory_result(tmp_path, monkeypatch)
    else:
        ctx, entry, target, changed_path, _ = captured_result(tmp_path, monkeypatch, kind)
        before = (target / changed_path).read_bytes()
    record = custody.record_patch_apply_started

    def superseding_intent(*args, **kwargs):
        result = record(*args, **kwargs)
        supersede(ctx)
        return result

    monkeypatch.setattr(custody, "record_patch_apply_started", superseding_intent)
    result = call(ctx, "integrate_delegated_patch", run_id=entry.run_id)
    assert "NOT_OWNED" in result.text, result.text
    current = custody.replay(custody.custody_root(ctx))[entry.run_id]
    assert not current.patch_disposed and not current.patch_apply_pending
    if kind == "directory":
        assert engine.applies == []
    else:
        assert (target / changed_path).read_bytes() == before


def test_stale_retry_cannot_fall_back_to_terminal_owner_orphan_authority(tmp_path, monkeypatch):
    ctx, entry, engine = directory_result(tmp_path, monkeypatch,
                                         chain=("retry-a", "retry-b", "retry-c"))
    write_task_result(custody.custody_root(ctx), "retry-a", "failed")
    ctx.task_id = "retry-b"
    result = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="reject")
    assert "NOT_OWNED" in result.text, result.text
    assert engine.applies == engine.decisions == []


def test_stale_directory_replay_preserves_previous_unknown_intent(tmp_path, monkeypatch):
    ctx, entry, engine = directory_result(tmp_path, monkeypatch, lost_apply=True)
    first = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, paths=["out.bin"])
    assert "APPLY_UNCONFIRMED" in first.text
    drive = custody.custody_root(ctx)
    original_key = custody.replay(drive)[entry.run_id].patch_apply_key
    record = custody.record_patch_apply_started

    def superseding_intent(*args, **kwargs):
        result = record(*args, **kwargs)
        supersede(ctx)
        return result

    monkeypatch.setattr(custody, "record_patch_apply_started", superseding_intent)
    replayed = call(ctx, "integrate_delegated_patch", run_id=entry.run_id,
                    acknowledge_ambiguous=True, paths=["out.bin"])
    assert "NOT_OWNED" in replayed.text, replayed.text
    current = custody.replay(drive)[entry.run_id]
    assert current.patch_apply_pending and current.patch_apply_key == original_key
    assert not current.patch_disposed and len(engine.applies) == 1


@pytest.mark.parametrize("strategy,decision", [("copy", "apply"), ("copy", "reject"), ("direct", "apply")])
def test_uncaptured_directory_retry_keeps_inspection_and_readable_manifest(tmp_path, monkeypatch, strategy, decision):
    """The successor can follow the advertised reader, not merely the absolute fallback."""
    from ouroboros.delegate_collection import capture_projection
    from ouroboros.delegate_custody_current import run

    ctx, entry, engine = directory_result(tmp_path, monkeypatch, captured=False, strategy=strategy)
    drive = custody.custody_root(ctx)
    first = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision=decision)
    if (strategy, decision) == ("copy", "apply"):
        assert "INTEGRATE_DELEGATED_INSPECT_CAPTURE" in first.text
        assert not engine.applies and not run(drive, entry.run_id).patch_disposed
        block = json.loads(first.text.split("\n", 1)[1])
        reread = capture_projection(drive, run(drive, entry.run_id), reader_task_id=ctx.task_id)
        for capture in (block, reread):
            read = call(ctx, "read_file", **capture["manifest_read"])
            assert read.status == "ok", read.text
            assert "file_outputs" in read.text
        second = call(ctx, "integrate_delegated_patch", run_id=entry.run_id, decision="apply")
        assert json.loads(second.text)["status"] == "applied", second.text
        assert len(engine.applies) == 1
    else:
        assert "INTEGRATE_DELEGATED_INSPECT_CAPTURE" not in first.text, first.text
        assert run(drive, entry.run_id).patch_disposed == ("rejected" if decision == "reject" else "applied")
