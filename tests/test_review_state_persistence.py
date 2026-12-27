"""Review-state encoding and conditional saves retain the whole locked transaction."""

from __future__ import annotations

import copy
import errno
import json
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import pytest

from ouroboros import review_state as store
from ouroboros.utils import atomic_write_json


@dataclass
class NestedEvidence:
    label: str
    contents: object


def _attempt(**values):
    return store.CommitAttemptRecord(
        ts="2026-10-09T08:00:00+00:00", commit_message="preserve evidence", status="reviewed", **values,
    )


def _path(root):
    return root / "state" / "advisory_review.json"


def _payload(root):
    data = json.loads(_path(root).read_text(encoding="utf-8"))
    data.pop("saved_at")
    return data


def _legacy_payload(state):
    """The prior asdict + indented JSON contract, independent of the new encoder."""
    state = copy.deepcopy(state)
    for attempt in state.attempts:
        if not hasattr(attempt, "author_disposition"):
            attempt.author_disposition = {}
    data = asdict(state)
    # An unstamped attempt has no digest key on disk, as on older bodies.
    for row in data["attempts"]:
        if row["compacted_non_send_sha256"] == "":
            del row["compacted_non_send_sha256"]
    # What the retired obligation layer stored is saved under its own keys, as stored.
    data.update(data.pop("retired_review_rows"))
    # Displaced stale markers are stored only when present: one scope keeps the legacy shape.
    if not data["earlier_stale_markers"]:
        del data["earlier_stale_markers"]
    # A canonical root's noted paid waves, likewise: a state that holds none keeps its shape.
    if not data["paid_code_waves"]:
        del data["paid_code_waves"]
    data["state_version"] = data["schema_version"] = store._STATE_SCHEMA_VERSION
    return json.loads(json.dumps(data, ensure_ascii=False, indent=2))


# What a body with Blocking stored for the obligation layer, in shapes its loader rewrote: a duplicate pair
# coalescing would merge, an unknown field, a debt of each lane and odd-typed counters.
RETIRED = {
    "open_obligations": [
        {"obligation_id": "obl-0001", "item": "tests_affected", "severity": "critical", "reason": "same",
         "status": "still_open", "repo_key": "r", "fingerprint": "finding:tests_affected:x",
         "legacy_note": {"nested": [1, 2.5, True, None]}},
        {"obligation_id": "obl-0002", "item": "tests_affected", "severity": "critical", "reason": "same",
         "status": "still_open", "repo_key": "r", "fingerprint": "finding:tests_affected:x"}],
    "next_obligation_seq": True,
    "commit_readiness_debts": [
        {"debt_id": "crd-0001", "source": "advisory_review", "fingerprint": "readiness_warning:advisory:0123",
         "status": "queued"},
        {"debt_id": "crd-0002", "category": "obligation_repeat", "fingerprint": "obligation_repeat:obl-0001",
         "status": "queued", "occurrence_count": "3"}],
    "next_commit_readiness_debt_seq": 9,
}


def _writes(monkeypatch):
    writes = []
    original = store.write_text_atomic

    def write(path, text):
        writes.append(path)
        original(path, text)

    monkeypatch.setattr(store, "write_text_atomic", write)
    return writes


def test_compact_encoding_preserves_full_legacy_payload_and_nested_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "_utc_now", lambda: "2026-10-09T09:00:00+00:00")
    raw = {
        "context_manifest": NestedEvidence("полный контекст", {
            "inner": NestedEvidence("nested", (1, None, "é")),
        }),
        "raw_text": "full reviewer answer\nnext line",
        "answers": [{"part": "coupling", "value": "retained"}],
        "source_refs": ["source://exact-subject"],
        "pending_invocation_id": "inv-one",
    }
    attempt = _attempt(triad_raw_results=[raw], scope_raw_result={"raw_results": [copy.deepcopy(raw)]})
    del attempt.author_disposition
    state = store.AdvisoryReviewState(
        state_version=1, attempts=[attempt],
        advisory_runs=[{"snapshot_hash": "snapshot", "commit_message": "message", "status": "stale", "ts": "stamp",
                        "raw_result": "all words"}],
        retired_review_rows=RETIRED,
        last_stale_from_edit_ts="stamp", last_stale_reason="changed", last_stale_repo_key="repo",
        last_stale_task_id="editor",
    )
    expected = _legacy_payload(state)

    store.save_state(tmp_path, state)

    assert _payload(tmp_path) == expected
    assert set(_payload(tmp_path)) == {
        "state_version", "schema_version", "advisory_runs", "attempts", "open_obligations",
        "next_obligation_seq", "commit_readiness_debts", "next_commit_readiness_debt_seq",
        "last_stale_from_edit_ts", "last_stale_reason", "last_stale_repo_key", "last_stale_task_id",
    }
    assert attempt.author_disposition == {}
    assert "\n" not in _path(tmp_path).read_text(encoding="utf-8")
    loaded = store._load_state_unlocked(tmp_path, strict_attempt_authority=True)
    assert loaded.attempts[0].triad_raw_results == expected["attempts"][0]["triad_raw_results"]
    assert loaded.retired_review_rows == RETIRED
    # A noted paid wave is accounting beside the attempts: stored as given, read back whole, never an attempt.
    wave = {"root_task_id": "root", "repo_key": "/repo", "tool_name": "commit_reviewed", "task_id": "t", "attempt": 1}
    store.update_state(tmp_path, lambda current: current.paid_code_waves.append(wave))
    reread = store._load_state_unlocked(tmp_path, strict_attempt_authority=True)
    assert _payload(tmp_path)["paid_code_waves"] == reread.paid_code_waves == [wave] and len(reread.attempts) == 1
    # Machine JSON is compact; owner-authored settings retain their indentation.
    other = tmp_path / "other.json"
    atomic_write_json(other, {"unchanged": [1, 2]})
    assert other.read_text(encoding="utf-8") == '{"unchanged":[1,2]}'
    settings = tmp_path / "settings.json"
    atomic_write_json(settings, {"unchanged": [1, 2]})
    assert settings.read_text(encoding="utf-8") == json.dumps({"unchanged": [1, 2]}, indent=2)


def test_the_retired_obligation_rows_survive_every_save_as_stored_and_a_fresh_state_writes_none(tmp_path):
    """What the retired obligation layer stored stays under its own keys, right after the attempts,
    exactly as stored through an ordinary attempt write, a blocked one with findings included: no coalescing, no
    counter coercion, no new obligation; ``retired_review_rows`` reads it back. A state that never held such rows
    saves none of the four keys."""
    def blocked(state):
        state.record_attempt(store.CommitAttemptRecord(
            ts="2026-10-09T08:00:00+00:00", commit_message="m", status="blocked", repo_key="r", task_id="t",
            attempt=1, critical_findings=[{"item": "tests_affected", "reason": "same", "severity": "critical",
                                           "verdict": "FAIL"}]))

    _path(tmp_path).parent.mkdir(parents=True)
    _path(tmp_path).write_text(json.dumps({"state_version": 3, "attempts": [], **RETIRED}), encoding="utf-8")
    store.update_state(tmp_path, blocked)
    saved = _payload(tmp_path)
    keys = list(saved)
    assert keys[keys.index("attempts") + 1:keys.index("attempts") + 5] == list(RETIRED)
    assert {key: saved[key] for key in RETIRED} == RETIRED
    assert store.load_state(tmp_path).retired_review_rows == RETIRED

    fresh = tmp_path / "fresh"
    store.update_state(fresh, blocked)
    assert not set(RETIRED) & set(_payload(fresh)) and store.load_state(fresh).retired_review_rows == {}


def test_a_counter_past_its_default_is_kept_when_both_stored_lists_are_empty(tmp_path):
    """A former-Blocking file whose obligations all cleared still numbered them: the counter is saved back with the
    empty lists, so a rollback does not reuse an old obligation id; defaults alone are dropped."""
    numbered = {"open_obligations": [], "next_obligation_seq": 37, "commit_readiness_debts": [],
                "next_commit_readiness_debt_seq": 1}
    _path(tmp_path).parent.mkdir(parents=True)
    _path(tmp_path).write_text(json.dumps({"state_version": 3, "attempts": [], **numbered}), encoding="utf-8")
    store.update_state(tmp_path, lambda state: None)
    assert {key: _payload(tmp_path).get(key) for key in numbered} == numbered
    assert store.load_state(tmp_path).retired_review_rows == numbered

    defaults = tmp_path / "defaults"
    (defaults / "state").mkdir(parents=True)
    _path(defaults).write_text(json.dumps({"state_version": 3, "attempts": [], **numbered,
                                           "next_obligation_seq": 1}), encoding="utf-8")
    store.update_state(defaults, lambda state: None)
    assert not set(numbered) & set(_payload(defaults)) and store.load_state(defaults).retired_review_rows == {}


def test_unknown_object_is_not_stringified_and_cannot_replace_durable_evidence(tmp_path):
    state = store.AdvisoryReviewState(attempts=[_attempt(triad_raw_results=[{"raw_text": "retained"}])])
    store.save_state(tmp_path, state)
    before = _path(tmp_path).read_bytes()
    state.attempts[0].triad_raw_results[0]["unsupported"] = object()

    with pytest.raises(TypeError, match="not JSON serializable"):
        store.save_state(tmp_path, state)

    assert _path(tmp_path).read_bytes() == before
    state.attempts[0].triad_raw_results[0]["unsupported"] = "supported"
    store.save_state(tmp_path, state)
    assert _payload(tmp_path)["attempts"][0]["triad_raw_results"][0]["unsupported"] == "supported"


@pytest.mark.parametrize(("reason", "number", "operation"), [
    ("contention", None, "save"),
    pytest.param("permission", errno.EACCES, "update", id='permission-13-update'),
    pytest.param("kernel_refused", errno.ENOLCK, "update", id='kernel_refused-77-update'),
    ("identity_unreadable", None, "save"),
])
def test_acquisition_refusal_preserves_platform_cause_and_timeout_compatibility(
    tmp_path, monkeypatch, operation, reason, number,
):
    store.save_state(tmp_path, store.AdvisoryReviewState())
    before = _path(tmp_path).read_bytes()
    options = []

    def refuse(path, **kwargs):
        options.append(kwargs)
        kwargs["outcome"].update(reason=reason, errno=number)

    monkeypatch.setattr(store, "acquire_exclusive_file_lock", refuse)
    with pytest.raises(TimeoutError) as caught:
        if operation == "save":
            store.save_state(tmp_path, store.AdvisoryReviewState())
        else:
            store.update_state(tmp_path, lambda _: pytest.fail("mutator ran without its lock"))

    error = caught.value
    assert isinstance(error, store.ReviewStateLockError)
    assert error.lock_outcome["reason"] == reason and error.lock_outcome["errno"] == number
    assert error.lock_outcome["elapsed_sec"] >= 0 and error.lock_outcome["timeout_sec"] == 4.0
    assert json.loads(error.reported_cause) == error.lock_outcome
    assert options[0]["stale_sec"] == 90.0 and options[0]["recover_released"] is True
    assert not options[0].get("owner_aware_stale")
    assert _path(tmp_path).read_bytes() == before


def test_fresh_review_write_keeps_the_name_even_if_its_pid_looks_dead(tmp_path, monkeypatch):
    """Without kernel exclusion, another PID namespace can see a writer as absent."""
    from ouroboros import platform_layer

    monkeypatch.setattr(platform_layer, "kernel_file_locks_enforced", lambda path: False)
    monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda pid: True)

    def second(state):
        state.attempts.append(_attempt(task_id="second"))

    def first(state):
        with pytest.raises(store.ReviewStateLockError) as busy:
            store.update_state(tmp_path, second, lock_timeout_sec=0)
        assert busy.value.lock_outcome["reason"] == "contention"
        state.attempts.append(_attempt(task_id="first"))

    store.update_state(tmp_path, first)
    store.update_state(tmp_path, second)
    assert [attempt.task_id for attempt in store.load_state(tmp_path).attempts] == ["first", "second"]


@pytest.mark.parametrize("value", [None, 0, "read result"])
def test_only_explicit_unchanged_results_skip_a_save_and_keep_return_contract(tmp_path, monkeypatch, value):
    store.save_state(tmp_path, store.AdvisoryReviewState())
    before, mtime = _path(tmp_path).read_bytes(), _path(tmp_path).stat().st_mtime_ns
    writes = _writes(monkeypatch)

    unchanged = store.update_state(tmp_path, lambda _: store.ReviewStateMutation(value, changed=False))

    assert isinstance(unchanged, store.AdvisoryReviewState) if value is None else unchanged == value
    assert writes == [] and _path(tmp_path).read_bytes() == before
    assert _path(tmp_path).stat().st_mtime_ns == mtime
    ordinary = store.update_state(tmp_path, lambda _: value)
    assert isinstance(ordinary, store.AdvisoryReviewState) if value is None else ordinary == value
    assert writes == [_path(tmp_path)]  # arbitrary false/None still keeps the old save behavior


@pytest.mark.parametrize("legacy", ["missing_field", "missing_field_with_digest"])
def test_false_changed_fact_still_persists_load_and_preparation_changes(tmp_path, monkeypatch, legacy):
    state = store.AdvisoryReviewState(attempts=[_attempt()])
    store.save_state(tmp_path, state)
    raw = json.loads(_path(tmp_path).read_text(encoding="utf-8"))
    del raw["attempts"][0]["author_disposition"]
    if legacy == "missing_field_with_digest":
        raw["attempts"][0].update(paid=True, raw_stripped=True, compacted_non_send_sha256="a" * 64)
    _path(tmp_path).write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr(store, "_utc_now", lambda: "2026-10-09T09:00:00+00:00")
    expected = _legacy_payload(store._load_state_unlocked(tmp_path, strict_attempt_authority=True))
    writes = _writes(monkeypatch)

    store.update_state(tmp_path, lambda _: store.ReviewStateMutation(False, changed=False))

    assert _payload(tmp_path) == expected and writes == [_path(tmp_path)]
    if legacy == "missing_field_with_digest":
        assert _payload(tmp_path)["attempts"][0]["compacted_non_send_sha256"] == "a" * 64
    store.update_state(tmp_path, lambda _: store.ReviewStateMutation(False, changed=False))
    assert writes == [_path(tmp_path)]  # once normalized, the identical transaction skips


def test_original_payload_does_not_alias_nested_rows_changed_in_place(tmp_path, monkeypatch):
    store.save_state(tmp_path, store.AdvisoryReviewState(attempts=[_attempt(
        triad_raw_results=[{"context_manifest": {"answers": ["first"]}}],
    )]))
    writes = _writes(monkeypatch)

    def mutate(state):
        state.attempts[0].triad_raw_results[0]["context_manifest"]["answers"].append("second")
        return store.ReviewStateMutation(None, changed=False)

    result = store.update_state(tmp_path, mutate)

    assert isinstance(result, store.AdvisoryReviewState)
    assert _payload(tmp_path)["attempts"][0]["triad_raw_results"][0]["context_manifest"]["answers"] == ["first", "second"]
    assert writes == [_path(tmp_path)]


def test_conditional_save_cannot_bypass_strict_authority_load(tmp_path):
    _path(tmp_path).parent.mkdir()
    _path(tmp_path).write_text('{"attempts":[{"paid":"yes"}]}', encoding="utf-8")
    before = _path(tmp_path).read_bytes()
    with pytest.raises(ValueError, match="invalid paid"):
        store.update_state(tmp_path, lambda _: pytest.fail("strict load must precede the no-op mutator"))
    assert _path(tmp_path).read_bytes() == before


def test_marker_noop_keeps_first_editor_but_other_checkout_and_new_look_still_write(tmp_path, monkeypatch):
    from ouroboros import review_ledger

    repo_a, repo_b = tmp_path / "a", tmp_path / "b"
    repo_a.mkdir()
    repo_b.mkdir()
    drive = tmp_path / "drive"
    key_a, key_b = store.make_repo_key(repo_a), store.make_repo_key(repo_b)
    state = store.AdvisoryReviewState(
        last_stale_from_edit_ts="2026-10-09T09:00:00+00:00", last_stale_repo_key=key_a,
        last_stale_reason="first mutation", last_stale_task_id="first-editor",
    )
    store.save_state(drive, state)
    look = {"subject": {"capture_started_at": "2026-10-09T08:00:00+00:00"}, "state": "settled",
            "verdict": {"aggregate": "PASS"}}  # a completed dispatched look; bare ts is no fresh look
    monkeypatch.setattr(review_ledger, "latest_preflight_record", lambda *_a, **_kw: look)
    monkeypatch.setattr(store, "_utc_now", lambda: "2026-10-09T10:00:00+00:00")
    writes = _writes(monkeypatch)

    store.invalidate_advisory_after_mutation(drive, mutation_root=repo_a, mutating_task_id="later-editor")
    assert writes == [] and store.load_state(drive).last_stale_task_id == "first-editor"

    acquire = store.acquire_review_state_lock
    intervene = [True]

    def other_checkout_before_acquisition(*args, **kwargs):
        if intervene:
            intervene.pop()
            other = store.load_state(drive)
            other.last_stale_repo_key, other.last_stale_task_id = key_b, "other-checkout-editor"
            store.save_state(drive, other)
        return acquire(*args, **kwargs)

    monkeypatch.setattr(store, "acquire_review_state_lock", other_checkout_before_acquisition)
    store.invalidate_advisory_after_mutation(drive, mutation_root=repo_a, mutating_task_id="current-editor")
    current = store.load_state(drive)
    assert (current.last_stale_repo_key, current.last_stale_task_id) == (key_a, "current-editor")
    assert len(writes) == 2  # the intervening writer and A's current locked predicate

    look["subject"]["capture_started_at"] = "2026-10-09T10:30:00+00:00"
    monkeypatch.setattr(store, "_utc_now", lambda: "2026-10-09T11:00:00+00:00")
    store.invalidate_advisory_after_mutation(drive, mutation_root=repo_a, mutating_task_id="new-look-editor")
    assert len(writes) == 3 and store.load_state(drive).last_stale_task_id == "new-look-editor"


def test_a_changed_byte_name_still_marks_the_look_stale_and_an_ordinary_name_keeps_its_spelling(tmp_path, monkeypatch):
    """Git's NUL-delimited status gives a POSIX byte name as a surrogate-escaped str. Its reason prose names it by its
    exact JSON literal (``utils.path_for_prose``), so the strict UTF-8 save keeps the stale marker; an ordinary name,
    Cyrillic included, keeps its own spelling."""
    from ouroboros import review_ledger

    repo, drive = tmp_path / "repo", tmp_path / "drive"
    repo.mkdir()
    look = {"subject": {"capture_started_at": "2026-10-09T08:00:00+00:00"}, "state": "settled",
            "verdict": {"aggregate": "PASS"}}
    monkeypatch.setattr(review_ledger, "latest_preflight_record", lambda *_a, **_kw: look)
    monkeypatch.setattr(store, "_utc_now", lambda: "2026-10-09T10:00:00+00:00")
    byte_name = b"caf\xff.txt".decode("utf-8", errors="surrogateescape")

    store.invalidate_advisory_after_mutation(drive, mutation_root=repo, changed_paths=[byte_name, "отчёт.txt"],
                                             source_tool="run_command", mutating_task_id="byte-name-editor")
    state = store.load_state(drive)
    assert state.last_stale_task_id == "byte-name-editor"
    assert state.last_stale_reason.endswith(' paths="caf\\udcff.txt", отчёт.txt')


@pytest.mark.parametrize("tool", ["review_change", "commit_reviewed"])
def test_expiration_callers_skip_reads_but_persist_real_expiration(tmp_path, monkeypatch, tool):
    from ouroboros.tools.commit_gate import _check_overlapping_review_attempt
    from ouroboros.tools.review_change_custody import pending_round_attempt

    repo = tmp_path / "repo"
    repo.mkdir()
    ctx = SimpleNamespace(drive_root=tmp_path / "drive", repo_dir=repo, task_id="task")
    attempt = _attempt(repo_key=store.make_repo_key(repo), tool_name=tool, task_id="task", review_retry_key="round")
    attempt.status = "reviewing"
    store.save_state(ctx.drive_root, store.AdvisoryReviewState(attempts=[attempt]))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    monkeypatch.setattr(store, "_utc_now", lambda: "2026-10-09T08:01:00+00:00")
    writes = _writes(monkeypatch)

    def read():
        return (pending_round_attempt(ctx, root=repo, retry_key="round") if tool == "review_change"
                else _check_overlapping_review_attempt(ctx))

    before = _path(ctx.drive_root).read_bytes()
    pending = read()
    if tool == "review_change":
        assert pending is not None  # the change reader exposes the open row directly
    else:
        # An empty commit preparation is an exact-retry peer, not an index hold.
        assert pending is None and not ctx._review_resume_pending
        assert ctx._review_open_peers == store.load_state(ctx.drive_root).attempts
    assert writes == [] and _path(ctx.drive_root).read_bytes() == before
    monkeypatch.setattr(store, "_utc_now", lambda: "2026-10-09T10:00:00+00:00")
    assert read() is None and writes == [_path(ctx.drive_root)]
    expired = store.load_state(ctx.drive_root).attempts[0]
    assert expired.status == "failed" and expired.phase == "expired"
    assert read() is None and writes == [_path(ctx.drive_root)]
    if tool == "commit_reviewed":
        assert ctx._review_open_peers == []
