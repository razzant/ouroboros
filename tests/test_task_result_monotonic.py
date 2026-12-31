"""Monotonic lifecycle guard for write_task_result (v6.7.0-rc.1; cancel redesign
phase A, 2026-08-11).

Pins the "ghost subagent" / status-corruption protections:
- a stale scheduled/running mirror cannot overwrite a terminal or a legacy latch
- a terminal status is sticky against a *different* terminal status — including
  cancelled-over-completed: natural completion WINS (owner 4=A), there is no
  explicit-cancellation override any more
- a LEGACY ``cancel_requested`` latch (pre-intent files) yields to ANY terminal,
  including a racing ``completed``
- normal forward progress and same-status enrichment are unaffected
"""


import pytest

from ouroboros import task_results as tr
from tests._store_shared import seed_result


@pytest.fixture()
def drive(tmp_path):
    return tmp_path


def _status(drive, tid):
    return tr.load_task_result(drive, tid)["status"]


def test_terminal_not_regressed_by_running(drive):
    tr.write_task_result(drive, "t", tr.STATUS_CANCELLED, result="cancelled")
    tr.write_task_result(drive, "t", tr.STATUS_RUNNING, result="stale mirror")
    assert _status(drive, "t") == tr.STATUS_CANCELLED


def test_terminal_is_sticky_against_other_terminal(drive):
    tr.write_task_result(drive, "t", tr.STATUS_CANCELLED)
    tr.write_task_result(drive, "t", tr.STATUS_COMPLETED, result="late completion")
    assert _status(drive, "t") == tr.STATUS_CANCELLED

    tr.write_task_result(drive, "u", tr.STATUS_COMPLETED)
    tr.write_task_result(drive, "u", tr.STATUS_FAILED)
    assert _status(drive, "u") == tr.STATUS_COMPLETED


def test_terminal_sticky_against_unknown_status(drive):
    # A typo / future / unranked status must NOT overwrite a terminal one.
    tr.write_task_result(drive, "t", tr.STATUS_COMPLETED, result="done")
    tr.write_task_result(drive, "t", "weird_unranked_status")
    assert _status(drive, "t") == tr.STATUS_COMPLETED


def test_same_terminal_status_enrichment_allowed(drive):
    tr.write_task_result(drive, "t", tr.STATUS_COMPLETED, result="first")
    tr.write_task_result(drive, "t", tr.STATUS_COMPLETED, result="enriched", trace_summary="trace")
    data = tr.load_task_result(drive, "t")
    assert data["status"] == tr.STATUS_COMPLETED
    assert data["result"] == "enriched"
    assert data["trace_summary"] == "trace"


@pytest.mark.parametrize(("words", "nested", "omit"), [
    pytest.param([{"text": "Слово", "attachments": [{"ordinal": 1}]}],
                 [{"text": "Слово", "attachments": [{"ordinal": 1}]}], True, id="exact"),
    pytest.param([{"text": "same", "attachments": [{"ordinal": 1}]}],
                 [{"text": "same", "attachments": [{"ordinal": True}]}], False, id="typed-attachment"),
    pytest.param([{"text": "same", "attachments": [{"name": "first"}]}],
                 [{"text": "same", "attachments": [{"name": "second"}]}], False, id="different-attachment"),
    pytest.param([{"text": "first"}, {"text": "second"}], [{"text": "second"}, {"text": "first"}],
                 False, id="list-order"),
    pytest.param([{"text": "same", "ref": "m1"}], [{"ref": "m1", "text": "same"}], False, id="key-order"),
    pytest.param([{"offset": -0.0}], [{"offset": 0.0}], False, id="signed-zero"),
    pytest.param([{"offset": 1}], [{"offset": 1.0}], False, id="int-float"),
    pytest.param([{"offset": 1.5}], [{"offset": 1.5}], True, id="same-float"),
    pytest.param([], [], False, id="empty"),
    pytest.param({"text": "not a list"}, {"text": "not a list"}, False, id="not-a-list"),
    pytest.param(None, [{"text": "only nested"}], False, id="missing-top-level"),
])
def test_new_child_final_omits_only_exact_nonempty_owner_word_lists(drive, words, nested, omit):
    from ouroboros.owner_words import ABSENT_FIELD, FIELD, ROOM_FIELD
    from ouroboros.utils import machine_json

    room = [{"text": "room source"}]
    top = {FIELD: words} if words is not None else {ABSENT_FIELD: "system"}
    metadata = {FIELD: nested, ROOM_FIELD: room, "other_fact": "keep"}
    tr.write_task_result(drive, "child", tr.STATUS_RUNNING, delegation_role="subagent", parent_task_id="parent",
                         root_task_id="parent", metadata=metadata, **top, **{ROOM_FIELD: room})
    tr.write_task_result(drive, "child", tr.STATUS_INTERRUPTED, metadata=metadata)
    assert machine_json(tr.load_task_result(drive, "child")["metadata"]) == machine_json(metadata)

    # Finalization supplies metadata but no top-level lists: compare the actual merged document, not the patch.
    tr.write_task_result(drive, "child", tr.STATUS_COMPLETED, result="answer", metadata=metadata)
    stored = tr.load_task_result(drive, "child")
    assert stored[ROOM_FIELD] == room and ROOM_FIELD not in stored["metadata"]
    for field, value in top.items():
        assert machine_json(stored[field]) == machine_json(value)
    if omit:
        assert FIELD not in stored["metadata"]
    else:
        assert machine_json(stored["metadata"][FIELD]) == machine_json(nested)
    assert stored["metadata"]["other_fact"] == "keep" and stored["result"] == "answer"
    assert set(metadata) == {FIELD, ROOM_FIELD, "other_fact"}  # not stripped from the caller's live snapshot


def test_first_terminal_replacement_does_not_reinstate_live_metadata(drive):
    from ouroboros.owner_words import FIELD, ROOM_FIELD, task_governing_words

    live = {FIELD: [{"source": "origin_message", "text": "earlier"}], ROOM_FIELD: []}
    tr.write_task_result(drive, "child", tr.STATUS_RUNNING, delegation_role="subagent", parent_task_id="p",
                         root_task_id="p", metadata=live, **{ROOM_FIELD: [{"text": "current"}]})
    assert task_governing_words(tr.load_task_result(drive, "child"))[0]
    tr.write_task_result(drive, "child", tr.STATUS_COMPLETED, metadata={"worker_fact": 1})
    final = tr.load_task_result(drive, "child", strict=True)
    assert final[ROOM_FIELD] == [{"text": "current"}]
    assert final["metadata"] == {"worker_fact": 1} and not task_governing_words(final)[0]


def test_replica_word_projection_compares_long_plain_text_without_reencoding(monkeypatch):
    from ouroboros import post_task_checkpoint as checkpoint
    from ouroboros.owner_words import FIELD

    def words():
        return [{"text": "long text " * 6000, "reply": None, "file": [{"id": 7, "sent": True}]}]

    canonical = {"task_id": "child", "status": "completed", "delegation_role": "subagent", FIELD: words()}
    overlay = {"metadata": {FIELD: words(), "other_fact": "keep"}}
    monkeypatch.setattr(checkpoint, "machine_json", lambda value: pytest.fail("encoded an exact plain copy"))
    checkpoint.project_terminal_owner_word_copies(canonical, overlay)
    assert canonical[FIELD] == words()
    assert overlay["metadata"] == {"other_fact": "keep"}


def test_running_to_failed_without_metadata_compacts_nested_owner_word_copies(drive):
    """A supervisor exhausting crash retries only sends failure fields at the first terminal write."""
    from ouroboros.owner_words import FIELD, ROOM_FIELD, ROOM_GAPS_FIELD

    words = {FIELD: [{"text": "source", "attachments": [{"ordinal": 1}]}], ROOM_FIELD: [{"text": "room"}],
             ROOM_GAPS_FIELD: ["[Host fact: a mark could not be read here (OSError).]"]}
    metadata = {**words, "other_fact": "keep"}
    tr.write_task_result(drive, "child", tr.STATUS_RUNNING, delegation_role="subagent", parent_task_id="parent",
                         root_task_id="parent", metadata=metadata, **words)
    assert tr.load_task_result(drive, "child")["metadata"] == metadata
    tr.write_task_result(drive, "child", tr.STATUS_FAILED, result="Worker retries exhausted")
    final = tr.load_task_result(drive, "child", strict=True)
    assert final["status"] == tr.STATUS_FAILED
    assert {key: final[key] for key in words} == words
    assert final["metadata"] == {"other_fact": "keep"}


@pytest.mark.parametrize("legacy_child", [False, True], ids=["new-root", "existing-child-final"])
def test_terminal_owner_word_copies_leave_roots_and_legacy_nested_values_alone(drive, legacy_child):
    from ouroboros.owner_words import FIELD, ROOM_FIELD, ROOM_GAPS_FIELD

    words = {FIELD: [{"text": "source"}], ROOM_FIELD: [{"text": "room"}],
             ROOM_GAPS_FIELD: ["[Host fact: a mark could not be read here (OSError).]"]}
    if legacy_child:
        seed_result(drive, "t", {
            "status": tr.STATUS_COMPLETED, "delegation_role": "subagent", "parent_task_id": "p", "root_task_id": "p",
            "metadata": words, **words,
        })
        tr.write_task_result(drive, "t", tr.STATUS_COMPLETED, metadata={**words, "review_note": "late"})
        # Enrichment from a producer already holding one copy must not rewrite the old final's nested paths.
        tr.write_task_result(drive, "t", tr.STATUS_COMPLETED, metadata={"review_note": "late"})
    else:
        tr.write_task_result(drive, "t", tr.STATUS_COMPLETED, delegation_role="root",
                             metadata={**words, "review_note": "late"}, **words)
    assert tr.load_task_result(drive, "t")["metadata"] == {**words, "review_note": "late"}


@pytest.mark.parametrize(("terminal", "previous"), [
    pytest.param(tr.STATUS_COMPLETED, None, id='completed-None'),
    pytest.param(tr.STATUS_FAILED, tr.STATUS_RUNNING, id='failed-running'),
    pytest.param(tr.STATUS_CANCELLED, None, id='cancelled-None'),
    pytest.param(tr.STATUS_REJECTED_DUPLICATE, tr.STATUS_RUNNING, id='rejected_duplicate-running'),
])
def test_first_accepted_root_terminal_write_originates_projection_debt(drive, previous, terminal):
    if previous is not None:
        tr.write_task_result(drive, "root", previous)
    stored = tr.write_task_result(drive, "root", terminal)
    assert stored["canonical_terminal_projection_origin"] == "terminal_transition"
    assert "canonical_terminal_projection_ready" not in stored
    assert tr.load_task_result(drive, "root", strict=True) == stored
    enriched = tr.write_task_result(drive, "root", terminal,
                                   canonical_terminal_projection_origin=None, result="enriched")
    assert enriched["canonical_terminal_projection_origin"] == "terminal_transition"


@pytest.mark.parametrize("lineage", [
    {"parent_task_id": "parent", "root_task_id": "parent", "delegation_role": "subagent"},
    {"metadata": {"parent_task_id": "parent", "root_task_id": "parent", "delegation_role": "subagent"}},
    {"root_task_id": "other"},
])
def test_child_or_unproven_lineage_cannot_originate_projection_debt(drive, lineage):
    tr.write_task_result(drive, "child", tr.STATUS_RUNNING, **lineage)
    stored = tr.write_task_result(drive, "child", tr.STATUS_COMPLETED,
                                 canonical_terminal_projection_origin="terminal_transition")
    assert "canonical_terminal_projection_origin" not in stored


def test_root_retry_transition_uses_merged_lineage(drive):
    tr.write_task_result(drive, "retry", tr.STATUS_RUNNING, root_task_id="logical-root",
                        parent_task_id="", delegation_role="root", original_task_id="previous",
                        timeout_retry_from="previous")
    stored = tr.write_task_result(drive, "retry", tr.STATUS_COMPLETED)
    assert stored["canonical_terminal_projection_origin"] == "terminal_transition"


@pytest.mark.parametrize("projector", ["plain", "replica", "enrichment"])
def test_terminal_enrichment_cannot_adopt_a_historical_result(drive, projector):
    from ouroboros.post_task_checkpoint import project_replica_task_result_fields

    seed_result(drive, "historical", {"_schema_version": tr.TASK_RESULT_SCHEMA_VERSION,
                               "task_id": "historical", "status": tr.STATUS_COMPLETED})

    def enrich(_current, fields):
        return {**fields, "canonical_terminal_projection_origin": "terminal_transition"}

    reducer = {"plain": None, "replica": project_replica_task_result_fields, "enrichment": enrich}[projector]
    stored = tr.write_task_result(drive, "historical", tr.STATUS_COMPLETED, result="refreshed",
                                 canonical_terminal_projection_origin="terminal_transition",
                                 _field_projector=reducer)
    assert stored["result"] == "refreshed"
    assert "canonical_terminal_projection_origin" not in stored
    # A rejected lifecycle write cannot create provenance either.
    assert tr.write_task_result(drive, "historical", tr.STATUS_FAILED,
                                canonical_terminal_projection_origin="terminal_transition") == stored


def test_replica_cannot_supply_terminal_origin_to_an_effective_read():
    from ouroboros.post_task_checkpoint import project_replica_task_result_fields

    replica = {"canonical_terminal_projection_origin": "terminal_transition", "result": "worker"}
    assert project_replica_task_result_fields({}, replica) == {"result": "worker"}


def test_replica_projector_keeps_terminal_lifecycle_guard(drive):
    from ouroboros.post_task_checkpoint import project_replica_task_result_fields

    tr.write_task_result(drive, "t", tr.STATUS_CANCELLED, result="cancelled")
    result = tr.write_task_result(
        drive,
        "t",
        tr.STATUS_COMPLETED,
        _field_projector=project_replica_task_result_fields,
        result="late child",
    )
    assert result["status"] == tr.STATUS_CANCELLED
    assert result["result"] == "cancelled"


def test_writer_selects_current_review_before_locked_projector(drive):
    panel = {"surface": "task_acceptance", "panel_id": "p", "panel_index": 0,
             "task_attempt": 1, "publication_revision": 2, "superseded": True,
             "aggregate_signal": "FAIL", "applied_source_ref": {"path": "original"}}
    tr.write_task_result(drive, "review", tr.STATUS_COMPLETED, review_projection={"panels": [panel]})
    stale = {**panel, "superseded": False, "aggregate_signal": "PASS",
             "applied_source_ref": {"path": "stale"}}
    calls = []

    def project(current, fields):
        from ouroboros import store
        with pytest.raises(store.StoreBusy):  # the projector runs inside the write transaction
            with store.open_store(drive, write=True, wait_sec=0.0):
                pass
        assert fields["review_projection"] == current["review_projection"] == {"panels": [panel]}
        calls.append(True)
        return {**fields, "status": current["status"], "review_projection": {
            "panels": [{**fields["review_projection"]["panels"][0],
                        "applied_source_ref": {"path": "promoted"}}]}}

    saved = tr.write_task_result(drive, "review", tr.STATUS_RUNNING,
                                 review_projection={"panels": [stale]}, _field_projector=project)
    assert calls == [True]
    assert saved["status"] == tr.STATUS_COMPLETED
    assert saved["review_projection"] == {"panels": [{**panel, "applied_source_ref": {"path": "promoted"}}]}


def test_cancel_requested_blocks_running_but_allows_cancelled(drive):
    tr.write_task_result(drive, "t", tr.STATUS_CANCEL_REQUESTED)
    tr.write_task_result(drive, "t", tr.STATUS_RUNNING)
    assert _status(drive, "t") == tr.STATUS_CANCEL_REQUESTED
    tr.write_task_result(drive, "t", tr.STATUS_CANCELLED, result="done")
    assert _status(drive, "t") == tr.STATUS_CANCELLED


def test_legacy_cancel_latch_yields_to_natural_completion(drive):
    # Phase A (owner 4=A): natural completion WINS. A worker finishing after a
    # LEGACY cancel latch flips the task to "completed" and keeps its result —
    # cancel means "stop spending", never "discard the result".
    tr.write_task_result(drive, "t", tr.STATUS_CANCEL_REQUESTED)
    tr.write_task_result(drive, "t", tr.STATUS_COMPLETED, result="late success")
    assert _status(drive, "t") == tr.STATUS_COMPLETED
    # ...and once completed, a late cancelled write is refused (sticky terminal).
    tr.write_task_result(drive, "t", tr.STATUS_CANCELLED)
    assert _status(drive, "t") == tr.STATUS_COMPLETED
    # A legacy latch still advances to the real teardown outcome when no natural
    # completion raced it.
    tr.write_task_result(drive, "u", tr.STATUS_CANCEL_REQUESTED)
    tr.write_task_result(drive, "u", tr.STATUS_CANCELLED)
    assert _status(drive, "u") == tr.STATUS_CANCELLED


def test_completed_result_survives_a_late_cancellation(drive):
    # Phase A: the explicit-cancellation completed-overwrite is REMOVED. A late
    # cancel must neither flip the status nor strip the completed payload
    # (discarding a kept result is a separate explicit parent action).
    tr.write_task_result(
        drive,
        "won-race",
        tr.STATUS_COMPLETED,
        result="real child result",
        final_answer="real answer",
        trace_summary="real trace",
        artifacts=[{"name": "real.txt"}],
        artifact_bundle={"status": "ready"},
        outcome_axes={"objective": {"status": "solved"}},
        review_evidence={"verdict": "PASS"},
        root_phase_checkpoint={"post_task_synthesis": "completed"},
        cost_usd=1.25,
        parent_task_id="parent",
    )
    tr.write_task_result(
        drive, "won-race", tr.STATUS_CANCELLED, result="owner cancelled",
    )
    kept = tr.load_task_result(drive, "won-race")
    assert kept["status"] == tr.STATUS_COMPLETED
    assert kept["result"] == "real child result"
    assert kept["final_answer"] == "real answer"
    assert kept["artifacts"] == [{"name": "real.txt"}]
    # ABI-3 fix-round-2: stored under the honest name only (the write above
    # used the legacy kwarg — deprecated-wins honored it, then stripped it).
    assert kept["accounted_upper_bound_usd"] == 1.25
    assert "cost_usd" not in kept

    tr.write_task_result(drive, "failed", tr.STATUS_FAILED, result="real failure")
    tr.write_task_result(drive, "failed", tr.STATUS_CANCELLED)
    assert _status(drive, "failed") == tr.STATUS_FAILED


def test_normal_forward_progress_and_retry(drive):
    tr.write_task_result(drive, "t", tr.STATUS_SCHEDULED)
    tr.write_task_result(drive, "t", tr.STATUS_RUNNING)
    tr.write_task_result(drive, "t", tr.STATUS_INTERRUPTED)  # pre-requeue
    tr.write_task_result(drive, "t", tr.STATUS_RUNNING)      # retry
    tr.write_task_result(drive, "t", tr.STATUS_COMPLETED)
    assert _status(drive, "t") == tr.STATUS_COMPLETED


def test_updated_at_is_written(drive):
    tr.write_task_result(drive, "t", tr.STATUS_SCHEDULED)
    assert tr.load_task_result(drive, "t").get("updated_at")


def test_a_busy_store_never_falls_back_to_an_unlocked_authoritative_write(
    drive, monkeypatch,
):
    """A busy store preserves prior lifecycle truth instead of accepting stale state."""
    from ouroboros.store import StoreBusy
    tr.write_task_result(drive, "locked", tr.STATUS_RUNNING, result="working")

    def _busy(*_args, **_kwargs):
        raise StoreBusy("held by concurrent writer")

    monkeypatch.setattr(tr, "patch_document", _busy)
    with pytest.raises(StoreBusy, match="concurrent writer"):
        tr.write_task_result(drive, "locked", tr.STATUS_COMPLETED, result="done")

    stored = tr.load_task_result(drive, "locked")
    assert stored["status"] == tr.STATUS_RUNNING
    assert stored["result"] == "working"


def test_llm_project_name_uses_cleaned_model_title():
    """v6.40: the real LLM naming path returns the model's title run through clean_model_title
    (lexical clean — strips wrapping quotes, P5), not the raw model string."""
    from ouroboros import project_naming

    class _FakeClient:
        def chat(self, **kw):
            return ({"content": '"Cyber Racing Arena"'}, {"cost": 0.0})

    name = project_naming.llm_project_name(
        "build me a top-down neon racing game", llm_client=_FakeClient(),
    )
    assert name == "Cyber Racing Arena", f"expected cleaned title, got {name!r}"


def test_read_paths_create_nothing_under_a_never_provisioned_root(tmp_path):
    """A READ/LIST of a root that does not exist answers empty and materialises nothing (no
    ``task_results`` directory, no store); a WRITE provisions the store, not the directory."""
    from ouroboros import store
    root = tmp_path / "never_provisioned"
    assert tr.list_task_results(root) == []
    assert tr.load_task_result(root, "missing") is None
    assert not root.exists(), "read must not create the root"
    tr.write_task_result(root, "t", tr.STATUS_SCHEDULED)
    assert store.store_path(root).is_file() and not (root / "task_results").exists()
    assert tr.load_task_result(root, "t")["status"] == tr.STATUS_SCHEDULED


def test_read_with_stub_root_leaks_no_cwd_dir(tmp_path, monkeypatch):
    """The exact pollution repro: a MagicMock-derived root (``MagicMock/mock``) reaching a
    READ scan must not create a ``MagicMock`` tree in the cwd."""
    import pathlib
    from unittest.mock import MagicMock

    monkeypatch.chdir(tmp_path)
    stub_root = pathlib.Path(MagicMock()).parent  # == Path("MagicMock/mock")
    assert tr.list_task_results(stub_root) == []
    assert tr.load_task_result(stub_root, "x") is None
    leaked = [p.name for p in pathlib.Path(".").iterdir() if "MagicMock" in p.name]
    assert leaked == [], f"read scan leaked mock-named paths: {leaked}"


def test_turn_namer_persists_name_on_already_terminal_task(tmp_path, monkeypatch):
    """v6.40.0 #1: the turn namer must persist ``suggested_name`` even when the task
    already raced to a terminal status — it enriches under the CURRENT status instead of a
    regressing RUNNING write (which the monotonic guard would drop, losing the convert-reuse
    name)."""
    import threading
    import time

    from ouroboros import project_naming

    tr.write_task_result(tmp_path, "t", tr.STATUS_COMPLETED, result="fast done")
    monkeypatch.setattr(project_naming, "llm_project_name", lambda *a, **k: "Nice Title")
    project_naming.spawn_turn_namer(tmp_path, "t", "build me a thing")
    for _ in range(100):  # join the daemon namer thread (best-effort, bounded)
        if not any(th.name == "namer-t" for th in threading.enumerate()):
            break
        time.sleep(0.02)
    r = tr.load_task_result(tmp_path, "t")
    assert r["status"] == tr.STATUS_COMPLETED, "namer must NOT regress a terminal task to running"
    assert r.get("suggested_name") == "Nice Title", "suggested_name must survive on a terminal task"
    assert r.get("model_coined_name") == "Nice Title"
    from ouroboros.post_task_checkpoint import project_replica_task_result_fields

    overlay = project_replica_task_result_fields(r, {**r, "suggested_name": "Old preview", "model_coined_name": None})
    combined = {**r, **overlay}
    assert project_naming.captured_project_title([combined]) == ("Nice Title", "stored_model_name")
    tr.write_task_result(tmp_path, "t", tr.STATUS_COMPLETED, suggested_name="A later display title")
    tr.write_task_result(tmp_path, "t", tr.STATUS_COMPLETED, suggested_name="Nice Title")
    assert not tr.load_task_result(tmp_path, "t").get("model_coined_name")


def test_turn_namer_late_settlement_refreshes_cost_without_late_name(tmp_path, monkeypatch):
    """A provider thread outliving the cosmetic deadline still closes accounting only."""
    import threading
    import time

    from ouroboros import agent_task_pipeline, project_naming, usage_accounting

    tr.write_task_result(
        tmp_path,
        "late-root",
        tr.STATUS_COMPLETED,
        root_task_id="late-root",
        accounted_upper_bound_usd=0.0,
        cost_final=True,
        root_phase_checkpoint={"post_task_synthesis": "completed"},
    )
    entered = threading.Event()
    release = threading.Event()

    def late_paid_name(*_args, **_kwargs):
        entered.set()
        assert release.wait(2)
        attempt = usage_accounting.reserve_attempt(usage_accounting.AttemptRequest(
            model="openai/gpt-5.2",
            provider="openai",
            reservation_usd=0.25,
            drive_root=tmp_path,
            task_id="late-root",
            root_task_id="late-root",
            global_limit_usd=5.0,
            root_limit_usd=5.0,
        ))
        usage_accounting.mark_dispatched(attempt)
        usage_accounting.settle_attempt(attempt, {}, cost_usd=0.25, cost_final=True)
        return "Too Late"

    monkeypatch.setattr(project_naming, "llm_project_name", late_paid_name)
    monkeypatch.setattr(project_naming, "_naming_timeout_sec", lambda: -29.98)
    broadcasts = []
    project_naming.spawn_turn_namer(
        tmp_path, "late-root", "build a thing", broadcast=broadcasts.append,
    )
    assert entered.wait(1)
    for _ in range(100):
        if not any(th.name == "namer-late-root" for th in threading.enumerate()):
            break
        time.sleep(0.01)
    assert not any(th.name == "namer-late-root" for th in threading.enumerate())

    release.set()
    # The subject is that the late settlement's refresh LANDS, not how fast: the
    # detached thread runs reserve → dispatch → settle → cost reconstruction →
    # locked task-result write, each a real lock cycle with fsyncs, and the
    # Windows full-test leg took longer than a 2 s poll twice out of five runs
    # (d0bb839e, 5fbdabd3) while green on the others. A refresh that never lands
    # still fails here — after a bound wide enough for a loaded runner.
    started = time.monotonic()
    for _ in range(2000):
        stored = tr.load_task_result(tmp_path, "late-root")
        if stored.get("accounted_upper_bound_usd") == 0.25:
            break
        time.sleep(0.01)
    stored = tr.load_task_result(tmp_path, "late-root")
    assert stored["accounted_upper_bound_usd"] == 0.25, f"no refresh after {time.monotonic() - started:.1f}s"
    assert stored["accounted_upper_bound_usd_with_children"] == 0.25
    assert stored["cost_final"] is True
    assert stored.get("suggested_name") is None
    assert broadcasts == []
    assert agent_task_pipeline._root_post_task_already_completed(
        type("Env", (), {"drive_root": tmp_path})(),
        {"id": "late-root", "root_task_id": "late-root"},
    )
