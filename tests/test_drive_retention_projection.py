"""Drive pruning selects small current facts before reading possible candidates."""
from __future__ import annotations

import json
import os
import time
import contextlib
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from ouroboros import headless, retention, store, store_import, task_store
from ouroboros.task_results import write_task_result
from tests.test_review_collection_index import _legacy_store, _old_replace
from tests.test_store import document, publish
from tests.test_store_import import write_result

NOW = datetime(2026, 10, 16, tzinfo=timezone.utc).timestamp()
OLD = "2026-10-01T00:00:00+00:00"
YOUNG = "2026-10-16T00:00:00+00:00"
FUTURE = "2026-11-01T00:00:00+00:00"


def _layout(root, kind, task_id):
    if kind == "headless":
        drive = headless.prepare_task_drive(root, task_id, "empty")
        return drive.parent, drive, headless.prune_headless_task_drives
    drive = root / "task_drives" / task_id
    drive.mkdir(parents=True)
    return drive, drive, headless.prune_task_drives


def _flag(root, task_id):
    with store.open_store(root, write=False) as txn:
        return txn.row(task_id, "drive_retention_at", "write_seq")


def _body_spy(monkeypatch):
    real, reads = store.Txn.body_text, []

    def body(txn, task_id):
        raw = real(txn, task_id)
        reads.append((task_id, 0 if raw is None else len(raw)))
        return raw

    monkeypatch.setattr(store.Txn, "body_text", body)
    return reads


@pytest.mark.parametrize(("count", "size", "kind"), [(3, 128, "headless"), (70, 100_000, "direct")])
def test_real_writer_young_and_nonterminal_bodies_are_not_read_on_either_pass(
        tmp_path, monkeypatch, kind, count, size):
    root = tmp_path / "data"
    for i in range(count):
        task_id = f"task-{i:03}"
        _directory, drive, prune = _layout(root, kind, task_id)
        write_task_result(root, task_id, "running" if i % 2 else "completed",
                          ts=YOUNG, result="x" * size, child_drive_root=str(drive))
    with store.open_store(root, write=False) as txn:
        before = txn.revision()
    reads = _body_spy(monkeypatch)
    for _pass in range(2):
        report = prune(root, retention_days=7, now=NOW, live=lambda _: False)
        assert report["scanned"] == count
        assert not report["pruned"] and not report["errors"]
        assert len(report["skipped"]) == count
    assert reads == [], "cost must not grow with skipped body size or count"
    with store.open_store(root, write=False) as txn:
        assert txn.revision() == before, "known hints add no periodic writes"


@pytest.mark.parametrize(("fields", "removed", "kind"), [
    pytest.param({"artifact_finalized_at": FUTURE, "completed_at": OLD, "ts": OLD}, False, "headless", id='fields0-False-headless'),
    pytest.param({"artifact_finalized_at": "bad", "completed_at": OLD, "ts": FUTURE}, True, "direct", id='fields1-True-direct'),
    pytest.param({"artifact_finalized_at": "", "completed_at": "bad",
      "finished_at": "2026-10-01T00:00:00", "ts": FUTURE}, True, "headless", id='fields2-True-headless'),
    pytest.param({"artifact_finalized_at": OLD, "completed_at": FUTURE, "ts": FUTURE}, True, "direct", id='fields3-True-direct'),
    pytest.param({"artifact_finalized_at": "bad", "completed_at": "bad",
      "finished_at": "bad", "ts": "bad"}, True, "headless", id='fields4-True-headless'),
    pytest.param({"ts": YOUNG}, False, "direct", id='fields5-False-direct'),
])
def test_exact_precedence_naive_utc_invalid_dates_and_layout_mtime(
        tmp_path, kind, fields, removed):
    root = tmp_path / "data"
    directory, drive, prune = _layout(root, kind, "task")
    publish(root, document("task", child_drive_root=str(drive), **fields))
    old = NOW - 20 * 86400
    os.utime(directory, (old, old))
    report = prune(root, retention_days=7, now=NOW, live=lambda _: False)
    assert not report["errors"], report
    assert bool(report["pruned"]) is removed
    assert directory.exists() is not removed


@pytest.mark.parametrize("kind", ["headless", "direct"])
def test_zero_days_and_cancelled_subagent_exemption_remain_real_settlements(tmp_path, kind):
    root = tmp_path / "data"
    rows = []
    for task_id, status, role, date in (
        ("before-now", "completed", "root", OLD),
        ("cancelled-child", "cancelled", "subagent", FUTURE),
        ("cancelled-root", "cancelled", "root", FUTURE),
    ):
        _directory, drive, prune = _layout(root, kind, task_id)
        rows.append(document(task_id, status, delegation_role=role,
                             child_drive_root=str(drive), ts=date))
    publish(root, *rows)
    report = prune(root, retention_days=0, now=NOW, live=lambda _: False)
    assert {row["task_id"] for row in report["pruned"]} == {"before-now", "cancelled-child"}
    assert report["skipped"] == [{"task_id": "cancelled-root", "reason": "younger_than_retention"}]


@pytest.mark.parametrize("kind", ["headless", "direct"])
def test_hint_race_is_rechecked_against_current_body_before_settlement(tmp_path, monkeypatch, kind):
    root = tmp_path / "data"
    directory, drive, prune = _layout(root, kind, "task")
    write_task_result(root, "task", "completed", ts=OLD, child_drive_root=str(drive))
    real = task_store.drive_retention_facts

    def select_then_enrich(*args, **kwargs):
        facts = real(*args, **kwargs)
        write_task_result(root, "task", "completed", artifact_finalized_at=FUTURE)
        return facts

    monkeypatch.setattr(task_store, "drive_retention_facts", select_then_enrich)
    report = prune(root, retention_days=7, now=NOW, live=lambda _: False)
    assert directory.is_dir() and not report["pruned"]
    assert report["skipped"] == [{"task_id": "task", "reason": "younger_than_retention"}]


@pytest.mark.parametrize("tier", [store.TIER_ENFORCED, store.TIER_NAME])
def test_schema_upgrade_is_lazy_and_old_writer_replace_invalidates_hint(tmp_path, monkeypatch, tier):
    root = tmp_path / "data"
    directory, drive, prune = _layout(root, "direct", "task")
    row = document("task", ts=YOUNG, child_drive_root=str(drive), result="old answer" * 1000)
    _legacy_store(root, row, owned_root=tmp_path, tier=tier, shape="v3")
    reads = _body_spy(monkeypatch)
    store_import.upgrade_current_schema(root)
    assert _flag(root, "task") == (None, 1)
    assert reads == [], "new projection must not backfill bodies during DDL"
    report = prune(root, retention_days=7, now=NOW, live=lambda _: False)
    assert not report["pruned"] and len(reads) == 1
    assert _flag(root, "task") == (retention.task_result_retention_at(row), 1)
    reads.clear()
    prune(root, retention_days=7, now=NOW, live=lambda _: False)
    assert reads == []
    # A real predecessor REPLACE uses only its own columns. Meta remains current,
    # yet the replacement must lose the new scalar instead of retaining old age.
    newer = {**row, "artifact_finalized_at": OLD}
    with store.open_store(root, write=True) as txn:
        _old_replace(txn.conn, newer, known=(
            "has_owner_questions", "review_collection_pending", "plan_collection_pending"))
        assert txn.meta("schema_version") == store.SCHEMA_VERSION
    assert _flag(root, "task") == (None, 2)
    store_import.upgrade_current_schema(root)
    assert _flag(root, "task") == (None, 2)
    assert prune(root, retention_days=7, now=NOW, live=lambda _: False)["pruned"]
    assert not directory.exists()


def test_legacy_classification_is_off_lock_and_cas_keeps_a_racing_writer(tmp_path, monkeypatch):
    root = tmp_path / "data"
    directory, drive, prune = _layout(root, "direct", "task")
    row = document("task", ts=OLD, child_drive_root=str(drive))
    _legacy_store(root, row, owned_root=tmp_path, shape="v3")
    store_import.upgrade_current_schema(root)
    original, touched = retention.task_result_retention_at, []

    def classify(document):
        if not touched:
            touched.append(True)
            # Another connection's actual write cannot commit under a held read lock.
            with monkeypatch.context() as patch:
                patch.setattr(retention, "task_result_retention_at", original)
                with store.open_store(root, write=True, wait_sec=0) as txn:
                    txn.store_task({**document, "artifact_finalized_at": FUTURE})
        return original(document)

    monkeypatch.setattr(retention, "task_result_retention_at", classify)
    report = prune(root, retention_days=7, now=NOW, live=lambda _: False)
    assert touched and directory.is_dir() and not report["pruned"]
    assert _flag(root, "task") == (
        original({**row, "artifact_finalized_at": FUTURE}), 2)


def test_imported_projection_and_quarantined_missing_invalid_outcomes(tmp_path):
    root = tmp_path / "data"
    for task_id in ("admitted", "missing", "legacy", "invalid"):
        _directory, drive, prune = _layout(root, "direct", task_id)
        if task_id == "admitted":
            write_result(root, document(task_id, ts=YOUNG, child_drive_root=str(drive)))
        elif task_id == "legacy":
            path = root / "task_results" / f"{task_id}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"task_id": task_id, "status": "completed"}), encoding="utf-8")
    store_import.ensure_current_store(root, with_children=False)
    task_store.patch_document(root, "invalid", lambda _: document("invalid", status="", ts=YOUNG))
    report = prune(root, retention_days=7, now=NOW, live=lambda _: False)
    assert not report["pruned"] and not report["errors"]  # an unreadable row holds its own drive, no pass error
    assert {row["task_id"]: row["reason"] for row in report["skipped"]} == {
        "admitted": "younger_than_retention", "missing": "task_not_terminal",
        "legacy": "task_result_unreadable", "invalid": "task_result_unreadable"}
    assert _flag(root, "admitted")[0] == retention.task_result_retention_at(document("admitted", ts=YOUNG))


@pytest.mark.parametrize("kind", ["headless", "direct"])
def test_unavailable_selector_falls_back_to_strict_real_pruner(tmp_path, monkeypatch, kind):
    root = tmp_path / "data"
    directory, drive, prune = _layout(root, kind, "task")
    write_task_result(root, "task", "completed", ts=OLD, child_drive_root=str(drive))

    def unavailable(*_args, **_kwargs):
        raise store.StoreBusy("selector unavailable")

    monkeypatch.setattr(task_store, "drive_retention_facts", unavailable)
    report = prune(root, retention_days=7, now=NOW, live=lambda _: False)
    assert report["pruned"] and not report["errors"] and not directory.exists()


@pytest.mark.parametrize("kind", ["headless", "direct"])
def test_budget_counts_settlements_only_cursor_wraps_and_stop_defers(tmp_path, kind):
    root = tmp_path / "data"
    for task_id, date in (("a", OLD), ("b", YOUNG), ("c", OLD)):
        _directory, drive, prune = _layout(root, kind, task_id)
        write_task_result(root, task_id, "completed", ts=date, child_drive_root=str(drive))
    first = prune(root, retention_days=7, now=NOW, live=lambda _: False, budget=1, after="b")
    assert [row["task_id"] for row in first["pruned"]] == ["c"]
    assert first["cursor"] == "c" and first["deferred"] == ["a"]
    assert first["skipped"] == [{"task_id": "b", "reason": "younger_than_retention"}]
    closed = prune(root, retention_days=7, now=NOW, live=lambda _: False, stop=lambda: True, after="c")
    assert not closed["pruned"] and closed["deferred"] == ["a"]
    assert closed["cursor"] == "c"
    last = prune(root, retention_days=7, now=NOW, live=lambda _: False, budget=1, after="c")
    assert [row["task_id"] for row in last["pruned"]] == ["a"]


def _families(root, works):
    """Finished helpers with direct drives, ids given per work, and each work's own finished root."""
    for lead, helpers in works.items():
        write_task_result(root, lead, "completed", ts=OLD)
        for task in helpers:
            _directory, drive, prune = _layout(root, "direct", task)
            lineage = {} if task == lead else {"parent_task_id": lead, "root_task_id": lead, "delegation_role": "subagent"}
            write_task_result(root, task, "completed", ts=OLD, child_drive_root=str(drive), **lineage)
    return prune


def test_a_lap_goes_family_by_family_resumes_inside_one_and_wraps(tmp_path, monkeypatch):
    """Two works whose helpers' ids interleave, every drive kept by a settlement double, so that the population stands and
    the order alone is seen: a work's drives in one run, the cursor resuming inside it, then the next work, then the first
    again. A task id alone, what an older body left, is that root's own place in the lap. A pass out of time ends after
    the attempt it is at, with its place recorded."""
    from ouroboros import drive_pruning, task_custody

    root, attempted = tmp_path / "data", []
    prune = _families(root, {"lead": ["a", "c", "e", "g", "lead"], "lead-2": ["b", "d", "f"]})
    monkeypatch.setattr(task_custody, "settle_child_drive", lambda _parent, task, _drive, **_kwargs: (
        attempted.append(task), {"status": "retained", "reason": "custody_busy", "published": 0})[1])

    def turn(after):
        attempted.clear()
        cursor = prune(root, retention_days=7, now=NOW, live=None, budget=3, after=after)["cursor"]
        return "".join(task[0] for task in attempted), cursor

    assert turn("") == ("ace", "lead/e")
    assert turn("lead/e") == ("glb", "lead-2/b")
    assert turn("lead-2/b") == ("dfa", "lead/a")
    assert turn("lead/a") == ("ceg", "lead/g")
    assert turn("lead") == ("bdf", "lead-2/f"), "after the root's own drive comes the next work"
    monkeypatch.setattr(drive_pruning, "DRIVE_PASS_SEC", -1.0)
    assert turn("lead/e") == ("g", "lead/g"), "one attempt at least, or a slow selection would never let it move on"


def test_a_pass_stopped_in_its_first_layout_records_the_place_it_reached(tmp_path, monkeypatch):
    """A Restart stops the pass between two drives. The layout it was at has moved drives and its cursor; losing both
    because the other layout was not begun sent the next process back to the start of a long family."""
    from ouroboros import maintenance_jobs, server_maintenance

    root, stopping = tmp_path / "data", []
    _families(root, {"lead": ["a", "c"]})
    real = headless.prune_task_drives
    monkeypatch.setattr(server_maintenance, "DATA_DIR", root)
    monkeypatch.setattr(server_maintenance, "_stop_requested", lambda _event: bool(stopping))
    monkeypatch.setattr(headless, "prune_headless_task_drives", lambda *_a, **_k: (stopping.append(True), {
        "cursor": "lead/helper", "pruned": [{"task_id": "helper"}], "skipped": [], "errors": [], "arrivals": []})[1])
    monkeypatch.setattr(headless, "prune_task_drives", lambda *args, **kwargs: real(*args, **kwargs))

    server_maintenance._run_drive_custody_pass()

    assert maintenance_jobs.job(root, "drive_settlement")["cursor"]["headless"] == "lead/helper"
    assert (root / "task_drives" / "a").is_dir(), "the layout it had not begun is left as it was"


def test_a_pass_reads_a_family_once_for_all_its_drives(tmp_path, monkeypatch):
    """In name order a pass of three interleaved drives read both trees, and with hundreds of works nearly every drive
    cost a tree of its own. A move still proves its family itself."""
    from ouroboros import drive_use

    root, original, reads = tmp_path / "data", drive_use.tree_facts, []
    prune = _families(root, {"lead": "ace", "lead-2": "bdf"})
    monkeypatch.setattr(drive_use, "tree_facts", lambda *a, **k: (reads.append(a[1]), original(*a, **k))[1])
    report = prune(root, retention_days=7, now=NOW, live=lambda _: False, budget=3)
    assert [row["task_id"] for row in report["pruned"]] == ["a", "c", "e"]
    assert reads == ["lead"] * 4, "one read for the pass, one for each move"


def _paced_layout(root, monkeypatch, names, adopting):
    """Old finished direct drives NAMES, every one kept by a settlement double, so the population stands. A drive of
    ADOPTING first asks the real adoption gate, where each adoption begun meets a busy publisher and outlasts the whole
    allowance. Returns the drives settled and the adoptions begun, in order, and ``turn(state, budget)``: one pass
    that carries the cursor and the rest in STATE, as the server's pass keeps them on its job row."""
    from ouroboros import task_custody, workspace_residual

    publish(root, *(document(name, ts=OLD) for name in names))
    for name in names:
        (root / "task_drives" / name).mkdir(parents=True)
    attempted, begun, ahead = [], [], [0.0]  # ahead: the seconds the gate's clock runs before the real one
    monkeypatch.setattr(workspace_residual, "time", SimpleNamespace(monotonic=lambda: time.monotonic() + ahead[0]))

    def busy_publisher(_root, _drive, task_id, **_kwargs):
        begun.append(task_id)
        ahead[0] += 31.0
        raise task_custody.CustodyBusy("another publisher holds the custody lock")

    def settle(parent, task_id, drive, *, stop=None, adopt_budget=None, **_kwargs):
        attempted.append(task_id)
        reason = "custody_busy"
        if task_id in adopting:
            adopted = workspace_residual.try_adopt_unadopted_drive(parent, drive, task_id, stop=stop, budget=adopt_budget)
            reason = {"adopted": reason, "deferred": "adoption_deferred"}.get(adopted, "child_result_unadopted")
        return {"status": "retained", "reason": reason, "published": 0}

    monkeypatch.setattr(headless, "adopt_child_drive", busy_publisher)
    monkeypatch.setattr(task_custody, "settle_child_drive", settle)

    def turn(state, budget):
        report = headless.prune_task_drives(root, retention_days=7, now=NOW, live=None, budget=budget,
                                            after=state.setdefault("after", ""), rest=state.setdefault("rest", {}))
        state["after"] = report["cursor"]
        return report

    return attempted, begun, turn


def test_three_passes_over_a_large_layout_walk_forward_and_each_begins_with_a_carried_adoption(tmp_path, monkeypatch):
    """200 drives, one in four needing an adoption that outlasts the allowance, 64 attempts a pass. A pass begins one
    adoption; the drives it met after that are carried, not a reason to step back. The next pass begins with the first
    of them (its adoption begun), spends one more attempt on the second, which finds the allowance spent, leaves the
    others carried untouched, and walks on from the cursor with the 62 attempts left. A cursor that stepped back to the
    first untried drive made each pass attempt the window behind it again."""
    names = [f"task{index:04}" for index in range(200)]
    attempted, begun, turn = _paced_layout(tmp_path / "data", monkeypatch, names, set(names[1::4]))
    state, cursors = {}, []
    for _pass in range(3):
        carried = list(state.get("rest", {}).get("untried_adoptions", ()))
        settled, adoptions = len(attempted), len(begun)
        turn(state, 64)
        cursors.append(state["after"])
        if carried:  # the pass begins with the first carried drive and begins its adoption; the others keep their order
            assert attempted[settled] == carried[0] and begun[adoptions:] == [carried[0]], (attempted[settled], carried)
            assert state["rest"]["untried_adoptions"][:len(carried) - 1] == carried[1:]
    assert cursors == ["task0063", "task0125", "task0187"], "the cursor only moves forward"
    assert begun == ["task0001", "task0005", "task0009"]
    assert len(attempted) == 3 * 64 and len(set(attempted)) == 64 + 62 + 62, "a later pass spends two attempts on carried drives"
    assert len(state["rest"]["untried_adoptions"]) == 44 and "basis" not in state["rest"], "carried names are not a rest"


def test_a_run_of_adoptions_longer_than_one_budget_is_walked_past_and_each_carried_drive_gets_its_try(tmp_path, monkeypatch):
    """Twenty drives in a row need an adoption that outlasts the allowance; a pass has eight attempts. The carried turn
    takes two of them (the adoption it begins and the drive that finds the allowance spent), so the walk passes the run
    in 2 + ceil((20 - 8) / (8 - 2)) = 4 passes and reaches the ordinary drives beyond it. The list never holds more
    than one budget of names, and a drive at place p of it has its adoption begun within p + 1 passes."""
    run, beyond = [f"a{index:02}" for index in range(20)], ["z0", "z1", "z2", "z3"]
    attempted, begun, turn = _paced_layout(tmp_path / "data", monkeypatch, run + beyond, set(run))
    state, due, reached = {}, {}, []
    for number in range(1, 13):
        adoptions = len(begun)
        turn(state, 8)
        carried = state["rest"].get("untried_adoptions", [])
        assert len(carried) <= 8, carried
        assert len(begun) == adoptions + 1, "one adoption begun a pass: each outlasts the allowance"
        for name in begun[adoptions:]:
            assert number <= due.pop(name, number), f"{name} waited past its place in the list"
        for place, name in enumerate(carried):
            due.setdefault(name, number + place + 1)
        reached += [number] * (not reached and bool(set(beyond) & set(attempted)))
    assert reached == [4], "the walk passed the run"
    assert set(beyond) <= set(attempted) and not [name for name, last in due.items() if last <= 12]


def test_a_pass_that_looked_at_drives_reports_where_its_seconds_went_and_a_layout_at_rest_nothing(tmp_path):
    """``stage_sec``: pass totals for diagnosis (selection, verdicts, family observation, settlement, the whole pass)."""
    root = tmp_path / "data"
    directory, drive, prune = _layout(root, "direct", "task")
    write_task_result(root, "task", "completed", ts=OLD, child_drive_root=str(drive))
    rest: dict = {}
    moved, walked, rested = (prune(root, retention_days=7, now=NOW, live=lambda _: False, rested={}, rest=rest)
                             for _pass in range(3))
    assert moved["pruned"] and not directory.exists()
    for report in (moved, walked):  # the second pass lists an empty layout and records its rest
        stages = dict(report["stage_sec"])
        assert set(stages) == {"select", "verdicts", "observe", "settle", "pass"} and not report["rested"], report
        assert all(type(seconds) is float and 0 <= seconds == round(seconds, 1) for seconds in stages.values()), stages
        assert stages.pop("pass") >= max(stages.values()), "a stage is a part of the pass"
    assert rested["rested"] and "stage_sec" not in rested and "basis" in rest


@pytest.mark.parametrize("kind", ["headless", "direct"])
def test_related_wait_is_addressed_without_spending_attempts_and_uses_the_work_end(tmp_path, monkeypatch, kind):
    from ouroboros import drive_pruning, drive_use

    root = tmp_path / "data"
    for task in ("a", "b"):
        _directory, drive, prune = _layout(root, kind, task)
        write_task_result(root, task, "cancelled", ts=OLD, child_drive_root=str(drive),
                          parent_task_id="lead", root_task_id="lead", delegation_role="subagent")
    write_task_result(root, "lead", "running", ts=OLD)
    rest, verdicts = {}, {}
    original = drive_use.tree_facts
    reads = []

    def one_tree(*args, **kwargs):
        reads.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(drive_use, "tree_facts", one_tree)
    first = prune(root, retention_days=7, now=NOW, live=lambda _: False, budget=1, rested=verdicts, rest=rest)
    assert first["cursor"] == "" and first["deferred"] == [] and not verdicts
    assert {row["task_id"]: row["reason"] for row in first["skipped"]} == {"a": "related_work_active", "b": "related_work_active"}
    assert reads == ["lead"] and rest["waiting"] == ["a", "b"]
    write_task_result(root, "lead", "completed", _terminal_observed=True, _terminal_observed_at=YOUNG)

    with monkeypatch.context() as patch:
        def no_listing(_path):
            pytest.fail("a change on the related root is served by the addressed wait set")

        patch.setattr(drive_pruning, "_drive_names", no_listing)
        second = prune(root, retention_days=7, now=NOW, live=lambda _: False, rested=verdicts, rest=rest)
        assert second["pruned"] == [] and [row["reason"] for row in second["skipped"]] == ["younger_than_retention"] * 2
        assert rest["youngest"] == NOW
    third = prune(root, retention_days=7, now=NOW + 8 * 86400, live=lambda _: False, rested=verdicts, rest=rest)
    assert {row["task_id"] for row in third["pruned"]} == {"a", "b"}


def test_one_launch_selection_for_multiple_eligible_moves_and_none_under_queue_guard(tmp_path, monkeypatch):
    from ouroboros import launch_custody

    root = tmp_path / "data"
    for task in ("a", "b", "c"):
        _directory, drive, prune = _layout(root, "direct", task)
        write_task_result(root, task, "completed", ts=OLD, child_drive_root=str(drive))
    actual = launch_custody.read_custody
    guarded, seen = False, []

    @contextlib.contextmanager
    def guard():
        nonlocal guarded
        guarded = True
        try:
            yield True
        finally:
            guarded = False

    def read(*args, **kwargs):
        if kwargs.get("watch") is not None:
            assert not guarded
            seen.append(args[0].resolve())
        return actual(*args, **kwargs)

    monkeypatch.setattr(launch_custody, "read_custody", read)
    report = prune(root, retention_days=0, now=NOW, live=lambda _: False, guard=guard)
    assert {row["task_id"] for row in report["pruned"]} == {"a", "b", "c"}, report
    assert seen == [root.resolve()]


def test_waiting_drive_rechecks_address_after_capture_debt_closes_without_task_write(tmp_path, monkeypatch):
    from ouroboros import delegate_custody as custody, drive_pruning

    root = tmp_path / "data"
    _, drive, prune = _layout(root, "direct", "child")
    write_task_result(root, "lead", "completed", ts=OLD)
    write_task_result(root, "child", "completed", ts=OLD, parent_task_id="lead", root_task_id="lead",
                      child_drive_root=str(drive))
    run = {"task_id": "lead", "root_task_id": "lead", "run_id": "run-with-debt",
           "workspace_kind": "directory", "execution_root": str(tmp_path / "capture-workspace")}
    assert custody.emit(root, custody.STARTED, run)
    assert custody.emit(root, custody.SETTLED, {**run, "state": "succeeded"})
    assert custody.emit(root, custody.CAPTURE_JOB_CHANGED, {
        **run, "expected_id": "", "outcome": {"id": "capture", "state": "pending"}})
    rest, verdicts = {}, {}
    kwargs = {"retention_days": 0, "now": NOW, "live": lambda _: False, "rest": rest, "rested": verdicts}
    first = prune(root, **kwargs)
    assert first["cursor"] == "" and rest["waiting"] == ["child"] and not verdicts, first
    assert custody.emit(root, custody.CAPTURE_JOB_CHANGED, {
        **run, "expected_id": "capture", "outcome": {"id": "capture", "state": "consumed"}})

    def no_listing(_path):
        pytest.fail("capture settlement needs the parked address, not a layout walk")

    monkeypatch.setattr(drive_pruning, "_drive_names", no_listing)
    second = prune(root, **kwargs)
    assert [row["task_id"] for row in second["pruned"]] == ["child"], second


def test_stopped_legacy_classification_leaves_null_without_body_reads(tmp_path, monkeypatch):
    root = tmp_path / "data"
    _directory, drive, prune = _layout(root, "direct", "task")
    row = document("task", ts=OLD, child_drive_root=str(drive))
    _legacy_store(root, row, owned_root=tmp_path, shape="v3")
    store_import.upgrade_current_schema(root)
    reads = _body_spy(monkeypatch)
    report = prune(root, retention_days=7, now=NOW, live=lambda _: False, stop=lambda: True)
    assert report["deferred"] == ["task"] and not report["pruned"]
    assert reads == [] and _flag(root, "task") == (None, 1)


@pytest.mark.parametrize("damage", ["missing_body", "invalid_json", "future_schema"])
def test_unclassified_or_missing_bodies_reach_existing_strict_reader(tmp_path, monkeypatch, damage):
    root = tmp_path / "data"
    directory, drive, prune = _layout(root, "direct", "task")
    write_task_result(root, "task", "completed", ts=YOUNG, child_drive_root=str(drive))
    with store.open_store(root, write=True) as txn:
        if damage == "missing_body":
            txn.conn.execute("DELETE FROM task_bodies WHERE task_id='task'")
        else:
            raw = "{bad" if damage == "invalid_json" else json.dumps(
                {**document("task", ts=YOUNG), "_schema_version": 999})
            txn.conn.execute("UPDATE task_bodies SET body=? WHERE task_id='task'", (raw,))
            txn.conn.execute("UPDATE tasks SET drive_retention_at=NULL WHERE task_id='task'")
    reads = _body_spy(monkeypatch)
    report = prune(root, retention_days=7, now=NOW, live=lambda _: False)
    assert directory.exists() and not report["pruned"]
    assert reads and (report["errors"] or report["skipped"])
    if damage == "future_schema":
        # Store admission, not this selector, owns schema policy. A raw edit of
        # an already-admitted row is not re-quarantined by the existing reader.
        assert _flag(root, "task")[0] is None
        assert report["skipped"] == [{"task_id": "task", "reason": "younger_than_retention"}]
    else:
        assert not any(row["reason"] == "younger_than_retention" for row in report["skipped"])


@pytest.mark.parametrize("count,size", [(64, 16_384), (512, 65_536)])
def test_real_selection_cost_is_batched_and_independent_of_skipped_body_bytes(tmp_path, monkeypatch, count, size):
    root = tmp_path / "data"
    for n in range(count):
        _directory, drive, prune = _layout(root, "direct", f"task-{n:04}")
        write_task_result(root, f"task-{n:04}", "completed", ts=YOUNG,
                          result="x" * size, child_drive_root=str(drive))
    real_open, transactions = task_store.open_store, []

    @contextlib.contextmanager
    def observed(*args, **kwargs):
        transactions.append(kwargs.get("write", False))
        with real_open(*args, **kwargs) as txn:
            yield txn

    reads = _body_spy(monkeypatch)
    monkeypatch.setattr(task_store, "open_store", observed)
    started, cpu = time.perf_counter(), time.process_time()
    report = prune(root, retention_days=7, now=NOW, live=lambda _: False)
    elapsed, cpu = time.perf_counter() - started, time.process_time() - cpu
    assert len(report["skipped"]) == count and not report["errors"]
    assert not reads and not any(transactions)
    assert len(transactions) == 2 * ((count + 63) // 64)
    print(json.dumps({"tasks": count, "payload_bytes_each": size,
                      "body_reads": len(reads), "body_chars_read": sum(row[1] for row in reads),
                      "selector_transactions": len(transactions), "elapsed": elapsed, "cpu": cpu}))
    names = [row["task_id"] for row in report["skipped"]]  # name order: that pass walked the whole layout
    for carried in (names[:1], names[63::-1]):  # what a pass left with its adoption untried: one drive, a budget of them
        transactions.clear()
        report = prune(root, retention_days=7, now=NOW, live=lambda _: False, rest={"untried_adoptions": carried})
        walked = [name for name in names if name not in carried]
        assert [row["task_id"] for row in report["skipped"]] == [*carried, *walked], "looked at first, in the order met"
        assert not reads and not any(transactions) and not report["errors"]
        assert len(transactions) == 2 * (1 + (len(walked) + 63) // 64), "one selection for all the carried drives"
