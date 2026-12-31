"""Keyed custody readers: addressed consumers select rows before Python decodes them.

Every check drives a REAL consumer and compares it with the input those readers had
before, every custody row decoded (``delegate_custody.replay``):

* the health invariants' delegated-run lines read ONE selected superset (own, held,
  maybe-unread) behind an ordinary-JSON guard: the same lines for every
  complete/consumed flag pair over nineteen stored values (NaN and ±Infinity, which
  ``machine_json`` writes and Python reads, included), for owner, foreign and
  unattributed readers, snapshot and directory-copy patches and nonfinite unrelated
  facts; another task's run is reduced to the facts the shared owner/run list needs.
  A failed selection reports a gap without replay or a partial list;
* ``delegate_start(root="skill_payload")`` by a second top-level task reads payload
  holders and pending requests in ONE transaction: a holder whose REQUESTED becomes
  STARTED right after that transaction still refuses it, while a deliberately
  two-transaction read lets the start through; live, unsettled-disposed,
  closed-undisposed and pending holders refuse, settled-and-disposed and terminal-owner
  holders release, nonfinite facts never hide a holder and a failed read refuses typed;
* by-id readers (retry, orphan, continuation, hand-over, apply, sleep, the receipt of a read
  answer, the refresh after a disposition, a refused start's folder copy) preserve their
  absence outcomes and the one existing memo seed; a continuation binds one addressed row;
* Python decodes stay equal at 10 and 5,000 unrelated closed rows (SQL still visits them).
"""

from __future__ import annotations

import copy
import inspect
import json
import math
from types import SimpleNamespace

import pytest

from ouroboros import delegate_custody as custody
from ouroboros import delegate_custody_current as current
from ouroboros import store
from tests.test_delegated_skill_payload import (  # noqa: F401  (autouse fixture applies on import)
    _exact_payload_start,
    _owned_gateway_uses_each_test_transport,
    _payload_ctx,
    _seed_skill,
    _StartStub,
)
from tests._cases import case_folders
from tests._health_custody_source import _foreign_source

NAN, INF = float("nan"), float("inf")
_ABSENT = object()
# Nineteen stored flag values: every JSON type, numeric zero and one in each spelling, and
# the nonfinite tokens ``machine_json`` writes (Python reads them; ``json_valid`` does not).
FLAG_VALUES = (_ABSENT, None, False, True, 0, 1, 2, 0.0, 1.0, -0.0, "", "0", "1", "x", [], {}, NAN, INF, -INF)
SETTLED = {"settled": True, "terminal_state": "failed", "settled_at": "2026-10-13T00:00:00Z"}


def _put_many(root, rows):
    """Custody rows exactly as the reducer stores them: ``put_custody`` and its hold column."""
    with store.open_store(root, write=True) as txn:
        for run_id, facts in rows:
            facts = {"run_id": run_id, **facts}
            hold = current.HELD if current._held(current._decode(facts)) else current.CLOSED
            txn.put_custody(run_id, facts, state=hold)


def _stored(root):
    with store.open_store(root, write=False) as txn:
        return [tuple(record) for record in txn.conn.execute(
            "SELECT run_id, state, facts FROM custody_runs ORDER BY run_id")]


def _decodes(monkeypatch):
    """Every RunCustody decode (the Python cost a selection avoids), by run id."""
    seen, real = [], current._decode
    monkeypatch.setattr(current, "_decode", lambda raw: seen.append(raw.get("run_id")) or real(raw))
    return seen


def _seed_health(root):
    """Rows the three health blocks can and cannot name, nonfinite facts included."""
    locator = {"run_dir": "/engine/runs/own"}
    _put_many(root, [
        # The reader's own settled run is CLOSED: only the own arm selects it.
        ("run-own", {"task_id": "own", **SETTLED, "engine_locator": locator}),
        ("run-own-acked", {"task_id": "own", **SETTLED, "engine_locator": locator, "terminal_ack_attempt": "1"}),
        ("run-own-live", {"task_id": "own"}),
        # Foreign outputs: NaN is truthy to Python and invalid to json_valid; Infinity consumed is read.
        ("run-nan-complete", {"task_id": "owner", **SETTLED, "output_artifact": "a.out", "output_complete": NAN}),
        ("run-inf-consumed", {"task_id": "owner", **SETTLED, "output_artifact": "b.out", "output_complete": True,
                              "output_consumed": INF}),
        ("run-text-complete", {"task_id": "owner", **SETTLED, "output_artifact": "c.out", "output_complete": "yes",
                               "output_consumed": ""}),
        ("run-read", {"task_id": "owner", **SETTLED, "output_artifact": "d.out", "output_complete": True,
                      "output_consumed": True}),
        # Undisposed patches are held rows: a snapshot and a directory copy; a disposed one is closed.
        ("run-snapshot", {"task_id": "owner", **SETTLED, "snapshot_id": "snap-1", "target_root": "/tmp/t1",
                          "patch_captured": True}),
        ("run-copy", {"task_id": "owner", **SETTLED, "target_root": "/tmp/t2",
                      "resource_ref": {"workspace_kind": "directory", "strategy": "copy"}}),
        ("run-disposed", {"task_id": "owner", **SETTLED, "snapshot_id": "snap-2", "patch_disposed": "applied"}),
        # An unrelated closed run whose disclosed spend is nonfinite.
        ("run-nan-cost", {"task_id": "other", **SETTLED, "cost_usd": NAN, "spend_disclosed": True}),
    ])


def _env(root):
    return SimpleNamespace(drive_root=root, drive_path=lambda rel="": root / rel,
                           repo_path=lambda rel="": root / "repo" / rel)


def _delegated_lines(root, task_id="", attempt_key="1", active_root=""):
    """The delegated-run lines of one real health build (the rest reads logs and clocks)."""
    from ouroboros.context_health import build_health_invariants

    text = build_health_invariants(_env(root), task_id=task_id, active_root=active_root, attempt_key=attempt_key)
    return [line for line in text.splitlines() if "DELEGATED" in line]


def _over_every_row(fn, *args, **kwargs):
    """The oracle: the same consumer with the selection replaced by every row, decoded at once."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(current, "visit_health_runs", lambda root, task_id, visit: len([
            visit(run_id, run) for run_id, run in current.runs(root).items()]))
        return fn(*args, **kwargs)


_FOLDED = {"NEVER READ": "unread", "AWAITS DISPOSITION": "patches"}


def _named(lines, marker, root):
    """Run ids from own lines or the exact foreign list the aggregate line names."""
    named = {line.split("— run ")[1].split()[0] for line in lines if marker in line and "— run " in line}
    for line in lines:
        if "OTHER TASKS' DELEGATED WORK" in line and marker in _FOLDED:
            for work in _foreign_source(root, line).values():
                named |= set(work[_FOLDED[marker]])
    return named


# --- health: one selected read, equal lines, explicit gaps without replay --------------


@pytest.mark.parametrize("reader", ["own", "someone-else", ""])
def test_health_lines_equal_the_every_row_read_for_every_reader(tmp_path, reader):
    _seed_health(tmp_path)
    keyed = _delegated_lines(tmp_path, task_id=reader, active_root="/tmp/t1")
    assert keyed == _over_every_row(_delegated_lines, tmp_path, task_id=reader, active_root="/tmp/t1")
    assert _named(keyed, "NEVER READ", tmp_path) == {"run-nan-complete", "run-text-complete"}, keyed
    assert _named(keyed, "AWAITS DISPOSITION", tmp_path) == {"run-snapshot", "run-copy"}, keyed
    assert _named(keyed, "OWN DELEGATED RUN ENDED", tmp_path) == ({"run-own"} if reader == "own" else set()), keyed


def test_the_selection_skips_closed_rows_it_cannot_name(tmp_path, monkeypatch):
    _seed_health(tmp_path)
    decoded = _decodes(monkeypatch)
    selected = current.health_runs(tmp_path, "own")
    assert list(selected) == sorted(selected), "run_id order, as over every row"
    assert set(selected) == {"run-own", "run-own-acked", "run-own-live", "run-nan-complete", "run-inf-consumed",
                             "run-text-complete", "run-snapshot", "run-copy", "run-nan-cost"}
    assert sorted(decoded) == sorted(selected), "the closed read output and disposed patch are never decoded"
    assert set(current.health_runs(tmp_path, "")) == set(selected) - {"run-own", "run-own-acked"}


def _sql_keeps(complete, consumed):
    """The documented prefilter, modelled: a nonfinite row is not ordinary JSON and always
    passes; otherwise an absent/null/false/numeric-zero ``output_complete`` or a
    true/numeric-one ``output_consumed`` drops it, and every text/array/object passes."""
    if any(isinstance(value, float) and not math.isfinite(value) for value in (complete, consumed)):
        return True
    numeric = (bool, int, float)
    drops_complete = complete is _ABSENT or complete is None or (isinstance(complete, numeric) and complete == 0)
    drops_consumed = isinstance(consumed, numeric) and consumed == 1
    return not (drops_complete or drops_consumed)


def test_every_stored_flag_pair_names_the_same_unread_outputs(tmp_path, monkeypatch):
    """361 complete/consumed pairs, NaN and ±Infinity included; no strict ``=1``/``=0``."""
    rows, expected, kept = [], set(), set()
    for i, complete in enumerate(FLAG_VALUES):
        for j, consumed in enumerate(FLAG_VALUES):
            run_id = f"run-{i:02d}-{j:02d}"
            facts = {"task_id": "owner", **SETTLED, "output_artifact": f"{run_id}.out"}
            if complete is not _ABSENT:
                facts["output_complete"] = complete
            if consumed is not _ABSENT:
                facts["output_consumed"] = consumed
            rows.append((run_id, facts))
            if complete is not _ABSENT and bool(complete) and not (consumed is not _ABSENT and bool(consumed)):
                expected.add(run_id)
            if _sql_keeps(complete, consumed):
                kept.add(run_id)
    _put_many(tmp_path, rows)
    assert len(expected) == 90 and expected <= kept and len(kept) == 235
    for reader in ("owner", "reader", ""):
        keyed = _delegated_lines(tmp_path, task_id=reader)
        assert keyed == _over_every_row(_delegated_lines, tmp_path, task_id=reader), reader
        assert _named(keyed, "NEVER READ", tmp_path) == expected, reader
    decoded = _decodes(monkeypatch)
    assert set(current.health_runs(tmp_path, "reader")) == kept
    assert len(decoded) == len(kept), "only the kept rows reach Python"


def test_a_failed_selection_is_said_with_its_reader_and_replays_no_row(tmp_path, monkeypatch):
    """The three delegated-run blocks share the ONE selected read; when it fails the block says
    custody is unavailable, names the addressed reader and skips those blocks (each would replay
    every row for itself, and an empty replay proves no absence of obligations: an earlier build
    fell back to that full read; no longer)."""
    from ouroboros.context_health import build_health_invariants

    _seed_health(tmp_path)
    baseline = _delegated_lines(tmp_path, task_id="own")
    assert _named(baseline, "OWN DELEGATED RUN ENDED", tmp_path) == {"run-own"}
    assert "run-nan-complete" in _named(baseline, "NEVER READ", tmp_path)

    selections, replays = [], []

    def failing_selection(root, task_id=""):
        selections.append(task_id)
        raise store.StoreBusy("the selected read failed")

    monkeypatch.setattr(current, "_health_rows", failing_selection)
    monkeypatch.setattr(custody, "replay", lambda root, rows=None: replays.append(rows) or {})
    text = build_health_invariants(_env(tmp_path), task_id="own", attempt_key="1")
    assert _delegated_lines(tmp_path, task_id="own") == [] and selections == ["own", "own"] and replays == []
    unavailable = [line for line in text.splitlines() if "CUSTODY UNAVAILABLE" in line]
    assert len(unavailable) == 1 and "StoreBusy: the selected read failed" in unavailable[0]
    assert "query_data(op='sql', db='current'" in unavailable[0] and "custody_runs" in unavailable[0]


def test_both_reads_failing_stays_a_failure_and_rewrites_no_fact(tmp_path, monkeypatch):
    from ouroboros.context_health import build_health_invariants

    _seed_health(tmp_path)
    before = _stored(tmp_path)
    assert _delegated_lines(tmp_path, task_id="own")
    assert _stored(tmp_path) == before, "a successful build rewrites nothing either"

    def unreadable(*_args, **_kwargs):
        raise store.StoreBusy("custody unreadable")

    monkeypatch.setattr(current, "_health_rows", unreadable)
    monkeypatch.setattr(custody, "replay", unreadable)
    text = build_health_invariants(_env(tmp_path), task_id="own", attempt_key="1")
    assert text.startswith("## Health Invariants")
    assert [line for line in text.splitlines() if "DELEGATED" in line] == [], "no line claims an answer"
    assert _stored(tmp_path) == before


def test_malformed_facts_still_reach_the_original_decode_failure(tmp_path):
    _seed_health(tmp_path)
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute(
            "INSERT INTO custody_runs (run_id, task_id, project_id, invocation_id, state, facts, updated_at) "
            "VALUES ('run-torn', 'other', '', '', 'closed', '{\"run_id\": \"run-torn\", \"settled\": tru', '')")
    with pytest.raises(ValueError):
        current.health_runs(tmp_path, "own")  # a torn row is selected, never silently skipped
    assert _delegated_lines(tmp_path, task_id="own") == []
    assert _over_every_row(_delegated_lines, tmp_path, task_id="own") == []


def _put_raw(root, run_id, task_id, state, facts_text):
    """A stored row the reducer could not write (a torn body, a null field), read through the legacy arm."""
    with store.open_store(root, write=True) as txn:
        txn.conn.execute(
            "INSERT INTO custody_runs (run_id, task_id, project_id, invocation_id, state, facts, updated_at) "
            "VALUES (?, ?, '', '', ?, ?, '')", (run_id, task_id, state, facts_text))


def _gap_lines(root, task_id):
    from ouroboros.context_health import build_health_invariants

    text = build_health_invariants(_env(root), task_id=task_id, attempt_key="1")
    return [line for line in text.splitlines() if "CUSTODY UNAVAILABLE" in line or "DELEGATED" in line]


def _unavailable(root, task_id):
    return [line for line in _gap_lines(root, task_id) if "CUSTODY UNAVAILABLE" in line]


def test_a_build_keeps_one_foreign_run_decoded_at_a_time(tmp_path, monkeypatch):
    """#4646: another task's decoded run is let go once its predicates answered. The every-row oracle
    keeps every decoded run alive at once; this build keeps the reader's own runs and the one run in
    hand, whatever the number of foreign obligations (CPython frees each run as its last name goes)."""
    import weakref

    foreign = [(f"run-f{index:03d}", {"task_id": f"owner-{index % 7}", **SETTLED, "output_artifact": f"{index}.out",
                                       "output_complete": True, "engine_locator": {"held_heads": ["é" * 40] * 8}})
               for index in range(60)]
    patches = [(f"run-p{index}", {"task_id": "owner-p", **SETTLED, "snapshot_id": f"snap-{index}",
                                  "target_root": f"/tmp/p{index}"}) for index in range(3)]
    own = [("run-own", {"task_id": "own", **SETTLED, "engine_locator": {"run_dir": "/engine/own"}}),
           ("run-own-unread", {"task_id": "own", **SETTLED, "output_artifact": "own.out", "output_complete": True})]
    _put_many(tmp_path, foreign + patches + own)
    monkeypatch.setattr(custody, "open_containment_faults", lambda root: [])  # its own read of held runs

    class HeldHeads(list):
        pass

    def peak_while(fn, *args, **kwargs):
        live, peak, real = [0], [0], current._decode
        last_heads, at_next_parse, real_parse = None, [], current.json_loads

        def parsed_once(text):
            nonlocal last_heads
            if last_heads is not None:
                at_next_parse.append(last_heads() is not None)
                last_heads = None
            facts = real_parse(text)
            if "held_heads" in (locator := facts.get("engine_locator") or {}):
                locator["held_heads"] = heads = HeldHeads(locator["held_heads"])
                last_heads = weakref.ref(heads)
            return facts

        def counted_once(raw):
            entry = real(raw)
            live[0] += 1
            peak[0] = max(peak[0], live[0])
            weakref.finalize(entry, lambda: live.__setitem__(0, live[0] - 1))
            return entry

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(current, "json_loads", parsed_once)
            patch.setattr(current, "_decode", counted_once)
            answer = fn(*args, **kwargs)
        return answer, peak[0], at_next_parse

    keyed, keyed_peak, keyed_heads = peak_while(_delegated_lines, tmp_path, task_id="own")
    oracle, oracle_peak, oracle_heads = peak_while(_over_every_row, _delegated_lines, tmp_path, task_id="own")
    assert keyed == oracle
    assert _named(keyed, "NEVER READ", tmp_path) == {run_id for run_id, _ in foreign} | {"run-own-unread"}
    assert _named(keyed, "AWAITS DISPOSITION", tmp_path) == {run_id for run_id, _ in patches}
    assert oracle_peak == len(foreign) + len(patches) + len(own), "the every-row input holds every run"
    assert keyed_peak == len(own) + 1, keyed_peak  # the reader's own runs, kept whole, and the run in hand
    assert oracle_heads == [True] * len(foreign), "the every-row parser keeps the earlier payloads"
    assert keyed_heads == [False] * len(foreign), "each foreign locator payload must drop before the next parse"


def test_the_pass_parses_and_decodes_each_row_once_beside_a_stable_health_runs(tmp_path, monkeypatch):
    """The context's pass reads ``health_runs``' rows and parses and decodes each once, copying no
    freshly parsed row. ``health_runs`` stays a plain dict holding the same decoded runs on every
    access, and a decode of a record another reader holds still copies (the reducer compares the two)."""
    _seed_health(tmp_path)
    full = current.health_runs(tmp_path, "own")
    assert type(full) is dict and [id(full[rid]) for rid in full] == [id(run) for run in full.values()]
    assert list(full) == sorted(full) and "run-own" in full and "run-read" not in full
    parsed, decoded, copies, visited = [], [], [], []
    real_parse, real_decode, real_copy = current.json_loads, current._decode, current.deepcopy
    monkeypatch.setattr(current, "json_loads", lambda text: parsed.append(1) or real_parse(text))
    monkeypatch.setattr(current, "_decode", lambda raw: decoded.append(raw["run_id"]) or real_decode(raw))
    monkeypatch.setattr(current, "deepcopy", lambda value, *a: copies.append(1) or real_copy(value, *a))
    read = current.visit_health_runs(tmp_path, "own", lambda run_id, run: visited.append((run_id, repr(run))))
    assert read == len(full) == len(parsed) and decoded == list(full) and copies == []
    assert visited == [(rid, repr(run)) for rid, run in full.items()]  # NaN facts: compared by their text
    facts = {"run_id": "r", "resource_ref": {"workspace_kind": "directory"}}
    entry = real_decode(facts)
    entry.resource_ref["strategy"] = "copy"
    assert copies and facts["resource_ref"] == {"workspace_kind": "directory"}


def test_a_reader_of_its_own_fresh_text_copies_no_row_and_hands_out_its_own_objects(tmp_path, monkeypatch):
    """A run a caller gets is its own: a change to it reaches no other answer and, where the process keeps parsed
    rows (``held_runs``), not the kept record. Only that kept record is copied, on its first read and on every hit."""
    _put_many(tmp_path, [("run-1", {"task_id": "own", "root_task_id": "own", "project_id": "p",
                                    "authority_source": "skill_payload", "resource_ref": {"nested": ["as stored"]}})])
    with store.open_store(tmp_path, write=False) as txn:
        raw = txn.custody_raw_rows()
    reads = {
        "runs": lambda: [current.runs(tmp_path)],
        "health": lambda: [current.health_runs(tmp_path, "own")],
        "task": lambda: [current.task_snapshot(tmp_path, "own", root_task_id="own")["runs"]],
        "closure": lambda: [current.tree_closure(tmp_path, "own", "own")[half] for half in ("runs", "unfinished")],
        "payload": lambda: [current.payload_snapshot(tmp_path)["runs"]],
        "registration": lambda: [current.registration_observation(tmp_path, "p", None)[0]],
        "held, unstamped": lambda: [current._read_held(tmp_path, None, raw)],  # below the stamped schema
        "held, kept": lambda: [current.held_runs(tmp_path)],
    }
    copies, real = [], current.deepcopy
    monkeypatch.setattr(current, "deepcopy", lambda value, *a: copies.append(1) or real(value, *a))
    for name, read in reads.items():
        copies.clear()
        first, *others = [rows["run-1"].resource_ref["nested"] for rows in (*read(), *read())]
        assert copies == ([1, 1] if name == "held, kept" else []), name
        first.append("changed by its reader")
        assert others and all(other == ["as stored"] for other in others), name


@pytest.mark.parametrize("torn", [True, False])
@pytest.mark.parametrize("bad_facts", [
    '{"run_id": "run-a-null", "task_id": "other", "verified_source_ranges": null}',
    "null",
], ids=["null-field", "non-object"])
def test_a_later_torn_row_outranks_an_earlier_row_that_does_not_decode(tmp_path, torn, bad_facts):
    """No line before the whole read is decoded: the first malformed JSON of any row is the failure,
    else the first row that does not decode, exactly as decoding every row at once said it. A valid
    foreign obligation and an own outcome are visited first, yet no line or blob survives the failure."""
    from ouroboros import observability

    _put_many(tmp_path, [("run-a-mine", {"task_id": "own", **SETTLED, "engine_locator": {"run_dir": "/engine/mine"}})])
    assert any("OWN DELEGATED RUN ENDED — run run-a-mine " in line for line in _gap_lines(tmp_path, "own"))
    _seed_health(tmp_path)
    _put_many(tmp_path, [("run-a-good", {"task_id": "owner", **SETTLED, "output_artifact": "good.out",
                                         "output_complete": True})])
    _put_raw(tmp_path, "run-a-null", "other", "held", bad_facts)
    if torn:
        _put_raw(tmp_path, "run-z-torn", "other", "held", '{"run_id": "run-z-torn", "settled": tru')
    failure = json.JSONDecodeError if torn else TypeError
    with pytest.raises(failure):
        current.health_runs(tmp_path, "own")
    with pytest.raises(failure):
        current.runs(tmp_path)
    visited = []
    with pytest.raises(failure):  # only the valid rows before the first failure are visited
        current.visit_health_runs(tmp_path, "own", lambda run_id, run: visited.append(run_id))
    assert visited == ["run-a-good", "run-a-mine"]
    blobs = []
    real_write = observability.write_blob
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(observability, "write_blob", lambda *a, **k: blobs.append(a) or real_write(*a, **k))
        keyed = _gap_lines(tmp_path, "own")
    assert len(keyed) == 1 and f"{failure.__name__}:" in keyed[0], keyed
    assert blobs == [] and "run-a-good" not in keyed[0], keyed
    assert keyed == _over_every_row(_gap_lines, tmp_path, "own")


@pytest.mark.parametrize("torn", [True, False])
def test_a_failed_read_lets_its_rows_go_with_its_error(tmp_path, monkeypatch, caplog, torn):
    """#4646: a context build rests the cyclic collector (``context_timing.collector_rests``), so only reference
    counting frees what a failed read held: the rows it selected go with the error it raised, a later torn
    row's error included. An error kept on the reader's frame would tie that frame, and every row it read,
    into a cycle with its traceback."""
    import logging
    import weakref

    from ouroboros.context_health import log
    from ouroboros.context_timing import collector_rests

    _seed_health(tmp_path)
    _put_raw(tmp_path, "run-a-null", "other", "held",
             json.dumps({"run_id": "run-a-null", "task_id": "other", "verified_source_ranges": None}))
    if torn:
        _put_raw(tmp_path, "run-z-torn", "other", "held", '{"run_id": "run-z-torn", "settled": tru')
    selections, read = [], current._health_rows

    class Selection(dict):  # the rows as read, made weakly referable
        pass

    def watched(root, task_id=""):
        rows = Selection(read(root, task_id))
        selections.append(weakref.ref(rows))
        return rows

    monkeypatch.setattr(current, "_health_rows", watched)
    # A captured debug LogRecord would itself own the traceback through exc_info.
    with caplog.at_level(logging.INFO, logger=log.name), collector_rests():
        warning, = _gap_lines(tmp_path, "own")
        freed = [selection() is None for selection in selections]
    failure = "JSONDecodeError" if torn else "TypeError"
    assert f"WARNING: CUSTODY UNAVAILABLE — the delegated-run obligations could not be read ({failure}:" in warning
    assert freed == [True], "the failed read still holds the rows it selected"


def test_a_patch_predicate_failing_for_one_run_leaves_out_and_names_only_that_run(tmp_path):
    """``undisposed_patches`` raises on a held run whose ``resource_ref`` is null: that run alone leaves the patch lines
    and is named as unread custody; the other patches, the unread and own-outcome lines stay, as over every row."""
    _seed_health(tmp_path)
    _put_raw(tmp_path, "run-copy-null", "owner", "held",
             json.dumps({"run_id": "run-copy-null", "task_id": "owner", **SETTLED, "resource_ref": None}))
    with pytest.raises(AttributeError):
        custody.undisposed_patches(tmp_path, {"run-copy-null": current.run(tmp_path, "run-copy-null")})
    for reader in ("own", "someone-else", ""):
        keyed = _delegated_lines(tmp_path, task_id=reader, active_root="/tmp/t1")
        assert keyed == _over_every_row(_delegated_lines, tmp_path, task_id=reader, active_root="/tmp/t1")
        assert _named(keyed, "AWAITS DISPOSITION", tmp_path) == {"run-snapshot", "run-copy"}, keyed
        assert _named(keyed, "NEVER READ", tmp_path) == {"run-nan-complete", "run-text-complete"}, keyed
        assert _named(keyed, "OWN DELEGATED RUN ENDED", tmp_path) == ({"run-own"} if reader == "own" else set())
        [gap] = _unavailable(tmp_path, reader)
        assert "(run run-copy-null: AttributeError: " in gap


@pytest.mark.parametrize("first", [False, True], ids=["alone", "with the selected read"])
def test_live_runs_that_cannot_be_read_are_said_and_take_no_other_line(tmp_path, monkeypatch, first):
    """The runs that may still be live have their own read: its failure is the same one line, never silence."""
    def busy(*_a, **_k):
        raise store.StoreBusy("another writer holds it")

    _seed_health(tmp_path)
    before = _delegated_lines(tmp_path, task_id="own")
    assert before and _unavailable(tmp_path, "own") == []
    monkeypatch.setattr(custody, "open_containment_faults", busy)
    if first:
        monkeypatch.setattr(current, "_health_rows", busy)
    [gap] = _unavailable(tmp_path, "own")
    assert gap.count("StoreBusy: another writer holds it") == 1 and "nothing here proves their absence" in gap
    assert _delegated_lines(tmp_path, task_id="own") == ([] if first else before)


def test_a_patch_folder_that_cannot_be_resolved_costs_only_the_match_with_mine(tmp_path, monkeypatch):
    from ouroboros import config

    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    monkeypatch.setattr(config, "get_subagent_projects_root", lambda: loop)  # nor does this one hide a line
    patch = {**SETTLED, "task_id": "owner", "patch_captured": True}
    _put_many(tmp_path, [("run-a-loop", {**patch, "snapshot_id": "snap-1", "target_root": str(loop)}),
                        ("run-b-mine", {**patch, "snapshot_id": "snap-2", "target_root": "/tmp/mine"})])
    [line] = [row for row in _delegated_lines(tmp_path, task_id="reader", active_root="/tmp/mine")
              if "OTHER TASKS' DELEGATED WORK" in row]
    assert _foreign_source(tmp_path, line) == {"owner": {"unread": [], "patches": ["run-a-loop", "run-b-mine"],
                                                         "yours": ["run-b-mine"]}}


def test_one_foreign_run_in_both_blocks_keeps_its_id_and_target_in_both(tmp_path):
    """Reduced once per predicate, another task's run that is both unread and an undisposed patch
    is named in both lists. With no owner the same facts keep individual warnings."""
    facts = {**SETTLED, "output_artifact": "both.out", "output_complete": True,
             "snapshot_id": "snap-both", "target_root": "/tmp/both", "patch_captured": True}
    _put_many(tmp_path, [("run-both", {**facts, "task_id": "owner"}),
                        ("run-ownerless", {**facts, "task_id": "", "output_artifact": "ownerless.out"})])
    keyed = _delegated_lines(tmp_path, task_id="reader", active_root="/tmp/both")
    assert keyed == _over_every_row(_delegated_lines, tmp_path, task_id="reader", active_root="/tmp/both")
    line = next(line for line in keyed if "OTHER TASKS' DELEGATED WORK" in line)
    assert _foreign_source(tmp_path, line) == {"owner": {"unread": ["run-both"], "patches": ["run-both"],
                                                         "yours": ["run-both"]}}

    assert [row for row in keyed if "run-ownerless" in row] == [
        "- WARNING: DELEGATED RESULT NEVER READ — run run-ownerless settled "
        "with its full output staged at ownerless.out and never read to EOF (owner task ?). "
        "Read it with read_file root='task_drive' until the artifact is "
        "covered end to end, or say plainly that the result was not collected.",
        "- WARNING: DELEGATED PATCH AWAITS DISPOSITION — run run-ownerless (owner task ?) "
        "settled with its changes captured from a private snapshot of /tmp/both and no apply/reject recorded. "
        "Nothing reaches the shared tree by itself: decide with integrate_delegated_patch(run_id='run-ownerless', "
        "decision='apply'|'reject'). The saved patch and its pinned commits persist until that disposition.",
    ]


def test_a_line_failing_mid_block_keeps_the_lines_and_ids_before_it(tmp_path, monkeypatch):
    """The blocks still render in ``run_id`` order: a line that fails ends its block, keeping the
    own lines and foreign ids before it and naming none after it, as over every row."""
    import ouroboros.context_health as context_health

    unread = {"task_id": "own", **SETTLED, "output_complete": True}
    _put_many(tmp_path, [("run-a", {**unread, "task_id": "owner", "output_artifact": "a.out"}),
                         ("run-b", {**unread, "output_artifact": "b.out"}),
                         ("run-c", {**unread, "output_artifact": "c.out"}),
                         ("run-d", {**unread, "task_id": "owner", "output_artifact": "d.out"})])
    real = context_health._unread_output_line

    def fails_on_c(root, run, task_id):
        if run.run_id == "run-c":
            raise RuntimeError("injected line failure")
        return real(root, run, task_id)

    monkeypatch.setattr(context_health, "_unread_output_line", fails_on_c)
    keyed = _delegated_lines(tmp_path, task_id="own")
    assert keyed == _over_every_row(_delegated_lines, tmp_path, task_id="own")
    assert _named(keyed, "NEVER READ", tmp_path) == {"run-a", "run-b"}, keyed


# --- payload busy: one transaction, distinct top-level owners --------------------------


def _caller(tmp_path, monkeypatch, task_id="t-caller"):
    ctx = _payload_ctx(tmp_path, monkeypatch)
    ctx.task_id = task_id
    ctx.task_metadata = {"root_task_id": task_id}
    return ctx


def _request_holder(drive, skill, *, invocation_id="inv-holder", task_id="t-holder"):
    assert custody.record_start_requested(
        drive, run_id="", task_id=task_id, idempotency_key=f"k-{invocation_id}", invocation_id=invocation_id,
        max_seconds=60, request={"prompt": "hold the payload"}, project_id="p-holder", project_owned=False,
        route="r", root_task_id=task_id, parent_task_id="", snapshot_id="snap-holder", execution_root="/x/exec",
        baseline_sha="b1", target_root=str(skill), authority_source="skill_payload",
        resource_ref={"root": "skill_payload", "source": "external", "skill_name": "alpha",
                      "target_root": str(skill), "payload_hash": "h1"})


def _start_holder(drive, skill, *, run_id="run-holder", invocation_id="inv-holder", task_id="t-holder",
                  snapshot=True, settle=None, dispose="", owner_status=""):
    from ouroboros.task_results import write_task_result

    assert custody.record_started(drive, custody.RunCustody(
        run_id=run_id, task_id=task_id, route_id="r", invocation_id=invocation_id,
        authority_source="skill_payload", target_root=str(skill), snapshot_id="snap-holder" if snapshot else ""))
    if settle is not None:
        assert custody.emit(drive, custody.SETTLED, {"run_id": run_id, "task_id": task_id, "state": "succeeded",
                                                     **settle})
    if dispose:
        assert custody.emit(drive, custody.PATCH_DISPOSED, {"run_id": run_id, "task_id": task_id,
                                                            "disposition": dispose})
    if owner_status:
        write_task_result(drive, task_id, owner_status)
    custody._CUSTODY.clear()


def _start(ctx):
    return json.loads(_exact_payload_start(ctx, "edit the skill", root="skill_payload", bucket="external",
                                           skill_name="alpha"))


def _no_gateway(monkeypatch):
    import ouroboros.claudexor_daemon as daemon

    def refuse():
        raise AssertionError("a busy refusal lands BEFORE any gateway work")

    monkeypatch.setattr(daemon, "ensure_owned_gateway", refuse)


def _stub_gateway(monkeypatch):
    import ouroboros.tools.delegate as delegate
    from ouroboros.gateways import claudexor as gw

    seen: dict = {}
    monkeypatch.setattr(gw, "ClaudexorGateway", lambda *a, **k: _StartStub(seen))
    delegate._CUSTODY.clear()
    return seen


# (holder setup, expected holder id or "" when the caller's start proceeds)
_HOLDERS = {
    "live run": (dict(), "run-holder"),
    "unsettled but disposed": (dict(dispose="applied"), "run-holder"),
    "closed, undisposed, not held": (dict(snapshot=False, settle={}), "run-holder"),
    "settled undisposed, nonfinite spend": (dict(settle={"cost_usd": NAN, "spend_disclosed": True}), "run-holder"),
    "settled and disposed": (dict(settle={}, dispose="applied"), ""),
    "settled and disposed, nonfinite spend": (dict(settle={"cost_usd": INF, "spend_disclosed": True},
                                                   dispose="rejected"), ""),
    "live run of a terminal owner": (dict(owner_status="failed"), ""),
}


def test_foreign_payload_holders_are_inventory_not_an_admission_limit(subtests, tmp_path, monkeypatch):
    case_paths = case_folders(tmp_path)
    for case in sorted(_HOLDERS):
        tmp_path = next(case_paths)
        with subtests.test(case=case), monkeypatch.context() as monkeypatch:
            setup, _holder = _HOLDERS[case]
            caller = _caller(tmp_path, monkeypatch)
            drive = custody.custody_root(caller)
            skill = _seed_skill(tmp_path / "data")
            _start_holder(drive, skill, **setup)
            _stub_gateway(monkeypatch)
            assert _start(caller)["status"] == "started"
            assert "run-holder" in current.runs(drive)
            custody._CUSTODY.clear()


def test_foreign_pending_payload_invocation_is_preserved_beside_new_start(tmp_path, monkeypatch):
    caller = _caller(tmp_path, monkeypatch)
    drive = custody.custody_root(caller)
    skill = _seed_skill(tmp_path / "data")
    _request_holder(drive, skill)
    _stub_gateway(monkeypatch)
    assert _start(caller)["status"] == "started"
    assert any(row["invocation_id"] == "inv-holder" for row in custody.pending_invocations(drive))


@pytest.mark.parametrize("unreadable", [False, True])
def test_a_claim_preserves_unreadable_custody_refusal(tmp_path, monkeypatch, unreadable):
    from ouroboros.delegate_start_claims import claimed_start_request

    writes = []
    monkeypatch.setattr(custody, "custody_log_unreadable", lambda _root: unreadable)
    monkeypatch.setattr(custody, "record_start_requested", lambda *_a, **kw: writes.append(kw) or True)
    accepted, refusal = claimed_start_request(tmp_path, actor_ctx=SimpleNamespace(), task_id="caller")
    assert accepted != unreadable
    if unreadable:
        assert refusal["reason"] == "replacement_custody_unknown" and not writes
    else:
        assert len(writes) == 1


# --- by-id readers: the same answer, None/KeyError and the one memo seed ---------------


def _answer(result):
    status, entry, extra = result
    return status, extra, None if entry is None else vars(entry)


@pytest.mark.parametrize("run_id", ["run-own", "run-missing", "", None, " run-own"])
def test_retry_result_status_answers_as_over_every_row(tmp_path, run_id):
    from ouroboros.delegate_shared import retry_result_status

    _seed_health(tmp_path)
    ctx = SimpleNamespace(task_id="own")
    keyed = retry_result_status(ctx, tmp_path, run_id)
    assert _answer(keyed) == _answer(retry_result_status(ctx, tmp_path, run_id, state=custody.replay(tmp_path)))
    assert keyed[0] == {"run-own": custody.OWNED, "run-snapshot": custody.FOREIGN}.get(run_id, custody.UNKNOWN)


_STALE = custody.RunCustody(run_id="", task_id="reader", settled=True, snapshot_id="snap-stale")


@pytest.mark.parametrize("run_id, memo, owner_terminal", [
    ("run-snapshot", {}, False),
    ("run-snapshot", {}, True),
    ("run-snapshot", {"run-snapshot": _STALE}, False),   # a stale memo is replaced by the durable row
    ("run-ghost", {"run-ghost": _STALE}, False),         # no durable row: the stale memo still answers
    ("run-ghost", {}, False),
    ("run-snapshot", {"run-other": _STALE}, False),      # an unrelated entry neither moves nor multiplies
])
def test_orphan_disposition_keeps_its_one_memo_seed(tmp_path, monkeypatch, run_id, memo, owner_terminal):
    from ouroboros.delegate_shared import orphan_disposition_status
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.registry import ToolContext

    _seed_health(tmp_path)
    if owner_terminal:
        write_task_result(tmp_path, "owner", "failed")
    reader = ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path)
    reader.task_id = "reader"
    outcomes = []
    for state in (None, "every row"):
        fresh = {rid: copy.deepcopy(entry) for rid, entry in memo.items()}
        monkeypatch.setattr(custody, "_CUSTODY", fresh)
        answer = orphan_disposition_status(reader, tmp_path, run_id,
                                           state=None if state is None else custody.replay(tmp_path))
        outcomes.append((_answer(answer), {rid: vars(entry) for rid, entry in fresh.items()}))
    assert outcomes[0] == outcomes[1]
    (status, orphan_of, _facts), seeded = outcomes[0]
    assert set(seeded) == set(memo) | ({run_id} if run_id == "run-snapshot" else set())
    if run_id == "run-ghost":
        assert status == (custody.OWNED if memo else custody.UNKNOWN)
    else:
        assert seeded[run_id]["task_id"] == "owner", "the durable row replaced any stale memo"
        assert (status, orphan_of) == ((custody.OWNED, "owner") if owner_terminal else (custody.FOREIGN, ""))


def test_a_terminal_owners_orphan_is_rejected_through_by_id_reads(tmp_path, monkeypatch):
    """The apply gate (orphan status, its re-check, the hand-over refusal and the disclosure
    refresh after the disposition) reads the one row it names."""
    from ouroboros.tools.subagent_integration import _integrate_delegated_patch
    from tests.test_delegated_run_isolation_orphans import _captured_flat, _disposer

    target, _ctx, _entry, _block = _captured_flat(tmp_path, monkeypatch)
    disposer = _disposer(tmp_path, monkeypatch, target, target)
    replayed_by, real_replay = [], custody.replay

    def spy(*args, **kwargs):
        replayed_by.append(inspect.stack()[1].function)
        return real_replay(*args, **kwargs)

    monkeypatch.setattr(custody, "replay", spy)
    out = _integrate_delegated_patch(disposer, "run-read", "reject", "abandoned by its terminal owner")
    assert "🚫 Rejected" in out, out
    assert not replayed_by
    custody._CUSTODY.clear()
    assert custody.replay(custody.custody_root(disposer))["run-read"].patch_disposed == "rejected"


def _read_answer(root, run_id="run-answer"):
    """A mind's own ``read_file`` of the answer a run left, in a process that never held that run."""
    from ouroboros import delegate_output
    from ouroboros.tools.core_file_tools import _read_file
    from ouroboros.tools.registry import ToolContext

    ctx = ToolContext(repo_dir=root / "repo", drive_root=root, task_id="own")
    text = f"The whole answer of {run_id}.\n"
    staged = delegate_output.retain_terminal_bytes(root, "own", run_id, text, text.encode("utf-8"))
    _put_many(root, [(run_id, {"task_id": "own", **SETTLED, "output_artifact": staged["path"], "output_complete": True,
                               "output_source": staged["source"]})])
    delegate_output._READ_COVERAGE.clear()
    custody._CUSTODY.clear()
    assert text.strip() in str(_read_file(ctx, staged["abs_path"], root="artifact_store"))


@pytest.mark.parametrize("run_id", ["run-answer", "run/odd id", ".run-dotted.", "run_", "a\u00e9b", "r" * 79 + ".x"])
def test_a_read_answer_is_credited_to_its_run_by_the_name_of_its_file(tmp_path, run_id):
    """Also where the file system could not carry the run's id as it is."""
    _seed_health(tmp_path)
    before = _stored(tmp_path)
    _read_answer(tmp_path, run_id)
    assert current.run(tmp_path, run_id).output_consumed is True
    assert [row for row in _stored(tmp_path) if row[0] != run_id] == before


def test_a_staged_files_name_finds_the_runs_every_row_would_have_found(tmp_path, monkeypatch):
    """An ordinary answer takes one keyed read and no list of ids. A file on a task's own drive keeps its whole name
    and the order of the ids; a spilled question set names no run and reads none."""
    from ouroboros import delegate_output

    rows = ["a/b", "a_b", "delegated-run-7", "run-answer", "run-other"]
    _put_many(tmp_path, [(run_id, {"task_id": "own", **SETTLED}) for run_id in rows])
    found = lambda *name: [row.run_id for row in delegate_output._runs_named(tmp_path, *name)]  # noqa: E731
    decoded = _decodes(monkeypatch)
    assert found("a_b.json") == ["a/b", "a_b"] and found("delegated-run-7.json") == ["delegated-run-7"]
    decoded.clear()
    assert not found("run-other.0123456789ab.interactions.json") and not decoded
    monkeypatch.setattr(delegate_output, "_staged_name", lambda *_a: pytest.fail("the row of that very id was there"))
    sha = "5" * 64
    assert next(delegate_output._runs_named(tmp_path, f"delegated-run-run-answer-{sha}.json", sha)).run_id == "run-answer"


def test_a_disposition_clears_its_own_debt_alone(tmp_path):
    from ouroboros.delegate_terminal import refresh_disposed_reconciliation
    from ouroboros.task_results import load_task_result, write_task_result

    _seed_health(tmp_path)
    write_task_result(tmp_path, "owner", "completed",
                      delegated_runs_unreconciled=["run-disposed", "patch:run-disposed", "patch:run-snapshot"])
    for undisposed in ("run-snapshot", "run-missing", ""):
        assert refresh_disposed_reconciliation(tmp_path, undisposed, reader_task_id="owner") == 0
    assert refresh_disposed_reconciliation(tmp_path, "run-disposed", reader_task_id="owner") == 1
    assert load_task_result(tmp_path, "owner")["delegated_runs_unreconciled"] == ["patch:run-snapshot"]


def _refused_start(root, snapshot_id):
    """A start refused before it was sent: whether the folder copy it named went."""
    from ouroboros import subagent_worktrees
    from ouroboros.tools.delegate import _retire_orphaned_registration
    from ouroboros.tools.registry import ToolContext

    removed = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(subagent_worktrees, "remove_execution_snapshot", removed.append)
        _retire_orphaned_registration(ToolContext(repo_dir=root / "repo", drive_root=root, task_id="own"), None, "",
                                      definite_refusal=True, reason="auth_required", snapshot_id=snapshot_id)
    return removed


def test_a_refused_start_removes_only_a_folder_copy_no_run_names(tmp_path):
    _seed_health(tmp_path)
    _put_many(tmp_path, [("run-odd", {"task_id": "own", **SETTLED, "snapshot_id": 'snap"odd'}),
                         ("run-says", {"task_id": "own", **SETTLED, "invocation_id": "snap-said"})])
    assert _refused_start(tmp_path, "snap-new") == ["snap-new"]
    assert _refused_start(tmp_path, "snap-said") == ["snap-said"], "another field of a run holds that text, no copy of its own"
    for named in ("snap-1", "snap-2"):  # held, and closed by its disposition
        assert _refused_start(tmp_path, named) == [], "a continuation's copy stays its predecessor's"
    assert _refused_start(tmp_path, 'snap"odd') == []


def _own_readonly(root, run_id="run-c", **facts):
    _put_many(root, [(run_id, {"task_id": "own", "settled": True, "terminal_state": "succeeded",
                               "access": "readonly", **facts})])


_CONTINUE = dict(actor={}, route=SimpleNamespace(route_id=""), authority=SimpleNamespace(access="readonly"),
                 target_root="")


def test_bind_continuation_hands_its_task_line_the_named_row_as_a_mapping(tmp_path, monkeypatch):
    from ouroboros import delegate_continuation as continuation

    _own_readonly(tmp_path)
    _put_many(tmp_path, [("run-f", {"task_id": "owner", "settled": True, "terminal_state": "succeeded",
                                    "access": "readonly"})])
    lines, real_line = [], continuation._task_line
    monkeypatch.setattr(continuation, "_task_line",
                        lambda ctx, drive, state, entry: lines.append((state, entry)) or real_line(ctx, drive, state, entry))
    ctx = SimpleNamespace(task_id="own")
    facts, code, _ = continuation.bind_continuation(ctx, tmp_path, " run-c ", **_CONTINUE)
    assert code == "" and (facts["continuation_of"], facts["task_line"]) == ("run-c", "own")
    state, entry = lines[-1]
    assert isinstance(state, dict) and list(state) == ["run-c"] and state["run-c"] is entry
    assert continuation.bind_continuation(ctx, tmp_path, "run-missing", **_CONTINUE)[1] == \
        continuation.REFUSAL_SOURCE_UNKNOWN
    assert continuation.bind_continuation(ctx, tmp_path, "run-f", **_CONTINUE)[1] == \
        continuation.REFUSAL_SOURCE_NOT_OWNED


@pytest.mark.parametrize("access", ["readonly", "workspace_write"])
def test_start_binding_admits_and_adopts_from_one_addressed_row(tmp_path, monkeypatch, access):
    from ouroboros import delegate_continuation as continuation
    from ouroboros.delegate_shared import delegate_payload

    target = str(tmp_path / "target")
    _own_readonly(tmp_path, access=access, target_root=target)
    gateway = SimpleNamespace(engine_version="test",
                              agent_capabilities=lambda: {"runControlKeys": [continuation.ENGINE_CONTINUE_KEY]})
    common = dict(gateway=gateway, invocation_id="inv-next", text="carry on", source_binding={},
                  **{**_CONTINUE, "authority": SimpleNamespace(access=access), "target_root": target})
    ctx = SimpleNamespace(task_id="own")
    reads, read = [], current.run
    monkeypatch.setattr(current, "run", lambda root, token: reads.append(token) or read(root, token))
    start, refusal = continuation.start_binding(ctx, tmp_path, " run-c ", **common)
    assert refusal is None and start.custody == {"continuation_of": "run-c"}
    assert start.request["continueFrom"] == "run-c" and reads == ["run-c"]
    start, refusal = continuation.start_binding(ctx, tmp_path, "run-missing", **common)
    assert not start.request and reads == ["run-c", "run-missing"]
    assert delegate_payload(refusal)["reason"] == continuation.REFUSAL_SOURCE_UNKNOWN


def test_the_snapshot_hand_over_reads_the_one_predecessor_row(tmp_path):
    from ouroboros import delegate_continuation as continuation

    _put_many(tmp_path, [
        ("run-p", {"task_id": "own", **SETTLED, "snapshot_id": "snap-p"}),
        ("run-live", {"task_id": "own", "snapshot_id": "snap-l"}),
    ])
    cases = [
        ({"continuation_of": "run-missing", "snapshot_id": "snap-p"}, continuation.REFUSAL_SOURCE_UNKNOWN),
        ({"continuation_of": "run-p", "snapshot_id": "snap-p", "invocation_id": "inv-1"}, None),
        ({"continuation_of": "run-live", "snapshot_id": "snap-l"}, continuation.REFUSAL_SOURCE_NOT_TERMINAL),
        ({"continuation_of": "run-p", "snapshot_id": "snap-other"}, continuation.REFUSAL_SNAPSHOT_RELEASED),
    ]
    for row, reason in cases:
        with continuation.snapshot_handover(tmp_path, row) as refusal:
            assert refusal.get("reason") == reason, (row, refusal)


def test_sleep_selection_reads_its_own_rows_from_the_canonical_root(tmp_path):
    from ouroboros import model_sleep
    from tests.test_model_sleep import _ctx, _result

    _result(tmp_path, "sleeper")
    _put_many(tmp_path, [
        ("run-own", {"task_id": "sleeper", "settled": True, "terminal_state": "succeeded"}),
        ("run-live", {"task_id": "sleeper"}),
        ("run-foreign", {"task_id": "other", "settled": True}),
    ])
    ctx = _ctx(tmp_path)
    ctx.drive_root = tmp_path / "child-drive"  # a child's own drive: custody lives on the canonical root
    oracle = [(run.run_id, run.terminal_state in custody.TERMINAL_STATES or bool(run.settled))
              for run in custody.replay(tmp_path).values() if run.task_id == "sleeper"]
    actual = [(rid, run.terminal_state in custody.TERMINAL_STATES or bool(run.settled))
              for rid, run in model_sleep._owned_runs(ctx).items()]
    assert actual == oracle == [("run-live", False), ("run-own", True)]
    assert model_sleep.selectors(ctx, runs=["run-own", "run-live"])["runs"] == ["run-own", "run-live"]
    for ghost in ("run-foreign", "run-missing"):
        with pytest.raises(ValueError, match=f"runs: {ghost} are not delegated runs of this task"):
            model_sleep.selectors(ctx, runs=[ghost])
    assert model_sleep.wake_reason(ctx, {"runs": ["run-live", "run-own"]}) == "run:run-own"
    assert model_sleep.wake_reason(ctx, {"runs": ["run-live"]}) == ""


# --- scale: Python decodes independent of unrelated closed history ---------------------


def _scale_store(root, unrelated):
    _seed_health(root)
    _put_many(root, [
        ("run-pay-live", {"task_id": "t-holder", "authority_source": "skill_payload", "target_root": "/payload/alpha",
                          "snapshot_id": "snap-pay"}),
        ("run-pay-done", {"task_id": "t-holder", "authority_source": "skill_payload", "target_root": "/payload/alpha",
                          "snapshot_id": "snap-done", **SETTLED, "patch_disposed": "applied"}),
    ])
    # Ordinary valid-JSON closed history: consumed outputs, foreign tasks, disposed payload runs.
    _put_many(root, [(f"old-{index:05d}", {
        "task_id": f"t-{index % 97}", "settled": True, "terminal_state": "succeeded", "output_artifact": "o.out",
        "output_complete": True, "output_consumed": True, "cost_usd": 0.01, "spend_disclosed": True,
        **({"authority_source": "skill_payload", "target_root": "/payload/beta", "snapshot_id": f"snap-{index}",
            "patch_disposed": "applied"} if index % 10 == 0 else {}),
    }) for index in range(unrelated)])


def _hand_over(root, row):
    from ouroboros import delegate_continuation as continuation

    with continuation.snapshot_handover(root, row) as refusal:
        return refusal


def _consumer_decodes(root):
    from ouroboros import delegate_continuation as continuation
    from ouroboros import model_sleep
    from ouroboros.delegate_shared import orphan_disposition_status, retry_result_status
    from ouroboros.delegate_terminal import refresh_disposed_reconciliation
    from ouroboros.tools.registry import ToolContext
    from ouroboros.worktree_removal import runs_of_snapshot

    reader = ToolContext(repo_dir=root / "repo", drive_root=root)
    reader.task_id = "reader"
    own = SimpleNamespace(task_id="own", drive_root=root, budget_drive_root=str(root), task_metadata={})
    consumers = {
        "health": lambda: _delegated_lines(root, task_id="own"),
        "sleep": lambda: model_sleep._owned_runs(own),
        "retry": lambda: retry_result_status(own, root, "run-snapshot"),
        "orphan": lambda: orphan_disposition_status(reader, root, "run-snapshot"),
        "continuation": lambda: continuation.bind_continuation(own, root, "run-own", **_CONTINUE),
        "hand-over": lambda: _hand_over(root, {"continuation_of": "run-snapshot", "snapshot_id": "snap-1"}),
        "read answer": lambda: _read_answer(root),
        "disposed refresh": lambda: refresh_disposed_reconciliation(root, "run-disposed", reader_task_id="owner"),
        "refused start": lambda: _refused_start(root, "snap-1"),
        "folder copy": lambda: runs_of_snapshot(root, "snap-2"),
        "payload inventory": lambda: current.payload_snapshot(root),
        "every row (old input)": lambda: custody.replay(root),
    }
    counts, answers = {}, {}
    for name, consumer in consumers.items():
        custody._CUSTODY.clear()
        with pytest.MonkeyPatch.context() as patch:
            seen = []
            real = current._decode
            patch.setattr(current, "_decode", lambda raw, seen=seen, real=real: seen.append(1) or real(raw))
            answers[name] = consumer()
        counts[name] = len(seen)
    custody._CUSTODY.clear()
    assert "run-pay-live" in answers["payload inventory"]["runs"] and answers["hand-over"] == {}
    sleep_terminals = [(rid, run.terminal_state in custody.TERMINAL_STATES or bool(run.settled))
                       for rid, run in answers["sleep"].items()]
    assert sleep_terminals == [("run-own", True), ("run-own-acked", True), ("run-own-live", False)]
    return counts


def test_python_decodes_do_not_grow_with_unrelated_closed_rows(tmp_path):
    small, large = tmp_path / "ten", tmp_path / "five-thousand"
    for root, unrelated in ((small, 10), (large, 5000)):
        root.mkdir()
        _scale_store(root, unrelated)
    few, many = _consumer_decodes(small), _consumer_decodes(large)
    oracle = "every row (old input)"
    assert many[oracle] - few[oracle] == 4990, "the spy sees every decode of the old input"
    assert {name: count for name, count in many.items() if name != oracle} == \
        {name: count for name, count in few.items() if name != oracle}, (few, many)
    assert few["retry"] == few["continuation"] == few["disposed refresh"] == few["refused start"] == few["folder copy"] == 1
    assert few["orphan"] == 2, "its named row, then ``lookup``'s fresh durable read of the same row"
