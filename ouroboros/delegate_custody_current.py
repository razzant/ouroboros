"""The store half of delegated custody: one row per run, reduced by the existing reducer.

``custody_runs`` is the authority for every run (indexed by task, project and invocation;
``state`` is the custody hold: ``held`` while the run is open, owned or holds an undisposed
patch, ``closed`` after). A pending start is the owner-held ``custody_open`` row
``invocation:<id>`` until its STARTED or definite refusal; a definite refusal moves it to
``custody_refused`` so the id's fate stays answerable. The task-scoped facts the evidence
reader needs without a run (the nudge stamp, a blocked attempt, patch verdicts) are the
``custody_marks`` row of the task. Closing a run also owes an addressed terminal-result
refresh; its receipt travels in ``delegated_runs`` until that refresh lands. A retained output
that lands after its run settled owes that receipt again (#1573): the receipt publishes it with the
local copy of the run's remote facts (``fact_snapshot``) its row pins, and that copy alone when its
collection records it later.

``publish`` is ONE ``BEGIN IMMEDIATE``: the reduced rows and the event's outbox row commit
together with its append ordinal and first-request/last-start invocation projection;
the chain append follows in commit order, and the outbox row is deleted only once the append
confirmed; a re-owed receipt is then refreshed outside any transaction. ``fold`` is the
importer's single pass over the retained chain.
"""
from __future__ import annotations

import logging
import os
import time
import threading
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from datetime import datetime, timezone
from json import dumps as json_dumps, loads as json_loads
from dataclasses import fields
from itertools import chain
from typing import Any, Callable, Dict, List, Optional

from ouroboros import store
from ouroboros.delegate_documents import DOCUMENT_IMPORT_TYPES, fold_document_import, opens_release
from ouroboros.delegate_pending import OPEN_FACT_TYPES, open_facts
from ouroboros.utils import append_jsonl

log = logging.getLogger(__name__)

HELD, CLOSED = "held", "closed"
# A registration a start created and no run row owns, owed its retirement once nothing uses it (the start never ran
# while another use held it, or its removal was not confirmed). START_FAILED transfers the duty in the same
# transaction. REGISTRATION_OWED can record it separately and PROJECT_RETIRED closes it on its engine.
OWED = "custody_registrations"
# Task-scoped rows on the marks row: patch verdicts kept whole, document imports folded by input (their owed
# managed releases by key).
MARK_TYPES = ("delegate_run_patch_verdict", *DOCUMENT_IMPORT_TYPES)
# Task-scoped attempt facts without a run: the evidence reader's ``nanny_nudge_recorded`` and
# ``delegate_start_attempted`` (the constants live beside that reader).
_NUDGE = "delegate_run_nanny_nudge_injected"
_ATTEMPTS = ("delegate_run_start_requested", "delegate_run_start_blocked", "delegate_run_configured_startup_fault")


class _Parsed(dict):
    """A row parsed from text for this decode alone: no reducer, cache or shared record holds it."""


def _parsed(text):
    facts = json_loads(text)
    return _Parsed(facts) if type(facts) is dict else facts  # any other value fails in ``_decode`` as before


def _decode(raw):
    from ouroboros.delegate_custody import RunCustody
    if type(raw) is not _Parsed:
        raw = deepcopy(raw)  # Reducer mutations must not also mutate the comparison snapshot.
    entry = RunCustody(**{f.name: raw[f.name] for f in fields(RunCustody) if f.name in raw})
    entry.verified_source_ranges = [tuple(pair) for pair in entry.verified_source_ranges]
    entry.output_reader_receipts = tuple(tuple(pair) for pair in entry.output_reader_receipts)
    # A folder copy's facts an older reducer kept name no file its applies wrote, only the last apply's key:
    # once an apply was attempted, what it wrote is unknown (``delegate_directory.older_apply``).
    if ("patch_apply_unknown" not in raw and entry.patch_apply_key and not entry.patch_disposed
            and (entry.resource_ref or {}).get("workspace_kind") == "directory"):
        entry.patch_apply_unknown = True
    for key, value in raw.items():
        if key.startswith("_"):
            setattr(entry, key, value)
    return entry


def collection_pending(entry, root=None) -> bool:
    """Collection debt, never retry eligibility. Only custody facts, even with a root."""
    from ouroboros.delegate_capture_attempt import capture_required, named_required, output_owed
    from ouroboros.delegate_registration_policy import evidence_only

    if entry is None or entry.review_owned:
        return False
    if not entry.terminal_source:
        return entry.terminal_read_owed is True
    return bool(not entry.ledger_recorded or not entry.settled or output_owed(entry)
        or (capture_required(entry) and (not entry.patch_captured or entry.capture_job.get("state") == "ready"
            or (entry.resource_ref.get("workspace_kind") == "directory" and evidence_only(entry))))
        or (named_required(entry) and entry.named_evidence.get("status") != "retained"))


def _held(entry) -> bool:
    return (not entry.settled or entry.project_owned or collection_pending(entry)
            or ((entry.engine_ref or {}).get("kind") == "remote" and not entry.remote_copy_retired)  # its host copy
            or (entry.mode != "plan" and (entry.snapshot_id or (entry.resource_ref.get("workspace_kind") == "directory"
                                      and entry.resource_ref.get("strategy") == "copy"))
                and not entry.patch_disposed))


def terminal_read_due(entry) -> bool:
    """On a held or requested run an old bill still gets a chance to recover a missing reply.
    This check never prolongs a registration or copy, nor replaces a full legacy artifact."""
    from ouroboros.delegate_custody import TERMINAL_STATES

    if not entry.settled or entry.terminal_source or entry.review_owned or entry.source == "deep_self_review":
        return False
    if entry.terminal_read_owed is not None:
        return entry.terminal_read_owed is True
    return (entry.terminal_state in TERMINAL_STATES and not entry.closed_absent_store_id
            and not (entry.output_artifact and entry.output_complete))


def _decode_all(rows: Dict[str, Dict[str, Any]]):
    return {rid: _decode(facts) for rid, facts in rows.items()}


def _decode_texts(rows: Dict[str, str]):
    """Rows as the store holds them. Every text is parsed before any row is decoded: torn JSON is the first failure."""
    return _decode_all({rid: _parsed(text) for rid, text in rows.items()})


# Keep this superset in sync with delegate_custody.settled_output_unread/undisposed_patches,
# _held here, and tools.delegate_integration._payload_delegation_busy; Python decides eligibility.
# ``machine_json`` writes NaN/Infinity, which Python reads but ``json_valid`` rejects (and newer
# SQLite reads NaN as NULL). Non-ordinary JSON passes, including invalid JSON's decode error.
# Valid JSON with malformed field shapes outside the selection is not globally validated here,
# nor are duplicate keys (SQLite reads the first, Python the last; writers store dicts).
# ``_MAYBE_UNREAD`` drops only a falsy ``output_complete`` (absent, null, false, numeric zero) or
# an ``output_consumed`` of true/numeric one; ``_MAY_HOLD_PAYLOAD`` drops only a payload run whose
# ``settled`` is true/numeric one AND whose ``patch_disposed`` is a non-empty string. Any other
# value (text, arrays, 2, ...) passes and Python decides. An absent field reads as its ``_decode``
# default, so every JSON term is coalesced: a SQL NULL would drop the row, not let Python decide.
_MAYBE_UNREAD = ("CASE WHEN json_valid(facts) THEN (COALESCE(json_extract(facts, '$.output_complete'), 0)<>0 "
                 "AND COALESCE(json_extract(facts, '$.output_consumed'), 0)<>1) ELSE 1 END")
_MAY_HOLD_PAYLOAD = ("CASE WHEN json_valid(facts) THEN "
                     "(COALESCE(json_extract(facts, '$.authority_source'), '')='skill_payload' "
                     "AND NOT (COALESCE(json_extract(facts, '$.settled'), 0)=1 "
                     "AND COALESCE(json_type(facts, '$.patch_disposed'), '')='text' "
                     "AND COALESCE(json_extract(facts, '$.patch_disposed'), '')<>'')) ELSE 1 END")


def _selected(txn, typed: str, legacy: str, params: tuple = ()):
    """Indexed current facts plus only the partial index's underived legacy rows."""
    from ouroboros.store_hot_facts import VERSION

    if int(txn.meta("schema_version") or VERSION) < VERSION:
        return legacy, params  # the import owner has not prepared this store's columns yet
    return ("run_id IN (SELECT run_id FROM custody_runs WHERE facts_derived=1 AND (" + typed + ") "
            "UNION SELECT run_id FROM custody_runs INDEXED BY custody_underived_hot "
            "WHERE facts_derived IS NULL AND (" + legacy + "))", params + params)


_TREE = "root_task_id=? OR (root_task_id='' AND task_id=?)"
_LEGACY_TREE = "json_extract(facts, '$.root_task_id')=? OR (json_extract(facts, '$.root_task_id')='' AND task_id=?)"


def runs(root, where: str = "", params: tuple = (), *, transaction=None):
    """Custody selected by typed columns (all runs when unfiltered). One project's runs (``project_id=?``) read through
    its partial index, which equality alone never meets; an empty id, a legal input, reads as before."""
    if where == "project_id=?" and params and params[0]:
        where = PROJECT_WHERE
    with (nullcontext(transaction) if transaction is not None else store.open_store(root, write=False)) as txn:
        raw = txn.custody_raw_rows(where, params)
    return _decode_texts(raw)


def has_runs(root) -> bool:
    """Whether custody holds any run at all: one row probed, nothing decoded."""
    with store.open_store(root, write=False) as txn:
        return txn.conn.execute("SELECT 1 FROM custody_runs LIMIT 1").fetchone() is not None


def historical_runs(root):
    """Yield (run id, body) for the initial ID set, in order. Only its covering index is read at once.
    PERSIST releases the store before decoding the ID capture or any page; a missing body invalidates discovery."""
    with store.open_store(root, write=False) as txn:
        raw = txn.conn.execute("SELECT json_group_array(run_id) FROM custody_runs").fetchone()[0]
    # Restore BINARY order off-lock, including NULL first so an unaddressable row still fails the page check.
    ids = sorted(json_loads(raw), key=lambda rid: (rid is not None, rid))
    page_size = 128
    for start in range(0, len(ids), page_size):
        page = ids[start:start + page_size]
        rows = runs(root, "run_id IN (SELECT value FROM json_each(?))", (json_dumps(page),))
        if len(rows) != len(page):
            raise store.StoreLost("Historical custody changed during discovery")
        yield from rows.items()


def historical_review_task_ids(root) -> set[str]:
    """Review owners among the run ids present when discovery started."""
    return {entry.task_id for _, entry in historical_runs(root) if entry.task_id and entry.review_owned}


# The held rows are a few current runs among every closed one. Under the planner statistics the maintenance
# child's ANALYZE writes, SQLite would rather walk every run in run_id order than sort these few (always before
# 3.46: tests/test_cost_contract.py B7); ``unlikely`` states the selection is rare, so the read stays on its index.
HELD_WHERE = "unlikely(state=?)"
PROJECT_WHERE = "project_id<>'' AND project_id=?"  # a non-empty project's runs: ``custody_project`` is partial


# The held rows' facts as this process last read them: data root -> run id -> (stamp, facts). The stamp
# (``write_seq``, ``updated_at``) moves with every write of the row (``Txn.put_custody``; the hot-fact trigger
# for an older writer), so the readers of the held set (the body's tick, the custody sweep's audits) list stamps
# and fetch and decode only the rows written since. It keeps held rows only: one that left the set goes at the
# next listing. Below the stamped schema nothing is kept and every row is read, as before.
_HELD_SEEN: Dict[str, Dict[str, tuple]] = {}
_HELD_LOCK = threading.Lock()
# The custody commits this process made (``publish``): a reader on its own cadence (the body's tick) lists the held
# set again at once after one, and at that cadence for another process's writes.
_LOCAL_WRITES = [0]


def local_writes() -> int:
    return _LOCAL_WRITES[0]


def held_stamped(root) -> Optional[Dict[str, tuple]]:
    """Every held row's stamp and facts in one read (``_held_listing``; the facts are shared: decode before any
    change), so a reader keeping its own decoded rows decodes only those whose stamp moved; None below the schema."""
    with store.open_store(root, write=False) as txn:
        listing = _held_listing(txn, root)
    if listing is None:
        return None
    facts = _held_facts(root, listing)
    return {rid: (listing[0][rid], facts[rid]) for rid in facts}


def _held_listing(txn, root, also: str = "", params: tuple = ()):
    """Inside a read: every held row's stamp, the ids ALSO selects among them, and the facts text of the
    selected rows this process holds no current copy of; None below the stamped schema."""
    from ouroboros.store_hot_facts import VERSION

    if int(txn.meta("schema_version") or VERSION) < VERSION:
        return None
    stamps = {record["run_id"]: (record["write_seq"], record["updated_at"]) for record in txn.conn.execute(
        f"SELECT run_id, write_seq, updated_at FROM custody_runs WHERE {HELD_WHERE}", (HELD,))}
    selected = sorted(stamps) if not also else sorted(record["run_id"] for record in txn.conn.execute(
        f"SELECT run_id FROM custody_runs WHERE {HELD_WHERE} AND ({also})", (HELD, *params)))
    with _HELD_LOCK:
        seen = _HELD_SEEN.get(str(root)) or {}
        known = {rid: seen[rid] for rid in stamps if rid in seen and seen[rid][0] == stamps[rid]}
    moved = [rid for rid in selected if rid in stamps and rid not in known]
    texts = {record["run_id"]: record["facts"] for record in txn.conn.execute(
        "SELECT run_id, facts FROM custody_runs WHERE run_id IN (SELECT value FROM json_each(?))",
        (json_dumps(moved),))} if moved else {}
    return stamps, selected, known, texts


def _held_facts(root, listing) -> Dict[str, Dict[str, Any]]:
    """After the read: the selected rows' facts (shared: decode them before any change), the moved ones parsed now."""
    stamps, selected, known, texts = listing
    known = {**known, **{rid: (stamps[rid], json_loads(text)) for rid, text in texts.items()}}
    with _HELD_LOCK:
        _HELD_SEEN[str(root)] = known
    return {rid: known[rid][1] for rid in selected if rid in known}


def held_runs(root, also: str = "", params: tuple = ()):
    """The held runs, narrowed by ALSO (a predicate over the row with PARAMS); a row this process read at its
    current stamp is not fetched or parsed again (``_held_listing``)."""
    with store.open_store(root, write=False) as txn:
        listing, raw = _capture_held(txn, root, also, params)
    return _read_held(root, listing, raw)


def _capture_held(txn, root, also, params=()):
    listing = _held_listing(txn, root, also, params)
    return listing, None if listing is not None else txn.custody_raw_rows(
        f"{HELD_WHERE} AND ({also})" if also else HELD_WHERE, (HELD, *params))


def _read_held(root, listing, raw):
    if listing is None:
        return _decode_texts(raw)
    return _decode_all(_held_facts(root, listing))


# An open run (no durable settlement) is always held (``_held``), so the open runs are the held rows whose facts do
# not say ``settled``. SQL drops only a definite true/numeric-one ``settled``; any other value (and ``machine_json``'s
# NaN/Infinity, which ``json_valid`` rejects) passes and Python decides, as over ``runs``.
_MAYBE_OPEN = "CASE WHEN json_valid(facts) THEN COALESCE(json_extract(facts, '$.settled'), 0)<>1 ELSE 1 END"


def open_held_runs(root):
    """The held runs that may still be open, on the held index: the open-only question's read. The settled held rows
    (an undisposed patch, an owned registration, collection debt) are neither fetched nor decoded; the caller's
    ``not settled`` decides (``delegate_custody_reconcile.open_runs``)."""
    return held_runs(root, _MAYBE_OPEN)


def _capture_open_work(root, also=_MAYBE_OPEN):
    with store.open_store(root, write=False) as txn:
        held = _capture_held(txn, root, also)
        starts = txn.conn.execute("SELECT id, facts FROM obligations WHERE set_name='custody_open' "
                                  "AND id GLOB 'invocation:*' ORDER BY id").fetchall()
    return held, starts


def open_held_and_pending(root):
    """One snapshot for a reader of both sides of STARTED, including review starts; unreadable rows raise."""
    from ouroboros.delegate_pending import current_rows

    held, starts = _capture_open_work(root)
    return _read_held(root, *held), current_rows(root, [json_loads(row["facts"]) for row in starts])


def open_direct_work(root, seen=None):
    """``open_held_and_pending`` of the runs that write a folder themselves, with the stamp of every row it read: while
    that equals ``seen`` nothing is parsed and the runs are None. Below the stamped schema there is no stamp."""
    from ouroboros.delegate_directory import writes_directly
    from ouroboros.delegate_pending import current_rows

    (listing, raw), starts = _capture_open_work(root, "")
    stamp = (listing[0], [tuple(row) for row in starts]) if listing is not None else None
    if stamp is not None and stamp == seen:
        return stamp, None, ()
    held = _held_facts(root, listing) if stamp is not None else {rid: _parsed(text) for rid, text in raw.items()}
    direct = {rid: facts for rid, facts in held.items() if writes_directly(facts)}
    return stamp, _decode_all(direct), current_rows(root, [json_loads(row["facts"]) for row in starts])


def open_work_custody(root):
    """Activity's open runs and ordinary unbound starts at the same read boundary.

    Closed/refused history is not fetched. STARTED removes the request and inserts the run in one commit.
    An unbound request is not an observed run and supplies no Stop custody, lookup-only decision or not.
    Starts are filed by their tree and, once accepted, by each saved successor whose Resume accepted them.
    """
    from ouroboros.delegate_registration_policy import review_owned_source
    from ouroboros.delegate_resume import resume_holders

    held, rows = _capture_open_work(root)
    starts, unreadable = {}, False
    for row in rows:
        try:
            facts = json_loads(row["facts"])
        except ValueError:
            unreadable = True
            continue
        request = facts.get("request") if isinstance(facts, dict) else None
        if not isinstance(request, dict):
            unreadable = True
            continue
        if review_owned_source(request.get("source")):
            continue
        invocation, task = row["id"].removeprefix("invocation:"), str(request.get("task_id") or "")
        tree = str(request.get("root_task_id") or task)
        if not (invocation and task and tree) or request.get("invocation_id") not in (None, "", invocation):
            unreadable = True
            continue
        decisions = facts.get("resume_decisions")
        accepted = isinstance(decisions, dict) and bool(decisions)
        # A Continue whose own Resume accepted its predecessor's start carries it too (``resume_holders``).
        for holder in (tree, *(resume_holders(facts, tree) if accepted else ())):
            starts.setdefault(holder, []).append((invocation, accepted))
    return _read_held(root, *held), starts, unreadable


def _any_of(*terms: str) -> str:
    """A disjunction read as the union of its terms, each on its own index. Under the same statistics
    SQLite 3.46+ plans ``state=? OR output_unread=1`` (two-valued columns) as a scan of every run."""
    return "run_id IN (" + " UNION ".join(f"SELECT run_id FROM custody_runs WHERE {term}" for term in terms) + ")"


def _health_rows(root, task_id: str = "") -> Dict[str, str]:
    """The rows the context's delegated-run lines can name, as text, in ONE read and ``run_id`` order:
    the reader's own runs, every held run (an undisposed patch is held) and every run whose
    output may be unread. A superset: the callers' own predicates decide, as over ``runs``."""
    terms, legacy, params = [HELD_WHERE, "unlikely(output_unread=1)"], f"state=? OR {_MAYBE_UNREAD}", (HELD,)
    if task_id:
        terms, legacy, params = ["task_id=?", *terms], f"task_id=? OR {legacy}", (str(task_id), HELD)
    with store.open_store(root, write=False) as txn:
        return txn.custody_raw_rows(*_selected(txn, _any_of(*terms), legacy, params))


def health_runs(root, task_id: str = ""):
    """Eager reference for selection and parity checks. Context builds use ``visit_health_runs``."""
    return _decode_texts(_health_rows(root, task_id))


def visit_health_runs(root, task_id: str, visit) -> int:
    """Visit one decoded run at a time after one selected read. Return the row count (#4646).

    Fresh JSON belongs to this reader alone; it needs no recursive copy. Preserve the full reader's
    error order: the first JSON error, otherwise the first row conversion error. The caller must
    wait for a successful return before publishing anything collected by ``visit``.
    """
    rows = _health_rows(root, task_id)
    texts = iter(rows.items())
    for run_id, text in texts:
        facts = _parsed(text)
        try:
            entry = _decode(facts)
        except Exception:  # saving the error in a local would retain these rows through its traceback
            for _, later in texts:
                json_loads(later)  # a later row's malformed JSON is the failure instead
            raise
        del facts
        visit(run_id, entry)
        del entry
    return len(rows)


def run(root, run_id: str):
    with store.open_store(root, write=False) as txn:
        facts = txn.custody_row(str(run_id or ""))
    return None if facts is None else _decode(facts)


def tree_task_ids(root, tree_id: str) -> List[str]:
    """Every task of a tree that ever delegated (a bound run, a pending or a refused request) —
    the census the root's sleep check needs for members whose result row is gone (one SQL pass
    over the run facts, no Python decode, plus the request rows)."""
    from ouroboros.store_hot_facts import tree_requests

    tree = str(tree_id or "")
    with store.open_store(root, write=False) as txn:
        where, params = _selected(txn, _TREE, _LEGACY_TREE, (tree, tree))
        ids = {record["task_id"] for record in txn.conn.execute(
            f"SELECT DISTINCT task_id FROM custody_runs WHERE task_id<>'' AND {where}", params)}
        for _name, _identity, facts in tree_requests(txn, tree, refused=True):
            request = facts.get("request") if isinstance(facts.get("request"), dict) else {}
            tid = str(request.get("task_id") or "")
            if tid:
                ids.add(tid)
    return sorted(ids)


def tree_billing_group(root, tree_id: str) -> Optional[Dict[str, Any]]:
    """The admission bucket a tree's delegated starts carried (a bound run's request, else a
    pending request): the late settlement's lineage when no execution scope is active. An
    older start's ``unavailable:`` stand-in names no bucket and is skipped."""
    from ouroboros.usage_admission import UNAVAILABLE_GROUP_PREFIX
    from ouroboros.store_hot_facts import tree_requests

    tree = str(tree_id or "")
    with store.open_store(root, write=False) as txn:
        where, params = _selected(txn, f"billing_group_id<>'' AND ({_TREE})",
            f"json_extract(facts, '$.billing_group.billing_group_id')<>'' AND ({_LEGACY_TREE})", (tree, tree))
        carried = [json_loads(record["facts"]) for record in txn.conn.execute(
            f"SELECT facts FROM custody_runs WHERE {where} ORDER BY updated_at, run_id", params)]
        requests = [facts["request"] for _name, key, facts in tree_requests(txn, tree) if key.startswith("invocation:")]
    for facts in carried:
        group = facts.get("billing_group") or {}
        if "billing_group_limit_usd" in group and not str(group["billing_group_id"]).startswith(UNAVAILABLE_GROUP_PREFIX):
            return dict(group)
    for request in requests:
        group = request.get("billing_group") or {}
        if (str(request.get("root_task_id") or request.get("task_id") or "") == tree
                and group.get("billing_group_id") and "billing_group_limit_usd" in group
                and not str(group["billing_group_id"]).startswith(UNAVAILABLE_GROUP_PREFIX)):
            return dict(group)
    return None


def marks(root, task_id: str) -> Dict[str, Any]:
    with store.open_store(root, write=False) as txn:
        return txn.get_row("custody_marks", str(task_id or "")) or {}


def pending(root):
    from ouroboros.delegate_pending import current_rows

    with store.open_store(root, write=False) as txn:
        rows = txn.set_rows("custody_open")
    return current_rows(root, [facts for key, facts in rows.items() if key.startswith("invocation:")])


def _cascade_members(txn, target):
    """Follow only persisted parent edges, including bridges whose tasks have finished."""
    return {row[0] for row in txn.conn.execute(
        "WITH RECURSIVE branch(id) AS (VALUES (?) UNION SELECT t.task_id FROM branch "
        "JOIN tasks AS t INDEXED BY tasks_parent ON t.parent_task_id=branch.id) SELECT id FROM branch", (target,))}


def _cascade_runs(txn, target, members):
    owners = "task_id IN (SELECT value FROM json_each(?))"
    where, params = _selected(txn,
        f"run_id IN (SELECT run_id FROM custody_runs INDEXED BY custody_task WHERE {owners} AND state='held' "
        "UNION ALL SELECT run_id FROM custody_runs INDEXED BY custody_root WHERE root_task_id=? AND state='held')",
        "unlikely(state='held') AND CASE WHEN json_valid(facts) THEN "
        f"{owners} OR json_extract(facts, '$.root_task_id')=? ELSE 1 END",
        (json_dumps(sorted(members)), target))
    query = f"SELECT facts FROM custody_runs WHERE ({where}) AND {_MAYBE_OPEN} ORDER BY run_id"
    for row in txn.conn.execute(query, params):
        facts = json_loads(row[0])
        if not facts.get("settled") and (facts.get("task_id") in members or facts.get("root_task_id") == target):
            yield facts


def cascade_open_runs(root, target):
    if not target:
        return []
    with store.open_store(root, write=False) as txn:
        rows = list(_cascade_runs(txn, target, _cascade_members(txn, target)))
    return [_decode(facts) for facts in rows]


def cascade_work_open(root, target):
    """One snapshot of the tree's open bound runs, for both Stop admission and its physical postcondition.
    An accepted start no run answers is a fact on its task, not Stop custody: no engine run exists to cancel and
    only a later lookup can answer it, so a Stop that counted it could never settle."""
    if not target:
        return False
    with store.open_store(root, write=False) as txn:
        return next(_cascade_runs(txn, target, _cascade_members(txn, target)), None) is not None


def tree_unbound_starts(root, tree: str) -> list:
    """The ordinary, still unbound starts of this tree, from the same open set that STARTED removes them from."""
    from ouroboros.delegate_registration_policy import review_owned_source
    from ouroboros.store_hot_facts import tree_requests

    with store.open_store(root, write=False) as txn:
        rows = tree_requests(txn, tree)
    return sorted({str(row["invocation_id"]) for _, key, facts in rows if key.startswith("invocation:")
                   and (row := facts["request"]).get("invocation_id") and not review_owned_source(row.get("source"))})


def task_snapshot(root, task_id: str = "", *, root_task_id: str = "", wait_sec=store.STORE_WAIT_SEC,
                  review_wave_id="", include_closed_cost=False):
    """Runs and pending starts share one read. Only cost callers select indexed closed diagnostics as well."""
    from ouroboros.delegate_pending import current_rows
    from ouroboros.execution_domain import PEER_ENGINE
    from ouroboros.store_hot_facts import closed_claim_cost_rows, tree_requests

    mine = str(task_id or "")
    with store.open_store(root, write=False, wait_sec=wait_sec) as txn:
        closed = closed_claim_cost_rows(txn, mine, root_task_id, review_wave_id) if include_closed_cost else ()
        if root_task_id:
            where, params = _selected(txn, _TREE, _LEGACY_TREE, (root_task_id, root_task_id))
            if review_wave_id:
                where, params = f"({where}) AND json_extract(facts, '$.review_wave_id')=?", (*params, review_wave_id)
            raw = txn.custody_raw_rows(where, params)
            requests = [facts for _, _, facts in tree_requests(txn, root_task_id)
                        if not review_wave_id or facts["request"].get("review_wave_id") == review_wave_id]
        else:
            # A skill's billing key addresses one purchase within the task (including the shared Skills page).
            args = (mine, review_wave_id) if review_wave_id else (mine,)
            wave = " AND json_extract(facts, '$.review_wave_id')=?" if review_wave_id else ""
            raw = txn.custody_raw_rows("task_id=?" + wave, args)
            wave = " AND json_extract(facts, '$.request.review_wave_id')=?" if review_wave_id else ""
            requests = [json_loads(row["facts"]) for row in txn.conn.execute(
                "SELECT facts FROM obligations WHERE set_name='custody_open' "
                "AND CAST(json_extract(facts, '$.request.task_id') AS TEXT)=?" + wave + " ORDER BY rowid", args)]
    runs_by_id = {rid: _parsed(text) for rid, text in raw.items()}
    if root_task_id and mine:
        runs_by_id = {rid: facts for rid, facts in runs_by_id.items() if facts.get("task_id") == mine}
        requests = [facts for facts in requests if facts["request"].get("task_id") == mine]
    result = {"runs": _decode_all(runs_by_id), "pending": current_rows(root, requests)}
    if closed:
        result["closed_unpriced"] = [(iid, owner, tree) for iid, owner, tree, kind in closed if kind != PEER_ENGINE]
    return result


# A whole-tree closure question drops only the runs whose facts definitely say settled (true or numeric one) with a
# terminal state; open runs, a settled run with no or another terminal state (``CLOSED_ABSENT`` leaves it empty) and
# non-ordinary JSON pass, and the caller's predicate decides, as over ``runs``. ``state`` cannot answer it: a closed
# row may hold no terminal state.
_MAYBE_UNFINISHED = ("CASE WHEN json_valid(facts) THEN NOT (COALESCE(json_extract(facts, '$.settled'), 0)=1 "
                     "AND COALESCE(json_type(facts, '$.terminal_state'), '')='text' "
                     "AND json_extract(facts, '$.terminal_state') IN (SELECT value FROM json_each(?))) ELSE 1 END")


def tree_closure(root, root_task_id: str, task_id: str = "", *, wait_sec=store.STORE_WAIT_SEC, transaction=None):
    """ONE transaction's answer to "is this tree's delegated work over?": ``runs``, TASK_ID's own runs in the tree;
    ``unfinished``, the tree's runs that may not be settled with a terminal state (``_MAYBE_UNFINISHED``: the settled
    majority is neither fetched nor decoded); ``pending``, every pending invocation of the tree, as
    ``task_snapshot(root_task_id=...)`` reads them.
    SQL visits the runs of this tree once."""
    from ouroboros.delegate_custody import TERMINAL_STATES
    from ouroboros.delegate_pending import current_rows
    from ouroboros.store_hot_facts import tree_requests

    mine = str(task_id or "")
    with (nullcontext(transaction) if transaction is not None
          else store.open_store(root, write=False, wait_sec=wait_sec)) as txn:
        where, params = _selected(txn, _TREE, _LEGACY_TREE, (root_task_id, root_task_id))
        own = txn.custody_raw_rows(f"({where}) AND task_id=?", (*params, mine)) if mine else {}
        maybe = txn.custody_raw_rows(f"({where}) AND ({_MAYBE_UNFINISHED})",
                                     (*params, json_dumps(sorted(TERMINAL_STATES))))
        requests = [facts for _, _, facts in tree_requests(txn, root_task_id)]
    runs = _decode_texts(own)
    return {"runs": {rid: entry for rid, entry in runs.items() if entry.task_id == mine},
            "unfinished": _decode_texts(maybe),
            "pending": current_rows(root, requests)}


def drive_work_open(root, trees, members, *, transaction=None):
    """An addressed family's open run, start or still-owed capture; never read request sources."""
    return work_open(root, trees, members, transaction=transaction) != ""


# An answerless start holds a finished work's folders for at most this long (#6952): the start and its
# unknown cost stay on record as they are, and only the folders' reason expires. The engine's own
# recovery settles an answerable start within the window (start claims, #5147; the retained-history
# check, #6796); a start still without an answer past it waits for no further answer.
OPEN_START_SETTLE_SEC = 7 * 86400
# The typed holds ``work_open`` names: an open run or still-owed capture (``RUN_OPEN``), or an open
# start that could still have written to the work (``START_OPEN``). ``drive_use`` maps them to its
# hold classes.
RUN_OPEN, START_OPEN = "run", "start"
# A start's own recorded facts that name a folder or a writable resource: one named, a start could
# have written there whatever its grant said (the read-only question's proof, #6952).
_START_PLACES = ("execution_root", "snapshot_id", "target_root", "registration_workspace",
                 "thread_id", "resource_ref", "capture_id", "snapshot_task_id")


def _read_only_question(request: dict) -> bool:
    """Whether the row itself proves the start a read-only question that names no folder: granted
    ask/readonly (on the row or its recorded shape) and no folder or writable resource bound on it."""
    shape = request.get("request_shape")
    shape = shape if isinstance(shape, dict) else {}
    mode = str(request.get("execution_mode") or shape.get("mode") or "")
    access = str(request.get("effective_access") or shape.get("access") or "")
    return mode == "ask" and access == "readonly" and not any(request.get(key) for key in _START_PLACES)


def _start_holds_work(request) -> bool:
    """Whether one open start's own row still names a reason to keep its work's folders (#6952).

    A read-only question naming no folder could not have written anywhere: never a reason. A start
    past ``OPEN_START_SETTLE_SEC`` without an answer is no reason either — its settle is bounded,
    and the row stays on record. An unreadable request, a missing clock or a start that could have
    written holds, as every unknown holds, until its answer ends the row or the window ends it.
    """
    if not isinstance(request, dict):
        return True  # the row's own request is unreadable: nothing proves it left or stayed
    if _read_only_question(request):
        return False  # it could not have written anywhere
    text = request.get("ts")
    asked = None
    if isinstance(text, str) and text:
        try:
            asked = datetime.fromisoformat(text)
        except ValueError:
            asked = None  # a clock the row cannot say: its age cannot be proven
    if asked is None:
        return True
    if asked.tzinfo is None:
        asked = asked.replace(tzinfo=timezone.utc)
    return time.time() - asked.timestamp() <= OPEN_START_SETTLE_SEC


def work_open(root, trees, members, *, transaction=None):
    """``drive_work_open`` as the typed hold it names (``RUN_OPEN`` or ``START_OPEN``, ``""`` for
    none): an open run or still-owed capture, or an open start that could still have written to the
    work. A pending start holds a finished work's folders only while it could still have written
    there (#6952): a read-only question naming no folder never holds them, and no answerless start
    holds them past ``OPEN_START_SETTLE_SEC``. The start and its unknown cost stay on record either
    way. Never reads request sources: the start's own row decides, not its body's source."""
    from ouroboros.delegate_capture_attempt import capture_required
    from ouroboros.store_hot_facts import tree_requests

    addresses = sorted(set(trees) | set(members))
    if not addresses:
        return ""
    selected = " IN (SELECT value FROM json_each(?))"
    with (nullcontext(transaction) if transaction is not None else store.open_store(root, write=False)) as txn:
        where, params = _selected(txn, "root_task_id" + selected + " OR task_id" + selected,
                                  "json_extract(facts, '$.root_task_id')" + selected + " OR task_id" + selected,
                                  (json_dumps(sorted(trees)), json_dumps(sorted(members))))
        for (raw,) in txn.conn.execute(f"SELECT facts FROM custody_runs WHERE ({where}) AND CASE "
                                       "WHEN NOT json_valid(facts) THEN 1 WHEN json_type(facts)<>'object' THEN 1 "
                                       "ELSE COALESCE(json_extract(facts, '$.settled'), 0)<>1 "
                                       "OR json_extract(facts, '$.capture_job.state') IN ('pending','ready') END", params):
            # Ready is a receipt, not a duty. A successor takes over the snapshot;
            # the predecessor's ready receipt remains, and the successor is checked independently.
            try:
                facts = json_loads(raw)
                if facts.get("settled") != 1 or capture_required(_decode(facts)):
                    return RUN_OPEN
            except (ValueError, TypeError, AttributeError, KeyError):
                return RUN_OPEN
        # The root index falls back to the exact task id for older requests.
        for _set, _key, facts in tree_requests(txn, *addresses):
            if _start_holds_work(facts.get("request")):
                return START_OPEN
        return ""


def registration_snapshot(root, project_id, engine, *, include_runs=True):
    """The run, pending request and exact retirement duty cannot cross a read gap at STARTED."""
    with store.open_store(root, write=False) as txn:
        named = runs(root, "project_id=?", (project_id,), transaction=txn) if include_runs else {}
        pending, owed = _registration_duties(txn, project_id, engine)
    return named, _registration_requests(pending, project_id), json_loads(owed) if owed is not None else None


def _registration_duties(txn, project_id, engine):
    from ouroboros.store_capture import capture

    pending = capture(txn.conn, "SELECT facts FROM obligations WHERE set_name='custody_open' AND "
                      "CASE WHEN json_valid(facts) THEN json_extract(facts, '$.request.project_id')=? ELSE 1 END "
                      "ORDER BY id", (project_id,), ("facts",)).text
    row = txn.conn.execute("SELECT facts FROM obligations WHERE set_name=? AND id=?",
                           (OWED, owed_key(project_id, engine))).fetchone()
    return pending, row[0] if row else None


def _registration_requests(raw, project_id):
    return [row for (facts,) in json_loads(raw) if (row := json_loads(facts)["request"])
            and row.get("project_id") == project_id]


def _registration_stamps(txn, project_id):
    from ouroboros.store_capture import capture
    from ouroboros.store_hot_facts import VERSION

    seq = "write_seq" if int(txn.meta("schema_version") or VERSION) >= VERSION else "NULL AS write_seq"
    where = PROJECT_WHERE if project_id else "project_id=?"
    return capture(txn.conn, f"SELECT run_id,{seq},updated_at FROM custody_runs WHERE {where} ORDER BY rowid",
                   (project_id,), ("run_id", "write_seq", "updated_at")).text


def registration_project_ids(root) -> set:
    """Historical discovery: one indexed column, not every registered run's body."""
    with store.open_store(root, write=False) as txn:
        raw = txn.conn.execute("SELECT json_group_array(project_id) FROM ("
                               "SELECT DISTINCT project_id FROM custody_runs WHERE project_id<>'')").fetchone()[0]
    return set(json_loads(raw))


def registration_run_stamps(root, project_id):
    """The historical walk's narrow observation before acquiring the candidate's lock."""
    with store.open_store(root, write=False) as txn:
        return _registration_stamps(txn, project_id)


def registration_membership_changed(before, observed, relevant):
    """Preserve the pre-lock membership fence. Existing rows use their fresh, post-lock bodies, not old revisions."""
    if before == observed[0]:
        return False
    before, after = ({rid for rid, _, _ in json_loads(raw)} for raw in (before, observed[0]))
    return bool(before - after) or any(rid not in before for rid in relevant)


def registration_observation(root, project_id, engine):
    """Outside the route lock: capture exact ids/revisions, pending starts and OWED together, then take bounded
    body reads. The stamp check after the last page closes STARTED's pending-to-run race and a moving body read."""
    from ouroboros.store_capture import capture

    with store.open_store(root, write=False) as txn:
        stamps = _registration_stamps(txn, project_id)
        pending, owed = _registration_duties(txn, project_id, engine)
    ids = [row[0] for row in json_loads(stamps)]
    named = {}
    for offset in range(0, len(ids), 64):  # PERSIST: no SHARED read blocks COMMIT for an entire project's bodies
        with store.open_store(root, write=False) as txn:
            bodies = capture(txn.conn, "SELECT run_id,facts FROM custody_runs WHERE run_id IN "
                             "(SELECT value FROM json_each(?))", (json_dumps(ids[offset:offset + 64]),),
                             ("run_id", "facts"))
        named.update((rid, _decode(_parsed(facts))) for rid, facts in bodies.tuples())
    stamp = stamps, pending, owed
    if not registration_unchanged(root, project_id, engine, stamp):
        raise store.StoreError("the registration's custody changed during observation")
    return named, _registration_requests(pending, project_id), json_loads(owed) if owed is not None else None, stamp


def registration_unchanged(root, project_id, engine, stamp):
    """A cheap final recheck, even after an unrelated write: indexed run stamps and addressed duties, no run bodies."""
    stamps, pending, owed = stamp
    with store.open_store(root, write=False) as txn:
        return (_registration_stamps(txn, project_id) == stamps
                and _registration_duties(txn, project_id, engine) == (pending, owed))


_REMOVALS = "custody_registration_removals"
REGISTRATION_SETS = (OWED, _REMOVALS)
_REMOVAL_STAMP = "registration_removal_stamp"
REMOVAL_EVENT = "delegate_run_registration_removal"


def _removal_group(project_id, engine):
    from ouroboros.execution_domain import registration_engine

    route, store_id = registration_engine(engine)
    return json_dumps([project_id, route]), store_id


def registration_revision(root):
    """The last removal change, observed before the engine names the project."""
    with store.open_store(root, write=False) as txn:
        return txn.meta(_REMOVAL_STAMP) or ""


def removal_status(root, project_id, engine):
    from ouroboros.execution_domain import registration_engine

    group, store_id = _removal_group(project_id, engine)
    with store.open_store(root, write=False) as txn:
        marks = txn.get_row(_REMOVALS, group) or {}
        lane = marks.get(store_id, "")
        if not lane and ("" in marks or (not store_id and marks)):
            lane = "store_unproven"
        if not lane and registration_engine(engine)[0] is None:
            # Older installations recorded a historical DELETE only in the owned engine's walk.
            row = txn.conn.execute(
                "SELECT json_extract(value, '$.historical_walk.pending.store_id') FROM meta "
                "WHERE key='job:runtime_retirement' AND json_extract(value, '$.historical_walk.pending.project_id')=? "
                "AND json_extract(value, '$.historical_walk.pending.shared') IS NULL",
                (project_id,)).fetchone()
            if row and (not store_id or not row[0] or row[0] == store_id):
                lane = "historical_walk" if store_id and row[0] else "store_unproven"
        return lane, txn.meta(_REMOVAL_STAMP) or ""


def mark_removal(root, project_id, engine, lane, *, creator=None):
    from ouroboros import delegate_custody as custody

    # An unsent creator has no run to carry its duty across a crash. Open the duty with the intent.
    kind = custody.REGISTRATION_OWED if creator is not None else REMOVAL_EVENT
    if not custody.emit(root, kind, {"project_id": project_id, **engine, **(creator or {}), "removal_lane": lane}):
        raise OSError("registration removal could not be recorded")


def commit_removal_marks(root, engine, marks, *, checkpoint=None):
    """Apply the ordered removal events and an optional job checkpoint in one store transaction. The outbox is
    committed with them; its archive is serviced outside the route lock. No creating duty or START uses this door."""
    from ouroboros.delegate_custody import _event_row
    from ouroboros.delegate_invocation import ORDINAL

    if not marks and checkpoint is None:
        return
    with store.open_store(root, write=True) as txn:
        if int(txn.meta("schema_version") or 1) < store.SCHEMA_VERSION:
            raise store.StoreMigrating("registration release waits for the current custody schema")
        if checkpoint is not None:
            checkpoint(txn)
        for project_id, lane in marks:
            event = _event_row(REMOVAL_EVENT, {**engine, "project_id": project_id, "removal_lane": lane,
                                             "custody_ordinal": int(txn.meta(ORDINAL) or 0) + 1})
            _reduce(txn, event, {}, {})
            txn.outbox_put(event)


def _removal_change(marks, store_id, event):
    if lane := event["removal_lane"]:
        marks[store_id] = lane
    else:
        marks.pop(store_id, None)
    return marks


def owed_registrations(root) -> List[Dict[str, Any]]:
    """Every owed registration retirement (``OWED``): a few rows, each removed by its registration's retirement."""
    with store.open_store(root, write=False) as txn:
        return list(txn.set_rows(OWED).values())


def payload_snapshot(root):
    """ONE transaction's view of who may hold a skill payload: the payload runs not surely
    settled and disposed, and every pending invocation (a holder whose REQUESTED becomes
    STARTED between two reads would be in neither). Target, owner and terminality checks
    belong to the caller, after this transaction closes."""
    from ouroboros.delegate_pending import current_rows

    with store.open_store(root, write=False) as txn:
        raw = txn.custody_raw_rows(*_selected(txn, "payload_held=1", _MAY_HOLD_PAYLOAD))
        requests = [facts for key, facts in txn.set_rows("custody_open").items() if key.startswith("invocation:")]
    return {"runs": _decode_texts(raw), "pending": current_rows(root, requests)}


def invocation(root, invocation_id: str, request_facts: Callable) -> Optional[Dict[str, Any]]:
    """The first request and last STARTED, with an explicit path for legacy rows."""
    from ouroboros.delegate_invocation import read

    return read(root, invocation_id, request_facts)


def unreadable(root) -> bool:
    """Whether the store cannot answer custody (the ``custody_log_unreadable`` of the store era)."""
    try:
        with store.open_store(root, write=False) as txn:
            txn.phase()
        return False
    except store.StoreError:
        return True


def snapshot(root, closed: bool = True):
    """One read: held runs (``_held_listing``) and pending invocations, optionally including owed closing receipts."""
    with store.open_store(root, write=False) as txn:
        debts = txn.set_rows("delegated_runs") if closed else {}
        listing = _held_listing(txn, root)
        held = txn.custody_rows(HELD_WHERE, (HELD,)) if listing is None else None
        invocations = [facts for key, facts in txn.set_rows("custody_open").items() if key.startswith("invocation:")]
    from ouroboros.delegate_pending import current_rows

    state = {}
    for facts in debts.values():
        state.update({rid: _decode(raw) for rid, raw in facts.get("closed_runs", {}).items()})
    state.update(_decode_all(held if listing is None else _held_facts(root, listing)))
    return {"state": state, "pending": current_rows(root, invocations), "current": True}


def _gained_fact_snapshot(before: Optional[Dict[str, Any]], entry: Any) -> bool:
    """Whether the event just gave the run's collection receipt a local copy of its remote facts it did not hold
    (``delegate_output.recorded_engine_locator`` publishes its folder beside the answer)."""
    held = ((before or {}).get("collection_attempt") or {}).get("fact_snapshot")
    now = (getattr(entry, "collection_attempt", None) or {}).get("fact_snapshot")
    return isinstance(now, dict) and now != held


def _reduce(txn, event: Dict[str, Any], state: Dict[str, Any], marks_by_task: Dict[str, Dict[str, Any]],
            pending=None) -> str:
    """Apply ONE event to the rows it touches (``state`` holds the decoded runs the caller
    loaded; a PROJECT_RETIRED needs its project's siblings, a STARTED its invocation row).
    Returns the owner whose closing receipt a late retained output or fact mirror re-owed ("" otherwise)."""
    from ouroboros import delegate_custody as c
    from ouroboros import delegate_invocation as inv

    event_id = str(event.get("event_id") or "")
    if event_id and txn.get_row(inv.EVENTS, event_id) is not None:
        return ""  # A repeated append/import cannot become the invocation's last start.
    ordinal = inv.event_ordinal(txn, event)
    txn.set_meta(inv.ORDINAL, ordinal)
    if event_id:
        txn.put_row(inv.EVENTS, event_id, {"ordinal": ordinal})
    if "removal_lane" in event:
        group, store_id = _removal_group(event["project_id"], event)
        marks = _removal_change(txn.get_row(_REMOVALS, group) or {}, store_id, event)
        if marks:
            txn.put_row(_REMOVALS, group, marks)
        else:
            txn.delete_row(_REMOVALS, group)
        txn.set_meta(_REMOVAL_STAMP, event_id)
    invocation_row = inv.reduce_event(txn, event, ordinal)
    kind, rid, iid = str(event.get("type") or ""), str(event.get("run_id") or ""), str(event.get("invocation_id") or "")
    tid = str(event.get("task_id") or "")
    if kind == c.START_REQUESTED and iid:
        key = f"invocation:{iid}"
        if (txn.get_row("custody_open", key) is None and txn.get_row("custody_refused", iid) is None
                and not inv.bound_runs(txn, iid)):  # a replayed request of an answered invocation re-opens nothing
            txn.put_row("custody_open", key, {"request": event, **inv.claim_facts(invocation_row or {}),
                                             **({"pending": pending} if pending is not None else {})})
    elif kind in (c.START_RISK_ACCEPTED, c.ENGINE_CLAIM, c.ENGINE_CLAIM_OBSERVED, c.ENGINE_CLAIM_RETURNED):
        key = f"invocation:{iid}"
        if (opened := txn.get_row("custody_open", key)) is not None:
            txn.put_row("custody_open", key, {**opened, **inv.decision_facts(invocation_row), **inv.claim_facts(invocation_row)})
    before = {run_id: deepcopy(vars(entry)) for run_id, entry in state.items()}
    c._apply(state, event)
    if kind == c.STARTED and rid in state:
        state[rid]._invocation_started_ordinal = ordinal
        request = (invocation_row or {}).get("request")
        if request is not None:
            _bind_run_request(state, state[rid], request)
    # A retained output (its canonical ``source``) staged after the run settled, with the local copy of its remote
    # facts its row pins, or that copy alone as its collection records it after that: only the closing receipt
    # publishes either, and an earlier refresh (the output's own) may already have acknowledged that receipt.
    late = rid if (kind == c.OUTPUT_SPILLED and event.get("staged") and isinstance(event.get("source"), dict)
                   or _gained_fact_snapshot(before.get(rid), state.get(rid))) else ""
    owed = ""
    for run_id, entry in state.items():
        facts = vars(entry)
        changed = facts != before.get(run_id)
        if changed:
            txn.put_custody(run_id, facts, state=HELD if _held(entry) else CLOSED)
        if entry.settled and entry.task_id and (changed or run_id == late):
            # The closing receipt and the custody row commit together; a later fact on a
            # settled run (its patch disposition, its output ack) refreshes the receipt, and a
            # late retained output owes it again (an identical re-wait included).
            debt = txn.get_row("delegated_runs", entry.task_id)
            if debt is not None or (run_id == rid and kind in (c.SETTLED, c.CLOSED_ABSENT)) or run_id == late:
                debt = dict(debt or {})
                receipts = {**debt.get("closed_runs", {}), run_id: facts}
                txn.put_row("delegated_runs", entry.task_id, {**debt, "task_id": entry.task_id, "closed_runs": receipts})
            if run_id == late:
                owed = entry.task_id
    key, duty = _owed_update(event, state, lambda key: txn.get_row(OWED, key))
    if duty is not None:
        txn.put_row(OWED, key, duty)
    elif key:
        txn.delete_row(OWED, key)
    if iid and not rid and kind in OPEN_FACT_TYPES:  # the open invocation's own incident or remote phase
        open_row = txn.get_row("custody_open", f"invocation:{iid}")
        if open_row is not None and (updated := open_facts(open_row, event)) != open_row:
            txn.put_row("custody_open", f"invocation:{iid}", updated)
    closing = (kind == c.STARTED or (kind in (c.START_UNSENT, c.START_FAILED) and event.get("definite") is True
               and not (kind == c.START_FAILED and event.get("pre_admission_rejected") is True
                        and (invocation_row or {}).get("state") != "failed_definite")))
    if iid and closing:
        request = txn.get_row("custody_open", f"invocation:{iid}")
        txn.delete_row("custody_open", f"invocation:{iid}")
        if kind == c.START_FAILED and request is None:
            previous = txn.get_row("custody_refused", iid) or {}
            if (previous.get("failure") or {}).get("type") == c.START_UNSENT:
                request = previous  # cleanup now has a result; keep the original requested envelope
        if kind != c.STARTED and request is not None:
            txn.put_row("custody_refused", iid, {"request": request["request"], "failure": event})
            from ouroboros.remote_retirement import RUNLESS_DUTIES, runless_duty

            if duty := runless_duty(request["request"], event, request.get("remote_start_phase")):
                txn.put_row(RUNLESS_DUTIES, iid, duty)
    if iid and kind == c.RECONCILED:
        from ouroboros.remote_retirement import RUNLESS_DUTIES, RUNLESS_RETIRED, RUNLESS_SENDER_RETURNED, returned_staging

        action = event.get("action")
        if action in (RUNLESS_RETIRED, RUNLESS_SENDER_RETURNED) and (duty := txn.get_row(RUNLESS_DUTIES, iid)):
            if action == RUNLESS_RETIRED and duty["closure_event_id"] == event.get("closure_event_id"):
                txn.delete_row(RUNLESS_DUTIES, iid)
            elif action == RUNLESS_SENDER_RETURNED and not inv.bound_runs(txn, iid):
                closed = txn.get_row("custody_refused", iid) or {}
                if returned_staging(iid, event, duty, closed.get("request") or {}, closed.get("failure") or {},
                                    txn.get_row(inv.INVOCATIONS, iid) or {}):
                    txn.put_row(RUNLESS_DUTIES, iid, {**duty, "sender_returned": True})
    if tid and (kind in MARK_TYPES or (not rid and kind in (_NUDGE, *_ATTEMPTS))):
        mark = marks_by_task.setdefault(tid, txn.get_row("custody_marks", tid) or {"task_id": tid})
        _mark(mark, event)
        if set(mark) - {"task_id"}:  # a review-owned attempt marks nothing: no empty record row
            txn.put_row("custody_marks", tid, mark)
        if opens_release(event):  # owed from here: a retirement pass not yet active must still read its owner's end
            from ouroboros.maintenance_retirement import release_opened

            release_opened(txn)
    for target in _cost_targets(event, state, invocation_row):
        debt = txn.get_row("delegated_runs", target) or {"task_id": target}
        txn.put_row("delegated_runs", target, {**debt, "cost_revision": ordinal})
    return owed


def owe_cost_refresh(root, task_id: str) -> None:
    """Owe ``task_id`` the ordinary cost refresh for a cost its stored result could not read. The ordinal is a new one:
    a refresh already paying an earlier revision must not close this one."""
    from ouroboros.delegate_invocation import ORDINAL

    with store.open_store(root, write=True) as txn:
        ordinal = int(txn.meta(ORDINAL) or 0) + 1
        txn.set_meta(ORDINAL, ordinal)
        debt = txn.get_row("delegated_runs", task_id) or {"task_id": task_id}
        txn.put_row("delegated_runs", task_id, {**debt, "cost_revision": ordinal})


def _cost_targets(event, state, invocation_row):
    """Custody-only changes owe own/root cost refresh, even without a money row."""
    from ouroboros import delegate_custody as c

    if event.get("type") not in (c.START_REQUESTED, c.STARTED, c.START_FAILED, c.START_UNSENT, c.TERMINAL_OBSERVED,
                                 c.LEDGER_RECORDED, c.SETTLED, c.CLOSED_ABSENT):
        return set()
    entry = state.get(str(event.get("run_id") or ""))
    request = (invocation_row or {}).get("request") or event
    owner = entry.task_id if entry else str(request.get("task_id") or event.get("task_id") or "")
    tree = (entry.root_task_id if entry else str(request.get("root_task_id") or "")) or owner
    return {owner, tree} - {""}


_OWED_FACTS = ("project_id", "engine_ref", "daemon_store_id", "task_id", "invocation_id", "reason", "ts",
               "registration_root", "registration_store_id")


def owed_key(project_id, engine) -> str:
    """Keep the original key for identity-less owned engines and descriptor-bound work engines."""
    from ouroboros.execution_domain import registration_engine

    descriptor, store_id = registration_engine(engine)
    return json_dumps([project_id] if descriptor is None and not store_id else [project_id, descriptor, store_id])


def _owed_update(event, state, read):
    """``(key, duty or None)`` of the owed duty an event opens (the first wins) or closes; ``("", None)``: neither."""
    from ouroboros import delegate_custody as c

    kind = event.get("type")
    if kind in (c.START_FAILED, c.START_UNSENT):
        if event.get("definite") is not True or not isinstance(event.get("registration_owed"), dict):
            return "", None
        event = {**{k: event[k] for k in ("project_id", "task_id", "invocation_id", "ts") if k in event},
                 **event["registration_owed"], "type": c.REGISTRATION_OWED, "reason": event["project_retention_reason"]}
    elif kind not in (c.REGISTRATION_OWED, c.PROJECT_RETIRED):
        return "", None
    rid = str(event.get("run_id") or "")
    owner = state.get(rid) if rid else event
    pid = str(event.get("project_id") or getattr(owner, "project_id", "") or "")
    key = owed_key(pid, owner) if pid and owner is not None else ""
    duty = {k: deepcopy(event[k]) for k in _OWED_FACTS if k in event} if event["type"] == c.REGISTRATION_OWED else None
    return ("", None) if not key or (duty is not None and read(key) is not None) else (key, duty)


def _mark(mark: Dict[str, Any], event: Dict[str, Any]) -> None:
    from ouroboros import delegate_custody as c

    kind = str(event.get("type") or "")
    if kind == _NUDGE:
        mark["nanny_nudge"] = True
    elif kind in _ATTEMPTS:
        if not c.review_owned_source(event.get("source")):
            mark["start_attempted"] = True
    elif kind in DOCUMENT_IMPORT_TYPES:
        fold_document_import(mark, event)
    elif kind in MARK_TYPES:
        verdicts = list(mark.get("patch_verdicts", []))
        verdicts.append({key: value for key, value in event.items() if key != "event_id"})
        mark["patch_verdicts"] = verdicts


def _bind_run_request(state, entry, request):
    """Bind the START before retiring its predecessor's offer. This takes no snapshot or output custody."""
    entry.request_event = dict(request)
    group = request.get("billing_group")
    entry.billing_group = dict(group) if isinstance(group, dict) else {}
    prior = state.get(entry.continuation_of) if entry.review_owned and entry.continuation_of else None
    if (prior is not None and prior is not entry and prior.review_owned and prior.task_id == entry.task_id
            and entry.daemon_store_id and prior.daemon_store_id == entry.daemon_store_id
            and request.get("continuation_of") == prior.run_id
            and all(request.get(key) and request[key] == prior.request_event.get(key) for key in ("surface", "slot_id"))):
        prior.review_successor = entry.run_id


def _loaded(txn, event: Dict[str, Any]) -> Dict[str, Any]:
    """The runs ONE event may touch: its own, plus its project's siblings for a retirement."""
    from ouroboros import delegate_custody as c

    rid = str(event.get("run_id") or "")
    state = {}
    if str(event.get("type") or "") == c.PROJECT_RETIRED:
        project_id = str(event.get("project_id") or "")
        if rid and not project_id:
            own = txn.custody_row(rid)
            project_id = str((own or {}).get("project_id") or "")
        if project_id:
            state.update(_decode_all(txn.custody_rows(PROJECT_WHERE, (project_id,))))
    if rid and rid not in state:
        facts = txn.custody_row(rid)
        if facts is not None:
            state[rid] = _decode(facts)
    if str(event.get("type") or "") == c.STARTED:
        prior = str(event.get("continuation_of") or "")
        if prior and prior not in state:
            facts = txn.custody_row(prior)
            if facts is not None:
                state[prior] = _decode(facts)  # ``_supersede`` hands the snapshot over
    return state


_DEFERRED_OUTBOX = threading.local()


@contextmanager
def defer_outbox():
    """In this synchronous thread, flush committed publications at the exit of the outermost deferral."""
    if getattr(_DEFERRED_OUTBOX, "roots", None) is not None:
        yield
        return
    roots = _DEFERRED_OUTBOX.roots = set()
    try:
        yield
    finally:
        del _DEFERRED_OUTBOX.roots
        for root in roots:
            try:
                flush_outbox(root)
            except Exception:
                # The new rows already committed. A fault in this forensic copy cannot undo them or retry admission.
                log.warning("Custody archive drain failed under %s; its outbox stays owed", root, exc_info=True)


def _observation_current(entry, event) -> bool:
    """An observation may have lost to another writer since its last check, even at the same sequence."""
    from ouroboros import delegate_custody as c
    from ouroboros.execution_domain import engine_key

    kind = event["type"]
    if kind == c.TERMINAL_READ_ABSENT:
        return bool(entry and terminal_read_due(entry)
                    and event.get("task_id") == entry.task_id and event.get("invocation_id") == entry.invocation_id
                    and (not entry.daemon_store_id or event.get("daemon_store_id") == entry.daemon_store_id)
                    and engine_key(event) == engine_key(entry))
    if kind == c.CLOSED_ABSENT or (kind == c.CONTAINMENT_FAULT and event.get("reason") in c.OBSERVATION_FAULTS):
        return not (entry and (entry.settled or entry.terminal_source))
    return not (kind == c.TERMINAL_OBSERVED and event.get("content_withheld") and entry and entry.terminal_source)


def publish(root, event: Dict[str, Any], *, propagate_contention: bool = False,
            on_unwritten: Callable[[], None] | None = None) -> bool:
    """Returns whether custody + outbox COMMITTED; append failure does not undo custody.
    A failed append keeps the outbox for the next flush, so the chain never leads the store.
    Transaction/append ordering: module docstring."""
    phase = "preparing"
    try:
        from ouroboros import delegate_invocation as inv
        from ouroboros.delegate_resume import (ACTIVE, can_reserve_cancel, hold_active_start, owe_risk_notice, publication_lock,
                                               settled_holders, still_pending)
        from ouroboros.delegate_custody import (CANCEL_HANDOFF, CLOSED_ABSENT, OUTPUT_SPILLED, PROJECT_RETIRED, SETTLED, STARTED,
                                                START_FAILED, START_REQUESTED, START_RISK_ACCEPTED, START_STATE_OBSERVED,
                                                START_UNSENT, TERMINAL_STATES)
        from ouroboros.delegate_engine_claims import admits as claim_admits
        from ouroboros.delegate_pending import pending_invocations, remote_phase_admits
        from ouroboros.execution_domain import registration_engine

        owed, changed = "", []
        # Keep the canonical reference, never a replay-authorizing copy of its body.
        pending = pending_invocations(root, [event], materialize=False) if event.get("type") == START_REQUESTED else None
        phase = "opening"  # Only store errors from here on have the existing refusal/retry treatment.
        while True:
            pre_admission_binding = None
            if event.get("type") == START_FAILED and event.get("pre_admission_rejected") is True:
                from ouroboros.delegate_continuation import prepare_pre_admission_rejection_binding

                pre_admission_binding = prepare_pre_admission_rejection_binding(root, event)
            with publication_lock(root, event) as holders, store.open_store(root, write=True) as txn:
                if int(txn.meta("schema_version") or 1) >= store.SCHEMA_VERSION:
                    phase = "publishing"  # Opening an older schema does not publish this event.
                    if not event.get("event_id") or txn.get_row(inv.EVENTS, str(event["event_id"])) is None:
                        if event["type"] == START_RISK_ACCEPTED and not still_pending(txn, event):
                            return False
                        if not (remote_phase_admits(txn, event)  # one end of a remote staging: the first commit wins
                                and claim_admits(txn, event)):  # a start claim's save, its receipt's close (#5147)
                            return False
                        if event["type"] == START_FAILED and event.get("pre_admission_rejected") is True:
                            from ouroboros.delegate_continuation import can_settle_pre_admission_rejection

                            if not can_settle_pre_admission_rejection(txn, event, verified=pre_admission_binding):
                                return False
                        if event["type"] in (START_FAILED, START_UNSENT):
                            from ouroboros.delegate_unsent_start import unsent_admits

                            if not unsent_admits(txn, event):
                                return False
                        event = {**event, "custody_ordinal": int(txn.meta(inv.ORDINAL) or 0) + 1}
                        loaded = _loaded(txn, event)
                        entry = loaded.get(event.get("run_id"))
                        if not _observation_current(entry, event):
                            return False
                        if event["type"] == SETTLED and entry and entry.terminal_source:
                            event.pop("terminal_read_owed", None)  # A saved source already answers this question.
                        if (event["type"] == STARTED and event.get("window_started_at") is not None and entry
                                and (admitting_store := event.get("daemon_store_id"))
                                and entry.daemon_store_id not in ("", admitting_store)):
                            return False  # another store owns this run id; keep the recovered invocation pending
                        if (event["type"] == PROJECT_RETIRED and event.get("project_id") and event.get("run_id")
                                and (entry is None or entry.project_id != event["project_id"]
                                     or registration_engine(entry) != registration_engine(event))):
                            return False  # the run acquired a different binding during the engine call
                        if event["type"] == CANCEL_HANDOFF and (
                                not entry or entry.task_id != event["task_id"] or entry.invocation_id != event["invocation_id"]
                                or entry.settled or entry.terminal_state or entry.resume_start_state in TERMINAL_STATES
                                or entry.resume_start_state is None or entry.daemon_store_id != event["daemon_store_id"]
                                or not can_reserve_cancel(entry, event)):
                            return False
                        if (event.get("resume_start_state") and entry and
                                (entry.task_id != event.get("task_id") or entry.invocation_id != event.get("invocation_id"))):
                            return False
                        if event["type"] == START_STATE_OBSERVED:
                            if not entry or entry.resume_start_state is None:
                                return False
                            if entry.settled or entry.terminal_state or entry.resume_start_state != "unknown":
                                return True  # A previous observer won. Its committed observation is authoritative.
                        if (event["type"] in (SETTLED, CLOSED_ABSENT) and entry and entry.resume_start_state in ACTIVE):
                            changed = settled_holders(txn, entry)
                        owed = _reduce(txn, event, loaded, {}, pending)
                        if event["type"] == START_RISK_ACCEPTED:
                            owe_risk_notice(txn, event)
                        if event.get("resume_start_state") in ACTIVE:
                            changed = hold_active_start(txn, event, holders)
                        txn.outbox_put(event)
                    break
            # Prepare an old child before reducing anything, like store.update_task.
            from ouroboros.store_import import upgrade_current_schema
            upgrade_current_schema(root)
    except BaseException as exc:
        busy = isinstance(exc, store.StoreBusy)
        rollback = getattr(exc, "rollback_confirmed", None) if busy else None
        # Only a rollback of the publication transaction itself counts after entry;
        # a different lock can refuse even after this event was committed.
        if on_unwritten is not None and (phase != "publishing" or (
                busy and rollback is True and exc.reason == "contention" and exc.lock_name is None)):
            on_unwritten()
        if phase == "preparing" or not isinstance(exc, store.StoreError):
            raise  # Observation must not convert a preparation or untyped failure into a store refusal.
        if busy and propagate_contention and exc.reason == "contention" and rollback is not False:
            exc.custody_not_committed = True
            raise
        log.warning("Custody %s not recorded under %s (%s)", event.get("type"), root, type(exc).__name__)
        return False
    with _HELD_LOCK:
        _LOCAL_WRITES[0] += 1
    if changed:
        from ouroboros.delegate_resume import recovered_writer_changed
        for tree in changed:
            recovered_writer_changed(root, tree)
    deferred = getattr(_DEFERRED_OUTBOX, "roots", None)
    if deferred is None:
        flush_outbox(root)
    else:
        deferred.add(root)
    if owed:  # the refreshed receipt names its cause: the spill, or the attempt that recorded the facts' folder
        _refresh_owed_receipt(root, owed, "output_spilled" if event.get("type") == OUTPUT_SPILLED
                              else "fact_snapshot_recorded")
    return True


def _refresh_owed_receipt(root, task_id: str, trigger: str = "output_spilled") -> None:
    """The addressed refresh of a receipt a late output (or the folder of its run's remote facts) re-owed, after
    COMMIT and outside any transaction: a terminal owner publishes it now; a running owner keeps the receipt
    until its terminal write. A failure leaves the committed receipt owed for the sweep and the
    boot backfill, and never turns the committed custody fact into a failed emit."""
    from ouroboros.delegate_terminal import refresh_terminal_reconciliation

    try:
        refresh_terminal_reconciliation(root, task_id, trigger=trigger)
    except Exception:
        log.warning("Custody post-commit bookkeeping failed for %s; its closing receipt stays owed",
                    task_id, exc_info=True)


CHAIN_BOUNDARY = "custody_chain_offset"  # meta: the chain's length after this store's last own row
# meta: the live segment that length was last measured on (device, inode, size, the archive directory's
# mtime) and the offset it stood at, so the next flush advances the boundary by the live file's growth
# and lists the rotated segments only after a rotation or a removed segment changed what they add up to.
CHAIN_LIVE = "custody_chain_live"


def flush_outbox(root) -> int:
    """Append every parked event to the chain, oldest first; delete each row once its append
    confirmed. Idempotent: a replayed append carries the same ``event_id`` the fold dedups. The
    chain is measured between the append and the delete, under no store transaction (a listing of
    the archive never runs inside the store's write lock); the delete's transaction records it."""
    from ouroboros.delegate_custody import event_log_path

    path = event_log_path(root)
    try:
        with store.open_store(root, write=False) as txn:
            # BEGIN IMMEDIATE serializes insertion; clocks and event ids do not.
            # rowid also preserves pending legacy events written before ordinals.
            parked = [json_loads(row["event"]) for row in
                      txn.conn.execute("SELECT event FROM custody_outbox ORDER BY rowid")]
            known = txn.meta(CHAIN_LIVE)
    except store.StoreError:
        return 0
    appended = 0
    for event in parked:
        try:
            live = _append_durable(path, event)
            if not live:
                break
            measured = _chain_live(path, live, known)
            with store.open_store(root, write=True) as txn:
                txn.outbox_delete(str(event.get("event_id") or ""))
                if "ino" in measured:
                    txn.set_meta(CHAIN_LIVE, measured)
                # This store's own rows end here: P6' applies only what follows.
                txn.set_meta(CHAIN_BOUNDARY, max(int(txn.meta(CHAIN_BOUNDARY) or 0), measured["offset"]))
        except (store.StoreError, OSError):
            log.warning("custody outbox flush interrupted under %s", root, exc_info=True)
            break
        if "ino" in measured:
            known = measured
        appended += 1
    return appended


def _archive_stamp(path) -> Optional[int]:
    """The archive directory's mtime: a rotation into it or a segment removed from it moves it."""
    try:
        return os.stat(path.parent.parent / "archive").st_mtime_ns
    except OSError:
        return None


def _chain_live(path, live: Dict[str, int], known: Any) -> Dict[str, Any]:
    """The ``CHAIN_LIVE`` record of the chain right after the append that left its live segment at
    ``live`` (device, inode, size): ``known``, the previous flush's record, advanced by the live
    file's growth while the closed segments cannot have changed (the same live inode, the same
    archive directory, a live file that only grew); otherwise — the first flush, a rotation, a
    removed segment — one listing (``chain_measure``) with the live stat it was read with. Only
    ``offset`` when the live file is gone between its append and the measurement (nothing to
    advance from, no record to keep). A pure measurement under no transaction: a record another
    flusher wrote meanwhile agrees with this one (``offset - size`` is the same on the same inode and
    archive), so a stale ``known`` costs at most one listing, never a wrong boundary."""
    from ouroboros.delegate_custody import chain_measure

    stamp = _archive_stamp(path)
    if (isinstance(known, dict) and isinstance(known.get("size"), int) and isinstance(known.get("offset"), int)
            and [known.get("dev"), known.get("ino"), known.get("archive")] == [live["dev"], live["ino"], stamp]
            and live["size"] >= known["size"]):
        return {**live, "archive": stamp, "offset": known["offset"] + live["size"] - known["size"]}
    offset, measured = chain_measure(path)
    if measured is None:
        return {"offset": offset}
    return {"dev": measured.st_dev, "ino": measured.st_ino, "size": measured.st_size,
            "archive": _archive_stamp(path), "offset": offset}


def _append_durable(path, event: Dict[str, Any]) -> Optional[Dict[str, int]]:
    """The chain append an outbox delete may follow: under the chain's append lock (never the
    unlocked fallback), the line boundary restored when the file ends mid-line, the bytes
    fsynced — and the directory on create — before the live segment's identity and size after
    the append are returned. A death after that leaves at most a replayed ``event_id`` the fold
    dedups; a death before it (``None``) leaves the outbox row. The general ``append_jsonl``
    keeps its fast path for the observational logs."""
    created = not path.exists()
    if not append_jsonl(path, event, ensure_record_boundary=True, require_lock=True):
        return None
    try:
        fd = os.open(str(path), os.O_RDWR | os.O_APPEND | getattr(os, "O_BINARY", 0))
        try:
            os.fsync(fd)
            written = os.fstat(fd)
        finally:
            os.close(fd)
    except OSError:
        log.warning("custody chain append not durable under %s", path.parent, exc_info=True)
        return None
    if created:
        store.fsync_directory(path.parent)
    return {"dev": written.st_dev, "ino": written.st_ino, "size": written.st_size}


def outbox_depth(root) -> int:
    with store.open_store(root, write=False) as txn:
        return len(txn.outbox_rows())



def fold(rows) -> Dict[str, Any]:
    """Fold a retained chain ONCE into every custody table's rows: ``runs`` (facts by run
    id, with the hold state), ``open``, ``refused``, ``marks`` and invocation/order facts."""
    from ouroboros import delegate_custody as c
    from ouroboros import delegate_invocation as inv
    from ouroboros.remote_retirement import RUNLESS_RETIRED, RUNLESS_SENDER_RETURNED, returned_staging, runless_duty

    state: Dict[str, Any] = {}
    requests: Dict[str, Dict[str, Any]] = {}
    pending_ids: List[str] = []
    opened: Dict[str, Dict[str, Any]] = {}  # each open invocation's own incident and remote phase (``open_facts``)
    refused: Dict[str, Dict[str, Any]] = {}
    runless, runless_closed = {}, {}
    marks_by_task: Dict[str, Dict[str, Any]] = {}
    owed: Dict[str, Dict[str, Any]] = {}
    closed_registrations = set()
    removals, cleared_lanes, removal_stamp = {}, {}, ""
    invocations, operations, event_ordinals, cost_revisions = {}, {}, {}, {}
    ordinal = 0
    for row in c._unique_rows(rows):
        ordinal = max(ordinal + 1, int(row.get("custody_ordinal") or 0))
        if "removal_lane" in row:
            group, store_id = _removal_group(row["project_id"], row)
            if not row["removal_lane"]:
                cleared_lanes.setdefault(group, set()).add(store_id)
            if not _removal_change(removals.setdefault(group, {}), store_id, row):
                del removals[group]
            removal_stamp = row["event_id"]
        if row.get("event_id"):
            event_ordinals[str(row["event_id"])] = {"ordinal": ordinal}
        kind, rid, iid = str(row.get("type") or ""), str(row.get("run_id") or ""), str(row.get("invocation_id") or "")
        tid = str(row.get("task_id") or "")
        if kind == c.START_REQUESTED:
            key = inv.operation_key(str(row.get("operation_id") or ""), str(row.get("slot_id") or ""))
            operations.setdefault(key, {"invocation_id": iid, "request_ordinal": ordinal})
        if iid and (kind in (c.START_REQUESTED, c.STARTED, c.START_UNSENT, c.START_FAILED, c.START_RISK_ACCEPTED, c.START_HANDOFF,
                             c.ENGINE_CLAIM, c.ENGINE_CLAIM_OBSERVED, c.ENGINE_CLAIM_RETURNED) or inv.replay_outcome(row)):
            invocations[iid] = inv.advance(invocations.get(iid), row, ordinal)
        if kind == c.START_REQUESTED and iid and iid not in requests:
            requests[iid] = row
            pending_ids.append(iid)
        if iid in requests and not rid and kind in OPEN_FACT_TYPES:
            opened[iid] = open_facts(opened.get(iid, {}), row)
        c._apply(state, row)
        key, duty = _owed_update(row, state, owed.get)
        if duty is not None:
            owed[key] = duty
        elif key:
            closed_registrations.add(key)
            owed.pop(key, None)
        if kind == c.STARTED and rid in state:
            state[rid]._invocation_started_ordinal = ordinal
        if kind == c.STARTED and rid in state and iid in requests:
            _bind_run_request(state, state[rid], requests[iid])
        closing = (kind == c.STARTED or (kind in (c.START_UNSENT, c.START_FAILED) and row.get("definite") is True
                   and not (kind == c.START_FAILED and row.get("pre_admission_rejected") is True
                            and (invocations.get(iid) or {}).get("state") != "failed_definite")))
        if iid and iid in requests and closing:
            if iid in pending_ids:
                pending_ids.remove(iid)
                if kind != c.STARTED:
                    refused[iid] = {"request": requests[iid], "failure": row}
                    if duty := runless_duty(requests[iid], row, opened.get(iid, {}).get("remote_start_phase")):
                        runless[iid] = duty
            elif kind == c.START_FAILED and ((refused.get(iid) or {}).get("failure") or {}).get("type") == c.START_UNSENT:
                refused[iid]["failure"] = row
        if iid and kind == c.RECONCILED and row.get("action") == RUNLESS_RETIRED:
            runless_closed[iid] = row.get("closure_event_id")
            if (runless.get(iid) or {}).get("closure_event_id") == runless_closed[iid]:
                runless.pop(iid, None)
        if (iid in runless and kind == c.RECONCILED and row.get("action") == RUNLESS_SENDER_RETURNED
                and returned_staging(iid, row, runless[iid], requests[iid], refused[iid]["failure"], invocations[iid])):
            runless[iid]["sender_returned"] = True
        if tid and (kind in MARK_TYPES or (not rid and kind in (_NUDGE, *_ATTEMPTS))):
            _mark(marks_by_task.setdefault(tid, {"task_id": tid}), row)
        for target in _cost_targets(row, state, invocations.get(iid)):
            cost_revisions[target] = ordinal
    # A replay recovers only still-open monetary custody, not a notification
    # for every closed run in history. Existing exact debts survive write_fold.
    open_owners = {target for entry in state.values()
                   if not entry.settled and not (entry.terminal_state in c.TERMINAL_STATES and entry.ledger_recorded)
                   for target in (entry.task_id, entry.root_task_id or entry.task_id)}
    open_owners.update(target for iid in pending_ids for target in
                       (requests[iid].get("task_id"), requests[iid].get("root_task_id")))
    return {
        "runs": {rid: (vars(entry), HELD if _held(entry) else CLOSED) for rid, entry in state.items()},
        "open": {f"invocation:{iid}": {"request": requests[iid], **inv.decision_facts(invocations[iid]),
                                       **inv.claim_facts(invocations[iid]), **opened.get(iid, {})}
                 for iid in pending_ids},
        "refused": refused, "registrations": owed, "removals": removals, "removal_stamp": removal_stamp,
        **({"runless": runless, "runless_closed": runless_closed} if runless or runless_closed else {}),
        # Apply these before the surviving opens. Only addresses the history closed may retire imported rows.
        "registration_closures": sorted(closed_registrations),
        "lane_closures": {group: sorted(stores) for group, stores in cleared_lanes.items()},
        "marks": {tid: mark for tid, mark in marks_by_task.items() if set(mark) - {"task_id"}},
        "invocations": invocations, "operations": operations, "event_ordinals": event_ordinals,
        "ordinal": ordinal, "cost_revisions": {tid: rev for tid, rev in cost_revisions.items() if tid in open_owners},
    }


def _merge_claim_import(txn, inv, identity, row, held, incoming):
    """Join exact pending claims without replacing a fresher slot, receipt or unrelated open row. A start once marked as
    sent again or accepted stays marked: the journal may have lost the row that told of it."""
    prior = txn.get_row(inv.INVOCATIONS, identity)
    if (prior or {}).get(inv.REPLAYED):
        row = {**row, inv.REPLAYED: True}
    if not (row.get("request") or {}).get(inv.MODE) or not incoming or not prior:
        return row, {}
    if prior.get("state") != "pending":
        return prior, {}  # no open projection in a non-replacing import can undo a recorded terminal
    if not held:
        return row, {}
    if not (row["request"] == prior.get("request") == held.get("request") == incoming.get("request")):
        return prior, {}
    stored = [source[inv.CLAIM] for source in (row, prior, held) if source.get(inv.CLAIM) is not None]
    receipts = [source[inv.RECEIPT] for source in (row, prior, held) if source.get(inv.RECEIPT) is not None]
    if any(claim != stored[0] for claim in stored) or any(receipt != receipts[0] for receipt in receipts):
        return prior, {}
    claim = stored[0] if stored else None
    returned = next((source for source in (prior, held, row) if source.get(inv.CLAIM, ...) == claim
                     and source.get(inv.CLAIM_RETURNED) is True), {})
    facts = {inv.CLAIM: claim, **inv.claim_facts(returned), **({inv.RECEIPT: receipts[0]} if receipts else {})}
    selected = next((source for source in (prior, row) if source.get(inv.CLAIM, ...) == claim), {})
    if inv.CLAIM_SENDER in selected:
        row = {**row, inv.CLAIM_SENDER: selected[inv.CLAIM_SENDER]}
    return {**row, **facts}, facts


def write_fold(txn, folded: Dict[str, Any], *, replace: bool) -> None:
    """Replace from a complete history, or merge its addressed changes over previously held rows."""
    from ouroboros import delegate_invocation as inv
    from ouroboros.remote_retirement import RUNLESS_DUTIES

    if replace:
        txn.conn.execute("DELETE FROM custody_runs")
    for rid, (facts, hold) in folded["runs"].items():
        txn.put_custody(rid, facts, state=hold)
    for name in ("refused", "marks"):
        for identity, facts in folded[name].items():
            txn.put_row(f"custody_{name}", identity, facts)
    if replace:
        txn.replace_set(RUNLESS_DUTIES, folded.get("runless", {}))
    else:
        for identity, proof in folded.get("runless_closed", {}).items():
            if (txn.get_row(RUNLESS_DUTIES, identity) or {}).get("closure_event_id") == proof:
                txn.delete_row(RUNLESS_DUTIES, identity)
        for identity, facts in folded.get("runless", {}).items():
            prior = txn.get_row(RUNLESS_DUTIES, identity)
            if (prior is None and txn.get_row(inv.EVENTS, facts["closure_event_id"]) is None
                    or prior and prior.get("closure_event_id") == facts["closure_event_id"] and facts.get("sender_returned")):
                txn.put_row(RUNLESS_DUTIES, identity, facts)
    if replace:
        txn.replace_set(_REMOVALS, folded["removals"])
        txn.replace_set(OWED, folded["registrations"])
    else:
        for identity in folded["registration_closures"]:
            txn.delete_row(OWED, identity)
        for identity, facts in folded["registrations"].items():
            txn.put_row(OWED, identity, facts)
        for group in folded["removals"].keys() | folded["lane_closures"].keys():
            lanes = txn.get_row(_REMOVALS, group) or {}
            for store_id in folded["lane_closures"].get(group, ()):
                lanes.pop(store_id, None)
            lanes.update(folded["removals"].get(group, {}))
            if lanes:
                txn.put_row(_REMOVALS, group, lanes)
            else:
                txn.delete_row(_REMOVALS, group)
    if replace or folded["removal_stamp"]:
        txn.set_meta(_REMOVAL_STAMP, folded["removal_stamp"])
    held = txn.set_rows("custody_open")
    claims = {}
    for name, rows in ((inv.INVOCATIONS, folded["invocations"]), (inv.OPERATIONS, folded["operations"]),
                       (inv.EVENTS, folded["event_ordinals"])):
        if replace:
            txn.replace_set(name, rows)
        else:
            for identity, facts in rows.items():
                if name == inv.INVOCATIONS:
                    key = f"invocation:{identity}"
                    facts, claims[key] = _merge_claim_import(txn, inv, identity, facts, held.get(key), folded["open"].get(key))
                txn.put_row(name, identity, facts)
    txn.set_meta(inv.ORDINAL, max(int(txn.meta(inv.ORDINAL) or 0), folded["ordinal"]))
    txn.set_meta(inv.COMPLETE, True)
    for tid, revision in folded.get("cost_revisions", {}).items():
        debt = txn.get_row("delegated_runs", tid) or {"task_id": tid}
        txn.put_row("delegated_runs", tid, {**debt, "cost_revision": max(revision, debt.get("cost_revision", 0))})
    merged = dict(folded["open"]) if replace else {**folded["open"], **held}
    for key in set(held) - set(merged):
        txn.delete_row("custody_open", key)
    for key, facts in merged.items():
        if key.startswith("invocation:") and key in folded["open"]:
            # A cached request body survives a non-replacing import alongside its replayed decisions.
            facts = {**facts, **inv.decision_facts(folded["open"][key]), **claims.get(key, {})}
        if held.get(key) != facts:
            txn.put_row("custody_open", key, facts)
    if any(key.startswith("invocation:") and "pending" not in facts for key, facts in merged.items()):
        txn.set_meta("job:pending_invocations", {"state": "pending", "requested_revision": txn.revision() + 1})
    restored = [tid for tid, facts in txn.set_rows("custody_marks").items() if facts.get("managed_imports")]
    if restored:
        from ouroboros.maintenance_retirement import release_opened

        release_opened(txn, restored_tasks=restored)


def rebuild(root, *, replace=False) -> int:
    """Explicit migration/repair only: fold the retained chain once. The strict read precedes
    the write, so a segment that cannot be listed, opened or read raises before any retained
    row is replaced. Offline: a writer appending meanwhile is not coordinated with the fold."""
    from ouroboros import delegate_custody as c
    from ouroboros.obligations import ObligationsUnavailable

    # Offline repair: fold the chain and its committed tail once, before taking the writer lock.
    parked = []
    if store.probe(root)[0] == "present":
        with store.open_store(root, write=False) as txn:
            parked = [json_loads(row["event"]) for row in txn.conn.execute("SELECT event FROM custody_outbox ORDER BY rowid")]
    try:
        folded = fold(chain(c._iter_rows(c.event_log_path(root), strict=True), parked))
    except OSError as exc:
        raise ObligationsUnavailable(f"custody event chain is unreadable: {exc}") from exc
    with store.open_store(root, write=True) as txn:
        write_fold(txn, folded, replace=replace)
        debts = txn.set_rows("delegated_runs")
        for tid, facts in debts.items():
            if not facts.get("closed_runs"):
                continue  # Cost-only debt does not re-owe historical cleanup receipts.
            receipts = {rid: run_facts for rid, (run_facts, _hold) in folded["runs"].items()
                        if run_facts.get("task_id") == tid and run_facts.get("settled")}
            if receipts:
                txn.put_row("delegated_runs", tid, {**facts, "closed_runs": {**facts.get("closed_runs", {}), **receipts}})
    return len(folded["runs"]) + len(folded["open"])
