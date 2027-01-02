"""Durable pre-STARTED invocations, extracted from custody's facade: a start's stored request and its live submission,
what may be replayed, and the ``pending_invocations`` maintenance job."""

from __future__ import annotations

import copy
import json
import pathlib
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

# A held head an external session received, as its stored request names it (``stored_request``).
_HELD_HEAD = re.compile("\x00held head [^\x00]* sha256=([0-9a-f]{64}) size=([0-9]+)\x00")


def _splice(instructions: str, text: Callable[[str, int], str]) -> str:
    """Stored instructions with each held head's reference replaced by ``text(sha256, size)``."""
    return _HELD_HEAD.sub(lambda found: text(found[1], int(found[2])), instructions)


def stored_request(drive_root: Any, body: Dict[str, Any], heads: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """``(the envelope as custody stores it, the facts its start row adds)``: each held head the start sends
    (``held_notes.sent_heads``) is one content-addressed blob of its text, shared by every start that sends
    it, and the stored instructions name it by address, revision and digest; ``request_body`` puts it back.
    Where putting the references back would not give the original envelope (a head's text inside another head's
    reference, prose shaped like one), the envelope is stored whole, as before held heads, and the row says
    ``held_heads_inline``."""
    from ouroboros.observability import write_blob

    instructions, facts, texts = str(body.get("instructions") or ""), [], {}
    for head in heads or ():
        facts.append({key: head[key] for key in ("topic", "revision", "chars")})
        if not head["text"]:  # a zero-character head: its fact alone, no blob and no reference
            continue
        ref = write_blob(pathlib.Path(drive_root), head["text"], kind="txt")
        texts[ref["sha256"], ref["size"]] = head["text"]
        token = f"\x00held head {head['topic']}@{head['revision']} sha256={ref['sha256']} size={ref['size']}\x00"
        instructions = instructions.replace(head["text"], token, 1)
    if not facts:
        return body, {}
    try:
        exact = {**body, "instructions": _splice(instructions, lambda sha, size: texts[sha, size])} == body
    except (KeyError, ValueError):  # reference-shaped text that names no head this start sent, or no int() size
        exact = False
    if exact:
        return {**body, "instructions": instructions}, {"held_heads": facts}
    return body, {"held_heads": facts, "held_heads_inline": True}


def head_references(row: Dict[str, Any]) -> Dict[str, Any]:
    """The held heads a start's stored envelope names by reference (``stored_request``), as its row lists them. The
    envelope of any other row (a start before held heads, one that sent none, one stored whole) is opaque:
    ``request_body`` reads marker-shaped prose in it as written."""
    names = row.get("held_heads") and not row.get("held_heads_inline")
    return {"held_heads": copy.deepcopy(row["held_heads"])} if names else {}


def replay_input_evidence(row: Dict[str, Any]) -> Dict[str, Any]:
    """Host facts on this start, not part of the wire body or its held-head storage encoding."""
    return {key: copy.deepcopy(row[key]) for key in ("held_heads", "linked_source_bindings") if key in row}


RETRY_INPUTS_UNVERIFIED = "retry_linked_inputs_unverified"


def check_replay_inputs(ctx: Any, evidence: Dict[str, Any]) -> None:
    """Re-prove current authority for a possible first send; do not render or replace the recorded payload."""
    from ouroboros.delegate_resume import StartHeld
    from ouroboros.held_note_sources import session_selection, session_sources_current
    from ouroboros.held_notes import sent_heads

    try:
        selection = session_selection(ctx)
        current = {(head["topic"], head["revision"]) for head in sent_heads(selection.entries)} if selection else set()
        valid = (selection is not None and not selection.problem
                 and all((head["topic"], head["revision"]) in current for head in evidence.get("held_heads", ()))
                 and ("linked_source_bindings" not in evidence
                      or session_sources_current(ctx, selection, evidence["linked_source_bindings"])))
    except Exception as exc:  # missing or malformed evidence permits lookup only
        raise StartHeld(RETRY_INPUTS_UNVERIFIED) from exc
    if not valid:
        raise StartHeld(RETRY_INPUTS_UNVERIFIED)


def handoff_check(ctx: Any, gateway: Any, recovering: bool, replay_evidence: Any, held: Any, linked: Dict[str, str]):
    """What a staging remote engine runs after its copy is staged and before its POST (``None``: nothing). A retry
    re-proves its recorded inputs and, failing, stays pending (``StartHeld``). A fresh start that quotes linked rows
    proves its captured heads and sources the same way, but nothing of this call is unknown yet: a failure refuses
    unsent (``linked_inputs_withdrawn``) before its posting marker; the gateway's own unsent cleanup then retires
    the copy and closes the permission, and ``_settle_failed_start`` calls the start definitely unrun only where
    that closure is confirmed. Zero-link starts and local engines get no check."""
    import functools

    if not getattr(gateway, "stages_workspace", False):
        return None
    if recovering:
        return functools.partial(check_replay_inputs, ctx, replay_evidence) if replay_evidence else None
    if not linked:
        return None
    return functools.partial(withdrawn_before_post, ctx, {**({"held_heads": held} if held else {}),
                                                         "linked_source_bindings": dict(linked)})


def start_input_handoff(ctx, gateway, key, recovering, evidence, held, linked):
    """Keep the legacy staging hook and re-prove claimed prompt sources at both wire sends."""
    from functools import partial

    from ouroboros.delegate_engine_claims import before_create
    from ouroboros.delegate_resume import StartHeld
    from ouroboros.model_wait import current_model_wait

    if evidence:
        check_replay_inputs(ctx, evidence)

    def admit_ordinary():
        if (owner := current_model_wait()) and (reason := owner.control_reason(strict_current=True)):
            raise StartHeld(reason)

    before_create(key, admit_ordinary)
    if not getattr(gateway, "stages_workspace", False) and (evidence or held or linked):
        before_create(key, partial(check_replay_inputs, ctx, evidence or {
            **({"held_heads": held} if held else {}), **({"linked_source_bindings": linked} if linked else {})}))
    return handoff_check(ctx, gateway, recovering, evidence, held, linked)


def submit_start(ctx, drive, gateway, key, body, *, recovering, evidence, held, linked, workspace, bound_at=None):
    """Apply the local start's read-only create check; the staging gateway checks its own wire scope and alone
    receives ``bound_at``, the task's earlier absolute end (``freeze_start_cap``)."""
    from functools import partial

    from ouroboros.delegate_engine_claims import before_create
    from ouroboros.delegate_plan import read_start_scope_trust

    hook = start_input_handoff(ctx, gateway, key, recovering, evidence, held, linked)
    staged = getattr(gateway, "stages_workspace", False)
    if not staged and body.get("access") == "full":
        before_create(key, create_check=partial(read_start_scope_trust, gateway, drive, body, workspace))
    return gateway.start_run(body, idempotency_key=key, **({"recovering": True} if staged and recovering else {}),
                             **({"bound_at": bound_at} if staged and bound_at is not None else {}),
                             **({"before_post": hook} if hook else {}))


def withdrawn_before_post(ctx: Any, evidence: Dict[str, Any]) -> None:
    from ouroboros.delegate_resume import StartHeld
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    try:
        check_replay_inputs(ctx, evidence)
    except StartHeld as exc:
        raise ClaudexorUnavailable("linked_inputs_withdrawn", "The captured note revisions and permission for the "
                                   "linked words could not be confirmed after staging, so no run request was "
                                   "submitted and no linked words were sent.") from exc


def request_shape(body):
    """Bounded no-write evidence, never a replay envelope. A staged copy's return reads its producer's binding here."""
    body = body if isinstance(body, dict) else {}
    bound = body.get("_prepared_copy")
    return {"access": str(body.get("access") or ""), "mode": str(body.get("mode") or ""),
            "execution": bool(body.get("execution")),
            **({"prepared_copy": copy.deepcopy(bound)} if isinstance(bound, dict) else {})}


def store_facts(row: Dict[str, Any]) -> Dict[str, Any]:
    """The engine-store facts of one START_REQUESTED row, as ``replay_store_unproven`` reads them."""
    return {"daemon_store_id": str(row.get("daemon_store_id") or ""),
            "handshake_store_id": str(row.get("handshake_store_id") or ""),
            "store_identity_unproven": row.get("store_identity_unproven") is True}


def pending_invocations(
    drive_root: Any, rows: Optional[List[Dict[str, Any]]] = None, *, materialize: bool = True,
) -> List[Dict[str, Any]]:
    """Return request rows with no bound run and no definite refusal.

    Without ``rows`` the store answers from its pending invocation rows (one read);
    ``rows`` folds a chain snapshot (the importer, the forensic replays, the tests)."""

    from ouroboros import delegate_custody as c
    from ouroboros.delegate_invocation import CLAIM, MODE
    from ouroboros.helper_receipt import recorded_start_metadata

    if rows is None:
        from ouroboros.delegate_custody_current import pending

        return pending(drive_root)
    found: Dict[str, Dict[str, Any]] = {}
    state: Dict[str, str] = {}
    for row in c._unique_rows(rows):
        invocation_id = str(row.get("invocation_id") or "")
        if not invocation_id:
            continue
        kind = str(row.get("type") or "")
        if kind == c.START_REQUESTED and invocation_id not in found:
            found[invocation_id] = {
                "invocation_id": invocation_id,
                "task_id": str(row.get("task_id") or ""),
                "surface": str(row.get("surface") or ""),
                "slot_id": str(row.get("slot_id") or ""),
                "operation_id": str(row.get("operation_id") or ""),
                "request": row.get("request") if isinstance(row.get("request"), dict) else None,
                "request_ref": row.get("request_ref"),
                **replay_input_evidence(row),
                **({"held_heads_inline": True} if row.get("held_heads_inline") else {}),
                **({"request_shape": copy.deepcopy(row["request_shape"])} if "request_shape" in row else
                   {"request_shape": request_shape(row["request"])} if isinstance(row.get("request"), dict) else {}),
                "route": str(row.get("route") or ""),
                "project_id": str(row.get("project_id") or ""),
                "project_owned": bool(row.get("project_owned")),
                # Absence is a fact (legacy rows): the recovery fallback
                # derives persistence from the stored request.
                **({"project_persistent": bool(row["project_persistent"])}
                   if "project_persistent" in row else {}),
                "idempotency_key": str(row.get("idempotency_key") or ""),
                **store_facts(row),  # the facts replay_store_unproven reads
                **recorded_start_metadata(row),  # a restarted caller's first receipt may be this pending record
                "root_task_id": str(row.get("root_task_id") or ""),
                "parent_task_id": str(row.get("parent_task_id") or ""),
                "category": str(row.get("category") or "subagent"),
                "source": str(row.get("source") or "delegated_subagent"),
                **{key: str(row.get(key) or "") for key in c.REVIEW_ATTRIBUTION_KEYS},
                "snapshot_id": str(row.get("snapshot_id") or ""),
                "execution_root": str(row.get("execution_root") or ""),
                "baseline_sha": str(row.get("baseline_sha") or ""),
                "target_root": str(row.get("target_root") or ""),
                "authority_source": str(row.get("authority_source") or ""),
                # A pending continuation names the run whose snapshot it takes over.
                **{key: str(row.get(key) or "") for key in ("continuation_of", "capture_id", "snapshot_task_id")},
                **{key: copy.deepcopy(row[key]) for key in ("execution_mode", "effective_access", "thread_id", "authority_ceiling", "promotion",
                                                          MODE) if key in row},  # MODE: it creates only through a start claim
                # Copies: the source rows are the caller's snapshot.
                "resource_ref": copy.deepcopy(row.get("resource_ref")) if isinstance(row.get("resource_ref"), dict) else {},
                # The engine bound before the POST (``execution_domain``): a replay goes there or nowhere.
                **({"engine_ref": copy.deepcopy(row["engine_ref"])} if isinstance(row.get("engine_ref"), dict)
                   and row["engine_ref"] else {}),
                "selected_subagent_id": str(row.get("selected_subagent_id") or ""),
                "config_fingerprint": str(row.get("config_fingerprint") or ""),
                "work_order_fingerprint": str(row.get("work_order_fingerprint") or ""),
                "work_order_coverage": str(row.get("work_order_coverage") or ""),
                **({"independent_start": True} if row.get("independent_start") is True else {}),
                "authority_fingerprint": str(row.get("authority_fingerprint") or ""),
                **{key: copy.deepcopy(row[key]) for key in ("processing", "row_processing", "task_attempt") if key in row},
                "work_order_source_request": (
                    copy.deepcopy(row.get("work_order_source_request"))
                    if isinstance(row.get("work_order_source_request"), dict) else {}
                ),
            }
            if row.get(MODE) is True:
                found[invocation_id][CLAIM] = None
        elif (invocation_id in found and invocation_id not in state and (kind in (c.ENGINE_CLAIM_OBSERVED, c.ENGINE_CLAIM_RETURNED)
                or (kind == c.ENGINE_CLAIM and found[invocation_id].get(CLAIM, ...) is None))):
            from ouroboros.delegate_invocation import claim_facts

            found[invocation_id].update(claim_facts(row))
        elif kind == c.START_RISK_ACCEPTED and invocation_id in found and invocation_id not in state:
            found[invocation_id].setdefault("resume_decisions", {})[row["resuming_task_id"]] = row["decision"]
        elif kind == c.STARTED:
            state[invocation_id] = "started"
        elif invocation_id in found and kind in OPEN_FACT_TYPES and not row.get("run_id"):
            found[invocation_id] = open_facts(found[invocation_id], row)
        elif (
            kind in (c.START_UNSENT, c.START_FAILED)
            and row.get("definite") is True
            and state.get(invocation_id) != "started"
            and not (kind == c.START_FAILED and row.get("pre_admission_rejected") is True
                     and (state.get(invocation_id) is not None or invocation_id not in found
                          or found[invocation_id].get("resume_decisions")))
        ):
            state[invocation_id] = "failed_definite"
    pending = []
    for invocation_id, record in found.items():
        if state.get(invocation_id, "pending") != "pending":
            continue
        # Resolve only survivors, not every historical start on each sweep.
        body = request_body(drive_root, record) if materialize else record.get("request")
        ref = record.pop("request_ref")
        # An unreadable stored body does not discharge the pending start.
        if body or ref is not None:
            record["request"] = body
            if body is None and ref is not None:
                record["request_ref"] = ref  # an addressed replay can retry an unavailable source
            pending.append(record)
    return pending


_PHASES = ("staging", "posting")
# The rows an open invocation keeps as its own facts (``open_facts``); the custody vocabulary names each.
OPEN_FACT_TYPES = ("delegate_run_containment_fault", "delegate_run_containment_resolved", "delegate_run_remote_start_phase",
                   "delegate_run_start_looked_up")


def open_facts(record: Dict[str, Any], row: Dict[str, Any]) -> Dict[str, Any]:
    """An open invocation's record after one of its own rows (``OPEN_FACT_TYPES``, no run id yet): a start's incident
    (``_invocation_fault``, ``remote_stops``), how far its remote start got (``_advance_phase``, ``remote_engines``) or
    the engine's last answer about it (``start_lookup``: one that leaves it unknown or was lost, never its end).
    The pending reader, the live store and the fold all apply it, so the three agree."""
    from ouroboros import delegate_custody as c

    updated = dict(record)
    if row.get("type") == c.START_LOOKED_UP:
        updated["start_lookup"] = {
            **{key: str(row.get(key) or "") for key in ("store_id", "engine_version", "asked", "reason", "requested_at", "ts")},
            **({"row_effort": row["row_effort"]} if isinstance(row.get("row_effort"), str) else {})}  # "" is Auto
    elif row.get("type") == c.REMOTE_START_PHASE:
        _advance_phase(updated, row)
    else:
        _invocation_fault(updated, row)
    return updated


def _advance_phase(record: Dict[str, Any], row: Dict[str, Any]) -> None:
    """A remote start's phase only moves forward: once ``posting``, never back to ``staging``."""
    phase = str(row.get("phase") or "")
    if phase in _PHASES and _PHASES.index(phase) >= _PHASES.index(record.get("remote_start_phase") or "staging"):
        record["remote_start_phase"] = phase


def _invocation_fault(record: Dict[str, Any], row: Dict[str, Any]) -> None:
    """Apply one invocation-keyed incident row to ``record`` as the run reducer does to a run's row."""
    from ouroboros import delegate_custody as c

    if row.get("type") == c.CONTAINMENT_FAULT:
        from ouroboros.remote_stops import incident_after

        record["containment_fault"] = incident_after(record.get("containment_fault") or {}, row)
    elif not row.get("expected_reason") or row["expected_reason"] == (record.get("containment_fault") or {}).get("reason"):
        record.pop("containment_fault", None)


def remote_phase_admits(txn: Any, event: Dict[str, Any]) -> bool:
    """Whether one end of a remote start's ``staging`` may still be written, decided in the write that records it: its
    ``posting`` fact (``RemoteEngineGateway._record_phase``) or a closure an earlier read of ``staging`` decided
    (``expected_phase``, ``remote_stops.resolve_unsent_start``). Either needs its indexed request still pending, open,
    unbound and in that phase (a ``posting`` also no Resume decision or containment fault): the first to commit wins
    and the other is refused, changing nothing. An unreadable or erased request admits neither. A ``posting`` of a
    start no START_REQUESTED indexed here (a direct call without ``expected_phase``) is its caller's own; others pass."""
    from ouroboros import delegate_custody as c
    from ouroboros.delegate_invocation import INVOCATIONS, _read, bound_runs

    iid = str(event.get("invocation_id") or "")
    posting = event.get("type") == c.REMOTE_START_PHASE and event.get("phase") == "posting"
    if not iid or not (posting or (event.get("type") == c.START_FAILED and event.get("expected_phase"))):
        return True
    record = _read(txn, iid)
    if posting and record is None and not event.get("expected_phase") and txn.get_row(INVOCATIONS, iid) is None:
        return True  # truly unindexed (a fresh direct call); a raw or once-found indexed row grants nothing
    opened = txn.get_row("custody_open", f"invocation:{iid}") or {}
    return (bool(opened) and (record or {}).get("state") == "pending" and not bound_runs(txn, iid)
            and str(opened.get("remote_start_phase") or "") == str(event.get("expected_phase") or "staging")
            and not (posting and (record.get("resume_decisions") or opened.get("resume_decisions")
                                  or opened.get("containment_fault"))))


def current_rows(root, rows):
    """Typed open facts only. Legacy gaps keep their identity until the child backfills them."""
    from ouroboros.delegate_invocation import CLAIM, MODE, RECEIPT, claim_facts, decision_facts
    from ouroboros.helper_receipt import recorded_start_metadata

    pending = []
    for facts in rows:
        projected = (copy.deepcopy(facts["pending"]) if "pending" in facts else
                     pending_invocations(root, [facts["request"]], materialize=False))
        source = facts["request"]
        for record in projected:
            record.update(decision_facts(facts))
            if MODE in source:
                record[MODE] = source[MODE]
            record.pop(CLAIM, None)  # the cached projection cannot certify even an empty claim slot
            record.pop(RECEIPT, None)
            record.update(claim_facts(facts))
            # A cached projection may predate a fact its row holds. Retain both proof and storage encoding.
            record.update(store_facts(source), **replay_input_evidence(source), **recorded_start_metadata(source))
            if source.get("held_heads_inline"):
                record["held_heads_inline"] = True
            if isinstance(facts.get("containment_fault"), dict):  # the open row's own incident (``remote_stops``)
                record["containment_fault"] = copy.deepcopy(facts["containment_fault"])
            if facts.get("remote_start_phase"):  # how far its remote start got (``remote_engines``)
                record["remote_start_phase"] = str(facts["remote_start_phase"])
            if isinstance(facts.get("start_lookup"), dict):  # the engine's last answer about it (``open_facts``)
                record["start_lookup"] = dict(facts["start_lookup"])
            for key in ("processing", "row_processing", "task_attempt"):
                if key in source:
                    record[key] = copy.deepcopy(source[key])
        if source.get("request_ref") is not None and not (isinstance(source.get("request"), dict) and source["request"]):
            for record in projected:
                # Older projections cached a body without its ref. The source row
                # keeps replay addressed even after that blob is lost or packed.
                record.update(request=None, request_ref=copy.deepcopy(source["request_ref"]))
        pending.extend(projected)
    return pending


JOB = "pending_invocations"
_INDEX_PAGE, _READ_BYTES = 4096, 256 << 20  # one short read of the event index; of the journal between two kept places
# The rows that may say of an open start what its record does not: that it was sent again or accepted, or has a run. Then
# how a row begins in every build that indexes its events (``delegate_custody._event_row``), and a start it names. Older
# builds put a space after each colon.
_SAID = re.compile(rb'"type": ?"delegate_run_(?:start|reconciled)')
_HEAD = re.compile(rb'\{"ts": ?"[^"]*", ?"type": ?"[^"]*", ?"event_id": ?"([^"]*)"')
_START = re.compile(rb'"invocation_id": ?"([^"]*)"')


def backfill_due(root, row, facts, child):
    return row.get("state") != "done" or not row.get("request_shapes") or _owed(row.get("replays") or {})


def _serving() -> str:
    """The server process this one belongs to, by the custody session a maintenance child takes over from its parent."""
    from ouroboros.process_custody import current_custody_session_id

    return current_custody_session_id()


def _owed(read: Dict[str, Any]) -> bool:
    """Whether READ of the history is owed to this server process. One that an earlier process asked for would serve
    nobody (``replays_read``) and is left as it stands."""
    return "owed" in read and read["serving"] == _serving()


def _replays(txn) -> Dict[str, Any]:
    """The read of the history last asked of this job (``ask_replays``): how far it got or, with no ``owed``, all."""
    return (txn.meta("job:" + JOB) or {}).get("replays") or {}


def replays_read(txn, ordinal: int) -> bool:
    """Whether the retained history was read back for the start requested at ORDINAL: only then does its record show
    whatever older body sent it again (``delegate_invocation.REPLAYED``).

    This body marks a replay as it records one, an older body did not. Whatever that body was and however it left the
    store, it wrote before this server process began: so each such process has the history read once."""
    read = _replays(txn)
    return (read.get("serving") == _serving() and "owed" not in read
            and read["from"] <= ordinal and read["lost"] < ordinal)


def ask_replays(root, ordinal: int) -> None:
    """Have the job read the history (``_read_replays``) for the start requested at ORDINAL: one read a server process,
    for every start then open. None is begun for a start no younger than a row the journal has lost."""
    from ouroboros import delegate_invocation as inv, maintenance_jobs, store

    with store.open_store(root, write=True) as txn:
        read, serving = _replays(txn), _serving()
        lost = read.get("lost", 0)
        if ordinal > lost and read.get("serving") != serving:
            opened = ((txn.get_row(inv.INVOCATIONS, key.partition(":")[2]) or {}).get("request_ordinal") or 0
                      for key in txn.set_rows("custody_open") if key.startswith("invocation:"))
            maintenance_jobs.record_in(txn, JOB, state="pending", replays={
                "serving": serving, "from": min((one for one in opened if one > lost), default=ordinal), "lost": lost,
                "owed": None})  # every row from there on: an import may have left the count below one the journal lost


def _reduced(root, first: int, last: Optional[int], should_stop) -> Optional[Dict[str, int]]:
    """``{event id: ordinal}``, by ordinal, of the rows of every type this store reduced from FIRST on, to LAST where it
    is given, or None when stopped."""
    from ouroboros import store
    from ouroboros.delegate_invocation import EVENTS

    found, after, page = [], "", None
    while page is None or len(page) == _INDEX_PAGE:
        if should_stop():
            return None
        with store.open_store(root, write=False) as txn:
            page = txn.conn.execute("SELECT id, json_extract(facts,'$.ordinal') FROM obligations WHERE set_name=? "
                                    "AND id>? ORDER BY id LIMIT ?", (EVENTS, after, _INDEX_PAGE)).fetchall()
        found += ((ordinal, key) for key, ordinal in page if first <= ordinal and (last is None or ordinal <= last))
        after = page[-1][0] if page else after
    return {key: ordinal for ordinal, key in sorted(found)}


def _own_id(raw: bytes) -> str:
    """The event id of the row that begins RAW, legible even when that row was cut short after it; '' without one."""
    head = _HEAD.match(raw)
    return head[1].decode("utf-8", "replace") if head else ""


def _read_replays(root, should_stop) -> bool:
    """Mark the open starts an older body sent again, from the rows it left of those sends. Whether all is read.

    The index is read, then the outbox, which a row leaves once it is appended, then the journal, back from its end to
    its very beginning: an older body may have indexed no row of a replay, and may have appended a start's request once
    more behind it. An open start is marked by any row that asks for it a second time, tells of a replay or its
    acceptance (``delegate_invocation.replay_outcome``) or names a run, and by one cut short that names it or, naming no
    start, stands after its request. Every row reduced since the earliest open start was asked for, whatever its type,
    has to be met too: nothing is known of the starts up to one the journal lacks (``lost``). What is still owed, the
    last row it began with and the oldest segment read are kept every ``_READ_BYTES``, for a child that is stopped."""
    from itertools import groupby

    from ouroboros import delegate_invocation as inv, maintenance_jobs, store
    from ouroboros.delegate_custody import START_REQUESTED, event_log_path
    from ouroboros.jsonl_tail import JsonlChainSnapshot

    with store.open_store(root, write=False) as txn:
        read = _replays(txn)
        opened = {key.partition(":")[2]: facts["request"].get("event_id")
                  for key, facts in txn.set_rows("custody_open").items() if key.startswith("invocation:")}
    if not _owed(read):
        return True
    if (events := _reduced(root, read["from"], read.get("to"), should_stop)) is None:
        return False
    with store.open_store(root, write=False) as txn:
        parked = txn.outbox_rows()
    owed = {key for key, ordinal in events.items()
            if read["owed"] is None or any(first <= ordinal <= last for first, last in read["owed"])}
    starts = {key: own for key, own in opened.items() if own in events}
    journal, sent, torn, size = JsonlChainSnapshot(event_log_path(root)), set(), bool(read.get("torn")), 0
    names = [entry[0].name for entry in journal.entries]
    at = names.index(read["before"]) if read.get("before") in names else len(names)

    def meet(row) -> None:
        event, key = str(row.get("event_id") or ""), str(row.get("invocation_id") or "")
        owed.discard(event)
        if key in starts:
            asked = row.get("type") == START_REQUESTED
            if torn if asked and event == starts[key] else asked or row.get("run_id") or inv.replay_outcome(row):
                sent.add(key)

    def look(raw: bytes) -> None:
        nonlocal torn
        if not _SAID.search(raw):
            return owed.discard(_own_id(raw))  # whole or cut short, it tells of no send
        try:
            row = json.loads(raw)
        except ValueError:
            row = None
        if isinstance(row, dict):
            return meet(row)
        for part in re.split(rb'(?=\{"ts")', raw):  # a row cut short may share its line with the next one
            if _SAID.search(part) and _own_id(part) not in events:  # else its whole copy is owed
                named = {found.decode("utf-8", "replace") for found in _START.findall(part)}
                sent.update(starts.keys() & named)
                torn = torn or not named

    def keep() -> bool:
        nonlocal read
        left = [[run[0], run[-1]] for run in ([ordinal for _key, ordinal in group] for unmet, group in
                                              groupby(events.items(), lambda item: item[0] in owed) if unmet)]
        now = ({**read, "to": max(events.values(), default=read["from"]), "owed": left, "torn": torn,
                **({"before": names[at]} if at < len(names) else {})} if at else
               {"serving": read["serving"], "from": read["from"], "lost": left[-1][1] if left else read["lost"]})
        with store.open_store(root, write=True) as txn:
            if _replays(txn) != read:
                return False  # another server process asked meanwhile
            for key in sent:
                record = txn.get_row(inv.INVOCATIONS, key) or {}
                if record.get("state") == "pending" and record.get("request"):
                    txn.put_row(inv.INVOCATIONS, key, {**record, inv.REPLAYED: True})
            maintenance_jobs.record_in(txn, JOB, replays=now)
        read = now
        return True

    for row in parked:
        meet(row)
    while at and not should_stop():
        at -= 1
        data = journal._read(*journal.segment(at))
        if journal.entries[at][2] and data and not data.endswith(b"\n"):
            return False  # a row still being written: the next look finds it whole
        if owed or _SAID.search(data):
            for raw in reversed(data.split(b"\n")):
                look(raw)
        size += len(data)
        if at and size >= _READ_BYTES:
            if not keep():
                return False
            size = 0
    return keep() and not at


def _projected(facts) -> bool:
    return "pending" in facts and all("request_shape" in record for record in facts["pending"])


def backfill(root, should_stop):
    """One addressed pass over already-open requests, CAS against start/refusal races, then the read that is owed
    (``ask_replays``). A request whose body cannot be located now keeps no shape, and one that changed meanwhile may
    still lack it: both leave the job pending, so a later run reads them."""
    from ouroboros import maintenance_jobs, store
    from ouroboros.evidence_packs import EvidenceUnavailable

    with store.open_store(root, write=False) as txn:
        imported = (txn.meta("job:" + JOB) or {}).get("requested_revision")
        rows = txn.set_rows("custody_open")
    done, owed = 0, False
    for key, facts in rows.items():
        if should_stop():
            return {"state": "pending", "items": done}
        if not key.startswith("invocation:") or _projected(facts):
            continue
        source = facts["request"]
        shape = source.get("request_shape")
        if shape is None:
            try:
                shape = request_shape(request_body(root, source, raise_unavailable=True))
            except EvidenceUnavailable:
                owed = True
                continue
        projected = pending_invocations(root, [{**source, "request_shape": shape}], materialize=False)
        with store.open_store(root, write=True) as txn:
            current = txn.get_row("custody_open", key)
            if current == facts:
                txn.put_row("custody_open", key, {**facts, "pending": projected})
                done += 1
            elif current is not None and not _projected(current):
                owed = True
    if not _read_replays(root, should_stop) or owed:
        return {"state": "pending", "items": done}
    with store.open_store(root, write=True) as txn:
        if (txn.meta("job:" + JOB) or {}).get("requested_revision") != imported:
            return {"state": "pending", "items": done}  # an import/repair added open rows meanwhile
        maintenance_jobs.record_in(txn, JOB, state="done", items=done, request_shapes=True)
    return {"state": "done", "items": done}


def replay_store_unproven(record: Dict[str, Any], serving_store_id: Any, *, require_identity: bool = False) -> str:
    """Why a recorded invocation key must not be re-sent to the serving store now, or "".

    Claudexor keeps idempotency keys inside each store's own database, so only the store that
    received the original POST can answer its key with the run it accepted; another store would
    start a second run while the first may live on where it was accepted. A row whose admitting
    store is still unproven (``store_identity_unproven``: a fresh start, before its POST receipt)
    is not replayed into a named store; ``handshake_store_id``, only the store its handshake saw,
    refuses a store that differs from it and never proves admission. A row naming the store it
    is for (``daemon_store_id``, as a review continuation names the stopped run's admitting store)
    replays only while the serving store is that one. ``require_identity`` is the automatic sweep's
    rule: no admitting-store receipt, no replay, including legacy or identity-less rows after their
    owner ended. Explicit retries retain their earlier identity-less replay contract by default.
    A refusal decides nothing about whether the first POST started a run; a positive lookup can
    still bind it without replay through either consumer."""
    if require_identity and (record.get("store_identity_unproven") is True or not record.get("daemon_store_id")):
        return "the admitting store is unproven; an automatic sweep cannot replay this unknown POST"
    if record.get("store_identity_unproven") is True:
        # Engines naming no identity retain legacy single-store replay. A handshake observed before
        # an unknown POST cannot certify its admission: the store may have changed before that POST.
        recorded_handshake = str(record.get("handshake_store_id") or "")
        serving = str(serving_store_id or "")
        if not recorded_handshake and not serving:
            return ""
        if recorded_handshake and recorded_handshake != serving:
            return (f"the original handshake named store {recorded_handshake}, but the current handshake "
                    f"names {serving or 'no store identity'}; the unknown POST is not replayable here")
        return ("the original POST's admitting store was not proven by a receipt; the current handshake "
                "identity cannot authorize replay, so the outcome remains unknown")
    recorded = str(record.get("daemon_store_id") or "")
    serving = str(serving_store_id or "")
    if not recorded or recorded == serving:
        return ""
    return (f"this start is for Claudexor store {recorded}, but the engine now serves "
            f"{'store ' + serving if serving else 'a store that names no identity'}, which is not shown to hold "
            "its key or the run it continues")


def request_body(drive_root: Any, row: Dict[str, Any], *,
                 raise_unavailable: bool = False, raise_source_busy: bool = False,
                 raise_retryable: bool = False) -> Optional[Dict[str, Any]]:
    """Resolve the canonical replay envelope, legacy inline first, then raw CAS.

    The raw CAS blob holds the full unredacted envelope, stored before the
    start-requested row, its held heads by reference where the row lists them
    (``head_references``).
    Unreadable references leave the request unknown for the caller's existing
    refusal paths; never rebuild a paid invocation from current settings. A body
    whose bytes cannot be located now (the envelope or a held head's text) is
    unknown too, never unrecorded: ``raise_unavailable`` hands its
    ``EvidenceUnavailable`` to a caller that would otherwise record the request as
    unrecorded. ``raise_source_busy`` passes only typed contention to a collector.
    ``raise_retryable`` (a collector's strict read) also passes an ordinary I/O failure a later read may heal
    (``_retryable_io``); absence and corrupt bytes still answer None.
    """
    inline = row.get("request")
    if isinstance(inline, dict) and inline:
        return inline
    ref = row.get("request_ref")
    if not isinstance(ref, dict) or not ref:
        return None
    from ouroboros.evidence_packs import EvidenceUnavailable, evidence_read_contended
    from ouroboros.observability import read_blob_ref

    try:
        task_id = str(row.get("task_id") or "") or None
        body = read_blob_ref(pathlib.Path(drive_root), ref, expected_kind="json", task_id=task_id)
        if isinstance(body, dict) and head_references(row) and _HELD_HEAD.search(str(body.get("instructions") or "")):
            body = {**body, "instructions": _splice(body["instructions"], lambda sha, size: read_blob_ref(
                pathlib.Path(drive_root), {"sha256": sha, "kind": "txt", "encoding": "gzip", "size": size},
                expected_kind="txt", task_id=task_id))}
    except Exception as exc:
        if ((raise_unavailable and isinstance(exc, EvidenceUnavailable))
                or ((raise_source_busy or raise_retryable) and evidence_read_contended(exc))
                or (raise_retryable and _retryable_io(exc))):
            raise
        return None
    return body if isinstance(body, dict) and body else None


def _retryable_io(exc: BaseException) -> bool:
    """An I/O failure (EIO, a timeout) that says nothing about the bytes: not a missing file, not a damaged stream."""
    import gzip

    return isinstance(exc, OSError) and not isinstance(exc, (FileNotFoundError, gzip.BadGzipFile))


__all__ = ["pending_invocations", "remote_phase_admits", "replay_store_unproven", "request_body"]
