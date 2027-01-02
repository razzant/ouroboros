"""The accepted wake's transition state, kept beside its observation as a chain of immutable files.

A wake accepts, with its chat position and memory sequence, every observed task's transition identities and write
stamps (``next_transitions``, ``consciousness_wake._task_window``). That state lives under
``state/consciousness_transitions/`` as a base and exact changes to it, each file named by the sha256 of its bytes
(``sort_keys``, no spaces, ``ensure_ascii=False``): a base is ``{"version": 3, "scan_at", "inventory", "signatures"}``;
a change carries the same fields with ``"parent"`` (the link it extends) and only the tasks whose entries differ from
its parent's state, ``null`` for a task the state no longer holds. The accepted boundary names the newest link
(``transition_chain``); the wake's observation source keeps its header and events. A window that changes nothing
writes no link. A change is written as a new base once the chain's changes, each counted as at least one filesystem
block, would reach its base's bytes, so reading a chain never costs more than two bases in bytes or files: storage
mechanics, nothing the mind sees depends on it. Every read verifies each file against its name; a failure is the
caller's unreadable source, never a guess by time.

A boundary of the previous form names the state in its wake source's header (``transitions.source_ref``); the next
wake reads it there and writes a base. ``export_for_older_body`` writes that form back before a switch to a body
without this module (``store_switch``).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import os
import pathlib
import re
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Optional, Tuple

from ouroboros.store import fsync_directory
from ouroboros.utils import write_bytes_atomic

log = logging.getLogger(__name__)

CHAIN_REL = pathlib.Path("state") / "consciousness_transitions"
CHAIN_VERSION = 3  # the files' format and the boundary's ``transition_chain`` reference
TRANSITIONS_VERSION = 2  # the state as a wake compares it: complete per-task inventory, closed tasks included
CHAT_BOUNDARY_KEYS = ("version", "upper", "segment_start", "segment_sha256")  # the accepted chat position
BLOCK_BYTES = 4096  # the least one file occupies on disk
_FIELDS = ("inventory", "signatures")
_NAME = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class TransitionChain:
    """An accepted chain as read: its newest link, the state it assembles and what reading it costs."""

    link: str
    state: Dict[str, Any]  # ``{"version": TRANSITIONS_VERSION, "scan_at", "inventory", "signatures"}``
    base_bytes: int
    change_bytes: int  # its changes, each counted as at least one block
    names: FrozenSet[str]  # its files


def _encode(record: Dict[str, Any]) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _check_inventory(inventory: Any) -> None:
    """The inventory a wake compares with: task id -> its transition keys."""
    if not isinstance(inventory, dict) or any(not isinstance(keys, list) or not all(isinstance(key, str) for key in keys)
                                              for keys in inventory.values()):
        raise ValueError("transition inventory has an unexpected shape")


def read_link(drive_root: Any, reference: Any) -> Tuple[str, dict, int]:
    """Verify one named link. A returning wake needs only its still-unaccepted tip."""
    name = reference.get("link") if isinstance(reference, dict) and reference.get("version") == CHAIN_VERSION else None
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError("transition link is not named by a sha256")
    data = (pathlib.Path(drive_root) / CHAIN_REL / f"{name}.json").read_bytes()
    record = json.loads(data.decode("utf-8")) if hashlib.sha256(data).hexdigest() == name else None
    if not isinstance(record, dict) or record.get("version") != CHAIN_VERSION or not all(
            isinstance(record.get(key), dict) for key in _FIELDS):
        raise ValueError(f"transition link {name[:12]} does not match its name or format")
    return name, record, len(data)


def read_chain(drive_root: Any, reference: Any) -> TransitionChain:
    """The state a ``transition_chain`` reference assembles, from its base forward; each file must hash to its name
    and hold the format's fields, anything else raises."""
    links = [read_link(drive_root, reference)]
    while "parent" in (record := links[-1][1]):
        links.append(read_link(drive_root, {"version": CHAIN_VERSION, "link": record["parent"]}))
    *changes, (_name, base, base_bytes) = links
    state = {"version": TRANSITIONS_VERSION, "scan_at": links[0][1].get("scan_at"),
             **{key: dict(base[key]) for key in _FIELDS}}
    for _name, record, _size in reversed(changes):
        for key in _FIELDS:
            for task_id, value in record[key].items():
                if value is None:
                    state[key].pop(task_id, None)
                else:
                    state[key][task_id] = value
    _check_inventory(state["inventory"])
    return TransitionChain(link=links[0][0], state=state, base_bytes=base_bytes,
                           change_bytes=sum(max(size, BLOCK_BYTES) for _name, _record, size in changes),
                           names=frozenset(f"{name}.json" for name, _record, _size in links))


def read_source_transitions(drive_root: Any, accepted: Dict[str, Any]) -> Dict[str, Any]:
    """The state a previous-form boundary names in its wake source's header; the header must match the boundary."""
    from ouroboros.artifacts import read_actor_source_bytes

    ref = accepted["transitions"]["source_ref"]
    header = json.loads(read_actor_source_bytes(pathlib.Path(drive_root), ref["task_id"], ref).splitlines()[0])
    stored = header["boundary"]
    state = stored["transitions"]
    if (header.get("kind") != "wake_observation" or header.get("captured_at") != accepted.get("captured_at")
            or any(stored.get(key) != accepted.get(key) for key in CHAT_BOUNDARY_KEYS)
            or stored.get("memory") != accepted.get("memory") or state.get("version") != TRANSITIONS_VERSION):
        raise ValueError("wake source does not match accepted boundary")
    _check_inventory(state.get("inventory"))
    return state


def prune(drive_root: Any, chain: TransitionChain) -> None:
    """Remove every file of the chain directory outside ``chain``: links no boundary accepted, links before its base,
    a leftover temporary file. No one reads them again: the clock starts one own wake at a time (``live_wake``) and
    accepts a wake's boundary only while that wake is its current one (``consciousness._settle_wake``), so the chain a
    wake reads is the newest any boundary will name until its own link. A failure is logged and leaves the wake alone."""
    try:
        with os.scandir(pathlib.Path(drive_root) / CHAIN_REL) as entries:
            stray = [entry.path for entry in entries if entry.name not in chain.names]
    except OSError:
        log.debug("consciousness: transition files not listed", exc_info=True)
        return
    for path in stray:
        try:
            os.unlink(path)
        except OSError:
            log.debug("consciousness: transition file %s not removed", path, exc_info=True)


def accepted_transitions(drive_root: Any, accepted: Dict[str, Any]) -> Tuple[Any, Optional[TransitionChain]]:
    """``(state, chain)`` an accepted boundary carries: the chain it names (then every other file of its directory is
    removed: ``prune``), the wake source a previous-form boundary names (no chain), else its inline state. A named
    state that cannot be read raises, and nothing is removed."""
    if "transition_chain" in accepted:
        chain = read_chain(drive_root, accepted["transition_chain"])
        prune(drive_root, chain)
        return chain.state, chain
    prior = accepted.get("transitions")
    if isinstance(prior, dict) and "source_ref" in prior:
        return read_source_transitions(drive_root, accepted), None
    return prior, None


def _publication_matches(row, result):
    """An execution_owner ordinal need not travel in the published terminal_time."""
    from ouroboros.project_completion_facts import publication_for_attempt
    from ouroboros.terminal_time import same_attempt_witness, task_attempt_witness

    token = row.get("terminal_projection_token")
    if not isinstance(token, str) or not token.strip():
        return False
    if marker := publication_for_attempt(result):
        return token == marker.get("token")
    # The chat append can already be visible while the receipt is still owed.
    ready = result.get("canonical_terminal_projection_ready")
    return (isinstance(ready, dict) and token == ready.get("token")
            and same_attempt_witness(task_attempt_witness(result), ready.get("attempt")))


def record_terminal_announcement(fact, row, result):
    """Whether the row can position this ending. Keep a proven final row even if a provisional one came first."""
    from ouroboros.project_completion_facts import recorded_attempt

    attempt, current = recorded_attempt(row), recorded_attempt(result)
    if attempt is not None and current is not None and attempt != current:
        return False
    if row.get("project_id"):
        fact.setdefault("project_announcement", row)
    if (row.get("outcome_final") is True and row.get("outcome") and row.get("status") == result["status"]
            and (attempt == current or attempt is None and _publication_matches(row, result))):
        fact["announced_outcome"] = row["outcome"]
    return True


def _transition_facts(row: Dict[str, Any], faults=None) -> Dict[str, Dict[str, Any]]:
    """A captured document's terminal by attempt and cards by lifecycle. Only the
    bootstrap uses their stamps for inclusion. A terminal's last update can stand in
    for publication there but never dates completion. Both views share this private copy."""
    from ouroboros.consciousness_standing import _parse_iso, card_transitions
    from ouroboros.task_status import SETTLED_STATUSES
    from ouroboros.terminal_projection import _attempt

    task_id, facts = str(row.get("task_id") or ""), {}
    status = str(row.get("status") or "")
    if (summary := row.get("wake_summary")) is not None and not isinstance(summary, str):
        # Keep the cards. No announcement (including Presence) can lend a malformed
        # summary to the mask, and the terminal still needs a read after repair.
        row.pop("wake_summary")
        if faults is not None:
            faults[task_id] = "invalid wake summary"
    elif status in SETTLED_STATUSES:
        attempt = hashlib.sha256(json.dumps(_attempt(row), sort_keys=True, default=str).encode("utf-8")).hexdigest()
        proven = [_parse_iso(record[key]) for holder, key in (("canonical_terminal_projection", "written_at"),
                                                               ("canonical_terminal_projection_ready", "task_done_ts"))
                  if isinstance(record := row.get(holder), dict) and record.get(key)]
        proven = [stamp for stamp in proven if stamp is not None]
        facts[f"terminal:{task_id}:{status}:{attempt[:16]}"] = {
            "kind": "task_terminal", "task_id": task_id, "proven": bool(proven),
            "stamp": proven[0] if proven else _parse_iso(str(row.get("updated_at") or "").strip())}
    facts.update(card_transitions(task_id, row, faults))
    return facts


@dataclass(frozen=True)
class _Publication:
    state: str
    block: dict
    evidence: dict
    complete: bool

    @property
    def records_act(self):
        return self.state == "closed" or bool(self.evidence.keys() & {
            "answered_index", "comment", "attachments", "secret_outcome"})

    def agrees(self, state, decision):
        if decision is None or self.state != state:
            return False
        if self.complete:
            return decision == self.evidence
        # Sparse legacy rows cannot erase words, files or terms still on the card.
        optional = ("asked_at", "answered_at", "request_id", "closed_at", "closed_request_id")
        return all(decision.get(k) == v for k, v in self.evidence.items() if k in decision or k not in optional)


def _publication(row):
    """Only the history writers' addressed, dated snapshots establish both presence and absence."""
    from ouroboros.consciousness_standing import _named, decision_evidence, published_answer
    from ouroboros.recorded_text import has_surrogate

    answered = row.get("type") == "quiz_answer"
    state = "answered" if answered else "closed"
    block = published_answer(row) if answered else row.get("quiz")
    evidence = decision_evidence(block, state, published=True)
    if evidence is None:
        return None
    tid, qid = row.get("task_id"), block.get("quiz_id")
    if answered:
        source, stamp = "owner_quiz_answer", block.get("answered_at")
        act = ("options" in evidence if "answered_index" in evidence else
               any(k in evidence for k in ("comment", "attachments", "secret_outcome")))
    else:
        actor, stamp = block.get("closed_actor"), block.get("closed_at")
        source = f"{actor}_question_close"
        act = actor in ("owner", "model") and _named(block.get("closed_reason"))
    complete = (act and _named(tid) and _named(qid) and not has_surrogate(tid) and not has_surrogate(qid)
                and _named(stamp) and _named(block.get("question"))
                and block.get("state") == state and row.get("ts") == stamp and row.get("direction") == "system"
                and row.get("source") == source and row.get("client_message_id") == f"{row['type']}:{tid}:{qid}")
    return _Publication(state, block, evidence, complete)


def _earlier_decisions(root, tid, before):
    """One indexed read for an incomplete task, including rows older than named delivery.
    A receipt in the disputed document cannot stand in for the independent history."""
    from ouroboros import dialogue_store

    if before == 0:
        return
    with dialogue_store.transaction(root, write=False, existing_only=True) as conn:
        records = conn.execute(dialogue_store._SELECT + " INDEXED BY dialogue_task "
                               "WHERE stream='chat' AND task_id=? AND seq<? "
                               "AND kind IN ('quiz_answer','quiz_closed') ORDER BY seq", (tid, before)).fetchall()
    for record in records:
        row = dialogue_store._row(record).row
        if str(row.get("task_id") or "") == tid and row.get("type") in ("quiz_answer", "quiz_closed"):
            if (copy := _publication(row)) and (qid := str(copy.block.get("quiz_id") or "")):
                yield qid, copy, row


def _check_decisions(tid, facts, cards, known, current, earlier, faults, withheld, pending, history_read):
    """An answer or closure ends answerability, including across a partial read.
    Expiry alone never does. Only discharged history can leave a full map."""
    from ouroboros.consciousness_standing import _parse_iso, decision_evidence
    from ouroboros.owner_quiz import _QUIZ_CAP

    prefix = f"card:{tid}:"
    prior = {key[len(prefix):key.rindex(":")] for key in known
             if key.startswith(prefix) and key.endswith((":answered", ":closed"))}
    if earlier is None:
        # A sparse act has no accepted key. Until the retry can check history,
        # even a seemingly open card on this task may already have a decision.
        withheld.update((tid, qid) for qid in cards if not any(copy.complete for copy in current.get(qid, ())))
        earlier = {}
    decided = prior.copy()
    for source in (current, earlier):
        decided.update(qid for qid, copies in source.items() if any(copy.records_act for copy in copies))
    for qid in decided:
        if qid not in cards and len(cards) >= _QUIZ_CAP:
            continue
        if f"{prefix}{qid}:answered" not in facts and f"{prefix}{qid}:closed" not in facts:
            faults[tid] = "card decision missing from task"
            withheld.add((tid, qid))

    for key in known:
        # Another retained sibling can keep the question flag positive even if
        # this expiry disappeared. An answer, closure or supersession replaces it.
        if not (key.startswith(prefix) and key.endswith(":expired_terminal")):
            continue
        qid = key[len(prefix):key.rindex(":")]
        # Expired cards are retained even above the cap until a decision discharges them.
        if qid in decided or any(
                f"{prefix}{qid}:{state}" in facts
                for state in ("expired_terminal", "answered", "closed", "superseded")):
            continue
        faults[tid] = "card expiry missing from task"

    for key, fact in list(facts.items()):
        if not (block := fact.get("block")):
            continue
        qid, state = fact["quiz_id"], block["state"]
        if (tid, qid) in withheld:
            del facts[key]  # neither a new expiry nor a supersession can undo a decision
            continue
        if state not in ("answered", "closed"):
            continue
        copies = [*current.get(qid, ()), *earlier.get(qid, ())]
        body = decision_evidence(block, state)
        delivery = block.get("delivery")
        receipt = delivery.get("answer_row") if isinstance(delivery, dict) else None
        held = None
        if isinstance(receipt, dict) and receipt.get("task_id") == tid and receipt.get("type") == "quiz_answer":
            candidate = _publication(receipt)
            if candidate and candidate.block.get("quiz_id") == qid:
                held = candidate
        # A prior key can also come from a task alone. Only the independent publication
        # can correct its lifecycle. A disputed receipt cannot overrule either witness.
        changed = qid in prior and key not in known
        if key in pending:
            # A receipt embedded in the disputed task is not an independent witness.
            faults[tid] = "card history unreadable"
            del facts[key]
            continue
        if (body is not None and (not changed or any(copy.complete for copy in copies))
                and all(copy.agrees(state, body) for copy in copies) and (not held or held.agrees(state, body))):
            continue
        faults[tid] = "invalid card decision" if body is None else "card decision disagrees with chat"
        if history_read and not copies and not changed and held and held.complete and held.state == state:
            # The receipt can be the only readable record of a still-unseen answer.
            stamp = _parse_iso(held.block.get("answered_at"))
            fact.update(block=held.block, stamp=stamp, proven=stamp is not None)
        else:
            del facts[key]  # the chat row speaks for itself, even after an earlier partial sighting


def reselect_decisions(prior):
    """The first failed chat read only baselined decisions by task date. On recovery
    select their tasks once, even if the repair did not change a write stamp."""
    stamps = dict(prior.get("signatures") or {})
    for tid, keys in prior["inventory"].items():
        if any(k.startswith("card:") and k.endswith((":answered", ":closed")) for k in keys):
            stamps.pop(tid, None)
    return {**prior, "signatures": stamps}


def resume_decision_bootstrap(prior, since, transitions):
    """Compare newly in-window decisions as unseen. Leave old siblings, previous
    endings and the original chain (the basis for the next delta) intact."""
    inventory = dict(prior["inventory"])
    for tid, facts in transitions.items():
        if tid in inventory:
            inventory[tid] = [key for key in inventory[tid] if not (
                (fact := facts.get(key)) and (fact.get("block") or {}).get("state") in ("answered", "closed")
                and fact["stamp"] is not None and fact["stamp"] >= since)]
    return {**prior, "inventory": inventory}


def check_publications(transitions, results, chat_rows, faults, gaps, *, root, prior, lower, since):
    """Separate a published decision from a damaged task copy before positioning either.

    A card has one winner. A complete host row can prove that winner independently of
    the disputed terms. Only rendering it spends the v3 key. The task still owes a read.

    Check earlier acts once per affected task. With the chat unavailable, defer
    new decisions but do not replay all pre-bootstrap answers after recovery.
    """
    from ouroboros.chat_chain import _row_chat_id
    from ouroboros.dialogue_evidence import _quiz_answer_key
    from ouroboros.recorded_text import has_surrogate

    publications, invalid, sparse, witnessed, withheld = {}, set(), {}, {}, set()
    answers = {}
    for offset, row in chat_rows:
        if row.get("type") not in ("quiz_answer", "quiz_closed"):
            continue
        tid = str(row.get("task_id") or "")
        copy = _publication(row)
        if copy is None:
            gaps.add(f"card announcement at chat offset {offset} unreadable")
            invalid.add(offset)
            continue
        if (identity := _quiz_answer_key(row, _row_chat_id(row))) is not None:
            if identity in answers:
                invalid.add(offset)  # a second write of this same winner, even without a usable task
                continue
            answers[identity] = offset
        qid = str(copy.block.get("quiz_id") or "")
        key = f"card:{tid}:{qid}:{copy.state}"
        if not copy.records_act:
            sparse[offset] = (tid, key)
        elif tid and qid and not has_surrogate(tid) and not has_surrogate(qid):
            # A sparse act still requires a comparison, but spends no transition key.
            witnessed[offset] = key if copy.complete else None
        if tid and qid:
            publications.setdefault(tid, {}).setdefault(qid, []).append(copy)

    previous = prior if isinstance(prior, dict) and prior.get("version") in (1, TRANSITIONS_VERSION) else {}
    inventory = previous.get("inventory")
    inventory = inventory if isinstance(inventory, dict) else {}
    signatures = previous.get("signatures")
    observed = {}
    for key in previous.get("observed") or ():
        observed.setdefault(key.partition(":")[2].partition(":")[0], set()).add(key)
    for tid in itertools.chain(transitions, (tid for tid in publications if tid not in transitions)):
        cards = results.get(tid, {}).get("owner_quiz")
        current = publications.get(tid, {})
        retry = isinstance(signatures, dict) and tid in inventory and tid not in signatures
        if not (cards or current or retry or inventory.get(tid) or tid in observed):
            continue
        known = set(inventory.get(tid, ())).union(observed.get(tid, ()))
        earlier = {}
        # A new decision no row of this window published, and an accepted answer whose
        # row came back without its task fact, both need the task's earlier decisions:
        # one indexed read, once per affected task. On the time bootstrap a decision
        # older than ``since`` is not fresh, so the ancient rows are not searched.
        pending = {key for key, fact in transitions.get(tid, {}).items()
                   if (fact.get("block") or {}).get("state") in ("answered", "closed") and key not in known
                   and fact["quiz_id"] not in current and (previous or fact["stamp"] is not None and fact["stamp"] >= since)}
        # A matching key can still lose its fact during the comparison below.
        repeated = any(f"card:{tid}:{quiz}:answered" in known for quiz, copies in current.items()
                       if any(copy.state == "answered" for copy in copies))
        if retry and lower is None:
            earlier = None
            faults[tid] = "card history unreadable"
        elif lower is not None and (retry or pending or repeated):
            try:
                for qid, copy, row in _earlier_decisions(root, tid, lower):
                    earlier.setdefault(qid, []).append(copy)
                    # The second physical append can land after the accepted boundary.
                    # A task key alone cannot identify it: the first announcement may
                    # bring words that a previously read task copy had lost.
                    if (copy.complete and qid in current and f"card:{tid}:{qid}:answered" in known
                            and (duplicate := _quiz_answer_key(row, _row_chat_id(row))) in answers):
                        invalid.add(answers[duplicate])
            except Exception as exc:
                earlier = None
                faults[tid] = f"card history unreadable: {type(exc).__name__}"
        if tid in transitions:
            _check_decisions(tid, transitions[tid], cards if isinstance(cards, dict) else {}, known,
                             current, earlier, faults, withheld, pending if lower is None else (), lower is not None)
    for offset, (tid, key) in sparse.items():
        if key not in transitions.get(tid, {}):
            gaps.add(f"card announcement at chat offset {offset} has no readable answer")
            invalid.add(offset)
    return witnessed, invalid, withheld


def transitions_since(transitions: Dict[str, Dict[str, Dict[str, Any]]], accepted: Any, *,
                      since: float, signatures: dict, unasked: dict) -> Tuple[Dict[str, Dict[str, Any]], set, str]:
    """Compare complete transition inventories; timestamps serve display and the bootstrap only.

    Every observed task keeps its keys, closed tasks too: absence from a complete accepted inventory then proves a new
    result even when its first write copied an old stamp, and a key no task records any more (a pre-fold late-review
    key) is never fresh again. The accepted wake boundary names this state (its transition chain), with no count
    cutoff. A chat announcement can match only a fact we actually read. V1 inventoried open tasks only and kept
    recent observations separately. Unknown keys in that incomplete inventory replay once, with a coverage gap.
    """
    from ouroboros.consciousness_standing import _parse_iso

    valid = (isinstance(accepted, dict) and accepted.get("version") in {1, TRANSITIONS_VERSION}
             and isinstance(accepted.get("inventory"), dict))
    inventory = accepted["inventory"] if valid else {}
    known = set(accepted.get("observed") or []) if valid else set()
    known.update(key for keys in inventory.values() for key in keys)
    fresh = {}
    for tid, facts in transitions.items():
        for key, fact in facts.items():
            if valid:
                if key not in known:
                    fresh[key] = fact
            elif (fact["kind"] == "task_terminal" and not fact["proven"] and tid in signatures
                  and fact["stamp"] != _parse_iso(signatures[tid][1])):
                unasked[key] = tid  # An uncertain time cannot put the ending before the bootstrap.
            elif fact["stamp"] is not None and fact["stamp"] >= since:
                fresh[key] = fact
    basis = ("accepted_inventory" if accepted.get("version") == TRANSITIONS_VERSION else
             "partial_inventory_upgrade") if valid else "time_bootstrap"
    return fresh, known, basis


def next_transitions(prior, signatures, transitions, faults, unasked, scan_at, shown):
    """Only a complete read replaces a task's keys. A partial one adds its readable
    transitions and leaves out the stamp so even an in-place repair reaches the next wake."""
    if signatures is None:
        # The chat can advance with no task snapshot. Keep the accepted scan (including
        # its date) and reopen just the tasks whose cards were independently shown.
        if not isinstance(prior, dict) or not isinstance(prior.get("inventory"), dict):
            return None
        if not shown or prior.get("version") != TRANSITIONS_VERSION:
            return prior
        inventory, stamps = dict(prior["inventory"]), dict(prior.get("signatures") or {})
        for tid, keys in shown.items():
            inventory[tid] = sorted(keys.union(inventory.get(tid, ())))
            stamps.pop(tid, None)
        return {**prior, "inventory": inventory, "signatures": stamps}
    incomplete = set(faults).union(unasked.values())
    inventory = prior.get("inventory", {})
    current = {tid: inventory.get(tid, []) for tid in signatures if tid not in transitions}
    current.update((tid, list(inventory.get(tid, ()))) for tid in incomplete)
    for key in prior.get("observed") or ():  # V1 may know a closed task's keys here alone.
        tid = key.partition(":")[2].partition(":")[0]
        if tid in incomplete:
            current[tid].append(key)
    for tid in incomplete:
        signatures.pop(tid, None)  # the announcement check has already seen the full set
        read = {key for key in transitions.get(tid, ()) if key not in unasked}
        current[tid] = sorted(read.union(current[tid], shown.get(tid, ())))
    for tid, facts in transitions.items():
        if tid not in incomplete:
            current[tid] = sorted(facts)
    return {"version": TRANSITIONS_VERSION, "scan_at": scan_at, "inventory": current, "signatures": signatures}


def bind_link(drive_root: Any, chain: Optional[TransitionChain], state: Dict[str, Any]) -> Dict[str, Any]:
    """The ``transition_chain`` reference a wake that observed ``state`` accepts: ``chain``'s newest link when neither
    its inventory nor its signatures differ, else a change to that link, or a base when there is no chain or the
    chain's changes would reach its base's bytes. A link is written as a synced temporary file replaced into its name,
    the directory synced, then read back byte for byte; any failure raises."""
    current = {key: state.get(key) or {} for key in _FIELDS}
    head, data = {"version": CHAIN_VERSION, "scan_at": state.get("scan_at")}, b""
    if chain is not None:
        change = {key: {task_id: current[key].get(task_id) for task_id in current[key].keys() | chain.state[key].keys()
                        if current[key].get(task_id) != chain.state[key].get(task_id)} for key in _FIELDS}
        if not any(change.values()):
            return {"version": CHAIN_VERSION, "link": chain.link}
        delta = _encode({**head, **change, "parent": chain.link})
        if chain.change_bytes + max(len(delta), BLOCK_BYTES) < chain.base_bytes:
            data = delta
    data = data or _encode({**head, **current})
    name = hashlib.sha256(data).hexdigest()
    path = pathlib.Path(drive_root) / CHAIN_REL / f"{name}.json"
    write_bytes_atomic(path, data, fsync=True)
    fsync_directory(path.parent)
    if path.read_bytes() != data:
        raise ValueError("transition link readback mismatch")
    return {"version": CHAIN_VERSION, "link": name}


def export_for_older_body(drive_root: Any) -> Dict[str, Any]:
    """Before a switch to a body without this module: the accepted chain's state written as the wake source a
    previous-form boundary names (one header line, under the accepted wake), then the boundary pointed at it in place
    of its chain, so the older body reads the same state. A boundary of the previous form, or none, has nothing to
    export. Any failure raises with the boundary unchanged; the caller decides what that costs the switch."""
    from types import SimpleNamespace

    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.chat_chain import retain_memory_source
    from ouroboros.consciousness import OBSERVATION_STATE_KEY
    from supervisor import state as runtime_state

    root = pathlib.Path(drive_root)
    accepted = runtime_state.load_state_for(root).get(OBSERVATION_STATE_KEY)
    if not isinstance(accepted, dict) or "transition_chain" not in accepted:
        return {"status": "nothing_to_export"}
    chain = read_chain(root, accepted["transition_chain"])
    kept = {key: value for key, value in accepted.items() if key != "transition_chain"}
    boundary = {key: kept[key] for key in (*CHAT_BOUNDARY_KEYS, "memory", "knowledge") if key in kept}
    header = {"kind": "wake_observation", "captured_at": kept.get("captured_at"), "window": {}, "gaps": [],
              "composition": {}, "trigger": "", "boundary": {**boundary, "transitions": chain.state}}
    data = (json.dumps(header, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    task_id = str(kept["task_id"])
    source = retain_memory_source(SimpleNamespace(drive_root=root, task_id=task_id), "wake_observation", data,
                                  extension="jsonl")
    if read_actor_source_bytes(root, task_id, source) != data:
        raise ValueError("exported wake source readback mismatch")
    older = {**kept, "transitions": {"version": TRANSITIONS_VERSION, "source_ref": source}}

    def point(state: Dict[str, Any]) -> None:
        if state.get(OBSERVATION_STATE_KEY) != accepted:
            raise ValueError("the accepted wake boundary changed during the export")
        state[OBSERVATION_STATE_KEY] = older

    runtime_state.update_state_for(root, point)
    return {"status": "exported", "link": chain.link, "tasks": len(chain.state["inventory"]), "source": source["path"]}
