"""Terminal delivery for completion, cancellation and reap, without model rounds.

The bounded terminal_deliveries.json outbox owns exact-id debt across restart.
Send precedes its receipt: a crash in between remains at-least-once externally.
Completed answers remain review-aware through task_finalization; cancellation and
non-retry reap use lineage-routed unreviewed salvage (banner, bounded preview with
omitted count, full-copy path/size/hash, optional subtree digest). Retryable reap
sends nothing; callers retain outcome routing. A delivered Stop receipt supersedes
its task's older host notices in that chat (``supervisor/terminal_supersession.py``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import re
import time
from typing import Any, Dict, List, Optional

from ouroboros.store import bounded_wait
from ouroboros.utils import update_json_locked, utc_now_iso
from ouroboros.task_store import patch_document
from ouroboros.terminal_outbox import (  # noqa: F401 — shared storage owner; historical patch surface
    _REGISTRY_CAP, _SCHEMA_VERSION, _registry_path, _mapping_rows, _registry_document, _read_registry,
    _delivered_rows, _dispatch_attempts, _exhausted_row, PENDING_CAP, evict_over_cap, owed_row, emitted_answer_record,
    _stop_episode_delivery_id, stop_withdrawn, withdraw_stop_episode, TERMINAL_MESSAGE_ID, FIRST_SEND_UNCONFIRMED,
    answer_coverage_update, child_binding, delivery_id_for, recovered_final_already_sent, stop_as_owed,
)
from ouroboros.task_finalization import (
    HOST_AUTHORED_TERMINAL_ORIGINS, SERVER_SALVAGE_SUFFIX, TERMINAL_ORIGIN_HOST_NOTICE, TERMINAL_ORIGIN_HOST_SALVAGE,
    TERMINAL_ORIGIN_MODEL_FINAL, artifact_store_roots, rescued_files_fact, rescued_files_sentence,
    result_kept_internal, schedule_report_run, terminal_incident_view,
)

log = logging.getLogger(__name__)

# Bounded chat preview of the salvaged answer; the full copy is referenced by a
# durable receipt, and the omitted tail is DISCLOSED (BIBLE P1), never silent.
SALVAGE_PREVIEW_CHARS = 3500
# A row younger than this is presumed still in flight through the event queue,
# not lost; each row gets this many recorded replay dispatch entries before the
# outbox gives up loudly. Queue admission never consumes this transport bound.
_REPLAY_MIN_AGE_SEC = 60.0
_PENDING_MAX_REPLAYS = 5

# GR3-7: marker prefix for "the teardown audit itself failed" rows riding the
# delegated_runs_unreconciled surface — run state is UNKNOWN, never clean.
RUN_STATE_UNKNOWN_PREFIX = "delegated_run_state_unknown"

_HOST_SALVAGE_RECEIPT = (
    "⚠️ A model-provider outage stopped this task before Ouroboros produced "
    "a complete answer. The full intermediate output and technical details are preserved in the "
    "task details."
)


def cleanup_settled_owner_mailbox(
    drive_root: Any, task_id: str, task: Optional[Dict[str, Any]] = None, *, carry_inputs: bool = True, stop: Any = None,
    bridge: Any = None, lane: bool = False,
) -> None:
    """Release the execution mailbox once its canonical obligations settle and the canonical row holds its unread rows with their input closure; ``carry_inputs=False`` (the loop thread) leaves inputs to an off-loop owner, whose generation ``stop()`` fences the cleanup. ``bridge`` is that caller's live bus for the receipts the settlement moves (``unanswered_owner_mail``), ``lane`` marks the supervisor's event FIFO as the caller (its settlement is ordered past the turn's own answers)."""
    from ouroboros.owner_mailbox import cleanup_task_mailbox, settled_mailbox_cleanup_allowed
    from ouroboros.task_results import load_task_result
    from supervisor.queue import _task_drive_for_task

    durable = load_task_result(pathlib.Path(drive_root), str(task_id)) or {}
    if settled_mailbox_cleanup_allowed(durable):
        cleanup_task_mailbox(_task_drive_for_task(task or durable, str(task_id)), str(task_id), canonical_root=drive_root,
                             carry_inputs=carry_inputs, stop=stop, bridge=bridge, lane=lane)


# A terminal ANSWER's identity; custody-notice and other suffixed rows are not answers.
# Exact answer-byte evidence (receipt capture, acceptance) stays this narrow.
_TERMINAL_ANSWER_ID = re.compile(r"final:(?P<task>[^:]+):[0-9a-f]{16}")

def _capture_emitted_answer(drive_root: Any, delivery_id: str, emitted: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Retain exact terminal text, actual room and the sender's room choice after its return."""
    match = _TERMINAL_ANSWER_ID.fullmatch(delivery_id)
    task_id = str(emitted.get("task_id") or "")
    text = emitted.get("text")
    if match is None or match.group("task") != task_id or not isinstance(text, str):
        return None
    try:
        from ouroboros.artifacts import store_actor_source_bytes

        record, sender = emitted_answer_record(delivery_id, task_id, text, emitted)
        ref = store_actor_source_bytes(
            pathlib.Path(drive_root), task_id, category="context_checkpoints", source_id="terminal-delivery",
            data=json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8"), extension="json")
    except Exception:
        log.warning("terminal answer %s: emitted bytes could not be retained; no receipt", delivery_id, exc_info=True)
        return None
    return {"task_id": task_id, "chat_id": record["chat_id"], "sent_at": record["sent_at"],
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "text_chars": len(text),
            **sender, **({"resolved_chat_id": record["resolved_chat_id"]} if "resolved_chat_id" in record else {}),
            "basis": record["basis"], "source_ref": ref}


def terminal_answer_receipts(drive_root: Any, task_id: str, *, registry: Optional[Any] = None) -> Dict[str, Any]:
    """What the host can PROVE it emitted as one task's terminal answer, and what it still owes.

    ``delivered`` lists exact text digests, routed chats and retained sources
    captured after sends, including outstanding bindings. Bare ids prove no bytes.
    All terminal-message families (``final:``, ``cancel:``, ``cascade:``) count toward debt.
    State is ``owed`` for any such pending row, else ``exhausted`` for a retained
    give-up, else ``delivered`` for a receipt, else ``unknown``. Unreadable
    registry answers ``unknown`` with ``registry: "unreadable"``. ``registry``, a caller's one read of
    the document shared over several tasks (``consciousness_observation_views.RegistryRead``), replaces
    this call's own read; its failure is this call's unreadable registry.
    """
    fact: Dict[str, Any] = {"source": "terminal_delivery_registry", "state": "unknown", "delivered": [],
                            "unverified_delivery_ids": [], "owed_delivery_ids": [], "owed": [], "exhausted": []}
    try:
        data = registry() if registry is not None else _read_registry(drive_root)
        receipts, pending = _mapping_rows(data, "receipts", strict=True), _mapping_rows(data, "pending", strict=True)
        exhausted = _mapping_rows(data, "exhausted", strict=True)
        bindings = _mapping_rows(data, "answer_bindings", strict=True)
        delivered = dict.fromkeys([*_delivered_rows(data, strict=True), *bindings])
    except Exception:
        log.debug("terminal-delivery registry unreadable for %s", task_id, exc_info=True)
        fact["registry"] = "unreadable"
        return fact

    def answer(did: str) -> bool:
        match = TERMINAL_MESSAGE_ID.fullmatch(did)
        return match is not None and match.group("task") == str(task_id)

    for did in (item for item in delivered if answer(item)):
        receipt = bindings.get(did, receipts.get(did))
        if isinstance(receipt, dict) and receipt.get("text_sha256") and isinstance(receipt.get("source_ref"), dict):
            fact["delivered"].append({"delivery_id": did, **{k: v for k, v in receipt.items() if k != "child_completion"}})
        else:
            fact["unverified_delivery_ids"].append(did)
    fact["owed_delivery_ids"] = sorted(did for did in pending if answer(str(did)) and did not in delivered)
    # The owed rows themselves (exact text, routed chat): recovery finalizes from these bytes.
    fact["owed"] = [{**pending[did], "delivery_id": did} for did in fact["owed_delivery_ids"]
                    if isinstance(pending.get(did), dict)]
    fact["exhausted"] = [{**exhausted[did], "delivery_id": did} for did in sorted(exhausted)
                         if answer(str(did)) and did not in delivered and isinstance(exhausted.get(did), dict)]
    fact["state"] = ("owed" if fact["owed_delivery_ids"] else "exhausted" if fact["exhausted"]
                     else "delivered" if fact["delivered"] else "unknown")
    return fact


def already_delivered(drive_root: Any, delivery_id: str, *, task_id: str = "", publication_token: Any = None) -> bool:
    """Read-only durable dedupe check (registration happens AFTER a real send). A canonical Main
    publication answers from its own receipt, by the event's typed task and publication token."""
    did = str(delivery_id or "").strip()
    if not did:
        return False
    try:
        from ouroboros.terminal_projection import main_delivery_recorded

        if publication_token:  # the bounded id cache cannot attest a different attempt
            return main_delivery_recorded(drive_root, did, task_id=task_id, publication_token=publication_token)
        data = _read_registry(drive_root)
        return did in _delivered_rows(data) or did in _mapping_rows(data, "answer_bindings", strict=True)
    except Exception:
        # Fail open toward delivery: a broken registry read must never cost the
        # only owner-visible answer ("never lost" outranks "never doubled").
        log.debug("terminal-delivery registry read failed for %s", did, exc_info=True)
        return False


def register_delivery(drive_root: Any, delivery_id: str, *, emitted: Optional[Dict[str, Any]] = None,
                      strict: bool = False, may_send=None) -> bool:
    """After send, commit the receipt and any binding debt when retiring the transport debt.
    The same write supersedes replaced Stop notices. Return whether the id was added;
    strict callers retain transport debt on receipt failure.
    """
    did = str(delivery_id or "").strip()
    if not did:
        return True
    from ouroboros.terminal_projection import acknowledge_main_delivery
    from supervisor.terminal_supersession import disclose, supersede_host_notices

    acknowledge_main_delivery(drive_root, did, task_id=(emitted or {}).get("task_id"),
                              chat_id=(emitted or {}).get("chat_id"),
                              publication_token=(emitted or {}).get("terminal_projection_token"))
    fresh = {"value": False}
    replaced: List[Dict[str, Any]] = []
    evicted: List[Dict[str, Any]] = []
    receipt = _capture_emitted_answer(drive_root, did, emitted) if isinstance(emitted, dict) else None
    if strict and emitted and _TERMINAL_ANSWER_ID.fullmatch(did) and receipt is None:
        raise RuntimeError("terminal answer receipt capture deferred")

    def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        replaced.clear()
        evicted.clear()
        rows: List[str] = _delivered_rows(current, strict=True)
        pending = _mapping_rows(current, "pending", strict=True)
        receipts = _mapping_rows(current, "receipts", strict=True)
        exhausted = _mapping_rows(current, "exhausted", strict=True)
        superseded = _mapping_rows(current, "superseded", strict=True)
        target = pending.get(did)
        if target is not None and not isinstance(target, dict):
            # GR6-3: never clear a corrupt owed row and destroy its forensic bytes.
            raise ValueError(f"terminal-delivery registry pending row for {did} is malformed")
        had_pending = target is not None and (not target.get("terminal_projection_token")
            or target["terminal_projection_token"] == (emitted or {}).get("terminal_projection_token"))
        if had_pending:
            pending.pop(did)
            replaced.extend(supersede_host_notices(drive_root, did, target, emitted, rows, pending, exhausted,
                                                   superseded))
            evicted.extend(evict_over_cap(pending, exhausted))
        # A real receipt retires only ITS exhausted or superseded mark: the message reached the chat after all.
        completion_source = target if had_pending else exhausted.get(did) or superseded.get(did) or {}
        was_retired = any([marks.pop(did, None) is not None for marks in (exhausted, superseded)])
        new_receipt = (receipt is not None and did not in receipts
                       and did not in _mapping_rows(current, "answer_bindings", strict=True))
        if new_receipt:
            receipts[did] = receipt
        if did not in rows:
            rows.append(did)
            fresh["value"] = True
        elif not (had_pending or new_receipt or was_retired):
            return None
        bindings = _mapping_rows(current, "answer_bindings", strict=True)
        if isinstance(completion_source, dict) and isinstance(child := completion_source.get("child_completion"), dict):
            # Ordinary Restart lent this completion to F; retain the locator after F's own send retires.
            bindings[did] = child_binding(receipt or {"task_id": completion_source["task_id"]}, child, emitted)
        return _registry_document(current, rows, pending, receipts=receipts, exhausted=exhausted,
                                  superseded=superseded, received=(did, receipt) if new_receipt else None,
                                  answer_bindings=bindings)

    try:
        update_json_locked(_registry_path(drive_root), _mutate, strict_existing_dict=True,
                           timeout_sec=bounded_wait(4.0))
    except ValueError:
        _log_registry_corrupt(drive_root, did, op="register_delivery", live=may_send is None or may_send())
        if strict:
            raise
        return True
    except Exception:
        if strict:
            raise
        log.warning("terminal-delivery registry write failed for %s", did, exc_info=True)
        return True
    disclose(drive_root, replaced, evicted, may_send=may_send)
    return fresh["value"]


def _record_event(drive_root: Any, row: Dict[str, Any], *, live: bool = True) -> None:
    """Append one typed durable outbox event; a failed append never changes the outcome."""
    try:
        from ouroboros.utils import append_jsonl

        append_jsonl(pathlib.Path(drive_root) / "logs" / "events.jsonl", {"ts": utc_now_iso(), **row},
                     **({"live": False, "lock_timeout_sec": 0} if not live else {}))
    except Exception:
        log.debug("terminal-delivery event %s was not recorded", row.get("type"), exc_info=True)


def _log_registry_corrupt(drive_root: Any, delivery_id: str, *, op: str, live: bool = True) -> None:
    """Disclose a refused corrupt-registry mutation as a durable typed event.

    The original malformed file stays untouched for diagnosis."""
    log.error("terminal-delivery registry is corrupt; %s refused for %s (no overwrite)", op, delivery_id)
    _record_event(drive_root, {"type": "terminal_delivery_registry_corrupt", "op": op,
                               "delivery_id": str(delivery_id or "")}, live=live)


def register_pending_delivery(drive_root: Any, event: Dict[str, Any], *, publication=None,
                              standing: Optional[Dict[str, Any]] = None, observed: Optional[Dict[str, Any]] = None,
                              may_send=None, existing_only: bool = False) -> bool:
    """Owe exact bytes until confirmed delivery; True includes prior debt or delivery. Eviction keeps and discloses bytes.
    ``observed`` reports the locked result or terminal disposition to the volatile handoff; False leaves cancellation open.
    ``standing`` owes the id once (a work Reply's one answer): one the registry holds stays as registered, nothing
    merges in; one it forgot is owed anew only if ``standing["recorded"]`` (history) is False. ``state`` says which.
    For a recovered helper notice, ``unless_answered`` checks the task's other terminal sends in this same write.
    ``existing_only`` transfers metadata to matching pending debt without minting or reopening a delivery."""
    from ouroboros.delegate_resume import AnswerHeld
    from supervisor.terminal_supersession import disclose, supersede_recovered_notice
    did = str(event.get("delivery_id") or "").strip()
    if not did:
        return False
    token = event.get("terminal_projection_token")
    if token and already_delivered(drive_root, did, task_id=str(event.get("task_id") or ""), publication_token=token):
        if observed is not None:
            observed["state"] = "delivered"
        return True
    event = {**event, "ts": event.get("ts") or utc_now_iso()}
    evicted, replaced = [], []

    def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        evicted.clear()
        replaced.clear()
        rows: List[str] = _delivered_rows(current, strict=True)
        if did in rows and not token:
            if standing is not None:
                standing["state"] = "delivered"
            return None  # already delivered: nothing is owed
        pending = _mapping_rows(current, "pending", strict=True)
        exhausted, superseded = (_mapping_rows(current, key, strict=True) for key in ("exhausted", "superseded"))
        if existing_only and did not in pending:
            return None
        kept = exhausted if did in exhausted else superseded if did in superseded else None
        held = kept is not None or isinstance(pending.get(did), dict)
        if standing is not None and (held or standing.get("recorded", False) is not False):
            kind = "owed" if kept is None else "exhausted" if kept is exhausted else "superseded"
            standing["state"] = kind if held else "recorded" if standing["recorded"] else "unknown"
            return None  # a malformed owed row whose history holds no answer falls through to its refusal below
        kept_row = kept[did] if kept is not None else None
        if kept is not None and (not token or isinstance(kept_row, dict)
                                 and kept_row.get("reason") == FIRST_SEND_UNCONFIRMED
                                 and kept_row.get("terminal_projection_token") == token):
            # A stale copy cannot reopen given-up or replaced debt (a real receipt retires it); a send that
            # returned anyway is kept beside it as it returned, for its receipt repair (``_kept_send_facts``).
            if not isinstance(event.get("emitted"), dict) or not isinstance(kept[did], dict) or kept[did].get("emitted"):
                return None
            kept[did] = {**kept[did], "emitted": event["emitted"]}
            return _registry_document(current, rows, pending, exhausted=exhausted, superseded=superseded)
        if did in pending and not isinstance(pending[did], dict):
            raise ValueError(f"terminal-delivery registry pending row for {did} is malformed")
        if standing and (tid := standing.get("unless_answered")):
            # Inspect keys in place. A previous dispatch, even an unconfirmed one, owns its own disposition.
            if any((match := TERMINAL_MESSAGE_ID.fullmatch(key)) and match["task"] == tid
                   for group in (rows, pending, exhausted, superseded, current.get("receipts") or {},
                                 current.get("answer_bindings") or {}) for key in group):
                standing["state"] = "recorded"
                return None
        if (observed is not None or existing_only) and did in pending and pending[did].get("terminal_projection_token") != token:
            return None  # a late handoff never rewrites another publication
        if did in pending and pending[did].get("terminal_projection_token") == token:
            existing = pending[did]
            incoming = event.get("progress_meta")
            origin = event.get("initiator") or (incoming.get("initiator") if isinstance(incoming, dict) else "")
            if origin and observed is None:
                merged = dict(existing.get("progress_meta") or {})
                merged["initiator"] = origin
                existing["progress_meta"], existing["initiator"] = merged, origin
            if observed is not None:
                # In-process transfer conveys only facts the physical claimant observed.
                # Keep the original debt, first-send eligibility and retry clock.
                learned = answer_coverage_update(event, existing)
                if (isinstance(child := event.get("child_completion"), dict) and "child_completion" not in existing
                        and existing.get("task_id") == event.get("task_id")
                        and type(existing.get("task_attempt")) is int
                        and existing["task_attempt"] == child.get("task_attempt")):
                    learned["child_completion"] = child
                if not existing.get("emitted"):
                    if event.get("emitted"):
                        learned["emitted"] = event["emitted"]
                    elif event.get("transport_failed") and not existing.get("transport_failed"):
                        learned.update(transport_failed=True, delivery_deferred=True)
                if not learned:
                    return None
                existing.update(learned)
                return _registry_document(current, rows, pending, exhausted=exhausted)
            coverage = answer_coverage_update(event, existing)
            existing.update(coverage)
            if "delivery_deferred" not in event:
                return _registry_document(current, rows, pending, exhausted=exhausted) if origin or coverage else None
            pending[did].update({key: event[key] for key in ("ts", "delivery_deferred", "emitted", "transport_failed")
                                 if key in event})
            return _registry_document(current, rows, pending, exhausted=exhausted)
        if observed is not None and not event.get("emitted") and stop_withdrawn(drive_root, event):
            observed["state"] = "withdrawn"
            return None  # completion may have won since the volatile claimant read absence
        pending[did] = owed_row(event)
        if observed is not None and not event.get("emitted") and event.get("terminal_origin") == TERMINAL_ORIGIN_HOST_NOTICE:
            # Keep the original owing time without moving this registry write or its replay clock backward.
            pending[did]["notice_owed_at"] = event["ts"]
            if moved := supersede_recovered_notice(drive_root, did, pending, rows, exhausted, superseded):
                replaced.append(moved)
        evicted.extend(evict_over_cap(pending, exhausted))
        return _registry_document(current, rows, pending, exhausted=exhausted, superseded=superseded)

    try:
        if token:
            from ouroboros.terminal_projection import main_delivery_current
            if not main_delivery_current(drive_root, str(event.get("task_id") or ""), token):
                if observed is not None:
                    observed["state"] = "withdrawn"
                return True  # an older send cannot replace the current publication's debt
        saved = update_json_locked(_registry_path(drive_root), _mutate, strict_existing_dict=True,
                                   timeout_sec=bounded_wait(4.0), **({"publication": publication} if publication else {}))
        if observed is not None:
            observed["registry"] = saved
    except AnswerHeld:
        raise
    except Exception as exc:
        if isinstance(exc, ValueError):
            _log_registry_corrupt(drive_root, did, op="register_pending_delivery", live=may_send is None or may_send())
        elif observed is None:
            log.error("terminal-delivery pending registration failed for %s", did, exc_info=True)
        if observed is None:
            # Failed crash insurance is disclosed; the caller still tries the live send (GR3-4).
            _log_unregistered_delivery(drive_root, event, did)
        return False
    disclose(drive_root, replaced, evicted, may_send=may_send)
    return True


def _log_unregistered_delivery(drive_root: Any, event: Dict[str, Any], did: str) -> None:
    """Typed durable disclosure of a terminal send whose owed registration failed."""
    _record_event(drive_root, {
        "type": "terminal_delivery_unregistered", "task_id": str((event or {}).get("task_id") or ""),
        "delivery_id": str(did or ""),
        "detail": "the owed-outbox registration failed; the live send (if any) proceeds without crash insurance"})


def pending_deliveries(
    drive_root: Any, *, disclose_corruption: bool = False, strict: bool = False,
) -> List[Dict[str, Any]]:
    """Read owed sends, excluding delivered ids, with disclosed corruption.

    An absent registry is empty. Unreadable/malformed data logs an error and
    returns []; malformed individual rows are skipped with their bytes intact.
    ``disclose_corruption`` emits the corruption event; ``strict`` refuses an
    unreadable registry (including receipts) for evidence settlement."""
    try:
        data = _read_registry(drive_root)
        pending = _mapping_rows(data, "pending", strict=True)
        if strict:
            _mapping_rows(data, "receipts", strict=True)
            _delivered_rows(data, strict=True)
    except Exception as exc:
        if strict:
            raise
        log.error(
            "terminal-delivery registry is unreadable/malformed (%s); the owed "
            "outbox reads as EMPTY until the file is repaired", exc,
        )
        if disclose_corruption:
            _log_registry_corrupt(drive_root, "", op="pending_deliveries_read")
        return []
    delivered_ids = set(_delivered_rows(data))
    rows: List[Dict[str, Any]] = []
    malformed: List[str] = []
    for did, row in pending.items():
        if not isinstance(row, dict):
            # Quarantine and disclose; strict mutations preserve these bytes on disk.
            malformed.append(str(did))
            continue
        if str(did) in delivered_ids and not row.get("terminal_projection_token"):
            continue
        rows.append({**row, "delivery_id": str(did)})
    if malformed:
        log.error(
            "terminal-delivery outbox holds %d malformed owed row(s) (%s); "
            "quarantined — skipped by replay, bytes kept on disk",
            len(malformed), ", ".join(malformed[:5]),
        )
        if disclose_corruption:
            _log_registry_corrupt(
                drive_root, ",".join(malformed[:5]), op="pending_row_malformed",
            )
    return rows


def _kept_send_facts(drive_root: Any, *, may_send=None) -> List[Dict[str, Any]]:
    """Continue local bindings and read late sends whose receipts still need capture."""
    try:
        from ouroboros.terminal_outbox import reconcile_recovered_answer_bindings, reconcile_retired_child_endings
        data = _read_registry(drive_root)
        reconcile_recovered_answer_bindings(drive_root, _mapping_rows(data, "answer_bindings", strict=True), may_send=may_send)
        delivered = set(_delivered_rows(data))
        sends, children = [], []
        for state in ("exhausted", "superseded"):
            for did, row in _mapping_rows(data, state).items():
                if not isinstance(row, dict):
                    continue
                token, fact = row.get("terminal_projection_token"), row.get("emitted")
                if isinstance(fact, dict) and ((not token and did not in delivered) or (
                        token and row.get("reason") == FIRST_SEND_UNCONFIRMED and type(fact.get("chat_id")) is int
                        and (fact.get("terminal_projection_token"), fact.get("task_id"), fact["chat_id"]) == (token, row.get("task_id"), 1))):
                    sends.append({**row, "delivery_id": did, "delivery_deferred": True})
                elif not token and isinstance(row.get("child_completion"), dict):
                    children.append((state, did, row))
        if children:
            reconcile_retired_child_endings(drive_root, children, may_send=may_send)
        return sends
    except Exception:  # pending_deliveries discloses an unreadable registry
        return []


def _stamp_replay_queued(drive_root: Any, ids: List[str]) -> None:
    """Space admitted queue copies without charging a transport attempt."""
    def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        pending = _mapping_rows(current, "pending", strict=True)
        updates = {did: {**pending[did], "last_replay_at": utc_now_iso()}
                   for did in ids if isinstance(pending.get(did), dict)}
        if not updates:
            return None
        return _registry_document(current, _delivered_rows(current, strict=True), {**pending, **updates})

    try:
        update_json_locked(_registry_path(drive_root), _mutate, strict_existing_dict=True, timeout_sec=bounded_wait(4.0))
    except ValueError:
        _log_registry_corrupt(drive_root, ",".join(ids), op="stamp_replay_queued")
    except Exception:
        log.warning("terminal-delivery replay bookkeeping failed", exc_info=True)


def record_replay_dispatch(drive_root: Any, delivery_id: str, *, may_send=None) -> bool:
    """Record entry after required writes, immediately before transport.
    Unknown/interrupted sends consume the bound: a write proves no invocation or
    outcome. Absent dispatch_attempts starts a prospective allowance, never legacy
    physical history; replay_attempts stays untouched. Main keeps its retry owner.
    False means no dispatch owed/allowed; write errors propagate with debt intact.
    """
    recorded = False

    def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        nonlocal recorded
        if may_send is not None and not may_send():
            return None
        pending = _mapping_rows(current, "pending", strict=True)
        rows = _delivered_rows(current, strict=True)
        row = pending.get(delivery_id)
        if not isinstance(row, dict) or delivery_id in rows or row.get("terminal_projection_token") or row.get("emitted"):
            return None
        attempts = _dispatch_attempts(row)
        if attempts is None or attempts >= _PENDING_MAX_REPLAYS:
            return None
        pending[delivery_id] = {**row, "dispatch_attempts": attempts + 1, "last_replay_at": utc_now_iso()}
        recorded = True
        return _registry_document(current, rows, pending)

    update_json_locked(_registry_path(drive_root), _mutate, strict_existing_dict=True, timeout_sec=bounded_wait(4.0))
    return recorded


def _retire_exhausted(drive_root: Any, rows: List[Dict[str, Any]], *, reason: str = "replay_exhausted", may_send=None) -> None:
    """Move debt to exhausted atomically, payload kept. Recheck under the lock:
    a receipt or emitted fact wins. Disclose each retired row after the transition
    through _disclose_exhausted_delivery; no pop/disclosure gap loses disposition.
    """
    ids = [str(row.get("delivery_id") or "") for row in rows]
    retired: List[Dict[str, Any]] = []

    def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        retired.clear()
        rows = _delivered_rows(current, strict=True)
        pending = _mapping_rows(current, "pending", strict=True)
        exhausted = _mapping_rows(current, "exhausted", strict=True)
        for did in ids:
            row = pending.get(did)
            if not isinstance(row, dict) or did in rows or row.get("emitted"):
                continue
            exhausted[did] = _exhausted_row(pending.pop(did), reason=reason)
            retired.append({**exhausted[did], "delivery_id": did})
        if not retired:
            return None
        return _registry_document(current, rows, pending, exhausted=exhausted)

    try:
        update_json_locked(_registry_path(drive_root), _mutate, strict_existing_dict=True)
    except ValueError:
        _log_registry_corrupt(drive_root, ",".join(ids), op="retire_exhausted", live=may_send is None or may_send())
        return
    except Exception:
        log.warning("terminal-delivery exhaustion bookkeeping failed", exc_info=True)
        return
    for row in retired:
        _disclose_exhausted_delivery(drive_root, row, reason=reason, **({"may_send": may_send} if may_send else {}))


def _stamp_exhausted_copy(drive_root: Any, delivery_id: str, preserved: str) -> None:
    """Record the preserved copy's path on the exhausted row: the Done card's pointer. Fail-soft."""
    def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        exhausted = _mapping_rows(current, "exhausted", strict=True)
        row = exhausted.get(delivery_id)
        if not isinstance(row, dict) or row.get("preserved_path") == preserved:
            return None
        exhausted[delivery_id] = {**row, "preserved_path": preserved}
        return _registry_document(current, _delivered_rows(current, strict=True),
                                  _mapping_rows(current, "pending", strict=True), exhausted=exhausted)

    try:
        update_json_locked(_registry_path(drive_root), _mutate, strict_existing_dict=True, timeout_sec=bounded_wait(4.0))
    except Exception:
        log.debug("exhausted-delivery copy path could not be recorded for %s", delivery_id, exc_info=True)


def _disclose_exhausted_delivery(
    drive_root: Any, row: Dict[str, Any], *, reason: str = "replay_exhausted", may_send=None,
) -> None:
    """Disclose replay exhaustion or capacity eviction after its registry transition.

    Preserve this row's FULL text (a receipt can be an excerpt); stamp its copy path
    for the card, empty on failure. Emit terminal_delivery_exhausted even if chat
    fails; delivery stays unconfirmed. Workers record only mark/copy: supervisor
    duties own the separate chat notice and card settlement. Suppress the notice
    only for a cancel receipt proving THIS delivery reached THIS destination; a
    bare id proves no destination. Each step is fail-soft.
    """
    from ouroboros.utils import in_worker_process

    did = str(row.get("delivery_id") or "")
    tid = str(row.get("task_id") or "")
    token, unconfirmed = row.get("terminal_projection_token"), reason == FIRST_SEND_UNCONFIRMED
    if token and not unconfirmed:
        # The canonical readiness retains bytes, destination and retry timing.
        # Evicting its transport cache slot is not an exhausted owner message.
        log.info("Main delivery %s left transport cache; canonical obligation remains", did)
        return
    text = str(row.get("text") or "")
    capacity = reason == "outbox_capacity"
    attempts = _dispatch_attempts(row) if "dispatch_attempts" in row else None
    try:
        chat_id = int(row.get("chat_id") or 0)
    except (TypeError, ValueError):
        chat_id = 0
    detail = ("first send has no confirmed outcome; no replay" if unconfirmed else
              "pending outbox over capacity; oldest owed row evicted" if capacity
              else "send never confirmed; replay cap reached")
    log.error("Terminal message %s (task %s) dropped with no confirmed send (%s); disclosing", did, tid, detail)
    preserved = ""
    try:
        from ouroboros.observability import preserve_undelivered_output
        if token:
            from ouroboros.terminal_projection import acknowledge_main_delivery
            acknowledge_main_delivery(drive_root, did, task_id=tid, chat_id=row.get("chat_id"),
                                      publication_token=token, disposition=FIRST_SEND_UNCONFIRMED)
        elif tid and text:
            preserved = preserve_undelivered_output(pathlib.Path(drive_root), tid, text)
    except Exception:
        log.debug("exhausted-delivery preservation or Main settlement deferred for %s", did, exc_info=True)
    if preserved and did:
        _stamp_exhausted_copy(drive_root, did, preserved)
    try:  # positive evidence only: the cancel receipt stamped THIS delivery at THIS chat
        from ouroboros.task_results import load_task_result

        receipt = (load_task_result(pathlib.Path(drive_root), tid) or {}).get("cancel_receipt") if tid and did and chat_id != 0 else None
        reached = isinstance(receipt, dict) and receipt.get("delivery_id") == did and receipt.get("delivered_chat_id") == chat_id
    except Exception:
        reached = False
    live = not token and (may_send is None or may_send())
    _record_event(drive_root, {
        "type": "terminal_delivery_exhausted", "task_id": tid, "delivery_id": did, "chat_id": chat_id,
        "reason": reason, "attempts": attempts, "attempts_basis": "recorded_replay_dispatch_entries",
        "preserved_path": preserved, "detail": detail, **({"terminal_projection_token": token} if token else {}),
        **({"owner_notice": "not_sent_same_delivery_recorded_at_this_chat"} if reached else {})}, live=live)
    if not live or in_worker_process():
        return  # the mark and the copy are recorded; chat and the card are the supervisor's
    if tid:
        try:
            from ouroboros.terminal_projection import settle_terminal_projection

            # The card may have been held behind this very debt: let it settle now,
            # stating the exhausted delivery (prepare=False: readiness stays task_done's).
            settle_terminal_projection(drive_root, tid, prepare=False)
        except Exception:
            log.debug("terminal projection settlement after exhausted delivery deferred", exc_info=True)
    # A live notice needs a reader; the hidden partition (0) has none.
    if chat_id == 0 or reached or (may_send is not None and not may_send()):
        return
    try:
        from ouroboros.chat_references import program_turn
        from ouroboros.host_notice import fields, fixed_source
        from supervisor.message_bus import send_with_budget

        cause = detail if unconfirmed else (
            f"its pending-outbox slot was taken by newer owed messages (capacity {PENDING_CAP})"
            if capacity else
            f"no send was confirmed after {attempts} recorded replay dispatch entries" if attempts is not None else
            "no send was confirmed; prior physical send history is unknown"
        )
        send_with_budget(
            chat_id,
            fixed_source("delivery_unconfirmed", bool(preserved)),
            role="system",
            system_type="terminal_incident",
            progress_meta=fields("delivery_unconfirmed", details=f"task {tid}: {cause}" + (f"; copy: {preserved}" if preserved else "")),
            **({"local_only": True} if program_turn(pathlib.Path(drive_root), tid) else {}),  # as the rest of that turn
            **({"may_send": may_send} if may_send is not None else {}),
        )
    except Exception:
        log.debug("exhausted-delivery chat notice failed for %s", did, exc_info=True)


def replay_pending_deliveries(drive_root: Any, *, event_queue: Any = None, may_send=None) -> List[str]:
    """Continue deferred writes/sends/receipts off-consumer; replay lost queued sends.

    Replaced notices go first (``supersede_recorded_stops``); kept rows' returned sends only get receipts.
    Deferred work uses the same outbox and exact id; queued originals keep bus membership.
    Lost sends keep the age/backoff/attempt cap; a strict receipt retires debt atomically.
    Corruption is disclosed, never proof that no debt remains. Returns continued/replayed ids.
    """
    from supervisor.events_chat_delivery import replay_deferred_deliveries
    from supervisor.terminal_supersession import filter_schedule_report_debt, supersede_recorded_stops
    live = may_send is None or may_send()
    guard = {"may_send": may_send} if may_send is not None else {}
    rows = pending_deliveries(drive_root, disclose_corruption=live)
    if live:
        rows = filter_schedule_report_debt(drive_root, supersede_recorded_stops(drive_root, rows, **guard), **guard)
    continued = replay_deferred_deliveries(drive_root, rows + _kept_send_facts(drive_root, **guard), event_queue=event_queue, **guard)
    if may_send is not None and not may_send():
        return continued
    rows = [row for row in rows if not row.get("delivery_deferred")]
    # Cached Main debt goes through its settlement (supervisor queue): the canonical claim is its one retry clock.
    from ouroboros.terminal_projection import settle_terminal_projection
    from ouroboros.install_identity import StoreForeign
    for task_id in sorted({str(r.get("task_id") or "") for r in rows if r.get("terminal_projection_token")} - {""}):
        if may_send is not None and not may_send():
            return continued
        try:
            settle_terminal_projection(drive_root, task_id, event_queue=event_queue)
        except StoreForeign as exc:  # a copy's debt never stops this replay; the room shows it foreign
            log.debug("Main delivery of %s retained: %s", task_id, exc)
    rows = _address_project_rows(drive_root, rows)
    owed = [row for row in rows if not row.get("terminal_projection_token") and _replay_due(row)]
    if not owed:
        return continued
    if event_queue is None:
        try:
            from supervisor import workers

            event_queue = workers.get_event_q(create=False)
        except Exception:
            log.warning("terminal-delivery replay could not reach the event queue", exc_info=True)
            return continued
    spent = [row for row in owed if _dispatch_attempts(row) >= _PENDING_MAX_REPLAYS]
    if spent:
        # The cap is reached: the debt TRANSITIONS to exhausted (payload kept, copy
        # preserved, disclosed) instead of being enqueued once more, but only once the
        # bus says its last copy left the handler: a copy still queued or being handled,
        # or unobservable membership, is not a given-up delivery (the next sweep decides).
        from supervisor.event_observation import delivery_outstanding

        done = [row for row in spent if delivery_outstanding(event_queue, str(row.get("delivery_id") or "")) is False]
        if done:
            _retire_exhausted(drive_root, done, **guard)
        owed = [row for row in owed if row not in spent]
    replayed: List[str] = []
    for row in owed:
        did = str(row.get("delivery_id") or "")
        if already_delivered(drive_root, did):
            continue  # a receipt landed since the rows were read: nothing to replay
        if may_send is not None and not may_send():
            break
        event = {**row, "type": "send_message", "_delivery_replay": True}
        for key in ("registered_at", "replay_attempts", "dispatch_attempts", "last_replay_at"):
            event.pop(key, None)
        admitted = _put_unless_outstanding(event_queue, event)
        if admitted is None:
            log.warning("terminal-delivery replay skipped this sweep: bus membership is unobservable")
            break
        if admitted:
            replayed.append(did)
    if replayed:
        _stamp_replay_queued(drive_root, replayed)
        log.info("Replayed %d undelivered terminal answer(s): %s", len(replayed), replayed)
    return continued + replayed


def _project_delivery_room(root, event):
    from ouroboros.task_finalization import presence_root_project_room

    return presence_root_project_room(root, {"id": event.get("task_id"),
                                      "parent_task_id": event.get("parent_task_id"),
                                      "root_task_id": event.get("root_task_id")})


def _address_project_rows(drive_root: Any, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Address the finals owed while their Project room was unreadable; return the rows a sweep may send.

    Such a row has no ``chat_id`` (``PROJECT_ROOM_ADDRESS``). First, outside the registry lock, the
    strict room rule that could not answer at finalization (``presence_root_project_room``) is asked
    again per row; then one registry update, under its lock, rewrites only the rows still unaddressed
    there: its Project room becomes the row's ``chat_id``, an ordinary owed row from then on; proven
    none withdraws it (the conversation's Presence result was the whole answer: nothing is owed
    anywhere; typed ``terminal_delivery_withdrawn`` after the update). A read that still cannot answer
    leaves its row untouched, owed, unsent and unspent, holding the Done card. Never the
    conversation's own room, which may be a place.
    """
    from ouroboros.task_finalization import PROJECT_ROOM_ADDRESS

    def unaddressed(row: Dict[str, Any]) -> bool:
        return row.get("address") == PROJECT_ROOM_ADDRESS and not row.get("chat_id")

    rooms = {row["delivery_id"]: room for row in rows
             if unaddressed(row) and (room := _project_delivery_room(drive_root, row)) is not None}
    decided: Dict[str, Dict[str, Any]] = {}

    def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        decided.clear()
        pending = _mapping_rows(current, "pending", strict=True)
        for did, room in rooms.items():
            if isinstance(pending.get(did), dict) and unaddressed(pending[did]):
                decided[did] = {**{key: value for key, value in pending[did].items() if key != "address"},
                                "chat_id": room}
                if room:
                    pending[did] = decided[did]
                else:
                    pending.pop(did)
        return _registry_document(current, _delivered_rows(current, strict=True), pending) if decided else None

    if rooms:
        try:
            update_json_locked(_registry_path(drive_root), _mutate, strict_existing_dict=True)
        except Exception:
            log.warning("owed Project finals stay unaddressed this sweep", exc_info=True)
            decided.clear()
    sendable = []
    for row in rows:
        did = row["delivery_id"]
        if did in decided and decided[did]["chat_id"]:
            sendable.append({**decided[did], "delivery_id": did})
        elif did in decided:
            _record_event(drive_root, {"type": "terminal_delivery_withdrawn", "task_id": str(row.get("task_id") or ""),
                                       "delivery_id": did, "detail": "its run lives in no Project room"})
        elif not unaddressed(row):
            sendable.append(row)
    return sendable


def _put_unless_outstanding(event_queue: Any, event: Dict[str, Any]) -> Optional[bool]:
    """Atomically enqueue only with proven absent delivery membership (INTERFACES I1).

    The bus holds each id from put through physical handler completion. True admits
    a copy; False means queued/in-flight; None means missing/broken observation.
    No queue operation spends a retry; only recorded transport entry does.
    """
    put = getattr(event_queue, "put_unless_outstanding", None)
    try:
        return None if put is None else bool(put(event))
    except Exception:
        log.warning("terminal-delivery replay: bus membership unobservable for %s",
                    event.get("delivery_id"), exc_info=True)
        return None


def _replay_due(row: Dict[str, Any], *, now: Optional[float] = None) -> bool:
    """Whether an owed row is old enough that its send is presumed lost.

    Queue admission and dispatch both stamp last_replay_at. Only recorded dispatch
    entries increase the exponential backoff, including unknown outcomes. Legacy
    replay_attempts cannot establish physical history or spend the new allowance.
    """
    attempts = _dispatch_attempts(row)
    if attempts is None:
        return False
    stamped = _instant(row.get("last_replay_at") or row.get("registered_at"))
    if stamped is None:  # an absent or unreadable stamp never strands debt
        return True
    return ((now if now is not None else time.time()) - stamped) >= _REPLAY_MIN_AGE_SEC * (2 ** min(attempts, 6))


def _instant(value: Any) -> Optional[float]:
    """An outbox ISO stamp as epoch seconds (a naive stamp is UTC); absent or unreadable is None."""
    from datetime import datetime, timezone

    try:
        parsed = datetime.fromisoformat(str(value or "").replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)).timestamp()


def salvage_cancelled_output(
    drive_root: Any, task_drive: Any, task_id: str,
) -> tuple[str, str, str]:
    """(result-suffix note, full salvaged text, preserved-copy path) — fail-soft.

    The kill-path salvage: the note rides the terminal result, the FULL text is
    preserved on the drive that OUTLIVES the child drive publication deletes
    (BIBLE P1 — a bounded preview alone is not a rescue when it is about to
    become the only copy), and the path feeds this seam's delivery receipt.
    """
    try:
        from ouroboros.observability import (
            latest_llm_response_text, preserve_salvaged_output, salvaged_output_note,
        )

        note = salvaged_output_note(
            pathlib.Path(task_drive), str(task_id),
            preserve_root=pathlib.Path(drive_root),
        )
        text = latest_llm_response_text(pathlib.Path(task_drive), str(task_id))
        path = ""
        if text:
            try:
                path = preserve_salvaged_output(pathlib.Path(drive_root), str(task_id), text)
            except Exception:
                path = ""
        return note, text, path
    except Exception:
        log.debug("Failed to salvage last LLM response for cancelled %s", task_id, exc_info=True)
        return "", "", ""


def unreconciled_runs_note(unreconciled_runs: Optional[List[str]]) -> str:
    """GR6-5a: the ONE outcome-independent disclosure line for open delegated runs.

    Carried on the owner's custody row (never inside the model's answer)
    whenever the list is non-empty, REGARDLESS of the outcome (completed,
    failed, cancelled, reaped): a task whose teardown left delegated runs open
    must never read as cleanly finished.
    Returns "" for an empty list.
    """
    runs = [str(rid) for rid in (unreconciled_runs or []) if str(rid)]
    return f"\n\n⚠️ {len(runs)} delegated run(s) may still be live: {', '.join(runs)}" if runs else ""


def build_completed_result_event(
    drive_root: Any, task: Optional[Dict[str, Any]], task_id: str,
    stored: Optional[Dict[str, Any]],
    *, unreconciled_runs: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Rebuild the ordinary final, not a Presence reply or a quiet schedule's private report.

    Owe before settling; the custody note (#1006) rides outside the text and its id, matching the natural final.
    """
    from ouroboros.dialogue_provenance import is_presence_task
    from ouroboros.task_finalization import presence_root_project_room, terminal_custody_notice_text

    tid = str(task_id or "").strip()
    stored = stored or {}
    core_text = str(stored.get("result") or "")
    task_row = {**stored, **(task or {}), "id": tid}
    quiet = result_kept_internal(stored) or schedule_report_run(task_row)
    if not tid or not (core_text or quiet):
        return None
    # Unknown leaves Stop open for the same room rule to retry; 0 proves no Project, never a Place-room fallback.
    chat_id = (presence_root_project_room(drive_root, task_row) if is_presence_task(task_row)
               else lineage_chat_id(pathlib.Path(drive_root), task_row, tid))
    if chat_id is None:
        from ouroboros.store import StoreError
        raise StoreError(f"the Project binding of Presence task {tid} is unavailable")
    if chat_id == 0:
        return None
    from ouroboros.owner_stop_receipt import terminal_event_fields
    from ouroboros.terminal_time import source_task_attempt
    from ouroboros.terminal_outbox import stored_answer_attachment_meta

    runs = [str(rid) for rid in (unreconciled_runs or []) if str(rid)]
    custody = terminal_custody_notice_text(stored)
    note = unreconciled_runs_note(runs).lstrip("\n")
    if note and any(run not in custody for run in runs):
        custody = "\n\n".join(part for part in (note, custody) if part)
    if quiet and not (core_text := custody):  # a silent wake's or older schedule's row is custody alone
        return None
    access = {} if quiet else stored_answer_attachment_meta(stored, tid)
    # A re-delivered copy that drops markdown renders as a different message.
    event = project_terminal_result_event(
        pathlib.Path(drive_root), task_row, tid, result_text=core_text,
        terminal_origin=TERMINAL_ORIGIN_HOST_NOTICE if quiet else stored.get("terminal_origin"),
        base_event={
            "type": "send_message", "chat_id": chat_id, "text": core_text, "format": "markdown",
            **({"task_attempt": n} if (n := source_task_attempt(stored, recovered=True)) is not None else {}),
            **({"terminal_custody_notice": custody} if custody and not quiet else {}),
            **({} if quiet else terminal_event_fields(drive_root, tid)),  # Wrap up's receipt row (#1564)
            **({"progress_meta": access} if access else {}),
        },
        provider_notice=str(stored.get("terminal_provider_notice") or ""),
        provider_cause=str(stored.get("terminal_provider_cause") or "") if not quiet else "",
    )
    return None if recovered_final_already_sent(stored, event) else event


def project_terminal_result_event(
    drive_root: Any,
    task: Optional[Dict[str, Any]],
    task_id: str,
    *,
    result_text: str,
    terminal_origin: Any,
    base_event: Optional[Dict[str, Any]] = None,
    provider_notice: str = "",
    provider_cause: str = "",
) -> Dict[str, Any]:
    """Project one terminal event from producer-stamped origin.

    ``host_salvage`` becomes one short keyed plain System receipt (inherited
    ``format``/``log_text`` dropped; the full bytes stay in task details); a
    subagent's receipt also names its card placement. Confirmed server refusals
    keep diagnostics behind Details; a root's receipt stays standalone.
    ``host_notice`` is a text the host wrote alone, so it keeps its OWN words
    and inherited markdown and becomes a System row WITHOUT a system_type,
    which is what lets a replayed card conclude on it. ``model_final`` and a
    missing legacy origin keep the assistant projection untouched — no
    text/status/length inference. The delivery id always digests the stable
    core result rather than a mutable disclosure suffix.
    """
    tid = str(task_id or "")
    core_text = str(result_text or "")
    event = dict(base_event or {})
    event.setdefault("type", "send_message")
    event.setdefault("task_id", tid)
    event["chat_id"] = event["chat_id"] if "chat_id" in event else send_address(drive_root, task or {}, tid)
    event["delivery_id"] = delivery_id_for(tid, core_text)
    origin = str(terminal_origin or "")
    if origin in HOST_AUTHORED_TERMINAL_ORIGINS:
        salvage = origin == TERMINAL_ORIGIN_HOST_SALVAGE
        meta = dict(event["progress_meta"]) if isinstance(event.get("progress_meta"), dict) else {}
        meta.pop("attachment_access", None)  # a host notice or salvage owns no answering model's file receipt
        line, notice_fields = terminal_incident_view(provider_cause, provider_notice)
        if not salvage and (provider_notice != core_text or "notice" in meta):
            line = ""  # a different host notice never acquires the incident's words
        if line:
            meta.update(notice_fields)
        if salvage:
            text = _HOST_SALVAGE_RECEIPT
            if line:
                text = line + SERVER_SALVAGE_SUFFIX
            elif provider_notice:
                text = provider_notice + "\n\nThe full intermediate output and technical details are preserved in the task details."
            elif "notice" not in meta:
                from ouroboros.host_notice import fields

                meta.update(fields("host_salvage", template=_HOST_SALVAGE_RECEIPT))
            event.pop("log_text", None)
            event.pop("format", None)
            # The delivery id ties a child's live receipt, owed outbox entry and replay to one row of its card.
            from ouroboros.subagent_messages import subagent_message_meta

            if subagent_message_meta(task) or subagent_message_meta(meta):
                meta.update(card_row="timeline", card_row_id=event["delivery_id"] + ":terminal_incident")
        else:
            text = line or event.get("text") or core_text
            if line:
                event.update(log_text=line, terminal_record=core_text)
        event.update({
            "text": text, "role": "system", "terminal_origin": origin,
            **({"system_type": "terminal_incident"} if salvage else {}),
        })
        if meta or "progress_meta" in event:
            event["progress_meta"] = meta
        return event
    if origin == TERMINAL_ORIGIN_MODEL_FINAL:
        event["terminal_origin"] = TERMINAL_ORIGIN_MODEL_FINAL
    # A missing origin now identifies only a row written before every forced
    # rail stamped one; it stays absent so legacy rows replay byte-compatibly.
    return event


ENQUEUE_QUEUED = "queued"
ENQUEUE_ALREADY_DELIVERED = "already_delivered"
ENQUEUE_QUEUED_UNREGISTERED = "queued_unregistered"
ENQUEUE_UNAVAILABLE = "unavailable"
ENQUEUE_OUTCOMES = (
    ENQUEUE_QUEUED, ENQUEUE_ALREADY_DELIVERED, ENQUEUE_QUEUED_UNREGISTERED, ENQUEUE_UNAVAILABLE,
)


def enqueue_terminal_delivery_outcome(
    drive_root: Any, event: Dict[str, Any], *, event_queue: Any = None,
) -> str:
    """Dedupe, register as owed (idempotent), enqueue; answer one typed word.

    Safe after owed-before-settle: registration is keyed by ``delivery_id``
    and repeat-safe. Four facts a caller may branch on:
    ``queued`` (owed row written, live send queued), ``already_delivered``
    (this id already went out — nothing is owed, nothing failed),
    ``queued_unregistered`` (the live send is queued but the owed row could not
    be written: a crash before the send loses it — the ``register`` seam already
    emitted its typed event), ``unavailable`` (no event, or the queue refused).
    A boolean collapsed the first two with the last two; a receipt consumer read
    an idempotent repeat as a failure and a lost owed row as durable.
    """
    did = str((event or {}).get("delivery_id") or "")
    tid = str((event or {}).get("task_id") or "")
    if not event:
        return ENQUEUE_UNAVAILABLE
    if already_delivered(pathlib.Path(drive_root), did, task_id=tid,
                         publication_token=event.get("terminal_projection_token")):
        return ENQUEUE_ALREADY_DELIVERED
    registered = register_pending_delivery(pathlib.Path(drive_root), event)
    event = stop_as_owed(drive_root, event)  # what is sent now is what a replay would send
    try:
        if event_queue is None:
            from supervisor import workers

            event_queue = workers.get_event_q(create=False)
        # After Main's clock claim, admit atomically; ordinary final/cancel retain their first put.
        if not event.get("terminal_projection_token"):
            event_queue.put(dict(event))
        elif not _put_unless_outstanding(event_queue, dict(event)):
            return ENQUEUE_UNAVAILABLE
    except Exception:
        log.warning("terminal-delivery enqueue failed for %s", tid, exc_info=True)
        return ENQUEUE_UNAVAILABLE
    return ENQUEUE_QUEUED if registered else ENQUEUE_QUEUED_UNREGISTERED


def enqueue_terminal_delivery(
    drive_root: Any, event: Dict[str, Any], *, event_queue: Any = None,
) -> bool:
    """Boolean projection of ``enqueue_terminal_delivery_outcome``: was a live
    send queued? (An already-delivered id and a refused queue both read False —
    callers that must tell those apart use the typed outcome.)"""
    outcome = enqueue_terminal_delivery_outcome(drive_root, event, event_queue=event_queue)
    return outcome in (ENQUEUE_QUEUED, ENQUEUE_QUEUED_UNREGISTERED)


def deliver_completed_result(
    drive_root: Any, task: Optional[Dict[str, Any]], task_id: str,
    stored: Optional[Dict[str, Any]], *, event_queue: Any = None,
    unreconciled_runs: Optional[List[str]] = None,
) -> bool:
    """Completion-wins delivery (owner 4=A + 5=A): ship a KEPT completed result.

    The worker died (or was already gone) before its own final delivery could be
    confirmed, so the completed answer goes out through this seam: owed BEFORE
    enqueued, deduped by the same ``final:<tid>:<digest>`` identity the natural
    path mints — a copy the worker already delivered is suppressed durably.
    Returns whether a send was enqueued. ``unreconciled_runs`` rides the custody
    row, never the answer text or the delivery id, so the owed registration and
    the publish half mint the same ids.
    """
    event = build_completed_result_event(
        pathlib.Path(drive_root), task, task_id, stored,
        unreconciled_runs=unreconciled_runs,
    )
    if event is None:
        return False
    return enqueue_terminal_delivery(pathlib.Path(drive_root), event, event_queue=event_queue)


def deliver_miss_lane_outcome(
    drive_root: Any, task_drive: Any, row: Dict[str, Any], task_id: str, status: str,
    *, event_queue: Any = None, unreconciled_runs: Optional[List[str]] = None,
) -> bool:
    """Owner 5=A on the finalize-on-miss lane: a task that was neither queued
    nor running when custody caught up still gets its answer delivered — a
    completed result as itself (completion wins, normal delivery), a cancelled
    outcome as an UNREVIEWED salvage. Other settled statuses (failed /
    rejected) keep their own paths' delivery. Fail-soft; the durable dedupe
    suppresses a copy an earlier path already sent. Subagent results flow to
    their parent through the ordinary handoff instead of chat.

    ``unreconciled_runs`` (GR5-3) rides the cancelled salvage message exactly
    like the kill path's disclosure — a miss-lane cancel that left delegated
    runs open must not read as a clean completion.

    Returns whether the answer is DURABLY accounted for (GR4-1, mirroring
    ``_register_owed_terminal_delivery``): owed in the outbox, already
    delivered/owed, or legitimately not deliverable here (subagent /
    non-delivering status / no lineage chat, which records the typed handoff
    row). ``False`` means a real durability gap — the owed registration
    failed — and the caller must leave the cancel intent OPEN (claim
    released) instead of settling over an unowed answer.
    """
    row = row if isinstance(row, dict) else {}
    if str(row.get("delegation_role") or "") == "subagent":
        return True
    try:
        root = pathlib.Path(drive_root)
        if status == "cancelled":
            from ouroboros.observability import preserved_salvage_path
            from supervisor.cancel_publication import stop_notice_outcome

            _note, text, path = salvage_cancelled_output(root, task_drive, task_id)
            path = path or preserved_salvage_path(root, task_id)
            if not text and path:
                try:
                    text = pathlib.Path(path).read_text(encoding="utf-8")
                except Exception:
                    text = ""
            # GR4-1: the owed registration happens FIRST so its result is
            # observable; the shared seam below sends that owed row (and
            # records the typed handoff row when there is no lineage chat).
            salvage = {"outcome": stop_notice_outcome(row.get("cancel_origin")), "salvaged_text": text,
                       "preserved_path": path, "settled_status": "cancelled",
                       "unreconciled_runs": list(unreconciled_runs or [])}
            event = build_unreviewed_salvage_event(root, row, task_id, **salvage)
            owed = True if event is None else register_pending_delivery(root, event)
            deliver_unreviewed_salvage(root, row, task_id, event_queue=event_queue, **salvage)
            return owed
        if status == "completed":
            # The completed answer's custody row carries the outcome-independent
            # unreconciled-runs line; the answer text stays the model's.
            event = build_completed_result_event(root, row, task_id, row,
                                                 unreconciled_runs=list(unreconciled_runs or []))
        else:
            # failed/rejected outcomes keep their own paths' delivery — but an
            # open delegated run is a fact no outcome may swallow (GR6-5a):
            # deliver the ONE disclosure line as its own message when the list
            # is non-empty. Owed-before-enqueued and delivery-id-deduped like
            # every terminal send through this seam.
            note = unreconciled_runs_note(unreconciled_runs)
            if not note:
                return True
            chat_id = lineage_chat_id(root, row, task_id)
            if not chat_id:
                return True
            # GR7-4: the id digests the STABLE core (task id + settled status); the mutable note rides the
            # notice only, so a replay whose list shrank dedups instead of owing a second message.
            from ouroboros.host_notice import phrase

            core = f"Task {task_id} settled as {status}."
            text, said = phrase("delegated_runs_open", "This task settled as {status}, and some of its delegated runs may still be live.",
                                status=status, details=core + note.replace("\n\n⚠️ ", " "))
            event = {  # the words say the fact; the task and its open runs are the notice's details
                "type": "send_message", "chat_id": chat_id, "task_id": task_id, "delivery_id": delivery_id_for(task_id, core),
                "text": text, "progress_meta": said,
                # Host-authored disclosure fact — typed SYSTEM (Q4 non-mimicry).
                "role": "system", "system_type": "cancel_receipt",
                "ts": utc_now_iso(),
            }
        if event is None:
            return True  # nothing deliverable (no text / no lineage chat)
        owed = register_pending_delivery(root, event)
        enqueue_terminal_delivery(root, event, event_queue=event_queue)
        return owed
    except Exception:
        log.warning("Miss-lane terminal delivery failed for %s", task_id, exc_info=True)
        return False


def salvage_preview(text: str, *, limit: int = SALVAGE_PREVIEW_CHARS) -> tuple[str, int]:
    """Bounded head preview plus the EXACT omitted char count (0 when whole)."""
    body = str(text or "")
    if len(body) <= limit:
        return body, 0
    return body[:limit], len(body) - limit


def _salvage_receipt(preserved_path: str) -> Dict[str, Any]:
    """Durable full-copy receipt: path + size + sha256 (empty when unreadable)."""
    receipt: Dict[str, Any] = {"path": str(preserved_path or "")}
    try:
        path = pathlib.Path(str(preserved_path or ""))
        data = path.read_bytes()
        receipt["size_bytes"] = len(data)
        receipt["sha256"] = hashlib.sha256(data).hexdigest()
        # The replay guard in _persist_cancel_receipt only lets a block with
        # preserved=True heal an earlier placeholder — mark the REAL receipt.
        receipt["preserved"] = True
    except Exception:
        receipt["unreadable"] = True
    return receipt


def _preview_note(preserved_path: str, omitted: int, *, completed: bool = False) -> Dict[str, Any]:
    """ONE plain clause about the preview and where the technical facts live. Q5=A: path, sha256, byte count and the
    children digest belong in the task DETAILS panel (the durable ``cancel_receipt`` block), never in chat. The chat
    keeps only the honesty half the owner must see inline: whether the preview is the WHOLE salvage (exact omitted
    count) and whether a durable full copy exists at all — a silently-truncated or silently-unpreserved fragment must
    not read as complete."""
    from ouroboros.host_notice import clause
    count = {"n": omitted} if omitted else {}
    if completed:
        return clause("[{n} chars omitted from this preview; the full answer is in the task result]" if omitted
                      else "[nothing omitted; this is the completed answer]", **count)
    seen = "{n} chars omitted from this preview" if omitted else "nothing omitted — this is the whole salvaged text"
    kept = ("the full copy and technical details are in the task's details panel" if str(preserved_path or "").strip()
            else "NO durable full copy was preserved for this task (preservation did not run or found nothing)")
    return clause(f"[{seen}; {kept}]", **count)


def _receipt_lead(tid: str, outcome: str, *, completed: bool, cause: str, status: str) -> List[Dict[str, Any]]:
    """Only closed outcome forms that reproduce the legacy opening yield translatable clauses."""
    from ouroboros.host_notice import clause, lines_text
    from ouroboros.project_dialogue import OUTCOME_PHASE_HEADLINE, TASK_CAUSE_PHRASES
    from supervisor.cancel_publication import CANCEL_SOURCE_PHRASES

    lead = f"✅ Task {tid} {outcome}." if completed else f"⚠️ Task {tid} was {outcome}."
    mark, stopped = clause("✅" if completed else "⚠️"), clause("Task {task} was stopped.", task=tid)
    restore = {"text": CANCEL_SOURCE_PHRASES["snapshot_restore"], "code": "cancel.source.snapshot_restore"}
    known = {"text": TASK_CAUSE_PHRASES[cause], "code": f"task.cause.{cause}"} if cause in TASK_CAUSE_PHRASES else None
    settled = str(status or "").strip().lower()
    # A failed lifecycle is said by its card's word (``terminal_cascade._cascade_root_outcome``); any other status is its own.
    words = {word.lower(): {"status": {"text": word, "code": f"task.headline.{phase}"}}
             for phase, word in OUTCOME_PHASE_HEADLINE.items()} if settled == "failed" else {settled: None}
    forms = [[clause("Task {task} completed before the stop (result preserved).", task=tid)]] if completed else [
        [stopped], [stopped, clause("{cause}.", cause=restore["text"], terms={"cause": restore})],
        *([clause("Task {task} was already settled as {status} before the stop (result preserved).", task=tid,
                  status=word, terms=term)] for word, term in words.items())]
    if cause and not completed:
        forms = [[clause("Task {task} was stopped by the supervisor.", task=tid),
                  clause("{cause}.", cause=TASK_CAUSE_PHRASES.get(cause, cause), terms=known and {"cause": known})]]
    return next(([mark, *form] for form in forms if lines_text([[mark, *form]]) == lead),
                [mark, clause("{lead}", lead=lead.split(" ", 1)[1])])


def lineage_chat_id(drive_root: Any, task: Dict[str, Any], task_id: str) -> int:
    """The task's OWN lineage chat (project binding first), never owner_chat_id. Bindings the store cannot read now,
    or a held binding naming no room, raise its typed error: the delivery stays owed, never sent to the task's own
    chat as if unbound."""
    from ouroboros.projects_registry import project_chat_for_task
    from ouroboros.store import StoreError
    from ouroboros.store_hot_facts import admitted_chat

    for candidate in (task_id, str(task.get("parent_task_id") or ""), str(task.get("root_task_id") or "")):
        try:
            bound = project_chat_for_task(drive_root, candidate, strict=True) if candidate else 0
        except ValueError as exc:
            raise StoreError(f"the Project binding of task {candidate} is unavailable") from exc
        if bound:
            return bound
    return 0 if isinstance(chat := task.get("chat_id"), bool) else int(admitted_chat(chat) or 0)  # text, a JSON real


def send_address(drive_root: Any, task: Dict[str, Any], task_id: str) -> int:
    """The address of an owed row the send seam delivers: the lineage chat, else (bindings unreadable now) the task's
    own chat as its unbound address, which the seam's strict room rule corrects, or holds the row owed while the
    bindings still cannot be read (``message_bus.send_with_budget``)."""
    from ouroboros.store import StoreError

    try:
        return lineage_chat_id(drive_root, task, task_id)
    except StoreError:
        return lineage_chat_id(drive_root, {"chat_id": task.get("chat_id")}, "")  # its own chat alone, no bindings read


def _persist_cancel_receipt(
    drive_root: Any, task_id: str, *,
    settled_status: str, outcome: str, delivery_id: str,
    preserved_path: str, preview_omitted: int,
    children: Optional[List[Dict[str, Any]]] = None, membership_gap: str = "",
    unreconciled_runs: Optional[List[str]] = None,
    reason_code: str = "", files_rescued: Optional[Dict[str, Any]] = None, presentation: Optional[dict] = None,
) -> None:
    """Q5=A: the technical stop facts live in the task DETAILS panel.

    Merges ONE typed ``cancel_receipt`` block into the EXISTING durable task
    result (``TaskDetailResponse`` is an open shape, so the panel gets it with
    no contract change): full-copy path + size + full sha256 (or an honest
    unreadable/unpreserved marker), exact preview-omitted count, the stop
    reason when the intent is still readable, and the historical children digest
    for a cascade root with its ``membership_gap`` when that census was partial. Never
    creates the result record (a later full write would clobber a block-only row) and
    never clobbers previously persisted non-empty facts with an emptier rebuild. Fail-soft.
    ``files_rescued`` (TZ-2 C2) is the typed stat-only store count the receipt text speaks.
    """
    tid = str(task_id or "")
    try:
        block: Dict[str, Any] = {
            "settled_status": str(settled_status or ""),
            "outcome": str(outcome or ""),
            "delivery_id": str(delivery_id or ""),
            "preview_omitted_chars": int(preview_omitted or 0),
            "salvage": (_salvage_receipt(preserved_path) if str(preserved_path or "").strip()
                        else {"path": "", "preserved": False}),
            "ts": utc_now_iso(),
            **({"presentation": presentation} if presentation else {}),
            **({"files_rescued": dict(files_rescued)} if files_rescued else {}),
            **({"membership_gap": str(membership_gap)} if membership_gap else {}),
        }
        if str(reason_code or ""):
            block["reason_code"] = str(reason_code)  # TZ-2 C1: the typed rail beside its sentence
        rows = [
            {"task_id": str(c.get("task_id") or ""),
             "outcome": str(c.get("outcome") or ""),
             "salvaged": bool(c.get("salvaged"))}
            for c in list(children or []) if isinstance(c, dict)
        ]
        if rows:
            block["children"] = rows[:40]
            if len(rows) > 40:
                block["children_omitted"] = len(rows) - 40
        runs = [str(rid) for rid in (unreconciled_runs or []) if str(rid)]
        if runs:
            block["unreconciled_runs"] = runs
        try:
            from ouroboros.cancel_intents import active_intent
            from ouroboros.task_results import load_task_result

            # The cause outlives the intent: once custody settles, `cancel_origin`
            # on the stored result is where the same scalars live, and a receipt
            # rebuilt after the settle must name the stop the owner actually made.
            cause = active_intent(pathlib.Path(drive_root), tid) or {}
            if not cause:
                stored = load_task_result(pathlib.Path(drive_root), tid) or {}
                origin = stored.get("cancel_origin")
                cause = origin if isinstance(origin, dict) else {}
            for key, field in (("reason", "stop_reason"), ("requested_at", "stop_requested_at")):
                if cause.get(key):
                    block[field] = str(cause[key])
        except Exception:
            log.debug("cancel-receipt stop cause read failed for %s", tid, exc_info=True)

        def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            if not isinstance(current, dict) or not current:
                return None  # no durable row yet — never mint a block-only file
            merged = dict(current.get("cancel_receipt") or {}) if isinstance(
                current.get("cancel_receipt"), dict) else {}
            if block["delivery_id"] != merged.get("delivery_id"):
                merged.pop("delivered_chat_id", None)
            if settled_status == "completed":
                # Completion wins over provisional salvage, including a previously kept receipt.
                merged.update(salvage=block["salvage"], preview_omitted_chars=preview_omitted)
            for key, value in block.items():
                if key in merged and (
                    key == "salvage" and not (isinstance(value, dict) and value.get("preserved"))
                    or key == "presentation" and "delivered_chat_id" in merged
                ):
                    # An empty cancellation rebuild does not erase a kept copy, nor any rebuild a sent row's notice.
                    continue
                if value or key not in merged:
                    merged[key] = value
            current = dict(current)
            current["cancel_receipt"] = merged
            return current

        patch_document(pathlib.Path(drive_root), tid, _mutate)
    except Exception:
        log.debug("cancel-receipt persistence failed for %s", tid, exc_info=True)


def record_cancel_receipt_delivery(
    drive_root: Any, task_id: str, delivery_id: str, chat_id: int, *, strict: bool = False,
) -> None:
    """Record the actual sent destination on the matching existing receipt.

    This write is separate from delivery registration. A failed write leaves
    destination evidence unknown; it never authorizes suppressing an excerpt.
    """
    try:
        def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            receipt = current.get("cancel_receipt")
            if (str(current.get("task_id") or "") != task_id
                    or not isinstance(receipt, dict)
                    or not delivery_id or receipt.get("delivery_id") != delivery_id):
                return None
            return {**current, "cancel_receipt": {**receipt, "delivered_chat_id": chat_id}}

        patch_document(pathlib.Path(drive_root), task_id, _mutate)
    except Exception:
        if strict:
            raise
        log.debug("cancel-receipt delivery evidence failed for %s", task_id, exc_info=True)


def build_unreviewed_salvage_event(
    drive_root: Any,
    task: Optional[Dict[str, Any]],
    task_id: str,
    *,
    outcome: str,
    salvaged_text: str = "",
    preserved_path: str = "",
    children: Optional[List[Dict[str, Any]]] = None,
    membership_gap: str = "",
    unreconciled_runs: Optional[List[str]] = None,
    settled_status: str = "",
    delivery_id: str = "",
    reason_code: str = "", completed_result: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Build (without sending) the one salvage/terminal chat message.

    Owe before settling; no lineage chat means no event. ``settled_status`` frames the receipt.
    ``completed_result`` owns the preview; ``delivery_id`` survives replay. Facts live in ``cancel_receipt``.
    """
    from ouroboros.host_notice import clause, lines_fields, lines_text
    from ouroboros.owner_stop_receipt import terminal_event_fields
    from ouroboros.task_results import STATUS_COMPLETED

    tid = str(task_id or "").strip()
    if not tid:
        return None
    code = str(reason_code or "").strip()
    cause = code if code and not str(outcome or "").strip() else ""  # the supervisor's typed reason speaks
    if cause:
        from ouroboros.project_dialogue import TASK_CAUSE_PHRASES
        outcome = f"stopped by the supervisor. {TASK_CAUSE_PHRASES.get(code, code)}"
    task_row = task if isinstance(task, dict) else {}
    try:
        from ouroboros.task_results import load_task_result
        root_row = load_task_result(pathlib.Path(drive_root), tid, strict=True)
    except Exception:
        root_row = None
    chat_id = send_address(pathlib.Path(drive_root), {**task_row, **(root_row or {})}, tid)
    if not chat_id:
        log.debug("terminal-delivery skipped for %s: no lineage chat", tid)
        return None
    routing_id = str(task_row.get("id") or task_row.get("task_id") or tid)
    # A borrowed address owns no speech facts; only the same attempt can supply legacy schedule geometry.
    if completed_result is not None:
        kept = result_kept_internal(completed_result) or (
            routing_id == completed_result.get("task_id") and schedule_report_run(task_row))
        body = str(completed_result.get("result") or "")
    else:
        kept = schedule_report_run(root_row or {}) or (not root_row if routing_id != tid else schedule_report_run(task_row))
        body = str(salvaged_text or "").strip()
    preview, omitted = salvage_preview("" if kept else body)
    outcome_text = str(outcome or "stopped")
    completed = str(settled_status or "").strip().lower() == STATUS_COMPLETED
    if completed:
        preserved_path = ""  # a stopped attempt's salvage is not the stored answer
    # The row's English is its notice's lines (DESIGN principle 7): clauses a reader says in its own language, and
    # the agent's preview as written. One space joins a line's clauses and one newline its lines, as before.
    lines: List[Any] = [_receipt_lead(tid, outcome_text, completed=completed, cause=cause, status=settled_status)]
    if preview:
        lines[0].append(clause("Its completed result is preserved below." if completed else (
            "Below is the last persisted intermediate model message, preserved WITHOUT review (salvaged "
            "best-effort; NOT a final answer).")))
    if children:
        lines[0].append(clause("{n} descendant task(s) were settled with it.", n=len(children)))
    lines += ["", preview, "", [_preview_note(preserved_path, omitted, completed=completed)]] if preview else [
        "", [clause("(its output stays in the task details)" if kept and body
                    else "(no salvageable agent output was found for this task)")]]
    # TZ-2 C2: "no salvageable text" never implies "no files": the stat-only store count
    # rides the mutable disclosure (never the content-derived identity), hashes not computed.
    rescued = rescued_files_fact(tid, artifact_store_roots(drive_root, tid, task=task_row))
    disclosure: List[Any] = ["", [rescued_files_sentence(rescued, typed=True)]]
    if membership_gap:  # the digest's census could not place every saved record (#1528)
        disclosure += ["", [clause("Some saved task records could not be read; this summary may be incomplete.")]]
    # GR3-7: an audit-failure marker means run state is UNKNOWN, a different sentence than "named runs stayed open".
    runs = [str(rid) for rid in unreconciled_runs or ()]
    named = [rid for rid in runs if not rid.startswith(RUN_STATE_UNKNOWN_PREFIX)]
    unknown = [rid for rid in runs if rid.startswith(RUN_STATE_UNKNOWN_PREFIX)]
    if named:
        disclosure += ["", [clause("⚠️"), clause(
            "DELEGATED RUNS NOT RECONCILED: the teardown left {runs} open. A run may keep working and changing the "
            "workspace until the custody sweep settles it; an `invocation:` item is a start no run answered, its "
            "outcome unknown; a `patch:` item is a run whose patch awaits its decision.", runs=", ".join(named))]]
    if unknown:
        disclosure += ["", [clause("⚠️"), clause(
            "DELEGATED RUN STATE UNKNOWN: the teardown audit itself failed ({runs}), so whether this task holds live "
            "delegated runs could not be determined. Periodic reconciliation will settle any that are still open.",
            runs=", ".join(unknown))]]
    # Keep the existing fallback identity across replay; scope is a display-only disclosure.
    did = (str(delivery_id or "").strip()
           or _stop_episode_delivery_id(pathlib.Path(drive_root), tid)
           or delivery_id_for(tid, lines_text(lines)))
    if preview and not completed:
        lines[0].append(clause("This saved task text may come from an earlier attempt."))
    lines += disclosure
    text = lines_text(lines)
    # A host receipt stays card-neutral System speech; only task_done or a result closes the card.
    event = {"type": "send_message", "chat_id": chat_id, "task_id": tid, "text": text, "role": "system",
             "system_type": "cancel_receipt", "delivery_id": did, "progress_meta": lines_fields("cancel_receipt", lines)}
    event.update(ts=utc_now_iso(), **({"reason_code": code} if code else {}), **terminal_event_fields(drive_root, tid))
    event = stop_as_owed(drive_root, event)  # built again it is the row its id owes, and so is its saved notice
    _persist_cancel_receipt(
        pathlib.Path(drive_root), tid,
        settled_status=str(settled_status or ""), outcome=outcome_text,
        delivery_id=did, preserved_path=str(preserved_path or ""),
        preview_omitted=omitted, children=children, membership_gap=membership_gap,
        unreconciled_runs=unreconciled_runs, reason_code=code, files_rescued=rescued,
        presentation={"delivery_id": did, "chat_id": event["chat_id"], **meta} if (meta := event.get("progress_meta")) else None,
    )
    return event


def record_chatless_handoff(drive_root: Any, task_id: str, *, outcome: str, settled_status: str,
                            ensure_record_boundary: bool = False) -> bool:
    """A no-chat handoff is accounted for only once its evidence row is written."""
    try:
        from ouroboros.utils import append_jsonl

        return append_jsonl(
            pathlib.Path(drive_root) / "logs" / "supervisor.jsonl",
            {"ts": utc_now_iso(), "type": "terminal_delivery_handoff",
             "task_id": str(task_id or ""), "settled_status": str(settled_status or ""),
             "outcome": str(outcome or ""), "reason": "no_lineage_chat"},
            **({"ensure_record_boundary": True} if ensure_record_boundary else {}),
        ) is True
    except Exception:
        log.debug("no-chat handoff record failed for %s", task_id, exc_info=True)
        return False


def deliver_unreviewed_salvage(
    drive_root: Any,
    task: Optional[Dict[str, Any]],
    task_id: str,
    *,
    outcome: str,
    salvaged_text: str = "",
    preserved_path: str = "",
    children: Optional[List[Dict[str, Any]]] = None,
    membership_gap: str = "",
    unreconciled_runs: Optional[List[str]] = None,
    settled_status: str = "",
    delivery_id: str = "",
    reason_code: str = "", completed_result: Optional[Dict[str, Any]] = None,
    event_queue: Any = None,
) -> bool:
    """Enqueue ONE unreviewed-salvage chat message for a cancelled/reaped task.

    Fail-soft and idempotent (durable ``delivery_id`` dedupe). Returns whether a
    message was actually enqueued. ``event_queue`` defaults to the live worker
    event queue; the supervisor's ``send_message`` handler performs the actual
    chat send with its ordinary formatting and transport behavior.

    ``unreconciled_runs`` names what the teardown left open (an open run, a start
    no run answered, a patch awaiting its decision): the owner is being told the
    task is stopped, so what may still change the tree belongs in the same message.
    """
    event = build_unreviewed_salvage_event(
        pathlib.Path(drive_root), task, task_id,
        outcome=outcome, salvaged_text=salvaged_text, preserved_path=preserved_path,
        children=children, membership_gap=membership_gap, unreconciled_runs=unreconciled_runs,
        settled_status=settled_status, delivery_id=delivery_id, reason_code=reason_code,
        completed_result=completed_result,
    )
    if event is None:
        record_chatless_handoff(drive_root, task_id, outcome=outcome, settled_status=settled_status)
        return False
    # OWED before ENQUEUED: a crash between here and the send replays this row
    # instead of losing the only owner-visible copy of the answer.
    return enqueue_terminal_delivery(pathlib.Path(drive_root), event, event_queue=event_queue)


# The cascade summary family lives in supervisor/terminal_cascade.py (moved at this module's
# size ceiling); callers and tests keep this module as the one import and patch surface.
from supervisor.terminal_cascade import (  # noqa: E402,F401
    _cascade_descendant_rows, _cascade_root_outcome, deliver_cascade_summary,
)
