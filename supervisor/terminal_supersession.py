"""A delivered Stop receipt supersedes its task's older host notices in that chat (#1276).

Moved from ``supervisor/terminal_delivery.py`` at its module ceiling. The outbox still decides under
its own registry lock, reaching the shared seams through the ``terminal_delivery`` module object at
call time. Two writes supersede: ``register_delivery`` in the write that retires the Stop receipt's
own owed row, and the replay sweep for a Stop receipt recorded without that row (the previous
writer's, or one recorded after its row left), proven from what the task result retains. Both
supersede only a notice the send handler would route now to the chat the receipt reached
(``_routed_chat``). The send handler reads ``superseded_by``.
"""

from __future__ import annotations

import logging
import pathlib
from typing import Any, Dict, List, Tuple

from ouroboros.store import StoreError, acquisition_budget, published_transactions
from ouroboros.task_finalization import TERMINAL_ORIGIN_HOST_NOTICE
from ouroboros.terminal_outbox import evict_over_cap, owe_bundled_rows

log = logging.getLogger(__name__)


def _td():
    from supervisor import terminal_delivery

    return terminal_delivery


def superseded_by(drive_root: Any, delivery_id: str) -> str:
    """The delivered Stop receipt that replaced this host notice, '' when none; unreadable fails open ('')."""
    td = _td()
    try:
        row = td._mapping_rows(td._read_registry(drive_root), "superseded").get(str(delivery_id or ""))
    except Exception:
        log.debug("terminal-delivery registry read failed for %s", delivery_id, exc_info=True)
        return ""
    return str(row.get("superseded_by") or "") if isinstance(row, dict) else ""


def _replaceable(did: str, row: Any, task_id: str) -> bool:
    """The task's exact ``final:`` row stamped ``host_notice``, with no recorded send and no Main publication."""
    return (isinstance(row, dict) and bool(task_id) and did.startswith(f"final:{task_id}:")
            and _td()._TERMINAL_ANSWER_ID.fullmatch(did) is not None and str(row.get("task_id")) == task_id
            and row.get("terminal_origin") == TERMINAL_ORIGIN_HOST_NOTICE
            and not row.get("emitted") and not row.get("terminal_projection_token"))


def _owing_time(row: dict) -> float | None:
    return _td()._instant(row.get("notice_owed_at") or row.get("registered_at"))


def _routed_chat(drive_root: Any, row: Dict[str, Any], *, strict: bool = False) -> str | None:
    """Use the named sender's rule. A failed read under the outbox lock cannot retire an older notice."""
    from ouroboros.project_dialogue import ROOM_FIXED_ROW_TYPES
    from supervisor.message_bus import terminal_project_room

    try:
        room = 0
        if str(row.get("system_type") or "") not in ROOM_FIXED_ROW_TYPES:
            with acquisition_budget(0):
                room, _ = terminal_project_room(drive_root, row)
        chat = room or row.get("chat_id")
        if type(chat) not in (int, str):
            raise StoreError("The notice's room is unconfirmed")
        return str(int(chat))
    except (OSError, StoreError, ValueError):
        if strict:
            raise
        log.debug("The notice stays owed: room unavailable", exc_info=True)
        return None


def _supersede(notice: str, stop_id: str, rows: List[str], pending: Dict[str, Any],
               exhausted: Dict[str, Any], superseded: Dict[str, Any]) -> Dict[str, Any]:
    """Move one owed notice to ``superseded`` as it was owed (payload and send facts) and owe what it bundled.

    The custody notice and Wrap up receipt it carries are facts of their own: the rows the send handler
    splits off (``bundled_rows``) are owed under their own ids in the same write, unless already owed,
    recorded or given up."""
    td, row = _td(), pending.pop(notice)
    superseded[notice] = {**row, "superseded_by": stop_id, "superseded_at": td.utc_now_iso()}
    owe_bundled_rows({**row, "delivery_id": notice}, rows, pending, exhausted, superseded)
    return {**superseded[notice], "delivery_id": notice}


def supersede_host_notices(drive_root: Any, did: str, owed: Dict[str, Any], emitted: Any, rows: List[str],
                           pending: Dict[str, Any], exhausted: Dict[str, Any],
                           superseded: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Move what a delivered Stop receipt (``cancel:``/``cascade:``) replaced from ``pending`` to ``superseded``.

    Replaced are its task's exact ``final:`` rows stamped ``host_notice``, owed since before the receipt
    was, that the send handler would route now to the chat it reached (``_routed_chat``: a Project room the
    task became after the Stop never showed it). Whatever earlier sends did (refused, never returned,
    unknown), the row keeps its payload and send facts, gains ``superseded_by`` and is never sent again. A
    recorded ``emitted`` send (receipt repair) and Main's debt stay owed. A send already begun may still
    land; its real receipt retires the mark."""
    td = _td()
    stop, sent = td.TERMINAL_MESSAGE_ID.fullmatch(did), emitted if isinstance(emitted, dict) else {}
    tid = stop.group("task") if stop is not None and not did.startswith("final:") else ""
    since = td._instant(owed.get("registered_at"))
    if not tid or since is None or sent.get("system_type") != "cancel_receipt" or str(sent.get("task_id")) != tid:
        return []
    moved: List[Dict[str, Any]] = []
    for notice, row in list(pending.items()):
        stamped = _owing_time(row) if isinstance(row, dict) else None
        if (stamped is not None and stamped < since and notice not in rows and _replaceable(notice, row, tid)
                and _routed_chat(drive_root, row) == str(sent.get("chat_id"))):
            moved.append(_supersede(notice, did, rows, pending, exhausted, superseded))
    return moved


def _retained_proof(drive_root: Any, task_id: str, *, strict: bool = False) -> Tuple[str, Any, Any]:
    """``(stop id, chat it reached, Stop request instant)`` from the task result's ``cancel_receipt``;
    an absent fact is not proof; the pre-send reader also distinguishes a refused read from absence."""
    from ouroboros.task_results import load_task_result

    td = _td()
    try:
        receipt = (load_task_result(pathlib.Path(drive_root), task_id, strict=strict) or {}).get("cancel_receipt")
    except Exception:
        if strict:
            raise
        log.debug("retained Stop receipt of %s unreadable; its notices stay owed", task_id, exc_info=True)
        receipt = None
    stop = str(receipt.get("delivery_id") or "") if isinstance(receipt, dict) else ""
    match, since = td.TERMINAL_MESSAGE_ID.fullmatch(stop), None
    if match is not None and match.group("task") == task_id and not stop.startswith("final:"):
        since = td._instant(receipt.get("stop_requested_at"))
    if since is None or receipt.get("delivered_chat_id") is None:
        return "", None, None
    return stop, receipt["delivered_chat_id"], since


def _matching_stop(root, row, proof, *, strict: bool = False, routed_chat=None):
    stop, chat, since = proof
    stamped = _owing_time(row)
    if stop and stamped is not None and stamped < since:
        room = str(routed_chat) if routed_chat is not None else _routed_chat(root, row, strict=strict)
        if str(chat) == room:
            return stop
    return ""


def _stop_for_recovered_notice(root, did, row, delivered, *, routed_chat=None):
    """A refused registration may leave an older notice outside the Stop's original locked sweep."""
    tid = str(row.get("task_id") or "")
    if _replaceable(did, row, tid) and any(
            item.startswith((f"cancel:{tid}:", f"cascade:{tid}:")) for item in delivered):
        with acquisition_budget(0), published_transactions():
            stop = _matching_stop(root, row, _retained_proof(root, tid, strict=True), strict=True,
                                  routed_chat=routed_chat)
        if stop in delivered:
            return stop
    return ""


def supersede_recovered_notice(root, did, pending, delivered, exhausted, superseded):
    """Use the same locked disposition, including the facts bundled on the replaced notice."""
    if stop := _stop_for_recovered_notice(root, did, pending[did], delivered):
        return _supersede(did, stop, delivered, pending, exhausted, superseded)
    return None


def live_notice_superseded(root, event, *, born_at, routed_chat=None) -> bool:
    """A Stop can land after the handler read pending. Check its mark or proof at the sender's room."""
    did, tid = event["delivery_id"], str(event.get("task_id") or "")
    if not _replaceable(did, event, tid):
        return False
    td = _td()
    registry = td._read_registry(root)
    mark = td._mapping_rows(registry, "superseded", strict=True).get(did)
    if isinstance(mark, dict) and mark.get("superseded_by"):
        return True
    delivered = td._delivered_rows(registry, strict=True)
    return bool(_stop_for_recovered_notice(root, did, {**event, "notice_owed_at": born_at}, delivered,
                                           routed_chat=routed_chat))


def supersede_recorded_stops(drive_root: Any, rows: List[Dict[str, Any]], *, may_send=None) -> List[Dict[str, Any]]:
    """Before any dispatch, supersede the notices a Stop receipt replaced when it was recorded without its owed row.

    Nothing of that receipt is owed any more, so the proof is what its task result retains: the
    ``cancel_receipt`` names the Stop id (which the outbox records as delivered), the chat it reached,
    which must be where the notice is routed now (``_routed_chat``), and when the Stop was requested,
    which the notice's owing must precede. A missing, unreadable or different fact keeps the notice
    owed. Reads the current owed rows and one result per task with such a notice; the registry lock
    rechecks every row. Withhold an unreadable decision from this pass only."""
    td, proofs, proven, held = _td(), {}, {}, set()
    for row in rows:
        did, tid = row["delivery_id"], str(row.get("task_id") or "")
        if not _replaceable(did, row, tid):
            continue
        if tid not in proofs:
            try:
                with acquisition_budget(0), published_transactions():
                    proofs[tid] = _retained_proof(drive_root, tid, strict=True)
            except (OSError, StoreError, ValueError):
                proofs[tid] = None
        if proofs[tid] is None:
            held.add(did)
            continue
        try:
            if stop := _matching_stop(drive_root, row, proofs[tid], strict=True):
                proven[did] = (stop, str(proofs[tid][1]), row)
        except (OSError, StoreError, ValueError):
            held.add(did)
    if held:
        rows = [row for row in rows if row["delivery_id"] not in held]
    if not proven:
        return rows
    moved: List[Dict[str, Any]] = []
    evicted: List[Dict[str, Any]] = []

    def _mutate(current: Dict[str, Any]) -> Any:
        moved.clear()
        evicted.clear()
        delivered = td._delivered_rows(current, strict=True)
        pending = td._mapping_rows(current, "pending", strict=True)
        exhausted, superseded = (td._mapping_rows(current, key, strict=True) for key in ("exhausted", "superseded"))
        for notice, (stop, reached, read) in proven.items():
            row = pending.get(notice)
            # Placement can change while the outbox lock is busy, even when the owed row is identical.
            if (stop in delivered and notice not in delivered and isinstance(row, dict)
                    and {**row, "delivery_id": notice} == read and _routed_chat(drive_root, row) == reached):
                moved.append(_supersede(notice, stop, delivered, pending, exhausted, superseded))
        if not moved:
            return None
        evicted.extend(evict_over_cap(pending, exhausted))
        return td._registry_document(current, delivered, pending, exhausted=exhausted, superseded=superseded)

    try:
        td.update_json_locked(td._registry_path(drive_root), _mutate, strict_existing_dict=True,
                              timeout_sec=td.bounded_wait(4.0))
    except ValueError:
        td._log_registry_corrupt(drive_root, ",".join(proven), op="supersede_recorded_stops", live=may_send is None or may_send())
        return rows
    except Exception:
        log.warning("superseding notices of recorded Stop receipts deferred to the next sweep", exc_info=True)
        return rows
    disclose(drive_root, moved, evicted, basis="task_result_cancel_receipt", may_send=may_send)
    gone = {row["delivery_id"] for row in moved + evicted}
    return [row for row in rows if row["delivery_id"] not in gone]


def disclose(drive_root: Any, moved: List[Dict[str, Any]], evicted: List[Dict[str, Any]], *, basis: str = "", may_send=None) -> None:
    """After the write: one typed event per superseded notice; capacity evictions take their usual disclosure."""
    td = _td()
    for row in moved:
        td._record_event(drive_root, {"type": "terminal_delivery_superseded", "task_id": row.get("task_id"),
                                      "delivery_id": row["delivery_id"], "superseded_by": row["superseded_by"],
                                      "chat_id": row.get("chat_id"), **({"basis": basis} if basis else {})},
                         live=may_send is None or may_send())
    for row in evicted:
        td._disclose_exhausted_delivery(drive_root, row, reason="outbox_capacity",
                                       **({"may_send": may_send} if may_send is not None else {}))


def filter_schedule_report_debt(drive_root: Any, rows: List[Dict[str, Any]], *, may_send=None) -> List[Dict[str, Any]]:
    """Neither deferred nor ordinary replay sends a report owed by an older writer (#3687).

    The owed final has only an address, not the run's saved classification. Read its exact task once
    per sweep, off the outbox lock; a busy reader defers rather than charging an attempt. Pure host notices
    and receipt repairs are still deliveries. A proven private report is superseded by the saved result,
    keeping its exact payload and any separate custody/Stop receipts in the same outbox.
    """
    from ouroboros.task_finalization import TERMINAL_ORIGIN_HOST_NOTICE, schedule_report_run
    from ouroboros.task_results import load_task_result
    from supervisor.events_chat_delivery import _remembered_delivery

    td, facts, keep, retire = _td(), {}, [], {}
    for row in rows:
        did, tid = str(row.get("delivery_id") or ""), str(row.get("task_id") or "")
        final = td._TERMINAL_ANSWER_ID.fullmatch(did)
        if (final is None or final.group("task") != tid or row.get("terminal_projection_token")
                or row.get("terminal_origin") == TERMINAL_ORIGIN_HOST_NOTICE
                or row.get("emitted") or _remembered_delivery(row) is not None):
            keep.append(row)
            continue
        if tid not in facts:
            try:
                with acquisition_budget(0):
                    facts[tid] = schedule_report_run(load_task_result(drive_root, tid, strict=True) or {})
            except Exception:
                facts[tid] = None  # unreadable, not an ordinary result
                log.debug("schedule report classification deferred for %s", tid, exc_info=True)
        if facts[tid] is True:
            retire[did] = row
        elif facts[tid] is False:
            keep.append(row)
    if not retire:
        return keep
    moved: List[Dict[str, Any]] = []

    def mutate(current: Dict[str, Any]) -> Any:
        moved.clear()
        delivered = td._delivered_rows(current, strict=True)
        pending = td._mapping_rows(current, "pending", strict=True)
        exhausted, superseded = (td._mapping_rows(current, key, strict=True) for key in ("exhausted", "superseded"))
        for did, read in retire.items():
            row = pending.get(did)
            if (did not in delivered and isinstance(row, dict) and not row.get("emitted")
                    and {**row, "delivery_id": did} == read):
                moved.append(_supersede(did, f"task_result:{read['task_id']}", delivered, pending, exhausted, superseded))
        return td._registry_document(current, delivered, pending, exhausted=exhausted, superseded=superseded) if moved else None

    try:
        td.update_json_locked(td._registry_path(drive_root), mutate, strict_existing_dict=True,
                              timeout_sec=td.bounded_wait(4.0))
    except Exception:
        log.debug("schedule report debt retirement deferred", exc_info=True)
    else:
        disclose(drive_root, moved, [], basis="schedule_report_only", may_send=may_send)
    return keep
