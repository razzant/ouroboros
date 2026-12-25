"""Versioned per-run wait checkpoints with task-scoped delivery facts.

Readers migrate singleton records in memory. Writers merge only fields their
view changed, under the actor decision lock, so concurrent run waits and ACKs
cannot erase each other's durable sources. Malformed authority never becomes
an empty checkpoint.
"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from ouroboros import delegate_custody as custody
from ouroboros.utils import atomic_write_json, utc_now_iso

TASK_FIELDS = ("unknown_provider_hold", "coordination_cursor", "mailbox_acknowledged_ids",
               "mailbox_acknowledged_attempt_key")


def normalize(data: Any) -> dict:
    if not isinstance(data, dict):
        raise ValueError("supervision checkpoint is not an object")
    schema = data.get("schema", 1)
    if schema not in (1, 2):
        raise ValueError("unknown supervision schema")
    if schema == 2:
        if not isinstance(data.get("runs"), dict) or any(
                not isinstance(value, dict) or not key for key, value in data["runs"].items()):
            raise ValueError("invalid per-run supervision checkpoint")
        return _settle_acknowledged(deepcopy(data))
    result = {"schema": 2, "runs": {}, **task_facts(data)}
    run_id = str(data.get("run_id") or "")
    if run_id:
        result["runs"][run_id] = {key: deepcopy(value) for key, value in data.items()
                                  if key not in (*TASK_FIELDS, "schema", "run_id")}
    return _settle_acknowledged(result)


def _settle_acknowledged(data: dict) -> dict:
    """An older body could put a reserved copy back over its own acknowledgement: one wake ID both pending and last
    acknowledged. That wake was taken, so every reader sees the run settled, and the next save writes it so."""
    for run in data["runs"].values():
        pending, last = run.get("pending_wake"), run.get("last_acknowledged_wake")
        if (isinstance(pending, dict) and isinstance(last, dict)
                and pending.get("wake_id") and pending["wake_id"] == last.get("wake_id")):
            run.update(status="awake", pending_wake={})
    return data


def task_facts(data: Any) -> dict:
    return {key: deepcopy(data[key]) for key in TASK_FIELDS if isinstance(data, dict) and key in data}


def read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        data = {}
    return normalize(data)


def run_view(data: Any, run_id: str) -> dict:
    return view_of(normalize(data), run_id)


def view_of(data: dict, run_id: str) -> dict:
    """One run's view of a record ``read`` already normalized, copying that run alone."""
    view = {"schema": 2, "run_id": str(run_id), "journal_cursor": 0,
            **deepcopy(data["runs"].get(str(run_id), {})), **task_facts(data)}
    view["_base"] = deepcopy(view)
    return view


def save_view(path: Path, drive: Any, task_id: str, view: dict, stage: str = "") -> bool:
    """Merge edits without losing siblings; annotate a save failure with its caller's stage. True: superseded, the
    record had moved past this view and none of it was written."""
    try:
        return _merge_view(path, drive, task_id, view)
    except OSError as exc:
        if stage:
            exc.supervision_stage = stage
        observed = (view.get("pending_wake") or {}).get("payload")
        if stage == "wake_publication" and isinstance(observed, dict):
            # Save failure cannot erase an observation (a confirmed cancellation included).
            exc.supervision_observed_payload = dict(observed)
            exc.supervision_observed_run_id = str(view.get("run_id") or "")
        raise


def edit_view(path: Path, drive: Any, task_id: str, run_id: str, edit: Callable[[dict], None]) -> dict:
    """One run's view as ``edit`` left it and the record now holds it: read, edited and saved under one taking of the
    actor decision lock, so no acknowledgement or publication lands between the choice and its save. ``edit`` only
    changes the view; the lock is not reentrant, so saving or taking it inside ``edit`` would wait for itself."""
    view = {"run_id": run_id}
    _merge_view(path, drive, task_id, view, edit)
    return view


def saved_acknowledgement(path: Path, run_id: str, acknowledged: dict) -> tuple[bool, str]:
    """``(own, unproven)``: what the saved record says of an ACK whose save raised or was superseded.

    A record naming this wake acknowledged proves it, ``own`` when under this ACK's id (two writers' clocks can tie):
    its write landed before the failure. This wake still pending there proves that nothing landed. Any other wake
    there, or an unreadable record, decides neither."""
    try:
        saved = read(path)["runs"].get(run_id) or {}
        pending, last = saved.get("pending_wake") or {}, saved.get("last_acknowledged_wake") or {}
        if pending.get("wake_id") == acknowledged["wake_id"]:
            return False, "acknowledgement_state_unsaved"
        if last.get("wake_id") == acknowledged["wake_id"]:
            return last.get("acknowledgement_id") == acknowledged["acknowledgement_id"], ""
    except Exception:  # never replaces the failure it was asked about
        pass
    return False, "acknowledgement_state_unknown"


def save_failure(exc: OSError, stage: str) -> tuple[str, dict]:
    """Project a checkpoint write failure, preserving separately any already-observed wake."""
    observed = getattr(exc, "supervision_observed_payload", None)
    prefix = f"The {stage} save did not land: {exc}. "
    if isinstance(observed, dict):
        return (prefix + "An observation was already produced and is returned as observed_payload; checkpoint "
                "persistence is unknown, so do not infer cancellation, replay or re-send from this failure. "
                "A later wait must reconcile the observed facts.",
                {"stage": stage, "run_id": str(getattr(exc, "supervision_observed_run_id", "") or ""),
                 "observed_payload": observed, "observed_checkpoint_state": "unsaved"})
    return (prefix + "No observed wake facts are available from this save attempt; cancellation, replay and "
            "re-send remain unknown. delegate_wait on the same run starts from its last saved state.", {"stage": stage})


def _merge_view(path: Path, drive: Any, task_id: str, view: dict, edit: Callable[[dict], None] | None = None) -> bool:
    """Whether the view was superseded, so none of it was written: the record's pending wake is no longer the one it
    publishes over or settles. With ``edit`` the view is read here, under this lock, so nothing supersedes it."""
    with custody.actor_decision_lock(drive, task_id):
        data = read(path)
        run_id = str(view.get("run_id") or "")
        if edit is not None:
            view.update(view_of(data, run_id))
            edit(view)
        target = data["runs"].setdefault(run_id, {}) if run_id else {}
        base = view.get("_base") or {}
        pending = target.get("pending_wake")
        if (view.get("pending_wake") and pending and pending != base.get("pending_wake")
                and pending != view["pending_wake"]):
            # Another observer published first. Return its exact durable wake;
            # this observer's cursor and new wake have not been delivered.
            view.clear()
            view.update(view_of(data, run_id))
            return True
        if base.get("pending_wake") and not view.get("pending_wake") and pending != base["pending_wake"]:
            # The wake this view settles was settled, or a newer one published, after its read: its last wake,
            # status and task facts are older than the record's. The view keeps them as already saved, so no later
            # save carries them and a publication from this view still meets the newer wake above.
            view["_base"] = deepcopy({key: value for key, value in view.items() if key != "_base"})
            return True
        mail_attempt = data.get("mailbox_acknowledged_attempt_key")
        for key in set(base) | set(view):
            if key in {"_base", "schema", "run_id", "updated_at"}:
                continue
            if key in base and key in view and base[key] == view[key]:
                continue
            dest = data if key in TASK_FIELDS else target
            if key not in view:
                if dest.get(key) == base.get(key):
                    dest.pop(key, None)
                continue
            value = deepcopy(view[key])
            if key == "journal_cursor":
                value = max(int(dest.get(key) or 0), int(value or 0))
            elif key == "interaction_acknowledged_ids" or (key == "mailbox_acknowledged_ids"
                    and mail_attempt == view.get("mailbox_acknowledged_attempt_key")):
                value = sorted(set(dest.get(key) or []) | set(value or []))
            elif key == "coordination_cursor":
                value = merge_cursor(dest.get(key) or {}, base.get(key) or {}, value)
            dest[key] = value
        data["updated_at"] = utc_now_iso()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, data)
        view["_base"] = deepcopy({key: value for key, value in view.items() if key != "_base"})
    from ouroboros.maintenance_retirement import artifact_changed
    artifact_changed(path.parent.parent.parent)
    return False


def _read_order(marker: Any) -> tuple[int, str]:
    """A child's marker by the number of the publication that read it. Publications that overlapped share one, and a
    marker saved before they were numbered has none: the child's own row time orders those."""
    facts = marker if isinstance(marker, dict) else {}
    return int(facts.get("publication") or 0), str(facts.get("updated_at") or "")


def merge_cursor(current: dict, before: dict, after: dict) -> dict:
    """The saved coordination cursor with what this view's acknowledged wake showed.

    Wakes of different runs are acknowledged in any order, and each carries the children as its own publication read
    them. So publications are numbered as they are saved (their clocks can tie or step back), a child's marker is one
    value and the later publication's stands: an older wake acknowledged last cannot reopen an ended child, and a
    child read running again after its end is open again. The attention mark and the number only move forward."""
    result = deepcopy(current)
    for key, value in after.items():
        if before.get(key) == value:
            continue
        if isinstance(value, dict):  # the children's markers
            saved = result.get(key) or {}
            result[key] = {**saved, **{child: marker for child, marker in value.items()
                                       if child not in saved or _read_order(marker) > _read_order(saved[child])}}
        elif isinstance(value, list):
            result[key] = list(dict.fromkeys([*(current.get(key) or []), *value]))
        elif key in ("attention_after_ts", "publication"):
            result[key] = max(current.get(key) or value, value)
        else:
            result[key] = value
    return result
