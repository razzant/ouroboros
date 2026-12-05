"""Event-fed vendor program observation. Context reads one local snapshot only.

An observation is replaceable evidence, not an operation ledger or an updater.
Dates describe the observations, including newest reads retained by the engine.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import threading
from contextlib import contextmanager
from datetime import datetime

log = logging.getLogger(__name__)
OBSERVATION_FILE = "state/harness_programs.json"
_events_lock = threading.Lock()
_pending = set()
_worker_queue = None


def bind_worker_notifications(queue):
    """A worker has no browser sockets; its inventory invalidations travel via the supervisor."""
    global _worker_queue
    _worker_queue = queue


def _root(root=None):
    if root is None:
        from ouroboros.config import DATA_DIR
        root = DATA_DIR
    return pathlib.Path(root)


def _read(root, *, report_failure=False):
    try:
        value = json.loads((root / OBSERVATION_FILE).read_text(encoding="utf-8"))
        if (isinstance(value, dict) and isinstance(value.get("programs"), dict)
                and all(isinstance(row, dict) for row in value["programs"].values())
                and isinstance(value.get("events", {}), dict)):
            return value
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        pass
    # A browser must not clear its last valid observation on a corrupt or unreadable cache.
    return None if report_failure else {}


def _stamp(value):
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError, OverflowError):
        return 0


@contextmanager
def _observation_lock(root):
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.utils import assert_test_data_path

    path = root / OBSERVATION_FILE
    assert_test_data_path(path)
    lock_path = path.with_suffix(".lock")
    fd = acquire_exclusive_file_lock(lock_path, timeout_sec=2, owner_aware_stale=True)
    try:
        yield fd is not None
    finally:
        if fd is not None:
            release_exclusive_file_lock(lock_path, fd)


def _saved_release_at(row):
    if not isinstance(row, dict):
        return None
    if row.get("releaseObservedAt"):
        return row["releaseObservedAt"]
    if row.get("newestObservedAt"):
        return row["newestObservedAt"]
    if row.get("newestStatus") and row.get("newestStatus") != "not_read":
        return row.get("observedAt")
    return None


def _record_inventory(inventory, complete, root, checked_latest=False):
    """Caller owns the lock for local file work only."""
    from ouroboros.utils import atomic_write_json

    if not isinstance(inventory, dict) or not isinstance(inventory.get("harnesses"), list):
        return False
    saved = _read(root)
    prior_programs = saved.get("programs", {})
    prior_boundary = saved.get("completeObservedAt")
    observed = inventory.get("observedAt") or ""
    boundary = prior_boundary
    newest_complete = complete and _stamp(observed) >= _stamp(boundary)
    programs = dict(prior_programs)
    for row in inventory["harnesses"]:
        at = row.get("observedAt") or observed
        previous = programs.get(row["harness"])
        prior = previous.get("observedAt") if previous else None if newest_complete else boundary
        selected, newest = row.get("selection") or {}, row.get("newest") or {}
        newest_status = newest.get("status", "not_read")
        has_release = checked_latest or newest_status != "not_read"
        release_at = (newest.get("observedAt") or at) if newest_status != "not_read" else (at if checked_latest else None)
        fact = {"path": selected.get("path"), "version": selected.get("version"),
            "updateAvailable": row.get("updateAvailable", "cannot_tell"),
            "newestStatus": newest_status,
            "newestVersion": newest.get("version") if newest_status == "available" else None,
            "newestObservedAt": newest.get("observedAt"), "releaseObservedAt": release_at, "observedAt": at}
        same_selection = (previous is not None and bool(fact["path"])
                          and fact["path"] == previous.get("path") and fact["version"] == previous.get("version"))
        prev_release_at = _saved_release_at(previous)
        if _stamp(prior) > _stamp(at):
            if same_selection and has_release and _stamp(release_at) > _stamp(prev_release_at):
                updated = dict(previous)
                for key in ("updateAvailable", "newestStatus", "newestVersion", "newestObservedAt", "releaseObservedAt"):
                    updated[key] = fact[key]
                programs[row["harness"]] = updated
            continue
        if same_selection and (not has_release or _stamp(release_at) < _stamp(prev_release_at)):
            for key in ("updateAvailable", "newestStatus", "newestVersion", "newestObservedAt"):
                fact[key] = previous.get(key, fact[key])
            fact["releaseObservedAt"] = prev_release_at
        programs[row["harness"]] = fact
    if newest_complete:
        named = {row["harness"] for row in inventory["harnesses"]}
        programs = {name: row for name, row in programs.items()
                    if name in named or _stamp(row.get("observedAt")) >= _stamp(observed)}
        boundary = observed
    saved = {"programs": programs, "completeObservedAt": boundary, "events": saved.get("events", {})}
    events = saved.get("events", {})
    if events:
        saved["events"] = {key: value for key, value in events.items()
                           if key == "engineGeneration" or key.removeprefix("settled:") in programs}
    atomic_write_json(root / OBSERVATION_FILE, saved)
    def facts_only(rows):
        return {k: {f: v for f, v in row.items() if f not in {"observedAt", "newestObservedAt"}}
                for k, row in rows.items()}
    return bool(boundary) != bool(prior_boundary) or facts_only(programs) != facts_only(prior_programs)


def _notify_program_updates():
    """Ask connected UI clients to re-read /api/update/status outside any file lock."""
    try:
        if _worker_queue is not None:
            _worker_queue.put_nowait({"type": "update_progress_changed"})
            return
        from ouroboros.gateway import update_progress

        update_progress.notify_changed()
    except Exception:
        log.debug("Could not publish program update invalidation", exc_info=True)


def record_inventory(inventory, *, complete=True, root=None, checked_latest=False):
    """Merge current evidence; no previous version, receipt, command or credential is retained."""
    root = _root(root)
    with _observation_lock(root) as acquired:
        if acquired:
            return _record_inventory(inventory, complete, root, checked_latest)
    return False


def observe_inventory(inventory, *, complete=True, checked_latest=False):
    """Observation failure never changes an engine response or an owner's operation."""
    try:
        if record_inventory(inventory, complete=complete, checked_latest=checked_latest):
            _notify_program_updates()
    except Exception:
        log.debug("Vendor program observation could not be recorded", exc_info=True)
    return inventory


def vendor_programs_line(root=None):
    """Local file read only: no gateway imports, subprocess, network, clock or wake."""
    saved = _read(_root(root))
    if not saved.get("programs") and not saved.get("completeObservedAt"):
        return "Harness programs: not observed."
    date = lambda value: str(value)[:10] if _stamp(value) else "date unknown"
    programs = saved["programs"]
    observed_dates = {date(row.get("observedAt")) for row in programs.values()}
    newest_dates = {date(row.get("newestObservedAt")) for row in programs.values()
                    if row.get("path") and (row.get("newestVersion") or row.get("updateAvailable") == "no")}
    shared_observed = len(observed_dates) <= 1
    shared_newest = len(newest_dates) == 1
    age = "observed " + next(iter(observed_dates), date(saved.get("completeObservedAt"))) if shared_observed else "observations dated below"
    if shared_newest:
        age += "; newest read " + next(iter(newest_dates))
    parts, absent = [], []
    for name, row in sorted(programs.items()):
        seen = "" if shared_observed else ", observed " + date(row.get("observedAt"))
        if not row.get("path"):
            absent.append(name if shared_observed else name + " observed " + date(row.get("observedAt")))
            continue
        installed = row.get("version") or "version unknown"
        newest, verdict = row.get("newestVersion"), row.get("updateAvailable")
        fact = (f"{newest} available" if verdict == "yes" and newest else
                "up to date" if verdict == "no" else
                f"newest {newest}, order unknown" if newest else "newest not read")
        if row.get("newestStatus") == "unavailable":
            fact = "newest unavailable " + date(row.get("newestObservedAt"))
        if not shared_newest and (newest or verdict == "no"):
            fact += ", newest read " + date(row.get("newestObservedAt"))
        parts.append(f"{name} {installed} ({fact}{seen})")
    if absent:
        parts.append("not installed: " + ", ".join(absent))
    if not saved.get("completeObservedAt"):
        parts.append("other programs not observed")
    return f"Harness programs ({age}): " + ("; ".join(parts) or "none listed") + "."


def _configured_remote_machines() -> list[dict]:
    """Configured remote engine names/labels from local settings only: no SSH, tunnel or network."""
    try:
        from ouroboros.remote_engines import engine_connection_rows

        rows = engine_connection_rows()
    except Exception:
        return []
    out = []
    for row in rows:
        name = str((row or {}).get("name") or "").strip()
        if not name:
            continue
        label = str((row or {}).get("label") or "").strip() or name
        out.append({"name": name, "label": label})
    return out


def program_updates_snapshot(root=None, *, machine=None, remote_machines=None) -> dict | None:
    """Local file read only: saved local agent-program facts for Updates and sidebar notice.

    Reads only ``state/harness_programs.json`` plus this computer's name and configured remote
    engine labels from local settings: no gateway imports, engine startup, SSH or network calls,
    and never guesses remote program versions. ``state/harness_programs.json`` carries no host
    identity; a copied data directory retains its saved observations until refreshed locally.
    """
    saved = _read(_root(root), report_failure=True)
    if saved is None:
        return None
    if machine is None:
        try:
            from ouroboros.remote_identity import this_computer_name

            machine = this_computer_name()
        except Exception:
            machine = ""
    if remote_machines is None:
        remote_machines = _configured_remote_machines()
    programs_map = saved.get("programs") if isinstance(saved.get("programs"), dict) else {}
    complete_at = str(saved.get("completeObservedAt") or "")
    observed = bool(programs_map or complete_at)
    programs = []
    for name, row in sorted(programs_map.items()):
        if not isinstance(row, dict):
            continue
        newest_status = str(row.get("newestStatus") or "not_read")
        programs.append({
            "harness": str(name),
            "installed": bool(row.get("path")),
            "version": str(row.get("version") or ""),
            "update_available": str(row.get("updateAvailable") or "cannot_tell"),
            "newest_status": newest_status,
            "newest_version": str(row.get("newestVersion") or "") if newest_status == "available" else "",
            "observed_at": str(row.get("observedAt") or ""),
            "newest_observed_at": str(row.get("newestObservedAt") or ""),
            "release_observed_at": str(_saved_release_at(row) or ""),
        })
    return {
        "machine": str(machine or ""),
        "remote_machines": [
            {"name": str(item.get("name") or ""), "label": str(item.get("label") or item.get("name") or "")}
            for item in (remote_machines or [])
            if isinstance(item, dict) and str(item.get("name") or "").strip()
        ],
        "observed": observed,
        "complete": bool(complete_at),
        "complete_observed_at": complete_at,
        "programs": programs,
    }


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _generation(endpoint):
    from ouroboros.gateways.claudexor_metadata import endpoint_generation

    generation = endpoint_generation(endpoint)
    return _fingerprint(generation) if generation is not None else None


def _refresh(endpoint, root, event):
    """Spend an event before I/O; failed reads wait for the next real event."""
    from ouroboros.gateways.claudexor import ClaudexorGateway
    from ouroboros.utils import atomic_write_json

    try:
        with _observation_lock(root) as acquired:
            saved = _read(root)
            if not acquired or saved.get("events", {}).get(event[0]) == event[1]:
                return
            if event[0] == "engineGeneration" and _generation(endpoint) != event[1]:
                return
            saved.setdefault("programs", {})
            saved.setdefault("events", {})[event[0]] = event[1]
            atomic_write_json(root / OBSERVATION_FILE, saved)
        with ClaudexorGateway(endpoint) as gateway:
            gateway.handshake()
            inventory = gateway.maintenance_harnesses(fresh=True, check_latest=False)
        if record_inventory(inventory, root=root):
            _notify_program_updates()
    except Exception:
        log.debug("Vendor program event observation unavailable", exc_info=True)
    finally:
        with _events_lock:
            _pending.discard((root, event))


def _launch(endpoint, root, event):
    try:
        threading.Thread(target=_refresh, args=(endpoint, root, event), name="vendor-program-observation", daemon=True).start()
    except RuntimeError:
        with _events_lock:
            _pending.discard((root, event))
        log.debug("Vendor program observation could not start", exc_info=True)


def _request(endpoint, event):
    root = _root()
    if _read(root).get("events", {}).get(event[0]) == event[1]:
        return
    with _events_lock:
        if (root, event) in _pending:
            return
        _pending.add((root, event))
    _launch(endpoint, root, event)


def engine_ready(gateway):
    """Once per engine generation across the install; a current observation does nothing."""
    from ouroboros.gateways.claudexor_maintenance import supports_program_maintenance

    if not supports_program_maintenance(gateway):
        return
    endpoint = getattr(gateway, "_endpoint", None)
    generation = _generation(endpoint)
    if generation is not None:
        _request(endpoint, ("engineGeneration", generation))


def operation_observed(gateway, operation):
    """A newly settled receipt, including failed/cancelled work; unresolved custody waits."""
    if operation.get("state") not in {"succeeded", "failed", "cancelled", "interrupted"} or operation.get("termination") == "unconfirmed":
        return operation
    endpoint = getattr(gateway, "_endpoint", None)
    if endpoint is not None:
        _request(endpoint, (f"settled:{operation.get('harness')}", _fingerprint((operation.get("id"), operation.get("finishedAt")))))
    return operation
