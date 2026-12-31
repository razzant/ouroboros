"""The child-ref promotion retry: its loop, its durable observations and its diagnostic de-duplication.

A deterministic refusal of a child's ref promotion is remembered by the basis it was observed with
(``RetentionMemo``, one ``maintenance_jobs`` row of the parent's store): the retry
(``retry_pending_child_ref_promotions``, also importable from ``observability``) leaves an unchanged member without
reading its result, and its ``history_retention`` problem fact is logged once per distinct fact. The reference walk
itself is ``source_retention``'s; this module imports it one way.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
from typing import Any, Dict

from ouroboros import source_retention as retention
from ouroboros.utils import file_identity


def _plain(value):
    return json.loads(json.dumps(value, default=str))


class RetentionMemo:
    """The promotion retry's durable observations, one ``maintenance_jobs`` row of PARENT's store:
    per task the basis a deterministic refusal was observed with (``observed``) and the problem
    fact's append state (``logged``: a confirmed append, or one whose write was attempted but
    unconfirmed). They confer no completeness or GC authority and hold no
    decoded source bytes; only members of the current promotions set (PRESENT) are kept, and
    nothing is written while nothing changes, so a restart neither forgets nor rewalks them."""

    def __init__(self, parent, present):
        from ouroboros import maintenance_jobs

        self.parent = pathlib.Path(parent)
        self.present = {str(task_id) for task_id in present}
        row = maintenance_jobs.job(self.parent, retention.MEMO_JOB) or {}
        self.observed = {key: value for key, value in (row.get("observed") or {}).items() if isinstance(value, dict)}
        self.logged = dict(row.get("logged") or {})

    def save(self):
        from ouroboros import maintenance_jobs

        maintenance_jobs.record(self.parent, retention.MEMO_JOB,
                                observed={key: value for key, value in self.observed.items() if key in self.present},
                                logged={key: value for key, value in self.logged.items() if key in self.present})


def retention_memo(parent, present) -> RetentionMemo:
    return RetentionMemo(parent, present)


def forget_retention_retry(memo, task_id):
    if memo.observed.pop(str(task_id), None) is not None:
        memo.save()


def _result_facts(parent, child, task_id):
    """The two result rows' write signatures as observations (the role their files' stats played)."""
    from ouroboros.task_store import signature

    facts = []
    for root in (parent, child):
        try:
            facts.append((f"task:{task_id}@{root}", signature(root, task_id) or ("FileNotFoundError",)))
        except Exception as exc:
            facts.append((f"task:{task_id}@{root}", (type(exc).__name__,)))
    return tuple(facts)


def _path_fact(path):
    """Cheap repair evidence includes in-place writes, not only directory changes."""
    try:
        stat = path.lstat()
        if path.name.endswith("-wal") and stat.st_size == 0:
            return ("empty_wal",)  # a step 1 container's emptied log reads as its absence
        return (*file_identity(stat), stat.st_mode)  # the stamp a descriptor's failed_stamp shares
    except OSError as exc:
        if path.name.endswith("-wal") and isinstance(exc, FileNotFoundError):
            return ("empty_wal",)
        return (type(exc).__name__, exc.errno)


def _unavailable_basis(parent, child, task_id, result):
    """Observe only the task records, inventory and failed exact source candidates.

    The healthy graph is not reread. Repair of any failed candidate reopens the
    real traversal, including blob repair without a manifest-directory change.
    A source whose own bytes fail a retention contract (``invalid_source``) is
    watched with the files its verdict read. Destination/write failures, transient
    reads and contention deliberately have no negative observation.
    """
    import re

    from ouroboros.observability import call_manifest_directory, call_manifest_path

    parent, child = pathlib.Path(parent), pathlib.Path(child)
    promotion = result.get("child_ref_promotion") or {}
    unavailable, pending = promotion.get("unavailable_refs") or [], promotion.get("pending_refs") or []
    if not pending:
        return None
    watched = {call_manifest_directory(child, task_id)}
    for row in pending:
        if not isinstance(row, dict):
            return None
        if row.get("kind") == "history_retention_deferred" and row.get("reason") == "call_inventory_unavailable":
            if not unavailable:
                return None
        elif row.get("kind") == "task_artifact" and row.get("failure_kind") == "immutable_identity_mismatch":
            for key in ("source_path", "destination_path", "canonical_path"):
                if not row.get(key) or not pathlib.Path(row[key]).is_absolute():
                    return None
                watched.add(pathlib.Path(row[key]))
            if (not row.get("failed_path") or not row.get("failed_stamp")
                    or _path_fact(pathlib.Path(row["failed_path"]))[:5] != tuple(row["failed_stamp"])):
                return None  # Repair between the failed read and this observation must retry.
        elif row.get("failure_kind") == "invalid_source":
            paths = [row.get("path"), *(row.get("watched_paths") or [])]
            if not all(isinstance(path, str) and pathlib.Path(path).is_absolute() for path in paths):
                return None
            if row.get("failed_stamp") and (row.get("failed_path") not in paths or
                    _path_fact(pathlib.Path(row["failed_path"]))[:5] != tuple(row["failed_stamp"])):
                return None  # The disputed slot was repaired before memoization.
            watched.update(pathlib.Path(path) for path in paths)
        elif row.get("kind") == "history_retention_deferred" and row.get("reason") in {
                "call_inventory_pending", "call_inventory_unreadable"}:
            if not any(isinstance(other, dict) and other.get("failure_kind") == "invalid_source" for other in pending):
                return None  # Pending only behind a remembered deterministic failure.
        else:
            return None  # Transient read/write failures must remain retryable.
    for ref in unavailable:
        if not isinstance(ref, dict) or not ref.get("path"):
            return None  # An unaddressed failure cannot supply repair evidence.
        if (ref.get("reason") == "source_unreadable" and ref.get("source_error_type") not in
                {"BadGzipFile", "DatabaseError", "EOFError", "JSONDecodeError", "UnicodeDecodeError", "ValueError",
                 "zlib.error"}):
            return None  # Transient read I/O can recover without changing the file.
        if ref.get("kind") == "task_artifact":  # gone from the canonical store: its return reopens the walk
            gone = pathlib.Path(str(ref["path"]))
            if not gone.is_relative_to(parent.resolve()) or os.path.lexists(gone):
                return None
            watched.add(gone)
            continue
        owner = str(ref.get("owner_task_id") or task_id)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", owner):
            return None
        digest, kind = str(ref.get("sha256") or ""), str(ref.get("kind") or "")
        if kind == "task_source":
            locator = pathlib.PurePosixPath(str(ref["path"]))
            if locator.is_absolute() or ".." in locator.parts:
                return None
            for root in (parent, child):
                task_dir = root / "task_results" / "artifacts" / owner
                # The loose file, else the task's container; legacy installs still hold a step 1 container's -wal.
                watched.update((task_dir / str(locator), task_dir / "source_handles" / "sources.sqlite",
                                task_dir / "source_handles" / "sources.sqlite-wal"))
        elif re.fullmatch(r"[0-9a-f]{64}", digest) and kind in {"json", "txt", "bin"}:
            for root in (parent, child):  # the loose file, else the owner's private call container
                watched.update((root / "observability" / "blobs" / f"{digest}.{kind}.gz",
                                root / "observability" / "call_containers" / f"{owner}.sqlite"))
        elif ref.get("call_id") and re.fullmatch(r"[A-Za-z0-9_.-]+", str(ref["call_id"])):
            watched.update(call_manifest_path(root, owner, ref["call_id"]) for root in (parent, child))
            if re.fullmatch(r"[0-9a-f]{64}", digest):
                for root in (parent, child):  # its exact version: a loose file, else a row of the owner's call container
                    watched.update((pathlib.Path(retention.manifest_version_ref(root, digest)["path"]),
                                    root / "observability" / "call_containers" / f"{owner}.sqlite"))
        else:
            return None
        original = pathlib.Path(str(ref["path"]))
        if original.is_absolute() and any(original.is_relative_to(root) for root in (parent, child)):
            watched.add(original)  # Never probe an arbitrary outside locator.
    # A repair can rewrite an existing call's refs without changing its directory.
    # Reuse file observations, never the directory timestamp as proof of its contents.
    try:
        for root in (parent, child):
            directory = call_manifest_directory(root, task_id)
            watched.add(directory)
            if directory.resolve() == call_manifest_directory(root.resolve(), task_id):
                watched.update(directory.glob("*.json"))
        facts = tuple((str(path), _path_fact(path)) for path in sorted(watched)) + _result_facts(parent, child, task_id)
    except OSError:
        return None
    if any(isinstance(fact[0], str) and fact[0] not in {"FileNotFoundError", "NotADirectoryError", "empty_wal"}
           for _path, fact in facts):
        return None
    return (json.dumps((pending, unavailable), sort_keys=True, default=str), facts)


def unchanged_unavailable_retry(memo, child, task_id) -> bool:
    """True only while the watched files and both result rows are what the remembered
    deterministic refusal was observed with, under the same body; nothing is decoded here.
    A changed file, row, child placement or release retries."""
    entry = memo.observed.get(str(task_id))
    if (not entry or entry.get("epoch") != retention.memo_epoch()
            or entry.get("child") != str(pathlib.Path(child).resolve())):
        return False
    facts = [[path, _path_fact(pathlib.Path(path))] for path, _fact in entry.get("facts") or ()
             if not str(path).startswith("task:")]
    return _plain([*facts, *_result_facts(memo.parent, child, task_id)]) == entry.get("facts")


def remember_unavailable_retry(memo, child, task_id, result):
    """Remember a deterministic refusal by its basis (``_unavailable_basis``), or forget one."""
    from ouroboros.task_store import signature

    basis = _unavailable_basis(memo.parent, child, task_id, result)
    if basis is None:
        forget_retention_retry(memo, task_id)
        return
    memo.observed[str(task_id)] = {
        "child": str(pathlib.Path(child).resolve()), "epoch": retention.memo_epoch(), "facts": _plain(basis[1]),
        "signature": _plain(signature(memo.parent, task_id)), "fact": _retention_fingerprint(task_id, result)}
    memo.save()


def _retention_attempted(memo, task_id, fact) -> bool:
    """The existing string means confirmed. A lost receipt also rules out a blind replay."""
    last = memo.logged.get(str(task_id))
    return bool(fact) and (last == fact or last == {"unconfirmed": fact})


def _retention_fact(task_id, result):
    from ouroboros.history_retention import retention_diagnostics, retention_summary

    return {"type": "history_retention", "task_id": task_id, **retention_summary(result),
            "diagnostics": retention_diagnostics(result),
            **{key: result[key] for key in ("chat_id", "project_id", "parent_task_id", "root_task_id") if key in result}}


def _retention_fingerprint(task_id, result) -> str:
    raw = json.dumps(_retention_fact(task_id, result), ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def log_retention_change(parent, task_id, result, *, memo, stop=None):
    """Try once per distinct problem fact. Refusals before writing can retry next sweep."""
    from ouroboros.task_custody import PublicationClosed, fence_publication, publication_fence
    from ouroboros.utils import append_jsonl, utc_now_iso

    fingerprint = _retention_fingerprint(task_id, result)
    if _retention_attempted(memo, task_id, fingerprint):
        return
    outcome: Dict[str, Any] = {}
    try:
        with publication_fence(stop):
            fence_publication()
            confirmed = append_jsonl(pathlib.Path(parent) / "logs" / "events.jsonl",
                                     {"ts": utc_now_iso(), **_retention_fact(task_id, result)},
                                     outcome=outcome)
            if confirmed or outcome.get("write_attempted"):
                memo.logged[str(task_id)] = fingerprint if confirmed else {"unconfirmed": fingerprint}
                memo.save()
    except PublicationClosed:
        raise
    except OSError:
        pass  # Best-effort diagnostic and memo; custody stays in the result.


def _has_pending_ref_promotion(promotion: Any) -> bool:
    if not isinstance(promotion, dict):
        return False
    try:
        version = int(promotion.get("schema_version") or 0)
    except (TypeError, ValueError):
        return False
    return bool(
        version == 1
        and str(promotion.get("status") or "") != "complete"
        and isinstance(promotion.get("pending_refs"), list)
        and promotion.get("pending_refs")
    )


def _retry_pending_child_ref_promotion(parent: pathlib.Path, child: pathlib.Path, task_id: str,
                                       loaded_result: Dict[str, Any], *, stop: Any = None) -> Dict[str, Any]:
    """Retry CURRENT refs through the publication owner, then the off-loop mailbox cleanup
    (it may carry inputs); a closed generation declined the publication and cleans nothing."""
    from ouroboros.headless import retry_child_task_refs
    settled = retry_child_task_refs(parent, child, task_id, stop=stop)
    if stop is not None and stop():
        return settled
    from supervisor.terminal_delivery import cleanup_settled_owner_mailbox

    cleanup_settled_owner_mailbox(parent, task_id, {"drive_root": str(child)}, carry_inputs=True, stop=stop)
    return settled


def _child_root(parent: pathlib.Path, task_id: str, facts: Dict[str, Any]):
    from ouroboros.task_custody import own_child_drives

    named = next((pathlib.Path(facts[key]) for key in ("headless_child_drive_root", "child_drive_root") if facts.get(key)), None)
    return named or next((path for path in own_child_drives(parent, task_id) if path.is_dir()), None)


def _in_turn(parent: pathlib.Path, candidates: Dict[str, Dict[str, Any]], memo: RetentionMemo) -> list:
    """``(member, its drive)`` in the order a run takes them: those no run has tried, the fewest calls first, then the
    tried ones. Every restart cuts a run and the next begins anew: by id, or with one long history in front, it would
    meet the same first members each time and the last ones never."""
    from ouroboros.observability import call_manifest_directory

    def turn(row):
        task_id, child = row
        try:
            calls = len(os.listdir(call_manifest_directory(child, task_id)))
        except (OSError, TypeError, ValueError):
            calls = 0  # no history to walk; whatever else is wrong the walk says
        return task_id in memo.logged or task_id in memo.observed, calls, task_id

    return sorted(((task_id, _child_root(parent, task_id, facts)) for task_id, facts in candidates.items()), key=turn)


def retry_pending_child_ref_promotions(parent_drive_root: pathlib.Path, *, stop: Any = None) -> Dict[str, Any]:
    """Retry only newly ledgered pending refs, never the stale child result. A member whose
    deterministic refusal was observed with unchanged inputs is left without reading its result
    (``RetentionMemo`` in the ``child_ref_promotion`` job row). Completed work and unchanged refusals
    survive Stop; an in-flight walk starts afresh and can verify placements already written. ``stop()``
    closes the run, asked before every item and again at each publication's commit: a closed run
    leaves the rest ``deferred``."""
    from ouroboros.obligations import members
    from ouroboros.task_status import SETTLED_STATUSES
    from ouroboros.task_results import load_task_result, validate_task_id

    parent = pathlib.Path(parent_drive_root)
    report: Dict[str, Any] = {"scanned": 0, "retried": [], "completed": [], "pending": [], "errors": [], "deferred": [], "unchanged": []}
    candidates = members(parent, "promotions")
    memo = retention_memo(parent, candidates)
    for task_id, child_root in _in_turn(parent, candidates, memo):
        if child_root is None:
            report["errors"].append({"task_id": task_id, "error": "child_drive_missing"})
            continue
        report["scanned"] += 1
        try:
            validate_task_id(task_id)
            if stop is not None and stop():
                report["deferred"].append(task_id)
                continue
            if unchanged_unavailable_retry(memo, child_root, task_id):
                report["unchanged"].append(task_id)
                report["pending"].append(task_id)
                if not _retention_attempted(memo, task_id, memo.observed[str(task_id)].get("fact")):
                    log_retention_change(parent, task_id, load_task_result(parent, task_id) or {}, memo=memo, stop=stop)
                continue
            result = load_task_result(parent, task_id) or {}
            if str(result.get("status") or "").lower() not in SETTLED_STATUSES:
                forget_retention_retry(memo, task_id)
                continue
            if not _has_pending_ref_promotion(result.get("child_ref_promotion")):
                forget_retention_retry(memo, task_id)
                continue
            settled = _retry_pending_child_ref_promotion(
                parent, child_root, task_id, result, stop=stop,
            )
            report["retried"].append(task_id)
            promotion = settled.get("child_ref_promotion") or {}
            destination = (
                "completed"
                if str(promotion.get("status") or "") == "complete"
                else "pending"
            )
            report[destination].append(task_id)
            if stop is not None and stop():
                continue  # An attempted publication is not permission to log/cache after close.
            remember_unavailable_retry(memo, child_root, task_id, settled)
            log_retention_change(parent, task_id, settled, memo=memo, stop=stop)
        except Exception as exc:
            from ouroboros.task_custody import PublicationClosed

            if isinstance(exc, PublicationClosed):
                report["deferred"].append(task_id)
                break
            report["errors"].append({
                "task_id": task_id,
                "error": f"{type(exc).__name__}: {exc}",
            })
    return report
