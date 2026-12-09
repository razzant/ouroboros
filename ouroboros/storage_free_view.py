"""Temporary space: the wire shapes of the ordinary pool and its pages, computed from the plan and run
``storage_free`` holds in memory. No disk walk per page. The sizes are observed, never a promise of space
freed; ``eligible_after`` is the earliest the background may consider an object, never a promised deletion."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Literal, Optional

try:  # Python 3.11+
    from typing import NotRequired, TypedDict  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - CI supports Python 3.10.
    from typing_extensions import NotRequired, TypedDict  # type: ignore[assignment]

VIEWS = ("pool", "excluded", "outcomes", "manual")
UNSAVED_LISTED = 50  # the largest paths a manual entry names; ``unsaved_count`` says how many there are
OUTCOME_ORDER = ("failed", "stuck", "kept", "not_started", "deleting", "removed")
ADVANCED = "advanced_group"  # offered only as a whole saved-work group, with that group's own words


# The whole folder goes, never selected paths.
class StorageFreeManual(TypedDict):
    """What the owner's explicit discard of one finished copy would remove without proof it is saved. Not
    proven saved is not proven unique: the same bytes may exist elsewhere, nothing here has looked."""

    # For a working copy: all such paths, including omissions; zero for a commits-only discard on a kept branch.
    # Scratch and payload offers also report zero, not a commit claim: see ``loss``/``paths`` or ``files``/``retained``.
    not_proven_saved_count: int
    not_proven_saved_bytes: int  # lstat sizes, always whole: a path that cannot be read withholds the offer
    not_proven_saved: List[Dict[str, Any]]  # ``{path, bytes}`` relative to the copy, largest first, at most UNSAVED_LISTED
    omitted_count: int  # paths the list leaves out; ``not_proven_saved_count`` includes them; say so when above zero
    keeps_commits: bool  # for a working copy: its branch or pin stays, with any commits it holds
    producer_retained: NotRequired[bool]  # a marked session-scratch handoff, removed by the custody trash remover
    loss: NotRequired[str]  # the producer marker's words and the owner-facing loss
    paths: NotRequired[List[str]]  # a marked handoff's scratch folders: what it holds and what its size counts
    payload_release: NotRequired[bool]  # heavy files of a finished task the mind proposed (``payload_release``)
    consequence: NotRequired[str]  # the author's words: what can no longer be checked again once they go
    files: NotRequired[List[Dict[str, Any]]]  # every file that goes: ``{path, bytes, role, loss}``, store-relative
    retained: NotRequired[List[Dict[str, Any]]]  # the refs that stay and carry the rest: ``{role, path, bytes}``
    proposed_at: NotRequired[str]
    root_task_id: NotRequired[str]


# `id` is opaque.
class StorageFreeEntry(TypedDict):
    id: str  # exactly one filesystem object, inside this plan
    group: str  # the id of its StorageFreeGroup.
    kind: Literal["work_folder", "working_copy", "environment", "scratch", "payload", "other"]
    name: str
    path: str
    task_id: Optional[str]
    bytes: Optional[int]  # observed size (the whole folder); null = unknown, never zero.
    bytes_complete: bool
    eligible_after: Optional[str]  # null = never
    reason: Optional[str]  # view=excluded and kept outcomes.
    cause: NotRequired[str]  # exact retirer code, shown even when unknown; reason remains the compatible category
    cause_path: NotRequired[str]  # the folder inside the item its cause names (``unlistable_directory``)
    outcome: Optional[str]  # view=outcomes only: one of OUTCOME_ORDER
    # how it can go: the pool, only a saved group, by hand (listed in view=excluded with its reason AND
    # in view=manual), or not now. On view=outcomes it describes the preview, not the result: read
    # `outcome`.
    availability: Literal["ordinary", "saved_group", "manual_discard", "none"]  # how the owner can remove it, whatever ``reason`` says
    manual: NotRequired[StorageFreeManual]  # ``view=manual`` only


# A typed reason and how many items it holds, for what a pool leaves out and what a run kept.
class StorageFreeKept(TypedDict):
    reason: str  # results_pending | in_use | busy | unreadable_record | capture_unproven | unproven_excluded_inputs
    # | owner_keep | changed | retained_evidence | undeclared_environment | advanced_group | payload_offer | restart | other
    # ``results_pending`` also carries raw_evidence_uncustodied and artifact_source_missing;
    # their exact causes remain in each outcome's ``cause`` field.
    count: int
    # Present when above zero; never subtract the pool's global manual count from a row: each row says its own.
    manual_count: NotRequired[int]  # ``pool.excluded`` only: how many of ``count`` the owner can discard by hand (``view=manual``)
    causes: NotRequired[List[Dict[str, Any]]]  # run summary: exact codes and their counts


# The ordinary pool of one plan: `null` at idle, may be present during `listing` with `bytes` still null
# or partial, final at `ready`. `environment` is a whole temporary working environment, never installed
# packages alone.
class StorageFreePool(TypedDict):
    count: int
    bytes: Optional[int]  # null = unknown, never zero
    bytes_complete: bool
    kinds: Dict[str, int]  # count per entry kind: work_folder, working_copy or environment; a kind with none is absent
    excluded: List[StorageFreeKept]  # same reason vocabulary as a run's kept items.
    # The manual door shows when its `count` > 0; its `bytes` null = unknown, never zero.
    manual: Dict[str, Any]  # ``{count, bytes, bytes_complete, retained[, payloads]}`` of ``view=manual``: the owner's
    # explicit discard, never in ``count``; ``retained`` are marked session scratch, ``payloads`` proposed heavy files, the rest copies


# `GET /api/storage/free/items?plan=&view=&cursor=&limit=&version=`: one page. The pool and the excluded
# list are immutable once ready (their version is the plan id); outcomes settle and can reorder, so a
# moved version answers 409 `view_changed` and the client restarts from `cursor=0`. Other 409s:
# `preview_outdated`, `listing`; 400: `bad_view`.
class StorageFreeItemsResponse(TypedDict):
    """``GET /api/storage/free/items``: one page; send ``version`` back with the next ``cursor``."""

    plan: str
    view: Literal["pool", "excluded", "outcomes", "manual"]
    version: str
    total: int
    counts: Dict[str, int]  # by reason or outcome.
    next_cursor: Optional[int]
    items: List[StorageFreeEntry]


def entry(item: Any, *, reason: Optional[str] = None, outcome: Optional[str] = None) -> StorageFreeEntry:
    return {
        "id": item.key, "group": item.group, "kind": item.kind, "name": item.name, "path": str(item.path),
        "task_id": item.task or None, "bytes": item.bytes, "bytes_complete": item.bytes is not None and not item.unreadable,
        "eligible_after": item.eligible_after, "reason": reason, "outcome": outcome, "availability": _availability(item),
        **({"cause": item.cause} if getattr(item, "cause", None) else {}),
        **({"cause_path": item.cause_path} if getattr(item, "cause_path", None) else {}),
    }


def _availability(item: Any) -> str:
    if item.ordinary:
        return "ordinary"
    return "manual_discard" if item.manual else "none" if item.reason else "saved_group"


def _ordinary(plan: Dict[str, Any]) -> List[Any]:
    found = [item for group in plan["groups"] for item in group["candidates"] if item.ordinary]
    return sorted(found, key=lambda item: (item.bytes is None, -(item.bytes or 0), item.key))


def _excluded(plan: Dict[str, Any]) -> List[Any]:
    found = [(item.reason or "in_use", item) for group in plan["groups"] for item in group["excluded"]]
    found += [(ADVANCED, item) for group in plan["groups"] for item in group["candidates"] if not item.ordinary]
    return sorted(found, key=lambda pair: (pair[0], pair[1].key))


def _manual(plan: Dict[str, Any]) -> List[Any]:
    found = [item for group in plan["groups"] for item in group["excluded"] if item.manual]
    return sorted(found, key=lambda item: (item.bytes is None, -(item.bytes or 0), item.key))


def ordinary_ids(plan: Dict[str, Any]) -> set:
    return {item.key for item in _ordinary(plan)}


def manual_ids(plan: Dict[str, Any]) -> set:
    return {item.key for item in _manual(plan)}


def _manual_summary(plan: Dict[str, Any]) -> Dict[str, Any]:
    """The by-hand pool fact. ``payloads`` names proposed heavy files and appears only when one exists, so a plan
    with no payload offer keeps the previous summary shape."""
    found = _manual(plan)
    summary = {"count": len(found), **_sized(found),
               "retained": sum(1 for item in found if item.manual.get("producer_retained"))}
    payloads = sum(1 for item in found if item.manual.get("payload_release"))
    if payloads:
        summary["payloads"] = payloads
    return summary


def _manual_entry(item: Any) -> StorageFreeEntry:
    offer = item.manual  # the plan holds the largest UNSAVED_LISTED paths with the whole count and bytes
    manual = {
        "not_proven_saved_count": offer["unsaved_count"], "not_proven_saved_bytes": offer["unsaved_bytes"],
        "not_proven_saved": [{"path": rel, "bytes": size} for rel, size in offer["unsaved"][:UNSAVED_LISTED]],
        "omitted_count": max(0, offer["unsaved_count"] - UNSAVED_LISTED),
        "keeps_commits": bool(offer["keep_branch"])}
    if offer.get("producer_retained"):
        manual.update(producer_retained=True, loss=str(offer.get("loss") or "producer-retained session scratch"),
                      paths=[str(path) for path in offer.get("paths") or ()])
    if offer.get("payload_release"):  # every file and every retained ref, whole: nothing goes unnamed
        manual.update({key: offer[key] for key in ("payload_release", "consequence", "files", "retained", "proposed_at",
                                                   "root_task_id") if key in offer})
    return {**entry(item, reason=item.reason), "manual": manual}


def pool(plan: Dict[str, Any]) -> StorageFreePool:
    items, kinds, excluded = _ordinary(plan), {}, {}
    for item in items:
        kinds[item.kind] = kinds.get(item.kind, 0) + 1
    by_hand: Dict[str, int] = {}
    for reason, item in _excluded(plan):
        excluded[reason] = excluded.get(reason, 0) + 1
        if item.manual:
            by_hand[reason] = by_hand.get(reason, 0) + 1
    return {"count": len(items), **_sized(items), "kinds": kinds,
            "excluded": [{"reason": reason, "count": excluded[reason], **({"manual_count": by_hand[reason]} if reason in by_hand else {})}
                         for reason in sorted(excluded)],
            "manual": _manual_summary(plan)}


def _sized(items: List[Any]) -> Dict[str, Any]:
    sized = [item for item in items if item.bytes is not None]
    return {"bytes": sum(item.bytes for item in sized) if sized or not items else None,
            "bytes_complete": len(sized) == len(items) and not any(item.unreadable for item in sized)}


def outcomes(run: Optional[Dict[str, Any]], settled: Any) -> List[StorageFreeEntry]:
    """Every selected object's own result as it stands now, failures first."""
    if not run:
        return []
    removed, deleting, stuck = (set(part) for part in settled)
    rows = []
    for item in run["items"]:
        kept = run["kept_items"].get(item.key)
        outcome = ("failed" if item.key in run["failed"] else "stuck" if item.key in stuck else "kept" if kept
                   else "deleting" if item.key in deleting else "removed" if item.key in removed else "not_started")
        rows.append(entry(item, reason=kept, outcome=outcome))
    return sorted(rows, key=lambda row: (OUTCOME_ORDER.index(row["outcome"]), row["id"]))


def page(plan: Dict[str, Any], view: str, rows: Optional[List[StorageFreeEntry]], cursor: int, limit: int) -> StorageFreeItemsResponse:
    """One page of one view; ``rows`` are the run's outcomes for that view."""
    counts: Dict[str, int] = {}
    if view == "pool":
        listed = [entry(item) for item in _ordinary(plan)]
    elif view == "manual":
        listed = [_manual_entry(item) for item in _manual(plan)]
    elif view == "excluded":
        listed = [entry(item, reason=reason) for reason, item in _excluded(plan)]
        for row in listed:
            counts[row["reason"]] = counts.get(row["reason"], 0) + 1
    else:
        listed = rows or []
        for row in listed:
            counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
    version = plan["id"]
    if view == "outcomes":
        version = hashlib.sha256("\n".join(f"{row['id']}\0{row['outcome']}" for row in listed).encode()).hexdigest()[:16]
    end = cursor + limit
    return {"plan": plan["id"], "view": view, "version": version, "total": len(listed), "counts": counts,  # type: ignore[typeddict-item]
            "next_cursor": end if end < len(listed) else None, "items": listed[cursor:end]}
