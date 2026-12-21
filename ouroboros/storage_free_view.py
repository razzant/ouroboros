"""Temporary space: the wire shapes of the tray, its pool and its pages, and Main's sentence for a request the
mind made, computed from the plan and run ``storage_free`` holds in memory. No disk walk per page. The sizes are
observed, never a promise of space freed (one not counted is null, never zero); ``eligible_after`` is the earliest
the background may consider an object, never a promised deletion."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Literal, Optional, Tuple

try:  # Python 3.11+
    from typing import NotRequired, TypedDict  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - CI supports Python 3.10.
    from typing_extensions import NotRequired, TypedDict  # type: ignore[assignment]

VIEWS = ("pool", "excluded", "outcomes", "manual")
UNSAVED_LISTED = 50  # the largest paths a manual entry names; ``unsaved_count`` says how many there are
OUTCOME_ORDER = ("failed", "stuck", "kept", "not_started", "deleting", "removed")
RUN_EVIDENCE = ("removed", "deleting", "stuck", "failed", "kept")  # a run whose result has one is a storage_free event
ADVANCED = "advanced_group"  # offered only as a whole saved-work group, with that group's own words
LARGEST_ITEMS = 20  # a group's largest items the tray names
REQUEST_PAGE_SIZE = 30  # the mind's tool; the Dashboard keeps its existing page size


def plan_request_refusal(request: Any) -> str:
    """The worker's two plan-addressed forms; malformed selection never means the whole pool."""
    if not isinstance(request, dict) or not isinstance(request.get("plan_id"), str) or not request["plan_id"].strip():
        return "preview_outdated"
    common = {"action", "plan_id", "version"}
    if "version" in request and (not isinstance(request["version"], str) or not request["version"].strip()):
        return "view_changed"
    if request.get("action") == "remove":
        if request.keys() - (common | {"items"}):
            return "selection_conflict"
        items = request.get("items")
        if not isinstance(items, list) or any(not isinstance(item, str) or not item.strip() for item in items):
            return "unknown_item"
        return "" if items else "nothing_selected"
    if request.get("action") != "page" or request.keys() - (common | {"cursor", "limit"}):
        return "selection_conflict"
    cursor, limit = request.get("cursor", 0), request.get("limit", REQUEST_PAGE_SIZE)
    if type(cursor) is not int or cursor < 0 or type(limit) is not int or not 1 <= limit <= REQUEST_PAGE_SIZE:
        return "bad_view"
    return "view_changed" if cursor and "version" not in request else ""


# The whole folder goes, never selected paths.
class StorageFreeManual(TypedDict):
    """What the owner's explicit discard of one finished copy would remove without proof it is saved. Not
    proven saved is not proven unique: the same bytes may exist elsewhere, nothing here has looked."""

    # For a working copy: all such paths, including omissions; zero for a commits-only discard on a kept branch.
    # Scratch and payload offers also report zero, not a commit claim: see ``loss``/``paths`` or ``files``/``retained``.
    not_proven_saved_count: int
    # lstat sizes, a folder inside the copy by what it holds: whole once known, never a floor (a path that cannot be
    # read withholds the offer); null while such a folder waits for Count sizes (``needs_count``)
    not_proven_saved_bytes: Optional[int]
    not_proven_saved: List[Dict[str, Any]]  # ``{path, bytes}`` relative to the copy, a folder not yet counted (bytes null) first, then largest first, at most UNSAVED_LISTED
    # a folder of whatever kind is one row, ``folder: true``, for all it holds: nothing inside it has a row or is
    # counted again; a file says nothing
    folder_count: NotRequired[int]  # how many of ``not_proven_saved_count`` are such folders, omitted ones included; absent: none
    needs_count: NotRequired[bool]  # true: a folder inside it is not counted whole yet; not sent until Count sizes it
    omitted_count: int  # paths the list leaves out; ``not_proven_saved_count`` includes them; say so when above zero
    keeps_commits: bool  # for a working copy: its branch or pin stays, with any commits it holds
    producer_retained: NotRequired[bool]  # a marked session-scratch handoff, removed by the custody trash remover
    loss: NotRequired[str]  # the producer marker's words and the owner-facing loss
    paths: NotRequired[List[str]]  # a marked handoff's scratch folders: what it holds and what its size counts
    payload_release: NotRequired[bool]  # heavy files of a finished task the mind proposed (``payload_release``)
    consequence: NotRequired[str]  # the author's words: what can no longer be checked again once they go
    files: NotRequired[List[Dict[str, Any]]]  # store-relative ``{path, bytes, allocated_bytes, role, loss}``; allocation may be null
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
    # | owner_keep | changed | checkout_ownership_unproven | checkout_git_locked | retained_evidence | undeclared_environment
    # | advanced_group | payload_offer | restart | other
    # ``results_pending`` also carries raw_evidence_uncustodied and artifact_source_missing;
    # their exact causes remain in each outcome's ``cause`` field.
    count: int
    # Present when above zero; never subtract the pool's global manual count from a row: each row says its own.
    manual_count: NotRequired[int]  # ``pool.excluded`` only: how many of ``count`` the owner can discard by hand (``view=manual``)
    causes: NotRequired[List[Dict[str, Any]]]  # run summary: exact codes and their counts


# The ordinary pool of one plan: `null` until a plan is ready, its counts final then; `bytes` stays null until
# the owner counts sizes (each count publishes them whole as the plan's next revision). `environment` is a
# whole temporary working environment, never installed packages alone.
class StorageFreePool(TypedDict):
    count: int
    bytes: Optional[int]  # null = unknown, never zero
    bytes_complete: bool
    kinds: Dict[str, int]  # count per entry kind: work_folder, working_copy or environment; a kind with none is absent
    excluded: List[StorageFreeKept]  # same reason vocabulary as a run's kept items.
    # The manual door shows when its `count` > 0; its `bytes` null = unknown, never zero.
    manual: Dict[str, Any]  # ``{count, bytes, bytes_complete, retained[, payloads][, needs_count]}`` of ``view=manual``: the
    # owner's explicit discard, never in ``count``; ``retained`` are marked session scratch, ``payloads`` proposed heavy files,
    # the rest copies; ``needs_count`` of them wait for Count sizes (each ``needs_count``), which may run again for them


# `GET /api/storage/free/items?plan=&view=&cursor=&limit=&version=`: one page. The pool, excluded and manual
# lists change only when a count publishes sizes (their version is the plan id and its revision); outcomes
# settle and can reorder. A moved version answers 409 `view_changed` and the client restarts from `cursor=0`.
# Other 409: `preview_outdated`; 400: `bad_view`.
class StorageFreeItemsResponse(TypedDict):
    """``GET /api/storage/free/items``: one page; send ``version`` back with the next ``cursor``."""

    plan: str
    view: Literal["pool", "excluded", "outcomes", "manual"]
    version: str
    total: int
    counts: Dict[str, int]  # by reason or outcome.
    next_cursor: Optional[int]
    items: List[StorageFreeEntry]


class StorageFreeItem(TypedDict):
    id: str
    name: str  # the task's title when it has one, else the folder name
    bytes: Optional[int]


class StorageFreeGroup(TypedDict):
    id: str  # one of ``storage_free.GROUPS``
    count: int
    inside_wait: int  # finished less than retention_days ago (the background would still wait)
    in_use: int  # live, pending, unknown or non-terminal: offered nowhere, named here
    unreadable: int  # no readable task record (or unreadable custody): shown, never freed
    bytes: Optional[int]
    bytes_complete: bool
    # The largest counted, at most LARGEST_ITEMS; while none of the group is counted, its first LARGEST_ITEMS by id
    # with ``bytes`` null: names to read, never a size ranking.
    items: List[StorageFreeItem]


class StorageFreeRun(TypedDict):
    groups: List[str]
    selected: int
    done: int
    removed: int
    removed_bytes: Optional[int]  # their counted size; null: none of them was counted (never zero)
    deleting: int  # moved aside, the maintenance child has not deleted them yet
    deleting_bytes: Optional[int]
    bytes_complete: bool  # every removed and deleting item was counted whole; false: the sums are at least this much
    stuck: int  # moved aside and survived the child's removal; retried at the child's next run
    kept: List[StorageFreeKept]
    failed: int  # the removal itself failed; not in ``kept``
    not_started: int  # stopped before it: untouched
    outcomes_ready: bool  # ``view=outcomes`` answers for this run
    free_before: Optional[int]
    free_after: Optional[int]
    stopped: bool
    error: Optional[str]
    # A run by hand (no ``groups``), in the live projection only: true when its choice holds a proposal, whose
    # ``bytes`` are logical where a copy's are counted, so the sums above may mix both; false for copies alone. Group
    # runs, the saved ``storage_free`` event and older servers carry none.
    includes_payloads: NotRequired[bool]


class StorageFreeStop(TypedDict):
    operation: str
    phase: Literal["listing", "measuring", "running"]
    state: Literal["requested", "stopped", "exit_unconfirmed"]


class StorageFree(TypedDict):
    state: Literal["idle", "listing", "ready", "measuring", "running", "done", "failed", "stopped"]
    plan: Optional[str]
    revision: int  # 0 until sized; a completed count advances the pool, excluded and manual pages together
    version: Optional[str]  # the version those pages answer with now (``plan.revision``); null: no plan
    # Stop addresses the active listing, count or run; null when idle. A whole-pool tool run keeps its listing's id.
    # An exact run starts in ``running``; paging starts no operation.
    operation: Optional[str]
    started_at: Optional[str]
    finished_at: Optional[str]
    done: int  # checked within the current listing stage, counted (measuring), or attempted (running)
    total: int  # 0 when the current listing stage has not established a total
    stage: NotRequired[Literal["work_folders", "copy_records", "working_copies", "other_folders", "names"]]
    stop: NotRequired[StorageFreeStop]  # addressed Stop request or its end, never a new operation's state
    groups: List[StorageFreeGroup]
    pool: Optional[StorageFreePool]  # the ordinary action's pool: null until a plan exists
    run: Optional[StorageFreeRun]
    error: Optional[str]  # why the listing failed (``failed``), or why the last count stopped (``ready``: the plan stands)


# There is no "select all" on the wire: the client sends each id; two forms answer `selection_conflict`.
class StorageFreeRequest(TypedDict):
    """``POST /api/storage/free``: the plan id the preview answered with and what to free of it:
    exact ``items`` of the ordinary pool, whole ``groups``, or the exact ``manual`` discards with
    ``accept_loss``; one form per request."""

    plan: str
    groups: NotRequired[List[str]]  # ids of ``storage_free.GROUPS``
    items: NotRequired[List[str]]  # ids of ``view=pool``; any bad id refuses the whole request
    manual: NotRequired[List[str]]  # ids of ``view=manual``, each one the owner chose; one not offered, unknown or outdated refuses the whole request
    # Send true only after the owner accepts losing the whole selected copy or scratch entry, including
    # contents not listed, or the exact files of a payload offer. Otherwise: ``loss_not_accepted``.
    accept_loss: NotRequired[bool]
    # ``manual`` only: the ``free.version`` the chosen rows were read under. Another one, or none for a copy whose
    # loss names a counted folder inside it, refuses ``view_changed``: read ``view=manual`` again and ask again.
    version: NotRequired[str]


class StorageFreeMeasureRequest(TypedDict):
    """``POST /api/storage/free/measure``: count the sizes of the ready plan with this id; it changes nothing else."""

    plan: str


class StorageFreeCancelRequest(TypedDict):
    """``POST /api/storage/free/cancel``: Stop the ``free.operation`` it names; none named stops whatever runs."""

    operation: NotRequired[str]  # an operation that has ended (or another one) is never signalled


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


def rank_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    """Order the ordinary rows once, before publishing a new revision. This is not the removal membership proof."""
    plan["pool_order"] = sorted((item for group in plan["groups"] for item in group["candidates"] if item.ordinary),
                                key=lambda item: (item.bytes is None, -(item.bytes or 0), item.key))
    return plan


def counted_plan(plan: Dict[str, Any], sizes: Dict, parts: Dict) -> Dict[str, Any]:
    """A fresh revision with the same ids and groups; published rows and their discard offers stay immutable."""
    def twin(item):
        sized = item.sized(*sizes.get(id(item), (None, 0)))
        if id(item) in parts:
            whole = {rel: sizes.get(id(part), (None, 1)) for rel, part in parts[id(item)]}
            sized.manual = {**item.manual, "nested": {rel: None if unread else size for rel, (size, unread) in whole.items()}}
        return sized

    return rank_plan({**plan, "revision": plan["revision"] + 1, "groups": [
        {**group, "candidates": [twin(item) for item in group["candidates"]],
         "excluded": [twin(item) if item.manual and item.layout != "payload" else item for item in group["excluded"]]}
        for group in plan["groups"]]})


def _excluded(plan: Dict[str, Any]) -> List[Any]:
    found = [(item.reason or "in_use", item) for group in plan["groups"] for item in group["excluded"]]
    found += [(ADVANCED, item) for group in plan["groups"] for item in group["candidates"] if not item.ordinary]
    return sorted(found, key=lambda pair: (pair[0], pair[1].key))


def _manual(plan: Dict[str, Any]) -> List[Any]:
    found = [item for group in plan["groups"] for item in group["excluded"] if item.manual]
    return sorted(found, key=lambda item: (item.bytes is None, -(item.bytes or 0), item.key))


def ordinary_ids(plan: Dict[str, Any]) -> set:
    return {item.key for group in plan["groups"] for item in group["candidates"] if item.ordinary}


def manual_ids(plan: Dict[str, Any]) -> set:
    return {item.key for item in _manual(plan)}


def version_of(plan: Dict[str, Any]) -> str:
    """The version of the plan's pool, excluded and manual pages, and of the loss a manual discard accepts."""
    return f"{plan['id']}.{plan.get('revision', 0)}"


def held_offer(offer: Dict[str, Any]) -> Dict[str, Any]:
    """A copy's discard offer as the plan holds it: its largest UNSAVED_LISTED files with their whole count and bytes,
    and every folder inside it (``nested``: the bytes it holds, None until Count sizes it whole)."""
    files = [(rel, size) for rel, size in offer["unsaved"] if rel not in offer["nested"]]
    return {**offer, "unsaved": files[:UNSAVED_LISTED], "unsaved_count": len(offer["unsaved"]),
            "unsaved_bytes": sum(size for _rel, size in files)}


def needs_count(manual: Dict[str, Any]) -> bool:
    return None in (manual.get("nested") or {}).values()


def loss(manual: Dict[str, Any]) -> Tuple[Optional[int], List[Tuple[str, Optional[int]]]]:
    """What a discard loses: its bytes (None while a folder inside waits for Count sizes) and its largest paths."""
    nested = manual.get("nested") or {}
    listed = sorted([*manual["unsaved"], *nested.items()], key=lambda pair: (pair[1] is not None, -(pair[1] or 0), pair[0]))
    return (None if needs_count(manual) else manual["unsaved_bytes"] + sum(nested.values())), listed[:UNSAVED_LISTED]


def _manual_summary(plan: Dict[str, Any]) -> Dict[str, Any]:
    """The by-hand pool fact. ``payloads`` names proposed heavy files and appears only when one exists, so a plan
    with no payload offer keeps the previous summary shape."""
    found = _manual(plan)
    summary = {"count": len(found), **_sized(found),
               "retained": sum(1 for item in found if item.manual.get("producer_retained"))}
    payloads = sum(1 for item in found if item.manual.get("payload_release"))
    if payloads:
        summary["payloads"] = payloads
    waiting = sum(1 for item in found if needs_count(item.manual))
    if waiting:
        summary["needs_count"] = waiting
    return summary


def _manual_entry(item: Any) -> StorageFreeEntry:
    offer = item.manual  # the plan holds the largest UNSAVED_LISTED files and every folder inside, with the whole count
    (total, listed), nested = loss(offer), offer.get("nested") or {}
    manual = {
        "not_proven_saved_count": offer["unsaved_count"], "not_proven_saved_bytes": total,
        "not_proven_saved": [{"path": rel, "bytes": size, **({"folder": True} if rel in nested else {})} for rel, size in listed],
        "omitted_count": max(0, offer["unsaved_count"] - UNSAVED_LISTED),
        "keeps_commits": bool(offer["keep_branch"]), **({"needs_count": True} if total is None else {}),
        **({"folder_count": len(nested)} if nested else {})}
    if offer.get("producer_retained"):
        manual.update(producer_retained=True, loss=str(offer.get("loss") or "producer-retained session scratch"),
                      paths=[str(path) for path in offer.get("paths") or ()])
    if offer.get("payload_release"):  # every file and every retained ref, whole: nothing goes unnamed
        manual.update({key: offer[key] for key in ("payload_release", "consequence", "files", "retained", "proposed_at",
                                                   "root_task_id") if key in offer})
    return {**entry(item, reason=item.reason), "manual": manual}


def pool(plan: Dict[str, Any]) -> StorageFreePool:
    items, kinds, excluded = plan["pool_order"], {}, {}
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


def group_view(group: Dict[str, Any]) -> StorageFreeGroup:
    candidates = group["candidates"]
    ranked = sorted((item for item in candidates if item.bytes is not None), key=lambda item: -item.bytes) or sorted(
        candidates, key=lambda item: item.key)  # none counted yet: names by id, never a size ranking
    ranked = ranked[:LARGEST_ITEMS]
    return {"id": group["id"], "count": len(candidates), "inside_wait": sum(1 for item in candidates if item.inside_wait),
            "in_use": group["in_use"], "unreadable": group["unreadable"], **_sized(candidates),  # type: ignore[typeddict-item]
            "items": [{"id": item.key, "name": item.name, "bytes": item.bytes} for item in ranked]}


def kept_view(run: Dict[str, Any]) -> List[StorageFreeKept]:
    causes: Dict[str, Dict[str, int]] = {}
    for item in run["items"]:
        category = run["kept_items"].get(item.key)
        if category:
            counts = causes.setdefault(category, {})
            code = item.cause or category
            counts[code] = counts.get(code, 0) + 1
    return [{"reason": reason, "count": count, **({"causes": [
        {"cause": code, "count": n} for code, n in sorted(causes[reason].items())]}
        if any(code != reason for code in causes.get(reason, {})) else {})}
        for reason, count in sorted(run["kept"].items()) if count]


def run_view(run: Dict[str, Any], settled: Any, free_after: Optional[int], *, say_payloads: bool = False) -> StorageFreeRun:
    """The result as it stands now (``FreeSpace._settled``). A size the run never counted stays unknown, never zero.
    SAY_PAYLOADS (the projection, never the saved event): a run by hand says whether its items hold a proposal."""
    removed, deleting, stuck = settled
    sizes, partial = run["sizes"], {item.key for item in run["items"] if item.unreadable}
    sized = any(size is not None for size in sizes.values())  # an uncounted run says no sum, an empty one's too
    reached = set(run["failed"]).union(removed, deleting, stuck)  # one set per reading: a poll may meet thousands

    def counted(keys: List[str]) -> Optional[int]:
        known = [sizes[key] for key in keys if sizes.get(key) is not None]
        return sum(known) if known or (sized and not keys) else None

    return {
        "groups": run["groups"], "selected": run["selected"], "done": run["done"],
        "removed": len(removed), "removed_bytes": counted(removed),
        "deleting": len(deleting), "deleting_bytes": counted(deleting),
        "bytes_complete": sized and all(sizes.get(key) is not None and key not in partial for key in [*removed, *deleting]),
        "stuck": len(stuck), "kept": kept_view(run), "failed": len(run["failed"]),
        "not_started": sum(1 for item in run["items"] if item.key not in run["kept_items"] and item.key not in reached),
        "outcomes_ready": True, "free_before": run["free_before"], "free_after": free_after,
        "stopped": run["stopped"], "error": run["error"],
        **({"includes_payloads": any(item.layout == "payload" for item in run["items"])}
           if say_payloads and not run["groups"] else {}),
    }


def _counted(size: Any, whole: Any) -> str:
    """A counted size in Main's words: one not counted is said so, never zero; a partial count is a floor."""
    if not isinstance(size, int) or isinstance(size, bool):
        return "size not counted"
    return ("" if whole is not False else "at least ") + f"{size / 1e9:.1f} GB"


def request_sentence(receipt: Dict[str, Any]) -> str:
    """One plain English sentence for Main about a request the mind made; the client renders it as a system row."""
    who = str(receipt.get("actor") or "the mind")
    stop = receipt.get("stop") if isinstance(receipt.get("stop"), dict) else {}
    unseen = "a cleanup command may still be running after Stop" if stop.get("state") == "exit_unconfirmed" else ""
    if receipt.get("refusal"):
        if unseen:
            return f"Free space ({who}): removal did not start; {unseen}."
        return f"Free space ({who}): not run, {str(receipt['refusal']).replace('_', ' ')}."
    outcome = receipt.get("outcome")
    if not isinstance(outcome, dict):
        preview = (receipt.get("preview") or {}).get("pool") or {}
        count = preview.get('count', 0)
        return (f"Free space ({who}): looked only; {count} {'item' if count == 1 else 'items'} could go"
                + (f", {_counted(preview.get('bytes'), preview.get('bytes_complete'))}" if count else "") + ".")
    kept = sum(int(row.get("count") or 0) for row in outcome.get("kept") or ())  # why: the Free tray's words
    whole = outcome.get("bytes_complete")
    parts = [f"removed {outcome['removed']} ({_counted(outcome.get('removed_bytes'), whole)})"] if outcome.get("removed") else []
    if outcome.get("deleting"):
        parts.append(f"moved {outcome['deleting']} aside ({_counted(outcome.get('deleting_bytes'), whole)}), queued for deletion")
    if outcome.get("stuck"):
        parts.append(f"moved {outcome['stuck']} aside but deletion stalled; maintenance will retry")
    if not parts:
        if outcome.get("failed") or outcome.get("error"):
            parts.append("no full removals confirmed; some files may have been deleted")
        else:
            parts.append("no removals confirmed" if unseen else "nothing removed")
    if outcome.get("stopped"):
        if outcome.get("not_started") == 0:
            parts.append("Stop interrupted an item")
        else:
            parts.append("Stop came before all selected items were processed" if unseen else
                         "run stopped before all selected items were processed")
    if unseen:  # the tray's own fact, after what was removed: never a clean stop
        parts.append(unseen)
    if outcome.get("error"):
        parts.append("run failed")
    if kept:
        parts.append(f"kept {kept}, Storage → Free says why")
    if outcome.get("failed"):
        parts.append(f"{outcome['failed']} failed")
    after = outcome.get("free_after")
    if isinstance(after, int):
        parts.append(f"free now {after / 1e9:.1f} GB")
    return f"Free space ({who}): " + "; ".join(parts) + "."


def outcomes(run: Optional[Dict[str, Any]], settled: Any) -> List[StorageFreeEntry]:
    """Every selected object's own result as it stands now, failures first."""
    if not run:
        return []
    removed, deleting, stuck = (set(part) for part in settled)
    failed, rows = set(run["failed"]), []
    for item in run["items"]:
        kept = run["kept_items"].get(item.key)
        outcome = ("failed" if item.key in failed else "stuck" if item.key in stuck else "kept" if kept
                   else "deleting" if item.key in deleting else "removed" if item.key in removed else "not_started")
        rows.append(entry(item, reason=kept, outcome=outcome))
    return sorted(rows, key=lambda row: (OUTCOME_ORDER.index(row["outcome"]), row["id"]))


def page(plan: Dict[str, Any], view: str, rows: Optional[List[StorageFreeEntry]], cursor: int, limit: int) -> StorageFreeItemsResponse:
    """One page of one view; ``rows`` are the run's outcomes for that view."""
    end = cursor + limit
    if view == "pool":
        ordinary = plan["pool_order"]
        return {"plan": plan["id"], "view": "pool", "version": version_of(plan), "total": len(ordinary),
                "counts": {}, "next_cursor": end if end < len(ordinary) else None,
                "items": [entry(item) for item in ordinary[cursor:end]]}
    counts: Dict[str, int] = {}
    if view == "manual":
        listed = [_manual_entry(item) for item in _manual(plan)]
    elif view == "excluded":
        listed = [entry(item, reason=reason) for reason, item in _excluded(plan)]
        for row in listed:
            counts[row["reason"]] = counts.get(row["reason"], 0) + 1
    else:
        listed = rows or []
        for row in listed:
            counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
    version = version_of(plan)
    if view == "outcomes":
        version = hashlib.sha256("\n".join(f"{row['id']}\0{row['outcome']}" for row in listed).encode()).hexdigest()[:16]
    return {"plan": plan["id"], "view": view, "version": version, "total": len(listed), "counts": counts,  # type: ignore[typeddict-item]
            "next_cursor": end if end < len(listed) else None, "items": listed[cursor:end]}
