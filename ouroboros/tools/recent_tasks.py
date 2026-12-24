"""Read-only access to recent task summaries for LLM-first context recovery."""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Dict, List

from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result, completed_local_read
from ouroboros.outcomes import normalize_outcome_axes, verification_ledger_view
from ouroboros.tool_capabilities import tool_result_limit
from ouroboros.task_carrier import execution_kind
from ouroboros.task_status import SETTLED_STATUSES, effective_task_result
from ouroboros.dialogue_provenance import (
    PRESENCE_OWN_WORK_SCOPE,
    presence_caller_binding,
    presence_effective_related,
    presence_provenance_from_task,
    presence_related_work,
)


_MAX_TASKS = 20
_PREVIEW_CHARS = 800
_ORIGIN_KEYS = ("provider", "conversation_id", "thread_id", "conversation_key", "source_event_id")
# A listing row names its task's contract; the whole contract is one get_task_result read away.
_CONTRACT_FACTS = ("task_type", "status", "source", "deadline_at")
_CONTRACT_TEXTS = ("objective", "expected_output", "constraints", "context")


def _coerce_limit(value: Any) -> int:
    try:
        limit = int(value)
    except (TypeError, ValueError):
        limit = 5
    return max(1, min(_MAX_TASKS, limit))


def _read_json(path: pathlib.Path) -> tuple[Dict[str, Any] | None, str]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not isinstance(data, dict):
        return None, f"expected JSON object, got {type(data).__name__}"
    return data, ""


def _preview(text: Any, chars: int = _PREVIEW_CHARS) -> str:
    value = str(text or "")
    if len(value) <= chars:
        return value
    return value[:chars] + f"\n... (truncated preview from {len(value)} chars)"


def _source_read(task_id: str, binding: str | None) -> str:
    scope = f", presence_scope='{PRESENCE_OWN_WORK_SCOPE}'" if binding is not None else ""
    return f"get_task_result(task_id='{task_id}', include_authority=True{scope})"


def _page_json(page: Dict[str, Any]) -> str:
    return json.dumps(page, ensure_ascii=False, separators=(",", ":"))


def _counted_axes(axes: Dict[str, Any]) -> Dict[str, Any]:
    """The outcome axes with each evidence list (of records) as its length; statuses and named lists stay whole."""
    return {name: ({key: len(value) if isinstance(value, list) and any(isinstance(v, dict) for v in value) else value
                    for key, value in axis.items()} if isinstance(axis, dict) else axis) for name, axis in axes.items()}


def _contract_facts(contract: Dict[str, Any], *, description: str) -> Dict[str, Any]:
    """A contract's short facts and text previews, the names of what the row leaves to the full read."""
    facts: Dict[str, Any] = {key: contract[key] for key in _CONTRACT_FACTS if contract.get(key) not in (None, "")}
    for key in _CONTRACT_TEXTS:
        value = contract.get(key)
        if isinstance(value, str) and value:
            facts[key] = {"same_as": "description"} if key == "objective" and value == description else _preview(value)
    omitted = sorted(key for key, value in contract.items()
                     if key not in facts and key != "schema_version" and value not in (None, "", [], {}))
    return {**facts, **({"omitted": omitted} if omitted else {})}


def _row_stub(row: Dict[str, Any], chars: int) -> Dict[str, Any]:
    """A row with a reader that alone exceeds the page: its identity, origin, size and that reader."""
    keep = ("task_id", "status", "presence_origin", "source_read")
    return {**{key: row[key] for key in keep if key in row},
            "description": _preview(row.get("description")), "omitted_chars": chars}


def _task_record(
    task_id: str,
    *,
    drive_root: pathlib.Path,
    include_results: bool,
    include_traces: bool,
    binding: str | None = None,
) -> tuple[Dict[str, Any] | None, Dict[str, str] | None]:
    from ouroboros.store import StoreError
    from ouroboros.task_store import read_document

    try:
        raw = read_document(drive_root, task_id)
    except StoreError as exc:
        return None, {"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"}
    if raw is None:
        return None, {"task_id": task_id, "error": "the row left the store during the read"}
    # The display read (task_status.effective_task_result): a listing builds no artifact view.
    data = effective_task_result(drive_root, raw, materialize_artifacts=False)
    withheld = False
    if binding is not None:
        # A scoped page lists this binding's row; a retry successor it redirects to is judged too.
        withheld = not presence_effective_related(binding, str(raw.get("task_id") or task_id), data,
                                                  drive_root=drive_root)
        data = raw if withheld else data
    result = str(data.get("result") or "")
    from ouroboros.cost_projection import cost_projection

    _cost = cost_projection(data)
    task_name = str(data.get("task_id") or task_id)
    description = str(data.get("description") or "")
    axes = normalize_outcome_axes(data)
    # A listing row carries facts and bounded previews beside the single-task read that holds the
    # whole record; a withheld row has no reader this binding may open, so it keeps its bodies.
    compact = not withheld
    record: Dict[str, Any] = {
        "task_id": task_name,
        "ts": str(data.get("ts") or ""),
        "status": str(data.get("status") or ""),
        "outcome_axes": _counted_axes(axes) if compact else axes,
        "description": _preview(description) if compact else description,
        # SSOT cost projection (C2/ABI-3): honest null (never a fabricated $0),
        # the honest name only, finality unfabricated.
        "accounted_upper_bound_usd": _cost["accounted_upper_bound_usd"],
        "cost_final": _cost["cost_final"],
        "total_rounds": data.get("total_rounds"),
        "result_preview": _preview(result),
    }
    if isinstance(data.get("execution_observation"), dict):
        record["execution_observation"] = dict(data["execution_observation"])
    if compact:
        record["source_read"] = _source_read(task_name, binding)
    if isinstance(data.get("task_contract"), dict):
        record["task_contract"] = (_contract_facts(data["task_contract"], description=description)
                                   if compact else data["task_contract"])
    if isinstance(data.get("artifact_bundle"), dict):
        bundle = data["artifact_bundle"]
        rows = [bundle.get(key) if isinstance(bundle.get(key), list) else [] for key in ("artifacts", "errors")]
        record["artifact_bundle"] = ({"status": bundle.get("status"), "recorded_artifacts": len(rows[0]),
                                      **({"errors": len(rows[1])} if rows[1] else {})} if compact else bundle)
    if isinstance(data.get("focus"), dict):
        from ouroboros.focus import compact_focus
        focus = compact_focus(data.get("focus"))
        if focus is not None:
            record["focus"] = focus
    if ledger := verification_ledger_view(data.get("verification_ledger")):
        record["verification_ledger"] = ledger  # dated beside the current artifact_bundle
    if include_results:
        record["result"] = result
    if include_traces:
        record["trace_summary"] = str(data.get("trace_summary") or "")
    if data.get("cancel_state"):
        record["cancel_state"] = str(data["cancel_state"])  # requested is not stopped
    origin = presence_provenance_from_task(data)
    if origin:
        # Which of the binding's conversations started it: the source room is a fact
        # for the reader, never a reply address or a public disclosure.
        record["presence_origin"] = {key: origin[key] for key in _ORIGIN_KEYS if origin.get(key)}
    if withheld:
        record["effective_result"] = "withheld: it continues in work not started from this binding"
    return record, None


def _queue_snapshot(drive_root: pathlib.Path) -> tuple[Dict[str, Any], bool]:
    """The persisted queue snapshot, and whether one exists that could not be read.

    Never written means nothing was ever queued; a written snapshot that cannot be
    read, or lists its rows in a shape this reader cannot walk, proves no absence.
    """
    from ouroboros.queue_observation import load_queue_document

    data = load_queue_document(drive_root)  # shared task values expanded, parsed once per publication
    if data.get("_snapshot_missing"):
        return {}, False
    if data.get("_snapshot_invalid") or any(not isinstance(data.get(key, []), list) for key in ("running", "pending")):
        return {}, True
    return data, False


def _owner_record(row: Dict[str, Any] | None, queued: Dict[str, Any]) -> Dict[str, Any]:
    """Whose work one task is: a readable result row's binding fact decides, else the queue's own task."""
    if row and (row.get("presence_binding_id") or row.get("presence_authority_recorded")):
        # A readable malformed/empty carrier (or a ceiling whose carrier was lost)
        # outranks a stale queue claim: the empty binding grants no scoped read.
        return {"metadata": {"presence_binding_authority": {"binding_id": row.get("presence_binding_id") or ""}},
                "delegation_role": row.get("delegation_role"), "parent_task_id": row.get("parent_task_id")}
    return queued


def _scoped_work(drive_root: pathlib.Path, binding: str, row: Dict[str, Any] | None, queued: Dict[str, Any]) -> bool:
    """Whether a scoped page lists one task: the typed facts decide, with no body read, except for one shape.

    A live row of exactly this binding naming no role and no parent may be a Continue admitted before its record kept
    its role, a root only by the validated admission its own body holds (``presence_related_work``), so that one row
    is read by key. A settled row with no role may also be an older Continue: the inventory reports that gap instead
    of decoding every past conversation's body merely to distinguish it.
    """
    if presence_related_work(binding, _owner_record(row, queued)):
        return True
    if (not row or row.get("presence_binding_id") != binding or row.get("delegation_role") or row.get("parent_task_id")
            or row.get("status") in SETTLED_STATUSES):
        return False
    from ouroboros.task_store import read_document

    return presence_related_work(binding, read_document(drive_root, row["task_id"]))


def _running_tasks(drive_root: pathlib.Path, binding: str | None = None) -> List[Dict[str, Any]]:
    from ouroboros.store import StoreError

    snapshot, _error = _queue_snapshot(drive_root)
    running = snapshot.get("running")
    if not isinstance(running, list):
        return []
    facts: Dict[str, Dict[str, Any]] = {}
    if binding is not None:
        from ouroboros.task_store import presence_task_rows

        try:
            facts = presence_task_rows(drive_root, (str(item.get("id") or item.get("task_id") or "")
                                                   for item in running if isinstance(item, dict)))
        except StoreError:
            pass  # no result row is readable: the queue rows decide, as on the scoped task list
    rows: List[Dict[str, Any]] = []
    for item in running:
        if not isinstance(item, dict):
            continue
        task = item.get("task") if isinstance(item.get("task"), dict) else {}
        task_id = str(item.get("id") or item.get("task_id") or "")
        try:
            if binding is not None and not _scoped_work(drive_root, binding, facts.get(task_id), task):
                continue  # a scoped page lists no foreign running work, whatever a stale queue row claims
        except StoreError:
            continue  # unread proves nothing here: the page's inventory says so as its gap
        if binding is None and execution_kind(task) == "presence":
            continue  # a correspondent's turn is its place's (live works says so), never the owner's running task
        rows.append({
            "task_id": task_id,
            "status": "running",
            "description": str(item.get("text") or item.get("description")
                               or task.get("description") or task.get("text") or ""),
            "ts": str(item.get("ts") or snapshot.get("ts") or ""),
        })
    return rows


def _presence_scope_inventory(
    drive_root: pathlib.Path, binding: str, exclude: str,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """This binding's own work (queue-only active rows first, then result rows newest first) and its read gap.

    The typed binding fact selects rows without a body read; a row without
    Presence provenance may be established only by the queue's own task metadata
    (a legacy pending promotion), and a row naming another binding stays out.
    Only a stored result row replaces a queue row; an unavailable store leaves the
    queued work listed. An unreadable queue snapshot is a gap too: its queued work
    cannot be listed, not absent.
    """
    from ouroboros.store import StoreError
    from ouroboros.task_store import presence_task_rows

    gap: Dict[str, Any] = {}
    snapshot, snapshot_unreadable = _queue_snapshot(drive_root)
    if snapshot_unreadable:
        gap["queue_snapshot"] = "unreadable"  # its queued work cannot be listed; that is not absence
    queued: Dict[str, tuple[str, Dict[str, Any]]] = {}
    for status in ("running", "pending"):
        for item in snapshot.get(status) or []:
            task = item.get("task") if isinstance(item, dict) and isinstance(item.get("task"), dict) else {}
            task_id = str(item.get("id") or task.get("id") or "") if isinstance(item, dict) else ""
            if task_id and task_id not in queued:
                queued[task_id] = (status, task)
    try:
        facts = presence_task_rows(drive_root, queued, binding=binding)
    except StoreError:
        facts = {}
        gap["result_root"] = "unreadable"  # queued rows remain; no result row could be read
    selected: List[Dict[str, Any]] = []
    for task_id, row in facts.items():
        if (task_id != exclude and row.get("presence_binding_id") == binding
                and not row.get("delegation_role") and not row.get("parent_task_id")
                and row.get("status") in SETTLED_STATUSES):
            gap["settled_kind_unclassified"] = gap.get("settled_kind_unclassified", 0) + 1
        try:
            if task_id != exclude and _scoped_work(drive_root, binding, row, queued.get(task_id, ("", {}))[1]):
                selected.append({"name": task_id, "write_seq": int(row["write_seq"] or 0),
                                 "updated_at": str(row["updated_at"] or "")})
        except StoreError:
            gap["result_root"] = "unreadable"  # this row's body could not be read: that is not absence
    queue_only = [
        {"queue_task_id": task_id, "status": status,
         "description": str(task.get("description") or task.get("text") or "")}
        for task_id, (status, task) in queued.items()
        if task_id not in facts and task_id != exclude and presence_related_work(binding, task)
    ]
    return queue_only + selected, gap


def _task_inventory(drive_root: pathlib.Path) -> List[Dict[str, Any]]:
    """Every stored row's paging identity, newest write first (``[]`` while the store is unavailable)."""
    from ouroboros.store import StoreError
    from ouroboros.task_store import inventory

    try:
        return inventory(drive_root)
    except StoreError:
        return []


def _recent_tasks_snapshot(
    inventory: List[Dict[str, Any]],
    *,
    include_results: bool,
    include_traces: bool,
    binding: str | None = None,
) -> str:
    query: Dict[str, Any] = {
        "include_results": bool(include_results),
        "include_traces": bool(include_traces),
    }
    if binding is not None:
        query["presence_binding"] = binding  # another binding or scope never continues this cursor
    payload = {
        "schema_version": 1,
        "query": query,
        "files": inventory,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@completed_local_read
def _handle_recent_tasks(
    ctx: ToolContext,
    limit: int = 5,
    offset: int = 0,
    snapshot: str = "",
    include_results: bool = False,
    include_traces: bool = False,
    presence_scope: str = "",
    **_kwargs: Any,
) -> str:
    """Return recent completed task summaries from the canonical task root."""
    from ouroboros.tool_access import canonical_data_root

    binding = None
    if str(presence_scope or "").strip():
        binding = presence_caller_binding(ctx)
        if str(presence_scope).strip() != PRESENCE_OWN_WORK_SCOPE or not binding:
            return json.dumps({"ok": False, "host_code": "TOOL_ARG_ERROR", "error": {
                "code": "PRESENCE_SCOPE_UNAVAILABLE",
                "message": "presence_scope=own_binding needs a Presence task with a binding id.",
            }}, ensure_ascii=False)
    page = recent_tasks_page(
        canonical_data_root(ctx), limit=limit, offset=offset, snapshot=snapshot,
        include_results=bool(include_results), include_traces=bool(include_traces),
        restricted=_restricted_actor(ctx), binding=binding,
        exclude=str(getattr(ctx, "task_id", "") or "") if binding is not None else "",
    )
    text = _page_json(page)
    if page.get("error"):
        # Snapshot refusal returns no page. Per-row unreadable_tasks/read_gap
        # disclosures still accompany a successfully returned partial page.
        return _publish_tool_result(ctx, ToolResult(
            status="unavailable", code="LEGACY_UNAVAILABLE", text=text))
    return text


def recent_tasks_page(
    drive_root: pathlib.Path,
    *,
    limit: Any = 5,
    offset: Any = 0,
    snapshot: str = "",
    include_results: bool = False,
    include_traces: bool = False,
    restricted: bool = False,
    binding: str | None = None,
    exclude: str = "",
) -> Dict[str, Any]:
    """One stable page; ``binding`` filters to that Presence binding's own work BEFORE paging."""
    task_limit = _coerce_limit(limit)
    try:
        skip = max(0, int(offset or 0))
    except (TypeError, ValueError):
        skip = 0
    requested_snapshot = str(snapshot or "").strip().lower()
    inventory: List[Dict[str, Any]] = []
    current_snapshot = ""
    stable = False
    read_gap: Dict[str, Any] = {}

    def _inventory() -> List[Dict[str, Any]]:
        if binding is None:
            return _task_inventory(drive_root)
        rows, gap = _presence_scope_inventory(drive_root, binding, exclude)
        read_gap.clear()
        read_gap.update(gap)
        return rows

    entries: List[tuple[str, Any]] = []  # one per consumed inventory slot, in page order
    for _attempt in range(2):
        entries = []
        before = _inventory()
        current_snapshot = _recent_tasks_snapshot(
            before,
            include_results=bool(include_results),
            include_traces=bool(include_traces),
            binding=binding,
        )
        selected = before[skip:skip + task_limit]
        for item in selected:
            if item.get("queue_task_id"):
                entries.append(("task", {
                    "task_id": str(item["queue_task_id"]), "status": str(item.get("status") or ""),
                    "description": str(item.get("description") or ""), "source": "queue_snapshot",
                }))
                continue
            record, error = _task_record(
                str(item["name"]),
                drive_root=drive_root,
                include_results=bool(include_results),
                include_traces=bool(include_traces),
                binding=binding,
            )
            if record is not None:
                if restricted:
                    # A restricted actor's page names no other work's focus (a
                    # confirmed place reads the running ones in live_roots).
                    record.pop("focus", None)
                entries.append(("task", record))
            else:
                entries.append(("unreadable", error))
        inventory = _inventory()
        stable = before == inventory
        if stable:
            break
    total = len(inventory)
    running = _running_tasks(drive_root, binding)

    def assemble(rows: List[tuple[str, Any]]) -> Dict[str, Any]:
        returned = len(rows)  # consumed inventory slots: unreadable rows count, ``next`` resumes after them
        remaining = max(0, total - skip - returned)
        return {
            "running": running,
            "tasks": [row for kind, row in rows if kind == "task"],
            "unreadable_tasks": [row for kind, row in rows if kind == "unreadable" and row is not None],
            "source": {"reader": "recent_tasks", "root": "canonical_task_results"},
            "total": total,
            "returned": returned,
            "offset": skip,
            "remaining": remaining,
            "snapshot": current_snapshot,
            "next": ({
                "limit": task_limit,
                "offset": skip + returned,
                "snapshot": current_snapshot,
                "include_results": bool(include_results),
                "include_traces": bool(include_traces),
                **({"presence_scope": PRESENCE_OWN_WORK_SCOPE} if binding is not None else {}),
            } if remaining else None),
            **({"read_gap": dict(read_gap)} if read_gap else {}),
            **({"presence_scope": {"scope": PRESENCE_OWN_WORK_SCOPE, "binding_id": binding}}
               if binding is not None else {}),
        }

    base = assemble(entries)
    bound = tool_result_limit("recent_tasks")

    def paged_chars(rows: List[tuple[str, Any]]) -> int:
        # What the cursor pages, as sent: the live-work header is outside it and stays whole.
        return len(_page_json({**assemble(rows), "running": [], "page_chars_bound": bound}))

    if stable and not include_results and not include_traces and paged_chars(entries) > bound:
        # The declared producer page (tool_capabilities.TOOL_RESULT_LIMITS) holds whole rows; the rest
        # is the next page. Explicit result/trace bodies are the caller's chosen size, and a row
        # without a reader (no source_read) is never shortened.
        fitted = entries
        while len(fitted) > 1 and paged_chars(fitted) > bound:
            fitted = fitted[:-1]
        row = fitted[0][1] if fitted and fitted[0][0] == "task" else {}
        if paged_chars(fitted) > bound and row.get("source_read"):
            fitted = [("task", _row_stub(row, len(_page_json(row))))]
        base = assemble(fitted)
        if paged_chars(fitted) <= bound:
            base["page_chars_bound"] = bound
    if not stable:
        return {
            **base,
            "tasks": [],
            "unreadable_tasks": [],
            "error": {
                "code": "RECENT_TASKS_SNAPSHOT_CHANGED_DURING_READ",
                "message": (
                    "Task results changed while the page was captured; no mixed page "
                    "was returned; restart with offset=0 and no snapshot."
                ),
            },
        }
    if requested_snapshot and requested_snapshot != current_snapshot:
        return {
            **base,
            "tasks": [],
            "unreadable_tasks": [],
            "error": {
                "code": "RECENT_TASKS_SNAPSHOT_CHANGED",
                "message": (
                    "Task results changed after the prior page; no mixed page was "
                    "returned; restart with offset=0 and no snapshot."
                ),
            },
        }
    return base


def _restricted_actor(ctx: ToolContext) -> bool:
    """Children and Presence actors hold no other work's retained focus or review source (``live_roots`` has its own rule)."""
    from ouroboros.tool_access_roots import scoped_read_actor

    return scoped_read_actor(ctx) in {"child", "place", "unverified_place"}


_FOCUS_REFUSAL = ("⚠️ TOOL_FORBIDDEN (retained focus source): restricted actors have no cross-focus "
                  "catalogue; focus/review source selectors are not available to them; a confirmed "
                  "place's own focus stays with its conversation")


def _focus_artifact_homes(target: pathlib.Path, roots, category: pathlib.Path):
    """Expected placements from the producer's layout and the addressed task component."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.headless import ARTIFACTS_DIR, HEADLESS_TASKS_DIR, TASK_DRIVES_DIR
    from ouroboros.task_results import validate_task_id

    depth = len(category.parts)
    offset = depth + 1 + len(ARTIFACTS_DIR.parts)  # the task id follows ARTIFACTS_DIR
    if len(target.parents) <= offset:
        return
    base, drive = target.parents[depth], target.parents[offset]
    try:
        task_id = validate_task_id(base.name)
    except ValueError:
        return
    for root in roots:
        yield task_artifact_dir_path(root, task_id) / category
        if drive.name:
            yield task_artifact_dir_path(root / TASK_DRIVES_DIR / drive.name, task_id) / category
        if drive.parent.name:
            yield task_artifact_dir_path(root / HEADLESS_TASKS_DIR / drive.parent.name / "data", task_id) / category


def retained_focus_path_refusal(ctx: ToolContext, target: pathlib.Path, *, data_roots=None,
                                artifact_base: pathlib.Path | None = None) -> str:
    """The catalogue's rule at the physical artifact placement, not on a similar name or digest."""
    from ouroboros.artifacts import LATE_REVIEW_PLACEMENT_PREFIX
    from ouroboros.confined_files import same_store_object
    from ouroboros.task_finalization import FOCUS_SOURCE_CATEGORY_DIR, FOCUS_SOURCE_NAME_PREFIX

    name = target.name.casefold()
    if not name.startswith((FOCUS_SOURCE_NAME_PREFIX, LATE_REVIEW_PLACEMENT_PREFIX)) or not _restricted_actor(ctx):
        return ""
    category = pathlib.Path(FOCUS_SOURCE_CATEGORY_DIR)
    if artifact_base is None:
        from ouroboros.tools.core_secret_paths import runtime_data_roots

        roots = runtime_data_roots(ctx) if data_roots is None else data_roots
        homes = _focus_artifact_homes(target, roots, category)
    else:
        homes = (artifact_base / category,)
    try:
        if any(same_store_object(target.parent, home, strict=True) for home in homes):
            return ("⚠️ TOOL_FORBIDDEN (retained late review): read the original source under its own scope"
                    if name.startswith(LATE_REVIEW_PLACEMENT_PREFIX) else _FOCUS_REFUSAL)
        return ""
    except OSError:
        return "⚠️ TOOL_FORBIDDEN (retained focus source): cannot verify the source directory identity"


def retained_focus_source_refusal(ctx: ToolContext, drive_root: Any, ref: Any) -> str:
    """Guard a retained source reference by the same original placement rule before dispatching its loader."""
    if not isinstance(ref, dict) or ref.get("kind") != "task_source" or ref.get("root") != "artifact_store":
        return ""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.confined_files import relative_parts

    parts = relative_parts(ref.get("path"))
    if not parts:
        return ""
    base = task_artifact_dir_path(drive_root, str(ref.get("task_id") or ""), create=False).resolve(strict=False)
    target = base.joinpath(*parts).resolve(strict=False)
    return retained_focus_path_refusal(ctx, target, artifact_base=base)


class RetainedFocusForbidden(Exception):
    """The source's role or identity check refused before its bytes were read."""


def read_scoped_actor_source(ctx: ToolContext, drive_root: Any, ref: dict) -> bytes:
    """Admit both the reference and the actual placement, including retained fallback."""
    from ouroboros.artifacts import read_actor_source_bytes

    if refusal := retained_focus_source_refusal(ctx, drive_root, ref):
        raise RetainedFocusForbidden(refusal)

    def admit_target(base: pathlib.Path, target: pathlib.Path) -> None:
        if refusal := retained_focus_path_refusal(ctx, target, artifact_base=base):
            raise RetainedFocusForbidden(refusal)

    return read_actor_source_bytes(drive_root, str(ref.get("task_id") or ""), ref, admit_target=admit_target)


@completed_local_read
def _handle_live_roots(ctx: ToolContext, limit: int = 20, offset: int = 0, snapshot: str = "", **_kwargs: Any) -> str:
    """Page the existing host live-root projection without scanning task results. A confirmed place reads it like any
    root: its start already lists these works."""
    from ouroboros.tool_access_roots import scoped_read_actor

    if scoped_read_actor(ctx) in {"child", "unverified_place"}:
        # ``ok: false`` is what the registry's result adapter reads as a typed
        # refusal; a bare ``error`` object would be recorded as a successful call.
        return json.dumps({"ok": False, "host_code": "TOOL_FORBIDDEN",
                           "error": {"code": "TOOL_FORBIDDEN", "message": "restricted actors have no live cross-focus catalogue"}},
                          ensure_ascii=False)
    from ouroboros.peer_roster import live_root_catalogue
    from ouroboros.tool_access import canonical_data_root
    page = live_root_catalogue(canonical_data_root(ctx), limit=limit, offset=offset, snapshot=snapshot)
    if page.get("error"):
        page = {"ok": False, "host_code": str(page["error"].get("code") or "LIVE_ROOTS_ERROR"), **page}
    return json.dumps(page, ensure_ascii=False, indent=2)


def get_tools() -> List[ToolEntry]:
    return [
        ToolEntry("recent_tasks", {
            "name": "recent_tasks",
            "description": (
                "Read recent task results from the canonical task root. Use when prior work, "
                "continuations, retries, or incomplete current context may matter. Rows are compact: "
                "previews, counts and each task's get_task_result address; a page holds the whole rows "
                "that fit its size and `next` continues it. The running list, rows without an address and "
                "include_results/include_traces pages are not shortened."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "Page size for completed tasks (1-20).",
                        "default": 5,
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Number of newer completed task files already consumed.",
                        "default": 0,
                    },
                    "snapshot": {
                        "type": "string",
                        "description": "Stable cursor returned by the preceding page.",
                        "default": "",
                    },
                    "include_results": {
                        "type": "boolean",
                        "description": "Include full result text instead of only result_preview.",
                        "default": False,
                    },
                    "include_traces": {
                        "type": "boolean",
                        "description": "Include each task's trace_summary.",
                        "default": False,
                    },
                    "presence_scope": {
                        "type": "string",
                        "enum": ["own_binding"],
                        "description": (
                            "Presence tasks only: list just the independent work started from this "
                            "Presence binding in any of its conversations and the owner's work begun by "
                            "answering one of its questions, pending and running included."
                        ),
                    },
                },
                "required": [],
            },
        }, _handle_recent_tasks),
        ToolEntry("live_roots", {
            "name": "live_roots",
            "description": "Read the full paginated host-listed live-root catalogue, grouped by project in the same projection used for exact-live messaging.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "default": 20, "description": "Page size (1-100)."},
                    "offset": {"type": "integer", "default": 0},
                    "snapshot": {"type": "string", "default": ""},
                },
                "required": [],
            },
        }, _handle_live_roots),
    ]
