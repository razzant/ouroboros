"""Task-tree coordination tools: tree_note / tree_read (the swarm blackboard + typed
child->parent beacons). Extracted from control.py for module size; storage lives in
``ouroboros.task_tree_ledger`` and is scoped by ``root_task_id`` (the whole task tree)."""

from __future__ import annotations

from typing import Any, Dict, List

from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result, completed_local_read


def tree_root_id(ctx: ToolContext) -> str:
    """Resolve the task-tree root (root_task_id), falling back to this task's own id (the
    root has no parent). Scopes the coordination ledger to the WHOLE swarm/tree."""
    md = getattr(ctx, "task_metadata", {})
    rid = str(md.get("root_task_id") or "").strip() if isinstance(md, dict) else ""
    return rid or str(getattr(ctx, "task_id", "") or "").strip()


def _tree_note(
    ctx: ToolContext,
    kind: str,
    text: str,
    needs_parent_attention: bool = False,
    payload: Dict[str, Any] | None = None,
) -> str:
    if isinstance(payload, dict) and str(payload.get("type") or "") == "child_result_disposition":
        if str(kind or "").strip().lower() != "decision":
            return (
                "⚠️ CHILD_RESULT_DISPOSITION_INVALID: child_result_disposition payloads "
                "require kind='decision'."
            )
        # The join ledger is the sole lineage/hash/write authority. Invalid tagged
        # payloads return here and are never downgraded into ordinary text notes.
        # A `children` array is the batch form: one call, one shared rationale,
        # expanded into the same per-child authoritative rows as the single form.
        if "children" in payload:
            from ouroboros.tools.join_ledger import _record_child_result_disposition_batch

            return _record_child_result_disposition_batch(ctx, payload, text)
        from ouroboros.tools.join_ledger import _record_child_result_disposition

        return _record_child_result_disposition(ctx, payload, text)

    from ouroboros.task_tree_ledger import tree_ledger_append

    md = getattr(ctx, "task_metadata", {})
    role = str(md.get("role") or md.get("subagent_role") or "") if isinstance(md, dict) else ""
    return tree_ledger_append(
        tree_root_id(ctx),
        kind,
        text,
        task_id=str(getattr(ctx, "task_id", "") or ""),
        role=role,
        needs_parent_attention=bool(needs_parent_attention),
        payload=payload if isinstance(payload, dict) else None,
    )


@completed_local_read
def _tree_read(
    ctx: ToolContext,
    limit: int = 40,
    offset: int = 0,
    snapshot: str = "",
) -> str:
    from ouroboros.task_tree_ledger import tree_ledger_page
    from ouroboros.tool_access import canonical_data_root

    rid = tree_root_id(ctx)
    if not rid:
        return "⚠️ TOOL_ARG_ERROR (tree_read): no task-tree scope."
    data_root = canonical_data_root(ctx)
    try:
        page = tree_ledger_page(rid, limit=limit, offset=offset, snapshot=snapshot, data_root=data_root)
    except OSError:
        return _publish_tool_result(ctx, ToolResult(
            status="error", code="TOOL_ERROR",
            text="⚠️ TOOL_ERROR (tree_read): the task-tree ledger could not be read. Retry tree_read.",
        ))
    if not page:
        return f"(task-tree coordination ledger [{rid}] is empty)"
    if page.startswith("TREE_READ_SNAPSHOT_CHANGED"):
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_REPORTED_FAILURE", text=page))
    return f"## Task-tree coordination ledger ({rid})\n\n{page}"


def get_tools() -> List[ToolEntry]:
    from ouroboros.task_tree_ledger import (
        CHILD_RESULT_DISPOSITIONS, DELEGATION_CONSTRAINT_DIRECTIVES, LEDGER_KINDS,
        _MAX_TEXT_CHARS,
    )

    # The schema is where the model learns WHEN to choose each value, so the
    # per-value consequence belongs here rather than in prose elsewhere. Read
    # from the validator's own frozenset, sorted so the enum order is stable
    # across worker processes (a frozenset's iteration order is not).
    # Keep the full per-value explanation once on payload.disposition and point
    # children[].disposition to it with the same validator-derived enum (Bug 4).
    disposition_enum = sorted(CHILD_RESULT_DISPOSITIONS)
    disposition_schema = {
        "type": "string",
        "enum": disposition_enum,
        "description": (
            "integrated = consumed by this answer (item closes); irrelevant = not needed "
            "here (the child result stays as evidence; item closes); deferred = STILL OWED: "
            "your terminal answer reads degraded/best_effort until you re-disposition this "
            "exact child_result_sha256. Integrated/irrelevant also let the host release the "
            "child's disposable scratch; until then it waits for your end, Continues included: "
            "while a step or sibling reads it by a path you passed (the host cannot see such "
            "paths), stay deferred or save what must outlive it."
        ),
    }
    batch_disposition_schema = {
        "type": "string",
        "enum": disposition_enum,
        "description": "Same enum and consequences as payload.disposition.",
    }

    return [
        ToolEntry("tree_note", {
            "name": "tree_note",
            "description": (
                "Post a coordination entry, a beacon to your parent, or a child-result decision to the "
                "SHARED task-tree ledger (the swarm "
                "blackboard, scoped to root_task_id — visible to the parent and all "
                "siblings/descendants of THIS task tree). Use it to publish the shared "
                "frame BEFORE fanning out interdependent children and to coordinate while "
                "they run. kind: contract|decision|fact|note (coordination) or "
                "milestone|partial_finding|blocker|question|interface_contract|review_requested|"
                "delegation_constraint (child->parent beacon). blocker/question/interface_contract/"
                "review_requested/delegation_constraint (or "
                "needs_parent_attention=true) surface an early return "
                "in the parent's wait. Domain-agnostic: 'contract' = code APIs OR "
                "presentation section-ownership OR a research claim schema — the seam for "
                "THIS task. Keep entries short; bulk detail belongs in artifacts."
            ),
            "parameters": {"type": "object", "required": ["kind", "text"], "properties": {
                "kind": {"type": "string", "enum": list(LEDGER_KINDS)},
                # The bound is enforced by the validator; sourcing maxLength from ITS
                # constant keeps the schema from becoming a false promise on drift.
                "text": {"type": "string", "maxLength": _MAX_TEXT_CHARS,
                         "description": f"Short coordination text (<={_MAX_TEXT_CHARS} chars)."},
                "needs_parent_attention": {"type": "boolean", "default": False, "description": "Force a parent early-wait return (implied by the five attention beacons listed above)."},
                "payload": {
                    "type": "object",
                    "description": (
                        (
                            'review_requested takes exactly evidence_ref and evidence_sha256. It records a non-blocking evidence '
                            'request. Only a parent-launched check enters accounting/dedup with that hash. delegation_constraint '
                            "requires payload. A direct child's result (integrate_subagent_patch records its own decision): "
                            'type=child_result_disposition, child_task_id, disposition and its exact evidence SHA-256, tree_note '
                            'text is the rationale. For many, use the same type and a children array of {child_task_id, '
                            'disposition, child_result_sha256}, one rationale and the same validation per child.'
                        )
                    ),
                    "properties": {
                        "type": {"type": "string", "enum": ["child_result_disposition"]},
                        "child_task_id": {"type": "string"},
                        "disposition": disposition_schema,
                        "child_result_sha256": {"type": "string"},
                        "children": {
                            "type": "array",
                            "description": "Batch child dispositions (see payload description).",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "child_task_id": {"type": "string"},
                                    "disposition": batch_disposition_schema,
                                    "child_result_sha256": {"type": "string"},
                                },
                                "required": [
                                    "child_task_id", "disposition", "child_result_sha256",
                                ],
                            },
                        },
                        "constraint_id": {"type": "string"},
                        "evidence_ref": {"type": "string"},
                        "evidence_sha256": {"type": "string"},
                        # require_lane is history, still read and releasable: no field of schedule_subagent picks a lane, so a new one
                        # could only hold every helper until it is released.
                        "directive": {"type": "string", "enum": [d for d in DELEGATION_CONSTRAINT_DIRECTIVES if d != "require_lane"]},
                        "scope": {},
                        "rationale": {"type": "string"},
                        "created_by": {"type": "string", "description": "Display label. The host records the emitting task."},
                    },
                },
            }},
        }, lambda ctx, kind, text, needs_parent_attention=False, payload=None: _tree_note(ctx, kind, text, needs_parent_attention, payload), timeout_sec=15),
        ToolEntry("tree_read", {
            "name": "tree_read",
            "description": (
                "Read the tail of the shared task-tree coordination ledger (newest last) — "
                "the shared frame, decisions, facts, and sibling beacons for THIS task tree."
            ),
            "parameters": {"type": "object", "properties": {
                "limit": {"type": "integer", "default": 40, "description": "Max entries (<=200)."},
                "offset": {
                    "type": "integer",
                    "default": 0,
                    "description": "Number of newer entries already consumed.",
                },
                "snapshot": {
                    "type": "string",
                    "default": "",
                    "description": "Stable cursor returned by the preceding page.",
                },
            }},
        }, lambda ctx, limit=40, offset=0, snapshot="": _tree_read(
            ctx, limit, offset, snapshot,
        ), timeout_sec=15),
    ]


__all__ = ["get_tools", "tree_root_id"]
