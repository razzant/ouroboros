"""Task contract normalization.

The contract is a durable, LLM-readable description of what this task is trying
to accomplish.  It is not a deterministic success oracle: code records the
declared goal, constraints, resources, and artifacts; LLM review/evaluation
interprets whether the objective was met.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from types import MappingProxyType
from hashlib import sha256
from typing import Any, Dict, Mapping, Optional, Tuple

from ouroboros.utils import json_dumps_utf8, truncate_within_limit


TOOL_NAME_ALIASES = MappingProxyType({
    "promote_chat_to_task": "start_task",
    "ensure_project_scope": "move_to_project",
    "steer_task": "tell_task",
})


def canonical_tool_name(name: str) -> str:
    """Resolve a saved name without registering a retired callable alias."""
    return TOOL_NAME_ALIASES.get(name, name)


def expand_disabled_tool_names(names: Iterable[str]) -> list[str]:
    """Retain saved restrictions and withhold their successors as well."""
    return list(dict.fromkeys(name for old in names for name in (old, canonical_tool_name(old))))


_BOOLEAN_RESOURCE_NAMES = frozenset({
    "web",
    "allow_web",
    "network",
    "allow_network",
    "internet",
    "external_network",
})


def normalize_allowed_resources(value: Any) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    out: Dict[str, Any] = {}
    for key, raw in value.items():
        name = str(key or "").strip()
        if not name:
            continue
        if isinstance(raw, bool):
            out[name] = raw
        elif isinstance(raw, (int, float)) and raw in (0, 1):
            out[name] = bool(raw)
        elif isinstance(raw, str):
            text = raw.strip().lower()
            if text in {"1", "true", "yes", "y", "on", "allowed", "allow", "enabled", "enable"}:
                out[name] = True
            elif text in {"0", "false", "no", "n", "off", "denied", "deny", "disabled", "disable", "blocked", "block", "forbidden"}:
                out[name] = False
            elif name in _BOOLEAN_RESOURCE_NAMES:
                out[name] = False
            else:
                out[name] = raw
        elif raw is not None:
            out[name] = raw
    return out


def normalize_disabled_tools(value: Any) -> list[str]:
    """A clean, de-duplicated list of tool names the task is NOT allowed to use.

    This is the declarative tool-policy surface a benchmark adapter (or any
    caller) uses to withhold specific capabilities — e.g. disabling the agent's
    own web-search/browser/VLM tools for a faithful run while leaving shell
    network egress (git/pip) intact. It is independent of ``allowed_resources``
    (which gates resource AXES like web/network), so it never triggers the
    web<->network cross-implication in the registry resource gate.
    """
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return []
    seen: list[str] = []
    for item in items:
        name = str(item or "").strip()
        if name and name not in seen:
            seen.append(name)
    return expand_disabled_tool_names(seen)


def normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "y", "on"}:
            return True
        if text in {"0", "false", "no", "n", "off", ""}:
            return False
    return bool(value)


def normalize_attachment_manifest(value: Any) -> list[Dict[str, Any]]:
    """Copy the additive complete attachment manifest into task authority.

    The staging owner already sanitizes labels and rejection reasons.  This
    normalizer keeps only the closed manifest vocabulary so a caller cannot use
    the frozen task contract as an arbitrary metadata bag.
    """

    if not isinstance(value, list):
        return []
    rows: list[Dict[str, Any]] = []
    allowed = (
        "ordinal", "status", "reason", "label", "root", "relpath",
        "abs_path", "mime", "is_image", "size", "sha256", "rule",
        "limit_bytes",  # the transport's cap beside media it never received (``chat_uploads.DELIVERY_FAILURES``)
        "path_only",  # an inherited file: read by path, never injected as pixels (artifacts.stage_task_attachments)
        "admitted_to",  # an opaque word for where the owner's Send let the file go (vision_media_recipient.admitted_to)
    )
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            continue
        row = {key: item[key] for key in allowed if key in item}
        try:
            row["ordinal"] = max(0, int(row.get("ordinal", index)))
        except (TypeError, ValueError):
            row["ordinal"] = index
        status = str(row.get("status") or "staged")
        row["status"] = status if status in {"staged", "rejected"} else "rejected"
        row["reason"] = str(row.get("reason") or "")
        row["label"] = str(row.get("label") or f"attachment {index + 1}")
        receipts = normalize_engine_import_receipts(item.get("engine_imports"), row)
        if receipts:  # additive: a row without receipts keeps its historical shape
            row["engine_imports"] = receipts
        if item.get("engine_import_unavailable") is True:
            row["engine_import_unavailable"] = True
        rows.append(row)
    return rows


def attachment_input_kind(row: Mapping[str, Any]) -> str:
    """Engine kind follows the host's staged manifest, never the selection string."""
    return "image" if row.get("is_image") is True else "file"


def normalize_engine_import_receipts(value: Any, row: Mapping[str, Any]) -> list[Dict[str, Any]]:
    """Recipient-bound document import receipts for exactly ROW's bytes and semantics.

    A receipt carries one observed engine import across tasks, including finished or gapped keys
    (``ouroboros.delegate_documents``): the store id, the saved key and exact request,
    the resource id when observed, and any non-ready state. Its request must
    declare ROW's bytes and the same kind,
    MIME and file name the row would declare; anything else is dropped, so a copied row
    never selects a resource admitted as other bytes or under another MIME or name. A managed
    import keeps its ``lifetime: "managed"`` (bound into the key: every replay resends it; any
    other value drops the receipt) and the task that owes its release (``owner_task_id``); a
    holder of the receipt only replays it and owes no release of its own. Ordered newest first,
    valid receipts select one state per recipient before the eight-receipt bound applies.
    A present but incomplete remote reference stays present: it is not a legacy receipt.
    """
    content = {"sizeBytes": row.get("size"), "sha256": f"sha256:{row.get('sha256')}"}
    semantics = {"kind": attachment_input_kind(row), "mime": row.get("mime"),
                 "name": str(row.get("relpath") or "").rsplit("/", 1)[-1]}
    receipts: Dict[tuple, Dict[str, Any]] = {}
    for item in value if isinstance(value, list) else []:
        request = item.get("request") if isinstance(item, Mapping) else None
        state = item.get("state", "ready") if isinstance(item, Mapping) else None
        if (isinstance(request, Mapping) and "purpose" not in request and request.get("content") == content
                and request.get("expectedStoreId") == item.get("store_id")
                and all(isinstance(item.get(name), str) and item[name] for name in ("store_id", "import_key"))
                and isinstance(state, str)
                and state in {"ready", "send_possible", "gap", "damaged", "cancelled", "conflict", "rejected", "released"}
                and ((isinstance(item.get("resource_id"), str) and item["resource_id"])
                     or ("resource_id" not in item and state != "ready"))
                and all(request.get(name) == expected for name, expected in semantics.items())
                and isinstance(request.get("source", ""), str) and request.get("lifetime", "managed") == "managed"):
            owner = item.get("owner_task_id")
            raw_ref = item.get("engine_ref")
            raw_ref = raw_ref if isinstance(raw_ref, Mapping) else {}
            # The remote recipient's wire vocabulary; staging roots are not part of its identity.
            ref = {name: raw_ref[name] for name in ("kind", "connection", "ssh_host", "engine_home", "store", "principal")
                   if isinstance(raw_ref.get(name), str) and raw_ref[name]}
            bound = "engine_ref" in item
            recipient = (item["store_id"], tuple(ref.items()) if bound else None)
            receipts.setdefault(recipient, {"store_id": item["store_id"], "import_key": item["import_key"],
                             **({"engine_ref": ref} if bound else {}),
                             **({"resource_id": item["resource_id"]} if item.get("resource_id") else {}),
                             **({"state": state} if state != "ready" else {}),
                             "request": {name: copy.deepcopy(request[name]) for name in
                                         ("expectedStoreId", "kind", "mime", "name", "source", "lifetime", "content")
                                         if name in request},
                             **({"owner_task_id": owner} if isinstance(owner, str) and owner else {})})
    return list(receipts.values())[:8]


def _opt_nonneg_int(value: Any) -> Any:
    """A non-negative int, or None when unset/blank (meaning 'use the config cap')."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


def _normalized_intent_note(value: Any) -> str:
    """Preserve the complete delegation intent in the durable authority.

    Cutting or flattening it here used to make
    the normalized contract and every descendant fingerprint certify a prefix
    as the parent's complete nesting/review constraint.
    """
    return str(value or "").strip()


_DEPTH_PROVENANCE_KEYS = (
    "requested_depth",
    "permitted_depth",
    "attempted_depth",
    "achieved_depth",
)


def normalize_depth_provenance(value: Any) -> Dict[str, Any]:
    """Normalize additive depth facts without inventing a requested depth."""
    if not isinstance(value, Mapping):
        return {}
    out: Dict[str, Any] = {}
    for key in _DEPTH_PROVENANCE_KEYS:
        if key in value:
            out[key] = _opt_nonneg_int(value.get(key))
    return out


def normalize_delegation_budget(value: Any) -> Dict[str, Any]:
    """The typed delegation-budget block — the SSOT for what delegation a task is
    licensed to do, so a parent's 'you may delegate / mutate / fan out further'
    intent propagates STRUCTURALLY to children instead of being lost in freeform
    objective prose (the cyber-racing failure). Enforcement of depth/active caps
    stays where it already is (config + scheduler); this block carries INTENT and
    the remaining budget the orchestrator decrements per generation. Absent input
    -> conservative defaults: a task may delegate and fan out, but mutation must be
    explicitly granted, and ``depth_remaining``/``max_children`` default to None
    (the configured caps apply)."""
    v = value if isinstance(value, Mapping) else {}
    depth_remaining = _opt_nonneg_int(v.get("depth_remaining"))
    budget = {
        "may_delegate": normalize_bool(v.get("may_delegate", True)),
        "may_mutate": normalize_bool(v.get("may_mutate", False)),
        "may_fan_out": normalize_bool(v.get("may_fan_out", True)),
        "depth_remaining": depth_remaining,
        "max_children": _opt_nonneg_int(v.get("max_children")),
        "intent_note": _normalized_intent_note(v.get("intent_note")),
    }
    if "depth_provenance" in v:
        # Only an explicitly authored projection enters the frozen contract.
        # Inferring one from a legacy depth_remaining field would rewrite old
        # work-order hashes during restart/recovery.
        budget["depth_provenance"] = normalize_depth_provenance(v.get("depth_provenance"))
    return budget


# ABI 7.0 (owner Q10=A): the legacy ``until_deadline`` policy alias and the
# never-consumed ``stall_rounds_threshold`` knob are REMOVED. An unknown
# policy (including the retired spelling) normalizes to "fixed".
VALID_IMPROVEMENT_POLICIES = ("fixed", "adaptive")


def _opt_pct(value: Any) -> Any:
    """A 0-100 percentage, or None when unset/blank (meaning 'use the config default')."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        return max(0, min(100, int(value)))
    except (TypeError, ValueError):
        return None


def _opt_cost_hard_stop_pct(value: Any) -> Any:
    """Like ``_opt_pct`` but never collapsing to 0 for the one percentage whose 0
    is an explicit bench contract (0 = NO in-task cost stop). A negative number,
    a non-numeric, or a ``0 < v < 1`` fraction (a likely fraction-vs-percent
    mix-up, e.g. 0.5 meaning "half") maps to None — no explicit percentage, the
    same as an absent one — not to 0. An explicit 0 / 0.0 / "0" is honored
    verbatim. The accepted-input contract is unchanged since v6.56.0; only the
    meaning of None changed (owner 2026-10-07): it is no longer a 50% stop."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num == 0:
        return 0
    if num < 1:
        return None  # negative, or a 0<v<1 fraction — do not silently disable the stop
    return max(0, min(100, int(num)))


def normalize_budget_profile(value: Any) -> Dict[str, Any]:
    """The typed pacing block of a task contract (v6.54.4). Lives INSIDE the
    contract (no new top-level gateway field); subagents inherit via the
    parent-contract spread. Absent input -> None fields, meaning the config
    defaults apply (finalization reserve = the grace window).

    ``improvement_policy`` (fixed | adaptive) and ``max_improvement_passes``
    belong to the automatic improvement loop, which no longer exists. They are
    still normalized and recorded for older callers; nothing is paced by them.

    ``cost_hard_stop_pct`` (v6.56.0, additive): an EXPLICIT experiment's
    in-task cost stop as a percentage of the budget remaining at task start.
    None -> no explicit percentage: an ordinary task has no early cost stop of
    the host's own (owner 2026-10-07, #1128 — formerly the historical 50%
    default); only the real limits refuse new calls once known spend reaches
    them, every model call at the root and group limits and paid calls at the
    global one, and a producer's allowance (a consciousness wake) still stops
    at its actual value. A positive value keeps the authored math
    (that share of the starting wallet, min the per-task cap minus a planning
    margin). 0 -> NO in-task cost stop at all (bench contract). The ceiling is
    resolved in ``task_pacing.resolve_cost_ceiling`` (typed; 0 and None map to
    ``disabled``, never a $0 ceiling). A MALFORMED value (negative /
    non-numeric / a ``0<v<1`` fraction) maps to None like an absent one, never
    to 0 (see ``_opt_cost_hard_stop_pct``).
    """
    v = value if isinstance(value, Mapping) else {}
    policy = str(v.get("improvement_policy") or "").strip().lower()
    return {
        "improvement_policy": policy if policy in VALID_IMPROVEMENT_POLICIES else "fixed",
        "max_improvement_passes": _opt_nonneg_int(v.get("max_improvement_passes")),
        "reserve_finalization_pct": _opt_pct(v.get("reserve_finalization_pct")),
        "cost_hard_stop_pct": _opt_cost_hard_stop_pct(v.get("cost_hard_stop_pct")),
    }


def _claim_text(value: Any) -> str:
    """Strip edges while preserving the complete claim and internal bytes."""
    return str(value or "").strip()


_ANSWER_PROTOCOLS = ("", "final_answer_line")


def normalize_answer_protocol(value: Any) -> str:
    """v6.60.0 — typed answer-protocol selector (owner quiz 16b, option C+B).

    ``"final_answer_line"``: the caller (a benchmark adapter, an exact-match
    consumer) declares that this task's deliverable is a machine-extractable
    ``FINAL ANSWER: <answer>`` line — the host injects the protocol instruction
    into the TASK context, and the marker nudges/pacing phrases activate.
    ``""`` (default): no marker protocol — ordinary chat/self tasks never see
    'FINAL ANSWER' instructions (the owner's aesthetic ask), while the LATCH and
    EXTRACTOR stay unconditional (harmless when no marker is ever produced, and
    they still capture a spontaneous one). Unknown values normalize to ""
    (fail-open to the no-protocol default, never to an instruction)."""
    text = str(value or "").strip().lower()
    return text if text in _ANSWER_PROTOCOLS else ""


def answer_protocol_active(ctx: Any) -> bool:
    """True when the running ctx's task contract declares
    ``answer_protocol="final_answer_line"``. The ONE gate every marker surface
    (context instruction, loop nudges, pacing phrases, UI chip semantics) reads,
    so the protocol can never half-apply. Accepts a ToolContext-like object
    (reads ``task_contract`` / ``task_metadata``) or a bare contract dict."""
    if isinstance(ctx, Mapping):
        return str(ctx.get("answer_protocol") or "").strip() == "final_answer_line"
    for source in (getattr(ctx, "task_contract", None), getattr(ctx, "task_metadata", None)):
        if isinstance(source, Mapping):
            contract = source.get("task_contract") if isinstance(source.get("task_contract"), Mapping) else source
            if str((contract or {}).get("answer_protocol") or "").strip() == "final_answer_line":
                return True
    return False


def review_answer_required(ctx: Any) -> bool:
    """True when the running ctx's task contract carries ``review_answer`` (owner, 8 Nov 2026): the whole final
    answer is a deliverable the task-review Required floor reviews even when no file was produced. Written by its
    admission caller (an API body, ``start_task(review_answer=true)``, a runner) and carried by Continue; a plain
    request in prose stays the mind's own call of review_change, never a host reading of words."""
    for source in (getattr(ctx, "task_contract", None), getattr(ctx, "task_metadata", None)):
        if isinstance(source, Mapping):
            contract = source.get("task_contract") if isinstance(source.get("task_contract"), Mapping) else source
            if normalize_bool((contract or {}).get("review_answer")):
                return True
    return False


def normalize_acceptance_claims(value: Any) -> list[Dict[str, str]]:
    """Normalize LLM-readable acceptance claims.

    These are advisory task-success claims, not a deterministic oracle.  The
    fields deliberately stay general (claim/surface/support/priority) so normal
    user tasks and benchmarks share one vocabulary.
    """
    items = value if isinstance(value, list) else []
    out: list[Dict[str, str]] = []
    seen: set[str] = set()
    for idx, item in enumerate(items, start=1):
        if isinstance(item, Mapping):
            claim = _claim_text(item.get("claim"))
            surface = _claim_text(item.get("surface"))
            support = _claim_text(item.get("support"))
            priority = str(item.get("priority") or "must").strip().lower() or "must"
            raw_id = str(item.get("id") or item.get("criterion_id") or f"claim_{idx}").strip()
        else:
            claim = _claim_text(item)
            surface = ""
            support = ""
            priority = "must"
            raw_id = f"claim_{idx}"
        if not claim:
            continue
        criterion_id = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in raw_id)[:80]
        if not criterion_id:
            criterion_id = f"claim_{idx}"
        base = criterion_id
        suffix = 2
        while criterion_id in seen:
            criterion_id = f"{base}_{suffix}"
            suffix += 1
        seen.add(criterion_id)
        if priority not in {"must", "should", "nice_to_have"}:
            priority = "must"
        out.append({
            "id": criterion_id,
            "claim": claim,
            "surface": surface,
            "support": support,
            "priority": priority,
        })
    return out


def effective_acceptance_claims(
    task: Mapping[str, Any] | None,
    closed_plan_wave: Mapping[str, Any] | None = None,
) -> tuple[list[Dict[str, str]], str]:
    """The claims that bind a task, with provenance — the ONE seam the
    acceptance-evidence builder and the child-contract builder both read (W2).

    Ingress-contract claims win (adapter/gateway/parent-authored — already in the
    built contract); the CLOSED plan wave's frozen claims apply ONLY when ingress
    is empty. PURE: no I/O and no contract mutation — the running task contract is
    never rebuilt mid-task; plan-selected claims live in the plan record (the latest
    revision's ``done_when``) or, for an earlier-schema task, in a closed wave read by
    ``plan_record.import_legacy_v2`` / the acceptance binder, and are resolved at READ time.
    Returns ``(claims, source)`` with source ``ingress_contract`` |
    ``plan_review`` | ``""`` (no claims anywhere)."""
    task = task if isinstance(task, Mapping) else {}
    contract = (
        task.get("task_contract")
        if isinstance(task.get("task_contract"), Mapping)
        else task
    )
    ingress = normalize_acceptance_claims(contract.get("acceptance_claims"))
    if ingress:
        return ingress, "ingress_contract"
    wave = closed_plan_wave if isinstance(closed_plan_wave, Mapping) else {}
    # v2 waves freeze the whole reviewed SPEC (claims inside it); a v1 wave carried
    # a bare ``acceptance_claims`` list — read as the legacy fallback.
    spec = wave.get("spec") if isinstance(wave.get("spec"), Mapping) else {}
    plan_claims = normalize_acceptance_claims(
        spec.get("acceptance_claims") if spec else wave.get("acceptance_claims")
    )
    if plan_claims:
        return plan_claims, "plan_review"
    return [], ""


def normalize_browser_origin(value: Any, *, origin_only: bool = False) -> str:
    """Canonical exact HTTP(S) origin; malformed or wildcard targets grant nothing."""
    import ipaddress
    from urllib.parse import urlsplit

    if not isinstance(value, str):
        return ""
    if any(character.isspace() or ord(character) < 32 for character in value.strip()):
        return ""
    try:
        parsed = urlsplit(value.strip())
        host = str(parsed.hostname or "").rstrip(".").lower()
        if parsed.scheme not in {"http", "https"} or not host or any(c in host for c in "*%\\"):
            return ""
        if parsed.username is not None or parsed.password is not None:
            return ""
        if origin_only and (parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
            return ""
        port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
        if not 0 < port < 65536:
            return ""
        host = f"[{ipaddress.ip_address(host).compressed}]" if ":" in host else host.encode("idna").decode("ascii")
        return f"{parsed.scheme}://{host}:{port}"
    except (ValueError, UnicodeError):
        return ""


def normalize_allowed_origins(value: Any) -> list[str]:
    """Normalize only explicit origins, preserving an empty declared subset."""
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(origin for item in value
                              if (origin := normalize_browser_origin(item, origin_only=True))))


def normalize_resource_policy(value: Any) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    out: Dict[str, Any] = {}
    protected = value.get("protected_artifacts")
    if isinstance(protected, list):
        records = []
        for item in protected:
            if not isinstance(item, Mapping):
                continue
            paths = item.get("paths")
            if isinstance(paths, (str, bytes)):
                normalized_paths = [str(paths)]
            elif isinstance(paths, list):
                normalized_paths = [str(path).strip() for path in paths if str(path).strip()]
            else:
                normalized_paths = []
            if not normalized_paths:
                continue
            record: Dict[str, Any] = {
                "id": str(item.get("id") or "").strip(),
                "role": str(item.get("role") or "black_box_reference").strip() or "black_box_reference",
                "paths": normalized_paths,
            }
            for key in ("allow", "deny"):
                raw = item.get(key)
                if isinstance(raw, (str, bytes)):
                    values = [str(raw).strip()]
                elif isinstance(raw, list):
                    values = [str(entry).strip() for entry in raw if str(entry).strip()]
                else:
                    values = []
                if values:
                    record[key] = values
            records.append(record)
        if records:
            out["protected_artifacts"] = records
    for key, raw in value.items():
        if key == "protected_artifacts":
            continue
        if key == "allowed_origins":
            out[key] = normalize_allowed_origins(raw)
            continue
        if raw is not None:
            out[str(key)] = raw
    return out


def normalize_input_sources(value: Any) -> str:
    """An explicit source selection is closed; malformed selections never become shared."""
    if not isinstance(value, str) or value not in {"shared", "declared"}:
        raise ValueError("input_sources must be shared or declared")
    return value


def task_input_sources(task: Mapping[str, Any]) -> str:
    """Read the persisted selection at every composition boundary; absence stays shared."""
    metadata = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    for source in (task.get("task_contract"), metadata.get("task_contract"), task, metadata):
        if isinstance(source, Mapping) and "input_sources" in source:
            return normalize_input_sources(source["input_sources"])
    return "shared"


def build_task_contract(task: Mapping[str, Any] | None) -> Dict[str, Any]:
    task = task or {}
    metadata = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    existing = task.get("task_contract") if isinstance(task.get("task_contract"), Mapping) else {}
    existing_meta = metadata.get("task_contract") if isinstance(metadata.get("task_contract"), Mapping) else {}
    merged = {**existing_meta, **existing}

    allowed_resources = normalize_allowed_resources(
        merged.get("allowed_resources")
        or metadata.get("allowed_resources")
        or task.get("allowed_resources")
        or {}
    )
    resource_policy = normalize_resource_policy(
        merged.get("resource_policy")
        or metadata.get("resource_policy")
        or task.get("resource_policy")
        or {}
    )
    objective = str(
        merged.get("objective")
        or task.get("objective")
        or task.get("description")
        or task.get("text")
        or ""
    ).strip()
    expected_output = str(
        merged.get("expected_output")
        or task.get("expected_output")
        or metadata.get("expected_output")
        or ""
    ).strip()
    constraints = str(
        merged.get("constraints")
        or task.get("constraints")
        or metadata.get("constraints")
        or ""
    ).strip()
    context_value = (
        merged.get("context")
        if merged.get("context") is not None
        else (task.get("context") if task.get("context") is not None else metadata.get("context") or "")
    )
    context = "" if context_value is None else str(context_value)
    deadline_at = str(
        merged.get("deadline_at")
        or task.get("deadline_at")
        or metadata.get("deadline_at")
        or ""
    ).strip()
    disabled_tools = normalize_disabled_tools(
        merged.get("disabled_tools")
        if merged.get("disabled_tools") is not None
        else (task.get("disabled_tools") or metadata.get("disabled_tools"))
    )
    normalized_workspace = merged.get("workspace") if isinstance(merged.get("workspace"), Mapping) else {}
    workspace_root = str(
        merged.get("workspace_root")
        or normalized_workspace.get("root")
        or task.get("workspace_root")
        or metadata.get("workspace_root")
        or ""
    ).strip()
    workspace_mode = str(
        merged.get("workspace_mode")
        or normalized_workspace.get("mode")
        or task.get("workspace_mode")
        or metadata.get("workspace_mode")
        or ""
    ).strip()
    task_type = str(merged.get("task_type") or task.get("type") or "task").strip() or "task"
    capability_ceiling = None
    if merged.get("capability_ceiling") is not None:
        from ouroboros.presence_authority import (
            presence_ceiling_from_payload,
            presence_ceiling_payload,
        )

        capability_ceiling = presence_ceiling_payload(
            presence_ceiling_from_payload(merged.get("capability_ceiling"))
        )

    acceptance_claims = normalize_acceptance_claims(
        merged.get("acceptance_claims")
        if merged.get("acceptance_claims") is not None
        else (merged.get("success_criteria") or task.get("acceptance_claims") or metadata.get("acceptance_claims"))
    )

    normalized_lineage = merged.get("lineage") if isinstance(merged.get("lineage"), Mapping) else {}
    contract = {
        "schema_version": 1,
        "status": str(merged.get("status") or "draft"),
        "source": str(merged.get("source") or "host_draft"),
        "task_type": task_type,
        "objective": objective,
        "expected_output": expected_output,
        "constraints": constraints,
        # Exact caller/parent authority.  This used to live only on the task row,
        # outside the contract rendered to the model and inherited by children.
        "context": context,
        # (W2) success_criteria is an INPUT ALIAS: it already feeds
        # normalize_acceptance_claims above when no claims were given, so once
        # acceptance_claims is populated the raw list is NOT double-persisted —
        # one concept, one carrier. Historical records keep their stored shape
        # untouched (no normalizer, v6.78 precedent); readers tolerate both
        # shapes (the eligibility probe checks both keys).
        "success_criteria": []
        if acceptance_claims
        else (
            list(merged.get("success_criteria") or [])
            if isinstance(merged.get("success_criteria"), list)
            else []
        ),
        "acceptance_claims": acceptance_claims,
        "allowed_resources": allowed_resources,
        "resource_policy": resource_policy,
        "disabled_tools": disabled_tools,
        "deadline_at": deadline_at,
        "context_requires_self_body_docs": normalize_bool(
            merged.get("context_requires_self_body_docs")
            if "context_requires_self_body_docs" in merged
            else task.get("context_requires_self_body_docs", metadata.get("context_requires_self_body_docs"))
        ),
        "attachment_manifest": normalize_attachment_manifest(
            merged.get("attachment_manifest")
            if merged.get("attachment_manifest") is not None
            else task.get("attachments")
        ),
        "workspace": {
            "root": workspace_root,
            "mode": workspace_mode,
        },
        "lineage": {
            "parent_task_id": str(task.get("parent_task_id") or metadata.get("parent_task_id") or normalized_lineage.get("parent_task_id") or ""),
            "root_task_id": str(task.get("root_task_id") or metadata.get("root_task_id") or normalized_lineage.get("root_task_id") or task.get("id") or ""),
            "session_id": str(task.get("session_id") or metadata.get("session_id") or normalized_lineage.get("session_id") or ""),
            "delegation_role": str(task.get("delegation_role") or metadata.get("delegation_role") or normalized_lineage.get("delegation_role") or "root"),
        },
        "delegation_budget": normalize_delegation_budget(
            merged.get("delegation_budget")
            if merged.get("delegation_budget") is not None
            else (task.get("delegation_budget") or metadata.get("delegation_budget"))
        ),
        "budget_profile": normalize_budget_profile(
            merged.get("budget_profile")
            if merged.get("budget_profile") is not None
            else (task.get("budget_profile") or metadata.get("budget_profile"))
        ),
        # v6.60.0 additive field: "" (no marker protocol, the default) |
        # "final_answer_line" (adapter-declared machine-extractable answer line).
        # Subagents inherit through the same metadata/task propagation as the rest
        # of the contract fields.
        "answer_protocol": normalize_answer_protocol(
            merged.get("answer_protocol")
            if merged.get("answer_protocol") is not None
            else (task.get("answer_protocol") or metadata.get("answer_protocol"))
        ),
    }
    # Additive only: ordinary contracts keep their exact historical shape/hashes.
    for source in (merged, task, metadata):
        if "input_sources" in source:
            contract["input_sources"] = normalize_input_sources(source["input_sources"])
            break
    if isinstance(merged.get("inherited_attachment_paths"), list):
        contract["inherited_attachment_paths"] = list(merged["inherited_attachment_paths"])
    if any(normalize_bool(source.get("review_answer")) for source in (merged, task, metadata)):
        contract["review_answer"] = True  # task review Required reviews the whole final answer (``review_answer_required``)
    # The task's own direct handbook answer, from its contract alone: a legacy top-level value is not copied in and means nothing.
    if isinstance(merged.get("context_requires_development"), bool):
        contract["context_requires_development"] = merged["context_requires_development"]
    attachment_ref = merged.get("attachment_manifest_ref", task.get("attachment_manifest_ref"))
    if attachment_ref is not None:
        if not isinstance(attachment_ref, Mapping):
            raise ValueError("attachment_manifest_ref must be a file reference")
        contract["attachment_manifest_ref"] = {
            key: copy.deepcopy(attachment_ref[key]) for key in
            ("kind", "root", "path", "size", "sha256", "read", "count") if key in attachment_ref
        }
    predecessor_authority = (
        merged.get("predecessor_authority")
        if isinstance(merged.get("predecessor_authority"), Mapping)
        else task.get("predecessor_authority")
        if isinstance(task.get("predecessor_authority"), Mapping)
        else metadata.get("predecessor_authority")
    )
    if isinstance(predecessor_authority, Mapping) and predecessor_authority:
        # The predecessor is additive authority, not prose to merge into the new
        # objective.  Preserve its materialized envelope so the ordinary parent
        # contract spread carries it through direct starts and nested work orders.
        # A legacy FAT body (pre-envelope: full result + nested contract chains)
        # is collapsed here to its bounded reference shape - the in-flight
        # migration point: rebuilding any contract sheds the recursion while
        # the durable task_results (the SSOT bodies) stay untouched.
        contract["predecessor_authority"] = _bounded_predecessor_authority(
            dict(predecessor_authority)
        )
    for key in ("notes", "review_notes"):
        if merged.get(key):
            contract[key] = merged.get(key)
    if capability_ceiling is not None:
        contract["capability_ceiling"] = capability_ceiling
    return contract


def _serialized_chars(value: Any) -> Tuple[str, int]:
    """A value's wire text and size - the SERIALIZED form is what rides.

    Strings are measured serialized too (control characters escape to many
    wire bytes: 15K of NULs serializes to 90K). A body too deep to serialize
    (a recursive legacy chain) is oversized by definition, never a crash.
    """
    if isinstance(value, str):
        try:
            return value, len(json_dumps_utf8(value, ensure_ascii=False)) - 2
        except (TypeError, ValueError, RecursionError):
            return value, len(value)
    try:
        text = json_dumps_utf8(value, ensure_ascii=False, sort_keys=True, default=str)
    except RecursionError:
        return "<authority body too deep to serialize>", 2 ** 31
    except (TypeError, ValueError):
        text = repr(value)
    return text, len(text)


def bounded_continuation_envelope(
    mapping: Dict[str, Any], *, digest_semantics: str,
    source_ref: Optional[Dict[str, Any]] = None, salvage: bool = False,
    extra: Optional[Dict[str, Any]] = None, reserve_source: bool = False,
) -> Dict[str, Any]:
    """The ONE bounded-envelope producer (startup binding and legacy collapse).

    Every compact terminal fact inherits by copy - fields this reader predates
    included - so authority cannot silently vanish. Only the growth carriers
    are bounded structurally: the nested ``task_contract`` inherits its
    operative core minus ``predecessor_authority`` (the recursion), and any
    field whose body outgrows the tool-result budget rides as a typed preview,
    measured on its SERIALIZED form - lists, dicts and escape-heavy strings
    all count, previews shrink until they fit the wire. Core contract strings
    stay strings under disclosed truncation. Row fields colliding with
    envelope metadata names ride BOUNDED under ``shadowed_authority_fields``
    instead of being clobbered; a malformed non-mapping ``task_contract``
    rides as a bounded plain field rather than vanishing. The digest names
    when it was observed; the durable task_results body stays the SSOT.
    """
    from ouroboros.tool_capabilities import DEFAULT_TOOL_RESULT_LIMIT

    limit = DEFAULT_TOOL_RESULT_LIMIT

    def _fit(raw: str) -> str:
        # Every cut is taken from the ORIGINAL text, so the omission marker
        # always discloses the true original length; the allowance shrinks
        # proportionally to the observed escape factor (a 1-char overshoot
        # costs 1 char, a 6x-escaping body converges near limit/6).
        allowed = limit
        preview = truncate_within_limit(raw, limit=allowed)
        while allowed > 100:
            over = _serialized_chars(preview)[1] - limit
            if over <= 0:
                break
            allowed = max(100, min(allowed - 1, allowed * limit // (limit + over)))
            preview = truncate_within_limit(raw, limit=allowed)
        return preview

    def _bounded(key: str, value: Any, *, field: str, force_pointer: bool = False) -> Any:
        text, chars = _serialized_chars(value)
        if not force_pointer and chars <= limit:
            return copy.deepcopy(value)
        entry: Dict[str, Any] = {
            "kind": "unreviewed_host_salvage" if force_pointer else "bounded_field_preview",
            "preview": _fit(text),
            "full_chars": chars,
        }
        if source_ref:
            entry["source_ref"] = {**copy.deepcopy(source_ref), "field": field}
        return entry

    digest_note = digest_semantics
    try:
        serialized = json_dumps_utf8(mapping, ensure_ascii=False, sort_keys=True, default=str)
    except RecursionError:
        # No identity can be computed over a body too deep to serialize -
        # disclose that instead of presenting a placeholder digest as exact.
        serialized = ""
        digest_note = f"{digest_semantics}_unserializable"
    except (TypeError, ValueError):
        serialized = repr(mapping)
    raw_contract = mapping.get("task_contract")
    contract = raw_contract if isinstance(raw_contract, Mapping) else {}
    reserved = {"kind", "authority_sha256", "authority_chars", "digest_semantics",
                "previous_task_id", "collapsed_from", "shadowed_authority_fields"}
    if reserve_source:
        # The startup binding writes the pull pointer under ``source`` LAST; a
        # projected row field with that name must shadow, not clobber or vanish.
        reserved.add("source")
    envelope: Dict[str, Any] = {}
    shadowed: Dict[str, Any] = {}
    for key, value in mapping.items():
        if key == "task_contract" and isinstance(raw_contract, Mapping):
            continue
        if key in reserved:
            shadowed[key] = _bounded(key, value, field=f"authority.{key}")
            continue
        envelope[key] = _bounded(
            key, value, field=f"authority.{key}",
            force_pointer=salvage and key == "result",
        )
    core: Dict[str, Any] = {}
    for key, value in contract.items():
        if key == "predecessor_authority":
            continue
        if isinstance(value, str):
            _text, chars = _serialized_chars(value)
            core[key] = _fit(value) if chars > limit else value
            continue
        core[key] = _bounded(key, value, field=f"authority.task_contract.{key}")
    if core:
        envelope["task_contract"] = core
    if shadowed:
        envelope["shadowed_authority_fields"] = shadowed
    envelope.update({
        "kind": "bounded_continuation_envelope",
        "authority_sha256": sha256(serialized.encode("utf-8")).hexdigest() if serialized else "",
        "authority_chars": len(serialized),
        "digest_semantics": digest_note,
        **(extra or {}),
    })
    return envelope

def _bounded_predecessor_authority(mapping: Dict[str, Any]) -> Dict[str, Any]:
    """Collapse a legacy full-body predecessor on a growth carrier.

    A body free of both carriers - no nested recursion, every field within
    the tool-result budget on its serialized form - passes through
    byte-identical: exact strings are authority. Otherwise the shared
    envelope producer rewrites it once, and the minted envelope passes
    rebuilds untouched.
    """
    if str(mapping.get("kind") or "") == "bounded_continuation_envelope":
        return copy.deepcopy(mapping)
    from ouroboros.tool_capabilities import DEFAULT_TOOL_RESULT_LIMIT

    raw_contract = mapping.get("task_contract")
    contract = raw_contract if isinstance(raw_contract, Mapping) else {}
    oversized = (
        any(_serialized_chars(v)[1] > DEFAULT_TOOL_RESULT_LIMIT
            for k, v in mapping.items()
            if k != "task_contract" or not isinstance(raw_contract, Mapping))
        or any(k != "predecessor_authority"
               and _serialized_chars(v)[1] > DEFAULT_TOOL_RESULT_LIMIT
               for k, v in contract.items())
    )
    if "predecessor_authority" not in contract and not oversized:
        return copy.deepcopy(mapping)
    source = mapping.get("source") if isinstance(mapping.get("source"), Mapping) else {}
    # The chain cursor names the hop BEFORE this body's subject - the same rule
    # the startup binding mints - never the subject's own id (a self-loop).
    nested = contract.get("predecessor_authority") if isinstance(contract.get("predecessor_authority"), Mapping) else {}
    nested_source = nested.get("source") if isinstance(nested.get("source"), Mapping) else {}
    return bounded_continuation_envelope(
        mapping,
        digest_semantics="observed_at_collapse",
        source_ref=dict(source) or None,
        extra={
            "collapsed_from": "legacy_full_body",
            "previous_task_id": str(
                nested.get("task_id") or nested.get("previous_task_id")
                or nested_source.get("task_id") or ""
            ),
        },
    )

def attach_task_contract(task: Dict[str, Any]) -> Dict[str, Any]:
    contract = build_task_contract(task)
    task["task_contract"] = contract
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    metadata["task_contract"] = contract
    task["metadata"] = metadata
    return task


__all__ = ["answer_protocol_active", "attach_task_contract", "build_task_contract", "effective_acceptance_claims", "normalize_acceptance_claims", "normalize_allowed_resources", "normalize_allowed_origins", "normalize_browser_origin", "normalize_answer_protocol", "normalize_attachment_manifest", "normalize_bool", "normalize_budget_profile", "normalize_delegation_budget", "normalize_depth_provenance", "normalize_disabled_tools", "normalize_engine_import_receipts", "normalize_input_sources", "normalize_resource_policy", "review_answer_required", "task_input_sources"]
