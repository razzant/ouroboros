"""Shared helpers for the review stack (advisory, triad, scope reviews).

Keeps tool-runtime imports out to avoid circular dependencies. The pure result
vocabulary preserves preflight failures; ``release_sync`` re-exports version sync.
"""

from __future__ import annotations

from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

import copy
import logging
import os
import pathlib
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from ouroboros.tools.release_sync import check_worktree_version_sync  # noqa: F401 - moved to its version-sync home; compatibility re-export
from ouroboros.tools.review_checklist import (  # noqa: F401 -- intentional public re-exports (the checklist leaf)
    BODY_CHECKLIST_SECTION,
    CHECKLIST_LAYERS,
    CHECKLIST_RELATIVE_PATH,
    CORE_CHECKLIST_SECTION,
    checklist_fingerprint,
    load_checklist_layers,
    load_checklist_section,
)
from ouroboros.utils import truncate_review_artifact as _truncate_review_artifact, utc_now_iso

if TYPE_CHECKING:
    # Avoid runtime registry import; this module stays tool-module independent.
    from ouroboros.tools.registry import ToolContext  # noqa: F401

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Shared review prompt budget. estimate_tokens under-counts real tokens, so the
# non-blocking skip gate leaves headroom for default 1M-context reviewer models.
REVIEW_PROMPT_TOKEN_BUDGET = 920_000


def cyber_review_authority() -> bool:
    """True only in Cyber Pro, where reviews inform and the duties to ask and read first do not bind."""
    from ouroboros.config import get_runtime_mode
    from ouroboros.runtime_mode_policy import runtime_mode_at_least

    return runtime_mode_at_least(get_runtime_mode(), "cyber_pro")

# Tokenizer-density calibration shared by every review surface (triad, scope, plan,
# deep self-review). estimate_tokens (chars/4) tracks GPT-style tokenizers, but a
# real Claude scope pack estimated at 739,508 tokens measured 1,166,914 REAL tokens
# (1.58x) and drew a deterministic 400 "prompt is too long". The density is no longer
# a hand-set family constant: it is MEASURED per model at the physical send boundary
# and stored as timestamped raw witnesses in capability_evidence. It sizes the
# PROMPT, never the reviewer model or a window floor (BIBLE P3).


# The cold-start density probe (``capability_evidence.cold_start_density_probe``)
# measures the exact model's tokenizer on a bounded slice of the triad packet
# it would otherwise refuse or degrade for size (the rung lives in
# ``review_admission.density_probe_before_size_refusal``).
DENSITY_PROBE_SAMPLE_CHARS = 80_000


def review_token_density(model_id: str, window: int, *, binding: Optional[dict] = None,
                         drive_root: Any = None) -> tuple[float, str]:
    """Read the governing density from the same tokenizer binding as the sizing window."""
    from ouroboros.capability_evidence import canonical_evidence_root, resolve_review_token_density
    from ouroboros.reviewer_window import reviewer_tokenizer

    return resolve_review_token_density(
        drive_root if drive_root is not None else canonical_evidence_root(), model_id,
        tokenizer=reviewer_tokenizer(model_id, window, **(binding or {}))[0],
    )


def calibrated_input_token_limit(
    model_id: str,
    *,
    context_window: int,
    output_reserve: int,
    tokenizer_margin: int,
    budget_cap: int = REVIEW_PROMPT_TOKEN_BUDGET,
    drive_root: Any = None,
    binding: Optional[dict] = None,
    density: Optional[float] = None,
) -> int:
    """Density-calibrated estimated-token INPUT cap inside ``context_window``.

    The STRICTEST of three bounds, so it never exceeds what the historical shape
    allowed: the prompt-size SSOT (``budget_cap``), the density form
    ``(window − output_reserve) / density``, and the historical absolute-margin form
    ``window − output_reserve − tokenizer_margin``. The review reducer uses the
    densest fresh witness of the seat's tokenizer route with its safety factor
    (it may undercut the cold 1.65 floor), else the floor; the
    absolute-margin form remains an independent upper bound. A caller reporting
    density can pass the value it read via ``review_token_density`` for this seat."""
    if context_window <= 0:
        # Unknown provider capacity leaves the caller's existing input budget
        # intact. Zero is absence of evidence, not a zero-token provider limit.
        return int(budget_cap)
    from ouroboros.reviewer_window import reviewer_input_limit

    if density is None:
        density, _ = review_token_density(model_id, context_window, binding=binding, drive_root=drive_root)
    usable = reviewer_input_limit(context_window, output_reserve)
    return min(
        budget_cap,
        int(usable / max(1.0, density)),
        usable - tokenizer_margin,
    )


def review_drive_root(ctx: Any) -> pathlib.Path:
    """Resolve the drive root for review surfaces (ctx → DATA_DIR → ../data)."""
    if ctx is not None:
        try:
            return pathlib.Path(ctx.drive_root)
        except Exception:
            pass
    try:
        from ouroboros.config import DATA_DIR

        return pathlib.Path(DATA_DIR)
    except Exception:
        return pathlib.Path("../data").resolve(strict=False)


def emit_review_event(ctx: Any, event: dict) -> None:
    """Emit a review event through event_queue with pending_events fallback."""
    try:
        payload = {"ts": utc_now_iso(), **dict(event or {})}
        eq = getattr(ctx, "event_queue", None)
        if eq is not None:
            try:
                eq.put_nowait(payload)
                return
            except Exception:
                pass
        pending = getattr(ctx, "pending_events", None)
        if pending is not None:
            pending.append(payload)
    except Exception:
        logger.debug("emit_review_event failed (non-critical)", exc_info=True)


def _publish_server_usage(ctx: Any, event: dict) -> bool:
    """Hand a queue-less SERVER carrier's usage row to the attached server bus when it is emitted.

    Only a carrier declaring ``server_usage_bus`` (the Skills-page and install review contexts) with no
    task queue takes this path; the supervisor's ordinary ``llm_usage`` handler then writes and streams
    the row. Its wave may outlive the request, so nothing waits to drain it. A missing inner ``chat_id``
    takes the carrier's own address (0, the panel; never Main). Best effort like every telemetry row:
    without an attached bus (another process, shutdown) the row stays undelivered on ``pending_events``
    and the ledger alone keeps the money.
    """
    if getattr(ctx, "event_queue", None) is not None or not getattr(ctx, "server_usage_bus", False):
        return False
    try:
        from supervisor.workers import get_event_q

        bus = get_event_q(create=False)  # the established bus only, never a child-local one nobody drains
        payload = {"ts": utc_now_iso(), **dict(event)}
        if payload.get("chat_id") is None:
            payload["chat_id"] = int(getattr(ctx, "current_chat_id", 0) or 0)
        bus.put(payload)
        return True
    except Exception:
        logger.debug("review usage kept on pending_events: no attached server bus", exc_info=True)
        return False


def emit_review_usage(
    ctx: Any,
    *,
    model: str,
    usage: dict | None,
    source: str,
    provider: str = "",
    cost_usd: float | None = None,
    session_id: str = "",
    prompt_chars: int = 0,
    extra: dict | None = None,
) -> None:
    """Emit a normalized llm_usage event for every review surface.

    #1578: each token counter is the reported value, a reported 0, or null; an
    agent session that disclosed none stays unknown, never zero. A session's
    ``claudexor`` receipt (run, requested/delegated route, observed attempt) rides
    the row; an extraction call reports its own usage, never the session's.
    """
    try:
        from ouroboros.event_usage import event_token_counts
        from ouroboros.delegate_custody_usage import disclosed_input_split
        from ouroboros.pricing import infer_api_key_type, infer_model_category

        usage_data = dict(usage or {})
        split = disclosed_input_split(usage_data.get("input_token_usage"))
        session = isinstance(usage_data.get("claudexor"), dict) and usage_data["claudexor"].get("run_id")
        prompt_cache_ttl = str(usage_data.get("prompt_cache_ttl") or "")
        ledger_attempt_ids = [str(value) for value in (usage_data.get("ledger_attempt_ids") or []) if value]
        # A requested seat/model label is not evidence of the provider that answered it.
        # Keep the blank attribution of receipts that explicitly have no observed model.
        unknown_model = "resolved_model" in usage_data and usage_data["resolved_model"] is None
        routed_provider = str(provider or usage_data.get("provider") or "").strip() or ("" if unknown_model else "unknown")
        api_key_type = infer_api_key_type(model, routed_provider)
        if unknown_model and api_key_type != routed_provider.strip().lower():
            api_key_type = ""
        cost = cost_usd if cost_usd is not None else usage_data.get("cost", usage_data.get("total_cost"))
        # Task-tree attribution from the bound usage scope (the supervisor
        # additionally backfills delegation/lane fields from RUNNING).
        root_task_id = parent_task_id = ""
        attribution = {}
        try:
            from ouroboros._usage_rows import REVIEW_ATTRIBUTION_KEYS
            from ouroboros.usage_accounting import current_usage_scope

            scope = current_usage_scope()
            if scope is not None:
                root_task_id = str(scope.root_task_id or "")
                parent_task_id = str(scope.parent_task_id or "")
                # The same reviewer attribution the ledger row carries, so a
                # single row per physical send is still traceable to its slot.
                attribution = {
                    key: str(getattr(scope, key, "") or "") for key in REVIEW_ATTRIBUTION_KEYS
                }
        except Exception:
            pass
        event = {
            "type": "llm_usage",
            "task_id": getattr(ctx, "task_id", "") or "",
            "ts": utc_now_iso(),  # when the review's call was accounted: the supervisor dates progress by it
            "root_task_id": root_task_id,
            "parent_task_id": parent_task_id,
            "model": "" if session and split is not None else model,
            "api_key_type": api_key_type,
            "model_category": infer_model_category(model),
            "usage": {
                **event_token_counts(usage_data),
                **({"input_token_usage": split} if split is not None else {}),
                "prompt_cache_ttl": prompt_cache_ttl,
                "cost": cost,
                "cost_known": cost is not None,
                **{key: usage_data[key] for key in ("cost_estimated", "cost_final", "cost_invalid") if key in usage_data},
                "ledger_attempt_ids": ledger_attempt_ids,
                **{key: copy.deepcopy(usage_data[key]) for key in ("claudexor", "effort", "effort_resolution",
                                                                   "request_wire") if isinstance(usage_data.get(key), dict)},
            },
            "provider": routed_provider,
            "source": source,
            "category": "review",
            "accounting_authority": "physical_attempt_ledger",
            "ledger_attempt_ids": ledger_attempt_ids,
            **{key: value for key, value in attribution.items() if value},
        }
        if session_id or usage_data.get("session_id"):
            event["session_id"] = str(session_id or usage_data["session_id"])
        if prompt_chars:
            event["prompt_chars"] = int(prompt_chars)
        if extra:
            event.update(dict(extra))
        if not _publish_server_usage(ctx, event):
            emit_review_event(ctx, event)
    except Exception:
        logger.debug("emit_review_usage failed (non-critical)", exc_info=True)


def review_wave_budget_gate(
    ctx: Any,
    *,
    surface: str,
    models: list,
    prompt_chars: int | list,
    max_completion_tokens: int | list = 65536,
    extra: dict | None = None,
    categories: str | list = "",
    slot_ids: str | list = "",
    processing_preferences: str | list = "",
    use_local: bool | list | None = None,
    session_slots: int = 0,
    fetch_tariffs: bool = False,
) -> Optional[dict]:
    """Shared review-wave budget admission (v6.69.0).

    Returns admission data when the wave must be declined, else None. Every paid
    review wave is admitted here as a whole — skill/plan/acceptance reviewers
    and, since the owner decision of 2026-09-05, the P3 commit gate
    (``surface="commit_gate"``: every paid seat of the one wave, each seat
    priced with its own pack size and output reservation — ``prompt_chars`` /
    ``max_completion_tokens`` take one value per slot, and ``categories`` /
    ``slot_ids`` name the usage scope each seat will SEND under, so its bound
    reads the seat's own observed cache split rather than the caller's;
    ``processing_preferences``/``use_local`` carry each seat's send envelope,
    ``usage_admission.review_seat_envelope``), against
    every fence ``reserve_attempt`` enforces — global TOTAL_BUDGET, the task's
    current root and its original billing group — with the binding axis and
    remainders named in the event. The wave is admitted while KNOWN spend is
    below every limit (#1487): its summed seat bounds are disclosed, never an
    earlier refusal. A limit reached mid-wave refuses the remaining seats at
    their own reservation and dispatch fences, with custody of what was sent.
    A wave declined here spent nothing. Fail-open on any error/unknown. ``fetch_tariffs``: a binding wave (the commit
    gate's, a plan ask's), which the reached global limit would refuse on an unknown seat price, reads that seat's
    tariff once on this thread first (``usage_admission.review_wave_admission``)."""
    try:
        from ouroboros.usage_accounting import current_usage_scope
        from ouroboros.usage_admission import review_wave_admission

        scope = current_usage_scope()
        if scope is None or not scope.root_task_id:
            return None
        admission = review_wave_admission(
            scope.drive_root,
            root_task_id=scope.root_task_id,
            models=list(models or []),
            prompt_chars=prompt_chars,
            max_completion_tokens=max_completion_tokens,
            task_id=str(scope.task_id or ""),
            root_limit_usd=scope.root_limit_usd,
            root_limit_source=scope.root_limit_source,
            global_limit_usd=scope.global_limit_usd,
            categories=categories,
            slot_ids=slot_ids,
            processing_preferences=processing_preferences,
            use_local=use_local,
            session_slots=session_slots,
            fetch_tariffs=fetch_tariffs,
        )
        unpriced = int(admission.get("unpriced_slots") or 0)
        base = {
            "surface": surface,
            "task_id": str(getattr(ctx, "task_id", "") or ""),
            "root_task_id": scope.root_task_id,
            "estimated_wave_usd": admission.get("estimated_wave_usd"),
            "remaining_usd": admission.get("remaining_usd"),
            "limit_usd": admission.get("limit_usd"),
            "known_usd": admission.get("known_usd"),
            "accounted_usd": admission.get("accounted_usd"),
            **{key: admission.get(key) for key in (
                "reserved_usd", "unresolved_upper_bound_usd", "binding_axis", "binding_axes", "binding_source",
                "billing_group_id", "binding_can_use_work_cap", "global_limit_usd", "global_known_usd",
                "global_accounted_usd", "global_reserved_usd", "global_unresolved_upper_bound_usd", "global_remaining_usd")},
            **{key: admission[key] for key in ("work_binding_axis", "work_binding_source") if key in admission},
            **({"amendment_state": admission["amendment_state"]} if admission.get("amendment_state") else {}),
            "slots": admission.get("slots"),
            "slot_bounds": admission.get("slot_bounds"),
            "unpriced_slots": unpriced,
            **({"session_slots": session_slots} if session_slots else {}),
        }
        unknown = admission.get("admission_unknown")
        if unknown or admission.get("reason") == "billing_authority_unavailable":
            from ouroboros._usage_rows import ROOT_CAP_AUTHORITY_CAUSES

            cause = str(admission.get("cause") or "")
            detail = ({"error": unknown} if unknown else {
                "billing_authority": admission.get("billing_authority"), **({"cause": cause} if cause else {}),
            })
            event = "review_wave_admission_unavailable" if unknown else "review_wave_billing_authority_unavailable"
            emit_review_event(ctx, {"type": event, **base, **detail, **(extra or {})})
            if not unknown and cause in ROOT_CAP_AUTHORITY_CAUSES:
                return admission
            return None  # Exhaustion not established; each seat's reservation remains authoritative.
        if admission.get("fits", True):
            # An admitted wave is normally silent. It must NOT be silent when part of the
            # estimate was unknowable: "fits, every slot priced" and "fits, but one slot
            # contributed an unknown zero" are different facts, and a later cost forensic
            # cannot tell them apart from an absence of events (BIBLE P1 — the gap is
            # represented, never filled in). This is the only thing that makes the
            # `unpriced_slots` count in the admission dict observable at all.
            if unpriced:
                emit_review_event(ctx, {
                    "type": "review_wave_budget_partial_unknown", **base, **(extra or {}),
                })
            return None
        emit_review_event(ctx, {
            "type": "review_wave_budget_insufficient", **base, **(extra or {}),
        })
        return admission
    except Exception:
        logger.debug("review wave budget gate failed open", exc_info=True)
        return None


def review_wave_work_fence(admission: dict, amount: str) -> str:
    axis = admission.get("work_binding_axis") or admission.get("binding_axis")
    source = admission.get("work_binding_source") if "work_binding_source" in admission else admission.get("binding_source")
    group_binds = axis == "group"
    label = ("this work's own raised cap" if source == "work_cap" else
             "whole-work billing-group budget fence" if group_binds else "per-task budget fence")
    group = admission.get("billing_group_id") if group_binds else None
    return f"{label} {amount}" + (f" for group {group}" if group else "")


def _review_wave_work_clause(admission: dict, usd) -> tuple[str, str]:
    fence = f"{review_wave_work_fence(admission, usd('limit_usd'))}, known spend {usd('known_usd')}"
    state = admission.get("amendment_state")
    if state == "unverified_export":
        return fence, "verify the retained cap record; the conversational cap change cannot amend it while unverified"
    if state == "reconcile_pending":
        return fence, "complete exported work-cap reconciliation before amending this work's cap; set_task_cost_cap cannot amend it while reconciliation is pending"
    if admission.get("binding_can_use_work_cap",
                     admission.get("work_binding_source", admission.get("binding_source")) == "work_cap"):
        return fence, ("raise this work's cap conversationally (set_task_cost_cap); the per-task "
                       "setting does not amend a started work's cap")
    return fence, "this separate limit is not raised by set_task_cost_cap; resolve that limit at its source"


def review_wave_authority_clause(admission: dict) -> Optional[tuple[str, str]]:
    """``(statement, remedy)`` for an unverifiable root-cap authority refusal, else ``None``."""
    if admission.get("reason") != "billing_authority_unavailable":
        return None
    cause = str(admission.get("cause") or "billing_authority_unavailable")
    kind = str(admission.get("billing_authority") or "unreadable")
    remedy = ("run the usage-store startup upgrade (migrate_from_journal) to materialize root_cap bindings"
              if cause == "root_cap_backfill_pending"
              else "verify or supply a confirmed root_limit_source for this root")
    return f"billing authority for this root could not be verified ({kind}: {cause})", remedy


def review_wave_binding_fence(admission: dict) -> tuple[str, str]:
    """Name every binding global/root/group fence and its actual remedy."""
    if (authority := review_wave_authority_clause(admission)) is not None:
        return authority
    usd = lambda key: "unknown" if admission.get(key) is None else f"${float(admission[key]):.6f}"  # noqa: E731
    axes = list(admission.get("binding_axes") or ([admission["binding_axis"]] if admission.get("binding_axis") else []))
    fences, remedies = [], []
    for axis in axes:
        if axis == "global":
            fences.append(f"global budget TOTAL_BUDGET {usd('global_limit_usd')}, known spend {usd('global_known_usd')} "
                          "across every task")
            remedies.append("raise TOTAL_BUDGET")
        elif axis in {"root", "group"}:
            fence, remedy = _review_wave_work_clause(admission, usd)
            fences.append(fence)
            remedies.append(remedy)
    return (" and the ".join(fences), "; and ".join(remedies)) if fences else _review_wave_work_clause(admission, usd)


def cached_prompt_blocks(stable_text: str, dynamic_text: str = "", *, ttl: str | None = None) -> list:
    """System content as blocks: [stable prefix + cache marker][dynamic tail].

    The stable prefix MUST be genuinely stable across the surface's repeat calls
    (governance docs, checklists, fixed instructions) — it becomes the provider
    cache key prefix AND the affinity identity (llm._prompt_cache_identity reads
    the first system text block). Dynamic evidence (diff, payload, plan, round
    counters) belongs in the second, unmarked block. Models whose route does not
    honor cache_control simply have the marker stripped by the send-time policy
    (llm._copy_messages_with_cache_policy) — the block structure is portable.

    ``ttl=None`` (every review call site) projects the owner's global
    ``OUROBOROS_PROMPT_CACHE_TTL`` — the former ``REVIEW_CACHE_TTL='1h'`` constant
    collapsed into that setting (owner decision 2026-08-08 Q2=A: an HONEST global
    override, so '5m' really lowers review lanes; the shipped '1h' default keeps
    the review economics; 'default' emits the bare marker). An explicit ``ttl``
    stays a caller decision — the send-time finalizer still stamps the global
    over it on the Anthropic-normalizing family whenever it names a tier.
    """
    if ttl is None:
        from ouroboros.config import resolve_prompt_cache_ttl
        ttl = resolve_prompt_cache_ttl()
    cache_control: dict = {"type": "ephemeral"}
    if ttl in ("5m", "1h"):
        cache_control["ttl"] = ttl
    blocks: list = [{"type": "text", "text": stable_text, "cache_control": cache_control}]
    if str(dynamic_text or "").strip():
        blocks.append({"type": "text", "text": dynamic_text})
    return blocks


# The canonical governance corpus a packed review surface owes IN FULL. Two of
# the five are reference-book entrypoints, so their chapters are canonical too:
# `is_canonical_governance_path` is the one predicate that answers for both
# forms, and `canonical_governance_sources` resolves the actual population of a
# given tree. Four surfaces used to keep their own copy of this list.
CANONICAL_GOVERNANCE_DOCS = (
    "BIBLE.md",
    "docs/DEVELOPMENT.md",
    "docs/DESIGN.md",
    "docs/ARCHITECTURE.md",
    "docs/CHECKLISTS.md",
)


def is_canonical_governance_path(path: str) -> bool:
    """One of the canonical five, or a chapter of one of the two books."""
    from ouroboros.reference_books import book_path_role

    normalized = str(path or "").replace("\\", "/").lstrip("./")
    return normalized in CANONICAL_GOVERNANCE_DOCS or book_path_role(normalized) == "chapter"


def canonical_governance_sources(repo_dir: Path) -> tuple[str, ...]:
    """Every canonical path a packed review inlines in full for THIS tree.

    The five documents plus the chapters each book's entrypoint declares, so a
    pack that inlined a composed book does not ALSO owe its chapters as
    separate snapshots. A book that cannot be read contributes its entrypoint
    alone — the reader that assembles it reports the failure; this resolver
    must not turn an unreadable book into a claim of wider coverage.
    """
    from ouroboros.reference_books import BOOK_ENTRYPOINTS, load_reference_book

    root = Path(repo_dir)
    resolved = [doc for doc in CANONICAL_GOVERNANCE_DOCS if (root / doc).is_file()]
    for book_id, entrypoint in BOOK_ENTRYPOINTS.items():
        if entrypoint in resolved:
            try:
                resolved.extend(c.source_path for c in load_reference_book(root, book_id).chapters)
            except (OSError, ValueError):
                pass
    return tuple(dict.fromkeys(resolved))


def load_governance_doc(
    repo_dir: Path,
    rel_path: str,
    *,
    on_missing: str = "explicit",
    fallback: str = "",
) -> str:
    """Load a governance/review document relative to ``repo_dir`` with explicit miss policy.

    A reference-book entrypoint resolves to the COMPOSED book. The entrypoint
    alone is an orientation page and a membership list: handing it to a review
    surface that believes it received the architecture map would deliver zero
    chapters while every caller's contract says "in full". An unassemblable
    book takes the SAME miss policy as an unreadable file — one ladder, so a
    failed book cannot render as a delivered one through a second wording.
    """
    from ouroboros.reference_books import BOOK_ENTRYPOINTS, compose_book, load_reference_book

    path = Path(repo_dir) / rel_path
    book_id = next((key for key, entry in BOOK_ENTRYPOINTS.items() if entry == rel_path), None)
    try:
        if book_id is not None:
            return compose_book(load_reference_book(Path(repo_dir), book_id))
        if path.is_file():
            return path.read_text(encoding="utf-8")
    except Exception as exc:
        if on_missing in ("silent", "placeholder"):
            return fallback
        return GOVERNANCE_OMISSION["unloadable"].format(rel_path=rel_path, path=path, error=exc)
    if on_missing == "silent":
        return fallback
    if on_missing == "placeholder":
        return fallback if fallback else GOVERNANCE_OMISSION["placeholder"].format(rel_path=rel_path)
    return GOVERNANCE_OMISSION["missing"].format(rel_path=rel_path, path=path)


# What a brief says in place of a governance document it could not load.
GOVERNANCE_OMISSION = {"unloadable": "[⚠️ OMISSION: {rel_path} could not be loaded ({path}): {error}]",
                       "missing": "[⚠️ OMISSION: {rel_path} not found at {path}]", "placeholder": "({rel_path} not found)"}
# File-classification constants shared by legacy pack helpers and generated atlases.


# ---------------------------------------------------------------------------
# Shared reviewer calibration text (DRY — injected into triad, scope, advisory prompts)
# ---------------------------------------------------------------------------


_COMMIT_SUBJECT_MAX_CHARS = 120


def _commit_subject(commit_message: str) -> str:
    """Return the capped first line of a commit message."""
    text = commit_message.strip()
    if not text:
        return ""
    first_line = text.split("\n", 1)[0].strip()
    return first_line[:_COMMIT_SUBJECT_MAX_CHARS]


def resolve_intent(
    goal: str = "",
    scope: str = "",
    commit_message: str = "",
) -> tuple[str, str]:
    """Return (resolved_text, source) with precedence goal > scope > commit_subject > fallback.

    When falling back to ``commit_message`` we use only its subject line
    (first line, ``_COMMIT_SUBJECT_MAX_CHARS`` hard cap). The full commit body
    is a narrative artifact, not a contract the reviewer should fact-check.
    It's surfaced separately via ``build_goal_section`` as informational
    context.
    """
    if goal.strip():
        return goal.strip(), "goal"
    if scope.strip():
        return scope.strip(), "scope"
    subject = _commit_subject(commit_message)
    if subject:
        return subject, "commit message (subject)"
    return (
        "No explicit goal provided. Review the diff on its own merits.",
        "fallback",
    )


def build_goal_section(
    goal: str = "",
    scope: str = "",
    commit_message: str = "",
    owner_words: str = "",
    preflight_execution: str = "",
    diff_pulse: str = "",
) -> str:
    """Format the 'Intended transformation' section.

    When there is no explicit goal or scope the reviewer's intent is the
    commit message SUBJECT line only (see ``resolve_intent``). The full
    commit body, if different from the subject, is included as a separate
    ``## Informational context`` block and explicitly flagged as narrative
    so reviewers don't fact-check commit-message wording against the code.

    ``owner_words`` is the host-attested section of my human's words for
    the work (``owner_words.owner_words_text``), placed right after the
    intent: what was asked, beside the author's account of the change. Empty
    keeps the section byte-identical to a review without it.
    ``preflight_execution`` is the wave's frozen test execution exhibit
    (``preflight_receipts.execution_section``), placed after them on the same terms,
    and ``diff_pulse`` the subject's growth since its contribution base
    (``review_subject_pulse``) after that.
    """
    resolved_text, source = resolve_intent(goal, scope, commit_message)
    sections = [
        "## Intended transformation\n",
        f"Source: {source}\n",
        f"{resolved_text}\n",
        "Use this to judge whether the change actually completed the intended work,\n"
        "including tests, prompts, docs, architecture touchpoints, and adjacent surfaces\n"
        "that may have been forgotten.",
    ]
    if owner_words.strip():
        sections.append(f"\n\n{owner_words}")
    if preflight_execution.strip():
        sections.append(f"\n\n{preflight_execution}")
    if diff_pulse.strip():
        sections.append(f"\n\n{diff_pulse}")

    commit_text = commit_message.strip()
    if commit_text and commit_text != resolved_text:
        sections.append(
            "\n\n## Informational context — commit message (narrative, NOT a contract)\n\n"
            f"{commit_text}\n\n"
            "The text above is a narrative artifact written for humans reading the\n"
            "git log. Do NOT audit its wording as a contract against the code — use\n"
            "the staged diff, checklists, and intent above to judge the change."
        )

    return "\n".join(sections)


class GoalForms:
    """A packet's goal section in its two forms: whole, and with the tests exhibit compact
    (``preflight_receipts.execution_section``). ``text`` is the form in use; ``shorten`` is the fit ladder's first
    step (``compact_tests_exhibit``) and is ``None`` when the compact form is not the shorter one. The exhibit
    frozen in the wave's record stays whole."""

    def __init__(self, whole: str, compact: str) -> None:
        self.whole = self.text = whole
        self.shorten = (lambda: setattr(self, "text", compact)) if len(compact) < len(whole) else None


def goal_forms(goal: str, scope: str, commit_message: str, owner_words: str, exhibit: Any,
               diff_pulse: str) -> GoalForms:
    """``build_goal_section`` with the tests exhibit's full text and with its compact form."""
    from ouroboros.preflight_receipts import execution_section

    return GoalForms(*(build_goal_section(goal, scope, commit_message, owner_words,
                                          execution_section(exhibit, compact=compact), diff_pulse)
                       for compact in (False, True)))


def review_subject_pulse(review_root: Any, layer: str, managed: Any = None, frozen: Any = None) -> str:
    """The diff pulse a review brief carries: ``review.diff_pulse`` over the reading root's
    index. Only the body has a contribution base to grow from, and
    a managed resolution is reviewed as its declared delta rather than as that growth, so
    neither another root's subject nor a managed one carries a pulse. A ``frozen`` subject
    read in its isolated checkout that is not the gate's own (a ``base..head`` range, an index
    or worktree against its parent) is measured from its own parent, so owners, touched flags
    and removed prose speak of the diff its reviewers read; the gate's subject keeps the
    contribution base for its totals, as the commit gate's pulse does, and reads those three
    against HEAD. On a live root those reads are not bound to the frozen subject."""
    if layer != "body" or managed is not None:
        return ""
    from ouroboros.review import diff_pulse

    own = frozen is not None and getattr(frozen, "checkout", "") and not frozen.is_system_index
    pulse = diff_pulse(Path(review_root), staged=True, subject_parent=frozen.parent_sha if own else "")
    if pulse and getattr(frozen, "is_system_index", False) and not frozen.checkout:
        return ("Live checkout size measurement (context only): this section reads the index and HEAD, "
                "which may differ from the pinned review subject or change during measurement.\n\n" + pulse)
    return pulse


def subject_lines(ctx: Any, plan: str, pulse: str) -> str:
    """The same lines about a change on every seat's brief: the plan of its work
    (``plan_delivery.plan_of_work_section``), ``review_subject_pulse``, then the selected composition's attribution gap."""
    from ouroboros.mutation_attribution import selection_disclosure

    return "\n\n".join(line for line in (plan, pulse, selection_disclosure(getattr(ctx, "_commit_attribution", None))) if line)


def intent_material() -> list:
    """Review-contract material (``commit_gate.commit_review_contract_fingerprint``): the intent and scope sections
    over fixed placeholders, once per source of the intent (goal with a narrative commit body, scope, commit
    subject, fallback). The author's words and the exhibits it carries are data."""
    return [build_goal_section("⟨goal⟩", "", "⟨subject⟩\n\n⟨body⟩", "⟨owner words⟩", "⟨execution⟩", "⟨pulse⟩"),
            build_goal_section("", "⟨scope⟩"), build_goal_section("", "", "⟨subject⟩"), build_goal_section(),
            build_scope_section("⟨scope⟩")]


def build_scope_section(scope: str = "") -> str:
    """Format the 'Scope of this change' section. Empty string if no scope."""
    if not scope.strip():
        return ""
    return (
        f"## Scope of this change\n\n"
        f"{scope.strip()}\n\n"
        f"IMPORTANT: All issues in the staged diff itself remain subject to full review.\n"
        f"Scope affects only pre-existing unchanged code outside the diff.\n"
        f"Issues in untouched legacy code outside the declared scope are advisory at most."
    )


def check_worktree_readiness(
    repo_dir: "Path",
    paths: "list[str] | None" = None,
    *, information: "list[str] | None" = None,
) -> "list[str]":
    """Run cheap deterministic pre-advisory checks; never crash."""
    from ouroboros.git_observation import host_git_env
    repo_dir = Path(repo_dir)
    warnings: list = []

    # 1. Uncommitted changes.
    status_result = None
    try:
        path_args = (["--"] + list(paths)) if paths else []
        status_result = subprocess.run(
            ["git", "status", "--porcelain"] + path_args,
            cwd=str(repo_dir), capture_output=True, text=True, timeout=10, env=host_git_env(),
        )
        if status_result.returncode != 0:
            stderr_text = (status_result.stderr or "").strip()
            warnings.append(f"git status failed (rc={status_result.returncode}): {stderr_text}")
        else:
            status_output = (status_result.stdout or "").strip()
            if not status_output:
                warnings.append("No uncommitted changes detected — nothing to review.")
                return warnings  # Blocking: no point running advisory on clean worktree
    except Exception:
        pass  # Skip this check on error

    # 2. Version-sync.
    try:
        vsync = check_worktree_version_sync(repo_dir)
        if vsync:
            warnings.append(vsync)
    except Exception:
        pass

    # 3. Size-ratchet findings. Never blocking here: the official repository's
    # CI ``size_ratchet`` lane is the enforcing surface; this warning lets the
    # agent regenerate the manifest or shrink the debt before the official
    # line rejects the same finding. Cheap since the history replay retired
    # (one live inventory plus a couple of git object reads).
    try:
        from ouroboros.review import collect_size_ratchet_inventory, size_headroom_lines, validate_size_ratchet

        inventory = collect_size_ratchet_inventory(repo_dir) if information is not None else None
        if information is not None and inventory is not None:
            touched = parse_changed_paths_from_porcelain(status_result.stdout or "") if status_result is not None else []
            information.extend(size_headroom_lines(inventory, paths=touched))
        for finding in validate_size_ratchet(repo_dir, inventory=inventory):
            warnings.append(f"official CI will enforce: {finding}")
    except Exception as exc:
        # A broken validator must not silently disable the only local surface —
        # but only for a REAL checkout: fixture trees without .git legitimately
        # cannot run the validator and must stay warning-free.
        try:
            is_real_checkout = (pathlib.Path(repo_dir) / ".git").exists()
        except Exception:
            is_real_checkout = False
        if is_real_checkout:
            warnings.append(
                f"size-ratchet validator unavailable ({type(exc).__name__}); "
                "the official CI lane still enforces"
            )

    return warnings


def _run_review_preflight_tests(ctx: "Any", timeout: Optional[int] = None, *, force: bool = False) -> Optional[str]:
    """Run pytest before expensive review steps unless disabled or unavailable.

    The budget is owned by ``run_hermetic_pytest``: none, unless the owner set
    ``OUROBOROS_PREFLIGHT_TIMEOUT_SEC`` for an ordinary selected run, so callers do not re-pin
    a stale literal; an explicit ``timeout`` still bounds any tier (tests use it)."""
    if not force and os.environ.get("OUROBOROS_PRE_PUSH_TESTS", "1") != "1":
        return None
    repo_dir = getattr(ctx, "repo_dir", None)
    if repo_dir is None:
        return None
    # NO `tests/` existence check: run_hermetic_pytest owns the scope call (a
    # deleted suite is a hard block; a shortcut here skipped the gate for it).
    MAX_OUTPUT = 8000
    try:
        from ouroboros.preflight_runner import PRE_COMMIT_PHASE, run_hermetic_pytest

        # Pre-commit entry point: the deleted-suite baseline is HEAD alone.
        run_kwargs = {"max_output": MAX_OUTPUT, "phase": PRE_COMMIT_PHASE, "ctx": ctx}
        from ouroboros.test_selection import commit_test_options
        run_kwargs.update(commit_test_options(ctx, force=force))
        if timeout is not None:
            run_kwargs["timeout"] = timeout
        output = run_hermetic_pytest(pathlib.Path(repo_dir), **run_kwargs)
        return _truncate_review_artifact(output, limit=MAX_OUTPUT) if output else None
    except Exception as exc:
        logger.warning("_run_review_preflight_tests failed: %s", exc, exc_info=True)
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ERROR", text=(f"⚠️ Unexpected error running tests: {exc}")))


# v7next F2.3a (D06): moved spans live in their owner leaves; re-exported
# here so this facade stays the single import surface for callers and tests.
from ouroboros.tools.review_prompt_text import (  # noqa: E402, F401 -- intentional public re-exports
    CRITICAL_FINDING_CALIBRATION,
    REPO_ANTI_PATTERN_LOCK_GUARD,
    REPO_ANTI_PATTERN_LOCK_GUARD_CORE,
    REVIEW_PREAMBLE,
    REVIEW_PREAMBLE_CORE,
    REVIEW_REPAIR_JUDGMENT,
    REVIEW_SEVERITY_THRESHOLDS,
    REVIEW_THOROUGHNESS_BLOCK,
    _ANTI_THRASHING_RULE_VERDICT,
    _HISTORY_VERIFICATION_ONLY_RULE,
    _OBLIGATION_SUFFIX_RE,
    _make_fence,
    anti_pattern_lock_guard,
    author_questions_block,
    build_anti_thrashing_rules_section,
    build_rebuttal_section,
    build_review_history_section,
    build_self_verification_template,
    format_prompt_code_block,
    format_review_history_entry,
    goal_with_author_questions,
    normalize_reviewer_item,
    normalize_reviewer_items,
    normalize_reviewer_obligation_id,
    review_preamble,
    single_line,
    strip_obligation_suffix,
)

from ouroboros.tools.review_file_pack import (  # noqa: E402, F401 -- intentional public re-exports
    BINARY_EXTENSIONS,
    CARRIER_CUT_REASON,
    _BINARY_SNIFF_BYTES,
    _FILE_SIZE_LIMIT,
    _FULL_REPO_BINARY_EXTENSIONS,
    _FULL_REPO_SKIP_DIR_PREFIXES,
    _MAX_FULL_REPO_FILE_BYTES,
    _SENSITIVE_EXTENSIONS,
    _SENSITIVE_NAMES,
    _VENDORED_NAMES,
    _VENDORED_PATHS,
    _VENDORED_SUFFIXES,
    _is_probably_binary,
    _raw_bytes_binary,
    build_touched_file_pack,
    format_name_status_for_preflight,
    iter_repo_pack_entries,
    list_changed_paths_from_git_status,
    list_git_tracked_paths,
    pack_exclusion_note,
    pack_omission_note,
    parse_changed_paths_from_porcelain,
    parse_changed_paths_from_porcelain_z,
    parse_git_name_status,
    paths_from_name_status,
    paths_from_porcelain_line,
    span_only_release_carriers,
    triad_pack_exclusions,
)
