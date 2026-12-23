"""Pre-dispatch review admission (Q25=A / Q28=A) and the one brief's builders.

Every commit-gate seat is PREPARED before any of them is dispatched — the packet
seats' prompt is assembled and fit-checked, every retrieving seat's two-part
brief is built — so a deterministic assembly failure can never spend money. A
universal reorder with zero verdict change: the same assembly code runs, the
same results come out — only the ordering moves the spend after the last
deterministic gate.

Q28-A oversized outcomes: packet limits gate only the packet (api) rows. A panel
whose retrieving rows alone satisfy the quorum proceeds without the packet rows
(recorded, never silent); a panel that cannot reach quorum without them gets a
typed ZERO-SPEND terminal, and for the managed resolver that refusal carries
the settings guidance below (the resolver's terminal contract already explains
rollback + retry).

One brief, two parts (PR-3 B): there is no scope role. Every seat answers the
change (Part 1); a seat that retrieves also answers the coupling
questions (Part 2) in the same brief — ``build_two_part_brief`` is the pure
builder over a frozen subject, ``assemble_packet_prompt`` the packet seat's
Part-1 prompt, ``retrieving_brief_for_seat`` the retrieving seat's brief
(``review_brief_coupling``). A retrieving seat is never fit-checked against a
packet limit: its brief carries the diff, the touched manifest and the
required-source manifest, and the reviewer reads the rest itself.

The triad pack keeps ONE cold-start density rung (owner decision 2026-09-05,
answer 1 = A): a pack that would be refused or degraded for SIZE while the
reviewer route has NO fresh exact-model density witness gets one bounded probe
send on the exact model (``capability_evidence.cold_start_density_probe``), the
witness is recorded, the cap recomputed and the pack rebuilt ONCE — never on a
warm store, never retried, never on a commit whose pack fits. A probe the paid
ledger refuses is a typed disclosure in the review events, and the existing
refusal path proceeds unchanged.

Money admission (owner decision 2026-09-05, answer 2 = A, on the known-spend
rule of #1487) is the last pre-dispatch gate: ``commit_gate_paid_seats``
prices every PAID seat of the wave — packet rows by their exact message pair,
native episodes by their exact first send — each under the usage scope its
substrate sends under, and ``admit_commit_gate_wave`` admits them as ONE wave
through the shared ``review_wave_budget_gate`` while known spend is below
every fence. The summed bounds are disclosed; a wave declined there is a typed
$0 refusal naming the binding fence.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import subprocess
from typing import Any, Optional, Sequence, Tuple


log = logging.getLogger(__name__)

# A managed resolution stages the whole two-parent merge tree by contract: the
# ordinary "split the commit" remedy is structurally impossible for it, so every
# managed oversize terminal REPLACES that clause with these two sentences.
MANAGED_SPLIT_IMPOSSIBLE = (
    "A managed-update resolution stages the whole two-parent merge tree and "
    "cannot be split into smaller commits."
)
MANAGED_OVERSIZE_GUIDANCE = (
    "Switch or add agent-route reviewer rows in "
    "Settings → Agents, Reviewer rows (packet limits do not apply to them), "
    "or configure larger-window models."
)

DENSITY_PROBE_CALL_TYPE = "review_density_probe"
DENSITY_PROBE_EVENT = "review_density_probe"


def density_probe_before_size_refusal(ctx: Any, model: str, sample: str, *, surface: str,
                                       window_binding: Optional[dict] = None, window=None) -> str:
    """The triad pack's cold-start density rung; returns the shared probe's
    typed outcome (``capability_evidence.cold_start_density_probe``) plus
    ``"budget_refused"`` and ``"unavailable"`` (no ctx/drive root to record a
    witness on — a bare fit-check never sends).

    Every attempted probe is a progress line (``ctx.emit_progress_fn``) and one
    ``review_density_probe`` review event; the send itself lands in custody
    through ``chat_observed`` and in the paid ledger like any review send. A
    ``BudgetExceeded`` from the ledger is the typed ``budget_refused``
    outcome — the pack keeps its existing size refusal; nothing crashes and
    nothing is retried. The client comes from the review surface's
    ``LLMClient`` seam and any failure short of the ledger's refusal (a client
    that cannot be constructed included) is the typed ``failed`` outcome, never
    an untyped infra block of the whole gate."""
    from ouroboros.capability_evidence import canonical_evidence_root, cold_start_density_probe
    from ouroboros.reviewer_window import reviewer_tokenizer
    from ouroboros.tools import review as _rv
    from ouroboros.tools.review_helpers import emit_review_event, review_drive_root
    from ouroboros.usage_accounting import BudgetExceeded

    if ctx is None or not getattr(ctx, "drive_root", None):
        return "unavailable"

    def _progress(text: str) -> None:
        try:
            ctx.emit_progress_fn(f"{surface}: {text}")
        except Exception:
            pass

    try:
        tokenizer, use_local = reviewer_tokenizer(model, window, **(window_binding or {}))
        outcome = cold_start_density_probe(
            review_drive_root(ctx), _rv.LLMClient(), _progress, str(model), sample,
            task_id=str(getattr(ctx, "task_id", "") or "") or "commit_review",
            call_type=DENSITY_PROBE_CALL_TYPE, evidence_root=canonical_evidence_root(),
            tokenizer=tokenizer, use_local=use_local,
            model_role=(window_binding or {}).get("model_role", ""),
            model_account_override=(window_binding or {}).get("credential_profile_id"),
        )
        reason = ""
    except BudgetExceeded as exc:
        outcome, reason = "budget_refused", str(exc)
        _progress(f"density probe refused by the budget ({reason}); the cold input cap stands.")
    except Exception as exc:
        from ouroboros.llm_claudexor import propagate_model_error
        propagate_model_error(exc)
        outcome, reason = "failed", f"{type(exc).__name__}: {exc}"
        log.warning("Density probe could not run (%s): %s", surface, exc, exc_info=True)
        _progress(f"density probe failed ({type(exc).__name__}); the cold input cap stands.")
    if outcome not in ("warm", "no_sample"):
        emit_review_event(ctx, {
            "type": DENSITY_PROBE_EVENT, "surface": surface, "model": str(model),
            "outcome": outcome, "reason": reason,
            "task_id": str(getattr(ctx, "task_id", "") or ""),
        })
    return outcome


def triad_fit_note() -> str:
    """What a packet says in place of the full snapshots it dropped to fit the strictest reviewer; the touched paths
    are the packet's own "Changed files" list, not repeated here."""
    return ("TRIAD FIT NOTE: Full post-change snapshots were omitted to fit the strictest configured reviewer's input "
            "limit, so unchanged lines of a touched file may be missing here. Every touched path is listed under "
            "\"Changed files\"; all added/deleted lines remain in the staged diff.")


def index_moved(review_root, tree: str) -> str:
    """The refusal naming both trees once ``review_root``'s staged index no longer writes ``tree``, else "". A staged
    index is read live (its diff, its file list, its -U0 rung) while the full files come from ``tree``: this check
    after those reads keeps them one candidate, never B's diff beside C's files (an index that returns to ``tree``
    between two reads is not seen)."""
    from ouroboros.tools.review_binary_context import StagedDiffUnavailable
    from ouroboros.tools.review_subject import _real_index_tree

    try:
        now = _real_index_tree(review_root)
    except StagedDiffUnavailable as exc:
        now = f"(not writable as a tree: {exc})"
    if now == tree:
        return ""
    return (f"⚠️ REVIEW_BLOCKED: the staged index changed while this review read it — reviewed tree {tree}, index now "
            f"{now}. Its diff, file list and full files would not describe one candidate, so nothing was reviewed. "
            "Re-stage the intended candidate and retry.")


def index_compact_diff(review_root, tree: str):
    """The fit ladder's -U0 rung of a staged index (``fit_triad_prompt``'s ``compact_diff``): captured live like its
    full diff, and refused with ``StagedDiffUnavailable`` once the index no longer writes ``tree``, so the ladder keeps
    the full diff of the reviewed tree."""
    def compact() -> str:
        from ouroboros.tools.review_binary_context import StagedDiffUnavailable, capture_staged_diff

        text = capture_staged_diff(pathlib.Path(review_root), unified=0)
        if moved := index_moved(review_root, tree):
            raise StagedDiffUnavailable(moved)
        return text
    return compact


def pack_carries(review_root, touched_paths, pack: dict, build=None, *, tree: Optional[str] = None):
    """This packet's touched-file pack and ``governance_context``'s ``full_files`` over it. ``tree`` is the reviewed
    tree ("" the staged index): its copy of every touched file is read once here (``pack["files"]``), so the pack and
    each decision about it hold the change the diff shows, never a later edit of ``review_root``. Each path's entry is
    made once, as ``build`` (``build_touched_file_pack``; the gate passes its patchable name) renders it
    with the ``pack`` arguments (a path withheld once the selection names it becomes its marker), and
    ``carries.section()`` joins the files section the packet sends from those same entries. ``carries(path, text)``:
    whether ``path``'s own entry is its whole text, exactly ``text``. A touched name is no such fact: a file withheld,
    unreadable or differing from the installed rule carries none of that rule."""
    from ouroboros.tools.review_file_pack import build_touched_file_pack, read_reviewed_files
    from ouroboros.tools.review_prompt_text import format_prompt_code_block

    entries, build = {}, build or build_touched_file_pack
    pack["files"] = None if tree is None else read_reviewed_files(pathlib.Path(review_root), tree, touched_paths)

    def entry(path: str) -> tuple:
        if path in pack["exclude_paths"] or path not in entries:
            entries[path] = build(pathlib.Path(review_root), [path], **pack)
        return entries[path]

    def carries(path: str, text: str) -> bool:
        if path not in touched_paths:
            return False
        try:
            got = entry(path)[0]
        except Exception:
            return False
        text = text.replace("\r\n", "\n").replace("\r", "\n")  # the pack reads through universal newlines
        return got == f"### {path}\n{format_prompt_code_block(text, pathlib.PurePosixPath(path).suffix.lstrip('.'))}\n"

    def section() -> tuple:  # ``build_touched_file_pack``'s (text, omitted) for every touched path, from the entries
        built = [entry(path) for path in touched_paths]
        return "\n".join(part for part, _gone in built if part), [path for _part, gone in built for path in gone]
    carries.section = section
    return carries


def fit_triad_prompt(api_models: list, assemble, current_files_section: str,
                     diff_text: str, changed: str, target_repo, ctx=None,
                     subject=None, slots: Optional[list] = None, compact_diff=None, calibrated=None,
                     limits=None, seat_history=True, votes=None, layer=None) -> tuple:
    """The api pack's guaranteed-fit ladder (P3 one-pass): a tests exhibit the
    packet cannot hold whole is counted before anything is cut
    (``assemble.compact_tests_exhibit``, ``None`` unless the count is shorter);
    then drop only evidence beyond the changed lines, which the staged diff keeps whole: full snapshots
    first, then unchanged diff context. Each api slot's limit uses its REAL window from Capability
    Evidence (a hardcoded 1M treated a 200K reviewer as 1M-capable and lost its
    whole review to a deterministic prompt-too-long 400), with sub-1M windows
    scaling their reserves so a small-window slot gets a fit-sized pack, not a
    zero limit. Only the history rung is sized to the seats: other checkouts'
    rounds go short when that lets a voting seat hold the request the whole
    reading does not fit (``votes``, ``layer``: RA7F), or when the quorum needs
    it, never for nobody's gain (Fable ND1/NF3, the lead's RA5F decision); every
    subject rung, the settlement and the admission
    keep the review QUORUM rule — the same SSOT plan review uses — so one small
    slot degrades its OWN seat rather than shrinking the panel's evidence or
    blocking the gate, and the degraded reasons name every seat the request it is
    handed exceeds (``layer``: ``packet_request_tokens``, the constitutional head
    and user turn beside the packet). A recalibrated window restarts the ladder from the whole reading
    (``assemble.reset``). Session rows are not constrained by
    this pack at all (5.2/5.7): they retrieve with their own tools.
    ``compact_diff`` is a frozen subject's own -U0 rendering (a zero-argument
    callable); without it the rung re-captures the staged diff of
    ``target_repo``. On the rendering the ladder ends with, the packet's own size
    settles what the governance inline share selected (``assemble.settle``,
    ``governance_context.settled_by_fit``): the refusal below is the irreducible
    packet's. Returns ``(prompt, stable_prefix_len, block_message_or_empty)``."""
    # Resolved through the review-module namespace on purpose: these names are
    # documented monkeypatch seams pinned by the fit-ladder tests.
    from ouroboros.tools import review as _rv
    from ouroboros.reviewer_window import reviewer_window_binding

    if slots is not None and len(slots) != len(api_models):
        raise ValueError("Triad capacity rows must align with the frozen packet models")
    bindings = [reviewer_window_binding(slot) for slot in slots] if slots is not None else [{} for _ in api_models]
    keys = [str((slot.get("slot_id") if isinstance(slot, dict) else getattr(slot, "slot_id", None)) or "")
            for slot in slots] if slots is not None else api_models
    if slots is not None and (not all(keys) or len(set(keys)) != len(keys)):
        raise ValueError("Triad capacity requires unique stable slot IDs")
    windows = {}

    def _slot_input_limit(index: int) -> int:
        slot_model = api_models[index]
        window = windows[index] = _rv.reviewer_context_window(slot_model, **bindings[index])
        output_reserve, tokenizer_margin = packet_slot_reserves(slot_model, window, bindings[index])
        return max(0, _rv.calibrated_input_token_limit(
            slot_model,
            context_window=window,
            output_reserve=output_reserve,
            tokenizer_margin=tokenizer_margin,
            budget_cap=_rv.REVIEW_PROMPT_TOKEN_BUDGET,
            binding=bindings[index],
        ))

    estimate_tokens = _rv.estimate_tokens
    # ``calibrated``: the input limit a first pass of this ladder already measured (its fallback rendering's retry
    # buys no second cold-density probe for the same route).
    slot_limits = None if calibrated is not None else {key: _slot_input_limit(index) for index, key in enumerate(keys)}
    input_limit = calibrated if calibrated is not None else packet_quorum_limit(keys, slot_limits, votes)
    caps = slot_limits or limits or {}
    rung = (current_files_section, diff_text)  # the rendering the ladder is on: what a settled selection is measured in

    def assembled() -> tuple:  # the first step: a tests exhibit the packet cannot hold whole is counted, when shorter
        text, prefix = assemble(*rung)
        if input_limit and estimate_tokens(text) > input_limit and getattr(assemble, "compact_tests_exhibit", None):
            assemble.compact_tests_exhibit()  # every recorded run stays stated as a count: nothing is cut yet
            text, prefix = assemble(*rung)
        return text, prefix
    prompt, stable_prefix_len = assembled()
    # Other checkouts' rounds go short next, before any subject evidence is cut (the owner's words, task evidence,
    # files, diff): kept when the quorum needs it or a voting seat then holds what the whole reading did not, else
    # undone. An adviser never shortens the voters' reading (Carbon RA7F-F1a, Astra RA7F R7), and a seat "holds" the
    # request it is handed, the disclosure's own ruler (Fable RA7F N1, Astra RA7F R2).
    def request(text: str, stable: int) -> int:
        return packet_request_tokens(text, stable, layer) if layer else estimate_tokens(text)
    seats = [caps[key] for key in keys if key in caps and (not votes or key in votes[0])] if seat_history else []
    whole, kept_for = estimate_tokens(prompt), []
    whole_sent = request(prompt, stable_prefix_len) if seats else whole
    if input_limit and (whole > input_limit or (seats and whole_sent > min(seats))) and getattr(
            assemble, "shorten_history", None):
        assemble.shorten_history("shortened_unfit" if len(api_models) == 1 else "shortened_packet")
        short_prompt, short_prefix = assemble(*rung)
        short_sent = request(short_prompt, short_prefix)
        kept_for = [] if whole > input_limit else [cap for cap in seats if short_sent <= cap < whole_sent]
        if whole > input_limit or kept_for or not getattr(assemble, "reset", None):
            prompt, stable_prefix_len = short_prompt, short_prefix
        else:  # no seat gains: the whole reading stays
            assemble.reset()
            prompt, stable_prefix_len = assembled()
    if input_limit and estimate_tokens(prompt) > input_limit and getattr(assemble, "compact_optional_evidence", None):
        assemble.compact_optional_evidence()
        prompt, stable_prefix_len = assemble(*rung)
    if input_limit and estimate_tokens(prompt) > input_limit and calibrated is None:
        # Cold-start density rung: every api slot the full prompt overflows and
        # whose route has no fresh witness gets ONE bounded probe on a slice of
        # this very prompt; a recorded witness re-sizes the slots once, then
        # the ladder below runs unchanged on the recalibrated limit.
        from ouroboros.remote_recipients import seated_review
        from ouroboros.tools.review_helpers import DENSITY_PROBE_SAMPLE_CHARS
        # EVERY overflowing slot is probed (a list, not a short-circuit): the
        # quorum cap is the quorum-th largest slot cap, so one witness alone
        # leaves the other cold slots — and the shared prompt — where they were.
        prompt_tokens = estimate_tokens(prompt)
        outcomes = []
        for index, m in enumerate(api_models):
            if prompt_tokens > slot_limits[keys[index]]:
                seat = slots[index] if slots else None  # the probe is this seat's own send, admitted by its row
                with seated_review(seat):
                    outcomes.append(density_probe_before_size_refusal(
                        ctx, m, prompt[:DENSITY_PROBE_SAMPLE_CHARS], surface="triad_review", window=windows[index],
                        window_binding=bindings[index]))
        from ouroboros.review_records import apply_review_model_override
        from ouroboros.model_wait import current_model_wait
        waiter = current_model_wait()
        updated = [apply_review_model_override(slot, waiter.overrides) for slot in slots] if waiter and slots else slots
        route_changed = updated != slots
        if route_changed:
            slots[:] = updated
            api_models[:] = [slot.model for slot in slots]
            bindings = [reviewer_window_binding(slot) for slot in slots]
        if "measured" in outcomes or route_changed:
            slot_limits = {key: _slot_input_limit(index) for index, key in enumerate(keys)}
            input_limit = packet_quorum_limit(keys, slot_limits, votes)
            if getattr(assemble, "reset", None):  # what the new witness holds is judged from the whole reading again
                assemble.reset()
                return fit_triad_prompt(api_models, assemble, current_files_section, diff_text, changed, target_repo,
                                        ctx=ctx, subject=subject, slots=slots, compact_diff=compact_diff,
                                        calibrated=input_limit, limits=slot_limits, seat_history=seat_history,
                                        votes=votes, layer=layer)
    if input_limit and estimate_tokens(prompt) > input_limit:
        fit_note = triad_fit_note()
        rung = (fit_note, diff_text)
        if without_files := getattr(getattr(assemble, "governance", lambda: None)(), "without_full_files", None):
            assemble.settle(without_files())  # no full file carries a touched document from here: it is a matched unit
        prompt, stable_prefix_len = assemble(*rung)
        if input_limit and estimate_tokens(prompt) > input_limit:
            from ouroboros.tools.review_binary_context import StagedDiffUnavailable
            from ouroboros.tools.review_subject import capture_review_diff
            try:  # the SAME hardened capture as the primary diff, at zero context
                # A managed or frozen subject re-renders ITS OWN pinned trees at
                # -U0: the rung stays bound to the exact subject already under
                # review instead of re-serializing a fresh candidate.
                compact = (
                    subject.render_prompt_diff(unified=0) if subject is not None
                    else compact_diff() if compact_diff is not None
                    else capture_review_diff(ctx, target_repo, unified=0)
                )
            except StagedDiffUnavailable:
                compact = ""  # keep the hardened full diff; the gate below blocks if it still overflows
            if compact.strip():
                rung = (fit_note, compact)
                prompt, stable_prefix_len = assemble(*rung)
    prompt_tokens = estimate_tokens(prompt)
    if input_limit and prompt_tokens > input_limit and getattr(assemble, "fallback", None):
        assemble.fallback()  # the governance selection that fit before (``GovernanceContext.fallback``), once
        assemble.fallback = None
        return fit_triad_prompt(api_models, assemble, current_files_section, diff_text, changed, target_repo, ctx=ctx,
                                subject=subject, slots=slots, compact_diff=compact_diff, calibrated=input_limit, limits=caps,
                                seat_history=seat_history, votes=votes, layer=layer)
    if input_limit and getattr(assemble, "settle", None):
        # The inline share was provisional; this rendering's own size settles it (``settled_by_fit``, #4419).
        from ouroboros.tools.governance_context import settled_by_fit

        def measure(candidate) -> int:
            assemble.settle(candidate)
            return estimate_tokens(assemble(*rung)[0])

        assemble.settle(settled_by_fit(assemble.governance(), prompt_tokens, input_limit, measure))
        prompt, stable_prefix_len = assemble(*rung)
        prompt_tokens = estimate_tokens(prompt)
    sent = request(prompt, stable_prefix_len)  # what each seat is handed (Astra RA6D D6)
    if kept_for and not any(sent <= cap for cap in kept_for) and getattr(assemble, "reset", None):
        # The settlement filled the request past every seat the history cut was kept for: that cut serves nobody, so the
        # whole reading goes and the settlement fills beside it (Fable seat RA6D NF4).
        assemble.reset()
        return fit_triad_prompt(api_models, assemble, current_files_section, diff_text, changed, target_repo, ctx=ctx,
                                subject=subject, slots=slots, compact_diff=compact_diff, calibrated=input_limit,
                                limits=caps, seat_history=False, votes=votes, layer=layer)
    below = [f"{key} ({cap} tokens)" for key, cap in caps.items() if cap < sent]
    if below and input_limit and prompt_tokens <= input_limit and isinstance(getattr(ctx, "_review_degraded_reasons", None), list):
        ctx._review_degraded_reasons.append(
            f"triad_packet_seat_exceeded: the request sent is {sent} tokens (its packet {prompt_tokens}), above the "
            f"input limit of {', '.join(below)}; each degrades its own seat")
    if not input_limit or prompt_tokens > input_limit:
        # The split imperative is structurally impossible for a managed
        # resolution — its terminal REPLACES the clause (never appends the
        # managed guidance under a false imperative).
        remedy = (
            f"{MANAGED_SPLIT_IMPOSSIBLE} {MANAGED_OVERSIZE_GUIDANCE} "
            "Reviewer models and evidence authority were not degraded."
            if subject is not None
            else "Split or shrink the staged change; "
            "reviewer models and evidence authority were not degraded."
        )
        return prompt, stable_prefix_len, (
            "⚠️ REVIEW_BLOCKED: The irreducible one-pass triad prompt does not "
            f"fit every configured reviewer ({prompt_tokens:,} estimated input "
            f"tokens; limit {input_limit:,}). {remedy}"
        )
    return prompt, stable_prefix_len, ""


def triad_not_dispatched_records(
    row_plan: dict, reason: str, *, only_api: bool = False
) -> list:
    """Typed $0 ``not_dispatched`` actor records for prepared-but-withheld triad
    seats, in the durable ``ReviewActorRecord.to_dict()`` shape.

    Durable review status must show WHICH configured seats were withheld and
    why — a bare degraded-reason string loses the seat identities. ``only_api``
    restricts the records to the api rows (the Q28-A oversize drop); the
    default covers every row (the Q25-A admission block). ``slot`` keeps each
    seat's ORIGINAL 1-based position in the configured plan."""
    from ouroboros.reviewer_slot_config import row_plan_retrieves
    from ouroboros.review_records import review_failure_facts

    models = list(row_plan.get("models") or [])
    routes = list(row_plan.get("routes") or [])
    slot_ids = list(row_plan.get("slot_ids") or [])
    records = []
    for index, model in enumerate(models):
        if only_api and (
            # A retrieving row (session, native api row or configured-subagent
            # api row) never received the packet; the packet drop is not its
            # withholding and it keeps its live seat.
            index >= len(routes) or row_plan_retrieves(row_plan, index)
        ):
            continue
        records.append({
            "model_id": str(model),
            "status": "not_dispatched",
            "raw_text": str(reason),
            **review_failure_facts({"status": "not_dispatched", "raw_text": reason}),
            "parsed_items": [],
            "tokens_in": 0,
            "tokens_out": 0,
            "cost_usd": 0.0,
            "slot": index + 1,
            "slot_id": str(slot_ids[index]) if index < len(slot_ids) else "",
            "prompt_ref": {},
            "response_ref": {},
            "operation_id": "",
            "operation_state": "not_dispatched",
            "late_result_pending": False,
            **({"withheld_before_dispatch": True} if only_api else {}),
        })
    return records


def skill_credential_admission(plan: dict) -> tuple:
    """Keep the assigned denominator. Only usable connections reach a physical send."""
    from ouroboros.credential_refusal import CredentialMissing
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import resolve_target
    from ouroboros.provider_models import provider_for_model
    from ouroboros.remote_engines import engine_connection
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_model_routes import adaptive_quorum

    refusals = {}
    engines = plan.get("engines") or []
    for i, model in enumerate(plan["models"]):
        seat = plan["slot_ids"][i]
        try:
            if plan["routes"][i] == ReviewRouteKind.AGENT_SESSION:
                if i < len(engines) and engines[i]:
                    engine_connection(engines[i])
            elif not plan["use_local"][i]:
                resolve_target(model, require_configured=True)
        except ClaudexorUnavailable as exc:
            refusals[i] = {"kind": exc.code, "seat_id": seat, "message": f"Reviewer {seat}: {exc}"}
        except CredentialMissing as exc:
            refusals[i] = {"kind": exc.reason, "seat_id": seat, "message": (
                f"Reviewer {seat} needs credentials for {exc.connection}. "
                "Add an API key or sign in under Settings › Accounts and keys, then run Review.")}
        except ConnectionUnavailable as exc:
            # A remote engine fails a session seat's engine or a claudexor route; the grammar stays in provider_models.
            remote = plan["routes"][i] == ReviewRouteKind.AGENT_SESSION or provider_for_model(model) == "claudexor"
            page = "Claudexor engines" if remote else "Accounts and keys"
            refusals[i] = {"kind": "remote_engine_connection_unavailable" if remote else exc.code, "seat_id": seat, "message": (
                f"Reviewer {seat} cannot use the {exc.connection} connection ({exc.reason.replace('_', ' ')}). "
                f"Check it in Settings › {page}, then run Review.")}
    if not refusals:
        return plan, [], None
    keep = [i for i in range(len(plan["models"])) if i not in refusals]
    counted = [i for i, additional in enumerate(plan["additional"]) if not additional]
    quorum_possible = (sum(i not in refusals for i in counted) >= adaptive_quorum(len(counted))
                       if counted else bool(keep))
    refusal = None
    if not quorum_possible:
        # The full refusal names the counted blockers. A usable adviser cannot replace their votes.
        blockers = [refusals[i] for i in counted if i in refusals] or list(refusals.values())
        refusal = {**blockers[0], "message": " ".join(reason["message"] for reason in blockers)}
        keep = []
    rows = []
    for i, row in enumerate(triad_not_dispatched_records(plan, "The selected reviewers cannot meet quorum.")):
        if i in keep:
            continue
        if i in refusals:
            reason = refusals[i]
            row.update(failure_code=reason["kind"], raw_text=reason["message"], reported_cause=reason["message"])
        row.update(route=plan["routes"][i].value, additional=plan["additional"][i],
                   review_plan={key: plan[key][i] for key in ("additional", "parts", "retrieves")})
        rows.append(row)
    # At admission every list in commit_triad_delivery is a vector over the selected seats.
    return {k: [v[i] for i in keep] if isinstance(v, list) else v for k, v in plan.items()}, rows, refusal


def drop_api_rows(row_plan: dict) -> dict:
    """Filter every aligned triad row vector down to the agent-session rows.

    Q28-A: an irreducible oversize packet drops the api subset when the session
    rows alone satisfy the quorum. The caller records the drop loudly."""
    from ouroboros.reviewer_slot_config import row_plan_retrieves

    routes = list(row_plan.get("routes") or [])
    # The RETRIEVES class survives the drop: a native or configured-subagent api
    # row never received the oversized packet, so packet overflow is not its failure.
    keep = [i for i in range(len(routes)) if row_plan_retrieves(row_plan, i)]
    filtered = dict(row_plan)
    vectors = ["models", "routes", "efforts", "session_targets", "session_profiles", "slot_ids",
               "subagent_ids", "retrieves", "use_local"]
    # The per-seat brief vectors and the added-seat bit ride along when the plan
    # already carries them — by the SAME indices, so a critic the author added
    # beside the pool stays an added (uncounted) seat after the drop.
    vectors += [key for key in ("parts", "session_tasks", "session_policies", "brief_shas", "additional",
                               "processing_preferences", "session_accesses", "engines")
                if key in row_plan]
    for key in vectors:
        rows = list(row_plan.get(key) or [])
        filtered[key] = [rows[i] for i in keep if i < len(rows)]
    return filtered


def packet_request_tokens(prompt: str, stable_prefix_len: int, layer: str) -> int:
    """The estimated tokens of the request a packet seat is handed: the exact messages the fan-out sends
    (``review_multi_model.triad_api_messages``: the constitutional head — BIBLE.md on a body review — the packet and
    the user turn), so a disclosure never misses a seat the head and the turn push past its limit."""
    from ouroboros.tools import review as _rv
    from ouroboros.tools.review_multi_model import TRIAD_USER_TURN, triad_api_messages

    messages, _bible = triad_api_messages(prompt, stable_prefix_len, TRIAD_USER_TURN, layer=layer)
    return _rv.estimate_tokens("".join(str(block.get("text") or "") if isinstance(block, dict) else str(block)
                                       for message in messages for block in (
                                           message["content"] if isinstance(message["content"], list)
                                           else [message["content"]])))


def packet_slot_reserves(model: str, window: int, binding: dict) -> tuple:
    """The packet gate's reply reserve and tokenizer margin for this resolved recipient."""
    from ouroboros.tools import review as _rv

    return _rv.window_scaled_reserves(window, output_reserve=_rv._review_output_budget(), tokenizer_margin=50_000,
                                     model_id=model, binding=binding)


def packet_seats(row_plan: dict, api_indices: Sequence[int]) -> tuple:
    """``(a ReviewSlot per packet row, votes)``. ``votes`` is ``(the packet rows that vote, the counted votes the
    packet must supply)``: an adviser the author added beside the pool never sizes the voters' packet, and the counted
    retrieving seats supply their own votes, so a packet voter with no usable input degrades on its own instead of
    taking the quorum with it (Astra RA6D D7, D8; ``packet_quorum_limit``)."""
    from ouroboros.review_records import ReviewSlot

    extra, (retrieving, required) = list(row_plan.get("additional") or []), counted_retrieving_seats(row_plan, api_indices)
    slots = [ReviewSlot(slot_id=row_plan["slot_ids"][i], model=row_plan["models"][i],
                        session_profile=row_plan["session_profiles"][i], use_local=row_plan["use_local"][i],
                        subagent_id=str((row_plan.get("subagent_ids") or [""] * len(row_plan["models"]))[i]))
             for i in api_indices]
    voters = [slot.slot_id for i, slot in zip(api_indices, slots) if not (i < len(extra) and extra[i])]
    return slots, (voters, required - retrieving)


def packet_quorum_limit(keys: Sequence[str], limits: dict, votes=None) -> int:
    """The input limit ONE packet is sized to: the largest cap that still leaves the review quorum callable
    (``quorum_input_token_limit``), counted over the packet rows that vote when ``votes`` (``packet_seats``) says
    which they are and how many votes the packet owes after the counted retrieving seats. A packet that owes no vote
    (the retrieving voters make the quorum, or only advisers receive it) is sized to its roomiest row, so every row
    that can receive it does and each other one degrades on its own limit (Astra RA7F R6, Carbon RA7F-F1a)."""
    from ouroboros.tools import review as _rv

    if not votes:
        return _rv._quorum_input_token_limit(keys, limits)
    voters, need = votes
    owed = sorted((int(limits.get(key, 0) or 0) for key in keys if key in voters), reverse=True) if need > 0 else []
    return owed[min(need, len(owed)) - 1] if owed else max((int(limits.get(key, 0) or 0) for key in keys), default=0)


def counted_retrieving_seats(row_plan: dict, api_indices: Sequence[int]) -> Tuple[int, int]:
    """``(retrieving counted seats, counted quorum)`` — the Q28-A yield arithmetic over
    the seats that VOTE. A seat the author added beside the pool (``additional``) is
    heard, never counted: it can neither supply the quorum the dropped api rows leave
    behind nor widen the quorum the counted seats owe (``adaptive_quorum``)."""
    from ouroboros.review_model_routes import adaptive_quorum

    extra = list(row_plan.get("additional") or [])
    counted = [i for i in range(len(row_plan.get("models") or [])) if not (i < len(extra) and extra[i])]
    packet = set(api_indices)
    return sum(1 for i in counted if i not in packet), adaptive_quorum(len(counted))


# ---------------------------------------------------------------------------
# One brief, two parts (PR-3 B): the packet seat's prompt and the retrieving
# seat's brief are assembled here, one builder each, and ``build_two_part_brief``
# is the pure entry over a frozen subject that an operator can call outside the
# gate (step R: build the brief of an old subject and hand it to sessions).
# ---------------------------------------------------------------------------

# The packet prompt is assembled STABLE-FIRST for provider prompt caching: fixed
# instructions plus the tier-1 governance rules (the layered Change Review
# Checklist, the standing disclosures, and BIBLE.md through the constitutional
# head) form a byte-stable prefix reused across review rounds AND across commits
# (marked with a cache breakpoint at dispatch). The change-class governance
# selection (`tools/governance_context.py` tiers 2 and 3) and the navigation maps
# open the dynamic tail, ahead of goal/scope/files/diff/history.
PACKET_TEMPLATE_STABLE = """\
{preamble}

## Part 1 — The change

Read the staged diff and the supplied post-change file context (both appear
AFTER the governance documents below). On very large changes, the fit note may
omit the full-file snapshots for space; unchanged lines may then be missing,
and every added/deleted line remains in the staged diff. Review every checklist
item, report every distinct current problem, and make every FAIL actionable
with file/symbol evidence and a concrete remedy — deleting a mechanism or
disclosing a residual are remedies too.

{critical_calibration}

## Answer format

{json_contract}

## Anti pattern-lock guard

Run the shared semantic-breadth guard before returning:
{anti_pattern_lock_guard}

{checklist_section}

- Output ONLY a valid JSON array.  No markdown fences, no text outside the JSON.

The governance documents this change activates follow below, then its evidence.
Navigation maps index sources and ranges, not rule text. This row has no tools;
state uncertainty where the supplied evidence cannot establish a rule.
"""

PACKET_TEMPLATE_DYNAMIC = """\
{goal_section}

{scope_section}

## Current touched files (full content)

{current_files_section}

## Staged diff

{diff_text}

## Changed files

{changed_files}

{rebuttal_section}{review_history_section}
{task_evidence_section}
"""


CHANGED_FILES_ARE_HEADINGS = "Every touched path is a `###` heading under \"Current touched files\" above."


def assemble_packet_prompt(*, layer: str, checklist_section: str, governance: Any, goal_section: str,
                           scope_section: str, files_section: str, diff_text: str, changed_files: str,
                           rebuttal_section: str = "", review_history_section: str = "",
                           task_evidence_section: str = "", words_section: str = "") -> Tuple[str, int]:
    """The packet seat's Part-1 prompt: ``(prompt, stable_prefix_len)``. The stable
    governance prefix is byte-identical across rounds and becomes the cache-marked
    block; the change-class governance block opens the dynamic half."""
    from ouroboros.tools.review_helpers import CRITICAL_FINDING_CALIBRATION, anti_pattern_lock_guard, review_preamble
    from ouroboros.triad_review import REVIEW_JSON_ARRAY_CONTRACT

    stable_inline = str(getattr(governance, "stable_inline", "") or "")
    paths = [path.strip() for path in changed_files.splitlines() if path.strip()]
    if paths and all(f"\n### {path}\n" in f"\n{files_section}" for path in paths):  # each already a file heading
        changed_files = CHANGED_FILES_ARE_HEADINGS
    tail = "\n\n".join(part for part in (str(getattr(governance, "selected_inline", "") or ""),
                                          str(getattr(governance, "navigation", "") or "")) if part.strip())
    stable = PACKET_TEMPLATE_STABLE.format(
        preamble=review_preamble(layer), critical_calibration=CRITICAL_FINDING_CALIBRATION,
        json_contract=REVIEW_JSON_ARRAY_CONTRACT, anti_pattern_lock_guard=anti_pattern_lock_guard(layer),
        checklist_section=checklist_section,
    ) + (f"\n{stable_inline}\n" if stable_inline.strip() else "")
    dynamic = (f"{tail}\n\n" if tail else "") + PACKET_TEMPLATE_DYNAMIC.format(
        goal_section=goal_section, scope_section=scope_section,
        current_files_section=files_section + ("\n\n" + words_section if words_section else ""),
        rebuttal_section=rebuttal_section, review_history_section=review_history_section,
        diff_text=diff_text, changed_files=changed_files, task_evidence_section=task_evidence_section,
    )
    return stable + "\n" + dynamic, len(stable) + 1


def change_brief_words(layer: str, *, packet: bool = True, retrieving: bool = True) -> Tuple[list, list, list]:
    """``(every seat, packet, retrieving)``: what the review contract (``commit_gate.commit_review_contract_fingerprint``)
    counts of the change brief on ``layer``, a delivery's part built only when ``packet`` / ``retrieving`` seats sit:
    each owner's seat-visible text rendered over fixed placeholder data in its branches, a round-dependent section in
    every round, and on the body the diff pulse's judgment question and growth rule. The subject, the author's words,
    host records (the pulse's counts and paths too) and guide bodies are data; the session and native wrappers are
    their owners' (``seat_brief_material``)."""
    from types import SimpleNamespace

    from ouroboros.owner_words import reviewer_words_material
    from ouroboros.review_words import words_material
    from ouroboros.preflight_receipts import execution_material
    from ouroboros.reference_books import BOOK_GROWTH_RULE, CHAPTER_BAND_RULE
    from ouroboros.review import DIFF_PULSE_QUESTION
    from ouroboros.review_evidence import evidence_material
    from ouroboros.review_history_brief import history_material
    from ouroboros.tools.plan_delivery import plan_of_work_material
    from ouroboros.tools.review_brief_coupling import retrieving_material
    from ouroboros.tools.review_change import wave_label_material
    from ouroboros.tools.review_file_pack import pack_exclusion_note, pack_omission_note
    from ouroboros.tools.review_helpers import intent_material
    from ouroboros.tools.review_multi_model import packet_head_material
    from ouroboros.tools.review_prompt_text import round_material
    from ouroboros.tools.review_subject import managed_material

    every = [*intent_material(), *wave_label_material(), *round_material(), *history_material(), *words_material(),
             *reviewer_words_material(), *execution_material(), *managed_material((True,)), *plan_of_work_material(),
             *((DIFF_PULSE_QUESTION, BOOK_GROWTH_RULE, CHAPTER_BAND_RULE) if layer == "body" else ())]
    if not packet:
        return every, [], [*retrieving_material(layer), *evidence_material(("session", "native")),
                           *managed_material((False,))] if retrieving else []
    governance = SimpleNamespace(stable_inline="⟨governance⟩", selected_inline="⟨governance⟩", navigation="⟨navigation⟩")
    prompt, _stable = assemble_packet_prompt(
        layer=layer, checklist_section="⟨checklist⟩", governance=governance, goal_section="⟨goal⟩", scope_section="⟨scope⟩",
        files_section="⟨files⟩", diff_text="⟨diff⟩", changed_files="⟨paths⟩", rebuttal_section="⟨rebuttal⟩",
        review_history_section="⟨history⟩", task_evidence_section="⟨evidence⟩")
    packet_words = [prompt, *packet_head_material(layer), triad_fit_note(), CHANGED_FILES_ARE_HEADINGS,
                    pack_omission_note(["⟨path⟩"]), pack_exclusion_note(["⟨path⟩"], ["⟨path⟩"]),
                    *evidence_material(("packet",))]
    return every, packet_words, [*retrieving_material(layer), *evidence_material(("session", "native")),
                                 *managed_material((False,))] if retrieving else []


def seat_brief_material(row_plan: dict, *, layer: str, surface: str, shape: str, own: Sequence[str] = (),
                        packet: Optional[Sequence[str]] = None, retrieving: Sequence[str] = (),
                        packet_frames: bool = False) -> list:
    """The seats' requests as the review contract counts them: the surface's own words (``own`` every seat,
    ``packet`` / ``retrieving`` only while a seat of that delivery sits; no ``packet``: the change brief), the
    layer's governance navigation, and the wrapper of each seated delivery with the answer contract of ``shape``
    (``triad_review.default_output_contract``): an agent session per access, a native episode."""
    from ouroboros.review_execution import review_session_output_schema
    from ouroboros.review_native_episode import native_material
    from ouroboros.review_session_preparation import session_material
    from ouroboros.reviewer_slot_config import row_plan_retrieves
    from ouroboros.tools.governance_context import PACKET_DELIVERY, RETRIEVING_DELIVERY, navigation_material
    from ouroboros.tools.review_multi_model import TRIAD_ROLE_HINT
    from ouroboros.triad_review import default_output_contract

    count = len(row_plan.get("models") or [])
    routes = [str(getattr(route, "value", route) or "") for route in row_plan.get("routes") or []]
    accesses = [str(access or "readonly") for access in [*(row_plan.get("session_accesses") or []), *[""] * count]]
    retrieves = [row_plan_retrieves(row_plan, index) for index in range(count)]
    sessions = [accesses[index] for index in range(count) if retrieves[index] and routes[index] == "agent_session"]
    if packet is None:  # the change brief, its seated deliveries' parts only
        every, packet, triad_retrieving = change_brief_words(layer, packet=not all(retrieves), retrieving=any(retrieves))
        own, retrieving = [*own, *every], [*retrieving, *triad_retrieving]
    contract, brief = default_output_contract(shape), list(own)
    if not all(retrieves):
        brief += [*packet, *navigation_material(layer, PACKET_DELIVERY, packet_frames=packet_frames)]
    if any(retrieves):
        brief += [TRIAD_ROLE_HINT, *retrieving, *navigation_material(layer, RETRIEVING_DELIVERY)]
    if sessions:
        brief += session_material(surface, contract, review_session_output_schema(surface, shape), sessions)
    if len(sessions) < sum(retrieves):
        brief += native_material(surface, contract)
    return brief


def source_root_for(ctx: Any, task_evidence: dict) -> str:
    """The data root a paged brief source is stored under, or ``""``.

    It is the root the seat's OWN reader resolves: the canonical task data root,
    which is what the commit-review evidence view already records and what a
    native episode reads as ``policy["native_data_root"]``. A context with no
    resolvable data plane has nowhere to page to, and the brief inlines instead.
    """
    recorded = str((task_evidence or {}).get("data_root") or "").strip()
    if recorded:
        return recorded
    try:
        from ouroboros.tool_access import canonical_data_root

        return str(canonical_data_root(ctx))
    except (AttributeError, OSError, TypeError, ValueError):
        return ""


def seat_vectors(row_plan: dict) -> dict:
    """The plan with its ``parts`` vector complete: a row without one is asked by
    ``review_ledger.seat_parts`` (retrieving → both parts, packet → ``change``)."""
    from ouroboros.review_ledger import seat_parts
    from ouroboros.reviewer_slot_config import row_plan_retrieves

    plan = dict(row_plan)
    parts = list(plan.get("parts") or [])
    for index in range(len(plan.get("models") or [])):
        if index >= len(parts) or not parts[index]:
            while len(parts) <= index:
                parts.append(())
            parts[index] = seat_parts({"retrieves": row_plan_retrieves(plan, index)})
    plan["parts"] = [tuple(p) for p in parts]
    return plan


def retrieving_brief_for_seat(*, review_root: Any, governance_root: Any, path_subject: Any, managed_subject: Any,
                              diff_text: Optional[str], layer: str, checklist_section: str, commit_message: str,
                              intent: Any, parts: Sequence[str], delegated: bool, model: str, slot_id: str,
                              session_profile: str = "", use_local: Optional[bool] = None, subagent_id: str = "",
                              task_evidence_section: str = "", drive_root: Any = None, task_id: str = "",
                              source_root: str = "", review_words: Any = None, history_root: Any = None,
                              index_tree: str = "") -> Tuple[str, dict]:
    """ONE retrieving seat's two-part brief and its manifest, from the subject's
    frozen trees: the touched paths, the candidate tree identity and the
    change-relative required-source manifest are computed here, the text by
    ``review_brief_coupling.build_retrieving_brief``."""
    from ouroboros.tools.review_brief_coupling import BriefInputs, build_retrieving_brief
    from ouroboros.tools.scope_required_sources import (
        required_sources_ref, scope_required_sources, staged_touched_paths, touched_manifest,
    )

    repo_dir = pathlib.Path(review_root)
    touched = staged_touched_paths(repo_dir, path_subject)
    tree_sha = str(getattr(path_subject, "staged_tree", "") or index_tree or "")
    rows = scope_required_sources(repo_dir, touched, staged_tree_sha=tree_sha, subject=path_subject, layer=layer)
    return build_retrieving_brief(repo_dir, BriefInputs(
        commit_message=commit_message, intent=intent,
        drive_root=pathlib.Path(drive_root) if drive_root else None,
        governance_repo_dir=pathlib.Path(governance_root) if governance_root else None,
        managed_subject=managed_subject, diff_text=diff_text, review_words=review_words,
        task_evidence_section=task_evidence_section,
        required_sources=rows, required_sources_ref=required_sources_ref(rows, staged_tree_sha=tree_sha),
        touched_manifest=touched_manifest(repo_dir, touched, tree_sha=tree_sha), touched_paths=tuple(path for _s, path in touched),
        layer=layer, checklist_section=checklist_section, parts=tuple(parts), delegated=delegated, model=model,
        slot_id=slot_id, session_profile=session_profile, use_local=use_local, task_id=task_id, source_root=source_root,
        history_root=history_root, subagent_id=subagent_id))


BRIEF_PREPARATION_FAILED_EVENT = "review_brief_preparation_failed"


def emit_brief_preparation_failure(ctx: Any, *, slot_id: str, model: str, parts: Sequence[str], exc: BaseException) -> None:
    """Seat-local preparation evidence, not a verdict: one durable row in the
    task's events log, whose normal sink forwards it live. Best-effort — a
    logging failure never changes the typed assembly block the gate returns."""
    from ouroboros.utils import append_jsonl, utc_now_iso

    logs = getattr(ctx, "drive_logs", None)
    if not callable(logs):
        return
    try:
        append_jsonl(logs() / "events.jsonl", {
            "ts": utc_now_iso(), "type": BRIEF_PREPARATION_FAILED_EVENT,
            "task_id": str(getattr(ctx, "task_id", "") or ""), "slot_id": str(slot_id), "model": str(model),
            "parts": list(parts), "status": "error", "failure_phase": "context",
            "failure_code": "context_unavailable", "reason": str(exc)})
    except Exception:
        pass


def prepare_retrieving_seats(ctx: Any, row_plan: dict, models: list, row_routes: list, *,
                             target_repo, governance_root, subject, frozen, diff_text: str, layer: str,
                             checklist_section: str, commit_message: str, goal: str, scope: str,
                             review_rebuttal: str, owner_words: str, task_evidence: dict,
                             preflight_execution: Optional[dict] = None, diff_pulse: str = "", review_words: Any = None,
                             index_tree: str = "") -> tuple:
    """Every retrieving seat receives ITS OWN two-part brief (Part 1 the change,
    Part 2 the coupling questions; a coupling-only seat answers Part 2 alone),
    sized to the seat's own first-send bound. Returns ``(row_plan,
    retrieving_manifests, brief_texts, failure)``: the row vectors carry the
    brief and its answer policy per seat, ``brief_texts`` keeps every distinct
    brief by sha for the durable wave record, and ``failure`` is ``None`` or
    ``(slot_id, exc)`` — the seat whose brief could not be built, already
    recorded as seat-local preparation evidence; the gate turns it into the
    whole wave's typed assembly block (one wave, so one seat's missing context
    dispatches nothing). Model-control exceptions propagate before logging.
    ``preflight_execution`` is the wave's frozen exhibit and ``diff_pulse`` the
    subject's growth since its contribution base, inside every brief before its size
    and sha are taken."""
    from ouroboros.preflight_receipts import execution_section
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.reviewer_slot_config import row_plan_retrieves
    from ouroboros.tools.review_brief_coupling import BriefIntent
    from ouroboros.triad_review import REVIEW_JSON_ARRAY_CONTRACT, REVIEW_TWO_PART_OBJECT_CONTRACT

    row_plan = dict(row_plan)
    session_tasks, session_policies, brief_shas = [""] * len(models), [None] * len(models), [""] * len(models)
    actors = row_plan.get("subagent_ids") or []
    brief_texts: dict = {}
    retrieving_manifests: list = []
    path_subject = subject if subject is not None else frozen
    intent = BriefIntent(goal=goal, scope=scope, review_rebuttal=review_rebuttal,
                         review_history=getattr(ctx, "_review_dispute_history", None) or list(ctx._review_history or []),
                         coupling_history=list(getattr(ctx, "_coupling_review_history_rounds", None) or []),
                         owner_words=owner_words, preflight_execution=execution_section(preflight_execution),
                         diff_pulse=diff_pulse)
    for i in range(len(models)):
        if not row_plan_retrieves(row_plan, i):
            continue
        parts = tuple(row_plan["parts"][i])
        delegated = row_routes[i] is ReviewRouteKind.AGENT_SESSION
        try:
            text, manifest = retrieving_brief_for_seat(
                review_root=target_repo, governance_root=governance_root, path_subject=path_subject,
                managed_subject=subject, diff_text=diff_text, layer=layer, checklist_section=checklist_section,
                commit_message=commit_message, intent=intent, parts=parts, delegated=delegated,
                model=models[i], slot_id=str(row_plan["slot_ids"][i]), subagent_id=str(actors[i]) if i < len(actors) else "",
                session_profile=str(row_plan["session_profiles"][i] or ""), use_local=row_plan["use_local"][i],
                drive_root=getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None),
                task_id=str(getattr(ctx, "task_id", "") or "") or "commit_review",
                source_root=source_root_for(ctx, task_evidence), review_words=review_words,
                history_root=frozen.spec.root if frozen is not None else target_repo, index_tree=index_tree)
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
            from ouroboros.llm_claudexor import propagate_model_error
            propagate_model_error(exc)
            log.error("Review brief assembly failed for %s: %s", row_plan["slot_ids"][i], exc)
            emit_brief_preparation_failure(ctx, slot_id=str(row_plan["slot_ids"][i]), model=str(models[i]),
                                           parts=parts, exc=exc)
            return row_plan, retrieving_manifests, brief_texts, (str(row_plan["slot_ids"][i]), exc)
        session_tasks[i], brief_shas[i] = text, manifest["sha"]["brief"]
        brief_texts[manifest["sha"]["brief"]] = text
        policy = {"output_contract": REVIEW_TWO_PART_OBJECT_CONTRACT if "coupling" in parts else REVIEW_JSON_ARRAY_CONTRACT}
        if manifest.get("native_required_sources") is not None:
            policy["native_required_sources"] = manifest["native_required_sources"]
            policy["native_required_sources_ref"] = manifest.get("native_required_sources_ref") or {}
        if manifest.get("native_data_root"):
            policy["native_data_root"] = manifest["native_data_root"]
        session_policies[i] = policy
        retrieving_manifests.append({"slot_id": str(row_plan["slot_ids"][i]), **{
            k: manifest.get(k) for k in ("delivery", "parts", "diff_delivery", "diff_source", "history_views", "first_send_chars",
                                         "first_send_bound", "brief_chars", "governance_manifest", "repository_index",
                                         "sha")}})
    row_plan.update(session_tasks=session_tasks, session_policies=session_policies, brief_shas=brief_shas)
    return row_plan, retrieving_manifests, brief_texts, None


def build_two_part_brief(frozen_subject: Any, seat: Any, *, layer: Optional[str] = None, goal: str = "",
                         scope: str = "", author_questions: Sequence[str] = (), commit_message: str = "",
                         review_rebuttal: str = "", review_history: Sequence[dict] = (),
                         coupling_history: Sequence[dict] = (), owner_words: str = "",
                         task_evidence_section: str = "", drive_root: Any = None, task_id: str = "",
                         source_root: str = "", coupling_only: bool = False,
                         preflight_execution: Optional[dict] = None, attempts_root: Any = None) -> dict:
    """The brief ONE seat would receive for a frozen subject — pure over the
    subject, callable outside the gate (step R).

    ``frozen_subject`` is a ``review_subject.FrozenSubject`` (its ``review_root``
    is read, its ``spec.governance_root`` governs, its ``diff_text`` is the
    change); ``seat`` is a ``ReviewSlot``/``ConfiguredReviewerSlot``-like object or a
    row dict (``slot_id``, ``model``, ``route``, ``retrieves``, ``subagent_id``,
    ``session_profile``, ``use_local``). ``author_questions`` ride the goal
    section as the author's own questions to the panel. Returns ``{"system",
    "user", "parts", "sha", "delivery", "manifest", "stable_prefix_len"}``:
    ``system`` is the whole brief text a seat is sent (the packet prompt behind
    the constitutional head for a packet seat, the two-part brief for a
    retrieving seat), ``user`` the one user turn every seat opens with, ``sha``
    = ``{"brief", "change_prompt_sha", "coupling_brief_sha"}``.
    ``preflight_execution`` is the frozen test execution exhibit a gate wave renders; the
    pulse uses the wave's reader; live measurements are not bound to the subject. The reviewing work's plan
    (``plan_delivery.plan_of_work_section``) is not among its inputs. A retrieving seat's paged and
    history sources are stored under ``source_root``, by default the canonical ``drive_root`` the gate uses.
    """
    from ouroboros.review_ledger import seat_parts
    from ouroboros.tools import review as _rv
    from ouroboros.tools.review_brief_coupling import BriefIntent
    from ouroboros.tools.review_helpers import (
        build_rebuttal_section, build_scope_section, goal_forms, goal_with_author_questions, review_subject_pulse)
    from ouroboros.tools.review_multi_model import TRIAD_USER_TURN, triad_api_messages
    from ouroboros.review_records import ReviewSlot
    from ouroboros.review_history import wave_preparation
    from ouroboros.review_history_brief import history_choice, packet_reader, shortened

    def _field(name: str, default: Any = "") -> Any:
        if isinstance(seat, dict):
            return seat.get(name, default)
        return getattr(seat, name, default)

    layer = str(layer or getattr(frozen_subject.spec, "layer", "") or "body")
    review_root = pathlib.Path(frozen_subject.review_root)
    governance_root = pathlib.Path(frozen_subject.spec.governance_root or review_root)
    parts = tuple(seat_parts(seat, coupling_only=coupling_only))
    checklist_section = _rv._load_checklist_section(layer)
    # The author's questions and the prior rounds are rendered by the owners the
    # gate and review_change use (D5-004): the text here IS the text a seat is sent.
    from ouroboros.preflight_receipts import execution_section

    goal_text, execution = goal_with_author_questions(goal, author_questions), execution_section(preflight_execution)
    pulse = review_subject_pulse(review_root, layer, frozen_subject.managed, frozen_subject)
    goals = goal_forms(goal_text, scope, commit_message, owner_words, preflight_execution, pulse)
    scope_section = build_scope_section(scope)
    rebuttal_section = build_rebuttal_section(review_rebuttal)
    # The task's one dispute, found as the gate prepares a new wave (cold: the ledger index and the task's own folder
    # ``attempts_root``, its comparison computed); a prepared or paid history passes as it was given.
    if not (isinstance(review_history, dict) and review_history.get("kind") == "review_dispute_history"):
        review_history = wave_preparation(None, frozen_subject, review_history, drive=drive_root, own=attempts_root,
                                          task=task_id, surface=str(frozen_subject.spec.surface or "change"))
    choice = history_choice(review_history, drive_root=drive_root, repo_root=frozen_subject.spec.root, task_id=task_id,
                            reader=packet_reader)  # the packet branch below; a retrieving seat builds its own readers
    history_section = choice["whole"]  # every round whole unless the seat cannot hold them (A2_REWORK 12)
    model, slot_id = str(_field("model") or ""), str(_field("slot_id") or "")
    route = _field("route", None)
    delegated = str(getattr(route, "value", route) or "") == "agent_session"
    # Even a live reader owes the pinned sources, not whatever the index gives now.
    path_subject = frozen_subject.managed if frozen_subject.managed is not None else frozen_subject
    intent = BriefIntent(goal=goal_text, scope=scope, review_rebuttal=review_rebuttal, review_history=review_history,
                         coupling_history=list(coupling_history or []), owner_words=owner_words,
                         preflight_execution=execution, diff_pulse=pulse)
    if "coupling" in parts:
        text, manifest = retrieving_brief_for_seat(
            review_root=review_root, governance_root=governance_root, path_subject=path_subject,
            managed_subject=frozen_subject.managed, diff_text=frozen_subject.diff_text, layer=layer,
            checklist_section=checklist_section, commit_message=commit_message, intent=intent, parts=parts,
            delegated=delegated, model=model, slot_id=slot_id, session_profile=str(_field("session_profile") or ""),
            subagent_id=str(_field("subagent_id") or ""),
            use_local=_field("use_local", None), task_evidence_section=task_evidence_section, drive_root=drive_root,
            task_id=task_id, source_root=source_root or str(drive_root or ""),  # the gate's root by default (Astra RA4D)
            review_words=frozen_subject.review_words, history_root=frozen_subject.spec.root)
        return {"system": text, "user": TRIAD_USER_TURN, "parts": list(parts), "sha": manifest["sha"],
                "delivery": "retrieving", "manifest": manifest, "stable_prefix_len": 0}
    # A packet seat: the assembled change evidence, fit to the seat's window.
    from ouroboros.tools.review_file_pack import pack_omission_note, triad_pack_exclusions
    from ouroboros.review_words import section_budget

    words = frozen_subject.review_words

    # A managed resolution reviews its delta and its conflict anchors, as the gate does (``touched_paths``).
    touched_paths = frozen_subject.managed.touched_paths() if frozen_subject.managed is not None else [
        path for _status, path in frozen_subject.name_status]
    slot = ReviewSlot(slot_id=slot_id, model=model, session_profile=str(_field("session_profile") or ""),
                      use_local=_field("use_local", None))
    words_section = words.render(section_budget(_rv._triad_governance_usable_window([model], [slot])))
    managed = frozen_subject.managed
    pack = {"represent_binary": managed is not None, "m0_tree": getattr(managed, "m0_tree", "") or "",
            "staged_tree": getattr(managed, "staged_tree", "") or "", "exclude_paths": set()}
    carries = pack_carries(review_root, touched_paths, pack, tree=frozen_subject.tree_sha)
    governance = _rv._triad_governance_context(
        None, touched_paths, checklist_section, [model], [slot], governance_root=governance_root, layer=layer,
        subject_root=review_root if layer != "body" else None, review_words=words, full_files=carries)
    pack["exclude_paths"], exclusion_note = (set(), "") if managed is not None else triad_pack_exclusions(
        review_root, touched_paths, prefix_texts=dict(governance.inline_whole_documents), files=pack["files"])
    files_section, omitted = carries.section()
    if omitted:
        files_section += f"\n\n{pack_omission_note(omitted)}"
    if exclusion_note:
        files_section += f"\n\n{exclusion_note}"
    changed = "\n".join(touched_paths)

    def _assemble(files: str, diff: str) -> Tuple[str, int]:
        return assemble_packet_prompt(
            layer=layer, checklist_section=checklist_section, governance=governance, goal_section=goals.text,
            scope_section=scope_section, files_section=files or "(no touched files could be read)", diff_text=diff,
            changed_files=changed, rebuttal_section=rebuttal_section, review_history_section=history_section,
            task_evidence_section=task_evidence_section, words_section=words_section)

    def _compact_words():
        nonlocal words_section
        words_section = words.omission()
    if words_section:
        _assemble.compact_optional_evidence = _compact_words
    _assemble.compact_tests_exhibit = goals.shorten  # the ladder's first step, before anything is cut

    def _shorten(reason: str) -> None:
        nonlocal history_section
        history_section, _assemble.shorten_history = shortened(choice, reason), None
    _assemble.shorten_history = _shorten if choice["choice"] else None

    def _fallback():  # the older selection, with the compactions undone: the words and the exhibit may fit beside it
        nonlocal governance, words_section
        governance, words_section, goals.text = governance.fallback, full_words, goals.whole
    full_words = words_section
    _assemble.fallback = _fallback if getattr(governance, "fallback", None) else None

    def _settle(candidate):  # the fit ladder's word on the governance: without full files, then settled by fit
        nonlocal governance
        governance = candidate
    _assemble.governance, _assemble.settle = (lambda: governance), _settle

    prompt, stable_len, fit_error = fit_triad_prompt(
        [model], _assemble, files_section, frozen_subject.diff_text, changed, str(review_root), ctx=None,
        subject=managed, slots=[slot],
        compact_diff=lambda: frozen_subject.render_prompt_diff(0))
    if fit_error:
        raise ValueError(fit_error)
    messages, _bible = triad_api_messages(prompt, stable_len, TRIAD_USER_TURN, layer=layer)
    system = "".join(str(block.get("text") or "") if isinstance(block, dict) else str(block)
                     for block in (messages[0]["content"] if isinstance(messages[0]["content"], list) else [messages[0]["content"]]))
    sha = hashlib.sha256(system.encode("utf-8")).hexdigest()
    return {"system": system, "user": TRIAD_USER_TURN, "parts": list(parts),
            "sha": {"brief": sha, "change_prompt_sha": sha, "coupling_brief_sha": ""},
            "delivery": "packet", "manifest": {"governance_manifest": list(governance.manifest), "prompt_chars": len(prompt)},
            "stable_prefix_len": stable_len}


def commit_gate_paid_seats(prepared, exited) -> list:
    """The PAID seats of one commit-gate wave, priced before the first paid call.
    A paid seat is an api row — a packet seat OR a native inspection episode —
    whose every send is a ``reserve_attempt`` on the ledger; an agent-session row
    rides the owner's subscription (its ledger row is written at settlement, never
    reserved) and is not priced. Each seat carries the exact chars of the send its
    substrate opens with (the packet's message pair; a native episode's first send:
    instructions, its OWN two-part brief and tool schemas — later rounds reserve
    themselves), that send's output reservation (the route's known maximum), locality
    and tier (``usage_admission.review_seat_envelope``): priced as ``reserve_attempt`` will."""
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_native_episode import native_first_send_chars
    from ouroboros.review_records import panel_reporting_surface
    from ouroboros.reviewer_window import reviewer_window_binding
    from ouroboros.reviewer_slot_config import row_plan_retrieves
    from ouroboros.tools.review_multi_model import (
        TRIAD_ROLE_HINT, TRIAD_USER_TURN, review_output_allowance, triad_api_messages,
    )
    from ouroboros.triad_review import REVIEW_TWO_PART_OBJECT_CONTRACT
    from ouroboros.review_evidence import commit_review_evidence_section
    from ouroboros.review_frames import frames_section
    from ouroboros.usage_admission import review_seat_envelope

    if exited or not prepared:
        return []
    row_plan = prepared.get("row_plan") or {}
    models = list(prepared.get("models") or row_plan.get("models") or [])
    routes = list(prepared.get("routes") or row_plan.get("routes") or [])
    slot_ids = list(row_plan.get("slot_ids") or [])
    actors = row_plan.get("subagent_ids") or []
    tasks, policies = list(row_plan.get("session_tasks") or []), list(row_plan.get("session_policies") or [])
    profiles, local, tiers = (list(row_plan.get(key) or [])
                              for key in ("session_profiles", "use_local", "processing_preferences"))
    seats, packet_chars = [], None
    # A packet seat's send also carries the author's frozen frames as images (``review_frames.frames_for_send``);
    # the text measured below does not hold them, so such a seat says how many its bound leaves out.
    frame_images = sum(frame.get("status") == "frozen" for frame in (prepared.get("authored_frames") or {}).get("frames") or ())
    for index, model in enumerate(models):
        route = routes[index] if index < len(routes) else "api_chat"
        slot_id = str(slot_ids[index] if index < len(slot_ids) else f"slot_{index + 1}")
        if str(getattr(route, "value", route) or "") == ReviewRouteKind.AGENT_SESSION.value:
            continue
        if retrieving := row_plan_retrieves({**row_plan, "routes": routes}, index):
            task = str(tasks[index] if index < len(tasks) else "") or str(prepared.get("session_task") or "")
            if prepared.get("task_evidence"):
                task += "\n\n" + commit_review_evidence_section(prepared["task_evidence"], delivery="native")
            if prepared.get("authored_frames"):  # measured as the fan-out appends it (review_multi_model._query_model)
                task += "\n\n" + frames_section(prepared["authored_frames"], delivery="native")
            policy = (policies[index] if index < len(policies) else None) or {}
            chars = native_first_send_chars(
                str(prepared.get("target_repo") or ""), surface="multi_model_review", role_hint=TRIAD_ROLE_HINT,
                slot_id=slot_id, session_task=task, output_contract=REVIEW_TWO_PART_OBJECT_CONTRACT,
                required_sources_ref=(policy.get("native_required_sources_ref") or {}
                                      if "native_required_sources" in policy else None))
        else:
            if packet_chars is None:
                messages, _ = triad_api_messages(
                    str(prepared.get("prompt") or ""), int(prepared.get("stable_prefix_len") or 0), TRIAD_USER_TURN,
                    layer=str(prepared.get("layer") or "body"))
                packet_chars = len(json.dumps({"messages": messages}, ensure_ascii=False, default=str))
            chars = packet_chars
        binding = reviewer_window_binding({"slot_id": slot_id, "session_profile": profiles[index] if index < len(profiles) else "",
                                           "use_local": local[index] if index < len(local) else None,
                                           "subagent_id": actors[index] if index < len(actors) else ""})
        assigned = row_plan.get("parts") or []
        surface = panel_reporting_surface(assigned[index] if index < len(assigned) else [])
        seats.append({"surface": surface, "slot_id": slot_id, "model": str(model or ""), "prompt_chars": chars,
                      **({"frame_images": frame_images} if frame_images and not retrieving else {}),
                      "max_completion_tokens": review_output_allowance(str(model or ""), **binding),
                      **review_seat_envelope(slot_id, str(model or ""), use_local=local[index] if index < len(local) else None,
                                             processing_preference=tiers[index] if index < len(tiers) else None)})
    return seats


def admit_commit_gate_wave(ctx, seats) -> str | None:
    """Money admission of one commit-gate wave (owner decision 2026-09-05, on
    the known-spend rule of #1487): before ANY seat is dispatched, KNOWN spend
    must be below every fence ``reserve_attempt`` enforces (the global
    TOTAL_BUDGET, root and original group fences). The seats' summed reservation
    bounds are disclosed, not an earlier refusal; a fence reached mid-wave
    refuses the remaining seats at their own reservation with truthful custody.
    Returns the typed refusal text ($0, nothing dispatched) naming the binding
    axis, or None; fail-open on unknowns like the task-level surfaces that
    already ride ``review_wave_budget_gate``. A worker's tariff cache is its own:
    at a reached limit the wave reads, on this thread, the tariff of each seat
    it cannot price before refusing (``fetch_tariffs``), as each seat's
    reservation would; a funded wave reads none (#5062)."""
    if not seats:
        return None
    from ouroboros.review_substrate import review_usage_category
    from ouroboros.tools import review_helpers as rh

    uncounted = {f"{seat['surface']}:{seat['slot_id']}": seat["frame_images"] for seat in seats if seat.get("frame_images")}
    # Each seat is priced under the usage scope its substrate will SEND under
    # (surface category + slot), so its bound reads the seat's own observed
    # cache split — never the caller's warm transcript split.
    admission = rh.review_wave_budget_gate(
        ctx, surface="commit_gate",
        models=[seat["model"] for seat in seats],
        prompt_chars=[seat["prompt_chars"] for seat in seats],
        max_completion_tokens=[seat["max_completion_tokens"] for seat in seats],
        categories=[review_usage_category(seat["surface"]) for seat in seats],
        slot_ids=[seat["slot_id"] for seat in seats],
        processing_preferences=[seat.get("processing_preference", "") for seat in seats],
        use_local=[seat.get("use_local") for seat in seats],
        fetch_tariffs=True,
        extra={"seats": [f"{seat['surface']}:{seat['slot_id']}" for seat in seats],
               **({"uncounted_frame_images": uncounted} if uncounted else {})},
    )
    if admission is None:
        return None
    if (authority := rh.review_wave_authority_clause(admission)) is not None:
        return ("⚠️ REVIEW_BLOCKED: Review wave declined before dispatch ($0 spent). "
                f"Refused because {authority[0]}; no budget exhaustion was claimed. "
                f"No reviewer seat of the wave was dispatched: {authority[1]}, then retry this review.")
    from ouroboros._usage_money import known_room
    from ouroboros.cost_projection import uncounted_money_text, usd_text

    def usd(value):
        return "unknown" if value is None else usd_text(float(value), decimals=6)

    _beside = lambda facts, prefix="": f" ({text}; not counted)" if (text := uncounted_money_text(facts, decimals=6, prefix=prefix)) else ""  # noqa: E731,E501
    bounds = list(admission.get("slot_bounds") or []) + [None] * len(seats)
    wave, remaining = admission.get("estimated_wave_usd"), admission.get("remaining_usd")
    limit, known = admission.get("limit_usd"), admission.get("known_usd")
    root_remaining = None if limit is None or known is None else max(0.0, float(known_room(limit, known)))
    axes = list(admission.get("binding_axes") or ([admission["binding_axis"]] if admission.get("binding_axis") else []))
    global_rem = admission.get("global_remaining_usd")
    global_fence = (f"the global budget TOTAL_BUDGET {usd(admission.get('global_limit_usd'))}: "
                    f"known spend={usd(admission.get('global_known_usd'))} across every task{_beside(admission, 'global_')}, "
                    f"remaining={usd(global_rem if 'global' in axes and len(axes) > 1 else remaining)}")
    work_fence = (f"the {rh.review_wave_work_fence(admission, usd(limit))}: known spend={usd(known)}{_beside(admission)}, "
                  f"remaining={usd(root_remaining if len(axes) > 1 else remaining)}")
    if "global" in axes and any(axis in {"root", "group"} for axis in axes):
        fence = " and ".join(global_fence if axis == "global" else work_fence for axis in axes if axis in {"global", "root", "group"})
    elif "global" in axes:
        fence = f"{global_fence}; the per-task budget fence {usd(limit)} alone would leave {usd(root_remaining)}"
    elif global_rem is None or float(global_rem) > 1e-9:
        fence = f"{work_fence}; the global budget {usd(admission.get('global_limit_usd'))} alone would leave {usd(global_rem)}"
    else:
        fence = work_fence
    remedy = rh.review_wave_binding_fence(admission)[1]
    return (
        "⚠️ REVIEW_BLOCKED: Review wave declined before dispatch ($0 spent). "
        f"Known spend has reached {fence}. The wave's reservation upper bound would have been {usd(wave)} ("
        + "; ".join(f"{s['surface']}:{s['slot_id']} {s['model']} {usd(bounds[i])}" for i, s in enumerate(seats))
        + ")." + (" That bound prices the packet's text: the images of the author's frames these seats would also be "
                  f"sent are not counted in it ({', '.join(f'{seat}: {count}' for seat, count in uncounted.items())})."
                  if uncounted else "")
        + f" No reviewer seat of the wave was dispatched: {remedy}, then retry this review."
    )


def managed_update_wave_inputs() -> dict:
    """One resolver commit-review wave, at the packs' worst-case input and output caps."""
    from ouroboros.review_substrate import review_usage_category
    from ouroboros.reviewer_slot_config import review_pool_slots
    from ouroboros.tools.review_helpers import REVIEW_PROMPT_TOKEN_BUDGET
    from ouroboros.tools.review_multi_model import _review_output_budget
    from ouroboros.usage_admission import review_slot_wave_fields

    return {**review_slot_wave_fields(review_pool_slots()), "root_task_id": "managed-update-admission",
            "categories": review_usage_category("commit_review"), "prompt_chars": REVIEW_PROMPT_TOKEN_BUDGET * 4,
            "max_completion_tokens": _review_output_budget()}


def managed_update_wave_estimate(remaining_usd: float) -> dict:
    """Disclose the priced subtotal and unpriced API seats beside the known room. Only known spend gates Update."""
    from ouroboros.usage_admission import review_wave_admission

    wave = managed_update_wave_inputs()
    event: dict = {"type": "managed_update_wave_estimate", "estimated_wave_usd": None,
                   "exceeds_known_remaining": False, "unpriced_slots": 0,
                   "session_slots": wave["session_slots"], "remaining_usd": float(remaining_usd)}
    if not wave["models"]:
        return event
    try:
        estimate = review_wave_admission(**wave, remaining_usd_override=float(remaining_usd))
    except Exception as exc:
        log.debug("assisted admission wave estimate failed", exc_info=True)
        return {"type": "managed_update_wave_estimate_failed", "remaining_usd": float(remaining_usd),
                "error": f"{type(exc).__name__}: {exc}"}
    total = estimate.get("estimated_wave_usd")
    event["unpriced_slots"] = len(wave["models"]) if total is None else int(estimate.get("unpriced_slots") or 0)
    if total is not None:
        event["estimated_wave_usd"] = total
        event["exceeds_known_remaining"] = float(total) > float(remaining_usd) + 1e-9
    return event


def commit_checking_source(ctx: Any, row_plan: dict, target_repo: Any, frozen: Any) -> dict:
    """Freeze the final admitted writable seats' exact subject before dispatch.

    A previously frozen subject keeps its pinned parent/tree and reading root;
    the ordinary commit path checks the index. Readonly/API panels need no copy.
    """
    from types import SimpleNamespace
    from ouroboros.review_checking import frozen_checking_source, wave_checking_source, writable_seat
    from ouroboros.tools import review as _rv

    routes = row_plan["routes"]
    seats = [SimpleNamespace(route=route, session_access=access) for route, access in
             zip(routes, row_plan.get("session_accesses") or [""] * len(routes))]
    data_root = _rv.review_drive_root(ctx)
    return (frozen_checking_source(frozen, data_root=data_root)
            if frozen is not None and any(writable_seat(slot) for slot in seats)
            else wave_checking_source(target_repo, seats, data_root=data_root, subject="index"))
