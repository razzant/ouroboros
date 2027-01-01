"""Post-task self-evolution (V4 envelope + V5 promotion) — owner-gated, LLM-first.

After a qualifying task completes, OPTIONALLY promote one concrete, high-value
self-improvement into the EXISTING gated evolution campaign. The worker writes a
durable request file on the canonical drive; the supervisor's idle tick applies
it via ``start_evolution_campaign`` + enabling evolution, after which the normal
``enqueue_evolution_task_if_needed`` runs the cycle through EVERY safety gate
(idle, restart-verify, budget limit, advanced/pro, owner_chat_id).

Invariants (red-team guards — keep intact):
- The worker NEVER enqueues or enables evolution itself; it only writes a durable
  signal that the gated supervisor tick applies (R1.1).
- Promotion never fires from evolution/deep_self_review/subagent tasks (R1.2
  loop guard), nor on a non-canonical (child) dual-run pass.
- The promotion DECISION is a structured LLM judgment, never keyword/threshold
  (R1.3 / BIBLE P5).
- A promoted item that requires plan review carries that obligation into the
  objective (R4.1 advisory->reviewed boundary).
- Default OFF; only the owner enables the envelope.
- An installed package has no code of its own to evolve: it counts, asks and pays for nothing, and what a
  checkout left in this data (its counter, its request) waits for that checkout.
"""
from __future__ import annotations

import json
import logging
import pathlib
from typing import Any, Dict, Optional

from ouroboros.consciousness_authority import consciousness_origin_metadata, task_disabled_tools
from ouroboros.evolution_fingerprint import _PLAN_REVIEW_SUFFIX
from ouroboros.launch_roots import packaged_body

log = logging.getLogger(__name__)

_REQUEST_REL = "state/post_task_evolution_request.json"
_COUNTER_REL = "state/post_task_evolution_counter.json"
_SKIP_TYPES = frozenset({"evolution", "deep_self_review"})
# DEVELOPMENT "Capability placement" for a mind that chooses an improvement: one wording for the chooser below, which
# sees no other prompt, and for the cycle's own task text.
SMALLEST_MEANS = (
    "Take the smallest means that is enough: a setting (where it is the owner's, propose its value); an external "
    "skill, existing or new, which can also restyle the page; a pinned wording of the interface; a separate client "
    "folder, only to serve a whole client; the core, its built-in skills included, where the cause or a missing "
    "seam lies. An update leaves an external skill alone, but a private edit of the core has to be merged again with "
    "each one."
)


def drop_pending_request(drive_root: Any) -> None:
    """Best-effort delete of any pending post-task promotion request. Called by the
    owner-stop sites (the fast path); the DURABLE backstop against re-arm is the
    ``evolution_owner_stopped`` state flag checked in :func:`apply_pending_request`,
    which also catches a request a worker re-creates after this delete. Never raises."""
    try:
        (pathlib.Path(str(drive_root)) / _REQUEST_REL).unlink(missing_ok=True)
    except Exception:
        pass


def _resolve(value: Any) -> Optional[pathlib.Path]:
    try:
        return pathlib.Path(str(value)).resolve(strict=False)
    except Exception:
        return None


def _is_canonical_run(env: Any, task: Dict[str, Any]) -> bool:
    """True when ``env.drive_root`` is the canonical drive (a shared task, or the
    parent dual-run pass for forked/empty/workspace). Prevents double promotion
    and targets the canonical backlog/campaign."""
    bdr = str(task.get("budget_drive_root") or "").strip()
    if not bdr:
        return True
    a, b = _resolve(bdr), _resolve(getattr(env, "drive_root", ""))
    return bool(a and b and a == b)


def _eligible(task: Dict[str, Any]) -> bool:
    if str(task.get("type") or "") in _SKIP_TYPES:
        return False
    if str(task.get("delegation_role") or "") == "subagent":
        return False
    # ONE fact: a task whose contract withholds toggle_evolution (a consciousness
    # wake-up below Full, and every root it started) may not propose evolution
    # either — otherwise Act would reach a campaign through one indirection.
    if "toggle_evolution" in task_disabled_tools(task):
        return False
    return True


def _parse_every_n(cadence: str) -> int:
    try:
        if ":" in cadence:
            return max(1, int(cadence.split(":", 1)[1].strip()))
    except (ValueError, TypeError):
        pass
    return 1


def _counter_due(drive_root: pathlib.Path, k: int) -> bool:
    path = drive_root / _COUNTER_REL
    n = 0
    try:
        if path.exists():
            n = int(json.loads(path.read_text(encoding="utf-8")).get("n") or 0)
    except Exception:
        n = 0
    n += 1
    try:
        from ouroboros.utils import atomic_write_json

        atomic_write_json(path, {"n": n})
    except Exception:
        pass
    return (n % max(1, k)) == 0


def _loose_json(text: str) -> Optional[Dict[str, Any]]:
    """The decision object in ``text``: each top-level JSON object is decoded from a ``{`` (braces in prose around it
    are not part of it), and the one that carries ``promote`` is the decision; without one, the first object. None
    when no object decodes; ValueError when two decisions do (a draft and a final word, an array of two)."""
    decoder, start, found = json.JSONDecoder(), text.find("{"), []
    while start >= 0:
        try:
            obj, end = decoder.raw_decode(text, start)
        except (ValueError, RecursionError):
            start = text.find("{", start + 1)
            continue
        found.append(obj)
        start = text.find("{", end)
    decisions = [obj for obj in found if "promote" in obj]
    if len(decisions) > 1:
        raise ValueError(f"the post-task chooser's reply holds {len(decisions)} decision objects")
    return (decisions or found or [None])[0]


def _typed_decision(text: str) -> Dict[str, Any]:
    """The chooser's reply as a typed decision: the one decision object the text holds (leniently), its
    types read strictly. ``promote`` is a JSON boolean; ``promote: true`` names a non-empty string
    ``objective``; ``requires_plan_review``, when present, is a boolean (absent: True, so the
    advisory->reviewed boundary holds). Anything else raises, which the post-task stage records as
    ``promotion_failed``; ``promote: false`` is an abstention."""
    obj = _loose_json(text)
    if obj is None:
        raise ValueError("the post-task chooser's reply holds no JSON object")
    promote, objective, review = obj.get("promote"), obj.get("objective"), obj.get("requires_plan_review", True)
    if not isinstance(promote, bool):
        raise ValueError(f"the post-task chooser's 'promote' is not a JSON boolean: {promote!r}")
    if promote and not (isinstance(objective, str) and objective.strip()):
        raise ValueError("the post-task chooser promoted without a non-empty string 'objective'")
    if not isinstance(review, bool):
        raise ValueError(f"the post-task chooser's 'requires_plan_review' is not a JSON boolean: {review!r}")
    return {
        "promote": promote,
        "objective": objective.strip() if isinstance(objective, str) else "",
        "requires_plan_review": review,
        "backlog_id": str(obj.get("backlog_id") or "").strip(),
    }


_DECISION_PROMPT = """You decide whether Ouroboros should run ONE reviewed self-improvement (evolution) cycle now, based on the task it just finished, its improvement backlog and past attempts.

[JUST-FINISHED TASK — host-recorded facts]
{task_facts}

[IMPROVEMENT BACKLOG — the complete authored note while it is active (its structure, statuses and any counts are its author's text), otherwise its archived or missing state]
{backlog}

[SOLVE-CAPABILITY HISTORY — the newest cycles: what is recorded of each, its rounds and cost]
{capability}

[PAST ATTEMPTS — the latest closed attempt at each objective, newest first. The tag says what became of its code, or BLOCKED when its goal was found blocked; the line below says what is recorded of its goal, who judged it and its reviews. Evidence about what happened, not a permanent verdict]
{closed}

[CAMPAIGN ON RECORD — the saved campaign. Its objective stays saved after a pause, a stop or the end of its cycle, so its text alone is no sign of running work]
{campaign}

[OFFICIAL VERSION — as the last check recorded it, with a saved description only where it covers the update on offer; nothing was checked for this question]
{official}

Return ONLY a JSON object:
{{"promote": true|false, "objective": "<one short, self-contained paragraph: what gets better, the smallest sufficient means and a check. For a repeat, give the new reason. Leave implementation planning to the cycle. Empty if not promoting>", "requires_plan_review": true|false, "backlog_id": "<the backlog entry this maps to, as the note names it; else empty>"}}

Rules: set promote=true ONLY for a concrete, high-value improvement that one cycle can reach and check now (a failure that stops happening, a sharper tool, a removed bottleneck), not a broad refactor or speculative platform work. What counts is what gets better: a commit has no worth by itself, and a cycle can meet its goal without one. {means} Do not duplicate a fix already in the official version. Taking an update is the owner's step. Do not propose the recorded campaign's objective while a cycle is attached or its switch is not known to be off: it may still be worked on, and a second proposal would only double it. Proposing any past objective again (absorbed, abandoned, no-op or blocked) needs a reason its earlier outcome does not cover; write that reason into the objective, the only text of yours the cycle gets. If nothing is clearly worthwhile, return promote=false."""


def _closed_objectives_digest(drive_root: pathlib.Path, lines: Optional[list[str]] = None) -> Optional[str]:
    """The latest closed attempt at each objective, newest first, with its recorded facts (``cycle_facts``).

    Built from the STRUCTURED ledger (state/evolution_checkpoints.jsonl), not prose,
    so it cannot rot when prose formatting changes. An attempt is closed when its code was absorbed or
    abandoned, when it ended without a commit (no_op, by itself neither a failure nor a success), or when the
    objective/review axis recorded outcome_tier == "blocked_with_evidence" (hard-blocked).
    A typed review-cap/unavailable stop, or a result review of the task still pending
    in the review ledger, is only this attempt's limit, not a
    permanently closed objective. Its retained task source remains discoverable;
    this readout neither schedules a retry nor resets campaign counters.
    Deduped by the SSOT fingerprint so the same base objective appears once; an attempt whose own objective is
    unknown (``fold_cycle_row``) closes none. "" when nothing.
    """
    import json as _json

    from ouroboros.evolution_checkpoints import checkpoint_lines, cycle_facts, fold_cycle_row
    from ouroboros.evolution_fingerprint import canonical_objective_fingerprint
    from ouroboros.outcomes import (
        ACCEPTANCE_FINALIZED_UNACCEPTED, REASON_REVIEW_CYCLES_EXHAUSTED,
        REASON_REVIEW_QUORUM_UNREACHABLE,
    )

    if lines is None:
        lines = checkpoint_lines(drive_root)
    if not lines:
        return ""
    by_task: Dict[str, Dict[str, Any]] = {}  # in the order the cycles first appear
    for line in lines:
        try:
            row = _json.loads(line)
        except Exception:
            return None
        if not isinstance(row, dict):
            return None
        task_id = str(row.get("task_id") or "")
        if not task_id:
            continue
        info = by_task.setdefault(task_id, {})
        fold_cycle_row(info, row)
        axes = row.get("outcome_axes") if isinstance(row.get("outcome_axes"), dict) else {}
        objective = axes.get("objective") if isinstance(axes.get("objective"), dict) else {}
        review = axes.get("review") if isinstance(axes.get("review"), dict) else {}
        # An old row may carry a task-acceptance decision written before the result review.
        decision = review.get("acceptance_decision") if isinstance(review.get("acceptance_decision"), dict) else {}
        if (objective.get("reason") in {REASON_REVIEW_CYCLES_EXHAUSTED, REASON_REVIEW_QUORUM_UNREACHABLE}
                or (decision.get("status") == ACCEPTANCE_FINALIZED_UNACCEPTED
                    and decision.get("reason") in {REASON_REVIEW_CYCLES_EXHAUSTED, "review_degraded"})):
            info["waiting_for_review"] = True
        if "blocked_with_evidence" in (objective.get("outcome_tier"), review.get("outcome_tier")):
            info["blocked"] = True
    pending = _pending_result_review_tasks(drive_root)
    seen = set()
    out: list = []
    for task_id, info in reversed(list(by_task.items())):  # newest first
        blocked = bool(info.get("blocked"))
        outcome = str(info.get("cycle_outcome") or "")
        waiting = (info.get("waiting_for_review") or task_id in pending) and outcome not in {"absorbed", "abandoned"}
        if not waiting and outcome not in {"absorbed", "abandoned", "no_op"} and not blocked:
            continue
        objective = str(info.get("objective") or "").strip()
        fp = canonical_objective_fingerprint(objective)  # of the stored text, whose plan-review hint has a blank line
        if not fp or fp in seen:
            continue
        seen.add(fp)
        if waiting:
            # The current independently initiated attempt supersedes an older
            # closed attempt of this objective; its history is still in the
            # solve-capability digest, without a permanent "do not reconsider".
            continue
        out.append(f"- [{'BLOCKED' if blocked else outcome.upper()}] " + objective.replace("\n", " ")
                   + f"\n  {cycle_facts(info)}")
    return "\n".join(out)


def _pending_result_review_tasks(drive_root: pathlib.Path) -> set:
    """Tasks whose own result review is still pending, read once from the review
    ledger's hot index (a row count can never exceed the index's byte bound)."""
    try:
        from ouroboros import review_ledger as ledger
        from ouroboros.review_ledger import advisers_only

        rows = ledger.recent_records(drive_root, limit=ledger.INDEX_MAX_BYTES, hot_only=True, surface="result")
    except Exception:
        log.debug("Review ledger unreadable for the closed-objectives digest", exc_info=True)
        return set()
    return {str(row.get("task_id") or "") for row in rows
            if row.get("state") == ledger.STATE_PENDING and not advisers_only(row)}


def _campaign_on_record(drive_root: pathlib.Path) -> str:
    """The saved campaign with what its objective alone does not say: its status, its switch and the cycle attached to
    it. A record that cannot be read is said to be unknown, never that there is no campaign."""
    from ouroboros.evolution_checkpoints import own_objective
    from ouroboros.utils import read_json_strict
    from supervisor.evolution_lifecycle import EVOLUTION_CAMPAIGN_FILE
    from supervisor.state import control_in_copy

    try:
        campaign = read_json_strict(drive_root / EVOLUTION_CAMPAIGN_FILE) or {}
    except OSError as exc:
        return f"(not readable now, {type(exc).__name__}: whether a campaign is open is unknown)"
    objective = str(campaign.get("objective") or "").strip()
    if not objective:
        return "(no campaign on record)"
    known, on = control_in_copy(drive_root / "state" / "state.json", "evolution_mode_enabled")
    cycle, attached = campaign.get("active_transaction"), "no cycle attached"
    if isinstance(cycle, dict) and cycle:
        waits = cycle.get("cycle_outcome") == "waiting_for_restart"
        attached = (f"cycle {cycle.get('task_id')} attached, "
                    + ("no start had adopted its commit when last recorded" if waits else "no end of it recorded"))
        if not own_objective(cycle.get("objective_fp"), objective):
            attached += f", started for another objective ({cycle.get('objective') or 'not recorded'})"
    reason = campaign.get("pause_reason") or campaign.get("completion_reason")
    return (f"Status: {campaign.get('status') or 'not recorded'}{f' ({reason})' if reason else ''}; "
            f"its switch: {('on' if on else 'off') if known else 'unknown'}; {attached}.\nObjective: {objective}")


def _official_version(env: Any, drive_root: pathlib.Path) -> str:
    """What the last check recorded of the official version, for comparison; it starts no check, call or notice.
    A saved description is shown only where its commits are the whole update on offer or a recorded earlier part of
    it, with the range, channel and ref it was written for: another range says nothing about this one."""
    from ouroboros.update_letter import official_update_projection
    from ouroboros.utils import get_git_info

    repo_dir = getattr(env, "repo_dir", None)
    fact = official_update_projection(get_git_info(pathlib.Path(str(repo_dir)))[1] if repo_dir else "",
                                      drive_root=drive_root)
    shown = {key: fact[key] for key in ("status", "error", "status_as_of", "running", "update_channel", "target",
                                        "behind", "ahead", "local_changes") if key in fact}
    letter = fact.get("letter") if isinstance(fact.get("letter"), dict) else {}
    whole = letter.get("description_current") is True
    if whole or letter.get("target_in_offer") is True:
        shown["description"] = {"covers": "the whole update" if whole else "an earlier part of the update",
                                "written_for": letter.get("key"),
                                **{key: letter.get(key) for key in ("target_version", "written_at", "text")}}
    return json.dumps(shown, ensure_ascii=False)


def _task_facts(task: Dict[str, Any], sealed_final: Optional[Dict[str, Any]]) -> str:
    """The finished run's recorded facts: its exact initial text and its sealed outcome.

    The initial text rides whole; a request the route cannot hold fails the stage visibly.
    A split Project root's globalized view deliberately omits it, and this tool-less
    chooser has no reader to reach it, so the prompt says it is unavailable here.
    The sealed outcome rides whole too (``task_finalization.sealed_final_prompt_section``):
    only its artifact manifest is bounded, and it names its omitted count.
    """
    from ouroboros.task_finalization import sealed_final_prompt_section

    text = str(task.get("text") or "")
    initial = (f"Initial text of the run (exact):\n{text}" if text else
               "Initial text of the run: unavailable in this view.")
    sealed = sealed_final_prompt_section(sealed_final) or "Sealed final outcome: not recorded for this run.\n"
    return f"{initial}\n\n{sealed}"


def _decide_promotion(env: Any, task: Dict[str, Any], sealed_final: Optional[Dict[str, Any]],
                      llm_client: Any) -> Optional[Dict[str, Any]]:
    from ouroboros.improvement_backlog import authored_backlog_text
    from ouroboros.evolution_checkpoints import build_solve_capability_digest, checkpoint_lines

    drive_root = pathlib.Path(str(env.drive_root))
    # Without the past attempts a closed objective was suggested again 4-5 times. They come from the structured
    # ledger alone, each objective once by its fingerprint: evidence, not a verdict.
    try:
        lines = checkpoint_lines(drive_root)
        closed = _closed_objectives_digest(drive_root, lines)
    except (OSError, UnicodeError):
        closed = None
    if closed is None:
        log.warning("post_task_evolution: closed-objective history unavailable; abstaining")
        return None
    capability = build_solve_capability_digest(drive_root, whole_objectives=True, lines=lines)
    del lines
    prompt = _DECISION_PROMPT.format(
        task_facts=_task_facts(task, sealed_final), backlog=authored_backlog_text(drive_root),
        capability=capability or "(no evolution-cycle history yet)", closed=closed or "(none)",
        campaign=_campaign_on_record(drive_root), official=_official_version(env, drive_root), means=SMALLEST_MEANS,
    )
    # Failures raise to the post-task stage: an abstention is the chooser's ``promote: false``.
    from ouroboros.llm import LLMClient
    from ouroboros.llm_observability import chat_observed
    from ouroboros.route_choice import following_route
    from ouroboros.route_spec import api_model_named_effort
    from ouroboros.settings_scales import choose_effort

    client = llm_client or LLMClient()
    # Picking the next evolution objective is a high-leverage cognitive decision: Main's route as a
    # following route (its model and local flag), at the evolution role's effort (the range's top unless
    # the owner's range or the selected API model's name says otherwise: a local Main's dormant cloud
    # model names none) and the client's own output budget.
    chooser_model, use_local = following_route("main")
    effort, _source = choose_effort(model_named=None if use_local else api_model_named_effort(chooser_model),
                                    default_top=True)
    resp, usage = chat_observed(
        client,
        drive_root=drive_root,
        task_id=str(task.get("id") or "post_task_evolution"),
        call_type="post_task_evolution_decision",
        model_role="main",
        messages=[{"role": "user", "content": prompt}],
        model=chooser_model,
        use_local=use_local,
        reasoning_effort=effort,
    )
    if usage:
        try:
            from supervisor.state import update_budget_from_usage

            update_budget_from_usage(usage)
        except Exception:
            pass
    return _typed_decision((resp.get("content") or "").strip())


def _write_request(drive_root: pathlib.Path, decision: Dict[str, Any], task: Dict[str, Any]) -> None:
    from ouroboros.utils import utc_now_iso

    req = {
        "schema_version": 1,
        "ts": utc_now_iso(),
        "objective": decision["objective"],
        "requires_plan_review": bool(decision.get("requires_plan_review", True)),
        "backlog_id": decision.get("backlog_id") or "",
        "source": "post_task",
        "origin_task_id": str(task.get("id") or ""),
        # A Full-level consciousness tree proposing evolution keeps its origin, so
        # the campaign and its cycle tasks stay inside the consciousness allowance.
        **consciousness_origin_metadata(task.get("metadata")),
    }
    path = drive_root / _REQUEST_REL
    # Atomic publish: the supervisor polls every tick, so a partial write must
    # never be observable (else it could parse-fail and drop the signal).
    from ouroboros.utils import atomic_write_json

    atomic_write_json(path, req)


def _owner_stopped(drive_root: pathlib.Path) -> bool:
    """True when the owner explicitly stopped evolution: the durable
    ``evolution_owner_stopped`` sentinel, or a received stop — this process's latch,
    the drive campaign's saved stop intent, or the installation's Panic flag (the
    signals :func:`apply_pending_request` honors). The chooser is a PAID model call,
    so a stopped evolution does not pay for the question whether to start (#6668
    defect 2): ``maybe_promote`` looks here BEFORE ``_decide_promotion``. An
    unreadable record is NOT a stop: the question stands as before, and the
    authoritative supervisor gate still holds for a request written before a stop."""
    try:
        from supervisor.evolution_lifecycle import _read_evolution_campaign, evolution_stop_reason
        from supervisor.state import load_state_for

        st = load_state_for(drive_root)
        if bool(st.get("evolution_owner_stopped")):
            return True
        return bool(evolution_stop_reason(_read_evolution_campaign(drive_root)))
    except Exception:
        log.debug("post_task_evolution: owner-stop record unreadable; the chooser stands as before",
                  exc_info=True)
        return False


def maybe_promote(env: Any, task: Dict[str, Any], sealed_final: Optional[Dict[str, Any]],
                  llm_client: Any = None) -> Optional[Dict[str, Any]]:
    """Worker-side: write a durable promotion signal if the envelope is on and the
    chooser finds a worthwhile self-improvement in the finished run's recorded facts
    (``sealed_final``) and the authored backlog. An evolution the owner stopped is
    not asked at all — it does not pay for the promotion question (#6668 defect 2).
    Returns the decision or None. NEVER enqueues/enables evolution (that is the
    supervisor's job). A failure raises to the post-task promotion stage: None is
    only a genuine no-op, never a swallowed chooser failure."""
    from ouroboros.config import (
        get_post_task_evolution_cadence,
        get_post_task_evolution_enabled,
        get_runtime_mode,
    )

    if packaged_body() or not get_post_task_evolution_enabled():
        return None
    if get_runtime_mode() == "light":
        return None
    if not _eligible(task) or not _is_canonical_run(env, task):
        return None
    # A project-scoped task never triggers GLOBAL self-evolution (defense in
    # depth; the post-task pipeline also gates this). Project work stays isolated.
    # Its globalized view is asked: the id it keeps is bound to the Project, its scope is not there.
    if not (task.get("metadata") or {}).get("globalized_from_project_task"):
        from ouroboros.project_facts import unbound_project_id
        from ouroboros.store_bindings import observe_result_project

        if task.get("project_id"):
            return None
        bound, error = observe_result_project(env.drive_root, str(task.get("id") or task.get("task_id") or ""))
        if bound or error or unbound_project_id(task):
            return None
    cadence = get_post_task_evolution_cadence()
    if cadence == "off":
        return None
    drive_root = pathlib.Path(str(env.drive_root))
    # A stored every_n schedule says WHEN to ask; whether to evolve stays the chooser's judgment.
    if cadence.startswith("every_n") and not _counter_due(drive_root, _parse_every_n(cadence)):
        return None
    # #6668 defect 2: an evolution the owner stopped does not pay for the question
    # whether to start — the durable sentinel and a received stop are looked at here,
    # BEFORE the chooser (a paid model call). apply_pending_request keeps the
    # authoritative gate for a request written before a stop.
    if _owner_stopped(drive_root):
        return None
    decision = _decide_promotion(env, task, sealed_final, llm_client)
    if not decision or not decision.get("promote") or not decision.get("objective"):
        return None
    _write_request(drive_root, decision, task)
    log.info("post_task_evolution: durable promotion signal written (origin task=%s)",
             str(task.get("id") or ""))
    return decision


def _safe_unlink(path: pathlib.Path) -> None:
    try:
        path.unlink()
    except Exception:
        pass


def apply_pending_request(drive_root: Any) -> bool:
    """Supervisor-side (idle tick): apply a pending durable promotion through the
    gated campaign machinery. Sets the campaign objective + enables evolution so
    the normal idle-tick ``enqueue_evolution_task_if_needed`` runs the cycle under
    all safety gates. Marks ``post_task_autostop`` so the absorbed cycle disables
    evolution again (one-shot). Returns True if a promotion was applied."""
    try:
        from ouroboros.config import get_post_task_evolution_enabled

        if packaged_body() or not get_post_task_evolution_enabled():
            return False
        path = pathlib.Path(str(drive_root)) / _REQUEST_REL
        if not path.exists():
            return False
        try:
            req = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            # A transient/partial read should not drop the durable signal; leave
            # the file for the next tick (atomic writes make corruption unlikely).
            return False
        objective = str((req or {}).get("objective") or "").strip()
        if not objective:
            _safe_unlink(path)
            return False

        from supervisor.evolution_lifecycle import evolution_block_reason, evolution_stop_reason, start_evolution_campaign
        from supervisor.state import control_value, load_state

        if evolution_block_reason():  # light runtime mode, etc.
            _safe_unlink(path)
            return False
        st = load_state()
        if not all(control_value(st, key)[0] for key in (
                "evolution_owner_stopped", "evolution_mode_enabled", "owner_chat_id")) or evolution_stop_reason():
            # An autonomous re-arm needs KNOWN current controls and no received Stop/Panic
            # (#1307): unknown is neither "not stopped" nor "not enabled". The durable
            # request stays for a later tick; only a known stop drops it (below).
            return False
        if not st.get("owner_chat_id"):
            # Evolution requires an owner-bound chat; without it the cycle could
            # never run. Drop the stale request rather than leaking it.
            _safe_unlink(path)
            return False
        if bool(st.get("evolution_owner_stopped")):
            # The owner EXPLICITLY stopped evolution (/evolve off, toggle_evolution(False),
            # or panic). Do NOT re-arm it from a queued post-task promotion — that would
            # silently flip evolution_mode_enabled back True with no /evolve start. The
            # flag is durable and cleared ONLY by an owner /evolve start, so this is the
            # authoritative gate (the campaign status alone is not: start_evolution_campaign
            # would just mint a fresh active campaign). It also drops a request a worker's
            # maybe_promote re-created after the owner-stop cleared the file (maybe_promote
            # checks this flag before the chooser, yet a stop can land between that look
            # and the write), closing that race deterministically.
            _safe_unlink(path)
            return False
        if bool(st.get("evolution_mode_enabled")):
            # A campaign is already enabled (owner-driven or a previous
            # promotion). Activating another would hijack its objective and
            # clear its failure counter; leave the request for a later tick.
            return False
        # Start floor (V4 envelope): if configured, start no post-task campaign unless at
        # least that much global budget remains; below it the request is dropped.
        from ouroboros.config import get_post_task_evolution_budget_usd

        budget_floor = get_post_task_evolution_budget_usd()
        if budget_floor > 0:
            from supervisor.state import budget_remaining

            try:
                remaining = budget_remaining(st, strict=True)
            except Exception:
                log.error("Post-task promotion deferred: cost accounting unavailable", exc_info=True)
                return False
            if remaining < budget_floor:
                _safe_unlink(path)
                return False
        if bool(req.get("requires_plan_review", True)):
            objective += _PLAN_REVIEW_SUFFIX
        origin = consciousness_origin_metadata(req)
        if not start_evolution_campaign(objective, source="post_task", **({"origin": origin} if origin else {})):
            return False
        # The chooser's stated backlog entry rides the campaign into its cycle-outcome
        # history as evidence of what it chose from: it is not checked against, and
        # never changes, the authored note, whose author alone revises it.
        backlog_id = str(req.get("backlog_id") or "").strip()
        if backlog_id:
            try:
                from supervisor.evolution_lifecycle import _read_evolution_campaign, _write_evolution_campaign

                camp = _read_evolution_campaign()
                camp["post_task_backlog_id"] = backlog_id
                _write_evolution_campaign(camp)
            except Exception:
                pass
        from supervisor.state import update_state

        def _activate_one_shot(live: dict) -> None:
            # Atomic re-check against a RACED owner stop: the earlier load_state()
            # snapshot can be stale if an owner /evolve off / panic set the sentinel
            # after it (panic can fire from another thread — the toggle/`/evolve` paths
            # are already serialized ahead of this on the supervisor loop). Honor the
            # LIVE flag inside the atomic update so evolution is never enabled against a
            # fresh owner stop, even in that window.
            known, stopped = control_value(live, "evolution_owner_stopped")
            if not known or stopped:
                return
            live["evolution_mode_enabled"] = True
            live["evolution_consecutive_failures"] = 0
            live["post_task_autostop"] = True

        from supervisor.state import StateUnavailable

        try:
            st_after = update_state(_activate_one_shot)
        except StateUnavailable:
            st_after = None  # the request stays durable for a later tick; the minted campaign closes below
        else:
            _safe_unlink(path)
        if st_after is None or not bool(st_after.get("evolution_mode_enabled")):
            # Owner stop won the race: the atomic re-check refused the enable. Terminal-
            # close the campaign this now-stale path minted so no dangling active campaign
            # survives, and do NOT audit a self-enable that did not happen. The durable
            # sentinel keeps evolution off until an owner /evolve start.
            try:
                from supervisor.evolution_lifecycle import complete_evolution_campaign
                complete_evolution_campaign("owner stop raced post-task enable", status="stopped")
            except Exception:
                pass
            return False
        # Audit: this is the ONLY path that flips evolution_mode_enabled True without an
        # owner /evolve start. Record the cause + campaign id so any autonomous self-enable
        # is observable (the other True-writer is the owner /evolve handler).
        try:
            from supervisor.evolution_lifecycle import _read_evolution_campaign as _rc
            _cid = str((_rc() or {}).get("id") or "")
        except Exception:
            _cid = ""
        log.info(
            "post_task_evolution: AUTONOMOUS self-enable (source=post_task, campaign=%s, "
            "objective=%r) — evolution_mode_enabled flipped True with no /evolve start",
            _cid, objective[:120],
        )
        return True
    except Exception:
        log.debug("post_task_evolution.apply_pending_request failed", exc_info=True)
        return False
