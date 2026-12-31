"""``review_change`` — one review-only wave over a change in any registered root.

``commit_reviewed`` is the landing in my own body: it reviews the staged system repository and commits.
``review_change`` is the same review as a capability for any subject I choose — a project copy's
``base..head``, a repository's index or worktree, or the system repository itself. It never commits, never
starts on its own and never runs tests. The rules follow the subject: a subject that is my body is read
against the body layer, anything else against the universal core. A verdict on any root locks nothing.

Panel: outside Cyber Pro a body change names ticked reviewers, with a reason when narrowed;
Cyber Pro composes freely. Enabled unticked rows are advisers: heard and shown, never counted. Coupling-only advisers answer that
question without acquiring quorum or veto authority.

Surfaces (decision 3A): ``change`` is the panel review above. ``preflight`` is the same wave with ONE
enabled catalog row the author names, pool member or not — the optional pre-commit look at a worktree.
``system`` (``subject=system``) is ``/review``: one row (default: the direct Main row) reads the whole
system and writes a report, recorded as a ``surface=system`` record that asks no verdict question. The
surface is part of every identity, so a preflight record never answers the commit panel.

Two subjects are composed by their own modules and run on this wave: a task result
(``subject=result``, ``tools/review_result.py``) and a skill payload (``subject=skill``,
``tools/review_skill.py``). The skill subject is internal: ``skill_review`` is the model's tool and the
owner's Skills-page action, and it hands this operation the frozen payload it already built
(``_frozen_skill``); the public schema lists no skill subject (owner, 21.10 1A).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import logging
import pathlib
import subprocess
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from ouroboros import review_frames, review_pause, review_records
from ouroboros.config import (
    adaptive_quorum, get_finalization_grace_sec, get_llm_transport_read_timeout_sec,
    get_runtime_mode, get_task_abs_ceiling_sec,
)
from ouroboros.launch_roots import packaged_body, packaged_commit
from ouroboros.preflight_receipts import bind_execution_exhibit
from ouroboros.review_body_fact import body_fact, layer_for
from ouroboros.review_ledger import (
    NOT_PERFORMED_PHRASES, PART_CHANGE, PART_RESULT, PART_SKILL, _blank_answer, build_wave_record, ledger_root,
    load_record, new_record_id, panel_facts, panel_not_reached, reduce_verdict, retain_text_source, revise_record, row_verdict,
    seat_findings, settle_pending_payload, write_record,
)
from ouroboros.review_waiting import begin_review_wait, review_invocation
from ouroboros.settings_scales import EFFORT_SCALE
from ouroboros.reviewer_slot_config import ComposedPanel, PanelCompositionError as ReviewChangeArgumentError
from ouroboros.tools.arg_feedback import argument_refusal
from ouroboros.tools.parallel_review import run_parallel_review
from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.tools.review_change_binding import (
    assigned_review_root as _assigned_review_root,
    require_system_review_authority,
    review_git_root,
    review_workspace_binding,
)
from ouroboros.tools.review_change_custody import (
    arm_rejoin, change_round_key, change_task, collect_index_round, index_dispatch_key,
    install_paid_stamp, pending_round_attempt, settle_attempt,
)
from ouroboros.tools.review_helpers import checklist_fingerprint
from ouroboros.tools.review_subject import (
    ReviewSubjectSpec, checkout_token, freeze_subject, is_gate_subject, isolated_checkout, legacy_index_reuse,
    preparation_ended, reuse_or_none, review_retry_key, review_reuse_key, review_round_sha,
)
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result
from ouroboros.utils import run_cmd, utc_now_iso

log = logging.getLogger(__name__)

TOOL_NAME = "review_change"
# A result wave keeps its own paid-cycle count per task tree (attempt rows carry this tool
# name), as task acceptance did: change reviews never use up an owed result review. A skill
# wave likewise keeps its own (``review_skill``: per root task, or per content version in the
# manual lane, owner Q23).
RESULT_TOOL_NAME = "review_result"
SKILL_TOOL_NAME = "review_skill"
SURFACE = "change"
RESULT = "result"
SKILL = "skill"
SINGLE_QUESTION = (RESULT, SKILL)
SURFACES = ("change", "preflight", "system", RESULT, SKILL)
ROOTS = ("active_workspace", "system_repo")
CHANGE_KINDS = ("index", "worktree", "base..head")
SUBJECT_KINDS = (*CHANGE_KINDS, "system", RESULT, SKILL)
# What the model's tool offers: the skill subject is ``skill_review``'s own spelling.
PUBLIC_SURFACES = tuple(surface for surface in SURFACES if surface != SKILL)
PUBLIC_SUBJECT_KINDS = tuple(kind for kind in SUBJECT_KINDS if kind != SKILL)
# The part a system review's one seat answers: a report, outside the verdict
# questions (``review_ledger.PARTS``), so its record never states a verdict.
REPORT_PART = "report"
# Wave block reasons the seat rows state themselves (findings, quorum, coupling);
# any other block keeps a verdict recomputed over the assigned seats from PASS.
_ROW_STATED_BLOCKS = frozenset({"", "critical_findings", "review_quorum", "coupling_not_performed", "change_unanswered"})
# Block reasons whose cause the record states without the wave's own words: its seats' answers (findings,
# quorum, an unanswered question or open custody, ``NOT_PERFORMED_PHRASES``) or its
# dispatch refusal. Any other block — the host's own (``infra_failure``, ``fixed_overflow``, ``preflight``)
# or one not named here — keeps its producer's words as the record's wave failure note (#2516).
_RECORD_STATED_BLOCKS = frozenset({"critical_findings", "review_quorum", "review_wave_budget_insufficient",
                                   "review_wave_billing_authority_unavailable", "no_counted_reviewers", *NOT_PERFORMED_PHRASES})
_GIT_PROBE_TIMEOUT_SEC = 30


# --- Arguments ------------------------------------------------------------------

@dataclass(frozen=True)
class ReviewChangeRequest:
    root: str = "active_workspace"
    workspace_root: str = ""
    subject: str = ""
    base: str = ""
    head: str = ""
    goal: str = ""
    scope: str = ""
    author_questions: Tuple[str, ...] = ()
    reviewers: Tuple[str, ...] = ()
    reason: str = ""
    coupling_only: Tuple[str, ...] = ()
    reviewer_effort: str = ""
    review_rebuttal: str = ""
    treat_as_body: bool = False
    surface: str = SURFACE
    answer: str = ""  # subject=result: the reply under review (omitted = the task's latest reply)
    since_review: str = ""  # a change review record to compare against (review_history.subject_comparison)
    frames_manifest: str = ""  # the author's frames of a change (review_frames), frozen at intake


_ARG_NAMES = frozenset(ReviewChangeRequest.__dataclass_fields__)
_TEXT_ARGS = ("root", "workspace_root", "subject", "base", "head", "surface", "goal", "scope",
              "reason", "reviewer_effort", "review_rebuttal", "answer", "since_review", "frames_manifest")


def wave_tool_name(request: Any) -> str:
    """The attempt rows' tool name: result and skill waves count apart; a code wave joins the commit gate's rows
    in one pool (``review_cycles.paid_review_pool``)."""
    surface = str(getattr(request, "surface", "") or "")
    return RESULT_TOOL_NAME if surface == RESULT else SKILL_TOOL_NAME if surface == SKILL else TOOL_NAME


def _text(args: Dict[str, Any], name: str, problems: List[str]) -> str:
    value = args.get(name)
    if value is not None and not isinstance(value, str):
        problems.append(f"{name} must be a string")
    return value if isinstance(value, str) else ""


def _strings(args: Dict[str, Any], name: str, problems: List[str], *, verbatim: bool) -> Tuple[str, ...]:
    value = args.get(name) or []
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
        problems.append(f"{name} must be a list of strings")
        return ()
    kept = [item if verbatim else item.strip() for item in value if item.strip()]
    return tuple(kept) if verbatim else tuple(dict.fromkeys(kept))


def parse_request(args: Dict[str, Any]) -> ReviewChangeRequest:
    """The call's arguments as one request; every violated rule is named at once."""
    problems: List[str] = []
    unknown = sorted(set(args) - _ARG_NAMES)
    if unknown:
        problems.append(f"unknown argument(s) {', '.join(unknown)}")
    text = {name: _text(args, name, problems) for name in _TEXT_ARGS}
    root = text["root"].strip() or "active_workspace"
    subject, base, head = text["subject"].strip(), text["base"].strip(), text["head"].strip()
    surface = text["surface"].strip() or SURFACE
    if subject in SINGLE_QUESTION and surface == SURFACE:
        surface = subject  # the subject names its surface, as /review's does
    lists = {name: _strings(args, name, problems, verbatim=name == "author_questions")
             for name in ("author_questions", "reviewers", "coupling_only")}
    if root not in ROOTS:
        problems.append(f"root must be one of {', '.join(ROOTS)} (a registered folder goes in workspace_root), got {root!r}")
    if root == "system_repo" and text["workspace_root"].strip():
        problems.append("root=system_repo names the system repository; leave workspace_root empty")
    if surface not in SURFACES:
        problems.append(f"surface must be one of {', '.join(SURFACES)}, got {surface!r}")
    if subject not in SUBJECT_KINDS:
        problems.append(f"subject must be one of {', '.join(SUBJECT_KINDS)}, got {subject!r}")
    elif (subject == "system") != (surface == "system"):
        problems.append("subject=system goes with surface=system: /review reads the whole system repository")
    elif (subject == RESULT) != (surface == RESULT):
        problems.append("subject=result goes with surface=result: it reviews this task's result, not a change")
    elif (subject == SKILL) != (surface == SKILL):
        problems.append("subject=skill goes with surface=skill: a skill payload is reviewed through skill_review")
    elif subject in SINGLE_QUESTION and (text["workspace_root"].strip() or base or head or root != "active_workspace"):
        problems.append(f"subject={subject} reviews its own frozen subject; root, workspace_root, base and head do not apply")
    elif subject == "system" and (text["workspace_root"].strip() or base or head):
        problems.append("subject=system reads the installed system repository; workspace_root, base and head do not apply")
    elif subject == "base..head" and not (base and head):
        problems.append("subject=base..head needs both base and head revisions")
    elif subject in ("index", "worktree") and head:
        problems.append(f"head belongs to subject=base..head; subject={subject} is reviewed against base (default HEAD)")
    for name, rev in (("base", base), ("head", head)):
        if rev.startswith("-"):
            problems.append(f"{name} must name a revision, not an option ({rev!r})")
    if surface in ("preflight", "system") and (lists["coupling_only"] or len(lists["reviewers"]) > 1
                                               or (surface == "preflight" and not lists["reviewers"])):
        problems.append(f"surface={surface} seats exactly one reviewer, named in reviewers"
                        + (" (omitted = the direct Main row)" if surface == "system" else "")
                        + "; coupling_only does not apply")
    if subject in SINGLE_QUESTION and lists["coupling_only"]:
        problems.append(f"coupling_only belongs to a change review; a {subject} review asks one question of every seat")
    if text["answer"].strip() and subject != RESULT:
        problems.append("answer belongs to subject=result")
    for name in ("since_review", "frames_manifest"):
        if text[name].strip() and subject not in CHANGE_KINDS:
            problems.append(f"{name} belongs to a change review (subject index, worktree or base..head)")
    effort = text["reviewer_effort"].strip()
    if effort and effort not in EFFORT_SCALE:
        problems.append(f"reviewer_effort must be one of {', '.join(EFFORT_SCALE)}, got {effort!r}")
    treat = args.get("treat_as_body", False)
    if not isinstance(treat, bool):
        problems.append("treat_as_body must be a boolean")
    if problems:
        raise ReviewChangeArgumentError("; ".join(problems))
    return ReviewChangeRequest(
        root="system_repo" if subject == "system" else root, workspace_root=text["workspace_root"] if text["workspace_root"].strip() else "",
        subject=subject, base=base, head=head,
        goal=text["goal"], scope=text["scope"], author_questions=lists["author_questions"],
        reviewers=lists["reviewers"], reason=text["reason"], coupling_only=lists["coupling_only"],
        reviewer_effort=effort, review_rebuttal=text["review_rebuttal"],
        treat_as_body=treat is True and subject not in SINGLE_QUESTION,
        answer=text["answer"], since_review=text["since_review"].strip(),
        frames_manifest=text["frames_manifest"].strip(), surface=surface)


# --- Root -------------------------------------------------------------------------

def _git_line(cwd: pathlib.Path, *args: str) -> str:
    try:
        return run_cmd(["git", *args], cwd=cwd, timeout=_GIT_PROBE_TIMEOUT_SEC).strip()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return ""


def _system_repo(ctx: ToolContext) -> pathlib.Path:
    """The context's body root: the system repository, or the bound body candidate
    (``body_candidate.bind``) that this task authors — what ``root=system_repo`` names."""
    from ouroboros.tools.tool_resolution import system_repo_dir_for

    return pathlib.Path(system_repo_dir_for(ctx)).resolve()


def _governance_repo(ctx: ToolContext) -> pathlib.Path:
    """The INSTALLED body whose rules execute — governance for every subject and the
    body identity the predicate compares against. For a bound body candidate this is
    the SERVING checkout, never the candidate (``review_substrate.review_repo_dirs_for``'s
    rule: the candidate is the subject; the body that is running is the authority)."""
    from ouroboros.body_candidate import serving_repo_dir_for

    return pathlib.Path(serving_repo_dir_for(ctx)).resolve()


def resolve_review_root(ctx: ToolContext, binding: Any, request: ReviewChangeRequest) -> Tuple[str, pathlib.Path]:
    """(root_kind, top level) of the repository this call reviews."""
    from ouroboros.tools import git_vcs_ops, registry_core
    if request.workspace_root:
        binding = binding or review_workspace_binding(ctx, request.workspace_root)
        start = binding.target_path
        if not registry_core._presence_binding_allowed(ctx, binding):
            raise ReviewChangeArgumentError(registry_core.PRESENCE_RESOURCE_BLOCKED)
    else:
        try:
            start = pathlib.Path(git_vcs_ops._vcs_binding(ctx, binding, root=request.root).base_path)
        except (OSError, ValueError, RuntimeError) as exc:
            raise ReviewChangeArgumentError(f"root={request.root} does not resolve here: {exc}") from exc
    root = review_git_root(start, timeout=_GIT_PROBE_TIMEOUT_SEC)
    if request.workspace_root and root != start and not registry_core._presence_binding_allowed(
            ctx, review_workspace_binding(ctx, str(root))):
        raise ReviewChangeArgumentError(registry_core.PRESENCE_RESOURCE_BLOCKED)
    assigned = _assigned_review_root(ctx)
    if assigned is not None and not root.is_relative_to(assigned):
        raise ReviewChangeArgumentError(f"review_change is limited to the assigned work at {assigned}; got {root}")
    return ("system_repo" if root == _system_repo(ctx) else "active_workspace"), root


def _verify_revisions(root: pathlib.Path, request: ReviewChangeRequest) -> None:
    for name in ("base", "head"):
        rev = getattr(request, name)
        if rev and not _git_line(root, "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}"):
            raise ReviewChangeArgumentError(f"{name} {rev!r} is not a commit in {root}")


# --- Panel ------------------------------------------------------------------------

def compose_panel(request: ReviewChangeRequest, *, body: bool = False, strictness: Optional[str] = None,
                  required_root: bool = False, chosen_by: str = "ouroboros") -> ComposedPanel:
    """The shared strictness policy, applied to this change's own-body fact.

    ``required_root`` is the host fact that this result wave is a Required root
    (``review_result.required_root_wave``): the surface becomes ``result_required``
    (an unexplained narrowing is refused). Auto, a child and
    Cyber Pro leave it ``result`` and compose the named rows. It is never a model
    argument. ``chosen_by`` is the caller's record of who seated the panel (the host
    floor passes ``host``). A skill wave composes as the skill surface. Every seat of
    a result or skill wave answers its one question.
    """
    from ouroboros.reviewer_slot_config import compose_review_panel, review_strictness

    surface = ("preflight" if request.surface == "preflight"
               else "result_required" if request.surface == RESULT and required_root
               else request.surface if request.surface in SINGLE_QUESTION
               else "own_body" if body else "change")
    try:
        panel = compose_review_panel(request.reviewers, request.reason, surface=surface,
            strictness=strictness or review_strictness(get_runtime_mode()),
            reviewer_effort=request.reviewer_effort, coupling_only=request.coupling_only,
            chosen_by=chosen_by or "ouroboros")
    except ReviewChangeArgumentError:
        raise
    except ValueError as exc:
        return ComposedPanel((), True, {"composition": "full_pool", "composition_error": str(exc)})
    return single_question_panel(panel, request.surface)


def single_question_panel(panel: ComposedPanel, surface: str) -> ComposedPanel:
    """A single-question wave's seats answer its one part (``result`` / ``skill``), whoever composed them."""
    from ouroboros.reviewer_slot_config import PoolSeat

    if surface not in SINGLE_QUESTION:
        return panel
    part = PART_RESULT if surface == RESULT else PART_SKILL
    return ComposedPanel(tuple(PoolSeat(seat.slot, (part,), seat.additional) for seat in panel.seats), True, panel.facts)


@contextlib.contextmanager
def _panel_in_force(panel: ComposedPanel) -> Iterator[None]:
    if not panel.override:
        yield
        return
    from ouroboros.reviewer_slot_config import composed_review_pool

    with composed_review_pool(panel.seats):
        yield


# --- The wave ---------------------------------------------------------------------

@dataclass(frozen=True)
class _Wave:
    request: ReviewChangeRequest
    frozen: Any
    panel: ComposedPanel
    root: pathlib.Path
    fact: Any
    layer: str
    rules: Dict[str, Any]
    enforcement: str
    contract_fp: str
    rebuttal_sha: str
    retry_key: str
    reuse_key: str
    root_task_id: str
    record_id: str
    label: str
    legacy_reuse_key: Any = None  # lookup only, never a key for dispatch
    usage_wave_id: str = ""  # the purchase its sends bill (its record id; a rejoin keeps the recorded one)
    # The open attempt this wave collects. None for a new round.
    rejoin: Any = None
    capture_started_at: str = ""
    # Test execution supplied by the in-process caller, bound to the frozen subject.
    execution: Dict[str, Any] = dataclasses.field(default_factory=lambda: {"status": "unobserved"})
    # The author's frames, frozen at intake (``review_frames``); a rejoin's are its recorded request's.
    frames: Dict[str, Any] = dataclasses.field(default_factory=dict)


def _rejoin_wave(ctx: ToolContext, wave: _Wave, attempt: Any) -> _Wave:
    """The original exhibit and purchase id, from the ledger or the paid request if dispatch crashed
    before the ledger write. Legacy absence stays unobserved, never today's fact; an older record's
    retry-key id stays as written, and an id neither names stays empty: a rejoin mints none."""
    from ouroboros.review_evidence import pending_review_origin

    record_id = str(attempt.review_record_id or wave.record_id)
    try:
        record = load_record(ledger_root(ctx), record_id) or {}
    except (OSError, ValueError):
        record = {}
    usage_id, execution = str(record.get("review_wave_id") or ""), record.get("preflight_execution")
    collector = SimpleNamespace(**vars(ctx))
    collector._pending_review_attempt = attempt
    collector._current_review_retry_key = attempt.review_retry_key
    if not record or not usage_id:
        original_execution, origin_id = pending_review_origin(collector)
        usage_id = usage_id or origin_id
        if not record:
            execution = original_execution
    reuse_key = wave.reuse_key
    if wave.request.surface in {"change", "preflight"}:
        reuse_key = getattr(attempt, "review_selection", {}).get("reuse_key") or (record.get("fingerprints") or {}).get("reuse_key", "")
    return dataclasses.replace(wave, rejoin=attempt, record_id=record_id, usage_wave_id=usage_id, reuse_key=reuse_key,
                               execution=execution or {"status": "unobserved"}, frames=review_frames.recorded_frames(collector))


def _round_sha(request: ReviewChangeRequest, frozen: Any, frames: str = "") -> str:
    """Identity (b) of this request over this frozen subject (``frames``: the frozen author frames' digest)."""
    from ouroboros.tools.commit_gate import compute_rebuttal_sha256

    return review_round_sha(frozen, rebuttal_sha=str(compute_rebuttal_sha256(request.review_rebuttal) or ""),
                            questions=request.author_questions, goal=request.goal, scope=request.scope,
                            since_review=request.since_review, frames=frames)


def wave_label_material() -> list:
    """Review-contract material (``commit_gate.commit_review_contract_fingerprint``): the label a change or
    preflight wave hands its seats as its commit message, for every subject kind, against a base or not."""
    return [_wave_label(SimpleNamespace(surface=surface, subject=subject, base="⟨base⟩" if against else "",
                                        head="⟨head⟩"), pathlib.Path("⟨root⟩"))
            for surface in (SURFACE, "preflight") for subject in ("base..head", "index", "worktree")
            for against in (False, True)]


def _wave_label(request: ReviewChangeRequest, root: pathlib.Path) -> str:
    if request.surface == RESULT:
        return "review_change result: this task's result against what was asked (review only; nothing is delivered)"
    if request.surface == SKILL:
        return f"skill_review: the payload of skill {root.name} (review only; nothing is enabled or granted)"
    against = bool(request.base and request.subject != "base..head")
    label = _wave_label_prefix(request, against=against) + (request.base if against else "")
    return f"{label} of {root.name} (review only; nothing is committed)"


def _wave_label_prefix(request, *, against=False):
    span = {"base..head": f"{request.base}..{request.head}", "index": "staged index", "worktree": "worktree"}
    surface = "" if request.surface == SURFACE else f" {request.surface}"
    return f"review_change{surface}: {span[request.subject]}" + (" against " if against else "")


def _prepare_wave(ctx: ToolContext, request: ReviewChangeRequest, frozen: Any, panel: ComposedPanel, *,
                  root: pathlib.Path, fact: Any, layer: str, rejoin: Any = None, frames: Any = None) -> _Wave:
    """Every identity of this wave, computed under its own panel."""
    from ouroboros.tools.commit_gate import commit_review_contract_fingerprint, compute_rebuttal_sha256, resolve_root_task_id

    if request.surface == RESULT:
        from ouroboros.tools.review_result import result_contract_fingerprint, result_rules

        rules = result_rules()
        contract = functools.partial(result_contract_fingerprint, remote=any(seat.slot.engine for seat in panel.seats))
    elif request.surface == SKILL:
        from ouroboros.tools.review_skill import skill_contract_fingerprint, skill_rules

        rules, contract = skill_rules(), skill_contract_fingerprint
    else:
        # A change or preflight wave is held to its layer's change brief, as the commit gate is to the body's.
        rules = checklist_fingerprint(layer)
        contract = functools.partial(commit_review_contract_fingerprint, layer=layer,
                                     packet_frames=review_frames.has_frozen_frames(frames))
    # A rejoin collects under the contract its dispatch recorded. The rules stay the record's
    # provenance (``_finish_record``), never identity (a): governance text buys no new wave.
    contract_fp = str(rejoin.review_contract_fingerprint or "") if rejoin is not None else str(contract() or "")
    rebuttal_sha = str(compute_rebuttal_sha256(request.review_rebuttal) or "")
    # Identity (b), the logical round, enters both the reuse key (a) and the custody
    # retry key (c): a new rebuttal/question/brief/revision pair is a new wave and a
    # new physical operation; a retry of the same round rejoins the old one.
    round_sha = _round_sha(request, frozen, review_frames.frames_digest(frames))
    reuse_key_of = functools.partial(review_reuse_key, layer=layer, assigned=panel.assigned, round_sha=round_sha,
                                   enforcement=review_records.RECORDED_REVIEW_AUTHORITY, contract_fp=contract_fp)
    # A subject may name the root task its paid-cycle allowance belongs to ("" = the manual lane,
    # counted per content version): a skill reviewed from the Skills page is nobody's task.
    ceiling_root = getattr(frozen, "ceiling_root", None)
    record_id = new_record_id()
    return _Wave(request=request, frozen=frozen, panel=panel, root=root, fact=fact, layer=layer, rules=rules,
                 enforcement=review_records.RECORDED_REVIEW_AUTHORITY, contract_fp=contract_fp, rebuttal_sha=rebuttal_sha,
                 retry_key=review_retry_key(frozen, round_sha=round_sha), reuse_key=reuse_key_of(frozen),
                 legacy_reuse_key=legacy_index_reuse(frozen, reuse_key_of),
                 root_task_id=str(ceiling_root if ceiling_root is not None else resolve_root_task_id(ctx) or ""),
                 record_id=record_id, label=_wave_label(request, root), usage_wave_id=record_id, frames=dict(frames or {}))


@contextlib.contextmanager
def _wave_context(author: ToolContext, wave: _Wave) -> Iterator[Tuple[ToolContext, str]]:
    """The whole wave owns its gate, including reconciliation after a tool timeout.
    A nested preflight borrows the author's evidence and leaves the commit's staging intact.
    """
    from ouroboros.tools import git as git_mod

    ctx = change_task(author)
    git_mod._reset_commit_review_state(ctx, wave.frames)
    # Only synchronous brief assembly needs the author's sources. review_call keeps them off workers.
    for name in ("_held_owner_messages", "_owner_directives", "_unheld_place_opening", "_commit_review_evidence",
                 "_review_wait_selection"):
        if hasattr(author, name):
            setattr(ctx, name, getattr(author, name))
    ctx._review_continuation_sends = {}  # what this wave's sends hand off first (``continued_bill``)
    ctx._current_review_tool_name = wave_tool_name(wave.request)
    ctx._current_review_retry_key = wave.retry_key
    ctx._current_review_record_id = wave.record_id
    if wave.request.subject == SKILL and getattr(author, "_skill_review_lifecycle_job_id", ""):
        from ouroboros.skill_review_runner import checkpoint_review_wave

        checkpoint_review_wave(author, wave.record_id, wave.usage_wave_id, skill_name=wave.frozen.skill)
    ctx._current_review_rebuttal_sha256 = wave.rebuttal_sha
    ctx._current_review_contract_fingerprint = wave.contract_fp
    ctx._review_history, ctx._review_iteration_count = [], 0
    ctx._preflight_execution, ctx._review_since = wave.execution, wave.request.since_review
    outer = getattr(author, "_review_detached_operations", None)
    try:
        with contextlib.ExitStack() as stack:
            if wave.usage_wave_id:
                from ouroboros.usage_accounting import UsageScope, current_usage_scope, usage_scope

                scope = current_usage_scope() or UsageScope()
                stack.enter_context(usage_scope(dataclasses.replace(scope, review_wave_id=wave.usage_wave_id)))
            gap = ""
            if wave.rejoin is not None:
                arm_rejoin(ctx, wave)
                binding, gap = review_pause.recorded_rejoin_binding(ctx)
                stack.enter_context(review_pause.receptive_author(binding))
            yield ctx, gap
    finally:
        if isinstance(outer, list):
            outer.extend(row for row in ctx._review_detached_operations if row not in outer)
        elif ctx._review_detached_operations:
            author._review_detached_operations = ctx._review_detached_operations
        if getattr(ctx, "_left_review_wait", None):
            author._left_review_wait = ctx._left_review_wait  # the settlement callback updates this very object
        if getattr(ctx, "_review_wait_selection", None):
            author._review_wait_selection = ctx._review_wait_selection


def _dispatch(ctx: ToolContext, wave: _Wave) -> Dict[str, Any]:
    """Run the one wave; the paid stamp records it at its first physical dispatch. A rejoin buys no new wave: on the
    gate's reconcile-only path it may first send a start its seats carried, or re-submit one under its original key
    (``review_pause.reference_terms``), and collects the open operation under the attempt row it opened."""
    from ouroboros.tools import git as git_mod
    from ouroboros.tools.review_helpers import goal_with_author_questions

    holder = install_paid_stamp(ctx, wave)
    goal = goal_with_author_questions(wave.request.goal, wave.request.author_questions)
    try:
        review_err, _coupling, block_reason, advisory = run_parallel_review(
            ctx, wave.label, goal=goal, scope=wave.request.scope,
            review_rebuttal=wave.request.review_rebuttal,
            review_binding_fingerprint=str(wave.frozen.diff_sha), subject=wave.frozen)
    except Exception as exc:  # the wave's own failure is a typed infra block, never a verdict
        log.warning("review_change wave failed", exc_info=True)
        crash = f"{type(exc).__name__}: {exc}"
        return {"blocked": True, "block_reason": "infra_failure", "crash": crash, "attempt": holder,
                "failure": {"block_reason": "infra_failure", "text": crash}}
    finally:
        git_mod._reconcile_and_clear_review_roster(ctx)
    # The one wave decides once (review_ledger.reduce_verdict): a coupling FAIL is
    # a critical finding of the same verdict, never a second block.
    outcome = ({"blocked": True, "block_reason": str(block_reason or ""), "attempt": holder} if review_err
               else {"blocked": False, "block_reason": "", "attempt": holder})
    # The producer's own words for a stop the record cannot otherwise state: the block it returned, or the
    # warnings returned instead for a wave no seat decided (strings: the dict items are
    # seat findings). Pending, quorum and refusal words stay out: the record already states those causes.
    words = ""
    if str(block_reason or "") not in _RECORD_STATED_BLOCKS:
        if review_err:
            words = str(review_err)
        elif str((getattr(ctx, "_last_review_verdict", None) or {}).get("aggregate") or "") not in ("PASS", "FAIL"):
            words = "\n".join(item for item in advisory or () if isinstance(item, str) and item.strip())
    return {**outcome, "failure": {"block_reason": str(block_reason or ""), "text": words}} if words else outcome


def _reported(text: str) -> str:
    """Producer words as a record shows them: secrets masked BEFORE the strict, disclosed bound, the one
    policy a failed seat's ``reported_cause`` follows (``review_records.review_failure_facts``)."""
    from ouroboros.review_records import review_failure_facts

    return review_failure_facts({"status": "error", "error": str(text or "")})["reported_cause"]


def wave_failure_note(drive: Any, record: Any, failure: Dict[str, str]) -> Dict[str, Any]:
    """The record's note of a wave its host stopped (``verdict.wave_failures``): the producer's block reason,
    its safe words and the complete words retained first as the panel's ``failure`` source, read whole
    through the task's review door (``review_ledger.read_selected_source``); no reviewer seat is invented."""
    text = str(failure.get("text") or "")
    return {"block_reason": str(failure.get("block_reason") or ""), "reported_cause": _reported(text),
            "source_ref": retain_text_source(drive, record.task_id, record_id=record.record_id, seat_id="panel",
                                             role="failure", text=text)}


def _forensic(ctx: ToolContext) -> Dict[str, Any]:
    return {
        "dispute_input": getattr(ctx, "_review_dispute_input", None),
        "structured": dict(getattr(ctx, "_last_review_structured", {}) or {}),
        "triad_raw": [row for row in (getattr(ctx, "_last_triad_raw_results", []) or []) if isinstance(row, dict)],
        "degraded_reasons": [str(item) for item in (getattr(ctx, "_review_degraded_reasons", []) or [])],
        "block_reason": str(getattr(ctx, "_last_review_block_reason", "") or ""),
        "custody_lost": bool(getattr(ctx, "_review_custody_lost", False)),
        # This wave's seat executions (``reviewer_slot_config.record_reviewer_slot_execution``
        # keeps them on the wave's ctx), never the process-wide last-execution projection.
        "slot_executions": dict(getattr(ctx, "_last_review_slot_executions", {}) or {}),
        "preflight_execution": dict(getattr(ctx, "_preflight_execution", None) or {"status": "unobserved"}),
    }


def _open_seats(forensic: Dict[str, Any]) -> List[str]:
    """Seats whose answer may still arrive. A seat whose custody is lost is terminal ("outcome
    unknown, never re-sent"): it is a failed seat of a settled record, never a reason to keep
    the record open for a re-issue that cannot change it."""
    rows = list(forensic.get("triad_raw", []))
    return [str(row.get("slot_id") or "") for row in rows
            if str(row.get("operation_state") or "") != "custody_lost"
            and (bool(row.get("late_result_pending")) or str(row.get("operation_state") or "") == "in_flight")]


def _seats_open(forensic: Dict[str, Any]) -> bool:
    return bool(_open_seats(forensic))


def _checkout_custody(ctx: ToolContext, forensic: Dict[str, Any]) -> Dict[str, Any]:
    """What keeps the isolated checkout alive after the wave, ``{}`` when nothing:
    a seat whose answer is still owed (late, in flight, custody lost) or an open
    preflight run on this context — read INSIDE the wave context, where the wave's
    own review state is still on ``ctx`` (``git_review_cycle._review_custody_pending``)."""
    from ouroboros.tools import git as git_mod

    facts: Dict[str, Any] = {}
    seats = _open_seats(forensic)
    if seats:
        facts["seats"] = seats
    if forensic.get("custody_lost"):
        facts["custody_lost"] = True
    if git_mod._review_custody_pending(ctx):
        facts["review_custody_pending"] = True
    return facts


def wave_facts(ctx: ToolContext, wave: _Wave, *, outcome: Dict[str, Any], forensic: Dict[str, Any]) -> Dict[str, Any]:
    """The ledger facts of this wave, in the commit gate's vocabulary."""
    from ouroboros.tools import git as git_mod

    task_id = str(getattr(ctx, "task_id", "") or "")
    structured = dict(forensic.get("structured") or {})
    triad_raw = list(forensic.get("triad_raw") or [])
    refusal = outcome.get("dispatch_refusal") or structured.get("dispatch_refusal")
    if refusal is None and forensic.get("block_reason") in {
        "review_wave_budget_insufficient", "review_wave_billing_authority_unavailable",
    }:
        refusal = {"kind": str(forensic["block_reason"]), "message": str(structured.get("wave_refusal") or "")}
    degraded = list(forensic.get("degraded_reasons") or [])
    if outcome.get("crash"):  # bounded, masked words: the hot index row carries this list
        degraded.append(f"review_change_wave_crashed: {_reported(outcome['crash'])}")
    critical, advisory, additional = seat_findings(triad_raw, set(wave.panel.additional))
    executions = dict(forensic.get("slot_executions") or {})
    mode = ""
    with contextlib.suppress(Exception):
        mode = str(git_mod._current_runtime_mode() or "")
    return {
        # One purchase, one billing id: its sends' usage rows, actors and wake pins name it; the retry key stays custody.
        "task_id": task_id, "root_task_id": wave.root_task_id, "review_wave_id": wave.usage_wave_id,
        "subject": wave.frozen, "repo_dir": str(wave.root), "commit_message": wave.label,
        "governance_root": str(wave.frozen.spec.governance_root or ""), "layer": wave.layer,
        "body_fact": str(wave.fact.body), "body_how": str(wave.fact.how),
        "goal": wave.request.goal, "scope": wave.request.scope, "author_questions": list(wave.request.author_questions),
        "since_review": wave.request.since_review, "frames": review_frames.frames_digest(wave.frames),
        "binding_fingerprint": str(wave.frozen.diff_sha), "review_contract_fingerprint": wave.contract_fp,
        "rebuttal_sha256": wave.rebuttal_sha, "enforcement": wave.enforcement, "mode": mode,
        "dispute_input": forensic.get("dispute_input"),
        "structured": structured, "slot_executions": executions, "triad_raw": triad_raw,
        # The wave's "pending" block counts a lost seat as still owed; once no seat can still answer
        # (``_open_seats``), the record is decided by its answers, never held by that block.
        "blocked": bool(outcome.get("blocked")) and not (
            str(outcome.get("block_reason") or "") == "review_late_result_pending" and not _seats_open(forensic)),
        "block_reason": str(outcome.get("block_reason") or ""),
        "dispatch_refusal": refusal, "pending": _seats_open(forensic), "lost_seat_terminal": True,
        "degraded_reasons": degraded,
        "critical_findings": critical, "advisory_findings": advisory, "additional_findings": additional,
        "tests": {"policy": "NOT_RUN", "result": "unknown"},
        "preflight": {"status": "not_performed", "record_id": ""},
        "preflight_execution": dict(forensic.get("preflight_execution") or {"status": "unobserved"}),
        "reuse_key": wave.reuse_key if refusal is None else "", "retry_key": wave.retry_key,
        "panel": wave.panel.facts,
        "composition": str(wave.panel.facts.get("composition") or "full_pool"),
        "composition_reason": str(wave.panel.facts.get("reason") or ""),
        "chosen_by": str(wave.panel.facts.get("chosen_by") or "owner"),
    }


def subject_facts(frozen: Any, retention: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The record's subject; ``retained_checkout`` names the isolated checkout kept
    alive by open custody (``retention`` says what), ``""`` when it was removed."""
    spec = frozen.spec
    checkout = str(getattr(frozen, "checkout", "") or "")
    extra = getattr(frozen, "extra_subject_facts", None)  # a subject may state more identity than the git keys
    return {"root_kind": str(spec.root_kind), "root": str(spec.root), "kind": str(spec.kind),
            "base": str(spec.base or getattr(frozen, "parent_sha", "") or ""), "head": str(spec.head or ""),
            "governance_root": str(getattr(spec, "governance_root", "") or ""),
            "tree_sha": str(getattr(frozen, "tree_sha", "") or ""), "diff_sha": str(getattr(frozen, "diff_sha", "") or ""),
            "checkout": checkout, "retained_checkout": checkout if retention else "",
            "retention": dict(retention or {}), **(dict(extra() or {}) if callable(extra) else {})}


def _assigned_verdict(record: Any, outcome: Dict[str, Any]) -> Dict[str, Any]:
    """The decision over the ASSIGNED seats only; added seats never count. The
    quorum is ``adaptive_quorum`` of the assigned seats — one number, as the gate's."""
    from ouroboros.review_ledger import seat_open

    reason, counted = str(outcome.get("block_reason") or ""), [row for row in record.rows if not row["additional"]]
    return reduce_verdict(
        record.rows, quorum_required=adaptive_quorum(len(counted)) if counted else 0,
        gate_blocked=bool(outcome.get("blocked")) and reason not in _ROW_STATED_BLOCKS, gate_reason=reason,
        dispatch_refusal=record.dispatch_refusal, pending=any(seat_open(row) for row in counted))


def _finish_record(record: Any, wave: _Wave, outcome: Dict[str, Any], *, reuse_key: str,
                   retention: Optional[Dict[str, Any]] = None) -> None:
    record.subject = {**dict(record.subject or {}), **subject_facts(wave.frozen, retention)}
    if wave.capture_started_at:
        record.subject["capture_started_at"] = wave.capture_started_at
    record.brief = {**dict(record.brief or {}), "author_questions": list(wave.request.author_questions),
                    "checklist": {"layer": wave.layer, "body_fact": str(wave.fact.body), "how": str(wave.fact.how),
                                  "treat_as_body": wave.request.treat_as_body,
                                  "checklist_hash": str(wave.rules.get("checklist_hash") or ""),
                                  "rules_source": dict(wave.rules.get("rules_source") or {})}}
    brief_facts = getattr(wave.frozen, "brief_facts", None)  # a subject's own brief facts (a skill's lifecycle, rule)
    for key, value in (dict(brief_facts() or {}) if callable(brief_facts) else {}).items():
        if key == "checklist":
            record.brief["checklist"].update(dict(value or {}))
        else:
            record.brief[key] = value
    record.fingerprints = {**dict(record.fingerprints or {}), "reuse_key": reuse_key, "retry_key": wave.retry_key}
    additional = set(wave.panel.additional)
    for seat in record.rows:
        seat["additional"] = str(seat.get("seat_id") or "") in additional
    if additional and record.rows:
        # The verdict and its quorum are the ASSIGNED seats' alone; the panel block
        # describes everyone who sat (``panel_facts`` counts the added seats apart).
        verdict = _assigned_verdict(record, outcome)
        record.verdict = {**dict(record.verdict or {}), **verdict}  # ``brief.parts``: the questions seats were asked
        record.panel.update(panel_facts(record.rows, composition=record.panel["composition"],
                                        reason=record.panel["reason"], chosen_by=record.panel["chosen_by"]))
    record.panel["not_reached"] = panel_not_reached(record.rows, lost_is_terminal=True)
    if wave.request.surface == "preflight":
        for key in ("pool", "strictness", "pool_empty", "main_self_review", "reason_missing"):
            record.panel.pop(key, None)


def _write(drive: Any, record: Any, *, rejoin: bool = False) -> Tuple[Dict[str, Any], bool]:
    """Write the one record over its untouched reservation (revision 0) or as a first write. A rejoin, or a record a
    collector revised since its reservation, is merged under the same ledger lock, keeping what that dispatch's seats read:
    the subject's identity, the brief and the fingerprints with the reuse key over its rebuttal; the seats' answers, refs
    and custody facts are the settling wave's, and so is what its checkout retention kept, pending or settled (the writer
    alone decides whether its checkout survives). An unwritten record is answered as merged (else from memory) and says
    so; a rejoin that never read its record knows no whole bill."""
    def settle(prior: Dict[str, Any]) -> Dict[str, Any]:
        fresh = record.to_dict()
        if not rejoin and int(prior.get("revision") or 0) == 0:  # its own reservation, still untouched
            return fresh
        merged = settle_pending_payload(prior, fresh)
        # The collector may leave empty retention; this writer owns the checkout it kept.
        merged["subject"] = {**dict(merged.get("subject") or {}), **{
            key: fresh["subject"][key] for key in ("retained_checkout", "retention") if key in fresh.get("subject", {})}}
        return merged

    return _write_outcome(drive, record.record_id, settle, lambda _: record.to_dict(), rejoin=rejoin, first=record)


def _write_outcome(drive, record_id, merge, fallback, *, rejoin, first=None):
    """Keep the locked merge if the write fails. A collector can only revise its original record."""
    entered, prepared = False, None

    def settle(prior):
        nonlocal entered, prepared
        entered = True
        prepared = merge(prior)
        return prepared

    try:
        revised = revise_record(drive, record_id, settle)
        if revised is None and first is None:
            raise OSError("the original review record disappeared during collection")
        return (write_record(drive, first) if revised is None else revised), True
    except (OSError, ValueError) as exc:
        log.warning("review_change ledger record was not written", exc_info=True)
        payload = prepared if prepared is not None else fallback(entered)
        if rejoin and prepared is None:  # no current ledger read proves the whole bill
            payload["cost"] = {**dict(payload.get("cost") or {}), "unknown": True}
        verdict = dict(payload.get("verdict") or {})
        payload["verdict"] = {**verdict, "degraded_reasons": [*(verdict.get("degraded_reasons") or []), f"review_ledger_unwritten: {exc}"]}
        return payload, False


def _settle(ctx: ToolContext, wave: _Wave, facts: Dict[str, Any], outcome: Dict[str, Any],
            retention: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build, finish and write the one record; the result is read back from it."""
    from ouroboros.reviewer_slot_config import bind_reviewer_slot_record_id
    from ouroboros.tools.review_collection import continued_bill

    drive = ledger_root(ctx)
    record = build_wave_record(facts, surface=wave.request.surface, record_id=wave.record_id, drive_root=drive)
    _finish_record(record, wave, outcome, reuse_key=str(facts.get("reuse_key") or ""), retention=retention)
    if outcome.get("failure"):  # retained before the index row names the record
        record.verdict = {**dict(record.verdict or {}), "wave_failures": [wave_failure_note(drive, record, outcome["failure"])]}
    # A rejoin revises the original record. Only this wave's timestamped executions take its id.
    payload, durable = _write(drive, record, rejoin=wave.rejoin is not None)
    with contextlib.suppress(Exception):
        bind_reviewer_slot_record_id(dict(facts.get("slot_executions") or {}), str(payload.get("record_id") or ""))
    # An unwritten verdict leaves the paid reservation collectable from its exact producer receipts.
    if durable or not (outcome.get("attempt") or {}).get("paid"):
        durable = settle_attempt(ctx, wave, outcome, payload, facts) is not False and durable
    # A rejoin joins its purchase at $0 but for what its own workers did, as its ledger notes it (``_wave_context``'s).
    joined = None if wave.rejoin is None else continued_bill(payload, ctx._review_continuation_sends)
    result = _result_with_stopped_offers(ctx, payload, reused=False, cost=joined)
    result["durable"] = durable
    if wave.request.surface == SKILL:
        result["paid"] = bool((outcome.get("attempt") or {}).get("paid"))
    if wave.request.surface not in SINGLE_QUESTION:
        from ouroboros.review_history_view import queue_review_history_context
        queue_review_history_context(ctx, family="commit", repo_root=wave.root,
                                     record_id=str(payload.get("record_id") or ""))
    return result


def _result_with_stopped_offers(ctx: ToolContext, record: Dict[str, Any], *, reused: bool,
                                cost: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """First delivery and reuse read the original attempt's roster, like collection, without repairing it."""
    result = review_result(record, reused=reused, cost=cost)
    if not (offers := result["continuable_seats"]):
        return result
    from ouroboros.store import StoreError
    from ouroboros.tools.review_collection import offered_now, resolve_reference

    try:
        root, attempt, _ = resolve_reference(ctx, result["review_reference"])
        if attempt is None:
            raise ValueError("the original paid attempt or its recorded roster is unavailable")
        if str(record.get("task_id") or "") != str(ctx.task_id):  # a Continue reads its predecessor's wave (#2901)
            raise ValueError("a predecessor's stopped seat is its own author's to continue")
    except (OSError, StoreError, ValueError) as exc:
        result["continuable_seats"] = []
        result["continuation_unavailable"] = [
            {**{key: offer[key] for key in ("seat_id", "operation_id", "run_id")},
             "reason": "roster_unavailable", "message": f"roster_unavailable: {exc}"} for offer in offers]
    else:
        result.update(offered_now(ctx, root, attempt, record))
    return result


def review_result(record: Dict[str, Any], *, reused: bool, cost: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The tool's answer (contract item 3), read from one ledger record; ``cost``: this call's own share of a purchase
    it joined or continued (``continued_bill``), which ``reused`` never overrides; else a replay's $0 or a new bill."""
    from ouroboros.review_continuation import continuable_seats
    from ouroboros.review_execution_projection import ledger_seat_for_read, ledger_seat_model
    from ouroboros.review_price import retained_bill
    from ouroboros.review_projection import panel_observations

    verdict = dict(record.get("verdict") or {})
    checklist = dict((record.get("brief") or {}).get("checklist") or {})
    models, answers = panel_observations(record)
    bill = retained_bill(record)
    skill_usage = {}
    if record.get("surface") == SKILL:
        delivery = ((record.get("brief") or {}).get("skill") or {}).get("delivery") or {}
        seats = (delivery.get("seats") or {}).values()
        skill_usage = {"prompt_chars": max((seat.get("brief_chars") or 0 for seat in seats if isinstance(seat, dict)), default=0)}
    return {
        "record_id": str(record.get("record_id") or ""), "state": str(record.get("state") or ""),
        "revision": record.get("revision", 1),
        "review_reference": {"record_id": str(record.get("record_id") or ""),
                             "task_id": str(record.get("task_id") or ""),
                             "surface": record.get("surface") if record.get("surface") in SINGLE_QUESTION else "change"},
        "aggregate": str(verdict.get("aggregate") or ""),  # and why, in words where no verdict formed
        "reason": NOT_PERFORMED_PHRASES.get(reason := str(verdict.get("reason") or ""), reason),
        "per_question": dict(verdict.get("per_question") or {}),
        "per_row": dict(verdict.get("per_row") or {}),  # each seat's own verdict word, as the record reduced it
        "quorum": dict(verdict.get("quorum") or {}), "panel": {**dict(record.get("panel") or {}), **models},
        **({"panel_answers": answers} if answers else {}),
        "rows": [{**ledger_seat_for_read(row), "observed_model": ledger_seat_model(row) or "unknown"} if isinstance(row, dict) else row
                 for row in record.get("rows") or []], "subject": dict(record.get("subject") or {}),
        "checklist": {"layer": str(checklist.get("layer") or "core"),
                      "body_fact": str(checklist.get("body_fact") or "unknown"),
                      "how": str(checklist.get("how") or "unknown"),
                      "treat_as_body": bool(checklist.get("treat_as_body"))},
        "tests": dict(record.get("tests") or {"policy": "NOT_RUN", "result": "unknown"}),
        # This call's price (a replay's $0, its own workers' share) beside the purchase's bill as its record states it: a seat
        # subtotal whose gaps, a Light verdict reading billed apart from its seat included, stay unknown, never $0 or complete.
        "cost": dict(cost) if cost is not None else {"usd": 0.0, "unknown": False} if reused else dict(bill),
        "review_wave_id": record.get("review_wave_id"), "wave_cost": dict(bill), **skill_usage,
        "reused": reused,
        "continuable_seats": continuable_seats(record),
        "enforcement": str(record.get("enforcement") or ""),
        "enforcement_blocks": bool(record.get("enforcement_blocks")),
        "findings": {name: list(verdict.get(name) or [])
                     for name in ("critical_findings", "advisory_findings", "additional_findings")},
        "degraded_reasons": list(verdict.get("degraded_reasons") or []),
        "dispatch_refusal": record.get("dispatch_refusal"),
        **({"wave_failures": list(verdict["wave_failures"])} if verdict.get("wave_failures") else {}),
    }


def _words_since_reuse(ctx: ToolContext, record: Dict[str, Any]) -> Dict[str, Any]:
    """One host fact beside a reused verdict: my human's rows this run holds now that no retained brief of that
    record names (``owner_relay.words_unseen_in``: by identity; a brief that cannot be read back names every
    row), each as every section prints it (``owner_words.words_block``: a form whose typing went unrecorded reads
    as the host's data). Nothing is held and no seat is bought: the author judges whether they change what was asked."""
    from ouroboros.owner_relay import words_unseen_in
    from ouroboros.owner_words import words_block
    from ouroboros.review_ledger import read_source

    briefs: List[str] = []
    for source in (ref for seat in record.get("rows") or [] for ref in seat.get("source_refs") or []):
        if source.get("role") == "prompt" and source.get("status") == "retained":
            try:
                briefs.append(read_source(ledger_root(ctx), str(record.get("task_id") or ""),
                                          source).decode("utf-8", "replace"))
            except (OSError, ValueError, TypeError, KeyError):
                continue  # an unreadable brief names nothing as seen
    unseen = words_unseen_in(ctx, "\n".join(briefs))
    return {"owner_words_since_review": {
        "host_fact": "This reused review's seats were not sent these owner input records; nothing is held or "
                     "bought again: judge whether they change what was asked.",
        "rows": [words_block(row) for row in unseen]}} if unseen else {}


def _cycles_exhausted(ctx: ToolContext, wave: _Wave, held: int = 0) -> Optional[Dict[str, Any]]:
    """The ceiling of this wave's pool (``review_cycles.paid_review_pool``: code review of the root's whole work,
    or this root's result or skill waves), ``held`` waves left to a caller about to buy one; a skill wave
    outside any task (the manual lane) meets the same number per content version (owner Q23)."""
    from ouroboros.tools.commit_gate import check_review_cycles_ceiling

    if wave.request.surface == SKILL and not wave.root_task_id:
        from ouroboros.tools.review_skill import manual_lane_ceiling

        return manual_lane_ceiling(ctx, wave)
    probe = SimpleNamespace(**{**vars(ctx), "repo_dir": wave.root,
                               "_current_review_tool_name": wave_tool_name(wave.request)})
    return check_review_cycles_ceiling(probe, root_task_id=wave.root_task_id, held=held)


def _refuse_exhausted(ctx: ToolContext, wave: _Wave, exhausted: Dict[str, Any]) -> Dict[str, Any]:
    from ouroboros.review_cycles import emit_review_cycles_exhausted

    held = {"held": int(exhausted["held"])} if exhausted.get("held") else {}  # waves left to the caller's own panel
    allowance = exhausted.get("allowance")  # a code wave's: the work's allowance the ceiling read
    emit_review_cycles_exhausted(
        getattr(ctx, "event_queue", None), ctx.drive_root, surface=wave_tool_name(wave.request),
        task_id=str(getattr(ctx, "task_id", "") or ""), cycles_paid=int(exhausted["cycles_paid"]),
        cap=int(exhausted["cap"]), enforcement=wave.enforcement, root_task_id=wave.root_task_id,
        fingerprint=str(wave.frozen.diff_sha), root=str(wave.root), allowance=allowance, **held)
    outcome = {"blocked": True, "block_reason": "review_cycles_exhausted",  # ``cap``: the ceiling it met, a raise lifts it
               "dispatch_refusal": {"kind": "review_cycles_exhausted", "message": str(exhausted["message"]),
                                    "cap": int(exhausted["cap"]), **held}}
    result = _settle(ctx, wave, wave_facts(ctx, wave, outcome=outcome, forensic={}), outcome)
    result["message"] = str(exhausted["message"])
    return {**result, **({"code_review_allowance": allowance} if allowance else {})}


def _refuse_deadline_reserve(ctx: ToolContext, wave: _Wave, hit: Dict[str, Any]) -> Dict[str, Any]:
    msg = (f"Review wave skipped ($0): {hit['remaining_sec']:.1f}s remaining before the task deadline is within "
           f"the {hit['reserve_sec']:.0f}s finalization reserve; verify directly and deliver before the deadline.")
    outcome = {"blocked": True, "block_reason": "deadline_reserve",
               "dispatch_refusal": {"kind": "deadline_reserve", "message": msg, **hit}}
    result = _settle(ctx, wave, wave_facts(ctx, wave, outcome=outcome, forensic={}), outcome)
    result["message"] = msg
    return {**result, **_allowance(ctx, wave)}


def _allowance(ctx: ToolContext, wave: _Wave) -> Dict[str, Any]:
    """The work's code-review allowance beside a code wave's answer, ``{}`` beside a result or skill wave's
    (``review_cycles.allowance_field``): the mind sees from its first review how much of it is left."""
    from ouroboros.review_cycles import allowance_field

    return allowance_field(ctx, wave.root_task_id, wave_tool_name(wave.request), checkout=wave.root)


# --- The system review (``/review``) ----------------------------------------------

def system_review_row(reviewer: str = "", effort: str = "") -> Any:
    """``/review``'s one executor (decision 3A): an enabled catalog row named by id or
    handle, pool member or not, else the direct Main row; ``effort`` is the call's
    order (a compound route keeps its own)."""
    from ouroboros import reviewer_slot_config as slots

    if not reviewer:
        row = slots.main_review_row()  # Main's own failure (an invalid pin document) is not a catalog refusal
    else:
        try:
            row = slots.catalog_review_row(None, reviewer)
        except ValueError as exc:
            raise ReviewChangeArgumentError(f"reviewer {reviewer!r} is not an enabled catalog row ({exc})") from exc
    return (slots.row_at_effort_order(row, effort) or row) if effort else row


def _as_report(record: Any, drive: Any, text: str) -> None:
    """The system seat answers ``report`` alone, never a verdict question: no change or coupling answer, no verdict,
    its own status kept. The verdict is recomputed over no question (never PASS); a delivered report is retained."""
    for seat in record.rows:
        seat["parts"], seat["parts_answered"] = [REPORT_PART], [REPORT_PART] if text else []
        seat["answers"] = {REPORT_PART: _blank_answer(REPORT_PART, seat["status"])}
        if text:
            seat["source_refs"].append(retain_text_source(drive, record.task_id, record_id=record.record_id,
                                                          seat_id=seat["seat_id"], role="response", part=REPORT_PART,
                                                          text=text))
    verdict = reduce_verdict(record.rows, dispatch_refusal=record.dispatch_refusal)
    verdict["per_row"] = {seat["seat_id"]: REPORT_PART if seat["parts_answered"] else row_verdict(seat)
                          for seat in record.rows}
    record.verdict = {**dict(record.verdict or {}), **verdict, "report": {"delivered": bool(text), "chars": len(text)}}
    record.brief["parts"] = []


def _system_tree(system: pathlib.Path) -> Tuple[str, str]:
    """The live system tree as the reviewer finds it (``worktree_snapshot_tree``: tracked
    edits and untracked files over HEAD) and HEAD itself, ``""`` where git cannot say.
    Git reads no installed package: its head is the commit its installer recorded."""
    tree = ""
    with contextlib.suppress(Exception):
        from supervisor.update_candidate import worktree_snapshot_tree

        tree, _error = worktree_snapshot_tree("HEAD", cwd=str(system))
    return str(tree or ""), packaged_commit(system) if packaged_body(system) else _git_line(system, "rev-parse", "HEAD")


def system_seat_plan(row: Any) -> Dict[str, Any]:
    """The system seat in the wave's shared ``structured["rows"]`` contract (the one
    ``parallel_review._describe_review_wave`` and the gate write): route, effort, session
    target and profile, catalog id, a retrieving delivery — so the record names the row
    actually chosen, and names it even when the review is refused before any send."""
    from ouroboros.review_execution_projection import session_processing_fields
    from ouroboros.reviewer_slot_config import row_effort

    return {"slot_id": row.slot_id, "model": row.target_id, "route": row.kind,
            **session_processing_fields(row.kind, getattr(row, "row_processing", None)),
            "effort": row_effort(row), "session_target": row.session_target,
            "session_profile": row.profile_id, "subagent_id": row.subagent_id,
            "retrieves": True, "parts": [PART_CHANGE], "additional": False, "brief_sha": ""}


def run_system_review(ctx: ToolContext, *, reviewer: str = "", effort: str = "", goal: str = "",
                      author_questions: Sequence[str] = (), reason: str = "", llm: Any = None,
                      emit_progress: Any = None, deadline_at: str = "") -> Dict[str, Any]:
    """``/review`` = ``review_change(subject=system, surface=system)``: one seat (``system_review_row``)
    reads the whole system against BIBLE.md through ``deep_self_review`` (retrieving delivery, the
    memory whitelist inline) and writes a report, kept as that seat's answer in one ``surface=system``
    record. ``goal``, ``author_questions`` and ``reason`` are the call's own ask beside the standing
    questionnaire (``deep_self_review.SystemReviewAsk``): one typed object reaches the reviewer's brief
    and the record. The subject is the live tree snapshotted BEFORE the reviewer reads (a tree that
    moved under the review, or that Git could not compare, is a degraded reason). The report becomes
    ``memory/deep_review.md`` unless the review failed. Returns the record's result plus ``report``
    and ``usage``; ``BudgetExceeded`` propagates."""
    from ouroboros.deadline_utils import parse_deadline_ts
    from ouroboros.deep_self_review import SystemReviewAsk, _start_gap, report_failure_fields, run_deep_self_review
    from ouroboros.review_records import RECORDED_REVIEW_AUTHORITY, new_review_wave_id, reported_review_cost, review_failure_facts
    from ouroboros.tools.review import _owner_deadline_at
    from ouroboros.usage_accounting import UsageScope, current_usage_scope, usage_scope

    # The task's own deadline bounds the review whoever calls it (a tool call names none): an earlier
    # explicit one is kept, a later or unreadable one never widens it.
    deadline_at = min((at for at in (str(deadline_at or ""), _owner_deadline_at(ctx)) if parse_deadline_ts(at)),
                      key=parse_deadline_ts, default=str(deadline_at or ""))
    row = system_review_row(reviewer, effort)
    ask = SystemReviewAsk(goal=str(goal or ""), author_questions=tuple(str(q) for q in author_questions if str(q or "").strip()),
                          reason=str(reason or ""))
    system, drive, record_id = _system_repo(ctx), ledger_root(ctx), new_record_id()
    task_id, started = str(getattr(ctx, "task_id", "") or ""), utc_now_iso()
    if llm is None:
        from ouroboros.llm import LLMClient

        llm = LLMClient()
    tree, head = _system_tree(system)  # the tree the reviewer is about to read
    scope = current_usage_scope() or UsageScope()
    wave = str(getattr(scope, "review_wave_id", "") or "") or new_review_wave_id()
    with usage_scope(dataclasses.replace(scope, review_wave_id=wave)):  # the record and its sends share one round
        report, usage = run_deep_self_review(
            system, pathlib.Path(ctx.drive_root), llm,
            emit_progress or getattr(ctx, "emit_progress_fn", None) or (lambda _text: None),
            task_id=task_id, deadline_at=deadline_at, slot=row, ask=ask, usage_ctx=ctx)
    usage = dict(usage or {})
    failed = str(usage.get("execution_status") or "") == "infra_failed"
    refused = failed and str(usage.get("reason_code") or "") == "deep_self_review_unavailable"
    status = report_failure_fields(usage) if failed else {"status": "responded"}
    fact = body_fact(system, system_repo=system, data_dir=drive, treat_as_body=False)
    degraded = [f"system_review_failed: {usage.get('reason_code')}"] if failed and not refused else []
    after = _system_tree(system)
    if not (tree and after[0]):
        degraded.append("system_tree_comparison_unavailable: Git did not name the files' state both before and after the review")
    if any(was and now and was != now for was, now in zip((tree, head), after)):
        degraded.append(f"system_tree_moved_during_review: tree {tree[:12]}->{after[0][:12]} head {head[:12]}->{after[1][:12]}")
    record = build_wave_record({
        "task_id": task_id, "root_task_id": str(getattr(ctx, "root_task_id", "") or task_id),
        "review_wave_id": wave,
        "subject": {"root_kind": "system_repo", "root": str(system), "kind": "system", "base": head, "head": head,
                    "tree_sha": tree, "diff_sha": "", "checkout": ""},
        "goal": ask.effective_goal, "author_questions": list(ask.author_questions),
        "layer": layer_for(fact), "body_fact": str(fact.body), "body_how": str(fact.how),
        "enforcement": RECORDED_REVIEW_AUTHORITY,
        "structured": {"started_ts": started, "rows": [system_seat_plan(row)]},
        "slot_executions": dict(getattr(ctx, "_last_review_slot_executions", {}) or {}),  # the model the review ran on
        "triad_raw": [{"slot_id": row.slot_id, "status": "not_dispatched",
                       "cost_usd": reported_review_cost(usage)}] if refused else [{
            "slot_id": row.slot_id, **status, "raw_text": "" if failed else report,
            "model_id": str(usage.get("resolved_model") or ""), "cost_usd": reported_review_cost(usage),
            "capability_delta": list(usage.get("capability_delta") or []),
            "usage": {"review_source_delivery": _start_gap(usage)[0], **status.get("failure_details", {})},
            # A failed /review keeps its reason on the row, before the report text can be pruned.
            **(review_failure_facts({**status, "error": report}) if failed else {})}],
        "dispatch_refusal": {"kind": "reviewer_unavailable", "message": report} if refused else None,
        "degraded_reasons": degraded,
        "composition": "composed", "composition_reason": ask.reason, "chosen_by": "ouroboros" if reviewer else "owner",
    }, surface="system", record_id=record_id)
    _as_report(record, drive, "" if failed else report)
    if record.rows and (address := usage.get("system_review_producer")):
        record.rows[0]["system_review_producer"] = address
    # One row by the author's choice (decision 3A) is not a narrowed pool: the reason is
    # recorded as given and its absence is no ``reason_missing`` fact.
    record.panel = {**dict(record.panel or {}), "composition": "composed", "chosen_by": "ouroboros" if reviewer else "owner",
                    "reason": ask.reason, "reason_missing": False, "reviewers_requested": [reviewer] if reviewer else [],
                    "additional": [], "reviewer_effort": {"order": effort}}
    payload, durable = _write(drive, record)
    if not failed:
        target = pathlib.Path(ctx.drive_root) / "memory" / "deep_review.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(report, encoding="utf-8")
    result = review_result(payload, reused=False)
    result.update(durable=durable, report=report, usage=usage, report_delivered=not failed)
    return result


def run_review_change(ctx: ToolContext, *, _new_wave_scope=contextlib.nullcontext, **args: Any) -> Dict[str, Any]:
    """The tool's runtime entry, shared with the operator script: one subject, at
    most one paid wave, one ledger record. A deterministic call error raises
    ``ReviewChangeArgumentError`` before any reviewer is paid. In-process callers
    may scope fresh dispatch only, after exact reuse and rejoin and before reservation."""
    binding = args.pop("_resolved_binding", None)
    # In-process callers (the commit gate's look, the contributor lane) hand the test
    # execution they established; the tool surface has no such argument.
    supplied_execution = args.pop("_preflight_execution", None)
    public_execution = args.pop("_public_execution", False)
    # The host collecting a running wave it did not start names that wave's recorded round (its retry key): it
    # rejoins the open operation and never buys another wave (what it may still pay: ``review_pause.reference_terms``).
    rejoin_key = str(args.pop("_rejoin_retry_key", "") or "")
    # The host's delivery step hands the result subject it already froze, so the wave it dispatches or
    # collects is of exactly that material (a recapture could name a later artifact the seats never saw).
    frozen_result = args.pop("_frozen_result", None)
    # ``skill_review`` hands the frozen skill payload it built (``review_skill.skill_subject``): the only
    # way a skill subject enters this operation; with it, the panel its lifecycle already composed by
    # its own source (the Skills page composes as the owner, the tool as the mind).
    frozen_skill = args.pop("_frozen_skill", None)
    supplied_panel = args.pop("_panel", None)
    # Who seated this panel. The tool schema has no such argument; the host floor
    # passes ``host`` and every model call keeps the default.
    chosen_by = str(args.pop("_chosen_by", "") or "ouroboros")
    # The commit gate's look leaves this many of the pool's waves to the panel it runs before (0 for every tool call).
    cycles_held = int(bool(args.pop("_cycles_held", 0)))  # one panel wave, or none
    # The author's frames an in-process caller already froze (the commit gate's look, the operator script).
    supplied_frames = args.pop("_frames", None)
    request = parse_request(args)
    if request.subject == SKILL and frozen_skill is None:
        raise ReviewChangeArgumentError("subject=skill is skill_review's own: call skill_review for a skill payload")
    if request.subject == "system":
        require_system_review_authority(ctx)
        return run_system_review(ctx, reviewer=request.reviewers[0] if request.reviewers else "",
                                 effort=request.reviewer_effort, goal=request.goal,
                                 author_questions=request.author_questions, reason=request.reason)
    governance = _governance_repo(ctx)
    frames = review_frames.tool_frames(ctx, request.frames_manifest, supplied_frames)  # before any subject is read or seat paid
    required_root = False
    if request.subject == RESULT:
        from ouroboros.tools.review_result import (
            RESULT_LAYER, refuse_when_off, required_root_wave, result_subject, running_earlier_request,
        )

        refuse_when_off()  # before any subject is built or any seat is paid
        required_root = required_root_wave(ctx)
        result = frozen_result if frozen_result is not None else result_subject(ctx, request, governance_root=governance)
        if frozen_result is None:
            earlier = running_earlier_request(ctx, result)
            # Only to collect: the same unchanged call rejoins that round's open operation (no new wave); any other call
            # (another brief, a lost operation) reviews the request as it is now.
            if earlier is not result and pending_round_attempt(
                    ctx, root=pathlib.Path(earlier.spec.root), tool_name=wave_tool_name(request),
                    retry_key=review_retry_key(earlier, round_sha=_round_sha(request, earlier))) is not None:
                result = earlier
        root = pathlib.Path(result.spec.root)
        fact = body_fact(root, system_repo=governance, data_dir=ledger_root(ctx), treat_as_body=False)
        layer, spec = RESULT_LAYER, result.spec
    elif request.subject == SKILL:
        from ouroboros.review_body_fact import BodyFact
        from ouroboros.tools.review_skill import SKILL_LAYER

        result, root, spec = frozen_skill, pathlib.Path(frozen_skill.spec.root), frozen_skill.spec
        fact = BodyFact(body="false", how="skill_payload", detail="a skill payload is never the body")
        layer = SKILL_LAYER
    else:
        root_kind, root = resolve_review_root(ctx, binding, request)
        _verify_revisions(root, request)
        fact = body_fact(root, system_repo=governance, data_dir=ledger_root(ctx), treat_as_body=request.treat_as_body)
        layer = layer_for(fact)
        spec = ReviewSubjectSpec(root_kind=root_kind, root=str(root), kind=request.subject, base=request.base,
                                 head=request.head, governance_root=str(governance), surface=request.surface,
                                 body_fact=str(fact.body), body_how=str(fact.how), layer=layer)
    capture_started_at = utc_now_iso() if request.surface == "preflight" else ""
    frozen_index = freeze_subject(ctx, spec) if not rejoin_key and is_gate_subject(spec) else None
    retention: Dict[str, Any] = {}
    task_id = str(getattr(ctx, "task_id", "") or "")
    unfrozen: List[str] = []
    frames_digest = review_frames.frames_digest(frames)
    if frozen_index is not None and frozen_index.diff_text.strip():
        if collected := collect_index_round(ctx, frozen_index, _round_sha(request, frozen_index, frames_digest),
                                            request=request, label=_wave_label(request, root),
                                            explicit_base=_wave_label_prefix(request, against=True)):
            return collected
    early = refused = None
    if not rejoin_key and (frozen_index is not None or supplied_panel is not None or request.reviewers or request.coupling_only):
        try:
            early = (single_question_panel(supplied_panel, request.surface) if supplied_panel is not None else
                     compose_panel(request, body=layer == "body", required_root=required_root, chosen_by=chosen_by))
        except ReviewChangeArgumentError as exc:
            if frozen_index is not None:  # the exact saved choice was already sought
                raise
            refused = exc
    from ouroboros.review_state import replay_look_head
    from ouroboros.tools.review_change_custody import open_change_round
    from ouroboros.tools.review_subject import _frozen, _normalized_spec

    single = request.subject in SINGLE_QUESTION
    identity = result if single else frozen_index or _frozen(ctx, _normalized_spec(ctx, spec), "")
    if not str(getattr(identity, "diff_text", "") or "").strip():
        raise ReviewChangeArgumentError(f"subject={request.subject} of {root} has no change to review")
    key = review_retry_key(identity, round_sha=_round_sha(request, identity, frames_digest))
    tool_name = wave_tool_name(request)
    purchase_refusal = None
    if rejoin_key or frozen_index is not None:
        round_key = rejoin_key or index_dispatch_key(key, request, early)
    else:
        round_key, purchase_refusal = change_round_key(
            ctx, root, key, request=request, panel=early, tool_name=tool_name,
            system_index=(spec.root_kind, spec.kind) == ("system_repo", "index"), refusal=refused)
    from ouroboros.review_continuation import ContinuationRefused

    try:
        rejoin = open_change_round(ctx, root, round_key, tool_name) if frozen_index is None and round_key is not None else None
    except ContinuationRefused:
        raise
    except (OSError, ValueError) as exc:  # this round's own record: what it already bought is unknown, so nothing is sent
        gap = "The review state is busy" if isinstance(exc, TimeoutError) else "The review records could not be read"
        raise ReviewChangeArgumentError(f"{gap}; no review was sent: {exc}") from exc
    if rejoin is None and (rejoin_key or refused is not None):
        raise refused or ReviewChangeArgumentError("the running review named for collection has no open operation left")
    reading = (contextlib.nullcontext(identity) if single or purchase_refusal is not None else
               _read_subject(ctx, spec, retention, unfrozen, identity, round_key, rejoin))
    with reading as frozen:
        if rejoin is not None:
            from ouroboros.tools.review_change_custody import recorded_change_panel
            panel = recorded_change_panel(ctx, rejoin)
        elif early is not None:
            panel = early
        else:
            panel = compose_panel(request, body=layer == "body", required_root=required_root, chosen_by=chosen_by)
        if rejoin is None and public_execution:
            from ouroboros.review_waiting import bind_panel
            bind_panel(ctx, panel)
        with _panel_in_force(panel):
            wave = dataclasses.replace(_prepare_wave(ctx, request, frozen, panel, root=root, fact=fact, layer=layer,
                                                     rejoin=rejoin, frames=frames),
                                       execution=bind_execution_exhibit(supplied_execution, frozen,
                                                                        public=public_execution))
            if round_key is not None:
                wave = dataclasses.replace(wave, retry_key=round_key, capture_started_at="" if rejoin else capture_started_at)
            if rejoin is not None:
                wave = _rejoin_wave(ctx, wave, rejoin)
            else:
                try:
                    prior = reuse_or_none(ledger_root(ctx), wave.reuse_key, questions=request.author_questions,
                                          legacy_key=wave.legacy_reuse_key, owner_task=task_id)
                except (OSError, ValueError) as exc:  # this review may be paid already, in a record nobody can read now
                    raise ReviewChangeArgumentError(str(exc) if isinstance(exc, ValueError) else (
                        f"The review records could not be read; no review was sent: {exc}")) from exc
                if prior is not None:
                    from ouroboros.tools.review_collection import reference_lineage

                    replay_look_head(ledger_root(ctx), prior["record"])
                    return {**_result_with_stopped_offers(ctx, prior["record"], reused=True), **_words_since_reuse(ctx, prior["record"]),
                            **reference_lineage(ctx, prior["record"]), **_allowance(ctx, wave)}
                if purchase_refusal is not None:
                    raise purchase_refusal
                exhausted = _cycles_exhausted(ctx, wave, cycles_held)
                if exhausted is not None:
                    return _refuse_exhausted(ctx, wave, exhausted)
                from ouroboros.deadline_utils import review_deadline_reserve_exhausted

                if (reserve_hit := review_deadline_reserve_exhausted(ctx)) is not None:
                    return _refuse_deadline_reserve(ctx, wave, reserve_hit)
            from ouroboros.review_wave import producers_reading

            try:
                with _new_wave_scope() if rejoin is None else contextlib.nullcontext():
                    return _run_change_wave(ctx, wave, retention, unfrozen)
            finally:
                # A seat that registered before an interruption still reads the frozen checkout.
                retention.update(producers_reading(task_id, str(getattr(frozen, "checkout", "") or "")))


def _run_change_wave(author, wave, retention, unfrozen):
    with _wave_context(author, wave) as (ctx, gap):
        outcome = _dispatch(ctx, wave)
        forensic = _forensic(ctx)
        forensic["degraded_reasons"] = [*forensic["degraded_reasons"], *unfrozen, *([gap] if gap else [])]
        custody = _checkout_custody(ctx, forensic)
        retention.update(custody)
        if not custody:  # settled here: its delegated seats' history copies go
            review_frames.release_session_copies(ctx, (forensic.get("structured") or {}).get("retrieving_manifests"))
        kind = wave.request.surface if wave.request.surface in SINGLE_QUESTION else "change"
        settled = _settle(ctx, wave, wave_facts(ctx, wave, outcome=outcome, forensic=forensic), outcome, retention)
        review_pause.bind_wave_settlement(ctx, settled, surface=kind, retry_key=wave.retry_key,
                                          durable=settled.get("durable"), skill_lifecycle=kind == SKILL,
                                          seats=[*(getattr(ctx, "_last_triad_raw_results", None) or ()),
                                                 getattr(ctx, "_last_scope_raw_result", None)])
    return {**settled, **_allowance(author, wave)}


@contextlib.contextmanager
def _read_subject(ctx, spec, retention, unfrozen, identity, round_key, rejoin):
    """Read a new subject in isolation, or rejoin without rebuilding its recorded checkout."""
    from ouroboros.tools.review_change_custody import recorded_reading_checkout

    if rejoin is not None:
        if checkout := recorded_reading_checkout(ctx, rejoin):
            with isolated_checkout(ctx, spec, retain=lambda: retention, retained_checkout=checkout,
                                   staged_binding={"tree_sha": identity.tree_sha, "parents": [identity.parent_sha]}):
                yield dataclasses.replace(identity, checkout=str(checkout))
        else:
            yield identity
        return

    def isolated() -> Any:
        return isolated_checkout(ctx, spec, retain=lambda: retention,
                                 token=lambda _: checkout_token(round_key, task_id=str(getattr(ctx, "task_id", "") or "")),
                                 frozen_subject=identity)
    if not is_gate_subject(spec):
        with isolated() as frozen:
            yield frozen
        return
    if review_pause.receptive_active():
        with contextlib.ExitStack() as stack:
            try:
                frozen = stack.enter_context(isolated())
            except preparation_ended():
                raise
            except Exception as exc:
                unfrozen.append(f"receptive_wait_unavailable: the reviewed subject could not be frozen "
                                f"({type(exc).__name__}: {exc}); this wave kept the synchronous wait on the live index")
            else:
                yield frozen
                return
    with review_pause.receptive_author(None):
        yield identity


def _handle_new_review_change(
    ctx: ToolContext, root: str = "active_workspace", workspace_root: str = "", subject: str = "",
    base: str = "", head: str = "", surface: str = SURFACE, goal: str = "", scope: str = "",
    author_questions: Optional[List[str]] = None, reviewers: Optional[List[str]] = None, reason: str = "",
    coupling_only: Optional[List[str]] = None, reviewer_effort: str = "", review_rebuttal: str = "",
    treat_as_body: bool = False, answer: str = "", since_review: str = "", _resolved_binding: Any = None,
    wake_on: Any = None, frames_manifest: str = "",
) -> str:
    from ouroboros.review_continuation import ContinuationRefused

    if str(subject or "").strip() == SKILL or str(surface or "").strip() == SKILL:
        return argument_refusal(ctx, "TOOL_ARG_ERROR (review_change)",
                                ["subject=skill is skill_review's own: call skill_review(skill=...) for a skill payload"],
                                effect="No reviewer was dispatched.")
    try:
        from ouroboros.preflight_receipts import execution_exhibit
        exhibit = execution_exhibit(ctx)
        # The tool's interactive author may leave the wave on an addressed message (the
        # operator script's synchronous entry binds nothing).
        from ouroboros.review_waiting import left_wake_message, select_helpers
        state = select_helpers(ctx, wake_on)
        if str(subject or "").strip() == "system" and any((wake_on or {}).values()):
            raise ValueError("wake_on requires retained review custody; subject=system uses a synchronous report wait")
        with review_pause.receptive_author(review_pause.receptive_binding(ctx, state=state)):
            result = run_review_change(
                ctx, root=root, workspace_root=workspace_root, subject=subject, base=base, head=head, surface=surface,
                goal=goal, scope=scope, author_questions=author_questions, reviewers=reviewers, reason=reason,
                coupling_only=coupling_only, reviewer_effort=reviewer_effort, review_rebuttal=review_rebuttal,
                treat_as_body=treat_as_body, answer=answer, since_review=since_review, frames_manifest=frames_manifest,
                _resolved_binding=_resolved_binding, _preflight_execution=exhibit if exhibit.get("status") != "not_run" or exhibit.get("observed") else None,
                _public_execution=True)
    except ContinuationRefused as exc:  # a choice recorded on this round that could not be sent now
        begin_review_wait(ctx)  # a refused ask chooses no wait
        text = json.dumps(exc.payload(), ensure_ascii=False, indent=2, default=str)  # keep result refusals typed at $0 (#3304)
        return _publish_result_refusal_fact(ctx, text, exc.reason) if str(subject or "").strip() == RESULT else text
    except ValueError as exc:
        begin_review_wait(ctx)
        return argument_refusal(ctx, "TOOL_ARG_ERROR (review_change)", [str(exc)], effect="No reviewer was dispatched.")
    result.pop("usage", None)
    left = getattr(ctx, "_left_review_wait", None) or {}
    if left.get("surface") in {"change", RESULT, SKILL} and (event := left_wake_message(ctx, left.get("retry_key"))):
        result["message"] = (event + " while the reviewers ran: this call returned and their paid work continues "
                             "separately; " + left_wave_terms() + " " + str(result.get("message") or ""))
    text = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    return f"{result['message']}\n\n{text}" if result.get("message") else text


def left_wave_terms(*, commit: bool = False) -> str:
    """The one sentence every pending return gives about a wave its author left: the settlement notice reaches
    only a task that still runs (``review_pause.watch_left_review``); after the task ends the ledger record
    keeps the outcome, readable by id, and a late mark shows it only where the room's ownership is proven
    (``late_review_marks.owning_room``); collection by reference is its author's, and its recorded Continue
    successor collects a commit review or reads any other at $0 (``review_collection.collect_change``)."""
    return ("a [Review settled] notice follows if the whole wave settles while this task runs; after this task ends, the "
            "outcome stays in its record, readable by id, and shows as late feedback in this room when the room "
            "is known; collecting it through review_reference is "
            + ("this task's or its recorded Continue successor's." if commit else
               "this task's; its recorded Continue successor may read it, sending nothing."))


def _publish_result_refusal_fact(ctx: ToolContext, text: str, reason: str) -> str:
    """Publish the typed $0 refusal fact beside the refusal text (#3304): the Finish door reads it from this
    call's ``tool_result_meta`` and no longer counts the refused call as an examination, while the bound
    NOT_DISPATCHED run keeps its own exclusion. Status stays the call's own ``ok`` — nothing else changes."""
    return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=text,
                                                meta={"result_review_refusal": {"reason": str(reason)}}))


def _handle_review_change(ctx: ToolContext, review_reference: Any = None, *, continue_seats: Any = None,
                          author_conclusion: Any = None, read: Any = False, _resolved_binding: Any = None,
                          **args: Any) -> str:
    if read is not False and (read is not True or review_reference is None or args or continue_seats is not None
                              or author_conclusion is not None):  # refused before any repair, send or write (#3418)
        return argument_refusal(ctx, "TOOL_ARG_ERROR (review_change)", [
            "read=true goes with the exact review_reference alone (no continue_seats, author_conclusion, subject, "
            "brief or panel)"], effect="No reviewer was dispatched and no choice was repaired.")
    if author_conclusion is not None:  # the author's $0 word on a recorded code review's change (owner 1A)
        from ouroboros.tools.review_collection import conclude_change
        try:
            if review_reference is None or args or continue_seats is not None:
                raise ValueError("author_conclusion goes with the exact review_reference alone")
            return json.dumps(conclude_change(ctx, review_reference, author_conclusion), ensure_ascii=False, indent=2)
        except (ValueError, LookupError) as exc:
            return argument_refusal(ctx, "TOOL_ARG_ERROR (review_change)", [str(exc)], effect="No reviewer was dispatched.")
    if review_reference is None and continue_seats is not None:
        return argument_refusal(ctx, "TOOL_ARG_ERROR (review_change)", ["continue_seats needs the exact review_reference"],
                                effect="No reviewer was dispatched.")
    left = getattr(ctx, "_left_review_wait", None) or {}
    awaited = {} if review_reference is None or left.get("noticed") else left  # its notice ended a settled wait
    return _review_or_collect(ctx, review_reference, continue_seats, read, awaited, _resolved_binding, args)


@review_invocation
def _review_or_collect(ctx: ToolContext, review_reference: Any, continue_seats: Any, read: bool, awaited: Dict[str, Any],
                       _resolved_binding: Any, args: Dict[str, Any]) -> str:
    """Ask for a review, or collect the referenced one. The turn keeps the wait it has (``awaited``) when this call is
    refused, reads another review, or collects another one without leaving its reviewers."""
    from ouroboros.review_continuation import ContinuationRefused
    from ouroboros.review_state_records import ReviewStateLockError
    from ouroboros.review_waiting import publish_delivery
    from ouroboros.tools.review_collection import collect_change, state_busy_refusal

    payload: Dict[str, Any] = {}
    if review_reference is None:
        text = _handle_new_review_change(ctx, _resolved_binding=_resolved_binding, **args)
        # The record id is also returned to direct callers; the metadata is for the loop.
        with contextlib.suppress(ValueError, TypeError):
            payload = json.loads(text[text.index("{"):])
        if payload.get("dispatch_refusal") and str((payload.get("review_reference") or {}).get("surface") or "") == "result":
            # A $0 refusal sent nothing: the typed fact lets the Finish door and the record agree this call
            # examined nothing (#3304), while the bound NOT_DISPATCHED run keeps its own exclusion.
            text = _publish_result_refusal_fact(ctx, text, str(payload["dispatch_refusal"].get("kind") or "refused"))
    else:
        try:
            if args:
                raise ValueError("review_reference cannot be combined with subject, brief or panel arguments")
            payload = collect_change(ctx, review_reference, continue_seats, read=read)
            text = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
        except ContinuationRefused as exc:  # a typed $0 refusal naming the current offer
            text = json.dumps(exc.payload(), ensure_ascii=False, indent=2, default=str)
        except ReviewStateLockError as exc:  # recoverable: the wave and its record stay as they are (#2779)
            text = _publish_tool_result(ctx, ToolResult(status="unavailable", code="LEGACY_UNAVAILABLE", text=state_busy_refusal(exc)))
        except (ValueError, LookupError) as exc:
            text = argument_refusal(ctx, "TOOL_ARG_ERROR (review_change)", [str(exc)], effect="No reviewer was dispatched.")
    deliver = payload.get("durable") is not False or (review_reference is None and not payload.get("reused"))
    try:
        record = load_record(ledger_root(ctx), str(payload["record_id"])) if deliver and payload.get("record_id") else None
    except (OSError, ValueError):
        record = None
    # The receipt covers only the rows this text rendered and the verdict a settled result payload named.
    told = payload.get("aggregate", "") if payload.get("state") == "settled" and (payload.get("review_reference") or {}).get("surface") == RESULT else ""
    if record:
        text = publish_delivery(ctx, text, record, rendered_rows=payload.get("rows") or [], rendered_verdict=told)
    refused = payload.get("dispatch_refusal") or (review_reference is not None and not payload)
    other = awaited and awaited.get("record_id") != payload.get("record_id")
    if refused or (other and (read or not ctx._left_review_wait)):
        begin_review_wait(ctx)  # this call's own copy: nothing is handed over
    elif awaited and not other and ctx._review_wait_selection is None:
        ctx._review_wait_selection = {}  # the record alone answered: end its wait when the caller takes the result
    return text


def _review_change_tool_timeout_sec() -> Optional[float]:
    # The plan_task envelope: a settlement bound covering an API transport read or a
    # delegated session's lifetime-bounded window, never a cognition cutoff; ``None``
    # without a lifetime (the wave's drain and the system report observe owner controls).
    lifetime = get_task_abs_ceiling_sec()
    if lifetime is None:
        return None
    return (max(float(get_llm_transport_read_timeout_sec() + get_finalization_grace_sec()), float(lifetime))
            + get_finalization_grace_sec())


_DESCRIPTION = (
    "Ask reviewers, other minds, to judge this task's result, a change or the whole system. "
    "subject=result: does this task's result do what was asked? They read the reply (by default my latest), the files "
    "and effects the task produced, and what was asked. With Task review on Auto nobody does this for me: I ask when "
    "another mind's check could change what I deliver or my human asks for one. "
    "subject=worktree (the live files), index (what is staged) or base..head (commits, with base and head): a change in a "
    "repository. It commits nothing: changes of Ouroboros's own body land only through commit_reviewed, which asks its own "
    "panel; in any other repository a review happens only when I call this. "
    "subject=system with surface=system is /review: one row reads the whole system against BIBLE.md, the call waits for "
    "the report, and every call pays anew. "
    "goal, scope and author_questions tell the reviewers what it is for and what to look at. No tests are run "
    "(tests.policy=NOT_RUN). A new review freezes its subject and is one paid wave, recorded in the ledger; one about code "
    "counts in this work's single paid allowance, shared with commit_reviewed (code_review_allowance). The same subject, "
    "surface, panel and ask return the settled verdict for free (reused=true), even after a guide change; if that wave "
    "settled without one, they buy a new wave. A message that reaches me while the reviewers read returns the call as "
    "pending: they go on, and a saved wait can notify this task. A verdict never locks anything. surface=preflight is an "
    "early look by the one row I name in reviewers."
)


def _string(description: str, **extra: Any) -> Dict[str, Any]:
    return {"type": "string", "default": "", "description": description, **extra}


def _names(description: str) -> Dict[str, Any]:
    return {"type": "array", "items": {"type": "string"}, "default": [], "description": description}


def get_tools() -> List[ToolEntry]:
    from ouroboros.review_continuation import CONTINUE_SEATS_SCHEMA
    from ouroboros.review_doctrine import CONCLUSION_STATES
    from ouroboros.review_waiting import wake_on_schema
    properties = {
        "wake_on": wake_on_schema(),
        "review_reference": {"type": "object", "description": (
            "The exact reference a review returned. With read=true, read that review without sending, also after I "
            "have edited its subject. Alone, it collects the answers of the same wave, and may pay for a chosen or "
            "carried start or a Light reading. With continue_seats, record and send a new choice.")},
        "read": {"type": "boolean", "description": "With review_reference alone: a pure $0 read, never a send."},
        # The direct-OpenAI custom description holds the opening and the shorter fields only (#2628): the seat
        # shape lives in the prose and in parse_selections' $0 refusal, not in this wire's schema clause.
        "continue_seats": {"type": "array", "items": {"type": "object"}, "description": CONTINUE_SEATS_SCHEMA["description"]},
        # The same bound: its shape lives in this prose and in conclude_change's $0 refusal (Astra RQ1 F12).
        "author_conclusion": {"type": "object", "description": (
            "With review_reference alone, $0: {state: " + " | ".join(CONCLUSION_STATES) + ", rationale}: that code "
            "review's change was given up, merged with no pr_merge receipt, or is in work (again, or beyond the one "
            "delivery a merge ends). No seat is sent; no verdict, answer, standing, brief or card changes; a window "
            "that cannot hold the work may show a concluded review's decisions as their list, each reviewer's words "
            "one read away.")},
        "root": _string("The bound repository: the active workspace or the system repository.",
                        enum=list(ROOTS), default="active_workspace"),
        "workspace_root": _string("A registered folder to review instead (schedule_subagent's workspace_root policy)."),
        "subject": {"type": "string", "enum": list(PUBLIC_SUBJECT_KINDS),
                    "description": ("What the reviewers read. result: the reply and the files and effects the task produced, "
                                    "frozen by digest, so a view of the result I looked at (a page, a slide, a frame) "
                                    "reaches them only as a produced file. They judge the result, and the method only where "
                                    "the owner's words or explicit choice fixed it. A result I revise after its review is "
                                    "reviewed again only if I ask: delivering it is my own acceptance. When a Required "
                                    "root delivers unreviewed, the host asks the whole pool. Result reviews count their own "
                                    "paid cycles.")},
        "base": _string("Base revision (required for base..head; index/worktree default HEAD)."),
        "head": _string("Head revision (base..head only)."),
        "surface": _string("change = the panel review; preflight = an optional early look, never the commit panel; result is "
                           "implied by its subject.", enum=list(PUBLIC_SURFACES), default=SURFACE),
        "answer": _string("subject=result only: the reply under review. Omitted = my latest reply in this task."),
        "goal": _string("What the change is meant to achieve."),
        "scope": _string("What the change deliberately covers."),
        "author_questions": _names("My own questions to the reviewers, passed verbatim."),
        "reviewers": _names("Ticked rows of the review pool (counted) or other enabled catalog rows (added critics: "
                            "heard, not counted), by id or handle. Omitted = the whole pool. Outside Cyber Pro a panel "
                            "needs at least one ticked reviewer, and for Ouroboros's own body or a result on a Required "
                            "root also a reason when it names fewer than all; otherwise it is refused at $0. Cyber Pro "
                            "composes freely; added critics alone, which only it seats, give no verdict (NOT_PERFORMED, "
                            "reused for free once all have answered) and no Required review. surface=preflight takes "
                            "exactly one enabled row, ticked or not; subject=system one, or Main when omitted."),
        "reason": _string("Why this panel, recorded with it. Required outside Cyber Pro when I name fewer than all ticked "
                          "reviewers for Ouroboros's own body or a result on a Required root."),
        "coupling_only": _names("Extra critics for the coupling question only; outside the quorum."),
        "reviewer_effort": {"type": "string", "enum": list(EFFORT_SCALE), "description": (
            "Panel strength for THIS wave; outranks each seat's effort (a compound route keeps its own). "
            "Omitted = the owner's settings.")},
        "review_rebuttal": _string("My answer to earlier waves' findings; buys a new wave. Every later code "
                                   "review of this task (this tool, the commit gate) reads it, whichever copy or "
                                   "checkout it reviews; a result review takes its own."),
        "treat_as_body": {"type": "boolean", "default": False, "description": (
            "Ouroboros's own body is reviewed by the body layer of the checklist, other repositories by its universal "
            "core. true raises a root whose body fact is unknown (git cannot place it: no remote, no copy binding) to the "
            "body layer. A recognized body and a recognized foreign root are unchanged; the record notes the raise.")},
        "since_review": _string(
            "A review_record_id of an earlier change review of this same repository (another task or copy of "
            "it) to compare with: seats are shown what changed since that review's subject, its verdict only as a "
            "label of those earlier bytes; no PASS or finding carries over. An unknown, foreign or "
            "unreadable record is a stated comparison gap. Omitted: the reviews this task already bound on this "
            "checkout are compared."),
        "frames_manifest": review_frames.FRAMES_MANIFEST_SCHEMA,
    }
    schema = {"name": "review_change", "description": _DESCRIPTION,
              "parameters": {"type": "object", "properties": properties, "required": []}}
    return [ToolEntry("review_change", schema, _handle_review_change, timeout_sec=_review_change_tool_timeout_sec())]
