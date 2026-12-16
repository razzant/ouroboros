"""Multi-model review and unified pre-commit review gate."""

import json
import logging
import pathlib
from typing import Any, List, Optional

from ouroboros.llm import LLMClient  # noqa: F401 -- facade import surface; leaves read it through the call-time handle
from ouroboros.utils import (
    run_cmd,
    estimate_tokens,  # noqa: F401 — patchable seam: fit_triad_prompt resolves it through THIS namespace
    truncate_review_artifact,  # noqa: F401 -- facade import surface; leaves read it through the call-time handle
)
from ouroboros import config as _cfg  # noqa: F401 -- facade import surface; leaves read it through the call-time handle
from ouroboros import review_frames
from ouroboros.review_overrides import record_override
from ouroboros.owner_words import owner_words_text
from ouroboros.review_substrate import SLOT_ID_PREFIX, TYPED_FAILURE_FACT_KEYS, slot_id_for_row  # noqa: F401 -- facade import surface; leaves read it through the call-time handle
from ouroboros.tools.registry import ToolContext
from ouroboros.triad_review import (
    REVIEW_JSON_ARRAY_CONTRACT,  # noqa: F401 -- facade import surface (tests and leaves read it here)
    extract_json_array,
    review_query_error_payload as _review_query_error_payload,  # noqa: F401 -- facade import surface; leaves read it through the call-time handle
)
from ouroboros.tools.review_response import (
    parse_model_response as _parse_model_response,  # noqa: F401 -- facade import surface; leaves read it through the call-time handle
    review_operation_fields as _review_operation_fields,  # noqa: F401 -- facade import surface; leaves read it through the call-time handle
)

log = logging.getLogger(__name__)


# The window/limit names below stay importable and MONKEYPATCHABLE on this
# module: ``review_admission.fit_triad_prompt`` resolves them through this
# namespace at call time (tests pin that seam).
from ouroboros.reviewer_window import reviewer_context_window, window_scaled_reserves  # noqa: F401
from ouroboros.tools.review_synthesis import quorum_input_token_limit as _quorum_input_token_limit  # noqa: F401
from ouroboros.tools.review_helpers import (
    REPO_ROOT as _REPO_ROOT,
    load_checklist_section as _load_checklist_section_precise,  # noqa: F401 -- retained test/facade patch seam
    load_checklist_layers,
    load_governance_doc,  # noqa: F401 -- retained test/facade patch seam
    build_touched_file_pack,
    pack_omission_note,
    triad_pack_exclusions,
    goal_forms,
    build_scope_section,
    review_drive_root,  # noqa: F401 -- facade import surface; leaves read it through the call-time handle
    build_rebuttal_section,
    CRITICAL_FINDING_CALIBRATION,  # noqa: F401 -- facade import surface (devtools/measure_review_pack.py reads the packet parts here)
    anti_pattern_lock_guard,  # noqa: F401 -- facade import surface (same)
    review_preamble,  # noqa: F401 -- facade import surface (same)
    build_review_history_section as _build_review_history_section,  # noqa: F401 -- retained test/facade patch seam
    calibrated_input_token_limit,  # noqa: F401 — patchable seam (see note above)
    emit_review_usage,  # noqa: F401 -- facade import surface; leaves read it through the call-time handle
    format_name_status_for_preflight,
    REVIEW_PROMPT_TOKEN_BUDGET,  # noqa: F401 — patchable seam (see note above)
    cyber_review_authority,
    review_subject_pulse,
    single_line as _single_line,
)


# Derived alias; ``review_helpers.REPO_ROOT`` remains the repo-root SSOT.
_CHECKLISTS_PATH = _REPO_ROOT / "docs" / "CHECKLISTS.md"


def _owner_deadline_at(ctx: Any) -> str:
    """The task's owner deadline (ISO text) from the tool context, or ''."""
    metadata = getattr(ctx, "task_metadata", None) if ctx is not None else None
    return str(metadata.get("deadline_at") or "") if isinstance(metadata, dict) else ""


# Unified pre-commit review gate.

def _load_checklist_section(layer: str = "body") -> str:
    """Load the change-review checklist for ``layer`` (`review_helpers.
    load_checklist_layers`), fail-closed if missing/malformed.

    For the body layer the standing-disclosure archive rides along: packet-only
    (api) reviewers have no repository tools, so a bare pointer to
    docs/CHECKLISTS_ARCHIVE.md would be unresolvable for them and settled
    owner-accepted narrowings could be re-raised (#447 stage-3 wave). The
    archive is small and binding — the extraction slimmed the live checklist
    FILE, not the reviewer's contract. The core layer (a subject that is not
    the Ouroboros body) carries neither the body items nor the archive: its
    disclosures are about Ouroboros's own surfaces."""
    try:
        section = load_checklist_layers(layer)
    except (FileNotFoundError, ValueError):
        raise
    except Exception as e:
        raise FileNotFoundError(
            f"docs/CHECKLISTS.md not found or malformed: {e}"
        ) from e
    if layer != "body":
        return section
    archive_path = _REPO_ROOT / "docs" / "CHECKLISTS_ARCHIVE.md"
    try:
        archive = archive_path.read_text(encoding="utf-8").strip()
    except OSError as e:
        # Fail-closed like the checklist itself: the archive is the same
        # binding reviewer contract as the checklist — silently
        # reviewing without the standing disclosures would let settled
        # owner-accepted narrowings be re-litigated.
        raise FileNotFoundError(
            f"docs/CHECKLISTS_ARCHIVE.md not readable: {e}"
        ) from e
    if archive:
        section = f"{section}\n\n{archive}"
    return section


# The packet prompt's templates live with the brief builders (one brief, two
# parts); the module-level names stay importable and patchable here.
from ouroboros.tools.review_admission import (  # noqa: E402, F401 -- intentional public re-exports
    PACKET_TEMPLATE_DYNAMIC as _REVIEW_PROMPT_TEMPLATE_DYNAMIC,
    PACKET_TEMPLATE_STABLE as _REVIEW_PROMPT_TEMPLATE_STABLE,
)


def _parse_review_json(raw: str) -> Optional[list]:
    """Best-effort extraction of a JSON array from model output."""
    return extract_json_array(raw, normalize=True)


def _git_show_staged(repo_dir, path: str) -> Optional[str]:
    """Return indexed text (None only for absence); propagate failed reads."""
    from ouroboros.commit_admission import read_release_file
    return read_release_file(repo_dir, path, source="index")


def _preflight_check(commit_message: str, staged_files: str | list[tuple[str, str]],
                     repo_dir, *, neutral_allowed: Optional[bool] = None) -> Optional[str]:
    """Fast deterministic review preflight for common incomplete staged diffs.

    Only exact mechanical checks live here — ones that compare real staged
    artifacts (version-carrier sync, README changelog row, P9 history limits,
    conftest.py hygiene). Standalone prepared-index review admits neutral
    contributions; commit callers pass their candidate or managed-update authority.
    Two lexical heuristics were deliberately removed
    (issue #447): the commit-message version-reference guess (its "version"
    substring test matched "conversion") and the ".py under ouroboros/ or
    supervisor/ requires tests/ staged" predicate (it refused comment-only
    diffs and accepted tests/README.md as coverage). Both duties now live in
    the semantic checklist: docs/CHECKLISTS.md Change Review Checklist item 4
    (tests_affected) and Ouroboros Body Layer item 12 (version_bump).
    """
    import string as _string

    file_status = staged_files
    if isinstance(staged_files, str):  # older callers supply status lines ("A  path") or plain filenames
        file_status = []
        for raw in staged_files.splitlines():
            if not (raw := raw.strip()):
                continue
            if len(raw) >= 4 and raw[0] in _string.ascii_uppercase and raw[1:3] == "  ":
                file_status.append((raw[0], raw[3:].rsplit(" -> ", 1)[-1].strip()))
            else:
                file_status.append(("M", raw))

    # active_staged excludes deletions for companion-file checks.
    staged_set = {path for _, path in file_status}
    active_staged = {path for status, path in file_status if status != "D"}
    # Added and copied paths are new; a rename's new path is too (every caller hands it as an added path already).
    new_files = {path for status, path in file_status if status in ("A", "C", "R")}
    from ouroboros.commit_admission import release_metadata_diagnostics, format_release_metadata_preflight
    release_error = format_release_metadata_preflight(release_metadata_diagnostics(
        repo_dir, sorted(active_staged), source="index",
        read_text=lambda path: _git_show_staged(repo_dir, path), deleted=sorted(staged_set - active_staged),
        neutral_allowed=neutral_allowed,
    ))
    if release_error:
        return release_error

    # The version-reference and tests-required lexical heuristics were removed
    # here (false blocks: a "conversion" commit told to bump VERSION; a
    # comment-only .py diff refused for missing tests). See docstring —
    # CHECKLISTS.md items 4/12 own these duties semantically.

    # A new runtime module owes what makes it a row of the live map: its `[modules]` entry in the manifest of this
    # same subject, and a docstring lead (`module_map` reads both). Whether the hand-kept directory (§1.1) and its
    # owning manual say enough is the reviewer's judgment: the diff pulse says whether the change touches them, and
    # no manual edit is demanded here, since a mandatory touch buys an edit that documents nothing (BIBLE P3:
    # review coverage is diagnostic, never a veto). ``repo_dir``'s index is the subject, a frozen base..head
    # review's isolated checkout included; an index that cannot be read is unavailable evidence, never a pass.
    # A package's `__init__.py` owes its row but no docstring lead.
    from ouroboros.code_shape_facts import runtime_module

    new_logic_files = sorted(f for f in new_files if runtime_module(f))
    if new_logic_files:
        import ast

        from ouroboros.code_intelligence_architecture import DOMAIN_MANIFEST_RELPATH, load_domain_manifest

        problems, unread, bare, listed = [], [], [], None
        try:
            manifest_text = _git_show_staged(repo_dir, DOMAIN_MANIFEST_RELPATH)
            listed = load_domain_manifest(pathlib.Path(repo_dir), manifest_text).modules if manifest_text is not None else {}
        except ValueError as exc:
            problems.append(f"`{DOMAIN_MANIFEST_RELPATH}` does not parse: {exc}")
        except Exception as exc:
            unread.append(f"`{DOMAIN_MANIFEST_RELPATH}`: {exc}")
        if listed is not None and (unlisted := [f for f in new_logic_files if f not in listed]):
            problems.append(f"no `[modules]` row in `{DOMAIN_MANIFEST_RELPATH}` for: {unlisted[:5]}")
        for path in new_logic_files:
            try:
                source = None if pathlib.PurePosixPath(path).name == "__init__.py" else _git_show_staged(repo_dir, path)
                if source is not None and not (ast.get_docstring(ast.parse(source)) or "").strip():
                    bare.append(path)
            except SyntaxError:
                pass  # the syntax preflight names it
            except Exception as exc:
                unread.append(f"`{path}`: {exc}")
        if bare:
            problems.append(f"no module docstring (the map's lead for the module) in: {bare[:5]}")
        if problems or unread:
            rows = ("\n".join(f"  - {line}" for line in (*problems, *(f"Unavailable: {u}" for u in unread)))
                    + f"\n  Currently staged: {', '.join(sorted(staged_set)) or '(none)'}")
            if unread:  # each marker a literal first line: an interpolated one could be recorded as a success
                return ("⚠️ PREFLIGHT_UNAVAILABLE: the subject's index could not be read to check that a new module "
                        "in ouroboros/ or supervisor/ is a row of the body's live map (Bible P6):\n" + rows)
            return ("⚠️ PREFLIGHT_BLOCKED: a new module in ouroboros/ or supervisor/ is not yet a row of the body's "
                    "live map (Bible P6):\n" + rows)

    # conftest.py must not contain collectable module-level tests.
    conftest_files = [f for f in active_staged if pathlib.Path(f).name == "conftest.py"]
    if conftest_files:
        import ast as _ast
        for cf in conftest_files:
            try:
                cf_text = _git_show_staged(repo_dir, cf)
                if not cf_text:
                    continue
                tree = _ast.parse(cf_text, filename=cf)
                # Nested helpers inside fixtures are not pytest-collected.
                test_fns = [
                    node.name for node in tree.body
                    if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef))
                    and node.name.startswith("test_")
                ]
                if test_fns:
                    shown = test_fns[:5]
                    omission = f" (⚠️ showing first 5 of {len(test_fns)})" if len(test_fns) > 5 else ""
                    return (
                        f"⚠️ PREFLIGHT_BLOCKED: {cf} contains test functions: "
                        f"{shown}{omission}.\n"
                        "  conftest.py is for fixtures/hooks only. Move test_ functions "
                        "to a test_*.py file so pytest can discover them properly.\n"
                        f"  Currently staged: {', '.join(sorted(staged_set)) or '(none)'}"
                    )
            except Exception:
                pass  # Non-fatal: AST parse failure or git error, skip this file

    return None


def _review_entry(
    *,
    severity: str,
    item: str,
    reason: str,
    model: str = "",
    tag: str = "triad",
    verdict: str = "FAIL",
    obligation_id: str = "",
) -> dict:
    entry = {
        "severity": severity,
        "item": item,
        "reason": reason,
        "tag": tag,
        "verdict": verdict,
    }
    if model:
        entry["model"] = model
    if obligation_id:
        entry["obligation_id"] = obligation_id
    return entry


def _append_review_warning(ctx: ToolContext, text: Any) -> None:
    if isinstance(text, dict):
        ctx._review_advisory.append(text)
        return
    warning = _single_line(str(text))
    if warning:
        ctx._review_advisory.append(warning)


def _handle_review_block_or_warning(ctx: ToolContext, blocked_msg: str, advisory_prefix: str) -> None:
    """Record the signal the wave continued past, for the author's decision on the returned outcome."""
    if cyber_review_authority():
        advisory_prefix = "Cyber Pro: review does not prohibit action; original signal follows. "
    record_override(ctx, blocked_msg)
    _append_review_warning(ctx, advisory_prefix + blocked_msg)
    ctx._review_iteration_count = 0
    ctx._review_history = []
    return None


def _collect_review_findings(ctx: ToolContext, model_results: list, row_plan: Optional[dict] = None) -> tuple[list[str], list[str], list[str], list[dict]]:
    """Parse every seat's answer by the parts it was asked (contract A for a
    packet seat, contract B for a seat asked ``coupling``) and sort the FAIL
    items into critical/advisory findings. Returns ``(critical_fails,
    advisory_warns, errored_models, triad_raw_results)``."""
    from ouroboros.triad_review import emit_review_model_error_events, parse_seat_answers

    plan = row_plan or {}
    row_parts = {str(slot): tuple(parts) for slot, parts in zip(plan.get("slot_ids") or [], plan.get("parts") or [])}
    # A single-question wave may declare which items block (a skill wave's checklist rule):
    # the parser applies it before any verdict is read.
    parsed = parse_seat_answers({"results": model_results}, row_parts, severity_policy=plan.get("severity_policy"))
    # #1578: the one canonical owner; a run-level failure already logged is skipped.
    emit_review_model_error_events(ctx, parsed, source="multi_model_review")
    critical_fails: List[str] = []
    advisory_warns: List[str] = []
    structured_critical: List[dict] = []
    structured_advisory: List[dict] = []
    triad_raw_results = [record.to_dict() for record in parsed.actor_records]
    advisers = {sid for sid, extra in zip(plan.get("slot_ids") or [], plan.get("additional") or []) if extra}
    for raw in triad_raw_results:
        if not raw.get("outcome"):  # Historical envelopes have no saved assignment result.
            raw["additional"] = raw.get("slot_id") in advisers
    errored_models = [record.model_id for record in parsed.actor_records if record.status == "error"]

    for record in parsed.actor_records:
        if record.status == "error":
            advisory_warns.append(
                f"[{record.model_id}] Model unavailable this round (transport error). "
                "Full raw response preserved in triad_raw_results (status='error')."
            )
            structured_advisory.append(_review_entry(
                severity="advisory",
                item="review_model_unavailable",
                reason=(
                    f"Model unavailable this round (transport error): {record.model_id}. "
                    "Full raw response preserved in triad_raw_results actor record."
                ),
                model=record.model_id,
            ))
            continue
        if record.status == "parse_failure":
            advisory_warns.append(
                f"[{record.model_id}] Could not parse structured review output (parse_failure). "
                "Full raw response preserved in triad_raw_results (status='parse_failure')."
            )
            structured_advisory.append(_review_entry(
                severity="advisory",
                item="review_model_parse_failure",
                reason=(
                    f"Could not parse structured review output from {record.model_id}. "
                    "Full raw response preserved in triad_raw_results actor record."
                ),
                model=record.model_id,
            ))
            # A parsed object no part of which was countable falls through to the per-part diagnostics.
        elif record.status != "responded":
            continue
        for part, answer in (record.answers or {}).items():
            if answer.get("status") != "responded":
                error = str(answer.get("error") or "")
                if error:
                    # The seat spoke but this part is not countable: the error is a
                    # typed advisory entry (it reaches the record and the author),
                    # not only a log line.
                    advisory_warns.append(f"[{record.model_id}] Part '{part}' unanswered: {error}")
                    structured_advisory.append(_review_entry(
                        severity="advisory", item=f"review_{part}_unanswered",
                        reason=f"Part '{part}' unanswered: {error}", model=record.model_id))
                # FAIL rows of a matrix the gate could not count stay visible as
                # diagnostics (their severity named in the text; nothing counted).
                for item in answer.get("discarded") or []:
                    reason = (f"not counted ({part} answer unanswered: {error or 'invalid'}); "
                              f"the seat's {str(item.get('severity') or 'advisory')} FAIL said: {item.get('reason', '')}")
                    structured_advisory.append(_review_entry(
                        severity="advisory", item=str(item.get("item", "?")), reason=reason, model=record.model_id))
                    advisory_warns.append(f"[{record.model_id}] {item.get('item', '?')}: {reason}")
                continue
            for item in answer.get("findings") or []:
                if str(item.get("verdict", "")).upper() != "FAIL":
                    continue
                desc = f"[{record.model_id}] {item.get('item', '?')}: {item.get('reason', '')}"
                target = structured_critical if item.get("severity") == "critical" and record.slot_id not in advisers else structured_advisory
                target.append(_review_entry(
                    severity="critical" if target is structured_critical else "advisory",
                    item=str(item.get("item", "?")),
                    reason=str(item.get("reason", "")),
                    model=record.model_id,
                    obligation_id=str(item.get("obligation_id", "") or ""),
                ))
                (critical_fails if target is structured_critical else advisory_warns).append(desc)

    ctx._last_review_critical_findings = structured_critical
    ctx._last_review_advisory_findings = structured_advisory
    # Withheld seats (Q28-A oversize drop) keep their typed $0 records beside
    # the dispatched panel's, so durable evidence names every configured seat.
    ctx._last_triad_raw_results = triad_raw_results + list(
        getattr(ctx, "_triad_withheld_seat_records", []) or [])
    if parsed.degraded_reasons:
        if not hasattr(ctx, "_review_degraded_reasons"):
            ctx._review_degraded_reasons = []
        ctx._review_degraded_reasons.extend(parsed.degraded_reasons)
    return critical_fails, advisory_warns, errored_models, triad_raw_results


def _build_preflight_staged(target_repo: str, fallback: str = "") -> str:
    """Convert git name-status to the compact preflight format."""
    try:
        name_status = run_cmd(
            ["git", "diff", "--cached", "--name-status"], cwd=target_repo
        )
        return format_name_status_for_preflight(name_status, fallback=fallback)
    except Exception:
        return fallback  # check 4 may not fire, but checks 1-3 still work


# The api pack's guaranteed-fit ladder lives with the rest of the pre-dispatch
# assembly machinery; the module-level name stays importable and patchable here.
from ouroboros.tools.review_admission import (fit_triad_prompt as _fit_triad_prompt, index_compact_diff, index_moved,
                                              packet_quorum_limit, packet_seats)
from ouroboros.tools.review_brief_coupling import release_wave_copies as _release_wave_copies


def _triad_governance_usable_window(api_models: list, api_slots: list, votes=None) -> int:
    """The usable input window the packet's governance share is taken against.

    Every api row receives the SAME stable prefix, so the share is sized against
    the QUORUM limit the fit ladder already sizes the packet with (one SSOT),
    never the narrowest row — one small slot degrades its own seat instead of
    stripping the whole panel's rules."""
    from ouroboros.reviewer_window import reviewer_input_limit, reviewer_window_binding

    usable: dict = {}
    for model, slot in zip(api_models, api_slots):
        window = reviewer_context_window(model, **(binding := reviewer_window_binding(slot)))
        output_reserve, tokenizer_margin = window_scaled_reserves(
            window, output_reserve=_review_output_budget(), tokenizer_margin=50_000, model_id=model, binding=binding)
        usable[slot.slot_id] = max(0, reviewer_input_limit(window, output_reserve) - int(tokenizer_margin))
    return packet_quorum_limit(list(usable), usable, votes) if usable else 0


def _triad_governance_context(ctx: ToolContext, touched_paths: list,
                              checklist_section: str, api_models: list, api_slots: list,
                              *, delivery: str = "packet", governance_root=None,
                              layer: str = "body", subject_root: Optional[pathlib.Path] = None,
                              review_words=None, votes=None, full_files=None):
    """The triad's shared governance tiers for either delivery class.

    ``governance_root`` is the installed body (a frozen subject names it; the
    rules are always the installed body's). Body layer: ``BIBLE.md`` is inlined
    by every api row's constitutional head and the standing disclosures ride
    the checklist section, so both are declared as already delivered: the
    manifest records them as tier-1 inline without a second copy in the
    prompt. Retrieving rows have no constitutional head, so their task
    receives BIBLE.md inline from this shared builder. Core layer (the subject
    is not the Ouroboros body): neither document is owed, so nothing is
    declared already inline; ``subject_root`` is the reviewed repository whose
    own documents the navigation names. ``full_files`` is a packet's word on its
    own touched-file pack (``review_admission.pack_carries``)."""
    from ouroboros.review_frames import has_frozen_frames
    from ouroboros.tools.governance_context import GovernanceContext, governance_context

    if not api_models:
        return GovernanceContext()
    if layer == "body":
        already_inline = (("BIBLE.md", "docs/CHECKLISTS_ARCHIVE.md") if delivery == "packet"
                          else ("docs/CHECKLISTS_ARCHIVE.md",))
    else:
        already_inline = ()
    return governance_context(
        pathlib.Path(governance_root or ctx.repo_dir),
        surface="triad",
        touched_paths=touched_paths,
        usable_window_tokens=_triad_governance_usable_window(api_models, api_slots, votes),
        delivery=delivery,
        checklist_section_text=checklist_section,
        already_inline=already_inline,
        layer=layer,
        subject_root=subject_root,
        review_words=review_words,
        full_files=full_files,
        packet_frames=delivery == "packet" and has_frozen_frames(getattr(ctx, "_commit_review_frames", None)),
    )


def _capture_triad_staged_diff(
    ctx: ToolContext, target_repo, frozen: Any = None,
) -> tuple[Optional[str], Optional[Any], Optional[str]]:
    """Capture the triad's review-diff evidence, or route a capture failure.

    Returns ``(diff_text, subject, None)`` on success — ``subject`` is the
    managed resolution-delta artifact, ``None`` for an ordinary commit whose
    evidence stays the byte-exact hardened staged diff — and
    ``(None, None, None)`` on failure, recorded as a warning: the triad is
    skipped rather than reviewing a placeholder that would yield authoritative
    findings about a diff nobody has. A supplied frozen subject is the evidence;
    a synchronous gate without one captures its live index.
    """
    from ouroboros.tools.review_binary_context import (
        StagedDiffUnavailable, capture_staged_diff)
    from ouroboros.tools.review_subject import managed_review_subject

    if frozen is not None:
        return frozen.diff_text, frozen.managed, None
    try:
        subject = managed_review_subject(ctx, target_repo)
        if subject is not None:
            return subject.render_prompt_diff(), subject, None
        return capture_staged_diff(target_repo), None, None
    except StagedDiffUnavailable as exc:
        ctx._last_review_block_reason = "infra_failure"
        _handle_review_block_or_warning(
            ctx,
            "⚠️ REVIEW_BLOCKED: Cannot capture the staged diff — nothing was reviewed.\n"
            f"Error: {exc}\n"
            "Ensure git is available and the repository is in a valid state.",
            "Staged diff capture failed; triad review skipped rather than run against a placeholder. ",
        )
        return None, None, None


def _subject_changed_paths(frozen: Any, target_repo) -> tuple[list[str], str | list[tuple[str, str]]]:
    """Paths of the whole candidate for preflight; the managed review narrows its own packet separately.

    A pinned diff's names come from the same delta even if HEAD advances without changing the index.
    Only an unfrozen caller reads the live index. Preflight checks both sides of a move without parsing display text."""
    if frozen is not None:
        from ouroboros.tools.review_file_pack import preflight_path_status
        from ouroboros.tools.review_subject import tree_delta_changes

        sources = dict(frozen.path_sources)
        rows = (tree_delta_changes(target_repo, frozen.parent_sha, frozen.tree_sha) if frozen.managed is not None
                else [(status, path, sources.get(path, "")) for status, path in frozen.name_status])
        return [path for _status, path, _source in rows], preflight_path_status(rows)
    from ouroboros.tools.review_subject import subject_changes

    # NUL-decoded paths: a display-quoted name (a UTF-8 rename on default Git) would not open in the touched-file
    # pack. Git's display form is for the preflight's text alone.
    paths = [path for _status, path, _source in subject_changes(target_repo)]
    if not paths:
        try:
            # Git's display lines, the last resort once the NUL list came back empty.
            paths = [p for p in run_cmd(["git", "diff", "--cached", "--name-only"], cwd=target_repo).split("\n") if p.strip()]
        except Exception:
            paths = []
    return paths, _build_preflight_staged(target_repo, fallback="\n".join(paths))


def _staged_index_tree(frozen: Any, target_repo) -> str:
    """The index to check at a live reader: the frozen subject's own tree, or the gate's index before its reads.
    "" for a subject with no live index
    to read (its frozen trees are its evidence) and for an index that cannot be written as a tree (unmerged), which
    keeps reading the index itself."""
    from ouroboros.tools.review_binary_context import StagedDiffUnavailable
    from ouroboros.tools.review_subject import _real_index_tree

    if frozen is not None:
        return frozen.tree_sha if frozen.is_system_index else ""
    try:
        return _real_index_tree(target_repo)
    except StagedDiffUnavailable:
        return ""


def _review_history_brief(ctx: ToolContext, frozen: Any, rebuttal: str = "") -> dict:
    """Bind the shared cold dispute before any seat is prepared; its two renderings for the packet's fit ladder
    (``review_history_brief.history_choice``)."""
    from ouroboros.review_history import prepare_history
    from ouroboros.review_history_brief import history_choice, packet_reader

    return history_choice(reader=packet_reader, history=
        prepare_history(ctx, frozen, rebuttal), drive_root=getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None),
        repo_root=frozen.spec.root if frozen is not None else getattr(ctx, "repo_dir", None), task_id=str(ctx.task_id or ""))


def _gate_governance_root(ctx: ToolContext) -> pathlib.Path:
    """The installed body governs the gate's subject: a project-aware context
    (serving/system repo, or a workspace) names it apart from the repository it
    commits — ``review_substrate.review_repo_dirs_for``'s first root — and an
    ambiguous workspace is refused there (a fail-closed assembly block); a plain
    context governs itself."""
    from ouroboros.review_substrate import review_repo_dirs_for

    project_aware = getattr(ctx, "workspace_root", None) is not None or bool(
        getattr(ctx, "serving_repo_dir", None) or getattr(ctx, "system_repo_dir", None))
    return review_repo_dirs_for(ctx)[0] if project_aware else pathlib.Path(ctx.repo_dir)


def _review_preflight(ctx, commit_message, preflight_staged, target_repo, layer, frozen) -> bool:
    """Render preflight evidence only for the bound base. Return whether live pulse details still describe it."""
    from ouroboros.commit_admission import preflight_evidence_unavailable
    from ouroboros.preflight_receipts import with_preparation_finding
    from ouroboros.tools.review_subject import _rev_parse

    same_parent = True
    if frozen is not None and frozen.is_system_index and not frozen.checkout:
        try:
            same_parent = _rev_parse(target_repo, "HEAD^{commit}") == frozen.parent_sha
        except ValueError:
            same_parent = False
    if not same_parent:
        preflight_err = "⚠️ PREFLIGHT_UNAVAILABLE: the reading folder's HEAD is not the pinned review parent."
    else:
        preflight_err = _preflight_check(commit_message, preflight_staged, target_repo) if layer == "body" else ""
    if preflight_err:
        ctx._last_review_block_reason = (
            "infra_failure" if preflight_evidence_unavailable(preflight_err) else "preflight")
        _handle_review_block_or_warning(ctx, preflight_err, "Preflight warning (it does not stop the commit): ")
        ctx._preflight_execution = with_preparation_finding(getattr(ctx, "_preflight_execution", None), preflight_err,
            continued_under="Cyber Pro" if cyber_review_authority() else "the author's decision")
    return same_parent


def _index_read_drift(ctx, target_repo, index_tree, frozen, *, final=False) -> str:
    """An actual live reader must still see the bound index. Frozen packets never re-read it for their contents."""
    from ouroboros.tools.review_subject import StagedReviewBindingMismatch, _rev_parse

    if not index_tree or (final and getattr(frozen, "checkout", "")):
        return ""
    moved = index_moved(target_repo, index_tree)
    if getattr(frozen, "bound_gate", False) and final and not moved:
        try:
            if _rev_parse(target_repo, "HEAD^{commit}") != frozen.parent_sha:
                moved = "the live reader's HEAD changed after the review subject was bound"
        except ValueError as exc:
            moved = str(exc)
    if moved and getattr(frozen, "bound_gate", False):
        raise StagedReviewBindingMismatch(moved)
    if moved:
        ctx._last_review_block_reason = "infra_failure"
        _handle_review_block_or_warning(ctx, moved, "The staged index changed under the review; nothing was reviewed. ")
    return moved


def _prepare_unified_review(ctx: ToolContext, commit_message: str,
                            review_rebuttal: str = "",
                            repo_dir=None,
                            goal: str = "",
                            scope: str = "",
                            subject: Any = None) -> tuple:
    """Assemble the triad packet WITHOUT dispatching any reviewer (Q25=A).

    Returns ``(prepared, early_result, exited)``: ``exited=True`` means the
    triad terminated during assembly and ``early_result`` (a block message, or
    ``None`` for an advisory skip / empty diff) is its final answer — nothing
    may be dispatched for it; otherwise ``prepared`` carries everything
    ``_dispatch_unified_review`` needs. A frozen ``subject`` (``FrozenSubject``)
    is read from ITS root (or isolated checkout) under the installed body's
    governance, the body's release preflight only on the body's layer; ``None``
    is the gate's path unchanged."""
    frozen = subject
    layer = str(frozen.spec.layer or "body") if frozen is not None else "body"
    target_repo = frozen.review_root if frozen is not None else (repo_dir or ctx.repo_dir)
    governance_root = pathlib.Path(frozen.spec.governance_root) if frozen is not None else _gate_governance_root(ctx)
    # The core layer indexes the SUBJECT's own documents where the reviewers read
    # them (the isolated checkout of a base..head subject); the body layer's
    # navigation is the body's own and names no subject root.
    subject_root = pathlib.Path(target_repo) if layer != "body" else None
    ctx._review_iteration_count += 1
    ctx._last_review_block_reason = ""  # reset per attempt
    # Each attempt owns its forensic model IDs, findings, actors, Q28 omissions
    # and degraded-participation markers, including an early assembly exit.
    for field in ("_last_triad_models", "_last_review_critical_findings", "_last_triad_raw_results",
                  "_triad_withheld_seat_records", "_review_degraded_reasons"):
        setattr(ctx, field, [])
    if bool(getattr(ctx, "_review_reconcile_only", False)):
        from ouroboros.tools.review_change_custody import prepare_recorded_commit_review
        return prepare_recorded_commit_review(ctx, target_repo=target_repo, layer=layer,
                                              frozen=frozen, review_rebuttal=review_rebuttal)

    index_tree = _staged_index_tree(frozen, target_repo)
    diff_text, subject, capture_block = _capture_triad_staged_diff(ctx, target_repo, frozen=frozen)
    if diff_text is None or not diff_text.strip():  # capture block, advisory skip, or empty diff
        return None, capture_block, True

    paths, preflight_staged = _subject_changed_paths(frozen, target_repo)
    if _index_read_drift(ctx, target_repo, index_tree, frozen):
        return None, None, True
    # Reviewers of a managed resolution read the RESOLUTION path set (delta ∪
    # conflict anchors); the preflight staged list stays on the FULL candidate
    # (I2 — full-tree invariants are never narrowed). The release preflight
    # (version carriers, Architecture rows) is the installed body's own contract:
    # a foreign root under the body's rules (layer ``core``) does not carry it.
    touched_paths = [name for name in (subject.touched_paths() if subject is not None else paths) if name]
    review_changed = "\n".join(touched_paths)  # the packet's "Changed files" lines; a name keeps its own place above
    pulse_available = _review_preflight(ctx, commit_message, preflight_staged, target_repo, layer, frozen)

    rebuttal_section = build_rebuttal_section(review_rebuttal)

    try:
        checklist_section = _load_checklist_section(layer)
    except (FileNotFoundError, ValueError) as e:
        log.error("Checklist loading failed (fail-closed): %s", e)
        ctx._last_review_block_reason = "infra_failure"
        blocked_msg = (
            "⚠️ REVIEW_BLOCKED: Cannot load review checklist — nothing was reviewed.\n"
            f"Error: {e}\n"
            "Ensure docs/CHECKLISTS.md exists and contains the expected section headers."
        )
        _handle_review_block_or_warning(ctx, blocked_msg, "Review checklist failed to load; nothing was reviewed and the outcome returns before Git. ")
        return None, None, True

    history = _review_history_brief(ctx, frozen, review_rebuttal)
    review_history_section = history["whole"]  # every round whole unless the packet cannot hold them (A2_REWORK 12)

    # Per-row identity/delivery/strength from the ONE review-pool builder
    # (``review_pool_slots``): the catalog's marked rows (a never-configured install
    # owns the factory rows minted at the settings read seam), else the Main seat
    # alone. A malformed configuration is an infra failure, never
    # a silent api spend. Resolved BEFORE the packet's governance and file
    # evidence: only the api rows receive a packet at all, and their windows size
    # its governance share.
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.reviewer_slot_config import commit_triad_delivery, row_plan_retrieves
    from ouroboros.tools.review_admission import (
        assemble_packet_prompt, commit_checking_source, counted_retrieving_seats, drop_api_rows, pack_carries,
        prepare_retrieving_seats, seat_vectors, triad_not_dispatched_records)
    try:
        row_plan = seat_vectors(commit_triad_delivery())
    except ValueError as exc:
        ctx._last_review_block_reason = "infra_failure"
        _handle_review_block_or_warning(ctx, f"⚠️ REVIEW_BLOCKED: invalid review pool configuration — {exc}",
                                        "Invalid review pool configuration; an explicit author decision is required. ")
        return None, None, True
    models, row_routes = row_plan["models"], row_plan["routes"]
    ctx._last_triad_models = list(models)  # forensic: actual resolved model IDs
    # Packet rows only: a retrieving api row (native delivery or a configured
    # subagent) neither constrains the fit ladder nor counts as an api seat for
    # the Q28-A yield arithmetic below.
    api_indices = [i for i in range(len(models)) if not row_plan_retrieves(row_plan, i)]
    api_models = [models[i] for i in api_indices]
    api_slots, votes = packet_seats(row_plan, api_indices)  # ``votes``: who the packet is sized for (packet_quorum_limit)

    # Which governance documents this packet carries in full, and which arrive as
    # navigation: ONE decision for every review surface (governance_context).
    # BIBLE.md rides the constitutional head of every api row and the standing
    # disclosures ride the checklist section, so both are declared as already
    # delivered rather than sent twice. An all-retrieving panel assembles no
    # packet, so it asks for none.
    from ouroboros.review_words import section_budget, words_for_diff

    words = (frozen.review_words if frozen is not None and frozen.diff_text == diff_text
             else words_for_diff(target_repo, diff_text))
    words_section = words.render(section_budget(_triad_governance_usable_window(api_models, api_slots, votes))) if api_models else ""

    # Build touched-file pack for full current context (managed: the reviewed
    # resolution set; binary rows carry the M0 baseline identity). A plain
    # commit withholds the two disclosed pack-exclusion classes (span-only
    # release carriers, prefix-duplicated governance docs); a managed subject
    # keeps every full text — its reviewed delta is M0→staged, not HEAD→staged.
    pack = {"represent_binary": subject is not None, "m0_tree": getattr(subject, "m0_tree", "") or "",
            "staged_tree": getattr(subject, "staged_tree", "") or "", "exclude_paths": set()}
    carries = pack_carries(target_repo, touched_paths, pack, build_touched_file_pack,
                           tree=pack["staged_tree"] or getattr(frozen, "tree_sha", "") or index_tree)
    governance = _triad_governance_context(
        ctx, touched_paths, checklist_section, api_models, api_slots, votes=votes, governance_root=governance_root,
        layer=layer, subject_root=subject_root, review_words=words, full_files=carries)
    try:
        pack["exclude_paths"], exclusion_note = (set(), "") if subject is not None else triad_pack_exclusions(
            pathlib.Path(target_repo), touched_paths, prefix_texts=dict(governance.inline_whole_documents),
            files=pack["files"])
        current_files_section, _omitted = carries.section()
        if _omitted:
            current_files_section += f"\n\n{pack_omission_note(_omitted)}"
        if exclusion_note:
            current_files_section += f"\n\n{exclusion_note}"
        if not current_files_section.strip():
            current_files_section = "(no touched files could be read)"
    except Exception as e:
        log.warning("Failed to build touched file pack for triad review: %s", e)
        current_files_section = f"(touched file pack unavailable: {e})"
        pack["exclude_paths"] = set(touched_paths)  # no file carries a document now: the selection is made again
        governance = governance.resettle({}) if getattr(governance, "resettle", None) else governance

    from ouroboros.review_evidence import commit_review_evidence_section, materialize_commit_review_session_view
    task_evidence = dict(getattr(ctx, "_commit_review_evidence", None) or {})
    if any(route is ReviewRouteKind.AGENT_SESSION for route in row_routes):
        task_evidence = materialize_commit_review_session_view(task_evidence, target_repo)
        ctx._commit_review_evidence = task_evidence
    frames = review_frames.prepared_frames(ctx, row_routes, target_repo)  # the author's frames, frozen at intake
    task_evidence_compact = False
    owner_words, execution = owner_words_text(ctx), dict(getattr(ctx, "_preflight_execution", None) or {})
    # The same subject lines on every seat's brief: its growth, then the selected composition's attribution gap.
    from ouroboros.mutation_attribution import selection_disclosure
    pulse = "\n\n".join(line for line in (review_subject_pulse(target_repo, layer, subject, frozen) if pulse_available else "",
                                          selection_disclosure(getattr(ctx, "_commit_attribution", None))) if line)
    goals = goal_forms(goal, scope, commit_message, owner_words, execution, pulse)  # whole, and the exhibit counted
    scope_section = build_scope_section(scope)

    def _assemble_prompt(files_section: str, staged_diff: str) -> tuple:
        """Return (prompt, stable_prefix_len) — the packet seat's Part-1 prompt."""
        return assemble_packet_prompt(
            layer=layer, checklist_section=checklist_section, governance=governance,
            goal_section=goals.text, scope_section=scope_section, files_section=files_section,
            diff_text=staged_diff, changed_files=review_changed, rebuttal_section=rebuttal_section,
            review_history_section=review_history_section,
            task_evidence_section=review_frames.section_with_frames(commit_review_evidence_section(
                task_evidence, delivery="packet", compact=task_evidence_compact), frames, delivery="packet"),
            words_section=words_section,
        )

    def _compact_task_evidence():
        nonlocal task_evidence_compact, words_section
        task_evidence_compact = True
        words_section = words.omission()
    if task_evidence or words_section:
        _assemble_prompt.compact_optional_evidence = _compact_task_evidence
    _assemble_prompt.compact_tests_exhibit = goals.shorten  # the ladder's first step, before anything is cut

    def _shorten_history(reason: str) -> None:  # the fit ladder's measured unfit, or an unevidenced window
        nonlocal review_history_section
        from ouroboros.review_history_brief import shortened
        review_history_section, _assemble_prompt.shorten_history = shortened(history, reason), None
    _assemble_prompt.shorten_history = _shorten_history if history["choice"] else None

    def _fallback():  # the older selection, with evidence compaction undone: it may fit beside it whole
        nonlocal governance, task_evidence_compact, words_section
        governance, task_evidence_compact, words_section, goals.text = governance.fallback, False, full_words, goals.whole
    full_words = words_section
    _assemble_prompt.fallback = _fallback if getattr(governance, "fallback", None) else None

    def _settle(candidate):  # the fit ladder's word on the governance: without full files, then settled by fit
        nonlocal governance
        governance = candidate
    _assemble_prompt.governance, _assemble_prompt.settle = (lambda: governance), _settle
    initial = (governance, review_history_section, task_evidence_compact, words_section, goals.text)
    def _reset():  # the ladder again from the whole reading: a pass that fit no seat keeps none of its cuts
        nonlocal governance, review_history_section, task_evidence_compact, words_section
        governance, review_history_section, task_evidence_compact, words_section, goals.text = initial
        _assemble_prompt.shorten_history = _shorten_history if history["choice"] else None
        _assemble_prompt.fallback = _fallback if getattr(governance, "fallback", None) else None
    _assemble_prompt.reset = _reset

    # P3 stays one-pass. The api pack, its fit ladder and the fixed_overflow
    # gate exist ONLY for the api rows (5.2/5.7): a retrieving row reads with
    # its own tools, so it neither constrains the fit limit nor is blocked by
    # it, and a panel with no api rows skips pack assembly entirely.
    prompt, stable_prefix_len = "", 0
    if api_models:
        prompt, stable_prefix_len, fit_error = _fit_triad_prompt(
            api_models, _assemble_prompt, current_files_section, diff_text,
            review_changed, target_repo, ctx=ctx, subject=subject, votes=votes, layer=layer,
            slots=api_slots,
            compact_diff=(lambda: frozen.render_prompt_diff(0)) if frozen is not None
            else index_compact_diff(target_repo, index_tree) if index_tree else None,
        )
        for i, slot in zip(api_indices, api_slots):
            models[i], row_plan["session_profiles"][i], row_plan["use_local"][i] = slot.model, slot.session_profile, slot.use_local
        ctx._last_triad_models = list(models)
        if fit_error:
            session_count, required = counted_retrieving_seats(row_plan, api_indices)
            if session_count >= required:
                # Q28-A: packet limits gate only the api subset. Enough COUNTED
                # retrieving rows remain for the counted quorum (an added critic
                # is heard, never a vote), so the api rows are DROPPED (recorded
                # loudly, never silent) and the panel proceeds on retrieving delivery.
                # Seat identity survives the drop: each yielded api seat leaves
                # a typed $0 not_dispatched actor record, merged into the
                # durable raw results after the dispatched panel reports.
                ctx._triad_withheld_seat_records = triad_not_dispatched_records(
                    row_plan,
                    "Q28-A oversize drop: this api seat could not receive the "
                    "irreducible packet; the panel's retrieving rows "
                    "satisfied the quorum without it ($0 spent).", only_api=True)
                row_plan = drop_api_rows(row_plan)
                models, row_routes = row_plan["models"], row_plan["routes"]
                ctx._last_triad_models = list(models)
                note = (
                    f"triad_api_rows_dropped_oversize_pack: {len(api_models)} api row(s) "
                    f"({', '.join(api_models)}) could not receive the irreducible packet; "
                    f"{session_count} retrieving row(s) satisfy the quorum and proceed"
                )
                ctx._review_degraded_reasons.append(note)
                log.warning("%s", note)
                api_models, prompt, stable_prefix_len = [], "", 0
            else:
                # Typed ZERO-SPEND terminal (Q28-A): quorum is unreachable
                # without the api rows, so nothing is dispatched at all. The
                # managed wording (split impossible + settings guidance) is
                # already IN the fit terminal — fit_triad_prompt replaces the
                # split clause for a managed subject, never appends below it.
                ctx._last_review_block_reason = "fixed_overflow"
                review_frames.release_frames_session_view(frames)  # nothing is sent
                return None, fit_error, True

    # Every retrieving seat receives ITS OWN two-part brief; one seat's missing
    # context is the whole wave's typed assembly failure (one wave, $0 spent).
    row_plan, retrieving_manifests, brief_texts, brief_failure = prepare_retrieving_seats(
        ctx, row_plan, models, row_routes, target_repo=target_repo, governance_root=governance_root,
        subject=subject, frozen=frozen, diff_text=diff_text, layer=layer, checklist_section=checklist_section,
        commit_message=commit_message, goal=goal, scope=scope, review_rebuttal=review_rebuttal,
        owner_words=owner_words, task_evidence=task_evidence, preflight_execution=execution, diff_pulse=pulse,
        review_words=words, index_tree=index_tree)
    if brief_failure is not None:
        _release_wave_copies(retrieving_manifests)  # nothing is sent: the copies made for earlier seats go
        review_frames.release_frames_session_view(frames)
        failed_slot, exc = brief_failure
        ctx._last_review_block_reason = "infra_failure"
        _handle_review_block_or_warning(
            ctx,
            "⚠️ REVIEW_BLOCKED: Failed to build the review brief — nothing was reviewed.\n"
            f"Seat {failed_slot}: {exc}\n"
            "Ensure git is available and the repository is in a valid state.",
            "Review brief assembly failed; an explicit author decision is required. ",
        )
        return None, None, True

    checking_source = commit_checking_source(ctx, row_plan, target_repo, frozen)
    checked = False
    try:
        checked = not _index_read_drift(ctx, target_repo, index_tree, frozen, final=True)
    finally:
        if not checked:
            _release_wave_copies(retrieving_manifests)
            review_frames.release_frames_session_view(frames)
    if not checked:
        return None, None, True

    # The governance manifest is the packet's disclosure record: which rules were
    # inlined, which arrived as navigation and why (BIBLE P1). It rides the
    # prepared packet so the durable prompt record and the api rows' actor
    # records can carry it.
    ctx._last_triad_governance_manifest = list(governance.manifest)
    return {
        "prompt": prompt, "stable_prefix_len": stable_prefix_len,
        "models": models, "routes": row_routes, "row_plan": row_plan,
        "target_repo": target_repo,
        "task_evidence": task_evidence, "preflight_execution": execution, "authored_frames": frames,
        "layer": layer,
        "governance_manifest": list(governance.manifest), "checking_source": checking_source,
        "governance_packet_slots": [slot.slot_id for slot in api_slots] if api_models else [],
        "retrieving_manifests": retrieving_manifests,
        "brief_texts": brief_texts,
    }, None, False


def _review_actor_label(row: dict) -> str:
    return str(row.get("model_id") or row.get("slot_id") or row.get("slot") or "reviewer")


def _uncounted_part_seat_lines(rows: list, part: str) -> List[str]:
    """One line per ledger seat row asked ``part``: how it left the question
    uncounted (the answer's own ``error``, else the seat's status) and the FAIL
    rows of a matrix the gate could not count (``discarded``, never counted)."""
    lines: List[str] = []
    for seat in rows:
        if part not in (seat.get("parts") or []):
            continue
        answer = dict((seat.get("answers") or {}).get(part) or {})
        model = str((seat.get("requested") or {}).get("model") or seat.get("observed_model") or "?")
        label = f"{seat.get('seat_id') or '?'} ({model})" + (" [additional, not counted]" if seat.get("additional") else "")
        if str(answer.get("status") or "") == "responded":
            lines.append(f"{label}: answered {str(answer.get('verdict') or '?')}")
            continue
        detail = str(answer.get("error") or "") or f"no answer (seat status: {seat.get('status') or 'unknown'})"
        discarded = [f"{i.get('item') or '?'} ({str(i.get('severity') or 'advisory')})"
                     for i in (answer.get("discarded") or []) if isinstance(i, dict)]
        if discarded:
            detail += f"; FAIL rows not counted: {', '.join(discarded)}"
        lines.append(f"{label}: {detail}")
    return lines


def _dispatch_unified_review(ctx: ToolContext, commit_message: str, prepared: dict) -> Optional[str]:
    """Dispatch the one wave and post-process the panel verdict in the §1.7
    order: NOT_DISPATCHED/pending → QUORUM_FAILED → NOT_PERFORMED (coupling)
    → FAIL → PASS, through ``review_ledger.reduce_verdict`` — the same function
    the durable record reduces with."""
    from ouroboros.review_ledger import coupling_outcome, reduce_verdict, rows_from_plan

    ctx._last_review_verdict = {}
    ctx._last_coupling_result = None
    try:
        result_json = _handle_multi_model_review(
            ctx,
            content=prepared.get("user_turn") or TRIAD_USER_TURN,
            prompt=prepared["prompt"],
            models=prepared["models"],
            stable_prefix_len=prepared["stable_prefix_len"],
            routes=prepared["routes"],
            session_task=prepared.get("session_task") or "",
            session_root=str(prepared["target_repo"]),
            row_plan=prepared["row_plan"],
            retry_key=str(prepared.get("retry_key") or ""),
            task_evidence=prepared.get("task_evidence"), preflight_execution=prepared.get("preflight_execution"),
            authored_frames=prepared.get("authored_frames"), layer=str(prepared.get("layer") or "body"),
            checking_source=prepared.get("checking_source"),
        )
        result = json.loads(result_json)
    except Exception as e:
        log.error("Unified review infrastructure failure: %s", e)
        ctx._last_review_block_reason = "infra_failure"
        blocked_msg = (
            "⚠️ REVIEW_BLOCKED: Review infrastructure failed — no review verdict.\n"
            f"Error: {e}\n"
            "Check OPENROUTER_API_KEY, network connectivity, and retry."
        )
        _handle_review_block_or_warning(ctx, blocked_msg, "Review infrastructure failed; an explicit author decision is required. ")
        return None

    if "error" in result:
        log.error("Review returned error: %s", result["error"])
        ctx._last_review_block_reason = "infra_failure"
        blocked_msg = (
            "⚠️ REVIEW_BLOCKED: Review service returned an error — no review verdict.\n"
            f"Error: {result['error']}\n"
            "Check OPENROUTER_API_KEY, network connectivity, and retry."
        )
        _handle_review_block_or_warning(ctx, blocked_msg, "Review service failed; an explicit author decision is required. ")
        return None

    model_results = result.get("results", [])
    if not model_results:
        ctx._last_review_block_reason = "infra_failure"
        if getattr(ctx, "_triad_withheld_seat_records", None):
            ctx._last_triad_raw_results = list(ctx._triad_withheld_seat_records)
        blocked_msg = "⚠️ REVIEW_BLOCKED: Review returned no results from any model — no review verdict."
        _handle_review_block_or_warning(ctx, blocked_msg,
                                        "No model results were received; an explicit author decision is required. ")
        return None

    critical_fails, advisory_warns, errored_models, _triad_raw = _collect_review_findings(
        ctx, model_results, prepared.get("row_plan"))
    models_total = sum(not row.get("additional") for row in _triad_raw)
    triad_raw = getattr(ctx, "_last_triad_raw_results", []) or []
    # Every delivery records which rules were actually inlined for that row.
    _governance_manifest = list(prepared.get("governance_manifest") or [])
    _packet_slots = set(prepared.get("governance_packet_slots") or [])
    _retrieving = {str(m.get("slot_id") or ""): m for m in prepared.get("retrieving_manifests") or []}
    for record in _triad_raw:  # A withheld packet never received the prepared governance.
        slot_id = str(record.get("slot_id") or "")
        if _governance_manifest and slot_id in _packet_slots:
            record["governance_manifest"] = _governance_manifest
        elif slot_id in _retrieving:
            record["governance_manifest"] = list(_retrieving[slot_id].get("governance_manifest") or [])
            record["brief_sha"] = (_retrieving[slot_id].get("sha") or {}).get("brief", "")
    # An advisers-only wave has no counted row, but its physical adviser still
    # owns open custody. Treat that custody as pending before reducing the
    # non-counted verdict; otherwise the later ``no_counted_reviewers`` branch
    # records an override while the wave is still in flight.
    pending_rows = ([r for r in triad_raw if not r.get("additional")]
                    if any(not r.get("additional") for r in triad_raw) else triad_raw)
    pending_models = [_review_actor_label(r) for r in pending_rows if (
        r.get("late_result_pending") or str(r.get("operation_state") or "")
        in {"in_flight", "custody_lost"})]
    assigned = prepared.get("assigned_plan") or prepared.get("row_plan") or {}
    rows = rows_from_plan(assigned, assigned.get("routes") or prepared.get("routes") or [], triad_raw)
    # The decision is over the ASSIGNED seats; a seat the author added beside the
    # pool is heard (its Part-2 findings below) but never counted in the quorum.
    verdict = reduce_verdict(rows, pending=bool(pending_models))
    ctx._last_review_verdict = verdict
    ctx._last_coupling_result = coupling_outcome(verdict, rows)
    # ``blocked`` is the gate's fact, not the verdict's: a FAIL on the coupling
    # question is recorded and surfaced, and blocks nothing.
    ctx._last_coupling_result.blocked = False
    if pending_models:
        ctx._last_review_block_reason = "review_late_result_pending"
        blocked_msg = ("⚠️ REVIEW_PENDING: Physical review operation(s) remain unresolved: "
                       f"{', '.join(pending_models)}. Retry the same commit to reconcile them without a blind paid resend.")
        _handle_review_block_or_warning(
            ctx, blocked_msg, "Review is pending; collect its outcome before choosing an author continuation. ")
        # The physical operation is still open. Do not continue into the
        # no-counted/critical branches and turn an in-flight adviser into a
        # second, settled-looking override outcome. Ordinary counted waves
        # retain their existing post-pending diagnostics.
        if not models_total:
            return None
    failed_actors = [_review_actor_label(r) for r in triad_raw
                     if r.get("status") not in ("responded", "not_dispatched")]
    quorum = verdict["quorum"]
    if verdict["aggregate"] in ("QUORUM_FAILED", "NOT_DISPATCHED"):  # a wave that sent nothing ($0) has no quorum
        ctx._last_review_block_reason = "review_quorum"
        from ouroboros.review_records import review_failure_summary

        unavailable_str = "\n".join(review_failure_summary(row) for row in triad_raw
                                    if row.get("status") != "responded") or ", ".join(errored_models)
        blocked_msg = (
            f"⚠️ REVIEW_BLOCKED: Only {quorum['responded']} of {quorum['assigned']} review "
            f"models responded successfully (minimum {quorum['required']} required). "
            f"Unavailable/failed:\n{unavailable_str}\n"
            "No retry recommendation is inferred from these failures."
        )
        _handle_review_block_or_warning(ctx, blocked_msg, "Review quorum was not met; an explicit author decision is required. ")
        return None

    if 0 < models_total < 2:
        # A single configured reviewer is honored (owner's explicit setup), but
        # the lost cross-model diversity is recorded LOUDLY (Bible P3): the immune
        # gate ran with no second opinion. Record it on the DURABLE degraded-reasons
        # channel (persisted into the commit review record by git_ops) so it
        # survives in review history/status, not just a transient log line.
        ctx._single_reviewer_no_diversity = True
        if not hasattr(ctx, "_review_degraded_reasons"):
            ctx._review_degraded_reasons = []
        if "single_reviewer_no_diversity" not in ctx._review_degraded_reasons:
            ctx._review_degraded_reasons.append("single_reviewer_no_diversity")
        log.warning("Commit review ran with a single reviewer (single_reviewer_no_diversity).")

    errored_note = ""
    all_non_responded = failed_actors or errored_models
    if all_non_responded:
        errored_note = (
            f"\n\nNote: {len(all_non_responded)} of {models_total or len(triad_raw)} review models "
            f"were unavailable or failed to parse ({', '.join(all_non_responded)}). "
            + (f"Target is {models_total} working reviewers." if models_total else "None of them is counted.")
        )

    if verdict["aggregate"] == "NOT_PERFORMED":
        # Quorum stands but the gate has no answer to count; the sentence names the
        # branch that decided (``verdict["reason"]``), never a guessed one, and
        # every seat asked Part 2 says how it left the question uncounted.
        reason = str(verdict["reason"] or "review_not_performed")
        ctx._last_review_block_reason = reason
        asked = [str(s.get("seat_id") or "") for s in rows if "coupling" in (s.get("parts") or [])]
        from ouroboros.review_ledger import NOT_PERFORMED_PHRASES

        what = {
            "coupling_not_performed": (NOT_PERFORMED_PHRASES["coupling_not_performed"]
                                       + f" — asked of: {', '.join(asked) or 'no seat'}"),
            "change_unanswered": NOT_PERFORMED_PHRASES["change_unanswered"],
            "review_late_result_pending": (NOT_PERFORMED_PHRASES["review_late_result_pending"]
                                           + f" ({', '.join(pending_models) or 'custody open'}); no verdict is counted yet"),
            "no_counted_reviewers": NOT_PERFORMED_PHRASES["no_counted_reviewers"],
        }.get(reason, f"the wave reduced to no countable answer ({reason})")
        part = {"coupling_not_performed": "coupling", "change_unanswered": "change"}.get(reason, "")
        seat_lines = _uncounted_part_seat_lines(rows, part) if part else []
        if reason == "coupling_not_performed" and not asked:
            # No seat read the work: only a retrieving row can answer Part 2.
            advice = ("retry the commit or configure a retrieving reviewer seat "
                      "(Settings → Agents, a Reviewer row that reads the work itself).")
        elif reason == "no_counted_reviewers":
            advice = "the same panel would again count nothing; name a pool reviewer for a counted verdict."
        elif seat_lines:
            advice = ("retry the commit — the seats asked answered in a form the gate cannot count; "
                      "each seat's error is listed above and recorded.")
        else:
            advice = "retry the commit."
        blocked_msg = (
            f"⚠️ REVIEW_BLOCKED: review NOT_PERFORMED — {what}.\n"
            + "".join(f"  - {line}\n" for line in seat_lines)
            + f"The commit gate counts only a PASS/FAIL answer; {advice}" + errored_note
        )
        _handle_review_block_or_warning(ctx, blocked_msg, "Review was not performed; an explicit author decision is required. ")
        # The wave's typed diagnostics (per-seat errors, FAIL rows the gate could
        # not count) reach the author on this early branch as on the full path.
        for warning in getattr(ctx, "_last_review_advisory_findings", []) or []:
            _append_review_warning(ctx, warning)
        return None

    if critical_fails:
        # Unparseable seats never reach this list (they are advisory above), so a
        # critical answer is always a verdict, whatever words its reason uses.
        ctx._last_review_block_reason = "critical_findings"
        record_override(ctx, "; ".join(critical_fails[:5]))
        _append_review_warning(
            ctx,
            ("Cyber Pro: critical review findings do not prohibit action." if cyber_review_authority() else
             "Critical review findings: committing needs your explicit decision (review_reference with author_disposition)."),
        )
        for finding in getattr(ctx, "_last_review_critical_findings", []) or []:
            _append_review_warning(ctx, finding)

    if not critical_fails:
        # All clear: reset iteration state. With critical findings present
        # (handed back to the author), the anti-thrashing history must SURVIVE so
        # repeat findings on the next attempt are still recognized as repeats.
        ctx._review_iteration_count = 0
        ctx._review_history = []

    if errored_note or advisory_warns or getattr(ctx, "_last_review_advisory_findings", None):
        for warning in getattr(ctx, "_last_review_advisory_findings", []) or []:
            _append_review_warning(ctx, warning)
        if errored_note:
            _append_review_warning(ctx, errored_note.strip())
    return None


def _run_unified_review(ctx: ToolContext, commit_message: str,
                        review_rebuttal: str = "",
                        repo_dir=None,
                        goal: str = "",
                        scope: str = "") -> Optional[str]:
    """Prepare both question packets before dispatch; return a block or ``None``."""
    prepared, early_result, exited = _prepare_unified_review(
        ctx, commit_message, review_rebuttal=review_rebuttal,
        repo_dir=repo_dir, goal=goal, scope=scope,
    )
    if exited:
        return early_result
    from ouroboros.review_history_view import queue_review_history_context
    try:
        return _dispatch_unified_review(ctx, commit_message, prepared)
    finally:
        queue_review_history_context(ctx, family="commit", repo_root=repo_dir or ctx.repo_dir,
                                     record_id=str(getattr(ctx, "_current_review_record_id", "") or ""))


# v7next F2.3a (D06): moved spans live in their owner leaves; re-exported
# here so this facade stays the single import surface for callers and tests.
from ouroboros.tools.review_multi_model import (  # noqa: E402, F401 -- intentional public re-exports
    CONCURRENCY_LIMIT,
    MAX_MODELS,
    TRIAD_USER_TURN,
    _CONSTITUTIONAL_PREAMBLE,
    _handle_multi_model_review,
    _multi_model_review_async,
    _query_model,
    _review_output_budget,
)
