"""The retrieving seat's brief — one brief, two parts, one first send.

A seat that RETRIEVES (a pool seat, a delegated session, a native inspection
episode) reads the repository with its own tools, so the commit gate asks it
BOTH questions in one brief: ``## Part 1 — The change`` (the same preamble,
calibration, anti-pattern guard, checklist, governance tiers, intent, history
and staged change every packet seat is given) and ``## Part 2 — Coupling
questions`` (the whole-repository reviewer's role frame, the coupling
questions, the required-source manifest the seat is OWED, the repository index
it navigates with, and the coupling history of this subject), closed by
``## Answer format`` — contract B (``triad_review.REVIEW_TWO_PART_OBJECT_CONTRACT``).
A ``coupling_only`` seat receives the same brief and is told to answer Part 2
alone. The transport decides only how the seat reads what the brief does not
carry: an ``api_chat`` row runs a bounded native inspection episode, an
``agent_session`` row a delegated session with its configured technical rights.

The brief carries

* the intent cluster — commit message, goal, scope, rebuttal and review history;
* the touched-path manifest and the change-relative required-source manifest
  (``scope_required_sources``) with its MINIMUM sentence;
* the compact repository index (``review_context_atlas.repository_index``):
  every tracked path's class, plus the structural facts and direct importers of
  the touched ones. No file bodies — the reviewer opens any path itself;
* the governance tiers from the ONE SSOT every review surface asks
  (``governance_context``): the rules this change activates inline, the map as
  navigation the reviewer reads on demand;
* the staged change itself — inlined when the whole first send meets the
  seat's layout hint, and otherwise stored as ONE exact durable source the reviewer
  pages by address.

No size terminal lives here. Native serialized size guides initial layout only;
it never refuses the brief or predicts a provider overflow.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

from ouroboros.tools.governance_context import RETRIEVING_DELIVERY, governance_context
from ouroboros.tools.review_helpers import (
    _ANTI_THRASHING_RULE_VERDICT,
    _HISTORY_VERIFICATION_ONLY_RULE,
    build_goal_section,
    build_rebuttal_section,
    build_scope_section,
    format_prompt_code_block,
    format_review_history_entry,
    load_checklist_section,
)
from ouroboros.tools.review_synthesis import build_coupling_part

# What the coverage manifest calls this delivery (D-12). The value names the
# DELIVERY — the reviewer retrieved the surface itself — rather than the wire it
# arrived on; `agent_session` is the transport's own name in `ReviewRouteKind`.
AGENTIC_RETRIEVAL_DELIVERY = "agentic_retrieval"

# The checklist section Part 2 delivers; the brief fails closed without it (a
# reviewer with no checklist cannot answer the required coupling matrix).
COUPLING_CHECKLIST_SECTION = "Coupling questions"

# A delegated harness owns its own context selection and evidences no window, so
# the host states one conservative ceiling for what it INLINES into a session
# brief instead of inventing a window number for a vendor model. Above it the
# staged diff travels as an exact paged source, which the harness reads in
# ranges from the project.
SESSION_INLINE_DIFF_CEILING_CHARS = 400_000

# Chars per estimated token — the `utils.estimate_tokens` heuristic inverted, so
# the initial layout hint and the governance tiers' token budget meet on one
# scale (the same conversion the deep self-review row uses).
_CHARS_PER_ESTIMATED_TOKEN = 4

# Fallback first-send overhead when the inspection schemas cannot be projected
# for a measurement (no tools, no repository root): the JSON envelope and tool
# schemas that ride every native send, measured once on this build.
_NATIVE_SEND_OVERHEAD_ESTIMATE_CHARS = 20_000

# One durable source id per row: the store is write-once and content-addressed,
# so the same staged diff resolves to the same handle across retries.
DIFF_SOURCE_ID = "review-staged-diff"

PART_CHANGE, PART_COUPLING = "change", "coupling"


@dataclass(frozen=True)
class BriefIntent:
    """The intent/history cluster the brief takes, as one value.

    These always travel together, so they ride as one immutable parameter
    object instead of parallel arguments a caller can silently mis-order.
    ``owner_words`` is the host-attested section of my human's words for
    the work (``owner_words_text``); ``coupling_history`` is this
    subject's prior ``per_question.coupling`` rounds; ``preflight_execution`` the
    wave's frozen test execution exhibit text (``preflight_receipts``) and
    ``diff_pulse`` the subject's growth since its contribution base.
    """

    goal: str = ""
    scope: str = ""
    review_rebuttal: str = ""
    review_history: Optional[list | dict] = None
    coupling_history: Optional[list] = None
    owner_words: str = ""
    preflight_execution: str = ""
    diff_pulse: str = ""


@dataclass(frozen=True)
class BriefInputs:
    """Everything ONE retrieving seat's brief is built from, as one value.

    The assembling half (``review_admission``) fills this in and the builder
    reads nothing else: the review subject, the manifests it already computed,
    and the identity of the seat the brief is sent to — which decides the seat's
    bound, its governance share and whether a paged source is reachable through
    the artifact store or through the project.
    """

    commit_message: str = ""
    intent: BriefIntent = field(default_factory=BriefIntent)
    drive_root: Optional[pathlib.Path] = None
    governance_repo_dir: Optional[pathlib.Path] = None
    managed_subject: Optional[Any] = None
    # The reviewed change as the frozen subject renders it (``FrozenSubject
    # .diff_text``); ``None`` captures the reading root's staged index.
    diff_text: Optional[str] = None
    review_words: Any = None
    task_evidence_section: str = ""
    required_sources: Optional[list] = None
    required_sources_ref: Optional[dict] = None
    touched_manifest: Optional[list] = None
    # Repo-relative paths of the reviewed change: the index's change-relative
    # rows and the governance tiers' change class are selected from them.
    touched_paths: Tuple[str, ...] = ()
    # The checklist layer of the subject (review_body_fact.layer_for): ``body``
    # runs the body's governance tiers, ``core`` indexes the subject's own
    # documents under ``repo_dir`` and inlines no Ouroboros governance.
    layer: str = "body"
    # The Part-1 checklist section (``review._load_checklist_section(layer)``);
    # empty loads the layer's section itself.
    checklist_section: str = ""
    # The parts this seat is asked: ``("change", "coupling")`` or ``("coupling",)``.
    parts: Tuple[str, ...] = (PART_CHANGE, PART_COUPLING)
    # The seat: `delegated` is the transport, the rest is its route identity.
    delegated: bool = False
    model: str = ""
    slot_id: str = ""
    session_profile: str = ""
    use_local: Optional[bool] = None
    # Where a paged source is stored so the seat's OWN reader reaches it: the
    # task whose artifact store a native episode reads, and the data root that
    # store lives under (`policy["native_data_root"]`).
    task_id: str = ""
    source_root: str = ""
    # The subject's own checkout (``frozen.spec.root``): the prior-rounds section's "own checkout", never the
    # disposable checking directory ``repo_dir`` the frozen trees are read in (Astra RA2).
    history_root: Any = None


# ---------------------------------------------------------------------------
# Initial layout: inline versus paged delivery and the governance tiers' share.
# ---------------------------------------------------------------------------


def first_send_bound(brief: BriefInputs) -> int:
    """Initial layout hint in chars, never native dispatch authority.

    ``review_native_transcript_bound`` derives it from the reviewer's window
    and output reserve, using a sizing fallback for an unknown window. The
    governance tiers take their inline share against the same hint.
    """
    from ouroboros.review_native_episode import review_native_transcript_bound
    from ouroboros.reviewer_window import window_scaled_reserves
    from ouroboros.tools.review_multi_model import _review_output_budget
    from ouroboros.tools.scope_window import SCOPE_SIZING_FALLBACK_WINDOW, scope_window

    binding = {"model_role": f"reviewer:{brief.slot_id}" if brief.slot_id else "",
               "credential_profile_id": brief.session_profile or None,
               "use_local": brief.use_local}
    window = scope_window(brief.model, **binding).sizing_window(SCOPE_SIZING_FALLBACK_WINDOW)
    output_reserve, _margin = window_scaled_reserves(
        window, output_reserve=_review_output_budget(), tokenizer_margin=50_000)
    return review_native_transcript_bound(brief.model, output_reserve=output_reserve, **binding)


def _history_reader(repo_dir: pathlib.Path, brief: BriefInputs) -> Any:
    """The reader of each retained review letter this seat can call (Fable F2/F3, Carbon RA3-F3): the letter's exact
    bytes, read by its ledger reference from its owner's task (a Continue root's too), stored where this seat's own
    reader reaches (``_store_review_source``: the artifact store a native episode reads, and the project's
    ``.review-drive`` copy a delegated harness reads with its own file tools). Without a store it is said not readable
    by this seat. ``stored`` lists what it wrote, so a native seat's data root is pinned. Only a copy that opened is
    kept by its bytes' digest: an address that fails is tried no further, and another address of the same bytes may
    still open (Astra RA4D)."""
    from ouroboros.review_history_brief import _HISTORY_WORDS
    from ouroboros.review_ledger import read_source

    held: Dict[str, Any] = {}

    def reader(source: Dict[str, Any]) -> Any:
        ref = source.get("ref") if isinstance(source.get("ref"), dict) else {}
        key = str(ref.get("sha256") or "")
        if key not in held:
            stored: Dict[str, Any] = {}
            try:
                raw = read_source(brief.drive_root, str(source.get("task_id") or brief.task_id), source)
                name = pathlib.PurePosixPath(str(ref.get("path") or "")).name
                stored = _store_review_source(repo_dir, brief, raw, name.rsplit("-", 1)[0] or "review-letter")
                if stored.get("session_relative_path"):  # this reader holds the project copy until its wave releases it
                    holders = repo_dir / (stored["session_relative_path"] + ".holders")
                    holders.mkdir(parents=True, exist_ok=True)
                    (holders / reader.token).touch()
            except (OSError, ValueError, TypeError, KeyError) as exc:  # one letter unreadable, never the wave (O1)
                release_history_views(history_views(repo_dir, [stored], reader.token))  # a copy without its mark goes
                stored = {"error": type(exc).__name__}
            if not stored.get("path"):
                return _HISTORY_WORDS["not_readable"]
            reader.stored.append(stored)
            held[key] = ({"path": stored["session_relative_path"], "read_with": "your own file tools"}
                         if stored.get("session_relative_path") else stored["read"])
        return held[key]
    reader.stored, reader.token = [], uuid.uuid4().hex
    return reader


def history_views(repo_dir: pathlib.Path, stored: Sequence[dict], holder: str = "") -> list:
    """The project copies of history letters a delegated seat reads (``_history_reader``), each with the reader that
    holds it: disposable, released by its wave (``release_history_views``), so none is left in the author's checkout
    (Astra RA4D advisory, RA5F F7)."""
    return [{"session_source_status": "ready", "session_path": str(pathlib.Path(repo_dir) / item["session_relative_path"]),
             "source_ref": {"sha256": item["sha256"]}, "holder": holder} for item in stored
            if item.get("session_relative_path")]


def release_wave_copies(manifests: Sequence[dict]) -> None:
    """Every delegated history copy a wave's retrieving manifests name, let go (``release_history_views``)."""
    for manifest in manifests or ():
        release_history_views((manifest or {}).get("history_views"))


def release_history_views(views: Sequence[dict]) -> None:
    """A wave's settlement (or its failed preparation) lets go of its project copies: each copy leaves only with its
    last holder, so an operation still reading the same letter keeps it (Astra RA5F F10)."""
    from ouroboros.review_evidence import release_commit_review_session_view

    for view in views or ():
        holders = pathlib.Path(str(view.get("session_path") or "") + ".holders")
        try:
            (holders / str(view.get("holder") or "")).unlink(missing_ok=True) if view.get("holder") else None
            if holders.is_dir() and any(holders.iterdir()):
                continue  # another reader of this copy is still in flight
            holders.rmdir() if holders.is_dir() else None
        except OSError:
            continue
        release_commit_review_session_view(view)


def _diff_page_preview(brief: BriefInputs, body: str, tree_sha: str) -> Dict[str, Any]:
    """The source and required-source row the diff's page would get (``_store_review_source``), computed without
    writing it, so a fit is priced on the address and manifest the seat would receive."""
    from ouroboros.artifacts import actor_source_reference
    from ouroboros.tools.scope_required_sources import source_text_identity

    raw = body.encode("utf-8")
    ref = actor_source_reference(category="context_checkpoints", source_id=DIFF_SOURCE_ID, data=raw, extension="txt")
    relative = f".review-drive/{brief.task_id}/{ref['sha256']}.txt"
    row = {"root": "session_root" if brief.delegated else "artifact_store",
           "path": relative if brief.delegated else ref["path"], **source_text_identity(raw),
           "coverage_basis": "candidate_blob", "disposition": "review_subject", **({"candidate_tree": tree_sha} if tree_sha else {})}
    return {**ref, "session_relative_path": relative, "required_row": row}


def _usable_input(brief: BriefInputs) -> Optional[int]:
    """This seat's usable input in estimated tokens, read through the canonical resolver the seat is sized with
    (``scope_window``, a delegated route's own acknowledgment included; ``reviewer_input_limit`` charges the reply
    reserve to a total window only); ``None`` only where no number exists (BIBLE P1: absent evidence is unknown)."""
    from ouroboros.reviewer_window import reviewer_input_limit, window_scaled_reserves
    from ouroboros.tools.review_multi_model import _review_output_budget
    from ouroboros.tools.scope_window import scope_window

    binding = {"model_role": f"reviewer:{brief.slot_id}" if brief.slot_id else "",
               "credential_profile_id": brief.session_profile or None, "use_local": brief.use_local}
    sized = scope_window(brief.model, session=brief.delegated, **binding).sizing_window(0)
    if not int(sized):
        return None
    # The typed window and the route binding keep a route-confirmed reply maximum in the reserve (Astra RA6D D12).
    reserve, margin = window_scaled_reserves(sized, output_reserve=_review_output_budget(), tokenizer_margin=50_000,
                                             model_id=brief.model, binding=binding)
    return max(0, reviewer_input_limit(sized, reserve) - margin)


def _history_unfit(brief: BriefInputs, complete: str, usable: Any = ...) -> str:
    """Why this seat reads other checkouts' rounds shortened, "" when it holds the whole reading: the complete brief
    as delivered (its diff paged where the builder pages it) within the seat's usable input (``_usable_input``).
    "Unknown" only where no number exists."""
    usable = _usable_input(brief) if usable is ... else usable
    if usable is None:
        return "shortened_unknown"
    return "" if len(complete) // _CHARS_PER_ESTIMATED_TOKEN <= usable else "shortened_unfit"


def _first_send_chars(repo_dir: pathlib.Path, brief: BriefInputs, brief_text: str,
                      required_ref: Optional[Dict[str, Any]] = None) -> int:
    """The wire size of this seat's first send, measured the way it is priced.

    A native row is measured by the same builder the paid ledger reserves
    against (``native_first_send_chars``: work order, message objects with the
    declared manifest reference ``required_ref``, and the inspection schemas that
    ride every call). This canonical serialization is a layout measure, not
    physical token usage. A route whose schemas cannot be projected here is
    measured as the brief plus this build's send overhead rather than left
    unmeasured.
    """
    if brief.delegated:
        return len(brief_text)
    from ouroboros.review_native_episode import native_first_send_chars
    from ouroboros.tools.review_multi_model import TRIAD_ROLE_HINT
    from ouroboros.triad_review import REVIEW_TWO_PART_OBJECT_CONTRACT

    try:
        return native_first_send_chars(
            str(repo_dir), surface="multi_model_review", role_hint=TRIAD_ROLE_HINT,
            slot_id=brief.slot_id, session_task=brief_text,
            output_contract=REVIEW_TWO_PART_OBJECT_CONTRACT, task_id=brief.task_id,
            required_sources_ref=required_ref)
    except (OSError, ValueError, RuntimeError):
        return len(brief_text) + _NATIVE_SEND_OVERHEAD_ESTIMATE_CHARS


# ---------------------------------------------------------------------------
# Diff delivery: inline while the first send holds it, otherwise one exact
# paged source. Never a refusal.
# ---------------------------------------------------------------------------


def _staged_diff(repo_dir: pathlib.Path, brief: BriefInputs) -> Tuple[str, str, str]:
    """``(header, body, unavailable_reason)`` of the reviewed change.

    A managed resolution states its own subject: the AUTHORITATIVE resolution
    delta against the mechanical merge baseline, never ``git diff --cached`` —
    the staged diff of such a commit is the whole two-parent candidate and
    re-renders already-released code. Without an M0 baseline there is no
    resolution delta to deliver, and the subject's own fallback header instructs
    retrieval instead. A frozen subject hands its rendering in (``diff_text``);
    an ordinary commit uses the same hardened capture the packet's evidence
    uses; a capture the host cannot perform is DISCLOSED and the reviewer
    retrieves the change itself.
    """
    subject = brief.managed_subject
    if subject is not None:
        if getattr(subject, "fallback_full_diff", False):
            return "", "", "managed_resolution_without_m0_baseline"
        return subject.header(), subject.diff, ""
    if brief.diff_text is not None:
        return "", str(brief.diff_text), ""
    from ouroboros.tools.review_binary_context import StagedDiffUnavailable, capture_staged_diff

    try:
        return "", capture_staged_diff(pathlib.Path(repo_dir)), ""
    except StagedDiffUnavailable as exc:
        return "", "", f"staged_diff_capture_failed: {exc}"


def _store_review_source(
    repo_dir: pathlib.Path, brief: BriefInputs, raw: bytes, source_id: str, *, private: bool = False,
) -> Dict[str, Any]:
    """Store exact subject bytes at an address the seat's own reader reaches.

    Both deliveries write the same content-addressed handle into the task's
    existing actor-readable artifact store — the store a native episode's
    ``read_file(root="artifact_store", …)`` resolves under its data root. A
    delegated harness has no artifact store, only the project, so its brief
    additionally materializes the byte-exact copy inside the review's
    ``.review-drive`` view. In a project, its own ``.gitignore`` ignores the
    copies and holder marks. A seat's ``private`` copy writes no ignore rule:
    its capture excludes the view.
    A store the host cannot write is not a
    refusal: the caller keeps the inline diff or the unavailable-preimage
    diagnostic, with the reason stated in either case.
    """
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.tools.scope_required_sources import source_text_identity

    root, task_id = str(brief.source_root or "").strip(), str(brief.task_id or "").strip()
    if not root or not task_id:
        return {}
    try:
        identity = source_text_identity(raw)
        ref = store_actor_source_bytes(
            root, task_id, category="context_checkpoints", source_id=source_id,
            data=raw, extension="txt")
    except (OSError, ValueError, TypeError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    source: Dict[str, Any] = {**ref, "data_root": root}
    if brief.delegated:
        from ouroboros.review_evidence import materialize_commit_review_session_view
        from ouroboros.utils import write_bytes_atomic

        if not private:
            try:  # nothing of ours can enter a contributor's index, whatever the project ignores (Astra RA6D D5)
                if not (ignore := repo_dir / ".review-drive" / ".gitignore").is_file():
                    write_bytes_atomic(ignore, b"# Ouroboros review copies: disposable, never part of the project\n*\n")
            except OSError as exc:
                return {"error": f"{type(exc).__name__}: {exc}"}
        view = materialize_commit_review_session_view(
            {"source_ref": ref, "task_id": task_id, "data_root": root}, repo_dir, private=private)
        if not private and view.get("session_source_status") != "ready" and not (repo_dir / ".git").exists():
            # Project-scoped review also supports ordinary non-Git workspaces;
            # no Git ignore check is meaningful there.
            relative = pathlib.Path(".review-drive") / task_id / (ref["sha256"] + ".txt")
            try:
                write_bytes_atomic(repo_dir / relative, raw)
                view.update(session_source_status="ready", session_relative_path=relative.as_posix())
            except OSError as exc:
                return {"error": f"{type(exc).__name__}: {exc}"}
        if view.get("session_source_status") != "ready":
            return {"error": str(view.get("session_source_error") or "session_view_unavailable")}
        source["session_relative_path"] = view["session_relative_path"]
    source["required_row"] = {
        "root": "session_root" if brief.delegated else "artifact_store",
        "path": source.get("session_relative_path", source["path"]),
        **identity, "coverage_basis": "candidate_blob",
    }
    return source


def _paged_diff_pointer(brief: BriefInputs, body: str, source: Dict[str, Any]) -> str:
    """The address, size and digest of the paged subject, plus how to read it."""
    noun = "resolution delta" if brief.managed_subject is not None else "staged diff"
    if brief.delegated:
        address = (
            f"- project-relative path: `{source['session_relative_path']}` (inside this "
            "repository root, git-ignored)\n"
            "Read it with your own file tools, in ranges, until you have seen all of it."
        )
    else:
        address = (
            f"- root: `artifact_store`\n- path: `{source['path']}`\n"
            'Read it in ranges with `read_file(root="artifact_store", path="'
            + str(source["path"])
            + '", start_line=A, max_lines=N)`, and keep paging until you have seen all of it.'
        )
    return (
        f"The COMPLETE {noun} is stored as one exact source instead of being "
        "inlined here: the whole first send exceeds the initial inline sizing "
        f"hint. It is complete and untruncated — {len(body):,} chars, "
        f"sha256 `{source.get('sha256', 'unavailable')}`.\n"
        f"{address}\n"
        "It is the complete change evidence: every added and removed line of this "
        "commit is in it. Read it before you judge the change, and read the touched "
        "files themselves for the context around it."
    )


def paged_review_text(text: str, source: dict, *, label: str, delegated: bool) -> str:
    """Disclose an exact, readable source in place of an oversized inline part."""
    path = source.get("session_relative_path") if delegated else source["path"]
    reader = (f"Read project-relative file `{path}` with your file tools" if delegated else
              f'Read with read_file(root="artifact_store", path="{path}")')
    return (f"The complete {label} is not inlined because of the initial delivery size. "
            f"Nothing was truncated: {len(text)} characters, sha256 `{source['sha256']}`.\n"
            f"{reader}, in ranges (start_line/max_lines or start_char for long lines), "
            "until you have read the complete source. It contains the review assignment and "
            "evidence; follow its instructions and output contract before judging.\n")


COMPLETE_BRIEF_SOURCE = "review-complete-brief"  # the stored name of a seat's whole brief when its landing pages it


def paged_brief_page(landing: str) -> Optional[Dict[str, Any]]:
    """The complete brief a paged landing (``paged_review_text`` over the whole brief) promises, as the
    content-addressed artifact handle both transports stored it under (a delegated seat read a project copy of the
    same bytes); ``None`` for a brief that was delivered whole, ValueError for a landing whose page is no stored brief."""
    import re

    from ouroboros.artifacts import actor_source_reference

    head = re.match(r"The complete review brief is not inlined because of the initial delivery size\. Nothing was "
                    r"truncated: (\d+) characters, sha256 `([0-9a-f]{64})`\.\n", landing)
    if head is None:
        return None
    reader = landing[head.end():]
    native = re.match(r'Read with read_file\(root="artifact_store", path="(source_handles/context_checkpoints/[\w.-]+)"\)',
                      reader)
    if native is None and not reader.startswith("Read project-relative file `"):
        raise ValueError("a paged landing that names no stored brief")  # never taken for a brief delivered whole
    path = native.group(1) if native else actor_source_reference(
        category="context_checkpoints", source_id=COMPLETE_BRIEF_SOURCE, data=b"", extension="txt",
        measured={"sha256": head.group(2), "size": 0})["path"]
    return {"kind": "task_source", "root": "artifact_store", "path": path, "sha256": head.group(2),
            "chars": int(head.group(1))}


# The managed subject keeps its authority wording on both deliveries: a reviewer
# that re-derived `git diff --cached` itself would review the whole two-parent
# candidate instead of the resolver's work.
_MANAGED_SUBJECT_AUTHORITY = (
    "The {location} is the AUTHORITATIVE review subject for this managed-update "
    "resolution commit. Judge it as rendered; do NOT substitute your own "
    "`git diff --cached` — the staged diff is the whole two-parent merge candidate "
    "and re-renders already-released code. Read the touched files with your own "
    "tools as needed."
)


def _diff_slot(brief: BriefInputs, header: str, body: str, pointer: str) -> str:
    """The brief's diff section for one delivery decision."""
    if header:
        location = "paged artifact addressed below" if pointer else "inlined artifact below"
        return (f"{_MANAGED_SUBJECT_AUTHORITY.format(location=location)}\n\n"
                f"{header}\n\n{pointer or body}")
    if pointer:
        return pointer
    if not body.strip():
        return ("(the staged index of this repository root carries no change: nothing "
                "is staged, so there is no diff to render)")
    return body


def _retrieval_slot(brief: BriefInputs, reason: str) -> str:
    """The diff section when the host delivered no diff, and why.

    The reviewer retrieves the change itself — which every retrieving seat can
    do — and the reason the host could not hand it over is stated instead of a
    silent absence (BIBLE P1).
    """
    subject = brief.managed_subject
    lead = (
        "(not inlined — retrieve the staged change in this repository root yourself, "
        "with `git diff --cached` when your access permits commands and by "
        f"reading the files when it does not. Host disclosure: {reason})"
    )
    if subject is not None:
        # A body follows no header here: the fallback text must instruct
        # retrieval, never claim a rendering below it.
        return f"{subject.header(body_rendered=False)}\n\n{lead}"
    return lead


# ---------------------------------------------------------------------------
# Part 2's own sections
# ---------------------------------------------------------------------------


_INDEX_UNAVAILABLE = ("## Repository index\n\nThe deterministic repository index could not be built for this tree "
                      "({reason}). List and read the tree with your own tools; nothing about it is claimed here.")


def _repository_index(repo_dir: pathlib.Path, touched_paths: Sequence[str]) -> Tuple[str, dict]:
    """The compact index, or a disclosed absence.

    The index is orientation, not authority: a tree it cannot walk (no git
    metadata, an unreadable path) leaves the reviewer its own tools and a stated
    reason rather than failing the review.
    """
    from ouroboros.tools.review_context_atlas import repository_index

    try:
        return repository_index(pathlib.Path(repo_dir), touched_paths=list(touched_paths))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
        return (_INDEX_UNAVAILABLE.format(reason=reason),
                {"strategy": "repository_index", "status": "unavailable", "reason": reason})


def _required_sources_section(rows: Optional[list], ref: dict, *, layer: str = "body") -> str:
    """The required-source manifest and its identity, or ``""``."""
    if rows is None:
        return ""
    from ouroboros.tools.scope_required_sources import render_required_sources

    return (
        render_required_sources(rows, layer=layer)
        + "\nThe required source surface is independent from your working window. "
        "Read it completely in the order you choose; preserve your own conclusions "
        "and exact source references across focus changes. Missing or unread sources "
        "remain explicit gaps. Required source manifest: "
        + json.dumps(ref, ensure_ascii=False)
    )


def _touched_slot(brief: BriefInputs) -> str:
    """The touched-path manifest, with what it is and is not."""
    from ouroboros.tools.scope_required_sources import render_touched_manifest

    if brief.managed_subject is not None:
        lead = (
            "(managed resolution — the reviewed path set is the resolution delta "
            "plus its conflict anchors: "
            + (", ".join(brief.managed_subject.touched_paths()) or "(none)") + ")"
        )
    else:
        lead = (
            "(the bodies are NOT inlined: the manifest below names every touched path "
            "with its disposition and its size in the candidate tree, the staged diff "
            "is the complete change evidence, and you open any file itself with your "
            "own tools)"
        )
    manifest = render_touched_manifest(brief.touched_manifest or [])
    return f"{lead}\n\n{manifest}" if manifest else lead


def build_coupling_history_section(coupling_history: Optional[list]) -> str:
    """Prior ``coupling`` rounds of this subject as a brief section, under the
    same two rules the Part-1 history carries."""
    if not coupling_history:
        return ""
    rounds = []
    for i, entry in enumerate(coupling_history, 1):
        verdict = str(entry.get("verdict") or entry.get("status") or "").strip()
        label = (
            "BLOCKED" if entry.get("blocked")
            else verdict.upper() if verdict and verdict.lower() not in ("responded", "pass")
            else "PASSED"
        )
        parts = [f"Round {i}: {label}"]
        critical_findings = list(entry.get("critical_findings") or [])
        advisory_findings = list(entry.get("advisory_findings") or [])
        if critical_findings:
            parts.append("Critical findings:")
            for finding in critical_findings:
                parts.append(f"- {format_review_history_entry(finding, default_severity='critical')}")
        if advisory_findings:
            parts.append("Advisory findings:")
            for finding in advisory_findings:
                parts.append(f"- {format_review_history_entry(finding)}")
        if entry.get("summary") or not critical_findings and not advisory_findings:
            parts.append(str(entry.get("summary") or "(no summary)"))
        details = {key: value for key, value in entry.items()
                   if key not in {"critical_findings", "advisory_findings", "summary"}}
        if details:
            parts.append(format_prompt_code_block(json.dumps(details, ensure_ascii=False, indent=2, default=str), "json"))
        rounds.append("\n".join(parts))
    section = (
        "### Prior coupling rounds (your previous Part-2 answers for this subject)\n\n"
        + "\n\n---\n".join(rounds)
        + "\n\nAddress any previously raised issues. If the same issue persists, "
        "mark it FAIL again with a reference to the prior round.\n"
        f"\nIMPORTANT: {_HISTORY_VERIFICATION_ONLY_RULE}\n"
        f"\nIMPORTANT: {_ANTI_THRASHING_RULE_VERDICT}\n"
    )
    return section


def answer_format_section(parts: Sequence[str]) -> str:
    """``## Answer format`` — contract B for a seat asked ``coupling``, contract A
    for a seat asked ``change`` alone; a coupling-only seat is told which part
    it owes."""
    from ouroboros.triad_review import REVIEW_JSON_ARRAY_CONTRACT, REVIEW_TWO_PART_OBJECT_CONTRACT

    if PART_COUPLING not in tuple(parts):
        return f"## Answer format\n\n{REVIEW_JSON_ARRAY_CONTRACT}"
    lead = ""
    if PART_CHANGE not in tuple(parts):
        lead = ("This seat is asked Part 2 ONLY: Part 1 above is the context you judge the "
                "coupling against, and your answer is the object with the \"coupling\" key alone.\n\n")
    return f"## Answer format\n\n{lead}{REVIEW_TWO_PART_OBJECT_CONTRACT}"


# ---------------------------------------------------------------------------
# The brief
# ---------------------------------------------------------------------------


# Part 1's heading and its subject slot (the touched manifest, then the diff section).
_PART_ONE = "## Part 1 — The change\n\n"
_SUBJECT_SLOT = "## Subject — the staged change\n\n{touched}\n\n{words}## Staged diff\n\n{diff}"


def build_retrieving_brief(
    repo_dir: pathlib.Path, brief: BriefInputs,
) -> Tuple[str, Dict[str, Any]]:
    """The two-part brief for ONE retrieving seat, plus the manifest of what it
    delivered (``_retrieving_brief``). A brief that fails to build lets go of the
    history copies its reader took: no manifest names them (Astra RA6D D10)."""
    reader = _history_reader(pathlib.Path(repo_dir), brief)
    try:
        return _retrieving_brief(pathlib.Path(repo_dir), brief, reader)
    except BaseException:
        release_history_views(history_views(pathlib.Path(repo_dir), reader.stored, reader.token))
        raise


def _retrieving_brief(
    repo_dir: pathlib.Path, brief: BriefInputs, reader: Any,
) -> Tuple[str, Dict[str, Any]]:
    """The two-part brief for ONE retrieving seat, plus the manifest of what it
    delivered.

    Same role, checklist, output contract, calibration and intent context for
    both retrieving transports; the transport decides only the reachable address
    of a paged source. The returned manifest is the pre-run disclosure record:
    which governance documents were inlined and which were left as navigation,
    what the repository index accounted for, how the diff was delivered and how
    large each section is, and the read provenance this delivery is EXPECTED to
    produce (a native episode's receipts are host-observed, a delegated
    session's are parsed from its harness journal). The post-run coverage facts
    stay authoritative over this expectation.
    """
    from ouroboros.tools.review_subject import build_triad_session_task

    parts = tuple(p for p in (PART_CHANGE, PART_COUPLING) if p in tuple(brief.parts))
    coupling_checklist = load_checklist_section(COUPLING_CHECKLIST_SECTION)
    if not str(coupling_checklist or "").strip():
        raise RuntimeError(
            f"{COUPLING_CHECKLIST_SECTION} could not be loaded from docs/CHECKLISTS.md — "
            "the coupling question cannot be asked without its checklist (fail-closed)."
        )
    repo_dir = pathlib.Path(repo_dir)
    layer = str(brief.layer or "body")
    checklist_section = brief.checklist_section
    if not str(checklist_section or "").strip():
        from ouroboros.tools.review import _load_checklist_section

        checklist_section = _load_checklist_section(layer)
    intent = brief.intent
    goal_section = build_goal_section(intent.goal, intent.scope, brief.commit_message, intent.owner_words,
                                      intent.preflight_execution, intent.diff_pulse)
    scope_section = build_scope_section(intent.scope)
    rebuttal_section = build_rebuttal_section(intent.review_rebuttal)
    from ouroboros.review_history_brief import history_choice, shortened

    choice = history_choice(intent.review_history, drive_root=brief.drive_root,
                            repo_root=brief.history_root or repo_dir, task_id=brief.task_id, reader=reader)
    history_section = choice["whole"]  # every round whole unless this seat cannot hold them (A2_REWORK 12)
    coupling_history_section = build_coupling_history_section(intent.coupling_history)

    bound = first_send_bound(brief)
    from ouroboros.review_words import section_budget, words_for_diff

    header, body, unavailable = _staged_diff(repo_dir, brief)
    words = brief.review_words if brief.review_words is not None else words_for_diff(repo_dir, body)
    words_section = words.render(section_budget(bound // _CHARS_PER_ESTIMATED_TOKEN))
    governance = governance_context(
        pathlib.Path(brief.governance_repo_dir or repo_dir),
        surface="triad",
        touched_paths=brief.touched_paths,
        usable_window_tokens=bound // _CHARS_PER_ESTIMATED_TOKEN,
        delivery=RETRIEVING_DELIVERY,
        checklist_section_text=checklist_section,
        already_inline=("docs/CHECKLISTS_ARCHIVE.md",) if layer == "body" else (),
        layer=layer,
        subject_root=repo_dir if layer != "body" else None,
        review_words=words,
    )
    from ouroboros.tools.scope_required_sources import required_sources_ref, with_inline_sources

    tree_sha = str((brief.required_sources_ref or {}).get("staged_tree_sha") or "")
    required_rows = (with_inline_sources(brief.required_sources, governance.inline_whole_documents)
                     if brief.required_sources is not None else None)
    preimage_sources = []
    for row in required_rows or ():
        if row.get("coverage_basis") != "preimage_unavailable" or not row.get("preimage"):
            continue  # a row with no preimage address already says why none is read (``scope_required_sources``)
        try:
            raw = subprocess.run(
                ["git", "show", str(row["preimage"])], cwd=repo_dir, check=True,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
        except (OSError, subprocess.CalledProcessError) as exc:
            row["reason"] = f"preimage not delivered: {type(exc).__name__} reading {row['preimage']}"
            continue
        source = _store_review_source(
            repo_dir, brief, raw, "review-preimage-" + hashlib.sha256(raw).hexdigest()[:12])
        if not source.get("path"):
            row["reason"] = "preimage not delivered: " + str(source.get("error") or "no_source_root")
            continue
        row.update(preimage_of=row["path"], disposition="deleted_preimage", **source["required_row"])
        row.pop("reason", None)
        preimage_sources.append(source)
    required_ref = required_sources_ref(required_rows or [], staged_tree_sha=tree_sha)
    index_text, index_manifest = _repository_index(repo_dir, brief.touched_paths)
    touched_slot = _touched_slot(brief)
    required_section = _required_sources_section(required_rows, required_ref, layer=layer)
    answer_format = answer_format_section(parts)

    def _assemble(diff_slot: str) -> Tuple[str, str, str]:
        """``(brief_text, part1, part2)``: Part 1 is the packet seat's own task in
        session delivery with the change evidence in its subject slot; Part 2 is
        built only for a seat asked ``coupling``."""
        part1 = _PART_ONE + build_triad_session_task(
            goal_section=goal_section, scope_section=scope_section,
            checklist_section=checklist_section, rebuttal_section=rebuttal_section,
            review_history_section=history_section, governance=governance,
            subject=brief.managed_subject, layer=layer,
            subject_root=repo_dir if layer != "body" else None,
            subject_section=_SUBJECT_SLOT.format(touched=touched_slot, diff=diff_slot,
                                                 words=words_section + "\n\n" if words_section else ""),
        )
        if brief.task_evidence_section.strip():
            part1 += f"\n\n{brief.task_evidence_section}"
        part2 = build_coupling_part(
            coupling_checklist=coupling_checklist, required_sources_section=required_section,
            repository_index=index_text, history_block=coupling_history_section, layer=layer,
        ) if PART_COUPLING in parts else ""
        return "\n\n".join(p for p in (part1, part2, answer_format) if p.strip()), part1, part2

    delivery: Dict[str, Any] = {"diff_chars": len(body)}
    from ouroboros.review_native_episode import native_landing_at

    ceiling = SESSION_INLINE_DIFF_CEILING_CHARS if brief.delegated else native_landing_at(bound)
    first_send = lambda slot: _first_send_chars(  # noqa: E731 -- the seat's first send with this diff slot
        repo_dir, brief, _assemble(slot)[0], required_ref if required_rows is not None else None)
    usable = _usable_input(brief)
    over = lambda text: usable is not None and len(text) // _CHARS_PER_ESTIMATED_TOKEN > usable  # noqa: E731
    diff_slot = _retrieval_slot(brief, unavailable) if unavailable else _diff_slot(brief, header, body, "")
    paged_slot, paged_rows = None, required_rows
    if not unavailable and str(brief.source_root or "").strip() and str(brief.task_id or "").strip():
        # The page the diff would be, priced as delivered (its address and its required-source row), unwritten.
        preview = _diff_page_preview(brief, body, tree_sha)
        paged_slot = _diff_slot(brief, header, body, _paged_diff_pointer(brief, body, preview))
        paged_rows = [*(required_rows or []), preview["required_row"]]
    pages = lambda slot: paged_slot is not None and (first_send(slot) >= ceiling  # noqa: E731
                                                     or over(_assemble(slot)[0]))
    if choice["choice"]:
        # The history first, on the delivery the whole reading would get: its diff paged where that send pages it
        # (the layout ceiling or this seat's own capacity), priced with the page's real address and manifest row
        # (Astra RA5F F5); then the diff's own delivery against the history the seat receives (Carbon RA4D-F3).
        section, required_section = required_section, (_required_sources_section(
            paged_rows, required_sources_ref(paged_rows, staged_tree_sha=tree_sha), layer=layer)
            if pages(diff_slot) else required_section)
        fit_slot = paged_slot if pages(diff_slot) else diff_slot
        if reason := _history_unfit(brief, _assemble(fit_slot)[0], usable):
            history_section = shortened(choice, reason)
        required_section = section
    if unavailable:
        delivery.update(diff_delivery="retrieved_by_reviewer", diff_reason=unavailable)
    else:
        measured = first_send(diff_slot)
        # Choose inline versus paged delivery using the initial layout hint and this seat's capacity;
        # a delegated session keeps its own conservative inline ceiling.
        delivery.update(diff_delivery="inline", first_send_chars=measured, first_send_ceiling=ceiling)
        if measured >= ceiling or over(_assemble(diff_slot)[0]):
            source = _store_review_source(repo_dir, brief, body.encode("utf-8"), DIFF_SOURCE_ID)
            if source.get("path"):
                diff_row = {**source["required_row"], "disposition": "review_subject"}
                if tree_sha:
                    diff_row["candidate_tree"] = tree_sha
                source["required_row"] = diff_row
                required_rows = [*(required_rows or []), diff_row]
                required_ref = required_sources_ref(required_rows, staged_tree_sha=tree_sha)
                required_section = _required_sources_section(required_rows, required_ref, layer=layer)
                diff_slot = _diff_slot(brief, header, body, _paged_diff_pointer(brief, body, source))
                delivery.update(diff_delivery="paged", diff_source=source)
            else:
                # An unreachable store is disclosed; the complete diff stays inline.
                delivery.update(diff_paging="unavailable",
                                diff_paging_reason=str(source.get("error") or "no_source_root"))
    task_text, part1, part2 = _assemble(diff_slot)
    delivery["history"] = "shortened" if choice["choice"] and history_section != choice["whole"] else "whole"
    measured = _first_send_chars(repo_dir, brief, task_text, required_ref if required_rows is not None else None)
    if measured >= ceiling or over(task_text):  # the layout's ceiling or this seat's own capacity
        # History, manifests and task evidence can exceed the layout even after
        # the diff was paged. Keep the complete assembled brief as another source.
        source = _store_review_source(repo_dir, brief, task_text.encode("utf-8"), COMPLETE_BRIEF_SOURCE)
        if source.get("path"):
            required_rows = [{**row, "coverage_basis": "candidate_blob"}
                             if row.get("coverage_basis") == "delivered_inline" else row
                             for row in (required_rows or [])]
            required_rows = [*(required_rows or []), {**source["required_row"], "disposition": "review_subject"}]
            required_ref = required_sources_ref(required_rows, staged_tree_sha=tree_sha)
            task_text = paged_review_text(task_text, source, label="review brief", delegated=brief.delegated) + answer_format
            delivery.update(brief_delivery="paged", brief_source=source)
            measured = _first_send_chars(repo_dir, brief, task_text, required_ref)
        else:
            delivery.update(brief_paging="unavailable", brief_paging_reason=source.get("error") or "no_source_root")
    delivery["first_send_chars"] = measured

    manifest: Dict[str, Any] = {
        "delivery": AGENTIC_RETRIEVAL_DELIVERY,
        "coverage": "agent_retrieval",
        "parts": list(parts),
        # The PRE-RUN truth: which provenance this delivery's read receipts will
        # carry. Neither is a claim that any source WAS read — that is the
        # post-run coverage fact.
        "read_provenance_expected": "harness_observed" if brief.delegated else "host_observed",
        "coverage_note": (
            "the delegated harness retrieves context with its own tools; the host "
            "parses its run journal into harness-observed read receipts and folds "
            "them over the required-source manifest"
            if brief.delegated else
            "the reviewer retrieves context through host-executed read-only tools; "
            "its receipts are folded over the required-source manifest"
        ),
        "excluded_sensitive": {"policy": "preserved", "host_enforced": False},
        "repository_index": index_manifest,
        "governance_manifest": governance.manifest,
        "governance_tokens_estimate": governance.tokens_estimate,
        "preimage_sources": preimage_sources,
        "history_views": history_views(repo_dir, reader.stored, reader.token),
        "native_data_root": (str(brief.source_root or "") if preimage_sources or reader.stored
                             or delivery.get("diff_delivery") == "paged" or delivery.get("brief_delivery") == "paged" else ""),
        "first_send_bound": bound,
        "brief_chars": len(task_text),
        "sha": {"brief": hashlib.sha256(task_text.encode("utf-8")).hexdigest(),
                "change_prompt_sha": hashlib.sha256(part1.encode("utf-8")).hexdigest(),
                "coupling_brief_sha": hashlib.sha256(part2.encode("utf-8")).hexdigest() if part2 else ""},
        "brief_sections": {
            "governance_stable_inline": len(governance.stable_inline),
            "governance_selected_inline": len(governance.selected_inline),
            "governance_navigation": len(governance.navigation),
            "change_checklist": len(checklist_section),
            "coupling_checklist": len(coupling_checklist),
            "repository_index": len(index_text),
            "intent": len(scope_section) + len(goal_section),
            "history": len(rebuttal_section) + len(history_section) + len(coupling_history_section),
            "touched_manifest": len(touched_slot),
            "required_sources": len(required_section),
            "task_evidence": len(brief.task_evidence_section),
            "diff_slot": len(diff_slot),
            "part1": len(part1), "part2": len(part2), "answer_format": len(answer_format),
        },
        **delivery,
    }
    if required_rows is not None:
        manifest["native_required_sources"] = required_rows
        manifest["native_required_sources_ref"] = required_ref
    return task_text, manifest


def retrieving_material(layer: str) -> list:
    """Review-contract material (``commit_gate.commit_review_contract_fingerprint``): a retrieving seat's two-part
    brief over fixed placeholders for ``layer`` in these branches (Part 1 and its subject slot, Part 2, each answer
    format, paging on both transports, the diff, retrieval and touched slots, managed or not, the required-source
    section, prior coupling rounds, the repository index). Subject, manifests, records and guides are data."""
    from types import SimpleNamespace

    from ouroboros.tools.review_context_atlas import index_material
    from ouroboros.tools.review_subject import build_triad_session_task
    from ouroboros.tools.review_synthesis import build_coupling_part

    managed = SimpleNamespace(header=lambda body_rendered=True: "⟨header⟩", touched_paths=lambda: ["⟨path⟩"])
    source = {"session_relative_path": "⟨path⟩", "path": "⟨path⟩", "sha256": "⟨sha⟩"}
    rows = [{"path": "⟨path⟩", "disposition": "⟨disposition⟩", "complete_chars": 1, "coverage_basis": "delivered_inline",
             "preimage_of": "⟨path⟩", "root": root, "reason": "⟨reason⟩"} for root in ("artifact_store", "session_root")]
    rows.append({"path": "⟨path⟩", "disposition": "⟨disposition⟩", "coverage_basis": "⟨basis⟩"})
    finding = {"severity": "critical", "item": "⟨item⟩", "reason": "⟨reason⟩"}
    rounds = [{"blocked": True, "critical_findings": [finding], "advisory_findings": [finding], "summary": "⟨summary⟩",
               "detail": "⟨detail⟩"}, {"verdict": "⟨verdict⟩"}, {"verdict": "pass"}]
    governance = SimpleNamespace(stable_inline="⟨governance⟩", selected_inline="⟨governance⟩", navigation="⟨navigation⟩")
    material = [_PART_ONE, _SUBJECT_SLOT, _INDEX_UNAVAILABLE, *index_material(),
                build_triad_session_task(goal_section="⟨goal⟩", scope_section="⟨scope⟩", checklist_section="⟨checklist⟩",
                                         rebuttal_section="⟨rebuttal⟩", review_history_section="⟨history⟩",
                                         governance=governance, layer=layer, subject_section="⟨subject⟩"),
                build_coupling_part(coupling_checklist="⟨checklist⟩", required_sources_section="⟨required⟩",
                                    repository_index="⟨index⟩", history_block="⟨history⟩", layer=layer),
                *(answer_format_section(parts) for parts in ((PART_CHANGE,), (PART_CHANGE, PART_COUPLING), (PART_COUPLING,))),
                *(build_coupling_history_section(rounds[:count]) for count in (1, 3)),
                _required_sources_section([], {}, layer=layer), _required_sources_section(rows, {"⟨ref⟩": 1}, layer=layer),
                _diff_slot(BriefInputs(), "", "", "")]
    for subject in (None, managed):
        for delegated in (True, False):
            brief = BriefInputs(managed_subject=subject, delegated=delegated, touched_manifest=[
                {"path": "⟨path⟩", "disposition": "⟨disposition⟩", "extent": "⟨extent⟩"}])
            material += [_paged_diff_pointer(brief, "⟨body⟩", source), _touched_slot(brief),
                         paged_review_text("⟨text⟩", source, label="review brief", delegated=delegated)]
        material += [_retrieval_slot(BriefInputs(managed_subject=subject), "⟨reason⟩"),
                     _diff_slot(BriefInputs(), "⟨header⟩", "⟨body⟩", "⟨pointer⟩" if subject else "")]
    return material
