"""The managed-resolution review subject: the resolution delta M0 -> S.

For an ordinary commit the review subject is the staged diff. For a
managed-update resolution commit — the merge that lands an already-released
official target into the local line — the staged diff is the WHOLE two-parent
candidate (the entire official delta plus the resolver's work), which
structurally overflows every packet and asks reviewers to re-review released
code. The declared review subject for that commit is the RESOLUTION DELTA:
``git diff <M0> <S>`` where

- ``M0`` is the mechanical merge baseline pinned ONCE into the durable update
  tx at materialization (phase 0 of the update-flow redesign; conflict markers
  are plain file content), and
- ``S`` is the final candidate tree, and its definition FOLLOWS THE SURFACE:
  the COMMIT GATE (triad, scope, the -U0 fit rung) serializes the REAL index
  (``git write-tree``) — the exact tree the review-binding fingerprint pins and
  the commit will write, so the reviewed subject is bound to the tree that
  commits (and is stable and cheap across every gate consumer within one
  attempt); the ADVISORY pre-review serializes the live worktree through a
  private index (``supervisor.update_candidate.worktree_snapshot_tree``) —
  advisory reviews work-in-progress by contract, exactly like the non-managed
  staged+unstaged advisory capture, and advisory freshness handles staleness.

Everything a reviewer needs to know about that substitution is DISCLOSED in the
artifact header: both tree identities, both real merge parents, the conflict
anchors, and two counters (full candidate paths vs reviewed resolution paths).
Review binding, advisory freshness, preflight staged lists and the scope
snapshot key stay on the FULL candidate — this
module only changes what the reviewers read, never what the gate fingerprints.

``capture_review_diff`` is the shared capture used by every review consumer:
byte-identical to ``capture_staged_diff`` for non-managed callers, the
resolution-delta artifact for the authorized managed resolver.

This module also renders the triad SESSION task (``build_triad_session_task``):
the session delivery of the same subject, where the managed artifact is inlined
instead of asking the session to retrieve ``git diff --cached`` itself.

The second half of the module is the review subject AS AN OBJECT
(ARCHITECTURE §6 "Subject operation"): ``ReviewSubjectSpec`` states WHAT is
reviewed (root, kind ``index`` | ``worktree`` | ``base..head``, the governance
root that is ALWAYS the installed body), ``freeze_subject`` pins its bytes and
trees once, ``isolated_checkout`` materializes every subject but the gate's own
(``is_gate_subject``) as a frozen tree under the install's data root where all
deliveries read it — at the path of its round (``checkout_token``), so a rerun
of a pending round reads the checkout its open operation still may — and the
three review identities (``review_reuse_key``, ``review_round_sha``,
``review_retry_key``) are derived from the frozen subject — never from the live
index of whatever repository the process happens to run in.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import logging
import os
import pathlib
import shutil
import subprocess
import uuid
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from ouroboros.tools import review_binary_context as _rbc
from ouroboros.tools.review_binary_context import StagedDiffUnavailable
from ouroboros.unindexed import unindexed

# The staged capture stays resolvable through its owning module at call time:
# ``review_binary_context.capture_staged_diff`` is a documented patch seam.

log = logging.getLogger(__name__)

# The exact hardened flag tail capture_staged_diff pins (external diff drivers,
# textconv, colour and prefix rewrites are operator config that would make the
# rendered artifact stop describing the reviewed trees).
_HARDENED_DIFF_FLAGS = (
    "--no-ext-diff", "--no-textconv", "--no-color", "--ignore-submodules=none",
    "--src-prefix=a/", "--dst-prefix=b/",
)


def _git_run(repo_dir, args: List[str]) -> subprocess.CompletedProcess:
    """Git in ``repo_dir`` without GIT_DIFF_OPTS, through the work domain when the folder is its; raises as it does."""
    from ouroboros import work_domain
    from ouroboros.git_observation import host_git_env
    env = host_git_env({k: v for k, v in os.environ.items() if k != "GIT_DIFF_OPTS"})
    return work_domain.run(["git", *args], cwd=str(repo_dir),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300, env=env)


def _git_bytes(repo_dir, args: List[str]) -> Tuple[int, bytes, str]:
    """Run git in ``repo_dir`` without GIT_DIFF_OPTS; return (rc, stdout, stderr). A work folder's Git is the work
    domain's: a refusal or an end its container did not confirm is this call's failure."""
    try:
        result = _git_run(repo_dir, args)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return 1, b"", repr(exc)
    return result.returncode, result.stdout or b"", (
        (result.stderr or b"").decode("utf-8", "replace").strip()
    )


def _decode_diff(raw: bytes) -> str:
    """Strict-then-disclosed decoding, exactly like ``capture_staged_diff``."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        rendered = raw.decode("utf-8", "backslashreplace")
        return (
            f"{rendered}\n\n*(diff contained non-UTF-8 bytes; they are "
            "rendered above as backslash escapes)*\n"
        )


def _tree_delta_diff(repo_dir, m0_tree: str, staged_tree: str, unified: int, paths: Sequence[str] = ()) -> str:
    """The hardened resolution delta between the two pinned trees (``paths``: only those)."""
    rc, raw, err = _git_bytes(repo_dir, [
        "diff", *_HARDENED_DIFF_FLAGS, f"--unified={int(unified)}",
        m0_tree, staged_tree, *(("--", *paths) if paths else ()),
    ])
    if rc != 0:
        raise StagedDiffUnavailable(
            f"resolution delta capture failed (rc {rc}): {err or 'no detail'}"
        )
    return _decode_diff(raw)


def name_status_rows(raw: bytes) -> Tuple[Tuple[str, str, str], ...]:
    """(status, path, source path or "") rows of NUL-terminated ``--name-status -z`` output: a rename or copy row
    keeps both sides; a malformed tail keeps the well-formed prefix."""
    fields = [f.decode("utf-8", "replace") for f in raw.split(b"\0")]
    if fields and not fields[-1]:
        fields.pop()  # trailing NUL terminator
    rows: List[Tuple[str, str, str]] = []
    index = 0
    while index < len(fields):
        status = fields[index]
        width = 3 if status[:1].upper() in ("R", "C") else 2  # rename/copy rows carry (src, dst)
        if index + width - 1 >= len(fields):
            break
        rows.append((status, fields[index + width - 1], fields[index + 1] if width == 3 else ""))
        index += width
    return tuple(rows)


def _tree_delta_name_status(repo_dir, m0_tree: str, staged_tree: str) -> Tuple[Tuple[str, str], ...]:
    """(status, path) rows of the resolution delta (rename target path for R rows)."""
    rc, raw, err = _git_bytes(repo_dir, ["diff", "--name-status", "-z", "--ignore-submodules=none", m0_tree, staged_tree])
    if rc != 0:
        raise StagedDiffUnavailable(f"resolution delta name-status failed (rc {rc}): {err or 'no detail'}")
    return tuple((status, path) for status, path, _source in name_status_rows(raw))


def subject_changes(repo_dir) -> Tuple[Tuple[str, str, str], ...]:
    """The staged index against HEAD as NUL-decoded ``(status, path, source path)`` rows, the synchronous gate's
    path set (a display-quoted UTF-8 name would not open in its touched-file pack). ``()`` when Git cannot answer."""
    rc, raw, _err = _git_bytes(repo_dir, ["diff", "--name-status", "-z", "--ignore-submodules=none", "--cached", "HEAD"])
    return name_status_rows(raw) if rc == 0 else ()


def _full_candidate_path_count(repo_dir, staged_tree: str) -> Optional[int]:
    """Paths the full candidate changes vs the local pre-update HEAD (the count a
    whole-tree review would have had to cover). ``None`` when git itself failed:
    a failed count must render as "n/a", never masquerade as a real 0."""
    rc, raw, _err = _git_bytes(
        repo_dir, ["diff", "--name-only", "-z", "--ignore-submodules=none", "HEAD", staged_tree]
    )
    if rc != 0:
        return None
    return sum(1 for f in raw.split(b"\0") if f)


def _live_unmerged_paths(repo_dir) -> Optional[List[str]]:
    """cwd-aware twin of ``supervisor.update_candidate.live_unmerged_paths``:
    the live unmerged inventory, ``None`` when git itself failed (an unreadable
    inventory must never masquerade as "no conflicts")."""
    rc, raw, _err = _git_bytes(
        repo_dir, ["diff", "--name-only", "--diff-filter=U", "-z"]
    )
    if rc != 0:
        return None
    return [f.decode("utf-8", "replace") for f in raw.split(b"\0") if f]


def _real_index_tree(repo_dir) -> str:
    """Serialize the REAL index (``git write-tree``) — the exact tree
    ``_fingerprint_staged_diff`` pins and the commit will write. Fails closed
    (an unmerged index, or any git failure): a commit-gate subject must never
    be built from a tree that cannot commit."""
    rc, raw, err = _git_bytes(repo_dir, ["write-tree"])
    tree = raw.decode("ascii", "replace").strip()
    if rc != 0 or not tree:
        raise StagedDiffUnavailable(
            f"staged index tree could not be serialized (git write-tree rc {rc}): "
            f"{err or 'no detail'}"
        )
    return tree


@dataclasses.dataclass
class ManagedReviewSubject:
    """The structured resolution-delta artifact every managed review consumer reads."""

    repo_dir: str
    m0_tree: str                 # "" when the tx recorded m0_missing_reason
    staged_tree: str             # S — final candidate tree
    m0_missing_reason: str
    pre_update_sha: str
    target_sha: str
    conflict_paths: Tuple[str, ...]   # tx.conflict_paths ∪ live unmerged inventory
    diff: str                    # delta body at the requested context width
    name_status: Tuple[Tuple[str, str], ...]
    # Disclosed counter: paths of the full candidate; None = the count itself
    # failed and renders as "n/a" (a fake 0 would claim an empty candidate).
    full_candidate_paths: Optional[int]
    resolution_paths: int        # disclosed counter: paths of the reviewed delta
    fallback_full_diff: bool     # True → M0 missing, diff is the FULL HEAD→S diff
    unified: int = 3
    # Which S this subject serializes — "gate" (the real index: the staged
    # candidate) or "advisory" (the live worktree snapshot). Prose that names
    # the candidate must stay surface-correct: on the advisory surface the
    # full candidate is the WORKTREE, not the staged index.
    surface: str = "gate"
    # Per-subject cache of re-rendered bodies keyed by width (C5 tail): the
    # -U0 fit rung re-renders per consumer, and both trees are pinned on this
    # subject, so a width's body is immutable for its lifetime. The subject
    # itself is ctx-memoized per attempt — the cache inherits that
    # invalidation. Excluded from comparison/repr: it is not identity.
    _render_cache: dict = dataclasses.field(default_factory=dict, repr=False, compare=False)

    def _candidate_noun(self) -> str:
        return "staged candidate" if self.surface != "advisory" else "worktree candidate"

    def counters_line(self) -> str:
        full = (
            "n/a (count unavailable)" if self.full_candidate_paths is None
            else str(self.full_candidate_paths)
        )
        if self.fallback_full_diff:
            # No M0 baseline → no resolution delta exists to count: claiming a
            # number here would present the full candidate as a reviewed delta.
            return (
                f"full candidate paths: {full}; "
                "reviewed resolution paths: n/a (M0 missing — full candidate "
                "under review)"
            )
        return (
            f"full candidate paths: {full}; "
            f"reviewed resolution paths: {self.resolution_paths}"
        )

    def touched_paths(self) -> List[str]:
        """Reviewed path set: resolution-delta paths ∪ conflict anchors."""
        paths = {path for _status, path in self.name_status}
        paths.update(self.conflict_paths)
        return sorted(paths)

    def header(self, body_rendered: bool = True) -> str:
        """The disclosure header. ``body_rendered=False`` is the SESSION variant
        of the M0-missing fallback, where NO diff body follows the header: the
        text must instruct retrieval instead of claiming a rendering below."""
        anchors = ", ".join(self.conflict_paths) or "(none)"
        if not self.fallback_full_diff:
            lead_tail = (
                f"diff = final candidate vs mechanical merge M0 {self.m0_tree[:12]}; "
                "the official base→target delta is already-released code and is "
                "not re-rendered."
            )
        elif body_rendered:
            # M0 missing WITH a body below: the claim must match what follows —
            # the FULL candidate is rendered, official delta included.
            lead_tail = (
                "M0 is unavailable, so the diff rendered below is the FULL "
                f"{self._candidate_noun()} vs the local pre-update HEAD — it "
                "INCLUDES the already-released official base→target delta."
            )
        else:
            lead_tail = (
                "M0 is unavailable, so the review subject is the FULL "
                f"{self._candidate_noun()} — it INCLUDES the already-released "
                "official base→target delta."
            )
        lines = [
            "## Managed-update resolution review subject",
            "",
            "This commit is a managed-update resolution: the merge of an "
            "already-released official target into the local line. "
            + lead_tail,
            "",
            f"- merge parents: local pre-update HEAD `{self.pre_update_sha[:12] or 'unknown'}` "
            f"+ official target `{self.target_sha[:12] or 'unknown'}`",
            f"- mechanical merge baseline M0 (tree): `{self.m0_tree or 'unavailable'}`",
            f"- final candidate tree S: `{self.staged_tree}`",
            f"- {self.counters_line()}",
            f"- conflict anchors ({len(self.conflict_paths)}): {anchors}",
        ]
        if not self.fallback_full_diff:
            # Accepted Δ2 residual, disclosure only: M0 is trusted as pinned.
            lines.append(
                "- M0 provenance: pinned once into the durable update tx at "
                "materialization — a forensic baseline that is NOT re-verified "
                "at review time."
            )
        if self.fallback_full_diff:
            if body_rendered:
                fallback_tail = (
                    f"the FULL {self._candidate_noun()} diff is rendered below "
                    "instead of the resolution delta — it includes the entire "
                    "already-released official delta."
                )
            else:
                fallback_tail = (
                    "no resolution delta exists to inline — retrieve the FULL "
                    "staged candidate diff yourself (`git diff --cached`); it "
                    "includes the entire already-released official delta."
                )
            lines += [
                "",
                "⚠️ M0 BASELINE UNAVAILABLE "
                f"({self.m0_missing_reason or 'no recorded reason'}): {fallback_tail}",
            ]
        if not self.fallback_full_diff and not self.diff.strip():
            lines += [
                "",
                "(the resolution delta is empty: the final candidate is byte-identical "
                "to the mechanical merge M0 — the resolver made no edits beyond it)",
            ]
        return "\n".join(lines)

    def render_prompt_diff(self, unified: Optional[int] = None) -> str:
        """Header + delta body; recomputes the body for a non-default width.

        The M0-missing fallback body (every width, both surfaces) diffs the
        PINNED subject tree S — ``git diff HEAD..S`` — never a fresh ``--cached``
        capture: on the advisory surface (S = worktree snapshot) a ``--cached``
        body would omit the unstaged changes the counters and name-status
        describe, and on the gate a second capture would weaken the binding to
        the pinned S. Header, name-status, counters and body all describe the
        same S."""
        width = self.unified if unified is None else int(unified)
        if width == self.unified:
            body = self.diff
        elif width in self._render_cache:
            body = self._render_cache[width]
        else:
            base = "HEAD" if self.fallback_full_diff else self.m0_tree
            body = _tree_delta_diff(self.repo_dir, base, self.staged_tree, width)
            self._render_cache[width] = body
        return f"{self.header()}\n\n{body}"


def managed_material(bodies: tuple) -> list:
    """Review-contract material (``commit_gate.commit_review_contract_fingerprint``): a managed-update resolution's
    disclosure header in these branches (a delta, an empty delta, M0 missing) on both surfaces' nouns, with a body
    rendered below it or not (``bodies``: what the delivery sends). Trees, counters and paths are data."""
    return [ManagedReviewSubject(
        repo_dir="⟨repo⟩", m0_tree="⟨m0⟩", staged_tree="⟨tree⟩", m0_missing_reason=reason, pre_update_sha="⟨head⟩",
        target_sha="⟨target⟩", conflict_paths=("⟨path⟩",), diff=diff, name_status=(("M", "⟨path⟩"),),
        full_candidate_paths=None, resolution_paths=1, fallback_full_diff=fallback, surface=surface,
    ).header(body_rendered=rendered)
        for fallback, reason, diff in ((False, "", "⟨diff⟩"), (False, "", ""), (True, "⟨why⟩", "⟨diff⟩"), (True, "", "⟨diff⟩"))
        for surface in ("gate", "advisory") for rendered in bodies]


def managed_review_subject(
    ctx: Any, repo_dir, surface: str = "gate"
) -> Optional[ManagedReviewSubject]:
    """Build the resolution-delta subject for the AUTHORIZED managed resolver.

    Returns ``None`` for every non-managed caller (including ``ctx=None``), so
    the non-managed review path stays byte-identical to today. The managed
    predicate is the protected registry authority — called, never reimplemented.
    Any git failure while building the managed artifact raises
    ``StagedDiffUnavailable`` (the same fail-closed channel as the staged
    capture): a review must not run authoritatively on a placeholder.

    ``surface`` selects the S definition (module docstring): ``"gate"`` (the
    default — triad, scope, the -U0 fit rung) serializes the REAL index, the
    exact tree the review-binding fingerprint pins and the commit writes, and
    records it on the ctx for the gate's binding assertion; ``"advisory"``
    (pre-review only) serializes the live worktree — advisory reviews
    work-in-progress by contract.
    """
    if ctx is None:
        return None
    try:
        from ouroboros.tools.registry import _authorized_managed_update_resolver

        authorized = _authorized_managed_update_resolver(ctx)
    except Exception:
        # An exception ESCAPING the predicate (programming/import error — its
        # internal evidence handling normally resolves to False + a typed
        # marker) must not silently downgrade a genuinely managed task to an
        # ordinary staged-diff review. Cheap existence probe (no parse): a
        # present managed-update tx marker says this repo APPEARS mid-update,
        # so fail loudly on the staged-capture channel; absent marker — log
        # loudly and stay non-managed (an ordinary commit must never be
        # blocked by a managed-code bug).
        log.warning("managed review subject: authority predicate failed", exc_info=True)
        marker_present = False
        try:
            from supervisor.update_merge import _update_tx_marker_path

            marker_present = _update_tx_marker_path().is_file()
        except Exception:
            marker_present = False
        if marker_present:
            raise StagedDiffUnavailable(
                "managed-update authority predicate crashed while a managed "
                "update tx marker is present — the review subject cannot be "
                "determined (not proven managed, not proven ordinary)"
            )
        return None
    if not authorized:
        # "Not the resolver" is only trustworthy when the authority EVIDENCE was
        # readable. The predicate marks an unreadable read on the ctx (typed
        # marker, cleared on every successful evaluation): reviewing then would
        # either present a managed candidate as an ordinary staged diff or an
        # ordinary diff under a possibly-active managed tx — fail loudly on the
        # same channel as the staged capture instead (mutative tools are blocked
        # closed in that state anyway, see _managed_update_code_tool_block).
        read_error = str(getattr(ctx, "_managed_authority_read_error", "") or "")
        if read_error:
            raise StagedDiffUnavailable(
                "managed-update authority evidence is unreadable — the review "
                "subject cannot be determined (not proven managed, not proven "
                f"ordinary): {read_error}"
            )
        return None

    # From here on the caller IS the authorized managed resolver: a failed or
    # empty tx read must NEVER silently degrade to the non-managed full staged
    # capture (official code would be reviewed as resolver work). It becomes
    # the LOUD M0-missing fallback subject instead.
    tx_error = ""
    try:
        from supervisor.update_merge import authorized_assisted_task

        tx = authorized_assisted_task(
            getattr(ctx, "task_id", ""), getattr(ctx, "task_metadata", None)
        )
    except Exception as exc:
        log.warning(
            "managed review subject: tx read failed for the authorized resolver",
            exc_info=True,
        )
        tx, tx_error = None, f"tx_unreadable: {exc!r}"
    if not tx:
        tx = {}
        tx_error = tx_error or (
            "tx_missing: the authorized resolver's update transaction "
            "could not be read"
        )

    if surface == "gate":
        staged_tree = _real_index_tree(repo_dir)
        # Defense-in-depth: the commit gate asserts (typed failure) that every
        # tree a gate subject carried equals the binding fingerprint's tree_sha
        # — the reviewed subject is provably the tree that commits.
        trees = getattr(ctx, "_last_review_subject_trees", None)
        if not isinstance(trees, set):
            trees = set()
            try:
                setattr(ctx, "_last_review_subject_trees", trees)
            except Exception:
                pass
        trees.add(staged_tree)
    else:
        from supervisor.update_candidate import worktree_snapshot_tree

        staged_tree, tree_error = worktree_snapshot_tree("HEAD", cwd=str(repo_dir))
        if not staged_tree:
            raise StagedDiffUnavailable(
                f"managed candidate tree S could not be serialized: {tree_error}"
            )
    m0_tree = "" if tx_error else str(tx.get("m0_tree") or "")
    m0_missing_reason = tx_error or str(tx.get("m0_missing_reason") or "")
    # Per-attempt memo (C5): the gate S serialization is cheap, but the M0→S
    # diff/name-status/counting below rebuild identically for every consumer
    # of one attempt (triad + each scope row + advisory). Key = the exact
    # subject identity; invalidated wherever the attempt resets
    # ``_last_review_subject_trees`` (and per advisory pre-review). A memo hit
    # returns the SAME built subject — no consumer-visible content changes.
    # The M0-MISSING fallback is deliberately NOT memoized: its identity
    # includes the volatile failure reason (tx_unreadable vs tx_missing vs a
    # recorded m0_missing_reason), which the tree-based key cannot see.
    memo_key = (str(repo_dir), m0_tree, staged_tree, surface, 3)
    memo = getattr(ctx, "_managed_review_subject_memo", None)
    if m0_tree and isinstance(memo, dict):
        cached = memo.get(memo_key)
        if cached is not None:
            return cached
    anchors = {str(p) for p in (tx.get("conflict_paths") or []) if str(p).strip()}
    live = _live_unmerged_paths(repo_dir)
    if live is not None:
        anchors.update(live)
    if m0_tree:
        diff = _tree_delta_diff(repo_dir, m0_tree, staged_tree, 3)
        name_status = _tree_delta_name_status(repo_dir, m0_tree, staged_tree)
        fallback = False
    else:
        # M0 missing: the review subject IS the full candidate. Body, path set
        # and counters are ALL rendered from the pinned subject tree S — never
        # a fresh `--cached` capture, which on the advisory surface (S =
        # worktree snapshot) would omit the unstaged changes the counters
        # describe and on the gate would weaken the binding to the pinned S.
        # The path set covers exactly what the diff and the commit contain —
        # never just the conflict anchors (which would narrow packs, touched
        # context and the syntax preflight while the diff shows everything).
        diff = _tree_delta_diff(repo_dir, "HEAD", staged_tree, 3)
        name_status = _tree_delta_name_status(repo_dir, "HEAD", staged_tree)
        fallback = True
    subject = ManagedReviewSubject(
        repo_dir=str(repo_dir),
        m0_tree=m0_tree,
        staged_tree=staged_tree,
        m0_missing_reason=m0_missing_reason,
        pre_update_sha=str(tx.get("pre_update_sha") or ""),
        target_sha=str(tx.get("target_sha") or ""),
        conflict_paths=tuple(sorted(anchors)),
        diff=diff,
        name_status=name_status,
        full_candidate_paths=_full_candidate_path_count(repo_dir, staged_tree),
        resolution_paths=len(name_status),
        fallback_full_diff=fallback,
        surface=surface,
    )
    if not m0_tree:
        return subject  # fallback subjects are never cached (see above)
    if not isinstance(memo, dict):
        memo = {}
        try:
            ctx._managed_review_subject_memo = memo
        except Exception:
            return subject  # a ctx that cannot carry the memo simply rebuilds
    memo[memo_key] = subject
    return subject


def capture_review_diff(ctx: Any, repo_dir, *, unified: int = 3) -> str:
    """The review diff exactly as the reviewer must see it, for EVERY consumer.

    Non-managed: byte-identical to ``capture_staged_diff``. The authorized
    managed resolver: the disclosed resolution-delta artifact (header + delta;
    the ``unified`` parameter mirrors the staged capture's ladder rungs).
    """
    subject = managed_review_subject(ctx, repo_dir)
    if subject is None:
        return _rbc.capture_staged_diff(pathlib.Path(repo_dir), unified=unified)
    return subject.render_prompt_diff(unified=unified)


_SESSION_SUBJECT_RETRIEVE = (
    "## Subject (session delivery)\n"
    "The review subject is the STAGED diff of the repository you are running "
    "in. Retrieve it yourself with whatever your tools allow: if you "
    "can run commands, `git diff --cached` (and `git diff --cached --name-only` "
    "for the file list); if command execution is withheld — a read-only session "
    "commonly withholds it — read the touched files directly and compare them against "
    "`.git`. Read the touched files as needed either way."
)


def _session_subject_section(subject: Optional[ManagedReviewSubject]) -> str:
    """The session task's Subject block: retrieval instructions for an ordinary
    commit, the INLINED authoritative artifact for a managed resolution. When
    the M0 baseline is missing the delta does not exist, so the session keeps
    retrieving itself — with the disclosure header prepended."""
    if subject is None:
        return _SESSION_SUBJECT_RETRIEVE
    if subject.fallback_full_diff:
        # No body follows in session delivery: the header must say "retrieve",
        # never "rendered below".
        return f"{subject.header(body_rendered=False)}\n\n{_SESSION_SUBJECT_RETRIEVE}"
    return (
        "## Subject (session delivery — inlined managed resolution delta)\n"
        "The inlined artifact below is the AUTHORITATIVE review subject for this "
        "managed-update resolution commit. Judge it as rendered; do NOT "
        "substitute your own `git diff --cached` — the staged diff is the whole "
        "two-parent merge candidate and re-renders already-released code. Read "
        "the touched files with your own tools as needed.\n\n"
        + subject.render_prompt_diff()
    )


def build_triad_session_task(*, goal_section: str, scope_section: str,
                             checklist_section: str, rebuttal_section: str,
                             review_history_section: str, dev_guide_text: str = "",
                             architecture_text: str = "",
                             governance_repo_dir: Optional[Any] = None,
                             governance: Optional[Any] = None,
                             subject: Optional[ManagedReviewSubject] = None,
                             layer: str = "body",
                             subject_root: Optional[Any] = None,
                             subject_section: Optional[str] = None) -> str:
    """The commit-triad task in SESSION delivery (5.2/5.3): the SAME preamble,
    calibration, checklist and goal/scope/history the api pack carries — but no
    assembled evidence. The subject is a pointer (the session takes the staged
    diff itself) — except for a managed resolution, whose authoritative delta
    artifact is inlined — unless the caller renders the subject slot itself
    (``subject_section``: the two-part brief inlines or pages the change there).
    Governance uses the same inline rules and navigation tiers as the other
    review deliveries. ``layer`` is the checklist layer
    (`review_body_fact.layer_for`): the core layer carries no Ouroboros
    constitution, handbook or book maps — the subject (``subject_root``) is
    not the body."""
    from ouroboros.context_layout import book_navigation, generate_doc_nav_map
    from ouroboros.reference_books import BOOK_ENTRYPOINTS, load_reference_book
    from ouroboros.tools.review_helpers import (
        CRITICAL_FINDING_CALIBRATION,
        anti_pattern_lock_guard,
        review_preamble,
    )

    body_layer = layer == "body"
    if governance is None and governance_repo_dir is not None:
        from ouroboros.tools.governance_context import governance_context

        governance = governance_context(
            governance_repo_dir, surface="triad", delivery="retrieving",
            checklist_section_text=checklist_section, layer=layer, subject_root=subject_root)
    # Historical callers without a repository can supply standalone book texts.
    # Live callers hand in the shared governance context, including tier 1.
    # The supplied texts are the COMPOSED books, so mapping them against the
    # entrypoint path would hand the session offsets into a file that holds a
    # membership list. With a governance root the map is built from the book and
    # addresses each physical chapter; without one (a synthetic or historical
    # input) the supplied text is mapped as the single source it is.
    nav_maps: list[str] = []
    for book_id, rel, title, text in (
        ("development", BOOK_ENTRYPOINTS["development"], "DEVELOPMENT.md", dev_guide_text),
        ("architecture", BOOK_ENTRYPOINTS["architecture"], "ARCHITECTURE.md", architecture_text),
    ):
        if governance is not None or not body_layer:  # the books are the body's
            break
        if not str(text or "").strip():
            continue
        if governance_repo_dir is not None:
            try:
                nav_maps.append(book_navigation(load_reference_book(governance_repo_dir, book_id)))
                continue
            except (OSError, ValueError):
                pass  # Fall back to the supplied text rather than drop the doc.
        nav_maps.append(generate_doc_nav_map(text, title=title, rel_path=rel))
    if governance is not None:
        governance_fallback = ""
    elif body_layer:
        governance_fallback = (
            "## Governance context (navigation maps)\n"
            "Read BIBLE.md and docs/DESIGN.md in full from the repository root. "
            "The maps below index "
            "the other governance docs by line range; the paths are relative to the "
            "repository root — read the sections you need with your own tools.")
    else:
        governance_fallback = (
            "## Governance context (core layer)\n"
            "The Change Review Checklist above is the whole rule set: this subject is "
            "not the Ouroboros body, so no constitution, handbook or architecture map "
            "of another project applies to it. The subject's own documents are "
            "evidence of what it promises — read them with your own tools.")
    return "\n\n".join(part for part in [
        review_preamble(layer),
        CRITICAL_FINDING_CALIBRATION,
        anti_pattern_lock_guard(layer),
        checklist_section,
        governance.stable_inline if governance is not None else "",
        governance.selected_inline if governance is not None else "",
        governance.navigation if governance is not None else "",
        goal_section,
        scope_section,
        rebuttal_section,
        review_history_section,
        _session_subject_section(subject) if subject_section is None else subject_section,
        governance_fallback,
        *nav_maps,
    ] if str(part or "").strip())


# ---------------------------------------------------------------------------
# The review subject as an object (§6 "Subject operation").
# ---------------------------------------------------------------------------

SUBJECT_KIND_INDEX, SUBJECT_KIND_WORKTREE, SUBJECT_KIND_RANGE = "index", "worktree", "base..head"
SUBJECT_KINDS = (SUBJECT_KIND_INDEX, SUBJECT_KIND_WORKTREE, SUBJECT_KIND_RANGE)
ROOT_KIND_SYSTEM, ROOT_KIND_WORKSPACE = "system_repo", "active_workspace"
ROOT_KINDS = (ROOT_KIND_SYSTEM, ROOT_KIND_WORKSPACE)
# Isolated checkouts live under the install's data root (never a foreign repo,
# never the process temp dir): ``state/review_checkouts/<token>/repo.noindex`` (``unindexed``: one made
# as ``repo`` keeps it), beside it the marker naming the task whose round it serves
# (``review_checking_prune`` retires what no review reads).
CHECKOUT_SUBDIR = "review_checkouts"
CHECKOUT_MARKER = "checkout.json"
# A gitlink stays visible where ``submodule.<name>.ignore=all`` would hide it from a plain diff (#5180).
_BINARY_PATCH_FLAGS = ("--binary", "--no-ext-diff", "--no-textconv", "--ignore-submodules=none")


@dataclasses.dataclass(frozen=True)
class ReviewSubjectSpec:
    """WHAT is reviewed, as the caller (gate, tool, script) states it.

    ``governance_root`` is ALWAYS the installed body's system repository whatever
    root the subject lives in; empty means the context's system repo and is
    filled by ``freeze_subject``. ``base``/``head`` are required for
    ``base..head`` and empty otherwise (the root's HEAD is the parent). ``layer``
    is the governance layer the rules module derives from ``body_fact``."""

    root_kind: str
    root: str
    kind: str
    base: str = ""
    head: str = ""
    governance_root: str = ""
    surface: str = "change"
    body_fact: str = "unknown"
    body_how: str = ""
    layer: str = "core"


@dataclasses.dataclass(frozen=True)
class FrozenSubject:
    """One frozen subject: the diff the reviewers read and the trees it binds.

    ``diff_text`` is the prompt rendering (hardened staged-diff capture or the
    managed resolution artifact); ``diff_sha`` identifies the binary patch
    ``parent_sha``→``tree_sha`` (for a system-repo ``index`` subject the digest
    the gate's binding pins). ``checkout`` is the isolated checkout the reviewers
    read, ``""`` meaning the live root; ``managed`` is the authorized resolver's
    artifact when the subject is one."""

    spec: ReviewSubjectSpec
    diff_text: str
    diff_sha: str
    tree_sha: str
    parent_sha: str
    checkout: str = ""
    name_status: Tuple[Tuple[str, str], ...] = ()
    patch: bytes = dataclasses.field(default=b"", repr=False, compare=False)
    managed: Optional[ManagedReviewSubject] = dataclasses.field(default=None, repr=False, compare=False)
    # An index/worktree read against an EXPLICIT base is an ordinary tree delta,
    # never the gate's subject (``is_gate_subject``).
    at_head: bool = True

    @functools.cached_property
    def review_words(self):
        """Parse this immutable subject once; each seat renders it to its own budget."""
        from ouroboros.review_words import words_for_diff

        return words_for_diff(self.review_root, self.diff_text)

    @property
    def review_root(self) -> str:
        """Where the reviewers READ: the isolated checkout, else the live root."""
        return self.checkout or self.spec.root

    @property
    def is_system_index(self) -> bool:
        """The installed body's own staged index — the commit gate's subject. The
        wave reads it through the gate's own capture (``managed_review_subject`` /
        ``capture_staged_diff`` on the reading root), byte-identical to today, so
        the gate's tree assertion and per-attempt memo see exactly what they did."""
        return self.spec.kind == SUBJECT_KIND_INDEX and self.spec.root_kind == ROOT_KIND_SYSTEM and self.at_head

    # Duck-typed twins of the managed subject's pinned-tree fields, so the
    # scope path helpers (``scope_required_sources``) read the FROZEN trees of
    # a worktree/base..head subject instead of the live index of its root.
    @property
    def staged_tree(self) -> str:
        return self.tree_sha

    @property
    def m0_tree(self) -> str:
        return self.parent_sha

    def render_prompt_diff(self, unified: int = 3) -> str:
        """Re-render THIS subject's pinned trees at another context width (the
        -U0 fit rung), never a fresh capture of whatever the root holds now. Only
        the gate's own subject keeps the gate's live capture of its reading root."""
        if self.managed is not None:
            return self.managed.render_prompt_diff(unified=unified)
        if self.is_system_index:
            return _rbc.capture_staged_diff(pathlib.Path(self.review_root), unified=unified)
        return _tree_delta_diff(self.spec.root, self.parent_sha, self.tree_sha, unified)

    def record_subject(self) -> Dict[str, Any]:
        """The review ledger record's ``subject`` block: the subject's identities and the
        root whose rules judged it (``governance_root``, the serving body)."""
        return {"root_kind": self.spec.root_kind, "root": self.spec.root, "kind": self.spec.kind,
                "base": self.parent_sha, "head": self.spec.head, "tree_sha": self.tree_sha,
                "diff_sha": self.diff_sha, "checkout": self.checkout, "governance_root": self.spec.governance_root}


def _rev_parse(root, rev: str) -> str:
    rc, raw, err = _git_bytes(root, ["rev-parse", "--verify", "-q", rev])
    sha = raw.decode("ascii", "replace").strip()
    if rc != 0 or not sha:
        raise ValueError(f"{rev!r} does not name an object in {root}: {err or 'no detail'}")
    return sha


def _patch(root, *refs: str) -> Tuple[bytes, str]:
    """The binary patch between two tree-ish (or ``--cached``) and its identity:
    sha256 of the patch bytes decoded as UTF-8, stripped."""
    rc, raw, err = _git_bytes(root, ["diff", *_BINARY_PATCH_FLAGS, *refs])
    if rc != 0:
        raise StagedDiffUnavailable(f"binary patch capture failed (rc {rc}): {err or 'no detail'}")
    return raw, hashlib.sha256(raw.decode("utf-8", "replace").strip().encode("utf-8")).hexdigest()


def staged_patch(root) -> Tuple[bytes, str]:
    """The staged binary patch and its identity: ONE capture behind both the commit
    gate's binding (``diff_sha256``) and a system ``index`` subject's ``diff_sha``,
    so one subject has one identity. Bytes, never locale text: a text-mode capture
    translates CRLF and decodes in the platform code page (cp1252 on Windows)."""
    return _patch(root, "--cached")


def _tree_parent(root, spec: ReviewSubjectSpec) -> Tuple[str, bool]:
    """``(parent_sha, at_head)`` of an ``index``/``worktree`` subject: the tree is
    read against ``spec.base`` when given (any commit), else against HEAD. Only a
    system index WITHOUT an explicit base is the gate's own subject (``at_head``):
    an explicit base, even one that resolves to HEAD, names an ordinary tree delta."""
    head_sha = _rev_parse(root, "HEAD^{commit}")
    base = str(spec.base or "").strip()
    return (_rev_parse(root, f"{base}^{{commit}}"), False) if base else (head_sha, True)


def is_gate_subject(spec: ReviewSubjectSpec) -> bool:
    """The ONE subject read on its live root through the gate's own capture: the
    system repository's staged index against HEAD, with no explicit base. Every
    other subject is materialized in ``isolated_checkout`` and read there."""
    return (spec.kind == SUBJECT_KIND_INDEX and spec.root_kind == ROOT_KIND_SYSTEM
            and not str(spec.base or "").strip())


def _resolve_range(root, base: str, head: str) -> Tuple[str, str]:
    """``(base_sha, head_sha)`` of a committed proposal whose base is an ancestor of
    its head — otherwise the diff would attribute the target's own progress to it."""
    if not str(base or "").strip() or not str(head or "").strip():
        raise ValueError("a base..head subject names both base and head")
    base_sha, head_sha = _rev_parse(root, f"{base}^{{commit}}"), _rev_parse(root, f"{head}^{{commit}}")
    rc, _raw, _err = _git_bytes(root, ["merge-base", "--is-ancestor", base_sha, head_sha])
    if rc != 0:
        raise ValueError(f"{base} ({base_sha[:12]}) is not an ancestor of {head} ({head_sha[:12]}); "
                         "rebase the proposal onto its target before review")
    return base_sha, head_sha


def _normalized_spec(ctx: Any, spec: ReviewSubjectSpec) -> ReviewSubjectSpec:
    if spec.kind not in SUBJECT_KINDS:
        raise ValueError(f"review subject kind {spec.kind!r} is not one of {SUBJECT_KINDS}")
    if spec.root_kind not in ROOT_KINDS:
        raise ValueError(f"review subject root_kind {spec.root_kind!r} is not one of {ROOT_KINDS}")
    if not str(spec.root or "").strip():
        raise ValueError("a review subject names its root")
    governance = str(spec.governance_root or "").strip()
    if not governance:
        # The installed body that is RUNNING (``review_substrate.review_repo_dirs_for``'s
        # rule): a bound body candidate is a subject, never its own authority.
        from ouroboros.body_candidate import serving_repo_dir_for

        governance = str(serving_repo_dir_for(ctx))
    # The governance root is resolved like the scope path's today; the subject
    # root stays as the caller spelled it (the gate's ``ctx.repo_dir``).
    return dataclasses.replace(spec, root=str(spec.root),
                               governance_root=str(pathlib.Path(governance).resolve(strict=False)))


def freeze_subject(ctx: Any, spec: ReviewSubjectSpec, *, checkout: str = "") -> FrozenSubject:
    """Pin the subject once: prompt diff, binary-patch identity, tree and parent.

    The gate's subject (``is_gate_subject``: the system repo's ``index`` against
    HEAD) goes through the gate's own path (the authorized resolver's
    ``managed_review_subject(surface="gate")``, else ``capture_staged_diff``), so
    the bytes equal today's commit gate. Every other ``index`` is the delta between
    its parent and the root's real index tree; ``worktree`` serializes the live
    tree through a private index (the advisory snapshot) and reads parent→snapshot.
    ``base..head`` is frozen only through ``isolated_checkout``: its reviewers read
    the head tree, never the live root."""
    spec = _normalized_spec(ctx, spec)
    if spec.kind == SUBJECT_KIND_RANGE and not checkout:
        raise ValueError("a base..head subject is frozen through isolated_checkout(): its reviewers "
                         "read the head tree in an isolated checkout, never the live root")
    return _frozen(ctx, spec, checkout)


def _frozen(ctx: Any, spec: ReviewSubjectSpec, checkout: str) -> FrozenSubject:
    """``freeze_subject`` over a normalized spec; ``isolated_checkout`` freezes here
    FIRST, since the checkout's path derives from the subject's identity."""
    root, managed, at_head = spec.root, None, True
    if spec.kind == SUBJECT_KIND_INDEX:
        parent_sha, at_head = _tree_parent(root, spec)
        if is_gate_subject(spec):
            managed = managed_review_subject(ctx, pathlib.Path(root), surface="gate")
            tree_sha = managed.staged_tree if managed is not None else _real_index_tree(root)
            diff_text = (managed.render_prompt_diff() if managed is not None
                         else _rbc.capture_staged_diff(pathlib.Path(root)))
            patch, diff_sha = staged_patch(root)
            name_status = (managed.name_status if managed is not None
                           else _tree_delta_name_status(root, parent_sha, tree_sha))
        else:
            tree_sha = _real_index_tree(root)
            diff_text = _tree_delta_diff(root, parent_sha, tree_sha, 3)
            patch, diff_sha = _patch(root, parent_sha, tree_sha)
            name_status = _tree_delta_name_status(root, parent_sha, tree_sha)
        spec = dataclasses.replace(spec, base=parent_sha)
    elif spec.kind == SUBJECT_KIND_WORKTREE:
        from supervisor.update_candidate import worktree_snapshot_tree

        tree_sha, tree_error = worktree_snapshot_tree("HEAD", cwd=root)
        if not tree_sha:
            raise StagedDiffUnavailable(f"live worktree could not be serialized: {tree_error}")
        parent_sha, at_head = _tree_parent(root, spec)
        spec = dataclasses.replace(spec, base=parent_sha)
        diff_text = _tree_delta_diff(root, parent_sha, tree_sha, 3)
        patch, diff_sha = _patch(root, parent_sha, tree_sha)
        name_status = _tree_delta_name_status(root, parent_sha, tree_sha)
    else:
        parent_sha, head_sha = _resolve_range(root, spec.base, spec.head)
        spec = dataclasses.replace(spec, base=parent_sha, head=head_sha)
        tree_sha = _rev_parse(root, f"{head_sha}^{{tree}}")
        diff_text = _tree_delta_diff(root, parent_sha, head_sha, 3)
        patch, diff_sha = _patch(root, parent_sha, head_sha)
        name_status = _tree_delta_name_status(root, parent_sha, head_sha)
    return FrozenSubject(spec=spec, diff_text=diff_text, diff_sha=diff_sha, tree_sha=tree_sha, parent_sha=parent_sha,
                         checkout=str(checkout or ""), name_status=tuple(name_status), patch=patch, managed=managed,
                         at_head=at_head)


class CheckoutPreparationUnconfirmed(StagedDiffUnavailable):
    """The isolated checkout was not prepared and what is at its path is kept as it is, unread: a preparation's
    end no wave confirmed, or a checkout Git would not unregister. No reviewer reads it; the message says what
    this process observed there."""


def _registration(root: str, checkout: pathlib.Path) -> str:
    """How Git in ``root`` lists ``checkout`` now (with its lock reason); ``unknown`` when the list is unreadable."""
    from ouroboros.worktree_removal import listed_worktree

    detail = ""

    def git(args, _timeout):
        nonlocal detail
        rc, out, detail = _git_bytes(root, args)
        return rc, os.fsdecode(out), detail

    state, _path, lock = listed_worktree(pathlib.Path(root), checkout, git=git)
    if state == "unknown":
        return f"unknown (worktree list failed: {detail or 'no detail'})"
    return f"registered, locked ({lock or 'no reason'})" if state == "registered" and lock != "" else state


def _left_facts(root: str, checkout: pathlib.Path) -> str:
    """What this process observed at a checkout it leaves as it is, each fact ``unknown`` when unread."""
    def seen(path: pathlib.Path) -> str:
        try:
            return "present" if os.path.lexists(path) else "absent"
        except (OSError, ValueError) as exc:
            return f"unknown ({type(exc).__name__})"
    git, registration = seen(checkout / ".git"), _registration(root, checkout)
    if seen(checkout.parent) == "absent":
        later = ("the retirement pass goes by folders and finds none here, so a registration stays until Git removes it: "
                 "the next wave of this round asks Git to, and a locked one waits for its holder to unlock it")
    elif git == "absent":
        later = ("the retirement pass keeps it while it has no .git, since Git then shows nothing that could prove its "
                 "writer ended" if _preparation_left(checkout.parent) else
                 "with no .git the retirement pass deletes only the folder, after the task ended and is not live; a "
                 "registration Git still lists stays")
    elif _materialization_left(checkout.parent):
        later = ("the retirement pass keeps it while its checkout.json records file materialization whose end no wave "
                 "confirmed, whatever Git lists now")
    elif registration.startswith("registered, locked"):
        later = ("the retirement pass never releases a lock: after the task ended and is not live it asks Git, which "
                 "refuses while the lock is there, so it stays until its holder unlocks it")
    else:
        later = "the retirement pass removes it only after the task ended and is not live, once Git unregisters it"
    return (f"kept as it is at {checkout} (folder {seen(checkout)}, .git {git}, "
            f"Git registration {registration}); no reviewer read it. While it is kept, this round's "
            "subject is not reviewed from a checkout in this task (a commit gate reads the live index synchronously "
            f"instead); {later}")


def _never_started(exc: BaseException) -> bool:
    """The exception itself proves no process started (``work_domain.WorkDomainRefused``). Any other, a plain
    ``OSError`` included, leaves the command's end unknown."""
    return getattr(exc, "process_not_started", None) is True


def _discard_checkout(root: str, checkout_root: pathlib.Path, checkout: pathlib.Path, *, task_id: str = "") -> str:
    """Remove this round's own copy: ``""`` once it is gone, else why it stays with its ``checkout.json``.

    The folder goes only after Git's ``worktree remove`` is known to have ended and Git lists no registration; a
    refused removal (a lock: never released here), one Git still lists or cannot list keeps everything. An end nobody
    confirmed keeps it whatever the list says then, and ``checkout.json`` records it as unfinished, so no wave reads a
    copy that may be half removed or starts a second removal over the first (``_preparation_left``)."""
    import json

    from ouroboros.utils import atomic_write_json, utc_now_iso

    why = ""
    try:
        removed = _git_run(root, ["worktree", "remove", "--force", str(checkout)])
        if removed.returncode != 0:
            why = (removed.stderr or b"").decode("utf-8", "replace").strip() or "no detail"
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        why = repr(exc)
        if not _never_started(exc):
            if checkout_root.is_dir():
                marker = {"task_id": str(task_id or ""), "created_at": utc_now_iso(), "schema_version": 1}
                with contextlib.suppress(OSError, ValueError, TypeError):
                    if (checkout_root / CHECKOUT_MARKER).exists():
                        marker = dict(json.loads((checkout_root / CHECKOUT_MARKER).read_text(encoding="utf-8")))
                    atomic_write_json(checkout_root / CHECKOUT_MARKER, {
                        **marker, "preparing": True, "removal_unconfirmed": utc_now_iso()})
            return f"worktree remove failed ({why}); its end is not confirmed"
    registration = _registration(root, checkout)
    if registration != "not listed":
        return f"worktree remove failed ({why or f'Git still answers {registration}'})"
    shutil.rmtree(checkout_root, ignore_errors=True)
    return "Git unregistered it, but its folder could not be deleted" if os.path.lexists(checkout_root) else ""


def _preparation_left(checkout_root: pathlib.Path) -> str:
    """Why the folder at ``checkout_root`` is no checkout a recorded preparation finished, else ``""``: its
    ``checkout.json`` still says ``preparing`` (written before ``worktree add``, cleared once the tree matched, and
    written again by a removal whose end is not confirmed), or is there and cannot be read. A folder without one (a
    checkout made before the marker, or a preparation stopped before writing it, which starts no Git) is judged by
    its tree and Git's registration instead."""
    import json

    try:
        marker = json.loads((checkout_root / CHECKOUT_MARKER).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return ""
    except (OSError, ValueError) as exc:
        return f"its checkout.json is unreadable ({type(exc).__name__})"
    if not isinstance(marker, dict):
        return "its checkout.json is unreadable"
    if marker.get("removal_unconfirmed"):
        return f"its checkout.json records a removal at {marker['removal_unconfirmed']} whose end no wave confirmed"
    if marker.get("preparing"):
        return (f"its checkout.json records a preparation begun at {marker.get('created_at') or 'an unrecorded time'} "
                "whose end no wave confirmed")
    return ""


def _materialization_left(checkout_root: pathlib.Path) -> str:
    """Why the checkout's file-writing phase (``worktree add`` and, split from it, ``reset``) has no confirmed end,
    else ``""``. Unlike ``preparing``, this clears once those writers returned: a later interrupted ``apply`` leaves
    ``preparing`` but no ``materializing``, so retirement may still end the copy through Git once its task is over."""
    import json

    try:
        marker = json.loads((checkout_root / CHECKOUT_MARKER).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return ""
    except (OSError, ValueError):
        return "its checkout.json is unreadable"
    if not isinstance(marker, dict):
        return "its checkout.json is unreadable"
    if marker.get("materializing"):
        return "its checkout.json records file materialization whose end no wave confirmed"
    return ""


@contextlib.contextmanager
def isolated_checkout(ctx: Any, spec: ReviewSubjectSpec, *,
                      retain: Optional[Callable[[], Mapping[str, Any]]] = None,
                      token: Optional[Callable[[FrozenSubject], str]] = None) -> Iterator[FrozenSubject]:
    """A detached worktree at the subject's parent with its patch applied to the
    index, under the install's data root (``state/review_checkouts/<token>/repo.noindex``);
    the yielded subject reads there, so edits in the primary worktree during the
    run cannot change what the reviewers see. The checkout's ``write-tree`` must
    equal the frozen ``tree_sha`` or the subject is refused.

    ``token(frozen)`` names the checkout from the frozen subject's identity (the
    operation's ``checkout_token``: one path per task and round), else the name is random.
    A checkout already at that path with the frozen tree — one an earlier wave's
    open custody retained — is read as it is, never rebuilt; any other content
    there is replaced.

    Removed on exit (``_discard_checkout``) unless ``retain()`` names open custody then (a reviewer seat
    whose answer is still owed, an open preflight run): a checkout a paid worker
    may still read is kept for reconciliation, and the caller records the fact.
    An unreadable custody answer is disclosed as unknown and keeps the checkout, and
    so does a wave that fails while reading a checkout an earlier wave retained:
    its custody was never established, so the earlier owner's claim stands. A kept
    or crash-left checkout carries ``checkout.json`` (its task), by which the custody
    pass retires it after observing released custody (``review_checking_prune``).

    Reuse and retirement share no per-token lock. A rejoin beginning after the
    retirement custody check can lose a checkout it just reused; published custody
    guards and rebuilding after completed retirement do not close this race.

    A preparation whose end is not confirmed may still have a Git process writing
    there: one of its Git steps (``worktree add``, ``git apply``, ``write-tree``) timed
    out or raised without proof that it never started, its work-domain group was not
    confirmed ended, or the preparation was interrupted. ``checkout.json`` says ``preparing``
    from before ``worktree add`` until the tree matched, so such a folder and its
    registration stay as they are, and a later wave at that path (or a restore) neither
    reads, removes nor rebuilds it while that marker, or a marker it cannot read, is
    there; it raises ``CheckoutPreparationUnconfirmed`` with what it observed. A folder
    without a marker is judged as a finished one: read in place at the frozen tree, else
    replaced, and so is a registration Git keeps for a folder removed outside it. A
    replacement Git will not unregister (a ``worktree lock``) or whose registration it
    cannot read raises the same. A confirmed refusal (a step that returned an error or
    provably never started, another tree) removes what it made where it is refused, a
    restore's included, so the same call can prepare again; what Git will not unregister
    then stays ``preparing`` with both reasons. A finished checkout whose removal on exit
    Git refuses stays as it was, for a rerun or the retirement pass; one whose removal has
    no confirmed end is left like an unfinished preparation. What the retirement pass does
    with a left one is ``_left_facts``'s answer (``review_checking_prune``).
    """
    from ouroboros.tool_access_paths import canonical_data_root

    spec = _normalized_spec(ctx, spec)
    identity = _frozen(ctx, spec, "")
    name = str(token(identity) if token is not None else uuid.uuid4().hex[:12])
    checkout_root = canonical_data_root(ctx) / "state" / CHECKOUT_SUBDIR / name
    checkout = unindexed(checkout_root, "repo")
    frozen = dataclasses.replace(identity, checkout=str(checkout))
    prepared = reused = failed = False
    unconfirmed = ""
    try:
        reused = _retained_checkout_at(checkout, frozen.tree_sha)
        if not reused:
            try:
                _materialize_checkout(spec.root, checkout_root, checkout, frozen,
                                      task_id=str(getattr(ctx, "task_id", "") or ""))
            except CheckoutPreparationUnconfirmed as exc:
                unconfirmed = str(exc)
                raise
            except StagedDiffUnavailable:
                raise  # a confirmed refusal, which removed what it made
            except BaseException as exc:
                unconfirmed = f"the preparation was interrupted ({type(exc).__name__}) before its end was confirmed"
                raise
        prepared = True
        yield frozen
    except BaseException:
        failed = True
        raise
    finally:
        held = ({"preparation_unconfirmed": unconfirmed} if unconfirmed
                else checkout_retention(retain) if prepared else {})
        if not held and failed and reused:
            held = {"custody_undetermined": "the wave failed before it settled its own custody"}
        if held:
            log.warning("review checkout %s retained: custody unresolved (%s)", checkout, ", ".join(sorted(held)))
        elif prepared and (kept := _discard_checkout(spec.root, checkout_root, checkout,
                                                     task_id=str(getattr(ctx, "task_id", "") or ""))):
            log.warning("review checkout %s kept with its checkout.json: %s", checkout, kept)


def round_checkout_repo(ctx: Any, retry_key: str, task_id: str) -> pathlib.Path:
    """Where ``isolated_checkout`` keeps the checkout of this task's round, retained or not."""
    from ouroboros.tool_access_paths import canonical_data_root

    return unindexed(canonical_data_root(ctx) / "state" / CHECKOUT_SUBDIR / checkout_token(retry_key, task_id=task_id), "repo")


def round_checkout_ready(ctx: Any, retry_key: str, task_id: str) -> bool:
    """This round's checkout is there and no preparation was left unfinished at it (``_preparation_left``): a
    finished one, or one made before ``checkout.json``. A left preparation was never a reviewer's source (its wave
    read the live index), and a marker that cannot be read leaves that unknown, so neither isolates the round."""
    checkout = round_checkout_repo(ctx, retry_key, task_id)
    return checkout.is_dir() and not _preparation_left(checkout.parent)


@contextlib.contextmanager
def gate_reading_checkout(ctx: Any, *, retry_key: str, receptive: bool,
                          retain: Callable[[], Mapping[str, Any]]) -> Iterator[Optional[FrozenSubject]]:
    """The commit gate's subject frozen in this round's isolated checkout when its author
    may leave the wave (``review_pause.receptive_author``): every retrieving seat, native
    and read-only included, then reads immutable bytes through the gate's own capture.
    A rejoin reads the checkout its wave retained (``round_checkout_ready``), receptive or
    not, so the attempt keys stay exact; otherwise ``None`` keeps the live gate read of a
    synchronous author, beside a left preparation too, which stays as it is.
    A setup failure raises before any seat reads; the caller discloses it."""
    task_id = str(getattr(ctx, "task_id", "") or "")
    token = checkout_token(retry_key, task_id=task_id)
    if not receptive and not round_checkout_ready(ctx, retry_key, task_id):
        yield None
        return
    spec = ReviewSubjectSpec(root_kind=ROOT_KIND_SYSTEM, root=str(ctx.repo_dir), kind=SUBJECT_KIND_INDEX, layer="body")
    with isolated_checkout(ctx, spec, retain=retain, token=lambda _identity: token) as frozen:
        yield frozen


def _retained_checkout_at(checkout: pathlib.Path, tree_sha: str) -> bool:
    """A checkout at this path whose index IS the frozen tree: what an earlier wave
    of the same round left for its open custody, and what its rerun reads. A preparation
    whose end no wave confirmed is never one, whatever its index says now."""
    if not checkout.is_dir() or _preparation_left(checkout.parent):
        return False
    try:
        return _real_index_tree(checkout) == tree_sha
    except Exception:
        return False


def _materialize_checkout(root: str, checkout_root: pathlib.Path, checkout: pathlib.Path,
                          frozen: FrozenSubject, *, task_id: str = "") -> None:
    """Make the frozen subject's checkout at its path; the shared body of ``isolated_checkout`` and a restore, whose
    docstring says what each refusal leaves."""
    from ouroboros import work_domain
    from ouroboros.utils import atomic_write_json, utc_now_iso

    def refused(reason: str, *, made: bool = True) -> StagedDiffUnavailable:
        """The answer to a known end: this preparation's own folder is removed, or kept with why it could not be.
        ``made=False``: no Git started, so the marker and the empty folder just made go, but only while no worktree
        folder is there and Git lists no registration; otherwise both stay, still ``preparing``, with why."""
        if not made:
            try:
                os.lstat(checkout)
                folder = "present"
            except FileNotFoundError:
                folder = "absent"
            except OSError as exc:
                folder = f"unknown ({type(exc).__name__})"
            if folder == "absent" and (registration := _registration(root, checkout)) == "not listed":
                with contextlib.suppress(OSError):
                    (checkout_root / CHECKOUT_MARKER).unlink(missing_ok=True)
                    checkout_root.rmdir()
                return StagedDiffUnavailable(reason)
            seen = f"Git answers {registration}" if folder == "absent" else f"the worktree folder is {folder}"
            return CheckoutPreparationUnconfirmed(
                f"{reason}; its preparation is kept because {seen}; " + _left_facts(root, checkout))
        if kept := _discard_checkout(root, checkout_root, checkout, task_id=task_id):
            return CheckoutPreparationUnconfirmed(f"{reason}; {kept}; " + _left_facts(root, checkout))
        return StagedDiffUnavailable(reason)

    def step(failure: str, run: Callable[[], subprocess.CompletedProcess], *, first: bool = False) -> bytes:
        try:
            ended = run()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            if _never_started(exc):
                raise refused(f"{failure}: {exc!r}", made=not first) from exc
            raise CheckoutPreparationUnconfirmed(  # a Git child may still write there
                f"{failure}: {exc!r}; its end is not confirmed, so it is " + _left_facts(root, checkout)) from exc
        if ended.returncode != 0:
            with contextlib.suppress(OSError):  # its writer returned: a refused removal must not keep ``materializing``
                atomic_write_json(checkout_root / CHECKOUT_MARKER, {**marker, "preparing": True})
            raise refused(f"{failure}: " + ((ended.stderr or b"").decode("utf-8", "replace").strip() or "no detail"))
        return ended.stdout or b""

    present = checkout_root.exists()
    if present and (left := _preparation_left(checkout_root)):  # its writer may still run: nothing is removed or read
        raise CheckoutPreparationUnconfirmed(
            f"isolated checkout was not prepared: an earlier preparation at this path is left because {left}; "
            + _left_facts(root, checkout))
    # Stale content under the round's name, or a registration Git keeps for a folder removed outside it (which
    # ``worktree add`` refuses): replaced, never read, once Git confirms the registration gone.
    if (present or _registration(root, checkout).startswith("registered")) and (
            kept := _discard_checkout(root, checkout_root, checkout, task_id=task_id)):
        raise CheckoutPreparationUnconfirmed(
            f"isolated checkout could not be replaced: {kept}; " + _left_facts(root, checkout))
    marker = {"task_id": str(task_id or ""), "created_at": utc_now_iso(), "schema_version": 1}
    try:  # first, so a crash below leaves the owner and the unfinished preparation a later wave and retirement read
        checkout_root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(checkout_root / CHECKOUT_MARKER, {**marker, "preparing": True, "materializing": True})
    except OSError as exc:
        raise refused(f"isolated checkout could not be created: checkout.json not written ({exc!r})", made=False) from exc
    # Git locks a new worktree ``initializing`` while ``add`` runs and a killed add leaves that lock for good (#5070):
    # register without files, then write them unlocked. Across work domains one add still does both, so the
    # repository's filters never run on the other side.
    split = work_domain.is_work(root) == work_domain.is_work(checkout)
    step("isolated checkout could not be created", lambda: _git_run(
        root, ["worktree", "add", "--detach", *(["--no-checkout"] if split else []), str(checkout), frozen.parent_sha]),
        first=True)
    if split:
        step("isolated checkout files could not be written",
             lambda: _git_run(checkout, ["reset", "--hard", "--quiet", "--no-recurse-submodules"]))
    try:  # the file-writing writers returned; a later apply may still leave ``preparing`` without ``materializing``
        atomic_write_json(checkout_root / CHECKOUT_MARKER, {**marker, "preparing": True})
    except OSError as exc:
        raise refused(f"isolated checkout could not record materialization end ({exc!r})") from exc
    if frozen.patch.strip():
        # Capture and apply stay byte-paired (bytes in, bytes out): a text
        # round trip could normalize line endings the patch describes.
        step("patch did not apply to the isolated checkout", lambda: subprocess.run(
            ["git", "apply", "--index", "--whitespace=nowarn", "--binary"], cwd=str(checkout),
            input=frozen.patch, capture_output=True, timeout=300))
    applied_tree = step("isolated checkout tree could not be written",
                        lambda: _git_run(checkout, ["write-tree"])).decode("ascii", "replace").strip()
    if applied_tree != frozen.tree_sha:
        raise refused(f"isolated checkout tree {applied_tree[:12]} is not the frozen subject tree {frozen.tree_sha[:12]}")
    try:  # the preparation ended with the frozen tree: from here a rerun may read or replace it
        atomic_write_json(checkout_root / CHECKOUT_MARKER, marker)
    except OSError as exc:
        raise refused(f"isolated checkout could not be marked prepared ({exc!r})") from exc


_DRIVE_POINTER = r"\.review-drive/([A-Za-z0-9_.-]+)/([0-9a-f]{64})\.txt"
_FRAME_POINTER = r"\.review-drive/([A-Za-z0-9_.-]+)/frames/([0-9a-f]{64})\.([a-z0-9]+)"  # an author's frame (``review_frames``)


def readonly_scope_root(body: Dict[str, Any]) -> str:
    """The project root a read-only seat's original START read, existing or released, else ``""``: a writable seat
    checks in its own held copy, never replaced by a pristine one. Whether it is an isolated review checkout whose
    subject the record can put back is ``released_subject``'s question."""
    scope = body.get("scope") or {}
    if str(body.get("access") or "readonly") in {"workspace_write", "full"} or scope.get("kind") != "project":
        return ""
    return str(scope.get("root") or "")


def require_live_index_reader(subject: Dict[str, Any], body: Dict[str, Any]) -> None:
    """A live read-only index fallback can send only while its recorded Git subject still matches.

    Check the START's actual scope, not today's candidate or whether another checkout exists. Git checks
    the base, staged tree and tracked working files; it does not freeze the folder. No claim about
    ignored/untracked files or edits made externally after this check. Raises ValueError on drift or a gap.
    """
    read = readonly_scope_root(body)
    if not read or subject.get("kind") != SUBJECT_KIND_INDEX:
        return  # writable checking copies and non-index subjects keep their own custody
    root, base, tree = (str(subject.get(key) or "") for key in ("root", "base", "tree_sha"))
    try:
        if not (pathlib.Path(root).is_absolute() and pathlib.Path(read).is_absolute()):
            raise ValueError("the original index reader's root is not recorded")
        if pathlib.Path(root).resolve() != pathlib.Path(read).resolve():
            return  # the reader of a review checkout uses released_subject and the recorded restore mapping
        args = ["--no-optional-locks", "diff", "--quiet", "--no-ext-diff", "--no-textconv", "--ignore-submodules=none"]
        if not (base and tree and _rev_parse(read, "HEAD^{commit}") == base
                and _git_bytes(read, [*args, "--cached", tree, "--"])[0] == 0):
            raise ValueError("the live repository's base or staged tree no longer matches this review")
        status, _, error = _git_bytes(read, [*args, "--"])
        if status:
            raise ValueError(error or "the live repository's tracked working files differ from the reviewed index")
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"the recorded live reader cannot be continued now ({exc}); read the saved review "
                         "or review the current files as a new subject") from exc


def _source_ref(data_root: Any, task_id: str, digest: str, recorded: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """The exact store ref of one ``.review-drive/<task>/<sha>.txt`` view: the turn page the invocation recorded
    (``turn_sources``), else the content-addressed source of that task named by its digest (a brief page or evidence
    file whose ref no record keeps, loose or packed), verified by size and sha256. ``{}`` when no longer held."""
    import pathlib

    from ouroboros.artifacts import read_actor_source_bytes, task_artifact_dir_path
    from ouroboros.evidence_packs import _task_handles

    named = recorded.get(digest)
    base = task_artifact_dir_path(data_root, task_id, create=False)
    found = [(str(named["path"]), named.get("size"))] if named and named.get("path") else []
    found += [(path.relative_to(base).as_posix(), path.stat().st_size)
              for path in (base / "source_handles").glob(f"*/*-{digest}.*") if path.is_file()]
    try:
        found += [(str(member.get("path") or ""), member.get("size")) for _pack, member in _task_handles(
            pathlib.Path(data_root), task_id) if pathlib.PurePosixPath(str(member.get("path") or "")).stem.endswith(f"-{digest}")]
    except Exception:  # an unreadable pack index proves no absence; the names above still answer
        pass
    for path, size in found:
        ref = {"kind": "task_source", "root": "artifact_store", "path": path, "size": size, "sha256": digest}
        try:
            read_actor_source_bytes(data_root, task_id, ref)
        except (OSError, ValueError, TypeError):
            continue
        return ref
    return {}


def released_subject(data_root: Any, record: Dict[str, Any], root: str, invocation: Dict[str, Any],
                     owner: str) -> Dict[str, Any]:
    """What a released read-only checkout held, from records only, never today's index or worktree (#2796): the
    subject its review record names (recorded parent and tree; their patch must give the recorded diff) and the exact
    ref of every ``.review-drive`` view the seat's original request names, transitively (a paged turn names the paged
    brief, which names the paged diff and evidence). An author's frame is optional: mapped from its frozen store copy
    while that copy is held, left out otherwise. The mapping rides the successor's START row
    (``review_continuation.RESTORE_KEY``), so every send of it, a crash replay included, restores from these refs alone
    (``restore_released_subject``).
    ``owner``: the task deciding the continuation. Raises ``ValueError``."""
    import json
    import pathlib
    import re

    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.task_results import validate_task_id
    subject, checkout = record.get("subject") or {}, pathlib.Path(root)
    repo, parent, tree = (str(subject.get(key) or "") for key in ("root", "base", "tree_sha"))
    home = (pathlib.Path(data_root) / "state" / CHECKOUT_SUBDIR).resolve(strict=False)
    if not (repo and parent and tree) or checkout.parent.parent.resolve(strict=False) != home or (
            subject.get("checkout") and str(subject["checkout"]) != root):
        raise ValueError("its review record does not name the checkout this seat read")
    try:
        _patch_bytes, diff_sha = _patch(repo, parent, tree)
    except Exception as exc:
        raise ValueError(f"the reviewed parent and tree are not readable in {repo} ({exc})") from exc
    if subject.get("diff_sha") and diff_sha != subject["diff_sha"]:
        raise ValueError("the recorded parent and tree no longer give the reviewed diff")
    turns = ((invocation.get("work_order_source_request") or {}).get("turn_sources") or {}).values()
    recorded = {str(ref.get("sha256") or ""): ref for ref in turns if isinstance(ref, dict)}
    sources: Dict[str, Dict[str, Any]] = {}
    pending = [json.dumps(invocation.get("request") or {}, ensure_ascii=False)]
    while pending:
        text = pending.pop()
        for task, digest in re.findall(_DRIVE_POINTER, text):
            relative = f".review-drive/{task}/{digest}.txt"
            if relative not in sources:
                ref = _source_ref(data_root, validate_task_id(task), digest, recorded)
                if not ref:
                    raise ValueError(f"the retained source {relative} its request names is no longer held")
                sources[relative] = {**ref, "task_id": task}
                pending.append(read_actor_source_bytes(data_root, task, ref).decode("utf-8", "replace"))
        for task, digest, extension in re.findall(_FRAME_POINTER, text):
            # A frame is optional: mapped while its frozen copy is held and readable, left out otherwise (its seat
            # says "not seen"), so words that only look like a frame's path refuse nothing.
            try:
                ref = _source_ref(data_root, validate_task_id(task), digest, recorded)
            except (OSError, ValueError):
                ref = {}
            if ref:
                sources[f".review-drive/{task}/frames/{digest}.{extension}"] = {**ref, "task_id": task}
    return {"root": root, "owner_task": str(owner or record.get("task_id") or ""),
            "subject": {"root": repo, "base": parent, "tree_sha": tree, "diff_sha": diff_sha},
            "sources": [{"relative": relative, **ref} for relative, ref in sorted(sources.items())]}


def restore_released_subject(data_root: Any, mapping: Dict[str, Any]) -> bool:
    """Put back at ``mapping["root"]`` exactly what it recorded (``released_subject``): the frozen subject through the
    isolated checkout's own materialization (``write-tree`` equals the recorded tree), then every recorded view, read
    by its exact ref (an author's frame whose frozen copy cannot be read now is left out: it is optional). Under
    ``task_custody_lock`` of the checkout's current marker owner and of the deciding task, the locks the checkout
    pass's removal takes (``owner_keep.gate``), and with a marker naming the deciding task, so a pass that already
    judged the old checkout re-reads that marker under its gate and keeps it
    (``review_checking_prune._remove_unless_kept``). Every call takes those locks and rewrites that marker (``used_at``),
    an intact checkout included: a pass that judged it before this send re-reads a changed marker and keeps it; an intact
    tree another seat reads is never rebuilt. Returns whether it put back a tree or a view; raises ``ValueError``."""
    import contextlib
    import json
    import re

    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.task_custody import task_custody_lock
    from ouroboros.utils import atomic_write_json, utc_now_iso, write_bytes_atomic

    checkout, subject = pathlib.Path(str(mapping.get("root") or "")), mapping.get("subject") or {}
    owner, views = str(mapping.get("owner_task") or ""), list(mapping.get("sources") or [])

    def marked() -> str:
        try:
            return str(json.loads((checkout.parent / CHECKOUT_MARKER).read_text(encoding="utf-8")).get("task_id") or "")
        except (OSError, ValueError, AttributeError):
            return ""

    def intact() -> bool:
        return _retained_checkout_at(checkout, str(subject.get("tree_sha") or "")) and all(
            (checkout / view["relative"]).is_file() and hashlib.sha256((checkout / view["relative"]).read_bytes()).hexdigest()
            == view["sha256"] for view in views)
    wrote = False
    try:
        with contextlib.ExitStack() as held:
            for task in sorted({marked(), owner} - {""}):
                if not held.enter_context(task_custody_lock(data_root, task, timeout_sec=30.0)):
                    raise ValueError(f"task {task}'s custody lock stayed busy (a checkout pass may be removing it)")
            if intact():  # the tree another seat may read stays; re-owned and marked used under the locks
                atomic_write_json(checkout.parent / CHECKOUT_MARKER, {"task_id": owner, "created_at": utc_now_iso(),
                                                                       "used_at": utc_now_iso(), "schema_version": 1})
                return False
            if not _retained_checkout_at(checkout, str(subject["tree_sha"])):
                patch, diff_sha = _patch(str(subject["root"]), str(subject["base"]), str(subject["tree_sha"]))
                if diff_sha != subject.get("diff_sha"):
                    raise ValueError("the recorded parent and tree no longer give the reviewed diff")
                frozen = FrozenSubject(spec=ReviewSubjectSpec(root_kind="", root=str(subject["root"]), kind=""), diff_text="",
                                       diff_sha=diff_sha, tree_sha=str(subject["tree_sha"]), parent_sha=str(subject["base"]),
                                       checkout=str(checkout), patch=patch)
                _materialize_checkout(frozen.spec.root, checkout.parent, checkout, frozen, task_id=owner)
            else:  # the tree is there, a view is not: the marker is re-owned as above
                atomic_write_json(checkout.parent / CHECKOUT_MARKER, {"task_id": owner, "created_at": utc_now_iso(),
                                                                       "used_at": utc_now_iso(), "schema_version": 1})
            for view in views:
                try:
                    target, raw = checkout / view["relative"], read_actor_source_bytes(data_root, view["task_id"], view)
                except (OSError, ValueError):
                    if re.fullmatch(_FRAME_POINTER, view["relative"]):
                        continue  # a frame whose frozen copy cannot be read now is left out, never the subject's refusal
                    raise
                if not target.is_file() or target.read_bytes() != raw:
                    write_bytes_atomic(target, raw)
            wrote = True
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"the reviewed checkout could not be materialized again ({type(exc).__name__}: {exc})") from exc
    return wrote


def checkout_token(retry_key: str, *, task_id: str = "") -> str:
    """The isolated checkout's name for one task's custody of one round (identity c,
    ``review_retry_key``, and the task that keys attempt rows): the same round of the
    same subject on the same task materializes at the same path, so a rerun's
    ``session_root`` — part of the custody attempt key and of every operation's
    recovery binding — is the path of the operation it rejoins. Another task's wave of
    the same round has its own path, so its cleanup never removes this one."""
    key = f"{task_id}\x00{retry_key or ''}" if task_id else str(retry_key or "")
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def checkout_retention(retain: Optional[Callable[[], Mapping[str, Any]]]) -> Dict[str, Any]:
    """The custody facts that keep an isolated checkout alive, ``{}`` when none.
    A ``retain`` that cannot answer is not permission to destroy the checkout."""
    if retain is None:
        return {}
    try:
        return dict(retain() or {})
    except Exception as exc:
        log.warning("review checkout custody is unreadable; retaining", exc_info=True)
        return {"custody_unreadable": f"{type(exc).__name__}: {exc}"}


def assigned_seats(triad_seat_ids: Any, scope_seat_ids: Any) -> Tuple[Tuple[str, str], ...]:
    """The planned composition in the form the reuse identity hashes: one
    ``(seat_id, part)`` row per seat, triad seats answering ``change``, scope
    seats ``coupling`` — the same rows a settled record's ``rows[]`` yield."""
    return tuple([(str(s), "change") for s in triad_seat_ids] + [(str(s), "coupling") for s in scope_seat_ids])


def review_round_sha(frozen: FrozenSubject, *, rebuttal_sha: str = "", questions: Sequence[str] = (),
                     goal: str = "", scope: str = "", since_review: str = "", frames: str = "") -> str:
    """Identity (b), the LOGICAL round of one subject: what the author asked of the
    reviewers this time — the rebuttal (its sha), the author questions, the semantic
    brief (goal, scope), the earlier review named for comparison (``since_review``), the
    author's frames (``frames``: their manifest digest, ``review_frames``) — and the
    resolved revisions the record names (parent and head: two commits with one
    tree are two rounds). It enters identity (a), so a changed brief never reuses an old
    answer, and identity (c), so a new round is a new physical operation while a retry
    of the SAME round rejoins the old one. Host observations never enter it."""
    from ouroboros.review_ledger import round_sha_of

    return round_sha_of(rebuttal_sha=rebuttal_sha, questions=questions, goal=goal, scope=scope,
                        base=frozen.parent_sha, head=frozen.spec.head, since_review=since_review, frames=frames)


def review_reuse_key(frozen: FrozenSubject, *, layer: str, assigned: Any, enforcement: str,
                     contract_fp: str, round_sha: str = "") -> str:
    """Identity (a): the settled-record reuse key of one subject under one checklist
    layer, one composition and one contract, in one logical round (``round_sha``,
    identity b): a new rebuttal, question, goal, scope or revision pair makes a NEW
    key — one more paid review of the same bytes; the identical request reuses. An
    edited governance text is never a new key (``review_ledger.reuse_key_digest``)."""
    from ouroboros.review_ledger import reuse_key_digest

    return reuse_key_digest(surface=frozen.spec.surface, kind=frozen.spec.kind, root=frozen.spec.root,
                            diff_sha=frozen.diff_sha, tree_sha=frozen.tree_sha, layer=layer,
                            assigned=assigned, enforcement=enforcement, contract_fp=contract_fp,
                            round_sha=round_sha)


def reuse_or_none(drive_root: Any, key: str, *, questions: Sequence[str] = ()) -> Optional[Dict[str, Any]]:
    """The settled, dispatched record this reuse key already has — returned instead
    of a wave (``reused=True``, $0) — or ``None`` when the wave must run. The record
    must have been asked exactly these author ``questions``: a new question is not
    answered by an old record, and an old question is not dropped by a new one."""
    from ouroboros.review_ledger import find_reusable

    lookup: Dict[str, Any] = {}
    record = find_reusable(drive_root, key, lookup=lookup)
    if record is None:
        return None
    asked = [str(item) for item in ((record.get("brief") or {}).get("author_questions") or [])]
    if asked != [str(item) for item in questions]:
        return None
    return {"reused": True, "record_id": str(record.get("record_id") or ""), "record": record, "usd": 0.0,
            "lookup": lookup}


def review_retry_key(frozen: FrozenSubject, *, round_sha: str = "") -> str:
    """Identity (c): the custody retry key of one physical review of one subject in
    one logical round, stable across a crash or timeout so a rejoin never pays
    twice — and distinct per round, so a new rebuttal or question is a new
    operation and never replays the previous round's answers out of custody."""
    from ouroboros.review_state import make_repo_key

    root_key = make_repo_key(pathlib.Path(frozen.spec.root))
    key = f"review:{root_key}:{frozen.spec.kind}:{frozen.diff_sha}:{frozen.spec.surface}"
    return f"{key}:{round_sha[:16]}" if round_sha else key
