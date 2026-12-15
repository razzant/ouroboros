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
import json
import logging
import os
import pathlib
import subprocess
import uuid
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from ouroboros.tools import review_binary_context as _rbc
from ouroboros.tools.review_binary_context import StagedDiffUnavailable
from ouroboros.tools.review_checkout import (
    CHECKOUT_MARKER,
    CheckoutPreparationUnconfirmed,
    _checkout_domain,
    _checkout_marker,
    _discard_checkout,
    _linked_checkout,
    _materialize_checkout,
    _preparation_left,
    _preparation_reason,
    _presence,
    _retained_checkout_proof,
    _write_marker,
    checkout_path,
)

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


def _git_run(repo_dir, args: List[str], *, timeout=300) -> subprocess.CompletedProcess:
    """Git in ``repo_dir`` without GIT_DIFF_OPTS, through the work domain when the folder is its; raises as it does."""
    from ouroboros import work_domain
    from ouroboros.git_observation import host_git_env
    env = host_git_env({k: v for k, v in os.environ.items() if k != "GIT_DIFF_OPTS"})
    return work_domain.run(["git", *args], cwd=str(repo_dir),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, env=env)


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


def _decode_diff(raw: bytes, *, staged: bool = False) -> str:
    """Strict-then-disclosed decoding, exactly like ``capture_staged_diff``."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        rendered = raw.decode("utf-8", "backslashreplace")
        return (
            f"{rendered}\n\n*({'staged ' if staged else ''}diff contained non-UTF-8 bytes; they are "
            "rendered above as backslash escapes)*\n"
        )


def _tree_delta_diff(repo_dir, m0_tree: str, staged_tree: str, unified: int, paths: Sequence[str] = (),
                     *, staged: bool = False) -> str:
    """The hardened resolution delta between the two pinned trees (``paths``: only those)."""
    rc, raw, err = _git_bytes(repo_dir, [
        "diff", *_HARDENED_DIFF_FLAGS, f"--unified={int(unified)}",
        m0_tree, staged_tree, *(("--", *paths) if paths else ()),
    ])
    if rc != 0:
        raise StagedDiffUnavailable(
            f"resolution delta capture failed (rc {rc}): {err or 'no detail'}"
        )
    return _decode_diff(raw, staged=staged)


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


def tree_delta_changes(repo_dir, m0_tree: str, staged_tree: str) -> Tuple[Tuple[str, str, str], ...]:
    """Name-status of the pinned delta, including both names of moves and copies."""
    rc, raw, err = _git_bytes(repo_dir, ["diff", "--name-status", "-z", "--ignore-submodules=none", m0_tree, staged_tree])
    if rc != 0:
        raise StagedDiffUnavailable(f"resolution delta name-status failed (rc {rc}): {err or 'no detail'}")
    return name_status_rows(raw)


def _tree_delta_name_status(repo_dir, m0_tree: str, staged_tree: str) -> Tuple[Tuple[str, str], ...]:
    """Review names of a pinned delta: the destination only for a rename or copy."""
    return tuple((status, path) for status, path, _source in tree_delta_changes(repo_dir, m0_tree, staged_tree))


def subject_changes(repo_dir) -> Tuple[Tuple[str, str, str], ...]:
    """The staged index against HEAD as NUL-decoded ``(status, path, source path)`` rows, the synchronous gate's
    path set (a display-quoted UTF-8 name would not open in its touched-file pack). ``()`` when Git cannot answer."""
    rc, raw, _err = _git_bytes(repo_dir, ["diff", "--name-status", "-z", "--ignore-submodules=none", "--cached", "HEAD"])
    return name_status_rows(raw) if rc == 0 else ()


def _full_candidate_path_count(repo_dir, staged_tree: str, head: str = "HEAD") -> Optional[int]:
    """Paths the full candidate changes vs the local pre-update HEAD (the count a
    whole-tree review would have had to cover). ``None`` when git itself failed:
    a failed count must render as "n/a", never masquerade as a real 0."""
    rc, raw, _err = _git_bytes(
        repo_dir, ["diff", "--name-only", "-z", "--ignore-submodules=none", head, staged_tree]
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
    fallback_base: str = ""       # local HEAD pinned when M0 is unavailable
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
            base = self.m0_tree or self.fallback_base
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
    ctx: Any, repo_dir, surface: str = "gate", *, head: str = "", tree: str = ""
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
        staged_tree = tree or _real_index_tree(repo_dir)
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
    try:
        head = head or _rev_parse(repo_dir, "HEAD^{commit}")
    except ValueError as exc:
        raise StagedDiffUnavailable(f"could not pin the managed review's local parent: {exc}") from exc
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
    memo_key = (str(repo_dir), head, m0_tree, staged_tree, surface, 3)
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
        diff = _tree_delta_diff(repo_dir, head, staged_tree, 3)
        name_status = _tree_delta_name_status(repo_dir, head, staged_tree)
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
        full_candidate_paths=_full_candidate_path_count(repo_dir, staged_tree, head),
        resolution_paths=len(name_status),
        fallback_full_diff=fallback,
        fallback_base=head if fallback else "",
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
# as ``repo`` keeps it), beside it the marker naming the task whose round it serves (``review_checkout`` owns
# that marker, the materialization and the removal; ``review_checking_prune`` retires what no review reads).
CHECKOUT_SUBDIR = "review_checkouts"
# A gitlink stays visible where ``submodule.<name>.ignore=all`` would hide it from a plain diff (#5180).
_BINARY_PATCH_FLAGS = ("--binary", "--no-ext-diff", "--no-textconv", "--ignore-submodules=none")
_GATE_PATCH_FLAGS = ("--full-index", "--src-prefix=a/", "--dst-prefix=b/", "--no-color")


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
    bound_gate: bool = False  # this capture verified the commit call's pre-fingerprint
    path_sources: Tuple[Tuple[str, str], ...] = ()  # destination → source, beside the ordinary packet's names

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
        """The installed body's staged index against HEAD, the gate's own subject."""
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
        """Render another context width from these same pinned trees."""
        if self.managed is not None:
            return self.managed.render_prompt_diff(unified=unified)
        return _tree_delta_diff(self.spec.root, self.parent_sha, self.tree_sha, unified, staged=self.is_system_index)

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


class StagedReviewBindingMismatch(StagedDiffUnavailable):
    """No delivery can claim to review the commit gate's bound material."""


def _patch(root, *refs: str, expected_sha: str = "", gate: bool = False) -> Tuple[bytes, str]:
    """New gate patches bind full object IDs and one prefix pair. A historical
    restore may verify its exact legacy representation; a changed or unknown
    rendering is not permission to restore different bytes."""
    rc, raw, err = _git_bytes(root, ["diff", *_BINARY_PATCH_FLAGS, *(_GATE_PATCH_FLAGS if gate else ()), *refs])
    if rc != 0:
        raise StagedDiffUnavailable(f"binary patch capture failed (rc {rc}): {err or 'no detail'}")
    digest = hashlib.sha256(raw.decode("utf-8", "replace").strip().encode("utf-8")).hexdigest()
    if expected_sha and expected_sha != digest:
        if not gate:  # retained legacy ranges keep their representation; newly bound gates use the canonical one
            return _patch(root, *refs, expected_sha=expected_sha, gate=True)
        raise StagedReviewBindingMismatch("the recorded parent and tree no longer give the reviewed diff")
    return raw, digest


def staged_patch(root) -> Tuple[bytes, str]:
    """The staged binary patch and its identity: ONE capture behind both the commit
    gate's binding (``diff_sha256``) and a system ``index`` subject's ``diff_sha``,
    so one subject has one identity. Bytes, never locale text: a text-mode capture
    translates CRLF and decodes in the platform code page (cp1252 on Windows)."""
    return _patch(root, "--cached", gate=True)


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


def freeze_subject(ctx: Any, spec: ReviewSubjectSpec, *, checkout: str = "",
                   staged_binding: Optional[Mapping[str, Any]] = None) -> FrozenSubject:
    """Pin the subject once: prompt diff, binary-patch identity, tree and parent.

    The gate's subject (``is_gate_subject``: the system repo's ``index`` against
    HEAD) binds the same staged bytes; an authorized resolver's displayed diff
    instead uses ``managed_review_subject(surface="gate")``. Every index delta uses
    pinned trees; ``worktree`` serializes the live
    tree through a private index (the advisory snapshot) and reads parent→snapshot.
    ``base..head`` is frozen only through ``isolated_checkout``: its reviewers read
    the head tree, never the live root."""
    spec = _normalized_spec(ctx, spec)
    if spec.kind == SUBJECT_KIND_RANGE and not checkout:
        raise ValueError("a base..head subject is frozen through isolated_checkout(): its reviewers "
                         "read the head tree in an isolated checkout, never the live root")
    return _frozen(ctx, spec, checkout, staged_binding)


def _frozen(ctx: Any, spec: ReviewSubjectSpec, checkout: str,
            staged_binding: Optional[Mapping[str, Any]] = None) -> FrozenSubject:
    """``freeze_subject`` over a normalized spec; ``isolated_checkout`` freezes here
    FIRST, since the checkout's path derives from the subject's identity."""
    if staged_binding is not None and not is_gate_subject(spec):
        raise ValueError("a commit binding belongs to the system index against HEAD")
    root, managed, at_head = spec.root, None, True
    if spec.kind == SUBJECT_KIND_INDEX:
        parent_sha, at_head = _tree_parent(root, spec)
        tree_sha = _real_index_tree(root)
        if staged_binding is not None and (parent_sha, tree_sha) != (
                staged_binding["parents"][0], staged_binding["tree_sha"]):
            raise StagedReviewBindingMismatch(
                f"observed tree {tree_sha[:12]} on {parent_sha[:12]} instead of the bound candidate")
        gate = is_gate_subject(spec)
        patch, diff_sha = _patch(root, parent_sha, tree_sha, gate=gate,
                                 expected_sha=staged_binding["diff_sha256"] if staged_binding is not None else "")
        if gate:
            managed = managed_review_subject(ctx, pathlib.Path(root), surface="gate", head=parent_sha, tree=tree_sha)
        diff_text = (managed.render_prompt_diff() if managed is not None else
                     _tree_delta_diff(root, parent_sha, tree_sha, 3, staged=gate))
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
    else:
        parent_sha, head_sha = _resolve_range(root, spec.base, spec.head)
        spec = dataclasses.replace(spec, base=parent_sha, head=head_sha)
        tree_sha = _rev_parse(root, f"{head_sha}^{{tree}}")
        diff_text = _tree_delta_diff(root, parent_sha, head_sha, 3)
        patch, diff_sha = _patch(root, parent_sha, head_sha)
    changes = tree_delta_changes(root, parent_sha, tree_sha) if managed is None else ()
    name_status = managed.name_status if managed is not None else tuple((s, p) for s, p, _ in changes)
    return FrozenSubject(spec=spec, diff_text=diff_text, diff_sha=diff_sha, tree_sha=tree_sha, parent_sha=parent_sha,
                         checkout=str(checkout or ""), name_status=name_status, patch=patch, managed=managed,
                         at_head=at_head, bound_gate=staged_binding is not None,
                         path_sources=tuple((path, source) for _, path, source in changes if source))


@contextlib.contextmanager
def isolated_checkout(ctx: Any, spec: ReviewSubjectSpec, *,
                      retain: Optional[Callable[[], Mapping[str, Any]]] = None,
                      token: Optional[Callable[[FrozenSubject], str]] = None,
                      staged_binding: Optional[Mapping[str, Any]] = None,
                      retained_checkout: Optional[pathlib.Path] = None,
                      frozen_subject: Optional[FrozenSubject] = None) -> Iterator[Optional[FrozenSubject]]:
    """Detach at the parent, populate from the pinned tree, and verify its index before yielding.

    ``token(frozen)`` is the round's name (else random). A matching finished copy can be reused, including
    a markerless legacy copy. An unavailable marker or unconfirmed writer keeps its folder and registration;
    confirmed refusals remove only what they own, leaving another holder's lock and the failure visible.
    Remove on exit only if ``retain`` found no open or unknown custody; an interrupted reuse keeps its old claim.
    A collector names its recorded root and binding: no source is rebuilt and no unproved copy is removed.
    A caller that froze its subject for lookup supplies those same bytes for preparation.
    The retirement pass reads those same holds. Reuse and retirement still share no per-token lock.
    """
    from ouroboros.review_wave import producers_reading
    from ouroboros.tool_access_paths import canonical_data_root

    spec = _normalized_spec(ctx, spec)
    frozen = None
    if retained_checkout is not None:
        checkout, checkout_root = retained_checkout, retained_checkout.parent
    else:
        identity = frozen_subject if frozen_subject is not None else _frozen(ctx, spec, "", staged_binding)
        name = str(token(identity) if token is not None else uuid.uuid4().hex[:12])
        checkout_root = canonical_data_root(ctx) / "state" / CHECKOUT_SUBDIR / name
        checkout = checkout_path(checkout_root)
        frozen = dataclasses.replace(identity, checkout=str(checkout))
    prepared = reused = failed = False
    unconfirmed = ""
    try:
        task = str(getattr(ctx, "task_id", "") or "")
        if retained_checkout is not None:
            binding = staged_binding or {}
            with contextlib.suppress(OSError, ValueError, RuntimeError):  # a gap lets collection proceed, not removal
                marker = _checkout_marker(checkout_root) or {}
                prepared = reused = (not marker or marker.get("task_id") == task) and bool(_retained_checkout_proof(
                    checkout, {"root": spec.root, "tree_sha": binding.get("tree_sha") or "",
                               "base": (binding.get("parents") or [""])[0]}, marker))
            yield None
            return
        try:
            _checkout_domain(spec.root, checkout)
        except ValueError as exc:
            raise CheckoutPreparationUnconfirmed(f"isolated checkout domain unavailable: {exc}") from exc
        try:
            reused = bool(_retained_checkout_proof(checkout, {"root": spec.root, "base": frozen.parent_sha,
                          "tree_sha": frozen.tree_sha}, _checkout_marker(checkout_root) or {}))
        except (OSError, ValueError, RuntimeError) as exc:
            if staged_binding is not None and not _preparation_left(checkout_root) and _linked_checkout(checkout):
                raise CheckoutPreparationUnconfirmed(f"the retained review checkout cannot be read: {exc}") from exc
            if producers_reading(task, str(checkout)):
                raise CheckoutPreparationUnconfirmed("a review still reads this checkout; it was not replaced") from exc
        if not reused:
            try:
                _materialize_checkout(spec.root, checkout_root, checkout, frozen, task_id=task)
            except StagedDiffUnavailable as exc:
                if isinstance(exc, CheckoutPreparationUnconfirmed):
                    unconfirmed = str(exc)
                raise  # a confirmed refusal has already removed what it made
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

    return checkout_path(canonical_data_root(ctx) / "state" / CHECKOUT_SUBDIR / checkout_token(retry_key, task_id=task_id))


def round_checkout_ready(ctx: Any, retry_key: str, task_id: str) -> bool:
    """This round's checkout is there and no preparation was left unfinished at it (``_preparation_left``): a
    finished one, or one made before ``checkout.json``. A left preparation was never a reviewer's source (its wave
    read the live index), and a marker that cannot be read leaves that unknown, so neither isolates the round."""
    checkout = round_checkout_repo(ctx, retry_key, task_id)
    with contextlib.suppress(OSError, ValueError):
        _checkout_domain(str(ctx.repo_dir), checkout)
        return not _preparation_left(checkout.parent) and _linked_checkout(checkout)
    return False


@contextlib.contextmanager
def gate_reading_checkout(ctx: Any, *, retry_key: str, receptive: bool,
                          retain: Callable[[], Mapping[str, Any]],
                          staged_binding: Optional[Mapping[str, Any]] = None,
                          retained_checkout: Optional[pathlib.Path] = None) -> Iterator[Optional[FrozenSubject]]:
    """The commit gate's subject frozen in this round's isolated checkout when its author
    may leave the wave (``review_pause.receptive_author``): every retrieving seat, native
    and read-only included, then reads immutable bytes through the gate's own capture.
    A paid rejoin may release its exact retained root, but its seats get only the recorded assignment.
    Without a ready or requested isolated copy, ``None`` leaves the fresh gate synchronous.
    A setup failure raises before any seat reads; the caller discloses it."""
    task_id = str(getattr(ctx, "task_id", "") or "")
    token = checkout_token(retry_key, task_id=task_id)
    if retained_checkout is None and not receptive and not round_checkout_ready(ctx, retry_key, task_id):
        yield None
        return
    spec = ReviewSubjectSpec(root_kind=ROOT_KIND_SYSTEM, root=str(ctx.repo_dir), kind=SUBJECT_KIND_INDEX, layer="body")
    with isolated_checkout(ctx, spec, retain=retain, token=lambda _identity: token,
                           staged_binding=staged_binding, retained_checkout=retained_checkout) as frozen:
        yield frozen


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
    from ouroboros.work_domain import settle

    read = readonly_scope_root(body)
    if not read or subject.get("kind") != SUBJECT_KIND_INDEX:
        return  # writable checking copies and non-index subjects keep their own custody
    root, base, tree = (str(subject.get(key) or "") for key in ("root", "base", "tree_sha"))
    try:
        if not (pathlib.Path(root).is_absolute() and pathlib.Path(read).is_absolute()):
            raise ValueError("the original index reader's root is not recorded")
        if settle(root, identical=True) != settle(read, identical=True):
            raise ValueError("the recorded live reader does not name the reviewed repository")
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


def is_wave_checkout(data_root: Any, root: str) -> bool:
    """A recorded root in the wave-checkout layout, even if Git removed its folder. Not a seat area or view."""
    from ouroboros.unindexed import SUFFIX
    from ouroboros.work_domain import settle

    checkout = pathlib.Path(root)
    return (checkout.name in {"repo", "repo" + SUFFIX}
            and settle(checkout.parent.parent) == settle(pathlib.Path(data_root) / "state" / CHECKOUT_SUBDIR))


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


def _require_checkout_replacement(data_root, checkout, marker, record):
    """An absent copy needs no reader to be evicted. A damaged existing copy needs positive replacement authority."""
    from ouroboros.owner_keep import is_kept
    from ouroboros.review_continuation import checkout_reader_before_handoff
    from ouroboros.review_ledger import seat_open
    from ouroboros.review_wave import producers_reading

    owner = str(marker.get("task_id") or "")
    if owner and is_kept(data_root, owner):
        raise ValueError(f"the reviewed checkout belongs to kept task {owner}")
    if _presence(checkout) == "absent":
        return  # _materialize_checkout still checks the exact registration and its writer
    if not owner or not record or (record.get("subject") or {}).get("checkout") != str(checkout) or not record.get("rows"):
        raise ValueError("the damaged checkout's ownership and readers could not be verified")
    preparing = set()
    for row in record["rows"]:
        if seat_open(row) or row.get("late_result_pending") or row.get("operation_state") == "custody_lost":
            proof = checkout_reader_before_handoff(data_root, record, row, str(checkout))
            if not proof:
                raise ValueError("a recorded review reader may still hold this checkout")
            if proof == "unsent":  # a carried operation may already have registered as a local preparer
                preparing.add(row["operation_id"])
    for task in {owner, str(record.get("task_id") or "")} - {""}:
        local = producers_reading(task, str(checkout)).get("producers_reading") or []
        if set(local) - preparing:
            raise ValueError("a live review reader still holds this checkout")


def _continuation_checkout_marker(checkout_root: pathlib.Path) -> Optional[dict]:
    try:
        return _checkout_marker(checkout_root)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"the reviewed checkout could not be materialized again: its checkout.json is unreadable ({exc})"
        ) from exc


def released_subject(data_root: Any, record: Dict[str, Any], root: str, invocation: Dict[str, Any],
                     owner: str) -> Dict[str, Any]:
    """What a read-only checkout held, never today's live index or worktree (#2796): the
    recorded parent and tree, with either the exact diff or positive proof of the retained historical index, and the exact
    ref of every ``.review-drive`` view the seat's original request names, transitively (a paged turn names the paged
    brief, which names the paged diff and evidence). An author's frame is optional: mapped from its frozen store copy
    while that copy is held, left out otherwise. The mapping rides the successor's START row
    (``review_continuation.RESTORE_KEY``), so every send of it, a crash replay included, restores from these refs alone
    (``restore_released_subject``).
    ``owner``: the task deciding the continuation. Raises ``ValueError``."""
    import re

    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.task_results import validate_task_id
    subject = record.get("subject") or {}
    repo, parent, tree = (str(subject.get(key) or "") for key in ("root", "base", "tree_sha"))
    request = invocation.get("request") or {}
    if not (repo and parent and tree) or not is_wave_checkout(data_root, root) or (
            subject.get("checkout") and str(subject["checkout"]) != root) or readonly_scope_root(request) != root:
        raise ValueError("its review record does not name the checkout this seat read")
    checkout = pathlib.Path(root)
    _checkout_domain(repo, checkout)
    marker = _continuation_checkout_marker(checkout.parent) or {}
    if left := _preparation_reason(checkout.parent, marker, settled_owner=str(marker.get("task_id") or "")):
        raise ValueError(left)
    diff_sha = str(subject.get("diff_sha") or "")
    proof = []
    try:
        _patch_bytes, diff_sha = _patch(repo, parent, tree, expected_sha=diff_sha)
    except StagedReviewBindingMismatch as exc:
        if ((subject.get("root_kind"), subject.get("kind"), subject.get("checkout")) != (ROOT_KIND_SYSTEM, SUBJECT_KIND_INDEX, root)
                or not record.get("task_id") or invocation.get("task_id") != record["task_id"]
                or record.get("surface") != "commit_gate" and (record.get("fingerprints") or {}).get("binding") != diff_sha):
            raise ValueError(str(exc)) from exc
        # Old staged diffs depended on Git's c/i prefixes and abbreviation. The original invocation and ledger
        # agree on the reading root; re-use only the observed checkout, never a new rendering or live files.
        proof = _retained_checkout_proof(checkout, subject, marker)
    except Exception as exc:
        raise ValueError(f"the reviewed parent and tree are not readable in {repo} ({exc})") from exc
    else:
        try:
            _retained_checkout_proof(checkout, subject, marker)
        except (OSError, ValueError, RuntimeError):
            _require_checkout_replacement(data_root, checkout, marker, record)
    turns = ((invocation.get("work_order_source_request") or {}).get("turn_sources") or {}).values()
    recorded = {str(ref.get("sha256") or ""): ref for ref in turns if isinstance(ref, dict)}
    sources: Dict[str, Dict[str, Any]] = {}
    pending = [json.dumps(request, ensure_ascii=False)]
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
    return {"root": root, "owner_task": str(owner or record.get("task_id") or ""), "record_id": record.get("record_id"),
            "subject": {"root": repo, "base": parent, "tree_sha": tree, "diff_sha": diff_sha},
            **({"retained_index": proof} if proof else {}),
            "sources": [{"relative": relative, **ref} for relative, ref in sorted(sources.items())]}


def restore_released_subject(data_root: Any, mapping: Dict[str, Any], *, record_task: str = "",
                             handoff: Optional[Callable[[], None]] = None,
                             hold: Optional[contextlib.ExitStack] = None) -> bool:
    """Put back at ``mapping["root"]`` exactly what it recorded (``released_subject``): the frozen subject through the
    isolated checkout's own materialization (``write-tree`` equals the recorded tree), then every recorded view, read
    by its exact ref (an author's frame whose frozen copy cannot be read now is left out: it is optional). Under
    ``task_custody_lock`` of the checkout's current marker owner and of the deciding task, the locks the checkout
    pass's removal takes (``owner_keep.gate``), and with a marker naming the deciding task, so a pass that already
    judged the old checkout re-reads that marker under its gate and keeps it
    (``review_checking_prune._remove_unless_kept``). Every call takes those locks and rewrites that marker (``used_at``),
    an intact checkout included: a pass that judged it before this send re-reads a changed marker and keeps it; an intact
    tree another seat reads is never rebuilt. The original review's task also serializes successors when the marker
    is absent. A caller can transfer the held locks to its local launch admission (``hold``), so no peer can judge
    it unsent between restoration and handoff. Neither lock owner waits on transport. Returns whether it put back
    a tree or a view; raises ``ValueError``."""
    import re

    from ouroboros import work_domain
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.owner_keep import is_kept
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.review_ledger import load_record
    from ouroboros.task_custody import task_custody_lock
    from ouroboros.utils import utc_now_iso, write_bytes_atomic

    checkout, subject = pathlib.Path(str(mapping.get("root") or "")), mapping.get("subject") or {}
    owner, views = str(mapping.get("owner_task") or ""), list(mapping.get("sources") or [])

    def reowned() -> None:
        _write_marker(checkout.parent / CHECKOUT_MARKER,
                      {**(judged or {}), "task_id": owner, "used_at": utc_now_iso(), "schema_version": 1})

    def read_view(path: pathlib.Path) -> bytes | None:
        try:
            return work_domain.read_bytes(path, strict=True) if work else path.read_bytes()
        except FileNotFoundError:
            return None

    wrote = False
    try:
        work = _checkout_domain(str(subject.get("root") or ""), checkout)
        with contextlib.ExitStack() as held:
            judged = _continuation_checkout_marker(checkout.parent)
            previous = str((judged or {}).get("task_id") or "")
            owners = {previous, owner, record_task} - {""}
            for task in sorted(owners):
                if not held.enter_context(task_custody_lock(data_root, task, timeout_sec=30.0)):
                    raise ValueError(f"task {task}'s custody lock stayed busy (a checkout pass may be removing it)")
            current = _continuation_checkout_marker(checkout.parent)
            current_owner = str((current or {}).get("task_id") or "")
            changed = current != judged
            if changed and current is not None and current_owner not in owners:
                raise ValueError("the reviewed checkout changed before its custody could be acquired")
            judged = current
            if left := _preparation_reason(checkout.parent, current or {}, settled_owner=current_owner):
                raise ValueError(f"the reviewed checkout could not be materialized again: {left}")
            try:
                proof = _retained_checkout_proof(checkout, subject, current or {})
            except (OSError, ValueError, RuntimeError):
                if "retained_index" in mapping:
                    raise  # the original diff cannot be reproduced; this exact registered copy is indispensable
                proof = []
            if "retained_index" in mapping and proof != mapping["retained_index"]:
                raise ValueError("the retained index checkout changed since its continuation start was bound")
            kept = bool(current_owner and current_owner != owner and is_kept(data_root, current_owner))
            if proof and all((raw := read_view(checkout / view["relative"])) is not None and
                                hashlib.sha256(raw).hexdigest() == view["sha256"] for view in views):
                if not kept:  # a successor may read an intact kept checkout without taking it away from its owner
                    reowned()
            else:
                if kept:
                    raise ValueError(f"the reviewed checkout belongs to kept task {current_owner}")
                if not proof:
                    if changed and _presence(checkout) != "absent":
                        raise ValueError("the reviewed checkout changed before its custody could be acquired")
                    record = load_record(data_root, mapping["record_id"]) if mapping.get("record_id") else None
                    _require_checkout_replacement(data_root, checkout, current or {}, record)
                    patch, diff_sha = _patch(str(subject["root"]), str(subject["base"]), str(subject["tree_sha"]),
                                             expected_sha=subject.get("diff_sha", ""))
                    if diff_sha != subject.get("diff_sha"):
                        raise ValueError("the recorded parent and tree no longer give the reviewed diff")
                    frozen = FrozenSubject(spec=ReviewSubjectSpec(root_kind="", root=str(subject["root"]), kind=""),
                                           diff_text="", diff_sha=diff_sha, tree_sha=str(subject["tree_sha"]),
                                           parent_sha=str(subject["base"]), checkout=str(checkout), patch=patch)
                    _materialize_checkout(frozen.spec.root, checkout.parent, checkout, frozen, task_id=owner, prior_owner=current_owner)
                else:  # the tree is there, a view is not: the marker is re-owned as above
                    reowned()
                for view in views:
                    try:
                        target, raw = checkout / view["relative"], read_actor_source_bytes(data_root, view["task_id"], view)
                    except (OSError, ValueError):
                        if re.fullmatch(_FRAME_POINTER, view["relative"]):
                            continue  # a frame whose frozen copy cannot be read now is left out, never the subject's refusal
                        raise
                    if read_view(target) != raw:
                        if work:
                            work_domain.write_file(target, raw)
                        else:
                            write_bytes_atomic(target, raw)
                wrote = True
            if handoff is not None:
                handoff()
            if hold is not None:
                hold.enter_context(held.pop_all())
    except (ValueError, ReviewRouteUnavailable):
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


def same_index_subject(frozen: FrozenSubject, subject: Mapping[str, Any]) -> bool:
    """Git's spelling of a diff can change while its exact parent and index do not."""
    return tuple(subject.get(k) or "" for k in ("root_kind", "kind", "base", "head", "tree_sha")) == (
        frozen.spec.root_kind, frozen.spec.kind, frozen.parent_sha, frozen.spec.head, frozen.tree_sha)


def legacy_index_reuse(frozen: Any, reuse_key_of: Callable):
    """Use only the saved diff digest of this same system index to test an old reuse key."""
    if not getattr(frozen, "is_system_index", False):
        return None

    def key_of(row):
        subject = row.get("subject") or {}
        diff = str(subject.get("diff_sha") or "")
        if (row.get("surface") == frozen.spec.surface and diff and diff != frozen.diff_sha
                and same_index_subject(frozen, subject)):
            return reuse_key_of(dataclasses.replace(frozen, diff_sha=diff))
        return ""

    return key_of


def reuse_or_none(drive_root: Any, key: str, *, questions: Sequence[str] = (), legacy_key=None,
                  owner_task: str = "") -> Optional[Dict[str, Any]]:
    """The settled, dispatched record this reuse key already has — returned instead
    of a wave (``reused=True``, $0) — or ``None`` when the wave must run. The record
    must have been asked exactly these author ``questions``: a new question is not
    answered by an old record, and an old question is not dropped by a new one."""
    from ouroboros.review_ledger import find_reusable

    lookup: Dict[str, Any] = {}
    record = find_reusable(drive_root, key, lookup=lookup, legacy_key=legacy_key, owner_task=owner_task)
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
