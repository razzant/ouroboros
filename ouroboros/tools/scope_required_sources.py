"""The change-relative required-source manifest of the scope review.

What a scope reviewer is OWED IN FULL for THIS change: every touched protected
runtime path, frozen contract and prompt, the derived families of such a path,
and the declared cross-language twins. A merely-touched ordinary file is not
owed in full — its complete change evidence is the staged diff, and its body is
one ``read_file`` away.

The manifest is a MINIMUM, never a sufficiency claim: the brief says so, and the
reviewer reads whatever else it judges necessary. Each row carries the exact
identity a ``read_file`` receipt stamps (``source_revision`` over the file bytes,
``complete_sha256``/``complete_chars`` over the universal-newline text), so the
native episode folds its observed reads over the manifest and the host learns
which required sources were covered.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ouroboros.runtime_mode_policy import (
    GIT_OPS_FAMILY_PATHS,
    SAFETY_CRITICAL_PATHS,
    normalize_repo_path,
    protected_path_category,
)

# Manifest policy identity. It rides the commit gate's review-contract
# fingerprint, so a change to what a scope reviewer is owed lapses recorded
# free-replay authority instead of surviving it.
SCOPE_REQUIRED_SOURCES_POLICY = "v6"

# The logical root every row addresses — ``read_file``'s own default root, so a
# reviewer that opens a required source without naming a root already matches.
REQUIRED_SOURCE_ROOT = "active_workspace"

# The range basis the reader stamps on every delivered extent.
RANGE_BASIS = "unicode_text_universal_newlines"

# A touched prompt is owed in full exactly like a protected runtime path: the
# runtime prompts are behaviour, and only ``prompts/SAFETY.md`` is named in the
# protected inventory.
PROMPT_PATH_PREFIX = "prompts/"

# Derived families, read from the protection constants so a future leaf joins
# without a second list here: the git_ops family, and the tool-dispatch surface
# (the registry facade, its typed leaves and the extension dispatcher) whose
# safety-critical members all live under ouroboros/tools/. Touching one member
# owes the reviewer the whole family, because the behaviour was split across it.
_DERIVED_FAMILIES: Tuple[frozenset, ...] = (
    GIT_OPS_FAMILY_PATHS,
    frozenset(path for path in SAFETY_CRITICAL_PATHS if path.startswith("ouroboros/tools/")),
    frozenset(
        path for path in SAFETY_CRITICAL_PATHS
        if path in {"ouroboros/safety.py", "ouroboros/safety_gates.py", "ouroboros/secret_masking.py"}
    ),
)

# Wire fields are declared once, in Python. The browser still carries the
# release version (not the ABI version) and three live limits: comment length
# in task_decision, and quiz options and link actions in core_artifacts.
# These values, not every frozen shape, are declared on both sides.
_BROWSER_VALUES = "web/modules/api_types.js"
_BROWSER_VALUE_OWNERS = (
    "VERSION", "ouroboros/gateway/task_decision.py", "ouroboros/tools/core_artifacts.py",
)
_DECLARED_TWINS: Dict[str, Tuple[str, ...]] = {
    _BROWSER_VALUES: _BROWSER_VALUE_OWNERS,
    **{path: (_BROWSER_VALUES,) for path in _BROWSER_VALUE_OWNERS},
}

# Git name-status letters as the manifest's own dispositions.
_STATUS_DISPOSITIONS = {"A": "added", "C": "added", "D": "deleted"}


def staged_touched_paths(repo_dir: Any, subject: Any = None) -> List[Tuple[str, str]]:
    """``(status, path)`` pairs of the reviewed change.

    A managed resolution states its own reviewed path set (the resolution delta
    plus its conflict anchors); every other subject reads the staged index.
    """
    from ouroboros.tools.review_subject import _git_bytes, name_status_rows

    declared = getattr(subject, "name_status", None) if subject is not None else None
    pairs: List[Tuple[str, str]] = []
    diff_refs = ["--cached"]
    if declared is not None:
        pairs = [(str(status or "M"), str(path)) for status, path in declared]
        named = {path for _status, path in pairs}
        pairs.extend(("M", str(path)) for path in (getattr(subject, "conflict_paths", None) or ())
                     if str(path) not in named)
        if not any(status[:1] == "R" for status, _path in pairs) or not getattr(subject, "staged_tree", ""):
            return pairs
        # The managed subject's name-status rows name rename targets only.
        # Recover their old sides from the same pinned trees, never the live index.
        diff_refs = [str(getattr(subject, "m0_tree", "") or getattr(subject, "fallback_base", "") or "HEAD"),
                     str(subject.staged_tree)]

    # NUL-terminated names: a display-quoted one (``"prompts/\377.md"``) would match no rule and drop out unnamed.
    # Each name stays as Git spells it: ``prompts/a.md `` is another file than ``prompts/a.md``.
    rc, raw, _err = _git_bytes(repo_dir, ["diff", "--name-status", "-z", *diff_refs])
    for status, current_path, source_path in name_status_rows(raw) if rc == 0 else ():
        if declared is None:
            pairs.append((status[:1].upper(), current_path))
        if status[:1] == "R":
            # A rename removes the preimage path: the reviewer is owed it under
            # the same rule that owes it any other deletion.
            pairs.append(("D", source_path))
    return pairs


def staged_tree_identity(repo_dir: Any, subject: Any = None) -> str:
    """The candidate tree the manifest is computed against (``""`` when unknown)."""
    if subject is not None and str(getattr(subject, "staged_tree", "") or ""):
        return str(subject.staged_tree)
    from ouroboros.utils import run_cmd

    try:
        return run_cmd(["git", "write-tree"], cwd=pathlib.Path(repo_dir)).strip()
    except Exception:
        return ""


def source_text_identity(raw: bytes) -> Dict[str, Any]:
    """The identity a ``read_file`` receipt stamps for exact source bytes.

    ``source_revision`` names the actual bytes, including CRLF; the character
    ranges address the universal-newline text the reader delivers.
    """
    text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    return {
        "source_revision": hashlib.sha256(raw).hexdigest(),
        "complete_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "complete_chars": len(text),
        "range_basis": RANGE_BASIS,
    }


def with_inline_sources(rows: Sequence[Dict[str, Any]], documents: Dict[str, str]) -> List[Dict[str, Any]]:
    """Credit only a whole document whose delivered text matches the required source."""
    result = []
    for source in rows:
        row = dict(source)
        text = documents.get(str(row.get("path") or ""))
        if isinstance(text, str) and row.get("coverage_basis") in (None, "candidate_blob"):
            identity = source_text_identity(text.encode("utf-8"))
            if (identity["complete_sha256"] == row.get("complete_sha256")
                    and identity["complete_chars"] == row.get("complete_chars")):
                row["coverage_basis"] = "delivered_inline"
        result.append(row)
    return result


def _reader_address(root: pathlib.Path, path: str) -> str:
    """The path a reviewer's ``read_file`` of ``path`` under ``root`` opens, when that is another name than ``path``
    (``""`` when it opens this one). Tool dispatch rewrites a root-relative argument before the reader sees it
    (``tool_resolution``: ``strip`` and ``\\`` to ``/``, then ``tool_access_paths.normalize_root_relative``), so Git's
    ``prompts/a.md `` is opened as its neighbour ``prompts/a.md``."""
    from ouroboros.tool_access_paths import normalize_root_relative

    opened = normalize_root_relative(root, path.strip().replace("\\", "/"))
    return "" if opened == path else opened


def _as_opened(root: pathlib.Path, path: str, reviewed: bytes) -> Tuple[Dict[str, Any], str]:
    """``(identity, "")`` of ``path`` as a reviewer opening it under ``root`` gets it now, when its bytes are the
    ``reviewed`` ones; else ``({}, why not)``. Other bytes are another source, even the same text under converted line
    endings: a read receipt stamps the bytes."""
    from ouroboros.tools.review_file_pack import _working_file

    opened = _working_file(root, path)
    if opened is None:
        found = "holds no file at this path"
    elif opened.gap or opened.data is None:
        found = f"gives no readable text at this path ({opened.gap or 'binary or over the size a review reads in full'})"
    elif opened.data == reviewed:
        return source_text_identity(opened.data), ""
    else:
        found = "holds other bytes at this path"
    return {}, (f"when this brief was made, the folder the reviewer opens {found}; the candidate tree's text is not "
                "delivered")


def scope_required_sources(
    repo_dir: Any,
    touched_paths: Optional[Sequence[Tuple[str, str]]] = None,
    *,
    staged_tree_sha: Optional[str] = None,
    subject: Any = None,
    layer: str = "body",
) -> List[Dict[str, Any]]:
    """The required-source rows for one staged change, sorted by path.

    ``touched_paths`` are ``(git status letter, repo-relative path)`` pairs;
    ``None`` reads the reviewed change from ``subject`` or the staged index.
    ``staged_tree_sha`` names the candidate tree every source is read from: its
    own objects, in one group (``review_file_pack.read_reviewed_files``). The
    reviewer opens ``repo_dir`` instead, which after ``git add`` may hold another
    revision, so a row carries an identity only when that folder gives the same
    bytes (``_as_opened``) under the name ``read_file`` opens (``_reader_address``);
    otherwise it is ``source_unavailable`` with what the folder gave. That is
    one local measurement while the brief is made: a later edit of a live folder
    is not prevented, its read then matches no row. What the tree cannot give as
    one text is a gap. ``None`` describes an explicitly folder-based inventory;
    an empty pinned identity names a gap, not permission to read live bytes. A deleted
    required source names its exact baseline preimage, which the brief
    materializes for its reader; a name that may stand for another
    file's (``review_file_pack.unaddressable``) names none. An unavailable source
    stays in the manifest as a diagnostic gap, never disappears into a
    declared-empty result.

    ``layer`` is the checklist layer (`review_body_fact.layer_for`). The
    protected-path inventory, the ``prompts/`` rule, the derived families and
    the declared twins all name files of the Ouroboros body; for the ``core``
    layer (``repo_dir`` is another repository) none of them applies, so no
    source is owed categorically and the manifest is empty — the reviewer reads
    what its own judgment needs.
    """
    if layer != "body":
        return []
    root = pathlib.Path(repo_dir)
    if touched_paths is None:
        touched_paths = staged_touched_paths(repo_dir, subject)
    # Rows, reads and the manifest keep the literal name; only the rules below classify its normal form, so a name
    # such as ``prompts/a.md `` is owed under its own name and never addresses its neighbour ``prompts/a.md``.
    touched: Dict[str, str] = {}
    for status, raw_path in touched_paths or ():
        path = str(raw_path or "")
        if normalize_repo_path(path) in ("", "."):
            continue
        disposition = _STATUS_DISPOSITIONS.get(str(status or "M")[:1].upper(), "modified")
        # A path that is both added and deleted in one change (a rename pair on
        # the same path) keeps the deletion: its preimage is the weaker evidence.
        if touched.get(path) != "deleted":
            touched[path] = disposition

    # A touched prompt or protected path is owed to the reviewer in full.
    required: Dict[str, str] = {
        path: disposition for path, disposition in touched.items()
        if protected_path_category(form := normalize_repo_path(path)) or form.startswith(PROMPT_PATH_PREFIX)
    }
    for family in _DERIVED_FAMILIES:
        if not family & {normalize_repo_path(path) for path in touched}:
            continue
        for member in family:
            required.setdefault(member, "family")
    for path in touched:
        twins = _DECLARED_TWINS.get(normalize_repo_path(path), ())
        if not twins:
            continue
        # A shared value can drift on either side; the reviewer is owed both.
        # The touched path's OWN status outranks the ``twin`` label another
        # declaration would give it: a joint edit whose second row is listed
        # first must not downgrade the first row to ``twin`` (and the reverse),
        # so a deleted twin keeps its preimage obligation in either order.
        required[path] = touched[path]
        for twin in twins:
            required.setdefault(twin, "twin")

    from ouroboros.tools.review_file_pack import UNADDRESSABLE_NAME, read_reviewed_files, unaddressable

    rows: List[Dict[str, Any]] = []
    tree = {"candidate_tree": str(staged_tree_sha)} if staged_tree_sha else {}
    held = None
    named = [path for path, disposition in required.items() if disposition != "deleted"]
    if staged_tree_sha and named:
        held = read_reviewed_files(root, str(staged_tree_sha), named)
    for path in sorted(required):
        disposition = required[path]
        row: Dict[str, Any] = {"root": REQUIRED_SOURCE_ROOT, "path": path,
                               "disposition": disposition, **tree}
        if unaddressable(path):
            rows.append({**row, "reason": UNADDRESSABLE_NAME, "coverage_basis":
                         "preimage_unavailable" if disposition == "deleted" else "source_unavailable"})
            continue
        if disposition != "deleted" and (opened_as := _reader_address(root, path)):
            # The preimage of a deleted one is delivered under an address of its own and keeps its row below.
            rows.append({**row, "coverage_basis": "source_unavailable", "reason": (
                f"read_file rewrites this name to {opened_as!r}, another file's address; its text is not delivered "
                "under it")})
            continue
        if disposition == "deleted":
            base = str(getattr(subject, "m0_tree", "") or getattr(subject, "fallback_base", "") or "HEAD")
            rows.append({**row, "coverage_basis": "preimage_unavailable",
                         "preimage": f"{base}:{path}",
                         "reason": "the candidate tree no longer carries this path; "
                                   "its preimage is not delivered as a readable source"})
            continue
        if staged_tree_sha == "":
            rows.append({**row, "coverage_basis": "source_unavailable", "reason": "the reviewed tree identity is unavailable"})
            continue
        reviewed = held.get(path) if held is not None else None
        try:
            raw = (root / path).read_bytes() if held is None else reviewed.data if reviewed else None
            identity = source_text_identity(raw) if raw is not None else None
        except (OSError, UnicodeDecodeError):
            identity = None
        if identity is None:
            unread = reviewed is not None and reviewed.data is None  # held, but no text the review takes in full
            rows.append({**row, "coverage_basis": "source_unavailable", "reason": (reviewed.gap or (
                "the candidate tree holds it over the size a review reads in full, or under a withheld name"))
                if unread else "the candidate tree does not carry readable text at this path"})
            continue
        if held is not None:
            identity, reason = _as_opened(root, path, raw)
            if reason:
                rows.append({**row, "coverage_basis": "source_unavailable", "reason": reason})
                continue
        rows.append({**row, **identity, "coverage_basis": "candidate_blob"})
    return rows


def required_sources_ref(rows: Sequence[Dict[str, Any]], *, staged_tree_sha: str = "") -> Dict[str, Any]:
    """The manifest's own identity, recorded with the review and its coverage."""
    payload = json.dumps(list(rows or ()), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return {
        "policy": SCOPE_REQUIRED_SOURCES_POLICY,
        "staged_tree_sha": str(staged_tree_sha or ""),
        "required_source_count": len(rows or ()),
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }


def render_required_sources(rows: Sequence[Dict[str, Any]], *, layer: str = "body") -> str:
    """The reviewer's own view of the manifest: path, disposition and size.
    The empty manifest is worded by layer: the body owes nothing for THIS
    change; the core layer owes nothing categorically (no body inventory)."""
    if not rows and layer != "body":
        return (
            "REQUIRED SOURCES: none is owed categorically. This subject is not the "
            "Ouroboros body, so no protected-path inventory, declared twin or "
            "prompt rule applies to it; the staged diff is the complete change "
            "evidence. Read any file of the subject your judgment needs with your "
            "own tools."
        )
    if not rows:
        return (
            "REQUIRED SOURCES: none. This change touches no protected runtime path, "
            "frozen contract or prompt, so no source is owed in full. Read whatever "
            "the checklist needs with your own tools."
        )
    lines = []
    for row in rows:
        size = row.get("complete_chars")
        extent = f"{int(size):,} chars" if isinstance(size, int) else str(row.get("coverage_basis") or "")
        detail = ("; delivered inline in full, no second read needed"
                  if row.get("coverage_basis") == "delivered_inline" else "")
        if row.get("preimage_of"):
            detail += f"; preimage of {row['preimage_of']}"
        if row.get("root") in ("artifact_store", "session_root"):
            detail += f"; root={row['root']}"
        if row.get("reason"):
            detail += f"; {row['reason']}"
        lines.append(f"- {row.get('path')} ({row.get('disposition')}, {extent}){detail}")
    return (
        "REQUIRED SOURCES — inspect each source in full; a source delivered inline "
        "does not need a second tool read. This "
        "list is a MINIMUM, not a sufficiency claim: covering it does not make the "
        "review complete, and you may read anything else in the tree. A required "
        "source you do not read is recorded as a diagnostic coverage gap; coverage "
        "does not change the verdict, quorum or enforcement.\n" + "\n".join(lines)
    )


def render_touched_manifest(rows: Sequence[Dict[str, Any]]) -> str:
    """The touched-path manifest: what changed, how, and how large it is now."""
    if not rows:
        return ""
    lines = [f"- {row.get('path')} ({row.get('disposition')}, {row.get('extent')})" for row in rows]
    return (
        "TOUCHED PATHS (complete change evidence is the staged diff; the sizes are "
        "the candidate's, so you can choose what to open):\n" + "\n".join(lines)
    )


def touched_manifest(repo_dir: Any, touched_paths: Sequence[Tuple[str, str]], *, tree_sha: Optional[str] = None) -> List[Dict[str, Any]]:
    """Dispositions and blob extents, never sizes of the reader's working files.
    None selects the staged index; an empty pinned identity is unavailable."""
    from ouroboros.tools.review_file_pack import UNADDRESSABLE_NAME, read_reviewed_files, unaddressable

    paths = list(dict.fromkeys(str(path or "") for _status, path in touched_paths or ()
                               if normalize_repo_path(str(path or "")) not in ("", ".")))
    held = read_reviewed_files(pathlib.Path(repo_dir), tree_sha or "", paths, size_only=True) if paths and tree_sha != "" else {}
    rows: List[Dict[str, Any]] = []
    seen: set = set()
    for status, raw_path in touched_paths or ():
        path = str(raw_path or "")
        if normalize_repo_path(path) in ("", ".") or path in seen:
            continue
        seen.add(path)
        disposition = _STATUS_DISPOSITIONS.get(str(status or "M")[:1].upper(), "modified")
        entry = held.get(path)
        extent = (UNADDRESSABLE_NAME if unaddressable(path) else "candidate tree unavailable" if tree_sha == ""
                  else "not in the candidate tree" if entry is None else entry.gap or f"{entry.size:,} bytes")
        rows.append({"path": path, "disposition": disposition, "extent": extent})
    return sorted(rows, key=lambda row: row["path"])


def coverage_state(fact: Any) -> str:
    """One of ``complete``/``declared_empty``/``unobserved``/``incomplete``."""
    status = str((fact or {}).get("status") or "") if isinstance(fact, dict) else ""
    if status == "complete":
        return "declared_empty" if str(fact.get("reason") or "") == "declared_empty" else "complete"
    return "incomplete" if status == "incomplete" else "unobserved"


def uncovered_sources(fact: Any) -> List[str]:
    """The required sources this delivery did not cover, by path."""
    if not isinstance(fact, dict):
        return []
    return [str(row.get("path") or "")
            for row in (fact.get("sources") or [])
            if isinstance(row, dict) and row.get("status") != "complete"]
