"""Reviewable file classification and the touched-file pack read from the tree.

Owns what counts as sensitive, binary, oversized or vendored, the porcelain and
name-status parsers that name the changed paths, the tracked-path listing the
repository index walks, and the post-change pack of the touched files the commit
triad packet carries, read from the reviewed Git tree (``read_reviewed_files``),
with the disclosed exclusion classes (span-only release carriers,
prefix-duplicated governance docs). A file the pack includes keeps its
exact text, fenced by the prompt-text owner; sensitive names, binaries and
oversized files are omitted whole and named, never rewritten. Extracted from
ouroboros/tools/review_helpers.py (v7 D06 split, re-cut on the v7next tip);
review_helpers.py re-exports every name. ``format_prompt_code_block`` is read
inside f-strings, which the call-time handle cannot carry — it stays
import-bound to its prompt-text owner.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Iterable, NamedTuple

from ouroboros.tools.review_prompt_text import format_prompt_code_block


def _rh():
    """The parent review-helpers module, read at call time.

    The helpers' members stay monkeypatch-addressable at their historical
    ``ouroboros.tools.review_helpers`` bindings (tests rebind them there), so
    this leaf resolves every such cross-reference through the module at each
    call instead of freezing whatever object a from-import saw at import time.
    """
    from ouroboros.tools import review_helpers

    return review_helpers


BINARY_EXTENSIONS = frozenset({
    # Compiled/archive
    ".so", ".dylib", ".dll", ".pyc", ".whl", ".egg",
    ".zip", ".tar", ".gz", ".bz2",
    # Images/icons
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".icns", ".webp", ".bmp", ".tiff", ".svg",
    # Fonts
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
    # Other binary blobs
    ".pdf", ".db", ".sqlite", ".sqlite3",
    ".mp3", ".mp4", ".wav", ".ogg", ".flac",
    ".exe", ".pyo",
})


_FILE_SIZE_LIMIT = 1_048_576  # 1 MB per file


# Only the dotenv tail: a suffix does not prove credential content, and a real
# .env renamed to config.txt walks past a suffix rule anyway. Certificates,
# signatures and .key payloads are ordinary reviewed content (owner answer 4=A).
_SENSITIVE_EXTENSIONS = frozenset({".env"})


_SENSITIVE_NAMES = frozenset({
    ".env", ".env.local", ".env.production", ".env.staging",
    # Runtime env files remain credential-shaped; .env.example is reviewed content.
    ".env.development", ".env.dev", ".env.test",
    "credentials.json", "service-account.json", "secrets.yaml", "secrets.json",
    "secrets.toml", "secrets.ini",
    "aws-credentials.json", "gcp-service-account.json",
    # SSH private keys
    "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa",
    ".git-credentials", ".netrc", ".npmrc", ".pypirc",
})


_VENDORED_SUFFIXES = frozenset({".min.js", ".min.css", ".min.mjs"})


_VENDORED_NAMES = frozenset({"chart.umd.min.js"})


# Vendored files that keep their release's own (unminified) name, by their exact repo path: copied byte for byte
# (web/vendor/VENDOR-MANIFEST.md). A first-party file of the same name anywhere else stays reviewed and gated.
_VENDORED_PATHS = frozenset({"web/vendor/qrcodegen/qrcodegen.js"})


_FULL_REPO_BINARY_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".icns", ".webp", ".bmp", ".tiff",
    ".svg", ".woff", ".woff2", ".ttf", ".otf", ".eot",
    ".pdf", ".zip", ".tar", ".gz", ".bz2",
    ".pyc", ".pyo", ".so", ".dylib", ".dll", ".exe",
    ".mp3", ".mp4", ".wav", ".ogg", ".flac",
    ".db", ".sqlite", ".sqlite3",
})


_FULL_REPO_SKIP_DIR_PREFIXES = (
    ".cursor/", ".github/", ".vscode/", ".idea/", "assets/",
    # Operator/devtools sources are tracked and reviewed when touched, but are
    # not core runtime context for unrelated broad scope packs.
    "devtools/",
    # Full pack excludes tests; touched tests are still sent separately.
    "tests/",
)


_MAX_FULL_REPO_FILE_BYTES = 1_048_576  # 1 MB


_BINARY_SNIFF_BYTES = 8192


def parse_changed_paths_from_porcelain_z(
    changed_files_raw: bytes | str,
    *,
    include_sources_for_renames: bool = False,
) -> list[str]:
    """Extract paths from `git status --porcelain=v1 -z` output."""
    if not changed_files_raw:
        return []

    raw = (
        changed_files_raw.encode("utf-8", errors="surrogateescape")
        if isinstance(changed_files_raw, str)
        else changed_files_raw
    )
    resolved_paths: list[str] = []
    entries = raw.split(b"\0")
    idx = 0
    while idx < len(entries):
        entry = entries[idx]
        idx += 1
        if not entry or len(entry) < 4:
            continue
        status = entry[:2].decode("utf-8", errors="replace")
        relpath = entry[3:].decode("utf-8", errors="surrogateescape")
        if relpath:
            resolved_paths.append(relpath)
        if "R" in status or "C" in status:
            source = entries[idx] if idx < len(entries) else b""
            idx += 1
            if include_sources_for_renames and source:
                resolved_paths.append(source.decode("utf-8", errors="surrogateescape"))
    return resolved_paths


def list_changed_paths_from_git_status(
    repo_dir: Path,
    paths: list[str] | None = None,
    *,
    include_sources_for_renames: bool = False,
) -> list[str]:
    """Return changed paths using NUL-delimited porcelain output."""
    from ouroboros.git_observation import host_git_env

    path_args = (["--"] + list(paths)) if paths else []
    # --untracked-files=all: a repo-local status.showUntrackedFiles=no would
    # silently EMPTY the untracked half of every consumer (the restore
    # protected-path gate among them), and the default dir-collapsing renders
    # an untracked directory as "dir/" — hiding the individual files a
    # protected-path judgment needs to see.
    result = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"] + path_args,
        cwd=repo_dir,
        capture_output=True,
        timeout=10,
        env=host_git_env(),
    )
    if result.returncode != 0:
        err = (result.stderr or b"").decode("utf-8", errors="replace").strip()[:200]
        raise RuntimeError(
            f"git status --porcelain=v1 -z failed (exit {result.returncode}): {err}"
        )
    return parse_changed_paths_from_porcelain_z(
        result.stdout,
        include_sources_for_renames=include_sources_for_renames,
    )


def parse_changed_paths_from_porcelain(changed_files_text: str) -> list[str]:
    """Extract path list from `git status --porcelain` text."""
    if not changed_files_text or changed_files_text.startswith("(clean"):
        return []
    paths: list[str] = []
    for line in changed_files_text.splitlines():
        paths.extend(
            paths_from_porcelain_line(line, include_sources_for_renames=False)
        )
    return paths


def paths_from_porcelain_line(line: str, *, include_sources_for_renames: bool = True) -> list[str]:
    if not line or len(line) < 4:
        return []
    status, entry = line[:2], line[3:].strip()
    if not entry:
        return []
    if ("R" in status or "C" in status) and " -> " in entry:
        paths = tuple(p.strip() for p in entry.rsplit(" -> ", 1))
    else:
        paths = (entry,)
    if not include_sources_for_renames:
        paths = paths[-1:]
    return [path for path in paths if path]


def parse_git_name_status(name_status_text: str) -> list[tuple[str, str, str]]:
    entries: list[tuple[str, str, str]] = []
    for line in str(name_status_text or "").splitlines():
        parts = line.strip().split("\t")
        if not parts or not parts[0]:
            continue
        status_char = parts[0][0].upper()
        path = parts[1] if len(parts) >= 2 else parts[0]
        if status_char in ("R", "C") and len(parts) >= 3:
            entries.append((status_char, parts[-1], parts[1]))
        else:
            status = status_char if len(parts) >= 2 else "M"
            entries.append((status, path, path))
    return entries


def preflight_path_status(entries: Iterable[tuple[str, str, str]]) -> list[tuple[str, str]]:
    """A rename removes its source and adds its destination; a copy only adds the destination."""
    paths = []
    for label, current_path, source_path in entries:
        status = label[:1].upper()
        if status == "R":
            paths.append(("D", source_path))
        paths.append(("A" if status in {"R", "C"} else status, current_path))
    return paths


def format_name_status_for_preflight(name_status_text: str, *, fallback: str = "") -> str:
    paths = preflight_path_status(parse_git_name_status(name_status_text))
    return "\n".join(f"{status}  {path}" for status, path in paths) or fallback


def paths_from_name_status(name_status_text: str, *, include_sources_for_renames: bool = True) -> list[str]:
    paths: list[str] = []
    for status, current_path, source_path in parse_git_name_status(name_status_text):
        if include_sources_for_renames and status in ("R", "C"):
            paths.extend([source_path, current_path])
        else:
            paths.append(current_path)
    return [path for path in paths if path]


# Git names are bytes and the changed names are decoded with replacement (``review_subject.name_status_rows``), so a
# name that is not UTF-8 reads exactly like another file's literal U+FFFD name: none is opened under such a name.
UNADDRESSABLE_NAME = ("its name reads with U+FFFD, as a name that is not UTF-8 does, so which file it means cannot be "
                      "told and none is read under it")


def unaddressable(path: str) -> bool:
    """``path`` may stand for another file's name (``UNADDRESSABLE_NAME``)."""
    return "\ufffd" in path


class ReviewedFile(NamedTuple):
    """One existing touched file as the pack's source holds it: its exact bytes (``None`` where the pack shows none of
    them: a withheld name, or over the size limit), whether they look binary (``None``: not sampled), or the ``gap``
    that keeps its text out."""

    size: int = 0
    data: bytes | None = None
    binary: bool | None = None
    gap: str = ""


def read_reviewed_files(repo_dir: Path, tree: str, paths: list[str], *, size_only: bool = False) -> dict[str, ReviewedFile]:
    """``paths`` as the pinned ``tree`` holds them (the staged index when ``tree`` is empty), in memory. A path it does
    not hold is absent from the result; one it holds and Git cannot give is a ``gap``, and so is every name that may
    stand for another file's, deleted or not (``unaddressable``). The working folder is never read: after ``git add`` it
    may already hold another revision than the diff beside these files shows.

    Any number of files costs three Git reads (the listing, the objects' sizes, their bodies), plus one for each
    damaged body. Names are matched against the whole listing, decoded as the touched paths are
    (``review_subject.name_status_rows``), so a name is never a pathspec and their number meets no argument limit.
    ``size_only`` supplies a touched-path extent without opening any body."""
    from ouroboros import work_domain
    from ouroboros.git_observation import host_git_env

    def git(*args: str, oids: list[bytes] | None = None) -> subprocess.CompletedProcess:
        return work_domain.run(["git", *args], cwd=str(repo_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               timeout=300, env=host_git_env(),
                               input=None if oids is None else b"".join(oid + b"\n" for oid in oids))

    files = {name: ReviewedFile(gap=UNADDRESSABLE_NAME) for name in paths if unaddressable(name)}
    wanted, held, objects, sizes, bodies = set(paths) - set(files), {}, {}, {}, {}
    try:
        listed = git(*(("ls-tree", "-r", "-z", "--full-tree", tree) if tree else ("ls-files", "--stage", "-z")))
        listed.check_returncode()
        for record in listed.stdout.split(b"\0"):
            meta, _tab, raw = record.partition(b"\t")
            if (name := raw.decode("utf-8", "replace")) in wanted:
                held.setdefault(name, []).append(meta.split())
        for name, rows in held.items():
            mode, oid, stage = (rows[0][0], rows[0][2], b"0") if tree else rows[0]
            if len(rows) > 1 or stage != b"0":  # an unmerged path
                files[name] = ReviewedFile(gap="the reviewed tree holds no single version under this name")
            elif not mode.startswith(b"100"):
                files[name] = ReviewedFile(gap="a symbolic link or submodule, not a regular file; the diff shows it")
            else:
                objects[name] = oid
        if objects:
            checked = git("cat-file", "--batch-check", oids=list(dict.fromkeys(objects.values())))
            for row in checked.stdout.splitlines():
                oid, *fact = row.split()
                if len(fact) == 2 and fact[0] == b"blob":
                    sizes[oid] = int(fact[1])
        shown = {name: oid for name, oid in objects.items()
                 if not size_only and sizes.get(oid, _FILE_SIZE_LIMIT + 1) <= _FILE_SIZE_LIMIT and not _withheld_by_name(name)}
        left = list(dict.fromkeys(shown.values()))
        while left:  # Git stops at a damaged body: keep what came before it, skip it, ask for the rest
            out, at, read = git("cat-file", "--batch", oids=left).stdout, 0, 0
            for oid in left:
                header = b"%s blob %d\n" % (oid, sizes[oid])
                start = at + len(header)
                end = start + sizes[oid]
                if out[at:start] != header or out[end:end + 1] != b"\n":
                    break
                bodies[oid], at, read = out[start:end], end + 1, read + 1
            left = left[read + 1:]
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        _rh().logger.warning("Could not read the reviewed files of %s", repo_dir, exc_info=True)
        return dict.fromkeys(paths, ReviewedFile(gap=f"the reviewed Git tree could not be read ({type(exc).__name__})"))
    for name, oid in objects.items():
        if oid not in sizes or name in shown and oid not in bodies:
            files[name] = ReviewedFile(gap="its reviewed Git object is missing or damaged")
        elif name in shown:
            data = bodies[oid]
            files[name] = ReviewedFile(sizes[oid], data, _raw_bytes_binary(data[:_BINARY_SNIFF_BYTES]))
        else:
            files[name] = ReviewedFile(sizes[oid])
    return files


def _withheld_by_name(rel: str) -> bool:
    """A credential-shaped or binary name: the pack shows none of its bytes, so none are read."""
    path = Path(rel)
    return path.suffix.lower() in BINARY_EXTENSIONS | _SENSITIVE_EXTENSIONS or path.name.lower() in _SENSITIVE_NAMES


def _working_file(repo_dir: Path, rel: str) -> ReviewedFile | None:
    """``rel`` as the folder holds it now, ``None`` when there is no such file."""
    if unaddressable(rel):
        return ReviewedFile(gap=UNADDRESSABLE_NAME)
    path = repo_dir / rel
    try:
        path.resolve().relative_to(repo_dir.resolve())  # reject traversal/symlink escapes outside the repo root
    except (OSError, RuntimeError):  # a link loop: RuntimeError up to Python 3.12
        return ReviewedFile(gap="path resolution error")
    except ValueError:
        return ReviewedFile(gap="path escapes repository root")
    if not path.is_file():
        return None
    if _withheld_by_name(rel):
        return ReviewedFile()
    try:
        size, binary = path.stat().st_size, _is_probably_binary(path)
        return ReviewedFile(size, None if binary or size > _FILE_SIZE_LIMIT else path.read_bytes(), binary)
    except OSError as exc:
        _rh().logger.warning("Could not read file: %s", rel, exc_info=True)
        return ReviewedFile(gap=f"unreadable file: {exc}")


def build_touched_file_pack(
    repo_dir: Path,
    paths: list[str] | None = None,
    *,
    represent_binary: bool = False,
    m0_tree: str = "",  # managed resolutions: binary rows carry the M0 baseline identity
    staged_tree: str = "",
    exclude_paths: set[str] | None = None,
    files: dict[str, ReviewedFile] | None = None,
) -> tuple[str, list[str]]:
    """Read changed files into a prompt code pack plus omission list.

    ``files`` are the paths as the reviewed tree holds them (``read_reviewed_files``); every review packet passes them.
    Without them the pack shows the folder as it stands (``devtools/measure_review_pack.py``, whose checkout is proved
    equal to its index).

    ``exclude_paths`` (the same ``set[str]`` shape the advisory and full-repo
    packs take) withholds a path's full text with the pack's own omission
    marker and lists it in ``omitted`` — the caller's OMISSION NOTE discloses
    it and the caller states WHY (``triad_pack_exclusions``); an excluded path
    is never double-marked by the size/binary classes below."""
    if paths is None:
        paths = list_changed_paths_from_git_status(repo_dir)

    from ouroboros.tools import review_binary_context as binary_context

    parts: list[str] = []
    omitted: list[str] = []
    exclude = exclude_paths or set()

    for rel in paths:
        if rel in exclude:
            omitted.append(rel)
            parts.append(
                f"### {rel}\n\n*(omitted — full text withheld by the caller's exclusion "
                "note below; every changed line remains in the staged diff)*\n"
            )
            continue
        held = _working_file(repo_dir, rel) if files is None else files.get(rel)
        suffix = Path(rel).suffix
        binary_extension = suffix.lower() in BINARY_EXTENSIONS
        if held is None:
            deleted_binary = represent_binary and (
                binary_extension or binary_context.staged_path_is_binary(
                    repo_dir, rel, m0_tree=m0_tree, staged_tree=staged_tree)
            )
            metadata = (binary_context.render_staged_binary_metadata(repo_dir, rel, m0_tree=m0_tree)
                        if deleted_binary else "*(no file of this name after the change)*\n")
            if metadata is None:
                omitted.append(rel)
                metadata = "*(omitted — deleted binary has no exact staged Git metadata)*\n"
            parts.append(f"### {rel}\n\n{metadata}")
            continue
        if held.gap:
            omitted.append(rel)
            parts.append(f"### {rel}\n\n*(omitted — {held.gap})*\n")
            continue
        # Never inject credential-shaped files into review prompts.
        if suffix.lower() in _SENSITIVE_EXTENSIONS or Path(rel).name.lower() in _SENSITIVE_NAMES:
            omitted.append(rel)
            parts.append(f"### {rel}\n\n*(omitted — sensitive file)*\n")
            continue
        if binary_extension or held.binary or (
                held.binary is None and represent_binary and binary_context.staged_path_is_binary(
                    repo_dir, rel, m0_tree=m0_tree, staged_tree=staged_tree)):
            if represent_binary:
                metadata = binary_context.render_staged_binary_metadata(repo_dir, rel, m0_tree=m0_tree)
                if metadata is None:
                    omitted.append(rel)
                    parts.append(
                        f"### {rel}\n\n"
                        "*(omitted — binary file has no readable stage-0 Git object metadata)*\n"
                    )
                    continue
                parts.append(f"### {rel}\n\n{metadata}")
                continue
            omitted.append(rel)
            parts.append(f"### {rel}\n\n*(omitted — binary file)*\n")
            continue
        if held.data is None:
            omitted.append(rel)
            parts.append(f"### {rel}\n\n*(omitted — {held.size:,} bytes exceeds {_FILE_SIZE_LIMIT:,} byte limit)*\n")
            continue
        content = held.data.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")
        parts.append(f"### {rel}\n{format_prompt_code_block(content, suffix.lstrip('.'))}\n")

    return "\n".join(parts), omitted


def _git_blob_text(repo_dir: Path, spec: str) -> str:
    """``git show <spec>`` as text, or ``""`` (missing blob, timeout, error)."""
    try:
        result = subprocess.run(
            ["git", "show", spec], cwd=str(repo_dir), capture_output=True, timeout=10,
        )
    except Exception:
        return ""
    return result.stdout.decode("utf-8", errors="replace") if result.returncode == 0 else ""


# The one disclosure every pack attaches to a span-only release-carrier cut
# (owner decision, F3 Q4 = A: "the same one-line cut with the same disclosure"
# in the commit triad, the scope pack and the advisory pack).
CARRIER_CUT_REASON = (
    "release carrier changed only inside its declared version spans "
    "(release_sync VERSION_CARRIER_SPANS); the release preflight has already verified "
    "every carrier against VERSION (version_carrier_desyncs)"
)


def span_only_release_carriers(
    repo_dir: Path, paths: list[str], *, worktree: bool = False, files: dict[str, ReviewedFile] | None = None,
) -> list[str]:
    """The touched release carriers whose reviewed change sits entirely inside
    their declared version spans — the ONE carrier-cut predicate the commit
    triad, the scope pack and the advisory pack share.

    ``paths`` must name ``VERSION`` (a release bump: the release preflight has
    verified every carrier against it); otherwise nothing is cut. The pair
    compared is each pack's OWN reviewed change: HEAD→index for the commit
    packs (triad, scope; ``files`` is that reviewed side where the triad has
    already read it), HEAD→working tree (``worktree=True``) for the advisory,
    which reviews the live tree the pack reads. A carrier edited outside its
    spans, one new or deleted at either end, and a malformed or duplicate
    anchor all keep the full text (``carrier_only_change``)."""
    from ouroboros.tools.release_sync import CARRIER_SPAN_PATHS, carrier_only_change

    if "VERSION" not in paths:
        return []
    carriers: list[str] = []
    for rel in paths:
        if rel not in CARRIER_SPAN_PATHS:
            continue
        if worktree:
            try:
                after = (repo_dir / rel).read_text(encoding="utf-8")
            except Exception:
                continue
        elif files is not None:
            after = _reviewed_text(files, rel) or ""
        else:
            after = _git_blob_text(repo_dir, f":{rel}")
        if carrier_only_change(_git_blob_text(repo_dir, f"HEAD:{rel}"), after, rel):
            carriers.append(rel)
    return carriers


def _reviewed_text(files: dict[str, ReviewedFile], rel: str) -> str | None:
    """The whole text the reviewed tree holds at ``rel``; ``None`` where it is absent, a gap, withheld or not UTF-8."""
    try:
        return files[rel].data.decode("utf-8")
    except (KeyError, AttributeError, UnicodeDecodeError):
        return None


def pack_omission_note(omitted: list[str]) -> str:
    """The OMISSION NOTE a pack appends for the files it could not put in direct context (``""`` when none)."""
    return f"⚠️ OMISSION NOTE: {len(omitted)} file(s) omitted from direct context: {', '.join(omitted)}" if omitted else ""


def pack_exclusion_note(carriers: list[str], duplicated: list[str] = ()) -> str:
    """The PACK EXCLUSION NOTE a pack appends after its OMISSION NOTE, naming
    every withheld path by class (``""`` when nothing is withheld)."""
    excluded = len(carriers) + len(duplicated)
    if not excluded:
        return ""
    lines = [
        f"⚠️ PACK EXCLUSION NOTE: full text withheld for {excluded} touched file(s); "
        "every changed line remains in the staged diff below."
    ]
    if carriers:
        lines.append(f"  - {CARRIER_CUT_REASON}: " + ", ".join(carriers))
    if duplicated:
        lines.append(
            "  - governance document(s) whose reviewed text is byte-identical to the copy "
            "inlined in this prompt's governance prefix (read it there): "
            + ", ".join(duplicated)
        )
    return "\n".join(lines)


def triad_pack_exclusions(
    repo_dir: Path, paths: list[str], *, prefix_texts: dict[str, str], files: dict[str, ReviewedFile] | None = None,
) -> tuple[set[str], str]:
    """The touched paths whose full text the triad pack withholds, plus the
    disclosure note the caller appends to the pack (``(set(), "")`` when none).

    Exactly two classes, each a fact the host can back, never a size heuristic:

    * release carriers on a VERSION-staged commit whose HEAD→staged change sits
      entirely inside their declared version spans
      (``span_only_release_carriers`` over the ``release_sync`` carrier SSOT;
      uv.lock's 730 KB root-version bump is the money case). The staged diff
      carries the complete change and the commit preflight
      (``version_carrier_desyncs``, ``tools/review.py``) has already verified
      every staged carrier against VERSION;
    * governance documents whose reviewed text (``files``, as the pack reads
      them) is byte-identical to the copy already inlined in this same prompt's
      governance prefix (``prefix_texts``: path -> the prefix's text) — pure
      duplication.

    A reference-book entrypoint's prefix copy is the COMPOSED book, so a
    touched CHAPTER the prefix carries only there is duplicated when its
    current bytes sit in that composition (containment: a composition does
    not mark where a member ends). Without this the split would have withheld
    nothing and inlined every touched chapter twice. A chapter the prefix
    carries under its OWN path is a whole document there, so only equal text
    duplicates it: one the candidate cut short sits inside that copy without
    being it, and withholding it would call the cut chapter byte-identical.

    A carrier edited outside its spans, a prefix doc whose bytes differ from
    the prefix copy and a managed subject (the caller skips this helper: its
    reviewed delta is M0→staged, not HEAD→staged) all keep the full text."""
    from ouroboros.reference_books import book_entrypoint_for, book_path_role

    carriers = span_only_release_carriers(repo_dir, paths, files=files)
    duplicated: list[str] = []
    for rel in paths:
        if rel in carriers:
            continue
        member_of = book_entrypoint_for(rel) if book_path_role(rel) == "chapter" and not prefix_texts.get(rel) else ""
        prefix_text = prefix_texts.get(rel) or (prefix_texts.get(member_of) or "" if member_of else "")
        if not prefix_text:
            continue
        current = _reviewed_text({rel: _working_file(repo_dir, rel)} if files is None else files, rel)
        if current is None:
            continue
        # Duplication is a fact about TEXT: the prefix copy of a plain document
        # came through a newline-translating read while a composed book keeps
        # its sources' exact bytes, so on a CRLF checkout the two sides differ
        # only in newline style. Compare with newlines normalized on both sides.
        current, prefix_text = current.replace("\r\n", "\n"), prefix_text.replace("\r\n", "\n")
        if current == prefix_text or (member_of and current and current in prefix_text):
            duplicated.append(rel)
    return set(carriers) | set(duplicated), pack_exclusion_note(carriers, duplicated)


def _is_probably_binary(path: Path) -> bool:
    """Return True if the sampled bytes look binary; false on I/O errors."""
    try:
        with path.open("rb") as fh:
            sample = fh.read(_BINARY_SNIFF_BYTES)
    except Exception:
        return False
    return _raw_bytes_binary(sample)


def _raw_bytes_binary(sample: bytes) -> bool:
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    non_text = sum(
        1 for b in sample
        if b < 9 or (13 < b < 32) or b == 127
    )
    if non_text / len(sample) > 0.30:
        return True
    try:
        import codecs
        dec = codecs.getincrementaldecoder("utf-8")("strict")
        dec.decode(sample, final=False)
    except UnicodeDecodeError:
        return True
    return False


def list_git_tracked_paths(repo_dir: Path) -> list[str]:
    """Return git-tracked repo paths using the normal subprocess path."""
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode != 0:
        err = result.stderr.strip()[:200] if result.stderr else "unknown error"
        raise RuntimeError(
            f"list_git_tracked_paths: git ls-files failed (exit {result.returncode}): {err}"
        )
    return result.stdout.splitlines()


def iter_repo_pack_entries(
    repo_dir: Path,
    *,
    tracked_paths: list[str] | None = None,
    exclude_paths: set[str] | None = None,
    skip_dir_prefixes: tuple[str, ...] = _FULL_REPO_SKIP_DIR_PREFIXES,
    max_file_bytes: int = _MAX_FULL_REPO_FILE_BYTES,
    include_oversized_placeholder: bool = False,
) -> tuple[list[tuple[str, str, str, str]], list[str]]:
    """Return reviewable tracked-file entries and omissions for repo packs.

    Each entry is ``(rel, exact_text, language, note)``; ``note`` stays in the
    public shape and is empty: included text is never rewritten."""
    exclude_paths = exclude_paths or set()
    tracked = tracked_paths if tracked_paths is not None else list_git_tracked_paths(repo_dir)

    entries: list[tuple[str, str, str, str]] = []
    omitted: list[str] = []
    repo_dir_resolved = repo_dir.resolve()

    for rel in tracked:
        if rel in exclude_paths:
            continue

        rel_norm = rel.replace("\\", "/")

        if rel_norm.startswith(skip_dir_prefixes):
            omitted.append(f"{rel} (excluded dir)")
            continue

        fp = repo_dir / rel

        # Reject tracked symlinks/paths that resolve outside the repo root.
        try:
            fp_resolved = fp.resolve()
            fp_resolved.relative_to(repo_dir_resolved)
        except (OSError, ValueError):
            omitted.append(f"{rel} (path escapes repository root)")
            continue

        if not fp.is_file():
            continue

        fname = fp.name.lower()
        fsuffix = fp.suffix.lower()

        if fname in _SENSITIVE_NAMES or fsuffix in _SENSITIVE_EXTENSIONS:
            omitted.append(f"{rel} (sensitive)")
            continue

        if fsuffix in _FULL_REPO_BINARY_EXTENSIONS:
            omitted.append(f"{rel} (binary/media)")
            continue

        if fname in _VENDORED_NAMES or rel_norm in _VENDORED_PATHS or any(fname.endswith(s) for s in _VENDORED_SUFFIXES):
            omitted.append(f"{rel} (vendored/minified)")
            continue

        # Size guard before content sniffer.
        try:
            size = fp.stat().st_size
        except OSError:
            omitted.append(f"{rel} (stat error)")
            continue

        if size > max_file_bytes:
            omitted.append(f"{rel} (>{max_file_bytes // 1024}KB)")
            if include_oversized_placeholder:
                entries.append((rel, f"[SKIPPED: file too large ({size} bytes)]", "", ""))
            continue

        if _is_probably_binary(fp):
            omitted.append(f"{rel} (binary content)")
            continue

        try:
            content = fp.read_text(encoding="utf-8", errors="replace")
        except Exception:
            omitted.append(f"{rel} (read error)")
            _rh().logger.warning("Could not read repo file: %s", rel, exc_info=True)
            continue

        ext = fp.suffix.lstrip(".")
        lang = ext if ext else ""
        entries.append((rel, content, lang, ""))

    return entries, omitted
