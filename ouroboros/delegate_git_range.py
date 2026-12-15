"""Materialize a read-only comparison of local commit trees or the selected worktree's staged index.

The dependency runs one way: ``delegate_readonly_inputs`` imports this renderer and hands it its
admission of a reader (``RangeAdmission``); nothing here imports that coordinator back.
"""
from __future__ import annotations

import base64
import codecs
import json
import os
import pathlib
import re
import subprocess
import tempfile
from dataclasses import replace
from typing import Any, Callable, NamedTuple

ROOTS = ("active_workspace", "system_repo")
ENDS = ("base", "head")
FIELDS = ("repository", *ENDS, "path")
STAGED_INDEX = "[staged]"  # '[' is not legal in a Git ref; this is a selector, never a revision.
FLAGS = ("--no-ext-diff", "--no-textconv", "--no-renames", "--ignore-submodules=none",
         "--submodule=short", "--no-color", "--no-relative", "-r", "--no-commit-id")
# A reader may fix the whole-patch presentation, not a narrower view or a different comparison.
PRESENTATION_DEFAULTS = {"stat": False, "name_only": False, "max_chars": 0}


class RangeAdmission(NamedTuple):
    """How the input coordinator admits one reader, for a range as for an ordinary selected file.
    Each call returns only when that reader is admitted and raises ``PermissionError`` otherwise."""
    bound_args: Callable[[Any, str, dict], dict]  # (reader, tool, args): the args as the reader's dispatch binds them
    read_binding: Callable[..., Any]  # (reader, args, *, exact, historic): the reader's own read address of one entry
    admit_source: Callable[..., None]  # (reader, binding, *, entry): read, copy, hash and the entry's introspection


def validated_range(value):
    if (not isinstance(value, dict) or not set(ENDS) <= value.keys()
            or value.keys() - {*FIELDS, "root"}):
        raise ValueError("git_range requires base and head; optional fields are root, repository and path")
    for key, item in value.items():
        if not isinstance(item, str) or "\0" in item:
            raise ValueError(f"git_range.{key} must be text without NUL")
    if value.get("root", ROOTS[0]) not in ROOTS:
        raise ValueError("git_range.root must be active_workspace or system_repo")
    for key in ENDS:
        if not value[key].strip() or any(c in value[key] for c in "\r\n"):
            raise ValueError(f"git_range.{key} must be a local commit revision or {STAGED_INDEX}")
    path = value.get("path", "")
    if path:
        _relative_entry(path)
    return dict(value)


def _relative_entry(name):
    """Map a Git path only when the host can name the same directory entry."""
    path = pathlib.PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("git_range.path must be a literal repository-relative path")
    if os.name == "nt" and any(_unsafe_win_part(part) for part in path.parts):
        raise ValueError("git_range path has no unambiguous Windows spelling")
    return path


def _unsafe_win_part(part):
    return (part.endswith((" ", ".")) or pathlib.PureWindowsPath(part).is_reserved()
            or re.search(r'[<>:"\\|?*\x00-\x1f\ud800-\udfff]', part) is not None)


def reader_root(reader, root, path):
    """A receiving ``reader``'s own name for the place its selecting caller names ``root``. The two repository roots
    are each reader's own spelling (a body candidate is its author's ``system_repo``, and the folder of a child started
    in it or inheriting it); every other root keeps its name. The label stays wherever this reader's root of that name
    holds ``path`` (one folder can carry both names, and a grant may name one of them); elsewhere this reader's other
    repository root answers where it holds the path, as its own reads (inherited folders included) would reach it."""
    from ouroboros.tool_access import path_is_relative_to, profile_readable_root_paths

    if root not in ROOTS:
        return root
    own = [(label, base) for label, base in profile_readable_root_paths(reader) if label in ROOTS]
    held = {label for label, base in own if path_is_relative_to(path, base)}
    if not held:
        listed = ", ".join(dict.fromkeys(f"{label}={base}" for label, base in own)) or "none"
        raise ValueError(f"{path} (the selector's {root}) is in no repository root the receiving child reads "
                         f"({listed}); start it with workspace_root=<that folder>, or select a copy it can read")
    return root if root in held else held.pop()


def _admit_path(readers, source, name, admission):
    from ouroboros.presence_authority import presence_ceiling_from_context
    from ouroboros.tool_access import build_resolved_resource_binding, decide_tool_access
    from ouroboros.tools.registry_core import PRESENCE_RESOURCE_BLOCKED, _presence_binding_allowed

    binding, scopes = source
    repo = binding.repository_path
    entry = repo / _relative_entry(name)
    physical = entry.resolve(strict=False)
    if not physical.is_relative_to(repo):
        raise ValueError("git_range path escapes the selected repository")
    for reader, (root, fixed) in zip(readers, scopes):
        read = admission.read_binding(reader, {"root": root, "path": str(entry)}, exact=physical, historic=True)
        # A range carries inherited source bytes, not a VCS grant for the
        # recipient. In the absence of fixed VCS args, its read address supplies
        # the scope coordinates, including any inherited workspace.
        coords = fixed or (read if read.root == root else build_resolved_resource_binding(
            reader, root=root, operation="read", path=str(entry), literal=True))
        vcs = replace(coords, operation="vcs", repository_path=repo, target_path=entry)
        decision = decide_tool_access(profile=vcs.profile, root=vcs.root, operation="vcs")
        if not decision.allow:
            raise PermissionError(decision.reason)
        if (not _presence_binding_allowed(reader, vcs)
                or (physical != entry and presence_ceiling_from_context(reader) is not None)):
            raise PermissionError(PRESENCE_RESOURCE_BLOCKED)
        admission.admit_source(reader, read, entry=entry)


def _exactly(value, expected):
    """Equal and of one JSON type: 0, "0" and False are not each other."""
    return type(value) is type(expected) and value == expected


def _comparison_args(spec):
    """Admit the same two sources in either order. For an index endpoint the VCS reader must be
    allowed to compare *staged* bytes to the named commit, not a worktree or a committed range."""
    base, head = spec["base"], spec["head"]
    staged = STAGED_INDEX in (base, head)
    if staged:
        base, head = next((ref for ref in (base, head) if ref != STAGED_INDEX), ""), ""
    return {"action": "diff", "base": base, "head": head, "staged": staged, **PRESENTATION_DEFAULTS}


def range_binding(readers, spec, admission):
    """Use the selecting caller's VCS repository, intersected with both readers' permissions."""
    from ouroboros import work_domain
    from ouroboros.tool_access import build_resolved_resource_binding
    from ouroboros.tools.registry_core import PRESENCE_RESOURCE_BLOCKED
    from ouroboros.tools.tool_resolution import _build_builtin_target_binding
    from ouroboros.workspace_executor import executor_ref_from_ctx

    ctx = readers[0]
    executor = executor_ref_from_ctx(ctx)
    if work_domain.managed() or (executor and executor.kind == "docker_exec"):
        raise ValueError("git_range is unavailable in a managed or Docker work domain")
    # A reader that restates a default only says what is already so: it narrows nothing and fixes no scope.
    comparison = _comparison_args(spec)
    bindings = []
    for reader in readers:
        bound = admission.bound_args(reader, "vcs_read", comparison)
        fixed = {key: value for key, value in bound.items() if key not in comparison}
        if (not all(_exactly(bound.get(key), value) for key, value in comparison.items())
                or fixed.keys() - {"root", "repository", "path"}
                or not all(isinstance(value, str) for value in fixed.values())):
            raise PermissionError(PRESENCE_RESOURCE_BLOCKED)
        bindings.append(fixed)
    root = spec.get("root", ROOTS[0])
    repository = pathlib.Path(spec.get("repository", ""))
    if os.name == "nt" and any(_unsafe_win_part(part) for part in repository.parts if part != repository.anchor):
        raise ValueError("git_range repository has no unambiguous Windows spelling")
    binding = build_resolved_resource_binding(ctx, root=root, operation="vcs", path=str(repository), literal=True)
    repo = binding.target_path
    if not repo.is_dir() or not (repo / ".git").exists():
        raise ValueError("git_range.repository must name a Git worktree inside the selected root")
    binding = replace(binding, repository_path=repo)
    path = spec.get("path", "")
    entry = repo / _relative_entry(path)
    scopes = []
    for reader, fixed in zip(readers, bindings):
        selected, own = None, root if reader is ctx else reader_root(reader, root, repo)  # each reader's own name
        if fixed:
            selected = _build_builtin_target_binding(reader, "vcs_read", {
                **comparison, "root": own, "repository": str(repo), "path": str(entry) if path else "", **fixed,
            })
            if selected.repository_path != repo or selected.target_path != entry:
                raise PermissionError(PRESENCE_RESOURCE_BLOCKED)
        scopes.append((own, selected))  # read under the reader's own name; a fixed VCS grant keeps its own
    source = (binding, scopes)
    # Admit the scope itself, not every protected descendant: changed entries are checked individually below.
    _admit_path(readers, source, path, admission)
    return source


def _same_directory(reported, repo):
    """Whether Git's own report names the admitted worktree itself (device and inode, not a spelling
    that case, links or short names can vary). An identity that cannot be read proves nothing."""
    try:
        left, right = os.stat(reported), os.stat(repo)
    except (OSError, ValueError):
        return False
    return bool(left.st_ino and right.st_ino) and os.path.samestat(left, right)


def _write_git(repo, args, dest, overrides, *, operation, failure_hint=""):
    from ouroboros.config import GIT_READ_CAPTURE_TIMEOUT_SEC
    from ouroboros.tools.vcs_read import _read_git_command

    cmd, env = _read_git_command(args)
    with tempfile.TemporaryFile() as err, dest.open("xb") as out:
        done = subprocess.run(cmd, cwd=repo, env={**env, **overrides}, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                              timeout=GIT_READ_CAPTURE_TIMEOUT_SEC)
        if done.returncode:
            if failure_hint:
                raise ValueError(f"git_range {operation} failed (exit {done.returncode}): {failure_hint}")
            err.seek(0)
            detail = err.read(4096).decode("utf-8", "replace") or f"exit {done.returncode}"
            raise ValueError(f"git_range {operation} failed: {detail}")


def _write_diff(repo, args, dest, *, objects=None):
    # Compare tree bytes, never consult the live index. Both passes see the same private objects.
    _write_git(repo, ["diff-tree", *FLAGS, "-O", os.devnull, *args], dest,
               {**(objects or {}), "GIT_INDEX_FILE": str(dest.parent / "unused-index")}, operation="diff")


def _without_git_lf(raw):
    return raw.removesuffix(b"\r\n" if os.name == "nt" and raw.endswith(b"\r\n") else b"\n")


def _repository_path(repo, name):
    from ouroboros.tools.vcs_read import _capture_read_git

    found = _capture_read_git(repo, ["rev-parse", "--git-path", name])
    location = _without_git_lf(found.stdout)
    if found.returncode or getattr(found, "stdout_omitted", 0) or location == found.stdout or not location:
        raise ValueError(f"git_range cannot locate the selected worktree's {name}")
    return repo / os.fsdecode(location)


def _staged_tree(repo, scratch):
    """Serialize Git's whole staged index without taking the author's index lock or adding refs.

    The private index retains sparse and split entries for Git to interpret. Disable creation of a
    new shared index in the real Git directory. Existing shared bases are read in place; Git can
    refresh their timestamps. New tree objects live only for these two diff passes, with the real
    object store an alternate. The retained comparison does not need a long-lived Git object pin.
    """
    from ouroboros.artifacts import copy_artifact_file

    index, output = scratch / "staged-index", scratch / "staged.oid"
    # Missing, unreadable or changing index bytes never mean an empty index.
    copy_artifact_file(_repository_path(repo, "index"), index, clone=False, mode=0o600)
    store = str(_repository_path(repo, "objects"))
    if os.pathsep in store:
        # Git accepts one C-quoted alternate; JSON's \u escapes are not Git quoting.
        store = '"' + re.sub(r'["\\\x00-\x1f\x7f]', lambda m: f"\\{ord(m[0]):03o}", store) + '"'
    objects = {"GIT_OBJECT_DIRECTORY": str(scratch / "objects"), "GIT_ALTERNATE_OBJECT_DIRECTORIES": store}
    (scratch / "objects").mkdir()
    # Whole-index diagnostics can name unadmitted paths and object IDs outside the selection.
    _write_git(repo, ["-c", "core.splitIndex=false", "write-tree"], output,
               {**objects, "GIT_INDEX_FILE": str(index)}, operation="staged write-tree",
               failure_hint="Check that the selected worktree's index is readable and fully merged before retrying.")
    with output.open("rb") as stream:
        raw = stream.read(67)  # full SHA-1/SHA-256 plus one terminator, never a prefix of an oid
    oid = _without_git_lf(raw)
    if oid == raw or not re.fullmatch(rb"(?:[0-9a-f]{40}|[0-9a-f]{64})", oid):
        raise ValueError("git_range staged index did not produce one root tree id")
    return oid.decode("ascii"), objects


def _nul_fields(stream):
    pending = b""
    while chunk := stream.read(65536):
        *fields, pending = (pending + chunk).split(b"\0")
        yield from fields
    if pending:
        raise ValueError("incomplete git_range name-status record")


_UNREADABLE = r"\x00-\x08\x0b-\x1f\x7f-\x9f\u2028\u2029\udc80-\udcff"
_UNREADABLE_TEXT = re.compile(f"[{_UNREADABLE}]")
_ESCAPED_TEXT = re.compile(r"\\|" + _UNREADABLE_TEXT.pattern)


def _decode_chunks(src):
    decoder = codecs.getincrementaldecoder("utf-8")(errors="surrogateescape")
    while chunk := src.read(65536):
        yield decoder.decode(chunk)
    yield decoder.decode(b"", final=True)


def _escape_patch_char(match):
    char = match[0]
    return r"\\" if char == "\\" else "".join(f"\\x{b:02x}" for b in char.encode("utf-8", "surrogateescape"))


def _text_view(patch):
    """Keep LF and readable UTF-8; escape only controls, malformed bytes and literal backslashes."""
    with patch.open("rb") as src:
        if not any(_UNREADABLE_TEXT.search(chunk) for chunk in _decode_chunks(src)):
            return None
        src.seek(0)
        view = patch.with_suffix(".patch.txt")
        with view.open("xb") as out:
            for chunk in _decode_chunks(src):
                out.write(_ESCAPED_TEXT.sub(_escape_patch_char, chunk).encode("utf-8"))
    return view, {"name": view.name, "encoding": "utf8-byte-escapes-v1",
                  "inverse": "Join the UTF-8 source without read_file's display numbering; then scan left to right: "
                             "two backslashes give one literal backslash; backslash-x plus two hex digits gives "
                             "one byte; all other text gives its UTF-8 bytes. Preserve whitespace and final LF."}


def materialize_range(readers, source, spec, dest, admission):
    """Write complete files; only their small selection rows travel in the task/request."""
    from ouroboros.artifacts import stream_artifact_file
    from ouroboros.tools.vcs_read import _capture_read_git, _object

    binding, _scopes = source
    repo = binding.repository_path
    found = _capture_read_git(repo, ["rev-parse", "--show-toplevel"])
    toplevel = _without_git_lf(found.stdout)
    if (found.returncode or getattr(found, "stdout_omitted", 0) or toplevel == found.stdout
            or not _same_directory(os.fsdecode(toplevel), repo)):
        raise ValueError("git_range.repository must name the Git worktree root")
    revisions = {}
    commits = {}
    for key in ENDS:
        ref = spec[key]
        if ref == STAGED_INDEX:
            commits[key] = None
            continue
        if ref not in revisions:
            revisions[ref] = _object(repo, ref, "commit", field=key, reject_warnings=True)
        commits[key] = revisions[ref]
    trees = {key: _object(repo, oid, "tree") for key, oid in commits.items() if oid is not None}
    path = spec.get("path", "")
    dest.mkdir()
    frozen, diff_options = {**commits, "path": path}, {}
    if staged := [key for key in ENDS if commits[key] is None]:
        oid, objects = _staged_tree(repo, dest)
        trees.update(dict.fromkeys(staged, oid))
        frozen.update(dict.fromkeys(staged, oid))
        frozen["kinds"] = {key: "staged_index" if key in staged else "commit" for key in ENDS}
        diff_options = {"objects": objects}
    literal = pathlib.PurePosixPath(path).as_posix()
    ends = [trees["base"], trees["head"], "--", *([f":(top,literal){literal}"] if literal != "." else [])]
    names, patch, manifest = (dest / name for name in ("status.z", "range.patch", "range.json"))
    _write_diff(repo, ["--name-status", "-z", *ends], names, **diff_options)
    identity = {"root": binding.root, "repository": str(repo), "path": path, "commits": commits, "trees": trees}
    if staged:
        identity["kinds"] = frozen["kinds"]
    products = [manifest, patch]
    with manifest.open("w", encoding="utf-8", newline="\n") as out, names.open("rb") as src:
        out.write(json.dumps({**identity, "requested": spec}, ensure_ascii=True)[:-1] + ', "changes": [\n')
        fields = iter(_nul_fields(src))
        first = True
        for status in fields:
            raw = next(fields, None)
            if status not in (b"A", b"D", b"M", b"T") or not raw:
                raise ValueError("invalid git_range two-field name-status record")
            name = os.fsdecode(raw)
            if _relative_entry(name).as_posix() != name:
                raise ValueError("git_range historical path has no literal filesystem spelling")
            _admit_path(readers, source, name, admission)
            change = {"status": status.decode("ascii")}
            try:
                change["path"] = raw.decode("utf-8")
            except UnicodeDecodeError:
                change["path_base64"] = base64.b64encode(raw).decode("ascii")
            if not first:
                out.write(",\n")
            first = False
            json.dump(change, out)
        _write_diff(repo, ["--patch", "--binary", "--full-index", "--src-prefix=a/", "--dst-prefix=b/", *ends], patch,
                    **diff_options)
        info = {"name": patch.name, **stream_artifact_file(patch)}
        if text_view := _text_view(patch):
            view, info["text_view"] = text_view
            products.append(view)
        out.write('\n], "patch": ' + json.dumps(info) + '}\n')
    _caller, (read_as, _fixed) = source[1]  # the receiving reader's own name for the repository (``reader_root``)
    return [{"root": binding.root, "path": product.name, "source": str(repo), "git_range": frozen,
             **({"read_as": read_as} if read_as != binding.root else {}), "_origin": product} for product in products]


def range_span(spec, *, abbreviated=False):
    """Legacy commit captions may be short; a staged receipt names both full typed endpoints."""
    kinds = spec.get("kinds") or {}
    labels = []
    for key in ENDS:
        oid = str(spec.get(key))
        labels.append(f"staged index {oid}" if kinds.get(key) == "staged_index" else
                      oid[:12] if abbreviated and not kinds else oid)
    return "..".join(labels)
