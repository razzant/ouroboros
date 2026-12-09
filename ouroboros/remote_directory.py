"""An evidence-only folder copy on a remote engine: its source folder staged on that host as plain files (#4916).

A folderless investigation (a Project without a folder, its helper able to write) works in the engine's own private
copy of a folder this computer prepared for it (``delegate_readonly_inputs``,
``delegate_directory.prepare_directory_execution``: ``workspaceKind: directory``, ``isolation: envelope``,
``scopePaths: ["."]`` unless it names a scope). On a remote engine (``RemoteEngineGateway._prepare_start``) what of
that source folder its ``scopePaths`` select (``_scoped``) travels to ``<remote_root>/<invocation>/work`` as plain
files, links that stay inside it as links, folders as folders, with no Git made of it; the start's other typed host
sources (``_host_inputs``) travel beside it under ``inputs/`` and
``refs/`` as for a staged Git copy (``remote_workspace._input_entries``). The host re-hashes everything it unpacked
against the blobs, links and entry list sent, and lists the copy's folders and owner-executable files against those
sent (``_shape``), before moving it into place (``remote_stage_mismatch``). The marker ``<folder>/.ouroboros-staged``
(``directory`` and the stage's identity, which covers all of these) is written in the private incoming folder first and
moved into place last, so a volume that fills leaves nothing behind; a later start of the same invocation reuses the
copy only when its identity is the marker's (``remote_stage_changed`` otherwise).

The engine makes its envelope from ``work`` when the run starts and removes it when the run ends; every file the run
created or changed comes back as its ``files`` work product: the run's capture brings home those bytes only, the
engine's listing naming the rest (``delegate_directory.capture_directory_result``), and the run's disposition makes
each a task file before the engine's copy is discarded (``delegate_folder_results``). One that did not come home only
for a reason that may pass waits there, named, until the owner lets it go; a withheld, unavailable or rule-named one is
a final gap that goes with the copy. Nothing is applied anywhere: the source folder and its selected
inputs here never change. The host folder is held until that result's disposition (``remote_retirement._row_hold``)
and then retired with the run's other host folders (``remote_retirement.retire_settled_copies``).
"""

from __future__ import annotations

import copy
import os
import pathlib
import posixpath
import re
import shlex
import stat
from typing import Any, Dict, List, Tuple

from ouroboros import remote_workspace as rw

_KIND = "directory"  # the marker's first line: a plain folder copy, never a staged Git baseline
_CHECK = rw.inputs_check(("work", "inputs", "refs"))  # the folder copy's files and links checked like the inputs
# The host's list of what the blobs and links do not name (``_shape``): the copy's folders and owner-executable files.
_SHAPE_CHECK = ("{ find work -type d -exec printf 'd %s\\n' {} +; "
                "find work -type f -perm -100 -exec printf 'x %s\\n' {} +; } | LC_ALL=C sort > meta/seen_shape; "
                "cmp -s meta/seen_shape meta/work_shape || { echo 'the folders or modes unpacked differ from those "
                f"sent' >&2; exit {rw.STAGE_MISMATCH_EXIT}; }}; ")


def _shape(entries: List[Tuple[str, str, Any]]) -> bytes:
    """What a folder copy's blobs and links do not name of it, which its tar carries: each of its folders (an empty one
    too) and each file its owner may execute, one line each in byte order (``_SHAPE_CHECK`` lists what was unpacked)."""
    rows = [f"d {name}" for name, kind, _ in entries if kind == "dir"]
    rows += [f"x {name}" for name, kind, source in entries
             if kind == "file" and os.lstat(pathlib.Path(source[0], *source[1])).st_mode & stat.S_IXUSR]
    return b"".join(row + b"\n" for row in sorted(row.encode("utf-8", "surrogateescape") for row in rows))


def _marker_identity(text: bytes, name: str, folder: str) -> str:
    """The identity a folder copy's marker records; "" when there is no marker. Any other marker (a staged Git
    baseline of the same key) is another copy than this start's, never reused."""
    lines = text.decode("utf-8", "replace").strip().splitlines()
    if not lines:
        return ""
    if len(lines) != 2 or lines[0].strip() != _KIND or not re.fullmatch(r"[0-9a-f]{64}", lines[1].strip()):
        raise rw._changed(name, folder)
    return lines[1].strip()


def _stage_script(folder: str) -> str:
    """Host side: unpack into a private folder, re-check every entry against what was sent, write the marker there,
    then move the folder copy and its inputs into place and the marker last: from the marker's write on, only renames
    remain, so a volume that fills leaves nothing (no start received a record to remove it by). A present marker
    means the copy exists: reported, never redone."""
    q = shlex.quote(folder)
    marker = shlex.quote(posixpath.join(folder, rw.STAGED_MARKER))
    return ("set -e; umask 077; "
            f"if [ -f {marker} ]; then cat >/dev/null; cat {marker}; exit 0; fi; "
            "command -v git >/dev/null 2>&1 || { echo 'git is not installed on this host' >&2; exit 69; }; "
            f"{rw._unpack(folder)}{_CHECK}{_SHAPE_CHECK}"
            f"printf '%s\\n' {_KIND} \"$(cat meta/identity)\" > meta/marker; cd /; "
            f"rm -rf {q}/work; mv \"$tmp/work\" {q}/work; {rw._move_inputs(folder)}"
            f"mv \"$tmp/meta/marker\" {marker}; cat {marker}")


def _chosen(scopes: Any) -> Any:
    """The selectors ``scopePaths`` names, spelled as the request sends them (``None`` for ``.`` itself or none: the
    whole folder). One the engine's scope grammar refuses (``delegate_directory._plain``) refuses this copy before
    anything is read or sent, never respelled into one it reads: a copy selects nothing the engine would not."""
    from ouroboros.delegate_directory import _plain

    chosen = {str(path) for path in scopes or ()}
    if odd := sorted(path for path in chosen if path != "." and not _plain(path)):
        raise rw._unavailable("remote_path_unsupported", f"The engine does not read the scope path {odd[0]!r}: name "
                              "the whole folder as '.', or a path in it without an empty, '.' or '..' part; nothing "
                              "was sent.")
    return None if not chosen or "." in chosen else chosen


def _scoped(entries: List[Tuple[str, str, Any]], chosen: Any) -> List[Tuple[str, str, Any]]:
    """The folder's entries its engine can take into the run's envelope under the selectors ``_chosen`` read, by the
    engine's own selector rule (``delegate_directory._selects``): a chosen path, everything under a chosen folder,
    and the folders above a chosen path, there as they are here for a future output. ``None`` keeps every entry; one
    no selector names never leaves this computer."""
    from ouroboros.delegate_directory import _ancestors, _selects

    if chosen is None:
        return entries
    above = {prefix for path in chosen for prefix in _ancestors(path)}
    return [row for row in entries if _selects(row[0][len("work/"):], chosen)
            or (row[1] == "dir" and row[0][len("work/"):] in above)]


def _note(name: str, work: str, path_map: List[Tuple[str, str]]) -> str:
    """The host fact a remote folder copy's session reads: where its tools run, which copy it works in and what
    comes back."""
    return (f"\n\nREMOTE ENGINE (host fact): this run executes on the remote engine {name!r}; its tools run on that "
            f"host. The engine makes its own private copy of {work} when the run starts and works there; when the run "
            "ends, the files you created or changed in that copy come back to the Ouroboros host as its binding "
            f"describes, and the copy is removed. {work} itself is the read-only source of that copy: what is written "
            "there is not returned.") + rw._path_map_note(path_map)


def directory_request(gateway: Any, request: Dict[str, Any], *, idempotency_key: str) -> Dict[str, Any]:
    """The request ``gateway``'s host can run for an evidence-only folder copy: what of ``scope.root`` its
    ``scopePaths`` select staged on that host as ``<remote_root>/<key>/work`` (once per invocation key), its other
    typed host sources beside it, a path map
    appended to the instructions (and to a continuation's prompt). A typed path this copy cannot name there
    (``execution.workspaceRoot``, auxiliary writable roots) refuses: nothing it owes is silently dropped."""
    from ouroboros.config import CLAUDEXOR_EPHEMERAL_SCOPE_MIN_VERSION
    from ouroboros.gateways.claudexor import engine_at_least
    from ouroboros.subagent_work_order import append_remote_workspace_note

    facts, name = gateway.tunnel, gateway.tunnel["connection"]
    if not engine_at_least(str(gateway.engine_version or ""), CLAUDEXOR_EPHEMERAL_SCOPE_MIN_VERSION):
        raise rw._unavailable("remote_engine_too_old", f"The engine on {name} predates ephemeral scopes "
                              f"({CLAUDEXOR_EPHEMERAL_SCOPE_MIN_VERSION}), so a folder copy could not be run there "
                              "without registering it; nothing was sent.")
    if refusal := rw._user_refusal(facts, name):
        raise refusal
    staged = copy.deepcopy(request)
    scope = staged.get("scope") if isinstance(staged.get("scope"), dict) else {}
    execution = staged.get("execution") if isinstance(staged.get("execution"), dict) else {}
    if execution.get("workspaceRoot") or execution.get("auxiliaryWritableRoots"):
        raise rw._unavailable("remote_directory_unsupported", "This folder copy names a working or writable root "
                              "beside its source, which a remote engine's copy cannot name; nothing was sent.")
    chosen = _chosen(execution.get("scopePaths"))
    source = str(scope.get("root") or "")
    if not source or not os.path.isdir(source) or os.path.islink(source):
        raise rw._unavailable("remote_workspace_missing", "The run names no local folder to stage on the remote "
                              f"engine's host ({source or 'none'}); nothing was sent.")
    local = pathlib.Path(source).resolve()
    folder = rw.run_folder(str(facts.get("remote_root") or ""), idempotency_key)
    work = posixpath.join(folder, "work")
    entries = [("work", "dir", ""), *_scoped(rw._folder_entries(local, "work", source), chosen)]
    shape = _shape(entries)
    inputs, input_map = rw._input_entries(staged, folder, [str(local)])
    for arcname, kind, target in entries:
        if any(ch in arcname or (kind == "link" and ch in target) for ch in ("\n", "\t")):
            raise rw._unavailable("remote_path_unsupported", f"{arcname!r} has a line break or tab in its name or "
                                  "link, which the host's content check cannot name; nothing was sent.")
    entries += inputs
    # The session's final text is whole (and an ASK's limit priced) before anything on the host is read or sent.
    append_remote_workspace_note(staged, _note(name, work, [(source, work), (str(local), work), *input_map]))
    meta = {**rw._inputs_meta(entries), "work_shape": shape}
    identity = rw._identity(_KIND.encode(), *(meta[key] for key in sorted(meta)))
    marker = posixpath.join(folder, rw.STAGED_MARKER)
    seen = _marker_identity(rw._read_marker(facts, marker, f"Reading the staged copy on {name}"), name, folder)
    created = not seen
    if created:
        feed = rw._tar_feed(None, [], [*meta.items(), ("identity", identity.encode())], members=entries)
        seen = _marker_identity(rw._send(facts, _stage_script(folder), feed, f"Staging the run copy on {name}"),
                                name, folder)
        if not seen:
            raise rw._unavailable("remote_staging_unconfirmed", f"The host {name} did not confirm the staged copy; "
                                  "nothing was started.")
    if seen != identity:
        raise rw._changed(name, folder)
    staged["scope"] = {**scope, "root": work, "ephemeral": True}
    for key in ("_host_inputs", "_prepared_copy", "_host_scratch"):
        staged.pop(key, None)
    sent = [row for row in entries if row[0].startswith("work/") and row[1] != "dir"]  # files and links, as counted
    staged["_staged_folder"] = {"folder": folder, "created": created, "identity": identity}
    staged["_sent"] = {"files": len(sent), "inputs": len(inputs),
                       "bytes": sum(os.lstat(pathlib.Path(row[2][0], *row[2][1])).st_size if row[1] == "file" else
                                    len(row[2].encode("utf-8", "surrogateescape")) for row in sent),
                       "instructions_bytes": len(str(staged.get("instructions") or "").encode("utf-8"))}
    return staged


__all__ = ["directory_request"]
