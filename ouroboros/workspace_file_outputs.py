"""Verified file results beside workspace.patch; temporary preparation owns no state."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from datetime import datetime
from hashlib import sha256
import json
import logging
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import tempfile
from uuid import uuid4
import zipfile

from ouroboros import work_domain
from ouroboros.force_remove import force_rmtree
from ouroboros.git_observation import (
    _regular_stamp, host_git_env, native_preimage_dirs, raw_blob_digest, raw_blob_side,
)


log = logging.getLogger(__name__)


def _path(root, relative):
    from ouroboros.confined_files import relative_parts
    from ouroboros.platform_layer import IS_WINDOWS

    rel = PurePosixPath(relative)
    if not relative or rel.is_absolute() or ".." in rel.parts or "\\" in relative or (
            IS_WINDOWS and not relative_parts(relative)):
        raise ValueError(f"invalid file-result path: {relative!r}")
    path = Path(root) / relative
    try:  # a work target by its spelling (its links are the work domain's to resolve), any other resolved as before
        inside = work_domain.settle(path.parent).is_relative_to(work_domain.settle(root))
    except RuntimeError as exc:  # a symlink loop above the name before Python 3.13
        raise ValueError(f"file-result path cannot be resolved: {relative!r}: {exc}") from exc
    if not inside:
        raise ValueError(f"file-result path escapes target: {relative!r}")
    return path


def _side(path):
    from ouroboros.artifacts import stream_artifact_file
    work = work_domain.is_work(path)  # a work path's identity through the confined intake, never a service open
    try:
        mode = (work_domain.lstat(path) if work else path.lstat()).st_mode
    except (FileNotFoundError, NotADirectoryError):
        return None
    if stat.S_ISLNK(mode):
        link = work_domain.readlink(path) if work else os.readlink(path)
        data = os.fsencode(link)
        return {"kind": "symlink", "link_target": link, "size": len(data),
                "sha256": sha256(data).hexdigest(), "mode": stat.S_IMODE(mode)}
    if not stat.S_ISREG(mode):
        raise ValueError(f"file-result path is not a file or symlink: {path}")
    if work:
        measured = work_domain.measure(path)
    else:
        measured = stream_artifact_file(path)
    return {"kind": "file", **measured, "mode": stat.S_IMODE(mode)}


UNAPPLIED_FILE_ARTIFACT = "workspace_unapplied_file"
_BACKSLASH_REASON = "backslash in file-result path; not applied"


def _unapplied_name(relative, digest):
    key = sha256(relative.encode("utf-8", "surrogateescape") + b"\0" + bytes.fromhex(digest)).hexdigest()
    return f"unapplied-{key}.bin"


def _backslash_postimage(root, relative, artifact_dir=None):
    """Read a literal source name, never a target. Only opaque names reach the artifact store."""
    from ouroboros.artifacts import copy_artifact_file, stream_artifact_file
    from ouroboros.confined_files import confined_directory, native_name
    from ouroboros.utils import file_identity

    parts = relative.split("/")
    if not all(map(native_name, parts)):
        raise ValueError(f"invalid file-result source path: {relative!r}")
    leaf = parts[-1]
    try:
        with ExitStack() as stack:
            if spelling := work_domain.work_spelling(Path(root) / relative):
                held, leaf = stack.enter_context(work_domain._confined_parent(spelling))
            else:
                held = stack.enter_context(confined_directory(root, parts[:-1]))
            seen = os.stat(leaf, dir_fd=held.handle, follow_symlinks=False)
            mode = stat.S_IMODE(seen.st_mode)
            if stat.S_ISLNK(seen.st_mode):
                link = os.readlink(leaf, dir_fd=held.handle)
                if file_identity(os.stat(leaf, dir_fd=held.handle, follow_symlinks=False)) != file_identity(seen):
                    raise OSError("file-result link changed while reading")
                raw = os.fsencode(link)
                return {"kind": "symlink", "link_target": link, "mode": mode,
                        "size": len(raw), "sha256": sha256(raw).hexdigest()}
            handle, opened = held.open_for_read(leaf)
            with handle as source:
                if file_identity(opened) != file_identity(seen):
                    raise OSError("file-result source changed before reading")
                measured = stream_artifact_file(source)
                side = {"kind": "file", "mode": stat.S_IMODE(opened.st_mode), **measured}
                if artifact_dir is not None:
                    side["name"] = _unapplied_name(relative, side["sha256"])
                    copy_artifact_file(source, artifact_dir / side["name"], expected=measured, mode=0o600)
                if file_identity(os.stat(leaf, dir_fd=held.handle, follow_symlinks=False)) != file_identity(opened):
                    raise OSError("file-result source changed while reading")
                return side
    except FileNotFoundError:
        if artifact_dir is not None:
            # The caller knows whether it observed a deletion or expected bytes.
            raise
        return None


def retain_unapplied_file(root, relative, artifact_dir, *, present):
    """Bind the omitted path to a recovery-only postimage. An expected file that vanished fails capture."""
    try:
        side = _backslash_postimage(root, relative, artifact_dir) if present else None
    except (OSError, ValueError) as exc:
        raise OSError(f"could not retain file result {relative!r}: {exc}") from exc
    return {"path": relative, "reason": _BACKSLASH_REASON, "unapplied_postimage": side}


def unapplied_file_artifacts(manifest):
    """The opaque members named by the exclusion rows, never paths for staging or apply."""
    from ouroboros.workspace_patch_rules import unapplied_file_rows

    for row in unapplied_file_rows(manifest):
        relative, side = row["path"], row["unapplied_postimage"]
        _validate_side(side)
        if side and side["kind"] == "file":
            name = side.get("name")
            if name != _unapplied_name(relative, side["sha256"]):
                raise ValueError(f"invalid recovery artifact for {relative!r}")
            yield {"kind": UNAPPLIED_FILE_ARTIFACT, "name": name, "size": side["size"], "sha256": side["sha256"]}


def verify_unapplied_file_artifacts(manifest, artifact_dir):
    """Verify the recovery bytes before an unversioned consumer can release the copy."""
    from ouroboros.artifacts import stream_artifact_file
    from ouroboros.confined_files import confined_directory

    for artifact in unapplied_file_artifacts(manifest):
        with confined_directory(artifact_dir) as held, held.open_for_read(artifact["name"])[0] as source:
            stream_artifact_file(source, expected=artifact)


def _git_side(root, base_ref, relative):
    if base_ref == "(unborn)":
        return None
    entry = work_domain.run(["git", "ls-tree", "-z", base_ref, "--", f":(literal){relative}"],
                            cwd=root, capture_output=True, check=True).stdout
    if not entry:
        return None
    mode, kind, oid = entry.split(b"\t", 1)[0].split()
    if kind != b"blob":
        raise ValueError(f"unsupported Git file-result baseline: {relative}")
    return _git_blob_side(root, f"{mode.decode('ascii')} {oid.decode('ascii')}")


def staged_removal_sources(root, git, head, stage):
    """Observe only staged removals still on disk and entering the native copy, before Git normalizes them."""
    from ouroboros.tools.patch_staging import beyond_symlink
    from ouroboros.workspace_patch_rules import _sensitive_untracked_reason

    removed = git("diff-index", "--cached", "--no-renames", "--diff-filter=D", "--name-only", "-z", head, "--")
    names = set(removed.decode("utf-8", "surrogateescape").split("\0")) & set(stage)
    result = {}
    for name in sorted(names):
        path = root / name
        if "\\" in name or _sensitive_untracked_reason(name) or beyond_symlink(root, name):
            continue
        try:
            stamp = _regular_stamp(work_domain.lstat, path, symlinks=True)
            side = _side(path) if stamp else None
        except (OSError, ValueError):
            side, stamp = None, ()  # only a return that needs this observation is blocked
        result[name] = (side, stamp)
    return result


def finish_staged_removal_sources(target, checkout, observations, receipts):
    """A returned file compares to the real checkout here, and to the real source there."""
    for name, (source, stamp) in observations.items():
        try:
            same = bool(stamp) and stamp == _regular_stamp(work_domain.lstat, target / name, symlinks=True)
            checked_out = _side(_path(checkout, name)) if same else None
        except (OSError, ValueError):
            checked_out = None
        receipts[name] = (source, checked_out) if source and checked_out else None


def observe_native_preimages(root, git, head, stage, unchanged):
    """Measure raw source bytes before staging, even for a small input that may become a large result."""
    from ouroboros.workspace_patch_rules import _sensitive_untracked_reason

    removed = staged_removal_sources(root, git, head, stage) if head else {}
    paths = [name for name in stage if name not in removed and name not in unchanged and "\\" not in name
             and not _sensitive_untracked_reason(name)]
    observed = {}
    try:
        object_format = ("sha256" if len(head) == 64 else "sha1") if head else (
            git("rev-parse", "--show-object-format").strip().decode("ascii") if paths else "")
    except (OSError, ValueError, subprocess.SubprocessError):
        return removed, unchanged, observed
    if object_format not in {"sha1", "sha256"}:
        return removed, unchanged, observed
    for directory, lstat, names in native_preimage_dirs(root, paths):
        for name, leaf in names:
            try:
                stamp = _regular_stamp(lstat, leaf, symlinks=True)
                if not stamp:
                    continue
                if stat.S_ISLNK(stamp[2]):
                    side = _side(root / name)
                    if not side or side["kind"] != "symlink":
                        continue
                    digest = raw_blob_digest(object_format, side["size"])
                    digest.update(os.fsencode(side["link_target"]))
                    raw_oid = digest.hexdigest().encode("ascii")
                else:
                    raw_oid, side = raw_blob_side(directory, leaf, stamp, object_format)
                observed[name] = stamp, raw_oid, side
            except (OSError, ValueError):
                continue  # A locked or changing leaf does not disturb its siblings' observations.
    return removed, unchanged, observed


def finish_native_preimages(target, checkout, inventory, observations):
    """Sparse, dispatch-bound evidence: omitted = measured Git equality, null = no proof."""
    removed, unchanged, observed = observations
    receipts, raw, entries = {}, {}, {}
    finish_staged_removal_sources(target, checkout, removed, receipts)
    for row in inventory.split(b"\0"):
        meta, sep, path_bytes = row.partition(b"\t")
        if not sep:
            continue
        mode, kind, oid = meta.split()
        name = path_bytes.decode("utf-8", "surrogateescape")
        if kind == b"blob" and name not in removed and name not in unchanged:
            raw[name] = None
            if name in observed:
                entries[name] = mode, oid
    for _, lstat, names in native_preimage_dirs(target, entries):
        for name, leaf in names:
            stamp, raw_oid, side = observed[name]
            mode, oid = entries[name]
            try:
                if stamp != _regular_stamp(lstat, leaf, symlinks=True):
                    continue
                if side["kind"] == "symlink":
                    if not _matches(_side(target / name), side):
                        continue
                    git_mode = b"120000"
                else:
                    git_mode = b"100755" if stamp[2] & 0o111 else b"100644"
                if (git_mode, raw_oid) == (mode, oid):
                    del raw[name]
                else:
                    raw[name] = side
            except (OSError, ValueError):
                pass  # Only a file-reference return needing this path cannot apply.
    return {"received_git_preimages": receipts, "git_file_preimages": raw}


def file_return_sources(binding, paths):
    """Source sides for exact file rows; only staged removals also need a checkout side."""
    sources = binding.get("git_file_preimages")
    result = {name: (sources[name],) for name in paths if sources.get(name)} if isinstance(sources, dict) else {}
    result.update(binding.get("received_git_preimages") or {})
    return result


def _git_blob_side(root, entry):
    """Compare an exact file-result preimage with a raw Git entry, without invoking a clean filter."""
    if entry is None:
        return None
    mode, oid = entry.split()
    if mode not in {"100644", "100755", "120000"}:
        raise ValueError(f"unsupported Git file-result entry mode: {mode}")
    from ouroboros.artifacts import stream_artifact_file
    with tempfile.TemporaryFile() as blob:
        work_domain.run(["git", "cat-file", "blob", oid], cwd=root,
                        stdout=blob, stderr=subprocess.PIPE, check=True)
        result = {**stream_artifact_file(blob), "mode": stat.S_IMODE(int(mode, 8))}
        if mode == "120000":
            blob.seek(0)
            result.update(kind="symlink", link_target=os.fsdecode(blob.read()))
        else:
            result["kind"] = "file"
        return result


def _matches(actual, expected, *, exact_mode=False):
    if actual is None or expected is None:
        return actual is expected
    keys = ("kind", "size", "sha256", "link_target")
    return (all(actual.get(key) == expected.get(key) for key in keys)
            and (actual["kind"] == "symlink" or (
                actual["mode"] == expected["mode"] if exact_mode else
                bool(actual["mode"] & 0o111) == bool(expected["mode"] & 0o111))))


def _validate_side(side):
    if side is None:
        return
    if (not isinstance(side, dict) or side.get("kind") not in {"file", "symlink"} or not isinstance(side.get("mode"), int)
            or not 0 <= side["mode"] <= 0o7777 or not isinstance(side.get("size"), int)
            or side["size"] < 0 or len(side.get("sha256", "")) != 64):
        raise ValueError("file-result side has no complete identity")
    if side["kind"] == "symlink":
        data = os.fsencode(side["link_target"])
        if sha256(data).hexdigest() != side["sha256"] or len(data) != side["size"]:
            raise ValueError("file-result symlink identity mismatch")


def _archive_files(records, cap_dir, locations=None):
    """Resolve relocated artifact records by their capture-local names and identities."""
    from ouroboros.artifacts import stream_artifact_file
    files = {}
    archives = {}
    for record in records:
        name = record.get("name", "")
        if Path(name).name != name or not name:
            raise ValueError("file-result artifact has an invalid name")
        artifact = _path(cap_dir, name) if locations is None else locations[name]
        if locations is not None and artifact.resolve(strict=False) != artifact:
            raise ValueError("verified file-result placement changed")
        if artifact.is_symlink() or not record.get("sha256") or "size" not in record:
            raise ValueError("file-result artifact has no exact capture identity")
        stream_artifact_file(artifact, expected=record)
        archives[name] = artifact
    for record in records:
        if record.get("kind") != "workspace_file_outputs_manifest":
            continue
        ledger = json.loads(archives[record["name"]].read_text(encoding="utf-8"))
        archive = archives.get(ledger["zip_name"])
        if archive is None:
            raise ValueError("file-result archive is missing")
        with zipfile.ZipFile(archive) as zipped:
            names = zipped.namelist()
            expected_names = [row["path"] for row in ledger["files"]]
            if len(set(names)) != len(names) or sorted(names) != sorted(expected_names):
                raise ValueError("file-result archive does not match its complete manifest")
        for row in ledger["files"]:
            relative = row["path"]
            _path(cap_dir, relative)
            if relative in files:
                raise ValueError(f"duplicate file-result path: {relative}")
            files[relative] = {**row, "archive_path": str(archive), "member": relative}
    return files


def received_diff_index(stack, root, base_ref, *, restore, omit, unchanged):
    """One private index. Restore tracked membership only for Git returns; omit file results on both sides."""
    from ouroboros.tools.patch_staging import private_index_environment, git_records, stage_index_info

    env = stack.enter_context(private_index_environment(root, private_objects=bool(omit),
                                                        prefix="ouroboros-raw-capture-"))

    def git(*args, stdin=None):
        return work_domain.run(["git", "-c", "core.splitIndex=false", *args], cwd=str(root), env=env,
                               capture_output=True, check=True, input=stdin, timeout=30).stdout

    def paths(names):
        return b"".join(p.encode("utf-8", "surrogateescape") + b"\0" for p in sorted(names))

    remove = ("update-index", "-z", "--force-remove", "--stdin")
    if omit:
        git("read-tree", base_ref)
        git(*remove, stdin=paths(omit))
        base_ref_for_diff = git("write-tree").decode("ascii").strip()
    else:
        base_ref_for_diff = base_ref
    index = Path(env["GIT_INDEX_FILE"])
    raw = work_domain.run(["git", "rev-parse", "--git-path", "index"], cwd=str(root),
                          env=host_git_env(), capture_output=True, check=True, timeout=30).stdout
    live = root / os.fsdecode(raw.rstrip(b"\r\n"))
    if work_domain.is_file(live):
        work_domain.copy_file(live, index)
    else:
        git("read-tree", "--empty")
    if omit:
        git(*remove, stdin=paths(omit))
    if restore:
        missing = set(restore) - {raw.decode("utf-8", "surrogateescape")
                                  for raw in git_records(git, ["ls-files", "-z"], restore)}
        entries = {}
        for row in git_records(git, ["ls-tree", "-r", "-z", base_ref], missing):
            meta, _, raw_path = row.partition(b"\t")
            if (path := raw_path.decode("utf-8", "surrogateescape")) in missing:
                mode, _, oid = meta.decode("ascii").split()
                entries[path] = f"{mode} {oid}"
        stage_index_info(git, entries)
    if unchanged:
        git("update-index", "-z", "--assume-unchanged", "--stdin", stdin=paths(unchanged))
    return base_ref_for_diff, env


def changed_file_inputs(root, file_baseline, *, base_ref=None, received=(), received_preimages=None,
                        source_preimages=None, base_paths=None):
    """Compare selected inputs with their copied-file or original Git preimages."""
    if not isinstance(file_baseline, dict):
        raise ValueError("snapshot file baseline is not a path map")
    if received and not base_ref:
        raise ValueError("received file inputs require their original Git basis")
    changed = []
    for relative in [*file_baseline, *sorted(set(received) - file_baseline.keys())]:
        copied = relative in file_baseline
        if copied:
            source = before = file_baseline[relative]
        elif relative in (source_preimages or {}):
            if not (pair := source_preimages[relative]):
                raise ValueError(f"original staged-removal preimage unavailable: {relative}")
            source, before = pair
        else:
            source = before = _git_side(root, base_ref, relative) if base_paths is None or relative in base_paths else None
        _validate_side(before)
        after = _backslash_postimage(root, relative) if "\\" in relative else _side(_path(root, relative))
        if not _matches(after, before, exact_mode=copied):
            changed.append(relative)
            if not copied and received_preimages is not None:
                received_preimages[relative] = source
    return changed


def capture_file_output_changes(root, base_ref, paths, records, cap_dir, *, file_baseline=None,
                                received_preimages=None, source_preimages=None, git_references=None):
    """Bind archived postimages and exact Git or copied-file preimages."""
    file_baseline = file_baseline or {}
    files = _archive_files(records, cap_dir)
    changes = []
    git_references = git_references or {}
    for relative in sorted(set(paths)):
        after = _side(_path(root, relative))
        if after and after["kind"] == "file":
            captured = files.get(relative)
            if not captured or any(after[key] != captured[key] for key in ("size", "sha256")):
                raise OSError(f"file-result changed after capture: {relative}")
        if relative in file_baseline:
            before = file_baseline[relative]
        elif relative in git_references:
            before = git_references[relative]
        elif received_preimages is not None and relative in received_preimages:
            before = received_preimages[relative]
        else:
            before = _git_side(root, base_ref, relative)
        _validate_side(before)
        from_source = (relative in git_references or
                       relative in (source_preimages or {}) and relative in (received_preimages or {}))
        changes.append({"path": relative, "before": before, "after": after,
                        **({"git_source_preimage": True} if from_source else {})})
    if set(files) != {row["path"] for row in changes if row["after"] and row["after"]["kind"] == "file"}:
        raise OSError("file-result types changed after capture")
    return changes


def _capture_file_results(root, base_ref, artifact_dir, file_baseline, output_paths, large_tracked, captured_inputs,
                         excluded, tracked_excluded, errors, *, tracked, received_preimages, source_preimages,
                         base_paths, dispatch_preimages):
    """File-route paths partition here, before ZIP and change rows can name an apply target."""
    from ouroboros.artifacts import copy_directory_to_task_artifacts

    outputs, retained, changes = [], [], []
    if errors:
        return outputs, retained, changes
    portable, promoted = [], set()
    exclusions = {row["path"]: row for row in [*excluded, *tracked_excluded]}
    tracked_rows = {row["path"] for row in tracked_excluded}
    members, tracked = set(output_paths), set(tracked)
    try:
        for rel in sorted(members.union(large_tracked, captured_inputs)):
            if "\\" not in rel:
                portable.append(rel)
                continue
            row = retain_unapplied_file(root, rel, artifact_dir,
                                        present=rel in members or work_domain.kind(root / rel) != "missing")
            if rel in exclusions:
                record = exclusions[rel]
                record.update(row)
                # A staged removal in the diff can also be listed as an untracked file on disk.
                if rel in tracked and rel not in tracked_rows:
                    tracked_excluded.append(record)
                    promoted.add(rel)
            else:
                (tracked_excluded if rel in tracked else excluded).append(row)
            retained.extend({**item, "path": str(artifact_dir / item["name"]), "immutable": True}
                            for item in unapplied_file_artifacts({"untracked_excluded": [row]}))
        if selected := [root / rel for rel in portable if rel in members]:
            outputs = copy_directory_to_task_artifacts(None, root, kind="workspace_file_outputs",
                                                      artifact_dir=artifact_dir, member_paths=selected)
        if portable:
            raw = dispatch_preimages
            if not isinstance(raw, dict):  # Native bindings without the raw map do not prove Git equality.
                raw = dict.fromkeys(p for p in large_tracked if p in base_paths) if source_preimages is not None else {}
            staged = source_preimages or {}
            git_references = {p: (staged[p] or (None,))[0] if p in staged else raw[p]
                              for p in large_tracked if p in staged or p in raw}
            changes = capture_file_output_changes(root, base_ref, portable, outputs, artifact_dir,
                                                  file_baseline=file_baseline, received_preimages=received_preimages,
                                                  source_preimages=source_preimages, git_references=git_references)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        errors.append({"type": "file_capture_failed", "message": f"{type(exc).__name__}: {exc}"})
    if promoted:
        excluded[:] = [row for row in excluded if row["path"] not in promoted]
    return outputs, retained, changes


def file_output_changes(manifest, cap_dir, *, locations=None):
    """Load complete, verifiable rows; old captures without preimages need recapture."""
    files = _archive_files(manifest.get("file_outputs") or [], cap_dir, locations)
    rows = manifest.get("file_output_changes")
    excluded = {row["path"] for row in manifest.get("tracked_excluded", [])
                if row.get("reason") == "captured as file-reference artifact"}
    if rows is None:
        if files or excluded:
            raise ValueError("file-result baseline unavailable; recapture the retained workspace")
        return []
    result = []
    seen = set()
    for row in rows:
        relative = row["path"]
        _path(cap_dir, relative)
        if relative in seen or "before" not in row or "after" not in row:
            raise ValueError(f"invalid file-result change: {relative}")
        seen.add(relative)
        _validate_side(row["before"])
        _validate_side(row["after"])
        after = row["after"]
        if after and after["kind"] == "file":
            captured = files.get(relative)
            if not captured or any(after[key] != captured[key] for key in ("size", "sha256")):
                raise ValueError(f"file-result postimage is missing or mismatched: {relative}")
            row = {**row, "archive_path": captured["archive_path"], "member": captured["member"]}
        result.append(dict(row))
    if not (set(files) | excluded).issubset(seen):
        raise ValueError("file-result changes omit captured paths")
    if set(files) != {row["path"] for row in result if row["after"] and row["after"]["kind"] == "file"}:
        raise ValueError("file-result manifest contains unaccounted files")
    return result


def verify_retained_outputs(rows):
    """Each retained postimage member holds exactly the bytes its row names (an archive's own digest is its
    manifest's claim, so the member itself is read); ValueError otherwise. ``rows``: ``file_output_changes``."""
    for row in rows:
        after = row["after"]
        if after and after["kind"] == "file":
            digest, size = sha256(), 0
            with zipfile.ZipFile(row["archive_path"]) as archive, archive.open(row["member"]) as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
                    size += len(chunk)
            if (size, digest.hexdigest()) != (after["size"], after["sha256"]):
                raise ValueError(f"retained file result differs from its record: {row['path']}")


def verify_file_outputs(rows, target):
    """Verify already-applied shared-workspace results without preparing another apply."""
    return all(_matches(_side(_path(target, row["path"])), row["after"], exact_mode=True) for row in rows)


def file_output_states(rows, target):
    """Each file result's state now against its exact captured postimage (bytes, kind, mode).

    ``unchanged``, ``changed`` (another kind now included: a directory, FIFO, socket or device),
    ``removed`` (captured present, now absent), ``recreated`` (captured absent, now present) or
    ``unknown`` when the path cannot be read; never a postimage taken from the live tree.
    """
    states = {}
    for row in rows:
        path = None
        try:
            path = _path(target, row["path"])
            current = _side(path)
        except ValueError:  # not a path in the target (unknown), or no file or symlink now (a type change)
            states[row["path"]] = ("unknown" if path is None else "recreated" if row["after"] is None else "changed")
            continue
        except OSError:
            states[row["path"]] = "unknown"
            continue
        states[row["path"]] = ("unchanged" if _matches(current, row["after"], exact_mode=True) else
                               "recreated" if row["after"] is None else "removed" if current is None else "changed")
    return states


class PreparedFileOutputs:
    """Temporary verified bytes and exact preimages, owned by the caller's Git lock."""
    def __init__(self, rows, target, temporary, baseline_sha, file_baseline=None, source_preimages=None,
                 baseline_entries=None):
        from ouroboros.artifact_storage import sparse_file_sink
        from ouroboros.artifacts import copy_artifact_file, stream_artifact_file
        self.rows, self.target = rows, work_domain.settle(target)
        file_baseline = file_baseline or {}
        self.paths = [row["path"] for row in rows]
        self.temporary, self.before, self.applied = Path(temporary), {}, []
        self.write_confirmed = False
        self.recovery, self.recovery_manifest = "", None
        for index, row in enumerate(rows):
            relative = row["path"]
            from_git_source = row.get("git_source_preimage") is True
            if from_git_source and row["before"] is None:
                raise ValueError(f"file-result source was not verified at dispatch: {relative}")
            target_path = _path(self.target, relative)
            observed = _side(target_path)
            exact = relative in file_baseline or from_git_source
            if not _matches(observed, row["before"], exact_mode=exact):
                raise ValueError(f"file-result target changed from baseline: {relative}")
            if relative in file_baseline:
                basis = file_baseline[relative]
            elif exact:
                if not (pair := (source_preimages or {}).get(relative)):
                    raise ValueError(f"original Git file preimage unavailable: {relative}")
                basis = pair[0]
            elif row.get("git_checkout_preimage") is True:
                raise ValueError(f"original file-result preimage unavailable; recapture the retained workspace: {relative}")
            else:
                try:
                    basis = _git_side(self.target, baseline_sha, relative) if baseline_sha else row["before"]
                except subprocess.CalledProcessError:  # Git collected the base: the capture's record of it answers
                    if baseline_entries is None or (relative in baseline_entries) != (row["before"] is not None):
                        raise
                    basis = row["before"]
            _validate_side(basis)
            if not _matches(basis, row["before"], exact_mode=exact):
                raise ValueError(f"file-result baseline mismatch: {relative}")
            self.before[relative] = observed
            if observed and observed["kind"] == "file":
                if work_domain.is_work(target_path):  # the preimage's bytes received from the work, then checked
                    with (self.temporary / f"{index}.before").open("xb") as sink, sparse_file_sink(sink) as output:
                        if work_domain.measure(target_path, output) != {key: observed[key] for key in ("size", "sha256")}:
                            raise ValueError(f"file-result target changed while its preimage was read: {relative}")
                else:
                    # the observed permission bits only: a Mac lock or append-only flag stays on the target, where the
                    # owner set it, and never makes the staging copy one that cannot be removed
                    copy_artifact_file(target_path, self.temporary / f"{index}.before", expected=observed,
                                       mode=observed["mode"])
            after = row["after"]
            if after and after["kind"] == "file":
                prepared = self.temporary / f"{index}.after"
                with (zipfile.ZipFile(row["archive_path"]) as archive, archive.open(row["member"]) as source,
                      prepared.open("xb") as sink, sparse_file_sink(sink) as output):
                    shutil.copyfileobj(source, output, 1024 * 1024)
                stream_artifact_file(prepared, expected=after)
                prepared.chmod(after["mode"])
        # Write the map before any mutation: a full disk can also prevent writing recovery metadata later.
        if images := [{"path": relative, **before,
                       **({"file": f"{index}.before"} if before["kind"] == "file" else {})}
                      for index, relative in enumerate(self.paths) if (before := self.before[relative]) is not None]:
            self.recovery_manifest = self.temporary / "preimages.json"
            self.recovery_manifest.write_text(json.dumps({"target": str(self.target), "preimages": images}), encoding="utf-8")

    def verify_applied(self):
        return verify_file_outputs(self.rows, self.target)

    def verify_restored(self):
        return all(_matches(_side(_path(self.target, path)), before, exact_mode=True)
                   for path, before in self.before.items())

    def _write(self, index, side, suffix):
        from ouroboros.artifacts import copy_artifact_file, stream_artifact_file
        path = _path(self.target, self.rows[index]["path"])
        if work_domain.is_work(path):  # applied AS the work domain: the container resolves and writes the path
            if side is None:
                work_domain.remove(path)
            elif side["kind"] == "file":
                prepared = self.temporary / f"{index}.{suffix}"
                stream_artifact_file(prepared, expected=side)
                work_domain.write_file(path, prepared, mode=side["mode"])  # the verified file streams, never read whole
            elif side["kind"] == "symlink":
                work_domain.make_symlink(path, side["link_target"])
            else:
                raise ValueError(f"unsupported file-result kind: {side['kind']}")
            return
        if side is None:
            path.unlink(missing_ok=True)
        elif side["kind"] == "file":
            copy_artifact_file(self.temporary / f"{index}.{suffix}", path, expected=side)
        elif side["kind"] == "symlink":
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{uuid4().hex}.tmp")
            try:
                temporary.symlink_to(side["link_target"])
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        else:
            raise ValueError(f"unsupported file-result kind: {side['kind']}")

    def apply(self):
        # Recheck every path before the first mutation, even after preparation.
        for row in self.rows:
            if not _matches(_side(_path(self.target, row["path"])), self.before[row["path"]], exact_mode=True):
                raise ValueError(f"file-result target changed before apply: {row['path']}")
        for index, row in enumerate(self.rows):
            if not _matches(_side(_path(self.target, row["path"])), self.before[row["path"]], exact_mode=True):
                raise ValueError(f"file-result target changed during apply: {row['path']}")
            if self.before[row["path"]] is None and row["after"] is None:
                continue  # an absent side has no write to compensate or claim
            self.applied.append(index)
            try:
                self._write(index, row["after"], "after")
            except Exception as exc:
                if getattr(exc, "process_not_started", None) is True:
                    self.applied.pop()  # a proved refusal did not attempt this path
                raise
            self.write_confirmed = True  # an earlier write can be confirmed even if the next recheck fails

    def keep_preimages(self):
        if self.recovery_manifest is not None:
            self.recovery = f"\nLocal file-result preimages: {self.recovery_manifest}\n"

    def rollback(self):
        conflicts = []
        try:
            for index in reversed(self.applied):
                row = self.rows[index]
                before = self.before[row["path"]]
                current = _side(_path(self.target, row["path"]))
                if _matches(current, before, exact_mode=True):
                    continue  # the attempted write did not land, or the original is already back
                if not _matches(current, row["after"], exact_mode=True):
                    conflicts.append(row["path"])
                    continue
                self._write(index, before, "before")
                if not _matches(_side(_path(self.target, row["path"])), before, exact_mode=True):
                    raise OSError(f"file-result preimage was not restored: {row['path']}")
            self.applied.clear()
            if conflicts:
                raise ValueError(f"file-result rollback preserved concurrent changes: {conflicts}")
        except Exception:
            self.keep_preimages()
            raise


@contextmanager
def prepare_file_outputs(rows, target, *, baseline_sha="", file_baseline=None, source_preimages=None, baseline_entries=None):
    """Prepare all bytes before apply. The caller owns Git staging and rollback; a failed restore keeps its local copies."""
    prepared = None
    temporary = tempfile.mkdtemp(prefix="ouroboros-file-results-")
    try:
        prepared = PreparedFileOutputs(rows, target, temporary, baseline_sha, file_baseline, source_preimages, baseline_entries)
        yield prepared
    finally:
        try:
            if prepared is None or not prepared.recovery:
                force_rmtree(temporary)  # includes read-only postimages on Windows
                if os.path.lexists(temporary):
                    raise OSError(f"could not clean up file-result staging: {temporary}")
            else:  # no recovery reads .after; the verified ZIP remains the source of replacements
                for index, row in enumerate(prepared.rows):
                    if row["after"] and row["after"]["kind"] == "file":
                        after = prepared.temporary / f"{index}.after"
                        try:
                            after.chmod(stat.S_IREAD | stat.S_IWRITE)
                            after.unlink()
                        except OSError as exc:  # a leftover postimage stays beside the recovery receipt
                            _log_staging_left(after, exc)
        except Exception as exc:
            # The caller's own outcome stands, whether apply succeeded or raised: staging the filesystem would
            # not release is reported by path and left for the operator, never raised over that outcome.
            _log_staging_left(temporary, exc)


def _log_staging_left(path, exc):
    log.warning("File-result staging %s was not released (%s, errno %s)", path, type(exc).__name__, getattr(exc, "errno", None))


def _changed_before(path: Path, started_ns: int) -> bool:
    """Did PATH last change (content or inode; on Windows creation stands for the inode) before ``started_ns``?"""
    try:
        info = work_domain.lstat(path)
    except OSError:
        return False
    return max(info.st_ctime_ns, info.st_mtime_ns) < started_ns


def _direct_named_evidence(root: Path, task: dict, retain_dir: Path, previous: dict | None) -> dict | None:
    """The folder's ``.review-evidence/`` retained once by a copy capture's own rule
    (``workspace_patch_capture._held_named_evidence``): with no Git baseline every path there is new except a
    supplied ``file_baseline`` one, the folder's own product, and one that last changed before the task started
    (an earlier task's on the same folder, retained by that task). It stays in place (nothing is held out of a
    patch); None when nothing new is there."""
    from ouroboros.delegate_named_evidence import _linked_stat
    from ouroboros.delegate_start_instructions import EVIDENCE_DIRNAME
    from ouroboros.workspace_patch_capture import _held_named_evidence

    def link(path: Path) -> bool:  # its own lstat, so a junction too; a vanished entry is none, as is_symlink said
        try:
            return _linked_stat(path.lstat())
        except (FileNotFoundError, NotADirectoryError):
            return False

    declared, changed = root / EVIDENCE_DIRNAME, set()
    if work_domain.is_work(declared):  # a work folder's evidence, listed from held descriptors (links named)
        what = work_domain.kind(declared)
        if what not in ("dir", "missing"):
            changed.add(EVIDENCE_DIRNAME)  # retained as a named gap, never followed
        elif what == "dir":  # a subtree that cannot be listed still asks retention, which then records why
            for current, listed in work_domain.walk_entries(declared, onerror=lambda _e: changed.add(EVIDENCE_DIRNAME)):
                changed.update((Path(current) / name).relative_to(root).as_posix()
                               for name, kind in listed if kind in ("file", "link"))
    elif link(declared) or (declared.exists() and not declared.is_dir()):
        changed.add(EVIDENCE_DIRNAME)  # retained as a named gap, never followed
    elif declared.is_dir():  # a subtree that cannot be listed still asks retention, which then records why
        for current, dirs, files in os.walk(declared, followlinks=False, onerror=lambda _e: changed.add(EVIDENCE_DIRNAME)):
            links = [name for name in dirs if link(Path(current) / name)]
            dirs[:] = [name for name in dirs if name not in links]  # os.walk would enter a junction
            changed.update((Path(current) / name).relative_to(root).as_posix() for name in [*files, *links])
    meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    copy = meta.get("workspace_copy") or task.get("workspace_copy") or {}
    baseline = set(meta.get("file_baseline") or copy.get("file_baseline") or {})
    try:
        started_ns = int(datetime.fromisoformat(str(task.get("started_at") or "").replace("Z", "+00:00")).timestamp() * 1e9)
    except ValueError:  # no start recorded: every path there is this task's, as before
        started_ns = 0
    if started_ns:
        baseline |= {rel for rel in changed if rel != EVIDENCE_DIRNAME and _changed_before(root / rel, started_ns)}
    return _held_named_evidence(root, "", changed, baseline, retain_dir, previous)[1]


def _held_outputs(outputs: list[dict], artifact_dir: Path) -> list[dict]:
    """This capture's own copies of the registered outputs it names (``registered_outputs/``, measured as copied).
    Their store files stay mutable (a later write replaces them) and a later capture is a version beside this one, so
    neither changes the bytes this capture published (#3248). An output that cannot be copied stays named, unheld,
    and fails the capture (``_directory_direct_artifacts``): its bytes remain only in the mutable store."""
    from ouroboros.artifacts import copy_artifact_file

    held, names = [], set()
    for item in outputs:
        name = str(item.get("name") or Path(str(item["path"])).name)
        name = name if name not in names else f"{sha256(str(item['path']).encode('utf-8')).hexdigest()[:8]}-{name}"
        names.add(name)
        try:
            measured = copy_artifact_file(Path(str(item["path"])), artifact_dir / "registered_outputs" / name)
        except OSError as exc:
            held.append({**item, "status": "missing", "errors": [f"not retained: {type(exc).__name__}: {exc}"]})
            continue
        held.append({**item, "name": name, "path": str(artifact_dir / "registered_outputs" / name), **measured})
    return held


def _directory_direct_artifacts(
    root: Path, artifact_dir: Path, task: dict, existing: dict, *, drive_root: Path,
    retain_evidence_dir: Path | None = None, retained_evidence: dict | None = None,
) -> tuple[list[dict], dict] | None:
    """Record direct folder effects without inventing a before-image or scanning the tree; its registered outputs
    are held in this capture (``_held_outputs``). Given ``retain_evidence_dir``, its new ``.review-evidence/`` is
    retained once there (``_direct_named_evidence``). ``drive_root`` owns the task's store (a version nests deeper)."""
    from ouroboros.headless_status import ARTIFACT_STATUS_FAILED, ARTIFACT_STATUS_MISSING, ARTIFACT_STATUS_READY
    from ouroboros.workspace_patch_capture import _acting_constraint_from_task, _preflight_head_from_task
    from ouroboros.utils import atomic_write_json, utc_now_iso
    from ouroboros.workspace_admission import has_git_metadata

    root = work_domain.settle(root)
    meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    # Admitted while missing (#1799) and still absent: no tree to diff, and nothing remains there.
    what = work_domain.kind(root) if work_domain.is_work(root) else ""
    absent = ((what == "missing") if what else (not root.exists() and not root.is_symlink())) and (
        meta.get("workspace_availability") or {}).get("state") == "missing"
    constraint = _acting_constraint_from_task(task)
    surface = str((task.get("task_constraint") or {}).get("surface") or "")
    if (not ((what == "dir") if what else root.is_dir()) and not absent or surface in {"self_worktree", "genesis"}
            or (constraint and constraint.base_sha) or _preflight_head_from_task(task)
            or has_git_metadata(root)):
        return None
    from ouroboros.artifacts import (
        collect_task_artifact_records, merge_artifact_records, artifact_record, registered_task_artifact,
    )

    # A registration names a top-level store file and carries its own facts: a nested file (an earlier capture's
    # version, held copies or evidence) is never an output, so no capture is hashed or looked up again here.
    drive = Path(drive_root)
    captured = [item for item in collect_task_artifact_records(drive, str(task["id"]), measure=False)
                if "relpath" not in item]
    records = merge_artifact_records(existing.get("artifacts") or [], [
        registered_task_artifact(drive, str(task["id"]), item["name"]) or item for item in captured
    ])
    outputs = []
    for item in records:  # a capture's own copies (held, or history now) are no outputs of the folder
        source = str(item.get("source_path") or "")
        if (source and item.get("kind") not in {"workspace_registered_output", "workspace_capture_history"}
                and work_domain.settle(source).is_relative_to(root)):
            outputs.append(dict(item))
    manifest = {
        "schema_version": 1, "workspace_root": str(root), "status": ARTIFACT_STATUS_READY,
        "capture_kind": "directory_direct", "apply_state": "already_applied",
        "before": "unknown", "complete": False, "evidence_extent": "registered_outputs_only",
        "registered_outputs": (held := _held_outputs(outputs, artifact_dir)), "created_at": utc_now_iso(),
        "note": "Direct effects remain in the selected folder. Registered outputs retain their captured "
                "bytes; other shell, GUI or external effects and the full changed-file set are unknown. "
                "No full rollback is available.",
    }
    if absent:
        manifest.update(status=ARTIFACT_STATUS_READY if outputs else ARTIFACT_STATUS_MISSING, before="absent",
                        note="The selected folder was missing when this work was admitted and is still absent, "
                             "so nothing remains there to capture. Registered outputs retain their captured "
                             "bytes; other shell, GUI or external effects are unknown.")
    elif retain_evidence_dir is not None:
        from ouroboros.workspace_patch_capture import _evidence_summary

        evidence = _direct_named_evidence(root, task, retain_evidence_dir, retained_evidence)
        if evidence is not None:
            manifest["named_evidence"] = _evidence_summary(evidence)
    if unheld := [item for item in held if item.get("status") == "missing"]:  # as a Git capture's file failure does
        manifest.update(status=ARTIFACT_STATUS_FAILED, errors=[{"type": "file_capture_failed", "message": (
            f"registered output {item.get('name')} ({item.get('source_path')}) {'; '.join(item['errors'])}")}
            for item in unheld])
    path = artifact_dir / "workspace_patch.json"
    atomic_write_json(path, manifest, trailing_newline=True)
    copies = [{**item, "kind": "workspace_registered_output"} for item in held if item.get("status") != "missing"]
    return [*outputs, *copies, artifact_record(path, kind="workspace_patch_manifest")], manifest


def capture_known_workspace_outputs(ctx, workspace_root, paths, *, source_tool, include_preamble=True, versions=None):
    """Retain known native file postimages in an ordinary folder, without inventorying it.

    Called only after successful writes. Capture cannot undo those effects, so a
    copy failure reports them as already applied and never requests a write retry.
    A Git workspace keeps its existing patch capture for what Git tracks; of the
    written paths, only those Git ignores (no status row, no patch) are retained
    here. Child artifacts use the child's own store and its existing result
    promotion to the canonical owner. A dict passed as ``versions`` receives,
    per path this call retained (ordinary folder, Git-ignored workspace file, or
    folderless scratch alike), the witness of the exact copy it registered
    (``sha256:<hex64>``, already measured during the copy; #4314). A failed
    capture records no version for that path without erasing its neighbors.
    """
    from ouroboros.artifacts import copy_file_to_task_artifacts, task_id_for_artifacts
    from ouroboros.tool_access_roots import RoomFolderUnavailable
    from ouroboros.tools.tool_resolution import active_repo_dir_for, system_repo_dir_for
    from ouroboros.workspace_admission import has_git_metadata

    root = work_domain.settle(workspace_root)  # a work folder by its spelling; its files read by the confined intake
    if (not ((work_domain.kind(root) == "dir") if work_domain.is_work(root) else root.is_dir())
            or task_id_for_artifacts(ctx) == "interactive"
            or root == system_repo_dir_for(ctx).resolve(strict=False)):
        return ""
    try:
        if root != work_domain.settle(active_repo_dir_for(ctx)):
            return ""
    except RoomFolderUnavailable:  # independent, explicitly addressed output; no workspace to capture for
        return ""
    git_root = has_git_metadata(root)
    if git_root and not (paths := _git_ignored(root, paths)):
        return ""
    captured, unavailable, removed = [], [], []
    for relative in dict.fromkeys(paths):
        try:
            source = root / relative
            if work_domain.kind(source) == "missing" if work_domain.is_work(source) else (
                    not source.exists() and not source.is_symlink()):
                removed.append(relative)
                continue
            record = copy_file_to_task_artifacts(ctx, source, kind="user_file")
            if not record:
                raise OSError("written file has no captured artifact")
            captured.append(f"{relative} (artifact_store:{record['name']}, {record['size']} bytes, sha256={record['sha256']})")
            if versions is not None and record.get("sha256"):
                versions[relative] = f"sha256:{record['sha256']}"
        except Exception as exc:
            unavailable.append(f"{relative}: {type(exc).__name__}: {exc}")
    notes = ([f"{source_tool}: Git ignores these written paths, so no workspace patch carries them; their bytes are "
              "retained here. Files are on disk but NOT committed."] if git_root else
             [f"{source_tool}: changes are already on disk in the selected folder; no separate patch apply is needed."]
             if include_preamble else [])
    if captured:
        notes.append("Retained file outputs: " + "; ".join(captured))
    if removed:
        notes.append("Changed paths now absent have no file postimage to retain: " + ", ".join(removed))
    if unavailable:
        notes.append("⚠️ OUTPUT_CAPTURE_FAILED: " + "; ".join(unavailable)
                     + ". The writes remain applied; do not repeat them to retry artifact capture.")
    return "\n".join(notes)


def _git_ignored(root, paths):
    """The written paths Git ignores in ``root`` (``git check-ignore``, which never names a tracked path), in their
    order; none when Git cannot say. A work folder's Git is the work domain's: a refusal or an end the container did
    not confirm is Git not saying, and the landed write keeps its own receipt."""
    from ouroboros.git_observation import host_git_env

    names = [str(path) for path in dict.fromkeys(paths) if str(path)]
    if not names:
        return []
    try:
        proc = work_domain.run(["git", "check-ignore", "-z", "--stdin"], cwd=str(root), input="\0".join(names).encode("utf-8"),
                               capture_output=True, env=host_git_env(), check=False)
    except (OSError, ValueError):
        return []
    if proc.returncode not in (0, 1):
        return []
    ignored = set(proc.stdout.decode("utf-8", "replace").split("\0"))
    return [name for name in names if name in ignored]
