"""Small durable evidence leaves for the existing local test owners.

Logs are binary files, not pipes: a child holding stdio open cannot postpone the
owner's reap. Callers still own execution, verdict, containment and deletion.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from ouroboros.git_observation import unhide_live_entries
from ouroboros.test_environment import EVIDENCE_POINTER
from ouroboros.utils import write_bytes_atomic

log = logging.getLogger(__name__)

EVIDENCE_ENV = "OUROBOROS_TEST_EVIDENCE_ROOT"
# Beside EVIDENCE_ENV, holding the same parent, when the host chose it as a default (a bound candidate's shell):
# while the two agree, a parent that cannot be created falls back like the implicit default (``safe_test_supervisor``).
EVIDENCE_DEFAULT_ENV = "OUROBOROS_TEST_EVIDENCE_ROOT_IS_DEFAULT"
# The owner's persisted durations table (tests/ci_verdicts.py spells the same key, stdlib-only): every session
# an owner starts reads it for its weights and folds its files' seconds into it at its end.
TEST_DURATIONS_ENV = "OUROBOROS_TEST_DURATIONS"
DURATIONS_FILE = "test-durations.json"
DURATIONS_POINTER = "OUROBOROS_TEST_DURATIONS.txt"  # the gate's temp-root pointer, read into its sessions' env


def durations_path(data_root) -> Path:
    """The install's table, `<data root>/state/test-durations.json` (PERSISTENCE): what the gate's sessions keep
    current and what the diff pulse and the next gate read. Operators' batteries keep theirs beside their
    evidence parent (scripts/run_tests.py)."""
    return Path(data_root) / "state" / DURATIONS_FILE
# Written into every run directory this module creates: that tree is a run's
# output, never an untracked input of a later or nested recipe (#1908).
EVIDENCE_RUN_MARKER = "OUROBOROS_TEST_EVIDENCE_RUN.txt"
_LISTED_GAPS = 5  # a display bound; source.json keeps every gap


def task_evidence_parent(data_root, task_id) -> Path:
    """A task's test evidence, beside its other retained sources (PERSISTENCE ``source_handles/test-evidence``)."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.task_custody import canonical_owner_root

    return task_artifact_dir_path(canonical_owner_root(data_root), task_id) / "source_handles" / "test-evidence"


def private_copy_evidence_parent(repo, data_root=None) -> Path | None:
    """Return the registered copy owner's task evidence parent, if this is a private copy.

    The private-copy record is the existing ownership source of truth. This reader does not
    create, import or alter records; an absent, incomplete or unreadable owner leaves the
    caller's ordinary checkout-parent destination in place.
    """
    data_root = data_root or os.environ.get("OUROBOROS_DATA_DIR") or os.environ.get("OUROBOROS_OWNER_DATA_ROOT")
    if not data_root:
        return None
    try:
        from ouroboros.private_copy_read import record_at

        row = record_at(Path(repo).resolve(), data_root)
        task_id = str(row.get("task_id") or "").strip() if row else ""
        if not task_id:
            return None
        return task_evidence_parent(data_root, task_id)
    except Exception:
        # A copy without a readable owner is not a reason to invent task custody or
        # stop a verification command. Its ordinary checkout-parent evidence remains visible.
        return None


def evidence_directory(repo, *, parent=None, ctx=None, owner_data_root=None) -> Path:
    """A fresh result directory outside disposable roots, shared by descendants.

    A registered private copy without an explicit destination writes beside the task's
    other source evidence. Operator checkouts and unregistered copies retain the historic
    checkout-parent ``.test-evidence`` location.
    """
    if parent is None and ctx is not None:
        drive, task = getattr(ctx, "drive_root", None), getattr(ctx, "task_id", None)
        if drive and task:
            from ouroboros.task_custody import canonical_owner_root
            # Raw gate inputs/logs are sources, not thousands of deliverables.
            # Place them with the durable owner immediately: a standalone destination in
            # the execution drive's store waits for ``history_retention.carry_raw_evidence``.
            parent = canonical_owner_root(drive) / "task_results" / "artifacts" / str(task) / "source_handles" / "test-evidence"
            outer = os.environ.get("OUROBOROS_TEST_TEMP_ROOT")
            if outer and parent.resolve().is_relative_to(Path(outer).resolve()):
                # A test's synthetic ctx is reproducible too. Its outer owner
                # already supplied the destination that outlives that scratch.
                parent = os.environ.get(EVIDENCE_ENV)
    parent = (parent or os.environ.get(EVIDENCE_ENV)
              or private_copy_evidence_parent(repo, owner_data_root)
              or Path(repo).resolve().parent / ".test-evidence")
    parent = Path(parent).resolve()
    boundary = os.environ.get("OUROBOROS_TEST_TEMP_ROOT")
    if boundary and parent.is_relative_to(Path(boundary).resolve()):
        from ouroboros.test_environment import retain_tree
        # An explicit destination stays explicit. If no outside owner can keep
        # it independently, retain the enclosing environment rather than lie.
        retain_tree(boundary, f"persistent test evidence selected inside scratch: {parent}")
    parent.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="run-", dir=parent)).resolve()
    (path / EVIDENCE_RUN_MARKER).write_text("test evidence output, not a source input\n", encoding="utf-8")
    return path


def write_record(path, value) -> None:
    write_bytes_atomic(Path(path), (json.dumps(value, ensure_ascii=True, indent=2) + "\n").encode("utf-8"), fsync=True)


def report_diagnostic(message) -> None:
    """A failed stderr export cannot erase observed exit/reap or prevent retention."""
    try:
        print(message, file=sys.stderr, flush=True)
    except OSError:
        pass  # The caller already keeps the failure in its evidence/retention state.


def source_evidence(repo, destination) -> dict:
    """Keep the Git candidate recipe, not arbitrary command inputs or runtime data.

    One private copy of the index answers entries, tree and diff alike, so they
    agree and the live ``index.lock`` is never taken. Its assume-unchanged and
    present skip-worktree flags are cleared (``git_observation.unhide_live_entries``):
    the diff holds the bytes the command read, the entries what is staged, and an
    absent sparse entry its indexed blob. A persistent Git owner keeps
    its base tree; only index objects missing from that tree are packed. A
    disposable owner may vanish, so its pack holds base and index trees/blobs
    (never history). Git archive is unsuitable: export-ignore/export-subst alter bytes.
    """
    repo, destination = Path(repo).resolve(), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    if not (repo / ".git").exists():
        # Extracted source distributions supported verification before Git
        # evidence existed. Do not turn missing metadata into a refusal to run.
        # Arbitrary non-Git command inputs are not ours to snapshot or dispose.
        record = {"repository": str(repo), "kind": "non-git", "source_snapshot": "unavailable",
                  "input_scope": "no Git recipe; command inputs remain with their original owner"}
        write_record(destination / "source.json", record)
        print(f"TEST_SOURCE_UNAVAILABLE {repo}: no Git recipe (command still runs)", file=sys.stderr, flush=True)
        return record
    with tempfile.TemporaryDirectory(prefix="ouroboros-source-index-") as private:
        env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}

        def git(*args, stdin=None, stdout=subprocess.PIPE):
            proc = subprocess.run(["git", *args], cwd=repo, env=env, input=stdin, stdout=stdout,
                                  stderr=subprocess.PIPE, timeout=60)
            if proc.returncode:
                raise OSError(proc.stderr.decode("utf-8", "replace"))
            return proc.stdout

        live_index = repo / os.fsdecode(git("rev-parse", "--git-path", "index").strip())
        env["GIT_INDEX_FILE"] = str(Path(private) / "index")
        if live_index.is_file():
            shutil.copy2(live_index, env["GIT_INDEX_FILE"])  # with its time: see unhide_live_entries
            unhide_live_entries(git, lambda path: os.path.lexists(repo / path))
        return _source_record(repo, destination, git)


def _pack(git, destination, name, include, exclude=()) -> dict:
    """A trees/blobs-only pack of ``include`` minus everything reachable from ``exclude``."""
    pack = destination / name
    with pack.open("wb") as target:
        git("pack-objects", "--revs", "--stdout", stdout=target,
            stdin=("\n".join([*dict.fromkeys(include), *("^" + item for item in exclude)]) + "\n").encode())
    digest = hashlib.sha256()
    with pack.open("rb") as stream:
        objects = int.from_bytes(stream.read(12)[8:], "big")  # pack header: magic, version, count
        stream.seek(0)
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": name, "sha256": digest.hexdigest(), "objects": objects, "bytes": pack.stat().st_size}


def _disposable_owner(path: Path):
    """The nearest declared test scratch holding ``path``, which may vanish with it."""
    from ouroboros.test_environment import SCRATCH_MARKER
    for parent in (path, *path.parents):
        if (parent / SCRATCH_MARKER).is_file():
            return parent
    outer = os.environ.get("OUROBOROS_TEST_TEMP_ROOT")
    return Path(outer).resolve() if outer and path.is_relative_to(Path(outer).resolve()) else None


def _disposable_store(common: Path) -> bool:
    """A Git store inside test scratch may vanish with it; its objects cannot be referenced."""
    return _disposable_owner(common) is not None


def describe_gaps(gaps) -> str:
    """A bounded one-line display of recipe gaps."""
    listed = "; ".join(f"{item['path']} ({item['error']})" for item in gaps[:_LISTED_GAPS])
    return listed + (f" (+{len(gaps) - _LISTED_GAPS} more in source.json)" if len(gaps) > _LISTED_GAPS else "")


def retain_uncaptured_source(repo, reason) -> None:
    """Keep uncaptured disposable input at a declared owner; report failure, never pretend preservation."""
    from ouroboros.test_environment import retain_tree
    owner = _disposable_owner(Path(repo).resolve())
    failed = []
    while owner is not None:
        if retain_tree(owner, f"test source evidence incomplete: {reason}"):
            if failed:
                report_diagnostic(f"TEST_SOURCE_RETENTION_FALLBACK {', '.join(failed)}: retained enclosing owner {owner}")
            return
        failed.append(str(owner))
        # A read-only inner fixture may have a writable enclosing session owner.
        # Its existing marker protects the whole subtree from ordinary cleanup.
        owner = _disposable_owner(owner.parent) if owner.parent != owner else None
    if failed:
        # Named as the OS spells them: a list's repr would double every Windows backslash.
        raise OSError(f"cannot retain uncaptured source at declared owners {', '.join(failed)}: {reason}")


def _alternates(common: Path) -> list[str]:
    """Object stores a ``clone --shared`` (a reviewer seat's copy) borrows its base from."""
    objects = common / "objects"
    try:
        lines = (objects / "info" / "alternates").read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    return [str((objects / line.strip()).resolve()) for line in lines if line.strip() and not line.startswith("#")]


def _source_record(repo, destination, git) -> dict:
    head = git("rev-parse", "HEAD").decode().strip()
    tree = git("rev-parse", "HEAD^{tree}").decode().strip()
    entries = git("ls-files", "--stage", "-z")
    (destination / "index.entries").write_bytes(entries)
    # Preserve the tested index, not a later `git add` of live files. Unmerged
    # stages have no tree; their exact index-info entries and blobs still do.
    unmerged = any(entry.split(b"\t", 1)[0].split()[-1] != b"0"
                   for entry in entries.split(b"\0") if entry)
    index_tree = None if unmerged else git("write-tree").decode().strip()
    index_objects = [index_tree] if index_tree else [
        entry.split(b"\t", 1)[0].split()[1].decode()
        for entry in entries.split(b"\0") if entry and not entry.startswith(b"160000 ")]
    index = {"tree": index_tree, "entries": "index.entries", "unmerged": unmerged,
             "sha256": hashlib.sha256(entries).hexdigest()}
    common = (repo / os.fsdecode(git("rev-parse", "--git-common-dir")).strip()).resolve()
    # Explicit tree traversal preserves modes, symlinks and attributes verbatim.
    if _disposable_store(common):
        # A gitlink names another repository, not source bytes owned by this one.
        if any(entry.startswith(b"160000 ") for entry in
               [*git("ls-tree", "-r", "HEAD").splitlines(), *entries.split(b"\0")]):
            raise OSError("disposable source contains submodule inputs not captured by its Git tree")
        base = {"kind": "tree-pack", "tree": tree, "self_contained": True,
                **_pack(git, destination, "base.pack", [tree, *index_objects])}
    else:
        # A reference, not a copy: it recovers only while this store or one it
        # borrows from still holds the tree. A seat clone goes with its copy, and
        # an unreferenced worktree commit can be collected; never claim otherwise.
        base = {"kind": "repository", "git_common_dir": str(common), "tree": tree,
                "self_contained": False, "alternates": _alternates(common)}
        if index_tree != tree:
            # The base stays with its owner; only what the index adds travels.
            index["pack"] = {"relative_to": tree, **_pack(git, destination, "index.pack", index_objects, [tree])}
    diff = git("diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color",
               "--src-prefix=a/", "--dst-prefix=b/", "HEAD")
    (destination / "candidate.diff").write_bytes(diff)
    inputs, gaps, excluded, outputs = [], [], set(), {}
    destination = destination.resolve()

    def evidence_output(relative):
        """The outermost run output holding ``relative``: this destination or a marked run."""
        parts = Path(relative).parts[:-1]
        for depth in range(1, len(parts) + 1):
            prefix = Path(*parts[:depth])
            if prefix not in outputs:
                directory = repo / prefix
                outputs[prefix] = directory == destination or (directory / EVIDENCE_RUN_MARKER).is_file()
            if outputs[prefix]:
                return prefix.as_posix()
        return None

    for raw in git("ls-files", "--others", "--exclude-standard", "-z").split(b"\0"):
        if not raw:
            continue
        relative = os.fsdecode(raw)
        try:
            output = evidence_output(relative)
            if output is not None:
                # Evidence placed inside the checkout (a seat's `.review-evidence/`)
                # is named, never copied: otherwise every run nests all earlier ones.
                excluded.add(output)
                continue
            source = repo / relative
            if source.is_symlink():
                # A generic command can consume external or broken links. Capture
                # the link text, never its target bytes or authority to delete it.
                inputs.append({"path": relative, "kind": "symlink", "target": os.readlink(source),
                               "contents": "unrecorded (target not followed)"})
                continue
            source = source.resolve()
            if not source.is_relative_to(repo):
                raise OSError(f"untracked source escapes checkout: {relative}")
            if not stat.S_ISREG(source.stat().st_mode):
                continue  # Same admitted regular-file contract as preflight's copy.
            target = destination / "untracked" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            inputs.append({"path": relative, "mode": stat.S_IMODE(source.stat().st_mode),
                           "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
        except OSError as exc:
            # A vanished, unreadable or too-long input is a named gap in an
            # incomplete recipe; each caller decides what that gap prevents.
            gaps.append({"path": relative, "error": f"{type(exc).__name__}: {exc}"})
    try:  # the files the command reads as one tree (tracked edits and untracked inputs, run outputs excluded by name)
        git("add", "-A", "--", ".", *(f":(exclude,literal){path}" for path in sorted(excluded)))
        worktree = {"tree": git("write-tree").decode().strip()}
    except (OSError, subprocess.SubprocessError) as exc:  # a named gap of this field, never of the whole recipe
        worktree = {"tree": None, "error": f"{type(exc).__name__}: {exc}"}
    record = {"repository": str(repo), "head": head, "base": base,
              "source_snapshot": "incomplete" if gaps else "complete",
              "input_scope": "Git tracked candidate, non-ignored untracked regular files, and symlink text; link target "
                             "contents unrecorded; run outputs (this destination, marked runs) excluded by name",
              "diff_sha256": hashlib.sha256(diff).hexdigest(), "index": index, "worktree": worktree, "untracked": inputs,
              "excluded_outputs": sorted(excluded), "gaps": gaps}
    write_record(destination / "source.json", record)
    return record


def _record_or_none(path):
    """A run record's object; ``None`` when the file does not exist; ``ValueError`` when it exists and cannot be
    read as one (never confused with a record not written yet)."""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise ValueError(f"{Path(path).name} could not be read ({type(exc).__name__})") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{Path(path).name} is not an object")
    return value


def launcher_lives(run) -> bool | None:
    """Whether the test run whose folder is ``run`` still goes, by its own records: ``False`` once its ``result.json``
    is written (after its streams are closed) or its launcher is provably gone, ``True`` while that launcher may
    live, ``None`` where no launcher's record says (a run of another owner, any other folder)."""
    from ouroboros.platform_layer import pid_provably_gone

    if (Path(run) / "result.json").is_file():
        return False
    try:
        pid = (_record_or_none(Path(run) / "owner.json") or {}).get("supervisor_pid")
    except ValueError:
        return None
    return not pid_provably_gone(pid) if type(pid) is int else None


def _run_facts(run: Path, command: list, result) -> dict:
    """What one run's ``result.json`` states (``None``: not written, the run still going or stopped before it),
    each fact only when recorded: whether the command started (``execution`` ``not_run`` or a launch error alone:
    it did not; ``attempted``: its process was created and setup then failed, outcome unknown), the child's exit
    only where its return was observed (after a timeout or interrupt the status is the supervisor's,
    ``supervisor_status``), a stop, process containment and duration."""
    if result is None:
        return {"run": run, "command": command, "outcome": "no_terminal"}
    stopped, launch, execution = (str(result.get(key) or "") for key in ("stopped", "launch_error", "execution"))
    started = execution != "attempted" and not launch and execution != "not_run"
    code = {"supervisor_status" if stopped else "exit": result["returncode"]} if type(result.get("returncode")) is int \
        else {}
    return {"run": run, "command": command, "outcome": "attempted" if execution == "attempted" else "stopped" if (
            started and stopped) else "exited" if started else "not_started", **(code if started else {}),
            **({"stopped_by": stopped} if started and stopped else {}), **({"launch_error": launch} if launch else {}),
            **({"containment": str(result["containment_error"] or "") or "clean"} if "containment_error" in result
               else {}), "scratch": result.get("scratch"),
            **({"seconds": result["elapsed_seconds"]} if type(result.get("elapsed_seconds")) in (int, float) else {})}


def recorded_runs(parent) -> list[dict]:
    """The command runs ``scripts/safe_test.py`` recorded directly beneath ``parent`` (one task's evidence), in
    the order they started: each run's folder, command and terminal facts (``_run_facts``) and
    ``source/source.json`` (``None`` when not written or unreadable: the terminal facts stand). A run of
    ``safe_test`` (it wrote ``owner.json``) with a record that exists but cannot be read, or whose records name no
    command, and a run folder whose ``owner.json`` cannot be examined, are ``{"run", "unreadable"}``, never
    dropped. Runs of other owners (the hermetic gate's record a verdict, not a command) and runs nested inside a
    run are not read. A parent that cannot be listed raises ``OSError``."""
    try:
        folders = [path for path in Path(parent).iterdir() if path.name.startswith("run-")]
    except FileNotFoundError:
        return []
    runs = []
    for run in folders:
        try:
            started = (run / "owner.json").stat().st_mtime
        except (FileNotFoundError, NotADirectoryError):
            started = None
        except OSError as exc:  # present or not, it cannot be examined: an unreadable run, never attributed
            runs.append((0.0, run.name, {"run": run, "unreadable": f"owner.json unexamined ({type(exc).__name__})"}))
            continue
        try:
            owner, result = _record_or_none(run / "owner.json"), _record_or_none(run / "result.json")
            command = next((record["command"] for record in (result, owner)
                            if record and isinstance(record.get("command"), list)), None)
            if command is None:
                raise ValueError("its records name no command")
            found = _run_facts(run, command, result)
            try:
                found["source"] = _record_or_none(run / "source" / "source.json")
            except ValueError:
                found["source"] = None  # its relation is not established; its terminal facts stand
        except ValueError as exc:
            if started is None:
                continue  # not a safe_test run
            found = {"run": run, "unreadable": str(exc)}
        runs.append((started or 0.0, run.name, found))
    return [found for _started, _name, found in sorted(runs, key=lambda item: item[:2])]


def run_relation(source, head: str, tree: str) -> dict:
    """How a run's recorded source relates to a candidate: ``head`` and its staged ``tree``.

    The working copy's tree recorded before the command started (``worktree.tree``) decides: equal to the staged
    tree over the same HEAD is ``same_bytes``; a different HEAD or tree is ``other_bytes``, naming which. The run's
    index and untracked inputs are details of that tree, never a difference by themselves. No recorded tree (an
    older record, a failed capture) or an incomplete record is ``unverified``, with why. ``tested`` (HEAD, working
    tree, index) comes with every related record."""
    if not isinstance(source, dict) or not source.get("head"):
        return {"relation": "unverified", "why": "no readable source record"}
    recorded = source.get("worktree") or {}
    worktree, index = recorded.get("tree"), (source.get("index") or {}).get("tree")
    if source.get("source_snapshot") != "complete" or source.get("gaps"):
        return {"relation": "unverified", "why": "the recorded source is incomplete"}
    if not worktree:
        return {"relation": "unverified", "why": f"the working tree could not be recorded ({recorded['error']})"
                if recorded.get("error") else "the record names no tested working tree"}
    tested = {"tested": {"head": source["head"], "tree": worktree, "index_tree": index}}
    differs = [name for name, differ in (("head", source["head"] != head), ("working tree", worktree != tree)) if differ]
    return {"relation": "other_bytes", "differs": differs, **tested} if differs else {"relation": "same_bytes", **tested}


# Inside one producer folder of a test owner's destination: that producer declared the folder's output for
# publication. `run_diagnostics` selects by this declaration alone and never publishes it as output.
PUBLISHED_DIAGNOSTICS_MARKER = "OUROBOROS_TEST_DIAGNOSTICS_PUBLISHED.txt"


def diagnostic_directory(fallback, name="diagnostics", *, publish=False) -> Path:
    """Producer-owned output, external when a test owner supplied a destination.

    There it stays with the owner's run, unless ``publish`` declares it diagnostics to publish (frames, DOM,
    facts, startup logs): then this folder, and only this one, carries ``PUBLISHED_DIAGNOSTICS_MARKER``, which
    ``run_diagnostics`` selects by. A drive, a checkout, raw JUnit or a proof keeps the default."""
    parent = os.environ.get(EVIDENCE_ENV)
    # A producer may call repeatedly for one test; keep its filenames stable
    # within that invocation, but separate workers/parametrizations/repeated runs.
    key = hashlib.sha256(os.fsencode(Path(fallback).resolve())).hexdigest()[:16]
    path = Path(parent) / name / key if parent else Path(fallback)
    path.mkdir(parents=True, exist_ok=True)
    if parent and publish and not (path / PUBLISHED_DIAGNOSTICS_MARKER).is_file():
        (path / PUBLISHED_DIAGNOSTICS_MARKER).write_text(
            "published test diagnostics: the producer of this folder declared its output for publication\n",
            encoding="utf-8")
    return path


def diagnostics_incomplete(reason, source=None) -> None:
    """A producer's failed export must keep the environment needed to inspect it.

    ``source`` is the producer's own directory of unexported originals: only it is
    marked, so a test that injects the failure holds its own tree, never the whole
    enclosing run (#1908). Without one, or when its marker cannot be written, the
    enclosing disposable environment is kept.
    """
    from ouroboros.test_environment import retain_tree
    if source is not None and retain_tree(source, f"test diagnostics incomplete: {reason}"):
        return
    root = os.environ.get("OUROBOROS_TEST_TEMP_ROOT")
    if root:
        retain_tree(root, f"test diagnostics incomplete: {reason}")


def _failure_outcome(error: BaseException) -> bool:
    """An error, or pytest's own failure outside ``Exception`` (``pytest.fail``, which a signal-method
    pytest-timeout raises), never its xfail or its ``Exit`` (``pytest.exit``, an ``Exception``). pytest is not
    imported: a process that never loaded it cannot have raised either. Interruption, exit, cancellation, skip
    and generator close are no failure."""
    outcomes = sys.modules.get("_pytest.outcomes")
    if outcomes is None:
        return isinstance(error, Exception)
    return (isinstance(error, (Exception, outcomes.Failed))
            and not isinstance(error, (outcomes.XFailed, outcomes.Exit)))


@contextmanager
def keep_startup_log(root, name):
    """A real server that never became ready keeps why, past its case's scratch.

    Its own stdio (``root/name``: a failed manager child's traceback lands nowhere else) and its data
    logs go to the run's evidence as published diagnostics, for a launcher releases the case's tree on red
    too. The failure goes on.
    Any other ``BaseException`` leaves at once, with no I/O (``_failure_outcome``); a thread-method timeout
    or a hard exit raises nothing here, so nothing is copied.
    """
    try:
        yield
    except BaseException as error:
        if not _failure_outcome(error):
            raise
        root, logs = Path(root), Path(root) / "data" / "logs"
        try:
            kept = diagnostic_directory(root / "startup-diagnostics", "server-startup", publish=True)
            for path in (root / name, *logs.glob("*.log"), *logs.glob("*.jsonl")):
                if path.is_file():
                    target = kept / path.relative_to(root)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
            shown = preview_file(root / name, 8000) if (root / name).is_file() else ""
            report_diagnostic(f"SERVER_STARTUP_LOG {kept}\n{shown}")
        except OSError as exc:
            diagnostics_incomplete(str(exc), root)
        raise


# What `diagnostic_directory` names a producer's folder: its fallback path's SHA-256, 16 hex digits.
_PRODUCER_FOLDER = re.compile(r"[0-9a-f]{16}")


def _present(path) -> bool:
    """Whether ``path`` exists, link or not. A denied answer raises: a gap, never an absence."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    return True


def _published_folders(entry: Path, gaps: list) -> list[Path]:
    """The folders of one entry at a run's top that hold published diagnostics, never through a link."""
    if not stat.S_ISDIR(entry.lstat().st_mode) or _present(entry / EVIDENCE_RUN_MARKER):
        return []
    if entry.name == "ui":
        return [entry]
    folders = []  # each producer folder declares itself: a public one never opens its retained neighbours
    for child in sorted(entry.iterdir(), key=lambda path: path.name):
        try:
            if (_PRODUCER_FOLDER.fullmatch(child.name) and stat.S_ISDIR(child.lstat().st_mode)
                    and _present(child / PUBLISHED_DIAGNOSTICS_MARKER)):
                folders.append(child)
        except OSError as error:
            gaps.append((child, error))
    return folders


def run_diagnostics(run) -> tuple[list[Path], list[str], list[tuple[Path, OSError]]]:
    """(files, names left at the top, gaps) of one evidence run, by the layout its owners write.

    Its published diagnostics are ``ui/``, where scripts/safe_test.py and the commit gate point
    ``OUROBOROS_UI_EVIDENCE_DIR`` by default, and each producer folder ``<family>/<key>/`` its producer
    declared (``diagnostic_directory(..., publish=True)``: frames, facts, ``server-startup`` logs), without the
    declaration. Everything else stays with the run: the owner's records (``owner.json``, ``result.json``,
    ``source/``, the command's full streams), retained producer output, nested projections and any output
    outside that contract. A folder marked as another run is that owner's record; links and special files
    are never read. A path that cannot be listed or examined is a gap ``(path, error)``, and its siblings
    are still read."""
    run, roots, left, gaps = Path(run), [], [], []
    for entry in sorted(run.iterdir(), key=lambda path: path.name):  # names: Windows paths sort case-insensitively
        try:
            folders = _published_folders(entry, gaps)
        except OSError as error:
            gaps.append((entry, error))
            continue
        roots += folders
        if not folders:
            left.append(entry.name)

    def unlisted(error):  # os.walk's: a folder it could not list
        gaps.append((Path(error.filename) if error.filename else top, error))

    files = []
    for top in roots:
        for directory, dirs, names in os.walk(top, onerror=unlisted):  # links to folders are listed, never entered
            if EVIDENCE_RUN_MARKER in names:
                dirs[:] = []
                continue
            dirs.sort()
            for path in (Path(directory) / name for name in sorted(names) if name != PUBLISHED_DIAGNOSTICS_MARKER):
                try:
                    if stat.S_ISREG(path.lstat().st_mode):
                        files.append(path)
                except OSError as error:
                    gaps.append((path, error))
    return files, left, gaps


def export_diagnostics(raw, destination) -> dict:
    """Copy every evidence run's diagnostics (``run_diagnostics``) beneath ``raw`` to the same relative
    path beneath ``destination``, for publication apart from any proof. The source stays with its owner;
    a folder or leaf that cannot be read or copied is a named gap, never a reason to stop copying the rest."""
    raw, destination = Path(raw).resolve(), Path(destination)
    facts = {"runs": [], "files": 0, "bytes": 0, "errors": []}

    def gap(path, error):
        facts["errors"].append(f"{Path(os.path.relpath(path, raw)).as_posix()}: {type(error).__name__}: {error}")

    for directory, dirs, names in os.walk(raw, onerror=lambda error: gap(error.filename or raw, error)):
        dirs.sort()
        if EVIDENCE_RUN_MARKER not in names:
            continue
        dirs[:] = []  # a run's own tree is selected below, never searched for further runs
        run = Path(directory)
        relative = run.relative_to(raw)
        try:
            files, left, gaps = run_diagnostics(run)
        except OSError as error:
            gap(run, error)
            continue
        for path, error in gaps:
            gap(path, error)
        for path in files:
            target = destination / relative / path.relative_to(run)
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                facts["bytes"] += target.stat().st_size
                facts["files"] += 1
            except OSError as error:
                gap(path, error)
        facts["runs"].append({"run": relative.as_posix(), "files": len(files), "left": left})
    return facts


def _export_main(argv) -> int:
    """``python -m ouroboros.test_evidence export-diagnostics RAW DESTINATION``: 1 when a leaf is a gap."""
    if len(argv) != 3 or argv[0] != "export-diagnostics":
        print("usage: python -m ouroboros.test_evidence export-diagnostics RAW DESTINATION", file=sys.stderr)
        return 2
    facts = export_diagnostics(argv[1], argv[2])
    for row in facts["runs"]:
        print(f"CI_DIAGNOSTICS {row['run']}: {row['files']} file(s); left with the run: {', '.join(row['left'])}")
    for error in facts["errors"]:
        print(f"CI_DIAGNOSTICS_INCOMPLETE {error}")
    print(f"CI_DIAGNOSTICS_EXPORTED {facts['files']} file(s), {facts['bytes']} bytes, "
          f"from {len(facts['runs'])} run(s) into {argv[2]}", flush=True)
    return 1 if facts["errors"] else 0


def preview_file(path, limit=200_000) -> str:
    """Bound display, not storage; retain the beginning and the failing tail."""
    with Path(path).open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size <= limit:
            data = stream.read()
        else:
            head = limit // 3
            data = stream.read(head) + b"\n...(display bounded; full raw log retained)...\n"
            stream.seek(-(limit - head), os.SEEK_END)
            data += stream.read()
    return data.decode("utf-8", "replace")


class FileOutput:
    """One invocation's full streams; owner reaps before closing and reading."""
    def __init__(self, temp_root, label):
        self.temp_root, self.errors = Path(temp_root), []
        pointer = Path(temp_root) / EVIDENCE_POINTER
        parent = Path(pointer.read_text(encoding="utf-8").strip()) if pointer.is_file() else Path(temp_root) / "evidence"
        parent.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix=label + "-", dir=parent))
        self.stdout = (self.root / "stdout.bin").open("wb", buffering=0)
        try:
            self.stderr = (self.root / "stderr.bin").open("wb", buffering=0)
        except BaseException:
            self.stdout.close()
            raise

    def close(self):
        for stream in (self.stdout, self.stderr):
            try:
                stream.close()
            except OSError as exc:
                self.failed("close", exc)

    def failed(self, operation, exc):
        """Export failures never undo an already observed process exit or reap."""
        from ouroboros.test_environment import retain_tree
        error = f"{operation}: {exc}"
        self.errors.append(error)
        retain_tree(self.temp_root, f"test evidence incomplete: {error}")
        report_diagnostic(f"TEST_EVIDENCE_INCOMPLETE {self.root}: {error}")

    def preview(self, limit=200_000):
        parts = []
        for name in ("stdout.bin", "stderr.bin"):
            try:
                parts.append(preview_file(self.root / name, limit))
            except OSError as exc:
                self.failed(f"preview {name}", exc)
        return "".join(parts)

    def finish(self, **facts):
        for stream in (self.stdout, self.stderr):
            try:
                stream.flush()
                os.fsync(stream.fileno())
            except OSError as exc:
                self.failed("flush/fsync", exc)
        self.close()
        preview = self.preview()
        try:
            write_record(self.root / "result.json", {**facts, "evidence_errors": self.errors})
        except OSError as exc:
            self.failed("result publication", exc)
        return preview


class CapturedPass(tuple):
    """The existing three-value lane API, plus independent diagnostic status, the lane's token and its peak memory."""
    def __new__(cls, returncode, output, containment_error, evidence_errors=(), containment_token="", peak_rss_bytes=0):
        result = super().__new__(cls, (returncode, output, containment_error))
        result.evidence_errors, result.containment_token, result.peak_rss_bytes = list(evidence_errors), containment_token, peak_rss_bytes
        return result


def _gate_container(root, identity):
    """Resolve only this fresh gate's issued identity, using the shared scratch predicate."""
    from ouroboros.session_scratch import SCRATCH_WORKSPACE, _recorded_scratch
    from ouroboros.test_environment import temp_parents

    if identity is None:
        if (root.name == SCRATCH_WORKSPACE and root.parent.name.startswith("obs-")
                and root.parent.parent in temp_parents()):
            raise ValueError("no identity issued by this gate's fresh allocator")
        return root  # an older or nested gate: no new identity can be inferred for it
    if (not isinstance(identity, dict) or identity.get("schema_version") != 2
            or identity.get("path") != str(root.parent) or root.name != SCRATCH_WORKSPACE):
        raise ValueError("scratch identity was not issued for this gate workspace")
    return _recorded_scratch(root, identity)


def record_kept_scratch(ctx, root, kept, tokens, *, identity=None) -> None:
    """One session-scratch record (``workspace_preflight``'s shape, with what is kept and why) for a
    run's task: the scratch release over finished tasks then holds and releases a kept root like any
    task's scratch, with no reader, sweeper or age of its own. New identity comes from the fresh
    allocator's per-run carrier, not the contents of an unknown directory. Existing records are read
    and re-noted unchanged, v1 included. A run with no task or with an outer owner records nothing."""
    from ouroboros.session_scratch import recorded_scratch
    from ouroboros.session_scratch_removal import bind_preflight_task
    from ouroboros.test_environment import temp_parents
    from ouroboros.tool_access_paths import canonical_data_root
    from ouroboros.workspace_preflight import SESSION_SCRATCH_DIRNAME, _note_open_scratch, _owned_directory

    task_id, drive = str(getattr(ctx, "task_id", "") or ""), getattr(ctx, "drive_root", "")
    root = _gate_container(root, identity)
    if not task_id or not drive or root.parent not in temp_parents():
        return
    canonical = canonical_data_root(ctx)
    if identity is not None and root.name.startswith("obs-preflight-"):
        bind_preflight_task(root, canonical, task_id)
    owner = _owned_directory(drive, ("task_drives", task_id, SESSION_SCRATCH_DIRNAME, root.name), root)
    record = owner / "scratch.json"
    if os.path.lexists(record):
        if recorded_scratch(record) != root:
            raise ValueError("existing scratch record names another gate")
    else:
        if identity is None:
            raise ValueError("no identity issued by this gate's fresh allocator")
        write_record(record, {**identity, "kept": kept, "containment_tokens": tokens})
    _note_open_scratch(canonical, task_id, root.name, owner)


def finish_gate(evidence, verdict, phase, release, ctx=None) -> None:
    """Persist outcome before release; retention/evidence never rewrite a verdict.

    What stays is recorded with the outcome: the kept paths, why, the lanes' containment tokens
    and, for a task's run, one session-scratch record (``record_kept_scratch``)."""
    from ouroboros.session_scratch_removal import remove_nonce_container
    from ouroboros.test_environment import SCRATCH_CONTAINER_MARKER, kept_facts, marker_text, retain_tree, retained_folders

    cleanup = evidence.get("cleanup")
    # The run's own hold keeps its whole root; a marker beneath the root keeps only its folder.
    hold = (cleanup[4] if cleanup else "") or evidence.get("retain_reason", "")
    if cleanup and os.environ.get("OUROBOROS_PREFLIGHT_KEEP") == "1":
        hold = hold or "explicit preflight debug retention"
    kept = retained_folders(cleanup[1]) if cleanup and not hold else {}
    if cleanup and cleanup[1] in kept:
        hold = marker_text(kept[cleanup[1]][0])
    reason = hold or next((marker_text(found_in[0]) for found_in in kept.values()), "")
    container, release_allowed = cleanup[1] if cleanup else None, True
    try:
        if cleanup:
            container = _gate_container(cleanup[1], evidence.get("scratch_ownership"))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reason = hold = f"gate scratch identity unconfirmed: {exc}"
        release_allowed = False
        report_diagnostic(f"PREFLIGHT_EVIDENCE_INCOMPLETE {reason}")
    errors = evidence.setdefault("evidence_errors", [])
    if not release_allowed:
        errors.append(reason)
    record = {"verdict": verdict, "phase": phase, "reused_from": evidence.get("reused_from"),
              "execution": evidence.get("reuse", evidence.get("execution", "not_run")),
              "scratch": str(cleanup[1]) if cleanup else None, "scratch_ownership": evidence.get("scratch_ownership"),
              "containment_error": cleanup[4] if cleanup else None,
              "lanes": evidence.get("lanes", []), "workers": evidence.get("workers"),
              "budget_seconds": evidence.get("budget_seconds"), "elapsed_seconds": evidence.get("elapsed_seconds"),
              **{key: evidence[key] for key in ("block_cause", "whose") if key in evidence},
              "diagnostics_incomplete": bool(evidence.get("evidence_errors")) or not release_allowed,
              "evidence_errors": errors,
              "retention_reason": reason, "cleanup": "pending" if cleanup else "not_created",
              "kept": [], "containment_tokens": []}
    try:
        write_record(evidence["path"] / "result.json", record)
    except OSError as exc:
        reason = hold = f"gate evidence write failed: {exc}"
        record["diagnostics_incomplete"] = True
        record["evidence_errors"].append(reason)
        report_diagnostic(f"PREFLIGHT_EVIDENCE_INCOMPLETE {exc}")
    if cleanup:
        marked = bool(hold) and retain_tree(cleanup[1], hold)
        cleanup_status, kept_by_release = "unconfirmed", None
        held_root = cleanup[1]
        try:
            if release_allowed:
                kept_by_release = release(*cleanup[:4], hold)
                if container != cleanup[1] and not (hold or kept or kept_by_release):
                    try:
                        os.lstat(cleanup[1])
                    except FileNotFoundError:  # unreadable is not absent; the outer nonce must still match
                        remove_nonce_container(container, SCRATCH_CONTAINER_MARKER,
                                               verify=lambda: _gate_container(cleanup[1], evidence["scratch_ownership"]))
                cleanup_status = "released"
            if container.exists():
                cleanup_status = "retained"
        except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError) as exc:
            reason = hold = f"scratch release failed: {exc}"
            held_root = container
            # The directory can disappear during removal, or survive without a writable marker.
            if retain_tree(container, reason) and os.path.lexists(container):
                cleanup_status = "retained"
            else:
                cleanup_status = "unconfirmed"
        else:
            # A whole-root keep, by this gate's hold or the release's own cause (a Git removal that failed or
            # timed out), is "retained" only with a confirmed marker. Without one no scratch record is written
            # either: custody would delete an unmarked recorded tree once its task is over. The verdict stands.
            answered = isinstance(kept_by_release, tuple)
            if cleanup_status == "retained" and (hold or answered):
                if not hold:
                    reason, kept = kept_by_release[0], {}
                if not (marked or (answered and kept_by_release[1])):
                    reason = f"{reason}; retention marker not confirmed"
                    cleanup_status = "unconfirmed"
        record.update(cleanup=cleanup_status, retention_reason=reason)
        if cleanup_status == "retained":
            report_diagnostic(f"PREFLIGHT_RETAINED {held_root}: {reason or 'release incomplete'}")
            facts = kept_facts(kept) if kept and not hold else [
                {"path": str(held_root), "reasons": [(reason or "release incomplete").split("\n")[0]]}]
            tokens = [token for token in evidence.get("containment_tokens", ()) if token]
            record.update(kept=facts, containment_tokens=tokens)
            try:
                record_kept_scratch(ctx, cleanup[1], facts, tokens, identity=evidence.get("scratch_ownership"))
            except (OSError, ValueError, KeyError, TypeError) as exc:  # the tree stays either way; its record is a gap
                record["diagnostics_incomplete"] = True
                record["evidence_errors"].append(f"no scratch record: {exc}")
                report_diagnostic(f"PREFLIGHT_EVIDENCE_INCOMPLETE {cleanup[1]}: no scratch record: {exc}")
        elif cleanup_status == "unconfirmed":
            report_diagnostic(f"PREFLIGHT_CLEANUP_UNCONFIRMED {container}: {reason}")
        try:
            write_record(evidence["path"] / "result.json", record)
        except OSError as exc:
            report_diagnostic(f"PREFLIGHT_EVIDENCE_INCOMPLETE {exc}")


def remove_scratch_tree(path) -> None:
    """Release an ended declared tree, including Windows read-only Git objects.

    Unlike subagent_worktrees._force_rmtree this reports a failed retry: test
    owners must retain/disclose it, not silently report a successful deletion.
    """
    def onerror(function, name, info):
        if os.name != "nt" or not isinstance(info[1], PermissionError):
            raise info[1]
        os.chmod(name, stat.S_IREAD | stat.S_IWRITE)
        function(name)  # Sharing/ACL failures still propagate to the owner.

    shutil.rmtree(path, onerror=onerror)


def preflight_owner_record(repo: Path | None) -> dict:
    """The process and repository facts shared by allocation and Git add."""
    from ouroboros.process_identity import process_kernel_birth as birth

    return {"pid": os.getpid(), "birth": birth(os.getpid()), **({"repo": os.fspath(repo)} if repo is not None else {})}


def stamp_preflight_owner(container: Path, *, repo: Path | None = None, materializing: bool | None = None) -> bool:
    """Update add custody without changing the existing Keep binding (nested gate: False)."""
    from ouroboros.test_environment import PREFLIGHT_OWNER_MARKER
    from ouroboros.utils import atomic_write_json

    stamp = container / PREFLIGHT_OWNER_MARKER
    if not container.name.startswith("obs-preflight-"):
        return False
    if not stat.S_ISREG(stamp.lstat().st_mode):
        raise ValueError("preflight owner marker is not a regular file")
    record = json.loads(stamp.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError("preflight owner marker is not a record")
    if materializing is not None:
        record["materializing"] = materializing
    atomic_write_json(stamp, {**record, **preflight_owner_record(repo)})
    return True


# Test scratch retained for a reaped runner failure stays this long after its owner died, for diagnosis.
_RETAINED_PREFLIGHT_MIN_AGE_SEC = 24 * 3600.0
_WORKTREE_REMOVAL_FAILURE = "git worktree removal failed:"
_REAPED_RUNNER_FAILURES = (_WORKTREE_REMOVAL_FAILURE, "scratch release failed:")


def _reaped_runner_failure_text(markers: list[Path]) -> str:
    """The retention text when every line of every marker is a reaped runner failure, else ``""`` (held)."""
    from ouroboros.test_environment import RETENTION_MARKER

    texts: list[str] = []
    for marker in markers:
        if marker.name != RETENTION_MARKER or marker.is_symlink():
            return ""  # a subtree that could not be walked
        try:
            text = marker.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return ""
        lines = [line for line in text.splitlines() if line.strip()]
        if not lines or not all(line.startswith(_REAPED_RUNNER_FAILURES) for line in lines):
            return ""
        texts.append(text.strip())
    return "\n".join(texts)


def sweep_abandoned_preflight_trees(repo: Path, *, data_root=None, min_age_sec: float = 3600.0) -> int:
    """Reap abandoned preflights with settled custody; Keep and unproven registration retain them."""
    from ouroboros import maintenance_jobs
    from ouroboros.install_identity import canonical_root
    from ouroboros.session_scratch_removal import PreflightKeep, preflight_sweep_proof, remove_nonce_container
    from ouroboros.test_environment import (
        SCRATCH_CONTAINER_MARKER, SCRATCH_WORKSPACE,
        default_temp_parent, retention_markers, session_scratch_parent,
    )
    from ouroboros.worktree_removal import (
        listed_worktree, remove_worktree_registration, repo_worktrees_registry, worktree_gitdir,
    )

    now, uid, removed = time.time(), getattr(os, "getuid", lambda: None)(), 0
    repo_worktrees = repo_worktrees_registry(Path(repo))
    keep = PreflightKeep(Path(data_root) if data_root is not None else canonical_root())
    for parent in dict.fromkeys((default_temp_parent(), session_scratch_parent())):
        if not parent.is_dir():
            continue
        for entry in list(parent.iterdir()):
            if not entry.name.startswith("obs-preflight-") or not entry.is_dir() or entry.is_symlink():
                continue
            try:
                st = entry.lstat()
                if (uid is not None and st.st_uid != uid) or (now - st.st_mtime < min_age_sec):
                    continue
                owner, verify = preflight_sweep_proof(entry, st)
                if not isinstance(owner, dict) or ("materializing" in owner and owner["materializing"] is not False):
                    continue  # an add its owner began and never measured gone holds all, gitfile or not, lock or not
                if maintenance_jobs.runner_alive({"runner": owner}) is not False:
                    continue
                retained = ""  # walked only once the owner is proven gone: a live or unrecorded tree costs no walk
                if markers := retention_markers(entry):
                    retained = _reaped_runner_failure_text(markers)
                    if not retained or now - st.st_mtime < _RETAINED_PREFLIGHT_MIN_AGE_SEC:
                        continue
                current, legacy = entry / SCRATCH_WORKSPACE / "repo", entry / "repo"
                wt = current if os.path.lexists(current) else legacy
                if wt.is_symlink() or current.parent.is_symlink():
                    continue
                git_entry = wt / ".git"
                with keep.gate(entry, owner) as held:
                    if held:
                        continue
                    verify()  # no Git removal after observing another owner or container under the gate
                    if os.path.lexists(git_entry):
                        if repo_worktrees is None or worktree_gitdir(wt).resolve(strict=False).parent != repo_worktrees:
                            continue
                        ended = owner.get("materializing") is False  # its add measured gone: no Git writes there
                        if remove_worktree_registration(repo, wt, override_initializing=ended, timeout=15):
                            continue  # Git still lists it or we could not read the list
                    # Shared temp parents hold other repos' trees: no gitfile clears a failed removal or proves none.
                    elif any(line.startswith(_WORKTREE_REMOVAL_FAILURE) for line in retained.splitlines()):
                        log.warning("Preflight tree %s kept: Git removal failed and no gitfile identifies its repository", entry)
                        continue
                    elif not isinstance(recorded := owner.get("repo"), str) or not Path(recorded).is_absolute() or (
                            repo_worktrees is None or repo_worktrees_registry(Path(recorded)) != repo_worktrees):
                        log.warning("Preflight tree %s kept: no gitfile or recorded owner of this repository", entry)
                        continue
                    elif any(listed_worktree(repo, path)[0] != "not listed" for path in (current, legacy)):
                        log.warning("Preflight tree %s kept: Git has or may still have a worktree registration", entry)
                        continue
                    if retained:
                        log.info("Sweeping dead-owner preflight tree %s retained for: %s", entry, retained)
                    remove_nonce_container(entry, SCRATCH_CONTAINER_MARKER, verify=verify)
                    if not os.path.lexists(entry):
                        removed += 1
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError):
                continue
    return removed


if __name__ == "__main__":
    raise SystemExit(_export_main(sys.argv[1:]))
