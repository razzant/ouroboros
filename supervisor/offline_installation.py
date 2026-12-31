"""One-shot CLI admission to a stopped installation from a separate trusted copy.

Keep this module stdlib-only until bind(). The first package import can run
body adoption and config freezes paths at import. Nothing here boots the app,
loads the selected checkout as Python, or claims a launch on its behalf.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time
from typing import Callable


_PATHS = {"app_root": "APP_ROOT", "repo": "REPO_DIR", "profile": "DATA_DIR",
          "settings_path": "SETTINGS_PATH", "pid_file": "PID_FILE"}
_ADOPTION = "ouroboros-body-adoption"
_OID = r"[a-f0-9]{40}(?:[a-f0-9]{24})?"


def _absolute(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute() or not path.name:
        raise argparse.ArgumentTypeError("use an absolute installation path")
    return path


def add_installation_paths(parser: argparse.ArgumentParser) -> None:
    for key in _PATHS:
        parser.add_argument("--" + key.replace("_", "-"), type=_absolute, required=True)


def _reparse(info: os.stat_result) -> bool:
    return bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def directory(path: Path) -> tuple[int, int]:
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or _reparse(info) or path.resolve(strict=True) != path:
        raise ValueError(f"Expected a physical directory at {path}.")
    return info.st_dev, info.st_ino


def _regular(path: Path) -> os.stat_result:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or _reparse(info) or info.st_nlink != 1:
        raise ValueError(f"Expected a single regular file at {path}.")
    return info


def present(path: Path) -> bool:
    from ouroboros.installation_stop import confirm_absent

    try:
        path.lstat()
    except FileNotFoundError:
        confirm_absent(path)
        return False
    return True


@contextmanager
def _read_stream(path: Path):
    """No symlink, alias, short read or replacement between lookup and read."""
    from ouroboros.utils import file_identity

    original = file_identity(_regular(path))
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if file_identity(os.fstat(stream.fileno())) != original:
            raise ValueError(f"File changed while opening {path}.")
        yield stream, original
        if (stream.tell() != original[2] or file_identity(os.fstat(stream.fileno())) != original
                or file_identity(_regular(path)) != original):
            raise ValueError(f"File changed while reading {path}.")


def read_file(path: Path) -> tuple[bytes, tuple]:
    with _read_stream(path) as (stream, original):
        return stream.read(), original


def file_digest(path: Path, *, prefix_size: int | None = None, read_suffix=None) -> tuple[int, str]:
    """Hash the whole file, or a published prefix followed by complete JSONL records.

    Consume the suffix on the same descriptor so _read_stream still checks EOF and identity.
    """
    digest = hashlib.sha256()
    with _read_stream(path) as (stream, original):
        size = original[2] if prefix_size is None else prefix_size
        if type(size) is not int or not 0 <= size <= original[2]:
            raise ValueError(f"Invalid or truncated publication at {path}.")
        left, boundary = size, size == 0
        while left:
            chunk = stream.read(min(left, 1024 * 1024))
            if not chunk:
                raise ValueError(f"Short read at {path}.")
            digest.update(chunk)
            left -= len(chunk)
            boundary = chunk.endswith(b"\n")
        if size < original[2]:
            if not boundary:
                raise ValueError(f"No complete published prefix at {path}.")
            if read_suffix is not None:
                read_suffix(stream, size)
            else:
                for line in stream:
                    if not line.endswith(b"\n"):
                        raise ValueError(f"Incomplete appended record at {path}.")
                    object_from(line)
        return size, digest.hexdigest()


def encoded(value) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def object_from(raw: bytes, *, parse_float=None) -> dict:
    def unique(pairs):
        row = dict(pairs)
        if len(row) != len(pairs):
            raise ValueError("Duplicate JSON fields in recovery evidence.")
        return row

    value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_float=parse_float)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object in recovery evidence.")
    encoded(value)  # also rejects NaN, Infinity and overflow to infinity
    return value


def record(path: Path, *, optional=False):
    if optional and not present(path):
        return None
    return object_from(read_file(path)[0])


def bound_paths(root, repo_dir):
    """Match the configured process to the physical drive and checkout at either entry."""
    from ouroboros import config, install_identity, launch_roots
    from supervisor import git_ops

    root, repo = Path(root).resolve(strict=True), Path(repo_dir).resolve(strict=True)
    launch = launch_roots.configured_roots()
    frozen = tuple(getattr(config, name) for name in _PATHS.values())
    if not all(launch_roots.same_location(a, b) for a, b in zip(launch[:5], frozen, strict=True)):
        raise ValueError("The launch environment changed after configuration.")
    if not (root == install_identity.layout_root(root) == launch.data_dir.resolve(strict=True)
            == git_ops.current_drive_root().resolve(strict=True)
            and repo == launch.repo_dir.resolve(strict=True) == git_ops.current_repo_dir().resolve(strict=True)):
        raise ValueError("The running installation and the selected checkout or profile disagree.")
    directory(root / "state")
    directory(repo / ".git")
    return root, repo, dict(profile=str(root), repo=str(repo))


def identity_inputs(root, *, optional_install):
    """Read the primary only. Only its owner can promote a backup."""
    from ouroboros import install_identity, launch_roots
    from ouroboros.installation_stop import unconfirmed_controls

    identity = record(root / install_identity.IDENTITY_PATH, optional=optional_install)
    state_path = launch_roots.STATE_COPIES[0]
    raw, _ = read_file(root / state_path)
    state = object_from(raw)
    unknown = unconfirmed_controls(state)
    if not state or "_state_read" in state or unknown is None or set(unknown).intersection(
            {"initialization_id", "managed_update_attempt", "current_sha", "current_branch"}):
        raise ValueError("The primary state has unconfirmed Update evidence.")
    return identity, state, raw, record(launch_roots.witness_path(root), optional=True)


def store_identities(paths):
    """Inventory the files without opening SQLite under another owner's locks."""
    files = {}
    for path in paths:
        if present(path):
            info = _regular(path)
            if not info.st_size or info.st_size % 512:
                raise ValueError("Empty or truncated store in the Update profile.")
            files[path] = (info.st_dev, info.st_ino)
        for suffix in ("-wal", "-shm", "-journal"):
            sibling = path.with_name(path.name + suffix)
            if present(sibling):
                if path not in files:
                    raise ValueError("A store sidecar has lost its database.")
                _regular(sibling)
    remnants = tuple(path.name + suffix for path in paths for suffix in (".import-", ".exported-"))
    with os.scandir(paths[0].parent) as entries:
        if any(entry.name.startswith(remnants) for entry in entries):
            raise ValueError("An interrupted import or earlier export needs its original observation.")
    return files


def profile_path(root, name):
    """Rebase only the writer's data root. Never follow a link below it to find a match."""
    path = Path(name)
    if not path.is_absolute() or str(path) != name or ".." in path.parts:
        raise ValueError("Invalid address in the Update profile.")
    if path.parts[:len(root.parts)] == root.parts:
        return path
    # The offline launch can already have replaced the server's spelling.
    # Stop at the first entry into this profile, even for a link back to the root.
    prefix = Path(path.anchor)
    for part in path.parts[1:]:
        prefix /= part
        physical = prefix.resolve(strict=True)
        if physical == root and prefix.samefile(root):
            return root / path.relative_to(prefix)
        if physical.is_relative_to(root):
            break
    raise ValueError("The recorded address does not belong to this profile.")


def _contains(parent: Path, path: Path) -> bool:
    # The filesystem can equate spellings that pathlib on POSIX does not.
    return path.is_relative_to(parent) or any(parent.samefile(p) for p in path.parents)


def _settings_location(path: Path) -> tuple[Path, tuple[str, ...]]:
    """Bind a possibly absent Settings path without creating its parent directories."""
    if not path.is_absolute() or not path.name or ".." in path.parts:
        raise ValueError(f"Expected an absolute settings file path at {path}.")
    for parent in path.parents:
        try:
            info = parent.lstat()
        except FileNotFoundError:
            continue
        tail = path.relative_to(parent).parts
        if len(tail) > 1 and (not stat.S_ISDIR(info.st_mode) or _reparse(info)):
            raise ValueError(f"Expected a physical Settings parent at {parent}.")
        anchor = parent.resolve(strict=True)
        directory(anchor)
        return anchor, tail
    raise ValueError(f"Cannot identify a Settings parent at {path}.")


def _settings_path(path: Path) -> Path:
    anchor, tail = _settings_location(path)
    return anchor.joinpath(*tail)


def _validate_paths(args, source: Path) -> dict:
    roots = {}
    anchor, tail = _settings_location(args.settings_path)
    for path in (source, source / ".git", args.repo, args.repo / ".git", args.app_root,
                 args.profile, args.profile / "state", args.pid_file.parent, anchor):
        roots[str(path)] = directory(path)
    for a, b in ((source, args.repo), (source, args.profile), (args.repo, args.profile)):
        if a.samefile(b) or _contains(a, b) or _contains(b, a):
            raise ValueError("Use separate recovery, installed and profile directories.")
    for checkout in (source, args.repo):
        if any(_contains(checkout, p) for p in (anchor / tail[0], args.pid_file)):
            raise ValueError("Settings and the launcher PID file must be outside both checkouts.")
        # Do this even for the trusted helper, BEFORE importing ouroboros.
        try:
            (checkout / ".git" / _ADOPTION).lstat()
        except FileNotFoundError:
            pass
        else:
            raise ValueError(f"A body adoption is pending at {checkout}.")
    for name in ("state", "locks", "archive"):
        folder = args.profile / name
        if folder.is_dir() and _contains(folder, args.pid_file):
            raise ValueError("The launcher PID file must be separate from state, locks and recovery evidence.")
    for path in (args.pid_file, args.settings_path):
        try:
            _regular(path)
        except FileNotFoundError:
            pass  # Neither file is required. Confirm absence after binding the package.
    return roots


def bind(args, source: Path) -> None:
    """Bind once in a fresh isolated interpreter. Never redirect a conflicting launch."""
    for name, variable in _PATHS.items():
        path = getattr(args, name)
        if name == "settings_path":
            path = _settings_path(path)
        elif name == "pid_file":
            path = path.parent.resolve(strict=True) / path.name
        else:
            path = path.resolve(strict=True)
        configured = os.environ.get("OUROBOROS_" + variable)
        if configured is not None:
            selected = Path(configured)
            resolved = _settings_path(selected) if name == "settings_path" else selected.resolve()
            if not selected.is_absolute() or resolved != path:
                raise ValueError(f"The launch environment disagrees with --{name.replace('_', '-')}.")
        setattr(args, name, path)
    managed = os.environ.get("OUROBOROS_MANAGED_REPO_DIR")
    if managed is not None and (not Path(managed).is_absolute() or Path(managed).resolve() != args.repo):
        raise ValueError("The launcher names another checkout.")
    _validate_paths(args, source)
    os.environ.update({"OUROBOROS_" + var: str(getattr(args, key)) for key, var in _PATHS.items()})
    _select_local_git(args, source)
    _check_binding(args)


def _check_binding(args) -> None:
    from ouroboros import config, deployment_policy, launch_roots
    from supervisor import git_ops, state

    paths = tuple(getattr(args, k) for k in _PATHS)
    if (launch_roots.configured_roots()[:5] != paths or tuple(getattr(config, k) for k in _PATHS.values()) != paths
            or state.DRIVE_ROOT != args.profile or state.STATE_PATH != args.profile / "state/state.json"
            or git_ops.current_drive_root() != args.profile
            or git_ops.current_repo_dir() != args.repo):
        raise ValueError("The launch paths disagree. Use a fresh interpreter in the launch environment.")
    if refusal := deployment_policy.body_replacement_refusal():
        raise ValueError(refusal)


def _lock_paths(args):
    from ouroboros.server_entrypoint import SERVER_LOCK_NAME

    locks = args.profile / "locks"
    return (args.pid_file, args.profile / "state" / SERVER_LOCK_NAME,
            locks / "managed_update.lock", locks / "git-bootstrap.lock")


def _settings_stamp(path: Path) -> tuple | None:
    from ouroboros.utils import file_identity

    return file_identity(_regular(path)) if present(path) else None


@contextmanager
def admission(args, *, apply: bool):
    """Preview only probes existing names. Apply holds all four locks to the last sync."""
    from ouroboros import launch_roots, platform_layer as platform
    from ouroboros.installation_stop import confirm_absent
    from supervisor import git_ops, update_merge

    launcher, server, update, boot = _lock_paths(args)
    if any(launch_roots.same_location(args.settings_path, p) for p in (launcher, server, update, boot)):
        raise ValueError("Settings and an installation lock coincide.")
    if present(update.parent):
        directory(update.parent)

    def settings_state():
        parent, tail = _settings_location(args.settings_path)
        if len(tail) > 1:
            confirm_absent(parent / tail[0])
        return parent, directory(parent), tail, _settings_stamp(args.settings_path)

    settings = settings_state()
    with ExitStack() as held:
        names = {}
        missing = []
        for path in (launcher, server, update, boot):
            exists = present(path)
            if exists:
                _regular(path)
            if apply and path in (update, boot):
                continue  # taken by their owners below
            if not apply and not exists:
                missing.append(path)
                continue
            try:
                # No PID stamp, truncation or unlink. The kernel hold is the admission.
                flags = os.O_RDWR | os.O_CREAT if apply else os.O_RDONLY
                fd = os.open(path, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0), 0o600)
                held.callback(os.close, fd)
                if path == boot:
                    if platform.lock_owner_may_hold(path, fd):
                        raise ValueError("Git bootstrap may still own this installation.")
                elif apply:
                    platform.file_lock_exclusive_nb(fd)
                else:
                    platform.file_lock_shared(fd, blocking=False)
                if path != boot:
                    held.callback(platform.file_unlock, fd)
                names[path] = os.fstat(fd)
            except OSError as exc:
                raise OSError(f"Cannot establish stopped installation at {path}: {exc}") from exc
        if apply:
            handle = update_merge.acquire_update_lock()
            held.callback(update_merge.release_update_lock, handle)
            names[update] = os.fstat(handle.fileno())
            # acquire_update_lock relinquishes its short bootstrap hold.
            held.enter_context(git_ops.bootstrap_transition_lock(timeout_sec=0, data_dir=args.profile))
            names[boot] = _regular(boot)

        def check():
            if settings_state() != settings:
                raise ValueError("Settings changed during recovery.")
            if present(update.parent):
                directory(update.parent)
            for path in missing:
                confirm_absent(path)
            for path, info in names.items():
                if not os.path.samestat(_regular(path), info):
                    raise ValueError(f"Installation lock changed at {path}.")

        check()
        yield check


def _stopped(root: Path) -> None:
    from ouroboros import body_adoption, body_switch, launch_custody, platform_layer, process_custody
    from ouroboros.installation_stop import confirm_absent
    from ouroboros.owned_shutdown import owned_records

    state = root / "state"
    server = state / "server_process.json"
    if present(server):
        record = object_from(read_file(server)[0])
        pid = record.get("pid")
        if (type(pid) is not int or pid <= 0 or not (platform_layer.pid_provably_gone(pid)
                or "start_time" in process_custody.measured_identity_mismatch(record).get("mismatches", ()))):
            raise ValueError("The recorded server's exit is unconfirmed.")
    found, gaps, readable = launch_custody.writer_selection(root)
    if found or gaps or readable is not True:
        raise ValueError("Local writers may still be running or process custody is unreadable.")
    # A workspace executor may have only its installation record, with
    # no ledger launch. Offline cannot query a container to prove exit.
    damaged = set()
    records = owned_records(root, strict=True, only=set(), damaged=damaged, pid_versions=[])
    if damaged or any(row.get("kind") in ("foreground", "service") or row.get("unconfirmed_since")
                      for row in records):
        raise ValueError("Process ownership or a workspace executor stop is unconfirmed.")
    helper = body_adoption.helper_dir(root)
    if present(helper):
        directory(helper)
    confirm_absent(helper / body_switch.HANDOFF_NAME)
    campaign = state / "evolution_campaign.json"
    if present(campaign):
        evolution = object_from(read_file(campaign)[0])
        if evolution.get("active_transaction") is not None and evolution.get("status") in ("active", "paused"):
            raise ValueError("Evolution still owns the checkout.")


def _settings_revision(path: Path) -> str | None:
    """Only the strict reader can prove absence, including the launch's integrity pin."""
    from ouroboros import settings_integrity

    stamp = _settings_stamp(path)
    snapshot = {}
    settings = settings_integrity.read_settings_json_strict(path, as_stored=True, snapshot_out=snapshot)
    if stamp is None:
        if settings is None and not present(path):
            return None
    elif (isinstance(settings, dict) and snapshot.get("stamp")
          and snapshot["stamp"] == settings_integrity.settings_file_stamp(path)
          and stamp == _settings_stamp(path)):
        return hashlib.sha256(encoded([settings, stamp])).hexdigest()
    raise ValueError("Cannot confirm this Settings revision.")


def installation(args, source: Path) -> dict:
    """Return only binding facts. Never initialize a copy or publish Settings data."""
    from ouroboros import install_identity, launch_roots
    from supervisor import state

    _check_binding(args)
    roots = _validate_paths(args, source)
    root = args.profile
    record = object_from(read_file(root / install_identity.IDENTITY_PATH)[0])
    identity = install_identity.recorded_id(root)
    if (not identity or record.get("id") != identity or not isinstance(record.get("root"), str)
            or not install_identity._same_root(record["root"], root)
            or install_identity.layout_root(root) != root):
        raise ValueError("Select this installation's original profile.")
    original = object_from(read_file(root / launch_roots.WITNESS_REL)[0])
    status, witness = launch_roots.read_witness(root)
    generation = witness.get("initialization_id")
    if (status != "ok" or witness.get("phase") != "complete" or not isinstance(generation, str) or not generation
            or encoded(original) != encoded(witness)):
        raise ValueError("Cannot confirm completed profile initialization or Reset.")
    _regular(state.STATE_PATH)
    current = state.read_state(root)
    if (current.source != "primary" or current.quality not in state.CURRENT_QUALITIES
            or current.values.get("initialization_id") != generation):
        raise ValueError("Cannot match the primary state to the initialized profile.")
    _stopped(root)
    return {**{key: str(getattr(args, key)) for key in _PATHS}, "source": str(source),
            "directories": roots, "install_id": identity, "initialization_id": generation,
            "settings_revision": _settings_revision(args.settings_path)}


def _select_local_git(args, source: Path) -> None:
    """Pin one executable. Never search past an unverified Git or probe a program in the data or either tree."""
    from ouroboros import git_selection as selection
    from ouroboros.git_observation import host_git_env, with_git_config

    selection.require_local_git_environment()
    if any(key in os.environ for key in ("GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT", "GIT_REPLACE_REF_BASE")):
        raise ValueError("Run outside a parent Git command with no injected Git configuration.")
    # No trace destinations, helpers, external diffs, global filters or repository overrides.
    for key in tuple(os.environ):
        if key.startswith("GIT_"):
            del os.environ[key]
    env = host_git_env()
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_ATTR_NOSYSTEM="1",
               GIT_NO_REPLACE_OBJECTS="1", GIT_TERMINAL_PROMPT="0", GIT_NO_LAZY_FETCH="1",
               GIT_ALLOW_PROTOCOL="", GIT_PAGER="")
    # Keep personal ignore files out of --exclude-standard, even the default XDG file.
    # Observe literal names as in git_observation.read_target_files.
    for key, value in (("core.fsmonitor", "false"), ("core.untrackedCache", "false"),
                       ("core.excludesFile", os.devnull), ("core.precomposeunicode", "false"),
                       ("core.attributesFile", os.devnull), ("core.hooksPath", os.devnull),
                       ("maintenance.auto", "false"), ("log.showSignature", "false"), ("submodule.recurse", "false")):
        env = with_git_config(env, key, value)

    # select_git's normal search probes multiple programs through temporary
    # files. Use its file-only lookup for this read-only entry and probe once.
    selected = env.get(selection.SELECTED_GIT_ENV)
    if selected is None:
        parts = env.get("PATH", "").split(os.pathsep)
        index, selected = selection._first_git(parts, sys.platform)
        if index < 0 or not os.path.isabs(parts[index]):
            raise ValueError("Select a local Git on an absolute search path.")
    if not os.path.isabs(selected):
        raise ValueError("The launcher's selected Git must have an absolute path.")
    executable = Path(selected).resolve(strict=True)
    if sys.platform == "darwin" and str(executable) == selection.APPLE_GIT_STUB:
        # The stub can open a system installation dialog.
        developer = selection._apple_developer_git(
            env, subprocess.run, time.monotonic() + selection.BOOT_CHECKOUT_TIMEOUT_SEC)
        if not developer:
            raise ValueError("Cannot identify a local developer Git.")
        executable = Path(developer).resolve(strict=True)
    if (not executable.is_file() or any(_contains(path, executable) for path in (args.repo, source, args.profile))
            or sys.platform == "darwin" and str(executable) == selection.APPLE_GIT_STUB):
        raise ValueError("Use a trusted local Git outside both checkouts and the profile.")
    # Rebuild the bundle's relocation settings from the verified entry, never from inherited GIT_*.
    bundle = executable.parent.parent
    if bundle.name == selection.BUNDLED_GIT_DIR and executable == selection._bundled_entry(bundle, sys.platform):
        env.update(selection.bundled_environment(bundle, env))
    env[selection.SELECTED_GIT_ENV] = str(executable)
    os.environ.update(env)
    if not _git(source, "--version").startswith(b"git version "):
        raise ValueError("The selected Git could not be verified.")


def _git(repo: Path, *args: str, stdin: bytes = b"") -> bytes:
    from ouroboros.git_observation import host_git_env
    from ouroboros.git_selection import selected_git
    from supervisor import git_ops

    code, out, err = git_ops._run_git_process_bounded(
        [selected_git(os.environ), *args], cwd=repo, env=host_git_env(), text=False,
        timeout=30, require_settled=True, input_data=stdin or subprocess.DEVNULL)
    # An exit-zero directory scan can still be incomplete.
    if code != 0 or err != b"" or not isinstance(out, bytes):
        raise ValueError(f"Git {args[0]} in {repo} was inconclusive (exit {code}): {os.fsdecode(err)}")
    return out


def _line(repo: Path, *args: str) -> str:
    from ouroboros.git_observation import git_output_line

    raw = _git(repo, *args)
    if not raw.endswith(b"\n"):
        raise ValueError(f"Missing Git {args[0]} result.")
    return git_output_line(raw)


def _idle(repo: Path, own_marker: str) -> bool:
    """Verify an idle checkout and return whether implicit CRLF is a possible checkout form."""
    from ouroboros.git_observation import nul_git_rows
    from ouroboros.git_selection import SOURCE_BOOTSTRAP_PENDING
    from ouroboros.installation_stop import confirm_absent
    from supervisor import git_ops

    git = repo / ".git"
    directory(git)
    for name in (*git_ops._bootstrap_git_markers(), SOURCE_BOOTSTRAP_PENDING, _ADOPTION,
                 "commondir", "index.lock", "HEAD.lock", "packed-refs.lock", "config.lock", "refs/stash.lock",
                 "MERGE_AUTOSTASH", "MERGE_MSG", "AUTO_MERGE", "REBASE_HEAD", "info/grafts",
                 "objects/info/alternates", "objects/info/http-alternates"):
        if name != own_marker:
            confirm_absent(git / name)
    for name in ("objects", "refs", "info", "objects/info", "hooks"):
        if present(git / name):
            directory(git / name)
    if present(git / "hooks") and any(not p.name.endswith(".sample") for p in (git / "hooks").iterdir()):
        raise ValueError(f"Git hooks are present in {repo}.")
    for name in ("config", "HEAD", "index"):
        _regular(git / name)
    # Inspect the local config itself, before accepting reads under the
    # invocation overrides. No external program is needed to establish equality.
    config = "config", "--file", str(git / "config"), "--no-includes", "--null"
    keys = {key.lower() for key in nul_git_rows(_git(repo, *config, "--name-only", "--list"))}
    # Linked worktrees can enable this extension for the whole repository
    # without adding any configuration to the main checkout.
    confirm_absent(git / "config.worktree")
    for key in keys:
        if key.startswith((b"include.", b"includeif.", b"filter.", b"core.hookspath")):
            raise ValueError("Cannot verify a checkout with local includes, hooks or filters.")
    if b"core.autocrlf" in keys:
        value = _git(repo, *config, "--get", "core.autocrlf").lower()
        return value in (b"true\0", b"yes\0", b"on\0", b"1\0")
    # MinGit ships autocrlf=true in its system config. Never load that or the user's
    # config to guess what wrote the files. Prove the Windows form byte for byte.
    return sys.platform == "win32"


def _crlf_checkout(repo: Path, git, expected: dict[str, bytes], actual: dict[str, bytes],
                   autocrlf: bool) -> dict[str, str]:
    """Prove all raw differences in a batch, without Git conversion drivers or index refresh."""
    from ouroboros.git_observation import nul_git_rows
    from ouroboros.installation_stop import confirm_absent

    changed = {os.fsencode(name): name for name, oid in expected.items() if actual[name] != oid}
    if not changed:
        return {}
    confirm_absent(repo / ".git/info/attributes")
    request = b"".join(path + b"\0" for path in changed)

    def attributes(*options):
        # --all omits unspecified attributes, but reports a driver literally named "unspecified".
        rows = iter(nul_git_rows(git("check-attr", *options, "--all", "-z", "--stdin", stdin=request)))
        attrs = {path: {} for path in changed}
        for path, key, value in zip(rows, rows, rows, strict=True):
            if (path not in attrs or key in attrs[path]
                    or key in (b"filter", b"ident", b"working-tree-encoding", b"crlf")):
                raise ValueError(f"Cannot verify checkout conversions in {repo}.")
            attrs[path][key] = value
        return attrs

    cached = attributes("--cached")
    if cached != attributes():
        raise ValueError(f"Checkout attributes in {repo} differ from the index.")
    automatic = set()
    for path, attrs in cached.items():
        text, eol = attrs.get(b"text"), attrs.get(b"eol")
        # A rule introduced after initial checkout can leave unchanged text
        # in its previous Windows form until Git next writes that file.
        implicit = autocrlf and (eol is None or (text == b"auto" and eol == b"lf"))
        if text not in (None, b"auto", b"set") or not (eol == b"crlf" or implicit):
            raise ValueError(f"Checkout attributes do not permit CRLF in {repo}.")
        if text != b"set":
            automatic.add(path)
    if automatic:
        # Ask Git itself which files qualify as text. Its EOL summary alone cannot
        # distinguish a checkout from a later edit with the same line endings.
        rows = nul_git_rows(git("ls-files", "--eol", "-z"))
        for name, row in zip(expected, rows, strict=True):
            fields, _, path = row.partition(b"\t")
            if path != os.fsencode(name) or (path in automatic and fields.split()[:2] != [b"i/lf", b"w/crlf"]):
                raise ValueError(f"Cannot confirm automatic text conversion in {repo}.")

    def blob_id(data, width):
        digest = hashlib.new("sha1" if width == 40 else "sha256", usedforsecurity=False)
        digest.update(b"blob %d\0" % len(data))
        digest.update(data)
        return digest.hexdigest().encode("ascii")

    # Reread only differing paths, one at a time. Bind both the original raw
    # observation and the index blob, including an unterminated last line.
    # Each LF must have removed exactly one CR, leaving no other CR.
    for name in changed.values():
        data, _ = read_file(repo / name)
        lf = data.replace(b"\r\n", b"\n")
        width = len(expected[name])
        if (b"\r" in lf or b"\0" in lf or b"\n" not in lf or lf.count(b"\n") != len(data) - len(lf)
                or blob_id(data, width) != actual[name] or blob_id(lf, width) != expected[name]):
            raise ValueError(f"File contents in {repo} differ from HEAD. Preserve later edits.")
    return {name: actual[name].decode("ascii") for name in changed.values()}


def _clean_tree(repo: Path, head: str, required: tuple[str, ...], autocrlf: bool) -> tuple[str, str | None]:
    """Prove index entries and actual file bytes. Never refresh the index or run a clean filter."""
    from ouroboros.confined_files import native_name
    from ouroboros.git_observation import nul_git_rows, raw_blob_ids, read_target_files
    from ouroboros.utils import file_identity

    # Includes exact commit type, worktree / gitdir binding and replacement-ref checks.
    files = read_target_files(repo, head, ("BIBLE.md", *required))
    if not (files["BIBLE.md"] or b"").strip() or any(not files[key] for key in required):
        raise ValueError(f"Missing constitution or recovery code at {head}.")
    tree = nul_git_rows(_git(repo, "ls-tree", "-r", "-z", "--full-tree", head))
    index = nul_git_rows(_git(repo, "ls-files", "--stage", "-v", "-z"))
    if not tree or len(tree) != len(index):
        raise ValueError(f"The index in {repo} differs from HEAD.")
    expected, stamps, checked = {}, {}, set()
    for entry, staged in zip(tree, index):
        meta, _, raw = entry.partition(b"\t")
        mode, kind, oid = meta.split()
        if (kind != b"blob" or mode not in (b"100644", b"100755") or len(oid) != len(head)
                or oid.strip(b"0123456789abcdef") or staged != b"H " + mode + b" " + oid + b" 0\t" + raw):
            raise ValueError(f"Staged, hidden, conflicted or unsupported entry in {repo}: {os.fsdecode(raw)!r}.")
        name = os.fsdecode(raw)
        if (name in expected or os.fsencode(name) != raw
                or not all(native_name(part) and part.casefold() != ".git" for part in name.split("/"))):
            raise ValueError(f"Cannot verify Git path {name!r}.")
        path = repo / name
        if path.parent not in checked:
            directory(path.parent)
            checked.add(path.parent)
        info = _regular(path)
        if os.name != "nt" and bool(info.st_mode & stat.S_IXUSR) != (mode == b"100755"):
            raise ValueError(f"File mode changed at {path}.")
        expected[name] = oid
        stamps[path] = file_identity(info), info.st_mode
    git = partial(_git, repo)
    actual = raw_blob_ids(git, expected)
    if files.keys() - expected.keys() or actual.keys() != expected.keys():
        raise ValueError(f"Incomplete file inventory in {repo}.")
    crlf = _crlf_checkout(repo, git, expected, actual, autocrlf)
    blobs = sorted(set(expected.values()))
    if git("cat-file", "--batch-check=%(objectname) %(objecttype)", stdin=b"\n".join(blobs) + b"\n") != b"".join(
            oid + b" blob\n" for oid in blobs):
        raise ValueError(f"The checkout at {repo} lacks local Git objects.")
    untracked = nul_git_rows(git("ls-files", "--others", "--exclude-standard", "-z"))
    if untracked:
        raise ValueError(f"Preserve untracked work in {repo}, including {os.fsdecode(untracked[0])!r}.")
    for path, stamp in stamps.items():
        info = _regular(path)
        if (file_identity(info), info.st_mode) != stamp:
            raise ValueError(f"Files in {repo} changed during verification.")
    # An EOL-only edit between preview and apply must also invalidate the observation.
    return hashlib.sha256(files["BIBLE.md"]).hexdigest(), hashlib.sha256(encoded(crlf)).hexdigest() if crlf else None


def managed_checkout(repo: Path, branch: str) -> tuple[str | None, tuple]:
    """Pre-7.4.1 launchers recorded the branch alone. The observation binds the actual path too."""
    from supervisor import git_ops, git_ops_updates

    raw, stamp = read_file(repo / ".git" / git_ops.MANAGED_REPO_META_NAME)
    record = object_from(raw)
    if (record.get("managed_local_branch") != branch or record.get("managed_repo_dir", str(repo)) != str(repo)
            or git_ops_updates.colab_checkout_kind(repo, record) == "foreign"):
        raise ValueError("Cannot bind the managed checkout to this repository and branch.")
    return record.get("managed_repo_dir"), stamp


def branch_head(repo: Path, branch: str, git: Callable[..., str]) -> str:
    """Check the direct HEAD record and Git's resolved branch and commit, also on Git 2.34."""
    from ouroboros.git_selection import read_git_marker

    ref = "refs/heads/" + branch
    if (read_git_marker(repo / ".git/HEAD", 65536) != b"ref: " + ref.encode("utf-8", "surrogateescape")
            or git("symbolic-ref", "HEAD") != ref):
        raise ValueError("The checkout is not on the recorded local branch.")
    head = git("rev-parse", "--verify", "HEAD")
    if not re.fullmatch(_OID, head) or git("show-ref", "--verify", "--hash", ref) != head:
        raise ValueError("HEAD and the recorded local branch disagree.")
    return head


def checkout(repo: Path, *, branch: str = "", expected: str = "", own_marker: str = "",
             required: tuple[str, ...] = ()) -> dict:
    """Observe a local commit and its exact checkout. A trusted helper may be detached."""
    from ouroboros import git_selection, utils
    from ouroboros.installation_stop import confirm_absent
    from supervisor import git_ops_updates

    git_selection.require_local_git_environment()
    executable = Path(git_selection.selected_git(os.environ))
    autocrlf = _idle(repo, own_marker)
    if refusal := git_ops_updates.boot_checkout_refusal(repo):
        raise ValueError(refusal)
    git = partial(_line, repo)

    def read_head():
        return branch_head(repo, branch, git) if branch else git("rev-parse", "--verify", "HEAD")

    head = read_head()
    if not re.fullmatch(_OID, head) or expected and head != expected:
        raise ValueError(f"Unexpected HEAD in {repo}: {head!r}.")
    metadata = None
    if branch:
        confirm_absent(repo / ".git" / ("refs/heads/" + branch + ".lock"))
        _, metadata = managed_checkout(repo, branch)
    index = repo / ".git" / "index"
    before = utils.file_identity(_regular(index))
    bible, crlf = _clean_tree(repo, head, required, autocrlf)
    if utils.file_identity(_regular(index)) != before or read_head() != head:
        raise ValueError(f"Checkout changed at {repo}.")
    return {"head": head, "branch": branch or None, "bible_sha256": bible, "index": before, "managed": metadata,
            "git": str(executable), "git_identity": utils.file_identity(executable.stat()), "crlf_sha256": crlf}
