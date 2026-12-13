"""Opted-in global connections of other programs: Cursor's ``~/.cursor/hooks.json`` and Antigravity's sidecar.

``desktop_agent_connect`` or a first send with ``auto_connect`` (default on) can add an entry. ``status`` and
``verify`` only read. The scripts live under ``entry/`` in skill state, refreshed by ``install_entrypoints``;
an update never points another program at a temporary import. The Python can move (AppImage mount, moved app,
new environment). Only today's command or an exact one in ``registrations.json`` (including sidecar arguments)
is ours. Startup ``repair`` and enable migrate an old command in place, never restore a missing or disabled one
automatically. ``_recording`` writes the intent first; an interrupted notice is reconciled by ``owed_notices``.

``disable`` removes only unchanged entries, preserving even empty event lists. An edited entry is never moved,
duplicated or removed, nor is an exact neighbour moved. Cursor can still run today's command unless disabled;
for an edited sidecar only its config switch turns off. Off leaves entries unused. Uninstall and Reset wait for
removal: ``skill_uninstall_state`` checks the same ``SKILL_OUTSIDE_SETTINGS`` files under ``connection_lock``.
Keep the record even after disable if the file still names our copies or belongs to a different home.

One writer per installation: simultaneous sends make one change and notice, disable wins over automatic setup.
``_bytes`` refuses links, junctions and non-files. ``_merge`` documents backup, exclusive creation, the last
comparison after ``may_act`` and the remaining race with an external writer. Stop is checked before publishing
each script, first backup, file and choice. Antigravity's config is checked before writing the sidecar; a failure
between writes is a ``PartialChange``. Each result names actual changes and copies for the room notice.

Both run with this host's own Python (on Windows its console ``python.exe``: Cursor reads a hook's standard output).
Cursor's hook command is POSIX shell words, or on Windows, where Cursor runs hooks through PowerShell, its call
operator with single-quoted words; Antigravity's sidecar is a command and an argument list, quoted by nobody.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
import shlex
import sqlite3
import stat
import subprocess
import sys
import uuid
from typing import Callable, Iterator, Optional

from ouroboros.contracts.skill_payload_policy import (
    CONNECTION_COPIES as COPIES, CONNECTION_LOCK as LOCK, CONNECTION_RECORD as RECORD, SKILL_OUTSIDE_SETTINGS,
    names_folder, reads_argv,
)
from ouroboros.platform_file_rename import publish_exclusive

from . import antigravity
from . import common as c

HOOK_EVENTS = ("stop",)  # the answer is read from the chat's own store, never from a hook
SKILL_DIR = pathlib.Path(__file__).resolve().parents[1]
ENTRY_FILES = ("cursor_hook.py", "antigravity_sidecar.py", "fence.py")
FILES = SKILL_OUTSIDE_SETTINGS["desktop_agents"]  # each target's files under the person's home
TARGETS = tuple(FILES)
_HOOK_IMPORTS = ("import contextlib, hashlib, hmac, json, os, pathlib, re, secrets, shutil, signal, socket, "
                 "subprocess, sys, time")  # everything the hooks import
_PS_QUOTES = "'\u2018\u2019\u201a\u201b"  # every character PowerShell reads as a single quote
LOCK_WAIT_SEC = 5.0  # a change takes milliseconds; a call that would wait longer gives up unchanged


class ConnectError(ValueError):
    """A connection that cannot be changed safely; nothing was written."""


class PartialChange(ValueError):
    """A change that stopped after its first file was written; its words name what changed and what did not."""
    changed = True


@contextlib.contextmanager
def connection_lock(state_dir: pathlib.Path) -> Iterator[None]:
    """This installation's changes of other programs' files, one at a time: SQLite's exclusive lock on
    ``connect.lock`` in the state directory, which the system frees when a holder dies. Not re-entrant: its holder
    passes ``locked=True`` to what it calls inside, and enables nothing there (that starts a Python to prove it)."""
    lock = pathlib.Path(state_dir) / LOCK
    lock.parent.mkdir(parents=True, exist_ok=True)
    _checked(lock, lock)  # never through a link: the host follows none either, so it would not be one lock
    conn = None
    try:
        conn = sqlite3.connect(lock, timeout=LOCK_WAIT_SEC, isolation_level=None)
        conn.execute("BEGIN EXCLUSIVE")
    except sqlite3.Error as exc:
        if conn is not None:
            conn.close()
        raise ConnectError(f"another change of these connections is still running or the lock is unusable ({exc}); "
                           "not changed, try again") from None
    try:
        yield
    finally:
        conn.close()


def _held(state_dir: pathlib.Path, locked: bool) -> contextlib.AbstractContextManager:
    return contextlib.nullcontext() if locked else connection_lock(state_dir)


def _admit(may_act: Optional[Callable[[], bool]]) -> None:
    """The caller's Stop and Panic, asked right before each step that reaches outside this skill."""
    if may_act is not None and not may_act():
        raise ConnectError("stopped first; not changed")


def tool_name(short: str) -> str:
    """The name a call must use: the host registers this skill's tools under a prefixed one, and only that resolves."""
    from ouroboros.extension_surface_names import extension_surface_name
    return extension_surface_name("desktop_agents", short)


def _still_wanted(state_dir: pathlib.Path, target: str) -> None:
    """Read under the lock: an enable that raced the person's disable (whose choice is saved before it runs) changes
    nothing, so an automatic connection never undoes it."""
    if _declined(state_dir, target):
        raise ConnectError(f"{target} is off by the person's choice ({tool_name('desktop_agent_connect')} with action "
                           "'enable' turns it back on); not changed")


def _automatic_add(state_dir: pathlib.Path, file: pathlib.Path, taken_out: object) -> None:
    """Read under the lock: with no person asking, an entry is added only while they leave ``auto_connect`` on, and
    never where someone took ours out or switched it off."""
    if not settings(state_dir).get("auto_connect", True):
        raise ConnectError("automatic connecting is off by the person's choice; not changed")
    if taken_out:
        raise ConnectError(f"someone took this installation's entry out of {file} or switched it off there, so it is "
                           f"not put back by itself ({tool_name('desktop_agent_connect')} with action 'enable' does); "
                           "not changed")


def _theirs_now(file: pathlib.Path) -> str:
    return (f"{file} holds this installation's entry as someone changed it, and not with today's Python: it stays as "
            "they left it. Take it out there, then enable again; not changed")


def _registrations(state_dir: pathlib.Path) -> dict:
    """The recorded rows by target: a ``file`` and the ``value`` this installation wrote into it (and while its
    notice is owed, a mark: ``_recording``). Nothing without a readable record, nor from one copied with its folder
    from elsewhere: its entries are that other folder's."""
    try:
        record = json.loads((pathlib.Path(state_dir) / RECORD).read_text(encoding="utf-8"))
        if record["state"] != str(pathlib.Path(state_dir).resolve()):
            return {}
        return {target: [row for row in rows if isinstance(row["value"], dict) and isinstance(row["file"], str)]
                for target, rows in record["registrations"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def _save_registrations(state_dir: pathlib.Path, target: str, rows: list) -> None:
    """Replace one target's rows; the record leaves with its last row."""
    path, before = pathlib.Path(state_dir) / RECORD, _registrations(state_dir)
    kept = {name: value for name, value in {**before, target: rows}.items() if value}
    if not kept:
        path.unlink(missing_ok=True)
    elif kept != before:
        tmp = path.with_name(f"{RECORD}.{uuid.uuid4().hex}.tmp")
        _create_private(tmp, json.dumps({"schema_version": 1, "state": str(pathlib.Path(state_dir).resolve()),
                                         "registrations": kept}, ensure_ascii=False).encode("utf-8"), 0o600)
        os.replace(tmp, path)


@contextlib.contextmanager
def _recording(state_dir: pathlib.Path, target: str, file: pathlib.Path, value: dict,
               owed: Optional[dict] = None) -> Iterator[Callable[[dict], None]]:
    """``value`` stands in the record before ``file`` changes, so an interrupted change never leaves an entry nobody
    can prove. It replaces that file's earlier rows once the change is done and leaves again when it was not.
    ``owed``, an automatic change's notice (its key and the room that asked), is marked on that row by the yielded
    ``mark`` only at a change to tell of, right before ``_merge`` replaces the file, with that change's copy and the
    file's bytes before and after it (``_digest``): a change that never came is never told. A marked row stays until
    its notice is written down (``settle_notice``; after a crash, ``owed_notices``)."""
    row, before = {"file": str(file), "value": value}, _registrations(state_dir).get(target, [])
    plain = dict(row)
    _save_registrations(state_dir, target, [*(other for other in before if other != plain), plain])

    def mark(facts: dict) -> None:
        if owed:
            row["owed"] = {**owed, **facts}
            _save_registrations(state_dir, target, [*(other for other in before if other != plain), row])
    try:
        yield mark
    except BaseException:
        with contextlib.suppress(OSError):
            _save_registrations(state_dir, target, before)
        raise
    with contextlib.suppress(OSError):  # unpruned it stays true: each of its rows was ours
        _save_registrations(state_dir, target, [*(other for other in before
                                                  if other.get("file") != row["file"] or "owed" in other), row])


def _digest(raw: Optional[bytes]) -> str:
    """A file's bytes as a notice mark keeps them: their SHA-256, ``""`` for no file."""
    return "" if raw is None else hashlib.sha256(raw).hexdigest()


def _mark(row: dict) -> str:
    """The key of a row's notice mark as ``_recording`` writes it, ``""`` for none or one that is not."""
    owed = row.get("owed")
    whole = isinstance(owed, dict) and isinstance(owed.get("key"), str) and isinstance(owed.get("return_to"), dict) \
        and isinstance(owed.get("origin_task_id"), str) and owed.get("backup") in _KEPT \
        and isinstance(owed.get("before"), str) and isinstance(owed.get("after"), str)
    return owed["key"] if whole else ""


def _unmark(state_dir: pathlib.Path, keys: set) -> None:
    """Remove only settled marks, keeping their registration rows."""
    for target, rows in _registrations(state_dir).items():
        kept: list = []
        for row in rows:
            if "owed" in row and _mark(row) in keys:
                row = {name: value for name, value in row.items() if name != "owed"}
            if row not in kept:
                kept.append(row)
        if kept != rows:
            _save_registrations(state_dir, target, kept)


def settle_notice(state_dir: pathlib.Path, key: str) -> None:
    """A change's mark leaves once its notice is written down (``Outbox.owe_notice``), before the host is asked. Best
    effort: a mark left behind (a lock that did not come) is told at the next start with the same key, which the
    outbox and the host each keep once."""
    if any(_mark(row) == key for rows in _registrations(state_dir).values() for row in rows):
        with contextlib.suppress(ConnectError, OSError), connection_lock(state_dir):
            _unmark(state_dir, {key})


def _names_copies(target: str, file: str, state_dir: pathlib.Path) -> bool:
    """Whether the recorded ``file`` still names our copies. Only the file ``target`` writes under this home whose
    path is exactly ``file`` is opened, by that path and as ``_bytes`` reads it; any other (another home's, an unknown
    target's), and one that cannot be read so, may."""
    path = next((own for own in (place() for place in _WRITES.get(target, ())) if str(own) == file), None)
    if path is None:
        return True
    try:
        raw = _bytes(path)
        return raw is not None and _runs_copy(json.loads(raw.strip() or b"{}"), state_dir, reads_argv(path))
    except (OSError, ValueError):
        return True


def _forget(state_dir: pathlib.Path, target: str) -> None:
    """A disabled target's rows leave the record, except where their file still names our copies (an entry someone
    changed) or is not opened (one under another home): by them the host's uninstall and Reset know which of its files
    counts when it cannot be checked. Best effort: a row left too long is still true, and only a person enables
    again."""
    with contextlib.suppress(OSError):
        _save_registrations(state_dir, target, [row for row in _registrations(state_dir).get(target, [])
                                                if _names_copies(target, row["file"], state_dir)])


def _recorded(state_dir: pathlib.Path, target: str, file: pathlib.Path) -> list:
    """The values this installation wrote into ``file`` for ``target``."""
    return [row["value"] for row in _registrations(state_dir).get(target, []) if row.get("file") == str(file)]


def _own_commands(state_dir: pathlib.Path, target: str, file: pathlib.Path, today: Callable[[], str]) -> set:
    """The commands that prove an entry of ``file`` is this installation's: every recorded one, and today's while this
    host's Python resolves (without it a recorded entry can still be turned off)."""
    own = {value["command"] for value in _recorded(state_dir, target, file) if isinstance(value.get("command"), str)}
    with contextlib.suppress(ConnectError):
        own.add(today())
    return own


def cursor_hooks_file() -> pathlib.Path:
    return c.operator_home() / FILES["cursor_hooks"][0]


def gemini_config() -> pathlib.Path:
    return c.operator_home() / FILES["antigravity_sidecar"][1]


def sidecar_file() -> pathlib.Path:
    return c.operator_home() / FILES["antigravity_sidecar"][0]  # its folder is ``antigravity.SIDECAR_ID``


_WRITES = {"cursor_hooks": (cursor_hooks_file,), "antigravity_sidecar": (sidecar_file, gemini_config)}  # by target


def entry_dir(state_dir: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(state_dir).resolve() / COPIES


def outdated_copies(state_dir: pathlib.Path) -> list:
    """The copies in ``entry/`` that are not this version's hooks, each with its new bytes."""
    copies = [(entry_dir(state_dir) / name, (SKILL_DIR / "hooks" / name).read_bytes()) for name in ENTRY_FILES]
    return [(dest, data) for dest, data in copies if not dest.is_file() or dest.read_bytes() != data]


def install_entrypoints(state_dir: pathlib.Path, may_act: Optional[Callable[[], bool]] = None) -> bool:
    """Bring the copies in ``entry/`` to this version's hooks, each put in place only while ``may_act`` allows it;
    True when something was written. A start finishes what a Stop left between two copies (``repair``)."""
    outdated = outdated_copies(state_dir)
    for dest, data in outdated:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.tmp")
        _create_private(tmp, data, 0o700)
        try:
            _admit(may_act)
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
    return bool(outdated)


def _linked(path: pathlib.Path) -> bool:
    """A symlink, or on Windows a junction or another name-surrogate reparse point, which ``is_symlink`` misses."""
    try:
        info = path.lstat()
    except OSError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_reparse_tag", 0) & 0x20000000)


def _checked(path: pathlib.Path, root: pathlib.Path) -> pathlib.Path:
    """``path`` when neither ``root`` nor a folder below it down to ``path`` is a link, else ConnectError. Each is
    looked at only after the one above it; a ``path`` outside ``root`` is walked from the top of its drive."""
    under = path.is_relative_to(root)
    for probe in reversed((path, *path.parents)):
        if (not under or probe.is_relative_to(root)) and _linked(probe):
            raise ConnectError(f"{probe} is a symbolic link or junction; not changed")
    return path


def _bytes(path: pathlib.Path) -> Optional[bytes]:
    """The bytes of another program's file, None when there is none. Opened only after ``_checked`` from this home
    down, never through a link, and read only once it is seen to be a plain file (a folder or a pipe is a
    ConnectError, and never blocks)."""
    _checked(path, c.operator_home())
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(path, flags)
    except (FileNotFoundError, NotADirectoryError):
        return None
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ConnectError(f"{path} is not a plain file; not changed")
        return handle.read()


def _parsed(path: pathlib.Path, raw: bytes) -> dict:
    data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
    if not isinstance(data, dict):
        raise ConnectError(f"{path} is not a JSON object; not changed")
    return data


def _read(path: pathlib.Path) -> tuple[dict, bytes]:
    raw = _bytes(path) or b""
    return _parsed(path, raw), raw


def _create_private(path: pathlib.Path, data: bytes, mode: int) -> None:
    """Write a new file that did not exist (never through or over a name or link already there), private from its
    creation and widened only to ``mode`` (the target's own) after its bytes are in."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            if mode != 0o600:
                os.chmod(path, mode)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _plan(path: pathlib.Path, change: Callable[[dict], dict]) -> tuple[dict, bytes, dict]:
    """``path``'s object and bytes now and ``change`` applied to a copy, after every check that needs no write (a
    link, not a JSON object, a shape ``change`` refuses): ConnectError or ValueError, nothing written."""
    data, raw = _read(path)
    return data, raw, change(json.loads(json.dumps(data)))


def _merge(path: pathlib.Path, change: Callable[[dict], dict], may_act: Optional[Callable[[], bool]] = None, *,
           own: bool = False, mark: Optional[Callable[[dict], None]] = None) -> dict:
    """Read, merge and atomically replace ``path``, unless it changed since the read (another program or person
    editing it) or ``may_act`` no longer allows it: then the target stays as found and ConnectError says so. ``{}`` when
    nothing had to change, else the ``file`` and its ``backup``: ``new`` (a byte copy made now), ``earlier`` (the first
    change's, never overwritten, so not this last version) or ``none`` (there was no file, or all of it was this
    installation's: ``own``), with the ``copy``'s path unless ``none``.
    ``may_act`` may wait, so the file is read again after each of its answers, right before the first copy and before
    the replacement; one that was not there is only ever created where no entry has its name
    (``publish_exclusive``). The replacement keeps the target's permission bits; the copy is created private and never
    over an existing name. Extended ACLs on the file are not carried over (the replace is a new file). ``mark``, once
    the change is decided and its copy made, is told that copy and the file's bytes before and after (``_digest``)
    before the file is checked once more and replaced (``_recording``)."""
    existed = path.exists()
    data, raw, merged = _plan(path, change)
    if merged == data:
        return {}
    _admit(may_act)
    text = (json.dumps(merged, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    _checked(path, c.operator_home())
    mode = stat.S_IMODE(path.lstat().st_mode) if path.exists() else 0o600
    backup = path.with_name(path.name + ".ouroboros-backup")
    kept = "none" if not existed or own else "earlier" if os.path.lexists(backup) else "new"
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.ouroboros-tmp")
    moved = f"{path} changed while it was being updated; not changed, try again"

    def admitted_unchanged() -> None:  # the answer first: an edit saved while it waited is seen
        _admit(may_act)
        if _bytes(path) != (raw if existed else None):
            raise ConnectError(moved)

    _create_private(tmp, text, mode)
    try:
        if kept == "new":
            admitted_unchanged()
            _create_private(backup, raw, 0o600)
        elif kept == "earlier" and (backup.is_symlink() or not backup.is_file()):
            raise ConnectError(f"{backup} is not a plain file; not changed")
        if mark:
            mark({"backup": kept, "before": _digest(raw if existed else None), "after": _digest(text)})
        admitted_unchanged()  # the first backup can take a full fsync; do not overwrite an edit made during it
        if existed:
            os.replace(tmp, path)
        else:
            try:
                why = publish_exclusive(tmp, path)
            except FileExistsError:
                raise ConnectError(moved) from None
            if why:  # a volume with neither a hard link nor an exclusive rename: a plain one could replace a new file
                raise ConnectError(f"{path} could not be created without risking a file made meanwhile ({why}); "
                                   "not changed")
    finally:
        tmp.unlink(missing_ok=True)
    return {"file": str(path), "backup": kept, **({"copy": str(backup)} if kept != "none" else {})}


def _outcome(*changes: dict) -> dict:
    """What a connection's change did: ``changed``, and each changed file with its backup."""
    done = [change for change in changes if change]
    return {"changed": bool(done), **({"changes": done} if done else {})}


def _resolve_interpreter() -> str:
    """The interpreter the hooks are registered with, without running it: this host's own Python (the packaged
    ``python-standalone`` runtime, or a development venv); on Windows the console ``python.exe`` beside a
    ``pythonw.exe`` host, which would have no standard output for Cursor to read."""
    exe = str(sys.executable or "")
    if c.windows() and os.path.basename(exe).lower() == "pythonw.exe":
        console = os.path.join(os.path.dirname(exe), "python.exe")
        if not os.path.isfile(console):
            raise ConnectError(f"{exe} has no console python.exe beside it for the hooks; not connected")
        exe = console
    return exe


def hook_interpreter() -> str:
    """``_resolve_interpreter`` after proof it is an absolute executable file that starts isolated (``-I``) and
    imports everything the hooks need. ConnectError, before any other program's config is touched, when it is not."""
    exe = _resolve_interpreter()
    path = pathlib.Path(exe)
    if not exe or not path.is_absolute() or not path.is_file() or not os.access(exe, os.X_OK):
        raise ConnectError(f"this host has no usable Python for the hooks ({exe or 'none'}); not connected")
    try:
        done = subprocess.run([exe, "-I", "-c", _HOOK_IMPORTS], input="", capture_output=True, text=True, timeout=20,
                              check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ConnectError(f"{exe} could not run the hooks ({exc}); not connected") from None
    if done.returncode != 0:
        raise ConnectError(f"{exe} could not run the hooks (exit {done.returncode}); not connected")
    return exe


def _hook_command(state_dir: pathlib.Path, exe: str) -> str:
    """The command Cursor runs: POSIX shell words, or on Windows a PowerShell call whose words are single-quoted
    literals (``$``, backticks, ``&`` and spaces stay plain there; only a quote is doubled)."""
    words = [exe, "-I", str(entry_dir(state_dir) / "cursor_hook.py"), str(pathlib.Path(state_dir).resolve())]
    if not c.windows():
        return shlex.join(words)
    return "& " + " ".join("'" + "".join(ch * 2 if ch in _PS_QUOTES else ch for ch in word) + "'" for word in words)


def _hooks(data: dict) -> dict:
    hooks = data.get("hooks")
    if hooks is None:
        return {}
    if not isinstance(hooks, dict) or any(not isinstance(v, list) for v in hooks.values()):
        raise ConnectError(f"{cursor_hooks_file()} has an unexpected 'hooks' shape; not changed")
    return hooks


def _exact(entry: object, own: set) -> bool:
    """A Cursor entry as this installation writes it, with one of its commands: the only kind it moves or removes."""
    return isinstance(entry, dict) and set(entry) == {"command"} and isinstance(entry["command"], str) \
        and entry["command"] in own


def _runs_copy(value: object, state_dir: pathlib.Path, argv: bool = False) -> bool:
    """Whether something in another program's settings names our copies in ``entry/``, read as the host's uninstall
    reads it (``names_folder``; by default as Cursor runs a hook: ``command`` a command line beside any ``args``)."""
    return names_folder(value, str(entry_dir(state_dir)), argv=argv)


def _refreshed(entries: list, own: set, mine: str) -> tuple[list, bool]:
    """``entries`` with our exact ones made one, running today's command; none beside an entry someone changed that
    already runs it. Also whether one runs it now."""
    plain, left = {"command": mine}, []
    runs = any(isinstance(entry, dict) and entry.get("command") == mine and entry != plain for entry in entries)
    for entry in entries:
        if not _exact(entry, own):
            left.append(entry)
        elif not runs:
            left.append(plain)
            runs = True
    return left, runs


def _theirs(entries: list, own: set, mine: str, state_dir: pathlib.Path) -> bool:
    """Whether someone changed an entry of ours and none here runs today's command: then it stays as they left it, and
    our exact one on an earlier Python beside it does not move either, which would run a second hook."""
    return not any(isinstance(entry, dict) and entry.get("command") == mine for entry in entries) \
        and _runs_copy([entry for entry in entries if not _exact(entry, own)], state_dir)


def _declined(state_dir: pathlib.Path, target: str) -> bool:
    return target in (settings(state_dir).get("declined") or [])


def cursor_status(state_dir: pathlib.Path) -> dict:
    """Connected while each event holds this installation's command and the person has not turned it off: an entry
    someone changed, which ``disable`` leaves in place, is never counted on after their disable. ``stale``: our exact
    entry still runs an earlier Python, which may be gone; one someone changed is theirs to update (``note``)."""
    try:
        hooks = _hooks(_read(cursor_hooks_file())[0])
    except (OSError, ValueError) as exc:
        return {"enabled": False, "error": f"unreadable {cursor_hooks_file()}: {exc}"}
    try:
        mine = _hook_command(state_dir, _resolve_interpreter())
    except ConnectError as exc:
        return {"enabled": False, "error": str(exc), "file": str(cursor_hooks_file())}
    entries = {e: hooks.get(e) or [] for e in HOOK_EVENTS}
    present = {e: any(isinstance(h, dict) and h.get("command") == mine for h in held) for e, held in entries.items()}
    own = _cursor_commands(state_dir)
    try:
        declined = _declined(state_dir, "cursor_hooks")
    except ConnectError as exc:  # the person's choices unread: nothing counts on the hook
        return {"enabled": False, "error": str(exc), "file": str(cursor_hooks_file())}
    theirs = not declined and any(_theirs(held, own, mine, state_dir) for held in entries.values())
    stale = not (declined or theirs) and any(_exact(h, own - {mine}) for held in entries.values() for h in held)
    return {"enabled": all(present.values()) and not declined, "events": present, "file": str(cursor_hooks_file()),
            **({"declined": True} if declined else {}), **({"stale": True} if stale else {}),
            **({"note": _theirs_now(cursor_hooks_file())} if theirs else {})}


def cursor_road(state_dir: pathlib.Path, *, auto_connect: bool, declined: bool) -> str:
    """How a send may use the next-turn hook, decided as ``cursor_enable(automatic=True)`` decides: ``enabled``;
    ``on_first_send`` while that enable would add our entry, or only move our exact one to today's Python; ``off``
    when the person turned the hook or automatic connecting off, someone took our entry out or changed it, or the
    file cannot be read. ``auto_connect`` and ``declined``: the person's choices as the caller read them."""
    now = {} if declined else cursor_status(state_dir)
    if now.get("enabled"):
        return "enabled"
    if declined or not auto_connect or "error" in now or "note" in now:
        return "off"
    taken_out = not now.get("stale") and _recorded(state_dir, "cursor_hooks", cursor_hooks_file())
    return "off" if taken_out else "on_first_send"


def _cursor_commands(state_dir: pathlib.Path) -> set:
    return _own_commands(state_dir, "cursor_hooks", cursor_hooks_file(),
                         lambda: _hook_command(state_dir, _resolve_interpreter()))


def cursor_enable(state_dir: pathlib.Path, *, may_act: Optional[Callable[[], bool]] = None, locked: bool = False,
                  automatic: bool = False, owed: Optional[dict] = None) -> dict:
    """Adds this installation's entry, or only moves its exact one from an earlier Python to today's (``updated``).
    An entry someone changed that does not run today's command is refused, not joined by a second one. ``automatic``:
    no person asked (``_automatic_add``); ``owed``: the notice an added entry owes (``_recording``)."""
    _admit(may_act)
    mine, file, added = _hook_command(state_dir, hook_interpreter()), cursor_hooks_file(), []

    def change(data: dict) -> dict:
        hooks = _hooks(data)
        data.setdefault("version", 1)
        for event in HOOK_EVENTS:
            if _theirs(hooks.get(event) or [], own, mine, state_dir):
                raise ConnectError(_theirs_now(file))
            hooks[event], runs = _refreshed(hooks.get(event) or [], own, mine)
            if not runs:
                if automatic:
                    _automatic_add(state_dir, file, recorded)
                hooks[event].append({"command": mine})
                added.append(event)
        data["hooks"] = hooks
        return data
    with _held(state_dir, locked):
        _admit(may_act)  # the Python check and the wait for the lock can take seconds
        _still_wanted(state_dir, "cursor_hooks")
        recorded, own = _recorded(state_dir, "cursor_hooks", file), _cursor_commands(state_dir) | {mine}
        install_entrypoints(state_dir, may_act)
        with _recording(state_dir, "cursor_hooks", file, {"command": mine}, owed) as mark:
            done = _merge(file, change, *([may_act] if may_act else []),
                          mark=lambda facts: mark(facts) if added else None)  # an entry only moved tells nothing
    return {**cursor_status(state_dir), **_outcome(done), **({"updated": True} if done and not added else {})}


def cursor_disable(state_dir: pathlib.Path, *, may_act: Optional[Callable[[], bool]] = None,
                   locked: bool = False) -> dict:
    """Takes out only this installation's exact entries (``{"command": ...}``), today's and an earlier Python's,
    leaving the event lists intact. One someone changed stays as they left it, and after the person's disable
    ``cursor_status`` does not count on it."""
    file, theirs = cursor_hooks_file(), []

    def change(data: dict) -> dict:
        hooks = _hooks(data)
        for event in HOOK_EVENTS:
            if event in hooks:
                hooks[event] = [h for h in hooks[event] if not _exact(h, own)]
                if _runs_copy(hooks[event], state_dir):
                    theirs.append(event)
        return data
    with _held(state_dir, locked):
        _admit(may_act)
        own = _cursor_commands(state_dir)
        done = _merge(file, change, *([may_act] if may_act else [])) if file.exists() else {}
        _forget(state_dir, "cursor_hooks")
    note = {"note": f"left in place: this installation's entry in {', '.join(theirs)}, which someone changed"
            } if theirs else {}
    return {**cursor_status(state_dir), **_outcome(done), **note}


def _sidecar_args(state_dir: pathlib.Path) -> list:
    return ["-I", str(entry_dir(state_dir) / "antigravity_sidecar.py"), str(pathlib.Path(state_dir).resolve())]


def _sidecar_spec(state_dir: pathlib.Path, exe: str) -> dict:
    return {"command": exe, "args": _sidecar_args(state_dir), "restart_policy": "always",
            "display_name": "Ouroboros bridge",
            "description": "Lets Ouroboros send signed agent messages into your existing chats."}


def _sidecar_now(state_dir: pathlib.Path) -> Optional[dict]:
    """``sidecar.json`` when it is this installation's registration (its arguments, and today's command or a recorded
    one), ``{}`` when there is none, ``None`` when another installation's or user's (other arguments). ConnectError,
    so nothing of it changes, when it is unreadable or runs this installation's arguments with another command."""
    try:
        raw = _bytes(sidecar_file())  # a link (even one to nothing) or a folder is unreadable, never absent
        if raw is None:
            return {}
        current = _parsed(sidecar_file(), raw)
    except (OSError, ValueError) as exc:
        raise ConnectError(f"{sidecar_file()} is unreadable ({exc}); not changed") from None
    if current.get("args") != _sidecar_args(state_dir):
        return None
    command, own = current.get("command"), _own_commands(state_dir, "antigravity_sidecar", sidecar_file(),
                                                         _resolve_interpreter)
    if not isinstance(command, str) or command not in own:
        raise ConnectError(f"{sidecar_file()} runs this installation's bridge with another command ({command!r}); "
                           "not changed")
    return current


def _as_written(state_dir: pathlib.Path, current: dict) -> bool:
    """Whether this ``sidecar.json`` of ours is exactly what this installation writes, or wrote at an earlier change:
    the only kind it moves or removes."""
    return current == _sidecar_spec(state_dir, current["command"]) \
        or current in _recorded(state_dir, "antigravity_sidecar", sidecar_file())


def sidecar_status(state_dir: pathlib.Path) -> dict:
    """``_sidecar_files``, whether its sidecar answers now, and while it is on ``reopen`` (older) or ``busy``."""
    bridge = "" if "error" in (facts := _sidecar_files(state_dir)) else antigravity.bridge_state(state_dir)
    held = {"outdated": "reopen", "busy": "busy"}.get(bridge) if (  # on: by the one reading of the files above
        facts["enabled"] or facts.get("stale") or "note" in facts) else None
    return facts if not bridge else {**facts, "socket_ready": bridge == "ready", **(
        {held: antigravity.reopen_advice(state_dir) if held == "reopen" else antigravity.BUSY} if held else {})}


def sidecar_registered(state_dir: pathlib.Path) -> bool:
    """Whether Antigravity is told to run this installation's own sidecar: our ``sidecar.json`` (as written, or as
    someone changed it), switched on in ``config.json`` and not disabled by the person, here or there. Files only,
    nothing asked of the sidecar: one that still answers after either file or the person turned it off is not ours to
    send through. ``_sidecar_files`` reads it: on, ours and not declined is ``enabled``, ``stale`` or ``note``."""
    facts = _sidecar_files(state_dir)
    return "error" not in facts and bool(facts["enabled"] or facts.get("stale") or "note" in facts)


def _sidecar_files(state_dir: pathlib.Path) -> dict:
    """The connection as its two files and the person's choice say, with nothing asked of the sidecar itself.
    ``stale``: our exact file, switched on, runs an earlier Python, which may be gone; one someone changed is theirs
    to update (``note``)."""
    try:
        enabled = ((_read(gemini_config())[0].get("sidecars") or {}).get(antigravity.SIDECAR_ID) or {}) \
            .get("enabled") is True  # Antigravity's own switch: JSON true, nothing else
    except (OSError, ValueError, AttributeError) as exc:
        return {"enabled": False, "error": f"unreadable {gemini_config()}: {exc}"}
    try:
        current = _sidecar_now(state_dir)
        today = bool(current) and current["command"] == _resolve_interpreter()
        declined = _declined(state_dir, "antigravity_sidecar")
    except ConnectError as exc:  # its file, or the person's choices, unread: nothing counts on the sidecar
        return {"enabled": False, "error": str(exc), "file": str(sidecar_file())}
    earlier = enabled and not declined and bool(current) and not today
    theirs = earlier and not _as_written(state_dir, current)
    return {"enabled": enabled and today and not declined, "file": str(sidecar_file()),
            **({"declined": True} if declined else {}), **({"stale": True} if earlier and not theirs else {}),
            **({"note": _theirs_now(sidecar_file())} if theirs else {})}


def sidecar_enable(state_dir: pathlib.Path, *, may_act: Optional[Callable[[], bool]] = None, locked: bool = False,
                   automatic: bool = False, owed: Optional[dict] = None) -> dict:
    """Writes this installation's ``sidecar.json`` when there is none, or only moves its exact one from an earlier
    Python to today's (``updated``), and switches it on in ``config.json``, which is checked first: a refusal there
    writes neither file. One someone changed stays as they left it, and is refused when it does not run today's
    Python. ``automatic``: no person asked (``_automatic_add``); ``owed``: the notice a new file or switch owes
    (``_recording``)."""
    _admit(may_act)
    spec, guard = _sidecar_spec(state_dir, hook_interpreter()), [may_act] if may_act else []
    target = "antigravity_sidecar"

    def enable(config: dict) -> dict:
        sidecars = config.get("sidecars")
        entry = sidecars.get(antigravity.SIDECAR_ID) if isinstance(sidecars, dict) else None
        if (sidecars is not None and not isinstance(sidecars, dict)) or not isinstance(entry, (dict, type(None))):
            raise ConnectError(f"{gemini_config()} has an unexpected 'sidecars' shape; not changed")
        if automatic and (entry or {}).get("enabled") is not True:
            _automatic_add(state_dir, gemini_config(), switched or (entry or {}).get("enabled") is False)
        config["sidecars"] = {**(sidecars or {}), antigravity.SIDECAR_ID: {**(entry or {}), "enabled": True}}
        return config
    with _held(state_dir, locked):
        _admit(may_act)  # the Python check and the wait for the lock can take seconds
        _still_wanted(state_dir, target)
        install_entrypoints(state_dir, may_act)
        switched, current = _recorded(state_dir, target, gemini_config()), _sidecar_now(state_dir)
        if current is None:
            raise ConnectError(f"{sidecar_file()} belongs to another installation or user; not replaced")
        if automatic and not current:
            _automatic_add(state_dir, sidecar_file(), _recorded(state_dir, target, sidecar_file()))
        ours = not current or _as_written(state_dir, current)
        if not ours and current["command"] != spec["command"]:
            raise ConnectError(_theirs_now(sidecar_file()))

        def register(now: dict) -> dict:
            if now != current:
                raise ConnectError(f"{sidecar_file()} changed while it was being registered; not changed, try again")
            return dict(spec) if ours else now
        _plan(gemini_config(), enable)
        with _recording(state_dir, target, sidecar_file(), spec, owed) as mark:  # a new file tells, a move not
            registered = _merge(sidecar_file(), register, *guard, mark=None if current else mark,
                                **({"own": True} if current and ours else {}))
        try:
            with _recording(state_dir, target, gemini_config(), {"enabled": True}, owed) as mark:
                turned_on = _merge(gemini_config(), enable, *guard, mark=mark)
        except (OSError, ValueError) as exc:
            if not registered:
                raise
            raise PartialChange(f"wrote this installation's {sidecar_file()}, but {gemini_config()} stayed as it "
                                f"was, so the sidecar is not switched on: {exc}") from None
    return {**sidecar_status(state_dir), **_outcome(registered, turned_on),
            **({"updated": True} if current and registered and not turned_on else {})}


def sidecar_disable(state_dir: pathlib.Path, *, may_act: Optional[Callable[[], bool]] = None,
                    locked: bool = False) -> dict:
    """Turns this installation's registration off in ``config.json`` and removes its ``sidecar.json`` when that is
    exactly what this installation writes. A file someone changed stays as they left it, and then only the ``enabled``
    field of the registration changes; another's sidecar is never touched. Asks the sidecar nothing, so its answer has
    no ``socket_ready``."""
    target, guard = "antigravity_sidecar", [may_act] if may_act else []
    turned_off, removed, note, remove = {}, {}, {}, False

    def disable(config: dict) -> dict:
        sidecars = config.get("sidecars")
        if not isinstance(sidecars, dict) or antigravity.SIDECAR_ID not in sidecars:
            return config
        entry = sidecars[antigravity.SIDECAR_ID]
        if not isinstance(entry, dict):
            raise ConnectError(f"{gemini_config()} has an unexpected 'sidecars' entry; not changed")
        if not remove or set(entry) - {"enabled"}:
            sidecars[antigravity.SIDECAR_ID] = {**entry, "enabled": False}
        else:
            sidecars.pop(antigravity.SIDECAR_ID)
        return config
    with _held(state_dir, locked):
        _admit(may_act)
        current = _sidecar_now(state_dir)  # None: another's, nothing of ours to turn off
        if current or (current == {} and _recorded(state_dir, target, gemini_config())):  # or our switch outlived it
            remove = not current or _as_written(state_dir, current)
            _checked(sidecar_file(), c.operator_home())  # a link is refused before anything changes
            turned_off = _merge(gemini_config(), disable, *guard) if gemini_config().exists() else {}
            if not remove:
                note = {"note": f"left in place: {sidecar_file()}, which someone changed; only its switch is off"}
            elif current:
                try:
                    _admit(may_act)  # it may wait: the file is read again after its answer, right before it goes
                    if _sidecar_now(state_dir) != current:
                        raise ConnectError(f"{sidecar_file()} changed while it was being removed; it stays")
                    _checked(sidecar_file(), c.operator_home()).unlink()
                except (OSError, ValueError) as exc:
                    if not turned_off:
                        raise
                    raise PartialChange(f"switched the {antigravity.SIDECAR_ID} sidecar off in {gemini_config()}, "
                                        f"but {sidecar_file()} is still there: {exc}") from None
                removed = {"file": str(sidecar_file()), "backup": "none"}
                with contextlib.suppress(OSError):
                    sidecar_file().parent.rmdir()
        _forget(state_dir, target)
    return {**_sidecar_files(state_dir), **_outcome(turned_off, removed), **note}


def repair(state_dir: pathlib.Path, *, may_act: Optional[Callable[[], bool]] = None) -> dict:
    """At start, only for entries whose command proves them ours, that are switched on and that the person has not
    turned off (``auto_connect`` speaks only of new ones): the copies they run follow this version, and an exact one
    on an earlier Python moves to today's. Nothing is added or put back, one someone changed on an earlier Python stays
    as they left it, and where nothing has to change nothing is written, not even the lock."""
    facts, done = {"cursor_hooks": cursor_status, "antigravity_sidecar": _sidecar_files}, {}

    def active() -> dict:
        found = {target: read(state_dir) for target, read in facts.items()}
        return {target: now for target, now in found.items() if now["enabled"] or now.get("stale")}
    try:
        if active() and outdated_copies(state_dir):
            with connection_lock(state_dir):
                _admit(may_act)
                if active():  # as it stands under the lock: meanwhile someone may have taken it out or turned it off
                    done["copies"] = {"status": "ok", "changed": install_entrypoints(state_dir, may_act)}
    except (OSError, ValueError) as exc:
        done["copies"] = {"status": "failed", "changed": False, "error": str(exc)}
    for target, now in active().items():
        if now.get("stale"):  # the move reads the file, the record and the choice again under the lock
            done[target] = run_action(target, "enable", state_dir, may_act=may_act, automatic=True)
    return done


ACTIONS = {"cursor_hooks": {"status": cursor_status, "verify": cursor_status, "enable": cursor_enable,
                            "disable": cursor_disable},
           "antigravity_sidecar": {"status": sidecar_status, "verify": sidecar_status, "enable": sidecar_enable,
                                   "disable": sidecar_disable}}

_ADDED = {  # the program's name and what changed there, in the person's words
    "cursor_hooks": ("Cursor", "Ouroboros added itself to Cursor's hook settings, so a message can wait for a Cursor "
                               "chat's next turn."),
    "antigravity_sidecar": ("Antigravity", "Ouroboros added its bridge to Antigravity's settings, so it can write into "
                                           "Antigravity chats.")}
_KEPT = {"new": "A copy of that settings file as it was is saved beside it.",
         "earlier": "The copy saved before Ouroboros first changed it is still beside it.",
         "none": "There was no such settings file before."}
_PARTLY = ("Could not connect {program}: Ouroboros changed part of {program}'s settings and could not finish, so the "
           "connection is not on. It tries again when it next needs the connection; to remove the change, ask "
           "Ouroboros to disconnect {program}.")


def change_notice(target: str, result: dict) -> str:
    """One line for the room (the host's passive notices take at most 400 characters) about the connection this
    ``enable`` result made, in the person's words: what changed, whether a copy of the file is kept, how to take it out
    and what Off does. Its files and the copy stay in the result (``changes``). ``""`` when the person has nothing to
    know: no change, or our own entry only moved to today's Python."""
    changes = result.get("changes") or []
    if not changes or result.get("updated"):
        return ""
    program, added = _ADDED[target]
    kept = _KEPT[changes[-1]["backup"]]  # hooks.json or config.json, the file other entries live in
    return (f"{added} {kept} To remove this, ask Ouroboros to disconnect {program}; turning the Desktop agents skill "
            "Off leaves it in place, unused.")


def partly_notice(target: str) -> str:
    """The line for a change that stopped after it wrote part of a connection (a ``PartialChange``)."""
    return _PARTLY.format(program=_ADDED[target][0])


def _landed(target: str, row: dict) -> Optional[bool]:
    """Whether a recorded row's file, one ``target`` writes under this home, holds the row's change: for a marked row,
    its bytes as after that change (``after``) do and as before it (``before``) do not; other bytes, and an unmarked
    row's, by whether they hold what the row says this installation wrote. None while that cannot be known: another
    home's file, a read that fails, bytes that are not a JSON object."""
    if row["file"] not in {str(place()) for place in _WRITES.get(target, ())}:
        return None
    path, owed = pathlib.Path(row["file"]), row.get("owed") or {}
    try:
        raw = _bytes(path)
        if _digest(raw) in (owed.get("before"), owed.get("after")):
            return _digest(raw) == owed["after"]
        data = _parsed(path, raw or b"")
    except (OSError, ValueError, RecursionError):
        return None
    try:
        if target == "cursor_hooks":  # Cursor runs the command whatever keys the person added beside it
            return any(isinstance(entry, dict) and entry.get("command") == row["value"]["command"]
                       for held in _hooks(data).values() for entry in held)
        if row["file"] == str(sidecar_file()):
            return data == row["value"]
        return data["sidecars"][antigravity.SIDECAR_ID]["enabled"] is True
    except (ValueError, LookupError, TypeError):
        return False


def _told(target: str, marked: list) -> Optional[str]:
    """The words one key's marked rows (in the order written) owe after their process ended: ``""`` when none of its
    changes reached its file (``_landed``), None while one of them cannot be known, else what the change would have
    said: for a sidecar whose switch is not on (as marked, else as its file holds now), ``partly_notice``, and
    otherwise ``change_notice`` with the copy its last change kept. A companion that cannot be read tells nothing."""
    landed = [_landed(target, row) for row in marked]
    made = [row for row, done in zip(marked, landed) if done]
    if None in landed or not made:
        return None if None in landed else ""
    if target == "antigravity_sidecar":
        switch = {"file": str(gemini_config()), "value": {"enabled": True}}  # the row ``sidecar_enable`` records there
        on = next((done for row, done in zip(marked, landed) if row["file"] == switch["file"]), None)
        on = _landed(target, switch) if on is None else on
        if not on:
            return None if on is None else partly_notice(target)
    return change_notice(target, {"changes": [{"backup": made[-1]["owed"]["backup"]}]})


def owed_notices(state_dir: pathlib.Path, owe: Callable[[dict, str], None], *,
                 may_act: Optional[Callable[[], bool]] = None) -> bool:
    """At start, before ``repair``: an automatic change whose notice was never written down (its process ended first,
    so its rows are still marked). Told once and only on evidence that it reached its file (``_told``): ``owe(owed,
    text)`` writes it down with that change's own key and room, in the words the change would have used, and its marks
    leave, as do those of a change that never reached its file. One that cannot be known now keeps its marks and is
    looked at again with the next repair. Nothing is changed or sent again, and under the lock no change in progress
    is met. Without a mark nothing is written, not even the lock. True when no mark is left."""
    if not any("owed" in row for rows in _registrations(state_dir).values() for row in rows):
        return True
    settled = {""}  # a mark that is not whole leaves, telling nothing
    with connection_lock(state_dir):
        _admit(may_act)
        for target, rows in _registrations(state_dir).items():
            for key in dict.fromkeys(filter(None, map(_mark, rows))):
                marked = [row for row in rows if _mark(row) == key]
                text = _told(target, marked)
                if text:
                    owe(marked[-1]["owed"], text)
                if text is not None:
                    settled.add(key)
        _unmark(state_dir, settled)
        return not any("owed" in row for rows in _registrations(state_dir).values() for row in rows)


def set_declined(state_dir: pathlib.Path, target: str, declined: bool, *,
                 may_act: Optional[Callable[[], bool]] = None, locked: bool = False) -> dict:
    """The person's explicit disable: automatic connecting leaves that target alone until they enable it again.
    Read and written under the lock, so two choices made at once both stay."""
    with _held(state_dir, locked):
        _admit(may_act)
        current = settings(state_dir)
        names = sorted(set(current.get("declined") or []) - {target} | ({target} if declined else set()))
        return _save_settings(state_dir, {**current, "declined": names}, may_act)


def _save_settings(state_dir: pathlib.Path, current: dict, may_act: Optional[Callable[[], bool]] = None) -> dict:
    """Replace ``settings.json`` only while ``may_act`` still allows it after the new copy is written: a Stop meanwhile
    keeps the earlier choice and leaves no copy behind."""
    state_dir.mkdir(parents=True, exist_ok=True)
    tmp = state_dir / f"settings.json.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(current), encoding="utf-8")
        _admit(may_act)
        os.replace(tmp, state_dir / "settings.json")
    finally:
        tmp.unlink(missing_ok=True)
    return current


def settings(state_dir: pathlib.Path) -> dict:
    """The person's saved choices: every default (``{}``) only while no ``settings.json`` exists. One that cannot be
    read, or is not a JSON object, is a ``ConnectError``: nothing is decided from it and nothing replaces it, so a
    passing read failure never wipes an earlier disable."""
    path = pathlib.Path(state_dir) / "settings.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise ConnectError(f"the person's saved choices in {path} cannot be read ({exc}); not changed") from None
    if not isinstance(data, dict):
        raise ConnectError(f"the person's saved choices in {path} are not a JSON object; not changed")
    return data


def set_auto_connect(state_dir: pathlib.Path, enabled: bool, *,
                     may_act: Optional[Callable[[], bool]] = None) -> dict:
    with connection_lock(state_dir):
        _admit(may_act)
        return _save_settings(state_dir, {**settings(state_dir), "auto_connect": bool(enabled)}, may_act)


def run_action(target: str, action: str, state_dir: pathlib.Path, *, may_act: Optional[Callable[[], bool]] = None,
               locked: bool = False, automatic: bool = False, owed: Optional[dict] = None) -> dict:
    """One action on one connection, its refusal as a ``failed`` result. ``may_act``: the caller's Stop and Panic,
    asked before every change; ``locked``: the caller holds ``connection_lock``; ``automatic``: no person asked;
    ``owed``: the notice an automatic enable owes, marked with its change (``_recording``)."""
    if target not in ACTIONS or action not in ACTIONS[target]:
        return {"status": "failed", "error": f"unknown target/action {target}/{action}"}
    given = {"may_act": may_act, "locked": locked} if action in ("enable", "disable") else {}
    if action == "enable":
        given.update(automatic=automatic, owed=owed)
    try:
        result = ACTIONS[target][action](state_dir, **given)
    except (OSError, ValueError) as exc:  # a ConnectError wrote nothing; a PartialChange's words name what it wrote
        return {"status": "failed", "target": target, "action": action, "error": str(exc),
                "changed": bool(getattr(exc, "changed", False))}
    loaded = any(result.get(k) for k in ("socket_ready", "reopen", "busy"))  # a launch is there, busy or not: no hint
    note = "" if loaded or (target, action) != ("antigravity_sidecar", "enable") else (
        "Antigravity loads the sidecar by itself within a few seconds; run verify to confirm.")
    return {"status": "ok", "target": target, "action": action, **result, **({"note": note} if note else {})}
