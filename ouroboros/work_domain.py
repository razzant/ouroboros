"""Work-domain effects for a managed deployment: what acts AS the work domain, never as the protected service.

Under a managed ``execution`` (``execution_domain``) a folder the pinned executor maps belongs to the work domain.
Every effect on a work path runs in the pinned container through C1's custody (``execution_domain.attached_launch``:
the executor's foreground record before the start, then settlement of the launch's whole process group; Stop now
and Panic reach it there): a process started in a work folder — Git included, whose configuration, attributes,
hooks, filters, fsmonitor, credential helpers and ssh commands are the repository's own — and a file written,
renamed or removed. Bytes cross on the CLI's standard streams; folders cross as tar streams the receiver checks.
Nothing that fails there is retried on the service: a refusal before the start says nothing started, an end the
container did not confirm keeps the executor's record and reaches every consumer as ``WorkDomainUnsettled`` (an
``OSError`` carrying what arrived), never as an ordinary success.

The service still reads work bytes for intake (a file a tool shows, a capture's members) only through
descriptor-confined opens anchored at the mapping's own root (``confined_files``): no descendant link is followed
and no pathname is reopened, so an ancestor swapped after a check reaches nothing of the service. A read that a
link or a permission interrupts is the work domain's own (``cat`` in the container).

Which domain a path belongs to is read from its spelling (``work_spelling``): lexically inside a mapping, or a
service path whose resolution lands in one; never a service-side ``resolve()`` that an employee's symlink could
steer. Unmanaged, and for every service path, each reader and each folder helper (``make_dirs``, ``remove_tree``,
``copy_file``, ``private_dir``, ``discard``) is exactly the local operation it replaces; the other writers take work
paths only and refuse any other before anything starts.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import io
import logging
import os
import pathlib
import posixpath
import shutil
import stat
import subprocess
import tarfile
import tempfile
import uuid
from functools import cache
from typing import Any, BinaryIO, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from ouroboros.launch_roots import package_git_answer
from ouroboros.work_domain_commands import local_runner, stdin_source, work_runner

log = logging.getLogger(__name__)

_WRITE_TIMEOUT_SEC = 120.0  # one container file effect: the transport's bound, never a judgment
_READ_TIMEOUT_SEC = 120.0
# The variables a work-domain command may receive from the service: Git's and the locale's. Everything else the
# caller's environment holds is the service's own (credentials, launch facts) and never crosses.
_FORWARDED = ("GIT_", "LC_")
_FORWARDED_NAMES = frozenset({"LANG", "LANGUAGE", "TZ"})
_GIT_LOCATION_ENV = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_COMMON_DIR",
                     "GIT_ALTERNATE_OBJECT_DIRECTORIES")


class WorkDomainRefused(ValueError):
    """Refused before anything started anywhere: the operation names what its domain cannot see."""

    process_not_started = True


class WorkDomainUnsettled(OSError):
    """The container group or the service's CLI tree did not confirm exit. Custody stays with that side;
    what arrived stands in ``result`` and the effect may have happened."""

    process_not_started = False

    def __init__(self, message: str, result: Any = None) -> None:
        super().__init__(message)
        self.result = result


def exit_unconfirmed(error: Exception) -> bool:
    """A process may still use its staging, even if the caller treats the operation as best effort."""
    return (isinstance(error, WorkDomainUnsettled) or getattr(error, "exit_observed", None) is False
            or getattr(error, "process_not_started", None) is False)


class Link(str):
    """A symbolic link's own text: a member ``import_tree`` places as a link, never a file of these bytes."""


def _confirmed(result: subprocess.CompletedProcess, what: str) -> subprocess.CompletedProcess:
    """Keep the result, but never treat an unconfirmed process tree as an ordinary exit."""
    backend, cli = getattr(result, "backend_settled", True), getattr(result, "cli_settled", True)
    if backend and cli:
        return result
    unseen = " and ".join(side for side, seen in (("container process group", backend), ("local CLI tree", cli)) if not seen)
    raise WorkDomainUnsettled(f"the work domain's {what}: exit of its {unseen} is unconfirmed; "
                              "custody stays open and its effect may have happened", result)


# --- which domain a path belongs to ---------------------------------------------------------------------------

def _domain() -> Any:
    from ouroboros import deployment_policy

    # Unmanaged (or a policy without ``execution``): no domain, without importing the execution-domain graph
    # into every process that asks (a staging writer, a helper). An unusable policy raises here as it does there.
    policy = deployment_policy.current()
    if policy is None or policy.execution is None:
        return None
    from ouroboros import execution_domain

    return execution_domain.current()


def _lexical(path: Any) -> str:
    return posixpath.normpath(os.path.abspath(os.fspath(path)))


def _rest(path: str, root: str) -> Optional[str]:
    if path == root:
        return ""
    prefix = root if root.endswith("/") else root + "/"
    return path[len(prefix):] if path.startswith(prefix) else None


def _mapping_of(domain: Any, host: str) -> Optional[Tuple[str, str, str]]:
    """The most specific mapping by spelling, with ties in the pinned order."""
    best = None
    for root, backend in domain.work_roots:
        rest = _rest(host, root)
        if rest is not None and (best is None or len(root) > len(best[0])):
            best = (root, backend, rest)
    return best


def managed() -> bool:
    return _domain() is not None


def _service_entry(path: pathlib.Path) -> tuple[bool, pathlib.Path | None]:
    """Whether a service prefix can have children, and a link to expand before proceeding."""
    try:
        mode = path.lstat().st_mode
        return (True, path.readlink()) if stat.S_ISLNK(mode) else (stat.S_ISDIR(mode), None)
    except (FileNotFoundError, NotADirectoryError):
        return False, None
    except OSError as exc:
        raise WorkDomainRefused(f"Cannot examine the service prefix {path}: {exc}") from exc


def _work_spelling(domain: Any, lexical: str, service_entry: Callable[[pathlib.Path], tuple[bool, pathlib.Path | None]]
                   = _service_entry) -> str:
    if _mapping_of(domain, lexical) is not None:
        return lexical

    def enter(path: pathlib.Path, parts: tuple[str, ...], links: frozenset[pathlib.Path] = frozenset()
              ) -> tuple[pathlib.Path, bool]:
        for index, part in enumerate(parts):
            path = path.parent if part == ".." else path / part
            if _mapping_of(domain, str(path)) is not None:
                return path.joinpath(*parts[index + 1:]), True
            traversable, link = service_entry(path)
            if path in links:
                raise WorkDomainRefused(f"Cannot resolve a service link loop at {path}")
            if not traversable and ".." not in (tail := parts[index + 1:]):
                # A missing name and a file both end descent. As in non-strict resolution,
                # a later '..' in a link target can still return to a mapped ancestor.
                path = path.joinpath(*tail)
                return path, _mapping_of(domain, str(path)) is not None
            if link is not None:
                # Even a link's target can enter the work: retain all remaining components there.
                start = pathlib.Path("/") if link.is_absolute() else path.parent
                path, mapped = enter(start, link.parts[1:] if link.is_absolute() else link.parts, links | {path})
                if mapped:
                    return path.joinpath(*parts[index + 1:]), True
        return path, False

    path, mapped = enter(pathlib.Path("/"), pathlib.Path(lexical).parts[1:])
    if not mapped:
        return ""
    if ".." in path.parts:
        raise WorkDomainRefused(f"{lexical} enters a mapped folder before a parent traversal")
    return str(path)


def work_spelling(path: Any) -> str:
    """The service's spelling of ``path`` in the work domain, else "" (unmanaged, or the service's own path).

    A path inside a mapping by spelling is the work's whatever its resolution says now (an employee may have made
    one of its folders a link); resolve service-side links only up to the first mapped prefix."""
    domain = _domain()
    if domain is None or path is None or os.fspath(path) == "":
        return ""
    return _work_spelling(domain, _lexical(path))


def is_work(path: Any) -> bool:
    return bool(work_spelling(path))


def settle(path: Any, *, identical: bool = False) -> pathlib.Path:
    """``path`` as a resource binding keeps it: a work path by its spelling (the container resolves it; the
    service must not), any other path resolved exactly as before. ``identical`` refuses, before anything starts, a
    work path the container spells otherwise (Git there, and a native run's engine, name its folders by that)."""
    spelling = work_spelling(path)
    if spelling and identical and not identity(spelling):
        raise WorkDomainRefused(f"{path} is mapped into the work domain at another address; this needs an identical "
                                "mapping (the work names its folders as the service does); nothing was started")
    return pathlib.Path(spelling) if spelling else pathlib.Path(path).resolve(strict=False)


def container_path(path: Any) -> str:
    """The container's spelling of a work path."""
    spelling = work_spelling(path)
    found = _mapping_of(_domain(), spelling) if spelling else None
    if found is None:
        raise WorkDomainRefused(f"{path} is not a work-domain path; nothing was started")
    return _mapping_address(found)


def _mapping_address(found: Tuple[str, str, str]) -> str:
    _root, backend, rest = found
    return posixpath.join(backend, rest) if rest else backend


def _mapped_host_path(domain: Any, address: str) -> pathlib.Path:
    from ouroboros.workspace_executor_paths import map_backend_path_lexical

    path = map_backend_path_lexical(domain.executor, address, posix_names=True)
    found = _mapping_of(domain, str(path))
    if found is None or _mapping_address(found) != address:
        raise WorkDomainRefused(f"{address!r} does not round-trip through the work-domain mappings")
    return path


def mapped_host_path(address: str) -> pathlib.Path:
    """Reverse an exact work-domain POSIX address without resolving a service-side path."""
    domain = _domain()
    if domain is None:
        raise WorkDomainRefused("No managed work-domain mapping; nothing was started")
    return _mapped_host_path(domain, address)


def _project_mapping(path: pathlib.Path, domain: Any) -> Tuple[pathlib.Path, str]:
    if not path.is_absolute() or ".." in path.parts or "\0" in str(path):
        raise WorkDomainRefused("Use a direct absolute path within a mapped work folder")
    found = _mapping_of(domain, str(path)) if domain is not None else None
    if found is None:
        raise WorkDomainRefused("Path is outside the deployment's mapped work folders")
    root, backend, rest = found
    host = pathlib.Path(root)
    roots = {mapping.host_path for mapping in domain.executor.mappings if mapping.backend_path == backend}
    if host not in roots:
        # Only the policy's configured alias can use the physical root pinned by the executor.
        # A mount at a different backend prefix cannot supply that root.
        if len(roots) != 1:
            raise WorkDomainRefused("Configured work folder alias has no unambiguous host mapping")
        host, = roots
    canonical = host / rest
    try:
        # A configured alias supplies the host spelling, not a different executor route.
        if selected := _mapping_of(domain, str(canonical)):
            address = _mapping_address(selected)
            if _mapped_host_path(domain, address) == canonical:
                return canonical, address
    except ValueError as exc:
        raise WorkDomainRefused(f"{path} is shadowed by another mapped work folder") from exc
    raise WorkDomainRefused(f"{path} is shadowed by another mapped work folder")


def project_path(path: pathlib.Path) -> pathlib.Path:
    """Canonical service spelling of an exact managed Project address, without opening the path.

    Only a policy mapping prefix may change spelling; work-side links are never resolved.
    Use pinned directory reads to inspect the result.
    """
    return _project_mapping(path, _domain())[0]


def project_reservation_paths() -> Callable[[pathlib.Path], pathlib.Path]:
    """Compare registered Project addresses with fresh per-allocation observations of service prefixes."""
    domain, service_entry = _domain(), cache(_service_entry)

    def reservation(path: pathlib.Path) -> pathlib.Path:
        if domain is not None and path.is_absolute() and ".." not in path.parts and "\0" not in str(path):
            try:
                if spelling := _work_spelling(domain, str(path), service_entry):
                    return _project_mapping(pathlib.Path(spelling), domain)[0]
            except WorkDomainRefused:
                pass  # preserve the literal reservation; no other mapped address was proved
        return path

    return reservation


def exact_mapped_address(path: pathlib.Path) -> str:
    """Keep the host folder selected by the owner across both mapping directions."""
    return _project_mapping(path, _domain())[1]


def project_git_address(path: pathlib.Path) -> str:
    """Project creation and task admission must see one checkout, including its Git marker."""
    address = exact_mapped_address(path)
    if exact_mapped_address(path / ".git") != address.rstrip("/") + "/.git":
        raise WorkDomainRefused(f"{path} has a separately mapped Git marker")
    return address


def mount_sources_below(address: str) -> Tuple[pathlib.Path, ...]:
    """Pinned host sources of mounts strictly below an executor address, without following work links."""
    domain = _domain()
    if domain is None:
        raise WorkDomainRefused("No managed work-domain mapping; nothing was started")
    return tuple(mapping.host_path for mapping in domain.executor.mappings if _rest(mapping.backend_path, address))


def require_unshadowed_tree(path: pathlib.Path) -> None:
    """Refuse a recursive write if a descendant mount supplies different host files."""
    domain = _domain()
    canonical, address = _project_mapping(path, domain)
    for mapping in domain.executor.mappings:
        relative = _rest(mapping.backend_path, address)
        if relative and mapping.host_path != canonical / relative:
            raise WorkDomainRefused(f"{path} contains a work mount that replaces host files at {relative}")


def identity(path: Any) -> bool:
    """Whether the container spells this work path as the service does (an identical mapping): what Git prints
    there, and what a native run's engine reads, is then the service's spelling too."""
    try:
        return container_path(path) == work_spelling(path)
    except WorkDomainRefused:
        return False


def staging_path(*parts: str) -> str:
    """``<staging_root>/<parts>``: the administrator's work folder for what the service prepares for the domain
    (private copies, staged inputs, session scratch). Refused, before anything starts, when the domain names none."""
    domain = _domain()
    if domain is None or not domain.staging_root:
        raise WorkDomainRefused("This deployment's execution domain names no staging_root, where the work keeps what "
                                "the service prepares for it (private copies, staged inputs, session scratch, skill "
                                "payloads); nothing was started, and nothing runs on the service instead")
    return posixpath.join(domain.staging_root, *[part.strip("/") for part in parts if part])


# --- one process in the work container, under the executor's custody ------------------------------------------

def run_in_work(argv: Sequence[Any], *, cwd: Any = None, env: Optional[Dict[str, str]] = None, stdin: Any = None,
                stdout: Any = subprocess.PIPE, stderr: Any = subprocess.PIPE, timeout_sec: Optional[float] = None,
                stop: Any = None) -> subprocess.CompletedProcess:
    """Run ``argv`` AS the work domain, under the executor's custody; returns its bytes.

    ``cwd`` is a work path the container enters itself (the service never resolves it); ``env`` holds the caller's
    own values in the container's spelling and rides argv (``env``), so it may hold no secret; ``stdin`` is bytes or
    a readable file; ``stdout``/``stderr`` PIPE (captured), a writable file (streamed) or DEVNULL. Before the start
    a refusal (no CLI, an unmapped folder, a ``network: none`` breach) says nothing started. After it the deadline
    or Stop now stops the launch's whole group in the container first (``AttachedLaunch.settle``), then the CLI;
    ``backend_settled`` and ``cli_settled`` describe separate custody, which Panic and shutdown can settle."""
    from ouroboros.execution_domain import attached_launch
    from ouroboros.platform_layer import subprocess_new_group_kwargs
    from ouroboros.tool_custody import external_handoff
    from ouroboros.tools.shell_process import (
        CommandAdmissionClosed,
        CommandStopped,
        communicate_or_stop,
        contained_popen,
        retire_tracked,
        tracked_start,
    )

    words = [os.fspath(part) if isinstance(part, os.PathLike) else str(part) for part in argv]

    def check_start():
        if stop is not None and stop() is True:
            raise CommandAdmissionClosed("Stop closed this work-domain command before it started")

    check_start()
    where = [container_path(cwd)] if cwd is not None else []
    script = ('cd -- "$1" 2>/dev/null || { printf "the work domain cannot enter %s\\n" "$1" >&2; exit 125; }; '
              'shift; exec env "$@"' if where else 'exec env "$@"')
    assignments = [f"{key}={value}" for key, value in (env or {}).items()]
    launch = attached_launch(["sh", "-c", script, "sh", *where, *assignments, *words], None, {})
    if launch is None:
        raise WorkDomainRefused("no managed execution domain: a work-domain process has nowhere to run")
    launch.require_cli()
    confirmed = external_handoff("work_domain_process")
    proc = owned = None
    try:
        source, owned = stdin_source(stdin)
        check_start()
        launch.adopt()
        with tracked_start() as publish:
            check_start()  # adoption or admission may have waited; a no-start abandons the record
            proc = contained_popen(subprocess.Popen, launch.argv, env=launch.env, stdin=source, stdout=stdout,
                                   stderr=stderr, **subprocess_new_group_kwargs())
            publish(proc)
    except BaseException as exc:
        if owned is not None:
            owned.close()
        if proc is None and getattr(exc, "process_not_started", True):
            confirmed()
            launch.abandon()
        elif isinstance(exc, Exception):
            if proc is not None:
                with contextlib.suppress(CommandStopped):
                    communicate_or_stop(proc, 0, lambda: True, launch.settle, tracked=True)
            raise WorkDomainUnsettled("the work domain's CLI start or custody publication is unconfirmed",
                                      subprocess.CompletedProcess(words, None)) from exc
        raise
    settled: Optional[bool] = None

    def end_backend() -> bool:  # the container's group first; communicate_or_stop requests the CLI's end next
        nonlocal settled
        settled = False  # a failed control is unknown; do not send it again in this call
        settled = launch.settle()
        return settled

    try:
        try:
            out, err = communicate_or_stop(proc, timeout_sec, stop, end_backend, tracked=True)
        except CommandStopped as exc:
            exc.tree_ended = exc.exit_observed
            raise
        except Exception as exc:
            observed = subprocess.CompletedProcess(words, None, getattr(exc, "output", None), getattr(exc, "stderr", None))
            observed.backend_settled, observed.cli_settled = bool(settled), getattr(exc, "local_exit_observed", False)
            observed.timed_out = isinstance(exc, subprocess.TimeoutExpired)
            try:
                _confirmed(observed, "interrupted command")
            except WorkDomainUnsettled as unconfirmed:
                raise unconfirmed from exc
            exc.tree_ended = True  # both backend and CLI, not just a returned CLI status
            raise
        result = subprocess.CompletedProcess(words, proc.returncode, out, err)
        result.cli_settled = retire_tracked(proc)
        try:
            result.backend_settled = end_backend()
        except Exception as exc:
            raise WorkDomainUnsettled("the work domain's container process group did not confirm exit", result) from exc
        return result
    finally:
        if proc.poll() is not None:
            confirmed()  # the handoff names the local root; tracked retirement owns its tree
        if owned is not None:
            owned.close()


def _forwarded(env: Optional[Dict[str, str]]) -> Dict[str, str]:
    """The variables of a caller's environment that a work-domain command receives: only what the caller set or
    changed beyond the service's own environment, and only Git's and the locale's. A path-valued one must name a
    work path (translated to the container's spelling) or ``/dev/null``: a service path is refused."""
    if env is None:
        return {}
    chosen: Dict[str, str] = {}
    for key, value in env.items():
        value = str(value)
        if os.environ.get(key) == value or not (key.startswith(_FORWARDED) or key in _FORWARDED_NAMES):
            continue
        if value.startswith("/") and value != os.devnull:
            if not work_spelling(value):
                raise WorkDomainRefused(f"{key} names {value}, a service path the work domain does not see; "
                                        "nothing was started, and nothing runs on the service instead")
            value = container_path(value)
        chosen[key] = value
    return chosen


def _location_options(cmd: Sequence[str]) -> List[str]:
    """The folders a Git command names before its subcommand (``-C``, ``--git-dir``, ``--work-tree``)."""
    found, words = [], list(cmd[1:])
    while words:
        word = words.pop(0)
        if word in ("-C", "--git-dir", "--work-tree") and words:
            found.append(words.pop(0))
        elif word.startswith(("--git-dir=", "--work-tree=")):
            found.append(word.split("=", 1)[1])
        elif word == "-c" and words:
            words.pop(0)
        elif not word.startswith("-"):
            break
    return found


def _work_location(cmd: Sequence[Any], cwd: Any, env: Optional[Dict[str, str]]) -> str:
    """Where a command acts when that is the work domain's (the service spelling of its folder), else "".

    A folder it names that belongs to the other domain refuses before anything starts, either way: a work command
    cannot reach a service folder, and a service command must not touch a work one."""
    words = [str(part) for part in cmd]
    named = [*((cwd,) if cwd is not None else ()),
             *(_location_options(words) if words and posixpath.basename(words[0]) == "git" else ()),
             *(str(env[key]) for key in _GIT_LOCATION_ENV if env and env.get(key) and env.get(key) != os.environ.get(key))]
    if not named:
        return ""
    base = cwd if cwd is not None else os.getcwd()
    spellings = [work_spelling(item if os.path.isabs(os.fspath(item)) else os.path.join(os.fspath(base), os.fspath(item)))
                 for item in named]
    if not any(spellings):
        return ""
    if not all(spellings):
        raise WorkDomainRefused("this command names both a work folder and a service folder; nothing was started")
    return spellings[0] if cwd is not None else work_spelling(base) or spellings[0]


def _answered(cmd: Sequence[Any], said: str, *, capture_output: bool = False, stdout: Any = None, stderr: Any = None,
              text: Any = None, universal_newlines: Any = None, encoding: Any = None, errors: Any = None,
              check: bool = False, **_options: Any) -> subprocess.CompletedProcess:
    """What ``subprocess.run`` gives for a command that exited 128 with ``said`` on standard error."""
    err = said if text or universal_newlines or encoding or errors else said.encode()
    done = subprocess.CompletedProcess(list(cmd), 128, err[:0] if capture_output or stdout == subprocess.PIPE else None,
                                       err if capture_output or stderr == subprocess.PIPE else None)
    if check:
        done.check_returncode()
    return done


def run(cmd: Sequence[Any], *, local_run: Any = None, stop: Any = None, **kwargs: Any) -> subprocess.CompletedProcess:
    """``subprocess.run`` for a command that may act on a work folder: unchanged (the very same call, ``input`` bytes
    read from a file as in the work domain, ``stdin_source``, or from the stdlib's pipe when no temporary file can be
    made; Git of an installed package's folder is answered without a start, ``package_git_answer``, and in its data
    looks for no repository above, ``package_git_env``)
    unless its folder is the work domain's (``_work_location``); then it runs there (``run_in_work``) with its
    own options — ``input``/``stdin``, captured or streamed output, ``text``/``encoding``/``errors``, ``timeout`` and
    ``check`` —
    and only Git's and the locale's variables crossing (``_forwarded``). Absolute work paths take the container's
    spelling. ``stop`` is the container wait's reader; a caller owning the local process supplies ``local_run``."""
    from ouroboros.workspace_admission import package_git_env

    where = _work_location(cmd, kwargs.get("cwd"), kwargs.get("env"))
    if not where:
        if said := package_git_answer(cmd, kwargs.get("cwd")):
            return _answered(cmd, said, **kwargs)
        if env := package_git_env(kwargs.get("cwd"), kwargs.get("env")):
            kwargs["env"] = env
        local_run = local_run or local_runner(subprocess.run)
        if isinstance(kwargs.get("input"), (bytes, bytearray)) and kwargs.get("stdin") is None:
            try:
                source, owned = stdin_source(kwargs["input"])
            except OSError:
                log.debug("No temporary file for a command's input; it rides the stdlib's pipe", exc_info=True)
            else:
                with owned:
                    return local_run(cmd, **{**kwargs, "input": None, "stdin": source})
        return local_run(cmd, **kwargs)
    capture = kwargs.pop("capture_output", False)
    stdout = subprocess.PIPE if capture else kwargs.pop("stdout", None)
    stderr = subprocess.PIPE if capture else kwargs.pop("stderr", None)
    text = bool(kwargs.pop("text", False) or kwargs.pop("universal_newlines", False))
    encoding, errors = kwargs.pop("encoding", None), kwargs.pop("errors", None)
    text = text or encoding is not None or errors is not None
    data = kwargs.pop("input", None)
    stdin = data if data is not None else kwargs.pop("stdin", None)
    check, timeout = kwargs.pop("check", False), kwargs.pop("timeout", None)
    env = _forwarded(kwargs.pop("env", None))
    kwargs.pop("cwd", None)
    for ignored in ("close_fds", "start_new_session", "creationflags", "startupinfo"):
        kwargs.pop(ignored, None)
    if kwargs:
        raise TypeError(f"work-domain run does not take {sorted(kwargs)}")
    words = [str(part) for part in cmd]
    words = [container_path(word) if word.startswith("/") and word != os.devnull and work_spelling(word) else word
             for word in words]
    result = work_runner(run_in_work)(words, cwd=where, env=env, stdin=stdin, stdout=stdout, stderr=stderr,
                                      timeout_sec=timeout, stop=stop)
    _confirmed(result, " ".join(words[:2]))  # preserve undecoded output when either exit is unconfirmed
    out, err = result.stdout, result.stderr
    if text:
        decode = lambda raw: (raw.decode(encoding or "utf-8", errors or "strict").replace("\r\n", "\n").replace("\r", "\n")  # noqa: E731
                              if isinstance(raw, bytes) else raw)
        out, err = decode(out), decode(err)
    completed = subprocess.CompletedProcess(list(cmd), result.returncode, out, err)
    completed.backend_settled = completed.cli_settled = True
    if check and completed.returncode:
        raise subprocess.CalledProcessError(completed.returncode, list(cmd), out, err)
    return completed


def run_into(sink: BinaryIO, cmd: Sequence[Any], **kwargs: Any) -> Tuple[subprocess.CompletedProcess, int]:
    """``run`` whose standard output is appended to the service file ``sink`` once the command ended, through a
    service temporary (``sink`` keeps its own write order): ``(result, bytes appended)``. An unconfirmed end still
    appends what arrived, then raises (``WorkDomainUnsettled``, with ``written``)."""
    written, unsettled = 0, None
    with tempfile.TemporaryFile() as out:
        try:
            done = run(cmd, stdout=out, **kwargs)
        except WorkDomainUnsettled as exc:
            done, unsettled = exc.result, exc
        out.seek(0)
        while chunk := out.read(1024 * 128):
            sink.write(chunk)
            written += len(chunk)
    if unsettled is not None:
        unsettled.written = written
        raise unsettled
    return done, written


# --- files in the work domain ---------------------------------------------------------------------------------

def _effect(verb: str, path: str, argv: List[str], *, data: Any = None, timeout_sec: float = _WRITE_TIMEOUT_SEC,
            run_work: Any = None) -> None:
    result = (run_work or work_runner(run_in_work))(argv, stdin=data, timeout_sec=timeout_sec)
    if result.returncode != 0:
        detail = (result.stderr or b"").decode("utf-8", "replace").strip()[:300] or str(result.returncode)
        _confirmed(result, f"{verb} of {path} ({detail})")
        raise OSError(f"the work domain did not {verb} {path} ({detail})")
    _confirmed(result, f"{verb} of {path}")


def write_file(path: Any, data: Any, *, append: bool = False, mode: Optional[int] = None) -> None:
    """Write ``data`` to a work file AS the work domain: its folder made there, an overwrite landing atomically (a
    sibling temporary, an existing file's mode kept, or exactly ``mode``, then ``mv``), an append growing the file.
    ``data`` is bytes, a readable binary file, or a service file's path: the latter two stream on stdin as they
    are, never read whole. The bytes never reach a shell; the container resolves the path, so an ancestor swap
    reaches only the work."""
    if not isinstance(data, (bytes, bytearray)) and not hasattr(data, "read"):
        if work_spelling(data):  # only the service's own file is opened here; a work file is the work's to copy
            raise WorkDomainRefused(f"{data} is a work path, not a service file; nothing was written")
        with open(data, "rb") as stream:
            write_file(path, stream, append=append, mode=mode)
        return
    target = container_path(path)
    if append:
        script = 'mkdir -p -- "${1%/*}" && cat >> "$1"'
        argv = ["sh", "-c", script, "sh", target]
    else:
        keep = ('chmod "$3" "$2"' if mode is not None else
                '{ if [ -e "$1" ]; then chmod --reference="$1" "$2" 2>/dev/null || true; fi; }')
        script = (f'mkdir -p -- "${{1%/*}}" && cat > "$2" && {keep} && mv -f -- "$2" "$1" || '
                  '{ rm -f -- "$2"; exit 1; }')
        argv = ["sh", "-c", script, "sh", target, f"{target}.ouroboros-{uuid.uuid4().hex}.tmp",
                format(mode & 0o7777, "o") if mode is not None else ""]
    _effect("write", str(path), argv, data=bytes(data) if isinstance(data, (bytes, bytearray)) else data)


def make_symlink(path: Any, link_target: str) -> None:
    """Place a link with text ``link_target`` at a work path AS the work domain (a sibling link, then ``mv``)."""
    target = container_path(path)
    script = 'mkdir -p -- "${1%/*}" && ln -s -- "$3" "$2" && mv -f -- "$2" "$1" || { rm -f -- "$2"; exit 1; }'
    _effect("link", str(path), ["sh", "-c", script, "sh", target, f"{target}.ouroboros-{uuid.uuid4().hex}.tmp",
                                link_target])


def write_text(path: Any, text: str, *, append: bool = False) -> None:
    write_file(path, text.encode("utf-8"), append=append)


def remove(path: Any) -> None:
    """Remove a work file (``rm -f``: an absent one is not an error) AS the work domain."""
    _effect("remove", str(path), ["rm", "-f", "--", container_path(path)])


def remove_tree(path: Any, *, local: Any = None, run_work: Any = None) -> None:
    """Remove a folder and everything in it: a work folder AS the work domain (``rm -rf``), any other by the caller's
    own ``local`` removal (``shutil.rmtree`` by default)."""
    if not work_spelling(path):
        return (local or shutil.rmtree)(path)
    _effect("remove", str(path), ["rm", "-rf", "--", container_path(path)], run_work=run_work)


def copy_file(source: Any, target: Any, *, run_work: Any = None) -> None:
    """``shutil.copy2`` (mode and times kept); between work paths ``cp -p`` AS the work domain."""
    if not (work_spelling(source) or work_spelling(target)):
        shutil.copy2(source, target)
        return
    _effect("copy", str(source), ["cp", "-p", "--", container_path(source), container_path(target)], run_work=run_work)


def remove_empty_dir(path: Any) -> None:
    """``rmdir`` of a work folder AS the work domain: an ``OSError`` when it still holds anything, as ``rmdir``."""
    _effect("remove", str(path), ["rmdir", "--", container_path(path)])


def make_dir(path: Any, *, mode: Optional[int] = None) -> None:
    """One new work folder AS the work domain; optional exact mode applies only on creation.

    ``mkdir`` without ``-p``: an existing entry is an ``OSError``; no existing directory is chmodded."""
    _effect("make", str(path), ["mkdir", *(["-m", format(mode & 0o7777, "o")] if mode is not None else []),
                              "--", container_path(path)])


def make_dirs(path: Any, *, mode: Optional[int] = None, run_work: Any = None) -> None:
    """``Path.mkdir(parents=True, exist_ok=True)``; work uses ``mkdir -p`` there, with mode only for a new leaf."""
    if not work_spelling(path):
        return pathlib.Path(path).mkdir(mode=mode if mode is not None else 0o777, parents=True, exist_ok=True)
    _effect("make", str(path), ["mkdir", "-p", *(["-m", format(mode & 0o7777, "o")] if mode is not None else []),
                              "--", container_path(path)], run_work=run_work)


def private_dir(beside: Any, prefix: str, *, run_work: Any = None) -> pathlib.Path:
    """A fresh private folder in ``beside``'s domain (``discard`` removes it): under the staging root's ``tmp``, made
    AS the work domain, for a work path; else ``tempfile.mkdtemp(prefix=prefix)`` as before."""
    if not work_spelling(beside):
        return pathlib.Path(tempfile.mkdtemp(prefix=prefix))
    folder = pathlib.Path(staging_path("tmp", f"{prefix}{uuid.uuid4().hex}"))
    try:
        make_dirs(folder, run_work=run_work)
    except Exception as exc:
        log.warning("Work-domain temporary directory %s was not confirmed created (%s)", folder, type(exc).__name__)
        raise
    return folder


def discard(folder: Any, *, run_work: Any = None) -> None:
    """Best-effort removal of a private folder: ``shutil.rmtree(ignore_errors=True)``, or AS the work domain."""
    with contextlib.suppress(Exception):
        remove_tree(folder, local=lambda path: shutil.rmtree(path, ignore_errors=True), run_work=run_work)


def rename(source: Any, target: Any) -> None:
    _effect("rename", str(source), ["mv", "-f", "--", container_path(source), container_path(target)])


def read_in_work(path: Any, *, limit: Optional[int] = None, timeout_sec: float = _READ_TIMEOUT_SEC) -> bytes:
    """A work file's bytes as the work domain reads it (its links followed in the container)."""
    return _read_in_work(str(path), container_path(path), limit, timeout_sec)


def read_at_work_address(address: str, *, limit: int, timeout_sec: float = _READ_TIMEOUT_SEC) -> bytes:
    """Bounded executor read of an exact mapped POSIX address already named by the work."""
    from ouroboros.workspace_executor_paths import map_backend_path_lexical

    domain = _domain()
    if domain is None or "\0" in address or posixpath.normpath(address) != address:
        raise WorkDomainRefused(f"{address!r} is not an exact mapped work address")
    # Validate coverage without choosing a different mount for the resulting host spelling.
    map_backend_path_lexical(domain.executor, address, posix_names=True)
    return _read_in_work(address, address, limit, timeout_sec)


def _read_in_work(path: str, target: str, limit: Optional[int], timeout_sec: float) -> bytes:
    argv = ["head", "-c", str(int(limit)), "--", target] if limit is not None else ["cat", "--", target]
    result = work_runner(run_in_work)(argv, env={"LC_ALL": "C", "QUOTING_STYLE": "literal"}, timeout_sec=timeout_sec)
    _confirmed(result, f"read of {path}")
    if result.returncode != 0:
        # Do not turn launcher errors or diagnostics for another operand into ENOENT.
        name = os.fsencode(target)
        names = [name, b"'" + name + b"'"] if b"'" not in name and b"\\" not in name else [name]
        subjects = [argv[0].encode("ascii") + b": " + field for field in names]
        if argv[0] == "head":
            subjects.extend(b"head: cannot open " + field + b" for reading" for field in names)
        if result.returncode == 1 and not result.stdout and any(
                result.stderr == subject + b": No such file or directory\n" for subject in subjects):
            raise FileNotFoundError(errno.ENOENT, "no such work file", path)
        detail = (result.stderr or b"").decode("utf-8", "replace").rstrip("\n")
        if detail.endswith(": Is a directory"):
            raise IsADirectoryError(errno.EISDIR, "a work folder, not a file", path)
        raise OSError(f"the work domain did not read {path} ({detail[:300] or result.returncode})")
    return result.stdout


def _confined_link(rel: str, link: str) -> bool:
    """Whether a link at ``rel`` naming ``link`` stays inside the folder that holds ``rel``'s tree."""
    joined = posixpath.normpath(posixpath.join(posixpath.dirname(rel), link))
    return bool(link) and not link.startswith("/") and joined != ".." and not joined.startswith("../")


_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIRECTORY = getattr(os, "O_DIRECTORY", 0)


def _received_parent(top: int, parts: Sequence[str], held: Dict[Tuple[str, ...], int]) -> int:
    """The held folder for a received member's parent ``parts``, descended from ``top`` by plain names: a missing
    folder is made there, an existing name opens only as a folder of its own (never through a link, so a received
    link, composed links or a swapped name refuse the intake instead of redirecting a write)."""
    folder = top
    for depth, part in enumerate(parts, 1):
        key = tuple(parts[:depth])
        if key in held:
            folder = held[key]
            continue
        with contextlib.suppress(FileExistsError):
            os.mkdir(part, 0o755, dir_fd=folder)
        try:
            folder = held[key] = os.open(part, os.O_RDONLY | _DIRECTORY | _NOFOLLOW, dir_fd=folder)
        except OSError as exc:
            raise WorkDomainRefused(f"the work domain's export placed a member below {'/'.join(key)!r}, which is not "
                                    "a folder of its own") from exc
    return folder


# --- folders crossing as tar streams --------------------------------------------------------------------------

def import_tree(destination: Any, members: Sequence[Tuple[str, Any, int]]) -> None:
    """Materialize ``(relative path, bytes, a service file, a confined ``Link`` or None for a folder, mode)`` members
    under a work folder AS the work domain: one tar stream, spooled through a service temporary (never held whole), that the container
    unpacks (``tar -x``, no owner, no absolute or parent paths: the service wrote every member from its own bytes or
    files, and a link only where its text stays inside the folder)."""
    target = container_path(destination)
    with tempfile.TemporaryFile() as spool:
        with tarfile.open(fileobj=spool, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for rel, data, mode in members:
                parts = pathlib.PurePosixPath(rel).parts
                if not parts or rel.startswith("/") or ".." in parts:
                    raise WorkDomainRefused(f"{rel!r} is not a relative member path; nothing was sent")
                info = tarfile.TarInfo(rel)
                info.mode = (mode & 0o777) or 0o644
                if data is None:  # a folder of its own (an empty one, which no file member would make)
                    info.type, info.mode = tarfile.DIRTYPE, (mode & 0o777) or 0o755
                    archive.addfile(info)
                    continue
                if isinstance(data, Link):
                    if not _confined_link(rel, str(data)):
                        raise WorkDomainRefused(f"{rel!r} links outside its folder; nothing was sent")
                    info.type, info.linkname, info.mode = tarfile.SYMTYPE, str(data), 0o777
                    archive.addfile(info)
                    continue
                if isinstance(data, (bytes, bytearray)):
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
                    continue
                if work_spelling(data):  # only the service's own files are sent; a work file is never opened here
                    raise WorkDomainRefused(f"{data} is a work path; nothing was sent")
                with open(data, "rb") as handle:
                    info.size = os.fstat(handle.fileno()).st_size
                    archive.addfile(info, handle)
        spool.seek(0)
        script = 'mkdir -p -- "$1" && tar -x -o -f - -C "$1"'
        _effect("unpack into", str(destination), ["sh", "-c", script, "sh", target], data=spool,
                timeout_sec=_WRITE_TIMEOUT_SEC * 5)


def export_tree(root: Any, rels: Sequence[str], destination: Any, *, links: bool = False) -> List[Dict[str, Any]]:
    """Receive regular files ``rels`` of a work folder from the work domain (``tar -c`` there, its reads the work
    domain's) into the service folder ``destination``: every member must be one of ``rels`` (relative, no ``..``)
    and a regular file — a hard link to one already received is its bytes again — or, with ``links``, a link whose
    text stays inside the folder (placed as that link, never followed); anything else refuses the whole intake.
    Every member is written by plain names from the destination's held descriptor: no received link (nor composed
    links, nor a name swapped beside the intake) is ever followed by a write, a folder creation or a copy.
    Returns ``[{path, size, sha256}]`` (a link: ``{path, link}``) as received."""
    wanted = [rel for rel in rels if rel]
    for rel in wanted:
        parts = pathlib.PurePosixPath(rel).parts
        if rel.startswith("/") or ".." in parts:
            raise WorkDomainRefused(f"{rel!r} is not a relative member path; nothing was read")
    if not wanted:
        return []
    received, allowed, target, done = [], set(wanted), pathlib.Path(destination), {}
    target.mkdir(parents=True, exist_ok=True)  # the service's own folder, chosen by the caller
    held: Dict[Tuple[str, ...], int] = {}
    top = os.open(target, os.O_RDONLY | _DIRECTORY)
    with contextlib.ExitStack() as cleanup, tempfile.TemporaryFile() as raw:
        cleanup.callback(lambda: [os.close(fd) for fd in [top, *held.values()]])
        # macOS tar would add AppleDouble ``._*`` metadata members (refused as unrequested); others ignore this
        result = work_runner(run_in_work)(["tar", "-c", "-f", "-", "-C", container_path(root), "--", *wanted],
                             env={"COPYFILE_DISABLE": "1"}, stdout=raw, timeout_sec=_READ_TIMEOUT_SEC * 5)
        if result.returncode != 0:
            detail = (result.stderr or b"").decode("utf-8", "replace").strip()[:300]
            raise OSError(f"the work domain did not export {len(wanted)} file(s) from {root} ({detail or result.returncode})")
        raw.seek(0)
        with tarfile.open(fileobj=raw, mode="r|") as archive:
            for info in archive:
                name = info.name.rstrip("/")
                hardlink = info.islnk() and "sha256" in done.get(info.linkname.rstrip("/"), {})  # a regular one only
                symlink = links and info.issym() and _confined_link(name, info.linkname)
                if name not in allowed or name in done or not (info.isreg() or hardlink or symlink):
                    raise WorkDomainRefused(f"the work domain's export held {name!r}, not a requested regular file")
                parts = pathlib.PurePosixPath(name).parts
                if not parts or ".." in parts or name.startswith("/"):
                    raise WorkDomainRefused(f"the work domain's export held {name!r}, not a relative member path")
                folder = _received_parent(top, parts[:-1], held)
                if symlink:
                    os.symlink(info.linkname, parts[-1], dir_fd=folder)
                    done[name] = row = {"path": name, "link": info.linkname}
                    received.append(row)
                    continue
                out_fd = os.open(parts[-1], os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW, 0o644, dir_fd=folder)
                out = cleanup.enter_context(os.fdopen(out_fd, "wb"))
                if hardlink:  # the same bytes under a second name: copied from the member already received
                    first = pathlib.PurePosixPath(info.linkname.rstrip("/")).parts
                    source_fd = os.open(first[-1], os.O_RDONLY | _NOFOLLOW,
                                        dir_fd=_received_parent(top, first[:-1], held))
                    with os.fdopen(source_fd, "rb") as source:
                        shutil.copyfileobj(source, out, 1024 * 1024)
                        os.fchmod(out.fileno(), os.fstat(source.fileno()).st_mode & 0o777)
                    out.close()
                    done[name] = row = {**done[info.linkname.rstrip("/")], "path": name}
                    received.append(row)
                    continue
                digest, size = hashlib.sha256(), 0
                with archive.extractfile(info) as member, out:  # in bounded chunks
                    for chunk in iter(lambda: member.read(1024 * 1024), b""):
                        digest.update(chunk)
                        size += len(chunk)
                        out.write(chunk)
                    os.fchmod(out.fileno(), info.mode & 0o777)  # keep executable bits, never privilege bits
                done[name] = row = {"path": name, "size": size, "sha256": digest.hexdigest()}
                received.append(row)
    missing = allowed - set(done)
    if missing:
        raise OSError(f"the work domain's export lacked {sorted(missing)[:5]}")
    try:
        _confirmed(result, f"export from {root}")
    except WorkDomainUnsettled as exc:
        exc.received = received  # what arrived stands in the destination
        raise
    return received


# --- the service's own reads of work bytes: confined intake ---------------------------------------------------

def _anchor(spelling: Any, *, pinned: bool = False) -> Tuple[str, List[str]]:
    domain = _domain()
    if pinned:
        spelling = str(_project_mapping(pathlib.Path(spelling or ""), domain)[0])
    found = _mapping_of(domain, spelling) if domain is not None else None
    if found is None:
        raise WorkDomainRefused(f"{spelling} is not a work-domain path")
    root, _backend, rest = found
    return root, [part for part in rest.split("/") if part]


@contextlib.contextmanager
def _hold_directory(root: str, parts: List[str], *, pinned: bool = False, search_only: bool = False):
    from ouroboros.confined_files import confined_directory

    if pinned:
        # A caller holding the policy's resolved spelling must refuse a replaced
        # mapping or ancestor, just as it refuses links below the mapping.
        mapped = pathlib.Path(root)
        held = confined_directory(mapped.anchor, [*mapped.parts[1:], *parts],
                                  search_ancestors=True, search_only=search_only)
    else:
        held = confined_directory(root, parts)
    with held as directory:
        yield directory


@contextlib.contextmanager
def _confined_parent(spelling: str) -> Iterator[Tuple[Any, str]]:
    """The held folder of a work path's parent (descended from the mapping's own root by plain names, no link
    followed) and the final name; the root itself has no final name."""
    root, parts = _anchor(spelling)
    if not parts:
        raise IsADirectoryError(errno.EISDIR, "a mapping's root is a folder", spelling)
    with _hold_directory(root, parts[:-1]) as directory:
        yield directory, parts[-1]


def _final_lstat(directory: Any, name: str) -> os.stat_result:
    return os.stat(name, dir_fd=directory.handle, follow_symlinks=False)


def lstat(path: Any, *, pinned: bool = False) -> os.stat_result:
    """A work path's own metadata (``lstat``), its folders descended without following a link; the mapping's own
    root from the descriptor the descent holds for it. Pinned reads use only an exact Project mapping and hold
    its canonical spelling from the filesystem root. Other local paths use ``os.lstat`` as before."""
    spelling = path if pinned else work_spelling(path)
    if not pinned and not spelling:
        return os.lstat(path)
    root, parts = _anchor(spelling, pinned=pinned)
    with _hold_directory(root, parts[:-1], pinned=pinned, search_only=pinned) as directory:
        return _final_lstat(directory, parts[-1]) if parts else os.fstat(directory.handle)


def read_bytes(path: Any, *, limit: Optional[int] = None, strict: bool = False) -> bytes:
    """A file's bytes. Any other path reads as before (``store.read_file_bytes``). A work file is opened through
    the confined descent (regular files only, checked before and after the open). Unless ``strict`` is set, a
    link on its path or a permission only the work domain holds makes it the work domain's own read."""
    spelling = work_spelling(path)
    if not spelling:
        from ouroboros import store

        return store.read_file_bytes(path, limit=limit)
    try:
        with _confined_parent(spelling) as (directory, name):
            info = _final_lstat(directory, name)
            if stat.S_ISLNK(info.st_mode):
                raise OSError(errno.ELOOP, "a link", spelling)
            if stat.S_ISDIR(info.st_mode):
                raise IsADirectoryError(errno.EISDIR, "a work folder, not a file", spelling)
            if not stat.S_ISREG(info.st_mode):
                raise OSError(errno.EINVAL, "not a regular file: the service never opens it", spelling)
            handle, observed = directory.open(name)
            with handle:
                if (observed.st_dev, observed.st_ino) != (info.st_dev, info.st_ino):
                    raise OSError(errno.ELOOP, "replaced while opened", spelling)
                return handle.read() if limit is None else handle.read(limit)
    except OSError as exc:
        if not strict and exc.errno in (errno.ELOOP, errno.EACCES, errno.EPERM, errno.ENOTDIR):
            return read_in_work(spelling, limit=limit)
        raise


def measure(path: Any, sink: Any = None, *, strict: bool = False) -> Dict[str, Any]:
    """``{size, sha256}`` of a work file's bytes, copied into ``sink`` in bounded chunks: from the confined descent
    (regular files only, its identity checked after the open), else, for a link on its path, the work domain's own
    read streamed through a service temporary. ``strict`` (a policy-checked member) never falls back: a link or
    an unreadable folder on its path is the member's ``OSError``, as the service's own member check refuses it."""
    spelling = work_spelling(path)
    if not spelling:
        raise WorkDomainRefused(f"{path} is not a work-domain path")
    digest, size = hashlib.sha256(), 0

    def pour(handle: Any) -> None:
        nonlocal size
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
            if sink is not None:
                sink.write(chunk)

    try:
        with _confined_parent(spelling) as (directory, name):
            info = _final_lstat(directory, name)
            if stat.S_ISLNK(info.st_mode):
                raise OSError(errno.ELOOP, "a link", spelling)
            if not stat.S_ISREG(info.st_mode):
                raise OSError(errno.EINVAL, "not a regular file: the service never opens it", spelling)
            handle, observed = directory.open(name)
            with handle:
                if (observed.st_dev, observed.st_ino) != (info.st_dev, info.st_ino):
                    raise OSError(errno.ELOOP, "replaced while opened", spelling)
                pour(handle)
    except OSError as exc:
        if strict or exc.errno not in (errno.ELOOP, errno.EACCES, errno.EPERM, errno.ENOTDIR) or size:
            raise
        result = None
        spool = tempfile.TemporaryFile()
        poured = False
        try:
            try:
                result = work_runner(run_in_work)(["cat", "--", container_path(spelling)], stdout=spool, timeout_sec=_READ_TIMEOUT_SEC)
                if result.returncode != 0:
                    raise OSError(f"the work domain did not read {path}") from exc
                spool.seek(0)
                pour(spool)
                poured = True
            finally:
                try:
                    spool.close()
                except OSError:
                    if poured:  # close is the first failure; otherwise do not replace the read failure or Stop
                        raise
                    log.debug("The service spool did not close while unwinding a work-domain read", exc_info=True)
        except Exception as failure:
            if result is not None:
                _confirmed(result, f"read of {path}, stopped by {type(failure).__name__}: {failure}")
            raise
        _confirmed(result, f"read of {path}")  # the bytes poured into ``sink`` stand either way
    return {"size": size, "sha256": digest.hexdigest()}


def read_text(path: Any, *, encoding: str = "utf-8", errors: str = "strict") -> str:
    """``Path.read_text`` for any other path; a work file's ``read_bytes`` decoded with the same universal newlines."""
    if not work_spelling(path):
        return pathlib.Path(path).read_text(encoding=encoding, errors=errors)
    return read_bytes(path).decode(encoding, errors).replace("\r\n", "\n").replace("\r", "\n")


def is_wal_index(path: Any) -> bool:
    """``store.is_wal_index``: a work entry is asked through its held parent (the store's own ``dir_fd`` rule:
    nothing there is followed), any other path as before."""
    from ouroboros.store import is_wal_index as rule

    spelling = work_spelling(path)
    if not spelling:
        return rule(path)
    try:
        with _confined_parent(spelling) as (directory, name):
            return rule(name, dir_fd=directory.handle)
    except OSError:
        return False


def exists(path: Any, *, run_work: Any = None) -> bool:
    """Whether a path exists (a link counts as itself). A work path is asked through the confined descent, a link
    on its path being the work domain's to answer."""
    spelling = work_spelling(path)
    if not spelling:
        return pathlib.Path(path).exists()
    try:
        lstat(spelling)
        return True
    except FileNotFoundError:
        return False
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EACCES):
            answer = (run_work or work_runner(run_in_work))(["test", "-e", container_path(spelling)], timeout_sec=_READ_TIMEOUT_SEC)
            return _confirmed(answer, f"look at {path}").returncode == 0
        raise


def present(path: Any) -> Optional[bool]:
    """Whether a path exists by one ``lstat`` of its own (a link counts as itself; a work path through the confined
    descent, never a work-domain command): None when it cannot be read now, which is never taken for absence."""
    try:
        lstat(path)
        return True
    except FileNotFoundError:
        return False
    except (OSError, ValueError):  # unreadable now, or a mapping refused: unknown
        return None


def is_file(path: Any, *, run_work: Any = None) -> bool:
    """``Path.is_file``; a work path by its own metadata (``kind``: a link there is not followed)."""
    return kind(path, run_work=run_work) == "file" if work_spelling(path) else pathlib.Path(path).is_file()


def is_dir(path: Any) -> bool:
    """``Path.is_dir``; a work path by its own metadata (``kind``: a link there is not followed)."""
    return kind(path) == "dir" if work_spelling(path) else pathlib.Path(path).is_dir()


def lexists(path: Any, *, run_work: Any = None) -> bool:
    """``os.path.lexists``; a work path through the confined descent (``exists``: a link counts as itself)."""
    return exists(path, run_work=run_work) if work_spelling(path) else os.path.lexists(path)


def readlink(path: Any) -> str:
    """A link's own text (``os.readlink``), a work link read from its held parent."""
    spelling = work_spelling(path)
    if not spelling:
        return os.readlink(path)
    with _confined_parent(spelling) as (directory, name):
        return os.readlink(name, dir_fd=directory.handle)


def kind(path: Any, *, run_work: Any = None) -> str:
    """``file``, ``dir``, ``link``, ``other`` or ``missing``, from a path's own metadata (never followed). A link
    on a work path's way (a folder made a link) makes it the work domain's own answer, resolved in its container."""
    try:
        mode = lstat(path).st_mode
    except FileNotFoundError:
        return "missing"
    except OSError as exc:
        spelling = work_spelling(path)
        if not spelling or exc.errno not in (errno.ELOOP, errno.ENOTDIR, errno.EACCES, errno.EPERM):
            raise
        script = ('if [ -L "$1" ]; then echo link; elif [ -d "$1" ]; then echo dir; elif [ -f "$1" ]; then echo file; '
                  'elif [ -e "$1" ]; then echo other; else echo missing; fi')
        observed = (run_work or work_runner(run_in_work))(["sh", "-c", script, "sh", container_path(spelling)], timeout_sec=_READ_TIMEOUT_SEC)
        result = _confirmed(observed, f"look at {path}")
        answer = (result.stdout or b"").decode("utf-8", "replace").strip()
        if result.returncode != 0 or answer not in ("link", "dir", "file", "other", "missing"):
            raise OSError(f"the work domain did not report the kind of {path}") from exc
        return answer
    if stat.S_ISLNK(mode):
        return "link"
    return "dir" if stat.S_ISDIR(mode) else "file" if stat.S_ISREG(mode) else "other"


def probe_directory(path: Any, *, pinned: bool = False) -> None:
    """Check that a work directory can be listed and searched without enumerating its entries."""
    spelling = path if pinned else work_spelling(path)
    if not pinned and not spelling:
        raise WorkDomainRefused(f"{path} is not a work-domain path")
    root, parts = _anchor(spelling, pinned=pinned)
    with _hold_directory(root, parts, pinned=pinned) as directory:
        os.stat(".", dir_fd=directory.handle)


def entries(path: Any, *, pinned: bool = False, skip_missing_children: bool = False) -> List[Tuple[str, str]]:
    """List sorted entries from the held directory without following links.
    The picker may skip children that vanish after enumeration."""
    spelling = path if pinned else work_spelling(path)
    if not pinned and not spelling:
        raise WorkDomainRefused(f"{path} is not a work-domain path")
    root, parts = _anchor(spelling, pinned=pinned)
    listed: List[Tuple[str, str]] = []
    with _hold_directory(root, parts, pinned=pinned) as directory:
        for name in sorted(os.listdir(directory.handle)):
            try:
                mode = _final_lstat(directory, name).st_mode
            except FileNotFoundError:
                if skip_missing_children:
                    continue
                raise
            listed.append((name, "link" if stat.S_ISLNK(mode) else "dir" if stat.S_ISDIR(mode)
                           else "file" if stat.S_ISREG(mode) else "other"))
    return listed


def _descend(path: Any, strict: bool, onerror: Any) -> Iterator[Tuple[str, List[Tuple[str, str]], List[str]]]:
    spelling = work_spelling(path)
    if not spelling:
        raise WorkDomainRefused(f"{path} is not a work-domain path")
    pending = [spelling]
    while pending:
        folder = pending.pop(0)
        try:
            listed = entries(folder)
        except OSError as exc:
            exc.filename = exc.filename or folder
            if onerror is not None:
                onerror(exc)
            if strict:
                raise
            continue
        dirs = [name for name, what in listed if what == "dir"]
        yield folder, listed, dirs
        pending[0:0] = [posixpath.join(folder, name) for name in dirs]  # what the caller left of ``dirs``


def walk(path: Any, *, strict: bool = False, onerror: Any = None) -> Iterator[Tuple[str, List[str], List[str]]]:
    """``os.walk`` over a work folder by held descriptors: ``(folder, dirs, files)`` with service spellings, a
    caller pruning ``dirs`` in place as with ``os.walk``; links and special files are neither descended nor listed.
    A folder that cannot be listed goes to ``onerror`` (as ``os.walk``'s, its ``filename`` the folder), then is
    skipped, or raises with ``strict``: never read as an empty folder."""
    for folder, listed, dirs in _descend(path, strict, onerror):
        yield folder, dirs, [name for name, what in listed if what == "file"]


def walk_entries(path: Any, *, strict: bool = False, onerror: Any = None) -> Iterator[Tuple[str, List[Tuple[str, str]]]]:
    """``(folder, [(name, kind)])`` for every folder under a work folder (``walk``'s descent): links and special
    files named with their kind, never descended; an unlistable folder goes to ``onerror``, raising with ``strict``."""
    for folder, listed, _dirs in _descend(path, strict, onerror):
        yield folder, listed
