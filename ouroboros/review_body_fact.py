"""The body predicate: is a repository root Ouroboros's own body?

One structural fact decides which checklist layer a change review runs
(:func:`layer_for`): the universal core for any code Ouroboros works on, the
core plus the Ouroboros body layer when the subject IS the installed body —
the system repository, or a candidate whose upstream is this install's
configured update source or the install's own fork (owner clarification
2026-10-07). The fact is read only from git, the install manifest and, in an
installed package, its installer's record; no directory, branch or remote NAME
is matched by pattern (BIBLE P5). Where git
cannot answer, the fact is ``unknown`` and the review runs the core with the
fact recorded loudly; the mind may raise ``unknown`` to the body with
``treat_as_body=True`` (the raise is recorded), and nothing lowers a
recognized body.

Recognition order, and the ``how`` each step records:

1. ``dir`` — the root is the system repository or a path inside it.
2. ``git_common_dir`` — the root shares the common git dir of the system
   repository (a worktree or nested copy of the body, ``workspace_copies``) or
   of the local repository an installed package's installer recorded.
3. ``remote_chain`` — a remote's fetch URL is a local path that reaches the
   body, followed recursively up to :data:`REMOTE_CHAIN_DEPTH` hops.
4. ``managed_remote`` — a fetch URL equals the install manifest's
   ``managed_remote_url`` (or, for an older/source install without that
   manifest, the maintained ``managed`` remote; for an installed package, the
   Git address its installer recorded): the configured update source
   (official repository, fork or mirror) IS this install's body. A recorded
   local folder is compared with the root itself before its remotes are read,
   so a clone that fetches from it reaches the body by step 3.
5. ``install_fork`` — a fetch URL equals the installed repository's ``origin``.
6. ``copy_origin`` — the task-owned copy registry binds the root to a source
   (``workspace_copies.admitted_copy_metadata``), consulted when git gave no
   answer.

A remote URL that reaches none of these makes the root ``false`` (a foreign
project). A git repository with no remote and no copy binding, a tree that is
not a git repository, and a git failure or timeout are ``unknown``. The
branch never takes part: it is a fact of the record, not of the body.
"""

from __future__ import annotations

import contextlib
import os
import posixpath
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple
from urllib.parse import unquote, urlsplit

from ouroboros import work_domain
from ouroboros.git_observation import git_output_line, host_git_env
from ouroboros.launch_roots import packaged_body, packaged_source
from ouroboros.repo_remotes import follow_former_official_home, remote_fetch_urls
from ouroboros.workspace_admission import package_git_env
from ouroboros.workspace_copies import admitted_copy_metadata, same_directory, source_is_system_repo

BODY_TRUE = "true"
BODY_FALSE = "false"
BODY_UNKNOWN = "unknown"
BODY_FACT_VALUES = (BODY_TRUE, BODY_FALSE, BODY_UNKNOWN)
HOW_VALUES = ("dir", "git_common_dir", "remote_chain", "managed_remote",
              "install_fork", "copy_origin", "unknown")
CORE_LAYER = "core"
BODY_LAYER = "body"
CHECKLIST_LAYERS = (CORE_LAYER, BODY_LAYER)

# How many local-path remotes may be followed in a row before the chain is
# declared exhausted (root → its remote → that remote's remote → ...).
REMOTE_CHAIN_DEPTH = 3
GIT_TIMEOUT_SEC = 10


@dataclass(frozen=True)
class BodyFact:
    """``body`` ∈ :data:`BODY_FACT_VALUES`; ``how`` ∈ :data:`HOW_VALUES`;
    ``detail`` is the human-readable evidence for the durable record."""

    body: str
    how: str
    detail: str = ""


def layer_for(fact: BodyFact) -> str:
    """The checklist layer this fact selects: the body layer only for a
    recognized (or explicitly raised) body, the universal core otherwise."""
    return BODY_LAYER if fact.body == BODY_TRUE else CORE_LAYER


class _GitUnavailable(Exception):
    """git could not answer at all: missing binary, timeout, unreadable root."""


@dataclass(frozen=True)
class _BodyIdentity:
    system: Path
    managed_url: str
    origin_url: str
    data_dir: Any
    source: Optional[Path] = None  # the local repository an installed package's installer recorded


def _git(root: Path, *args: str, service_probe: bool = False) -> Optional[str]:
    """Read Git in the repository's own domain; ``None`` on a non-zero reply."""
    try:
        run, env = work_domain.run, host_git_env()
        if service_probe:
            run, env = subprocess.run, package_git_env(root, env)
        proc = run(["git", *args], cwd=str(root), capture_output=True, timeout=GIT_TIMEOUT_SEC, env=env)
        if args[-2:] == ("rev-parse", "--git-common-dir") and not proc.returncode:
            return git_output_line(proc.stdout)  # preserve even non-UTF-8 names when comparing directories
        if args[:2] == ("ls-remote", "--get-url") and not proc.returncode:
            # The fetch-URL reader strips presentation line endings. An address that cannot
            # round-trip that reader must stay unknown rather than name another repository.
            url = git_output_line(proc.stdout)
            if any(char in url for char in "\r\n\0") or any("\udc80" <= char <= "\udcff" for char in url):
                raise _GitUnavailable(f"Git could not give an exact remote address in {root}")
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise _GitUnavailable(f"git {args[0]} in {root}: {type(exc).__name__}: {exc}") from exc
    return None if proc.returncode else proc.stdout.decode("utf-8", "replace")


def _is_local_path(url: str) -> bool:
    """A fetch URL that names a directory rather than a host."""
    text = str(url or "").strip().replace("\\", "/")
    if not text:
        return False
    if text.startswith("file://"):
        return True
    if "://" in text:
        return False
    head = text.split("/", 1)[0]
    drive = len(head) == 2 and head[1] == ":" and head[0].isalpha()
    return ":" not in head or drive  # ``user@host:path`` is scp-like, not local


def _file_url_path(url: str, *, windows: bool) -> str:
    """The path in a ``file://`` address as Git reads it: percent-decoded, and without the authority, which only
    Windows reads, as a server's name. A ValueError: the address names no path that a record can hold."""
    host, slash, rest = unquote(url[len("file://"):], errors="strict").partition("/")
    if not slash:
        raise ValueError("a file address without a path")
    host = host.rsplit("@", 1)[-1]  # never the user info, it may hold a token
    host = "" if host.lower() == "localhost" else host
    if windows and re.match(r"[A-Za-z]:(/|$)", host or rest):
        return f"{host}/{rest}" if host else rest
    return f"//{host}/{rest}" if windows and host else f"/{rest}"


def _local_path(url: str, base: Path) -> Path:
    text, work = url, work_domain.is_work(base)
    if text.startswith("file://"):
        text = _file_url_path(text, windows=os.name == "nt" and not work)
    if work:
        # Relative fetch paths start at the container's checkout. A link followed by
        # '..' cannot be normalized safely without opening it in that domain.
        parts = [part for part in text.split("/") if part not in ("", ".")]
        first_name = 0 if text.startswith("/") else next(
            (index for index, part in enumerate(parts) if part != ".."), len(parts))
        if ".." in parts[first_name:]:
            raise ValueError("remote address contains an ambiguous parent segment")
        address = posixpath.normpath(posixpath.join(work_domain.container_path(base), text))
        return work_domain.mapped_host_path(address)
    path = Path(text).expanduser()
    return work_domain.settle(path if path.is_absolute() else base / path)


def normalize_remote_url(url: str) -> str:
    """One spelling for one remote: scheme and user info dropped, host
    lower-cased, ``.git`` and trailing slashes removed, so
    ``git@host:owner/repo.git``, ``ssh://git@host/owner/repo`` and
    ``https://host/owner/repo.git/`` are the same remote. A local path is
    returned as given (it is followed, never compared as a URL)."""
    text = str(url or "").strip()
    if not text:
        return ""
    if "://" in text:
        parts = urlsplit(text)
        host = (parts.hostname or "").lower()
        if parts.port:
            host = f"{host}:{parts.port}"
        path = parts.path
    else:
        head, sep, rest = text.partition(":")
        if sep and "/" not in head and not (len(head) == 1 and head.isalpha()):
            host, path = head.rsplit("@", 1)[-1].lower(), "/" + rest
        else:
            host, path = "", text
    path = path.rstrip("/")
    if path.endswith(".git"):
        path = path[:-4].rstrip("/")
    return f"{host}{path}" if host else path


def _remotes(root: Path) -> List[Tuple[str, str]]:
    """``(name, fetch URL)`` for every remote of ``root``; a git failure raises :class:`_GitUnavailable`."""
    return remote_fetch_urls(lambda *args: _git(root, *args))


def repository_root(path: Any, *, probe_cache: Optional[dict] = None) -> Optional[Path]:
    """Return Git's authoritative repository root containing ``path``.

    ``path`` may name a not-yet-created file; Git is probed from its nearest
    existing parent.  A failed probe is deliberately ``None`` rather than a
    foreign verdict. A caller may reuse probes within one classification only.
    """
    try:
        candidate = Path(path).expanduser().resolve(strict=False)
        probe = candidate if candidate.is_dir() else candidate.parent
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
    except (OSError, RuntimeError, ValueError):  # a name the filesystem refuses (over-long, NUL) is a failed probe
        return None
    if probe_cache is not None and probe in probe_cache:
        return probe_cache[probe]
    try:
        # The plan locator names service files; do not interpret an executor address as a service path.
        top = None if packaged_body(probe) else _git(probe, "rev-parse", "--show-toplevel", service_probe=True)
    except _GitUnavailable:
        top = None
    try:
        result = Path(top.strip()).resolve(strict=False) if top and top.strip() else None
    except (OSError, RuntimeError, ValueError):
        result = None
    if probe_cache is not None:
        probe_cache[probe] = result
    return result


def _inside(root: Path, system: Path) -> bool:
    return same_directory(root, system) or any(same_directory(parent, system) for parent in root.parents)


def _is_source(path: Path, source: Path) -> bool:
    """A work path is compared as spelled: the service never resolves it as its own."""
    work = work_domain.is_work(path) or work_domain.is_work(source)
    return path == source or not work and same_directory(path, source)


def _shares_source(root: Path, common: str, source: Path) -> bool:
    """A linked source names its Git directory in a file. Ask about that file alone, never the enclosing repo."""
    kept = _local_path(common, root)
    if _is_source(kept, source / ".git") or _is_source(kept, source):  # ordinary or bare repository
        return True
    if work_domain.is_work(root) != work_domain.is_work(source) or not work_domain.is_file(source / ".git"):
        return False
    own = _git(source, "--git-dir=.git", "rev-parse", "--git-common-dir")
    return bool(own) and _is_source(kept, _local_path(own, source))


def _copy_origin(root: Path, body: _BodyIdentity) -> Optional[BodyFact]:
    for candidate in dict.fromkeys((str(root), str(work_domain.settle(root)))):
        try:
            meta = admitted_copy_metadata(candidate, body.data_dir)
        except (ValueError, OSError, TypeError, KeyError):
            continue
        source = str(meta.get("source_root") or "")
        if meta.get("source_is_system_repo") is not False:
            return BodyFact(BODY_TRUE, "copy_origin",
                            f"task-owned copy of the body (registry binding; source {source or 'system repository'})")
        return BodyFact(BODY_FALSE, "copy_origin",
                        f"task-owned copy of a foreign source {source} (registry binding)")
    return None


def _git_fact(root: Path, body: _BodyIdentity, depth: int, seen: set) -> BodyFact:
    """Steps 1-5: the fact git alone establishes for ``root``."""
    mapped = work_domain.is_work(root)
    if not mapped and _inside(root, body.system):  # inside the body whether or not the path exists yet
        return BodyFact(BODY_TRUE, "dir", f"{root} is the system repository {body.system} or lies inside it")
    if body.source and _is_source(root, body.source):
        return BodyFact(BODY_TRUE, "managed_remote", f"{root} is the repository this package was installed from")
    if not mapped and not root.is_dir():
        return BodyFact(BODY_UNKNOWN, "unknown", f"{root} is not a directory")
    try:
        common = _git(root, "rev-parse", "--git-common-dir")
        if common is None:
            return BodyFact(BODY_UNKNOWN, "unknown", f"{root} is not a git repository")
        if body.source:
            with contextlib.suppress(OSError, RuntimeError, ValueError):  # an answer not bound here decides nothing
                if _shares_source(root, common, body.source):
                    return BodyFact(BODY_TRUE, "git_common_dir",
                                    f"{root} shares the Git directory of the repository this package was installed from")
        if source_is_system_repo(root, body.system):
            return BodyFact(BODY_TRUE, "git_common_dir",
                            f"{root} shares the system repository's common git dir")
        remotes = _remotes(root)
    except (_GitUnavailable, OSError, ValueError) as exc:
        return BodyFact(BODY_UNKNOWN, "unknown", str(exc))

    foreign: List[str] = []
    undecided: List[str] = []
    for name, url in remotes:
        if _is_local_path(url):
            try:
                target = _local_path(url, root)
            except (OSError, RuntimeError, ValueError):
                undecided.append(f"remote {name} could not be bound to a directory in its domain")
                continue
            key = str(target)
            if depth + 1 > REMOTE_CHAIN_DEPTH:
                undecided.append(f"remote {name} → {target}: chain depth {REMOTE_CHAIN_DEPTH} exhausted")
                continue
            if key in seen:
                undecided.append(f"remote {name} → {target}: already followed")
                continue
            seen.add(key)
            sub = _recognize(target, body, depth + 1, seen)
            if sub.body == BODY_TRUE:
                return BodyFact(BODY_TRUE, "remote_chain", f"remote {name} → {target}: {sub.how} ({sub.detail})")
            (foreign if sub.body == BODY_FALSE else undecided).append(
                f"remote {name} → {target}: {sub.body} ({sub.detail})")
            continue
        normalized = normalize_remote_url(url)
        shown = re.sub(r"(?<=://)[^/]*@", "", url)  # the durable record keeps no user info: it may hold a token
        # Only the managed source follows a former official home; the install's origin keeps its own URL.
        mapped = normalize_remote_url(follow_former_official_home(url))
        if mapped and mapped == body.managed_url:
            return BodyFact(BODY_TRUE, "managed_remote",
                            f"remote {name} {shown} is the install's configured update source")
        if normalized and normalized == body.origin_url:
            return BodyFact(BODY_TRUE, "install_fork",
                            f"remote {name} {shown} is the installed repository's origin")
        foreign.append(f"remote {name} {shown}: reaches neither the managed remote nor the install's origin")
    if foreign:
        return BodyFact(BODY_FALSE, "remote_chain", "; ".join(foreign + undecided))
    return BodyFact(BODY_UNKNOWN, "unknown",
                    "; ".join(undecided) if undecided else f"{root} has no remote")


def _recognize(root: Path, body: _BodyIdentity, depth: int, seen: set) -> BodyFact:
    if work_domain.is_work(root):
        try:
            work_domain.probe_directory(root, pinned=True)
        except (OSError, ValueError) as exc:
            return BodyFact(BODY_UNKNOWN, "unknown", f"could not bind {root} in the work domain: {exc}")
    fact = _git_fact(root, body, depth, seen)
    if fact.body != BODY_UNKNOWN:
        return fact
    copy = _copy_origin(root, body)
    if copy is not None:
        return copy
    return BodyFact(BODY_UNKNOWN, "unknown", f"{fact.detail}; no copy origin")


def body_fact(root: Any, *, system_repo: Any, manifest: Optional[dict] = None,
              data_dir: Any = None, treat_as_body: bool = False) -> BodyFact:
    """Is ``root`` Ouroboros's body? See the module docstring for the order.

    ``manifest`` is the install's managed-repo manifest
    (``launcher_bootstrap.load_repo_manifest``; read from ``system_repo`` when
    ``None``); an install without ``managed_remote_url`` is still the body by
    directory and by common git dir. ``data_dir`` addresses the copy registry.
    ``treat_as_body=True`` raises an ``unknown`` fact to ``true`` — ``how``
    keeps the original value and ``detail`` records the raise — and changes
    nothing for a recognized body or a recognized foreign root (the caller
    records that its argument was not needed or was ignored)."""
    system = Path(system_repo).expanduser().resolve()
    if manifest is None:
        from ouroboros.launcher_bootstrap import load_repo_manifest

        try:
            manifest = load_repo_manifest(system)
        except Exception:  # noqa: BLE001 — an unreadable manifest is "no configured source", not a crash
            manifest = {}
    try:
        origin = _git(system, "remote", "get-url", "origin") or ""
    except _GitUnavailable:
        origin = ""
    # Source installs and older bundles can have the maintained update remote
    # but no persisted manifest.  The remote is the same configured source the
    # updater uses; only use it as a fallback when the manifest says nothing.
    # A package has no repository to ask: its installer's record names its source.
    managed, source = str((manifest or {}).get("managed_remote_url") or "").strip(), None
    if not managed and packaged_body(system):
        managed = packaged_source(system)[0]
        if managed.startswith("file://"):  # a folder here: found as a remote's is, never compared as a URL
            with contextlib.suppress(OSError, RuntimeError, ValueError):
                source = _local_path(managed, system)
            managed = ""
    elif not managed:
        managed_name = str((manifest or {}).get("managed_remote_name") or "managed").strip() or "managed"
        try:
            managed = _git(system, "remote", "get-url", managed_name) or ""
        except _GitUnavailable:
            managed = ""
    try:  # a former official home resolves like the updater resolves it (owner 2026-10-11 №3=A)
        managed_url = normalize_remote_url(follow_former_official_home(managed))
    except ValueError:  # an address that does not parse names no source
        managed_url = ""
    identity = _BodyIdentity(
        system=system,
        managed_url=managed_url,
        origin_url=normalize_remote_url(origin.strip()),
        data_dir=data_dir,
        source=source,
    )
    start = work_domain.settle(Path(root).expanduser())
    fact = _recognize(start, identity, 0, {str(start)})
    if treat_as_body and fact.body == BODY_UNKNOWN:
        return BodyFact(BODY_TRUE, fact.how, f"{fact.detail}; raised to body by treat_as_body")
    return fact
