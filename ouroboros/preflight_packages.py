"""The gate's copy of the installed distributions the runtime lock names, read as data before any process reads it.

A packaged interpreter reads, after its standard library and ahead of its sealed bundle, the user site Update and the
launcher installed for it with ``--user`` in its minor's folder under ``<data root>/state/python-userbase``
(docs/PERSISTENCE.md). A gate run tests one profile: the bundle and, as its processes' user site, a copy of the
distributions of that folder which the runtime lock pins for this interpreter, as they are installed when the run
starts. The lock is the one committed where the change is measured from, never the candidate's own edit of it: before
the dependency sync of an assisted merge that is the earlier, installed set, and ``target`` in the run's record names
what the assembled candidate's own lock pins otherwise, which a later sync installs and this run did not test.

The lock's names only select. A distribution is copied whole, in the version installed, as the plain files its RECORD
names inside the folder (a map; neither it nor the name says where the bytes came from). All else stays out, stands in
``excluded`` with the reason and stops no run: what the lock does not pin, a distribution installed twice or reached
through a link, editable or incomplete distributions, and files no RECORD names. So does, whole, one with startup code: a ``.pth``
line ``site`` would run or that leaves the copy, a module Python imports at startup (its customize modules, and what the
bundle's own startup imports, which the user site, read first, would replace). The only startup code copied is a
released declaration (``_RELEASED``): that ``.pth`` and the module it imports are the bytes one fixed release published,
and the copy holds no other spelling of that module or of the folders it imports; it vouches for those two files alone.
Nothing here imports or runs a package; a ``.pth`` is read as ``site`` reads it, only as ASCII with the line ends
every supported Python splits alike, and judged by what the copy holds, then judged again on the copy itself, where
each copied distribution's METADATA and RECORD must name the version and files it was chosen by.

The copy is verified once and its base (``<temp root>/managed-packages``) kept in the gate's own memory (``prepare`` ..
``forget``), never read back from a place a test can write: the plugin check, the Node lane, the warm, the passes and
both receipt readings start with that one ``PYTHONUSERBASE``, and their children keep it whatever ``PYTHONPATH`` they
set. A process that itself reads a gate's copy hands it on (``test_environment.active_managed_user_base``): a pytest
session to its children, a nested gate to its plugin check and passes. ``-I``, ``-s``, ``-S``, an ordinary venv, an
``isolated_environment`` and a session no gate started read none; a ``--system-site-packages`` venv reads it.
``identity`` (the lock's blob and a digest of the copied bytes) binds the process-held proof and the durable receipt,
each accepted only once the installed files are read again. Copy and installed files are read again wherever a green
would be accepted (after passes that all passed, before a reuse counts): if those bytes changed, appeared or
disappeared since the run read them, that green becomes a block without a verdict (``drift``,
``PREFLIGHT_MANAGED_PACKAGES``). A red keeps its own diagnosis and proves nothing. A run that could not read its lock
(only a lock Git shows absent selects nothing) or read or copy the files it selected is blocked before any pass; a
distribution whose inventory cannot be read is excluded instead, and what is excluded may change.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import pathlib
import re
import stat
import subprocess
import sys
import time
from typing import NamedTuple, Optional

from ouroboros.preflight_diagnosis import _diagnosis
from ouroboros.test_environment import MANAGED_PACKAGES as DIRECTORY  # beneath the gate's temp root: the copy's base
from ouroboros.test_environment import active_managed_user_base
from ouroboros.test_evidence import write_record

LOCK = "requirements-runtime.lock"
WORKLOAD = "managed_packages"  # the workload element that binds a run's packages
_verified: dict[pathlib.Path, str] = {}  # this process's open gate runs: temp root -> the copy's user base
_selected: dict[pathlib.Path, tuple] = {}  # temp root -> (the pins it selected by, its interpreter's markers)
_STARTUP_NAMES = frozenset({"sitecustomize", "usercustomize"})  # imported by Python itself at startup
_IMPORTABLE = (".py", ".pyw", ".pyc", ".pyd", ".so")
_LAYOUT_SOURCE = (  # of the selected interpreter, with no environment, user site or bytecode write: its own startup
    "import sys; imported = sorted({name.partition('.')[0] for name in sys.modules} - {'__main__'}"  # not a path's
    " - set(sys.stdlib_module_names) - set(sys.builtin_module_names)); import json, os, platform, site; "
    "site.USER_BASE, site.USER_SITE = sys.argv[1], None; v = sys.implementation.version; "  # every marker value
    "print(json.dumps([site.getusersitepackages(), imported, {"  # packaging.markers.default_environment reads
    "'implementation_name': sys.implementation.name, 'implementation_version': '%d.%d.%d' % tuple(v[:3]) + ("
    "'' if v.releaselevel == 'final' else v.releaselevel[0] + str(v.serial)), 'os_name': os.name, "
    "'platform_machine': platform.machine(), 'platform_release': platform.release(), "
    "'platform_system': platform.system(), 'platform_version': platform.version(), "
    "'python_full_version': platform.python_version(), "
    "'platform_python_implementation': platform.python_implementation(), "
    "'python_version': '.'.join(platform.python_version_tuple()[:2]), 'sys_platform': sys.platform}]))")
_SEPARATORS = re.compile(rb"[\x0b\x0c\x1c\x1d\x1e]")  # lines str.splitlines ends (site, 3.13+) and io does not
_NO_PLAIN_NAME = re.compile(r"[\\:\0]" if os.name == "nt" else r"\0")
# Released startup declarations, by .pth sha256: (distribution, version, .pth basename, imported module,
# that module's source sha256, names it imports as plain folders). Read from the archives uv.lock pins
# (pywin32 312: its cp310 and cp312 win_amd64 wheels carry the same two files), never run; a test ties the row to the
# lock, so another release of it is left out until its own files are read.
_RELEASED = {
    "e7cd73df98b91c407dfd96d1f4dd18b7f9a60f29902b92cf5ece79b6eb637b81": (
        "pywin32", "312", "pywin32.pth", "pywin32_bootstrap",
        "fd31f27bc85a6b9c974670838b6eefafb32991be4a9f840f96a4f5524df3b3c3",
        ("pywin32_system32",)),
}


class Layer(NamedTuple):
    folder: pathlib.Path  # the interpreter's user site, spelled from the physical data root
    base: pathlib.Path  # the user base it is the site of
    imported: frozenset  # the modules beyond Python's own library its startup imports from its bundle
    environment: dict  # its PEP 508 marker values, every one packaging reads, so none is the host's


class _Unfit(ValueError):
    """What keeps the distributions holding PATH (a file, or a folder) out of the copy."""

    def __init__(self, path: str, why: str) -> None:
        super().__init__(f"{path} {why}")
        self.path = path


def installed_layer(agent_python: str, data_root) -> Optional[Layer]:
    """The selected interpreter's managed packages under DATA_ROOT, None without any. The source is the caller's: the
    ``PYTHONUSERBASE`` the launcher pins for this process must name the folder that physically stands there, and the
    interpreter must be one the managed writers install for with ``--user`` (a lexical venv never is)."""
    from ouroboros.platform_layer import pip_install_target_args

    pinned = os.environ.get("PYTHONUSERBASE", "")
    if data_root is None or pip_install_target_args(agent_python) != ["--user"] or not os.path.isabs(pinned):
        return None
    root = pathlib.Path(data_root).resolve()
    base = root / "state" / "python-userbase"
    if not base.is_dir() or pathlib.Path(pinned).resolve() != base.resolve():
        return None
    named = subprocess.run([agent_python, "-I", "-B", "-c", _LAYOUT_SOURCE, str(base)], cwd=str(root),
                           capture_output=True, text=True, timeout=60)
    name, imported, environment = json.loads(named.stdout) if named.returncode == 0 else ("", [], {})
    folder = pathlib.Path(name)
    if not folder.is_relative_to(base):
        raise RuntimeError(f"{agent_python} did not name its user site under the install's user base")
    return Layer(folder, base, frozenset(imported), environment) if folder.is_dir() else None


def _normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _pins(text: str, environment: dict) -> dict[str, str]:
    """``{normalized name: version}`` the lock TEXT pins with ``==`` for the interpreter of ENVIRONMENT, read by
    ``packaging`` in this process for that interpreter's values; a line it cannot read pins nothing."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    pins = {}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            requirement = Requirement(line)
            [pin] = requirement.specifier
            if pin.operator == "==" and (requirement.marker is None or requirement.marker.evaluate(environment)):
                pins[canonicalize_name(requirement.name)] = pin.version
        except ValueError:  # an invalid line, specifier or marker, a name the environment lacks, not exactly one pin
            continue
    return pins


def _locked(repo, lock: Optional[str], environment: dict) -> tuple[str, dict[str, str]]:
    """``(blob, pins)`` of the runtime lock LOCK names in REPO: ``<commit>:<path>`` (None: HEAD's) or the blob a proof's
    run held. ("", {}) only for a lock known to be absent, and such a run tests the bundle alone: Git read that commit's
    tree and it has no such entry, or LOCK is "", the absence a proof's run recorded, never read again. Raises when Git
    cannot read the commit, its tree or the blob, a held one included: ``prepare`` then blocks, and neither ``drift``
    nor a reuse holds."""
    def git(*args: str) -> str:  # binary pipes, as the runner's own Git reads: no newline translation
        done = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, timeout=30)
        if done.returncode:
            detail = done.stderr.decode("utf-8", "replace").strip() or f"exit {done.returncode}"
            raise RuntimeError(f"Git could not read the runtime lock {lock or 'HEAD:' + LOCK}: {detail}")
        return done.stdout.decode("utf-8", "replace")

    if lock == "":
        return "", {}
    name, named, path = (lock or f"HEAD:{LOCK}").partition(":")  # a held blob, else <commit>:<path>
    if named:
        entry = git("ls-tree", "-z", "--full-tree", name, "--", path)
        if not entry:
            return "", {}
        name = entry.partition("\t")[0].rpartition(" ")[2]
    return name, _pins(git("cat-file", "blob", name), environment)


def tested(workload: tuple) -> str:
    """The ``identity`` a proof's WORKLOAD binds; "" when its run found no managed packages folder."""
    last = workload[-1]
    return last[1] if isinstance(last, tuple) and last[:1] == (WORKLOAD,) else ""


def lock_of(workload: tuple) -> Optional[str]:
    """The lock (``choose``) a proof's run selected by, for asking again whether it still holds."""
    return tested(workload).partition(":")[0] if tested(workload) else None


def _sha256(path):
    content = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            content.update(chunk)
    return content


def _kind(info) -> str:
    """``d`` for a real folder, ``f`` for a regular file, "" for a link or a special file."""
    plain = not getattr(info, "st_reparse_tag", 0)
    return "d" if plain and stat.S_ISDIR(info.st_mode) else "f" if plain and stat.S_ISREG(info.st_mode) else ""


def _parents(path: str):
    while "/" in path:
        path = path.rpartition("/")[0]
        yield path


def _walk(root: pathlib.Path):
    """Every entry below ROOT as ``(its path there, lstat)``, a folder before what it holds. No link is followed; the
    bytecode caches (a run compiles into its own prefix) and what vanishes meanwhile are not there."""
    for directory, subdirs, names in os.walk(root):
        real = []
        for name in sorted({*subdirs, *names} - {"__pycache__"}):
            path = pathlib.Path(directory, name)
            try:
                info = os.lstat(path)
            except FileNotFoundError:
                continue
            yield path.relative_to(root).as_posix(), info
            if _kind(info) == "d":
                real.append(name)
        subdirs[:] = real


def _content(root: pathlib.Path, paths) -> tuple[str, int, int]:
    """``(digest, files, bytes)`` of PATHS below ROOT: each folder's and file's path, a file's bytes and executable bit
    too. The digest of no file is "". ValueError names a link or special file."""
    digest, files, size = hashlib.sha256(), 0, 0
    for relative in sorted(paths):
        info = os.lstat(root / relative)
        digest.update(os.fsencode(relative) + b"\0")
        if _kind(info) == "d":
            digest.update(b"/")
        elif _kind(info) == "f":
            digest.update((b"x" if info.st_mode & 0o111 else b"-") + _sha256(root / relative).digest())
            files, size = files + 1, size + info.st_size
        else:
            raise ValueError(f"{relative} is a link or special file")
    return digest.hexdigest() if files else "", files, size


def _editable_reason(folder: pathlib.Path, entry: str, entries: dict) -> str:
    """Recognize an editable install without treating origin metadata as an attestation."""
    path = f"{entry}/direct_url.json"
    if path not in entries:
        return ""  # Startup declarations are checked independently of origin metadata.
    if _kind(entries[path]) != "f":
        return "its direct_url.json is not a plain file"
    try:
        origin = json.loads((folder / path).read_text(encoding="utf-8"))
        editable = origin.get("dir_info", {}).get("editable", False)
        if not isinstance(editable, bool):
            raise ValueError("editable is not a boolean")
    except (AttributeError, OSError, ValueError):
        return "its direct_url.json could not be read as origin metadata"
    return "installed in editable mode" if editable else ""


def _installed(folder: pathlib.Path, entries: dict, only=None) -> tuple[dict[str, list[tuple]], set[str]]:
    """Read the inventory of each distribution (of those ONLY names, when given), without following paths absent from
    the walk.

    RECORD maps payload, not provenance. In-site payload must be present as plain files; bytecode caches and
    out-of-site entries such as console scripts are not part of the copied payload.
    """
    found: dict[str, list[tuple]] = {}
    named: set[str] = set()
    for entry, info in entries.items():
        if "/" in entry or not entry.endswith(".dist-info") or _kind(info) != "d":
            continue
        label = _normal(entry.removesuffix(".dist-info").rpartition("-")[0])
        if only is not None and label not in only:
            continue
        metadata, record = f"{entry}/METADATA", f"{entry}/RECORD"
        header, paths, files, beyond = "", [], [], []
        unfit = ""
        if not all(path in entries and _kind(entries[path]) == "f" for path in (metadata, record)):
            unfit = "its METADATA and RECORD are not both plain files"
        else:
            try:
                header = (folder / metadata).read_text(encoding="utf-8")
                with (folder / record).open(encoding="utf-8", newline="") as stream:
                    for row in csv.reader(stream, strict=True):
                        if len(row) != 3 or not row[0]:
                            raise ValueError("invalid RECORD row")
                        paths.append(row[0])
            except (OSError, ValueError, csv.Error):
                unfit = "its METADATA and RECORD could not be read as an inventory"
        name, version = (re.search(rf"(?m)^{field}:[ \t]*(\S+)[ \t]*$", header.partition("\n\n")[0])
                         for field in ("Name", "Version"))
        if not (name and version and _normal(name[1]) == label and {metadata, record} <= set(paths)):
            unfit = unfit or "its METADATA and RECORD do not describe it"
        unfit = unfit or _editable_reason(folder, entry, entries)
        for path in paths:
            native, relative = pathlib.Path(path), pathlib.PurePosixPath(path)
            if "\0" in path:
                unfit = unfit or f"{path!r} is not a plain in-site RECORD path"
            elif not pathlib.Path(os.path.normpath(folder / native)).is_relative_to(folder):
                beyond.append(path)
            elif native.anchor or path != relative.as_posix() or ".." in relative.parts or _NO_PLAIN_NAME.search(path):
                unfit = unfit or f"{path!r} is not a plain in-site RECORD path"
            elif "__pycache__" not in relative.parts:
                if path not in entries:
                    unfit = unfit or f"{path} is missing from the in-site file inventory"
                elif _kind(entries[path]) != "f":
                    unfit = unfit or f"{path} is a link, a special file, unreadable or spelled otherwise on disk"
                else:
                    files.append(path)
        found.setdefault(label, []).append((version[1] if version else "", files, beyond, unfit))
        named.update(path.casefold() for path in paths)
    return found, named


def _exposed(root: pathlib.Path, files: set[str]) -> tuple[list[str], list[tuple]]:
    """The folders a copy of FILES from ROOT adds to ``sys.path``, itself first, by ``site``'s rules over that copy
    (which holds FILES and their folders alone, so a line naming anything else is skipped), and the released
    declarations among its ``.pth`` lines as ``(file, line, release row, folders added before it)``. Each ``.pth`` is
    read once and judged with the hash of those bytes; nothing is run and nothing else on disk is asked. Every ``.pth``
    is read, a hidden or dot-named one too: some Python reads it. Only ASCII is read, and only line ends that every
    supported Python's ``site`` splits alike."""
    folders = {parent.casefold() for path in files for parent in _parents(path)}
    named = {path.casefold() for path in files}
    exposed, declared = ["."], []
    for name in sorted(path for path in files if path.endswith(".pth") and "/" not in path):
        data = (root / name).read_bytes()
        if not data.isascii():
            raise _Unfit(name, "is not ASCII text, which alone every locale reads alike")
        if _SEPARATORS.search(data):
            raise _Unfit(name, "ends a line where only some Pythons do")
        for number, line in enumerate(io.TextIOWrapper(io.BytesIO(data), encoding="ascii"), 1):
            if line.startswith("#") or not line.strip():
                continue
            if line.startswith(("import ", "import\t")):
                release = _RELEASED.get(hashlib.sha256(data).hexdigest())
                if release is None or name != release[2] or line.rstrip() != f"import {release[3]}":
                    raise _Unfit(name, f"line {number} runs code at startup")
                declared.append((name, number, release, len(exposed)))
                continue
            path = pathlib.Path(line.rstrip())
            target = pathlib.Path(os.path.normpath(root / path))
            if not target.is_relative_to(root):
                raise _Unfit(name, f"line {number} names a path outside the packages")
            if path.anchor:
                raise _Unfit(name, f"line {number} names an anchored path that would not move with the copy")
            relative = target.relative_to(root).as_posix()
            if relative.casefold() in named:
                raise _Unfit(name, f"line {number} names a file, not a folder")
            if relative != "." and relative.casefold() in folders and relative not in exposed:
                exposed.append(relative)
    return exposed, declared


def _startup(root: pathlib.Path, files: set[str], exposed: list, declared: list, imported: frozenset,
             release_files: dict[tuple[str, str], list[str]]) -> list:
    """``[file, release]`` of each released declaration, once its module is the one importable spelling of that name in
    the EXPOSED folders of FILES, the release's source in a folder added before its line, and the names it imports as
    plain folders are folders alone (no ``__init__``, no module of that name). A module Python imports at startup (its
    own customize modules, what IMPORTED names) is unfit unless a verified declaration imported it first. Names compare
    case-blind: some filesystems confuse them."""
    inside: dict[str, dict[str, tuple[str, bool]]] = {}  # folder, case-blind -> name in it -> (path, is a folder)
    for path in files:
        folder = False
        while path:
            parent, _, name = path.rpartition("/")
            inside.setdefault(parent.casefold(), {})[name] = path, folder
            path, folder = parent, True
    spellings: dict[str, list[tuple[int, str, bool]]] = {}  # import name -> (position in EXPOSED, path, is a folder)
    for position, relative in enumerate(exposed):
        for name, (path, folder) in sorted(inside.get("" if relative == "." else relative.casefold(), {}).items()):
            if folder or name.endswith(_IMPORTABLE):
                module = name.split(".", 1)[0] if name.endswith(_IMPORTABLE) else name
                spellings.setdefault(module.casefold(), []).append((position, path, folder))
    startup, vouched = [], set()
    for name, number, (dist, version, pth, module, source, plain), reached in declared:
        release = f"{dist} {version}"
        own = release_files.get((dist, version), ())
        if name != pth or name not in own:
            raise _Unfit(name, f"line {number} runs code at startup: its declaration is not owned by {release}")
        found = spellings.get(module.casefold(), [])
        if not (len(found) == 1 and found[0][0] < reached and not found[0][2]
                and found[0][1] in own
                and found[0][1].rpartition("/")[2] == f"{module}.py"
                and _sha256(root / found[0][1]).hexdigest() == source):
            raise _Unfit(name, f"line {number} runs code at startup: {module} there is not {release}'s own, sole "
                               "source")
        for wanted in plain:
            for _position, path, folder in spellings.get(wanted.casefold(), []):
                if not folder or path.rpartition("/")[2] != wanted or any(
                        entry.startswith("__init__.") for entry in inside.get(path.casefold(), {})):
                    raise _Unfit(name, f"line {number} runs code at startup: {wanted} there is code, not {release}'s "
                                       "plain folder")
        startup.append([name, release])
        vouched.update(spelled.casefold() for spelled in (module, *plain))
    names = {spelled.casefold() for spelled in imported} | _STARTUP_NAMES
    if replaced := sorted(names.intersection(spellings) - vouched):
        raise _Unfit(spellings[replaced[0]][0][1], "is a module Python imports at startup")
    return startup


def choose(layer: Layer, repo, lock: Optional[str] = None) -> tuple[dict, list[str]]:
    """``(facts, files)`` of ``_choose``, with the ``target`` of REPO's own checkout."""
    facts, files, _owners, pins = _choose(layer, repo, lock)
    return _with_target(facts, pins, layer.environment, repo), files


def _choose(layer: Layer, repo, lock: Optional[str] = None, identity_only=False) -> tuple[dict, list[str], dict, dict]:
    """``(facts, files, owners, pins)``: what a run tests of LAYER as it is installed now, by the runtime lock LOCK
    names in REPO (``_locked``: PINS), those files' paths in its folder and, by each copied distribution, the inventory
    it was chosen by (``_installed``'s version, files and outside paths). IDENTITY_ONLY reads no inventory of a
    distribution the lock does not pin and names no exclusion of a file no RECORD names: neither changes ``identity``.

    Facts: ``lock`` (the blob), ``identity`` (it and the content's digest), ``distributions`` (name to its installed and
    pinned version: a name in a lock, no provenance), ``startup`` (released declarations, the one part whose release the
    bytes prove), ``exposed``, ``excluded`` (reason to what it kept out), ``files`` and ``bytes``."""
    folder, excluded = layer.folder, {}
    kept: dict[str, list[str]] = {}  # a distribution -> its files

    def leave(reason: str, what: str) -> None:
        excluded.setdefault(reason, set()).add(what)

    blob, pins = _locked(repo, lock, layer.environment)
    physical = folder.resolve(strict=True) == folder
    entries = dict(_walk(folder)) if physical else {}
    if not physical:
        leave("the managed packages folder is reached through a link", ".")
    installed, named = _installed(folder, entries, pins if identity_only else None)
    for name, found in installed.items():
        unfit = ("not pinned for this interpreter by the lock this run selects by" if name not in pins else
                 "installed more than once" if len(found) > 1 else found[0][3])
        if unfit:
            leave(unfit, name)
        else:
            kept[name] = found[0][1]
    while True:  # once an unfit distribution is out, another line or name may be unfit
        files = {path for paths in kept.values() for path in paths}
        try:
            exposed, declared = _exposed(folder, files)
            release_files = {(name, installed[name][0][0]): paths for name, paths in kept.items()} if declared else {}
            startup = _startup(folder, files, exposed, declared, layer.imported, release_files)
            break
        except _Unfit as why:
            holding = [name for name, paths in kept.items()
                       if any(path == why.path or path.startswith(f"{why.path}/") for path in paths)]
            if not holding:
                raise
            for name in holding:
                del kept[name]
                leave(str(why), name)
    for name in kept:
        for path in installed[name][0][2]:
            leave("no plain path inside the packages folder", path)
    named.update([parent for path in named for parent in _parents(path)])
    stray: set[str] = set()  # a folder no RECORD reaches into stands for what it holds
    for relative in () if identity_only else entries:
        if relative.casefold() not in named and not stray.intersection(_parents(relative)):
            stray.add(relative)
            leave("no RECORD names it", relative)
    digest, count, size = _content(folder, {*files, *(parent for path in files for parent in _parents(path))})
    return {"lock": blob, "identity": f"{blob}:{digest}",
            "distributions": {name: {"installed": installed[name][0][0], "pinned": pins[name]}
                              for name in sorted(kept)},
            "startup": startup, "exposed": exposed,
            "excluded": {reason: sorted(what) for reason, what in sorted(excluded.items())},
            "files": count, "bytes": size}, sorted(files), {name: installed[name][0][:3] for name in kept}, pins


def _with_target(facts: dict, pins: dict, environment: dict, checkout) -> dict:
    """FACTS with their ``target``: name to the version PINS name and the one CHECKOUT's own runtime lock pins, where
    they differ, installed or not. The lock is read only as CHECKOUT's own ordinary file: an entry ``lstat`` finds of
    another kind is never opened, and ``open_regular_file`` refuses one that changed since; a checkout without one pins
    nothing. A lock it cannot read leaves ``target`` out, its reason in ``target_unread``: no record then claims the
    candidate drops every pin."""
    from ouroboros.confined_files import open_regular_file

    facts.pop("target", None)
    facts.pop("target_unread", None)
    try:
        if _kind(os.lstat(pathlib.Path(checkout) / LOCK)) != "f":
            raise OSError(f"{LOCK} is not a regular file")
        handle, _info = open_regular_file(checkout, LOCK)
        with handle:
            later = _pins(handle.read().decode("utf-8"), environment)
    except FileNotFoundError:  # absent is not unreadable
        later = {}
    except (OSError, ValueError) as exc:  # another kind of entry, an I/O error, bytes that are not UTF-8
        facts["target_unread"] = f"{LOCK} of the assembled candidate was not read: {type(exc).__name__}: {exc}"
        return facts
    facts["target"] = {name: {"pinned": pins.get(name), "candidate": later.get(name)}
                       for name in sorted({*pins, *later}) if pins.get(name) != later.get(name)}
    return facts


def describe_target(temp_root, evidence: dict, facts: dict, checkout) -> None:
    """Add to the record of the run of TEMP_ROOT (FACTS, kept in EVIDENCE) its ``target``: what its assembled CHECKOUT's
    own lock pins otherwise than the lock it selected by, which a later sync installs and this run does not test."""
    if (selected := _selected.get(pathlib.Path(temp_root))) is not None:
        _record(evidence, _with_target(facts, *selected, checkout))


def _record(evidence: dict, facts: dict) -> None:
    """EVIDENCE keeps FACTS as ``managed_packages.json``; losing that record is noted there, no block."""
    try:
        write_record(evidence["path"] / "managed_packages.json", facts)
    except OSError as exc:
        evidence.setdefault("evidence_errors", []).append(f"managed_packages.json was not written: {exc}")


def prepare(agent_python: str, temp_root, ctx, evidence: dict, repo, lock: Optional[str] = None,
            max_output: int = 8000) -> tuple[dict, str]:
    """Copy what a run of CTX's install tests (``choose`` by LOCK in REPO) into the gate's temp root, once, before any
    process reads it: ``(facts, "")``, ``({}, "")`` without a managed packages folder, or ``({}, diagnosis)`` when the
    files could not be read or copied (nothing ran).

    The copy (``artifact_storage.clone_or_copy2``) stands where the selected interpreter finds its user site under the
    copy's base and is read back: it must equal what is installed, and only then is that base kept for every
    environment of the run (``user_base``). EVIDENCE keeps the facts; losing that record is noted there, no block."""
    from ouroboros.artifact_storage import clone_or_copy2
    from ouroboros.preflight_receipts import canonical_data_root

    started = time.monotonic()
    try:
        layer = installed_layer(agent_python, canonical_data_root(ctx))
        if layer is None:
            return {}, ""
        facts, files, owners, pins = _choose(layer, repo, lock)
        _selected[pathlib.Path(temp_root)] = pins, layer.environment
        if files:
            copy_base = pathlib.Path(temp_root).resolve() / DIRECTORY
            copy = copy_base / layer.folder.relative_to(layer.base)  # where the interpreter finds its user site
            for relative in files:
                (copy / relative).parent.mkdir(parents=True, exist_ok=True)
                clone_or_copy2(layer.folder / relative, copy / relative)
            facts["copy"] = copy.relative_to(copy_base.parent).as_posix()
            if not intact(temp_root, facts):
                raise ValueError("the copy does not equal the installed packages, which may have changed meanwhile")
            # The choice read METADATA and RECORD before the first hash; the copy, whose bytes no one else writes and
            # which ``identity`` now names, must hold the same: each version, owner and startup line is read again
            # there, from its own files and their folders, so one changed meanwhile is not described or vouched for.
            selected = {*files, *(parent for path in files for parent in _parents(path))}
            copied, _named = _installed(copy, {path: os.lstat(copy / path) for path in selected})
            if any(copied.get(name) != [(*chosen, "")] for name, chosen in owners.items()):
                raise ValueError("a copied distribution's METADATA or RECORD is not the one its choice read")
            release_files = {(name, version): paths for name, (version, paths, _beyond) in owners.items()}
            exposed, declared = _exposed(copy, set(files))
            if (exposed != facts["exposed"] or _startup(copy, set(files), exposed, declared, layer.imported,
                                                        release_files) != facts["startup"]):
                raise ValueError("the copy's .pth lines are not the ones judged on the installed packages")
            _verified[pathlib.Path(temp_root)] = str(copy_base)
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        evidence["block_cause"] = "managed_packages"
        return {}, _diagnosis(
            "⚠️ PRE_PUSH_TEST_ERROR: PREFLIGHT_MANAGED_PACKAGES (hard block): the installed packages the runtime lock "
            "names could not be copied for the tests",
            "The gate copies those files as data and its processes read the copy as their user site. Reading or "
            "copying them failed, or they changed meanwhile: no pass was run, no earlier result is reused and the "
            "installed packages were not changed. Additions the lock does not name are left out and never stop it.",
            f"{type(exc).__name__}: {exc}", max_output)
    facts["seconds"] = round(time.monotonic() - started, 3)
    _record(evidence, facts)
    return facts, ""


def drift(agent_python: str, temp_root, facts: dict, data_root, repo, lock: Optional[str] = None,
          during: str = "during the passes") -> tuple[str, str]:
    """``(reason, identity)`` after the passes, or where a reused result is accepted (DURING says which). REASON says
    how the run's copy or, by the same lock, what is installed under DATA_ROOT no longer equals what the run read
    (FACTS, {} when it found no folder): changed, appeared, disappeared or became unreadable; "" when both still match,
    whatever else was installed. IDENTITY is the confirmed one, so the caller binds its subject without hashing the
    files again."""
    expected = facts.get("identity", "")
    if not intact(temp_root, facts):
        return f"the run's copy of the packages changed {during}", ""
    try:
        now = installed_identity(agent_python, data_root, repo, facts.get("lock", lock))
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        return f"the installed packages could not be read again ({type(exc).__name__}: {exc})", ""
    before, after = expected.partition(":")[2], now.partition(":")[2]
    if before == after:
        return "", expected
    return (f"packages were installed {during}" if not before else
            f"the installed packages disappeared {during}" if not after else
            f"the installed packages changed {during}"), ""


def drift_diagnosis(reason: str, max_output: int = 8000) -> str:
    return _diagnosis(
        "⚠️ PRE_PUSH_TEST_ERROR: PREFLIGHT_MANAGED_PACKAGES (hard block): the managed packages changed after the run "
        "read them, so this run gives no verdict",
        "The run read the installed packages before its passes, or before it would reuse a result for them; what is "
        "installed now is different, so no result speaks for it. No proof or receipt was issued. Run the gate again "
        "once Update or the launcher has finished installing.", reason, max_output)


def user_base(temp_root) -> str:
    """The ``PYTHONUSERBASE`` of this run's processes: its verified copy's, as ``prepare`` kept it, else that of the
    gate copy this process itself reads, "" without either. TEMP_ROOT is the run's own name for its root: nothing in
    it is asked."""
    return _verified.get(pathlib.Path(temp_root)) or active_managed_user_base(sys.modules.get("site"))


def forget(temp_root) -> None:
    """The gate run of TEMP_ROOT is over: its copy's base and the pins it selected by leave this process's memory."""
    _verified.pop(pathlib.Path(temp_root), None)
    _selected.pop(pathlib.Path(temp_root), None)


def intact(temp_root, facts: dict) -> bool:
    """Whether the run's copy still holds exactly the files ``prepare`` verified, if it has one; unreadable is not
    intact."""
    if "copy" not in facts:
        return True
    copy = pathlib.Path(temp_root).resolve() / facts["copy"]
    try:
        return _content(copy, (path for path, _info in _walk(copy)))[0] == facts["identity"].partition(":")[2]
    except (OSError, ValueError):
        return False


def installed_identity(agent_python: str, data_root, repo, lock: Optional[str] = None) -> str:
    """The ``identity`` of what a run would test now by LOCK in REPO, "" without a managed packages folder. Raises when
    it cannot be read: such a layer binds no proof."""
    layer = installed_layer(agent_python, data_root)
    return _choose(layer, repo, lock, identity_only=True)[0]["identity"] if layer is not None else ""


class RunPackages:
    """The managed packages one gate run reads, selected by the runtime lock at BASELINE, where the change is measured
    from, not the candidate's edit of it: their copy, made and checked (READY: ``prepare`` and the caller's plugin
    check, given the run's passes and this run) before ANY candidate code runs, and their identity, which the run's
    subject binds and which is read again wherever a result over them would be accepted. A process PROOF that tested
    packages (``held``) makes neither copy nor check until the assembled candidate, or what is installed where that
    proof would be accepted, does not match it."""

    def __init__(self, ready, agent_python: str, temp_root, ctx, evidence: dict, repo, baseline: str, proof=None,
                 max_output: int = 8000):
        self.ready, self.agent_python, self.temp_root, self.ctx = ready, agent_python, temp_root, ctx
        self.max_output = max_output
        self.evidence, self.repo, self.lock, self.proof = evidence, repo, f"{baseline}:{LOCK}", proof
        self.held, self.confirmed, self.installed = tested(proof.workload) if proof is not None else "", False, ""
        self.made = {"identity": self.held} if self.held else {}

    @property
    def identity(self) -> str:
        return self.made.get("identity", "")

    def _data_root(self):
        from ouroboros.preflight_receipts import canonical_data_root

        return canonical_data_root(self.ctx)

    def prepare(self, passes) -> str:
        """The block, else "" once the run's copy is verified and, for a parallel pass, its plugins proven with it."""
        self.made, blocked = self.ready(passes, self.agent_python, self.temp_root, self.ctx, self.evidence, self.repo,
                                        self.lock)
        self.held = ""
        return blocked

    def settle(self, passes, subject, describe, checkout) -> tuple:
        """``(subject, whether the proof covers it, block)`` once the candidate is assembled in CHECKOUT, whose own lock
        the run's record then names as its ``target``. A held proof covers only the packages installed now, read once
        where it would be accepted; otherwise the copy and the check come now, still before the candidate's code runs,
        and DESCRIBE binds the subject to what they made."""
        covered = self.proof is not None and self.proof.covers(subject)
        if self.held:
            if covered and self._still_held():
                self.confirmed = True
                return subject, True, ""
            if blocked := self.prepare(passes):
                return subject, False, blocked
            subject, covered = describe(packages=self.identity), False
        if "lock" in self.made:
            describe_target(self.temp_root, self.evidence, self.made, checkout)
        return subject, covered, ""

    def _still_held(self) -> bool:
        """Whether what is installed now is exactly the held packages; any doubt is no."""
        try:
            return installed_identity(self.agent_python, self._data_root(), self.repo, self.lock) == self.held
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError):
            return False

    def drift(self, during: str = "during the passes") -> str:
        """The block when a result over the run's packages, after its passes in any tier or where a reused one would be
        accepted, is no longer over the installed ones, which a mandatory gate would otherwise accept as a green
        without proof; "" when they are still installed (``installed``: their identity, read once) or a held proof
        was confirmed on them already (``settle``)."""
        if self.confirmed:
            return ""
        reason, self.installed = drift(self.agent_python, self.temp_root, self.made, self._data_root(), self.repo,
                                       self.lock, during)
        if not reason:
            return ""
        self.evidence["block_cause"] = "managed_packages"
        return drift_diagnosis(reason, self.max_output)

    def unchanged(self, subject, worktree, *, timeout, pytest_args, selection) -> bool:
        """Whether the tested subject still describes its inputs, with the identity ``drift`` just confirmed standing
        for the packages (read once, not twice)."""
        from ouroboros.commit_admission import preflight_test_workload_unchanged, selected_workload_unchanged

        if selection:
            return selected_workload_unchanged(subject, worktree, timeout=timeout, selection=selection,
                                               data_root=self._data_root(), packages=self.installed)
        return preflight_test_workload_unchanged(subject, worktree, timeout=timeout, pytest_args=pytest_args,
                                                 data_root=self._data_root(), packages=self.installed)
