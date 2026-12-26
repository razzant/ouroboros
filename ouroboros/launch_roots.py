"""The launch tuple and the work-root basis, settled before any path-freezing import (#1239).

APP_ROOT is the one parent a new configuration needs: repository, data, settings, PID and
port files and the three work roots default beneath it. Each explicit ``OUROBOROS_*`` value
still wins on its own and none is inferred from another path's parent, so an old split
(checkout, data and settings in three places) keeps working. Standard library only (plus the
stdlib leaf ``installation_stop``): entry points call it before an import freezes a path.

Two existing layouts keep what they had instead of being relocated in silence:

- A direct server given only APP_ROOT kept supervisor memory in ``~/Ouroboros/data`` while
  config read ``<APP_ROOT>/data/settings.json``. When that historical root shows a
  supervisor's traces, or cannot be examined, the start refuses and names both choices
  (``AmbiguousDataRoot``); otherwise the server uses ``<APP_ROOT>/data``.
- A work root without a saved or environment value follows its data root's basis, carried
  by the initialization witness (``state/state.initialized.json``, #1307): ``home`` keeps
  ``~/Ouroboros/<leaf>``, ``app_root`` uses ``<APP_ROOT>/<leaf>``. A witness without the
  field predates this rule and is ``home``; a new initialization records ``app_root``;
  Reset and legacy adoption carry the basis forward. An unreadable witness, or one lost
  beside an initialized state, is ``unknown``: while the two parents differ, a default work
  root refuses with both candidates (``WorkRootUnavailable``) rather than guess.

A server settles the basis as soon as it holds its data root (``pin_basis`` from
``server_entrypoint.admit_data_root``), before a boot step can write history or allocate a
folder, and exports it: workers, extension children and headless tasks inherit the
installation's basis even on another drive. Its state initialization pins it once more from
the witness it completed (``supervisor.state.init_state``), before the supervisor starts a
worker. Nothing here moves, copies or deletes a folder.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import sys
from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

from ouroboros.installation_stop import confirm_absent  # stays there: that reader runs alone (-I -S)

Path = pathlib.Path

TUPLE_KEYS = ("OUROBOROS_APP_ROOT", "OUROBOROS_REPO_DIR", "OUROBOROS_DATA_DIR", "OUROBOROS_SETTINGS_PATH",
              "OUROBOROS_PID_FILE", "OUROBOROS_PORT_FILE")  # the launch tuple's overrides
WORK_ROOT_KEYS = ("OUROBOROS_SUBAGENT_WORKTREE_ROOT", "OUROBOROS_SUBAGENT_PROJECTS_ROOT",
                  "OUROBOROS_DELIVERABLES_ROOT")
BASIS_ENV = "OUROBOROS_WORK_ROOT_BASIS"
BASIS_KEY = "work_root_basis"  # the witness field
HOME_BASIS, APP_ROOT_BASIS, UNKNOWN_BASIS = "home", "app_root", "unknown"
BASES = (HOME_BASIS, APP_ROOT_BASIS, UNKNOWN_BASIS)
PACKAGE_FOLDER = "_ouroboros_body"  # the one folder a wheel installs (packaging/wheel/build_hook.py)
PACKAGED_ESSENTIALS = ("BIBLE.md", "VERSION", "prompts/SYSTEM.md", "prompts/SAFETY.md", "docs/ARCHITECTURE.md",
                       "skills/builtin.json", "web/index.html", "server.py")
RESETTING = "resetting"  # Reset intent, not an initialization or cleanup receipt
RESET_PROTECTION_KEY = "reset_launch_protection"
RESET_PROTECTION_MODES = ("local", "local_password", "network_password")

WITNESS_REL = Path("state") / "state.initialized.json"
STATE_COPIES = (Path("state") / "state.json", Path("state") / "state.last_good.json")
# Each is written only by a running supervisor or its tasks, never by bootstrap.
EVIDENCE_FILES = (
    Path("state") / "queue_snapshot.json",        # every supervisor start, after init
    Path("state") / "evolution_campaign.json",    # owner/agent evolution control
    Path("state") / "project_task_bindings.json",  # task -> project binding (an older body's; rows: current.sqlite)
)
EVIDENCE_NONEMPTY_FILES = (Path("logs") / "chat.jsonl",)
EVIDENCE_DIRS = (Path("task_results"),)
DIALOGUE_STORE_REL = Path("state") / "dialog.sqlite"  # dialogue_store.STORE_REL; the cutover creates it before init
CURRENT_STORE_REL = Path("state") / "current.sqlite"  # store.STORE_REL: task bindings live there, unread by a stat


class LaunchRoots(NamedTuple):
    app_root: Path
    repo_dir: Path
    data_dir: Path
    settings_path: Path
    pid_file: Path
    port_file: Path


def home_parent() -> Path:
    """The historical parent of every default: ``~/Ouroboros``."""
    return Path.home() / "Ouroboros"


def bind_caller_path(path: Path) -> Path:
    """Freeze a local CLI path before changing cwd, without resolving links or collapsing `..`."""
    if path.drive and not path.root:  # older pathlib does not bind Windows drive-relative paths like D:notes
        return Path(os.path.abspath(path.drive)) / path
    return path.absolute()


def _program() -> Path:
    """The folder this code runs from: a checkout, an image's ``/app``, or a package installer's body."""
    return Path(__file__).resolve().parents[1]


def _installed(folder: Path) -> bool:
    """Did a wheel make this folder? It has the wheel's name and no ``packaging/``: every source holds those build
    recipes, no wheel does. Damage only takes files away, so a broken package, or one whose folder is gone, is still its
    installer's, while a checkout a person gave that name stays a checkout (#6067)."""
    return folder.name == PACKAGE_FOLDER and not os.path.isdir(folder / "packaging")


def packaged_body(place: Any = None) -> bool:
    """Is the running program the body a package installer owns (``uv tool install``) and, when ``place`` is named, does
    it lie in that body? The executing code answers, by the folder it lies in (``_installed``). A missing ``.git``, the
    cwd and installed metadata prove nothing: an image runs its checkout beside an installed wheel."""
    program = _program()
    installed = _installed(program)
    if place is None or not installed:
        return installed
    own = program / "ouroboros" / "launch_roots.py"  # not its folder: an installer may link each file to its cache
    at = Path(os.path.realpath(os.fsdecode(place)))
    return any(same_location(folder / "ouroboros" / own.name, own) for folder in (at, *at.parents))


def own_folder() -> Path:
    """Where this installation names its own files: the folder its code runs from (``_program``), unless its installer
    linked each file into a cache (``uv --link-mode symlink``). Then it is the folder of links, beside which the
    installer keeps its records. A script started there still imports this module from the cache, so the folder may be
    known only as the entry its package put on ``sys.path``. ``REPO_DIR`` stays with the real files, where every path
    check resolves."""
    own = Path(os.path.abspath(__file__))
    entries = (Path(entry) for entry in map(str, sys.path) if os.path.basename(entry) == PACKAGE_FOLDER)
    for folder in (own.parents[1], *entries):
        linked = folder / "ouroboros" / own.name
        if _installed(folder) and linked.is_symlink() and same_location(linked, own):
            return folder.resolve()
    return _program()


def packaged_source(root: Any) -> Tuple[str, str]:
    """The Git address and the commit this packaged body was installed from, as its installer recorded them (PEP 610
    ``direct_url.json`` in the metadata beside this installation, ``own_folder``: a cache its files are linked from has
    another's or none); ``""`` for each it did not record (an index, a wheel file, a folder), never guessed. The address
    may hold a credential: it is for comparing, never for showing."""
    from importlib.metadata import distributions

    beside = own_folder() if packaged_body(root) else root
    try:
        for found in distributions(name="ouroboros", path=[os.path.dirname(os.path.abspath(beside))]):
            record = json.loads(found.read_text("direct_url.json") or "{}")
            vcs = record.get("vcs_info", {})
            url, commit = record.get("url") if vcs.get("vcs") == "git" else "", vcs.get("commit_id")
            known = isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit)
            return url if isinstance(url, str) else "", commit if known else ""
    except (OSError, ValueError, AttributeError):
        pass
    return "", ""


def packaged_commit(root: Any) -> str:
    """The commit of ``packaged_source``, or ``""``."""
    return packaged_source(root)[1]


def package_git_answer(cmd: Any, cwd: Any) -> str:
    """Git's words outside any repository: the answer to a Git command of the installed package's folder, which is never
    started; "" for every other command. The library may lie inside a person's project, or beside a ``.git`` an earlier
    release left there, and neither is Ouroboros's history. ``packaged_commit`` names what it was installed from."""
    if cwd is None or not cmd or os.path.basename(str(cmd[0])) not in ("git", "git.exe") or not packaged_body(cwd):
        return ""
    return "fatal: not a git repository (or any of the parent directories): .git\n"


def packaged_body_gaps(root: Any) -> Tuple[str, ...]:
    """What an installed body needs to be itself and lacks, so a server refuses to start on it: a wheel built without
    its texts once served an empty prompt (#6067), and a built-in skill whose folder is gone reads as one a release
    removed, which uninstalls the person's copy (``skill_builtin.release_removed_builtins``)."""
    index = "skills/builtin.json"
    try:
        skills = [f"skills/{row['name']}/SKILL.md" for row in json.loads(Path(root, index).read_bytes())["skills"]]
    except (OSError, ValueError, LookupError, TypeError):
        skills = []
    gaps = tuple(rel for rel in (*PACKAGED_ESSENTIALS, *skills) if not os.path.isfile(os.path.join(root, rel)))
    return gaps if skills or index in gaps else (*gaps, index)  # an index that names no skill is damaged


def app_root(environ: Any = None) -> Path:
    env = os.environ if environ is None else environ
    return Path(env.get("OUROBOROS_APP_ROOT", home_parent()))


def data_dir(environ: Any = None) -> Path:
    env = os.environ if environ is None else environ
    return Path(env.get("OUROBOROS_DATA_DIR", app_root(env) / "data"))


def _launch_repo(env: Any) -> Optional[Path]:
    """The repository this launch names, None for the caller's default. An installed package serves itself, whatever
    checkout the shell still names. No other program takes a package for its repository: a shell of an installed server
    would hand it one, and a checkout's start initializes, resets or archives the folder it serves. A link to a package,
    or another spelling of its folder, names it as well; a checkout keeps the spelling it was given."""
    program, named = _program(), env.get("OUROBOROS_REPO_DIR")
    if _installed(program):
        return program
    if named is None or _installed(Path(named)):
        return None
    real = Path(os.path.realpath(named))
    package = real.parent / PACKAGE_FOLDER
    return None if same_location(real, package) and _installed(package) else Path(named)


def configured_roots(environ: Any = None) -> LaunchRoots:
    """The tuple ``config`` freezes and a launcher (desktop or packaged CLI) uses: each explicit
    value, else derived from APP_ROOT; the repository (``_launch_repo``) is the managed checkout there."""
    env = os.environ if environ is None else environ
    root, data = app_root(env), data_dir(env)
    return LaunchRoots(root, _launch_repo(env) or root / "repo", data,
                       Path(env.get("OUROBOROS_SETTINGS_PATH", data / "settings.json")),
                       Path(env.get("OUROBOROS_PID_FILE", root / "ouroboros.pid")),
                       Path(env.get("OUROBOROS_PORT_FILE", "").strip() or data / "state" / "server_port"))


def same_location(a: Any, b: Any) -> bool:
    """One place under two spellings: the same inode when both exist (links, case-insensitive
    volumes), else the same resolved spelling. Never decided by lowercasing a path."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        pass
    if os.path.lexists(a) != os.path.lexists(b):
        return False
    return os.path.realpath(a) == os.path.realpath(b)


def foreign_checkout(repo: Any, data: Any, environ: Any = None) -> str:
    """Why checkout bookkeeping of ``repo`` may not be read from or written to ``data``, else ``""`` (#4696).

    Only this launch's own data root is guarded: a launcher, ``enter_direct`` and a test environment export its
    repository with it (``configured_roots``), so no other checkout speaks for it there. Any other root is the
    caller's explicit pair: nothing here pairs a repository with a data root beside it or under one parent. Two
    launches deliberately configured on one data root share it and all of its bookkeeping, the body-adoption handoff
    included; this check does not separate them."""
    launch = configured_roots(environ)
    if not same_location(data, launch.data_dir) or same_location(repo, launch.repo_dir):
        return ""
    return f"this launch binds its data root to the repository {launch.repo_dir}"


# --------------------------------------------------------------------------- the witness

def witness_path(drive_root: Any) -> Path:
    return Path(drive_root) / WITNESS_REL


def reset_receipt(witness: dict) -> dict:
    receipt = witness.get("reset_receipt")
    if (isinstance(receipt, dict) and receipt.get("initialization_id") == witness.get("initialization_id")
            and all(isinstance(receipt.get(key), list) and all(isinstance(item, str) for item in receipt[key])
                    for key in ("deleted", "retained_logs"))):
        return receipt
    return {}


def read_witness(drive_root: Any) -> Tuple[str, Dict[str, Any]]:
    """Only proven absence is missing. A Reset still cleaning up is not an ``ok`` witness."""
    try:
        try:
            raw = witness_path(drive_root).read_bytes()
        except FileNotFoundError:
            confirm_absent(witness_path(drive_root))
            return "missing", {}
    except OSError:  # NotADirectoryError included: a file where ``state/`` belongs is not absence
        return "unreadable", {}
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return "invalid", {}
    if not isinstance(data, dict) or not str(data.get("initialization_id") or ""):
        return "invalid", {}
    phase = data.get("phase")
    if phase == "pending" and data.get("origin") == "owner_reset" and not reset_receipt(data):
        # Older Reset wrote pending before its generation stopped. Neither that
        # intent nor a projects.json beside it identifies a clean successor.
        return RESETTING, data
    if phase in ("pending", "complete"):
        return "ok", data
    if phase == RESETTING and data.get("origin") == "owner_reset" and data.get(BASIS_KEY) in BASES:
        return RESETTING, data
    return "invalid", {}


def reset_handed_off(drive_root: Any) -> bool:
    """Has a stopped generation handed an owner Reset to this root's next exclusive admission? That admission
    clears the settings document, so a launcher starting it projects none (``launcher_bootstrap.launch_settings``)."""
    status, witness = read_witness(drive_root)
    return status == RESETTING and witness.get("phase") == RESETTING and witness.get("reset_handed_off") is True


def history_evidence(drive_root: Any, *, store_chat: Callable[[Path], bool],
                     store_errors: Tuple[type, ...] = ()) -> Tuple[str, str]:
    """``("none"|"present"|"unknown", where)`` over the witness owner's fixed, non-recursive
    vocabulary (``state_initialization.supervisor_evidence`` is this walk with the dialogue
    store's chat rows as ``store_chat``). Only proven absence is absence."""
    root = Path(drive_root)
    try:
        for rel in EVIDENCE_FILES:
            try:
                os.lstat(root / rel)
                return "present", str(rel)
            except FileNotFoundError:
                confirm_absent(root / rel)
        if found := store_chat(root):  # the store that supplied it: the dialogue's chat rows, or the one it names
            return "present", found if isinstance(found, str) else str(DIALOGUE_STORE_REL)
        # Before the first cutover an older body's nonempty live file is also
        # evidence. This is a stat only; initialization never imports history.
        for rel in EVIDENCE_NONEMPTY_FILES:
            try:
                if os.lstat(root / rel).st_size > 0:
                    return "present", str(rel)
            except FileNotFoundError:
                confirm_absent(root / rel)
        for rel in EVIDENCE_DIRS:
            try:
                with os.scandir(root / rel) as entries:
                    if next(entries, None) is not None:
                        return "present", str(rel)
            except FileNotFoundError:
                confirm_absent(root / rel)
    except OSError as exc:
        return "unknown", f"{type(exc).__name__} errno={exc.errno}"
    except store_errors as exc:
        return "unknown", str(exc)
    return "none", ""


class _StoreUnread(Exception):
    """A present dialogue or current store whose rows (chat rows, task bindings) only its own reader can count."""


def _store_unread(root: Path) -> bool:
    for rel in (DIALOGUE_STORE_REL, CURRENT_STORE_REL):
        if os.path.lexists(root / rel):
            raise _StoreUnread(f"{rel} is present and its rows were not read")
    return False


# --------------------------------------------------------------------------- the basis

def adopted_basis(state_identity: Any) -> str:
    """The basis a re-minted witness gets beside a readable state: a state without an
    initialization identity predates the witness and every APP_ROOT default (``home``); one
    with an identity lost its witness, so its basis cannot be known."""
    return UNKNOWN_BASIS if str(state_identity or "") else HOME_BASIS


def _state_identity(root: Path) -> Tuple[str, str]:
    """``("absent"|"read"|"unknown", identity-or-detail)`` of the copy the state owner adopts: the
    primary, else (missing, or not a nonempty object) the backup it recovers from."""
    invalid = ""
    for rel in STATE_COPIES:
        try:
            try:
                raw = (root / rel).read_bytes()
            except FileNotFoundError:
                confirm_absent(root / rel)
                continue
            data = json.loads(raw.decode("utf-8"))
        except OSError as exc:
            return "unknown", f"{rel}: {type(exc).__name__} errno={exc.errno}"
        except (UnicodeDecodeError, ValueError):
            data = None
        if not isinstance(data, dict) or not data:
            invalid = invalid or f"{rel} is not a JSON object"
            continue
        return "read", str(data.get("initialization_id") or "")
    return ("unknown", invalid) if invalid else ("absent", "")


def durable_basis(drive_root: Any, *,
                  evidence: Optional[Callable[[Any], Tuple[str, str]]] = None) -> Tuple[str, str]:
    """``(basis, why)`` from this data root's durable facts alone. ``evidence`` is the full
    vocabulary walk (the server passes ``supervisor_evidence``); without it a present dialogue
    store, whose rows only its reader can count, leaves the answer unknown."""
    root = Path(drive_root)
    status, witness = read_witness(root)
    if status in ("ok", RESETTING):
        value = witness.get(BASIS_KEY, HOME_BASIS)
        return (value, "witness") if value in BASES else (UNKNOWN_BASIS, f"witness basis {value!r}")
    if status != "missing":
        return UNKNOWN_BASIS, f"{WITNESS_REL} is {status}"
    state, identity = _state_identity(root)
    if state == "unknown":
        return UNKNOWN_BASIS, identity
    if state == "read":
        basis = adopted_basis(identity)
        return basis, ("a state that predates the witness" if basis == HOME_BASIS
                       else f"initialization {identity} lost its witness")
    found, where = (evidence or (lambda r: history_evidence(r, store_chat=_store_unread,
                                                            store_errors=(_StoreUnread,))))(root)
    if found == "none":
        return APP_ROOT_BASIS, "a new data root"
    return UNKNOWN_BASIS, (f"supervisor history without state ({where})" if found == "present" else where)


def pin_basis(drive_root: Any, *, evidence: Optional[Callable[[Any], Tuple[str, str]]] = None) -> str:
    """Decide this held data root's basis once and export it to the process and its children.
    A server always re-derives it from durable facts: an inherited value never names its root."""
    basis, _why = durable_basis(drive_root, evidence=evidence)
    os.environ[BASIS_ENV] = basis
    return basis


def current_basis() -> Tuple[str, str]:
    """The launch's basis (pinned by the server, or inherited from it), else this process's
    data root's durable answer."""
    inherited = os.environ.get(BASIS_ENV, "")
    return (inherited, "launch") if inherited in BASES else durable_basis(data_dir())


class WorkRootUnavailable(ValueError):
    """A default work root cannot be chosen: its basis is unknown and the two candidates differ."""


def work_root_default(key: str, leaf: str) -> str:
    """The default of one work root (``key`` empty in settings and environment)."""
    basis, why = current_basis()
    historical = os.path.expanduser(os.path.join("~", "Ouroboros", leaf))
    configured = os.path.expanduser(str(app_root() / leaf))
    if basis == APP_ROOT_BASIS:
        return configured
    if basis == HOME_BASIS or same_location(app_root(), home_parent()):
        return historical
    raise WorkRootUnavailable(
        f"the default {leaf} folder is undecided: this data root's work-root basis is unknown "
        f"({why}) and the candidates differ: {historical} (earlier releases) and {configured} "
        f"(OUROBOROS_APP_ROOT). Set {key} to the folder to use; nothing was created or moved.")


# --------------------------------------------------------------------------- direct entry

class StartRefused(RuntimeError):
    """Why a direct server does not start, in the person's words; nothing was opened or written."""


class AmbiguousDataRoot(StartRefused):
    """A direct server given only APP_ROOT whose historical data root may hold memory."""


def _historical_memory(root: Path) -> Tuple[str, str]:
    """Bounded, stat-only: the witness, a state copy, the fixed evidence, or any dialogue store.
    No SQLite open and no walk beyond these names."""
    try:
        for rel in (WITNESS_REL, *STATE_COPIES):
            try:
                os.lstat(root / rel)
                return "present", str(rel)
            except FileNotFoundError:
                confirm_absent(root / rel)
    except OSError as exc:
        return "unknown", f"{type(exc).__name__} errno={exc.errno}"
    found = history_evidence(root, store_chat=lambda r: os.path.lexists(r / DIALOGUE_STORE_REL))
    if found[0] == "none" and os.path.lexists(root / CURRENT_STORE_REL):  # its bindings were not read: never "none"
        return "unknown", f"{CURRENT_STORE_REL} is present and its rows were not read"
    return found


def direct_data_dir(environ: Any = None) -> Path:
    """A direct server's data root: explicit, else ``<APP_ROOT>/data`` unless that would leave
    historical memory unopened (``AmbiguousDataRoot`` names both exact choices)."""
    env = os.environ if environ is None else environ
    if "OUROBOROS_DATA_DIR" in env:
        return Path(env["OUROBOROS_DATA_DIR"])
    candidate, historical = app_root(env) / "data", home_parent() / "data"
    if not env.get("OUROBOROS_APP_ROOT") or same_location(candidate, historical):
        return candidate
    found, where = _historical_memory(historical)
    if found == "none":
        return candidate
    seen = f"holds a supervisor's history ({where})" if found == "present" else f"cannot be examined ({where})"
    keep = f"OUROBOROS_DATA_DIR={historical}"
    if "OUROBOROS_SETTINGS_PATH" not in env:
        keep += f" OUROBOROS_SETTINGS_PATH={candidate / 'settings.json'}"
    raise AmbiguousDataRoot(
        f"OUROBOROS_APP_ROOT is set without OUROBOROS_DATA_DIR, and {historical} {seen}: earlier "
        f"releases ran a direct server on it while reading settings from {candidate / 'settings.json'}. "
        f"Choose explicitly: keep that memory with {keep}, or start this APP_ROOT's own data with "
        f"OUROBOROS_DATA_DIR={candidate}. Nothing was opened or written.")


def direct_entry_environment(executing_repo: Any, environ: Any = None) -> Dict[str, str]:
    """What a direct server adds to its environment before its first project import: the
    executing checkout as the implicit repository, and a data root other than
    ``~/Ouroboros/data`` so config, the server and every child agree. Explicit values are
    never replaced, but an installed package names itself (``_launch_repo``). An ambiguous data
    root, and a package without a file it needs to be itself, raise ``StartRefused``."""
    env = os.environ if environ is None else environ
    if packaged_body() and (missing := packaged_body_gaps(executing_repo)):
        raise StartRefused(f"this package installation lacks {', '.join(missing)} in {executing_repo}. Reinstall it "
                           "from its own source, for example with `uv tool upgrade --reinstall ouroboros`.")
    named = _launch_repo(env)
    added = {"OUROBOROS_REPO_DIR": str(named or executing_repo)} if packaged_body() or named is None else {}
    data = direct_data_dir(env)
    if "OUROBOROS_DATA_DIR" not in env and not same_location(data, home_parent() / "data"):
        added["OUROBOROS_DATA_DIR"] = str(data)
    return added


def enter_direct(executing_repo: Any) -> Dict[str, str]:
    """Return the settings for the entry module to export, or explain a refused start and exit 2. An installed server
    drops the shell's repository selection (e.g. a hook's ``GIT_DIR``) before any worker can inherit it. A checkout
    keeps it: ``git_selection.checkout_for_boot`` needs to see it to refuse automatic writes."""
    try:
        added = direct_entry_environment(executing_repo)
    except StartRefused as refusal:
        print(f"Ouroboros server not started: {refusal}", file=sys.stderr, flush=True)
        raise SystemExit(2) from None
    if packaged_body():
        from ouroboros.git_selection import without_repository_overrides

        for name in os.environ.keys() - without_repository_overrides(os.environ).keys():
            del os.environ[name]
    return added


def own_server() -> Any:
    """This installation's ``server`` module: the ``server.py`` in ``own_folder``, or nothing. That folder is the first
    import root, as ``python server.py`` makes it, so neither the folder a command is called from nor another package's
    ``server.py`` answers for it. A ``server`` already imported from another folder is dropped: it is another
    program's, or the copy in the installer's cache."""
    program = own_folder()
    if not (program / "server.py").is_file():
        enter_direct(program)  # an incomplete package names what it lacks and exits
        raise ModuleNotFoundError(f"no server.py in {program}", name="server")
    if sys.path[:1] != [str(program)]:
        sys.path.insert(0, str(program))
    from importlib.util import module_from_spec, spec_from_file_location

    loaded = os.path.abspath(getattr(sys.modules.get("server"), "__file__", None) or "")
    if os.path.basename(loaded) == "server.py" and same_location(os.path.dirname(loaded), program):
        return sys.modules["server"]
    # Even on the first path entry, import server prefers a server/ package over our script.
    spec = spec_from_file_location("server", program / "server.py")
    server = module_from_spec(spec)
    sys.modules["server"] = server
    try:
        spec.loader.exec_module(server)
    except BaseException:
        sys.modules.pop("server", None)
        raise
    return server


def web_main() -> int:
    """The ``ouroboros-web`` command: this installation's server with the command's own arguments."""
    server = own_server()
    if packaged_body():  # Restart and Reset replay the script itself, from any folder
        sys.argv[0] = str(own_folder() / "server.py")
        os.environ["OUROBOROS_SERVER_REEXEC_ARGV_JSON"] = json.dumps(sys.argv)
    return server.executable_main()
