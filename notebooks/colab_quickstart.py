# %% [markdown]
# # Ouroboros Colab Quickstart
#
# Runs full source-mode Ouroboros in Google Colab without the desktop UI and
# brings up the Telegram control bridge automatically.

# %%
import importlib
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
from contextlib import contextmanager
from copy import deepcopy

try:
    from google.colab import drive  # type: ignore
except Exception as exc:  # pragma: no cover - only meaningful in Colab
    raise RuntimeError("This quickstart is intended for Google Colab.") from exc

drive.mount("/content/drive")

# Bootstrap cannot import the runtime mapping until it has selected code to
# clone, so mirror the closed three-entry channel map at this one boundary.
APP_ROOT = pathlib.Path("/content/drive/MyDrive/Ouroboros")
DATA_DIR = APP_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
_settings_file = DATA_DIR / "settings.json"
_bootstrap_branches = {
    "stable": "main",
    "qa": "ouroboros-stable",
    "development": "ouroboros",
}
_BOOTSTRAP_MANAGED_TAG_NAMESPACE = "refs/ouroboros-managed/tags"
_BOOTSTRAP_RELEASE_TAG_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


def _bootstrap_git(args, *, cwd=None):
    """Bound the pre-import clone/migration step; the runtime helper is not importable yet."""
    raw_timeout = os.environ.get("OUROBOROS_MANAGED_UPDATE_FETCH_TIMEOUT_SEC", "300")
    try:
        timeout = max(30, min(int(float(raw_timeout)), 1800))
    except (TypeError, ValueError):
        timeout = 300
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C", "LANG": "C"}
    proc = subprocess.Popen(
        ["git", "-c", "http.lowSpeedLimit=1024", "-c", "http.lowSpeedTime=30", *args],
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        raise RuntimeError("official git bootstrap timed out") from exc
    if proc.returncode != 0:
        raise RuntimeError((stderr or stdout or "official git bootstrap failed").strip())


def _bootstrap_ref_has_constitution(repo_dir, ref):
    """Mirror the runtime's P4 check until the selected code is importable."""
    result = subprocess.run(
        ["git", "ls-tree", "-l", ref, "--", "BIBLE.md"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    fields = (result.stdout or "").strip().split(maxsplit=4)
    return bool(
        result.returncode == 0
        and len(fields) == 5
        and fields[0] in {"100644", "100755"}
        and fields[1] == "blob"
        and fields[3].isdigit()
        and int(fields[3]) > 0
        and fields[4] == "BIBLE.md"
    )


def _bootstrap_capture(repo_dir, args):
    result = subprocess.run(
        ["git", *args],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode, (result.stdout or "").strip(), (result.stderr or "").strip()


def _bootstrap_stable_ref(repo_dir):
    """Resolve Stable before importing any runtime code from the checkout."""
    main_ref = "origin/main"
    qa_ref = "origin/ouroboros-stable"
    for required_ref in (main_ref, qa_ref):
        rc, _sha, error = _bootstrap_capture(
            repo_dir, ["rev-parse", "--verify", f"{required_ref}^{{commit}}"]
        )
        if rc != 0:
            raise RuntimeError(error or f"stable release branch is unavailable: {required_ref}")
    rc, raw_tags, error = _bootstrap_capture(
        repo_dir,
        [
            "for-each-ref",
            "--format=%(refname:strip=3)",
            f"{_BOOTSTRAP_MANAGED_TAG_NAMESPACE}/v*",
        ],
    )
    if rc != 0:
        raise RuntimeError(error or "could not list official release tags")
    candidates = []
    for tag in raw_tags.splitlines():
        match = _BOOTSTRAP_RELEASE_TAG_RE.fullmatch(tag.strip())
        if match:
            candidates.append((tuple(int(part) for part in match.groups()), tag.strip()))
    for _version, tag in sorted(candidates, reverse=True):
        tag_ref = f"{_BOOTSTRAP_MANAGED_TAG_NAMESPACE}/{tag}"
        rc, sha, _error = _bootstrap_capture(
            repo_dir, ["rev-parse", "--verify", f"{tag_ref}^{{commit}}"]
        )
        if rc != 0 or not sha:
            continue
        if all(
            _bootstrap_capture(
                repo_dir, ["merge-base", "--is-ancestor", sha, release_ref]
            )[0] == 0
            for release_ref in (main_ref, qa_ref)
        ):
            return tag_ref
    raise RuntimeError("no shared stable vX.Y.Z release exists on main and ouroboros-stable")


def _bootstrap_has_pending_update(repo):
    # Caller holds managed_update.lock. An arm that already passed its lock probe still
    # owns git-bootstrap.lock until it publishes the pointer; any later arm sees our flock.
    git_dir = repo / ".git"
    if git_dir.is_file():  # a linked checkout keeps its adoption pointer in its own Git directory
        rc, path, error = _bootstrap_capture(repo, ["rev-parse", "--absolute-git-dir"])
        if rc or not path:
            raise RuntimeError(error or "Cannot locate the checkout's Git directory.")
        git_dir = pathlib.Path(path)
    marker = git_dir / "ouroboros-managed.json"
    if marker.is_file():
        try:
            meta = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = None
        if (isinstance(meta, dict) and meta.get("colab_source_mode") is True and "managed_repo_dir" in meta
                and (not (repo / ".git").is_dir() or git_dir.is_symlink() or marker.is_symlink()
                     or meta["managed_repo_dir"] != str(repo.resolve(strict=True)))):
            raise RuntimeError("Managed update belongs to another Colab checkout. Return to its original folder "
                               "or use a separate clean installation; leave this copy intact.")
    return (git_dir.exists() and os.path.lexists(DATA_DIR / "locks" / "git-bootstrap.lock") or
            any(os.path.lexists(git_dir / name) for name in
                ("ouroboros-body-adoption", "ouroboros-update-tx.json", "ouroboros-update-intent.json")))


def _read_drive_settings():
    # (present, document), read on every launch: a rerun of this cell must not write an earlier
    # read over what the app saved since. A file we cannot read is never overwritten.
    try:
        raw = _settings_file.read_text(encoding="utf-8")
    except FileNotFoundError:
        return False, {}
    except OSError as exc:
        raise RuntimeError(f"Cannot read {_settings_file}: {exc}. Check that Drive is mounted; "
                           "the file was left as is.") from exc
    try:
        document = json.loads(raw)
    except ValueError:
        document = None
    if not isinstance(document, dict):
        raise RuntimeError(f"{_settings_file} is not a settings document. Fix or move it, then rerun "
                           "this cell; it was left as is.")
    return True, document


def _publish_drive_settings(settings, expected):
    # The app's Save takes the settings lock and no Apply lock. The owner's writer proves the
    # document unchanged under that same lock, immediately before its bytes land.
    from ouroboros.config import DATA_DIR as CHECKOUT_DATA_DIR, SETTINGS_PATH
    from ouroboros.gateway.owner_settings import _owner_write_settings
    from ouroboros.launch_roots import same_location

    if not same_location(_settings_file, SETTINGS_PATH):
        raise RuntimeError(f"This checkout resolves its settings at {SETTINGS_PATH}, not {_settings_file}; "
                           "nothing was written.")
    if not same_location(DATA_DIR, CHECKOUT_DATA_DIR):
        raise RuntimeError(f"This checkout resolves its data root at {CHECKOUT_DATA_DIR}, not {DATA_DIR}; "
                           "nothing was written.")

    def unchanged():
        try:
            current = _read_drive_settings()
        except RuntimeError as exc:
            return str(exc)
        return "" if current == expected else ("Settings changed while this cell ran; the saved file was left "
                                               "as is. Rerun this cell to launch with them.")

    # The writer uses the bound data root by default; a retained checkout may predate drive_root.
    _owner_write_settings(dict(settings), authored_keys=tuple(settings), allow_context_lowering=True,
                          allow_safety_lowering=True, precondition=unchanged)
    return _settings_file


def _launch_channel(document):
    # A channel variable this cell finds set is a launch choice; otherwise the one Drive saved last.
    channel = str(os.environ["OUROBOROS_UPDATE_CHANNEL"] if "OUROBOROS_UPDATE_CHANNEL" in os.environ
                  else document.get("OUROBOROS_UPDATE_CHANNEL") or "stable").strip().lower()
    return channel if channel in _bootstrap_branches else "stable"


@contextmanager
def _bootstrap_update_exclusion():
    # Same Linux flock and file as Apply (supervisor.update_merge.acquire_update_lock).
    # The code we need to import may still be on the other side of the bridge.
    import fcntl

    locks = DATA_DIR / "locks"
    locks.mkdir(exist_ok=True)
    with (locks / "managed_update.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Checkout busy. Let the current update or restart finish, then rerun this cell.") from exc
        except OSError as exc:
            raise RuntimeError(f"Cannot lock checkout: {exc}. Check that Drive is mounted and writable.") from exc
        yield  # close releases the flock; never remove the shared file


@contextmanager
def _fresh_checkout_imports():
    """Use the selected checkout, not an earlier cell's imported app packages.

    Secret collection still runs in the hosted kernel (Colab userdata and
    prompts use its frontend). Restore its previous imports on either exit.
    """
    def app_modules():
        return [name for name in tuple(sys.modules) if name.partition(".")[0] in {"ouroboros", "supervisor"}]

    saved = {name: sys.modules.pop(name) for name in app_modules()}
    try:
        importlib.invalidate_caches()
        yield
    finally:
        for name in app_modules():
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def _bootstrap_checkout(channel):
    # Select importable bytes before loading the runtime helper. Caller holds Apply's lock.
    if not (REPO_DIR / ".git").exists():
        _bootstrap_git(
            ["clone", "--no-checkout", "https://github.com/razzant/ouroboros.git", str(REPO_DIR)],
        )
        _initial_source_ref = f"origin/{_bootstrap_branches[channel]}"
        if channel == "stable":
            _bootstrap_git(
                [
                    "fetch",
                    "origin",
                    "+refs/heads/*:refs/remotes/origin/*",
                    f"+refs/tags/*:{_BOOTSTRAP_MANAGED_TAG_NAMESPACE}/*",
                ],
                cwd=REPO_DIR,
            )
            _initial_source_ref = _bootstrap_stable_ref(REPO_DIR)
        if not _bootstrap_ref_has_constitution(REPO_DIR, _initial_source_ref):
            raise RuntimeError(
                f"official update target lacks a non-empty regular BIBLE.md: {_initial_source_ref}"
            )
        _bootstrap_git(["checkout", "--detach", _initial_source_ref], cwd=REPO_DIR)
    elif not (REPO_DIR / "ouroboros" / "update_channels.py").is_file():
        # Pre-channel Colab already followed ouroboros. Leave a dirty/conflicting
        # checkout intact and pin the exact fetched commit before advancing it.
        bridge_ref = "refs/ouroboros-colab/pre-channel"
        _bootstrap_git(
            ["fetch", "--no-tags", "--no-write-fetch-head", "https://github.com/razzant/ouroboros.git",
             f"+refs/heads/ouroboros:{bridge_ref}"],
            cwd=REPO_DIR,
        )
        rc, target, error = _bootstrap_capture(REPO_DIR, ["rev-parse", "--verify", f"{bridge_ref}^{{commit}}"])
        if rc or not target or not _bootstrap_ref_has_constitution(REPO_DIR, target):
            raise RuntimeError(error or f"official update target lacks a non-empty regular BIBLE.md: {bridge_ref}")
        subprocess.run(["git", "merge", "--ff-only", target], cwd=REPO_DIR, check=True)

def _colab_launch_options():
    # Only a variable this cell finds set is a launch choice; the rest keep what Drive saved.
    options = {}
    if "TOTAL_BUDGET" in os.environ:
        options["total_budget"] = float(os.environ["TOTAL_BUDGET"])
    if "OUROBOROS_RUNTIME_MODE" in os.environ:
        options["runtime_mode"] = os.environ["OUROBOROS_RUNTIME_MODE"]
    if "OUROBOROS_MAX_WORKERS" in os.environ:
        options["max_workers"] = int(os.environ["OUROBOROS_MAX_WORKERS"])
    if "OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT" in os.environ:
        options["max_active_subagents_per_root"] = os.environ["OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT"]
    return options


def _launch_build_args(present, document):
    seed = {**document, "OUROBOROS_UPDATE_CHANNEL": _launch_channel(document)}
    return dict(_colab_launch_options(), existing=seed, drive_document_present=present)


# %%
REPO_DIR = pathlib.Path("/content/ouroboros_repo")
with _bootstrap_update_exclusion():
    _resume_pending_update = _bootstrap_has_pending_update(REPO_DIR)
    if not _resume_pending_update:
        _bootstrap_channel = _launch_channel(_read_drive_settings()[1])
        _bootstrap_checkout(_bootstrap_channel)
    os.chdir(REPO_DIR)
    sys.path.insert(0, str(REPO_DIR))
    if not _resume_pending_update:
        with _fresh_checkout_imports():
            from ouroboros.colab_bootstrap import clone_or_update_repo
            from ouroboros.update_channels import get_update_branch, normalize_update_channel

            _requested_channel = normalize_update_channel(_bootstrap_channel)
            _source_branch = get_update_branch({"OUROBOROS_UPDATE_CHANNEL": _requested_channel})
            clone_or_update_repo(REPO_DIR, source_branch=_source_branch, local_branch="ouroboros")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "."], check=True)

settings_path = _settings_file
if not _resume_pending_update:
    with _fresh_checkout_imports():
        with _bootstrap_update_exclusion():
            _resume_pending_update = _bootstrap_has_pending_update(REPO_DIR)
            if not _resume_pending_update:
                from ouroboros.colab_bootstrap import collect_colab_secrets
        if not _resume_pending_update:
            secrets = collect_colab_secrets()  # kernel frontend; never hold Apply's lock across a prompt

with _fresh_checkout_imports():
    if not _resume_pending_update:
        with _bootstrap_update_exclusion():
            _resume_pending_update = _bootstrap_has_pending_update(REPO_DIR)
            if not _resume_pending_update:
                # This launch's current document: the build, the write and the launch below read it.
                _drive_settings = _read_drive_settings()
                if _launch_channel(_drive_settings[1]) != _bootstrap_channel:  # the checkout above followed another
                    raise RuntimeError("The update channel changed while this cell ran; nothing was written. "
                                       "Rerun this cell to check out that channel.")
                _build_args = _launch_build_args(*_drive_settings)
                with _fresh_checkout_imports():
                    from ouroboros.colab_bootstrap import build_colab_settings, configure_colab_personal_origin

                    origin_settings = build_colab_settings(dict(secrets), **deepcopy(_build_args))
                    origin_result = configure_colab_personal_origin(REPO_DIR, DATA_DIR, origin_settings)
                # A personal FF can change defaults, the writer and the launch ABI. Bind them before unlocking,
                # with this deployment's roots (export_colab_env's values), so its own writer owns the file.
                os.environ.update({"OUROBOROS_APP_ROOT": str(DATA_DIR.parent), "OUROBOROS_DATA_DIR": str(DATA_DIR),
                                   "OUROBOROS_SETTINGS_PATH": str(_settings_file),
                                   "OUROBOROS_REPO_DIR": str(REPO_DIR)})
                from ouroboros.colab_bootstrap import (
                    build_colab_settings,
                    ensure_native_telegram_live,
                    export_colab_env,
                    masked_secret_status,
                    server_command,
                )

                resolved_repo = (origin_result.get("repo") or "") if origin_result.get("ok") else ""
                settings = build_colab_settings(secrets, github_repo=resolved_repo, **deepcopy(_build_args))
                # A Save made during the origin fetch would pair with this launch's origin and checkout.
                settings_path = _publish_drive_settings(settings, _drive_settings)
                print("Secrets configured:", masked_secret_status(settings))
                print("Personal origin:", origin_result)
                export_colab_env(REPO_DIR, DATA_DIR, settings_path)
                launch = server_command(REPO_DIR)

    if _resume_pending_update:
        # The inherited checkout may predate this cell. Read its launch ABI in the server
        # child, never in IPython: an armed package entry can re-exec that process.
        launch = [sys.executable, "-c", """import os, sys
from pathlib import Path
repo, data, settings = map(Path, sys.argv[1:])
sys.path.insert(0, str(repo))
from ouroboros.colab_bootstrap import export_colab_env, server_command
export_colab_env(repo, data, settings)
command = server_command(repo)
os.execv(command[0], command)
""", str(REPO_DIR), str(DATA_DIR), str(settings_path)]
    print("Settings:", settings_path)
    server = subprocess.Popen(launch, cwd=str(REPO_DIR), env=os.environ.copy())
    print("Ouroboros server PID:", server.pid)

    # Grant, enable, and configure the bundled native Telegram skill over loopback;
    # the wait for the server's boot ends early if the server process exits.
    if _resume_pending_update:
        print("Checkout transition or lock found. Starting with saved settings; rerun this cell after recovery to change setup.")
    else:
        telegram_status = ensure_native_telegram_live(settings=settings, alive=lambda: server.poll() is None)
        print("Native Telegram:", telegram_status)
        if telegram_status.get("ok") and telegram_status.get("settings_ok"):
            print("Message your Telegram bot now. Your first owner slash command (e.g. /status) registers your chat and asks you to send it once more;")
            print("after that, owner commands like /status and /panic run immediately.")
        elif telegram_status.get("ok"):
            print("Telegram is enabled, but its settings were not applied:", telegram_status.get("warning"))
            print("Set full_access, mirror mode all, and Mini App on in the Telegram skill settings.")
        else:
            print("Native Telegram not live yet:", telegram_status.get("error") or telegram_status)
