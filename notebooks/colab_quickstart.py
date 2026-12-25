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


def _bootstrap_git_dir(repo):
    return _checkout_guard["_checked_git_dir"](repo, os, subprocess)


# The notebook and its recovery child both run before they can rely on a helper
# from the selected (possibly older) checkout. Keep one guard for those two entries.
_COLAB_CHECKOUT_PROOF = '''def _checked_git_dir(repo, os, subprocess):
    from pathlib import Path
    import stat

    overrides = ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
                 "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_CONFIG", "GIT_NAMESPACE", "GIT_SHALLOW_FILE")
    refusal = "Stopped before starting: the Colab Git checkout could not be verified"
    if present := [key for key in overrides if key in os.environ]:
        raise RuntimeError(f"{refusal} (Git repository overrides: {', '.join(present)}).")
    marker = repo / ".git"
    try:
        mode = marker.lstat().st_mode
    except FileNotFoundError:
        return marker  # the first cell may make a fresh clone, but never through a broken gitfile

    def read_path(args, *, optional=False):
        result = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, check=False, timeout=5,
                                env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""})
        if optional and result.returncode == 1:
            return ""
        if result.returncode or not result.stdout.endswith(b"\\n"):
            raise ValueError(f"Git could not answer {args[0]} (exit {result.returncode})")
        return os.fsdecode(result.stdout.removesuffix(b"\\n").removesuffix(b"\\r") if os.name == "nt"
                           else result.stdout.removesuffix(b"\\n"))

    try:
        regular, directory = stat.S_ISREG(mode), stat.S_ISDIR(mode)
        if not (regular or directory) or marker.resolve() != repo.resolve() / ".git":
            raise ValueError(".git is not a local directory or gitfile")
        if directory and any(os.path.lexists(marker / name) for name in
                             ("commondir", "ouroboros-source-bootstrap-pending")):
            raise ValueError("the local Git metadata redirects or its setup is incomplete")
        if not Path(read_path(["rev-parse", "--show-toplevel"])).samefile(repo):
            raise ValueError("Git found another worktree")
        git_dir = Path(read_path(["rev-parse", "--absolute-git-dir"]))
        if directory and not git_dir.samefile(marker):
            raise ValueError("Git found another administrative directory")
        if regular:
            backlink = git_dir / "gitdir"
            if os.path.lexists(backlink):
                if not stat.S_ISREG(backlink.lstat().st_mode):
                    raise ValueError("the Git backlink is not a regular file")
                with backlink.open("rb") as stream:
                    raw = stream.read(65537)
                bound = bool(0 < len(raw) <= 65536 and (git_dir / os.fsdecode(raw.removesuffix(b"\\n")
                                                           .removesuffix(b"\\r"))).samefile(marker))
            else:
                worktree = read_path(["config", "--local", "--path", "--get", "core.worktree"], optional=True)
                bound = bool(worktree and (git_dir / worktree).samefile(repo))
            if not bound:
                raise ValueError("the gitfile does not bind back to this checkout")
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"{refusal}: {exc}.") from exc
    return git_dir
'''
_checkout_guard = {}
exec(_COLAB_CHECKOUT_PROOF, _checkout_guard)  # the same bundled source the recovery child executes before imports


_UPDATE_MARKERS = ("ouroboros-update-tx.json", "ouroboros-update-intent.json")
_ADOPTION_POINTER = "ouroboros-body-adoption"
_SWITCH_INTENT = "state/switch_intent.json"


def _bootstrap_has_pending_update(repo):
    # Caller holds managed_update.lock. An arm that already passed its lock probe still
    # owns git-bootstrap.lock until it publishes the pointer; any later arm sees our flock.
    git_dir = _bootstrap_git_dir(repo)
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
    # A store switch is saved on Drive alone, so it also outlives a replaced /content.
    switching = _switch_target(DATA_DIR)
    return (git_dir.exists() and (bool(switching) or os.path.lexists(DATA_DIR / "locks" / "git-bootstrap.lock")) or
            any(os.path.lexists(git_dir / name) for name in
                (_ADOPTION_POINTER, *_UPDATE_MARKERS)))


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


def _read_drive_settings(*, with_digest=False):
    # (present, document), read on every launch: a rerun of this cell must not write an earlier
    # read over what the app saved since. A file we cannot read is never overwritten.
    try:
        raw = _settings_file.read_bytes()
    except FileNotFoundError:
        if os.path.lexists(_settings_file):
            raise RuntimeError(f"Cannot read {_settings_file}; it was left as is.") from None
        return ((False, {}), "absent") if with_digest else (False, {})
    except OSError as exc:
        raise RuntimeError(f"Cannot read {_settings_file}: {exc}. Check that Drive is mounted; "
                           "the file was left as is.") from exc
    try:
        document = json.loads(raw.decode("utf-8"))
    except ValueError:
        document = None
    if not isinstance(document, dict):
        raise RuntimeError(f"{_settings_file} is not a settings document. Fix or move it, then rerun "
                           "this cell; it was left as is.")
    if with_digest:
        from hashlib import sha256

        return (True, document), sha256(raw).hexdigest()
    return True, document


def _publish_drive_settings(settings, expected, *, keep_local=False, local_confirmation=""):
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
        if current != expected:
            return "Settings changed while this cell ran; the saved file was left as is. Rerun this cell to launch with them."
        # Replay a choice already saved on Drive, under the very lock that a new confirmation takes.
        if keep_local:
            recorded = _keep_code_here(REPO_DIR)
            if recorded and local_confirmation:
                print(local_confirmation, flush=True)
        return ""

    # The writer uses the bound data root by default; a retained checkout may predate drive_root.
    _owner_write_settings(dict(settings), authored_keys=tuple(settings), allow_context_lowering=True,
                          allow_safety_lowering=True, precondition=unchanged)
    return _settings_file


def _launch_channel(document):
    # A channel variable this cell finds set is a launch choice; otherwise the one Drive saved last.
    channel = str(os.environ["OUROBOROS_UPDATE_CHANNEL"] if "OUROBOROS_UPDATE_CHANNEL" in os.environ
                  else document.get("OUROBOROS_UPDATE_CHANNEL") or "stable").strip().lower()
    return channel if channel in _bootstrap_branches else "stable"


def _bootstrap_checkout(channel):
    # Select importable bytes before loading the runtime helper. Caller holds Apply's lock.
    if not os.path.lexists(REPO_DIR / ".git"):
        _bootstrap_git(
            ["clone", "--no-checkout", "https://github.com/razzant/ouroboros.git", str(REPO_DIR)],
        )
        if not _bootstrap_git_dir(REPO_DIR).is_dir():
            raise RuntimeError("The Colab clone did not create its own Git metadata.")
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


def _read_boot_object(path):
    from hashlib import sha256

    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        if not os.path.lexists(path):
            return {}, "absent"
        raise RuntimeError(f"Stopped before starting: cannot read {path}. It was left as is.") from None
    try:
        document = json.loads(raw)
        if isinstance(document, dict):
            return document, sha256(raw).hexdigest()
    except (ValueError, UnicodeError):
        pass
    raise RuntimeError(f"Stopped before starting: cannot read {path}. It was left as is.")


_COMMIT_ID = r"[0-9a-f]{40}(?:[0-9a-f]{24})?"


def _switch_target(data_dir):
    path = data_dir / _SWITCH_INTENT
    switch, digest = _read_boot_object(path)
    target = switch.get("target_sha")
    if digest != "absent" and not (isinstance(target, str) and re.fullmatch(_COMMIT_ID, target)):
        raise RuntimeError(f"Stopped before starting: {path} names no version to switch to. It was left as is.")
    return target


def _code_copy_git(repo, *args, timeout=5):
    # Local objects only, also in a partial clone. No object replacement or ref changes.
    return subprocess.run(["git", "--no-replace-objects", *args], cwd=str(repo), capture_output=True, text=True,
                          check=False, timeout=timeout, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0",
                                                      "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""})


def _code_copy_waits(read_source, *, pending=False):
    """Read startup capability, never import a rollback tree to ask what it would do."""
    import ast

    body = ast.parse(read_source("ouroboros/colab_bootstrap.py")).body
    marker = ast.parse("CODE_COPY_WAITS_FOR_CHOICE = True").body[0]
    if any(ast.dump(node) == ast.dump(marker) for node in body):
        return True
    if not pending:
        return False
    # Older Colab-aware releases never advertised the capability. Recognize only
    # their update-specific gate, not a token, tag, file name or version number.
    expected = ast.parse("""from supervisor import git_ops_updates
colab = git_ops_updates.colab_checkout_kind(REPO_DIR)
if colab != "foreign" and not (colab and git_ops_updates.colab_update_pending(REPO_DIR)):
    setup_remote_if_configured(settings, log)
""").body
    for node in ast.parse(read_source("server.py")).body:
        if isinstance(node, ast.FunctionDef) and node.name == "_bootstrap_supervisor_repo":
            statements = [ast.dump(stmt) for stmt in node.body]
            proof = [ast.dump(stmt) for stmt in expected]
            calls = sum(isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                        and call.func.id == "setup_remote_if_configured" for call in ast.walk(node))
            return calls == 1 and any(statements[i:i + len(proof)] == proof for i in range(len(statements)))
    return False


_FORKS_FROM_TOKEN = "select or create a GitHub fork from the token"
_PUSHES_KEPT_CODE = "push your code to Git although you chose to keep it here"
_CODE_COPY_PUSH = "ouroboros.codeCopyPush"  # repo_remotes.AUTOMATIC_PUSH_KEY
_LOCAL_COPY_CONFIRMED = ("You chose to keep your code here, so automatic pushes from this checkout are now off. "
                         "Its Git origin was left as is.")
_LOCAL_COPY_LEGACY_WARNING = (
    "Warning: This checkout is set to keep code here and currently has no Git origin, so an older Ouroboros version "
    "cannot push automatically. This launch can run an older or unverified version that does not read "
    "ouroboros.codeCopyPush=false: do not add a Git origin remote until you are running a compatible version."
)


def _code_copy_origin(repo):
    """The fetch and push addresses Git itself uses for `origin`; None when it cannot say, which is not "no origin"."""
    remotes = _code_copy_git(repo, "remote", "-v")
    return None if remotes.returncode else [line for line in remotes.stdout.splitlines()
                                            if line.split()[:1] == ["origin"]]


def _colab_keeps_code_here(repo, kept_on_drive):
    """Treat an unreadable Git choice conservatively, as in the startup check for an existing origin."""
    choice = _code_copy_git(repo, "config", "--local", "--bool", "--get", _CODE_COPY_PUSH)
    return kept_on_drive or (choice.returncode != 1 and choice.stdout.strip() != "true")


def _keep_code_here(repo):
    """Record a choice saved only on Drive where a compatible server looks for it (git_ops_remotes.keep_code_local)."""
    if _code_copy_git(repo, "config", "--local", "--bool", "--get", _CODE_COPY_PUSH, timeout=4).stdout.strip() == "false":
        return False
    if _code_copy_git(repo, "config", "--local", "--replace-all", _CODE_COPY_PUSH, "false", timeout=4).returncode:
        raise RuntimeError("Stopped before starting: Git could not record your choice to keep the code here.")
    return True


def _recovery_copy_risk(repo, data_dir, effect=_FORKS_FROM_TOKEN):
    """Describe only a GitHub effect the startup or this interrupted transition can reach."""
    git_dir = _bootstrap_git_dir(repo)
    try:
        managed, _ = _read_boot_object(git_dir / "ouroboros-managed.json")
        tx, tx_digest = _read_boot_object(git_dir / _UPDATE_MARKERS[0])
        switching = _switch_target(data_dir)
        # The older gate holds back remote setup during an update, not later pushes to an existing origin.
        pending_guard = (effect == _FORKS_FROM_TOKEN and not (repo / ".git").is_file()
                         and managed.get("colab_source_mode") is True
                         and any(os.path.lexists(git_dir / name) for name in _UPDATE_MARKERS))

        # Package entry may select either side before Python reaches the server.
        if os.path.lexists(git_dir / _ADOPTION_POINTER):
            pointer = (git_dir / _ADOPTION_POINTER).read_text(encoding="utf-8").strip()
            handoff, _ = _read_boot_object(pathlib.Path(pointer) / "handoff.json")
            return_at_entry = [handoff.get("old"), handoff.get("cand")]
        else:
            return_at_entry = []
            if not _code_copy_waits(lambda path: (repo / path).read_text(encoding="utf-8"), pending=pending_guard):
                return f"Before recovery starts, this checkout can {effect}."

        # These phases only restore local work or remove a completed marker. In
        # other phases the writer owns the actual pre-update commit on rollback.
        phase = tx.get("phase")
        cleanup = phase in ("stashing_local_work", "marker_cleanup_retry") or (
            phase != "rolling_back" and bool(tx.get("stash_restore")))
        rollback = [] if cleanup or tx_digest == "absent" else [tx.get("pre_update_sha")]
        # Store-switch entry can consume its marker before the target boots.
        switched = [switching] if switching else []
        for oid, still_pending in [*((oid, pending_guard) for oid in rollback),
                                   *((oid, False) for oid in (*switched, *return_at_entry))]:
            if not isinstance(oid, str) or not re.fullmatch(_COMMIT_ID, oid):
                return "The notebook could not verify the checkout this transition may start."

            def local_source(path):
                result = _code_copy_git(repo, "show", f"{oid}:{path}")
                return result.stdout if result.returncode == 0 else ""

            if not _code_copy_waits(local_source, pending=still_pending):
                return (f"If recovery returns to {oid[:12]}, that version can {effect}. "
                        "Choose a copy before starting, even if recovery might succeed without returning there.")
    except (OSError, ValueError, RuntimeError, SyntaxError, UnicodeError, subprocess.SubprocessError):
        return "The notebook could not verify that starting this checkout and its recovery leaves GitHub alone."
    return ""


def _launch_copy_risk(repo, data_dir, effect, *, recovering):
    if recovering:
        return _recovery_copy_risk(repo, data_dir, effect)
    try:
        waits = _code_copy_waits(lambda path: (repo / path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError):
        return "The notebook could not verify that the selected checkout leaves GitHub alone."
    return "" if waits else f"On startup, the selected version can {effect}."


_GITHUB_LOGIN = "[A-Za-z0-9][A-Za-z0-9_-]{0,38}"  # an Enterprise managed user is name_company


def _code_copy_slug(value, *, allow_bare=True):
    """A GitHub spelling older startup can use without guessing either half of the name."""
    text = str(value or "").strip()
    for prefix in ("https://github.com/", "http://github.com/", "git@github.com:"):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    else:
        if not allow_bare:  # a local origin path such as owner/name is not a GitHub address
            return ""
    text = text.removesuffix(".git").rstrip("/")
    if (re.fullmatch(_GITHUB_LOGIN + r"/[A-Za-z0-9_.-]{1,100}", text)
            and text.split("/")[1] not in (".", "..") and not text.lower().endswith(".git")):
        return text
    return ""


def _preview_colab_copy(token, slug):
    # Same identity as Settings' preview; the selected older checkout may not
    # provide that reader. This bootstrap fallback supports only two fixed GETs.
    from urllib.request import HTTPRedirectHandler, Request, build_opener

    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None  # never replay the key at a redirect destination

    def read(path):
        request = Request("https://api.github.com/" + path, headers={"Authorization": f"Bearer {token}",
                           "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"})
        with build_opener(NoRedirect()).open(request, timeout=15) as response:
            return json.load(response)

    try:
        account = read("user")["login"]
        info = read("repos/" + slug)
        name, visibility, repo_id = info["full_name"], info["visibility"], info["id"]
        if (not re.fullmatch(_GITHUB_LOGIN, account) or not _code_copy_slug(name)
                or name.lower() != slug.lower() or name.lower() == "razzant/ouroboros"
                or visibility not in ("public", "private", "internal") or type(repo_id) is not int or repo_id <= 0
                or (info.get("permissions") or {}).get("push") is False):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise RuntimeError("Stopped before starting: GitHub did not confirm the account and an existing writable "
                           "code copy at that address. No choice was saved.") from None
    return account, name, visibility, repo_id


def _ask_for_colab_copy(token, reason):
    if not token:  # nothing to preview a destination with; a tokenless (SSH) origin stays as it is
        raise RuntimeError(f"Stopped before starting: {reason} Nothing was changed. Set the GITHUB_TOKEN "
                           "environment variable and rerun this cell to confirm an existing code copy, or remove "
                           "the `origin` remote yourself to keep the code here.")
    print(f"Ouroboros has not started. {reason}")
    print("To continue in this runtime, you can save an existing GitHub repository as the code copy on Drive. "
          "Your token and work stay here if you cancel.")
    try:
        entered = input("Existing GitHub repository (owner/name; Enter to cancel): ").strip()
        slug = _code_copy_slug(entered)
        if not slug or entered != slug:
            raise ValueError
        account, name, visibility, repo_id = _preview_colab_copy(token, slug)
        print(f"GitHub account: {account}\nCode copy: github.com/{name} ({visibility})")
        answer = input("Save this destination and start? The server can send your code there. Type CONNECT to confirm: ")
        if answer.strip() != "CONNECT":
            raise ValueError
    except (ValueError, EOFError, KeyboardInterrupt):
        raise RuntimeError("Stopped before starting: no GitHub code copy was chosen. "
                           "Your work, settings and any unfinished update have been kept.") from None
    # A moved/changed/deleted repository after preview is not the same choice.
    if _preview_colab_copy(token, name) != (account, name, visibility, repo_id):
        raise RuntimeError("Stopped before starting: the GitHub repository changed. No choice was saved.")
    return name


def _colab_copy_basis(repo, data_dir):
    from hashlib import sha256

    git_dir = _bootstrap_git_dir(repo)
    head = _code_copy_git(repo, "rev-parse", "--verify", "HEAD^{commit}")
    if head.returncode or not head.stdout.strip():
        raise RuntimeError("Stopped before starting: the Colab checkout could not be identified.")
    markers = [git_dir / name for name in (*_UPDATE_MARKERS, _ADOPTION_POINTER)] + [data_dir / _SWITCH_INTENT]
    return (head.stdout.strip(), *(sha256(path.read_bytes()).hexdigest() if os.path.lexists(path) else None
                                   for path in markers))


def _check_confirmed_copy_target(repo, slug):
    # Older startup understands an explicit slug, but does not check custom
    # fetch/push URLs or address rewrites the way the current Settings door does.
    url = f"https://github.com/{slug}.git"
    # As in repo_remotes.check_github_origin_url: before the remote exists, inspect Git's rewrite rules.
    rules = _code_copy_git(repo, "config", "-z", "--get-regexp", r"^url\..+\.(insteadof|pushinsteadof)$")
    if rules.returncode not in (0, 1):
        raise RuntimeError("Stopped before starting: Git URL rules could not be read. No choice was saved.")
    for entry in rules.stdout.split("\0"):
        key, sep, prefix = entry.partition("\n")
        base = key.removeprefix("url.").rsplit(".", 1)[0]
        if sep and prefix != base and url.startswith(prefix):
            raise RuntimeError("Stopped before starting: Git rewrites that code-copy address. No choice was saved.")
    # It can also leave an existing origin alone and keep pushing there, the clone's official one included,
    # so a remaining origin must be a normal fetch/push pair of the confirmed repository.
    origin = _code_copy_origin(repo)
    addresses = [line.partition("\t")[2].rpartition(" (")[0] for line in origin or ()]
    if origin != [] and [_code_copy_slug(url, allow_bare=False).lower() for url in addresses] != [slug.lower()] * 2:
        raise RuntimeError("Stopped before starting: this checkout has a different Git origin, or Git cannot read it. "
                           "No choice was saved. Rename or remove that remote yourself, then rerun this cell.")
    if _code_copy_git(repo, "config", "--get-all", "remote.origin.pushurl").returncode != 1:
        raise RuntimeError("Stopped before starting: this checkout has a custom Git push address. No choice was saved.")
    return origin


# A one-time startup handoff, not the server's restart argv. The server keeps
# owning managed recovery and can re-exec the old body without losing the choice.
_COLAB_RECOVERY_CHILD = """import json, os, sys
from hashlib import sha256
from pathlib import Path
import subprocess
repo, data, settings = map(Path, sys.argv[1:4])
choice, digest, origin, local_confirmation, keep_local = sys.argv[4:9]
current = sha256(settings.read_bytes()).hexdigest() if settings.exists() else "absent"
if current != digest:
    raise RuntimeError("Stopped before starting: settings changed. Rerun this cell.")
if not _checked_git_dir(repo, os, subprocess).is_dir():
    raise RuntimeError("Stopped before starting: the Colab Git checkout has disappeared. Rerun this cell.")
sys.path.insert(0, str(repo))
from ouroboros.colab_bootstrap import export_colab_env, server_command
export_colab_env(repo, data, settings)
if choice or keep_local:
    from ouroboros.config import DATA_DIR, SETTINGS_PATH, load_settings
    from ouroboros.gateway.owner_settings import _owner_update_settings
    if (DATA_DIR.resolve(), SETTINGS_PATH.resolve()) != (data.resolve(), settings.resolve()):
        raise RuntimeError("Stopped before starting: the saved settings path changed.")
    push_key = "ouroboros.codeCopyPush"
    def git(*args):
        return subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True, check=False)
if keep_local:
    def restore_local(_settings):  # Under the owner writer's lock: a newer confirmation must win.
        def local_config(*args):
            return subprocess.run(["git", "--no-replace-objects", "config", "--local", *args], cwd=str(repo),
                                  capture_output=True, text=True, check=False, timeout=4,
                                  env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""})
        if local_config("--bool", "--get", push_key).stdout.strip() != "false":
            if local_config("--replace-all", push_key, "false").returncode:
                raise RuntimeError("Stopped before starting: Git could not record your choice to keep the code here.")
            if local_confirmation:
                print(local_confirmation, flush=True)
        return None  # This is not a write to the Drive document or a new choice.
    _owner_update_settings(restore_local, expected_digest=digest)
if choice:
    try:
        from ouroboros.gateway.owner_settings import fields_on_saved_document
    except ImportError:  # an earlier writer hands its transform the whole document
        def fields_on_saved_document(fields):
            return lambda saved: {**saved, **fields}
    def origin_changed():  # or cannot be read
        remotes = git("remote", "-v")
        return remotes.returncode or origin != json.dumps([line for line in remotes.stdout.splitlines()
                                                           if line.split()[:1] == ["origin"]])
    if origin_changed():
        raise RuntimeError("Stopped before starting: the Git origin changed. No choice was saved.")
    _owner_update_settings(fields_on_saved_document({"GITHUB_REPO": choice}),
                           expected_digest=digest, authored_keys=("GITHUB_REPO",))
    # The settings in force can also take this name from the environment, so read the saved document itself.
    if not choice == json.loads(settings.read_bytes()).get("GITHUB_REPO") == load_settings().get("GITHUB_REPO"):
        raise RuntimeError("Stopped before starting: the confirmed code copy is not in effect.")
    # Only now does the confirmed copy replace an earlier choice to keep the code here.
    if origin_changed() or git("config", "--local", "--unset-all", push_key).returncode not in (0, 5):
        raise RuntimeError("Stopped before starting: the code copy was saved, but the Git origin changed or Git still "
                           "keeps the code here. Rerun this cell.")
    print(f"Code-copy destination saved: github.com/{choice}. Continuing the update.", flush=True)
command = server_command(repo)
os.execv(command[0], command)
"""


def _start_colab_server(command, env, *, warn_legacy):
    if warn_legacy:
        print(_LOCAL_COPY_LEGACY_WARNING, flush=True)
    return subprocess.Popen(command, cwd=str(REPO_DIR), env=env)


def _colab_launch(secrets, initial_pending):
    approved, approved_basis = "", None
    while True:
        with _bootstrap_update_exclusion():
            recovering = _bootstrap_has_pending_update(REPO_DIR)
            if initial_pending and not recovering:
                raise RuntimeError("The checkout transition changed. Rerun the cell to use its current settings.")
            drive_settings, digest = _read_drive_settings(with_digest=True)
            present, document = drive_settings
            if not recovering and _launch_channel(document) != _bootstrap_channel:
                raise RuntimeError("The update channel changed while this cell ran; nothing was written. "
                                   "Rerun this cell to check out that channel.")
            saved_copy = str(document.get("GITHUB_REPO") or "").strip()
            local_revision = document.get("_github_local_revision")
            kept_here = bool(local_revision and not saved_copy)
            legacy_copy = "" if saved_copy or local_revision else os.environ.get("GITHUB_REPO", "").strip()
            selected_copy = saved_copy or legacy_copy
            token = str((secrets or {}).get("GITHUB_TOKEN") or "").strip() if not recovering else ""
            token = token or str(document.get("GITHUB_TOKEN") or "").strip() or os.environ.get("GITHUB_TOKEN", "").strip()
            local_choice = _colab_keeps_code_here(REPO_DIR, kept_here)
            # Released servers can push to any origin, even without a token. An unusable saved name can still
            # make them search for a fork; compatible servers handle their own valid address forms.
            exposed = local_choice and (bool(token and selected_copy) or _code_copy_origin(REPO_DIR) != [])
            effect = (_PUSHES_KEPT_CODE if exposed
                      else _FORKS_FROM_TOKEN if token and not _code_copy_slug(selected_copy) else "")
            reason = _launch_copy_risk(REPO_DIR, DATA_DIR, effect, recovering=recovering) if effect else ""
            if approved or reason:
                basis = (recovering, reason, digest, token, _colab_copy_basis(REPO_DIR, DATA_DIR))
                if approved and (basis != approved_basis or not reason):
                    raise RuntimeError("Stopped before starting: settings or checkout changed after preview. Rerun the cell.")
            if not reason or approved:
                keep_local = kept_here and not approved
                # An allowed push-risk check already proves support. The older pending gate, however, only
                # proves this launch will not select a fork; it says nothing about adding an origin later.
                warn_legacy = local_choice and not approved and effect != _PUSHES_KEPT_CODE and bool(
                    _launch_copy_risk(REPO_DIR, DATA_DIR, _PUSHES_KEPT_CODE, recovering=recovering))
                local_confirmation = _LOCAL_COPY_CONFIRMED if keep_local and not warn_legacy else ""
                if recovering:
                    confirmed_origin = json.dumps(_check_confirmed_copy_target(REPO_DIR, approved)) if approved else ""
                    launch = [sys.executable, "-c", _COLAB_CHECKOUT_PROOF + _COLAB_RECOVERY_CHILD, str(REPO_DIR), str(DATA_DIR),
                              str(_settings_file), approved, digest, confirmed_origin, local_confirmation,
                              "local_only" if keep_local else ""]
                    # The historical helper imports config before export_colab_env can run.
                    # Bind the same Drive paths before the child imports that helper.
                    env = {**os.environ, "OUROBOROS_APP_ROOT": str(DATA_DIR.parent),
                           "OUROBOROS_REPO_DIR": str(REPO_DIR), "OUROBOROS_DATA_DIR": str(DATA_DIR),
                           "OUROBOROS_SETTINGS_PATH": str(_settings_file)}
                    if local_revision and not saved_copy:
                        env.pop("GITHUB_REPO", None)
                    print("Starting the checkout transition with saved settings.")
                    server = _start_colab_server(launch, env, warn_legacy=warn_legacy)
                    return server, True, document, None, None

                build_args = _launch_build_args(present, document)
                if selected_copy and not approved:  # never restore a prior address instead of the new confirmation
                    with _fresh_checkout_imports():
                        from ouroboros.colab_bootstrap import build_colab_settings, configure_colab_personal_origin

                        draft = build_colab_settings(dict(secrets), github_repo=_code_copy_slug(selected_copy) or selected_copy, **deepcopy(build_args))
                        origin = configure_colab_personal_origin(REPO_DIR, DATA_DIR, draft)
                else:
                    origin = {"ok": True, "message": "No code copy restored", "repo": "", "restored_from_origin": False}

                # A personal fast-forward may change the builder, writer and launch ABI.
                # Bind this deployment before importing that checkout's owner writer.
                os.environ.update({"OUROBOROS_APP_ROOT": str(DATA_DIR.parent), "OUROBOROS_DATA_DIR": str(DATA_DIR),
                                   "OUROBOROS_SETTINGS_PATH": str(_settings_file), "OUROBOROS_REPO_DIR": str(REPO_DIR)})
                from ouroboros.colab_bootstrap import (
                    build_colab_settings, ensure_native_telegram_live, export_colab_env, masked_secret_status,
                    server_command,
                )

                settings = build_colab_settings(secrets, github_repo=approved, **deepcopy(build_args))
                if local_revision:  # older builders may filter out this Drive marker
                    settings["_github_local_revision"] = local_revision
                confirmed_origin = _check_confirmed_copy_target(REPO_DIR, approved) if approved else None
                settings_path = _publish_drive_settings(settings, drive_settings, keep_local=keep_local,
                                                        local_confirmation=local_confirmation)
                if approved:  # as in the recovery child: the saved document and the same origin, then Git's choice
                    if _read_drive_settings()[1].get("GITHUB_REPO") != approved:
                        raise RuntimeError("Stopped before starting: the confirmed code copy is not in effect.")
                    if (_code_copy_origin(REPO_DIR) != confirmed_origin or _code_copy_git(
                            REPO_DIR, "config", "--local", "--unset-all", _CODE_COPY_PUSH).returncode not in (0, 5)):
                        raise RuntimeError("Stopped before starting: the code copy was saved, but the Git origin "
                                           "changed or Git still keeps the code here. Rerun this cell.")
                print("Secrets configured:", masked_secret_status(settings))
                print("Code-copy destination saved:" if approved else "Personal origin:",
                      f"github.com/{approved}" if approved else origin)
                export_colab_env(REPO_DIR, DATA_DIR, settings_path)
                env = os.environ.copy()
                if local_revision and not saved_copy:
                    env.pop("GITHUB_REPO", None)
                server = _start_colab_server(server_command(REPO_DIR), env, warn_legacy=warn_legacy)
                return server, False, settings, origin, ensure_native_telegram_live
        # The notebook frontend and GitHub reads must not hold Apply's lock.
        approved, approved_basis = _ask_for_colab_copy(token, reason), basis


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

secrets = None
if not _resume_pending_update:
    with _fresh_checkout_imports():
        with _bootstrap_update_exclusion():
            _resume_pending_update = _bootstrap_has_pending_update(REPO_DIR)
            if not _resume_pending_update:
                from ouroboros.colab_bootstrap import collect_colab_secrets
        if not _resume_pending_update:
            secrets = collect_colab_secrets()  # kernel frontend; never hold Apply's lock across a prompt

with _fresh_checkout_imports():
    server, _resume_pending_update, settings, origin_result, ensure_native_telegram_live = _colab_launch(secrets, _resume_pending_update)
    print("Settings:", _settings_file)
    print("Ouroboros startup process PID:", server.pid)

    # A recovering start leaves Telegram and other setup to the current server.
    if ensure_native_telegram_live is not None:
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
