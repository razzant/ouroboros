"""Official managed-update source selection and bounded git network calls."""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
from typing import Callable, Dict, List, Optional, Tuple


FETCH_TIMEOUT_RC = 124
MANAGED_TAG_NAMESPACE = "refs/ouroboros-managed/tags"
# The 6 h background update probe keeps what it fetches in its own bare Git, one per installation, under
# the installation's data (``state/update-probe.git``). Objects shared with the serving checkout's store
# would be lost to a maintenance of that store that cannot see the probe's refs; borrowing the serving
# store for the fetch is what this layout replaces.
PROBE_DIR_RELATIVE = pathlib.Path("state") / "update-probe.git"
PROBE_BRANCH_NAMESPACE = "refs/heads"
PROBE_TAG_NAMESPACE = "refs/tags"
_PROBE_TIMEOUT_SEC = 60.0
_RELEASE_TAG_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


def official_ref_has_constitution(
    ref: str, *, repo_dir: os.PathLike[str] | str | None = None
) -> bool:
    """Whether *ref* contains the non-empty regular ``BIBLE.md`` required by P4."""
    from ouroboros.git_selection import selected_git

    if repo_dir is None:
        from supervisor import git_ops as _g

        repo_dir = _g.REPO_DIR
    try:
        result = subprocess.run(
            [selected_git(), "ls-tree", "-l", ref, "--", "BIBLE.md"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return False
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


def _git_network_bounded(
    args: List[str],
    *,
    timeout: Optional[float] = None,
    cwd: os.PathLike[str] | str | None = None,
    config: tuple[str, ...] | list[str] = (),
    base_env: Optional[Dict[str, str]] = None,
) -> Tuple[int, str, str]:
    """Run one non-interactive git network command under the shared ceiling.

    ``cwd`` selects the repository the command runs in; the default remains the
    managed system repository. An explicit ``cwd`` must be an existing
    directory — network commands against a caller-selected repository must
    never silently fall back to the system repository. ``base_env`` replaces the inherited
    environment for a command that owns its repository itself (the update probe's); every other
    caller inherits the process environment as before.
    """
    from ouroboros.update_channels import get_managed_update_fetch_timeout_sec
    from supervisor import git_ops as _g

    if cwd is None:
        repo_dir = _g.REPO_DIR
    else:
        repo_dir = pathlib.Path(cwd)
        if not repo_dir.is_dir():
            return 127, "", f"git cwd is not a directory: {repo_dir}"
    limit = float(timeout or get_managed_update_fetch_timeout_sec())
    env = {**(os.environ if base_env is None else base_env), "LC_ALL": "C", "LANG": "C", "GIT_TERMINAL_PROMPT": "0"}
    rc, out, err = _g._run_git_process_bounded(
        ["git", "-c", "http.lowSpeedLimit=1024", "-c", "http.lowSpeedTime=30",
         *(arg for setting in config for arg in ("-c", setting)), *args],
        timeout=limit,
        cwd=repo_dir,
        env=env,
        text=True,
    )
    if rc == FETCH_TIMEOUT_RC:
        return rc, "", f"git {' '.join(args[:2])} exceeded {limit:.0f}s and was terminated"
    return rc, str(out or "").strip(), str(err or "").strip()


def git_fetch_bounded(remote_name: str, *, timeout: Optional[float] = None) -> Tuple[int, str, str]:
    """Fetch the official remote under one cross-platform wall-clock ceiling."""
    return _git_network_bounded(
        [
            "fetch",
            "--quiet",
            remote_name,
            f"+refs/heads/*:refs/remotes/{remote_name}/*",
            f"+refs/tags/*:{MANAGED_TAG_NAMESPACE}/*",
        ],
        timeout=timeout,
    )


def channel_fetch_refspecs(channel: str, *, heads_namespace: str, tags_namespace: str | None = None) -> list[str]:
    """Select this feed's heads and, when requested, its release-tag namespace."""
    from ouroboros.update_channels import UPDATE_CHANNEL_BRANCHES

    branches = [UPDATE_CHANNEL_BRANCHES[channel]]
    if channel == "stable":  # a release must also be reachable from QA
        branches.append(UPDATE_CHANNEL_BRANCHES["qa"])
    specs = [f"+refs/heads/{branch}:{heads_namespace}/{branch}" for branch in branches]
    if tags_namespace:
        specs.append(f"+refs/tags/v*:{tags_namespace}/v*")
    return specs


def probe_git_dir() -> pathlib.Path:
    """The background update probe's own bare Git: one per installation, never inside a checkout."""
    from supervisor import git_ops as _g

    return _g.current_drive_root() / PROBE_DIR_RELATIVE


def probe_objects_dir() -> Optional[pathlib.Path]:
    """The probe store's objects while that store exists, else ``None`` (nothing to lend a read)."""
    objects = probe_git_dir() / "objects"
    return objects if objects.is_dir() else None


def _probe_git(args: List[str]) -> Tuple[int, str, str]:
    """One bounded read in the probe's own store. ``args`` are the words after ``git``."""
    return _run_in_probe_store(["git", f"--git-dir={probe_git_dir()}", *args])


def _probe_env() -> Dict[str, str]:
    """The host's environment without repository-location variables, through the existing
    ``subagent_worktrees._host_env``. Each of the probe's commands names its own store on the command
    line, so a leaked ``GIT_DIR`` does not redirect it; a leaked ``GIT_OBJECT_DIRECTORY`` inherited
    would make every fetch fail and the probe publish nothing. Network settings are not location
    and stay."""
    from ouroboros import subagent_worktrees as _sw

    return _sw._host_env(LC_ALL="C", LANG="C", GIT_TERMINAL_PROMPT="0")


def _run_in_probe_store(cmd: List[str]) -> Tuple[int, str, str]:
    """One bounded Git process in the probe's own store through the shared tracked runner."""
    from supervisor import git_ops as _g

    rc, out, err = _g._run_git_process_bounded(cmd, timeout=_PROBE_TIMEOUT_SEC, env=_probe_env(), text=True)
    return rc, str(out or "").strip(), str(err or "").strip()


def read_serving_git(
    cmd: List[str], *, extra_objects: Optional[os.PathLike[str] | str] = None, no_fetch: bool = False,
) -> Tuple[int, str, str]:
    """One read in the serving checkout. With ``extra_objects`` only this child process also sees that
    object directory (the update probe's) and can never fetch a missing object.

    The directory is lent to reads on purpose, never to writers: a fetch that saw the probe's objects
    would record install refs over objects this installation does not hold. The serving checkout's own
    alternates, if any, stay in force beside the lent one."""
    from supervisor import git_ops as _g

    if not extra_objects and not no_fetch:
        return _g.git_capture(cmd)
    from ouroboros.git_observation import host_git_env

    env = host_git_env()
    if extra_objects:
        store = str(extra_objects)
        if os.pathsep in store or store.startswith('"'):
            store = json.dumps(store, ensure_ascii=False)
        prior = env.get("GIT_ALTERNATE_OBJECT_DIRECTORIES")
        env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = f"{prior}{os.pathsep}{store}" if prior else store
    env["GIT_NO_LAZY_FETCH"] = "1"
    rc, out, err = _g._run_git_process_bounded(
        cmd, timeout=None, cwd=_g.current_repo_dir(), env=env, text=True,
    )
    return rc, str(out or "").strip(), str(err or "").strip()


def probe_readers() -> Tuple[Callable[[List[str]], Tuple[int, str, str]], Callable[[List[str]], Tuple[int, str, str]]]:
    """``(probe, serving)`` for facts the background probe discovered. ``probe`` resolves the probe's refs
    in the probe's own Git. ``serving`` reads the checkout and also sees the probe's objects, so the
    local HEAD and a probe-only target can be compared. A fact about the probe's feed is never worth a
    fetch: these reads do not fetch, with or without the store (without it, its evidence is unresolved)."""
    return (lambda cmd: _probe_git(cmd[1:]),  # the resolver's calls start with ``git``
            lambda cmd: read_serving_git(cmd, extra_objects=probe_objects_dir(), no_fetch=True))


def git_fetch_probe_bounded(remote_url: str, *, update_channel: str, timeout: Optional[float] = None) -> Tuple[int, str, str]:
    """Discover only the selected feed into the background update probe's own bare Git.

    Every write of discovery stays there: objects, the feed's refs and ``FETCH_HEAD``. The serving
    checkout's object store, refs, ``FETCH_HEAD`` and config are not touched. The fetch's own
    refspecs select this feed's heads and release tags; heads an earlier feed left in the store
    stay, as negotiation anchors for the next fetch."""
    probe = probe_git_dir()
    if not (probe / "HEAD").is_file():
        try:
            probe.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            return 127, "", "the update probe's own Git could not be created under the data root"
        rc, _out, err = _run_in_probe_store(["git", "init", "--quiet", "--bare", str(probe)])
        if rc != 0:
            return rc, "", err
    return _git_network_bounded(
        [
            f"--git-dir={probe}",
            "fetch", "--quiet", "--no-tags", "--refmap=", "--prune", "--", remote_url,
            *channel_fetch_refspecs(update_channel, heads_namespace=PROBE_BRANCH_NAMESPACE,
                                    tags_namespace=PROBE_TAG_NAMESPACE if update_channel == "stable" else None),
        ],
        timeout=timeout,
        config=("gc.auto=0",),
        base_env=_probe_env(),
    )


def release_tag_version(target_ref: str) -> Optional[Tuple[int, int, int]]:
    """Return the numeric ``(major, minor, patch)`` tuple for a canonical Stable release tag ref, else ``None``."""
    prefix = f"{MANAGED_TAG_NAMESPACE}/"
    if not target_ref.startswith(prefix):
        return None
    match = _RELEASE_TAG_RE.fullmatch(target_ref[len(prefix):])
    if not match:
        return None
    return tuple(int(part) for part in match.groups())


def stable_target_matches(
    remote_name: str,
    target_ref: str,
    target_sha: str,
    *,
    capture: Callable[[List[str]], Tuple[int, str, str]],
    probe_capture: Callable[[List[str]], Tuple[int, str, str]],
) -> bool:
    """Validate one specific published Stable release tag and commit without searching for newer tags.

    The release must agree wherever it is found: in the background probe's own Git (``probe_capture``)
    and in the install refs (``capture``). A tag absent from one is simply
    not evidence there."""
    if not target_sha or release_tag_version(target_ref) is None:
        return False
    tag = target_ref[len(f"{MANAGED_TAG_NAMESPACE}/"):]
    namespaces = [
        (PROBE_TAG_NAMESPACE, f"{PROBE_BRANCH_NAMESPACE}/main", f"{PROBE_BRANCH_NAMESPACE}/ouroboros-stable", probe_capture),
        (MANAGED_TAG_NAMESPACE, f"{remote_name}/main", f"{remote_name}/ouroboros-stable", capture),
    ]
    matched = []
    for tag_ns, main_ref, qa_ref, read in namespaces:
        rc, sha, _err = read(["git", "rev-parse", "--verify", f"{tag_ns}/{tag}^{{commit}}"])
        if rc != 0:
            if read(["git", "rev-parse", "--verify", f"{tag_ns}/{tag}"])[0] == 0:
                return False
            continue
        if sha != target_sha:
            return False
        matched.append((main_ref, qa_ref, read))
    return any(
        all(
            read(["git", "merge-base", "--is-ancestor", target_sha, ref])[0] == 0
            for ref in (main_ref, qa_ref)
        )
        for main_ref, qa_ref, read in matched
    )


def _managed_update_target(update_channel: str | None = None) -> Tuple[str, str, str]:
    """Return the runtime-selected official ref, independent from launcher provenance."""
    from supervisor import git_ops as _g

    managed_meta = _g._read_managed_repo_meta()
    if not managed_meta:
        return "", "", ""
    from ouroboros.update_channels import UPDATE_CHANNEL_BRANCHES, get_update_branch

    remote_name = _g._managed_remote_name(managed_meta)
    remote_branch = get_update_branch() if update_channel is None else UPDATE_CHANNEL_BRANCHES[update_channel]
    target_ref = f"{remote_name}/{remote_branch}" if remote_name and remote_branch else ""
    return remote_name, remote_branch, target_ref


def resolve_managed_update_target(
    remote_name: str,
    remote_branch: str,
    branch_ref: str,
    *,
    update_channel: str,
    capture: Callable[[List[str]], Tuple[int, str, str]],
    probe: bool = False,
) -> Tuple[str, str, str]:
    """Resolve the selected feed to one immutable commit.

    QA and Development follow their branch tips. Stable follows the newest plain
    ``vX.Y.Z`` release whose commit is reachable from both ``main`` and
    ``ouroboros-stable``. This keeps an untagged main commit out of the stable
    feed without creating a second channel-specific updater. When ``probe=True``,
    ``capture`` resolves the feed's refs in the background probe's own Git while
    still returning the canonical feed ``target_ref``.
    """
    if not remote_name or not remote_branch or not branch_ref:
        return "", "", "managed update target is unavailable"
    if str(update_channel or "") != "stable":
        read_ref = f"{PROBE_BRANCH_NAMESPACE}/{remote_branch}" if probe else branch_ref
        rc, sha, error = capture(
            ["git", "rev-parse", "--verify", f"{read_ref}^{{commit}}"]
        )
        return (branch_ref, sha, "") if rc == 0 and sha else ("", "", error or read_ref)

    main_ref = f"{PROBE_BRANCH_NAMESPACE}/main" if probe else f"{remote_name}/main"
    qa_ref = f"{PROBE_BRANCH_NAMESPACE}/ouroboros-stable" if probe else f"{remote_name}/ouroboros-stable"
    tag_ns = PROBE_TAG_NAMESPACE if probe else MANAGED_TAG_NAMESPACE
    for required_ref in (main_ref, qa_ref):
        rc, _sha, error = capture(
            ["git", "rev-parse", "--verify", f"{required_ref}^{{commit}}"]
        )
        if rc != 0:
            return "", "", error or f"stable release branch is unavailable: {required_ref}"

    rc, raw_tags, error = capture(
        [
            "git",
            "for-each-ref",
            f"--format=%(refname:strip={tag_ns.count('/') + 1})",  # the bare vX.Y.Z under this namespace
            f"{tag_ns}/v*",
        ]
    )
    if rc != 0:
        return "", "", error or "could not list release tags"
    candidates = []
    for tag in raw_tags.splitlines():
        match = _RELEASE_TAG_RE.fullmatch(tag.strip())
        if match:
            candidates.append((tuple(int(part) for part in match.groups()), tag.strip()))
    candidates.sort(reverse=True)

    for _version, tag in candidates:
        read_tag_ref = f"{tag_ns}/{tag}"
        rc, sha, _error = capture(
            ["git", "rev-parse", "--verify", f"{read_tag_ref}^{{commit}}"]
        )
        if rc != 0 or not sha:
            continue
        present_in_both = True
        for release_branch_ref in (main_ref, qa_ref):
            ancestor_rc, _out, _ancestor_error = capture(
                ["git", "merge-base", "--is-ancestor", sha, release_branch_ref]
            )
            if ancestor_rc != 0:
                present_in_both = False
                break
        if present_in_both:
            return f"{MANAGED_TAG_NAMESPACE}/{tag}", sha, ""
    return "", "", "no shared stable vX.Y.Z release exists on main and ouroboros-stable"
