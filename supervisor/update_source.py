"""Official managed-update source selection and bounded git network calls."""

from __future__ import annotations

import json
import logging
import os
import pathlib
import re
import subprocess
import time
from typing import Callable, Dict, List, NamedTuple, Optional, Set, Tuple


log = logging.getLogger(__name__)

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
_TAG_FILING_ROUNDS = 3
_FETCH_OPTION_RE = re.compile(r"(?m)^[ \t]+--(?:\[no-\])?(atomic|stdin)(?=[ \t=]|$)")
_FETCH_OPTION_PROBE_TIMEOUT = 10.0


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
    input_data: Optional[bytes] = None,
    binary_output: bool = False,
) -> Tuple[int, str, str]:
    """Run one non-interactive git network command under the shared ceiling.

    ``cwd`` selects the repository the command runs in; the default remains the
    managed system repository. An explicit ``cwd`` must be an existing
    directory — network commands against a caller-selected repository must
    never silently fall back to the system repository. ``base_env`` lets the
    update probe select its own repository environment.

    ``input_data`` selects binary pipes to keep stdin LF on Windows;
    ``binary_output`` keeps the same byte handling without sending stdin.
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
    # ``maintenance.auto=false``: an upkeep Git starts inside a bounded command is killed with it and
    # leaves ``objects/maintenance.lock`` for good (issue #5879); the store's upkeep runs on its own
    # schedule (the body's ``body_git`` job) or outside the app.
    rc, out, err = _g._run_git_process_bounded(
        ["git", "-c", "http.lowSpeedLimit=1024", "-c", "http.lowSpeedTime=30", "-c", "maintenance.auto=false",
         *(arg for setting in config for arg in ("-c", setting)), *args],
        timeout=limit,
        cwd=repo_dir,
        env=env,
        text=input_data is None and not binary_output,
        **({} if input_data is None else {"input_data": input_data}),
    )
    if rc == FETCH_TIMEOUT_RC:
        return rc, "", f"git {' '.join(args[:2])} exceeded {limit:.0f}s and was terminated"
    if isinstance(out, bytes):
        out = out.decode("utf-8", "surrogateescape").rstrip("\r\n")
    else:
        out = str(out or "").strip()
    if isinstance(err, bytes):
        err = err.decode("utf-8", "replace")
    return rc, out, str(err or "").strip()


def managed_fetch_refspecs(remote_name: str, update_channel: str | None = None) -> List[str]:
    """The refs one managed Check/preflight fetch refreshes: the selected feed, never the whole remote.

    Development/QA require one branch tip, and Stable requires ``main`` and ``ouroboros-stable``.
    The optional development line and the tag refspecs are chosen from the advertisement separately.
    """
    from ouroboros.update_channels import get_update_channel, normalize_update_channel

    channel = normalize_update_channel(update_channel) if update_channel else get_update_channel()
    return channel_fetch_refspecs(channel, heads_namespace=f"refs/remotes/{remote_name}")


def _is_version_tag(name: str) -> bool:
    """``vX.Y.Z`` or its canonical pre-release, in the repository's one version grammar (``release_sync.PRE_SUFFIX``)."""
    from ouroboros.tools.release_sync import PRE_SUFFIX

    return re.fullmatch(r"v\d+\.\d+\.\d+" + PRE_SUFFIX, name, re.IGNORECASE) is not None


class ReleaseTagFiling(NamedTuple):
    """What one filing pass did: the tags it created, and the refusal that stopped it.

    ``error`` stays empty when the pass finished its work, a pass with nothing to do included, so
    "no new release tag" is never read as "the copy did not happen".
    """

    created: int = 0
    error: str = ""


def capture_ref_output(cmd: List[str], *, timeout: Optional[float] = None,
                       input_data: Optional[bytes] = None) -> Tuple[int, str, str]:
    """Capture ref data losslessly inside Git plumbing. Only selected names reach text/JSON consumers."""
    from supervisor import git_ops as _g

    rc, out, err = _g._run_git_process_bounded(cmd, timeout=timeout, cwd=_g.current_repo_dir(),
                                              env=_g.host_git_env(), text=False, input_data=input_data)
    return rc, out.decode("utf-8", "surrogateescape").rstrip("\r\n"), err.decode("utf-8", "replace").strip()


def _split_tag_namespaces(raw: str) -> Tuple[Dict[str, str], Set[str]]:
    """One ``for-each-ref`` read split into the managed namespace's tags and the names ``refs/tags`` holds."""
    held: Dict[str, str] = {}
    present: Set[str] = set()
    for line in raw.split("\n"):
        ref, _space, oid = line.removesuffix("\r").partition(" ")
        if ref.startswith("refs/tags/"):
            present.add(ref[len("refs/tags/"):])
        elif ref.startswith(f"{MANAGED_TAG_NAMESPACE}/"):
            held[ref[len(f"{MANAGED_TAG_NAMESPACE}/"):]] = oid
    return held, present


def file_official_release_tags(*, timeout: Optional[float] = None) -> ReleaseTagFiling:
    """Give ``refs/tags`` the official version tags the managed namespace holds and ``refs/tags`` lacks.

    Restore's ``list_versions``, the evolution history's ``list_versions`` and ``git describe`` read
    ``refs/tags`` offline. Both tag kinds pass as they are, an annotated tag's own object included.
    Add-only: a tag already under that name is kept as it is, whoever made it, and a copy outlives a
    release the remote later revokes (the managed namespace, Stable's authority, has dropped it).
    An existing tag under the name (``v1.0.0/notes``) or in another case (``V1.0.0``) takes it too:
    Git refuses the whole batch for either, and on a case-insensitive disk a ``create`` beside a packed
    ``V1.0.0`` succeeds and then answers for that tag.

    Every free name goes into one bounded ``git update-ref --stdin`` batch, so a source with many new
    releases costs one local process rather than one per tag. ``create`` is that transaction's own
    existence check: a name the owner takes between the listing and the write is never replaced — the
    whole batch is refused, the names are read again and the rest is asked for once more, at most
    ``_TAG_FILING_ROUNDS`` passes; a re-read that offers the same names again has nothing new to ask,
    so that refusal — a permission denied included — is returned, not re-asked, and a timeout is never
    repeated. A refused listing or write comes back in ``error``; "nothing to file" does not.

    The listing and every write pass share one monotonic ceiling: each command gets what the clock
    still owes this call, and a spent one is reported in ``error``, never reset to a default. The
    bound covers the commands' own wait, not process teardown or system spawn.
    """
    from ouroboros.update_channels import get_managed_update_fetch_timeout_sec

    deadline = time.monotonic() + float(timeout or get_managed_update_fetch_timeout_sec())
    created, error, refused = 0, "", set()  # refused: the names of the batch that last failed
    spent = "git tag filing spent the check's whole ceiling"
    for _pass in range(_TAG_FILING_ROUNDS):
        spare = deadline - time.monotonic()
        if spare <= 0:
            return ReleaseTagFiling(created, error or spent)
        rc, raw, listing_error = capture_ref_output(
            ["git", "for-each-ref", "--format=%(refname) %(objectname)", f"{MANAGED_TAG_NAMESPACE}/", "refs/tags/"],
            timeout=spare)
        if rc != 0:
            return ReleaseTagFiling(created, listing_error or "git for-each-ref failed")
        held, present = _split_tag_namespaces(raw)
        taken = {name.split("/", 1)[0].casefold() for name in present}  # a release name has no "/"
        wanted = [(name, oid) for name, oid in held.items()
                  if _is_version_tag(name) and name.casefold() not in taken]
        if not wanted:
            return ReleaseTagFiling(created)
        names = {name for name, _oid in wanted}
        if names == refused:
            return ReleaseTagFiling(created, error or "git update-ref did not file the release tags")
        spare = deadline - time.monotonic()
        if spare <= 0:
            return ReleaseTagFiling(created, error or spent)
        rc, _out, error = capture_ref_output(
            ["git", "update-ref", "--stdin"],
            timeout=spare,
            input_data="".join(f"create refs/tags/{name} {oid}\n" for name, oid in wanted).encode("utf-8"),
        )
        if rc == 0:
            return ReleaseTagFiling(created + len(wanted))
        if rc == FETCH_TIMEOUT_RC:
            return ReleaseTagFiling(created, error or "git update-ref timed out")
        refused = names
    return ReleaseTagFiling(created, error or "git update-ref did not file the release tags")


def git_fetch_bounded(remote_name: str, *, timeout: Optional[float] = None,
                      update_channel: str | None = None) -> Tuple[int, str, str]:
    """Refresh the official feed and its tag index; competing checks never reconcile different listings at once."""
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.update_channels import get_managed_update_fetch_timeout_sec
    from supervisor import git_ops as _g

    budget = float(timeout or get_managed_update_fetch_timeout_sec())
    deadline = time.monotonic() + budget

    def left() -> float:
        return deadline - time.monotonic()

    rc, common, err = capture_ref_output(["git", "rev-parse", "--git-common-dir"], timeout=budget)
    if rc:
        if rc == FETCH_TIMEOUT_RC:
            return rc, "", f"git rev-parse exceeded the managed check ceiling ({budget:g}s)"
        return rc, "", err or "could not locate the managed Git directory"
    # An expected-old delete cannot detect another Check confirming the *same* OID after our advertisement.
    # Serialize only this mirror, in the Git common directory shared by linked worktrees.
    path = _g.current_repo_dir() / common / "ouroboros-managed-fetch.lock"
    spare = left()
    if spare <= 0:
        return FETCH_TIMEOUT_RC, "", "git managed update check used its whole ceiling before locking"
    try:
        lock = acquire_exclusive_file_lock(path, timeout_sec=spare, owner_aware_stale=True)
    except OSError as exc:
        return 1, "", f"could not open the managed update check lock: {exc}"
    if lock is None:
        return ((FETCH_TIMEOUT_RC, "", "git managed update check used its whole ceiling waiting for another check")
                if left() <= 0 else (1, "", "could not acquire the managed update check lock"))
    try:
        return _refresh_managed_refs(remote_name, update_channel, left)
    finally:
        release_exclusive_file_lock(path, lock)


def _delete_managed_tags(previous: Dict[str, str], names: Set[str], left: Callable[[], float]) -> Tuple[int, str]:
    """Delete ``names`` from the managed tag index, each only at a value of the locked listing ``previous``.

    Names held in one case share one transaction at their listed values. Spellings of one name in different
    cases (an upstream case-only rename) each get their own: on a case-insensitive disk their lock files
    collide, and a loose spelling answers for a packed one, so Git compares against the loose value. Such a
    name is deleted at the value it resolves to now if that is one of its spellings' listed values (removing
    the loose file too), else at its own listed value, which Git refuses for a moved ref. A spelling that no
    longer resolves went with an earlier one.
    """
    spent = "git managed update check used its whole ceiling; the managed tag index was not reconciled"
    spellings: Dict[str, Set[str]] = {}
    for held in previous:
        spellings.setdefault(held.casefold(), set()).add(held)
    alone = {name for name in names if len(spellings[name.casefold()]) == 1}
    steps: List[Dict[str, Optional[str]]] = [{name: previous[name] for name in alone}] if alone else []
    steps += [{name: None} for name in sorted(names - alone)]
    for step in steps:
        if None in step.values():
            [name] = step
            spare = left()
            if spare <= 0:
                return FETCH_TIMEOUT_RC, spent
            rc, now, err = capture_ref_output(
                ["git", "rev-parse", "--verify", "--quiet", f"{MANAGED_TAG_NAMESPACE}/{name}"], timeout=spare)
            if rc == 1:
                continue
            if rc:
                return rc, err or "could not read the managed tag index"
            step = {name: now if now in {previous[s] for s in spellings[name.casefold()]} else previous[name]}
        spare = left()
        if spare <= 0:
            return FETCH_TIMEOUT_RC, spent
        rc, _, err = capture_ref_output(["git", "update-ref", "--stdin"], timeout=spare, input_data="".join(
            f"option no-deref\ndelete {MANAGED_TAG_NAMESPACE}/{name} {oid}\n"
            for name, oid in sorted(step.items())).encode("utf-8", "surrogateescape"))
        if rc:
            return rc, err or "could not reconcile the managed tag index"
    return 0, ""


def _refresh_managed_refs(remote_name: str, update_channel: str | None,
                          left: Callable[[], float]) -> Tuple[int, str, str]:
    """One advertisement and one exact-name fetch under the same deadline.

    Disable user refmaps, tag following and pruning. Clear only obsolete spellings and legacy nested
    names that alias a destination before transfer; reconcile other stale releases after success.
    Without ``--stdin`` pass the same refspecs as arguments; without ``--atomic`` give up all-or-none
    transfer updates. No retries on failure or expiry, including a tag that disappears during fetch.
    """
    from ouroboros.update_channels import UPDATE_CHANNEL_BRANCHES

    feed = managed_fetch_refspecs(remote_name, update_channel)
    branch = UPDATE_CHANNEL_BRANCHES["development"]
    line = f"refs/heads/{branch}"
    spent = "git managed update check used its whole ceiling"
    spare = left()
    if spare <= 0:
        return FETCH_TIMEOUT_RC, "", spent
    rc, listing, err = _git_network_bounded(
        ["ls-remote", "--refs", remote_name, line, "refs/tags/v*"], timeout=spare, input_data=b"")
    if rc != 0:
        return rc, "", err
    listed = {row.rstrip("\r").partition("\t")[2] for row in listing.split("\n")}
    development = f"+{line}:refs/remotes/{remote_name}/{branch}"
    if line in listed and development not in feed:
        feed.append(development)
    tags = {ref[len("refs/tags/"):] for ref in listed
            if ref.startswith("refs/tags/") and _is_version_tag(ref[len("refs/tags/"):])}
    specs = [*feed, *(f"+refs/tags/{name}:{MANAGED_TAG_NAMESPACE}/{name}" for name in sorted(tags))]

    spare = left()
    if spare <= 0:
        return FETCH_TIMEOUT_RC, "", f"{spent}; nothing was fetched"
    rc, usage, err = capture_ref_output(["git", "fetch", "-h"], timeout=min(spare, _FETCH_OPTION_PROBE_TIMEOUT))
    if rc not in (0, 129) or not usage.startswith("usage: git fetch "):
        return rc or 1, "", err or "could not read git fetch options"
    options = set(_FETCH_OPTION_RE.findall(usage))
    cmd = ["fetch", "--quiet", "--no-tags", "--no-prune", "--no-prune-tags", "--refmap="]
    if "atomic" in options:
        cmd.append("--atomic")
    spare = left()
    if spare <= 0:
        return FETCH_TIMEOUT_RC, "", f"{spent}; nothing was fetched"
    rc, raw, err = capture_ref_output(
        ["git", "for-each-ref", "--format=%(refname) %(objectname)", f"{MANAGED_TAG_NAMESPACE}/"], timeout=spare)
    if rc:
        return rc, "", err or "could not read the managed tag index"
    previous, _present = _split_tag_namespaces(raw)
    # Old wildcard fetches could leave nested refs that block the parent even in packed-refs.
    # On a case-insensitive volume, fetching a renamed ref can write the old spelling instead.
    # Never choose between two spellings the source actually advertises.
    release_names = {name.casefold() for name in tags}
    absent = previous.keys() - tags
    blockers = {name for name in absent if name.split("/", 1)[0].casefold() in release_names}
    rc, err = _delete_managed_tags(previous, blockers, left)
    if rc:
        return rc, "", err

    spare = left()
    if spare <= 0:
        return FETCH_TIMEOUT_RC, "", f"{spent}; nothing was fetched"
    if "stdin" in options:
        rc, out, fetch_error = _git_network_bounded(
            [*cmd, "--stdin", remote_name], timeout=spare, input_data=("\n".join(specs) + "\n").encode("utf-8"))
    else:
        rc, out, fetch_error = _git_network_bounded(
            [*cmd, remote_name, *specs], timeout=spare, binary_output=True)
    if rc:
        return rc, out, fetch_error
    # The locked snapshot predates this exact-name fetch: it can only add listed names.
    # Other stale releases stay until success; a failed reconciliation cannot certify freshness.
    if left() <= 0:
        return FETCH_TIMEOUT_RC, "", f"{spent}; the managed tag index was not reconciled"
    stale = {name for name in absent - blockers if _is_version_tag(name)}
    rc, err = _delete_managed_tags(previous, stale, left)
    if rc:
        return rc, "", err
    spare = left()
    filing = file_official_release_tags(timeout=spare) if spare > 0 else ReleaseTagFiling(error=spent)
    if filing.error:
        log.warning("official release tags were not filed into refs/tags: %s", filing.error)
    return 0, out, fetch_error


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
    from ouroboros.git_observation import local_git_objects

    with local_git_objects():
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
    from ouroboros.git_observation import host_git_env
    from supervisor import git_ops as _g

    rc, out, err = _g._run_git_process_bounded(cmd, timeout=_PROBE_TIMEOUT_SEC,
                                              env=host_git_env(_probe_env()), text=False)
    return rc, out.decode("utf-8", "surrogateescape").rstrip("\r\n"), err.decode("utf-8", "replace").strip()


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
    from ouroboros.git_observation import host_git_env, local_git_objects

    with local_git_objects():
        env = host_git_env()
    if extra_objects:
        store = str(extra_objects)
        if os.pathsep in store or store.startswith('"'):
            store = json.dumps(store, ensure_ascii=False)
        prior = env.get("GIT_ALTERNATE_OBJECT_DIRECTORIES")
        env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = f"{prior}{os.pathsep}{store}" if prior else store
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
    capture_refs: Callable[[List[str]], Tuple[int, str, str]] | None = None,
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

    rc, raw_tags, error = (capture_refs or capture)(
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
    for line in raw_tags.split("\n"):
        tag = line.removesuffix("\r")
        match = _RELEASE_TAG_RE.fullmatch(tag)
        if match:
            candidates.append((tuple(int(part) for part in match.groups()), tag))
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
