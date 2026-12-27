"""Optional personal code-copy remote (`origin`): its choice, its credential and automatic publication to it.

``copy_target_refusal`` and ``publication_refusal`` are the one answer to "is this a personal code copy": preview,
confirmation, boot and Colab restore, the commit and adoption push and the remote leg of stable promotion ask here.

The parent keeps the rebindable module state (``init`` REBINDS REPO_DIR/BRANCH_DEV and friends), the capture plumbing
and the managed-remote probes; ``supervisor.git_ops`` stays the facade of the names it re-exports. Parent members and
rebindable globals are read through the call-time handle ``_go()``, never a from-import, which would freeze the binding
this module saw at import time.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
import logging
import os
import pathlib
import re
import shlex
import subprocess
import urllib.parse
from typing import Iterable, List, Optional, Tuple

from ouroboros.launch_roots import packaged_body
from ouroboros.repo_remotes import (
    AUTOMATIC_PUSH_KEY, PERSONAL_REMOTE_NAME, OriginEndpoints, automatic_push_off, check_github_origin_url,
    github_copy_transport_refusal, github_https_scope as _https_scope, github_repo_slug, github_url_slug,
    is_official_github_repo, is_official_github_url, origin_endpoints, remote_endpoints,
    same_repository, ambiguous_ssh_source,
)


def _go():
    """The parent module, read at call time.

    ``supervisor.git_ops`` owns the rebindable module state (``init`` REBINDS
    REPO_DIR and BRANCH_DEV) and the helpers tests monkeypatch on the parent
    (``git_capture``, ``_has_remote``, the sibling re-exports). Reading them
    through the module keeps one binding: a from-import here would freeze the
    value this module saw at import time.
    """
    from supervisor import git_ops

    return git_ops


# The parent's logger name is pinned so moved log records keep their `%(name)s`
# in server.log/stdout — the same logger object the parent binds.
log = logging.getLogger("supervisor.git_ops")

_GIT_READ_ERRORS = (OSError, RuntimeError, subprocess.SubprocessError)
_APP_CREDENTIAL_USER = "x-access-token"


def _update_source_addresses() -> List[str]:
    """The configured update source as written and as Git resolves its remote (a URL rewrite, a mirror)."""
    managed = remote_endpoints(_go().REPO_DIR, _go()._managed_remote_name())
    return [_go().managed_update_remote_url(), *managed.fetch]


def _is_update_source(url: str, sources: List[str]) -> bool:
    return (is_official_github_url(url) or ambiguous_ssh_source(url, sources)
            or any(same_repository(url, source, _go().REPO_DIR) for source in sources))


def copy_target_refusal(repo_slug: str) -> str:
    """Why a GitHub repository cannot be this installation's personal code copy; "" when it can."""
    if _go()._managed_remote_name() == PERSONAL_REMOTE_NAME:
        return "This origin is the update source of this installation."
    if (is_official_github_repo(repo_slug)
            or _is_update_source(f"https://github.com/{repo_slug}.git", _update_source_addresses())):
        return "The installation's update repository is not a personal code copy."
    return ""


def personal_copy_refusal(target: OriginEndpoints, remote: str = PERSONAL_REMOTE_NAME) -> str:
    """Classify the observed push destination, independently of the owner's local-only choice."""
    if not target.push:
        return "No remote configured"
    if _go()._managed_remote_name() == remote:
        return "No separate code copy configured; use an explicit contribution for the upstream"
    sources = _update_source_addresses()
    if any(_is_update_source(url, sources) for url in target.push):
        return "No separate code copy configured; use an explicit contribution for the upstream"
    return ""


def publication_choice(remote: str = PERSONAL_REMOTE_NAME) -> tuple[OriginEndpoints, str]:
    """Why automatic publication must not push to ``remote``; "" for a personal code copy.

    Judged on the push addresses Git itself would use. A remote the owner set up in Git (another host, a local
    path, an SSH alias) is a code copy like a GitHub one; the update source, however it is spelled, never is.
    """
    try:
        target = remote_endpoints(_go().REPO_DIR, remote)
        if remote != PERSONAL_REMOTE_NAME:
            return target, "Automatic publication uses the personal origin only"
        if refusal := personal_copy_refusal(target, remote):
            return target, refusal
        if automatic_push_off(_go().REPO_DIR):
            return target, "Automatic pushes are off; the code stays on this computer"
        return target, ""
    except _GIT_READ_ERRORS:
        return OriginEndpoints(), "Could not read the code-copy destination"


def publication_refusal(remote: str = PERSONAL_REMOTE_NAME) -> str:
    return publication_choice(remote)[1]


@contextmanager
def _code_copy_lock(path: pathlib.Path, *, timeout: float):
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

    fd = acquire_exclusive_file_lock(path, timeout_sec=timeout, owner_aware_stale=True)
    if fd is None:
        raise RuntimeError("The code-copy destination is in use. Try again.")
    try:
        yield
    finally:
        release_exclusive_file_lock(path, fd)


def _remote_in_use():
    """Pin the named remote for one transfer or reconfiguration without waiting."""
    return _code_copy_lock(_credential_file().with_name("ouroboros-code-copy.lock"), timeout=0)


def _push_personal(args: list[str], expected: OriginEndpoints | None = None) -> tuple[OriginEndpoints | None, int, str]:
    """Choose the first destination under the transfer lock and require that snapshot on subsequent legs."""
    approved = None
    try:
        with _remote_in_use():
            current, refusal = publication_choice()
            if refusal or (expected is not None and current != expected):
                return None, 1, refusal or "The code-copy destination changed."
            try:
                config = personal_transfer_credentials(current.push)
            except ValueError as exc:
                return None, 1, str(exc)
            approved = current
            rc, _out, err = _go()._git_network_bounded(args, config=config)
            if rc == 124 and (duration := re.fullmatch(r"git push (?:--no-follow-tags )?exceeded (\d+)s and was terminated", err)):
                return current, rc, f"Git push exceeded {duration[1]}s"
            return current, rc, f"Git push exited with status {rc}" if rc else ""
    except _GIT_READ_ERRORS:
        return approved, 1, "Git push is unconfirmed." if approved is not None else "The code-copy destination could not be confirmed."


def push_approved(target: OriginEndpoints, args: list[str]) -> tuple[int, str, str]:
    _, rc, err = _push_personal(args, expected=target)
    return rc, "", err


def configure_remote(repo_slug: str, token: str) -> Tuple[bool, str]:
    """Configure origin while storing the token in git credential helper."""
    if not repo_slug or not token:
        return False, "Missing repo slug or token"

    clean_url = f"https://github.com/{repo_slug}.git"

    if _go()._has_remote("origin"):
        rc, _, _err = _go().git_capture(["git", "remote", "set-url", "origin", clean_url])
    else:
        rc, _, _err = _go().git_capture(["git", "remote", "add", "origin", clean_url])
    if rc != 0:
        return False, "Git could not configure the code copy."

    if not _go()._configure_credential_helper(repo_slug, token):
        return False, f"Git's origin is now {repo_slug}, but the token could not be stored for it, so pushes may fail."
    return True, "ok"


def configure_personal_remote(
    repo_slug: str, token: str, *, expected: OriginEndpoints | None = None,
) -> Tuple[bool, str, str]:
    """Apply a confirmed target (``expected``: the origin its preview showed) or restore an existing saved choice;
    never discover a repo. A local-only restore skips configuration and returns no resolved copy."""
    try:
        with _remote_in_use():
            return _configure_personal_remote(repo_slug, token, expected)
    except _GIT_READ_ERRORS:
        return False, "Git could not reserve the code-copy destination. Try again.", ""


def _configure_personal_remote(repo_slug, token, expected):
    slug = github_repo_slug(str(repo_slug or ""))
    if not slug or not token:
        return False, "Missing repo slug or token", ""
    try:
        if expected is None and automatic_push_off(_go().REPO_DIR):
            return True, "Automatic pushes are off; the code stays on this computer", ""
        if refusal := copy_target_refusal(slug):
            return False, refusal, ""
        current = origin_endpoints(_go().REPO_DIR)
        if expected is not None and current != expected:
            return False, "The Git remote changed. Preview the copy again.", ""
        message = "Already connected"
        if current.matches(slug):
            if refusal := github_copy_transport_refusal((*current.fetch, *current.push)):
                return False, refusal, ""
            if _uses_github_https(current) and not _go()._configure_credential_helper(slug, token):
                return False, "The code copy is connected, but the token could not be stored for it, so pushes may fail.", ""
        else:
            if not current.replaceable:
                return False, "This origin has custom Git addresses. Change it through Git instead.", ""
            if current.fetch and expected is None and not all(
                    is_official_github_url(url) for url in (*current.fetch, *current.push)):
                return False, "The saved GitHub repository differs from the current origin.", ""
            check_github_origin_url(_go().REPO_DIR, slug)
            if not _go()._has_remote(_go()._managed_remote_name()):
                update_ok, _ = _go().ensure_official_update_remote()
                if not update_ok:
                    return False, "The separate update source could not be preserved.", ""
            ok, message = _go().configure_remote(slug, token)
            if not ok:
                return False, message, ""
            installed = origin_endpoints(_go().REPO_DIR)
            if not installed.matches(slug) or github_copy_transport_refusal((*installed.fetch, *installed.push)):
                return False, "Git could not confirm the new destination. Check origin before retrying.", ""
        if expected is not None and automatic_push_off(_go().REPO_DIR):
            rc, _, _ = _go().git_capture(["git", "config", "--local", "--unset-all", AUTOMATIC_PUSH_KEY])
            if rc != 0:
                return False, f"Git's origin is {slug}, but automatic pushes could not be turned on.", ""
        return True, message, slug
    except (ValueError, *_GIT_READ_ERRORS):
        return False, "Git could not verify or connect the code copy. Check origin before retrying.", ""


def keep_code_local() -> Tuple[bool, str]:
    """The owner's choice to keep the code on this computer: no automatic push to origin until a copy is confirmed
    again. The remote, its branches and history, updates, contributions and credentials stay as they are."""
    try:
        # Record even without origin: otherwise a stale saved name can recreate one at startup.
        rc, _, _ = _go().git_capture(["git", "config", "--local", "--replace-all", AUTOMATIC_PUSH_KEY, "false"])
        if rc == 0 and automatic_push_off(_go().REPO_DIR):
            return True, ""
    except _GIT_READ_ERRORS:
        pass
    return False, "Git could not turn off automatic pushes to the code copy."


def _uses_github_https(origin: OriginEndpoints) -> bool:
    return any(_https_scope(url) for url in (*origin.fetch, *origin.push))


def refresh_personal_remote_token(repo_slug: str, token: str, previous: str = "") -> Tuple[bool, str]:
    """Follow a saved token's rotation or removal (``token`` "") in the credential the application itself stored.

    A connected HTTPS copy takes the new token; otherwise only matching entries rotate. Clearing empties the app's
    dedicated store even after an incomplete rotation, and removes only the matching entry from the shared store.
    No remote is ever added, repointed or removed (``managed`` included),
    and other credentials and helpers stay. A refusal says why, never the token."""
    slug = github_repo_slug(str(repo_slug or ""))
    if not token:
        if _rotate_stored_token("", previous):
            return True, ""
        return False, "Git could not finish clearing the application's code-copy credential. Check the Git credential store."
    if not slug and not previous:
        return True, ""
    try:
        current = origin_endpoints(_go().REPO_DIR) if slug else OriginEndpoints()
        matches = bool(slug and current.matches(slug) and not automatic_push_off(_go().REPO_DIR))
        if matches and (refusal := github_copy_transport_refusal((*current.fetch, *current.push))):
            return False, refusal
        connected = bool(matches and _uses_github_https(current) and not copy_target_refusal(slug))
    except _GIT_READ_ERRORS:
        return False, "Git could not read the GitHub code copy's origin, so its token was not updated."
    stored = (_go()._configure_credential_helper(slug, token, previous=previous) if connected
              else not previous or _rotate_stored_token(token, previous))
    if not stored:
        return False, "Git could not store the new token for the GitHub code copy; its pushes may still use the previous one."
    return True, ""


# Revoking ends every copy, an older line in Git's shared store included. That store also holds the user's own entries, so
# the only file named for deletion is the application's (_credential_file).
_CHECKOUT_KEEPS_TOKEN = (
    "If a source checkout has used this data, it may still keep its own copy of the GitHub token and push with it. An "
    "installed package cannot delete that copy.\n\nRevoke the token on GitHub (Developer settings › Personal access tokens), "
    "so that no copy of it works.\n\nTo delete the copy as well, run git rev-parse --git-common-dir in that "
    "checkout and delete only ouroboros-code-copy.credentials from the folder it prints.")


def removal_warnings() -> dict:
    """``{setting key: words}`` for the question asked before a removal: what it leaves behind, as the save says after."""
    return {"GITHUB_TOKEN": _CHECKOUT_KEEPS_TOKEN} if packaged_body() else {}


def follow_settings_save(current: dict, previous: dict, changed: list) -> List[str]:
    """What a settings save changes in Git, as warnings for what failed. A token reaches only the credential the
    application stored, never a remote: connecting, creating or repointing a copy has its own preview. An installed
    package has no Git to change; a checkout on this data stores the saved token at its own start and keeps a removed
    one, so every removal says how to end it."""

    def text(values: dict, key: str) -> str:
        return str(values.get(key) or "").strip()

    if packaged_body(_go().REPO_DIR):
        return [words for key, words in removal_warnings().items() if key in changed and not text(current, key)]
    warnings: List[str] = []
    repo = text(current, "GITHUB_REPO")
    try:
        if "GITHUB_TOKEN" in changed:
            warnings.append(refresh_personal_remote_token(
                repo, text(current, "GITHUB_TOKEN"), text(previous, "GITHUB_TOKEN"))[1])
    except Exception:
        log.warning("Code-copy follow-up after a settings save failed")
        warnings.append("The GitHub code copy's Git setup could not be updated.")
    return [warning for warning in warnings if warning]


def _credential_file() -> pathlib.Path:
    """The application's store file beside the shared Git config, so every linked worktree finds the same one."""
    rc, common, _ = _go().git_capture(["git", "rev-parse", "--git-common-dir"])
    if rc or not common:
        raise RuntimeError("The Git directory could not be read.")
    return pathlib.Path(_go().REPO_DIR, common) / "credentials"


def _lookup_helper(path: pathlib.Path, slug: str) -> str:
    # Git may omit the path or supply the URL's username. Query our one record by its confirmed identity.
    return ("!f() { if test \"$1\" = get; then printf '%s\\n' protocol=https host=github.com "
            f"path={shlex.quote(slug.lower())} '' | git credential-store --file={shlex.quote(path.as_posix())} get; fi; }}; f")


def personal_transfer_credentials(urls: Iterable[str]) -> list[str]:
    """Configure confirmed HTTPS transfers, or refuse an incompatible address for that app credential.

    With no matching app record Git's manual configuration applies. Colab and pushes share this check at send time.
    """
    candidates = {url: slug for url in urls if (slug := github_url_slug(url))}
    if not candidates:
        return []
    path = _credential_file().with_name("ouroboros-code-copy.credentials")
    try:
        stored = path.read_bytes().decode("ascii").rstrip("\r\n")
        if "\n" in stored or "\r" in stored or not _https_scope(stored):
            return []
        parts = urllib.parse.urlsplit(stored)
        if parts.username != _APP_CREDENTIAL_USER or not parts.password:
            return []
    except (FileNotFoundError, UnicodeError):
        return []
    slug = github_repo_slug(stored)
    matching = [url for url, candidate in candidates.items() if candidate.lower() == slug.lower()]
    if refusal := github_copy_transport_refusal(matching):
        raise ValueError(refusal)
    config = []
    for scope in sorted({scope for url in matching if (scope := _https_scope(url))}):
        key = f"credential.{scope}.helper="
        config.extend([f"http.{scope}.followRedirects=false", key, key + _lookup_helper(path, slug)])
        # Cover the known public placeholder too: Git otherwise prefers a username-specific HTTP setting.
        config.append(f"http.{scope.replace('https://', 'https://x-access-token@', 1)}.followRedirects=false")
    return config


def _credential_rows(lines, token, previous, slug, legacy):
    if slug:
        # This file is exclusively the app's. Reconnecting also retires the old destination.
        password = urllib.parse.quote(token, safe="")
        return [f"https://{_APP_CREDENTIAL_USER}:{password}@github.com/{slug.lower()}\n".encode("ascii")]
    if not legacy and not token:
        return []
    for index, line in enumerate(lines):
        try:
            parts = urllib.parse.urlsplit(line.decode("ascii").strip())
            ours = (parts.scheme == "https" and parts.hostname == "github.com" and parts.port is None
                    and parts.username == _APP_CREDENTIAL_USER and urllib.parse.unquote(parts.password or "") == previous)
        except (UnicodeError, ValueError):
            continue
        if ours and (not legacy or (parts.path in ("", "/") and not parts.query and not parts.fragment)):
            kept = lines.copy()
            if token:
                password = urllib.parse.quote(token, safe="")
                kept[index] = f"https://{_APP_CREDENTIAL_USER}:{password}@github.com{parts.path}\n".encode("ascii")
            else:
                del kept[index]
            return kept
    return lines


def _write_credential(path, token, previous="", *, slug="", legacy=False) -> bool:
    """Update the store. A legacy helper can retire only if no independent entries remain."""
    from ouroboros.utils import write_owner_only_bytes

    if not legacy and not slug and token and not path.exists():
        return True
    with ExitStack() as locks:
        destination = path
        if legacy:
            # Git's credential-store writers reserve this exact name through rename.
            destination = path.with_name(path.name + ".lock")
            fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            locks.callback(destination.unlink, missing_ok=True)
            os.close(fd)
        else:
            locks.enter_context(_code_copy_lock(path.with_name("ouroboros-code-copy-credential-writer.lock"), timeout=4))

        try:
            lines = path.read_bytes().splitlines(keepends=True)
        except FileNotFoundError:
            lines = []
        kept = _credential_rows(lines, token, previous, slug, legacy)
        if kept != lines:
            write_owner_only_bytes(destination, b"".join(kept))
            if legacy:
                os.replace(destination, path)
                locks.pop_all()  # Git may already have reserved the name again.
        return not kept


def _retire_store_helper(path):
    # Earlier builds installed this exact repository-wide writable store. Leave independent helpers in place.
    key = "credential.helper"
    rc, held, _ = _go().git_capture(["git", "config", "--local", "--get-all", key])
    if rc not in (0, 1):
        return False
    old = {f"store --file={path}", f"store --file={path.as_posix()}", f"store --file={shlex.quote(path.as_posix())}"}
    old.add(f"store --file={path.parent.parent}/{path.parent.name}/{path.name}")  # earlier Windows spelling
    for helper in set(held.splitlines()) & old:
        rc, _, _ = _go().git_capture(["git", "config", "--local", "--fixed-value", "--unset-all", key, helper])
        if rc:
            return False
    return True


def _rotate_stored_token(token, previous):
    try:
        if not (_go().REPO_DIR / ".git").exists():
            return True
        legacy = _credential_file()
        path = legacy.with_name("ouroboros-code-copy.credentials")
        _write_credential(path, token, previous)
        if previous and _write_credential(legacy, token, previous, legacy=True) and legacy.exists():
            return _retire_store_helper(legacy)
        return True
    except _GIT_READ_ERRORS:
        return False


def _configure_credential_helper(repo_slug: str, token: str, *, previous: str = "") -> bool:
    """Migrate the app's entry from .git/credentials; manual Git keeps its helpers and gets a read-only fallback."""
    slug = github_repo_slug(repo_slug, allow_url=False)
    if not slug or not token:
        return False
    try:
        legacy = _credential_file()
        path = legacy.with_name("ouroboros-code-copy.credentials")
        _write_credential(path, token, slug=slug)
        can_retire = _write_credential(legacy, "", previous or token, legacy=True)
        if can_retire and not _retire_store_helper(legacy):
            return False
        current = origin_endpoints(_go().REPO_DIR)
        scopes = {_https_scope(url) for url in (*current.fetch, *current.push) if github_repo_slug(url).lower() == slug.lower()}
        helper = _lookup_helper(path, slug)
        for scope in scopes - {""}:
            key = f"credential.{scope}.helper"
            rc, held, _ = _go().git_capture(["git", "config", "--local", "--get-all", key])
            if rc not in (0, 1):
                return False
            if helper not in held.splitlines() and _go().git_capture(["git", "config", "--local", "--add", key, helper])[0]:
                return False
        return True
    except (ValueError, *_GIT_READ_ERRORS):
        return False


def push_to_remote(branch: Optional[str] = None, push_tags: bool = True, *,
                   created_tag: str = "", expected_commit_sha: str = "") -> Tuple[bool, str]:
    """Push the branch and at most its explicitly operation-created annotated tag.

    Missing creation evidence means branch-only, even with push_tags=True. The
    compatibility boolean reports branch success, not complete tag publication;
    the message names partial outcomes. Both pushes are bounded, never forced or
    automatically retried. Existing tags are neither discovered nor backfilled.
    """
    target = branch or _go().BRANCH_DEV
    branch_ref = target if target.startswith("refs/heads/") else f"refs/heads/{target}"
    approved, rc, err = _push_personal(["push", "--no-follow-tags", "-u", "origin", f"{branch_ref}:{branch_ref}"])
    if approved is None:
        return False, err
    if rc != 0:
        log.warning("Personal-origin branch push failed or unconfirmed: %s", err)
        return False, "Branch publication failed or is unconfirmed; see Logs. No automatic retry"

    result = f"Pushed {target} to origin"
    if push_tags and created_tag:
        tag_ref = f"refs/tags/{created_tag}"
        try:
            # Validate in the same repository the network runner publishes.
            rc_t, out_t, err_t = _go().git_capture(
                ["git", "-C", str(_go().REPO_DIR), "for-each-ref",
                 "--format=%(refname) %(objecttype) %(objectname) %(*objecttype) %(*objectname)", tag_ref],
                repair_index=False)
            tag = next((line.split() for line in out_t.splitlines()
                        if line.split()[:1] == [tag_ref]), [])
            if (rc_t != 0 or len(tag) != 5 or tag[1] != "tag"
                    or tag[3:] != ["commit", expected_commit_sha]):
                raise ValueError(err_t or "missing or mismatched annotated operation tag")
            rc_t, _, err_t = _go().git_capture(
                ["git", "-C", str(_go().REPO_DIR), "merge-base", "--is-ancestor",
                 expected_commit_sha, branch_ref], repair_index=False)
            if rc_t != 0:
                raise ValueError(err_t or "release commit is not on the selected branch")
            # Pin the validated object: later ref movement cannot substitute it.
            rc_t, _, err_t = push_approved(approved,
                ["push", "--no-follow-tags", "origin", f"{tag[2]}:{tag_ref}"])
            if rc_t != 0:
                raise RuntimeError(err_t or "git tag push failed")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            log.warning("Personal-origin tag %s failed or unconfirmed: %s", created_tag, exc)
            result += (f" (partial publication: tag {created_tag} failed or unconfirmed; "
                       "see Logs; no automatic retry)")
        else:
            result += f" + tag {created_tag}"
    return True, result
