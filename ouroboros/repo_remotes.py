"""Git remotes: resolved fetch URLs and explicit GitHub destinations for a code copy."""

from __future__ import annotations

import http.client
import json
import os
import pathlib
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

OFFICIAL_REPO = "razzant/ouroboros"
PERSONAL_REMOTE_NAME = "origin"
OFFICIAL_REMOTE_NAME = "managed"
AUTOMATIC_PUSH_KEY = "ouroboros.codeCopyPush"
# Former official homes, now archived mirrors of OFFICIAL_REPO. Builds made
# before v6.8.0 store one of them as their configured update source: it is the
# project's own retired address, not a fork or mirror an owner chose.
LEGACY_OFFICIAL_REPOS = frozenset({"joi-lab/ouroboros-desktop", "joi-lab/ouroboros"})
_GITHUB_URL_PREFIXES = ("https://github.com/", "http://github.com/", "ssh://git@github.com/", "git@github.com:")


def normalize_repo_slug(value: str) -> str:
    text = str(value or "").strip()
    text = text.removeprefix("https://github.com/").removeprefix("http://github.com/")
    text = text.removeprefix("git@github.com:")
    text = text.removesuffix(".git").strip("/")
    parts = [part for part in text.split("/") if part]
    if len(parts) < 2:
        return ""
    owner = re.sub(r"[^A-Za-z0-9_.-]", "", parts[0])
    repo = re.sub(r"[^A-Za-z0-9_.-]", "", parts[1])
    return f"{owner}/{repo}" if owner and repo else ""


def is_legacy_official_repo(value: str) -> bool:
    """True when ``value`` is a GitHub URL of exactly one former official home (no extra path)."""
    text = str(value or "").strip().lower()
    for prefix in _GITHUB_URL_PREFIXES:
        if text.startswith(prefix):
            path = text[len(prefix):].rstrip("/")
            return path.removesuffix(".git").rstrip("/") in LEGACY_OFFICIAL_REPOS
    return False


def follow_former_official_home(url: str) -> str:
    """The source an install follows: a former official home is the official repository."""
    return f"https://github.com/{OFFICIAL_REPO}" if is_legacy_official_repo(url) else str(url or "")


def _stdout(out: Any) -> str:
    return out.decode("utf-8", errors="replace") if isinstance(out, bytes) else str(out or "")


def remote_fetch_urls(git: Callable[..., Any]) -> List[Tuple[str, str]]:
    """``(name, fetch URL)`` of every remote that has one, sorted by name: what ``git remote -v`` lists.

    ``git(*args)`` runs one read-only git command in the repository and returns its stdout (text or
    bytes), or ``None`` when git answered non-zero; how it fails otherwise (raise or ``None``) stays the
    caller's. The ``remote.<name>.url`` entries of every scope Git reads, NUL-separated and in Git's
    order, name the remotes with a URL; a name beginning with ``/`` is no remote, as Git skips it. Git
    then gives each one's first URL with ``url.<base>.insteadOf`` applied (``ls-remote --get-url``,
    offline). An empty last entry clears the list in Git 2.46 and later but is one more URL in an older
    Git, so the installed Git is asked: one line from ``remote get-url --all`` is then the fallback in which
    Git names a remote without a URL by its name, never a fetch URL. Display text such as a partial clone's
    ``[blob:none]`` never takes part.
    """
    entries: Dict[str, List[str]] = {}
    for entry in _stdout(git("config", "-z", "--get-regexp", r"^remote\..+\.url$")).split("\0"):
        key, _newline, value = entry.partition("\n")  # a key holds no newline, a value may
        name = key.removeprefix("remote.").removesuffix(".url")
        if name and not name.startswith("/") and key == f"remote.{name}.url":
            entries.setdefault(name, []).append(value)
    remotes = []
    for name in sorted(name for name, values in entries.items() if any(values)):
        url = _stdout(git("ls-remote", "--get-url", "--", name)).rstrip("\r\n")
        if url and not entries[name][-1]:  # a cleared list leaves one line, the name fallback
            url = url if _stdout(git("remote", "get-url", "--all", "--", name)).count("\n") > 1 else ""
        if url:
            remotes.append((name, url))
    return remotes


# GitHub Enterprise Managed Users have a provider-assigned underscore suffix.
_LOGIN = re.compile(r"[A-Za-z0-9_-]{1,39}")
_REPO_NAME = re.compile(r"[A-Za-z0-9_.-]{1,100}")
_GITHUB_HOSTS = frozenset({"github.com", "www.github.com", "ssh.github.com"})  # the last is GitHub's SSH over port 443
_SCP_ADDRESS = re.compile(r"(?:[^@/]*@)?([^@/:]+):(.*)", re.DOTALL)
_SSH_SCHEMES = frozenset({"ssh", "git+ssh", "ssh+git"})


# The port a URL reaches when it names none; an SCP-style address always reaches SSH's.
_DEFAULT_PORTS = {"http": 80, "https": 443, "ftp": 21, "ftps": 990, "git": 9418, "ssh": 22, "git+ssh": 22, "ssh+git": 22}


def _endpoint(url: str) -> tuple[str, str, int | str | None, str]:
    """``(scheme, host, explicit_port, path)``; None means Git or SSH selects the port."""
    text = re.sub(r"^[A-Za-z0-9]+::(?=[A-Za-z][A-Za-z0-9+.-]*://)", "", str(url or "").strip())  # a named Git transport
    if "://" in text:
        try:
            parts = urllib.parse.urlsplit(text)
            host = (parts.hostname or "").lower().rstrip(".")
        except ValueError:
            return "", "", None, text
        path = urllib.parse.unquote(parts.path)
        if parts.scheme == "file":
            return "file", "", None, path
        try:
            port = parts.port
        except ValueError:  # not a port Git can use, and not the default one either
            port = parts.netloc.rpartition(":")[2]
        return parts.scheme, host, port, path
    if not re.match(r"[A-Za-z]:[\\/]", text) and (scp := _SCP_ADDRESS.fullmatch(text)):  # not a Windows drive
        return "ssh", scp[1].lower().rstrip("."), None, scp[2]
    return "", "", None, text


def _address_segments(path: str) -> List[str]:
    parts = [part for part in path.split("/") if part]
    return [*parts[:-1], re.sub(r"\.git$", "", parts[-1], flags=re.IGNORECASE)] if parts else []


def _exact_slug(owner: str, name: str) -> str:
    """GitHub keeps no repository name ending in ``.git``: creating one would land under another name."""
    valid = (_LOGIN.fullmatch(owner) and _REPO_NAME.fullmatch(name)
             and name not in {".", ".."} and not name.lower().endswith(".git"))
    return f"{owner}/{name}" if valid else ""


def github_url_slug(url: str) -> str:
    """``owner/name`` of an address Git would send to GitHub; a path that merely looks like a slug is none."""
    _scheme, host, _port, path = _endpoint(url)
    parts = _address_segments(path) if host in _GITHUB_HOSTS else []
    return _exact_slug(*parts) if len(parts) == 2 else ""


def github_repo_slug(value: str, *, allow_url: bool = True) -> str:
    """Exact GitHub identity, unlike the loose display normalizer above."""
    value = value.strip()
    if allow_url:
        if slug := github_url_slug(value):
            return slug
        value = re.sub(r"\.git$", "", value, flags=re.IGNORECASE)
    owner, sep, name = value.partition("/")
    return _exact_slug(owner, name) if sep else ""


def is_official_github_repo(value: str) -> bool:
    return github_repo_slug(value).lower() in {OFFICIAL_REPO, *LEGACY_OFFICIAL_REPOS}


def is_official_github_url(url: str) -> bool:
    return is_official_github_repo(github_url_slug(url))


def ambiguous_ssh_source(url: str, sources: list[str]) -> bool:
    """An SSH host may be a local alias. Compare repository paths without consulting SSH configuration."""
    def identity(address: str):
        scheme, host, port, path = _endpoint(address)
        alias = host and host not in _GITHUB_HOSTS and scheme in _SSH_SCHEMES
        return "/".join(_address_segments(path)).lower(), bool(alias), host, port

    path, alias, host, port = identity(url)
    if alias and path in {OFFICIAL_REPO, *LEGACY_OFFICIAL_REPOS}:
        return True
    for source in filter(None, sources):
        source_path, source_alias, source_host, source_port = identity(source)
        if path and path == source_path and (alias or source_alias):
            # Different aliases or an implicit port require SSH config to disambiguate. Different explicit
            # ports at the same SSH hostname, however, are distinct without resolving the host.
            if (alias and source_alias and host == source_host and type(port) is int and type(source_port) is int
                    and port > 0 and source_port > 0 and port != source_port):
                continue
            return True
    return False


def same_repository(first: str, second: str, base: pathlib.Path) -> bool:
    """Whether two Git addresses name one repository however Git spells them (``base`` resolves a local path).

    Outside GitHub, a port other than the scheme's default names another server on that host.
    """
    def key(url: str) -> Tuple[str, str, str]:
        if slug := github_url_slug(url):
            return "github.com", "", slug.lower()
        scheme, host, port, path = _endpoint(url)
        if not host:
            return "", "", os.path.realpath(os.path.join(base, path))
        port_key = "" if port in (None, _DEFAULT_PORTS.get(scheme)) else str(port)
        return host, port_key, "/".join(_address_segments(path))

    return bool(first and second) and key(first) == key(second)


@dataclass(frozen=True)
class OriginEndpoints:
    fetch: tuple[str, ...] = ()
    push: tuple[str, ...] = ()
    separate_push: bool = False

    @property
    def display(self) -> str:
        urls = (*self.fetch, *self.push)
        if urls and (slug := github_url_slug(urls[0])) and self.matches(slug):
            return slug
        return "custom Git remote" if self.fetch or self.push else ""

    def matches(self, repo: str) -> bool:
        return bool(self.fetch and self.push) and all(
            github_url_slug(url).lower() == repo.lower() for url in (*self.fetch, *self.push)
        )

    @property
    def replaceable(self) -> bool:
        return not self.separate_push and len(self.fetch) <= 1 and len(self.push) <= 1


def _git_output(repo_dir: pathlib.Path, *args: str) -> tuple[int, str]:
    from ouroboros.git_observation import host_git_env
    from ouroboros.git_selection import selected_git
    from ouroboros.platform_layer import merge_hidden_kwargs

    result = subprocess.run([selected_git(), *args], cwd=repo_dir, env=host_git_env(), **merge_hidden_kwargs(
        {"capture_output": True, "text": True, "encoding": "utf-8", "errors": "replace", "timeout": 5}))
    return result.returncode, result.stdout.strip()


def remote_endpoints(repo_dir: pathlib.Path, name: str) -> OriginEndpoints:
    """Every address Git itself uses for remote ``name``, its URL rewrites applied; none when there is no such remote."""
    rc, out = _git_output(repo_dir, "remote")
    if rc:
        raise RuntimeError("This computer's Git repository could not be read.")
    if name not in out.splitlines():
        return OriginEndpoints()
    urls = []
    for mode in ((), ("--push",)):
        rc, out = _git_output(repo_dir, "remote", "get-url", "--all", *mode, "--", name)
        if rc or not out:
            raise RuntimeError("The Git remote address could not be read.")
        urls.append(tuple(out.splitlines()))
    rc, _ = _git_output(repo_dir, "config", "--get-all", f"remote.{name}.pushurl")
    if rc not in (0, 1):
        raise RuntimeError("The Git push address could not be read.")
    return OriginEndpoints(*urls, separate_push=(rc == 0))


def origin_endpoints(repo_dir: pathlib.Path) -> OriginEndpoints:
    return remote_endpoints(repo_dir, PERSONAL_REMOTE_NAME)


def automatic_push_off(repo_dir: pathlib.Path) -> bool:
    """Read the app's code-copy choice from this repo, independently of its Git remotes."""
    rc, out = _git_output(repo_dir, "config", "--local", "--bool", "--get", AUTOMATIC_PUSH_KEY)
    if rc not in (0, 1):
        raise RuntimeError("The Git push choice could not be read.")
    return out == "false"


def settings_keep_code_local(body: dict) -> bool:
    """An explicit legacy stop is a property of the request, never of stored settings."""
    unset = body.get("unset", [])
    if not isinstance(unset, list):
        return False  # The Settings writer refuses a malformed unset.
    if "GITHUB_REPO" in unset:
        return True
    value = body.get("GITHUB_REPO")
    return (
        not unset
        and "GITHUB_REPO" in body
        and not (body.keys() - {"GITHUB_REPO", "unset", "if_unchanged"})
        and (value is None or isinstance(value, str) and not value.strip())
    )


def github_https_scope(url: str) -> str:
    """The Git config scope of the supported token-authenticated transport, without userinfo."""
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port
    except ValueError:
        return ""
    if (parts.scheme != "https" or parts.hostname != "github.com" or port not in (None, 443)
            or parts.query or parts.fragment or not github_url_slug(url)):
        return ""
    return f"https://github.com{parts.path}"


def github_copy_transport_refusal(urls: Iterable[str]) -> str:
    """An app-selected GitHub destination can use its existing SSH identity or the app token over HTTPS."""
    for url in urls:
        scheme, _host, _port, _path = _endpoint(url)
        if scheme in _SSH_SCHEMES:
            continue
        if not github_https_scope(url):
            return "Use a direct GitHub HTTPS or SSH address for this code copy. Change the address through Git."
        if urllib.parse.urlsplit(url).password is not None:
            return "The GitHub HTTPS address contains a password. Use an address without a password for this code copy."
    return ""


def check_github_origin_url(repo_dir: pathlib.Path, repo: str) -> None:
    """Refuse Git URL rewrites for the HTTPS address before writing it to origin."""
    url = f"https://github.com/{repo}.git"
    # Git resolves an existing remote's push URL offline but refuses `get-url`
    # for a remote supplied only via `-c`. Inspect the actual rewrite config
    # instead of creating an ephemeral remote (a preview must not write Git).
    args = ("config", "-z", "--get-regexp", r"^url\..+\.(insteadof|pushinsteadof)$")
    rc, out = _git_output(repo_dir, *args)
    if rc not in (0, 1):
        raise RuntimeError("The Git URL rules could not be read.")
    for entry in out.split("\0"):
        key, sep, prefix = entry.partition("\n")
        base = key.removeprefix("url.").rsplit(".", 1)[0]
        if sep and prefix != base and url.startswith(prefix):
            raise ValueError("Git rewrites this address. Choose the copy through Git instead.")


class _RefuseRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # a moved address is not the exact target previewed; do not forward credentials


class GitHubHTTPError(RuntimeError):
    def __init__(self, method: str, status: int):
        super().__init__(f"GitHub API HTTP {status}")
        self.method = method
        self.status = status


class GitHubRemoteClient:
    """Read GitHub identity or create an explicitly requested empty, private repository."""

    def __init__(self, token: str, *, api_base: str = "https://api.github.com") -> None:
        self.token = str(token or "").strip()
        self.api_base = api_base.rstrip("/")

    def _request_json(self, method: str, path: str, body: Optional[dict] = None) -> Dict[str, Any]:
        if not self.token:
            raise RuntimeError("GITHUB_TOKEN is required")
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(f"{self.api_base}{path}", data=data, method=method)
        req.add_header("Authorization", f"Bearer {self.token}")
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("X-GitHub-Api-Version", "2022-11-28")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.build_opener(_RefuseRedirect()).open(req, timeout=15) as resp:
                raw = resp.read().decode("utf-8")
                result = json.loads(raw) if raw.strip() else {}
                if not isinstance(result, dict):
                    raise RuntimeError("GitHub did not return an object.")
                return result
        except urllib.error.HTTPError as exc:
            raise GitHubHTTPError(method, exc.code) from None  # never copy provider error bodies
        except (http.client.HTTPException, ValueError) as exc:  # cut short or not JSON: the request may have taken effect
            raise RuntimeError("GitHub's answer could not be read.") from exc

    def current_login(self) -> str:
        login = str(self._request_json("GET", "/user").get("login") or "").strip()
        if not _LOGIN.fullmatch(login):
            raise RuntimeError("GitHub API did not return the authenticated login.")
        return login

    def repo_info(self, slug: str) -> Optional[Dict[str, Any]]:
        clean = github_repo_slug(slug, allow_url=False)
        if not clean:
            raise ValueError("Enter a GitHub repository as owner/name.")
        try:
            return self._request_json("GET", f"/repos/{urllib.parse.quote(clean, safe='/')}")
        except GitHubHTTPError as exc:
            if exc.status == 404:
                return None
            if exc.status in (301, 302, 307, 308):
                raise ValueError("GitHub moved this repository. Enter its current owner/name; "
                                 "the token was not sent to the new address.") from exc
            raise

    def create_private_repo(self, name: str) -> Dict[str, Any]:
        return self._request_json("POST", "/user/repos", {"name": name, "private": True})


def remote_repo_identity(repo: dict) -> tuple[str, str, int]:
    """Only a provider-confirmed slug, visibility and identity can be previewed."""
    slug = github_repo_slug(str(repo.get("full_name") or ""), allow_url=False)
    visibility = repo.get("visibility")
    repo_id = repo.get("id")
    if not slug or visibility not in ("public", "private", "internal") or type(repo_id) is not int or repo_id <= 0:
        raise ValueError("GitHub did not confirm the repository name and visibility.")
    permissions = repo.get("permissions")
    if isinstance(permissions, dict) and permissions.get("push") is False:
        raise ValueError("This GitHub account cannot write to that repository.")
    return slug, visibility, repo_id


def read_created_private_repo(client: GitHubRemoteClient, slug: str) -> None:
    """Create exactly the previewed private repository and match its independent read-back."""
    created = client.create_private_repo(slug.split("/", 1)[1])
    actual = client.repo_info(slug)
    identity = remote_repo_identity(actual) if actual else None
    if (not identity or identity != remote_repo_identity(created)
            or identity[:2] != (slug, "private") or actual.get("fork") is not False):
        raise ValueError("GitHub did not verify the expected private repository.")
