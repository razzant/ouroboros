"""GitHub tools: ``github_read``, ``github_write`` and ``pr_merge`` over one ``gh`` transport.

The read methods live in ``github_read``, the write methods and their receipt in ``github_write``,
the checks reader in ``github_checks`` and the merge receipt contract in ``merge_receipts``; this
module owns the transport, the repository binding and the registration.
``_gh_run`` is the structured transport read; ``_gh_cmd`` projects it onto the string ABI.
``GH_TARGET_INVALID`` / ``GH_TARGET_REQUIRED`` refusals enter the tool-result sidecar. A target
(including an unbindable directory) or missing-CLI refusal raised before the invocation's first
``gh`` launch is published ``completed_no_effect``. A call naming a valid repo needs
no checkout: every leg, including the subcalls that take no repo (PR counts, annotations, artifacts,
whoami), runs in the task's own ``task_drive``, save a route whose ``{branch}`` gh fills from the
selected folder. This holds for reads and writes alike (#3613, #2984): a named repository is the
target, and a checkout is needed only for the branch a route names.
``gh api`` takes a repository from the directory but its host from gh's default, so a ``repo=""``
REST or GraphQL leg never leaves the host to gh: ``_selected_target`` resolves one (host, owner, name)
per public invocation, and an unresolved target refuses instead of reaching the default host.
Exact captures stream stdout to a capped file with size/sha256 and retain CRLF and final bytes;
the cap bounds this destination, not gh internal downloads/cache. Stderr is drained and bounded.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import re
import subprocess
import threading
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from ouroboros.platform_layer import PATH_SEP, common_tool_directories
from ouroboros.secret_masking import redact_known_values
from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.tools.tool_result import LegacyTextResultAdapter, ToolResult, _publish_tool_result, _replace_tool_result
from ouroboros.utils import truncate_within_limit
from ouroboros.workspace_admission import package_git_env

log = logging.getLogger(__name__)
_GENERIC_TRANSPORT = object()
# One public tool invocation's "a gh subprocess was already launched" fact.
_SUBMITTED: ContextVar[Optional[List[bool]]] = ContextVar("github_invocation_submitted", default=None)
# The repository one public tool invocation resolved; empty until a leg needs it.
_PINNED: ContextVar[Optional[List["GhTarget"]]] = ContextVar("github_invocation_target", default=None)
# One public invocation whose caller named a valid [HOST/]OWNER/REPO: it addresses GitHub, not a checkout.
_EXPLICIT_TARGET: ContextVar[bool] = ContextVar("github_invocation_explicit_target", default=False)


def _canonical_github_args(args: dict) -> dict:
    """Canonical constrained values, shared by compatibility admission and direct dispatch."""
    for key in ("method", "kind", "state"):
        if key in args:
            args[key] = str(args[key] or "").strip()
    return args


def _one_invocation(handler):
    """Scope ``_gh_run``'s first-submission fact, the resolved repository and whether the caller named a valid
    ``[HOST/]OWNER/REPO`` to one public tool invocation.

    A named repository addresses GitHub, not a checkout: every leg of that invocation runs in the task's own
    ``task_drive`` unless the leg needs a branch only a checkout can supply (#3613 for reads, #2984 for writes)."""
    @wraps(handler)
    def invoke(ctx, *args, **kwargs):
        repo = kwargs.get("repo")
        explicit = isinstance(repo, str) and _split_repo(repo) is not None
        token, pinned, explicit_token = _SUBMITTED.set([False]), _PINNED.set([]), _EXPLICIT_TARGET.set(explicit)
        try:
            return handler(ctx, *args, **kwargs)
        finally:
            _EXPLICIT_TARGET.reset(explicit_token)
            _PINNED.reset(pinned)
            _SUBMITTED.reset(token)
    return invoke


# gh's own HTTP status shapes (see ``_gh_run``); the first match in stderr order wins.
_GH_STATUS_RE = re.compile(
    r"\(HTTP (\d{3})\)[ \t\r]*$"
    r"|^(?:[a-z][a-z ]*: )*HTTP (\d{3})(?::| \(|[ \t\r]*$)",
    re.MULTILINE,
)
# The synchronous merge endpoint's documented answers that merge nothing: 405 the PR cannot be merged, 409 its head
# is not the expected sha, 422 validation failed or the endpoint was rate limited. Any other status (401, 403, 404,
# 429, 5xx) or a lost answer stays unknown: the request may have been applied.
_MERGE_REFUSED_STATUSES = frozenset({405, 409, 422})


@dataclass(frozen=True)
class GhCapture:
    """The stdout bytes one exact-capture ``_gh_run`` wrote to its file, as written: no decoding, no strip."""
    path: pathlib.Path
    size: int
    sha256: str
    # The byte cap ended the read and the process; the file holds the first ``size`` bytes of a longer stream.
    truncated: bool



@dataclass(frozen=True)
class GhResult:
    ok: bool
    text: str
    exit_code: int | None
    http_status: int | None
    # "target" is a local refusal and "deadline" a request the checks reader never sent; neither is a subprocess
    # exit or exception. "server_refused" / "malformed_response" type the merge's answer (``_merge_answer``).
    failure: str
    # The exact branch's capture; None for the text transport and for every failure.
    capture: Optional[GhCapture] = None
    # The OS refused to start gh itself (exec or its working directory, as subprocess reports it): this
    # invocation sent nothing. False is no proof of a launch, only the absence of that evidence.
    not_launched: bool = False


@dataclass(frozen=True)
class GhTarget:
    """One repository as a REST or GraphQL leg addresses it; an empty host follows gh's host configuration."""
    host: str
    owner: str
    name: str

    @property
    def slug(self) -> str:
        return f"{self.owner}/{self.name}"


# One pipe read; stderr of an exact capture is kept up to this many bytes for classification. A stderr that
# exceeds the cap is WITHHELD whole: any cut leaves a boundary a token can straddle, and redaction matches whole
# values only, so no bounded tail is safe to show. The exit code stays; the HTTP status is then unknown.
_CAPTURE_CHUNK = _CAPTURE_STDERR_CAP = 65536
_CAPTURE_STDERR_WITHHELD = b"[stderr exceeded 64 KiB; diagnostics withheld]"


def _merge_answer(res: GhResult) -> GhResult:
    """The merge request's answer for its receipt: a 2xx only as ``merged: true`` with a full SHA (``text`` is that
    SHA), else ``malformed_response``; the endpoint's documented refusal statuses are ``server_refused``."""
    if not res.ok:
        return replace(res, failure="server_refused") if (
            res.failure == "exit" and res.http_status in _MERGE_REFUSED_STATUSES) else res
    try:
        answer = json.loads(res.text)
    except ValueError:
        answer = None
    sha = str(answer.get("sha") or "").lower() if isinstance(answer, dict) else ""
    if isinstance(answer, dict) and answer.get("merged") is True and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", sha):
        return replace(res, text=sha)
    return replace(res, ok=False, failure="malformed_response",
                   text="⚠️ GH_ERROR: unrecognized merge answer: " + truncate_within_limit(res.text, 300))


def _exit_failure(cmd: List[str], res: subprocess.CompletedProcess, stderr: str) -> GhResult:
    """Classify a nonzero exit from its complete stderr, then keep a bounded head.

    Redact the WHOLE stderr first (a cut could split a token), read gh's own status marker before any
    bounding, then keep a bounded head. gh writes the status in three deterministic shapes and nowhere
    else: ``gh: <msg> (HTTP NNN)`` at the end of a line (``gh api`` with a message), ``gh: HTTP NNN``
    (``gh api`` without one) and ``HTTP NNN: <msg> (<url>)`` — optionally wrapped as ``failed to fork:
    HTTP NNN: …`` — from every other command. A marker quoted mid-sentence is prose, not a status.
    HTTP status alone proves nothing about which CLI step failed; a caller that knows its command sent one
    request reads it (``_merge_answer``)."""
    err = _redact_gh_diagnostic(stderr or "")
    status = _GH_STATUS_RE.search(err)
    head = " | ".join([line.strip() for line in err.splitlines() if line.strip()][:3])
    head = truncate_within_limit(head, 600)
    return GhResult(False, "⚠️ GH_ERROR: " + head, res.returncode,
                    int(status.group(1) or status.group(2)) if status else None, "exit")



def _redact_gh_diagnostic(text: str) -> str:
    return redact_known_values(text, [github_token_from_env_or_settings(),
                                      os.environ.get("GH_ENTERPRISE_TOKEN", ""),
                                      os.environ.get("GITHUB_ENTERPRISE_TOKEN", "")])


def _capture_stdout(cmd: List[str], cwd: pathlib.Path, env: dict, timeout: int, path: pathlib.Path,
                    max_bytes: int) -> tuple:
    """Stream the process's stdout into ``path`` up to ``max_bytes``: (GhCapture, returncode, stderr, timed_out).

    The cap stops stdout acquisition into our destination, not gh's internal network/cache work.
    Stderr is drained on its own thread into a bounded buffer so neither pipe blocks the
    other; the deadline kills the process from a timer. The file holds exactly the bytes hashed. The sink
    is opened before the launch: an unwritable path fails here, never after a process started."""
    sink = open(path, "wb")
    try:
        proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except BaseException:
        sink.close()
        raise
    err_parts: List[bytes] = []
    err_total = [0]
    timed_out = [False]

    def drain_stderr() -> None:
        kept = 0
        while True:
            chunk = proc.stderr.read(_CAPTURE_CHUNK)
            if not chunk:
                return
            err_total[0] += len(chunk)
            if kept < _CAPTURE_STDERR_CAP:
                err_parts.append(chunk[:_CAPTURE_STDERR_CAP - kept])
                kept += len(err_parts[-1])

    def expire() -> None:
        timed_out[0] = True
        proc.kill()

    drain, timer = threading.Thread(target=drain_stderr, daemon=True), threading.Timer(timeout, expire)
    digest, written, truncated = hashlib.sha256(), 0, False
    try:
        drain.start()
        timer.start()
        with sink:
            while True:
                chunk = proc.stdout.read(_CAPTURE_CHUNK)
                if not chunk:
                    break
                keep = chunk[:max(0, max_bytes - written)]
                if keep:
                    sink.write(keep)
                    digest.update(keep)
                    written += len(keep)
                if len(keep) < len(chunk):
                    truncated = True
                    proc.kill()
                    break
        proc.stdout.close()
        returncode = proc.wait()
    finally:
        timer.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        drain.join(timeout=5)
        proc.stderr.close()
    raw = _CAPTURE_STDERR_WITHHELD if err_total[0] > _CAPTURE_STDERR_CAP else b"".join(err_parts)
    stderr = raw.decode("utf-8", errors="replace")
    return GhCapture(path, written, digest.hexdigest(), truncated), returncode, stderr, timed_out[0]



def _refuse(ctx: ToolContext, text: str, code: str = "TOOL_ARG_ERROR", *, no_effect: bool = False) -> str:
    """Publish a refusal this module AUTHORS as a typed result; text unchanged.

    The registry types a string result by its first-line typed marker (the
    warning sign plus an UPPER_SNAKE code), so prose such as ``⚠️ issue number must be positive`` was recorded ``status=ok``
    although the producer already knew it had refused. Both codes carry
    ``status="error"``."""
    return _publish_tool_result(ctx, ToolResult(status="error", code=code, text=text,
        meta={"operation_outcome": "completed_no_effect"} if no_effect else {}))


def github_token_from_env_or_settings() -> str:
    """The saved token as it is now (``route_choice``: one replaced or removed while a task runs is gone from its next
    call), else the operator's own variable."""
    from ouroboros.config import runtime_setting

    return str(runtime_setting("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()


def _gh_env(ctx: ToolContext) -> dict:
    # Only the public family is exported: gh sends it to github.com and *.ghe.com alone, and an Enterprise host
    # keeps its own credential, so a public token is never copied into an enterprise variable.
    # A desktop launch can inherit a PATH without the folder holding gh (POSIX resolves gh on this env's PATH):
    # the platform's common tool folders follow every inherited entry here, so the inherited order still decides
    # and this process's own environment is unchanged.
    env = os.environ.copy()
    path = env.get("PATH", "")
    if extra := common_tool_directories(path):
        env["PATH"] = PATH_SEP.join([part for part in (path, *extra) if part])
    token = github_token_from_env_or_settings()
    env.pop("GITHUB_TOKEN", None)  # this process may still hold the one the task started with
    if token:
        env["GH_TOKEN"] = token
        env["GITHUB_TOKEN"] = token
    return env


def _enterprise_host(host: str) -> bool:
    """gh's own split of credential families: a GitHub Enterprise Server host, not github.com or a ``*.ghe.com`` tenant."""
    name = host.casefold()
    return not (name in ("github.com", "github.localhost")
                or name.endswith((".github.com", ".github.localhost", ".ghe.com")))


def _acting_credential(host: str) -> Tuple[str, str]:
    """The token gh selects for ``host`` and where it comes from; an empty token means gh's host configuration."""
    if _enterprise_host(host):
        name = next((name for name in ("GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN") if os.environ.get(name)), "")
        return (os.environ[name], f"env {name}") if name else ("", "gh CLI host configuration")
    token = github_token_from_env_or_settings()
    held = next((name for name in ("GITHUB_TOKEN", "GH_TOKEN") if token and os.environ.get(name, "").strip() == token), "")
    return token, f"env {held}" if held else "settings GITHUB_TOKEN" if token else "gh CLI host configuration"


def github_cli_configured() -> bool:
    """Local credential configuration, not a live authentication assertion."""
    if github_token_from_env_or_settings():
        return True
    config_dir = os.environ.get("GH_CONFIG_DIR", "")
    if not config_dir:
        base = os.environ.get("XDG_CONFIG_HOME", "")
        config_dir = str(pathlib.Path(base) / "gh") if base else ""
    if not config_dir:
        from ouroboros.platform_layer import IS_WINDOWS

        app_data = os.environ.get("APPDATA", "") if IS_WINDOWS else ""
        config_dir = str(pathlib.Path(app_data) / "GitHub CLI") if app_data else str(pathlib.Path.home() / ".config" / "gh")
    try:
        import yaml

        hosts = yaml.safe_load((pathlib.Path(config_dir) / "hosts.yml").read_text(encoding="utf-8"))
        return isinstance(hosts, dict) and any(
            isinstance(host, dict) and bool(host.get("user") or host.get("users") or host.get("oauth_token"))
            for host in hosts.values()
        )
    except (OSError, ValueError, yaml.YAMLError):
        return False


def _refused(ctx: ToolContext, text: str, failure: str, typed: Optional[ToolResult] = None,
             *, no_effect: Optional[bool] = None) -> GhResult:
    """A local refusal; a caller may preserve a proven pre-effect failure after submission was marked."""
    if no_effect is None:
        no_effect = _no_launch_yet()
    if no_effect:
        typed = _replace_tool_result(typed or LegacyTextResultAdapter.from_text("", text),
                                     meta_updates={"operation_outcome": "completed_no_effect"})
    return GhResult(False, _publish_tool_result(ctx, typed) if typed else text, None, None, failure)


def _gh_run(args: List[str], ctx: ToolContext, timeout: int = 30, input_data: Optional[str] = None,
            *, repo: object = _GENERIC_TRANSPORT, capture_to: Optional[pathlib.Path] = None,
            max_bytes: int = 0, diagnostic_only: bool = False) -> GhResult:
    # Public repository tools pass repo, including '' for Project focus. Their generic follow-up legs
    # inherit the invocation's read context. Publication/Hub calls omit repo outside that invocation,
    # so target refusals here cannot shadow their final result with this tool's argument-error sidecar.
    # A refusal before this invocation's FIRST gh launch also attests that the
    # invocation had no effect; after any launch it attests nothing.
    submitted = _SUBMITTED.get()
    first_submission = submitted is not None and not submitted[0]
    launch: tuple = ()  # what subprocess names when it cannot start gh: the executable or the working directory
    if capture_to is not None and (input_data is not None or type(max_bytes) is not int or max_bytes <= 0):
        raise ValueError("an exact capture takes a positive max_bytes and no stdin")
    if repo is not _GENERIC_TRANSPORT and not isinstance(repo, str):
        return _refused(ctx, "", "target", ToolResult(
            status="error", code="TOOL_ARG_ERROR",
            text="⚠️ GH_TARGET_INVALID: repo must be a string; omit it to use the selected Project.",
        ))
    # Every later step takes its host from GitHub's answers; none may leave the host this invocation resolved.
    pinned, named = _PINNED.get(), args[args.index("--hostname") + 1] if "--hostname" in args[:-1] else ""
    if pinned and named and named.casefold() != pinned[0].host.casefold():
        return _refused(ctx, f"⚠️ GH_TARGET_UNAVAILABLE: this call resolved {pinned[0].slug} on {pinned[0].host}, but a "
                             f"later step named {named}; that step was not sent.", "target")
    try:
        from ouroboros.tool_access import build_resolved_resource_binding, folderless_scratch_dir

        cwd, env = pathlib.Path(ctx.repo_dir), _gh_env(ctx)
        if diagnostic_only:
            env.pop("GH_DEBUG", None)  # API tracing can dump response bodies into stderr.
            env.pop("DEBUG", None)  # The deprecated spelling still works in older gh.
        cmd = ["gh", *args]
        unbound = "⚠️ GH_TARGET_UNAVAILABLE: no directory could be bound for gh: {}"
        # A public invocation that named its repository addresses GitHub, not a checkout (#3613 for reads,
        # #2984 for writes): each leg, the ones that take no repo included, runs in the task's own task_drive.
        # The choice never depends on which folder exists: a fallback could write into another repository.
        explicit = _EXPLICIT_TARGET.get()
        branch = explicit and args[:1] == ["api"] and any(_BRANCH_SLOT.search(arg) for arg in args[1:])
        if explicit and not branch:
            try:
                cwd = build_resolved_resource_binding(ctx, operation="read", process_cwd="task_drive").target_path
            except ValueError as exc:
                return _refused(ctx, unbound.format(exc), "target")
        if repo is not _GENERIC_TRANSPORT:
            metadata = getattr(ctx, "task_metadata", {})
            metadata = metadata if isinstance(metadata, dict) else {}
            workspace = getattr(ctx, "workspace_root", None)
            room_dir = str(metadata.get("_project_room_dir") or "")
            project = str(getattr(ctx, "project_id", "") or "")
            if not repo and not explicit:
                note = str(metadata.get("_project_room_note") or "")
                selected = workspace or room_dir
                if note or (selected and not pathlib.Path(selected).is_dir()):
                    return _refused(
                        ctx, f"⚠️ GH_TARGET_UNAVAILABLE: {note or 'The selected Project directory is unavailable.'}",
                        "target")
                if project and not selected:
                    return _refused(ctx, "", "target", ToolResult(
                        status="error", code="TOOL_ARG_ERROR",
                        text="⚠️ GH_TARGET_REQUIRED: this Project has no repository directory; pass repo='[HOST/]OWNER/REPO'.",
                    ))
            # gh's directory is READ: each operation's own admission (registry, Observe, Presence, network,
            # credentials, disabled methods) already decided this call, and read-only children hold github_read.
            if not explicit or branch:
                try:
                    binding = build_resolved_resource_binding(ctx, operation="read", process_cwd="")
                except ValueError as exc:  # Never another directory, e.g. the system repository.
                    return _refused(ctx, unbound.format(exc), "target")
                cwd = binding.target_path
                if workspace and cwd != pathlib.Path(workspace).resolve(strict=False):
                    return _refused(ctx, "⚠️ GH_TARGET_UNAVAILABLE: the task's Project binding could not be resolved.",
                                    "target")
                # The resolver's default selection decides: kept body work (resource_intent system_repo) selects the
                # body checkout; work with no folder selects only its own scratch, where gh finds no branch.
                if branch and not (cwd.is_dir() and folderless_scratch_dir(ctx) is None):
                    return _refused(ctx, "⚠️ GH_TARGET_UNAVAILABLE: gh fills this route's {branch} from the selected "
                                         "folder, which is unavailable; name the branch in the route.", "target")
            if workspace or room_dir or project:
                env.pop("GH_REPO", None)  # Ambient defaults cannot replace the selected Project.
            if repo and args[:1] != ["api"]:  # API routes carry the repository.
                if args[:2] == ["repo", "view"]:
                    # `gh repo view [<repository>] [flags]` names its target positionally; its INHERITED FLAGS list
                    # only --help (gh 2.101 help), so `--repo` would be an unknown flag. Every other subcommand
                    # this module sends lists `-R, --repo [HOST/]OWNER/REPO`.
                    cmd[3:3] = [repo]
                else:
                    cmd.extend(["--repo", repo])
        env = package_git_env(cwd, env)  # gh asks Git in this folder which repository is meant
        if submitted is not None:
            submitted[0] = True
        launch = (cmd[0], str(cwd))
        if capture_to is not None:
            capture, returncode, stderr, timed_out = _capture_stdout(cmd, cwd, env, timeout, capture_to, max_bytes)
            if timed_out:
                return GhResult(False, f"⚠️ GH_TIMEOUT: exceeded {timeout}s.", None, None, "timeout")
            if capture.truncated:  # The cap ended the process; its exit says nothing about the command.
                return GhResult(True, "", None, None, "", capture)
            if returncode != 0:
                return _exit_failure(cmd, subprocess.CompletedProcess(cmd, returncode, "", stderr), stderr)
            return GhResult(True, "", returncode, None, "", capture)
        res = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            input=input_data,
            env=env,
        )
        if res.returncode != 0:
            return _exit_failure(cmd, res, res.stderr or "")
        return GhResult(True, res.stdout.strip(), res.returncode, None, "")
    except FileNotFoundError as e:
        missing = str(getattr(e, "filename", "") or "")
        if not missing or pathlib.Path(missing).name == "gh":
            return _refused(
                ctx, "⚠️ GH_ERROR: `gh` CLI not found. Install GitHub CLI and ensure it is on PATH (https://cli.github.com/)",
                "cli_missing", no_effect=first_submission)
        detail = truncate_within_limit(_redact_gh_diagnostic(str(e)), 600)
        return GhResult(False, f"⚠️ GH_ERROR: {detail}", None, None, "exception",
                        not_launched=bool(launch) and str(missing) in launch)
    except subprocess.TimeoutExpired:
        return GhResult(False, f"⚠️ GH_TIMEOUT: exceeded {timeout}s.", None, None, "timeout")
    except Exception as e:
        detail = truncate_within_limit(_redact_gh_diagnostic(str(e)), 600)
        # subprocess raises a refused exec or chdir naming the executable or the directory; nothing else does.
        unstarted = isinstance(e, OSError) and bool(launch) and str(getattr(e, "filename", "") or "") in launch
        return GhResult(False, f"⚠️ GH_ERROR: {detail}", None, None, "exception", not_launched=unstarted)


def _gh_cmd(args: List[str], ctx: ToolContext, timeout: int = 30, input_data: Optional[str] = None,
            *, repo: object = _GENERIC_TRANSPORT) -> str:
    return _gh_run(args, ctx, timeout=timeout, input_data=input_data, repo=repo).text


_REPO_RE = re.compile(r"^(?:(?P<host>[^/\s]+)/)?(?P<owner>[^/\s]+)/(?P<name>[^/\s]+)$")
_TARGET_URL_RE = re.compile(r"https://([^/\s]+)/([^/\s]+)/([^/\s]+)/?")
# gh's own placeholders for a repository; `{branch}` stays with gh, which reads it from the directory.
_ROUTE_SLOTS = re.compile(r"\{owner\}|\{repo\}|:owner\b|:repo\b")
# The branch forms of gh's endpoint pattern `(\:(owner|repo|branch)\b|\{[a-z]+\})` (its RE2 \b is ASCII; gh 2.86).
_BRANCH_SLOT = re.compile(r"\{branch\}|:branch\b", re.ASCII)
_GRAPHQL_LITERALS = re.compile(r'"""(?:\\.|(?!""")[\s\S])*"""|"(?:\\.|[^"\\])*"|#[^\r\n]*')


def _graphql_operations(document: str) -> set[str]:
    """Operation keywords at definition starts, excluding strings, comments and selection sets."""
    code = _GRAPHQL_LITERALS.sub(" ", document)
    operations, braces, parentheses, start = set(), 0, 0, True
    for token in re.findall(r"[A-Za-z_]\w*|[{}()]", code):
        if start:
            if token in ("query", "mutation", "subscription"):
                operations.add(token)
            elif token == "{":
                operations.add("query")  # shorthand operation
            start = False
        if token == "(":
            parentheses += 1
        elif token == ")":
            parentheses -= 1
        elif not parentheses:
            if token == "{":
                braces += 1
            elif token == "}":
                braces -= 1
                start = braces == 0
    return operations


def _split_repo(repo: str) -> Optional[tuple]:
    """``(host, owner, name)`` of an explicit ``[HOST/]OWNER/REPO``; None when it is not one."""
    match = _REPO_RE.fullmatch(str(repo or "").strip())
    return (match["host"] or "", match["owner"], match["name"]) if match else None


def _no_launch_yet() -> bool:
    """Whether this public invocation has launched no ``gh`` yet, so a refusal can attest it had no effect.

    Only a public invocation scope proves it; a direct internal call attests nothing."""
    submitted = _SUBMITTED.get()
    return submitted is not None and not submitted[0]


def _target_refusal(ctx: ToolContext, text: str) -> GhResult:
    return GhResult(False, _refuse(ctx, text, no_effect=_no_launch_yet()), None, None, "target")


def _ambient_repo(ctx: ToolContext) -> str:
    """``GH_REPO`` where it still selects the repository: ``_gh_run`` drops it once a Project is selected."""
    metadata = getattr(ctx, "task_metadata", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    selected = (getattr(ctx, "workspace_root", None) or getattr(ctx, "project_id", "")
                or metadata.get("_project_room_dir") or metadata.get("_project_room_note"))
    return "" if selected else os.environ.get("GH_REPO", "").strip()


def _project_is_bound(ctx: ToolContext) -> bool:
    """Whether an omitted repository denotes a selected Project rather than generic gh transport."""
    metadata = getattr(ctx, "task_metadata", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    return bool(getattr(ctx, "workspace_root", None) or getattr(ctx, "project_id", "")
                or metadata.get("_project_room_dir") or metadata.get("_project_room_note"))


def _selected_target(ctx: ToolContext, *, refuse: bool = True, repo: str = "",
                     timeout: int = 30) -> Tuple[Optional[GhTarget], Optional[GhResult]]:
    """The selected repository or a named hostless repo as GitHub names it, once per public invocation.

    ``gh repo view`` chooses it as ``gh pr`` and ``gh issue`` do, and its URL is the one answer that carries the
    host. An unresolved target is a typed refusal, never gh's default host; ``refuse=False`` leaves that refusal
    unpublished for a caller with its own fallback. Naming the target is a read, so it does not end the
    invocation's no-effect fact."""
    pinned, submitted = _PINNED.get(), _SUBMITTED.get()
    if pinned:
        return pinned[0], None
    launched = bool(submitted and submitted[0])
    if timeout < 1:
        res = GhResult(False, "⚠️ GH_TIMEOUT: the deadline of this call was reached before the request.",
                       None, None, "deadline")
    else:
        try:
            res = _gh_run(["repo", "view", "--json", "nameWithOwner,url"], ctx,
                          repo=repo or _ambient_repo(ctx), timeout=timeout)
        finally:
            if submitted is not None:
                submitted[0] = launched
    if res.failure in ("target", "cli_missing"):  # The transport already refused.
        return None, res
    try:
        info = json.loads(res.text) if res.ok else {}
    except ValueError:
        info = None
    where = _TARGET_URL_RE.fullmatch(str(info.get("url") or "")) if isinstance(info, dict) else None
    target = GhTarget(*where.groups()) if where else None
    if target is not None and target.slug.casefold() == str(info.get("nameWithOwner") or "").casefold():
        if pinned is not None:
            pinned.append(target)
        return target, None
    detail = res.text.removeprefix("⚠️ ") if not res.ok else f"gh named no repository URL: {res.text[:300]}"
    subject, form = (f"the host of {repo}", "HOST/OWNER/REPO") if repo else (
        "the selected repository's GitHub host", "[HOST/]OWNER/REPO")
    text = (f"⚠️ GH_TARGET_UNAVAILABLE: {subject} could not be resolved ({detail}), so "
            f"nothing else was sent; pass repo='{form}' to name it.")
    return None, _refused(ctx, text, "target") if refuse else GhResult(False, text, None, None, "target")


def _leg_target(ctx: ToolContext, repo: str, *, require_target: bool = False,
                host_lookup_timeout: Optional[int] = None) -> Tuple[Optional[GhTarget], Optional[GhResult]]:
    """The destination of one REST or GraphQL leg: an explicit repo as written, else the selected repository."""
    if not repo:
        if not (_project_is_bound(ctx) or _ambient_repo(ctx) or require_target):
            # Routes such as ``user`` and viewer-only GraphQL have no repository to resolve. Preserve the
            # generic transport; a bound Project or explicit ambient GH_REPO is handled by _selected_target below.
            return GhTarget("", "", ""), None
        return _selected_target(ctx) if host_lookup_timeout is None else _selected_target(ctx, timeout=host_lookup_timeout)
    parts = _split_repo(repo)
    if parts is None:
        return None, _target_refusal(ctx, "⚠️ GH_TARGET_INVALID: repo must be [HOST/]OWNER/REPO; omit it to use the selected Project.")
    if not parts[0] and host_lookup_timeout is not None:
        return _selected_target(ctx, repo=repo, timeout=host_lookup_timeout)
    return GhTarget(*parts), None


def _leaves_host(route: str, host: str) -> bool:
    """Whether gh would send ``route`` off ``host``: any route holding ``://`` is taken as the URL, whatever
    ``--hostname`` says. An HTTPS URL on the host or a subdomain of it (``api.``, ``uploads.``) stays."""
    if "://" not in route:
        return False
    try:
        url = urlsplit(route)
        name = (url.hostname or "").casefold()
    except ValueError:
        return True
    return url.scheme != "https" or not (name == host.casefold() or name.endswith("." + host.casefold()))


def _gh_api(ctx: ToolContext, route: str, *, repo: str, method: str = "GET", body: Optional[dict] = None,
            include: bool = False, timeout: int = 30) -> GhResult:
    """One REST call through ``gh api`` under the public repository binding.

    The repository placeholders are filled from the leg's target, explicit or resolved, and its host
    passed as ``--hostname``; ``gh api`` would otherwise fill them from the directory and still send
    the request to gh's default host. ``include`` keeps the status line and headers in the output
    (pagination reads the ``Link`` header)."""
    target, refusal = _leg_target(ctx, repo, require_target=bool(_ROUTE_SLOTS.search(route)))
    if target is None:
        return refusal or GhResult(False, "⚠️ GH_TARGET_UNAVAILABLE: no repository target.", None, None, "target")
    generic = not (target.host or target.owner or target.name)
    if not generic and target.host and _leaves_host(route, target.host):
        return _target_refusal(ctx, f"⚠️ GH_TARGET_INVALID: an absolute route must stay on {target.host}; pass that "
                                    "host in repo to address it.")
    args = ["api"]
    if method != "GET":
        args.extend(["--method", method])
    if include:
        args.append("--include")
    args.append(route if generic else _ROUTE_SLOTS.sub(lambda slot: target.owner if "owner" in slot[0] else target.name, route))
    if not generic and target.host:
        args.extend(["--hostname", target.host])
    input_data = None
    if body is not None:
        args.extend(["--input", "-"])
        input_data = json.dumps(body)
    return _gh_run(args, ctx, timeout=timeout, input_data=input_data, repo=repo)


def _gh_graphql(ctx: ToolContext, document: str, variables: dict, *, repo: str, repo_vars: bool = True,
                timeout: int = 30) -> GhResult:
    """One GraphQL call under the public repository binding; ``$owner``/``$name`` name the repository.

    The document and variables travel in one JSON envelope, preserving every variable's type."""
    target, refusal = _leg_target(ctx, repo, require_target=repo_vars)
    if target is None:
        return refusal or GhResult(False, "⚠️ GH_TARGET_UNAVAILABLE: no repository target.", None, None, "target")
    args = ["api", "graphql", "--input", "-"]
    values = dict(variables or {})
    generic = not (target.host or target.owner or target.name)
    if repo_vars and not generic:
        values = {"owner": target.owner, "name": target.name, **values}
    if not generic and target.host:
        args.extend(["--hostname", target.host])
    return _gh_run(args, ctx, timeout=timeout, repo=repo,
                   input_data=json.dumps({"query": document, "variables": values}))


def _http_refused(res: GhResult) -> bool:
    """gh exited on GitHub's own 4xx answer, the one HTTP status that refuses a REST request before it applies.

    The general no-send fact for direct API writes; a caller whose request can change several fields still
    reads back what GitHub holds before it calls the request not applied."""
    return res.failure == "exit" and res.http_status is not None and 400 <= res.http_status < 500


def _send_facts(res: GhResult) -> str:
    """The facts of a failed gh send, never a verdict: gh's exit and HTTP status, a timeout, or a lost answer.

    A nonzero exit alone does not prove GitHub rejected the request (gh can fail after the server acted), so
    callers report the effect as unconfirmed and read it back instead of calling it refused."""
    if res.failure == "exit":
        facts = ", ".join(filter(None, [f"exit {res.exit_code}" if res.exit_code is not None else "",
                                        f"HTTP {res.http_status}" if res.http_status else ""]))
        return f"ended with {facts or 'a nonzero exit'}: {res.text}"
    if res.failure == "timeout":
        return f"timed out: {res.text}"
    return f"failed without an answer ({res.failure}): {res.text}"



def _note_merge(ctx: ToolContext, record_id: str, receipt: Dict[str, Any]) -> None:
    """Keep a merge that names a review record on that record (``review_doctrine.MERGED_UNDER_KEY``), so the work
    that owns the record reads it whoever merged (a parent merging its child's reviewed change included), then let
    this task's review accounts read the family again at this tool boundary: the family alone, so no record's raw
    answers come back as news. A record that cannot be revised keeps the merge on this task's receipt alone."""
    from ouroboros.review_doctrine import MERGED_UNDER_KEY
    from ouroboros.review_history_view import queue_review_history_context
    from ouroboros.review_ledger import RecordUnchanged, ledger_root, record_revision, revise_record

    fact = {"task_id": str(ctx.task_id or ""), "receipt_id": str(receipt.get("receipt_id") or ""),
            "pr": receipt.get("number"), "merged_at": (receipt.get("outcome") or {}).get("merged_at")}

    def note(record: Dict[str, Any]) -> Dict[str, Any]:  # the revision it writes is named: no later review
        kept = [row for row in record.get(MERGED_UNDER_KEY) or [] if isinstance(row, dict)]
        if any(row.get("receipt_id") == fact["receipt_id"] for row in kept):
            raise RecordUnchanged
        return {**record, MERGED_UNDER_KEY: [*kept, {**fact, "revision": record_revision(record) + 1}]}
    try:
        revise_record(ledger_root(ctx), record_id, note)
    except (OSError, ValueError):
        pass
    queue_review_history_context(ctx, family="commit")


def _pr_merge(ctx: ToolContext, number: int, expected_head_sha: str, method: str,
              review_task_ids: Optional[List[str]] = None, reviewed_head_sha: str = "",
              reviewed_base_sha: str = "", review_scope: str = "full", review_verdict: str = "",
              review_record_id: str = "", repo: str = "", checks: Optional[List[dict]] = None,
              continue_receipt_id: str = "") -> str:
    """Thin transport binding; the receipt contract lives in ``merge_receipts``."""
    from ouroboros.merge_receipts import REVIEW_SCOPES, _VERDICT_RE, _sha, run_pr_merge
    from ouroboros.tool_access import canonical_data_root
    from ouroboros.update_qualification import STATES

    if checks is not None and (not isinstance(checks, list) or any(
            not isinstance(row, dict) or not isinstance(row.get("name"), str) or not row["name"].strip()
            or row.get("status") not in STATES or not isinstance(row.get("detail", ""), str) for row in checks)):
        return _refuse(ctx, "⚠️ TOOL_ARG_ERROR: checks need name, status (passed, failed, not_run, unknown) and optional detail.",
                       no_effect=True)

    if review_scope not in REVIEW_SCOPES:
        return _refuse(ctx, "⚠️ TOOL_ARG_ERROR: review_scope is full or delta; nothing was merged.", no_effect=True)
    if review_verdict and not _VERDICT_RE.fullmatch(review_verdict):
        return _refuse(ctx, (
            f"⚠️ TOOL_ARG_ERROR: review_verdict must match {_VERDICT_RE.pattern}: a letter, then at most 39 "
            "letters, digits, spaces, '_' or '-' (e.g. PASS, PASS_WITH_ADVISORIES). The "
            f"{len(review_verdict)}-character value was refused, not shortened; nothing was merged."), no_effect=True)
    record_id = str(review_record_id or "").strip()
    # Any stated review fact is the caller's declaration, a bound record's narrower scope included: a record supplies
    # the reviewed subject, never the scope the merging agent states it reviewed.
    declared = ({"reviewed_head_sha": _sha(reviewed_head_sha), "reviewed_base_sha": _sha(reviewed_base_sha),
                 "scope": review_scope, "verdict": review_verdict}
                if (reviewed_head_sha or reviewed_base_sha or review_verdict or review_scope != "full"
                    or (review_task_ids and not record_id)) else None)
    receipt = run_pr_merge(
        ctx, lambda args, **kw: _gh_run(args, ctx, repo=repo, diagnostic_only=True, **kw),
        lambda args, **kw: _gh_run(args, ctx, diagnostic_only=True, **kw),
        lambda args, **kw: _merge_answer(_gh_run(args, ctx, diagnostic_only=True, **kw)),
        drive_root=canonical_data_root(ctx), task_id=str(ctx.task_id or ""), number=int(number or 0),
        expected_head_sha=expected_head_sha, method=method, continue_receipt_id=str(continue_receipt_id or "").strip(),
        review={"declared": declared, "task_ids": list(review_task_ids or []), "record_id": record_id, "checks": checks})
    if receipt.get("refused"):
        code = "TOOL_ARG_ERROR" if receipt["refused"] == "arguments" else "TOOL_ERROR"
        return _refuse(ctx, f"⚠️ PR_MERGE_REFUSED: {receipt['refused']} — {receipt.get('detail', '')}", code, no_effect=True)
    from ouroboros.merge_receipts import (card_row_text, merged_by, no_effect_request, queued_earlier_note,
                                          read_only_lookup, request_reach)

    status = (receipt.get("outcome") or {}).get("status", "unknown")
    merged_record = ((receipt.get("review") or {}).get("record") or {}).get("record_id")
    if status == "merged" and merged_record:
        _note_merge(ctx, str(merged_record), receipt)
    # The stored outcome is GitHub's readback; the receipt's own request may still be proven to have changed nothing.
    ended = no_effect_request(receipt).removeprefix("request ")
    refused = bool(ended) and status != "merged"
    effect = receipt.get("effect") or {}
    # pr_merge is a merge request, never the status reader, and no answer promises what a later call will do: another
    # call's readback can end the hold this one sees. Status is github_read's; a repeat belongs to merge intent.
    held = bool(receipt.get("plain_held"))
    reads = read_only_lookup((receipt.get("repo") or {}).get("url"), receipt["number"], queue=bool(
        (receipt.get("observed_after") or {}).get("auto_merge"))) + " reads the PR without merging."
    # A new decision follows a request whose effect is recorded and settled; an intent alone may still be sent. It is
    # named only while a continuation would be claimed now (``continue_refused``), else the reason it would not.
    decidable = (status in ("unknown", "refused") and effect and receipt.get("state") == "settled"
                 and not effect.get("ok") and not receipt.get("continued_by"))
    why_not = str(receipt.get("continue_refused") or "")
    # Only a request proven to have changed nothing, or the sender's own proof, says whose merge GitHub shows.
    shown = merged_by(receipt)
    after = shown or ((
        "A new pr_merge call for the PR's current head may send one." if not held else
        "pr_merge reads back only as long as a receipt of this PR is still observed, then may send a new merge "
        "request: call it only to merge." + ((
            " To decide one new request for the same head and method, call pr_merge with "
            f"continue_receipt_id='{receipt['receipt_id']}'." if not why_not else
            f" No new request can be decided for it now: {why_not}.") if decidable else "")) + f" {reads}")
    lines = [card_row_text(receipt, codes=True), f"receipt_id={receipt['receipt_id']} (task result: merge_receipts)"]
    if receipt.get("continues"):
        lines.append(f"This request continues receipt {receipt['continues']}, whose own outcome stays as recorded.")
    prior = receipt.get("prior_status", "unknown") if receipt.get("readback_only") else None
    if receipt.get("rejoined"):  # only the receipt's recorded effect says whether the decision's request went out
        sent_as = request_reach(receipt)
        since = f"Receipt {receipt['continued_by']} continued it since. " if receipt.get("continued_by") else ""
        lines.append(f"This decision {sent_as}, so this call only read GitHub back and sent no new merge request. "
                     + since + after)
    elif prior == "merged":
        lines.append("This PR's merge is already recorded in this receipt, so this call only read GitHub back "
                     f"and sent no new merge request. {shown}")
    elif prior == "":
        lines.append("An earlier or concurrent request for this PR holds its merge intent with no recorded outcome "
                     "yet, so this call only read GitHub back and sent no new merge request.")
    elif prior is not None and ended:
        lines.append(f"The earlier merge request for this PR was {ended} and changed nothing, so it holds no task "
                     f"custody; this call only read GitHub back and sent no new merge request. {after}")
    elif prior is not None:
        lines.append("An earlier request for this PR had no confirmed outcome, so this call only read GitHub back "
                     "and sent no new merge request. " + after)
    elif ended and (status != "refused" or held):
        lines.append(f"This merge request was {ended} and changed nothing, so it holds no task custody. {after}")
    if not any((shown or reads) in line for line in lines):
        lines.append(after)  # every answer names whose merge GitHub shows, or the read that cannot merge
    # The receipt's retained, already bounded and redacted gh facts belong in this local
    # response (#1555); the public PR-body block never carries them.
    if effect and not effect.get("ok"):
        facts = ", ".join([f"failure={effect.get('failure') or 'unknown'}"] + [
            f"{key}={effect[key]}" for key in ("exit_code", "http_status") if effect.get(key) is not None] + (
            ["gh could not be started, so it was not sent"] if effect.get("not_launched") else []))
        output = str(effect.get("output") or "").strip()
        lines.append(("Earlier merge request: " if receipt.get("readback_only") else "Merge request: ")
                     + facts + (f": {output}" if output else ""))
    if (receipt.get("outcome") or {}).get("reason"):
        # The first line already names the latest readback beside an earlier queue state.
        lines.append(("Earlier GitHub readback: " if queued_earlier_note(receipt) else "GitHub readback: ")
                     + f"{receipt['outcome']['reason']}.")
    if "snapshot_gap" in receipt:
        # gh's view never authorizes a send; reading the PR needs no pr_merge call, whose next one may send.
        reading = "The observation and review coverage above are from the retained receipt." if receipt.get(
            "retained_observation") else "The technical readback does not establish the current PR base SHA."
        lines.append(f"GitHub PR snapshot unavailable ({receipt['snapshot_gap'] or 'no diagnostic'}). {reading}"
                     + ("" if any(reads in line for line in lines) else f" {reads}"))
    publication = receipt.get("publication") or {}
    if receipt.get("receipt_write_gap"):
        lines.append("⚠️ Merge receipt persistence is unknown after the external effect: "
                     + receipt["receipt_write_gap"])
    # Only a call that still reads this receipt back retries an owed projection, and a refusal refreshes only a
    # projection that already existed. While a receipt of the PR is observed a plain call reads back; once none
    # is, a call may send: neither wording promises what a later call does.
    owed = status in ("merged", "queued")
    stale = "; it may still show the earlier outcome, and a new pr_merge call may send a new merge request."
    retry = ("; a later pr_merge call retries it only if it still reads this receipt back, and is otherwise a new "
             "merge request: call it only to merge.")
    body_read = receipt.get("body_read") or {}
    if (owed or publication) and (publication.get("body") or {}).get("status") != "published":
        lines.append("⚠️ The PR-body receipt block was not confirmed" + (retry if owed or held else stale))
    elif publication and not body_read.get("read"):  # a retained confirmation is a past observation, not this call's
        lines.append("⚠️ The PR-body receipt block was last confirmed by an earlier read; " + (
            f"this call's confirmation read of it failed ({body_read['unread']})" if body_read.get("unread")
            else "this call made no confirmation read of it") + ", so this call does not confirm it is still there.")
    card = publication.get("card") or {}
    if (owed or publication) and card.get("status") not in ("owed", "delivered"):
        lines.append("⚠️ The task-card receipt is not confirmed: " + str(card.get("reason") or "publication unknown")
                     + (retry if owed or held else stale))
    text = "\n".join(lines)
    word = "refused" if refused else status
    accepted = word in ("merged", "queued")
    return _publish_tool_result(ctx, ToolResult(
        status="ok" if accepted else "error", code="OK" if accepted else "TOOL_ERROR",
        text=text if accepted else f"⚠️ PR_MERGE_{word.upper()}: " + text,
        # A merge GitHub shows beside this receipt's refused request is another request's, never this operation's.
        meta={"operation_outcome": "completed_no_effect" if ended else "completed" if status == "merged" else "unknown"}))


def _github_read(ctx: ToolContext, method: str = "", repo: str = "", **args) -> str:
    """``github_read``: the methods live in ``github_read`` and call this module's transport."""
    from ouroboros.tools.github_read import run_read

    return run_read(ctx, method, repo, **args)


def _github_write(ctx: ToolContext, method: str = "", repo: str = "", **args) -> str:
    """``github_write``: the methods and the receipt live in ``github_write``; the transport is this module's."""
    from ouroboros.tools.github_write import run_write

    return run_write(ctx, method, repo, **args)


def get_tools() -> List[ToolEntry]:
    from ouroboros.tools.github_read import SCHEMA as READ_SCHEMA
    from ouroboros.tools.github_write import SCHEMA as WRITE_SCHEMA

    tools = [
        ToolEntry("github_read", READ_SCHEMA, _github_read),
        ToolEntry("github_write", WRITE_SCHEMA, _github_write),
        ToolEntry("pr_merge", {
            "name": "pr_merge",
            "description": (
                "Merge a GitHub PR at the expected head by your method with declared checks including cost_contract "
                "(work as unrelated history grows). One synchronous request, no auto-merge, queue or admin. No send "
                "on auto-merge, blocked, behind or conflicting PRs. Records the named host review or your declaration "
                "beside host observations, reads GitHub back and puts the receipt in this task's record, card and PR "
                "body. Missing review is disclosed, never a lock. Call it "
                "only to merge, never to check status: github_read(method='get', kind='pr', target=NUMBER, "
                "repo='[HOST/]OWNER/REPO') reads a PR without merging. A plain repeat reads an earlier unknown or "
                "queued request's receipt back and publishes it only if that receipt is still observed when the call "
                "runs; otherwise it sends. continue_receipt_id is the explicit decision to send one new request "
                "after an unconfirmed one. "
                "Distinct from stage_pr_merge, which stages a local merge for a reviewed commit."
            ),
            "parameters": {"type": "object", "properties": {
                "number": {"type": "integer", "description": "PR number"},
                "expected_head_sha": {"type": "string", "description": "The PR head you intend to merge; GitHub refuses if it moved"},
                "method": {"type": "string", "enum": ["merge", "squash", "rebase"]},
                "checks": {"type": "array", "description": "Declare full_battery and its cost_contract (tests/test_cost_contract.py, scale and not integration). List partial runs apart. Explain skips and accepted FAILs. Missing = unknown. Merge/squash commits keep details.",
                           "items": {"type": "object", "properties": {
                               "name": {"type": "string"},
                               "status": {"type": "string", "enum": ["passed", "failed", "not_run", "unknown"]},
                               "detail": {"type": "string"}}, "required": ["name", "status"]}},
                "review_task_ids": {"type": "array", "items": {"type": "string"}, "default": [],
                                    "description": "Task ids of the reviews you rely on; the host records whether each "
                                                   "completed, not its kind or reviewed subject"},
                "reviewed_head_sha": {"type": "string", "default": "", "description": "The head those reviews covered (declared)"},
                "reviewed_base_sha": {"type": "string", "default": "", "description": "The base those reviews covered (declared)"},
                "review_scope": {"type": "string", "enum": ["full", "delta"], "default": "full",
                                 "description": "delta = only the change since an earlier review; never counted as whole-PR coverage"},
                "review_verdict": {"type": "string", "default": "", "maxLength": 40,
                                   "description": "Your declared verdict, recorded as your statement, never as the host "
                                                  "review result; must match ^[A-Za-z][A-Za-z0-9_ -]{0,39}$, e.g. PASS"},
                "continue_receipt_id": {"type": "string", "default": "", "description": (
                    "receipt_id of this task's latest unconfirmed or refused merge request for this PR: decide one "
                    "new request for its same head and method while GitHub shows the PR open without a queue. That "
                    "receipt keeps its own outcome; repeating this decision returns its request without sending "
                    "again. Review arguments left empty reuse that receipt's review.")},
                "review_record_id": {"type": "string", "default": "",
                                     "description": "Id of the host review record to bind (e.g. the review_record_id commit_reviewed "
                                                    "returns); the host then reads the reviewed subject and verdict from it instead "
                                                    "of your declaration. An id with no record is refused before any merge"},
            }, "required": ["number", "expected_head_sha", "method"]},
        }, _pr_merge),
    ]
    # Wrapped here, not at definition: nested handler calls share one invocation.
    tools = [replace(entry, handler=_one_invocation(entry.handler)) for entry in tools]
    for entry in tools:
        entry.schema["parameters"]["properties"]["repo"] = {
            "type": "string", "default": "",
            "description": "[HOST/]OWNER/REPO; omitted, the active Project's repository. Required in a Project without a repository folder. Without HOST, gh's default.",
        }
    return tools
