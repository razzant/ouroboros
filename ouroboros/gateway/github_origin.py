"""Owner's optional GitHub code copy: read-only preview, exact confirmation, or local only; no push. Its own shapes."""

from __future__ import annotations

import hashlib
import hmac
import json
import subprocess
import threading
from uuid import uuid4

from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros.settings_defaults import GITHUB_LOCAL_REVISION
from ouroboros.deployment_policy import PACKAGED_BODY, body_owner, body_replacement_refusal, body_status, choice_refusal
from ouroboros.gateway._helpers import request_json_or, run_sync_to_completion
from ouroboros.gateway.owner_settings import (
    MANAGED_BY_DEPLOYMENT, CommitBoundary, _owner_update_settings, fields_on_saved_document, owner_audit, owner_write_guard,
    post_commit_failure_response, record_settings_change, settings_document_digest, settings_document_mutation, settings_read_view,
    settings_receipt, settings_write_refusal, unsaved_error,
)
from ouroboros.launch_roots import packaged_body
from ouroboros.repo_remotes import (
    GitHubHTTPError, GitHubRemoteClient, OriginEndpoints, automatic_push_off, check_github_origin_url, github_repo_slug,
    github_copy_transport_refusal, origin_endpoints, read_created_private_repo, remote_repo_identity,
)
from ouroboros.gateway.client_contracts import SettingsReceipt
from ouroboros.gateway.onboarding_host import _reset_interrupted_response

try:  # Python 3.11+
    from typing import Literal, NotRequired, TypedDict  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - CI supports Python 3.10.
    from typing_extensions import Literal, NotRequired, TypedDict  # type: ignore[assignment]


class GitHubOriginStatus(TypedDict):
    token_saved: bool
    saved_repo: str
    current: str
    local_only: bool
    packaged_installation: NotRequired[str]  # an installed package has no code copy: its body owner's words


class GitHubOriginRequest(TypedDict):
    action: Literal["connect", "create_private", "local_only"]
    target: NotRequired[str]
    confirmation: NotRequired[str]


class GitHubOriginPreview(TypedDict):
    status: Literal["preview"]
    account: str
    repo: str
    visibility: Literal["public", "private", "internal"]
    current: str
    confirmation: str


class GitHubOriginSaved(SettingsReceipt):
    status: Literal["saved"]
    repo: str
    visibility: Literal["public", "private", "internal"]


class GitHubOriginLocalOnly(SettingsReceipt):
    status: Literal["local_only"]


_confirming = threading.Lock()


def _setting_text(values: dict, key: str) -> str:
    return str(values.get(key) or "").strip()


def code_copy_credential_effect_keys(body: dict, unset: tuple[str, ...], current: dict, changed: list) -> list:
    """Retry clearing a stale app credential on explicit Remove, without marking the setting as changed.

    The Remove button saves just the empty secret field; a blank on an unrelated save is not Remove.
    """
    if (body.get("GITHUB_TOKEN") == "" and not unset
            and body.keys() <= {"GITHUB_TOKEN", "if_unchanged", "unset"}
            and "GITHUB_TOKEN" not in changed and not _setting_text(current, "GITHUB_TOKEN")):
        return [*changed, "GITHUB_TOKEN"]
    return changed


def _read_choice() -> tuple[str, str, str]:
    values, document = settings_read_view(strict=True)
    return (_setting_text(values, "GITHUB_TOKEN"), _setting_text(values, "GITHUB_REPO"),
            _setting_text(document, GITHUB_LOCAL_REVISION))


def local_code_fields() -> dict:
    return {"GITHUB_REPO": "", GITHUB_LOCAL_REVISION: uuid4().hex}


def _local_copy_status() -> JSONResponse:
    from supervisor import git_ops
    from supervisor.git_ops_remotes import personal_copy_refusal

    token, saved, _ = _read_choice()
    try:
        repo_dir = git_ops.current_repo_dir()
        if packaged_body(repo_dir):  # no Git of its own, so no copy of its code
            return JSONResponse({"token_saved": bool(token), "saved_repo": github_repo_slug(saved), "current": "",
                                 "local_only": False, PACKAGED_BODY: body_status()})
        current = origin_endpoints(repo_dir)
        effective = "" if personal_copy_refusal(current) else OriginEndpoints(current.push, current.push).display
        return JSONResponse({"token_saved": bool(token), "saved_repo": github_repo_slug(saved), "current": effective,
                             "local_only": automatic_push_off(repo_dir)})
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return unsaved_error("This computer's Git repository could not be read.", 503, code="git_unavailable")


def _preview(repodir, current, client: GitHubRemoteClient, action: str, requested: str) -> tuple[dict, int]:
    login = client.current_login()
    if action == "create_private":
        slug = github_repo_slug(f"{login}/{requested}", allow_url=False)
        if not slug:
            raise ValueError("Enter a new repository name of letters, digits, '.', '-' or '_', "
                             "without the account name, a URL or a .git ending.")
        if client.repo_info(slug) is not None:
            raise ValueError("That repository already exists. Choose a different name, or connect the existing repository.")
        visibility, repo_id = "private", 0
    else:
        proposed = github_repo_slug(requested)
        if not proposed:
            raise ValueError("Enter a GitHub repository as owner/name.")
        repo = client.repo_info(proposed)
        if repo is None:
            raise ValueError("This GitHub account cannot see the repository. Check its name and the saved token.")
        slug, visibility, repo_id = remote_repo_identity(repo)
    if current.matches(slug):
        if refusal := github_copy_transport_refusal((*current.fetch, *current.push)):
            raise ValueError(refusal)
    else:
        if not current.replaceable:
            raise ValueError("This origin has custom Git addresses. Change it through Git instead.")
        check_github_origin_url(repodir, slug)
    return {"account": login, "repo": slug, "visibility": visibility, "current": current.display}, repo_id


def _target_refusal(slug: str) -> JSONResponse | None:
    from supervisor.git_ops_remotes import copy_target_refusal

    if refusal := copy_target_refusal(slug):
        return unsaved_error(refusal, 409, code="managed_origin")
    if refusal := choice_refusal("GITHUB_REPO", slug):
        return unsaved_error(refusal, 403, code=MANAGED_BY_DEPLOYMENT)
    return None


def _save_choice(request: Request, slug: str, digest: str, boundary: CommitBoundary, *,
                 audit: dict, commit_if_current=None) -> dict | None:
    """Write the choice and project it into the environment as every settings write does."""
    from ouroboros.config import apply_settings_to_env, get_runtime_mode, load_settings

    fields = {"GITHUB_REPO": slug} if slug else local_code_fields()
    changes = _owner_update_settings(fields_on_saved_document(fields), expected_digest=digest,
                                     boundary=boundary, commit_if_current=commit_if_current)
    owner_audit(request, "github_origin", audit)
    record_settings_change(request, changes)
    boundary.at("environment projection")
    apply_settings_to_env({**load_settings(), "OUROBOROS_RUNTIME_MODE": get_runtime_mode()})
    return changes


def _same_choice(choice, repo_dir, current, local_only) -> bool:
    from supervisor import git_ops

    return (_read_choice() == choice and git_ops.current_repo_dir() == repo_dir
            and automatic_push_off(repo_dir) == local_only
            and origin_endpoints(repo_dir) == current and git_ops._managed_remote_name() != "origin")


def _apply_choice(request: Request, *, choice, repo_dir, current, local_only, client, action, preview) -> JSONResponse:
    slug = preview["repo"]
    if not _same_choice(choice, repo_dir, current, local_only):
        return unsaved_error("The GitHub account or code copy changed. Preview it again.", 409, code="preview_changed")
    # Network calls hold only the code-copy decision lane, never the shared settings lock.
    created = action == "create_private"
    if (refusal := _reset_interrupted_response(request, settings_write=True)) is not None:
        return refusal
    if created:
        try:
            read_created_private_repo(client, slug)
        except (OSError, ValueError, RuntimeError) as exc:
            if isinstance(exc, GitHubHTTPError) and exc.method == "POST" and exc.status in (400, 401, 403, 404, 409, 422, 429):
                reason = {401: "GitHub did not accept the saved token.", 403: "GitHub denied permission to create this repository.",
                          422: "GitHub rejected this repository name."}.get(exc.status, "GitHub refused the creation request.")
                return unsaved_error(reason + " No repository was created by this request.", 409, code="creation_refused")
            return unsaved_error(f"GitHub may have created {slug}. Check it on GitHub and check the current "
                                 "code copy here before trying again.", 502, code="creation_unverified")
    created_note = " The private repository was created." if created else ""
    try:
        return _connect_choice(request, choice=choice, repo_dir=repo_dir, current=current, local_only=local_only,
                               action=action, preview=preview, created_note=created_note)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        if refusal := settings_write_refusal(exc):
            return _after_creation(refusal, created_note)
        return unsaved_error("Git could not confirm the code copy. Check the current destination before trying again." + created_note,
                             503, code="origin_unconfirmed")


def _after_creation(refusal: JSONResponse, note: str) -> JSONResponse:
    if not note:
        return refusal
    body = json.loads(refusal.body)
    body["error"] += note
    return JSONResponse(body, status_code=refusal.status_code)


class _ConnectionRefused(RuntimeError):
    def __init__(self, response: JSONResponse):
        super().__init__("Code copy was not connected")
        self.response = response


def _connect_choice(request: Request, *, choice, repo_dir, current, local_only, action, preview, created_note) -> JSONResponse:
    from supervisor import git_ops

    slug = preview["repo"]
    with settings_document_mutation():
        digest = settings_document_digest()
        if not _same_choice(choice, repo_dir, current, local_only):
            return unsaved_error("The code copy changed. Preview it again." + created_note, 409, code="preview_changed")
        boundary = CommitBoundary()
        connected = False

        def connect_and_commit(commit):
            nonlocal connected
            if (refusal := _reset_interrupted_response(request, settings_write=True)) is not None:
                raise _ConnectionRefused(_after_creation(refusal, created_note))
            if (git_ops.current_repo_dir() != repo_dir or automatic_push_off(repo_dir) != local_only
                    or origin_endpoints(repo_dir) != current or git_ops._managed_remote_name() == "origin"):
                raise _ConnectionRefused(unsaved_error("The code copy changed. Preview it again." + created_note,
                                                       409, code="preview_changed"))
            if refusal := choice_refusal("GITHUB_REPO", slug):
                raise _ConnectionRefused(unsaved_error(refusal + created_note, 403, code=MANAGED_BY_DEPLOYMENT))
            ok, message, _ = git_ops.configure_personal_remote(slug, choice[0], expected=current)
            if not ok:
                raise _ConnectionRefused(unsaved_error(message + created_note, 502, code="origin_unconfirmed"))
            connected = True
            commit()
            return True

        try:
            changes = _save_choice(request, slug, digest, boundary, audit={"choice": action, **preview},
                                   commit_if_current=connect_and_commit)
        except _ConnectionRefused as exc:
            return exc.response
        except Exception as exc:
            if boundary.committed:
                return post_commit_failure_response(exc, boundary)
            if not connected:
                raise
            return unsaved_error("Git connected the code copy, but the settings file could not be saved. "
                                 "Check the current code copy before trying again." + created_note, 409, code="origin_connected_not_saved")
    return JSONResponse({"status": "saved", "repo": slug, "visibility": preview["visibility"], **settings_receipt(changes)})


class LocalCodeChoiceFailure(RuntimeError):
    def __init__(self, message: str, *, pushes_off: bool):
        super().__init__(message)
        self.pushes_off = pushes_off

    def response(self) -> JSONResponse:
        return unsaved_error(str(self), 409 if self.pushes_off else 502,
                             code="local_only_not_saved" if self.pushes_off else "origin_unconfirmed")


def commit_local_code_choice(commit) -> bool:
    """Both writers enter here only after the settings writer has checked the pending save."""
    from supervisor.git_ops_remotes import keep_code_local

    ok, message = keep_code_local()
    if not ok:
        raise LocalCodeChoiceFailure(message, pushes_off=False)
    try:
        commit()
    except Exception:
        raise LocalCodeChoiceFailure("Automatic pushes are off, but the settings file could not be saved. "
                                     "Save again to clear the saved code copy.", pushes_off=True) from None
    return True


def _packaged_refusal() -> JSONResponse | None:
    """An installed package has no Git of its own, so no copy of its code to connect, create or keep local; whoever
    replaces that package, its installer or an administrator, says so."""
    from supervisor import git_ops

    return (unsaved_error(body_replacement_refusal(), 403, code=body_owner())
            if packaged_body(git_ops.current_repo_dir()) else None)


def unconfirmed_code_copy_refusal(current: dict, saved: dict) -> JSONResponse | None:
    """Clearing the code copy is the owner's choice like any other (``local_code_choice_refusal``). A save that names
    another one needs its GitHub preview first, which an installed package does not have."""
    code_copy = _setting_text(current, "GITHUB_REPO")
    if not code_copy or code_copy == _setting_text(saved, "GITHUB_REPO"):
        return None
    return _packaged_refusal() or unsaved_error(
        "Preview and confirm a GitHub code copy first: Settings › Accounts and keys, or "
        "POST /api/settings/github-origin.", 409, code="github_origin_confirmation_required")


def local_code_choice_refusal(request: Request) -> JSONResponse | None:
    if (refusal := _reset_interrupted_response(request, settings_write=True) or _packaged_refusal()) is not None:
        return refusal
    if reason := choice_refusal("GITHUB_REPO", ""):
        return unsaved_error(reason, 403, code=MANAGED_BY_DEPLOYMENT)
    return None


def _keep_local_only(request: Request) -> JSONResponse:
    if (refusal := local_code_choice_refusal(request)) is not None:
        return refusal
    with settings_document_mutation():
        digest = settings_document_digest()
        _token, saved, _ = _read_choice()
        boundary = CommitBoundary()
        try:
            changes = _save_choice(request, "", digest, boundary, audit={"choice": "local_only", "repo": github_repo_slug(saved)},
                                   commit_if_current=commit_local_code_choice)
        except Exception as exc:
            if boundary.committed:
                return post_commit_failure_response(exc, boundary)
            if isinstance(exc, LocalCodeChoiceFailure):
                return exc.response()
            if refusal := settings_write_refusal(exc):
                return refusal
            return unsaved_error("The local code-copy choice could not be saved.", 409, code="local_choice_unavailable")
    return JSONResponse({"status": "local_only", **settings_receipt(changes)})


def github_origin_request_kind(body: object) -> Literal["preview", "write"] | None:
    """Only an understood preview shape is read-only for the browser policy."""
    if not isinstance(body, dict):
        return None
    action = body.get("action")
    if action == "local_only":
        return "write"
    confirmation = body.get("confirmation", "")
    if (action not in ("connect", "create_private")
            or not isinstance(body.get("target"), str) or not isinstance(confirmation, str)):
        return None
    if confirmation:
        return "write"
    return "preview" if body.keys() <= {"action", "target", "confirmation"} else None


def _github_origin(request: Request, body: dict) -> JSONResponse:
    from supervisor import git_ops

    if (refusal := _packaged_refusal()) is not None:
        return refusal
    action = body["action"]
    if action == "local_only":
        return _keep_local_only(request)
    target, confirmation = body["target"], body.get("confirmation", "")
    choice = _read_choice()
    token, saved, revision = choice
    if not token:
        return unsaved_error("Save a GitHub token first.", 400, code="no_github_token")
    try:
        repo_dir = git_ops.current_repo_dir()
        if git_ops._managed_remote_name() == "origin":
            return unsaved_error("This origin is the update source of this installation.", 409, code="managed_origin")
        current = origin_endpoints(repo_dir)
        local_only = automatic_push_off(repo_dir)
        # What this computer already refuses never reaches GitHub; the name GitHub confirms is judged again below.
        proposed = github_repo_slug(target) if action == "connect" else ""
        if proposed and (refusal := _target_refusal(proposed)):
            return refusal
        client = GitHubRemoteClient(token)
        preview, repo_id = _preview(repo_dir, current, client, action, target.strip())
        if refusal := _target_refusal(preview["repo"]):
            return refusal
        identity = [action, preview, repo_id, saved, revision, str(repo_dir), local_only, current.fetch, current.push, current.separate_push]
        binding = hmac.new(token.encode(), json.dumps(identity, sort_keys=True).encode(), hashlib.sha256).hexdigest()
        if not confirmation:
            return JSONResponse({"status": "preview", **preview, "confirmation": binding})
        if not hmac.compare_digest(binding.encode("ascii"), confirmation.encode()):
            return unsaved_error("The account, address or visibility changed. Preview it again.", 409, code="preview_changed")
        return _apply_choice(request, choice=choice, repo_dir=repo_dir, current=current, local_only=local_only,
                             client=client, action=action, preview=preview)
    except GitHubHTTPError as exc:
        if exc.status in (401, 403):
            return unsaved_error("GitHub did not accept the saved token." if exc.status == 401 else
                                 "GitHub denied this account access to the repository.", 403, code="github_access_denied")
        return unsaved_error("GitHub could not check the destination.", 502, code="github_origin_unavailable")
    except ValueError as exc:
        return unsaved_error(str(exc), 400, code="github_origin_refused")
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        if refusal := settings_write_refusal(exc):
            return refusal
        return unsaved_error("Could not check the GitHub account or this computer's Git remote.", 502, code="github_origin_unavailable")


def _submit(request: Request, body: dict) -> JSONResponse:
    if body.get("action") == "local_only":
        return _github_origin(request, body)
    if not _confirming.acquire(blocking=False):
        return unsaved_error("Another code-copy choice is being confirmed.", 409, code="origin_busy")
    try:
        return _github_origin(request, body)
    finally:
        _confirming.release()


@owner_write_guard
async def api_github_origin(request: Request) -> JSONResponse:
    if request.method in ("GET", "HEAD"):
        return await run_sync_to_completion(_local_copy_status)
    if request.method != "POST":
        raise HTTPException(405, headers={"Allow": "GET, HEAD, POST"})
    if (refusal := _reset_interrupted_response(request, settings_write=True)) is not None:
        return refusal  # Before asking GitHub anything: an unfinished Reset owns the settings.
    body = await request_json_or(request, None)
    if not isinstance(body, dict):
        return unsaved_error("JSON body must be an object.", 400)
    kind = github_origin_request_kind(body)
    if kind is None:
        return unsaved_error("Choose an existing repository or a name for a new private repository.", 400)
    if kind == "write":
        from ouroboros.gateway.settings import _run_settings_writer

        return await _run_settings_writer(_submit, request, body)
    return await run_sync_to_completion(_github_origin, request, body)


__all__ = ["api_github_origin", "GitHubOriginStatus", "GitHubOriginRequest", "GitHubOriginPreview", "GitHubOriginSaved",
           "GitHubOriginLocalOnly"]
