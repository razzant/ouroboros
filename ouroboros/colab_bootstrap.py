"""Google Colab bootstrap helpers for source-mode Ouroboros."""

from __future__ import annotations

import getpass
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Optional

from ouroboros.config import (
    SETTINGS_DEFAULTS, defaults_for_settings_document, normalize_settings_raw, serialize_settings,
)
from ouroboros.loopback_http import open_url
from ouroboros.settings_defaults import GITHUB_LOCAL_REVISION
from ouroboros.settings_scales import (
    EFFORT_FORMAT_KEY, LOCAL_FALLBACK_ONLY_KEY, LOCAL_GPU_FORMAT_KEY, MODEL_CAP_FORMAT_KEY, OWNER_CAP_FORMAT_KEY, OWNER_CAP_KEY,
    SUBAGENT_CAP_FORMAT_KEY, WAKE_MAX_FORMAT_KEY,
    document_optional_value, normalize_effort_document, optional_bound_value,
)
from ouroboros.update_channels import get_managed_update_fetch_timeout_sec, normalize_update_channel
from ouroboros.utils import atomic_write_json, write_text_atomic

DEFAULT_COLAB_APP_ROOT = "/content/drive/MyDrive/Ouroboros"
DEFAULT_COLAB_REPO_DIR = "/content/ouroboros_repo"
DEFAULT_OFFICIAL_REPO_URL = "https://github.com/razzant/ouroboros.git"
# The quickstart cell reads this from the checkout it selected before starting that checkout's server with a GitHub
# token and no chosen code copy: this server connects or creates a copy only after the owner chose one. An older
# server (no such name) connects or creates one from the token alone.
CODE_COPY_WAITS_FOR_CHOICE = True

_SECRET_KEYS = ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "MINIMAX_API_KEY", "DEEPSEEK_API_KEY", "ZAI_API_KEY", "AIMLAPI_API_KEY", "CLOUDRU_FOUNDATION_MODELS_API_KEY", "GITHUB_TOKEN", "TELEGRAM_BOT_TOKEN")


def _run_colab_git_network(args: list[str], *, cwd: pathlib.Path | None = None) -> str:
    """Run clone/fetch non-interactively with the managed-update wall-clock ceiling."""
    from ouroboros.platform_layer import kill_process_tree, subprocess_new_group_kwargs

    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C", "LANG": "C"}
    proc = subprocess.Popen(
        ["git", "-c", "http.lowSpeedLimit=1024", "-c", "http.lowSpeedTime=30", *args],
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        **subprocess_new_group_kwargs(),
    )
    try:
        stdout, stderr = proc.communicate(timeout=get_managed_update_fetch_timeout_sec())
    except subprocess.TimeoutExpired as exc:
        kill_process_tree(proc)
        try:
            proc.communicate(timeout=10)
        except Exception:
            pass
        raise RuntimeError("official git operation timed out") from exc
    if proc.returncode != 0:
        raise RuntimeError((stderr or stdout or "official git operation failed").strip())
    return (stdout or "").strip()


def get_colab_secret(name: str, *, required: bool = True) -> str:
    """Return a Colab secret/env value, or ask via a hidden prompt.

    Optional secrets (``required=False``) never block on a prompt: if they are
    absent from Colab userdata and the environment, an empty string is returned.
    """
    value = ""
    try:
        from google.colab import userdata  # type: ignore
        value = str(userdata.get(name) or "").strip()
    except Exception:
        value = ""
    if not value:
        value = str(os.environ.get(name, "") or "").strip()
    if not value and required:
        value = getpass.getpass(f"{name}: ").strip()
    return value


def collect_colab_secrets() -> Dict[str, str]:
    """Collect runtime secrets without printing their values.

    The Telegram bot token is required (the bridge needs it). Any supported
    provider key works — OpenRouter, OpenAI, Anthropic, MiniMax, DeepSeek and
    Cloud.ru are collected optionally, and OpenRouter is prompted only if none
    is found, so a single-direct-provider Colab user is not forced to enter
    OpenRouter.
    The optional GitHub token enables GitHub tools and can restore a chosen code copy.
    """
    # Providers the one-click Colab launch can auto-route models for via
    # apply_runtime_provider_defaults (OpenRouter is the default aggregator;
    # OpenAI/Anthropic/MiniMax/DeepSeek/Z.ai/AI/ML API/Cloud.ru have direct model defaults). OpenAI-compatible
    # endpoints have no universal model default and need explicit OUROBOROS_MODEL_*
    # config, so they are an advanced manual path, not part of the quick launch.
    provider_keys = (
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "MINIMAX_API_KEY",
        "DEEPSEEK_API_KEY",
        "ZAI_API_KEY",
        "AIMLAPI_API_KEY",
        "CLOUDRU_FOUNDATION_MODELS_API_KEY",
    )
    out: Dict[str, str] = {}
    out["TELEGRAM_BOT_TOKEN"] = get_colab_secret("TELEGRAM_BOT_TOKEN")
    for key in provider_keys:
        out[key] = get_colab_secret(key, required=False)
    if not any(out.get(key) for key in provider_keys):
        # Ensure at least one runnable provider; OpenRouter is the default route.
        out["OPENROUTER_API_KEY"] = get_colab_secret("OPENROUTER_API_KEY")
    out["GITHUB_TOKEN"] = get_colab_secret("GITHUB_TOKEN", required=False)
    return out


def masked_secret_status(settings: Dict[str, Any]) -> Dict[str, bool]:
    """Expose configured/missing status only; never return secret values."""
    return {key: bool(str(settings.get(key, "") or "").strip()) for key in _SECRET_KEYS}


_COLAB_MODEL_OVERRIDE_KEYS = frozenset({
    "OUROBOROS_MODEL", "OUROBOROS_MODEL_HEAVY", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_VISION",
    "OUROBOROS_MODEL_CONSCIOUSNESS", "OUROBOROS_MODEL_FALLBACKS", "OUROBOROS_MODEL_SAFETY",
})


# What a launch gives a Drive document that holds no value of its own for a launch knob: the first-launch pair.
# The worker cap has none: blank, the machine's memory is the limit (owner decision 09.11, migration A).
_COLAB_FIRST_LAUNCH = {
    "TOTAL_BUDGET": float(SETTINGS_DEFAULTS["TOTAL_BUDGET"]),
    "OUROBOROS_RUNTIME_MODE": "advanced",
}


def build_colab_settings(
    secrets: Dict[str, str],
    *,
    github_repo: str = "",
    total_budget: Optional[float] = None,
    runtime_mode: Optional[str] = None,
    max_workers: Optional[int] = None,
    max_active_subagents_per_root: Optional[Any] = None,
    models: Dict[str, str] | None = None,
    network_password: str = "",
    existing: Optional[Dict[str, Any]] = None,
    drive_document_present: Optional[bool] = None,
) -> Dict[str, Any]:
    """Build a Drive-persisted settings payload for Colab.

    On a re-run, ``existing`` (the current Drive ``settings.json``) is merged over
    the defaults FIRST, so prior owner choices that the Colab launch does not set
    explicitly — a pinned ``TELEGRAM_CHAT_ID``, tweaked model slots, an auto-grant
    preference — survive instead of being reset to defaults. The launch's secrets,
    host and repo then win. Budget, runtime mode, workers and the per-root subagent number are launch knobs
    only when given (``None`` is "not given"): an explicit value wins, even one equal to
    the first-launch value, else the Drive document's own value stays, else a document
    that holds none takes the first-launch 200 / advanced and no worker cap. A document
    from before the optional cap reads the 1 an earlier first launch wrote as blank.
    ``drive_document_present`` says whether that Drive file existed (default: a
    non-empty ``existing``): an existing document keeps the finite optional bounds it
    ran under when it lacks them (``config.defaults_for_settings_document``). The generated level of owner work stays
    out where ``OUROBOROS_SAFETY_MODE`` is set or a deployment floor refuses it, the rule of a creating write
    (``config.prepare_settings_for_persist``), which another root and a rerun do not take; a saved one is merged back.
    """
    from ouroboros.deployment_policy import choice_refusal
    from ouroboros.settings_defaults import EXPLICIT_BLANKS_KEY
    from ouroboros.settings_launch_inputs import LAUNCH_LIST_KEYS, list_layer_key

    present = bool(existing) if drive_document_present is None else bool(drive_document_present)
    settings = defaults_for_settings_document(present)
    if (os.environ.get("OUROBOROS_SAFETY_MODE")
            or choice_refusal("OUROBOROS_SAFETY_MODE", settings["OUROBOROS_SAFETY_MODE"])):
        settings.pop("OUROBOROS_SAFETY_MODE")
    document: Dict[str, Any] = dict(existing or {})
    for key, value in secrets.items():
        # Only overwrite when the freshly collected secret is non-empty, so a
        # re-run that omits an optional provider/GitHub key (collect_colab_secrets
        # returns "") does NOT wipe a credential already persisted on Drive.
        if (key in SETTINGS_DEFAULTS or key == "TELEGRAM_BOT_TOKEN") and str(value or "").strip():
            document[key] = str(value)
    for key, value in (models or {}).items():
        if key in _COLAB_MODEL_OVERRIDE_KEYS and value:
            document[key] = str(value)
    # The Drive document is an install's settings document, so it is read the way
    # every reader reads one: the raw-stage normalization (coercion, retention fold,
    # review-cycle seed, retired purge, slot rename, secret repair, the historical
    # review-lane migration) runs BEFORE the defaults are merged — after the merge the
    # renamed key is already present as its default and the customization under the
    # former key is lost, then written back to Drive as the owner's choice. Keep
    # known choice and compatibility markers, never arbitrary private keys.
    from ouroboros.model_slots import MODEL_ROLE_OPTION_KEYS
    from ouroboros.settings_launch_inputs import has_role_map_layer, role_map_layer_key

    markers = {GITHUB_LOCAL_REVISION, EFFORT_FORMAT_KEY, OWNER_CAP_FORMAT_KEY, MODEL_CAP_FORMAT_KEY,
               SUBAGENT_CAP_FORMAT_KEY, WAKE_MAX_FORMAT_KEY, LOCAL_GPU_FORMAT_KEY, LOCAL_FALLBACK_ONLY_KEY, EXPLICIT_BLANKS_KEY,
               *(list_layer_key(key) for key in LAUNCH_LIST_KEYS), *(role_map_layer_key(key) for key in MODEL_ROLE_OPTION_KEYS)}
    loaded = {k: v for k, v in normalize_settings_raw(document).items()
              if not str(k).startswith("_") or k in markers} if document else {}
    if OWNER_CAP_FORMAT_KEY not in document and optional_bound_value(OWNER_CAP_KEY, document.get(OWNER_CAP_KEY)) == 1:
        loaded[OWNER_CAP_KEY] = ""  # Colab's own first-launch 1, read once as blank (migration A)
    settings.update(normalize_effort_document(loaded))
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, MODEL_PROCESSING_PREFERENCES_KEY, PROCESSING_PREFERENCE_KEY
    if github_repo:
        settings["GITHUB_REPO"] = github_repo
    elif "GITHUB_REPO" not in loaded:
        settings.pop("GITHUB_REPO", None)
    for key, explicit in (
        ("TOTAL_BUDGET", None if total_budget is None else float(total_budget)),
        ("OUROBOROS_RUNTIME_MODE", runtime_mode),
        ("OUROBOROS_MAX_WORKERS", None if max_workers is None else int(max_workers)),
        # Spelled as the settings document spells it: blank or "unlimited" is no number, a typo the finite 6.
        ("OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT", None if max_active_subagents_per_root is None else
         document_optional_value("OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT", max_active_subagents_per_root)),
    ):
        if explicit is not None:
            settings[key] = explicit
        elif key not in loaded and key in _COLAB_FIRST_LAUNCH:  # the document's own value stays when it holds one
            settings[key] = _COLAB_FIRST_LAUNCH[key]
    settings["OUROBOROS_SERVER_HOST"] = "127.0.0.1"
    settings["OUROBOROS_UPDATE_CHANNEL"] = normalize_update_channel(
        settings.get("OUROBOROS_UPDATE_CHANNEL")
    )
    if network_password:
        settings["OUROBOROS_NETWORK_PASSWORD"] = network_password
    # This write authors every key it holds. A model role, its local lane and its account the document leaves
    # unset are taken as the server's read of this document takes them (``config.settings_of_document``: a saved
    # value beats the environment, blank included; an operator's own variable stands in, never our mirror of one),
    # so a role and the account and lane beside it arrive together. An unset Light or Fallbacks stays unsaved and
    # follows the configured access, as an untouched Settings proposal does: an OpenAI-only Colab gets OpenAI's
    # ids, a subscription Main no paid service role, a local Fallback box ticked later the local chain. Saved values
    # and the explicit model overrides above stay. The freshly collected secrets are in the document, so a first
    # launch's factory catalog (never-configured cell) is minted from the provider it holds credentials for and
    # pinned on Drive by this very write.
    from ouroboros.config import settings_of_document
    from ouroboros.provider_models import CONNECTIONS_KEY
    from ouroboros.review_pool_migration import apply_at_read_seam
    from ouroboros.server_runtime import (
        MODEL_SLOT_KEYS, SAVED_MODEL_ROLE_KEYS, apply_runtime_provider_defaults, propose_unauthored_model_slots,
    )
    from ouroboros.settings_integrity import settings_read_environ, skill_environ

    routes = {*SAVED_MODEL_ROLE_KEYS, MODEL_ACCOUNTS_KEY,
              *(key for key in SETTINGS_DEFAULTS if key.startswith("USE_LOCAL_"))}
    stood_in: Dict[str, Any] = {}
    with settings_read_environ(skill_environ()):
        read = settings_of_document(document, present=present, sources_out=stood_in)
    settings.update({key: value for key, value in stood_in.items() if key in routes})
    layered_options = {key: loaded[key] for key in MODEL_ROLE_OPTION_KEYS if has_role_map_layer(loaded, key)}
    settings.update({key: read[key] for key in layered_options})
    following = set(MODEL_SLOT_KEYS) - loaded.keys() - stood_in.keys()
    # Propose slots and mint the catalog on the connections that can actually serve them. Only the stored
    # rows and their layer belong to Drive; the effective list can contain launch credentials.
    saved_rows, settings[CONNECTIONS_KEY] = settings[CONNECTIONS_KEY], read[CONNECTIONS_KEY]
    propose_unauthored_model_slots(settings, set(MODEL_SLOT_KEYS) - following)
    settings, _changed, _changed_keys = apply_runtime_provider_defaults(settings)
    # The catalog takes the tiers in force; rerunning the notebook does not choose a tier map.
    tier_key = MODEL_PROCESSING_PREFERENCES_KEY
    kept = settings.pop(PROCESSING_PREFERENCE_KEY, None)  # the catalog reads the effective map, not the retired key
    settings[tier_key] = read[tier_key]
    apply_at_read_seam(settings, merged=True)
    settings[CONNECTIONS_KEY] = saved_rows
    if kept is not None:
        settings[PROCESSING_PREFERENCE_KEY] = kept
    if tier_key in loaded:
        settings[tier_key] = loaded[tier_key]
    else:
        settings.pop(tier_key)
    for key in following & {"OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS"}:
        settings.pop(key, None)
    settings.update(layered_options)
    return settings


def write_colab_settings(data_dir: pathlib.Path, settings: Dict[str, Any]) -> pathlib.Path:
    """Persist the generated document for the Drive data root, in the one on-disk spelling.

    Exempt from the persistence prologue only for ANOTHER root, judged by the physical target:
    the prologue proves the ratchets and a deployment policy against THIS process's
    ``config.SETTINGS_PATH``, and the Drive root is normally another path (the quickstart exports
    the Colab paths only after this write). A target that is this process's own document under
    any spelling (a symlinked alias included) is this deployment's write: the owner's whole-document
    writer persists the notebook owner's document, as onboarding's, so a deployment policy judges
    it first while the owner-only ratchets pass it as before. The foreign bytes are still ``serialize_settings`` bytes, so the
    next reader of the Drive file meets the spelling every other writer produces. The one prologue
    duty it shares: a review-pool
    migration ``build_colab_settings`` computed for the Drive document gets its durable
    receipts under the Drive root (``review_pool_receipts.persist_write_receipts``) BEFORE this
    write replaces the pre-image — the kernel is a different process from the server that later tells the owner."""
    from ouroboros import config
    from ouroboros.gateway.owner_settings import _owner_write_settings
    from ouroboros.launch_roots import same_location
    from ouroboros.review_pool_receipts import persist_write_receipts
    from ouroboros.settings_integrity import settings_publication_boundary

    path = pathlib.Path(data_dir) / "settings.json"
    if same_location(path, config.SETTINGS_PATH):
        _owner_write_settings(dict(settings), authored_keys=tuple(settings),
                              allow_context_lowering=True, allow_safety_lowering=True,
                              drive_root=pathlib.Path(data_dir))
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    persist_write_receipts(data_dir, settings, path)
    with settings_publication_boundary(data_dir):
        write_text_atomic(path, serialize_settings(dict(settings)))
    return path


def export_colab_env(repo_dir: pathlib.Path, data_dir: pathlib.Path, settings_path: pathlib.Path) -> Dict[str, str]:
    # A child forked from the long-lived, multi-threaded supervisor can deadlock on
    # the CPython import lock the first time it lazily imports the OpenAI client
    # (llm._make_no_proxy_client). forkserver -- the runtime's Linux default since
    # G13 (supervisor/workers.py) -- forks from one single-threaded server instead;
    # export it explicitly here and respect an explicit override.
    start_method = (os.environ.get("OUROBOROS_WORKER_START_METHOD") or "forkserver").strip().lower()
    env = {"OUROBOROS_APP_ROOT": str(pathlib.Path(data_dir).parent), "OUROBOROS_REPO_DIR": str(repo_dir), "OUROBOROS_DATA_DIR": str(data_dir), "OUROBOROS_SETTINGS_PATH": str(settings_path), "OUROBOROS_WORKER_START_METHOD": start_method, "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(repo_dir)}
    # Disposable worktrees stay on local disk, never Drive FUSE, for existing and new installs alike;
    # a new install's projects (their git clones included) and Deliverables follow APP_ROOT onto Drive
    # so they persist with its memory (#1239). A saved setting or the operator's own export wins.
    if not os.environ.get("OUROBOROS_SUBAGENT_WORKTREE_ROOT"):
        env["OUROBOROS_SUBAGENT_WORKTREE_ROOT"] = os.path.expanduser(os.path.join("~", "Ouroboros", "subagent_worktrees"))
    os.environ.update(env)
    return env


def _ff_to_origin_if_ahead(repo_dir: pathlib.Path, branch: str, slug: str) -> bool:
    """Fast-forward the local branch to origin/<branch> if origin is ahead.

    Restores self-modification commits pushed to the personal origin in an
    earlier (ephemeral) Colab session. Fast-forward only, so it can never lose
    or rewrite local state — a diverged/behind origin leaves the checkout at the
    official HEAD that ``clone_or_update_repo`` already established.
    """
    cwd = str(repo_dir)
    ref = f"refs/ouroboros-colab/personal/{branch}"
    try:
        from ouroboros.repo_remotes import automatic_push_off, origin_endpoints
        from supervisor.git_ops_remotes import _remote_in_use, personal_transfer_credentials

        with _remote_in_use():
            origin = origin_endpoints(repo_dir)
            if automatic_push_off(repo_dir) or not origin.matches(slug):
                return False
            # Git uses origin's first fetch URL; scope credentials to it and leave the push URL alone.
            config = personal_transfer_credentials(origin.fetch[:1])
            options = [arg for entry in config for arg in ("-c", entry)]
            _run_colab_git_network([*options, "fetch", "--no-write-fetch-head", "--refmap=", "origin",
                                    f"+refs/heads/{branch}:{ref}"], cwd=repo_dir)
            tip = subprocess.run(["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=cwd,
                                 capture_output=True, text=True, check=True).stdout.strip()
            if automatic_push_off(repo_dir) or origin_endpoints(repo_dir) != origin:
                return False
            rc = subprocess.run(["git", "merge", "--ff-only", tip], cwd=cwd, capture_output=True).returncode
            return rc == 0
    except Exception:
        return False


def configure_colab_personal_origin(repo_dir: pathlib.Path, data_dir: pathlib.Path, settings: Dict[str, Any], *, branch: str = "ouroboros") -> Dict[str, Any]:
    """Best-effort restore from a previously chosen code copy."""
    from supervisor.git_ops_updates import (
        FOREIGN_COLAB_CHECKOUT, boot_checkout_refusal, colab_checkout_kind, colab_update_pending,
    )

    if colab_checkout_kind(pathlib.Path(repo_dir)) == "foreign":
        return {"ok": False, "message": FOREIGN_COLAB_CHECKOUT}
    if colab_update_pending(pathlib.Path(repo_dir)):
        return {"ok": False, "message": "Personal origin left unchanged during Colab update recovery."}
    slug = str(settings.get("GITHUB_REPO") or "").strip()
    if not slug:
        return {"ok": True, "message": "No code copy configured", "repo": "", "restored_from_origin": False}
    token = str(settings.get("GITHUB_TOKEN") or "").strip()
    if not token:
        return {"ok": False, "error": "GITHUB_TOKEN is not configured"}
    if reason := boot_checkout_refusal(pathlib.Path(repo_dir)):
        return {"ok": False, "message": reason}
    from supervisor import git_ops
    git_ops.init(pathlib.Path(repo_dir), pathlib.Path(data_dir), "", *git_ops.managed_branch_defaults(pathlib.Path(repo_dir)))
    ok, message, resolved = git_ops.configure_personal_remote(slug, token)
    restored = bool(ok and resolved and _ff_to_origin_if_ahead(repo_dir, branch, resolved))
    return {"ok": ok, "message": message, "repo": resolved, "restored_from_origin": restored}


def clone_or_update_repo(
    repo_dir: pathlib.Path,
    source_url: str = DEFAULT_OFFICIAL_REPO_URL,
    source_branch: str = "main",
    local_branch: str = "ouroboros",
) -> pathlib.Path:
    """Fetch one official channel while keeping the local work branch stable."""
    from ouroboros.git_selection import require_local_git_environment
    from supervisor.git_ops import MANAGED_REPO_META_NAME
    from supervisor.git_ops_updates import (
        FOREIGN_COLAB_CHECKOUT, colab_checkout_kind, colab_update_pending, local_boot_checkout, read_managed_repo_record,
    )

    repo_dir = pathlib.Path(repo_dir)
    record = read_managed_repo_record(repo_dir)
    colab = colab_checkout_kind(repo_dir, record)
    if colab == "foreign":
        raise RuntimeError(FOREIGN_COLAB_CHECKOUT)
    require_local_git_environment()
    fresh_clone = not os.path.lexists(repo_dir)
    if fresh_clone:
        _run_colab_git_network(["clone", "--no-checkout", source_url, str(repo_dir)])
    if not local_boot_checkout(repo_dir):
        if fresh_clone:
            raise RuntimeError("Colab clone did not produce its own Git directory")
        raise RuntimeError(f"{repo_dir} exists but is not a git repository")
    if not (repo_dir / ".git").is_dir():  # the Colab marker needs an ordinary checkout
        raise RuntimeError(f"Colab managed metadata needs a checkout with its own .git directory: {repo_dir}")
    if colab_update_pending(repo_dir):
        return repo_dir  # the existing transaction, not the latest feed, owns this startup
    remotes = subprocess.run(["git", "remote"], cwd=str(repo_dir), capture_output=True, text=True, check=False).stdout.split()
    if "managed" in remotes:
        subprocess.run(["git", "remote", "set-url", "managed", source_url], cwd=str(repo_dir), check=False)
    else:
        from ouroboros.repo_remotes import origin_endpoints, same_repository

        origin = origin_endpoints(repo_dir)
        if (origin.replaceable and origin.fetch and origin.push
                and all(same_repository(url, source_url, repo_dir) for url in (*origin.fetch, *origin.push))):
            subprocess.run(["git", "remote", "rename", "origin", "managed"], cwd=str(repo_dir), check=False)
            subprocess.run(["git", "remote", "set-url", "managed", source_url], cwd=str(repo_dir), check=False)
        else:
            subprocess.run(["git", "remote", "add", "managed", source_url], cwd=str(repo_dir), check=False)
    subprocess.run(["git", "config", "user.name", "Ouroboros"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "ouroboros@local.mac"], cwd=str(repo_dir), check=True)
    try:
        from supervisor.update_source import MANAGED_TAG_NAMESPACE

        _run_colab_git_network(
            [
                "fetch",
                "managed",
                "+refs/heads/*:refs/remotes/managed/*",
                f"+refs/tags/*:{MANAGED_TAG_NAMESPACE}/*",
            ],
            cwd=repo_dir,
        )
    except RuntimeError as exc:
        raise RuntimeError(f"official update fetch failed: {exc}") from exc
    branch_ref = f"managed/{source_branch}"
    has_remote_ref = subprocess.run(["git", "rev-parse", "--verify", branch_ref], cwd=str(repo_dir), capture_output=True, check=False).returncode == 0
    if not has_remote_ref:
        raise RuntimeError(f"official update branch is unavailable: {branch_ref}")
    from supervisor.update_source import (
        official_ref_has_constitution,
        resolve_managed_update_target,
    )

    def _capture(args):
        result = subprocess.run(
            args,
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        return result.returncode, (result.stdout or "").strip(), (result.stderr or "").strip()

    update_channel = "stable" if source_branch == "main" else (
        "qa" if source_branch == "ouroboros-stable" else "development"
    )
    remote_ref, resolved, target_error = resolve_managed_update_target(
        "managed",
        source_branch,
        branch_ref,
        update_channel=update_channel,
        capture=_capture,
    )
    if not remote_ref or not resolved:
        raise RuntimeError(target_error or f"official update target is unavailable: {branch_ref}")

    if not official_ref_has_constitution(resolved, repo_dir=repo_dir):
        raise RuntimeError(
            f"official update target lacks a non-empty regular BIBLE.md: {remote_ref}"
        )
    has_local_branch = subprocess.run(["git", "rev-parse", "--verify", local_branch], cwd=str(repo_dir), capture_output=True, check=False).returncode == 0
    if fresh_clone:
        # `git clone --no-checkout` still creates a local branch for the remote
        # HEAD. Never let that unrelated default override the selected channel.
        subprocess.run(["git", "checkout", "-B", local_branch, resolved], cwd=str(repo_dir), check=True)
    elif has_local_branch:
        subprocess.run(["git", "checkout", local_branch], cwd=str(repo_dir), check=True)
        can_fast_forward = subprocess.run(
            ["git", "merge-base", "--is-ancestor", "HEAD", resolved],
            cwd=str(repo_dir),
            capture_output=True,
        )
        if can_fast_forward.returncode == 0:
            # Failure here (for example local dirty files) must preserve the
            # checkout; the normal smart updater can reconcile it later.
            subprocess.run(
                ["git", "merge", "--ff-only", resolved],
                cwd=str(repo_dir),
                capture_output=True,
                check=False,
            )
        elif can_fast_forward.returncode != 1:
            raise RuntimeError(f"could not compare local {local_branch} with {remote_ref}")
        # Local-ahead and truly diverged checkouts stay untouched. The selected
        # channel is persisted below and the normal smart updater owns merging.
    else:
        subprocess.run(["git", "checkout", "-B", local_branch, resolved], cwd=str(repo_dir), check=True)
    local_stable_branch = "ouroboros-stable"
    has_local_stable = subprocess.run(
        ["git", "show-ref", "--verify", "--quiet", f"refs/heads/{local_stable_branch}"],
        cwd=str(repo_dir),
        check=False,
    ).returncode == 0
    if not has_local_stable:
        # Desktop creates this fallback from its bundled source SHA. Colab has
        # no bundle: prefer the fetched Stable channel even when the first run
        # intentionally selected QA/Development. Only the ready server advances it.
        stable_seed, _stable_sha, _stable_error = resolve_managed_update_target(
            "managed",
            "main",
            "managed/main",
            update_channel="stable",
            capture=_capture,
        )
        stable_seed = stable_seed or remote_ref
        if not official_ref_has_constitution(stable_seed, repo_dir=repo_dir):
            stable_seed = remote_ref
        subprocess.run(
            ["git", "branch", local_stable_branch, stable_seed],
            cwd=str(repo_dir),
            check=True,
        )
    version_path = repo_dir / "VERSION"
    app_version = version_path.read_text(encoding="utf-8").strip() if version_path.is_file() else ""
    # Source-mode Colab owns the same managed-update contract as desktop. This
    # marker describes provenance/local branches; runtime settings choose the feed.
    atomic_write_json(
        repo_dir / ".git" / MANAGED_REPO_META_NAME,
        {
            "schema_version": 1,
            "app_version": app_version,
            "source_sha": resolved,
            "source_branch": source_branch,
            "managed_remote_name": "managed",
            "managed_remote_url": source_url,
            "managed_remote_branch": source_branch,
            "managed_local_branch": local_branch,
            "managed_local_stable_branch": local_stable_branch,
            "managed_remote_stable_branch": "ouroboros-stable",
            "colab_source_mode": True,
            **({"managed_repo_dir": str(repo_dir.resolve(strict=True))} if colab in ("", "bound") else {}),
        },
        trailing_newline=True,
    )
    return repo_dir


def _gateway_request(host: str, port: int) -> Callable[..., tuple]:
    base = f"http://{host}:{port}"

    def _call(method: str, path: str, body: Optional[Dict[str, Any]] = None, timeout: float = 60.0) -> tuple:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(base + path, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with open_url(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return resp.status, (json.loads(raw) if raw.strip() else {})
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                payload = json.loads(raw) if raw.strip() else {}
            except Exception:
                payload = {"error": raw[:300]}
            return exc.code, payload

    return _call


def wait_for_dialogue(call: Callable[..., tuple], *, alive: Optional[Callable[[], bool]] = None,
                      timeout: Optional[float] = None, report: Callable[[str], Any] = print) -> Dict[str, Any]:
    """Wait until the server accepts owner messages: ``/api/health`` answers and its ``boot``
    says ``dialogue_ready`` (an older core without ``boot`` counts as ready at its first 200), or
    the boot is ``ready`` without them (no model provider configured yet).

    No clock decides that a live server failed: the wait ends when the dialogue is ready, when
    the boot reports ``failed`` (its error is returned), when ``alive`` says the server process
    is gone, or at ``timeout`` for a caller that owns its own bound. Each phase change is
    printed once (``report``), so the notebook shows where the start is.
    """
    deadline = None if timeout is None else time.time() + timeout
    last_phase = ""
    while deadline is None or time.time() < deadline:
        if alive is not None and not alive():
            return {"ok": False, "error": "server exited before it became ready"}
        try:
            code, payload = call("GET", "/api/health")
        except Exception:
            code, payload = 0, {}
        boot = payload.get("boot") if code == 200 and isinstance(payload, dict) else None
        if code == 200 and not isinstance(boot, dict):
            return {"ok": True, "boot": None}
        if isinstance(boot, dict):
            phase = f"{boot.get('phase')} (dialogue_ready={boot.get('dialogue_ready')}, tasks_ready={boot.get('tasks_ready')})"
            if phase != last_phase:
                report(f"Ouroboros boot: {phase}")
                last_phase = phase
            if boot.get("phase") == "failed":
                return {"ok": False, "error": f"server start failed: {boot.get('error') or 'unknown'}", "boot": boot}
            if boot.get("dialogue_ready") is True:
                return {"ok": True, "boot": boot}
            if boot.get("phase") == "ready":  # no model provider yet, or the dialogue's opening failed
                report("Ouroboros is ready, but its chat is not accepting messages yet: configure a model "
                       "provider, or see the failed boot step in /api/health")
                return {"ok": True, "boot": boot}
        time.sleep(1.0)
    return {"ok": False, "error": "server did not become ready"}


def ensure_native_telegram_live(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    settings: Optional[Dict[str, Any]] = None,
    timeout: Optional[float] = None,
    request: Optional[Callable[..., tuple]] = None,
    alive: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Grant, enable, and configure the built-in Telegram skill.

    The starter selection installs the built-in with its install record (trusted
    by default, so the gate admits exactly those bytes). Headless
    Colab only performs the same owner-policy steps the Skills UI would perform:
    grant the API-projected missing items when persisted auto-grant is enabled,
    enable the skill, then save its Telegram settings. It never installs from a
    marketplace or runs a skill review. ``alive`` reports whether the server
    process still runs (the notebook's subprocess); ``timeout`` is a caller's own
    bound, never this function's verdict about a live server.
    """
    settings = settings or {}
    call = request or _gateway_request(host, port)
    status: Dict[str, Any] = {"ok": False, "skill": "telegram", "steps": []}

    # 1. Wait until the server accepts owner messages (the gateway client has no
    #    built-in retry, and the notebook starts the server as a subprocess).
    waited = wait_for_dialogue(call, alive=alive, timeout=timeout)
    if not waited["ok"]:
        status["error"] = waited["error"]
        return status
    status["steps"].append("ready")
    deadline = None if timeout is None else time.time() + timeout

    if not str(settings.get("TELEGRAM_BOT_TOKEN") or "").strip():
        status["warning"] = "TELEGRAM_BOT_TOKEN is empty; Telegram cannot poll messages"

    quoted = urllib.parse.quote("telegram")

    # 2. Discover the built-in skill (installed by the starter selection) and read
    #    its authoritative grant/conflict projection. A missing built-in is a
    #    packaging or starter-selection error, not a reason to fall back to a Hub install.
    skill = None
    while deadline is None or time.time() < deadline:
        if alive is not None and not alive():
            status["error"] = "server exited before the skill index answered"
            return status
        try:
            code, payload = call("GET", "/api/extensions")
        except Exception:
            time.sleep(1.0)
            continue
        rows = payload.get("skills") if isinstance(payload, dict) and isinstance(payload.get("skills"), list) else []
        candidate = next(
            (
                row for row in rows
                if isinstance(row, dict) and str(row.get("name") or "") == "telegram"
            ),
            None,
        )
        if (
            isinstance(code, int)
            and code < 400
            and candidate is not None
            and str(candidate.get("source") or "").lower() == "native"
            and candidate.get("executable_review") is True
        ):
            skill = candidate
            break
        time.sleep(1.0)
    if skill is None:
        status["error"] = "built-in skill 'telegram' is not installed with an executable acceptance basis"
        return status
    conflict = skill.get("conflict") if isinstance(skill.get("conflict"), dict) else None
    if conflict:
        names = [str(name) for name in (conflict.get("skills") or []) if str(name)]
        status["error"] = (
            "cannot enable native 'telegram' while conflicting skills are enabled: "
            + ", ".join(names)
        )
        status["conflict"] = conflict
        return status
    status["steps"].append("discovered")

    # 3. Respect the persisted owner auto-grant choice. Grant only the missing
    #    items projected by the API; never invent permissions in the notebook.
    grants = skill.get("grants") if isinstance(skill.get("grants"), dict) else {}
    missing = [
        str(item)
        for item in [
            *(grants.get("missing_keys") or []),
            *(grants.get("missing_permissions") or []),
        ]
        if str(item).strip()
        and str(item).strip().lower() not in {"chat.document", "subscribe_event:chat.document"}
    ]
    auto_raw = settings.get(
        "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS",
        SETTINGS_DEFAULTS.get("OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS", "true"),
    )
    auto_grant = auto_raw if isinstance(auto_raw, bool) else str(auto_raw).strip().lower() in {"1", "true", "yes", "on"}
    if missing and not auto_grant:
        status["error"] = (
            "native Telegram needs owner grants, but automatic grants are disabled: "
            + ", ".join(missing)
        )
        status["missing_grants"] = missing
        return status
    if missing:
        try:
            code, payload = call(
                "POST",
                f"/api/skills/{quoted}/grants",
                {"items": missing},
            )
        except Exception as exc:
            status["error"] = f"grant request failed: {exc}"
            return status
        err = str((payload or {}).get("error") or "") if isinstance(payload, dict) else ""
        if (isinstance(code, int) and code >= 400) or err:
            status["error"] = f"grant failed: {err or f'HTTP {code}'}"
            return status
        if isinstance(payload, dict) and (payload.get("pending") or payload.get("setup_error")):
            status.update(pending=bool(payload.get("pending")), job_id=payload.get("job_id", ""),
                          error=payload.get("setup_error", ""), warning=payload.get("message", "Skill setup is still running."))
            return status
        status["steps"].append("granted")

    # 4. Enable through the canonical lifecycle endpoint.
    try:
        code, payload = call("POST", f"/api/skills/{quoted}/toggle", {"enabled": True})
    except Exception as exc:
        status["error"] = f"enable request failed: {exc}"
        return status
    err = str((payload or {}).get("error") or "") if isinstance(payload, dict) else ""
    if (isinstance(code, int) and code >= 400) or err:
        status["error"] = f"enable failed: {err or f'HTTP {code}'}"
        return status
    if isinstance(payload, dict) and payload.get("pending"):
        status.update(pending=True, job_id=payload.get("job_id", ""), warning=payload.get("message", "Skill setup is still running."))
        return status
    status["steps"].append("enabled")

    # 5. Preserve the working PoC behavior: full owner commands, all-message
    #    mirroring, and the Mini App enabled.
    desired_settings = {
        "TELEGRAM_COMMAND_MODE": "full_access",
        "TELEGRAM_MIRROR_MODE": "all",
        "TELEGRAM_MINIAPP_ENABLED": "on",
    }
    if any(str(value or "").strip() for value in desired_settings.values()):
        try:
            code, payload = call(
                "POST",
                f"/api/extensions/{quoted}/settings/save",
                desired_settings,
            )
        except Exception as exc:
            status["settings_ok"] = False
            status["warning"] = f"Telegram enabled but settings were not applied: {exc}"
        else:
            settings_err = str((payload or {}).get("error") or "") if isinstance(payload, dict) else ""
            if (isinstance(code, int) and code >= 400) or settings_err:
                status["settings_ok"] = False
                status["warning"] = f"Telegram enabled but settings were not applied: {settings_err or f'HTTP {code}'}"
            else:
                status["steps"].append("settings_saved")
                status["settings_ok"] = True

    status["ok"] = True
    return status


def server_command(repo_dir: pathlib.Path, *, host: str = "127.0.0.1", port: int = 8765) -> list[str]:
    return [sys.executable, "-m", "ouroboros.cli", "server", "--host", host, "--port", str(port), "--no-ui"]
