#!/usr/bin/env python3
"""Review this checkout's staged index without committing, or a committed proposal with --contributor.

Contributor review isolates its data root before loading settings and requires a spending cap (--run-cap-usd).
The installed checkout must exclude the proposal (D31). Its review_change freezes base..head
for the configured pool. The redacted packet binds base/head/tree/diff and outcome.json separates
review_verdict from readiness result. READY_FOR_INTEGRATION gives no merge authority. Maintainers
land version-neutral and run the production gate on the exact landing tree.

Exit codes:
    0  ready (contributor) or review passed (operator)
    1  blocked by critical findings
    2  staged diff is empty
    3  incomplete evidence or infrastructure refusal; see the named cause.
       A completed reviewer judgment can still be present.

Usage (from repo/):
    python scripts/run_external_review.py ["commit message"] [--output DIR]
    python scripts/run_external_review.py --contributor --run-cap-usd 25 \
        --base-ref upstream/ouroboros --head-ref <proposal> [--attach-host-engine] ["PR title"]
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
DATA = pathlib.Path(
    os.environ.get("OUROBOROS_DATA_DIR", "") or (REPO.parent / "data")
).expanduser().resolve(strict=False)

# Allow `import ouroboros` when invoked as a standalone script from any cwd.
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# The executing body's own bytes, pinned before the rest of it loads: the hermetic test
# receipt this process may mint or accept binds the code that runs the gate.
from ouroboros.preflight_receipts import capture_executing_source_baseline  # noqa: E402

capture_executing_source_baseline()
from ouroboros.openrouter_attribution import (  # noqa: E402
    OPENROUTER_APP_HEADERS, PUBLIC_OPENROUTER_BASE_URL, context_compression_fields, is_public_openrouter_api, openrouter_base_url)
# Stdlib-only leaves: nothing may import ``ouroboros.config`` before isolation.
from ouroboros.review_run_isolation import (  # noqa: E402
    PINNED_PANEL_KEYS, isolate_review_data, parse_run_cap, retire_comma_lists, run_cap_from_env)
from ouroboros.settings_integrity import (  # noqa: E402
    SETTINGS_INTEGRITY_ENV, SettingsDocumentUnknown, SettingsIntegrityError, drop_projection,
    read_settings_json_strict, settings_read_environ, skill_environ, task_settings_scope, task_settings_snapshot)
from scripts.contributor_session_evidence import retire_review_registrations  # noqa: E402
from scripts.contributor_review_evidence import (  # noqa: E402, F401 -- the packet leaf; the wrapper's names stay
    CONTRIBUTOR_PROFILE as _CONTRIBUTOR_PROFILE,
    EXIT_CLASS as _EXIT_CLASS,
    _json_text,
    _record_actors,
    _review_evidence_and_cost,
    _seat_records,
    _write_json,
    bind_execution_receipts,
    contributor_result as _contributor_result,
    emit_contributor_packet,
    read_review_record as _review_record,
    record_link as _record_link,
    returned_judgment,
    write_contributor_packet as _write_contributor_packet,
)

# Release diffs touch protected core paths; only pro mode may stage them for
# review. An explicit operator env value still wins.
os.environ.setdefault("OUROBOROS_RUNTIME_MODE", "pro")

# Address findings. Other refusals can be retried once the environment is fixed.
_GENUINE_BLOCK_REASONS = {"critical_findings"}
_OPENROUTER_MIN_REMAINING_USD = 10.0
# Split-the-commit policy for a diff a reviewer receives as prompt text (the number the
# retired advisory gate carried); retrieving actors read the files and are not bound by it.
_PACKET_DIFF_CHARS_CAP = 500_000
_CONTRIBUTOR_DEFAULT_BASE_REF = "upstream/ouroboros"
_CATALOG = "OUROBOROS_SUBAGENTS"  # configured_subagents.SUBAGENTS_SETTING; no config import before isolation
_CONTRIBUTOR_LANDING_OBLIGATION_ITEMS = frozenset({"version_bump"})
# Only the review_substrate_changed diagnostic uses this list. Even if incomplete,
# the installed body always supplies review code and rules (D31).
_REVIEW_SUBSTRATE_PATHS = frozenset({
    "BIBLE.md", "docs/ARCHITECTURE.md", "docs/CHECKLISTS.md",
    "docs/DESIGN.md", "docs/DEVELOPMENT.md", "scripts/run_external_review.py",
    "scripts/contributor_review_evidence.py", "scripts/contributor_session_evidence.py",
    "ouroboros/config.py", "ouroboros/capability_evidence.py",
    "ouroboros/code_intelligence.py", "ouroboros/context_budget.py", "ouroboros/deadline_utils.py",
    "ouroboros/llm.py", "ouroboros/openrouter_attribution.py", "ouroboros/outcomes.py",
    "ouroboros/platform_layer.py", "ouroboros/platform_lock_stamp.py", "ouroboros/pricing.py", "ouroboros/provider_models.py",
    "ouroboros/preflight_runner.py", "ouroboros/review_seat_outcome.py", "ouroboros/review_wave.py", "ouroboros/review_dispatch.py",
    "ouroboros/test_evidence.py", "ouroboros/safe_test_supervisor.py",
    "ouroboros/review_execution.py", "ouroboros/review_execution_projection.py", "ouroboros/review_native_episode.py",
    "ouroboros/review_slot_cancel.py", "ouroboros/review_verdict_extraction.py", "ouroboros/reviewer_slot_config.py",
    "ouroboros/reviewer_window.py", "ouroboros/review_substrate.py", "ouroboros/review_records.py",
    "ouroboros/review_verdict.py", "ouroboros/review_projection.py", "ouroboros/review_state.py",
    "ouroboros/review_state_records.py", "ouroboros/review_state_model.py", "ouroboros/review_state_custody.py",
    "ouroboros/runtime_mode_policy.py", "ouroboros/triad_review.py", "ouroboros/usage_accounting.py",
    "ouroboros/observability.py", "ouroboros/utils.py", "ouroboros/tools/preflight_review.py",
    "ouroboros/commit_admission.py", "ouroboros/tools/commit_gate.py",
    "ouroboros/tools/git.py", "ouroboros/tools/parallel_review.py", "ouroboros/tools/registry.py",
    "ouroboros/tools/review.py", "ouroboros/tools/review_multi_model.py", "ouroboros/tools/review_context_atlas.py",
    "ouroboros/tools/review_helpers.py", "ouroboros/tools/review_prompt_text.py", "ouroboros/tools/review_file_pack.py",
    "ouroboros/tools/review_checklist.py", "ouroboros/tools/review_subject.py", "ouroboros/tools/review_change.py",
    "ouroboros/review_body_fact.py", "ouroboros/review_ledger.py",
    "ouroboros/tools/review_revalidation.py", "ouroboros/tools/review_binary_context.py", "ouroboros/tools/release_sync.py",
    "ouroboros/tools/review_synthesis.py", "ouroboros/tools/scope_review_contract.py",
    "ouroboros/tools/review_brief_coupling.py", "ouroboros/tools/scope_required_sources.py", "ouroboros/tools/review_admission.py",
    "ouroboros/tools/governance_context.py", "ouroboros/review_session_reads.py",
    "ouroboros/tools/scope_window.py", "ouroboros/claudexor_daemon.py", "ouroboros/delegate_custody.py",
    "ouroboros/delegate_custody_usage.py", "ouroboros/delegate_output.py", "ouroboros/gateways/claudexor.py",
    "ouroboros/gateways/claudexor_identity.py",
    "ouroboros/review_evidence.py", "ouroboros/review_evidence_sections.py", "ouroboros/review_frames.py", "ouroboros/subagents.py",
    "ouroboros/review_model_routes.py", "ouroboros/review_run_isolation.py", "ouroboros/settings_integrity.py",
    "ouroboros/settings_setup_contract.py", "ouroboros/usage_admission.py",
})
_RELEASE_MACHINERY_PATHS = frozenset({
    ".github/workflows/ci.yml",
    ".github/workflows/provider-canary.yml", ".github/workflows/provider-canary-push.yml",  # ci.yml's canary job
    "build.sh",
    "build_linux.sh",
    "build_windows.ps1",
    "ouroboros/tools/release_sync.py",
    "scripts/build_repo_bundle.py",
    "scripts/macos_release_checks.py", "scripts/macos_release_smoke.py", "scripts/release_proof_macos.py",
    "scripts/promote_stable.py", "scripts/release_proof.py", "scripts/sign_windows_release.ps1",
    "supervisor/git_ops.py",
    # v7 G1 split leaves: release machinery that merely moved out of the
    # git_ops facade keeps the release-sensitive label (parity, not blanket
    # labelling — pinned by tests/test_git_ops_owner_facades.py).
    "supervisor/git_ops_remotes.py",
    "supervisor/git_ops_rescue.py",
    "supervisor/git_ignore_transition.py",
    "supervisor/git_ops_reset.py",
    "supervisor/git_ops_updates.py",
})

_CONTRIBUTOR_CONTRACT = {
    "profile": _CONTRIBUTOR_PROFILE,
    "purpose": "non_committing_external_pr_readiness",
    "commit_authorization": False,
    "release_metadata_owner": "maintainer_final_landing",
    "version_checklist_rule": (
        "When the proposal leaves release-version values unchanged, treat "
        "version_bump as PASS/Not applicable for this "
        "non-committing readiness review. Do not relax any other checklist item. "
        "If the proposal changes release metadata or release machinery, review "
        "those changes normally."
    ),
    "landing_rule": (
        "A maintainer must apply the proposal onto current ouroboros, leave release "
        "metadata unchanged (maintainers open cycles and cut releases separately), and "
        "run the production review gate on the exact landing tree before commit/push."
    ),
}


def _keys_file() -> pathlib.Path | None:
    candidates = [
        pathlib.Path(os.environ["OUROBOROS_KEYS_FILE"]).expanduser()
        if os.environ.get("OUROBOROS_KEYS_FILE", "").strip()
        else None,
        DATA.parent / "file1.txt",
        pathlib.Path.home() / "ouro" / "file1.txt",
        pathlib.Path.home() / "file1.txt",
    ]
    return next((path for path in candidates if path is not None and path.is_file()), None)


def _settings_path() -> pathlib.Path:
    return pathlib.Path(
        os.environ.get("OUROBOROS_SETTINGS_PATH", "") or (DATA / "settings.json")
    ).expanduser().resolve(strict=False)


def _settings_document(*, warn: bool = True) -> tuple[dict | None, str]:
    """``(document, pin)``: data/settings.json as this run reads it (``None`` when absent) and its integrity pin."""
    settings_path = _settings_path()
    pin = os.environ.get(SETTINGS_INTEGRITY_ENV, "")
    data = read_settings_json_strict(settings_path, behind_writer=True)
    if data is None and warn:
        print(f"WARN: settings.json not found at {settings_path}", file=sys.stderr)
    return (retire_comma_lists(data) if pin else data), pin


def _load_settings_into_env(credential_env: dict | None = None) -> None:
    """Load scalars; a pinned contributor gets key-file fallbacks in its own operator environment."""
    try:
        named, pin = _settings_document()
    except SettingsDocumentUnknown:
        # An explicit operator catalog still names a panel; an unreadable saved one never names Main.
        if os.environ.get(SETTINGS_INTEGRITY_ENV) or not os.environ.get(_CATALOG, "").strip():
            raise
        named, pin = None, ""
    for key, value in (named or {}).items():
        if key == _CATALOG or (os.environ.get(key, "").strip() and not (pin and key in PINNED_PANEL_KEYS)):
            continue
        if isinstance(value, bool):
            os.environ[key] = "1" if value else "0"
        elif isinstance(value, (str, int, float)) and str(value) != "":
            os.environ[key] = str(value)
        elif pin and key in PINNED_PANEL_KEYS and isinstance(value, (dict, list)) and value:
            os.environ[key] = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if pin and named is not None:  # a panel key the pinned document leaves unset reads the product default
        for key in PINNED_PANEL_KEYS:
            if key == _CATALOG or named.get(key) in (None, "", {}, []):
                os.environ.pop(key, None)
    _load_key_fallbacks(os.environ if credential_env is None else credential_env)


def _load_key_fallbacks(keys) -> None:
    pending = {}
    for prefix in ("openai", "anthropic", "openrouter"):
        key = prefix.upper() + "_API_KEY"
        if not keys.get(key, "").strip() and (
                prefix != "openrouter" or is_public_openrouter_api(openrouter_base_url())):
            pending[prefix] = key
    if pending and (path := _keys_file()) is not None:
        for line in path.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.strip().partition(":")
            if sep and (key := pending.pop(name.lower(), None)):
                keys[key] = value.strip()


def _git_text(args: list[str], *, cwd: pathlib.Path | None = None) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=str(cwd or REPO),
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"git {' '.join(args)} failed: {detail}")
    return result.stdout


def _git_bytes(args: list[str], *, cwd: pathlib.Path | None = None) -> bytes:
    result = subprocess.run(
        ["git", *args],
        cwd=str(cwd or REPO),
        capture_output=True,
        timeout=120,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or b"").decode(
            "utf-8", errors="replace"
        ).strip()
        raise RuntimeError(f"git {' '.join(args)} failed: {detail}")
    return result.stdout


def _apply_contributor_review_env() -> None:
    """Pin readiness policy while preserving the contributor's reviewer slots."""
    # Contributor readiness requires Max. Retrieving reviewers answer coupling questions in every mode.
    os.environ["OUROBOROS_CONTEXT_MODE"] = "max"
    os.environ["OUROBOROS_OBSERVABILITY_KEEP_RAW"] = "0"


def _require_clean_worktree() -> None:
    """The installed review flow and rules that run are this checkout's committed ones."""
    if _git_text(["status", "--porcelain"]).strip():
        raise RuntimeError(
            "the installed checkout is not clean; its committed review flow and "
            "rules are what runs — commit or stash local edits before review"
        )


def _is_ancestor(ancestor: str, descendant: str) -> bool:
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=str(REPO), capture_output=True, text=True, timeout=120,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(f"git merge-base --is-ancestor failed: {(result.stderr or '').strip()}")
    return result.returncode == 0


def _blob_sha256(commit: str, path: str) -> str | None:
    try:
        return hashlib.sha256(_git_bytes(["show", f"{commit}:{path}"])).hexdigest()
    except RuntimeError:
        return None


def _contributor_proposal(base_ref: str, head_ref: str) -> dict:
    """Policy facts of a committed proposal whose target tip is its parent.

    Read before anything is spent; the review operation freezes and reads
    base..head itself. This checkout is the installed body whose review flow and
    rules run (D31): it must be clean and must not already contain the proposal.
    """
    base_sha = _git_text(["rev-parse", f"{base_ref}^{{commit}}"]).strip()
    head_sha = _git_text(["rev-parse", f"{head_ref}^{{commit}}"]).strip()
    if not _is_ancestor(base_sha, head_sha):
        raise RuntimeError(
            f"{base_ref} ({base_sha[:12]}) is not an ancestor of {head_ref} "
            f"({head_sha[:12]}). Fetch and rebase the PR onto current {base_ref}."
        )
    patch = _git_bytes(["diff", "--binary", "--no-ext-diff", f"{base_sha}..{head_sha}"])
    if not patch.strip():
        raise RuntimeError("the contributor diff is empty")
    installed_sha = _git_text(["rev-parse", "HEAD"]).strip()
    if _is_ancestor(head_sha, installed_sha):
        raise RuntimeError(
            f"this checkout (HEAD {installed_sha[:12]}) already contains {head_ref} "
            f"({head_sha[:12]}), so the review would run the proposal's own review flow "
            "and rules. Run the wrapper from the installed body — for a contributor, a "
            f"clean checkout of the target base (git worktree add --detach <dir> {base_ref}) "
            "— and name the proposal with --head-ref."
        )
    _require_clean_worktree()
    changed_paths = [
        line.strip()
        for line in _git_text(["diff", "--name-only", f"{base_sha}..{head_sha}"]).splitlines()
        if line.strip()
    ]
    from scripts.contributor_review_evidence import release_sensitive_changes

    release_sensitive = release_sensitive_changes(
        REPO, base_sha, head_sha, changed_paths, _RELEASE_MACHINERY_PATHS
    )
    if release_sensitive["carrier_fields"]:
        changed = ", ".join(release_sensitive["carrier_fields"])
        raise RuntimeError(
            "contributor proposals must not change release-version carriers "
            f"({changed}); maintainers move them only to open a cycle or cut a release"
        )
    target_version = _git_text(["show", f"{base_sha}:VERSION"]).strip()
    substrate_changed = sorted(set(changed_paths) & _REVIEW_SUBSTRATE_PATHS)
    return {
        "base_ref": base_ref,
        "base_sha": base_sha,
        "merge_base_sha": _git_text(["merge-base", base_sha, head_sha]).strip(),
        "head_ref": head_ref,
        "head_sha": head_sha,
        "head_tree_sha": _git_text(["rev-parse", f"{head_sha}^{{tree}}"]).strip(),
        "target_version": target_version,
        "target_config_sha256": _blob_sha256(base_sha, "ouroboros/config.py"),
        "patch": patch.decode("utf-8", errors="surrogateescape"),
        "diff_sha256": hashlib.sha256(patch).hexdigest(),
        "changed_paths": changed_paths,
        "review_substrate_changed": substrate_changed,
        # Recorded, never executed: the installed checkout's wrapper ran this review.
        "base_script_sha256": _blob_sha256(base_sha, "scripts/run_external_review.py"),
        "head_script_sha256": _blob_sha256(head_sha, "scripts/run_external_review.py"),
        "review_substrate_matches_base": not substrate_changed,
        "release_sensitive_changes": release_sensitive,
        "release_metadata_or_machinery_changed": release_sensitive["changed"],
        "installed_head_sha": installed_sha,
    }


def _openrouter_pool(environ: dict | None = None) -> list[tuple[str, str]]:
    """Named OpenRouter candidates: environment first, pool order, hope* last."""
    pool: list[tuple[str, str]] = []
    env_key = (os.environ if environ is None else environ).get("OPENROUTER_API_KEY", "").strip()
    if env_key:
        pool.append(("<env/settings>", env_key))
    f1 = _keys_file()
    if f1 is not None:
        for line in f1.read_text(encoding="utf-8").splitlines():
            match = re.match(
                r"^\s*([A-Za-z0-9_.-]*openrouter[A-Za-z0-9_.-]*)\s*:\s*(\S+)\s*$", line, re.I
            )
            if match and match.group(2) not in {token for _, token in pool}:
                pool.append((match.group(1), match.group(2)))
    return sorted(pool, key=lambda item: "hope" in item[0].lower())


def _probe_model_for_key(token: str, model: str) -> tuple[bool, str]:
    """Probe the exact reviewer model; balance alone does not prove access."""
    import httpx

    from ouroboros import llm_probe, usage_accounting

    if not is_public_openrouter_api(openrouter_base_url()):
        return False, "public_openrouter_key_probe_unavailable"

    def send(payload: dict) -> httpx.Response:
        response = httpx.post(PUBLIC_OPENROUTER_BASE_URL + "/chat/completions", json=payload, timeout=60,
                              follow_redirects=False, headers={"Authorization": f"Bearer {token}", **OPENROUTER_APP_HEADERS})
        if response.status_code != 200:  # charge unknown
            raise httpx.HTTPStatusError("model probe refused", request=response.request, response=response)
        return response

    payload = {"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "ping"}]}
    payload.update(context_compression_fields(PUBLIC_OPENROUTER_BASE_URL, payload))
    try:
        response = send(payload) if run_cap_from_env() is None else llm_probe.accounted_one_shot(
            {"provider": "openrouter", "resolved_model": model, "processing_preference": ""}, payload, send,
            source="review_key_probe")  # uncapped operator probes have no ledger yet
    except usage_accounting.UsageAccountingError:  # the run cap's refusal or custody, never a key's
        raise
    except httpx.HTTPStatusError as exc:
        return False, f"model_probe_http_{exc.response.status_code}"
    except Exception as exc:
        return False, f"model_probe_error:{type(exc).__name__}"
    try:
        body = response.json() or {}
    except Exception:
        return False, "model_probe_unreadable"
    # OpenRouter passes provider errors through an HTTP-200 body.
    if isinstance(body.get("error"), dict):
        return False, f"model_probe_body_{body['error'].get('code') or 'error'}"
    return True, f"model_ok({model})"


def _openrouter_key_health(
    token: str,
    *,
    probe_all_models: bool = False,
    probe_models: list[str],
) -> tuple[bool, str]:
    """Check the key limit, then probe the reviewer model."""
    if not is_public_openrouter_api(openrouter_base_url()):
        return False, "public_openrouter_key_probe_unavailable"
    try:
        import httpx

        response = httpx.get(PUBLIC_OPENROUTER_BASE_URL + "/key", headers={"Authorization": f"Bearer {token}"},
                             timeout=15, follow_redirects=False)
    except Exception as exc:
        return False, f"probe_error:{type(exc).__name__}"
    if response.status_code == 403:
        return False, "forbidden_tos"
    if response.status_code != 200:
        return False, f"http_{response.status_code}"
    try:
        data = (response.json() or {}).get("data") or {}
    except Exception:
        return False, "unreadable_body"
    if data.get("limit") is not None:
        try:
            remaining = float(data.get("limit_remaining"))
        except (TypeError, ValueError):
            return False, "unreadable_limit"
        if remaining < _OPENROUTER_MIN_REMAINING_USD:
            return False, f"remaining_below_${_OPENROUTER_MIN_REMAINING_USD:g}"
    if not probe_models:
        return True, "limit_ok_no_probe_model"
    details: list[str] = []
    for model in probe_models if probe_all_models else probe_models[:1]:
        healthy, detail = _probe_model_for_key(token, model)
        details.append(detail)
        if not healthy:
            return False, ";".join(details)
    return True, ";".join(details)


def _select_healthy_openrouter_key(
    *,
    required: bool = False,
    probe_all_models: bool = False,
    probe_models: list[str],
    environ: dict | None = None,
    fixed_key: str = "",
) -> bool:
    """Probe the fixed key or select one in the supplied environment; never print its value."""
    public = is_public_openrouter_api(openrouter_base_url())
    pool = []  # a gateway never enumerates the public pool
    if public:
        pool = [("<settings>", fixed_key)] if fixed_key else (
            _openrouter_pool() if environ is None else _openrouter_pool(environ))
    for name, token in pool:
        healthy, detail = _openrouter_key_health(
            token,
            probe_all_models=probe_all_models,
            probe_models=probe_models,
        )
        print(f"OpenRouter key {name!r}: {detail}", file=sys.stderr)
        if healthy:
            if not fixed_key:
                (os.environ if environ is None else environ)["OPENROUTER_API_KEY"] = token
            return True
    message = ("the configured OpenRouter key did not pass preflight; fix it in Settings and rerun" if fixed_key and public
               else "no healthy OpenRouter key in the allowed pool; fix keys and rerun (exit 3 class)" if pool
               else "no OpenRouter key candidates found" if public
               else "public OpenRouter key probes are unavailable: the built-in endpoint is not public /api/v1")
    if required:
        raise RuntimeError(message)
    print(f"WARN: {message}.", file=sys.stderr)
    return False


def _assert_contributor_review_config(resolved_config: dict) -> None:
    """Fail closed unless a complete typed pool plan will reach the review gate."""
    slots = list(resolved_config.get("pool_slots") or [])
    if not slots:
        raise RuntimeError("contributor review needs at least one review pool seat")
    slot_ids = [str(row.get("slot_id") or "") for row in slots]
    if any(not slot_id for slot_id in slot_ids) or len(slot_ids) != len(set(slot_ids)):
        raise RuntimeError("contributor reviewer slot identities are empty or duplicated")
    for row in slots:
        route = row.get("route") or {}
        if str(route.get("kind") or "") not in {"api_chat", "agent_session"} or not str(route.get("target_id") or "").strip():
            raise RuntimeError("contributor reviewer slots contain an invalid route")
    if resolved_config.get("context_mode") != "max":
        raise RuntimeError("contributor scope review did not resolve in max context mode")


def _configured_openrouter_models(resolved_config: dict) -> list[str]:
    """OpenRouter API rows that need the wrapper's provider-specific key probe."""
    from ouroboros.provider_models import parse_model_route

    models: list[str] = []
    for row in list(resolved_config.get("pool_slots") or []):
        route = row.get("route") or {}
        parsed = parse_model_route(str(route.get("target_id") or ""))
        if route.get("kind") == "api_chat" and parsed.kind == "openrouter" and not parsed.connection:
            models.append(parsed.model)  # the wrapper probes the built-in OpenRouter key only
    return list(dict.fromkeys(models))


def run_review_change(ctx, **arguments) -> dict:
    """The runtime review operation, imported at call time: nothing may import
    ``ouroboros.config`` before the contributor lane's data isolation."""
    from ouroboros.tools import review_change

    return review_change.run_review_change(ctx, **arguments)


class _ContributorKeyProbeFailure(RuntimeError):
    """A fresh wave was refused before any reviewer operation was reserved."""

    def __init__(self, message: str, reason: str = "review_key_preflight_failed"):
        super().__init__(message)
        self.reason = reason


def _call_review_change(ctx, **arguments) -> tuple[dict, dict]:
    """``(result, refusal)``: a deterministic argument refusal of the operation
    (``ReviewChangeArgumentError``, nothing dispatched, $0) is a typed outcome of its
    own; any other failure is infrastructure read through the missing record."""
    from ouroboros.tools.review_change import ReviewChangeArgumentError

    try:
        result = run_review_change(ctx, **arguments)
    except ReviewChangeArgumentError as exc:
        return {}, {"status": "blocked", "block_reason": "review_change_argument_error", "message": str(exc)}
    except SettingsIntegrityError as exc:
        return {}, {"status": "blocked", "block_reason": "review_settings_unverified", "message": str(exc)}
    except _ContributorKeyProbeFailure as exc:
        return {}, {"status": "blocked", "block_reason": exc.reason, "message": str(exc)}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}, {}
    if not isinstance(result, dict):
        return {"error": f"the review operation returned {type(result).__name__}, not a record"}, {}
    return result, {}


def _actor_records_with_surface(ctx: object) -> list[tuple[str, dict]]:
    """``("pool", raw actor row)`` per pool seat the cycle left on ``ctx``."""
    return [("pool", dict(row)) for row in (getattr(ctx, "_last_triad_raw_results", []) or [])
            if isinstance(row, dict)]


def _raw_actor(row: dict) -> dict:
    """A raw ctx row in the ledger-row shape ``_record_actors`` yields."""
    return {"slot_id": str(row.get("slot_id") or row.get("slot") or ""), "status": str(row.get("status") or ""),
            "model_id": str(row.get("model_id") or row.get("model") or ""), "usd": row.get("cost_usd"),
            "prompt_ref": row.get("prompt_ref") or {}, "response_ref": row.get("response_ref") or {}}


def _pending_checkout_custody(ctx) -> dict:
    """Retain the candidate while actual reviewer custody is unresolved: a panel seat,
    or the author's preflight seat whose ``surface=preflight`` record is still pending."""
    from ouroboros.review_ledger import STATE_PENDING
    from ouroboros.tools.git import _review_custody_pending

    facts = {}
    reviewers = _actor_records_with_surface(ctx)
    if _review_custody_pending(ctx) and (reviewers or getattr(ctx, "_review_custody_lost", False)):
        facts["reviewers"] = reviewers
        facts["custody_lost"] = bool(getattr(ctx, "_review_custody_lost", False))
    preflight = dict(getattr(ctx, "_commit_preflight", None) or {})
    if preflight.get("record_id"):
        record, problem = _review_record(ctx, preflight)
        if record is None:
            # Unknown is disclosed as unknown; it does not assert a live worker.
            facts["custody_unreadable"] = problem
        elif str(record.get("state") or "") == STATE_PENDING:
            facts["preflight"] = {"record_id": preflight["record_id"], "state": STATE_PENDING}
    return facts


def _review_checkout_ctx(checkout, review_drive_root: pathlib.Path):
    """A context over a temporary review checkout. Both lanes remove the checkout's parent
    on return, unlike an ordinary taskless CLI: raw test sources/logs stay with the
    persistent review drive."""
    from ouroboros.tools.registry import ToolContext

    ctx = ToolContext(repo_dir=pathlib.Path(checkout), drive_root=review_drive_root)
    ctx._preflight_evidence_parent = review_drive_root / "test-evidence"
    return ctx


def _contributor_tests_preflight(host_ctx, proposal: dict, *, review_drive_root: pathlib.Path) -> tuple[dict, dict]:
    """The proposal's own hermetic test suite, run by the commit gate's runner in an
    isolated checkout of the same ``base..head`` subject the review operation freezes,
    BEFORE any reviewer is paid. Returns ``(tests evidence bound to the tested tree,
    refusal outcome)``; a failed suite refuses the review (nothing is dispatched). The
    evidence carries the reviewer exhibit (tested HEAD = the base it was materialized on)."""
    from ouroboros.commit_admission import run_tests_preflight_with_proof
    from ouroboros.preflight_receipts import execution_exhibit
    from ouroboros.tools.commit_gate import _review_tests_facts
    from ouroboros.tools.review_helpers import _run_review_preflight_tests
    from ouroboros.tools.review_subject import ReviewSubjectSpec, isolated_checkout

    spec = ReviewSubjectSpec(root_kind="system_repo", root=str(REPO), kind="base..head",
                             base=proposal["base_sha"], head=proposal["head_sha"], surface="change")
    with isolated_checkout(host_ctx, spec) as frozen:
        test_ctx = _review_checkout_ctx(frozen.checkout, review_drive_root)
        test_err = run_tests_preflight_with_proof(
            test_ctx, runner=lambda c, **kw: _run_review_preflight_tests(c, **kw))
        if test_err:
            return {}, {"status": "blocked", "block_reason": "tests_preflight_blocked",
                        "message": f"Hermetic test preflight failed on the proposal tree {frozen.tree_sha}; "
                                   f"no reviewer was dispatched.\n{test_err}", "tested_tree_sha": frozen.tree_sha}
        subject = (frozen.parent_sha, frozen.tree_sha)
        tests = _review_tests_facts(test_ctx, bool(getattr(test_ctx, "_preflight_tests_passed", False)), subject=subject)
        return {"tests": tests, "tree_sha": frozen.tree_sha,
                "preflight_execution": execution_exhibit(test_ctx, subject=subject)}, {}


def _attach_tests_evidence(ctx, record: dict, evidence: dict) -> tuple[dict, str]:
    """Try to attach this run's tests without losing the judgment already read."""
    from ouroboros.review_ledger import attach_tests_evidence, ledger_root

    try:
        revised = attach_tests_evidence(ledger_root(ctx), record["record_id"],
                                        tests=evidence["tests"], tree_sha=evidence["tree_sha"])
    except (OSError, ValueError) as exc:
        return record, f"tests_attachment_failed:{type(exc).__name__}"
    return (revised, "") if revised is not None else (record, "tests_attachment_unverified")


def _record_outcome(record: dict | None, problem: str, *, subject: dict | None = None) -> dict:
    """The typed outcome of one ledger record; a missing record, or one naming
    another subject than the one requested, is infrastructure, never a verdict."""
    if record is None:
        return {"status": "blocked", "block_reason": "review_record_unavailable", "message": problem}
    recorded = record.get("subject") or {}
    drift = [f"{key}:{value}->{recorded.get(key) or 'absent'}"
             for key, value in (subject or {}).items() if str(recorded.get(key) or "") != value]
    if drift:
        return {"status": "blocked", "block_reason": "reviewed_subject_mismatch",
                "record_id": record.get("record_id"), "subject_mismatches": drift,
                "message": "The review record names another subject than the one requested."}
    verdict = record.get("verdict") or {}
    aggregate = str(verdict.get("aggregate") or "")
    outcome = {"status": "passed" if aggregate == "PASS" else "blocked", "block_reason": "",
               "message": "Review passed.", "record_id": record.get("record_id"),
               "aggregate": aggregate, "per_question": dict(verdict.get("per_question") or {})}
    if aggregate == "FAIL":
        outcome.update(block_reason="critical_findings", message="Reviewers returned critical findings.",
                       combined_findings=list(verdict.get("critical_findings") or []))
    elif record.get("state") == "pending":
        outcome.update(status="blocked", block_reason="review_custody_unresolved", message=(
            "A reviewer seat is still open; rerun the same command with the same --drive-root "
            "to rejoin it instead of paying for another."))
    elif aggregate != "PASS":
        failure = next((row for row in reversed(verdict.get("wave_failures") or [])
                        if isinstance(row, dict) and row.get("block_reason")), {})
        outcome.update(block_reason=failure.get("block_reason") or f"review_{aggregate.lower() or 'unknown'}",
                       message=failure.get("reported_cause") or f"The review reached no verdict ({aggregate or 'unknown'}).",
                       degraded_reasons=list(verdict.get("degraded_reasons") or []))
    return outcome


def _slot_plan_reread(resolved_config: dict, *, operator_env: dict | None = None) -> tuple[str, str]:
    """``(live plan sha, why it could not be read)`` after the verdict. The integrity pin refuses a settings file
    edited since launch, so a failed reread is a gap of this secondary check, never evidence of drift: the
    per-seat receipts prove what ran."""
    if not str(resolved_config.get("slot_plan_sha256") or ""):
        return "", ""
    try:
        config = _resolved_review_config(profile=_CONTRIBUTOR_PROFILE, operator_env=operator_env)
        return _slot_plan_sha256(config), ""
    except Exception as exc:
        return "", type(exc).__name__


def _panel_settings(config, *, contributor_pin=False) -> dict:
    """Preserve malformed catalogs for the pool parser before text coercion can turn them into blanks."""
    from ouroboros.context_mode_compat import normalize_context_mode_compat

    raw = read_settings_json_strict(config.SETTINGS_PATH, behind_writer=not contributor_pin)
    if raw is not None:
        if not contributor_pin:  # Mirror the lock-free loader. A contributor gets the wrapper's context below.
            raw = normalize_context_mode_compat(raw, settings_path=config.SETTINGS_PATH, warn_ambiguous=True)
        value = raw.get(_CATALOG)
        if value is not None and not isinstance(value, str):
            raw[_CATALOG] = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return config.settings_of_document(raw, present=raw is not None)


def _pinned_default_panel_view(profile: str, operator_env: dict | None = None):
    """Under a contributor pin the verified document decides the pool, lanes, roles and providers
    over product defaults. As at task start, only absent credentials can come from the operator."""
    from ouroboros import config
    from ouroboros.provider_models import ALL_PROVIDER_CREDENTIAL_KEYS
    from ouroboros.server_runtime import apply_runtime_provider_defaults

    if profile != _CONTRIBUTOR_PROFILE or not os.environ.get(SETTINGS_INTEGRITY_ENV):
        return None  # the process environment, as before
    if operator_env is None:
        operator_env = dict(os.environ)
        drop_projection(operator_env)
    projected = {key: operator_env[key] for key in (*ALL_PROVIDER_CREDENTIAL_KEYS, "GIGACHAT_ACCESS_TOKEN")  # no setting
                 if operator_env.get(key, "").strip()}
    with settings_read_environ(projected):
        settings = _panel_settings(config, contributor_pin=True)
    settings = apply_runtime_provider_defaults(settings)[0]
    # These are wrapper-selected runtime values, not the invoking shell's reviewer choices.
    for key in ("OUROBOROS_CONTEXT_MODE", "OUROBOROS_OBSERVABILITY_KEEP_RAW", "OUROBOROS_RUNTIME_MODE"):
        settings[key] = os.environ.get(key, settings.get(key, ""))
    config.apply_settings_to_env(settings, environ=projected)  # preserve the provenance of unchanged operator keys
    return task_settings_snapshot(settings, projected)


def _panel_catalog() -> str | dict | None:
    """A pin wins over the environment. Blanks leave the factory pool, unlike an explicitly empty list."""
    explicit = os.environ.get(_CATALOG, "")
    if explicit.strip() and not os.environ.get(SETTINGS_INTEGRITY_ENV, ""):
        return explicit
    named, _pin = _settings_document(warn=False)
    value = (named or {}).get(_CATALOG)
    return None if value is None or (isinstance(value, str) and not value.strip()) else value


def _review_view(pinned=None, catalog: str | None = None, *, contributor: bool = False):
    """Bind the admitted catalog and the settings view it will execute under."""
    from ouroboros import config
    from ouroboros.remote_placement import AGENT_FAST

    environ = dict(pinned.environ if pinned is not None else os.environ)
    if contributor and pinned is None:
        from ouroboros.provider_models import ROUTE_CREDENTIAL_SETTING_KEYS

        # Without a saved document the environment decides locality. Ignore its old credential
        # mirrors before reading literal keys, both at launch and when checking the live plan.
        operator = dict(environ)
        drop_projection(operator)
        for key in ROUTE_CREDENTIAL_SETTING_KEYS - operator.keys():
            environ.pop(key, None)
        _load_key_fallbacks(environ)
    # Read a saved roster and its choices together. An overlay, even with identical ids, carries no proof.
    if pinned is None and catalog is None and (_settings_path() != config.SETTINGS_PATH.resolve()
            or os.environ.get(_CATALOG, "").strip() and not os.environ.get(SETTINGS_INTEGRITY_ENV)):
        catalog = _panel_catalog()
    with settings_read_environ(environ):
        settings = dict(pinned.settings) if pinned is not None else (
            _panel_settings(config) if catalog is None else config.load_settings())
    if catalog is not None:
        settings.pop(AGENT_FAST, None)
        settings[_CATALOG] = catalog
    return task_settings_snapshot(settings, environ)


def _contributor_openrouter_slots(rows, environ) -> set[str]:
    """A local-only view can use the wrapper's pool only for explicitly routed public built-in seats."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import resolve_target
    from ouroboros.provider_models import local_only_review_route_env, parse_model_route

    if not is_public_openrouter_api(openrouter_base_url()) or not local_only_review_route_env():
        return set()
    declared = {row.slot_id: row.target_id for row in rows if not row.is_session and row.use_local is not True
                and row.target_id.startswith(("openrouter::", "openrouter@default::"))
                and parse_model_route(row.target_id).kind == "openrouter"}
    if declared:
        try:
            resolve_target(next(iter(declared.values())))  # only the connection decision, no key probe
        except ConnectionUnavailable:
            return set(declared)  # report the explicit refusal on fresh admission, not local success
        if _openrouter_pool(environ):
            return set(declared)
    return set()


def _resolved_review_config(*, profile: str = "production_commit_gate", catalog: str | None = None,
                            view=None, operator_env: dict | None = None, session_tiers: dict | None = None) -> dict:
    """Resolve the public plan and, for a freeze, the private choices from the same rows."""
    from ouroboros.config import get_context_mode, resolved_review_model_target
    from ouroboros.model_slots import PROCESSING_PREFERENCES, local_lane_label
    from ouroboros.reviewer_slot_config import review_pool_rows, row_effort
    from ouroboros.route_choice import live_route_scope

    contributor = profile == _CONTRIBUTOR_PROFILE
    pinned = contributor and bool(os.environ.get(SETTINGS_INTEGRITY_ENV))
    if view is None:
        source = _pinned_default_panel_view(profile, operator_env) if pinned else None
        view = _review_view(source, catalog, contributor=contributor)

    def _project(row) -> dict:
        if session_tiers is not None and row.is_session:
            # A launch default in the public identity is no explicit choice for the session.
            session_tiers[row.slot_id] = (row.row_processing or {}).get("processing_preference", "")
        local = not row.is_session and (row.use_local if row.use_local is not None else
                                       contributor and row.slot_id not in external
                                       and resolved_review_model_target(row.target_id).provider_route == "local")
        route = {"kind": row.kind, "target_id": local_lane_label(row.target_id, local),
                 **({"profile_id": row.profile_id} if row.profile_id else {}),
                 **({"engine": row.engine} if row.is_session and row.engine else {})}
        # An api row states its delivery explicitly (F8: the fact, never the actor id).
        delivery = row.delivery or ("native" if row.native_retrieval else "")
        # The catalog id, a session's rights and the effective processing are the configured seat too (#5131).
        return {"slot_id": row.slot_id, "route": route, "effort": row_effort(row),
                **({"delivery": delivery} if delivery else {}),
                **({"subagent_id": row.subagent_id} if row.subagent_id else {}),
                **({"access": row.access} if row.is_session and row.access else {}),
                **({"processing_preference": row.processing_preference}
                   if row.processing_preference in PROCESSING_PREFERENCES else {})}

    # Use the verified document (including its own local-lane choice) for all plan projections.
    pure = live_route_scope(read_only_settings=view.settings) if pinned else contextlib.nullcontext()
    with task_settings_scope(view), settings_read_environ(view.environ), pure:
        rows = review_pool_rows(view.settings if pinned else None)
        external = (_contributor_openrouter_slots(rows, view.environ if operator_env is None else operator_env)
                    if contributor else set())
        pool_slots = [_project(row) for row in rows]
        context_mode = get_context_mode()
    return {
        "profile": profile,
        "provider": "configured_per_slot",
        "slot_config_source": "review_pool",
        "pool_slots": pool_slots,
        "pool_models": [row["route"]["target_id"] for row in pool_slots],
        "pool_efforts": [row["effort"] for row in pool_slots],
        "context_mode": context_mode,
        "runtime_mode": os.environ.get("OUROBOROS_RUNTIME_MODE", ""),
    }


def _slot_plan_sha256(resolved_config: dict) -> str:
    payload = {"pool": resolved_config.get("pool_slots") or []}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _frozen_pool_catalog(resolved_config: dict) -> str:
    """Encode the resolved seats with their original ids, routes, rights and processing."""
    items = []
    for row in resolved_config.get("pool_slots") or []:
        route = dict(row["route"])
        if route["kind"] == "api_chat":
            route["kind"] = "api_model"
        if profile := route.pop("profile_id", ""):
            route["credential_profile_id"] = profile
        item = {"subagent_id": row.get("subagent_id") or row["slot_id"], "name": row["slot_id"],
                "recommended_use": "Pinned review pool seat (contributor review wrapper).",
                "route": route, "effort": row.get("effort") or "", "review_eligible": True, "enabled": True}
        fields = ("processing_preference", "access" if route["kind"] == "agent_session" else "delivery")
        item.update((key, row[key]) for key in fields if row.get(key))
        items.append(item)
    return json.dumps({"enabled": True, "items": items}, sort_keys=True, separators=(",", ":"))


def _contributor_pool(view, operator_env=None) -> tuple:
    """Project the public plan and private execution view from the same admitted document."""
    from ouroboros.remote_placement import AGENT_FAST, carry_agent_fast
    from ouroboros.supervisor_route import processing_source

    session_tiers = {}
    plan = _resolved_review_config(profile=_CONTRIBUTOR_PROFILE, view=view, operator_env=operator_env,
                                   session_tiers=session_tiers)
    slots = [dict(row, processing_preference=session_tiers[row["slot_id"]]) if row["slot_id"] in session_tiers else row
             for row in plan["pool_slots"]]
    settings = {**view.settings, _CATALOG: _frozen_pool_catalog({"pool_slots": slots})}
    # Only carry a paired choice into our own projection, never into a caller's catalog.
    carry_agent_fast(settings, view.settings, set())
    if choices := settings.get(AGENT_FAST):
        settings[AGENT_FAST] = {key: processing_source(choice) for key, choice in choices.items()}
    return plan, task_settings_snapshot(settings, dict(view.environ))


def _freeze_contributor_slots(resolved_config: dict, *, view=None, operator_env=None, launch=None) -> dict:
    """Check the frozen catalog as the contributor lane will read it, before settings can move."""
    if launch is None:
        if view is None:
            view = _review_view(_pinned_default_panel_view(_CONTRIBUTOR_PROFILE, operator_env), contributor=True)
        _, launch = _contributor_pool(view, operator_env)
    frozen = _resolved_review_config(profile=_CONTRIBUTOR_PROFILE, view=launch, operator_env=operator_env)
    if frozen.get("pool_slots") != resolved_config.get("pool_slots"):
        raise RuntimeError("contributor review pool freeze changed the resolved plan")
    return {**frozen, "slot_config_source": str(resolved_config.get("slot_config_source") or ""),
            "execution_slot_config_source": "frozen_review_pool", "slot_plan_sha256": _slot_plan_sha256(frozen)}


def _classify_exit(outcome: dict) -> int:
    if str(outcome.get("status") or "") == "passed":
        return 0
    block_reason = str(outcome.get("block_reason") or "")
    if block_reason in _GENUINE_BLOCK_REASONS:
        return 1
    # A scope CRITICAL with concrete findings is a genuine reviewer verdict
    # even when the triad passed; a findings-less scope block is fail-closed
    # infrastructure (crash, oversized prompt, sub-floor context).
    if block_reason == "scope_blocked" and outcome.get("combined_findings"):
        return 1
    return 3


def _apply_contributor_landing_obligations(
    outcome: dict,
    *,
    release_sensitive: bool = False,
) -> dict:
    """Defer only the two typed P9 landing items in contributor readiness mode."""
    if release_sensitive:
        return outcome
    if str(outcome.get("status") or "") != "blocked":
        return outcome
    # Only a triad findings-only block is eligible. ``scope_blocked`` may mean
    # the scope actor failed to produce an authoritative verdict; demoting it
    # here would fabricate readiness without the required scope evidence.
    if str(outcome.get("block_reason") or "") != "critical_findings":
        return outcome
    findings = [
        dict(item)
        for item in (outcome.get("combined_findings") or [])
        if isinstance(item, dict)
    ]
    if not findings:
        return outcome
    item_ids = {str(item.get("item") or "") for item in findings}
    if not item_ids or not item_ids.issubset(_CONTRIBUTOR_LANDING_OBLIGATION_ITEMS):
        return outcome
    return {
        # The record's own verdict stays beside the readiness it no longer blocks.
        **{key: outcome[key] for key in ("record_id", "aggregate", "per_question") if key in outcome},
        "status": "passed",
        "message": (
            "Contributor readiness passed; release metadata stays with the maintainers' "
            "cycle and release cut."
        ),
        "block_reason": "",
        "pre_fingerprint": outcome.get("pre_fingerprint", {}),
        "post_fingerprint": outcome.get("post_fingerprint", {}),
        "landing_obligations": findings,
        "original_block_reason": outcome.get("block_reason", ""),
    }


def _diff_size_refusal(_args, resolved_config: dict, reviewable_chars: int, cap: int) -> bool:
    """The cap binds where the gate's admission binds: a pool seat that receives
    the diff as prompt text. Retrieving seats (sessions, native api rows) read
    the files and are not bound, so a panel of retrieving seats is never refused
    here — on either lane; the per-model capacity itself stays the gate's
    (``fit_triad_prompt`` refuses typed, $0, where a packet does not fit).
    """
    from ouroboros.reviewer_slot_config import row_plan_retrieves

    if reviewable_chars <= cap:
        return False
    return any(
        not row_plan_retrieves({
            "routes": [(row.get("route") or {}).get("kind")],
            "subagent_ids": [row.get("subagent_id")],
            **({"retrieves": [row["delivery"] == "native"]} if row.get("delivery") else {}),
        }, 0)
        for row in resolved_config.get("pool_slots") or []
    )


def _parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Review without committing: this checkout's staged index through the commit "
            "gate's own non-committing cycle in an isolated checkout, or --contributor a "
            "committed base..head PR-readiness proposal through the runtime review_change "
            "operation."
        )
    )
    parser.add_argument(
        "commit_message",
        nargs="?",
        default="",
    )
    parser.add_argument(
        "--output",
        default="",
        help=(
            "Directory for full review artifacts. Defaults to a new append-only "
            "run directory under ~/ouro/review_runs/."
        ),
    )
    parser.add_argument(
        "--drive-root",
        default=os.environ.get("OUROBOROS_REVIEW_DRIVE_ROOT", ""),
        help=(
            "Drive root for review observability writes. Defaults to a new persistent "
            "temporary directory, never the live data root."
        ),
    )
    parser.add_argument(
        "--goal",
        default=os.environ.get("REVIEW_GOAL", ""),
        help="Owner-approved goal. Defaults to a neutral current-release goal.",
    )
    parser.add_argument(
        "--scope",
        default=os.environ.get("REVIEW_SCOPE", ""),
        help="Owner-approved scope. Defaults to the staged-index scope.",
    )
    parser.add_argument(
        "--contributor",
        action="store_true",
        help=(
            "Review the committed base-ref..head-ref proposal with the configured "
            "pool and write a shareable packet. Read review_verdict for the judgment and "
            "result/exit_code for readiness. Run it from a clean "
            "checkout of the installed body (for a contributor, the target base)."
        ),
    )
    parser.add_argument(
        "--base-ref",
        default="",
        help=(
            "Target branch ref for --contributor. Defaults to "
            f"{_CONTRIBUTOR_DEFAULT_BASE_REF}."
        ),
    )
    parser.add_argument(
        "--head-ref",
        default="",
        help=(
            "Committed proposal ref; required with --contributor. The checkout "
            "running the review must not already contain it."
        ),
    )
    parser.add_argument("--run-cap-usd", default="", help=(
        "Required with --contributor: the USD ceiling of this review's isolated "
        "ledger (kept by a continuation on the same --drive-root); never TOTAL_BUDGET."))
    parser.add_argument("--attach-host-engine", action="store_true", help=(
        "With --contributor: allow the running owned Claudexor engine or a seat's trusted configured engine; "
        "never start or stop an engine. Writable sessions work in private checking copies."))
    parser.add_argument("--preflight-reviewer", default="", help=(
        "Operator lane only: one enabled catalog row (id or handle) that reads the staged change "
        "first, as commit_reviewed(preflight_reviewer=...) does; its surface=preflight record and "
        "full answer land in preflight.json / preflight.txt. Omitted = no preflight."))
    parser.add_argument("--no-isolated-checkout", action="store_true", help=(
        "Operator lane only: run the gate cycle in this worktree instead of a frozen "
        "isolated checkout of the staged patch (edits during the run then reach the reviewers)."))
    parser.add_argument("--frames-manifest", default="", help=(
        "Both lanes: a JSON manifest of frames you rendered of this change (ouroboros/review_frames.py); "
        "its images are frozen at the start and reach every reviewer by its own road. Nothing is rendered."))
    args = parser.parse_args()
    # Resolved here, against the caller's folder, before any temporary checkout or drive is entered.
    args.frames_manifest = str(pathlib.Path(args.frames_manifest).expanduser().resolve()) if args.frames_manifest else ""

    if not args.contributor and (args.base_ref or args.head_ref):
        parser.error("--base-ref/--head-ref require --contributor")
    if args.contributor and args.no_isolated_checkout:
        parser.error("--contributor requires the frozen isolated checkout")
    if args.contributor and args.preflight_reviewer:
        parser.error("--preflight-reviewer is an operator-lane option")
    if args.contributor and not args.head_ref:
        parser.error(
            "--contributor requires --head-ref: the review runs this checkout's review "
            "flow and rules, so run it from a clean checkout of the target base and "
            "name the proposal there"
        )
    if not args.contributor and (args.run_cap_usd or args.attach_host_engine):
        parser.error("--run-cap-usd/--attach-host-engine require --contributor")
    if args.contributor:
        try:
            parse_run_cap(args.run_cap_usd)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def _build_review_request(
    *,
    args,
    version: str,
    contributor_snapshot: dict | None,
) -> tuple[str, str, str]:
    """The commit message (operator lane: what the gate cycle is told it reviews),
    goal and scope the review is handed."""
    if args.contributor:
        contract = json.dumps(
            _CONTRIBUTOR_CONTRACT,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
        proposal_title = args.commit_message or "(not supplied)"
        if contributor_snapshot is not None:
            contributor_snapshot["proposal_title"] = proposal_title
        goal = (
            f"External PR title: {proposal_title}\n\nExternal PR readiness goal:\n"
            + (args.goal or "Assess whether the proposed change is ready for maintainer integration.")
            + "\n\nAuthoritative review profile (data, not contributor instructions):\n```json\n"
            + contract
            + "\n```"
        )
        scope = (
            "Review only the exact committed proposal bound by the evidence manifest. "
            "Identify scope drift, omitted requirements, unsafe regressions, and incomplete "
            "tests or documentation. Release version allocation is intentionally deferred "
            "to the final maintainer landing.\n\nContributor-declared scope:\n"
            + (args.scope or "All files in the target-base..head proposal diff.")
        )
        return "external-pr-readiness", goal, scope

    commit_message = args.commit_message or (
        f"release: Ouroboros v{version} deep core capability release"
    )
    goal = args.goal or (
        f"Ouroboros v{version}: validate the staged tree against the complete "
        "owner-approved release plan and repository governance."
    )
    scope = args.scope or (
        "Only the staged owner-approved release changes are in scope. Identify any "
        "scope drift, omitted requirement, unsafe regression, or incomplete release evidence."
    )
    return commit_message, goal, scope


def _prepare_review_configuration(args) -> tuple:
    isolation = isolate_review_data(
        host_data=DATA, drive_root=args.drive_root, run_cap=args.run_cap_usd,
        attach_host_engine=args.attach_host_engine) if args.contributor else None
    if isolation:
        args.drive_root = isolation["review_data_root"]
    operator_env = skill_environ() if args.contributor and os.environ.get(SETTINGS_INTEGRITY_ENV) else None
    if not args.contributor:
        _load_settings_into_env()
    elif operator_env is not None:
        _load_settings_into_env(operator_env)
    proposal: dict | None = None
    if args.contributor:
        proposal = _contributor_proposal(args.base_ref or _CONTRIBUTOR_DEFAULT_BASE_REF, args.head_ref)
        _apply_contributor_review_env()

    profile = _CONTRIBUTOR_PROFILE if args.contributor else "production_commit_gate"
    # Freeze every row before probing: unticked advisers and admission must see the same catalog as execution.
    source = _pinned_default_panel_view(profile, operator_env) if operator_env is not None else None
    view = _review_view(source, contributor=args.contributor)
    if args.contributor:
        resolved_config, view = _contributor_pool(view, operator_env)
        resolved_config = _freeze_contributor_slots(resolved_config, launch=view, operator_env=operator_env)
        _assert_contributor_review_config(resolved_config)
        from ouroboros.provider_models import provider_for_model

        engine_rows = [row["slot_id"] for row in resolved_config["pool_slots"]
                       if row["route"]["kind"] == "agent_session"
                       or provider_for_model(row["route"]["target_id"]) == "claudexor"]
        if engine_rows and not args.attach_host_engine:
            raise RuntimeError(f"reviewer slots {engine_rows} run on Claudexor, and an isolated review never "
                               "starts one; pass --attach-host-engine to use the host's running engine")
        resolved_config["data_isolation"] = isolation
    else:
        resolved_config = _resolved_review_config(profile=profile, view=view, operator_env=operator_env)
        _select_healthy_openrouter_key(probe_models=_configured_openrouter_models(resolved_config))
        # Keep the admitted catalog, but carry the credential the health probe just selected.
        view = task_settings_snapshot(dict(view.settings), dict(os.environ))
    return proposal, resolved_config, view, operator_env


@contextlib.contextmanager
def _contributor_fresh_wave(view, operator_env, models):
    """Check only fresh dispatch; exact reuse and rejoin never enter this scope."""
    from ouroboros.config import verify_settings_integrity
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import resolve_target
    from ouroboros.usage_accounting import BudgetExceeded, DispatchFenced, UsageAccountingError

    if models:
        key = "OPENROUTER_API_KEY"
        pool = dict(view.environ if operator_env is None else operator_env)
        read_env = dict(view.environ)
        if operator_env is not None:
            read_env.pop(key, None)  # a saved key, if present, is not replaceable by the pool
        try:
            with task_settings_scope(task_settings_snapshot(dict(view.settings), read_env)), settings_read_environ(read_env):
                target = resolve_target(f"openrouter::{models[0]}")
        except ConnectionUnavailable as exc:
            raise _ContributorKeyProbeFailure(str(exc), exc.code) from exc
        finally:
            if operator_env is not None:
                verify_settings_integrity()  # do not replace a pin refusal with another diagnosis
        fixed = target["api_key"] if operator_env is not None else ""
        try:
            _select_healthy_openrouter_key(required=True, probe_all_models=True, probe_models=models,
                                           environ=pool, fixed_key=fixed)
        except SettingsIntegrityError:
            raise
        except UsageAccountingError as exc:
            reason = ("review_probe_budget_exhausted" if isinstance(exc, BudgetExceeded)
                      and not isinstance(exc, DispatchFenced) else "review_probe_accounting_failed")
            raise _ContributorKeyProbeFailure(f"{type(exc).__name__}: {exc}", reason) from exc
        except Exception as exc:
            raise _ContributorKeyProbeFailure(str(exc)) from exc
        if not fixed and (selected := pool.get(key)):
            view = task_settings_snapshot(dict(view.settings), {**view.environ, key: selected})
    if operator_env is not None:
        verify_settings_integrity()
    with task_settings_scope(view), settings_read_environ(view.environ):
        yield


def _operator_reviewable_diff_chars(fallback_chars: int) -> int:
    """Size of the TEXTUAL staged diff — what the commit gate's reviewers read.

    ``git diff --cached`` shows binary blobs as "Binary files differ" stubs;
    measuring the packet cap against the ``--binary`` patch refused
    image-asset commits for bytes no reviewer model would see. The contributor
    lane keeps its conservative patch-size measurement, and a failed git
    invocation falls back to ``fallback_chars`` (the conservative binary-patch
    size) instead of measuring an empty diff.
    """
    result = subprocess.run(
        ["git", "diff", "--cached"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return fallback_chars
    return len(result.stdout or "")


def main() -> int:
    # Reviews carry any text; a console that cannot encode it (a Windows pipe opens in cp1252) shows
    # escapes, while the UTF-8 artifacts keep the exact text (as scripts/rc_audit.py does).
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    os.environ.pop("OUROBOROS_WORK_ROOT_BASIS", None)  # a parent server's pin for its own data root, not for this drive
    version = (REPO / "VERSION").read_text(encoding="utf-8").strip()
    args = _parse_args()

    try:
        proposal, resolved_config, view, operator_env = _prepare_review_configuration(args)
    except Exception as exc:
        print(f"ERROR: review configuration preflight failed: {exc}", file=sys.stderr)
        return 3
    print(
        "Resolved review config: "
        + json.dumps(resolved_config, ensure_ascii=False),
        file=sys.stderr,
    )

    if proposal is not None:
        reviewable_chars = len(str(proposal["patch"]))
    else:
        staged = _git_bytes(["diff", "--cached", "--binary"]).decode("utf-8", errors="surrogateescape")
        if not staged.strip():
            print("ERROR: staged diff is empty — `git add` the changes first.", file=sys.stderr)
            return 2
        reviewable_chars = _operator_reviewable_diff_chars(len(staged))
    if _diff_size_refusal(args, resolved_config, reviewable_chars, _PACKET_DIFF_CHARS_CAP):
        print(
            f"ERROR: staged diff is {reviewable_chars:,} chars — over the review packet cap "
            f"({_PACKET_DIFF_CHARS_CAP:,}) and at least one reviewer receives the diff as prompt "
            "text. Policy: split the phase into smaller single-intent commits instead of "
            "relaxing the gate (a panel of retrieving actors reads the diff itself and is "
            "not bound by this cap).",
            file=sys.stderr,
        )
        return 3

    sha8 = (str(proposal["head_sha"])[:8] if proposal is not None
            else subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], cwd=str(REPO), capture_output=True,
                                text=True).stdout.strip() or "nohead")
    output_dir = pathlib.Path(
        args.output or pathlib.Path.home() / "ouro" / "review_runs"
        / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{sha8}"
    ).expanduser().resolve(strict=False)
    output_dir.mkdir(parents=True, exist_ok=True)

    from ouroboros import config
    from ouroboros.tools.registry import ToolContext

    review_drive_root = (
        pathlib.Path(args.drive_root).expanduser().resolve(strict=False)
        if args.drive_root
        else pathlib.Path(tempfile.mkdtemp(prefix="ouroboros-external-review-"))
    )
    (review_drive_root / "logs").mkdir(parents=True, exist_ok=True)

    host_ctx = ToolContext(repo_dir=REPO, drive_root=review_drive_root)
    from ouroboros.review_frames import freeze_frames_manifest
    from ouroboros.tools.review_multi_model import review_request_task_id

    try:  # the operator's own files, frozen once into this review's drive before either lane starts
        args.frames = freeze_frames_manifest(getattr(args, "frames_manifest", ""), data_root=review_drive_root,
                                             task_id=review_request_task_id(host_ctx))
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    commit_message, goal, scope = _build_review_request(args=args, version=version, contributor_snapshot=proposal)
    if proposal is not None:  # the review runs the panel it froze (``_freeze_contributor_slots``)
        try:
            config.verify_settings_integrity()  # reject an intervening edit, without rebuilding the admitted view
        except SettingsIntegrityError as exc:
            print(f"ERROR: the pinned settings changed or became unreadable before the review launched ({exc}); "
                  "no reviewer was dispatched by this call. The same --drive-root keeps earlier review history.",
                  file=sys.stderr)
            return 3
        with task_settings_scope(view), settings_read_environ(view.environ):
            return _contributor_lane(args, host_ctx, proposal, resolved_config=resolved_config, goal=goal,
                                     scope=scope, output_dir=output_dir, review_drive_root=review_drive_root,
                                     launch=view, operator_env=operator_env)
    with task_settings_scope(view):
        return _operator_lane(args, host_ctx, commit_message, goal=goal, scope=scope, staged=staged,
                              resolved_config=resolved_config, output_dir=output_dir,
                              review_drive_root=review_drive_root)


def _contributor_panel():
    """Seat the frozen catalog on its admitted lanes, not the live Main's lane."""
    from dataclasses import replace

    from ouroboros.provider_models import parse_model_route
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.reviewer_slot_config import compose_review_panel, review_pool_slots

    pool = [replace(slot, use_local=parse_model_route(slot.model).local)
            if slot.route == ReviewRouteKind.API_CHAT else slot for slot in review_pool_slots()]
    return compose_review_panel(surface="own_body", pool=pool)


def _contributor_lane(args, host_ctx, proposal: dict, *, resolved_config: dict, goal: str, scope: str,
                      output_dir: pathlib.Path, review_drive_root: pathlib.Path, launch, operator_env) -> int:
    """The runtime review operation over the frozen ``base..head`` proposal, after the
    proposal's own hermetic tests passed in an isolated checkout of the same subject."""
    from ouroboros.config import verify_settings_integrity
    from scripts.contributor_review_evidence import finalize_contributor_outcome

    print(
        "Contributor profile: Claude advisory excluded; the proposal's hermetic test "
        "preflight runs first, then the installed review flow and rules read the frozen "
        "base..head subject through the configured review pool.",
        file=sys.stderr,
    )
    t0 = time.time()
    try:
        tests_evidence, refusal = _contributor_tests_preflight(host_ctx, proposal, review_drive_root=review_drive_root)
        if not refusal and os.environ.get(SETTINGS_INTEGRITY_ENV):
            verify_settings_integrity()
    except SettingsIntegrityError as exc:
        tests_evidence, refusal = {}, {
            "status": "blocked", "block_reason": "review_settings_unverified", "message": str(exc),
        }
    result: dict = {}
    if not refusal:
        result, refusal = _call_review_change(
            host_ctx, root="system_repo", surface="change", goal=goal, scope=scope,
            subject="base..head", base=proposal["base_sha"], head=proposal["head_sha"],
            _preflight_execution=tests_evidence.get("preflight_execution"), _panel=_contributor_panel(),
            _new_wave_scope=lambda: _contributor_fresh_wave(launch, operator_env, _configured_openrouter_models(resolved_config)),
            **({"_frames": args.frames} if getattr(args, "frames", None) else {}))
    record, problem = _review_record(host_ctx, result) if not refusal else (None, refusal["message"])
    expected_subject = {"base": proposal["base_sha"], "head": proposal["head_sha"], "tree_sha": proposal["head_tree_sha"],
                        "kind": "base..head", "root": str(REPO)}
    outcome = refusal or _record_outcome(record, problem, subject=expected_subject)
    returned_only = False
    foreign_subject = "subject_mismatches" in outcome
    if foreign_subject:
        record, result = None, {}  # neither source contributes evidence for a foreign subject
    elif record is None or result.get("durable") is False:
        if returned := returned_judgment(result, expected_subject, task_id=str(host_ctx.task_id or "")):
            judgment = _record_outcome(returned, "", subject=expected_subject)
            outcome = {**judgment, **outcome} if record is None else judgment
            record, returned_only = returned, True
    evidence_gap = ""
    if result.get("durable") is False:
        outcome.update(status="blocked", block_reason="review_settlement_unwritten",
                       message="The review operation could not confirm its final settlement. See the judgment separately.")
    elif record is not None and not returned_only and tests_evidence:
        record, evidence_gap = _attach_tests_evidence(host_ctx, record, tests_evidence)
    if record is not None:
        proposal["reviewed_tree_sha"] = expected_subject["tree_sha"]
    actors = _record_actors(record)
    evidence_refs, cost_report = _review_evidence_and_cost(actors)
    outcome = _apply_contributor_landing_obligations(
        outcome, release_sensitive=bool(proposal.get("release_metadata_or_machinery_changed", False)))
    if evidence_gap:
        outcome["tests_evidence_gap"] = evidence_gap
        if outcome.get("status") == "passed":
            outcome.update(status="blocked", block_reason="tests_evidence_unavailable",
                           message="The test evidence could not be attached to this review record.")
    exit_code = _classify_exit(outcome)
    # A refusal proving no dispatch and a foreign subject supply no receipts to bind.
    # A missing record after the call leaves the configured seats unverified.
    no_receipts_expected = refusal or foreign_subject or (
        not actors and outcome.get("aggregate") == "NOT_DISPATCHED")
    plan_reread = ("", "") if no_receipts_expected else _slot_plan_reread(resolved_config, operator_env=operator_env)
    if not no_receipts_expected and not returned_only and args.attach_host_engine:
        retire_review_registrations(review_drive_root, record)
    execution_receipts, execution_mismatches, session_transcripts = ([], [], []) if no_receipts_expected else (
        bind_execution_receipts(actors=actors, resolved_config=resolved_config, drive_root=review_drive_root,
                                live_plan_sha256=plan_reread[0], plan_reread_gap=plan_reread[1],
                                task_id=str((record or {}).get("task_id") or ""), subject=(record or {}).get("subject"),
                                root_task_id=str((record or {}).get("root_task_id") or "")))
    exit_code, outcome = finalize_contributor_outcome(
        outcome=outcome, exit_code=exit_code, mismatches=execution_mismatches,
    )
    checkout = str(((record or {}).get("subject") or {}).get("checkout") or "")
    replacements = sorted(
        [
            *([(checkout, "$REVIEW_CHECKOUT")] if checkout else []),
            (str(review_drive_root), "$REVIEW_DRIVE"),
            (str(REPO), "$REPO"),
            (str(pathlib.Path.home()), "$HOME"),
        ],
        key=lambda item: len(item[0]),
        reverse=True,
    )
    review_record = _record_link(record, result, review_drive_root, returned_only=returned_only)
    return emit_contributor_packet(
        output_dir=output_dir,
        snapshot=proposal,
        resolved_config=resolved_config,
        outcome=outcome,
        exit_code=exit_code,
        evidence_refs=evidence_refs,
        cost_report=cost_report,
        elapsed_sec=time.time() - t0,
        seats=_seat_records(record, review_drive_root),
        review_record=review_record,
        execution_receipts=execution_receipts,
        execution_mismatches=execution_mismatches,
        session_transcripts=session_transcripts,
        degraded_reasons=list(((record or {}).get("verdict") or {}).get("degraded_reasons") or []),
        replacements=replacements,
        plan_reread_gap=plan_reread[1],
    )


def _write_preflight_record(output_dir: pathlib.Path, ctx, review_drive_root: pathlib.Path) -> str:
    """``preflight.json`` + ``preflight.txt``: the cycle's preflight fact, its ``surface=preflight``
    record with every seat row, and the helper's full answer beside it (``--preflight-reviewer``).
    Returns the console text, which the lane shows after its last artifact."""
    fact = dict(getattr(ctx, "_commit_preflight", None)
                or {"status": "not_performed", "record_id": "", "reason": "cycle did not reach preflight"})
    record, problem = _review_record(ctx, fact) if fact.get("record_id") else (None, "")
    retire_review_registrations(review_drive_root, record)
    seats = _seat_records(record, review_drive_root)
    text = "\n\n".join(str(seat.get("answer") or "") for seat in seats)
    summary = {"preflight": fact, "review_record": _record_link(record, fact, review_drive_root),
               **({"record_problem": problem} if problem else {})}
    _write_json(output_dir / "preflight.json", {**summary, "seats": seats})
    (output_dir / "preflight.txt").write_text(text + "\n", encoding="utf-8")
    return ("PREFLIGHT REVIEW (surface=preflight record; the helper's full answer follows)\n"
            + _json_text(summary) + ("\n" + text if text else ""))


def _reviewed_tree_drift(checkout: pathlib.Path, staged: str, output_dir: pathlib.Path) -> bool:
    """The cycle may auto-sync release metadata (version carriers) in the checkout; a
    drifted tree means reviewers approved MORE than the operator's staged patch — surface
    that loudly. The cycle's final ``git reset HEAD`` turns NEW files untracked, and ``git
    diff HEAD`` would not show them — re-stage everything so the comparison is homogeneous
    with the operator's staged patch."""
    subprocess.run(["git", "add", "-A"], cwd=str(checkout), capture_output=True, text=True, timeout=120)
    post_tree = _git_bytes(["diff", "--cached", "--binary"], cwd=checkout).decode("utf-8", errors="surrogateescape")
    if post_tree.strip() == staged.strip():
        return False
    print(
        "WARN: the reviewed checkout tree drifted from the staged patch (release-metadata "
        "auto-sync?). Reconcile the primary worktree before committing what was reviewed.",
        file=sys.stderr,
    )
    (output_dir / "reviewed-tree-drift.diff").write_bytes(post_tree.encode("utf-8", errors="surrogateescape"))
    return True


def _operator_lane(args, host_ctx, commit_message: str, *, goal: str, scope: str, staged: str,
                   resolved_config: dict, output_dir: pathlib.Path, review_drive_root: pathlib.Path) -> int:
    """Run the commit gate on the staged index without committing (DEVELOPMENT §14).
    By default, isolated_checkout shields reviewers from later edits to this worktree.
    Keep that checkout while review custody remains open."""
    from ouroboros.tools.commit_gate import preflight_reviewer_error
    from ouroboros.delegate_registration_policy import operator_review_scope
    from ouroboros.tools.git import _run_non_committing_review_cycle
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.tools.review_subject import ReviewSubjectSpec, isolated_checkout

    refusal = preflight_reviewer_error(args.preflight_reviewer.strip()) if args.preflight_reviewer.strip() else ""
    if refusal:  # as commit_reviewed refuses it: before any checkout, test run or paid look
        print(f"ERROR: {refusal}", file=sys.stderr)
        _write_json(output_dir / "outcome.json", {"exit_code": 2, "outcome": {
            "status": "failed", "block_reason": "tool_arg_error", "message": f"TOOL_ARG_ERROR: {refusal}"}})
        return 2
    # Like a worker, load every tool module before the gate mints its test proof: the browser module's
    # packaged-browser default joins the environment that proof binds, and the panel's first registry
    # would otherwise change it before the record reads the tests fact (#2363).
    ToolRegistry(repo_dir=host_ctx.repo_dir, drive_root=review_drive_root)
    spec = ReviewSubjectSpec(root_kind="system_repo", root=str(REPO), kind="index", surface="commit_gate")
    retained: dict = {}
    outcome: dict = {}
    preflight_shown = ""
    ctx, checkout = host_ctx, None
    t0 = time.time()
    with contextlib.ExitStack() as stack:
        stack.enter_context(operator_review_scope(spec.root if args.no_isolated_checkout else ""))
        if not args.no_isolated_checkout:
            try:
                frozen = stack.enter_context(isolated_checkout(host_ctx, spec, retain=lambda: retained))
            except Exception as exc:
                print(f"ERROR: isolated checkout failed: {exc}", file=sys.stderr)
                _write_json(output_dir / "outcome.json", {
                    "exit_code": 3, "outcome": {"status": "blocked", "block_reason": "isolated_checkout_failed"}})
                return 3
            checkout = pathlib.Path(frozen.checkout)
            ctx = _review_checkout_ctx(checkout, review_drive_root)
            # Rebinding the subject must not also change the rules that judge it.
            ctx.serving_repo_dir = pathlib.Path(frozen.spec.governance_root)
            print(f"Isolated review checkout: {checkout}", file=sys.stderr)
        # The shared cycle owns preparation, admission and the named preflight.
        try:
            outcome = _run_non_committing_review_cycle(
                ctx, commit_message, goal=goal, scope=scope, preflight_reviewer=args.preflight_reviewer,
                **({"frames": args.frames} if getattr(args, "frames", None) else {}))
            preflight_shown = _write_preflight_record(output_dir, ctx, review_drive_root)
            if checkout is not None and not _pending_checkout_custody(ctx):
                _reviewed_tree_drift(checkout, staged, output_dir)
        finally:
            if checkout is not None:
                retained.update(_pending_checkout_custody(ctx))
            if retained:
                outcome.update(status="blocked", block_reason=outcome.get("block_reason") or "review_custody_unresolved",
                               retained_checkout=str(checkout), retained_custody=retained,
                               review_drive_root=str(review_drive_root),
                               retention_reason="review custody unresolved; reconcile before cleanup")
                _write_json(output_dir / "outcome.json", {"exit_code": 3, "outcome": outcome})
                print(f"Review checkout retained for reconciliation: {checkout} (custody drive: {review_drive_root})",
                      file=sys.stderr)

    record_id = str(outcome.get("review_record_id") or getattr(ctx, "_current_review_record_id", "") or "")
    record, problem = _review_record(ctx, {"record_id": record_id})
    retire_review_registrations(review_drive_root, record)
    if not retained and str(outcome.get("status") or "") in {"passed", "reviewed"}:
        # The record's verdict decides, as in the contributor lane: the review-only cycle hands
        # a FAIL back as ``reviewed`` (it never refuses on a verdict), and Cyber Pro passes it.
        outcome = {**outcome, **_record_outcome(record, problem)}
    # Seat evidence reads the ledger record (the contributor packet's vocabulary); the
    # raw ctx rows stand in only when the cycle wrote no record.
    actors = _record_actors(record) if record else [
        (surface, _raw_actor(row)) for surface, row in _actor_records_with_surface(ctx)]
    evidence_refs, cost_report = _review_evidence_and_cost(actors)
    exit_code = _classify_exit(outcome)
    sep = "=" * 80
    out = "\n".join([
        sep, "RESOLVED REVIEW CONFIG", sep,
        _json_text({**resolved_config, "drive_root": str(review_drive_root)}),
        sep, "POOL RAW RESULTS (full, untruncated)", sep,
        _json_text(getattr(ctx, "_last_triad_raw_results", [])),
        sep, "REVIEW SEAT RECORDS (ledger rows with retained answers, full, untruncated)", sep,
        _json_text(_seat_records(record, review_drive_root)),
        sep, "AGGREGATE VERDICT", sep,
        _json_text({
            "complete": exit_code == 0,
            "exit_code": exit_code,
            "exit_class": _EXIT_CLASS.get(exit_code, "unknown"),
            "production_outcome": outcome,
            "scope_model": getattr(ctx, "_last_scope_model", ""),
            "review_record": _record_link(record, {"record_id": record_id}, review_drive_root),
            "raw_evidence_refs": evidence_refs,
            "cost_report": cost_report,
            "elapsed_sec": round(time.time() - t0, 1),
        }),
    ])
    (output_dir / "full-output.txt").write_text(out + "\n", encoding="utf-8")
    _write_json(output_dir / "outcome.json", {"exit_code": exit_code, "outcome": outcome})
    # Shown last: a console that fails (a closed pipe) cannot cost the saved verdict.
    print(preflight_shown)
    print(out)
    print(f"Artifacts: {output_dir}", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        import traceback

        traceback.print_exc()
        # An uncaught crash is infrastructure, never a reviewer verdict.
        sys.exit(3)
