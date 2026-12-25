"""HTTP endpoints for extension catalogue, manifests, modules, and dispatch."""

from __future__ import annotations

import asyncio
import base64
import inspect
import logging
import pathlib
from datetime import datetime, timezone
from typing import Any, Dict

from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from ouroboros.extension_registry_state import (
    EXPECTED_GENERATION_HEADER, list_routes, publication_matches, route_methods, snapshot,
)
from ouroboros.deployment_extensions import discloses_failure, failure_words
from ouroboros.gateway.contributions import contribution_catalog
from ouroboros.gateway._helpers import (
    coerce_bool,
    json_error,
    json_exception,
    request_drive_root as _request_drive_root,
    request_json_or,
    request_repo_dir as _request_repo_dir,
)
from ouroboros.gateway.extension_receipts import extension_process_receipt, extension_reconcile_receipt
from ouroboros.skill_lifecycle_queue import queue_snapshot
from ouroboros.skill_review_history import review_history_detail as _skill_review_history_detail_sync
from ouroboros.skill_loader import (
    collision_row_id,
    discover_skills,
    find_skill,
    grant_status_for_skill,
    skill_conflict_status,
    skill_review_gate,
    _sanitize_skill_name,
)
log = logging.getLogger(__name__)
_CHILD_DISPATCH_HEADER_DENYLIST = {
    "authorization",
    "cookie",
    "proxy-authorization",
    "set-cookie",
    "x-api-key",
    "x-auth-token",
}
_CHILD_DISPATCH_BODY_CAP = 512 * 1024


def _passive_submit_hub(
    loaded: Any,
    *,
    github_token_configured: bool | None = None,
    review_stale: bool | None = None,
) -> dict[str, Any]:
    """Project passive visibility/admission without running the scanner."""
    from ouroboros.skill_publish_eligibility import (
        PUBLISHABLE_SOURCES,
        publication_author_acceptance,
        submit_hub_eligibility,
    )

    if bool(getattr(loaded, "identity_collision", False)):
        return {
            "visible": False,
            "publication_ready": False,
            "task_start_allowed": False,
            "disabled": True,
            "state": "hard_block",
            "reason": "",
            "needs_key": "",
        }
    source = str(getattr(loaded, "source", "") or "")
    if source.lower() in PUBLISHABLE_SOURCES and github_token_configured is None:
        from ouroboros.tools.github import github_token_from_env_or_settings

        github_token_configured = bool(github_token_from_env_or_settings())
    return submit_hub_eligibility(
        source=source,
        review_status=loaded.review.status,
        review_profile=getattr(loaded.review, "review_profile", "") or "",
        review_stale=(
            loaded.review.is_stale_for(loaded.content_hash)
            if review_stale is None
            else bool(review_stale)
        ),
        github_token_configured=bool(github_token_configured),
        author_accepted=bool(publication_author_acceptance(loaded.review, loaded.content_hash)),
    )


async def _read_child_dispatch_body(request: Request) -> bytes:
    raw_length = request.headers.get("content-length")
    if raw_length:
        try:
            if int(raw_length) > _CHILD_DISPATCH_BODY_CAP:
                raise ValueError("extension route body too large")
        except ValueError:
            raise ValueError("extension route body too large")
    chunks = bytearray()
    async for chunk in request.stream():
        if len(chunks) + len(chunk) > _CHILD_DISPATCH_BODY_CAP:
            raise ValueError("extension route body too large")
        chunks.extend(chunk)
    return bytes(chunks)


def _review_fields(
    loaded: Any, *, stale: bool | None = None, gate: dict[str, Any] | None = None,
    github_token_configured: bool | None = None,
) -> dict[str, Any]:
    stale = loaded.review.is_stale_for(loaded.content_hash) if stale is None else stale
    gate = loaded.review.gate_for(loaded.content_hash) if gate is None else gate
    # The owner may skip the review for the exact bytes of a skill from any origin
    # (skill_owner_attestation); the endpoint repeats the authoritative checks.
    owner_attestable = not loaded.load_error and bool(loaded.content_hash)
    # FR1: the host computes the single Submit-to-Hub eligibility verdict so the card
    # renders it instead of recomputing a divergent clean-only rule (the SSOT shared with
    # the backend gate). The github-token check is request-INVARIANT, so the index builder
    # resolves it ONCE and threads it in; a single-skill caller (None) resolves it lazily
    # and only when the source is publishable — never a per-skill settings.json read on a
    # native-heavy GET /api/extensions.
    submit_hub = _passive_submit_hub(
        loaded,
        github_token_configured=github_token_configured,
        review_stale=stale,
    )
    return {
        "review_status": loaded.review.status,
        "review_stale": stale,
        "review_gate": gate,
        "author_disposition": dict(loaded.review.author_disposition),
        "reviewed_content_hash": gate["reviewed_content_hash"],
        "executable_review": gate["executable_review"],
        # Surfaced so the UI can mark an owner-attested skill (LLM review skipped) distinctly
        # from a normal LLM-clean verdict, and hide the "Skip review" action once attested.
        "review_profile": getattr(loaded.review, "review_profile", ""),
        # UI hint only: the owner-attestation endpoint repeats the authoritative checks.
        "owner_attestable": owner_attestable,
        # FR1: SSOT publish-eligibility verdict {visible, disabled, reason}.
        "submit_hub": submit_hub,
    }


def _broadcast_extension_lifecycle(request: Request, skill: str, action: Any, reason: Any = "") -> None:
    if not action:
        return
    try:
        broadcaster = getattr(request.app.state, "broadcast_ws_sync", None)
    except Exception:
        broadcaster = None
    if not callable(broadcaster):
        return
    broadcaster({
        "type": "extension_lifecycle",
        "skill": str(skill or ""),
        "action": str(action or ""),
        "reason": str(reason or ""),
    })


def _grant_items_from_body(body: Dict[str, Any]) -> list[str]:
    raw = body.get("items")
    if raw is None:
        raw = body.get("keys")
    if raw is None:
        raw = body.get("granted_keys")
    if raw is None:
        return []
    out: list[str] = []
    values = raw if isinstance(raw, list) else [raw]
    for item in values:
        if isinstance(item, dict):
            value = item.get("value") or item.get("key") or item.get("permission") or item.get("name")
        else:
            value = item
        text = str(value or "").strip()
        if text and text not in out:
            out.append(text)
    return out


async def api_extensions_index(request: Request) -> JSONResponse:
    """Return discovered extensions plus live loader snapshot.

    The synchronous body runs in a worker thread and reuses discovered skills
    to avoid repeated filesystem walks during Widgets/Skills refresh. A passive
    read (DEVELOPMENT "Passive GET"): a dead ``running`` review job is healed by
    its owners (boot, the maintenance pass, the next review start), never here.
    """
    try:
        from ouroboros.config import get_skills_repo_path

        drive_root = _request_drive_root(request)
        repo_path = get_skills_repo_path()
        payload = await asyncio.to_thread(_build_extensions_index, drive_root, repo_path)
        return JSONResponse(payload)
    except Exception as exc:
        return json_exception(exc, context="api_extensions_index failure")


async def api_skill_daemons(_request: Request) -> JSONResponse:
    """Return host-supervised extension companion process status."""
    try:
        from ouroboros.extension_companion import snapshot_processes

        return JSONResponse({"companions": snapshot_processes()})
    except Exception as exc:
        return json_exception(exc)


def _skill_mcp_card_facts(skills: list) -> Any:
    """``skill -> [declared server facts]`` (``skill_mcp.card_facts``); reads nothing without a declaring skill.
    Bound servers are re-derived in memory first (``MCPManager.rebind``), so an edited, unreviewed or switched-off
    skill reads as unavailable here exactly as its next call would; nothing durable is written or listed."""
    if not any(skill.manifest.mcp_servers for skill in skills):
        return lambda _skill: []
    from ouroboros.config import load_settings
    from ouroboros.mcp_client import get_manager
    from ouroboros.skill_mcp import card_facts

    settings, manager = load_settings(), get_manager()
    manager.rebind()
    rows = {row["id"]: row for row in manager.status_payload()["servers"] if row.get("id")}
    return lambda skill: card_facts(skill, settings, rows) if skill.manifest.mcp_servers else []


def _build_extensions_index(drive_root, repo_path):
    """Threaded, request-scope-free body for ``GET /api/extensions``."""
    from ouroboros.extension_liveness import left_running, retained_companions_for_directory
    from ouroboros.extension_loader import extension_name_prefix, runtime_state_for_loaded_skill
    from ouroboros.skill_install_record import activation_directory_revision

    activation_revision, live_snapshot = activation_directory_revision(drive_root), snapshot()
    from ouroboros.skill_source_catalog import (
        add_search_names,
        listing_install_fields,
        listing_snapshots,
        live_widget_titles,
    )

    source_snapshots = listing_snapshots(drive_root)  # cached catalogs only, never a fetch
    widget_titles = live_widget_titles()  # one registry read: each row binds its own folder's headers
    local_walk: dict = {}  # each connected folder's packages are enumerated once for the whole listing
    skills = discover_skills(drive_root, repo_path=repo_path)
    unique_skills = [
        skill for skill in skills
        if not bool(getattr(skill, "identity_collision", False))
    ]
    # No schedule sync here: it takes the supervisor queue lock and the schedule
    # file lock, so a read would wait on every holder. The scheduler tick and
    # the lifecycle actions mirror manifest schedules.
    runtime_states = {
        s.name: runtime_state_for_loaded_skill(s, drive_root, skills=skills)
        for s in unique_skills
        if s.manifest.is_extension()
    }
    from ouroboros.deployment_extensions import state_rows, trust_state
    from ouroboros.deployment_policy import when_unmet

    # What the deployment requires, as this server process observes it; a missing package is still a row.
    requirements = {row["name"]: {**row, "when_unmet": when_unmet()} for row in state_rows(drive_root, skills=skills)}

    def _live_tool_count(skill_name: str) -> int:
        prefix = extension_name_prefix(skill_name)
        return sum(1 for name in live_snapshot.get("tools", []) if str(name).startswith(prefix))

    def _live_route_count(skill_name: str) -> int:
        prefix = f"/api/extensions/{skill_name}/"
        return sum(1 for name in live_snapshot.get("routes", []) if str(name).startswith(prefix))

    def _live_ws_count(skill_name: str) -> int:
        prefix = extension_name_prefix(skill_name)
        return sum(1 for name in live_snapshot.get("ws_handlers", []) if str(name).startswith(prefix))

    # Inline ClawHub provenance so Installed UI avoids a second round-trip.
    try:
        from ouroboros.marketplace.provenance import read_provenance, read_publication_record
    except Exception:  # pragma: no cover — defensive
        read_provenance = lambda *_a, **_kw: None  # type: ignore[assignment]
        read_publication_record = lambda *_a, **_kw: (None, None)  # type: ignore[assignment]
    marketplace_enabled = True

    catalog = []

    def _path_installed_at(skill_dir: pathlib.Path) -> str:
        candidates = [skill_dir / "SKILL.md", skill_dir / "plugin.py", skill_dir]
        stamps: list[float] = []
        for candidate in candidates:
            try:
                if candidate.exists():
                    stamps.append(candidate.stat().st_mtime)
            except OSError:
                continue
        if not stamps:
            return ""
        return datetime.fromtimestamp(min(stamps), tz=timezone.utc).isoformat().replace("+00:00", "Z")

    from ouroboros.extension_health import read_extension_health
    from ouroboros.skill_review_runner import skill_review_ui_projection
    from ouroboros.tools.github import github_token_from_env_or_settings

    secret_view: dict[str, Any] = {}
    review_attempts: dict[str, dict] = {}  # each review attempt parsed once, only if a skill offers continuation

    def _secret_config(skill) -> dict[str, Any] | None:
        """Whether each declared secret field holds a value: ``configured``, ``missing`` or ``unknown``.

        A derived fact for the card, never a value, prefix or length, and no requirement: whether a
        skill needs the field, and when it applies a saved one, is the skill's own. The secret form's
        rule (``configured_fields``) judges one strict read of what skills read (``skill_settings``),
        shared by the whole index."""
        from ouroboros.secret_requests import SecretRequestError, configured_fields, declared_secret_fields
        from ouroboros.settings_integrity import SettingsDocumentUnknown, skill_settings

        try:
            fields = declared_secret_fields(skill.manifest)
        except SecretRequestError:
            return None
        if not fields:
            return None
        if not secret_view:
            try:
                secret_view["settings"] = skill_settings(strict=True)
            except SettingsDocumentUnknown:
                secret_view["settings"] = None
        rows = [{"id": field_id, "setting_key": key} for field_id, key in fields.items()]
        settings = secret_view["settings"]
        configured = None if settings is None else configured_fields(settings, {"fields": rows})
        return {"fields": [
            {"id": row["id"], "key": row["setting_key"],
             "state": "unknown" if configured is None else "configured" if configured[str(row["id"])] else "missing"}
            for row in rows]}
    # Request-invariant: resolve the github-token state ONCE for the whole index, not
    # once per skill (FR1 — avoids N settings.json reads per GET /api/extensions).
    _gh_token_configured = (
        bool(github_token_from_env_or_settings())
        if unique_skills
        else False
    )
    # Request-invariant too: one settings read and one in-memory MCP status for every skill declaring servers.
    mcp_facts = _skill_mcp_card_facts(skills)

    from ouroboros.tool_policy import configured_standing_tools, known_builtin_names, skill_name_is_reserved_pin, skill_schemas_at_start, skill_standing_pin_token
    standing_configured = configured_standing_tools()
    builtin_names = known_builtin_names()
    for s in skills:
        payload_root = ""
        try:
            rel_skill_dir = s.skill_dir.resolve().relative_to(drive_root.resolve())
            if rel_skill_dir.parts[:1] == ("skills",):
                payload_root = rel_skill_dir.as_posix()
        except Exception:
            payload_root = ""
        trust = trust_state(s)  # under an execution domain: whether the service runs this extension's code
        entry: dict[str, Any] = {
            "name": s.name,
            "type": s.manifest.type,
            "version": s.manifest.version,
            "description": s.manifest.description,
            "enabled": s.enabled,
            "permissions": list(s.manifest.permissions or []),
            "conflicts": list(getattr(s.manifest, "conflicts", []) or []),
            "load_error": s.load_error,
            "is_self_authored": bool(getattr(s, "is_self_authored", False)),
            # Keep source explicit so marketplace skills are not mislabeled native.
            "source": s.source,
            # Loader payload hash (§7.2): the hub UI's CAS/sync fact. Empty for
            # broken/collision rows, whose loader hash never existed.
            "content_hash": str(getattr(s, "content_hash", "") or ""),
            "payload_root": payload_root,
            # The manifest the loader parsed; "" when it could not (a placeholder row: its permissions and grants are
            # not that folder's declarations). Independent of the payload hash, which can fail on another file.
            "manifest_file": str(getattr(s, "manifest_file", "") or ""),
            "installed_at": _path_installed_at(s.skill_dir),
            **({"deployment": requirements[s.name]} if s.name in requirements else {}),
            **({"trust": trust} if trust is not None else {}),
        }
        runtime = runtime_states.get(s.name, {})
        # The inventory resolves every directory, even when a broken or colliding manifest has no runtime state.
        # A collision row never owns that name-keyed state (the live same-name occupant does), so it resolves
        # only its own directory: one occupant's pending exit never lands on its twin's card.
        retained = (runtime.get("retained_companions")
                    if runtime and not getattr(s, "identity_collision", False)
                    else retained_companions_for_directory(s.name, str(s.skill_dir)))
        left = {} if getattr(s, "identity_collision", False) else left_running(s.name)
        entry.update({key: named for key, named in (("retained_companions", retained), ("left_running", left)) if named})
        if bool(getattr(s, "identity_collision", False)):
            stale = True
            gate = skill_review_gate(s.review.status, stale=stale, findings=s.review.findings)
            # Serialize the collision fact itself: hub_sync must fail closed
            # (no-action conflict card) instead of first-wins joining one of
            # several same-name occupants (scope-review reproduction).
            entry["identity_collision"] = True
            entry["collision_row_id"] = collision_row_id(s.skill_dir)
            entry.update({
                "review_status": s.review.status,
                "review_stale": stale,
                "review_gate": gate,
                "executable_review": False,
                "review_profile": "",
                "owner_attestable": False,
                "submit_hub": _passive_submit_hub(
                    s,
                    github_token_configured=False,
                ),
                "conflict": None,
                "desired_live": False,
                "live_loaded": False,
                "live_reason": "load_error",
                "health_regressed": False,
                "last_known_good": None,
                "dispatch_live": False,
                "review_findings": [],
                "skill_review": {},
                "grants": {},
                "install": None,
                "category": [],
                "catalog_id": None,
                "removal": "",
            })
            catalog.append(entry)
            continue

        # While another folder's publication holds the name, its kept record speaks for that folder, not this row.
        health = (read_extension_health(drive_root, s.name)
                  if s.manifest.is_extension() and not runtime.get("foreign_publication") else None)
        entry.update({
            **_review_fields(
                s, github_token_configured=_gh_token_configured,
            ),
            **listing_install_fields(drive_root, s, source_snapshots, live=widget_titles, local_walk=local_walk),
            "conflict": skill_conflict_status(s, skills, drive_root=drive_root),
            "load_error": runtime.get("load_error", s.load_error),
            "desired_live": runtime.get("desired_live", False),
            "live_loaded": runtime.get("live_loaded", False),
            "live_reason": runtime.get("reason", "not_extension"),
            **extension_process_receipt(runtime),
            "health_regressed": bool((health or {}).get("regressed")),
            "last_known_good": (health or {}).get("last_known_good"),
            "health_observations": (health or {}).get("observations", {}),
            "tool_count": _live_tool_count(s.name),
            "dispatch_live": bool(
                _live_tool_count(s.name)
                or _live_route_count(s.name)
                or _live_ws_count(s.name)
            ),
            **({"schemas_at_start": skill_schemas_at_start(s.name, configured=standing_configured, builtin_names=builtin_names),
                "standing_pin_token": skill_standing_pin_token(s.name),
                "standing_name_collides": skill_name_is_reserved_pin(s.name, builtin_names=builtin_names)}
               if s.manifest.is_extension() else {}),
            "review_findings": list(s.review.findings or []),
            "skill_review": skill_review_ui_projection(drive_root, s.name, attempt_snapshot=review_attempts),
            "secret_config": _secret_config(s),
            # An extension row reuses the grant status its runtime state computed
            # above (same function, same drive_root and skill): one settings
            # read per skill, not two.
            "grants": (
                runtime["grant_status"]
                if runtime
                else grant_status_for_skill(drive_root, s)
            ),
            "mcp_servers": mcp_facts(s),
        })
        # Durable OuroborosHub publication receipt (state-plane, survives bucket
        # moves). Collision rows above deliberately never read state, so these
        # fields are absent there. published=null when no valid record exists;
        # published_malformed=true when the file exists but fails validation.
        try:
            published, published_diagnostic = read_publication_record(drive_root, s.name)
        except Exception:  # pragma: no cover — defensive
            published, published_diagnostic = None, None
        entry["published"] = published
        entry["published_malformed"] = published_diagnostic is not None
        if s.source == "clawhub":
            try:
                prov = read_provenance(drive_root, s.name) or {}
            except Exception:  # pragma: no cover
                prov = {}
            if prov:
                if prov.get("installed_at"):
                    entry["installed_at"] = str(prov.get("installed_at") or "")
                # The registry's name for people, recorded at install: a search name only, never its identity.
                add_search_names(entry, prov.get("display_name"))
                entry["provenance"] = {
                    "slug": prov.get("slug", ""),
                    "version": prov.get("version", ""),
                    "sha256": prov.get("sha256", ""),
                    "adapter_version": prov.get("adapter_version", ""),
                    "openclaw_compat": dict(prov.get("openclaw_compat") or {}),
                    "installed_at": prov.get("installed_at", ""),
                    "updated_at": prov.get("updated_at", ""),
                }
                if marketplace_enabled:
                    entry["provenance"].update({
                        "homepage": prov.get("homepage", ""),
                        "license": prov.get("license", ""),
                        "primary_env": prov.get("primary_env", ""),
                        "adapter_warnings": list(prov.get("adapter_warnings") or []),
                        "original_manifest_sha256": prov.get("original_manifest_sha256", ""),
                        "translated_manifest_sha256": prov.get("translated_manifest_sha256", ""),
                        "registry_url": prov.get("registry_url", ""),
                    })
        catalog.append(entry)
    return {"skills": catalog, "live": live_snapshot,
            **({"deployment": {"when_unmet": when_unmet(), "required": list(requirements.values())}}
               if requirements else {}),
            **contribution_catalog(drive_root, repo_path, skills=skills, live=live_snapshot, activation_revision=activation_revision)}


async def api_extension_manifest(request: Request) -> JSONResponse:
    """GET /api/extensions/<skill>/manifest — raw manifest metadata."""
    from ouroboros.config import get_skills_repo_path
    from ouroboros.extension_loader import runtime_state_for_skill_name

    skill_name = str(request.path_params.get("skill") or "").strip()
    if not skill_name:
        return json_error("missing skill name", 400)
    drive_root = _request_drive_root(request)
    repo_path = get_skills_repo_path()
    loaded = await asyncio.to_thread(find_skill, drive_root, skill_name, repo_path=repo_path)
    if loaded is None:
        return json_error("skill not found", 404)
    runtime_state = await asyncio.to_thread(
        runtime_state_for_skill_name,
        skill_name,
        drive_root,
        repo_path=repo_path,
    )
    load_error = runtime_state.get("load_error")
    if not isinstance(load_error, str) or not load_error.strip():
        load_error = loaded.load_error
    review_fields = await asyncio.to_thread(lambda: _review_fields(loaded))
    return JSONResponse(
        {
            "name": loaded.name,
            "manifest": {
                "name": loaded.manifest.name,
                "description": loaded.manifest.description,
                "version": loaded.manifest.version,
                "type": loaded.manifest.type,
                "entry": loaded.manifest.entry,
                "permissions": list(loaded.manifest.permissions or []),
                "conflicts": list(getattr(loaded.manifest, "conflicts", []) or []),
                "env_from_settings": list(loaded.manifest.env_from_settings or []),
                "scheduled_tasks": list(getattr(loaded.manifest, "scheduled_tasks", []) or []),
                "ui_tab": loaded.manifest.ui_tab,
                "contributes": list(getattr(loaded.manifest, "contributes", []) or []),
            },
            "enabled": loaded.enabled,
            **review_fields,
            "content_hash": loaded.content_hash,
            "load_error": load_error,
        }
    )


async def api_extension_module(request: Request) -> Response:
    """Serve one reviewed JavaScript file of a live module widget from the loaded bundle.

    ``{entry:path}`` is a POSIX path relative to the skill directory: the
    declared entry or any sibling ``.js``/``.mjs`` the reviewed payload ships
    (``lib/x.js``). Authorization and content are one loader read under one
    lock: 409 when the skill has no live bundle; 404 when the path is not among
    the files captured when its module tab registered (dependency, cache, and
    dot-prefixed paths are never captured); 400 for a path with a backslash or
    NUL, an empty/``.``/``..`` segment (the ASGI server already decoded
    ``%2e%2e`` and ``%2F``), or a non-``.js``/``.mjs`` suffix. The body is the
    text captured at load — no per-request disk read, so an edit after load is
    not served until the skill reloads (DEVELOPMENT "Passive GET"). The
    requesting ``srcdoc`` frame has an opaque origin and fetches anonymously
    cross-origin, hence ``Access-Control-Allow-Origin: *`` (no credentials) on
    every response, refusals included — else ``import()`` sees a CORS failure.
    """
    from ouroboros.extension_loader import live_module_sources

    headers = {"Cache-Control": "no-store", "Access-Control-Allow-Origin": "*"}

    def refuse(message: str, status: int) -> Response:
        return JSONResponse({"error": message}, status_code=status, headers=headers)

    skill_name = str(request.path_params.get("skill") or "").strip()
    path = str(request.path_params.get("entry") or "")
    if (
        not skill_name or "\\" in path or "\0" in path
        or any(part in {"", ".", ".."} for part in path.split("/"))
        or not path.endswith((".js", ".mjs"))
    ):
        return refuse("invalid module path", 400)
    sources = live_module_sources(skill_name)
    if sources is None:
        return refuse(f"extension {skill_name!r} not live", 409)
    source = sources.get(path)
    if source is None:
        return refuse("module path is not a reviewed JavaScript file of a live widget", 404)
    return Response(source, media_type="application/javascript; charset=utf-8", headers=headers)


async def api_extension_settings_section(request: Request) -> JSONResponse:
    """Return declarative Settings sections registered by one extension."""
    skill_name = str(request.path_params.get("skill") or "").strip()
    if not skill_name:
        return json_error("missing skill name", 400)
    live = snapshot()
    sections = [
        item
        for item in live.get("settings_sections", [])
        if str(item.get("skill") or "") == skill_name
    ]
    return JSONResponse({"skill": skill_name, "sections": sections})


def _names_live_publication(request: Request, mount: str) -> bool:
    """A request naming a generation (``EXPECTED_GENERATION_HEADER``) is served only by the route live at ``mount``
    now, read again after every await: never the snapshot read before them. Other requests always pass."""
    expected = request.headers.get(EXPECTED_GENERATION_HEADER)
    return expected is None or publication_matches(list_routes().get(mount) or {}, expected)


async def api_extension_dispatch(request: Request) -> Response:
    """Dispatch an extension route after reconciling live loader state."""
    from ouroboros.config import get_skills_repo_path, load_settings
    from ouroboros.extension_loader import reconcile_extension, runtime_state_for_skill_name

    skill = str(request.path_params.get("skill") or "").strip()
    rest = str(request.path_params.get("rest") or "").strip()
    mount = f"/api/extensions/{skill}/{rest}"
    drive_root = _request_drive_root(request)
    repo_path = get_skills_repo_path()
    spec = list_routes().get(mount)
    if spec is None and skill:
        state = await asyncio.to_thread(runtime_state_for_skill_name, skill, drive_root, repo_path=repo_path)
        if state.get("desired_live"):
            state = await asyncio.to_thread(reconcile_extension, skill, drive_root, load_settings, repo_path=repo_path)
            spec = list_routes().get(mount)
            if spec is None and state.get("action") == "extension_load_error":
                return json_error(f"extension {skill!r} failed to go live", 409, state=state)
        elif state.get("reason") != "missing":
            return json_error(f"extension {skill!r} not live: {state.get('reason')}", 409, state=state)
    if spec is None:
        return json_error(f"no extension route registered for {mount!r}", 404)
    state = await asyncio.to_thread(runtime_state_for_skill_name, str(spec.get("skill") or skill), drive_root,
                                    repo_path=repo_path)
    if not state.get("desired_live") or not state.get("live_loaded"):
        state = await asyncio.to_thread(reconcile_extension, skill, drive_root, load_settings, repo_path=repo_path)
        spec = list_routes().get(mount)
        if state.get("action") == "extension_load_error":
            return json_error(f"extension {skill!r} failed to go live", 409, state=state)
        state = await asyncio.to_thread(
            runtime_state_for_skill_name, skill, drive_root, repo_path=repo_path,
        )
    if not state.get("desired_live") or not state.get("live_loaded"):
        return json_error(f"extension {skill!r} not live: {state.get('reason')}", 409, state=state)
    if spec is None or not publication_matches(spec, request.headers.get(EXPECTED_GENERATION_HEADER)):
        return (json_error(f"no extension route registered for {mount!r}", 404) if spec is None else
                json_error(f"extension {skill!r} is not the publication this request names", 409))
    method = request.method.upper()
    allowed = route_methods(spec)
    if method not in allowed:
        return json_error(f"method {method} not allowed; allowed={sorted(allowed)}", 405)
    if spec.get("out_of_process"):
        try:
            from ouroboros.extension_process_runner import dispatch_extension_route_subprocess

            try:
                body = await _read_child_dispatch_body(request)
            except ValueError as exc:
                return json_error(str(exc), 413)
            if not publication_matches(list_routes().get(mount) or {}, str(spec.get("extension_generation") or "")):
                return json_error(f"extension {skill!r} is not the publication this request names", 409)
            headers = [
                (key, value)
                for key, value in request.headers.items()
                if key.lower() not in _CHILD_DISPATCH_HEADER_DENYLIST
            ]
            child_result = await asyncio.to_thread(
                dispatch_extension_route_subprocess,
                spec,
                {
                    "method": method,
                    "path": request.url.path,
                    "path_params": dict(request.path_params),
                    "query_string": request.url.query,
                    "headers": headers,
                    "body_b64": base64.b64encode(body).decode("ascii"),
                },
                drive_root=drive_root,
                repo_dir=_request_repo_dir(request),
            )
            return child_result
        except Exception as exc:
            log.error("extension child dispatch failure: %s", mount, exc_info=discloses_failure(skill))
            return json_error(failure_words(skill, exc), 502)
    handler = spec.get("handler")
    if not callable(handler):
        return json_error("registered handler is not callable")
    try:
        from ouroboros.extension_process_runner import disclose_inprocess_extension_dispatch

        # A ledger append under the money lock for an extension holding a funded
        # provider key: a lock wait, so it runs off the event loop.
        await asyncio.to_thread(
            disclose_inprocess_extension_dispatch,
            spec,
            drive_root=drive_root,
            surface_kind="route",
            surface=mount,
        )
    except Exception as exc:
        log.error("extension cost disclosure failure: %s", mount, exc_info=discloses_failure(skill))
        return json_error(f"model-cost disclosure failed: {failure_words(skill, exc)}", 502)
    if not _names_live_publication(request, mount):  # the last read before the call; a publisher thread may follow
        return json_error(f"extension {skill!r} is not the publication this request names", 409)
    try:
        if inspect.iscoroutinefunction(handler):
            result = await handler(request)
        else:
            result = await asyncio.to_thread(handler, request)
        if inspect.iscoroutine(result):
            result = await result
    except Exception as exc:
        log.error("extension dispatch failure: %s", mount, exc_info=discloses_failure(skill))
        return json_error(failure_words(skill, exc))
    if isinstance(result, Response):
        if not discloses_failure(skill):
            from ouroboros.extension_route_stream import PolicyResponse

            return PolicyResponse(result, skill)
        return result
    return JSONResponse(result if result is not None else {})


async def api_skill_toggle(request: Request) -> JSONResponse:
    """Toggle through the shared owner of grant/review/dependency preconditions."""
    skill_name = str(request.path_params.get("skill") or "").strip()
    if not skill_name:
        return json_error("missing skill name", 400)
    body = await request_json_or(request, {})
    if not isinstance(body, dict):
        return json_error("request body must be a JSON object", 400)
    sentinel = object()
    enabled = coerce_bool(body.get("enabled"), default=sentinel)
    if enabled is sentinel:
        return json_error("'enabled' must be a boolean", 400)
    payload = await _run_owner_skill_action(request, skill_name, "enable" if enabled else "disable", body)
    if payload.get("error"):
        return JSONResponse(payload, status_code=int(payload.get("status_code") or 400))
    if payload.get("pending"):  # still installing packages: the running job answers
        return JSONResponse({"skill": skill_name, **payload})
    return JSONResponse({
        "skill": payload.get("skill", skill_name), "enabled": payload.get("enabled", False),
        "review_status": payload.get("review_status"), "review_stale": payload.get("review_stale"),
        "review_gate": payload.get("review_gate"), "executable_review": payload.get("executable_review"),
        "grants": payload.get("grants", {}), "extension_action": payload.get("extension_action"),
        "extension_reason": payload.get("extension_reason"), "load_error": payload.get("load_error"),
        **({"retained_companions": payload["retained_companions"]} if payload.get("retained_companions") else {}),
        **extension_process_receipt(payload),
    })


class _ApiReviewCtx:
    """Minimal ToolContext-compatible carrier for HTTP-triggered review."""

    def __init__(self, drive_root: pathlib.Path, repo_dir: pathlib.Path) -> None:
        self.drive_root = drive_root
        self.repo_dir = repo_dir
        self.task_id = "api_skill_review"
        self.task_lifecycle_bound = False
        self.current_chat_id = 0
        self.pending_events: list = []
        self.emit_progress_fn = None
        self.event_queue = None  # no task queue: other review events stay on pending_events
        self.server_usage_bus = True  # its llm_usage rows reach the server bus (review_helpers)
        self.messages: list = []


async def _run_owner_skill_action(request: Request, skill_name: str, action: str, body: dict) -> dict:
    from ouroboros.config import get_skills_repo_path
    from ouroboros.skill_lifecycle_actions import run_skill_action

    from ouroboros.skill_lifecycle_queue import answer_or_job

    ctx = _ApiReviewCtx(_request_drive_root(request), _request_repo_dir(request))
    ctx.task_id = ""  # A UI lifecycle action is not a managed task.
    ctx._skill_owner_client_host = str(getattr(getattr(request, "client", None), "host", "") or "")

    def work(handle):  # one job, one progress target: the request's own handle
        return run_skill_action(
            ctx, skill_name, action, expected_content_hash=str(body.get("expected_content_hash") or ""),
            items=_grant_items_from_body(body) if action == "grant" else None,
            payload_root=str(body.get("payload_root") or ""), repo_path=get_skills_repo_path(),
            _owner_actor="owner_ui", _progress=handle,
            _enable_after_grant=action == "grant" and body.get("enable_after_grant") is True,
            settings_digest=str(body.get("settings_digest") or ""),
            confirm_other_servers=body.get("confirm_other_servers") is True)

    def after(payload):
        if not payload.get("error"):
            _broadcast_extension_lifecycle(request, skill_name, payload.get("extension_action") or action,
                                           payload.get("extension_reason"))

    # Preserve the upstream success-only broadcast, even when the request has answered pending.
    preferences = {value.strip().lower() for value in getattr(request, "headers", {}).get("prefer", "").split(",")}
    return await answer_or_job(work, log_label=f"skill {action} lifecycle operation", after=after,
                               allow_pending="respond-async" in preferences)


async def api_skill_review(request: Request) -> JSONResponse:
    """Queue the skill review from the UI without blocking the event loop. No body (or ``{}``) is a
    new review of the current bytes. ``SkillReviewRequest`` (``review_reference`` + ``continue_seats``)
    continues stopped seats of that exact Skills-page review on its own recorded bytes
    (``skill_review.continue_skill_review``); any other body is refused before a job or a send."""
    import json

    from ouroboros.review_continuation import ContinuationRefused, parse_selections

    skill_name = str(request.path_params.get("skill") or "").strip()
    if not skill_name:
        return json_error("missing skill name", 400)
    try:
        raw = await request.body()
        body = json.loads(raw) if raw.strip() else {}
    except ValueError:
        body = None
    if not isinstance(body, dict) or set(body) - {"review_reference", "continue_seats"}:
        return json_error("request body must be {} or {review_reference, continue_seats}", 400)
    try:
        selections = parse_selections(body["continue_seats"]) if body else None
        if body and not isinstance(body.get("review_reference"), dict):
            raise ContinuationRefused("invalid_reference", "review_reference names the review whose seats continue")
    except (KeyError, ContinuationRefused) as exc:  # nothing decided: no job, no review, no send
        return json_error(str(exc) if isinstance(exc, ContinuationRefused) else "review_reference needs continue_seats", 400)

    drive_root = _request_drive_root(request)
    repo_dir = _request_repo_dir(request)
    ctx = _ApiReviewCtx(drive_root, repo_dir)
    from ouroboros.skill_review_runner import run_skill_review_lifecycle
    from ouroboros.skill_review import continue_skill_review, review_skill as _review_skill_impl

    review_impl = _review_skill_impl
    if selections:
        def review_impl(review_ctx, name):
            return continue_skill_review(review_ctx, name, reference=body["review_reference"],
                                         continue_seats=body["continue_seats"])
    payload = await run_skill_review_lifecycle(
        ctx,
        skill_name,
        source="skills",
        review_impl=review_impl,
        requested_reference=body["review_reference"] if selections else None,
    )
    return JSONResponse(payload, status_code=409 if payload.get("code") == "skill_review_busy" else 200)


async def api_owner_skill_attest_review(request: Request) -> JSONResponse:
    """Owner-requested, preflight-floored attestation through the common lifecycle."""
    skill_name = str(request.path_params.get("skill") or "").strip()
    if not skill_name:
        return json_error("missing skill name", 400)
    body = await request_json_or(request, {})
    if not isinstance(body, dict):
        return json_error("request body must be a JSON object", 400)
    payload = await _run_owner_skill_action(request, skill_name, "attest", body)
    if payload.get("pending"):
        payload = {"skill": skill_name, "status": "pending", **payload}
    return JSONResponse(payload, status_code=200 if payload.get("ok") else int(payload.get("status_code") or 409))


async def api_skill_lifecycle_queue(_request: Request) -> JSONResponse:
    """GET /api/skills/lifecycle-queue — recent mutating skill operations.

    The queue snapshot only: polled every second while a lifecycle action is
    pending, so it heals nothing (the review-job owners do)."""
    return JSONResponse(queue_snapshot())


async def api_skill_review_history_detail(request: Request) -> JSONResponse:
    """GET /api/skills/{skill}/review-history/{job_id} — lazy Chat-card detail.

    Serves the server-rendered normalized review block for the exact terminal
    record a ``skill_review`` chat row references, so the compact reference
    row can expand without republishing review bodies into ``chat.jsonl``.
    """
    skill_name = str(request.path_params.get("skill") or "").strip()
    job_id = str(request.path_params.get("job_id") or "").strip()
    if not skill_name or not job_id:
        return json_error("missing skill or job id", 400)
    if _sanitize_skill_name(skill_name) != skill_name:
        return json_error("unknown skill", 404)
    try:
        payload = await asyncio.to_thread(
            _skill_review_history_detail_sync,
            _request_drive_root(request), skill_name, job_id,
        )
    except Exception as exc:
        return json_exception(exc)
    if payload.get("error"):
        return json_error(
            str(payload["error"]), int(payload.get("status_code") or 500),
        )
    return JSONResponse(payload)


async def api_skill_grants(request: Request) -> JSONResponse:
    """Grant only current manifest items through the shared lifecycle owner."""
    skill_name = str(request.path_params.get("skill") or "").strip()
    if not skill_name:
        return json_error("missing skill name", 400)
    body = await request_json_or(request, {})
    if not isinstance(body, dict):
        return json_error("request body must be a JSON object", 400)
    if "enable_after_grant" in body and not isinstance(body["enable_after_grant"], bool):
        return json_error("'enable_after_grant' must be a boolean", 400)
    payload = await _run_owner_skill_action(request, skill_name, "grant", body)
    return JSONResponse(payload, status_code=int(payload.get("status_code") or 200))


async def api_skill_mcp_connect(request: Request) -> JSONResponse:
    """GET: the passive Connect tools preview. POST: its one confirm through the shared skill action owner."""
    from ouroboros.gateway.schema import validate_ingress
    from ouroboros.gateway.skill_mcp_contracts import SkillMcpConnectRequest
    from ouroboros.skill_lifecycle_actions import preview_connect_mcp

    skill_name = str(request.path_params.get("skill") or "").strip()
    if not skill_name:  # the route's own typed refusal (its published 400 body), before any lane or job
        return JSONResponse({"ok": False, "saved": False, "code": "missing_skill", "error": "missing skill name"},
                            status_code=400)
    if request.method == "GET":
        ctx = _ApiReviewCtx(_request_drive_root(request), _request_repo_dir(request))
        payload = await asyncio.to_thread(preview_connect_mcp, ctx, skill_name, _owner_actor="owner_ui")
        return JSONResponse(payload, status_code=int(payload.pop("status_code", 0) or 200),
                            headers={"Cache-Control": "no-store"})
    body = await request_json_or(request, None)
    if errors := validate_ingress(body, SkillMcpConnectRequest):
        return JSONResponse({"ok": False, "saved": False, "code": "bad_request", "error": errors[0]}, status_code=400)
    payload = await _run_owner_skill_action(request, skill_name, "connect_mcp", body)
    if payload.get("error") and "saved" not in payload:
        payload["saved"] = False  # early lifecycle refusals precede the settings writer
    return JSONResponse(payload, status_code=int(payload.pop("status_code", 0) or 200))


async def api_skill_reconcile(request: Request) -> JSONResponse:
    """Re-run the load gate, including after grants from older frozen launchers."""
    from ouroboros.config import get_skills_repo_path, load_settings
    from ouroboros import extension_loader

    skill_name = str(request.path_params.get("skill") or "").strip()
    if not skill_name:
        return json_error("missing skill name", 400)

    drive_root = _request_drive_root(request)
    state = await asyncio.to_thread(
        extension_loader.reconcile_extension,
        skill_name, drive_root, load_settings,
        repo_path=get_skills_repo_path(), retry_load_error=True,
    )
    _broadcast_extension_lifecycle(
        request, skill_name, state.get("action"), state.get("reason"),
    )
    return JSONResponse(extension_reconcile_receipt(skill_name, state))


def skill_setup_routes() -> list:
    """One installed skill's setup after its review: access grants, its declared tools' connection, its live state."""
    from starlette.routing import Route

    return [Route("/api/skills/{skill}/grants", endpoint=api_skill_grants, methods=["POST"]),
            Route("/api/skills/{skill}/mcp-connect", endpoint=api_skill_mcp_connect, methods=["GET", "POST"]),
            Route("/api/skills/{skill}/reconcile", endpoint=api_skill_reconcile, methods=["POST"])]


async def api_skill_delete(request: Request) -> JSONResponse:
    """Delete an explicitly selected local payload through its existing owner."""
    skill_name = _sanitize_skill_name(str(request.path_params.get("skill") or "").strip())
    if not skill_name or skill_name == "_unnamed":
        return json_error("missing skill name", 400)
    body = await request_json_or(request, {})
    if not isinstance(body, dict):
        return json_error("request body must be a JSON object", 400)
    payload = await _run_owner_skill_action(request, skill_name, "delete", body)
    return JSONResponse(payload, status_code=int(payload.get("status_code") or 200))


__all__ = [
    "api_extensions_index",
    "api_extension_manifest",
    "api_extension_module",
    "api_extension_settings_section",
    "api_extension_dispatch",
    "api_skill_daemons",
    "api_skill_delete",
    "api_skill_toggle",
    "api_skill_review",
    "api_skill_grants",
    "api_skill_reconcile",
    "skill_setup_routes",
]
