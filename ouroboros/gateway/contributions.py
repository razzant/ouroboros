"""Live contribution discovery and revision-bound host assets; passive HTTP reads.

The transport-free TypedDicts are re-exported by gateway.contracts. Extension
rows come from one locked registry snapshot; instruction rows use the installed
catalog's enabled/review gate. A live name whose installed release stopped being
an extension keeps its superseded rows out of the view until the server queue
reconciles them away. No GET loads code, reconciles, writes or fetches.
"""
from __future__ import annotations

import asyncio
import copy
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, TypedDict

from ouroboros.gateway.work_contracts import ChatModelRoute

if TYPE_CHECKING:
    from starlette.requests import Request
    from starlette.responses import Response

try:
    from typing import NotRequired, Required
except ImportError:  # pragma: no cover
    from typing_extensions import NotRequired, Required


# Manifest contribution, projected from one live revision. Optional provider fields stay absent.
class UiContribution(TypedDict, total=False):
    key: Required[str]
    skill: Required[str]
    skill_label: Required[str]
    id: Required[str]
    placement: str
    provides: str
    label: Required[str]
    title: Required[str]
    icon: Required[str]
    icon_spec: Dict[str, str]
    order: Required[int]
    action: Dict[str, Any]
    source: Dict[str, Any]
    runtime: str
    route_url: str
    destination: str
    scope: str
    wakes: List[str]
    settings: str
    read_only: str
    tools: List[Dict[str, Any]]
    languages: List[str]
    formats: List[str]
    install_size: str
    max_bytes: int
    max_seconds: int
    render: Required[Dict[str, str]]
    revision: Required[str]


# GET /api/ui/contributions (no-store). A missing chosen engine remains selected.
class UiContributionsResponse(TypedDict):
    contributions: List[UiContribution]
    offers: Dict[str, List[Dict[str, Any]]]
    preferences: Dict[str, Any]
    voice: Dict[str, Dict[str, Any]]  # kind -> {key, available, reason}; never falls back
    icons: List[str]
    problems: Dict[str, List[str]]


def _uninstalled_builtin_offers(installed: set) -> List[Dict[str, Any]]:
    """Dictation engines of built-ins this install has not installed (the bundled ``skills/`` folder, this host only):
    the chooser sends the owner to Browse, where the built-in source installs them; nothing here installs. Under an
    execution domain only a built-in its policy trusts is offered: no other one's code would run."""
    from ouroboros.deployment_extensions import trusted
    from ouroboros.deployment_policy import trusted_extensions
    from ouroboros.extension_ui_validation import validate_contributions
    from ouroboros.skill_builtin import applies_here, bundled_skills_dir
    from ouroboros.skill_identity import _parse_manifest

    root, rows, checked = bundled_skills_dir(), [], trusted_extensions() is not None
    for folder in sorted(root.iterdir()) if root.is_dir() else []:
        if not folder.is_dir() or folder.name.startswith(".") or folder.name in installed or not applies_here(folder):
            continue
        if checked and trusted(folder.name) is None:
            continue
        manifest = _parse_manifest(folder)
        if manifest is None:
            continue
        clean, _warnings = validate_contributions(manifest)
        rows.extend({"skill": folder.name, "skill_label": manifest.name, "id": item["id"], "label": item["label"],
                     "title": item["title"], "destination": item["destination"],
                     "install_size": item.get("install_size", ""), "enabled": False, "installed": False}
                    for item in clean if item.get("provides") == "stt")
    return rows


def contribution_catalog(drive_root, repo_path=None, *, skills=None, live=None, activation_revision=()) -> dict:
    """Reuse a prefetched view of the same journal revision (implicitly before the first activation)."""
    from ouroboros.skill_install_record import read_skill_activation_projection

    def capture(revision):
        reuse = revision == activation_revision
        return _contribution_catalog(drive_root, repo_path, skills=skills if reuse else None, live=live if reuse else None)

    return read_skill_activation_projection(drive_root, capture)


def _contribution_catalog(drive_root, repo_path, *, skills, live) -> dict:
    from ouroboros.deployment_extensions import trust_gap
    from ouroboros.extension_contributions import project_contributions
    from ouroboros.extension_registry_state import live_contribution_problems, live_contribution_projection
    from ouroboros.extension_ui_validation import CONTRIBUTION_ICONS, validate_contributions
    from ouroboros.gateway.ui_preferences import DEFAULT_UI_PREFERENCES, _stored_preferences
    from ouroboros.skill_install_record import activation_blocks_setup
    from ouroboros.skill_loader import discover_skills, skill_conflict_status

    if skills is None:
        skills = discover_skills(drive_root, repo_path=repo_path)
    rows = live_contribution_projection() if live is None else list(live.get("contributions", []))
    checked = {row["skill"] for row in rows}
    held = {name for name in checked if activation_blocks_setup(drive_root, name)}
    # A replacement whose activation settled before the server queue picked it up leaves the
    # superseded bundle live here. Once the installed release of a live name stopped being an
    # extension, hold its rows back: the replacement's own rows join below from the installed
    # manifest, and one skill never shows two publications as if both were current.
    installed = {skill.name: skill for skill in skills
                 if not skill.load_error and not skill.identity_collision}
    superseded = {name for name in checked - held
                  if name in installed and not installed[name].manifest.is_extension()}
    rows = [row for row in rows if row["skill"] not in held and row["skill"] not in superseded]
    live_names = checked - held - superseded
    problems, offers = live_contribution_problems(), []
    for skill in skills:
        if skill.load_error or skill.identity_collision:
            continue
        clean, warnings = validate_contributions(skill.manifest)
        if skill.name in held or (clean and skill.name not in checked and activation_blocks_setup(drive_root, skill.name)):
            continue
        if warnings:
            problems[skill.name] = list(dict.fromkeys(problems.get(skill.name, []) + warnings))
        if (skill.manifest.is_instruction() and skill.enabled
                and skill.review.gate_for(skill.content_hash)["executable_review"]
                and not skill_conflict_status(skill, skills, drive_root=drive_root)):
            rows.extend(project_contributions(skill.name, clean, skill.content_hash, skill.manifest.name))
            live_names.add(skill.name)
        if skill.source == "native" and skill.name not in live_names and not (
                skill.manifest.is_extension() and trust_gap(skill.name, skill.skill_dir, skill.content_hash)):
            offers.extend({"skill": skill.name, "skill_label": skill.manifest.name, "id": item["id"],
                           "label": item["label"], "title": item["title"], "destination": item["destination"],
                           "install_size": item.get("install_size", ""), "enabled": False, "installed": True}
                          for item in clean if item.get("provides") == "stt")
    offers.extend(_uninstalled_builtin_offers({skill.name for skill in skills}))
    try:
        prefs = _stored_preferences(drive_root / "state" / "ui_preferences.json")
    except ValueError:  # a stored value this release refuses (a hand edit, a newer release's) never fails the Skills page
        prefs = copy.deepcopy(DEFAULT_UI_PREFERENCES)
    voice = {}
    for kind in ("stt", "tts"):
        key = prefs["voice"][kind]
        available = any(row["key"] == key and row.get("provides") == kind for row in rows)
        voice[kind] = {"key": key, "available": available,
                       "reason": "" if available else ("provider_unavailable" if key else "not_selected")}
    return {"contributions": sorted(rows, key=lambda row: (row["order"], row["key"])),
            "offers": {"stt": offers}, "preferences": {key: prefs[key] for key in ("voice", "contributions")},
            "voice": voice, "icons": list(CONTRIBUTION_ICONS), "problems": problems}


async def api_ui_contributions(request: Request) -> Response:
    from starlette.responses import JSONResponse
    from ouroboros.config import get_skills_repo_path
    from ouroboros.gateway._helpers import request_drive_root
    from ouroboros.skill_install_record import SkillActivationObservationError

    try:
        payload = await asyncio.to_thread(contribution_catalog, request_drive_root(request), get_skills_repo_path())
    except SkillActivationObservationError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503, headers={"Cache-Control": "no-store"})
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


async def api_extension_host_asset(request: Request) -> Response:
    from pathlib import PurePosixPath
    from starlette.responses import Response
    from ouroboros.extension_contributions import HOST_ASSET_TYPES
    from ouroboros.extension_registry_state import live_host_asset

    params = request.path_params
    path = str(params.get("path") or "")
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    media_type = HOST_ASSET_TYPES.get(PurePosixPath(path).suffix)
    if PurePosixPath(path).suffix.lower() == ".svg":
        headers["Content-Security-Policy"] = "default-src 'none'; style-src 'unsafe-inline'; sandbox"
    if (not path.startswith("ui/") or not media_type or "\\" in path or "\0" in path
            or any(part in {"", ".", ".."} or part.startswith(".") for part in path.split("/"))):
        return Response(status_code=404, headers=headers)
    content = live_host_asset(str(params["skill"]), str(params["revision"]), path)
    if content is None:
        return Response(status_code=404, headers=headers)
    return Response(content, media_type=media_type, headers=headers)


class UiPreferencesResponse(TypedDict):
    ok: NotRequired[bool]
    unreadable: NotRequired[bool]  # GET: true when a saved file exists but cannot be read; every value is then the default, none the owner's choice
    voice: dict[str, str]  # stt, tts and tts_voice come from the stored preference.
    contributions: dict[str, list[str]]  # The hidden and order lists contain contribution ids.
    widget_order: list[str]
    widget_start_mode: dict[str, Literal["auto", "manual", "retain"]]  # owner per-card launch-policy override, keyed "<skill>:<tab_id>"
    widget_size: dict[str, dict[str, int]]  # owner Widgets card size: {w: columns spanned, 12 = full, 0 = author's; h: content px, 0 = natural}
    nested_subagents_expanded: bool
    sidebar_width: int  # px; 0 = CSS default (resizable side sections, v6.33.0)
    project_panel_width: int  # px; 0 = CSS default
    project_seen_revision: dict[str, int]  # monotonic paint ACK per active Project
    main_seen_revision: Optional[int]  # Main's monotonic paint ACK; null until a client first sets it
    read_ahead_revisions: dict[str, list[list[int]]]  # per chat id: revisions read in full in another room (host-owned)
    welcome: dict[str, str]  # install-wide empty-Main UI copy: mode default|hidden|custom and plain text
    model_recents: list[ChatModelRoute]  # server-written on owner model actions, newest first, at most four distinct routes
    model_pins: list[ChatModelRoute]  # owner-pinned routes in pin order, at most 24 distinct; POST changes them by model_pins.pin/unpin only

