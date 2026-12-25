"""Ouroboros's own hands on the skill sources: the same operations the Skills page uses.

``skill_sources`` reads the source list (and, on the owner's instruction or in Cyber Pro, adds,
re-trusts or removes a source). ``skill_search`` finds catalog ids in the connected sources (ClawHub
joins a text search; named alone, it lists its most downloaded skills). ``skill_install`` installs one by catalog id, never by URL: from a trusted source
the skill gets the keys it asks for (under the owner's auto-grant setting) and turns on when ready; from
a review source the configured review checks it (in Cyber Pro Ouroboros may record its own check instead).
``skill_update`` applies one update choice. Skipping without a check stays the owner's act.
"""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any, Dict, List

from ouroboros.reviewer_slot_config import PanelCompositionError
from ouroboros.skill_candidate import CANDIDATE_SCHEMA
from ouroboros.skill_review import CANDIDATE_REVIEW_REFERENCE_SCHEMA
from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result
from ouroboros.utils import truncate_review_artifact

_OWNER_SOURCE = {
    "type": "object",
    "description": (
        "The owner's instruction this change carries out: {kind:'chat',ref:{chat_id,client_message_id,ts,"
        "text_sha256}}; {kind:'quiz',task_id,quiz_id}; or {kind:'mailbox',task_id,msg_id}. Not needed in Cyber Pro."
    ),
}
_MAX_RESULTS = 40
_MAX_LIMIT = 100
_COLD_CACHE_WAIT_SEC = 15.0


def _dump(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=1)


def _drive(ctx: ToolContext) -> pathlib.Path:
    from ouroboros.tool_access import canonical_data_root

    return canonical_data_root(ctx)


def _cyber() -> bool:
    from ouroboros.config import get_runtime_mode
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency

    return mode_has_unrestricted_agency(get_runtime_mode())


def _is_cyber(ctx: Any = None) -> bool:
    """Effective Cyber Pro check respecting per-task ``runtime_mode_cap`` (e.g. Consciousness Act = light)."""
    if not _cyber():
        return False
    meta = getattr(ctx, "task_metadata", None)
    if not isinstance(meta, dict) or not meta.get("runtime_mode_cap"):
        return True
    from ouroboros.consciousness_authority import effective_runtime_mode
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency

    return mode_has_unrestricted_agency(effective_runtime_mode("cyber_pro", meta))


def _owner_instruction_error(ctx: ToolContext, owner_source: Any) -> str:
    if _is_cyber(ctx):
        return ""
    from ouroboros.owner_source import resolve_owner_source

    if resolve_owner_source(ctx, owner_source):
        return ""
    return ("this change needs the owner's instruction: pass owner_source pointing at the owner's message, "
            "answered quiz or mailbox entry in this task")


def _handle_skill_sources(ctx: ToolContext, action: str = "list", url: str = "", path: str = "", name: str = "",
                          trust: str = "", source_id: str = "", owner_source: Any = None, revision: str = "",
                          subfolder: str = "", **_kw: Any) -> str:
    from ouroboros.config import load_settings
    from ouroboros.skill_source_catalog import probe_source, snapshot_for
    from ouroboros.skill_sources import (
        LOCAL_ID,
        SkillSourceError,
        change_sources,
        load_sources,
        source_suggestions,
        sources_problem,
        unusable_sources,
        with_added_source,
        with_changed_source,
    )

    drive = _drive(ctx)
    if action not in {"list", "add", "trust", "remove"}:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
            text="⚠️ SKILL_SOURCES_ERROR: action is list, add, trust or remove."))
    if action != "list":
        problem = _owner_instruction_error(ctx, owner_source)
        if problem:
            return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ERROR",
                text=f"⚠️ SKILL_SOURCES_REFUSED: {problem}."))
        try:
            if action == "add":
                location = {"url": url, "path": path, "revision": revision, "subfolder": subfolder}
                probe = probe_source(drive, **location)
                if probe.get("error"):
                    return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ERROR",
                        text=f"⚠️ SKILL_SOURCES_ERROR: {probe['error']}"))
                change_sources(lambda rows: with_added_source(
                    rows, kind=str(probe["kind"]), **location, name=name or str(probe.get("suggested_name") or "source"),
                    trust=trust or "review")[0])
            elif action == "trust":
                change_sources(lambda rows: with_changed_source(rows, source_id, trust=trust, confirmed=True),
                               folder_edits=("trust", "confirmed") if source_id == LOCAL_ID else ())
            else:
                change_sources(remove=source_id)
        except SkillSourceError as exc:
            return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ERROR",
                text=f"⚠️ SKILL_SOURCES_ERROR: {exc}"))
    out: List[Dict[str, Any]] = []
    settings = load_settings()
    rows = load_sources(settings)
    for row in rows:
        _snapshot, status = snapshot_for(drive, row)
        out.append({**row, **status})
    suggested = [item for item in source_suggestions(settings, rows) if not item["connected"]]
    unusable = unusable_sources(settings)
    return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=_dump({
        "sources": out, **({"problem": sources_problem(unusable), "unusable": unusable} if unusable else {}), **({"suggestions": suggested} if suggested else {}),
        "note": "trusted installs without review; review reviews each skill. A trust change never rewrites an "
                "existing install. A suggestion is the build's offer, not a connected source."})))


def _compact(item: Dict[str, Any], drive: pathlib.Path) -> Dict[str, Any]:
    # The names people see it by (its card's title, its widget's, the others it is known by) come whole; actions
    # take the id.
    keep = ("id", "name", "title", "widget_title", "search_names", "source_name", "source_key", "registry_slug",
            "trust", "official", "recommended", "category", "version", "withdrawn", "installed", "needs_keys",
            "type", "pitch", "connects", "registry_stats")
    out = {key: item.get(key) for key in keep if item.get(key) not in (None, "", [], False)}
    out["description"] = truncate_review_artifact(str(item.get("description") or ""), 240)
    when = str(item.get("when_to_use") or "").strip()
    if when:
        out["when_to_use"] = truncate_review_artifact(when, 240)
    out.update(digest=item.get("digest", ""), needs_keys=list(item.get("needs_keys") or []),
               permissions=list(item.get("permissions") or []), type=item.get("type", ""))
    if (item.get("installed") or {}).get("state") == "installed":
        from ouroboros.config import get_skills_repo_path
        from ouroboros.skill_loader import find_skill

        loaded = find_skill(drive, item["name"], repo_path=get_skills_repo_path())
        if loaded is not None:
            out["local_digest"] = loaded.content_hash
    return out


def _warm_cold_sources(drive: pathlib.Path, rows: List[Dict[str, Any]], source: str, *, network_ok: bool) -> None:
    """Wait up to one shared wall-clock deadline across unique never-read git/hub view caches
    without cancelling any background fetch on timeout."""
    if not network_ok:
        return
    from ouroboros.skill_source_catalog import _stale, read_snapshot, refresh_source
    from ouroboros.skill_source_git import read_meta, refresh_in_background, view_cache_dir, wait_for_refresh

    waiting: List[Dict[str, Any]] = []
    seen_views: set[str] = set()
    for row in rows:
        if row["kind"] not in {"hub", "git"} or (source and row["id"] != source):
            continue
        view_key = str(view_cache_dir(drive, row))
        if view_key in seen_views or read_snapshot(drive, row) is not None:
            continue
        meta = read_meta(drive, row)
        if meta.get("error") and not _stale(meta):
            continue
        seen_views.add(view_key)
        refresh_in_background(drive, row, refresh_source)
        waiting.append(row)
    deadline = time.monotonic() + _COLD_CACHE_WAIT_SEC
    for row in waiting:
        wait_for_refresh(drive, row, timeout=max(0.0, deadline - time.monotonic()))


def _inspect_catalog_item(ctx: ToolContext, drive: pathlib.Path, rows: List[Dict[str, Any]],
                          item_id: str, *, network_ok: bool) -> str:
    """Preview one catalog entry (``SKILL.md``, permissions, keys, secret fields, sign-ins)."""
    from ouroboros.marketplace.clawhub import ClawHubAuthorNeeded
    from ouroboros.skill_source_catalog import catalog_view, item_detail
    from ouroboros.skill_source_search import typed_zero_hit_recovery

    target_id = item_id
    if "/" in target_id:
        source_id = target_id.partition("/")[0]
        _warm_cold_sources(drive, rows, source_id, network_ok=network_ok)
    else:
        _warm_cold_sources(drive, rows, "", network_ok=network_ok)
        view = catalog_view(drive, rows=rows, refresh=False, network_allowed=network_ok)
        matches = [it["id"] for it in view["items"] if it.get("name") == target_id]
        if len(matches) > 1:
            return _publish_tool_result(ctx, ToolResult(
                status="error", code="TOOL_ARG_ERROR",
                text=f"⚠️ TOOL_ARG_ERROR: ambiguous catalog id {target_id!r} exists in multiple sources: "
                     f"{', '.join(matches)}. Pass the full <source>/<name> id."))
        if not matches:
            recovery = typed_zero_hit_recovery(target_id, view["sources"], network_allowed=network_ok)
            return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=_dump({
                "found": False, "id": target_id, "message": f"No connected local source has an entry named {target_id!r}.",
                **recovery,
            })))
        target_id = matches[0]
    try:
        detail = item_detail(drive, target_id, rows=rows, network_allowed=network_ok)
    except PermissionError as exc:
        return _publish_tool_result(ctx, ToolResult(
            status="blocked", code="RESOURCE_CONSTRAINT_BLOCKED", text=f"⚠️ RESOURCE_CONSTRAINT_BLOCKED: {exc}"))
    except ClawHubAuthorNeeded as exc:
        return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=_dump({
            "found": False, "id": target_id, "message": str(exc), "choices": exc.choices})))
    except LookupError as exc:
        view = catalog_view(drive, rows=rows, refresh=False, network_allowed=network_ok)
        recovery = typed_zero_hit_recovery(target_id, view["sources"], network_allowed=network_ok)
        return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=_dump({
            "found": False, "id": target_id, "message": str(exc), **recovery,
        })))
    except Exception as exc:
        return _publish_tool_result(ctx, ToolResult(
            status="error", code="TOOL_ERROR", text=f"Error reading catalog entry {target_id!r}: {exc}"))
    item = detail.get("item") or {}
    if (item.get("installed") or {}).get("state") == "installed" and item.get("name"):
        from ouroboros.config import get_skills_repo_path
        from ouroboros.skill_loader import find_skill

        loaded = find_skill(drive, item["name"], repo_path=get_skills_repo_path())
        if loaded is not None:
            detail["local_digest"] = loaded.content_hash
    detail["found"] = True
    detail["preview_note"] = (
        "Documentation and manifest preview for fit/proposal decisions (not a full code audit of executable files)."
    )
    return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=_dump(detail)))


def _handle_skill_search(ctx: ToolContext, query: str = "", source: str = "", category: str = "",
                         id: str = "", offset: Any = 0, limit: Any = _MAX_RESULTS, **_kw: Any) -> str:
    from ouroboros.skill_source_catalog import catalog_view, registry_browse, registry_items
    from ouroboros.skill_source_search import merge_ranked_items, name_rank, rank_items, typed_zero_hit_recovery
    from ouroboros.skill_sources import load_sources
    from ouroboros.tools.registry_guards import _resource_allowed

    offset = 0 if offset is None else offset
    limit = _MAX_RESULTS if limit is None else limit
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
            text="⚠️ TOOL_ARG_ERROR: offset must be a nonnegative integer."))
    if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= _MAX_LIMIT):
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
            text=f"⚠️ TOOL_ARG_ERROR: limit must be an integer between 1 and {_MAX_LIMIT}."))
    drive = _drive(ctx)
    rows = load_sources()
    network_ok = _resource_allowed(ctx, "network")
    if item_id := str(id or "").strip():
        return _inspect_catalog_item(ctx, drive, rows, item_id, network_ok=network_ok)

    _warm_cold_sources(drive, rows, source, network_ok=network_ok)
    view = catalog_view(drive, rows=rows, refresh=network_ok, network_allowed=network_ok)
    words = [word for word in str(query or "").lower().split() if word]
    scoped_local = [item for item in view["items"]
                    if (not source or item["source_id"] == source)
                    and (not category or category in item.get("category", []))]
    local_items, local_mode = rank_items(scoped_local, query, allow_partial=True)
    notes = [f"{s['name']}: {s.get('error') or s.get('state')}" for s in view["sources"]
             if (not source or s["id"] == source) and s.get("state") not in {"ready", "search"}]
    if not network_ok:
        notes.append("Network is disabled (allowed_resources.network=false): searched local cached snapshots only.")
    reg_items: List[Dict[str, Any]] = []
    if words and network_ok:
        for row in rows:
            if row["kind"] == "registry" and (not source or row["id"] == source):
                try:
                    reg_items.extend(registry_items(row, " ".join(words), enrich=False))
                except Exception as exc:
                    notes.append(f"{row['name']}: {exc}")
    listing: Dict[str, str] = {}
    registry = next((row for row in rows if row["kind"] == "registry" and row["id"] == source), None)
    if registry is not None and not words:
        if category:
            notes.append(f"{registry['name']}: its skills have no categories here; search it with words instead.")
        elif not network_ok:
            notes.append(f"{registry['name']}: cannot browse registry while network is disabled.")
        else:
            try:
                reg_items.extend(registry_browse(registry)["items"])
                listing = {"listing": f"{registry['name']}'s most downloaded skills, first page; "
                                      "query words search all of it."}
            except Exception as exc:
                notes.append(f"{registry['name']}: {exc}")
    if registry is not None:  # a registry named alone keeps its own relevance and page order
        items, match_mode = reg_items, "all"
    elif reg_items and local_items:
        items, match_mode = merge_ranked_items(local_items, reg_items, str(query or ""))
    elif reg_items:
        items = sorted(reg_items, key=lambda item: name_rank(item, str(query or "")))
        match_mode = "all"
    else:
        items, match_mode = local_items, local_mode
    page = items[offset:offset + limit]
    next_offset = offset + len(page) if offset + len(page) < len(items) else None
    payload: Dict[str, Any] = {
        "count": len(items), "offset": offset, "limit": limit, "next_offset": next_offset,
        **listing,
        **({"match_mode": match_mode} if match_mode in {"partial", "mixed"} and items else {}),
        "items": [_compact(item, drive) for item in page],
        "omitted": max(0, len(items) - (offset + len(page))),
        "notes": notes, "categories": view["categories"],
        "hint": "Inspect a candidate with skill_search(id=...), its id as listed, before proposing or installing; "
                "install with skill_install(id, reason).",
    }
    if not items:
        scoped_sources = [s for s in view["sources"] if not source or s["id"] == source]
        payload.update(typed_zero_hit_recovery(query, scoped_sources, network_allowed=network_ok))
    return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=_dump(payload)))


def _install_receipt_details(drive: pathlib.Path, name: str, *, needs_review: bool) -> Dict[str, Any]:
    """Attach manifest address, registered tools, declared setup fields, and readiness facts after install."""
    if not name:
        return {}
    try:
        from ouroboros.config import get_skills_repo_path
        from ouroboros.skill_catalogue import skill_status
        from ouroboros.skill_loader import find_skill, summarize_skills
        from ouroboros.skill_source_search import manifest_setup_facts

        loaded = find_skill(drive, name, repo_path=get_skills_repo_path())
        if loaded is None:
            return {}
        out: Dict[str, Any] = {}
        manifest_file = "SKILL.md" if (loaded.skill_dir / "SKILL.md").is_file() else (
            "skill.json" if (loaded.skill_dir / "skill.json").is_file() else ""
        )
        if loaded.location and manifest_file:
            out["manifest_read"] = {
                "tool": "read_file",
                "arguments": {"root": "skill_payload", "bucket": loaded.location,
                              "skill_name": loaded.name, "path": manifest_file},
            }
        secret_ids, sign_ins = manifest_setup_facts(getattr(loaded, "manifest", None))
        if secret_ids:
            out["secret_fields"] = secret_ids
        if sign_ins:
            out["sign_ins"] = sign_ins
        if needs_review:
            out["ready"] = False
            out["review_pending"] = True
            return out
        summary = summarize_skills(drive, [loaded])
        rows = summary.get("skills") or []
        if not rows:
            return out
        row = rows[0]
        status = skill_status(row)
        out["ready"] = bool(status["ready"])
        tool_names = [str(t.get("name") or "") for t in (row.get("tool_surfaces") or []) if isinstance(t, dict) and t.get("name")]
        if not tool_names and row.get("runnable_via_skill_exec"):
            tool_names = ["skill_exec"]
        if tool_names:
            out["tools"] = tool_names
        if status["reasons"]:
            out["not_ready_reasons"] = list(status["reasons"])
        missing_keys = ((row.get("readiness") or {}).get("grant_status") or {}).get("missing_keys") or []
        if missing_keys:
            out["missing_keys"] = list(missing_keys)
        return out
    except Exception as exc:
        return {"receipt_error": f"{type(exc).__name__}: {exc}"}


def _handle_skill_install(ctx: ToolContext, id: str = "", reason: str = "", replace: bool = False,
                          owner_source: Any = None, check: str = "review", check_notes: str = "", reviewers: List[str] | None = None,
                          review_reason: str = "", **_kw: Any) -> str:
    from ouroboros.skill_source_install import SkillInstallError, install_item, run_in_lane, start_review

    item_id = str(id or "").strip()
    if "/" not in item_id or "://" in item_id or item_id.startswith(("git@", "/", "~")):
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
            text="⚠️ SKILL_INSTALL_ERROR: id is a catalog id as skill_search lists it, never a URL."))
    if not str(reason or "").strip():
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
            text="⚠️ SKILL_INSTALL_ERROR: reason is required: say why this work needs the skill."))
    if replace:
        problem = _owner_instruction_error(ctx, owner_source)
        if problem:
            return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ERROR",
                text=f"⚠️ SKILL_INSTALL_REFUSED: replacing another skill of the same name: {problem}."))
    drive = _drive(ctx)
    task_id = str(getattr(ctx, "task_id", "") or "")
    try:
        panel = _skill_panel(reviewers, review_reason, reason_field="review_reason") if check == "review" else None
    except PanelCompositionError as exc:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=str(exc)))
    except ValueError as exc:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ERROR",
            text=f"invalid review pool configuration blocks skill review: {exc}"))
    cyber_cap = {"cyber": False} if _cyber() and not _is_cyber(ctx) else {}
    try:
        result = run_in_lane(drive, "install", item_id, lambda: install_item(
            drive, item_id, replace=bool(replace), actor="ouroboros", reason=str(reason), task_id=task_id,
            turn_on_when_ready=True, check=check, check_notes=check_notes, **cyber_cap),
            message=f"Ouroboros installs {item_id}: {str(reason)[:160]}",
            chat_id=int(getattr(ctx, "current_chat_id", 0) or 0))
    except SkillInstallError as exc:
        if exc.code in {"bad_mode", "bad_check"}:
            return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
                text="⚠️ SKILL_INSTALL_REFUSED: " + _dump(exc.payload())))
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ERROR",
            text="⚠️ SKILL_INSTALL_REFUSED: " + _dump(exc.payload())))
    update = result.pop("pending_update", None)  # for the review of this landing, not for the answer
    if result.get("needs_review"):
        start_review(drive, result["name"], digest=result.get("digest", ""), panel=panel, chosen_by="ouroboros", ctx=ctx,
                     expected_update=update)
        result["next"] = ("The review runs asynchronously in the skill lifecycle lane; tools and grants activate only "
                          "after review leaves no blockers. list_skills(name=...) shows its state.")
    result.update(_install_receipt_details(drive, str(result.get("name") or ""), needs_review=bool(result.get("needs_review"))))
    acceptance = result.get("acceptance") or {}
    basis_text = {"trusted": "installs without review", "self_check": "Ouroboros self-check recorded"}
    result["message"] = (f"Installed {result.get('name')} from {result['source'].get('name')} "
                         f"({basis_text.get(result.get('basis'), 'reviewed before it runs')})"
                         f"; reason: {reason}. Keys granted: {', '.join(acceptance.get('granted_keys') or []) or 'none'}.")
    return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=_dump(result)))


def _handle_skill_update(ctx: ToolContext, name: str = "", mode: str = "", digest: str = "", local_digest: str = "",
                         check: str = "", check_notes: str = "", reviewers: List[str] | None = None, reason: str = "",
                         candidate: Any = None, review_reference: Any = None, author: str = "", **_kw: Any) -> str:
    from ouroboros.skill_source_install import SkillInstallError, run_in_lane, start_review, update_installed

    skill = str(name or "").strip()
    if mode == "activate" or candidate is not None or review_reference is not None:
        return _activate_reviewed(ctx, skill, mode, candidate, review_reference, digest=digest,
                                  local_digest=local_digest, reason=reason,
                                  mixed=bool(check or check_notes or reviewers is not None))
    check = check or "review"
    if not skill or mode not in {"replace", "keep", "merge"}:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
            text="⚠️ SKILL_UPDATE_ERROR: name and mode (replace, keep, merge or activate) are required."))
    drive = _drive(ctx)
    try:
        panel = _skill_panel(reviewers, reason) if check == "review" and mode != "keep" else None
    except PanelCompositionError as exc:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=str(exc)))
    except ValueError as exc:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ERROR",
            text=f"invalid review pool configuration blocks skill review: {exc}"))
    cyber_cap = {"cyber": False} if _cyber() and not _is_cyber(ctx) else {}
    try:
        result = run_in_lane(drive, "update", skill, lambda: update_installed(
            drive, skill, mode=mode, digest=str(digest or ""), local_digest=str(local_digest or ""),
            author=str(author or ""), actor="ouroboros",
            check=check, check_notes=check_notes, **cyber_cap,
            task_id=str(getattr(ctx, "task_id", "") or "")), message=f"Ouroboros updates {skill} ({mode})",
            chat_id=int(getattr(ctx, "current_chat_id", 0) or 0))
    except SkillInstallError as exc:
        if exc.code in {"bad_mode", "bad_check"}:
            return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
                text="⚠️ SKILL_UPDATE_REFUSED: " + _dump(exc.payload())))
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ERROR",
            text="⚠️ SKILL_UPDATE_REFUSED: " + _dump(exc.payload())))
    update = result.pop("pending_update", None)  # for the review of this landing, not for the answer
    if result.get("needs_review"):
        start_review(drive, skill, digest=result.get("digest", ""), panel=panel, chosen_by="ouroboros", ctx=ctx,
                     expected_update=update)
    return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=_dump(result)))


def _activate_reviewed(ctx: ToolContext, skill: str, mode: str, candidate: Any, review_reference: Any, *,
                       digest: Any, local_digest: Any, reason: Any, mixed: bool) -> str:
    """mode='activate': land the replacement its settled candidate review judged, at no new review
    (``skill_candidate_activation``); the installed copy stays until every check passes."""
    from ouroboros.skill_candidate_activation import activate_candidate
    from ouroboros.skill_source_install import SkillInstallError, run_in_lane

    if mode != "activate" or not skill or candidate is None or review_reference is None or mixed:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            "⚠️ SKILL_UPDATE_ERROR: activate takes name, candidate and the review_reference its candidate review "
            "returned (digest, local_digest and reason optional), never check, check_notes or reviewers; replace, "
            "keep and merge take neither candidate nor review_reference.")))
    drive = _drive(ctx)
    cyber = False if _cyber() and not _is_cyber(ctx) else None
    try:
        result = run_in_lane(drive, "update", skill, lambda: activate_candidate(
            ctx, drive, skill, candidate, review_reference, digest=str(digest or ""),
            local_digest=str(local_digest or ""), reason=str(reason or ""), cyber=cyber),
            message=f"Ouroboros activates the reviewed replacement of {skill}",
            chat_id=int(getattr(ctx, "current_chat_id", 0) or 0))
    except SkillInstallError as exc:
        status, code = ("blocked", "ACCESS_BLOCKED") if exc.code == "candidate_access" else ("error", "TOOL_ERROR")
        return _publish_tool_result(ctx, ToolResult(status=status, code=code,
            text="⚠️ SKILL_UPDATE_REFUSED: " + _dump(exc.payload())))
    return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=_dump(result)))


def _skill_panel(reviewers: Any, reason: str, *, reason_field: str = "reason") -> Any:
    from ouroboros.reviewer_slot_config import compose_review_panel
    if reviewers is not None and (not isinstance(reviewers, list) or any(not isinstance(row, str) for row in reviewers)):
        raise PanelCompositionError("REVIEW_PANEL_ARGUMENT: reviewers must be a list of enabled row ids or handles.")
    return compose_review_panel(reviewers or (), reason, surface="skill", reason_field=reason_field)


_CHECK_PROPERTIES = {
    "reviewers": {"type": "array", "items": {"type": "string"}, "description": "Enabled row ids/handles; omitted means the whole pool. Outside Cyber Pro name at least one ticked reviewer, with a reason when you name fewer than all. Unticked advisers are heard, not counted. Cyber Pro composes freely."},
    "check": {"type": "string", "enum": ["review", "self"], "description":
              "review (default): the configured reviewers check the exact release, and it runs when they leave no "
              "blockers; outside Cyber Pro this is the only check, and only the owner skips a review. self: Cyber Pro "
              "only, after you read the exact release and record why it may run; review findings stay evidence. "
              "A trusted source ignores this choice."},
    "check_notes": {"type": "string", "description": "self requires 1..2000 characters recording what you read and why."},
}

_SCHEMAS = {
    "skill_sources": {
        "description": (
            "List the skill sources this install reads, with each one's trust (trusted: installs without review; "
            "review: each skill is reviewed), read state and problems, plus repositories the build suggests (never "
            "connected until added). action add|trust|remove changes the list: only on the owner's instruction "
            "(owner_source), except in Cyber Pro."
        ),
        "properties": {
            "action": {"type": "string", "enum": ["list", "add", "trust", "remove"], "description": "Default list."},
            "url": {"type": "string", "description": "add: a git repository address (https, ssh or file)."},
            "revision": {"type": "string", "description": "add with url: a branch, tag or full commit id; default "
                                                          "follows the repository's default branch."},
            "subfolder": {"type": "string", "description": "add with url: the repository folder to read."},
            "path": {"type": "string", "description": "add: a folder on this computer."},
            "name": {"type": "string", "description": "add: the source's name."},
            "trust": {"type": "string", "enum": ["trusted", "review"]},
            "source_id": {"type": "string", "description": "trust/remove: the id as listed."},
            "owner_source": _OWNER_SOURCE,
        },
    },
    "skill_search": {
        "description": (
            "Check connected sources before authoring a tool, integration or skill. Ranked search across names, "
            "connects, when_to_use, pitch and descriptions (ClawHub joins text searches; source=clawhub lists "
            "popular skills), or id=... to preview SKILL.md, permissions, keys, secret_fields and "
            "sign-ins. skill_install, skill_update and skill_sources are callable via call_tool."
        ),
        "properties": {
            "query": {"type": "string", "description": "Ranked words (partial fallback on multi-word misses); empty lists local catalogs."},
            "id": {"type": "string", "description": "Preview one entry: its listed id or unique local name."},
            "source": {"type": "string", "description": "Optional source id."},
            "category": {"type": "string", "description": "Optional category id."},
            "offset": {"type": "integer", "description": "Pagination offset (default 0)."},
            "limit": {"type": "integer", "description": "Page size 1..100 (default 40)."},
        },
    },
    "skill_install": {
        "description": (
            "Install by catalog id from skill_search (never a URL). Preview with skill_search(id=...) first. "
            "Offer to the owner (chat or escalate) when crossing owner stakes (review source with paid review, "
            "keys/sign-ins, background/presence, unasked suggestion); install and report when asked or for a "
            "keyless trusted utility. Trusted activates under auto-grant; review runs async review (Cyber Pro: self-check)."
        ),
        "properties": {
            "id": {"type": "string", "description": "Catalog id as skill_search lists it."},
            "reason": {"type": "string", "description": "Why this work needs the skill."},
            "review_reason": {"type": "string", "description": "Why these reviewers when you name fewer than the whole pool; required then outside Cyber Pro."},
            "replace": {"type": "boolean", "description": "Replace another skill of the same name (owner's instruction)."},
            "owner_source": _OWNER_SOURCE,
            **_CHECK_PROPERTIES,
        },
        "required": ["id", "reason"],
    },
    "skill_update": {
        "description": (
            "Update one installed skill. For skill_search releases: replace local edits (keeps .previous), keep to skip, "
            "or merge into local changes. Pin digest and local_digest to detect changes. Review sources use the configured "
            "review (Cyber Pro: your own check). For a local replacement, activate with the same candidate and settled "
            "skill_review review_reference; no new review. On failure, restored=true confirms rollback; "
            "on restore_failed preserve the copies and journal for recovery."
        ),
        "properties": {
            "name": {"type": "string"},
            "mode": {"type": "string", "enum": ["replace", "keep", "merge", "activate"]},
            "reason": {"type": "string", "description": "Why these reviewers; required for a narrowed panel outside "
                                                         "Cyber Pro. activate: why it runs over the verdict, if it does."},
            "digest": {"type": "string", "description": "The candidate release digest from skill_search "
                                                         "(activate: the reviewed content_hash)."},
            "local_digest": {"type": "string", "description": "The installed copy's local_digest from skill_search."},
            "author": {"type": "string", "description": "ClawHub only: whose skill to follow from now on, for a copy installed "
                                                         "before authors were recorded (skill_search shows each author's)."},
            "candidate": CANDIDATE_SCHEMA,
            "review_reference": CANDIDATE_REVIEW_REFERENCE_SCHEMA,
            **_CHECK_PROPERTIES,
        },
        "required": ["name", "mode"],
    },
}
def _schema(name: str) -> Dict[str, Any]:
    spec = _SCHEMAS[name]
    return {"name": name, "description": spec["description"],
            "parameters": {"type": "object", "properties": spec["properties"],
                           "required": spec.get("required", [])}}


def get_tools() -> List[ToolEntry]:
    return [
        ToolEntry("skill_sources", _schema("skill_sources"), _handle_skill_sources,
                  is_code_tool=False, timeout_sec=300, safety_policy="check"),
        ToolEntry("skill_search", _schema("skill_search"), _handle_skill_search,
                  is_code_tool=False, timeout_sec=300, safety_policy="skip"),
        ToolEntry("skill_install", _schema("skill_install"), _handle_skill_install,
                  is_code_tool=False, timeout_sec=1800, safety_policy="check"),
        ToolEntry("skill_update", _schema("skill_update"), _handle_skill_update,
                  is_code_tool=False, timeout_sec=1800, safety_policy="check"),
    ]


__all__ = ["get_tools"]
