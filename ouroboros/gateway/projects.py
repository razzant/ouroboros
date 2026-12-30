"""Project rooms, folder browsing and conversion from a task.

The gateway gathers the task's opening and title evidence for conversion.
``project_folders`` finds rooms by folder and ``project_sources`` owns the picker boundary.
"""

from __future__ import annotations

import logging
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from ouroboros.gateway._helpers import (
    UTF8JSONResponse, json_error, json_exception, request_drive_root, request_profile_scope, request_repo_dir,
    run_sync_to_completion,
)
from ouroboros.project_admission import ProjectAdmissionError, project_admission_basis

log = logging.getLogger(__name__)

# An owner's room edit waits for the registry writer longer than background writers do (4 s): it waits off the
# event loop, holding up no other request, and so outlasts a long writer hold on a large, busy install.
OWNER_EDIT_LOCK_WAIT_SEC = 30.0


def _task_from_live_queue(drive_root: object, task_id: str) -> dict:
    """The read-back task record of a live or pending attempt."""
    try:
        from ouroboros.queue_observation import load_queue_document

        data = load_queue_document(drive_root)  # shared task values expanded, parsed once per publication
        for bucket in ("running", "pending"):
            for row in (data.get(bucket) or []):
                if not isinstance(row, dict):
                    continue
                task = row.get("task") if isinstance(row.get("task"), dict) else {}
                if str(task.get("id") or row.get("id") or "") == str(task_id):
                    return task
    except Exception:
        log.debug("_task_from_live_queue failed", exc_info=True)
    return {}


def _task_conversion_sources(drive_root: object, task_id: str) -> list[dict]:
    """Records for this exact episode, not Main's latest message or a client hint."""
    sources = []
    try:
        # Freshest first: the authoritative IN-MEMORY queue (the gateway runs in
        # the supervisor's process), so a conversion clicked right after enqueue
        # — before any snapshot/task_result persistence — still finds the origin.
        import supervisor.queue as queue_mod
        from supervisor.queue import _queue_lock

        tid = str(task_id or "")
        with _queue_lock:
            for pending in queue_mod.PENDING:
                if isinstance(pending, dict) and str(pending.get("id") or "") == tid:
                    sources.append(dict(pending))
            running_meta = queue_mod.RUNNING.get(tid)
            if isinstance(running_meta, dict) and isinstance(running_meta.get("task"), dict):
                sources.append(dict(running_meta["task"]))
    except Exception:
        log.debug("_owner_task_origin in-memory queue lookup failed", exc_info=True)
    try:
        # Child-merging reader (scope r3 advisory): a forked/workspace ROOT's
        # running record lives on its CHILD drive; the effective-status SSOT
        # merges it so a post-hoc conversion of a terminal forked root still
        # finds the captured origin.
        from ouroboros.task_status import load_effective_task_result

        sources.append(load_effective_task_result(drive_root, task_id, materialize_artifacts=False) or {})
    except Exception:
        log.debug("Conversion result lookup failed", exc_info=True)
    sources.append(_task_from_live_queue(drive_root, task_id))
    return sources


def _owner_task_origin(drive_root: object, task_id: str, *, sources: list[dict] | None = None) -> dict:
    """Reuse the captured origin that the placement reader already projects."""
    from ouroboros.project_dialogue import _text_sha256, owner_message_ref_is_valid

    if sources is None:
        sources = _task_conversion_sources(drive_root, task_id)
    for source in sources:
        metadata = source.get("metadata") or {}
        ref = source.get("origin_message_ref") or metadata.get("origin_message_ref")
        if owner_message_ref_is_valid(ref):
            snapshot = metadata.get("origin_message_snapshot") or {}
            text = snapshot.get("placeholder_text") or source.get("origin_message_text") or metadata.get("origin_message_text")
            if isinstance(text, str) and text.strip() and _text_sha256(text) == ref.get("text_sha256"):
                return {"ref": dict(ref), "text": text, **({"snapshot": snapshot} if snapshot else {})}
    return {"absent": "post_hoc_unresolved"}


def _conversion_origin(drive_root, task_id, sources):
    """The captured opening: carried text its hash proves, else the one stored row its exact ref and hash identify."""
    from ouroboros.owner_relay import origin_snapshot, source_words
    from ouroboros.project_dialogue import _text_sha256, owner_message_ref_is_valid, resolve_owner_message_source
    from ouroboros.store import StoreError

    origin = _owner_task_origin(drive_root, task_id, sources=sources)
    if origin.get("ref"):
        return origin
    for row in sources:
        ref = row.get("origin_message_ref") or (row.get("metadata") or {}).get("origin_message_ref")
        if not owner_message_ref_is_valid(ref):
            continue
        try:
            original = resolve_owner_message_source(drive_root, ref)
        except (OSError, StoreError):
            continue
        words = source_words(original) if original else None
        if words and words.strip() and _text_sha256(words) == ref["text_sha256"]:  # a placeholder row keeps its marks
            return {"ref": ref, "text": words, "snapshot": origin_snapshot(original, drive_root)}
    return origin


def _prepare_conversion(drive_root, task_id, project_id, supplied_name, default):
    """Read the captured opening and destination off the event loop, before naming."""
    from ouroboros.project_naming import captured_project_request, captured_project_title
    from ouroboros.project_placement import placement_basis
    from supervisor.continuation_admission import verified_work_episodes

    sources = _task_conversion_sources(drive_root, task_id)
    origin = _conversion_origin(drive_root, task_id, sources)
    basis = placement_basis(drive_root, task_id, project_id)
    if supplied_name or basis.get("project"):
        return origin, basis, supplied_name, "supplied", ""
    try:
        episodes = verified_work_episodes(drive_root, task_id)
    except ValueError as exc:
        return origin, basis, "", getattr(exc, "reason", ""), ""
    if default and len(episodes) > 1:
        basis = placement_basis(drive_root, task_id, project_id, episodes=episodes)
        if basis.get("project"):
            return origin, basis, "", "", ""
    first = episodes[0]
    first_sources = sources if first == task_id else _task_conversion_sources(drive_root, first)
    first_origin = origin if first == task_id else _conversion_origin(drive_root, first, first_sources)
    name, reason = captured_project_title(first_sources)
    text = "" if name else captured_project_request(drive_root, first, first_sources, first_origin)
    return origin if origin.get("ref") else first_origin, basis, name, reason, text


def _emit_naming_reason(drive_root: object, task_id: str, name: str, reason: str) -> None:
    """Record the title's source when this request actually created a project."""
    try:
        import pathlib

        from ouroboros.utils import append_jsonl, utc_now_iso

        append_jsonl(pathlib.Path(str(drive_root)) / "logs" / "events.jsonl", {
            "ts": utc_now_iso(), "type": "project_named",
            "task_id": str(task_id), "name": str(name), "reason": str(reason),
        })
    except Exception:
        log.debug("_emit_naming_reason failed", exc_info=True)


async def api_projects_list(request: Request) -> JSONResponse:
    try:
        from ouroboros.project_facts import explicit_project_id_ok
        from ouroboros.projects_registry import list_sidebar_projects, projects_summary
        from ouroboros.tools.vision_media_recipient import own_recipient

        drive_root = request_drive_root(request)
        query = request.query_params
        scope = request_profile_scope(request)  # the data profile every answer read, as history names it (#3294)
        named = {"profile_scope": scope} if scope else {}

        def addressed(**address):
            rows = projects_summary(drive_root, by_message=True, **address)
            return {"projects": rows, **(own_recipient(rows[0].get("model_choice")) if rows else {}), **named}

        if "chat_id" in query:
            return JSONResponse(await run_in_threadpool(addressed, chat_id=query["chat_id"]))
        if "id" in query:
            if not explicit_project_id_ok(query["id"]):
                return JSONResponse({"projects": [], **named})
            return JSONResponse(await run_in_threadpool(addressed, project_id=query["id"]))
        # The plain list stays capped; `all=1` names the complete list (every active and deleting Project) and whether
        # the registry read behind its rows covered every row: a row it could not read is missing, never absent, and a
        # missing registry proves no Project absent unless the root never had one (a client erases saved words by it).
        every = query.get("all") == "1"

        def listed():
            rows, complete = list_sidebar_projects(drive_root, require_readable=True, with_coverage=True,
                                                   prove_absence=every)
            limit = None if every else 200
            return projects_summary(drive_root, by_message=True, limit=limit, sidebar_rows=rows), complete

        projects, complete = await run_in_threadpool(listed)
        return JSONResponse({"projects": projects, **({"complete": complete} if every else {}), **named})
    except Exception as exc:
        return json_exception(exc)


async def api_projects_page(request: Request) -> JSONResponse:
    """Keep decoding, the catalogue read and response encoding off the server loop."""
    raw = await request.body()

    def read():
        import json

        from ouroboros.gateway.client_contracts import ProjectPageRequest
        from ouroboros.gateway.schema import validate_ingress
        from ouroboros.project_pages import InvalidProjectPage, ProjectCatalogChanged, project_page

        try:
            body = json.loads(raw)
        except (ValueError, RecursionError):
            return json_error("Expected a JSON object.", 400)
        if errors := validate_ingress(body, ProjectPageRequest):
            return json_error(errors[0], 400)
        try:
            page = project_page(request_drive_root(request), mode=body["mode"], query=body.get("query", ""),
                                after=body.get("after"), limit=body.get("limit"), keep=body.get("keep", ()))
            if scope := request_profile_scope(request):
                page["profile_scope"] = scope
            return UTF8JSONResponse(page)
        except InvalidProjectPage as exc:
            return json_error(str(exc), 400)
        except ProjectCatalogChanged:
            return json_error("Projects changed. Start again from the first page.", 409,
                              error_code="project_catalog_changed")
        except Exception:
            log.warning("Project page unavailable", exc_info=True)
            return json_error("Could not read Projects.", 503)

    return await run_in_threadpool(read)


_NO_STORE = {"Cache-Control": "no-store"}


async def api_projects_resolve_folder(request: Request) -> JSONResponse:
    """Look up a local folder without sending its path in a URL or returning the whole registry."""
    from ouroboros.server_auth import RECALL_PEER, recall_peer_admitted
    from ouroboros.server_web import TELEGRAM_MINIAPP_HEADER

    scope = request.scope
    # The Mini App proxy strips forwarding headers and sets its own mark.
    if (scope.get(RECALL_PEER) is not True or not recall_peer_admitted(scope) or "ouroboros_caller" in scope
            or TELEGRAM_MINIAPP_HEADER in request.headers or "via" in request.headers):
        return JSONResponse({"error": "Use a direct connection from this computer."}, 403, headers=_NO_STORE)
    types = request.headers.getlist("content-type")
    if (scope.get("query_string") or len(types) != 1
            or types[0].partition(";")[0].strip().lower() != "application/json"):
        return JSONResponse({"error": "Send the path in an application/json body only."}, 400, headers=_NO_STORE)
    root, profile = request_drive_root(request), request_profile_scope(request)
    return await run_in_threadpool(_resolve_project_folder, root, profile, await request.body())


def _folder_lookup_path(raw: bytes) -> str:
    """One unambiguous path. Do not trim or resolve it on the way to the folder reader."""
    import json
    import pathlib

    from ouroboros.gateway.project_folder_contracts import ProjectFolderResolveRequest
    from ouroboros.gateway.schema import validate_ingress

    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("duplicate request field")
        return fields

    def invalid_constant(_value):
        raise ValueError("invalid JSON number")

    body = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields, parse_constant=invalid_constant)
    if validate_ingress(body, ProjectFolderResolveRequest):
        raise ValueError("missing or invalid path")
    path = body["path"]
    if b"\0" in path.encode("utf-8") or not pathlib.PurePath(path).is_absolute():
        raise ValueError("invalid absolute path")
    return path


def _resolve_project_folder(root, profile: str, raw: bytes) -> JSONResponse:
    """Keep policy, parsing, file identity checks and even a large tie's JSON off the HTTP loop."""
    from ouroboros import project_folders, work_domain

    try:
        path = _folder_lookup_path(raw)
    except (ValueError, RecursionError):
        return JSONResponse({"error": "Send one absolute path as a JSON string in the path field."},
                            400, headers=_NO_STORE)
    try:
        result = project_folders.resolve_folder(root, path)
        return UTF8JSONResponse({**result, **({"profile_scope": profile} if profile else {})}, headers=_NO_STORE)
    except project_folders.NotAFolder as exc:
        return JSONResponse({"error": str(exc)}, 400, headers=_NO_STORE)
    except work_domain.WorkDomainRefused:
        return JSONResponse({"error": "Use a direct path within the deployment's allowed Project folders."},
                            403, headers=_NO_STORE)
    except (OSError, ValueError, RuntimeError, OverflowError):
        return JSONResponse({"error": "Could not complete the Project folder lookup.",
                             "reason_code": "projects_unreadable"}, 503, headers=_NO_STORE)


async def _new_room_settings() -> dict | JSONResponse:
    """A new room's one settings read, before anything is made or paid for it (a clone, its naming), or the refusal."""
    from ouroboros import config
    from ouroboros.settings_integrity import SettingsDocumentUnknown

    try:
        return await run_in_threadpool(config.load_settings, strict=True)
    except SettingsDocumentUnknown:
        return JSONResponse({"error": "Settings exist but could not be read, so this project was not created and nothing "
                                      "else was changed. Repair the settings file, then try again.",
                             "error_code": "settings_unreadable"}, status_code=409)


def _answered_row(entry: dict) -> dict:
    """A registry row as a client reads it: its tier as new work asks it now, without the place it was chosen on."""
    from ouroboros.composer_cognition import project_processing_fields

    row = {key: value for key, value in entry.items() if not key.startswith("processing_") or key == "processing_choice_cleared"}
    return {**row, **project_processing_fields(entry)}


def _explicit_id(body: dict) -> str:
    """The ID a request names by either alias; a blank one names none."""
    return str(body.get("id") or "").strip() or str(body.get("project_id") or "").strip()


async def api_projects_create(request: Request) -> JSONResponse:
    """POST /api/projects — create a project from one of FOUR sources (v6.59.0):

    - ``path=``       attach an existing owner folder, validated by local realpath or
                      held descriptors for mapped paths. Explicit ``init_git``
                      can create an attach-snapshot commit;
    - ``git_url=``    server-side clone into the durable projects root (atomic
                      tmp→rename, non-interactive, typed ``auth_required``);
    - ``with_workspace`` provision a fresh genesis folder before registering the room;
    - ``no_folder``   record the choice to keep none (``project_sources``);
    - none of these   a file-less project whose first promoted task provisions one.

    A name means an active room now so titled at an id derived from it, else a new room; an explicit
    id means only itself. An explicit source conflicts (409) with an existing room or a reserved id,
    including a room registered while this request was preparing its folder. A source-less
    active repeat is a lookup.
    ``provenance`` (attached|cloned|genesis|none) + ``clone_url`` are recorded as
    historical facts; ``trusted_at`` is stamped automatically for attach/clone
    (the notification trust model — attaching IS the owner's explicit grant).
    """
    try:
        import asyncio

        from ouroboros.project_admission import named_project_view
        from ouroboros.project_facts import explicit_project_id_ok
        from ouroboros.projects_registry import (
            PROJECT_NAME_MAX,
            create_project,
            project_admission_view,
            update_project,
        )
        from ouroboros.utils import utc_now_iso

        body = await request.json()
        if not isinstance(body, dict):
            return JSONResponse({"error": "body must be a JSON object"}, status_code=400)
        # Executable gateway ABI (ABI-3, Q7=A): type-check the declared
        # ProjectCreateRequest fields (all optional) before bespoke parsing.
        from ouroboros.gateway.contracts import ProjectCreateRequest
        from ouroboros.gateway.schema import validate_ingress

        schema_errors = validate_ingress(body, ProjectCreateRequest)
        if schema_errors:
            return JSONResponse(
                {"error": f"invalid request body: {schema_errors[0]}",
                 "schema_errors": schema_errors[:8]},
                status_code=400,
            )
        name = str(body.get("name") or "").strip()
        if len(name) > PROJECT_NAME_MAX:
            return JSONResponse(
                {"error": f"name must be <= {PROJECT_NAME_MAX} characters"},
                status_code=400,
            )
        raw_id = _explicit_id(body)
        if raw_id and not explicit_project_id_ok(raw_id):
            return JSONResponse(
                {"error": f"id {raw_id!r} is not filesystem-clean (lowercase alphanumeric/_/-/., <=64 chars)"},
                status_code=400,
            )
        if not raw_id and not name:
            return JSONResponse({"error": "id or name is required"}, status_code=400)
        attach_path = str(body.get("path") or "")
        init_git = body.get("init_git") is True
        git_url = str(body.get("git_url") or "").strip()
        with_workspace = bool(body.get("with_workspace"))
        no_folder = body.get("no_folder") is True
        source_count = sum((bool(attach_path), bool(git_url), with_workspace, no_folder))
        if source_count > 1:
            return JSONResponse(
                {"error": "choose ONE source: path= (attach) | git_url= (clone) | with_workspace (genesis) | no_folder"},
                status_code=400,
            )
        drive_root = request_drive_root(request)
        repo_dir = request_repo_dir(request)
        # Choose the identity before preparing any source.
        if raw_id:
            view = await run_in_threadpool(project_admission_view, drive_root, raw_id, allow_unregistered=True)
        else:
            view = await run_in_threadpool(named_project_view, drive_root, name, include_name=True)
        pid, existing = view["project_id"], view["project"]
        existing_name = view.pop("project_name", pid)

        def _project_exists(prepared: str = "", error: str = "", *, actual_name: str = existing_name) -> JSONResponse:
            error = error or (f"project {pid if raw_id else actual_name!r} already exists"
                              " — pick another name/id (re-sourcing an existing project is not supported).")
            return JSONResponse({"error": error + (f" The prepared folder remains at {prepared}." if prepared else ""),
                                 "error_code": "project_exists"}, status_code=409)

        # Only an explicit id is refused for its lifecycle: a name moves past these rooms.
        reserved = f"ID {pid!r} stays with a deleting or deleted project. Create the project by name, without an ID."
        if existing and existing["lifecycle"] != "active":
            return _project_exists(error=reserved)
        if existing and source_count:
            return _project_exists()
        creation_basis = view if source_count else None  # compare under the registry writer lock
        settings = None if existing else await _new_room_settings()
        if isinstance(settings, JSONResponse):
            return settings

        working_dir, provenance, clone_url = "", "none", ""
        init_git_skipped: list = []
        init_git_warnings: list = []
        if attach_path:
            from ouroboros.project_folder import picker_path_refusal
            from ouroboros.project_sources import (
                attach_snapshot_init,
                validate_attach_path,
            )
            from ouroboros.work_domain import WorkDomainUnsettled
            from ouroboros.workspace_admission import WorkspaceRootError, validate_project_workspace

            from_picker = body.get("from_picker") is True
            resolved, error = await asyncio.to_thread(
                validate_attach_path, attach_path, system_repo_dir=repo_dir, drive_root=drive_root, owner_picker=True
            )
            error = error or picker_path_refusal(attach_path, resolved, from_picker=from_picker)
            if error:
                return JSONResponse({"error": error}, status_code=400)
            try:
                if init_git:
                    # The explicit choice may create a standalone repository inside
                    # an existing one. Validate that resulting worktree geometry.
                    init_error, init_git_skipped = await asyncio.to_thread(
                        attach_snapshot_init, resolved, warnings=init_git_warnings)
                    if init_error:
                        return JSONResponse({"error": f"init_git failed: {init_error}"}, status_code=400)
                resolved = await asyncio.to_thread(
                    validate_project_workspace, resolved, system_repo_dir=repo_dir, drive_root=drive_root, owner_picker=True
                )
            except WorkspaceRootError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
            except WorkDomainUnsettled as exc:
                return _folder_check_unavailable(exc, snapshot_requested=init_git)
            if error := picker_path_refusal(attach_path, resolved, from_picker=from_picker):
                return JSONResponse({"error": error}, status_code=400)
            working_dir, provenance = str(resolved), "attached"
        elif git_url:
            from ouroboros.project_sources import clone_project_repo

            cloned, code, detail = await asyncio.to_thread(
                clone_project_repo, git_url, pid, drive_root=drive_root, system_repo_dir=repo_dir,
            )
            if code:
                status = 401 if code == "auth_required" else 400
                return JSONResponse({"error": detail, "error_code": code}, status_code=status)
            working_dir, provenance, clone_url = cloned, "cloned", git_url

        def register() -> JSONResponse:
            """New-folder preparation through its broadcast belong to one worker, even on HTTP cancellation."""
            folder, source = working_dir, provenance
            if with_workspace:
                from ouroboros.genesis_project import provision_genesis_project
                from ouroboros.launch_roots import WorkRootUnavailable

                try:
                    handle = provision_genesis_project(repo_dir=repo_dir, data_dir=drive_root,
                                                       task_id=f"project_{pid}", dir_name=name or pid)
                except WorkRootUnavailable as exc:
                    return JSONResponse({"error": str(exc), "error_code": "work_root_unavailable"}, status_code=400)
                except Exception:
                    log.warning("New Project folder preparation failed for %s", pid, exc_info=True)
                    return JSONResponse({"error": "Ouroboros could not initialize the new project folder. Check that "
                                                  "Git is available and Folder for new projects is writable, then try again.",
                                         "error_code": "workspace_provisioning_failed"}, status_code=500)
                folder, source = str(handle.path), "genesis"
            prepared = folder if source in ("cloned", "genesis") or (source == "attached" and init_git) else ""
            # The first registry save must already describe the prepared clone.
            clone_facts = (dict(provenance=source, clone_url=clone_url, trusted_at=utc_now_iso())
                           if source == "cloned" else {})
            try:
                entry = create_project(drive_root, pid, name=name, working_dir=folder, origin="owner_ui",
                                       settings=settings, admission_basis=creation_basis,
                                       chosen_from="" if raw_id else name, **clone_facts)
            except ProjectAdmissionError as exc:
                if raw_id and exc.lifecycle:
                    return _project_exists(prepared, reserved)
                if source_count and exc.reason == "project_routing_fence_changed":
                    # Only a confirmed active match warrants advice about re-sourcing.
                    try:
                        current = project_admission_view(drive_root, pid, allow_unregistered=True,
                                                         chosen_from="" if raw_id else name, include_name=not raw_id)
                    except (OSError, RuntimeError, ValueError):
                        pass  # wording is optional; the prepared folder still needs to be named
                    else:
                        if current["project"] and current["project"]["lifecycle"] == "active":
                            return _project_exists(prepared, actual_name=current.get("project_name", pid))
                return _project_exists(prepared, f"project {pid if raw_id else name!r} changed while it was "
                                                  "being created. Try again.")
            if source_count and not entry.get("created"):
                # Another request registered first; its folder and name stand.
                return _project_exists(prepared, actual_name=entry.get("name") or pid)
            if not entry["created"]:
                # A source-less replay returns the existing folder and historical source unchanged.
                return JSONResponse({"project": _answered_row(entry)})
            stamped = entry
            if not clone_facts:
                # A concurrent folder choice stands: bind a source stamp to this row, or fill only blanks.
                basis = project_admission_basis(entry["id"], entry)
                try:
                    guard = ({"admission_basis": basis} if source != "none" or no_folder
                             else {"only_if_empty": ("provenance", "clone_url", "trusted_at")})
                    stamped = update_project(
                        drive_root, entry["id"], provenance=source, clone_url=clone_url,
                        trusted_at=utc_now_iso() if source == "attached" else "",
                        lock_wait_sec=OWNER_EDIT_LOCK_WAIT_SEC, **guard,
                        **({"no_folder": {"at": utc_now_iso(), "by": "owner"}} if no_folder else {}),
                    )
                except ProjectAdmissionError as exc:
                    return JSONResponse({"error": f"project {entry['id']!r} changed while it was being created. "
                                                  "See its Working folder…"
                                                  + (f" The prepared folder remains at {prepared}." if prepared else ""),
                                         "reason_code": exc.reason}, status_code=409)
            payload: dict = {"project": {**_answered_row(stamped or entry), "created": entry["created"]}}
            if init_git_warnings:
                from ouroboros.utils import append_jsonl
                payload["init_git_warnings"] = init_git_warnings
                try:
                    append_jsonl(drive_root / "logs" / "events.jsonl", {
                        "ts": utc_now_iso(), "type": "project_capture_advisory", "project_id": entry["id"],
                        "findings": init_git_warnings,
                    })
                except Exception:
                    log.warning("Project capture advisory could not be logged", exc_info=True)
            if init_git_skipped:
                # Disclosed omission (P1): credential-shaped files excluded from the
                # attach snapshot; they stay untracked via .git/info/exclude.
                payload["init_git_skipped"] = init_git_skipped[:50]
                payload["init_git_skipped_total"] = len(init_git_skipped)
                payload["init_git_skipped_truncated"] = len(init_git_skipped) > len(payload["init_git_skipped"])
            # Other open tabs learn of the new project immediately, matching the
            # update/delete/promote siblings (scope r6: creation relied on the 20s poll).
            _broadcast_projects_changed(str(entry.get("id") or ""), entry.get("chat_id"))
            return UTF8JSONResponse(payload)

        return await run_sync_to_completion(register)
    except Exception as exc:
        return json_exception(exc)


async def api_project_update(request: Request) -> JSONResponse:
    """POST /api/projects/{project_id}/update — partial name, pin or closure update."""
    try:
        from ouroboros.projects_registry import PROJECT_NAME_MAX, get_project, update_project

        project_id = str(request.path_params.get("project_id") or "").strip()
        body = await request.json()
        if not isinstance(body, dict):
            return JSONResponse({"error": "body must be a JSON object"}, status_code=400)
        drive_root = request_drive_root(request)
        if await run_in_threadpool(get_project, drive_root, project_id, strict=True) is None:
            return JSONResponse({"error": f"unknown project: {project_id}"}, status_code=404)
        updates = {}
        if "name" in body:
            name = str(body.get("name") or "").strip()
            if not name or len(name) > PROJECT_NAME_MAX:
                return JSONResponse({"error": f"name must be 1 to {PROJECT_NAME_MAX} characters"}, status_code=400)
            updates["name"] = name
        if "pinned" in body:
            if type(body["pinned"]) is not bool:
                return JSONResponse({"error": "pinned must be a boolean"}, status_code=400)
            updates["pinned"] = body["pinned"]
        if "closed" in body:
            if type(body["closed"]) is not bool:
                return JSONResponse({"error": "closed must be a boolean"}, status_code=400)
            from ouroboros.utils import utc_now_iso
            updates["closed"] = {"at": utc_now_iso(), "by": "owner", "note": "Closed by owner."} if body["closed"] else None
        if not updates:
            return JSONResponse({"error": "name, pinned or closed is required"}, status_code=400)
        def save():
            """The edit and its broadcast in one worker: a cancelled request still publishes what it saved."""
            entry = update_project(drive_root, project_id, lock_wait_sec=OWNER_EDIT_LOCK_WAIT_SEC, **updates)
            if entry is not None:
                _broadcast_projects_changed(str(entry.get("id") or project_id), entry.get("chat_id"))
            return entry

        entry = await run_sync_to_completion(save)
        if entry is None:
            return JSONResponse({"error": "project is no longer active"}, status_code=409)
        return JSONResponse({"project": await run_in_threadpool(_answered_row, entry)})
    except Exception as exc:
        return json_exception(exc)


async def api_project_delete(request: Request) -> JSONResponse:
    """Fence admission, cancel the live tree, then preserve a tombstone.

    The response acknowledges that deletion has STARTED; cancellation runs off
    the event loop because cancelling a running task may join/respawn a worker.
    Chat, folder, history, memory, id, and immutable bindings are never removed.
    """
    try:
        from ouroboros.projects_registry import (
            PROJECT_TOMBSTONED,
            begin_project_deletion,
            get_reserved_project,
        )
        from supervisor.task_lifecycle import start_project_deletion

        project_id = str(request.path_params.get("project_id") or "").strip()
        drive_root = request_drive_root(request)
        entry = await run_in_threadpool(get_reserved_project, drive_root, project_id, strict=True)
        if entry is None:
            return JSONResponse({"error": f"unknown project: {project_id}"}, status_code=404)
        # All queue/binding comparisons use the canonical registry id.  The
        # lookup accepts a case-variant for compatibility, but cancellation must
        # not compare that raw route token against canonical task.project_id.
        project_id = str(entry.get("id") or project_id)

        def fence():
            """The fence, its broadcast and the deletion worker's start in one worker: a cancelled request starts
            the deletion it fenced."""
            fenced = begin_project_deletion(drive_root, project_id)
            if fenced is not None:
                _broadcast_projects_changed(project_id, fenced.get("chat_id"))
                if str(fenced.get("lifecycle") or "") != PROJECT_TOMBSTONED:
                    start_project_deletion(drive_root, project_id, fenced.get("chat_id"))
            return fenced

        if await run_sync_to_completion(fence) is None:
            return JSONResponse({"error": f"unknown project: {project_id}"}, status_code=404)
        return JSONResponse({"ok": True, "project_id": project_id, "folder_untouched": True})
    except Exception as exc:
        return json_exception(exc)


def _folder_check_unavailable(exc: OSError, *, snapshot_requested: bool = False) -> JSONResponse:
    error = f"Project folder could not be checked: {exc}"
    if snapshot_requested:
        error = f"A local Git snapshot may already exist. Check the folder before trying again. {error}"
    return json_error(error, 503, error_code="project_folder_unsettled")


async def api_project_folder(request: Request) -> JSONResponse:
    """GET/POST /api/projects/{project_id}/folder — the room's working folder as ``project_folder`` sees it,
    or one change of it by the owner. A refusal names its ``reason_code``; an unsettled inspection
    before writing answers 503 without presenting a folder state."""
    from ouroboros.work_domain import WorkDomainUnsettled

    try:
        from ouroboros import project_folder
        from ouroboros.gateway.project_folder_contracts import ProjectFolderRequest
        from ouroboros.gateway.schema import validate_ingress

        project_id = str(request.path_params.get("project_id") or "").strip()
        drive_root, repo_dir = request_drive_root(request), request_repo_dir(request)
        if request.method == "GET":
            view = await run_in_threadpool(project_folder.folder_view, drive_root, project_id, repo_dir=repo_dir)
            if view is None:
                return JSONResponse({"error": f"unknown project: {project_id}"}, status_code=404)
            return JSONResponse({"folder": view})
        body = await request.json()
        errors = validate_ingress(body, ProjectFolderRequest)
        if errors:
            return JSONResponse({"error": f"invalid request body: {errors[0]}"}, status_code=400)
        def change():
            """The change and its broadcast in one worker: a cancelled request still publishes what it changed."""
            outcome = project_folder.change_folder(
                drive_root, project_id, action=body["action"], expected=body["expected"], actor="owner",
                repo_dir=repo_dir, path=str(body.get("path") or ""), from_picker=body.get("from_picker") is True,
                lock_wait_sec=OWNER_EDIT_LOCK_WAIT_SEC)
            if outcome["status"] == "changed":
                view = outcome["view"]  # None: changed, but the look after it failed (``folder_error``)
                _broadcast_projects_changed(outcome["receipt"]["project_id"], view["chat_id"] if view else None)
            return outcome

        outcome = await run_sync_to_completion(change)
        if outcome["status"] != "changed":
            status = {"unknown_project": 404, "invalid_folder": 400}.get(outcome["reason"], 409)
            return JSONResponse({"error": outcome["detail"], "reason_code": outcome["reason"]}, status_code=status)
        view = outcome["view"]  # the change stands even when the look after it failed
        return JSONResponse({"folder": view, "receipt": outcome["receipt"],
                             **({"folder_error": outcome["view_error"]} if view is None else {})})
    except WorkDomainUnsettled as exc:
        return _folder_check_unavailable(exc)
    except Exception as exc:
        return json_exception(exc)


def _broadcast_projects_changed(project_id: str, chat_id: Any) -> None:
    try:
        from supervisor.message_bus import get_bridge

        get_bridge().broadcast({"type": "projects_changed", "project_id": project_id, "chat_id": chat_id})
    except Exception:
        log.debug("projects_changed broadcast failed for %s", project_id, exc_info=True)


async def api_fs_dirs(request: Request) -> JSONResponse:
    """List server directories for both Project folder forms."""
    raw = str(request.query_params.get("path") or "")
    return await run_in_threadpool(_list_project_dirs, raw)


def _list_project_dirs(raw: str) -> JSONResponse:
    import errno
    import pathlib
    import stat

    from ouroboros import work_domain
    from ouroboros.platform_drives import windows_drive_roots
    from ouroboros.platform_layer import IS_WINDOWS
    from ouroboros.project_sources import OutsideProjectFolderJail, ProjectFolderBoundary, project_picker_path

    try:
        boundary = ProjectFolderBoundary()
    except (OSError, RuntimeError, ValueError) as exc:
        return json_exception(exc, status=400)
    try:
        managed = boundary.mapped is not None
        confined = boundary.jail is not None or managed
        home = pathlib.Path.home()
        if IS_WINDOWS and raw == "/" and not confined:
            return JSONResponse({
                "path": "", "parent": "", "home": str(home), "selectable": False,
                "dirs": [{"name": drive, "path": drive, "is_git": False} for drive in windows_drive_roots()],
                "truncated": False,
            })

        base = None  # a managed installation never names the service's own home in an answer

        def shown():
            return raw or (str(base) if base is not None else "the start folder")

        try:
            requested = project_picker_path(raw, pasted=True) if raw else None
            base, info = boundary.inspect(requested if requested is not None else boundary.start(home))
            if managed:
                listed = work_domain.entries(base, pinned=True, skip_missing_children=True)
                children = [base / name for name, kind in listed if kind == "dir"]
            else:
                children = list(base.iterdir())
        except OutsideProjectFolderJail as exc:
            error = str(exc) if managed else "directory browsing is confined to the configured user files root"
            return JSONResponse({"error": error}, status_code=400)
        except FileNotFoundError:
            return JSONResponse({"error": f"path does not exist: {shown()}"}, status_code=404)
        except PermissionError:
            return JSONResponse({"error": f"permission denied: {shown()}"}, status_code=403)
        except NotADirectoryError:
            return JSONResponse({"error": f"not a directory: {shown()}"}, status_code=400)
        except OSError as exc:
            status = 400 if exc.errno in (errno.ELOOP, errno.EINVAL) else 403
            return JSONResponse({"error": f"folder is unavailable: {shown()}"}, status_code=status)
        except (RuntimeError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        entries = []
        truncated = False
        for child in sorted(children, key=lambda p: p.name.casefold()):
            try:
                if child.name.startswith("."):
                    continue
                project_picker_path(str(child))
                if managed:
                    if not boundary.allows(child):
                        continue
                else:
                    if not child.is_dir():  # an ordinary file is no folder to resolve
                        continue
                    resolved = child.resolve()
                    project_picker_path(str(resolved))
                    if not boundary.allows(resolved) or not resolved.is_dir():
                        continue
            except (OSError, RuntimeError, ValueError):
                continue
            if len(entries) == 500:
                truncated = True
                break
            try:
                marker = child / ".git"
                if managed:
                    is_git = False
                    if boundary.allows(marker):
                        mode = work_domain.lstat(marker, pinned=True).st_mode
                        is_git = stat.S_ISDIR(mode) or stat.S_ISREG(mode)
                else:
                    is_git = (not confined or boundary.allows(marker.resolve())) and marker.exists()
            except (OSError, RuntimeError, ValueError):
                is_git = False
            entries.append({"name": child.name, "path": str(child), "is_git": is_git})

        parent = str(base.parent) if base != base.parent and boundary.allows(base.parent) else ""
        if not parent and IS_WINDOWS and not confined:
            parent = "/"
        try:
            start = boundary.start(home) if raw else base
        except ValueError:
            start = base  # the explicit target was readable even though no start root was
        return JSONResponse({
            "path": str(base),
            "parent": parent,
            "home": str(start),
            "selectable": base != base.parent and not boundary.is_home(base, home, info),
            "dirs": entries,
            "truncated": truncated,
        })
    except Exception as exc:
        return json_exception(exc)


async def api_project_from_task(request: Request) -> JSONResponse:
    """Create/get a project from an existing task and bind the task to it."""
    try:
        from ouroboros.project_facts import explicit_project_id_ok, sanitize_project_id
        from ouroboros.projects_registry import PROJECT_NAME_MAX
        from ouroboros.project_placement import conversion_destination, move_task_to_project
        from supervisor import workers

        body = await request.json()
        if not isinstance(body, dict):
            return JSONResponse({"error": "body must be a JSON object"}, status_code=400)
        task_id = str(body.get("task_id") or "").strip()
        if not task_id:
            return JSONResponse({"error": "task_id is required"}, status_code=400)
        raw_id = _explicit_id(body)
        if raw_id and not explicit_project_id_ok(raw_id):
            return JSONResponse(
                {"error": f"id {raw_id!r} is not filesystem-clean (lowercase alphanumeric/_/-/., <=64 chars)"},
                status_code=400,
            )
        drive_root = request_drive_root(request)
        supplied_name = str(body.get("name") or "").strip()
        if len(supplied_name) > PROJECT_NAME_MAX:
            return JSONResponse({"error": f"name must be <= {PROJECT_NAME_MAX} characters"}, status_code=400)
        project_id, default = conversion_destination(task_id, sanitize_project_id(raw_id), named=bool(supplied_name))
        origin, basis, project_name, reason, owner_text = await run_in_threadpool(
            _prepare_conversion, drive_root, task_id, project_id, supplied_name, default)
        settings = None if basis.get("project") else await _new_room_settings()
        if isinstance(settings, JSONResponse):
            return settings
        refusal = "" if project_name else (reason or "project_name_source_unavailable")
        if owner_text:
            from ouroboros.project_naming import llm_project_name_async

            named: dict = {}
            project_name = await llm_project_name_async(owner_text, drive_root=drive_root, task_id=task_id, outcome=named)
            refusal = "" if project_name else (
                "project_naming_route_confirmation" if named.get("route_confirmation")
                else "project_naming_route_upgrade" if named.get("route_upgrade")
                else "project_naming_route_engine_scope" if named.get("route_engine_scope")
                else "project_naming_route_unavailable" if named.get("route_unavailable")
                else "project_name_unavailable")
            reason = "model_name"
        outcome = await run_sync_to_completion(
            move_task_to_project, drive_root, task_id, project_id, name=project_name, origin=origin, basis=basis,
            running=workers.RUNNING, pending=workers.PENDING, initiated_by="owner",
            automatic_name=not supplied_name, naming_refusal=refusal,
            adopt_work_room=not supplied_name and default, settings=settings,
        )
        if outcome["project"].get("created"):
            await run_in_threadpool(_emit_naming_reason, drive_root, task_id, project_name, reason)
        return JSONResponse({**outcome, "project": await run_in_threadpool(_answered_row, outcome["project"])})
    except ProjectAdmissionError as exc:
        return JSONResponse({"error": str(exc), "reason_code": exc.reason}, status_code=409)
    except Exception as exc:
        return json_exception(exc)


__all__ = [
    "api_fs_dirs",
    "api_project_delete",
    "api_project_folder",
    "api_project_from_task",
    "api_project_update",
    "api_projects_create",
    "api_projects_list",
    "api_projects_page",
    "api_projects_resolve_folder",
]
