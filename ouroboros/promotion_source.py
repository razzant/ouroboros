"""Supervisor-side preparation of promoted conversation work, off its drain loop and before its queue row:
a source to attach or clone, and the one global note a start chose for the room it creates."""

from __future__ import annotations

import pathlib
from typing import Any, Tuple

from ouroboros.project_admission import ProjectAdmissionError, answers_to_name


def _source_project_name(source: str, is_git: bool) -> str:
    """The display name the source itself gives the id it chooses: a Git URL's repo name,
    else the source folder's own name."""
    from ouroboros.project_sources import derive_repo_dir_name

    return (derive_repo_dir_name(source) if is_git else pathlib.Path(source.rstrip("/")).name) or "project"


def _source_project_id(source: str, is_git: bool) -> str:
    from ouroboros.project_facts import project_id_from_display_name

    return project_id_from_display_name(_source_project_name(source, is_git))


def _source_not_this_project(pid: str, existing: dict, folder: str = "") -> str:
    """Why an id only the source chose is not this start's: the Project standing under it neither goes by
    the source's name nor, where ``folder`` is given, holds the source's folder (#6792)."""
    named = str(existing.get("name") or "").strip() or pid
    held = f" and does not hold {folder!r}" if folder else ""
    return (f"project_source_fence: {pid!r} is the id this source's name chose, but Project {pid!r} is "
            f"named {named!r}{held}; start again with project_name, or with that Project's project_id")


def resolve_promote_source(
    ctx: Any, source: str, project_id: str, *, project_name: str = "",
    admission_basis_out: dict | None = None, initial_choice: dict | None = None, by_name: bool = False,
    create_only: bool = False,
) -> Tuple[str, str, str | ProjectAdmissionError, str, bool]:
    """Attach/clone only after the supervisor has admitted an executor.

    Returns ``(workspace_root, note, error, effective_project_id,
    created_project)``. A ProjectAdmissionError carries its reason and detail; other failures stay text.
    Keeping this side effect on the authoritative handler
    side prevents a stale tool snapshot from cloning/registering a project
    after the worker pool was disabled but before the queued event was
    rejected. ``created_project`` is True only when THIS resolution registered
    the project row — the promote continuation carries it so the one
    workers-side ``project_started`` announce still fires for a creation that
    happened in this off-loop half (owner 2=A: it is the same agent-initiated
    promote flow). ``project_name`` is the display name the model gave: this
    half registers the row FIRST, and a later named ``create_project`` returns
    the existing row untouched, so a name withheld here is lost for good and
    the Project shows its id (``proj_<digest>`` for a non-Latin name). The same
    holds for ``initial_choice``, the model the start was allowed to name for it.
    ``by_name``: ``project_id`` was chosen from ``project_name``, so a room of another name is refused.
    ``create_only`` (the start chose a note for the room it creates): a row that stands already is another act's,
    refused before any clone or attachment and never written; one that appears later fails the registration below.
    An id only the source chose (no ``project_id``, no ``by_name``) takes an existing Project while that
    Project still goes by the source's name, or holds the source's folder; a renamed Project without the
    folder is another act's, and the start is refused asking for a name or an id instead (#6792).
    """
    from ouroboros.config import DATA_DIR, REPO_DIR
    from ouroboros.project_sources import clone_project_repo, valid_git_url, validate_attach_path
    from ouroboros.projects_registry import project_admission_view

    src = str(source or "").strip()
    pid = str(project_id or "").strip()
    drive_root = pathlib.Path(getattr(ctx, "DRIVE_ROOT", DATA_DIR))
    system_repo_dir = getattr(ctx, "REPO_DIR", getattr(ctx, "repo_dir", REPO_DIR))
    if not src:
        return "", "", "", pid, False
    is_git = valid_git_url(src)
    source_chosen = not pid  # the id is the source's own choice, not one a name or a person chose
    if source_chosen:
        pid = _source_project_id(src, is_git)
    chosen_from = project_name if by_name else ""
    try:
        basis = project_admission_view(drive_root, pid, allow_unregistered=True, chosen_from=chosen_from)
        existing = basis["project"]
    except ProjectAdmissionError as exc:
        return "", "", exc, pid, False
    except Exception as exc:
        return "", "", f"project_lookup_failed: {type(exc).__name__}: {exc}", pid, False
    lifecycle = str((existing or {}).get("lifecycle") or "active")
    if existing is not None and lifecycle != "active":
        return "", "", (f"project_routing_fence: {pid!r} is {lifecycle}; to start in a new project, "
                        "start again with project_name and without project_id"), pid, False
    # An id only the source chose takes an existing Project while that Project still goes by the
    # source's name; where the name no longer does, the source's folder decides it below, once the
    # folder is resolved, and otherwise the start asks for a name or an id (#6792). The admission
    # basis carries routing fields only, so the name the registry holds is read for this check.
    source_unanswered, source_row = False, existing
    if source_chosen and existing is not None:
        from ouroboros.projects_registry import get_reserved_project

        source_row = get_reserved_project(drive_root, pid, strict=True) or existing
        source_unanswered = not answers_to_name(source_row, _source_project_name(src, is_git))
    if source_unanswered and is_git:  # a clone has no folder of its own to match before it runs
        return "", "", _source_not_this_project(pid, source_row), pid, False
    if create_only and existing is not None:
        return "", "", f"conflict: another act registered project {pid!r}; nothing was cloned or attached", pid, False
    settings = None  # a new row's one settings read comes before its clone, which a refusal would leave behind
    if existing is None:
        from ouroboros import config
        from ouroboros.settings_integrity import SettingsDocumentUnknown

        try:
            settings = config.load_settings(strict=True)
        except SettingsDocumentUnknown as exc:
            return "", "", f"register: {type(exc).__name__}: {exc}", pid, False
    if is_git:
        if str((existing or {}).get("working_dir") or "").strip():
            return "", "", (
                f"conflict: project {pid!r} already has folder {existing.get('working_dir')}; "
                "use another project id or omit source"
            ), pid, False
        cloned, code, detail = clone_project_repo(src, pid, drive_root=drive_root, system_repo_dir=system_repo_dir)
        if code:
            return "", "", f"{code}: {detail}", pid, False
        folder, provenance, clone_url = cloned, "cloned", src
        note = f"cloned {src} -> {cloned}"
    else:
        from ouroboros.workspace_admission import WorkspaceRootError, validate_project_workspace

        resolved, err = validate_attach_path(
            src, system_repo_dir=system_repo_dir, drive_root=drive_root,
        )
        if err:
            return "", "", f"attach: {err}", pid, False
        try:
            resolved = validate_project_workspace(
                resolved, system_repo_dir=system_repo_dir, drive_root=drive_root,
            )
        except WorkspaceRootError as exc:
            return "", "", f"attach: {exc}", pid, False
        folder, provenance, clone_url = str(resolved), "attached", ""
        note = f"attached {resolved}"
    prior_wd = str((existing or {}).get("working_dir") or "").strip()
    if source_unanswered:
        if prior_wd != folder:  # the Project neither goes by the source's name nor holds its folder
            return "", "", _source_not_this_project(pid, source_row, folder), pid, False
    elif prior_wd and prior_wd != folder:
        return "", "", (
            f"conflict: project {pid!r} already has folder {prior_wd}; use another project id "
            "or omit source"
        ), pid, False
    retained = f"; the prepared folder remains at {folder}" if is_git else ""
    try:
        from ouroboros.projects_registry import PROJECT_NAME_MAX, create_project, update_project, project_admission_basis
        from ouroboros.utils import utc_now_iso

        name = str(project_name or "").strip()
        if len(name) > PROJECT_NAME_MAX:
            name = ""  # by-name creation derives the label from chosen_from; explicit ids retain the old fallback
        source_facts = dict(provenance=provenance, clone_url=clone_url, trusted_at=utc_now_iso())
        chosen = create_project(drive_root, pid, name=name, working_dir=folder, origin="promote_chat_to_task",
                                admission_basis=basis, initial_choice=initial_choice, settings=settings,
                                chosen_from=chosen_from, **source_facts)
        created = bool(chosen.get("created"))
        if existing is None and not created:
            raise RuntimeError("Project appeared during source preparation")
        # A new row already carries the folder and source facts. On replay, a repeated
        # attachment keeps its original provenance/trust, without rereading a different basis.
        if not created and (chosen.get("working_dir") != folder or
                            str(chosen.get("provenance") or "").strip() in ("", "none")):
            chosen = update_project(  # ``source=`` chooses the Project's folder, so it ends a recorded No folder
                drive_root, pid, admission_basis=basis, chosen_from=chosen_from,
                working_dir=folder, no_folder=None, **source_facts,
            )
    except ProjectAdmissionError as exc:
        return "", "", ProjectAdmissionError(exc.reason, f"{exc}{retained}", exc.lifecycle), pid, False
    except Exception as exc:
        return "", "", f"register: {type(exc).__name__}: {exc}{retained}", pid, False
    if admission_basis_out is not None:
        admission_basis_out.update(project_admission_basis(pid, chosen, frozen=True))
    return folder, note, "", pid, created


def folder_is_explicit(evt: dict) -> bool:
    """A start that names its folder, or none, never depends on its room's default (a ``frozen`` admission basis)."""
    from ouroboros.workspace_admission import WORKSPACE_NONE

    return (bool(str(evt.get("workspace_root") or "").strip())
            or str(evt.get("workspace") or "").strip().lower() == WORKSPACE_NONE)


def _way_on(project_id: str, room: str, topic: str) -> str:
    """The ordinary calls that finish what a refusal left; harmless where part of the claim landed already. A write
    without ``scope`` would go to the shelf of the caller's own Project."""
    return (f"To go on, read that note as it stands (knowledge_read(topic={topic!r}, scope='global')), send its YAML "
            f"claims list alone, {room} added and its other names kept, with knowledge_write(topic={topic!r}, "
            "scope='global', mode='edit', expected_revision=<the revision just read>), then "
            f"start_task(project_id={project_id!r}) without claim_note")


def _room_taken(root: Any, project_id: str, chosen_from: str, topic: str) -> str:
    """Why Project ``project_id`` cannot be the room this start creates, with the standing room's address; ``""`` while
    none stands. A read: that room is another act's and stays as it is. ``chosen_from`` is the name that chose the id:
    a room there with another name is not the one meant, so nothing is offered for it."""
    from ouroboros.projects_registry import project_admission_view

    try:
        project = project_admission_view(root, project_id, allow_unregistered=True, chosen_from=chosen_from)["project"]
    except ProjectAdmissionError as exc:
        return str(exc).rstrip(".")
    except Exception as exc:
        return f"the Project registry cannot be read ({type(exc).__name__}: {exc})"
    if project is None:
        return ""
    if project["lifecycle"] != "active":
        return (f"Project id {project_id!r} is reserved by a {project['lifecycle']} Project; to start in a new Project, "
                "start again with project_name and without project_id")
    room = f"room:{project['chat_id']}"
    return (f"Project {project_id!r} is already registered as {room}, and claim_note links only the room its own start "
            f"creates. {_way_on(project_id, room, topic)}")


def _written_claims(note: Any) -> list:
    written = note.metadata.get("claims")
    return [] if written is None else written if isinstance(written, list) else [written]


def _unfit(chosen: dict, note: Any, recorded: Any) -> str:
    """Why the chosen note, as it stands, cannot take one more claim, or ``""``.

    The claim is written as the note's whole ``claims`` list, and every name of that list becomes recorded
    (``knowledge_versions.prepare_claim_write``): a name standing in the YAML that is not among the ``recorded`` ones
    would be published with it, so it refuses here and stays its author's to settle."""
    topic = chosen["topic"]
    if note is None:
        return f"there is no global note {topic!r}"
    if note.parse_error:
        return f"the YAML of note {topic!r} does not parse"
    if note.state != "active":
        return f"note {topic!r} is archived"
    if note.revision != chosen["expected_revision"]:
        return f"note {topic!r} is now revision {note.revision}, not the one you chose; read it again"
    if unrecorded := [name for name in _written_claims(note) if name not in recorded]:
        return (f"the claims of note {topic!r} hold {unrecorded!r}, which no write recorded, and this start would "
                "record them too; settle that list with knowledge_write first")
    return ""


def _chosen_note(root: Any, chosen: dict) -> Tuple[Any, str]:
    """``(the chosen note as read now, "")``, or why it cannot be linked. A read, outside the shelf's lock."""
    from ouroboros import knowledge

    try:
        address = knowledge.shelf_spelling(knowledge.resolve_knowledge_address(root, chosen["topic"], "global"))
        note = knowledge.read_knowledge_note(address)
        recorded = list(knowledge.active_claims(root, inventory=(knowledge.note_descriptor(note),), strict=True))
    except FileNotFoundError:
        return None, _unfit(chosen, None, ())
    except (OSError, ValueError) as exc:
        return None, f"global note {chosen['topic']!r} cannot be read ({type(exc).__name__}: {exc})"
    return note, _unfit(chosen, note, recorded)


def claim_refusal(root: Any, project_id: str, chosen: dict, chosen_from: str) -> str:
    """Why this start cannot create Project ``project_id`` and link its chosen note, or ``""``. Reads only: the tool
    asks before it sends the start, the preparation again before it creates anything."""
    return _room_taken(root, project_id, chosen_from, chosen["topic"]) or _chosen_note(root, chosen)[1]


def _claim_room(root: Any, room: str, chosen: dict, author: dict) -> Tuple[Any, str]:
    """One ordinary write of ``room`` into the chosen note's claims, as the turn that chose it: ``(the note as that
    write left it, "")`` or ``(None, why its claim is not confirmed)``.

    The writer checks the chosen revision and the claims recorded last again under the shelf lock, in the one journal
    read its own claims take: an edit that came in between is kept, and bytes that came back after one still answer to
    those claims."""
    import yaml

    from ouroboros import knowledge

    try:
        note, why = _chosen_note(root, chosen)
        if why:
            return None, why
        written = _written_claims(note)
        claims = yaml.safe_dump({"claims": list(dict.fromkeys([*written, room]))}, allow_unicode=True)
        result = knowledge.write_knowledge_note(
            note.address, f"---\n{claims}---\n", "edit", note.revision, str(author.get("task_id") or ""),
            writer="turn", route=author.get("route"), focus=author.get("focus"), expected_claims=written,
            reason="start_task claim_note: the room this start created")
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if result.ok and result.claims is not None and room in result.claims.active:
        return result.current, ""
    if result.reason == "publication_incomplete":  # part of it may stand: what the writer saw of the note afterwards
        seen = "cannot be read now" if result.current is None else f"now lists {_written_claims(result.current)!r}"
        return None, f"its write ended {result.reason}: its YAML {seen}, and no record of that claim is confirmed"
    if result.reason in ("edit_source_missing", "revision_conflict", "claims_conflict"):  # another write came first
        return None, _unfit(chosen, result.current, result.claims.recorded if result.claims is not None else ())
    return None, result.reason


def _register_room(root: Any, project_id: str, evt: dict, basis: dict, chosen_from: str) -> str | ProjectAdmissionError:
    """Register the room of a start without a source, the row its admission would register, earlier: ``""``, or why no
    room is this act's own. A row that stands already is another act's and stays as it is."""
    from ouroboros.projects_registry import create_project, project_admission_basis, project_admission_view

    frozen = folder_is_explicit(evt)
    try:
        row = create_project(
            root, project_id, name=str(evt.get("project_name") or ""), origin="promote_chat_to_task",
            admission_basis=project_admission_view(
                root, project_id, allow_unregistered=True, frozen=frozen, chosen_from=chosen_from),
            initial_choice=(evt.get("metadata") or {}).get("room_choice"), chosen_from=chosen_from)
    except ProjectAdmissionError as exc:
        return exc
    except Exception as exc:
        return f"register: {type(exc).__name__}: {exc}"
    if not row["created"]:
        return f"conflict: another act registered project {project_id!r}"
    basis.update(project_admission_basis(project_id, row, frozen=frozen))
    return ""


def prepare_promotion(ctx: Any, evt: dict) -> dict:
    """The start's continuation once its source is resolved and its chosen note claims the room it creates.

    Runs on this start's own thread, after its executor and intent are admitted and before its queue row exists: the
    first request already reads the claim, and no other start waits for a clone or for the shelf's lock. The registered
    row rides on as the admission basis. A start with a chosen note only creates: a room of another act is neither
    linked nor written, its folder included. A refusal stops this start alone and names the standing room's address,
    a clone left behind and the way on. Only a confirmed claim leaves ``_opening_claim`` (the note's canonical topic
    and the registered room's chat id), which the work's first request must still find in force (``held_notes``)."""
    from ouroboros.config import DATA_DIR

    root = pathlib.Path(getattr(ctx, "DRIVE_ROOT", DATA_DIR))
    source, pid, chosen = str(evt.get("source") or "").strip(), str(evt.get("project_id") or ""), evt.get("claim_note")
    name, by_name = str(evt.get("project_name") or ""), bool(evt.get("project_by_name"))
    chosen_from = name if by_name else ""
    ready, basis = {**evt, "_source_prepared": True}, {}
    if (evt.get("_staged_files") or {}).get("refusal"):
        return ready  # its admission refuses it by those files (``worker_promotion.stage_ahead``): nothing is created

    def refused(detail: str, reason: str = "note_claim_unrecorded") -> dict:
        return {**ready, "_source_reason": reason, "_source_error": detail}

    if chosen and (why := claim_refusal(root, pid, chosen, chosen_from)):
        return refused(f"nothing was created: {why}")
    if source:
        folder, prepared, error, pid, created = resolve_promote_source(
            ctx, source, pid, project_name=name, admission_basis_out=basis, by_name=by_name,
            initial_choice=(evt.get("metadata") or {}).get("room_choice"), **({"create_only": True} if chosen else {}))
        if folder and not str(evt.get("workspace_root") or "").strip():
            ready["workspace_root"] = folder
    else:  # only a chosen note brings a start without a source here
        prepared, error = "", _register_room(root, pid, evt, basis, chosen_from)
        created = not error
    ready.update(project_id=pid, _source_note=prepared, _source_error="", _source_created=bool(created))
    if basis:
        ready["_project_admission"] = basis
    if error:
        said, taken = str(error), _room_taken(root, pid, chosen_from, chosen["topic"]) if chosen else ""
        if taken:  # that room's address beside what is left of this start
            return refused(said if taken in said else f"{said}; {taken}")
        return refused(said, error.reason if isinstance(error, ProjectAdmissionError)
                       else "project_source_error" if source else "project_registration_failed")
    if not chosen:
        return ready
    chat_id = basis["project"]["chat_id"]  # this start's own room: any other row was refused above
    room = f"room:{chat_id}"
    linked, why = _claim_room(root, room, chosen, evt.get("claim_author") or {})
    fact = "; ".join(filter(None, (prepared, f"this start registered Project {pid!r} as {room}")))
    if linked is None:
        return refused(f"{fact}, but note {chosen['topic']!r} is not confirmed to claim it: {why}. "
                       + _way_on(pid, room, chosen["topic"]))
    topic = linked.address.topic
    ready.update(_source_note=f"{fact}; note {topic!r} claims {room} (revision {linked.revision})",
                 _opening_claim={"topic": topic, "chat_id": chat_id})
    return ready


__all__ = ["claim_refusal", "folder_is_explicit", "prepare_promotion", "resolve_promote_source"]
