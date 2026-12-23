"""Inspect and edit places and their circles through the same writers as the owner's Circles page."""
from __future__ import annotations

import json
from typing import Any
from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

# Frozen forced-finalization records still decode these wire outcomes.
PRESENCE_OUTCOMES = ("message", "silent", "tool_delivered", "deferred")
# What my human's word said elsewhere can order here: filing it, an activation, their own words leaving a place or circle.
_CITED_ACTS = ("add_note", "set_state", "remove_note", "disconnect", "edit_circle", "delete_circle")


def _configure_presence(ctx: ToolContext, action: str, place_id: str = "", owner_words: str = "", **params: Any) -> str:
    from ouroboros.dialogue_provenance import run_origin
    from ouroboros.knowledge import focus_signature
    from ouroboros.owner_citation import cited_owner_basis, note_text
    from ouroboros.owner_words import owner_words_contain
    from ouroboros import places
    from ouroboros.place_projection import circle_summary, places_view, place_view, connect_declared_place
    from ouroboros.place_words_history import earlier
    from ouroboros.presence_context import focus_owner_now
    from ouroboros.tool_access import canonical_data_root
    root = canonical_data_root(ctx)
    metadata = getattr(ctx, "task_metadata", {}) or {}
    owner_turn = (bool(getattr(ctx, "is_direct_chat", False)) and run_origin({"metadata": metadata})["owner_ingress"]
                  and metadata.get("wake_cause") != "focus" and metadata.get("initiator") != "consciousness")
    basis, refusal = cited_owner_basis(ctx, owner_words)  # their word for this act, wherever they said it
    if basis and action == "add_note" and params.get("text"):
        refusal = "with owner_words the note is that whole message; leave text out, or add your own note without owner_words."
    elif basis and not owner_turn and action not in _CITED_ACTS:
        refusal = f"owner_words serves {', '.join(_CITED_ACTS)}; leave it out for {action}."
    if refusal:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=f"ERROR: {refusal}"))
    words = params.get("description") if action == "set_description" else params.get("text")
    owner = owner_turn or bool(basis) and action in ("add_note", "set_state")  # an act is ordered by the turn or those words
    if basis and action == "add_note":
        params["text"] = note_text(ctx, basis)
    elif action in {"add_note", "set_description"} or (action in {"create_circle", "edit_circle"} and words is not None):
        owner = owner_turn and owner_words_contain(ctx, words)  # a text is signed by its composer
    author = places.AUTHOR_OWNER if owner else places.AUTHOR_OUROBOROS

    def by() -> dict:  # my human's words leave by their turn's act, or where their own words woke this focus now
        speaking = metadata.get("wake_cause") == "focus" and focus_owner_now(ctx)
        cited = {"owner_words": basis.get("msg_id") or basis["cited"]} if basis else {}
        return {"owner_turn": owner_turn or bool(basis), "writer": {**focus_signature(ctx), **cited},
                "owner_speaks_in": str((metadata.get("focus") or {}).get("place_id") or "") if speaking else ""}
    try:
        if action == "list":
            result = places_view(root)
        elif action == "inspect":
            records = places.place_records(root, persist_import=False)
            circle_id = "" if place_id else params.get("circle_id", "")
            try:
                previous = earlier(root, place_id, circle_id=circle_id)
            except places.PlaceError as exc:
                if exc.code != "place_history_unreadable":
                    raise
                previous = {"error": exc.code, "message": f"Earlier words could not be read: {exc}"}
            if circle_id:
                circle = records.circle(circle_id)
                if circle is None and not previous:
                    raise places.PlaceError("circle_not_found", "circle_id")
                result = {"circle_id": circle_id, "circle": circle_summary(circle) if circle else None,
                          "earlier": previous}
                if circle is None:
                    result["status"] = "This circle no longer exists."
            else:
                place = records.places.get(place_id)
                if place is None and not previous:
                    raise places.PlaceError("place_not_found", "place_id")
                result = {"place": place_view(root, place, records=records) if place else None,
                          "circle": records.circle_context(place_id), "earlier": previous}
                if place is None:
                    result.update(place_id=place_id, status="This place is not connected.")
        elif action == "connect":
            result = {"place": place_view(root, connect_declared_place(root, **params))}
        elif action == "create_circle":
            result = {"circle": circle_summary(places.create_circle(root, name=params.get("name"), text=words or "",
                                                                    model=params.get("model", ""), author=author))}
        elif action == "edit_circle":
            result = {"circle": circle_summary(places.edit_circle(
                root, params.get("circle_id"), author=author, expected_revision=params.get("expected_revision"),
                name=params.get("name"), text=words, model=params.get("model"), by=by()))}
        elif action == "delete_circle":
            result = places.delete_circle(root, params.get("circle_id"), author=author, by=by(),
                                          expected_revision=params.get("expected_revision"))
        else:
            saved = places.edit_place(root, place_id, action, author=author, by=by(), **params)
            result = {"place": place_view(root, saved)} if saved else {}
        return json.dumps({"ok": True, **result}, ensure_ascii=False)
    except (places.PlaceError, ValueError, TypeError) as exc:
        if getattr(exc, "code", "") == "place_activation_owner_only":
            return _publish_tool_result(ctx, ToolResult(status="blocked", code="RESOURCE_CONSTRAINT_BLOCKED",
                text="Only your human switches a place to Active: on its sheet, by a word in Main, or by owner_words naming "
                     "their message or press that asks for it. Propose it there."))
        if getattr(exc, "code", "") == "place_owner_words_owner_only":
            return _publish_tool_result(ctx, ToolResult(status="blocked", code="RESOURCE_CONSTRAINT_BLOCKED", text=(
                "⚠️ RESOURCE_CONSTRAINT_BLOCKED: place_owner_words_owner_only: these are your human's words; only they "
                "remove or replace them: in the app, by a word in Main, or speaking in that place themselves (a circle's "
                "words: in a place of that circle). Said elsewhere: name that message or press in owner_words. Else propose "
                "it there; words you wrote stay yours to change.")))
        blocked = getattr(exc, "code", "") in {"place_owner_confirmation_required", "place_history_unavailable"}
        return _publish_tool_result(ctx, ToolResult(status="blocked" if blocked else "error",
            code="RESOURCE_CONSTRAINT_BLOCKED" if blocked else "TOOL_ARG_ERROR",
            text=("⚠️ RESOURCE_CONSTRAINT_BLOCKED: " if blocked else "ERROR: ") + str(exc)))


def _cancel_presence_work(ctx: ToolContext, work_ref: str, reason: str = "") -> str:
    """Cancel work started from this presence binding (any of its conversations) or this turn's own tree."""

    from ouroboros.presence_authority import presence_caller_binding, presence_work_refusal
    from ouroboros.task_results import validate_task_id
    from ouroboros.tool_access import canonical_data_root
    from ouroboros.tools.join_ledger import _cancel_task

    try:
        task_id = validate_task_id(work_ref)
    except ValueError as exc:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(f"ERROR: PRESENCE_WORK_REF_INVALID: {exc}")))
    refusal = presence_work_refusal(ctx, task_id, drive_root=canonical_data_root(ctx), same_tree=True)
    # A speaker, or a root acting only for its binding: the binding authority decides, not speaker metadata.
    if refusal or presence_caller_binding(ctx) is None:
        return _publish_tool_result(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=(
            "ERROR: PRESENCE_WORK_NOT_CORRELATED: " + (refusal.split(": ", 1)[-1] or "this is not a presence task."))))
    return _cancel_task(ctx, task_id, reason)


def get_tools() -> list[ToolEntry]:
    return [ToolEntry(name="configure_presence", schema={
        "name": "configure_presence",
        "description": (
            'Inspect places/connector choices; edit state, wakes, notes, folder or model. Only my human '
            'activates a place or removes their words: on its sheet, by words in Main, or by a message or press of '
            'theirs that owner_words names. Propose it there. Only an owner-door turn '
            'confirms an owner account. Replace/remove superseded standing notes in the turn my human changes '
            'them. Safety reads current notes for host-identified places per call: when they allow or limit something '
            'in a place from elsewhere, file that message there whole with add_note and owner_words. Exact human words '
            "written in an owner-door turn carry their authorship; my summary stays my own. A place inherits its circle's "
            'words beside its own notes. create_circle/edit_circle take name, text and model. delete_circle '
            'preserves connections and notes. set_circle assigns place_id to one circle_id (empty clears). '
            'set_description sets a short purpose (empty clears, never a rule). Circle words follow note '
            "provenance. My human's restrictions apply throughout the circle, consent only where placed. list "
            "shows each circle's words once. Before acting elsewhere, inspect inherited words and model_route "
            '{value, layer}. Empty place model inherits circle then consciousness; empty circle model inherits '
            'consciousness. A folder is an address, not a fence. Use canonical account_id and conversation_id '
            "from the connector's tools, connection metadata or event route, not display labels; an actor ID is "
            'not necessarily a conversation ID. For connect, omitting account_id or conversation_id is admitted '
            'only by a generic unrestricted declaration: then empty account_id leaves the account scope '
            'unrestricted and empty conversation_id covers all conversations in that scope. contribution_id '
            'selects one ordinary published declaration of the connector; omitted, it selects the single '
            'non-projected one. Groups for your personal Telegram bot are connected in Circles. For '
            "confirm_owner_account/revoke_owner_account, omitted account_id inherits the place's account; empty "
            'targets only a confirmation with no account restriction. Connect starts Silent using the installed '
            "connector's declaration; disconnect keeps room history."
        ),
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["list", "inspect", "connect", "disconnect", "set_state",
                "add_wake", "remove_wake", "add_note", "remove_note", "set_working_folder", "set_model",
                "confirm_owner_account", "revoke_owner_account", "set_circle", "set_description",
                "create_circle", "edit_circle", "delete_circle"]},
            "place_id": {"type": "string"}, "connector": {"type": "string"},
            "contribution_id": {"type": "string", "description": "One ordinary published declaration id of the "
                                "connector for connect; omitted selects the single non-projected one."},
            "account_id": {"type": "string"}, "conversation_id": {"type": "string"},
            "state": {"type": "string", "enum": ["active", "silent", "paused"]},
            "fact": {"type": "string", "description": "A core wake fact or signal.<slug> declared by this live connector."},
            "text": {"type": "string"}, "note_id": {"type": "string"},
            "owner_words": {"type": "string", "description": "My human's word for this act: the row address of their "
                            "message or press, their exact words here, or the pressed label. With add_note: that whole message as their note."},
            "working_folder": {"type": "string"}, "model": {"type": "string"},
            "platform_actor_id": {"type": "string"}, "label": {"type": "string"},
            "circle_id": {"type": "string"}, "name": {"type": "string"}, "description": {"type": "string"},
            "expected_revision": {"type": "integer", "description": "The place's revision; for a circle action, the circle's."},
        }, "required": ["action"]},
    }, handler=_configure_presence, timeout_sec=30),
        ToolEntry(
            name="presence_cancel_work",
            schema={
                "name": "presence_cancel_work",
                "description": (
                    "Request cancellation of independent work started from this "
                    "place, in this or another of its conversations, of the owner's work begun "
                    "by answering one of its questions, or of this turn's own children. The result "
                    "is a request receipt, not proof the work stopped; work of another place or "
                    "the owner's other tasks is refused."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "work_ref": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["work_ref"],
                },
            },
            handler=_cancel_presence_work,
            timeout_sec=15,
        ),
    ]
