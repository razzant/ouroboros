"""Resolve authenticated connector events to host places; no behavior or tool ceiling."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from ouroboros.places import Place, PlaceError, place_records, resolve_place
from ouroboros.places_migration import complete_wake_import, finishing_declarations, import_unfinished
from ouroboros.presence_bindings import PresenceEndpoint


class PresenceAdmissionError(ValueError):
    def __init__(self, code: str, field: str, message: str = "") -> None:
        self.code, self.field = code, field
        super().__init__(message or f"{code}: {field}")


class WakeImportPending(PresenceAdmissionError):
    code = "wake_import_declarations_pending"
    retry_after = 60

    def __init__(self):
        super().__init__(self.code, "place", "This connector's wake declarations are not available yet. Retry this event.")


@dataclass(frozen=True)
class PresenceAdmission:
    """Frozen place choice; legacy fields remain readable for already-admitted work."""
    binding_id: str
    transport_skill: str
    origin: PresenceEndpoint
    destination: PresenceEndpoint
    behavior_skill: str = ""
    instructions: str = ""
    context_topics: tuple[str, ...] = ()
    model_slot: str = ""
    inline_max_rounds: int | None = None
    skill_content_hash: str = ""
    profile_fingerprint: str = ""
    state_fingerprint: str = ""
    selection_fingerprint: str = ""
    capability_ceiling: Any = None
    workspace_root: str = ""
    place: Place | None = None
    allowance: Mapping[str, Any] | None = None
    circle: Mapping[str, Any] | None = None  # circle words with both origins, and model, at admission
    # The words the place's live declarations give its facts (``presence_events.connector_fact_labels``), as a door read
    # them; a carrier takes the whole map from its seed, by value: display only, never a fact's meaning.
    fact_labels: Mapping[str, str] | None = None
    # The snapshot this admission read left its legacy connection's wake import unfinished
    # (``places_migration.import_unfinished``): only then may a captured arrival read the store again to finish it.
    unfinished_import: bool = False
    # The connection an owner_bot event arrived under (``telegram_owner_bot``), checked at the event door and again at
    # every re-admission of that event; None for every other place.
    connected_revision: int | None = None
    # What the event's own request asks (``presence_events.parse_handover``): to stop before a turn, or which later events
    # of the conversation, already recorded, a new author takes as its first mail (``place_intake.take_followers``).
    stop_after: str = ""
    followers: tuple[str, ...] = ()


def origin_outside(origin: PresenceEndpoint, provider: str, account_id: str, conversation_id: str, thread_id: str) -> bool:
    """Whether the event's provider coordinates fall outside this connection."""
    return (provider != origin.transport or account_id != origin.account_id
            or (origin.conversation_id != "*" and conversation_id != origin.conversation_id)
            or bool(origin.thread_id and thread_id != origin.thread_id))


def scoped_place(root, records, connector, binding_id, *, provider, account_id, conversation_id, thread_id, live_event,
                 connected_revision=None, owner_bot=None):
    """``(place, origin)`` an arrival of exactly these coordinates through ``connector`` meets in ``records`` (the
    place ``binding_id`` names, else the most specific one that admits it), else ``PresenceAdmissionError``: the event
    door's resolution, which the held-note relay repeats for the conversations a note links (``held_note_sources``).
    ``owner_bot``: the owner's own bot as the caller read it in the same pass (``None``: read here)."""
    from ouroboros.telegram_owner_bot import FEED_CONNECTOR, admits, is_owner_bot_place, owner_bridge_bot_id
    # The owner's own bot (A) enters only through its exact owner_bot place, named, never a broader or B place.
    owner_bot = (owner_bridge_bot_id(root) if owner_bot is None else owner_bot) if connector == FEED_CONNECTOR else ""
    if binding_id:
        place = next((p for p in records.places.values() if binding_id in (p.place_id, *p.legacy_binding_ids)), None)
        if place is not None and place.connector != connector:
            raise PresenceAdmissionError("presence_binding_wrong_transport", "binding_id")
    else:
        place = resolve_place(root, connector=connector, provider=provider, account_id=account_id,
                              conversation_id=conversation_id, thread_id=thread_id, places=records.places.values(),
                              owner_bot=owner_bot)
    if place is not None and not admits(place, account_id=account_id, conversation_id=conversation_id,
                                        thread_id=thread_id, owner_bot=owner_bot, named=bool(binding_id)):
        place = None
    if place is None:
        raise PresenceAdmissionError("place_not_connected", "place", "Add this place in Circles.")
    if connected_revision is not None and is_owner_bot_place(place) and place.connected_revision != connected_revision:
        raise PresenceAdmissionError("presence_origin_mismatch", "connected_revision")  # arrived under another connection
    if ((provider and place.provider != provider)
            or (place.account_id and account_id and place.account_id != account_id)
            or (place.conversation_id and conversation_id and place.conversation_id != conversation_id)
            or (place.thread_id and (provider or thread_id) and place.thread_id != thread_id)):
        raise PresenceAdmissionError("presence_origin_mismatch", "place")
    origin = PresenceEndpoint(place.provider, place.account_id or account_id, place.conversation_id or "*", place.thread_id)
    if live_event and origin_outside(origin, provider, account_id, conversation_id, thread_id):
        raise PresenceAdmissionError("presence_origin_mismatch", "place")
    return place, origin


def admit_presence_turn(*, drive_root: Path, authenticated_transport_skill: str, binding_id: str = "",
                        global_max_rounds: int | None = None, repo_path: str | None = None,
                        provider: str = "", account_id: str = "", conversation_id: str = "",
                        thread_id: str = "", live_event: bool = False, persist_import: bool = True,
                        connected_revision: int | None = None) -> PresenceAdmission:
    """Resolve a place and its circle from one snapshot. A live door previews the scope with persist_import=False
    until the event passes capture. Only its subsequent admission can finish the proven import. ``connected_revision``
    (the event door's, ``-1`` when the sender named none): an owner_bot place admits only at its current connection."""
    from ouroboros.telegram_owner_bot import is_owner_bot_place

    def read_place():
        records = place_records(drive_root, persist_import=persist_import)
        place, origin = scoped_place(drive_root, records, authenticated_transport_skill, binding_id, provider=provider,
                                     account_id=account_id, conversation_id=conversation_id, thread_id=thread_id,
                                     live_event=live_event, connected_revision=connected_revision)
        return records, place, origin

    try:
        records, place, origin = read_place()
        if live_event and persist_import and complete_wake_import(drive_root, records, place):
            # Completion used the current record under the lock. Read the resulting place and circle together.
            records, place, origin = read_place()
    except PlaceError as exc:
        raise PresenceAdmissionError(exc.code, exc.field, str(exc)) from exc
    destination = (PresenceEndpoint(**place.destination) if place.destination else
                   PresenceEndpoint(place.provider, place.account_id or account_id, conversation_id or place.conversation_id or "*", thread_id))
    return PresenceAdmission(binding_id=(place.legacy_binding_ids or (place.place_id,))[0],
                             transport_skill=place.connector, origin=origin, destination=destination,
                             instructions="\n\n".join(note.text for note in place.notes),
                             context_topics=place.context_topics, model_slot=place.model,
                             workspace_root=place.working_folder, place=place,
                             circle=records.circle_context(place.place_id),
                             unfinished_import=import_unfinished(records, place),
                             connected_revision=connected_revision if is_owner_bot_place(place) else None)


def admit_captured_wakes(root: Path, admission: PresenceAdmission, event) -> PresenceAdmission:
    """Only a captured, validated arrival can finish its legacy connection's wake import. It reads the store again
    only while its own snapshot left that import unfinished and a live declaration can finish it: a sealed import,
    or one with nothing published to apply, costs no read here (``decide_attention`` reads the current choices)."""
    if not admission.unfinished_import or not finishing_declarations(admission.place):
        return admission
    current = admit_presence_turn(drive_root=root, authenticated_transport_skill=admission.transport_skill,
                                  binding_id=admission.place.place_id, provider=event.provider,
                                  account_id=event.account_id, conversation_id=event.conversation_id,
                                  thread_id=event.thread_id, live_event=True,
                                  connected_revision=admission.connected_revision)
    return replace(current, fact_labels=admission.fact_labels, stop_after=admission.stop_after,
                   followers=admission.followers)


def switch_causes(drive_root: Path, *, include_channel: bool = False) -> tuple[str, str]:
    """(Place display, SSH startup) from one state projection. SSH keeps its saved On at boot, and needs a
    confirmed ordinary stop to start on Off. Neither result is the Presence attention gate."""
    from ouroboros.consciousness import PANIC_STOP, STOP_SOURCE_KEY
    from supervisor.consciousness_carriers import own_time_observation
    from supervisor.state import control_value, read_state

    projection = read_state(drive_root).projection()
    observation, server_saved_on = own_time_observation(drive_root, projection=projection)
    if observation in {"on", "panic"}:
        return observation, observation
    if observation != "off":
        return "unknown", "on" if include_channel and server_saved_on else "unknown"
    known, source = control_value(projection, STOP_SOURCE_KEY)  # an unconfirmed source names no Panic
    plain = "panic" if known and source == PANIC_STOP else "off"
    if not include_channel:
        return plain, plain
    from supervisor.panic_choice import start_needs_proof

    # The local veto tells Presence to listen only. The earlier saved On cannot tell SSH
    # why the clock is now Off; only a stopping reason confirmed by the existing reader can.
    enabled_known, enabled = control_value(projection, "bg_consciousness_enabled")
    return plain, start_needs_proof(projection) or (plain if enabled_known and enabled is False else "unknown")


def switch_cause(drive_root: Path, *, require_stop_source: bool = False) -> str:
    """The place's quiet words, or the distinct control reading for SSH startup."""
    plain, channel = switch_causes(drive_root, include_channel=require_stop_source)
    return channel if require_stop_source else plain


def assignment_hold(root: Any) -> str:
    """The veto for new linked work, independent of passive clock or SSH observations.
    Unreadable Panic input or its receipt holds work; unconfirmed saved stop provenance alone does not."""
    from ouroboros.consciousness import panic_blocks_wake
    from supervisor.panic_choice import start_needs_proof
    from supervisor.state import read_state

    try:
        if panic_blocks_wake(root, strict=True):
            return "panic"
    except (OSError, ValueError):
        return "panic_input_unreadable"
    return "panic" if start_needs_proof(read_state(root).projection()) == "panic" else ""


def linked_speech_switch_cause(drive_root: Path) -> str:
    """Saved control for the existing linked-speech gate; not a passive clock observation."""
    from ouroboros.consciousness import PANIC_STOP, STOP_SOURCE_KEY
    from supervisor.consciousness_carriers import own_time_observation
    from supervisor.state import control_value, read_state

    projection = read_state(drive_root).projection()
    observation, server_saved_on = own_time_observation(drive_root, projection=projection)
    if observation == "saved_on" or server_saved_on:
        return "on"  # speech uses the saved control; the place still cannot say the clock is running
    if observation == "off":
        known, source = control_value(projection, STOP_SOURCE_KEY)
        if known and source == PANIC_STOP:
            return "panic"
    return observation


def focus_enabled(drive_root: Path) -> bool:
    """Recheck the actual switch guard at the Host and again where the carrier starts."""
    from supervisor.consciousness_carriers import own_time_enabled

    return own_time_enabled(drive_root)


def focus_allowance(drive_root: Path) -> dict:
    from ouroboros.consciousness_allowance import allowance_window
    return allowance_window(drive_root)
