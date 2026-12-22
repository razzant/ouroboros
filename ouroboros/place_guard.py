"""Dispatch-time refusals that follow from tool effects and place state.

The protected dispatch guard (``registry_guards._capability_resource_guard_result``)
asks ``dispatch_refusal`` once per call, the way it asks
``consciousness_authority.observe_argument_refusal``. Three rules live here:

* Advises (stored ``observe``): an extension or MCP call whose effect is not a
  declared read is refused, declared or not.
* Silent / Paused: every non-read effect aimed at such a place is refused
  from every focus (Main, tasks, schedules, wakes). A connector write whose
  target cannot be attributed is refused while any of that connector's places
  is Silent or Paused, and the reason says so. An explicit account outside all
  applicable place scopes is attributable without becoming a place.
* One author per conversation: a competing send is refused before dispatch.
  The refusal identifies the author and asks the caller to reconsider the
  reply in light of the conversation after release.

A call reaches places through its declared target and its declared groups
(``tool_effects.touched_addresses``), resolved once here (``_call_destinations``)
for every reader: each group address alone, with its group's effect and match,
so a write or read beside words is never speech; a grouped row's own destination
is its conversation, else its account, while its other targets are its audience;
a call whose addresses cannot be read is refused whole. Place lookup and lease
ownership belong to their stores.

The Official Telegram private-reply condition adds destination evidence, not permission.
"""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Mapping

from ouroboros import places, conversation_lease
from ouroboros.presence_bindings import conversation_key
from ouroboros.tool_effects import (EFFECT_GESTURE, EFFECT_MESSAGE, EFFECT_READ, ToolEffect, argument_value,
                                    bound_declaration, connector_of, effect_of, target_values, thread_pairs,
                                    touched_addresses)
from ouroboros.tool_policy import miss_form, miss_label

_PREFIX = "⚠️ RESOURCE_CONSTRAINT_BLOCKED: "
PLACE_BINDING_VERSION = 1
# Built-ins whose ``place_id`` names the place their words land in: the automatic reply (also a letter root's answer
# and question, ``peer_letters.admit_words``), a work letter (``delegate_to_ouroboros``), and a standalone message
# (``message_ouroboros``) to my human's linked Ouroboros.
_ADDRESSED_WORDS = frozenset({"place_reply", "delegate_to_ouroboros", "message_ouroboros"})
_DELIVERY_TARGET_FIELDS = ("provider", "account_id", "conversation_id", "thread_id")


def _metadata(ctx: Any) -> Mapping[str, Any]:
    value = getattr(ctx, "task_metadata", {})
    return value if isinstance(value, Mapping) else {}


def _drive_root(ctx: Any) -> Any:
    return (_metadata(ctx).get("budget_drive_root") or getattr(ctx, "budget_drive_root", "")
            or getattr(ctx, "drive_root", None))


def _counted_accounts(ctx: Any) -> Mapping[str, Any]:
    """The owner accounts each place counts now (``places.place_owner_accounts``): a sending identity reads as my
    human's wherever their bot or app confirms them; {} when the places cannot be read (each place's own rows)."""
    try:
        return places.place_owner_accounts(_drive_root(ctx)) if _drive_root(ctx) else {}
    except places.PlaceError:
        return {}


class _PlacesUnreadable(RuntimeError):
    """The place store needs repair; a connector's writes cannot be attributed."""


def _declares_place(connector: str, ext_tool: Any = None) -> bool:
    """Whether this skill's publication declares a place (it is a connector): the one a bound call was read with."""
    from ouroboros.extension_registry_state import live_contribution_projection

    if (bound := bound_declaration(ext_tool)) is not None:
        return bool(bound.get("provides_place"))
    return any(row.get("provides") == "place" and row.get("skill") == connector
               for row in live_contribution_projection())


@dataclass
class _Reach:
    """One place a call reaches: the effects landing there, how (``target``: the declared target; ``account``: a
    grouped row's account-level operation, which names no conversation; ``touches``: a group) and the typed routes
    ``(provider, account, conversation, thread)`` of the call's own effect there (where words land, for a message)."""

    place: Any
    account: str = ""
    effects: set = field(default_factory=set)
    via: set = field(default_factory=set)
    routes: list = field(default_factory=list)

    @property
    def keys(self) -> list:  # encoded from the routes, never parsed back into them
        return list(dict.fromkeys(conversation_key(*route) for route in self.routes))


@dataclass
class _CallReach:
    """Where one call lands, resolved once (``_call_destinations``) for every reader."""

    effect: ToolEffect
    targets: dict
    touches: tuple = ()
    reaches: dict = field(default_factory=dict)  # (place_id, account) -> _Reach, in the order reached
    touched: dict = field(default_factory=dict)  # TouchAddress -> the place_id it reached
    siblings: list = field(default_factory=list)
    attributable: bool = True
    problem: str = ""

    def reach(self, place: Any, effect: str, via: str, account: str, routes: list) -> None:
        found = self.reaches.setdefault((place.place_id, account), _Reach(place, account))
        found.effects.add(effect)
        found.via.add(via)
        found.routes.extend(route for route in routes if route not in found.routes)


def _call_destinations(ctx: Any, name: str, args: Mapping[str, Any], ext_tool: Any, is_mcp: bool, *, witnesses=None) -> _CallReach:
    """Resolve each recipient and each group address separately, so an Active To never hides a Silent Cc and no
    address borrows another's account, thread or route. A call declared by its connector
    as delivering words (``sends.when``) is a ``message`` here, routed by that declaration's selectors and groups."""
    effect = effect_of(name, ext_tool=ext_tool, is_mcp=is_mcp, ctx=ctx, args=args)
    targets = target_values(effect, args)
    touches, problem = touched_addresses(effect, args)
    call = _CallReach(effect, targets, touches, problem=effect.problem or problem)
    connector, root = connector_of(name, ext_tool), _drive_root(ctx)
    if call.problem or not connector or root is None:
        return call
    from ouroboros.telegram_owner_bot import owner_bot_of
    # Only telegram-bot's calls name the A/B fence (A while the bridge may run here); other connectors have no owner_bot
    # place, so their lookups keep their earlier answers exactly.
    owner = owner_bot_of(root, connector)
    fence = {"owner_bot": owner} if owner else {}
    try:
        call.siblings = places.places_of_connector(root, connector)
    except places.PlaceError as exc:
        # An unreadable place store never blocks skills that connect no place; a
        # connector's writes wait for the repair (``dispatch_refusal`` names it).
        if not _declares_place(connector, ext_tool):
            return call
        raise _PlacesUnreadable(str(exc)) from exc
    pairs, problem = _target_pairs(effect, targets, None)
    if problem and call.siblings and effect.effect != EFFECT_READ:
        call.problem = problem  # independent room and thread lists do not name pairs; a read still reads
        return call
    destinations = _target_destinations(effect, targets, pairs, args)
    call.attributable = bool(destinations)
    lookup = places.place_for_target if witnesses is None else partial(
        places.place_for_target, snapshot=call.siblings, witnesses=witnesses)
    for via, destination in destinations or [("target", targets)]:
        place, known = lookup(root, connector=connector, targets=destination,
                              conversation=effect.conversation, thread=effect.thread, **fence)
        call.attributable = call.attributable and known
        if place is not None:
            account = _call_account(ctx, place, *(destination if via == "account" else targets).get("account_id", [])[:1])
            answered = destination if pairs or effect.touches else targets
            call.reach(place, effect.effect, via, account, _conversation_routes(place, effect, answered, account_id=account))
    _reach_addresses(call, root, connector, ctx, owner_bot=owner, lookup=lookup)
    return call


def _target_destinations(effect: ToolEffect, targets: Mapping[str, list[str]], pairs: list[tuple[str, str]],
                         args: Mapping[str, Any]) -> list[tuple[str, dict]]:
    """Bind each explicit conversation/thread pair before matching. Ungrouped rows keep their other target
    selectors; grouped rows with a conversation selector leave those to the groups as audience, and with no named
    conversation act in the account they name (else keep only routing)."""
    routing = {key: targets[key] for key in ("account_id", effect.conversation, effect.thread) if key in targets}
    keys = effect.targets or (effect.conversation,)
    pair_keys = {effect.conversation, effect.thread}
    primary = effect.touches or pair_keys.intersection(keys)
    if effect.touches:
        keys = () if effect.conversation else tuple(key for key in keys if key not in {"account_id", effect.thread})
    elif pairs:
        keys = tuple(key for key in keys if key not in pair_keys)
    variants = [{**routing, key: [value]} for key in keys for value in targets.get(key, [])]
    if pairs:
        bases = [routing, *(row for row in variants if row != routing)] if primary or not variants else variants
        return [("target", {**base, effect.conversation: [room], **({effect.thread: [topic]} if effect.thread else {})})
                for room, topic in pairs for base in bases]
    if variants or not effect.touches:
        return [("target", row) for row in variants]
    account = targets.get("account_id") or [
        str(value).strip() for value in (argument_value(args, "account_id"),)
        if type(value) in (str, int) and str(value).strip()]
    return [("account", {**routing, "account_id": account})] if account else [("target", routing)]


def _reach_addresses(call: _CallReach, root: Any, connector: str, ctx: Any, provider: str = "", *,
                     as_routed: bool = False, owner_bot: str | None = None, lookup=None) -> None:
    """Each group address alone, by its group's ``match``: ``scope`` meets the destination matcher (inside an
    account's places an address none of them covers stays unknown, its account named or not; one outside every
    place's account is no place's), ``exact`` only a place naming it (none: a known absence). ``as_routed`` (an
    automatic reply's addresses) keeps each address's account, its route's, blank included, never inferring one.
    ``owner_bot``: the A/B fence the caller already read (``telegram_owner_bot.owner_bot_of``), else read here."""
    from ouroboros.telegram_owner_bot import owner_bot_of
    owner = owner_bot_of(root, connector) if owner_bot is None and call.touches else owner_bot or ""
    fence = {"owner_bot": owner} if owner else {}
    for address in call.touches:
        target = {"conversation_id": [address.conversation], **({"account_id": [address.account]} if address.account
                                                                else {}),
                  **({"thread_id": [address.thread]} if address.thread else {})}
        place, known = (lookup or places.place_for_target)(root, connector=connector, targets=target,
            conversation="conversation_id", thread="thread_id", provider=provider, match=address.match, **fence)
        if address.effect != EFFECT_READ:
            call.attributable = call.attributable and known
        if place is not None:
            account = address.account if as_routed else _call_account(ctx, place, address.account)
            call.touched[address] = place.place_id
            call.reach(place, address.effect, "touches", account, [_route(place, account, address.conversation,
                                                                          address.thread)] if address.effect == call.effect.effect else [])


def _reply_addresses(call: _CallReach, ctx: Any, args: Mapping[str, Any], root: Any, place: Any) -> str:
    """The automatic final's further addresses: its selected anchor's literal ``message.reply_targets``, which the
    reply's subject carries as ``reply_anchor``, each met by its own match in the reply's verified route
    (``_reply_route``); why they cannot be read, else ``""``. A subject without them adds none (the legacy boundary)."""
    from ouroboros.presence_events import reply_targets

    anchor = args.get("reply_anchor")
    if anchor is None:
        return ""
    try:
        if not isinstance(anchor, Mapping):
            raise ValueError("reply_anchor must be an object")
        entries = reply_targets(anchor) or ()
    except ValueError as exc:
        return str(exc)
    provider, account = _reply_route(place, args.get("destination"))
    call.touches = _reply_touches(entries, account)
    _reach_addresses(call, root, place.connector, ctx, provider, as_routed=True)
    return ""


def _reply_route(place: Any, destination: Any) -> tuple[str, str]:
    """The provider and account an automatic reply and its further addresses live in: its verified route, the retained
    destination the reply goes to (``Place.destination`` where the place has one, else its own scope), never the
    source event's account; the connector is the reply place's. An unnamed or wildcard account is any account."""
    route = destination if isinstance(destination, Mapping) else {}
    account = str(route.get("account_id") or "")
    return str(route.get("transport") or "") or place.provider, "" if account == "*" else account


def _reply_touches(entries: Any, account: str) -> tuple:
    from ouroboros.tool_effects import TouchAddress

    return tuple(TouchAddress(entry["effect"], entry["conversation"], account, entry.get("thread", ""), "reply_targets",
                              entry["match"]) for entry in entries)


def reply_address_hold(root: Any, place: Any, destination: Any, addresses: Mapping[str, Any] | None) -> str:
    """Why the automatic reply's further addresses (``place_reply.reply_addresses``) hold it now, ``""`` when none
    does: one meeting a Silent or Paused place by its match, or one the scope matcher cannot attribute while a place
    of the connector is Silent or Paused, the rule its dispatch would meet. Resolved now, never from stored states."""
    if not addresses or not addresses.get("reply_targets"):
        return ""
    provider, account = _reply_route(place, destination)
    call = _CallReach(ToolEffect(effect="", source="builtin"), {}, _reply_touches(addresses["reply_targets"], account))
    _reach_addresses(call, root, place.connector, None, provider, as_routed=True)
    for reach in call.reaches.values():
        if reach.place.state in (places.STATE_SILENT, places.STATE_PAUSED):
            return f"Reply held: {reach.place.label or reach.place.place_id} is {reach.place.state.title()}"
    blocked = [] if call.attributable else [other for other in places.places_of_connector(root, place.connector)
                                            if other.state in (places.STATE_SILENT, places.STATE_PAUSED)]
    if blocked:
        return ("Reply held: an address it reaches cannot be attributed while "
                + ", ".join(other.label or other.place_id for other in blocked) + " is Silent or Paused")
    return ""


def _route(place: Any, account: str, conversation: str, thread: str) -> tuple[str, str, str, str]:
    return place.provider, account or place.account_id, conversation, thread


def _target_pairs(effect: Any, targets: Mapping[str, list[str]], place: Any) -> tuple[list, str]:
    """The declared target's conversations, each with its own thread (``tool_effects.thread_pairs``); the place's
    own conversation when the call names none (``place`` None: only whether they pair)."""
    named = targets.get(effect.conversation, []) if effect.conversation else []
    threads = targets.get(effect.thread, []) if effect.thread else []
    same = bool(named) and bool(effect.thread) and effect.thread == effect.conversation
    own = [place.conversation_id] if place is not None and place.conversation_id else []
    return thread_pairs(named or own, threads, same_argument=same)


def _conversation_routes(place: Any, effect: Any, targets: Mapping[str, list[str]], *, account_id: str = "") -> list:
    return [_route(place, account_id, conversation, thread) for conversation, thread in _target_pairs(effect, targets, place)[0]]


def _call_account(ctx: Any, place: Any, account: str = "") -> str:
    if account or place.account_id not in {"", "*"}:
        return account or place.account_id
    presence = _metadata(ctx).get("presence") or {}
    event = presence.get("event") or {}
    return str(event.get("account_id") or "") if presence.get("transport_skill") == place.connector else ""


def dispatch_refusal(ctx: Any, name: str, args: Mapping[str, Any], *, ext_tool: Any = None,
                     is_mcp: bool = False) -> str:
    """The refusal text for this call, ``""`` to allow. A name that is no bare token is named by its length and
    followed by the call's form (``miss_form``): what made it no bare token is most often the call's own values."""
    from ouroboros.consciousness_authority import is_observe_origin

    label, form = miss_label(name), miss_form(name)
    try:
        call = _call_destinations(ctx, name, args, ext_tool, is_mcp)
    except _PlacesUnreadable as exc:
        effect = effect_of(name, ext_tool=ext_tool, is_mcp=is_mcp, ctx=ctx, args=args)
        if effect.effect == EFFECT_READ and not is_observe_origin(_metadata(ctx)):
            return ""
        return (_PREFIX + f"The place records need repair, so {label} cannot be attributed to a place: {exc}. "
                f"Writes through this connector wait until Circles can read them again.{form}")
    effect = call.effect
    if call.problem:
        repair = ("Its connector's declaration needs a fix (CREATING_SKILLS, \"Declaring a place, tool effects and "
                  "an icon\"), published again, before it runs." if effect.problem else
                  "Call it again with each address argument as declared (string ids; one account and one thread "
                  "beside each list of conversations), or split it.")
        return _PREFIX + f"Where {label} lands cannot be read: {call.problem}. Nothing ran. {repair}{form}"
    if not effect.effect:
        return ""
    if is_observe_origin(_metadata(ctx)) and not (effect.declared and effect.effect == EFFECT_READ):
        return (_PREFIX + f"Advises permits only declared reads from connectors and MCP; {label} may change something "
                f"outside. Use a declared read tool, or change Consciousness to Acts or Changes itself.{form}")
    if effect.effect == EFFECT_READ:
        return ""
    for reach in call.reaches.values():
        place = reach.place
        if reach.effects - {EFFECT_READ} and place.state in (places.STATE_SILENT, places.STATE_PAUSED):
            return (_PREFIX + f"{place.label or place.place_id} is {place.state.title()}; {label} cannot write there. "
                    f"Change its state in Circles or with configure_presence before writing there.{form}")
    from ouroboros.telegram_owner_bot import is_owner_bot_place
    # An exact owner_bot place (the owner's own bot) never blocks an unattributable call of the connector's separate
    # bot: a new Silent group of A is not a hold on B's omitted-account writes. A reached owner_bot place still holds
    # its own writes above.
    blocked = [place for place in call.siblings
               if place.state in (places.STATE_SILENT, places.STATE_PAUSED) and not is_owner_bot_place(place)]
    if not call.attributable and blocked:
        labels = ", ".join(place.label or place.place_id for place in blocked)
        return (_PREFIX + f"The destination of {label} cannot be attributed while {labels} is Silent or Paused. "
                "Use a tool with declared, attributable targets or change the state in Circles "
                f"or with configure_presence.{form}")
    if effect.effect == EFFECT_MESSAGE:
        return _author_refusal(ctx, name, args, call)
    if effect.effect == EFFECT_GESTURE:
        _note_own_gesture(ctx, name, args, call, connector_of(name, ext_tool))
    return ""


def _author_refusal(ctx: Any, name: str, args: Mapping[str, Any], call: _CallReach) -> str:
    """One author per conversation for words: another live turn's conversation names its author; this run's own
    sends there are noted (``_note_response_call``). Only where the words land holds an author: a group's write or
    read beside them takes none. A lease names the author; it says nothing about a reachable note target."""
    keys = []
    for reach in call.reaches.values():
        for key in reach.keys:
            author = conversation_lease.live_author(key, drive_root=_drive_root(ctx))
            if author and author != getattr(ctx, "task_id", None):
                place = reach.place
                return (_PREFIX + f"Task {author} is authoring this conversation in {place.label or place.place_id}. "
                        "This call sent nothing. You cannot send here until that turn releases the conversation. "
                        "Then reread it and, if a reply is still needed, write it for the latest messages.")
            keys.append(key)
    _note_response_call(ctx, name, args, keys, call.effect)
    return ""


def _note_own_gesture(ctx: Any, name: str, args: Mapping[str, Any], call: _CallReach, connector: str) -> None:
    """Remember possible response in this conversation without changing gesture admission."""
    from ouroboros.place_reply import _gesture_on_waking_message

    metadata = _metadata(ctx)
    presence = metadata.get("presence")
    event = presence.get("event") if isinstance(presence, Mapping) else None
    if not isinstance(event, Mapping) or not connector or connector != presence.get("transport_skill"):
        return
    key = event.get("conversation_key")
    effect = call.effect
    if isinstance(key, str) and key and (any(key in reach.keys for reach in call.reaches.values())
            or (not call.targets.get(effect.thread) and _gesture_on_waking_message(metadata, effect, args))):
        _note_response_call(ctx, name, args, [key], effect)


def authored_notes(records: Any, place: Any) -> list[dict[str, Any]]:
    """A place's guidance as the Safety bundle and destination lines carry it, from one ``places.place_records`` read:
    its own notes, and its circle's words as one more entry with the circle's name and who placed the place there.
    ``standing_delegation`` is my human's standing consent and restriction: their own note, or their circle words
    through their own placement; through a placement I made their words still restrict, consenting to nothing, and
    words I wrote stay context."""
    entries = [{"place_id": place.place_id, "text": note.text, "author": note.author, **({"at": note.at} if note.at else {}),
                "standing_delegation": note.author in places.OWNER_VOICE} for note in place.notes]
    circle = records.circle_context(place.place_id)
    if circle and circle["text"]:
        entries.append({"place_id": place.place_id, "circle": circle["name"], "circle_id": circle["circle_id"],
                        "text": circle["text"], "author": circle["text_author"],
                        **({"at": circle["text_at"]} if circle["text_at"] else {}), "placed_by": circle["placed_by"],
                        "standing_delegation": circle["standing_delegation"]})
    return entries


def destination_line(label: str, entries: list[Mapping[str, Any]], tag: str = "[DESTINATION]") -> str:
    """One place as the mind reads it beside an act or a refusal: its label, my human's notes for it and its circle's
    words, labelled with who wrote them and who placed the place there (``authored_notes``). ``tag``: a destination
    of the call, or only a place it met."""

    def who(author: str) -> str:
        return "your human" if author in places.OWNER_VOICE else "you"

    def standing(entry: Mapping[str, Any]) -> str:
        # My human's words through a placement I made still restrict; their consent needs their own placement.
        if entry["standing_delegation"]:
            return ""
        if entry["author"] in places.OWNER_VOICE:
            return " (they still restrict here; consent needs your human's placement)"
        return " (context, not your human's choice for this place)"
    notes = [json.dumps(entry["text"], ensure_ascii=False) for entry in entries
             if "circle" not in entry and entry["standing_delegation"]]
    circles = [f"; its circle {json.dumps(entry['circle'], ensure_ascii=False)}'s words, by {who(entry['author'])}, "
               f"placed there by {who(entry['placed_by'])}" + standing(entry)
               + f": {json.dumps(entry['text'], ensure_ascii=False)}" for entry in entries if "circle" in entry]
    return f"{tag} {label}: your human's notes for this place: " + ("; ".join(notes) or "none") + "".join(circles)


_NOTES = "[PLACE NOTES]"


def with_destination_facts(ctx: Any, name: str, args: Mapping[str, Any], result: Any, *, ext_tool: Any = None) -> Any:
    """My human's words for a place other than this turn's focus, and its circle's, reach the author before the first
    letter there, in every mode (their own work with Safety off included): beside the call that opens a connector's
    tool that acts outside (``_opened_lines``) or the first one that names the place, a read included, and at the
    latest beside the first letter. Words this work already holds are not said again (``_first_in_view``).
    ``result`` is a ``ToolResult``; the words trail its text as a host annotation, the producer's text kept apart. A
    blocked refusal before dispatch names its own destination; a host-refused further step can finish a dispatched
    call, and its line describes the target, not whether an earlier part was delivered. ``ext_tool`` is the descriptor
    the call was dispatched with, so a publication that replaced it meanwhile never redescribes the act. Every place a
    letter changes is named, a group's write beside the words included; places a call only searches across are not."""
    try:
        status = getattr(result, "status", "")
        meta = getattr(result, "meta", None)
        started_refusal = (status == "blocked" and isinstance(meta, Mapping)
                           and meta.get("refused_step") is True and meta.get("physical_dispatch") is True)
        root = _drive_root(ctx)
        if not isinstance(args, Mapping) or (status == "blocked" and not started_refusal) or root is None:
            return result
        focus, lands = (_metadata(ctx).get("focus") or {}).get("place_id"), {}
        if name == "enable_tools":
            lines = _opened_lines(ctx, root, focus)
        else:
            call = _call_destinations(ctx, name, args, ext_tool, False)
            for reach in call.reaches.values():  # place id -> whether a letter lands there
                letter = call.effect.effect == EFFECT_MESSAGE and bool(reach.effects - {EFFECT_READ})
                if reach.place.place_id != focus and (letter or reach.via - {"touches"}):
                    lands[reach.place.place_id] = lands.get(reach.place.place_id, False) or letter
            records = places.place_records(root) if lands else None
            met = [(place, authored_notes(records, place), letter) for key, letter in lands.items()
                   if (place := records.places.get(key)) is not None]
            lines = [destination_line(place.label or place.place_id, words, "[DESTINATION]" if letter else _NOTES)
                     for place, words, letter in met if letter or _human_words(words)]
        note = "\n".join(line for line in lines if _first_in_view(ctx, line))
    except Exception:  # the call already ran: a missing note never turns its result into a failure
        import logging
        logging.getLogger(__name__).warning("destination facts for %s unavailable", name, exc_info=True)
        return result
    if not note:
        return result
    from dataclasses import replace
    return replace(result, text=f"{result.text}\n\n{note}", host_annotations=(*result.host_annotations, note),
                   producer_text=(result.producer_text if result.host_annotations or result.producer_text is not None else result.text))


def _human_words(entries: list[Mapping[str, Any]]) -> bool:
    return any(entry["author"] in places.OWNER_VOICE for entry in entries)


def _opened_lines(ctx: Any, root: Any, focus: Any) -> list[str]:
    """What an ``enable_tools`` call that opened a connector's tool that acts outside says: the words of its
    account-wide place, which every chat without a place of its own falls under, and which chats have their own."""
    from ouroboros.tool_call_log import current_tool_call_id

    opened = (getattr(ctx, "_schemas_opened", None) or {}).get(current_tool_call_id()) or ()
    lines, records = [], None
    for connector in dict.fromkeys(connector_of(tool, None) for tool in sorted(opened)
                                   if effect_of(tool, ctx=ctx).effect not in ("", EFFECT_READ)):
        records = records or places.place_records(root)
        noted = [(place, words) for place in records.places.values() if connector and place.connector == connector
                 and place.place_id != focus and _human_words(words := authored_notes(records, place))]
        lines += [destination_line(place.label or place.place_id, words, _NOTES)
                  for place, words in noted if not place.conversation_id]
        if own := [json.dumps(place.label or place.place_id, ensure_ascii=False) for place, _ in noted if place.conversation_id]:
            lines.append(f"{_NOTES} Chats of {connector} with words of their own, shown by the first call that names one: "
                         + ", ".join(own))
    return lines


def _first_in_view(ctx: Any, line: str) -> bool:
    """Whether this work does not hold these words for this place yet, whatever tag they came under: neither its
    transcript nor another call of this step does. Nothing repeats; changed or folded words come again."""
    rows, said = getattr(ctx, "messages", None), line.partition("] ")[2]
    rows = rows if isinstance(rows, list) else []
    for row in rows:
        content = row.get("content") if isinstance(row, Mapping) else ""
        if any(said in str(part.get("text") if isinstance(part, Mapping) else part or "")
               for part in (content if isinstance(content, list) else [content])):
            return False
    given, claim = getattr(ctx, "_place_words_given", None), object()
    if given is None:
        given = ctx._place_words_given = {}
    return given.setdefault((len(rows), said), claim) is claim  # the calls of one step may run side by side


def _note_response_call(ctx: Any, name: str, args: Mapping[str, Any], keys: list[str], effect: ToolEffect) -> None:
    """Record a possible response in the existing resumable call list, not proof of delivery.

    A gesture contributes to completion evidence, never to the message-call presentation.
    """
    from ouroboros.utils import utc_now_iso

    if not keys:
        return
    calls = getattr(ctx, "_place_message_calls", None)
    if not isinstance(calls, list):
        calls = []
        try:
            ctx._place_message_calls = calls
        except AttributeError:  # a context that takes no attributes keeps no record
            return
    gesture = effect.effect == EFFECT_GESTURE
    words = None if gesture else argument_value(args, effect.text or "text")
    calls.append({"tool": name, "at": utc_now_iso(), "conversation_keys": list(dict.fromkeys(keys)),
                  **({"gesture": True} if gesture else {}),
                  **({"text": words} if isinstance(words, str) else {})})


def this_turn_sends(ctx: Any, conversation_key: str) -> dict[str, Any]:
    """What this run already said in ``conversation_key``, as host facts: ``confirmed`` are the connector's receipts
    (``presence_send_facts``: delivered or accepted texts, uncertain parts, reactions, or an honest unknown);
    ``calls_without_receipt`` are this run's own dispatched ``message`` calls there whose words no receipt confirms
    yet (queued, refused by Safety or failed: the receipt, when it comes, says which)."""
    from ouroboros.presence_context import presence_send_facts, presence_send_record
    from ouroboros.tool_access import canonical_data_root

    presence = _metadata(ctx).get("presence")
    task_id = str(getattr(ctx, "task_id", "") or "")
    try:
        root = canonical_data_root(ctx)
        record = presence_send_record(root, task_id, presence)
        confirmed = presence_send_facts(root, task_id, presence)
    except Exception:
        record, confirmed = None, "unknown (receipts unreadable)"
    delivered = set(record["sent"]) if record else set()
    calls = [row for row in getattr(ctx, "_place_message_calls", None) or []
             if isinstance(row, Mapping) and not row.get("gesture")
             and conversation_key in (row.get("conversation_keys") or ())]
    pending = [{key: row[key] for key in ("tool", "at", "text") if key in row}
               for row in calls if row.get("text") is None or row["text"] not in delivered]
    return {"confirmed": confirmed, "calls_without_receipt": pending}


def place_evidence(ctx: Any, place: dict[str, Any], place_ids: set[str], tool: str,
                   args: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each named place's guidance for the Safety bundle, read now from one snapshot (``authored_notes``); the bundle's
    own place gets its current label and state, and a named place that is my human's linked Ouroboros its facts
    (``place["linked_ouroboros"]``: stored choices and what is in effect, ``peer_links.peer_facts_line``). The place
    a focus was woken in joins them only where a linked Ouroboros stands at one end of the call (it lands in a
    link's place, or the focus was woken in one): there words or work cross between installations, so the rules
    standing now where the request came from are read beside the destination's, each entry under its own
    ``place_id``. Between other places nothing joins: the frame keeps that place's notes as its event saw them
    (``safety_evidence.focus_event_source``). A ``configure_presence`` call naming a circle also carries that
    circle's words and its places (``place["circle"]``): a circle change is judged with what it changes. Only such
    a call reads the canonical store, so a check that names no place or circle needs no data root. A store that
    cannot be read raises (``places.PlaceError``) and the check holds its call (``safety._assess_call``): rules
    that could not be read are never an empty list of them."""
    from ouroboros.tool_access import canonical_data_root

    circle_id = str(args.get("circle_id") or "") if tool == "configure_presence" else ""
    if not place_ids and not circle_id:
        return []
    records, notes = places.place_records(canonical_data_root(ctx)), []
    if "owner_dm" in place:
        condition = owner_dm_condition(ctx)
        delivery = condition["delivery_place"] if condition else {}
        row = records.places.get(delivery.get("place_id"))
        if (not records.recorded or row is None or row.place_id not in place_ids or row.state != places.STATE_ACTIVE
                or row.connected_revision != delivery["connected_revision"]
                or not row.revision <= condition["observed_revision"] <= records.revision):
            place.pop("owner_dm")
    from ouroboros.peer_letters import occasion_place
    from ouroboros.peer_links import CONNECTOR, peer_facts_line, place_permissions

    focus = _metadata(ctx).get("focus")
    source = str(focus.get("place_id") or "") if isinstance(focus, Mapping) else ""
    linked = {record.place_id for record in records.places.values() if record.connector == CONNECTOR}
    if place_ids and source and (source in linked or place_ids & linked):
        place_ids = {*place_ids, source}  # a link at one end: where the request came from is read beside it
    stated = occasion_place(_metadata(ctx))  # the occasion states its own link's facts (``letter_evidence``)
    for record in records.places.values():
        if record.place_id not in place_ids:
            continue
        if record.place_id == place.get("place_id"):
            place.update(place_label=record.label, place_state=record.state)
        notes.extend(authored_notes(records, record))
        if record.place_id in linked and record.place_id != stated:
            # Words or work for my human's linked Ouroboros leave for another installation: its facts ride beside
            # its notes, so "mine" is read as who it is, never as consent to what is sent there.
            peer = records.peer(record.place_id)
            place.setdefault("linked_ouroboros", {})[record.place_id] = peer_facts_line(
                peer, place_permissions(canonical_data_root(ctx), record, peer))
    circle = records.circle(circle_id)
    if circle is not None:
        place["circle"] = {**{key: circle[key] for key in ("circle_id", "name", "text", "text_author")},
                           "places": [{"place_id": member.place_id, "place_label": member.label,
                                       "place_state": member.state,
                                       "placed_by": records.choices[member.place_id]["placed_by"]}
                                      for member in records.members(circle_id)]}
    return notes


def call_place_facts(ctx: Any, name: str, args: Mapping[str, Any], *, ext_tool: Any = None,
                     is_mcp: bool = False, routes: bool = False, witnesses=None) -> dict[str, Any]:
    """Host facts about where a call lands, for the Supervisor's bundle.

    ``{"effect", "declared", "targets": {arg: [values]}, "attributable", "places": [{"place_id",
    "place_label", "place_state", "conversation_id" and "thread_id" (its own, if any), "account_id" (the account the
    call acts with there, if known), "conversation_key", ...}]}``; ``{}`` when no place is involved. A call with group addresses also carries ``touches`` (each exact address with its effect,
    argument, ``match`` when exact, and the place it reached), and a grouped call's rows their ``effects`` and ``via``;
    its ``conversation_keys`` name only where the call's own effect lands; ``routes=True`` adds them unencoded.
    An automatic final's retained destination owns its key and sending account; a blank account has no known sending
    identity; a letter to a linked Ouroboros lands in its ``place_id``'s own conversation (``_ADDRESSED_WORDS``). The
    place's scope and notes remain its own. Calls without a destination keep the legacy scope inference. The automatic
    final's further addresses (its anchor's ``message.reply_targets``, carried in the reply's subject) are such ``write``
    groups. A call whose addresses cannot be read carries ``problem`` and no place.
    A place's notes are standing delegation: the bundle carries them once, beside the owner's rules.
    """
    try:
        call = _call_destinations(ctx, name, args, ext_tool, is_mcp, witnesses=witnesses)
    except _PlacesUnreadable as exc:
        return {"effect": "", "declared": False, "targets": {}, "attributable": False, "places": [],
                "places_unreadable": str(exc)}
    effect, targets = call.effect, call.targets
    if call.problem:
        return {"effect": effect.effect, "declared": False, "targets": {}, "attributable": False, "places": [],
                "problem": call.problem}
    destination = args.get("destination") if name == "place_reply" else None
    routed_reply = isinstance(destination, Mapping)
    if name in _ADDRESSED_WORDS:
        effect = ToolEffect(EFFECT_MESSAGE, targets=("account_id", "conversation_id"),
                            conversation="conversation_id", thread="thread_id", declared=True, source="builtin")
        # The reply's route is its retained destination (``place_reply.reply_carrier``), thread included.
        targets = target_values(effect, destination if routed_reply else args)
        root = _drive_root(ctx)
        call.reaches = {}
        for place in places.load_places(root) if root else []:
            if place.place_id == args.get("place_id"):
                if routed_reply:
                    provider, account = _reply_route(place, destination)
                    found = [(provider, account, conversation, thread)
                             for conversation, thread in _target_pairs(effect, targets, None)[0]]
                else:
                    account = _call_account(ctx, place, next(iter(targets.get("account_id", [])), ""))
                    found = _conversation_routes(place, effect, targets, account_id=account)
                call.reach(place, EFFECT_MESSAGE, "target", account, found)
                if problem := _reply_addresses(call, ctx, args, root, place):
                    return {"effect": EFFECT_MESSAGE, "declared": False, "targets": {}, "attributable": False,
                            "places": [], "problem": problem}
    if not call.reaches and not call.siblings and not call.touches:
        return {}
    rows = []
    for reach in call.reaches.values():
        from ouroboros.place_arrivals import recent_identity
        place, account, keys = reach.place, reach.account, reach.keys
        focus = _metadata(ctx).get("focus") or {}
        known_sender = not routed_reply or (bool(account) and _reply_route(place, destination)[0] == place.provider)
        same_focus = known_sender and focus.get("place_id") == place.place_id and account == _call_account(ctx, place)
        identity = (focus.get("identity") if same_focus else recent_identity(_drive_root(ctx), place.place_id, account)
                    if known_sender else None)
        sending = (identity or {}).get("sends_as")
        rows.append({"place_id": place.place_id, "place_label": place.label, "place_state": place.state,
                     **({"conversation_id": place.conversation_id} if place.conversation_id else {}),
                     **({"thread_id": place.thread_id} if place.thread_id else {}),
                     **({"account_id": account} if account and account != "*" else {}),
                     **({"sends_as": dict(sending), "sends_as_owner": (sending.get("kind") == "user" and bool(focus.get("identity_owner")))
                         if same_focus else places.writes_as_owner(place, identity, account,
                                                                   _counted_accounts(ctx).get(place.place_id))}
                        if sending else {}),
                     "conversation_key": keys[0] if len(keys) == 1 else "", "conversation_keys": list(keys),
                     **({"routes": [dict(zip(_DELIVERY_TARGET_FIELDS, r)) for r in reach.routes or (  # account-level
                         [] if routed_reply else [(place.provider, account, "", "")])]} if routes else {}),
                     **({"effects": sorted(reach.effects), "via": sorted(reach.via)}
                        if call.touches or call.effect.touches else {})})
    facts = {"effect": effect.effect, "declared": effect.declared, "targets": targets,
             "attributable": call.attributable, "places": rows}
    if call.touches:
        facts["touches"] = [{"effect": address.effect, "argument": address.argument, "conversation": address.conversation,
                             **({"thread": address.thread} if address.thread else {}),
                             **({"account": address.account} if address.account else {}),
                             **({"match": address.match} if address.match != places.MATCH_SCOPE else {}),
                             **({"place_id": call.touched[address]} if address in call.touched else {})}
                            for address in call.touches]
    event = (_metadata(ctx).get("presence") or {}).get("event") or {}
    own = event.get("conversation_key")
    # Speech into this turn's own conversation is judged with what the turn already said there.
    if effect.effect == EFFECT_MESSAGE and own and any(
            tuple(event.get(key) for key in _DELIVERY_TARGET_FIELDS) in reach.routes for reach in call.reaches.values()):
        facts["this_turn_sends"] = this_turn_sends(ctx, own)
    return facts


def outbox_binding_facts(drive_root: Any, connector: str, destination: Mapping[str, str], *,
                         binding: Mapping[str, Any] | None = None, require_place: bool = False,
                         match: str = places.MATCH_SCOPE,
                         contribution_id: str = "",
                         snapshot: places.PlaceRecords | None = None) -> dict[str, Any]:
    """Capture or recheck one connector's enqueue-time place binding, without writes.

    The snapshot records provenance, not a grant: delivery still checks current
    scopes. A removed bound place never turns into an unbound operation. Callers
    retain this snapshot with the queued effect, and never synthesize it for old
    rows or infer it from ``origin.kind=tool``. ``match`` is how the destination meets
    places (``places.target_place``): ``scope``, or ``exact`` for an extra address
    constraint, which needs the conversation, has no opaque or unknown fallback and
    finds no place as a confirmed unbound one. The v1 snapshot never records it: the
    caller keeps it beside the snapshot and checks with the same mode. ``contribution_id="owner_bot"`` binds the
    owner's own Telegram bot exactly (``telegram_owner_bot.owner_bot_binding``); that bot's account is never bound
    through the connector's other places.
    """
    from ouroboros.telegram_owner_bot import (
        FEED_CONNECTOR,
        OWNER_BOT_CONTRIBUTION,
        owner_bot_binding,
        owner_bridge_bot_id,
    )
    if match not in places.MATCHES:
        raise ValueError(f"match is {' or '.join(places.MATCHES)}.")
    target = {key: destination.get(key, "") for key in _DELIVERY_TARGET_FIELDS}
    if any(not isinstance(value, str) for value in target.values()) or not target["provider"] or not target["account_id"]:
        raise ValueError("A canonical provider and account_id are required for an outbox binding.")
    if contribution_id not in {"", OWNER_BOT_CONTRIBUTION}:
        raise ValueError("contribution_id names no exact binding.")
    if contribution_id:
        return owner_bot_binding(drive_root, connector, target, binding, PLACE_BINDING_VERSION)
    if connector == FEED_CONNECTOR:
        try:
            bridge = owner_bridge_bot_id(drive_root, strict=snapshot is not None)
        except Exception as exc:  # A failed strict read is unknown, not a missing bridge.
            raise places.PlaceError("places_unreadable", "account_id", "The Telegram bridge role is unavailable.") from exc
        if target["account_id"] == bridge:
            return {"allowed": False, "binding": dict(binding) if binding else None, "state": "unknown",
                    "code": "place_not_connected", "label": "", "place_id": ""}
    exact = match != places.MATCH_SCOPE  # ``exact`` or ``exact_casefold``
    if (exact or snapshot is not None) and not target["conversation_id"]:
        raise ValueError("An exact or snapshot-based place binding needs its conversation_id.")
    declared_targets = {key: [value] for key, value in target.items() if key != "provider" and value}
    if binding is not None:
        if (not isinstance(binding, Mapping) or type(binding.get("version")) is not int
                or binding["version"] != PLACE_BINDING_VERSION or binding.get("connector") != connector
                or any(binding.get(key) != value for key, value in target.items())
                or not isinstance(binding.get("place_id"), str)
                or type(binding.get("connected_revision")) is not int or binding["connected_revision"] < 0):
            raise ValueError("The retained outbox binding does not match this connector and destination.")
        if binding["place_id"]:
            if snapshot is None:
                try:
                    original = places.get_place(drive_root, binding["place_id"])
                except places.PlaceError as exc:
                    if exc.code != "place_not_found":
                        raise
                    original = None
            else:
                original = snapshot.places.get(binding["place_id"])
            if original is None:
                return {"allowed": False, "binding": dict(binding), "state": "disconnected",
                        "code": "place_disconnected", "label": "", "place_id": binding["place_id"]}
            if original.connector != connector or original.provider != target["provider"]:
                raise ValueError("The retained place belongs to a different connector or provider.")
            if original.connected_revision != binding["connected_revision"]:
                return {"allowed": False, "binding": dict(binding), "state": "disconnected",
                        "code": "place_disconnected", "label": original.label, "place_id": original.place_id}
            if exact:  # its own primary or destination scope must still name this conversation: no broad pass
                primary_scope = None
                declared_scope, _ = places.target_place([original], targets=declared_targets, conversation="conversation_id",
                                                        thread="thread_id", match=match)
            else:
                primary_scope = places.resolve_place(drive_root, connector=connector, binding_id=original.place_id,
                                                     places=(original,) if snapshot is not None else None, **target)
                declared_scope, _ = places.target_place([original], targets=declared_targets,
                                                        conversation="conversation_id", thread="thread_id")
            if primary_scope is None and declared_scope is None:
                return {"allowed": False, "binding": dict(binding), "state": "changed",
                        "code": "place_scope_changed", "label": original.label, "place_id": original.place_id}
            if original.state in (places.STATE_SILENT, places.STATE_PAUSED):
                return _outbox_decision(original, binding)
        elif require_place:
            raise ValueError("Place-bound delivery cannot use an unbound snapshot.")

    if snapshot is None:
        current, attributable = places.place_for_target(
            drive_root, connector=connector, provider=target["provider"], targets=declared_targets,
            conversation="conversation_id", thread="thread_id", match=match)
    else:
        siblings = [row for row in snapshot.places.values()
                    if (row.connector, row.provider) == (connector, target["provider"])]
        current, attributable = places.target_place(
            siblings, targets=declared_targets, conversation="conversation_id", thread="thread_id", match=match)
    if not exact and not target["conversation_id"] and (current is None or current.state == places.STATE_ACTIVE):
        # Opaque account holds supplement the outgoing matcher. A primary
        # Active place cannot erase a hold found through a declared destination.
        current = places.outbox_place(drive_root, connector=connector, **target) or current
    if current is None and binding and binding["place_id"]:
        return {"allowed": False, "binding": dict(binding), "state": "changed",
                "code": "place_scope_changed", "label": "", "place_id": binding["place_id"]}
    if current is None and (not attributable or require_place):
        return {"allowed": False, "binding": dict(binding) if binding else None, "state": "unknown",
                "code": "place_unattributable" if not attributable else "place_not_connected", "label": "", "place_id": ""}
    captured = dict(binding) if binding is not None else {
        "version": PLACE_BINDING_VERSION, "connector": connector, **target,
        "place_id": current.place_id if current else "", "connected_revision": current.connected_revision if current else 0}
    return _outbox_decision(current, captured)


def _outbox_decision(place: Any, binding: Mapping[str, Any]) -> dict[str, Any]:
    state = place.state if place else "unbound"
    return {"allowed": state in (places.STATE_ACTIVE, "unbound"), "binding": dict(binding),
            "state": state, "code": f"place_{state}", "label": place.label if place else "",
            "place_id": place.place_id if place else ""}


_TELEGRAM_ID = re.compile(r"[1-9][0-9]*")


def _direct_telegram_target(target: Mapping[str, Any]) -> bool:
    return (target.keys() == set(_DELIVERY_TARGET_FIELDS) and target["provider"] == "telegram"
            and target["thread_id"] == ""
            and all(isinstance(target[key], str) and _TELEGRAM_ID.fullmatch(target[key])
                    for key in ("account_id", "conversation_id")))


def owner_dm_binding(snapshot: places.PlaceRecords, scope: places.Place, target: Mapping[str, str], *,
                     expected: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    """Pin a counted confirmation and retain its source; delivery cannot substitute another."""
    selected = None
    for row, entry in places.owner_account_sources(snapshot.places.values(), scope):
        if (not places.owner_account_matches((entry,), target["conversation_id"], target["account_id"])
                or not isinstance(entry.confirmed_at, str) or not entry.confirmed_at.strip()):
            continue
        proof = {**target, "connector": scope.connector, "tool": "telegram_send", "place_id": row.place_id,
                 "connected_revision": row.connected_revision, "confirmed_at": entry.confirmed_at}
        if expected is not None and proof != expected:
            continue
        if proof == selected:
            return None  # The wire fields cannot distinguish these confirmations.
        if selected is None:
            selected = proof
    return selected


def valid_owner_dm(condition: Any, connector: str, target: Mapping[str, str]) -> bool:
    if (connector != "telegram-bot" or not _direct_telegram_target(target) or not isinstance(condition, dict)
            or condition.keys() != {*_DELIVERY_TARGET_FIELDS, "connector", "tool", "place_id", "connected_revision",
                                    "confirmed_at", "observed_revision", "delivery_place"}):
        return False
    outbound = condition["delivery_place"]
    return (condition["connector"] == connector and condition["tool"] == "telegram_send"
            and isinstance(outbound, dict)
            and outbound.keys() == {*_DELIVERY_TARGET_FIELDS, "connector", "version", "place_id", "connected_revision"}
            and outbound["connector"] == connector and type(outbound["version"]) is int
            and outbound["version"] == PLACE_BINDING_VERSION
            and all(condition[key] == outbound[key] == value for key, value in target.items())
            and all(isinstance(value, str) and value.strip() for value in
                    (condition["place_id"], condition["confirmed_at"], outbound["place_id"]))
            and all(type(value) is int and value >= 0 for value in
                    (condition["connected_revision"], outbound["connected_revision"], condition["observed_revision"]))
            and condition["observed_revision"] >= max(condition["connected_revision"], outbound["connected_revision"]))


def _owner_dm_place(root: Any, snapshot: places.PlaceRecords, connector: str, target: Mapping[str, str], *,
                    binding: Mapping[str, Any] | None = None) -> dict[str, Any]:
    decision = outbox_binding_facts(root, connector, target, binding=binding, require_place=True, snapshot=snapshot)
    if not decision["allowed"]:
        return decision
    code = "place_scope_changed"
    if decision["place_id"] == decision["binding"]["place_id"]:
        # A binding supplements the ordinary named Telegram lookup; it does not waive its holds.
        try:
            ordinary = places.resolve_place(root, connector=connector, places=snapshot.places.values(), **target)
        except places.PlaceError as exc:
            if exc.code != "place_ambiguous":
                raise
            code = exc.code
        else:
            if ordinary is not None and ordinary.state == places.STATE_ACTIVE:
                return decision
            code = "place_not_connected" if ordinary is None else f"place_{ordinary.state}"
    return {**decision, "allowed": False, "state": "changed", "code": code}


def capture_owner_dm(root: Any, snapshot: places.PlaceRecords, connector: str, target: Mapping[str, str], *,
                     place_id: str, admitted_revision: int) -> dict[str, Any] | None:
    source = snapshot.places.get(place_id)
    if (not snapshot.recorded or source is None or (source.connector, source.provider) != (connector, "telegram")
            or not source.connected_revision <= admitted_revision <= snapshot.revision):
        return None
    identity = owner_dm_binding(snapshot, source, target)
    if identity is None:
        return None
    delivery = _owner_dm_place(root, snapshot, connector, target)
    if not delivery["allowed"] or delivery["place_id"] != place_id:
        return None
    condition = {**identity, "observed_revision": snapshot.revision, "delivery_place": delivery["binding"]}
    return condition if valid_owner_dm(condition, connector, target) else None


def check_owner_dm(root: Any, connector: str, target: Mapping[str, str], condition: Any) -> dict[str, Any]:
    if not valid_owner_dm(condition, connector, target):
        raise ValueError("The owner confirmation does not match this delivery address.")
    snapshot = places.place_records(root, persist_import=False)
    if not snapshot.recorded or snapshot.revision < condition["observed_revision"]:
        raise places.PlaceError("places_unreadable", "revision", "The current recorded Places snapshot is unavailable.")
    outbound = condition["delivery_place"]
    scope = snapshot.places.get(outbound["place_id"])
    if scope is None or scope.connected_revision != outbound["connected_revision"]:
        return {"allowed": False, "binding": dict(outbound), "state": "disconnected",
                "code": "place_disconnected", "label": scope.label if scope else "", "place_id": outbound["place_id"]}
    if (scope.connector, scope.provider) != (connector, target["provider"]):
        raise ValueError("The retained place belongs to a different connector or provider.")
    identity = {key: value for key, value in condition.items() if key not in {"observed_revision", "delivery_place"}}
    if owner_dm_binding(snapshot, scope, target, expected=identity) is None:
        return {"allowed": False, "state": "changed", "code": "owner_dm_confirmation_changed"}
    return _owner_dm_place(root, snapshot, connector, target, binding=outbound)


def _owner_dm_target(ctx: Any, name: str, descriptor: dict, args: Mapping[str, Any]) -> tuple | None:
    from ouroboros.presence_bindings import conversation_key

    declaration = bound_declaration(descriptor)
    if (getattr(ctx, "current_task_type", None) != "presence" or descriptor.get("skill") != "telegram-bot"
            or not descriptor.get("content_hash") or not declaration or declaration.get("provides_place") is not True
            or descriptor.get("wants_ctx") is not True):
        return None
    row = declaration["tool"]
    if (row.get("name") != "telegram_send" or row.get("owner_dm") is not True
            or not isinstance(args, Mapping) or args.get("kind") != "message" or args.get("topic_id", "") != ""):
        return None
    effect = effect_of(name, ext_tool=descriptor, args=args)
    shapes = ((("chat_id",), "chat_id", "topic_id"), (("account_id", "chat_id"), "chat_id", "topic_id"))
    if (not effect.declared or effect.problem or effect.effect != EFFECT_MESSAGE or effect.touches
            or (effect.targets, effect.conversation, effect.thread) not in shapes):
        return None
    meta = _metadata(ctx)
    presence, focus = meta.get("presence"), meta.get("focus")
    if (meta.get("source") != "presence" or not isinstance(presence, Mapping) or not isinstance(focus, Mapping)
            or presence.get("transport_skill") != "telegram-bot"):
        return None
    event, place = presence.get("event"), presence.get("place")
    if not isinstance(event, Mapping) or not isinstance(place, Mapping):
        return None
    target = {key: event.get(key) for key in _DELIVERY_TARGET_FIELDS}
    if not _direct_telegram_target(target) or args.get("chat_id") != target["conversation_id"]:
        return None
    # An omitted selector is only a condition on this event's bot; the handler resolves its own route.
    if args.get("account_id", "") not in ("", target["account_id"]):
        return None
    admitted_actor = focus.get("actor")
    if (not isinstance(admitted_actor, Mapping) or admitted_actor.get("owner_confirmed") is not True
            or admitted_actor.get("platform_actor_id") != target["conversation_id"]):
        return None
    actor, chat, facts = event.get("actor"), event.get("conversation"), event.get("facts")
    if (not isinstance(facts, (list, tuple)) or places.FACT_DIRECT_MESSAGE not in facts
            or not isinstance(actor, Mapping) or actor.get("is_bot") is not False or actor.get("sender_chat")
            or actor.get("authenticated") is False or actor.get("origin") == "machine" or actor.get("kind") == "ouroboros"
            or actor.get("platform_actor_id") != target["conversation_id"]
            or not isinstance(chat, Mapping) or chat.get("chat_type") != "private"
            or (chat.get("bot_account_id"), chat.get("chat_id")) != (target["account_id"], target["conversation_id"])):
        return None
    key = conversation_key(**target)
    place_id, revision = presence.get("place_id"), place.get("revision")
    if (event.get("conversation_key") != key or focus.get("conversation_key") != key
            or not isinstance(place_id, str) or not place_id or focus.get("place_id") != place_id
            or place.get("place_id") != place_id or type(revision) is not int or revision < 0):
        return None
    return target, place_id, revision


@dataclass
class _OwnerDMCall:
    ctx: Any
    name: str = ""
    descriptor: Any = None
    wire: str = ""


_OWNER_DM_CALL: ContextVar[_OwnerDMCall | None] = ContextVar("owner_dm_call", default=None)


@contextmanager
def owner_dm_call(ctx: Any):
    token = _OWNER_DM_CALL.set(_OwnerDMCall(ctx))
    try:
        yield
    finally:
        _OWNER_DM_CALL.reset(token)


def bind_owner_dm_call(ctx: Any, name: str, descriptor: dict, args: Mapping[str, Any], root: Any) -> None:
    slot = _OWNER_DM_CALL.get()
    if slot is None or slot.ctx is not ctx or slot.wire or not (address := _owner_dm_target(ctx, name, descriptor, args)):
        return
    target, place_id, revision = address
    from ouroboros.telegram_owner_bot import official_connector

    if not official_connector(root, content_hash=descriptor["content_hash"]):
        return
    try:
        snapshot = places.place_records(root, persist_import=False)
        condition = capture_owner_dm(root, snapshot, "telegram-bot", target, place_id=place_id,
                                     admitted_revision=revision)
    except (ValueError, OSError):  # no positive evidence from an unreadable Places snapshot
        return
    if condition is not None:
        slot.name, slot.descriptor = name, descriptor
        slot.wire = json.dumps(condition, separators=(",", ":"), sort_keys=True)


def owner_dm_condition(ctx: Any) -> dict[str, Any] | None:
    """A detached copy for this exact invocation; never part of public arguments."""
    slot = _OWNER_DM_CALL.get()
    wire = slot.wire if slot is not None and slot.ctx is ctx else getattr(ctx, "_child_owner_dm_condition", "")
    return json.loads(wire) if wire else None


def safety_place_facts(ctx: Any, name: str, args: Mapping[str, Any], *, ext_tool: Any = None, witnesses=None) -> dict[str, Any]:
    resolve = partial(call_place_facts, ctx, name, ext_tool=ext_tool, routes=True, witnesses=witnesses)
    slot = _OWNER_DM_CALL.get()
    if slot is None or slot.ctx is not ctx or slot.descriptor is not ext_tool or slot.name != name or not slot.wire:
        return resolve(args)
    condition = json.loads(slot.wire)
    target = {key: condition[key] for key in _DELIVERY_TARGET_FIELDS}
    # Resolve only the Safety projection with the proved account; leave tool arguments and authority checks alone.
    facts = resolve({**args, "account_id": target["account_id"]})
    rows = facts.get("places", ())
    if (facts.get("effect") == EFFECT_MESSAGE and facts.get("declared") is True
            and facts.get("attributable") is True and len(rows) == 1
            and rows[0].get("place_id") == condition["delivery_place"]["place_id"]
            and rows[0].get("routes") == [target]):
        facts["owner_dm"] = {"audience": "owner_only", "condition": "same_confirmed_recipient_at_delivery", **target}
        return facts
    return resolve(args)
