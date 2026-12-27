"""Host-owned places, circles, atomic revisioned choices and typed wake matching.

The installation's first locked import copies legacy bindings once. Admission
can finish their outstanding wake defaults through ``places_migration``.
Working folders are addresses, not capability fences. Missing state is empty;
malformed state is a repair error and is never replaced with an empty store.

Circles live in the same document beside the place rows (an ordered ``circles``
list and per-connection ``place_choices`` including the legacy wake witness), so one
read resolves a place with the words it inherits and one lock writes both. A
place row keeps its frozen keys: a body predating circles reads every place and
ignores the circles (``PlaceRecords``).
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

from ouroboros.utils import update_json_locked, utc_now_iso

PLACES_FILENAME = "places.json"
STATE_ACTIVE, STATE_SILENT, STATE_PAUSED = "active", "silent", "paused"
PLACE_STATES = (STATE_ACTIVE, STATE_SILENT, STATE_PAUSED)
# How an address meets places (``target_place`` says what each mode does; the connector chooses its comparator).
MATCH_SCOPE, MATCH_EXACT, MATCH_EXACT_CASEFOLD = "scope", "exact", "exact_casefold"
MATCHES = (MATCH_SCOPE, MATCH_EXACT, MATCH_EXACT_CASEFOLD)
FACT_DIRECT_MESSAGE = "direct_message"
FACT_GROUP_DM = "group_dm"
FACT_MENTION = "mention"
FACT_REPLY_TO_ME = "reply_to_me"
FACT_MY_THREAD = "my_thread"
FACT_NEW_ISSUE = "new_issue"
FACT_NEW_PULL_REQUEST = "new_pull_request"
FACT_REVIEW_REQUESTED = "review_requested"
FACT_ASSIGNED = "assigned"
FACT_ANY_MESSAGE = "any_message"
FACT_FROM_BOT = "from_bot"
FACT_LEGACY_ADDRESSED = "legacy_addressed"
WAKE_FACTS = (FACT_DIRECT_MESSAGE, FACT_GROUP_DM, FACT_MENTION, FACT_REPLY_TO_ME,
              FACT_MY_THREAD, FACT_NEW_ISSUE, FACT_NEW_PULL_REQUEST, FACT_REVIEW_REQUESTED,
              FACT_ASSIGNED, FACT_ANY_MESSAGE, FACT_FROM_BOT)
AUTHOR_CONNECTOR, AUTHOR_OWNER, AUTHOR_OUROBOROS, AUTHOR_MIGRATION = (
    "connector", "owner", "ouroboros", "migration")
AUTHORS = (AUTHOR_CONNECTOR, AUTHOR_OWNER, AUTHOR_OUROBOROS, AUTHOR_MIGRATION)
OWNER_VOICE = (AUTHOR_OWNER, AUTHOR_MIGRATION)  # words and acts that are my human's standing choices
CIRCLE_NAME_MAX, DESCRIPTION_MAX = 80, 240
SILENT_DISCLOSURE = ("Writes through this connector's declared tools and delivery queue are blocked. "
                     "Scripts, browser actions and unintegrated code may still write.")


def is_wake_signal(fact: Any) -> bool:
    return isinstance(fact, str) and re.fullmatch(r"signal\.[a-z0-9_-]{1,40}", fact) is not None


def valid_wake_fact(fact: Any) -> bool:
    """Stored signals remain readable when their connector is off or removed."""
    return isinstance(fact, str) and (fact in (*WAKE_FACTS, FACT_LEGACY_ADDRESSED) or is_wake_signal(fact))


def declared_fact_labels(place: Place) -> dict[str, str]:
    """The live declarations for this place vouch for its signals and their labels."""
    from ouroboros.extension_contributions import place_fact_labels
    from ouroboros.extension_registry_state import live_contribution_projection
    from ouroboros.places_migration import matching_declarations
    from ouroboros.telegram_owner_bot import declaring_place

    return place_fact_labels(matching_declarations(declaring_place(place), live_contribution_projection()))


class PlaceError(ValueError):
    def __init__(self, code: str, field: str = "place", message: str = "", *, place_id: str = "") -> None:
        self.code, self.field, self.place_id = code, field, place_id  # place_id: the place a conflict names
        super().__init__(message or f"{code}: {field}")


def validate_presence_identity(value: Any) -> dict:
    """One wire shape for the credential facts on status responses and events."""
    def entry(item):
        if (not isinstance(item, dict) or set(item) != {"id", "label", "kind"}
                or any(not isinstance(item[key], str) or not item[key].strip() or len(item[key]) > 200
                       for key in ("id", "label"))
                or item["kind"] not in ("user", "bot")):
            raise ValueError("identity entries need id and label (1–200 characters) and kind user or bot")
        return dict(item)

    if not isinstance(value, dict) or set(value) - {"sends_as", "reads_as"}:
        raise ValueError("identity must be an object with only sends_as and reads_as")
    result = {}
    if "sends_as" in value:
        result["sends_as"] = entry(value["sends_as"])
    if "reads_as" in value:
        if not isinstance(value["reads_as"], list):
            raise ValueError("identity.reads_as must be a list")
        result["reads_as"] = [entry(item) for item in value["reads_as"]]
    return result


@dataclass(frozen=True)
class WakeItem:
    fact: str
    author: str


@dataclass(frozen=True)
class NoteEntry:
    text: str
    author: str
    at: str = ""
    note_id: str = ""


@dataclass(frozen=True)
class OwnerAccount:
    platform_actor_id: str
    label: str = ""
    confirmed_at: str = ""
    account_id: str = ""  # disambiguates people on connector-wide places


@dataclass(frozen=True)
class Place:
    place_id: str
    connector: str
    provider: str
    account_id: str = ""
    conversation_id: str = ""
    label: str = ""
    state: str = STATE_ACTIVE
    wakes: tuple[WakeItem, ...] = ()
    notes: tuple[NoteEntry, ...] = ()
    owner_accounts: tuple[OwnerAccount, ...] = ()
    working_folder: str = ""
    model: str = ""
    context_topics: tuple[str, ...] = ()
    legacy_binding_ids: tuple[str, ...] = ()
    revision: int = 0
    thread_id: str = ""
    destination: Mapping[str, str] | None = None
    scope: str = "account"
    contribution_id: str = ""
    connected_revision: int = 0  # internal connection observation, not part of the stored/public row


def places_path(drive_root: Any) -> Path:
    return Path(drive_root) / "state" / PLACES_FILENAME


def conversation_chat_id(conversation_key: str) -> int:
    digest = hashlib.sha256(f"presence-conversation\0{conversation_key}".encode()).digest()
    return (1 << 40) + (int.from_bytes(digest[:6], "big") & ((1 << 40) - 1))


def _validate(place: Place) -> Place:
    from ouroboros.contracts.skill_manifest import canonical_skill_name
    for key in ("place_id", "connector", "provider", "account_id", "conversation_id", "thread_id", "label", "working_folder", "model"):
        if not isinstance(getattr(place, key), str):
            raise PlaceError("place_invalid_string", key)
    if not place.place_id or not place.connector or canonical_skill_name(place.connector) != place.connector:
        raise PlaceError("place_identity_invalid")
    if not place.provider or place.state not in PLACE_STATES or place.scope not in {"account", "conversation"}:
        raise PlaceError("place_invalid")
    if type(place.revision) is not int or place.revision < 0:
        raise PlaceError("place_revision_invalid")
    if type(place.connected_revision) is not int or place.connected_revision < 0:
        raise PlaceError("place_revision_invalid", "connected_revision")
    if any(not valid_wake_fact(w.fact) or w.author not in AUTHORS for w in place.wakes):
        raise PlaceError("place_wake_invalid", "wakes")
    if any(not n.text.strip() or n.author not in AUTHORS for n in place.notes):
        raise PlaceError("place_note_invalid", "notes")
    if any(not a.platform_actor_id for a in place.owner_accounts):
        raise PlaceError("place_account_invalid", "owner_accounts")
    return place


def _decode(value: Any, connection: Any = None) -> Place:
    try:
        data = dict(value)
        # Older writers preserve unknown document metadata, including after a
        # disconnect/reconnect. Only a matching row revision proves continuity.
        revision = data.get("revision", 0)
        data["connected_revision"] = (connection["connected_revision"]
            if isinstance(connection, Mapping) and connection.get("written_revision") == revision else revision)
        for name, cls in (("wakes", WakeItem), ("notes", NoteEntry), ("owner_accounts", OwnerAccount)):
            data[name] = tuple(cls(**item) for item in data.get(name, ()))
        # An older door stored an explicit null, refused now, as it came: read it as an omitted account, the place's own.
        data["owner_accounts"] = tuple(a if a.account_id is not None else replace(a, account_id=data.get("account_id", ""))
                                       for a in data["owner_accounts"])
        for name in ("context_topics", "legacy_binding_ids"):
            data[name] = tuple(data.get(name, ()))
        return _validate(Place(**data))
    except (TypeError, AttributeError, KeyError) as exc:
        raise PlaceError("places_invalid_state") from exc


def _document(value: Any) -> dict:
    if value is None:
        return {"schema_version": 1, "revision": 0, "places": {}, "migration": {}}
    if (not isinstance(value, dict) or value.get("schema_version") != 1
            or type(value.get("revision")) is not int or not isinstance(value.get("places"), dict)
            or not isinstance(value.get("migration", {}), dict)
            or not isinstance(value.get("connections", {}), dict)):
        raise PlaceError("places_invalid_state")
    for key, row in value["places"].items():
        if _decode(row, value.get("connections", {}).get(key)).place_id != key:
            raise PlaceError("places_invalid_state")
    circles, choices = value.get("circles", []), value.get("place_choices", {})
    if (not isinstance(circles, list) or not all(map(_valid_circle, circles))
            or len({row["circle_id"] for row in circles}) != len(circles)
            or not isinstance(choices, dict) or not all(map(_valid_choice, choices.values()))):
        raise PlaceError("places_invalid_state")
    return value


def _valid_circle(row: Any) -> bool:
    return (isinstance(row, dict) and type(row.get("revision")) is int and row["revision"] >= 0
            and all(isinstance(row.get(key), str) for key in ("circle_id", "name", "text", "text_author", "text_at"))
            and isinstance(row.get("model", ""), str)
            and bool(row["circle_id"].strip() and row["name"].strip()) and row["text_author"] in ("", *AUTHORS))


def _valid_choice(row: Any) -> bool:
    """Check one connection's circle, authored description and, for a linked Ouroboros, the two facts my human set
    at its door (``peer``: ``mine``, ``may_start``). Migration validates its own optional witness."""
    peer = row.get("peer") if isinstance(row, dict) else None
    return (isinstance(row, dict) and type(row.get("connected_revision")) is int and row["connected_revision"] >= 0
            and all(isinstance(row.get(key, ""), str) for key in (
                "circle_id", "placed_by", "placed_at", "description", "description_author", "description_at"))
            and (not row.get("circle_id") or row.get("placed_by") in AUTHORS)
            and (not row.get("description") or row.get("description_author") in AUTHORS)
            and (peer is None or isinstance(peer, dict) and set(peer) == {"mine", "may_start"}
                 and all(type(value) is bool for value in peer.values()) and row.get("peer_by") == AUTHOR_OWNER))


def _read(drive_root: Any) -> dict:
    path = places_path(drive_root)
    if not path.exists():
        return _document(None)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw is None:
            raise PlaceError("places_invalid_state")
        return _document(raw)
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        raise PlaceError("places_unreadable", str(path), f"Place records need repair: {path}: {exc}") from exc


def paused_places_sentence(drive_root: Any) -> str:
    """Name current pauses, including legacy imports in memory, without writing."""
    return " ".join(part["template"].format(**part.get("values", {})) for part in paused_places_parts(drive_root))


def paused_places_parts(drive_root: Any) -> list[dict]:
    """The pause sentences with owner/connector labels separate from host words."""
    try:
        stored = _read(drive_root)
        current = _migrated_document(drive_root, stored)
        rows = current["places"]
    except (PlaceError, OSError, ValueError):
        return [{"template": "Paused places: unknown (place records could not be read)."}]
    labels = [row.get("label") or key for key, row in sorted(rows.items()) if row.get("state") == STATE_PAUSED]
    parts = [{"template": "Paused places (no writing there; tasks are not affected): {places}.",
              "values": {"places": ", ".join(labels)}}] if labels else []
    if current is not stored and current.get("migration", {}).get("problems"):
        parts.append({"template": "Paused legacy places: unknown (some old connections could not be read)."})
    return parts


def _migrated_document(drive_root: Any, current: dict) -> dict:
    """Apply the legacy import in memory for both display and the durable migration."""
    from ouroboros.places_migration import import_bindings, import_recorded

    return current if import_recorded(current) else import_bindings(Path(drive_root), current)


def migrate_places(drive_root: Any) -> dict:
    """Atomically import each binding once; a failed import leaves all source bytes intact."""
    path = places_path(drive_root)
    try:
        return update_json_locked(path, lambda current: _migrated_document(drive_root, _document(current or None)),
                                  strict_existing_dict=True, reject_existing_empty_dict=True)
    except PlaceError:
        raise
    except (OSError, ValueError, TimeoutError) as exc:
        raise PlaceError("places_migration_failed", str(path), f"Place migration needs repair: {exc}") from exc


@dataclass(frozen=True)
class PlaceRecords:
    """One read of the place store: its places by id, its ordered circles and each place's current choices.

    A choice counts only for the connection it was made for (its ``connected_revision``): a place disconnected and
    connected again under the same id starts outside every circle and without a description, whatever an older
    body left in the document. Admission, FOCUS and its replay, Safety, destination facts, the own-clock map and a
    non-inline root's current guidance all take circle words from one such read (``circle_context``)."""
    revision: int
    places: Mapping[str, Place]
    circles: tuple[Mapping[str, Any], ...]
    choices: Mapping[str, Mapping[str, Any]]
    migration: Mapping[str, Any] = field(default_factory=dict)
    recorded: bool = True  # False: an import the store has not recorded yet, projected in memory by a read-only reader

    def circle(self, circle_id: str) -> Mapping[str, Any] | None:
        return next((row for row in self.circles if circle_id and row["circle_id"] == circle_id), None)

    def members(self, circle_id: str) -> list[Place]:
        return [place for key, place in self.places.items() if self.choices.get(key, {}).get("circle_id") == circle_id]

    def circle_context(self, place_id: str) -> dict[str, Any] | None:
        """The circle whose words this place inherits, with both origins: who wrote the words and who placed the place
        there. Its words are my human's standing letter here only when both are theirs; through a placement I made
        their words still restrict, but consent to nothing new. None outside any circle."""
        choice = self.choices.get(place_id) or {}
        circle = self.circle(choice.get("circle_id", ""))
        if circle is None:
            return None
        return {**{key: circle[key] for key in ("circle_id", "name", "text", "text_author", "text_at", "revision")},
                "model": circle.get("model", ""),
                "placed_by": choice["placed_by"], "placed_at": choice.get("placed_at", ""),
                "standing_delegation": bool(circle["text"]) and circle["text_author"] in OWNER_VOICE
                and choice["placed_by"] in OWNER_VOICE}

    def description(self, place_id: str) -> dict[str, str] | None:
        """The place's short purpose line: what it is for, never a rule or a permission."""
        choice = self.choices.get(place_id) or {}
        return ({"text": choice["description"], "author": choice.get("description_author", ""),
                 "at": choice.get("description_at", "")} if choice.get("description") else None)

    def peer(self, place_id: str) -> dict[str, bool] | None:
        """A linked Ouroboros's two owner facts (``mine``, ``may_start``) for this connection, else None."""
        peer = (self.choices.get(place_id) or {}).get("peer")
        return dict(peer) if isinstance(peer, dict) else None


def place_model_route(place: Place, circle: Mapping[str, Any] | None) -> tuple[str, str]:
    """The place's chosen model and scope; an empty value follows consciousness. Aliases stay stored choices."""
    if place.model:
        return place.model, "place"
    if circle and circle.get("model"):
        return circle["model"], "circle"
    return "", "consciousness"


def _records(document: dict) -> PlaceRecords:
    connections = document.get("connections", {})
    rows = {key: _decode(value, connections.get(key)) for key, value in sorted(document["places"].items())}
    choices = {key: row for key, row in document.get("place_choices", {}).items()
               if key in rows and row["connected_revision"] == rows[key].connected_revision}
    return PlaceRecords(document["revision"], rows, tuple(document.get("circles", ())), choices, document.get("migration", {}))


def place_records(drive_root: Any, *, persist_import: bool = True) -> PlaceRecords:
    """One snapshot. A display projects unimported legacy rows in memory, unrecorded (``PlaceRecords.recorded``)."""
    from ouroboros.places_migration import import_recorded
    current = _read(drive_root)
    if not import_recorded(current) and not persist_import:
        return replace(_records(_migrated_document(drive_root, current)), recorded=False)
    return _records(current if import_recorded(current) else migrate_places(drive_root))


def load_places(drive_root: Any) -> list[Place]:
    return list(place_records(drive_root).places.values())


def migration_problems(drive_root: Any, records: PlaceRecords | None = None) -> list[dict]:
    return list((records or place_records(drive_root, persist_import=False)).migration.get("problems", []))


def place_room_index(drive_root: Any, place_id: str, *, details: bool = False) -> list[dict]:
    from ouroboros.place_arrivals import room_index
    return room_index(drive_root, get_place(drive_root, place_id, persist_import=False), details=details)


def get_place(drive_root: Any, place_id: str, *, persist_import: bool = True) -> Place:
    rows = load_places(drive_root) if persist_import else place_records(drive_root, persist_import=False).places.values()
    for place in rows:
        if place.place_id == place_id:
            return place
    raise PlaceError("place_not_found", "place_id")


def resolve_place(drive_root: Any, *, connector: str, provider: str = "", account_id: str = "",
                  conversation_id: str = "", binding_id: str = "", thread_id: str = "",
                  places: Iterable[Place] | None = None, owner_bot: str = "") -> Place | None:
    """``places``: an already read set (``place_records``), else the store is read now. ``owner_bot``: the owner's own
    Telegram bot A; with it, an ``owner_bot`` place serves only A and an ordinary place never serves A, so the two
    contributions of one connector never borrow each other's account or state (``_owner_bot_eligible``)."""
    candidates = []
    for place in (places_of_connector(drive_root, connector) if places is None
                  else [place for place in places if place.connector == connector]):
        if not _owner_bot_eligible(place, owner_bot, [account_id] if account_id else []):
            continue
        if binding_id and binding_id not in (place.place_id, *place.legacy_binding_ids):
            continue
        if provider and provider != place.provider:
            continue
        if account_id and place.account_id and account_id != place.account_id:
            continue
        if conversation_id and place.conversation_id and conversation_id != place.conversation_id:
            continue
        if place.thread_id and (provider or account_id or conversation_id or thread_id) and place.thread_id != thread_id:
            continue
        candidates.append(place)
    candidates.sort(key=lambda p: (bool(p.account_id), bool(p.conversation_id), bool(p.thread_id)), reverse=True)
    if not candidates:
        return None
    first = candidates[0]
    if len(candidates) > 1 and (first.account_id, first.conversation_id, first.thread_id) == (
            candidates[1].account_id, candidates[1].conversation_id, candidates[1].thread_id):
        raise PlaceError("place_ambiguous", "place_id")
    return first


def places_of_connector(drive_root: Any, connector: str) -> list[Place]:
    return [place for place in load_places(drive_root) if place.connector == connector]


def account_in_place_scope(place: Place, account_id: str) -> bool:
    """An account may be addressed by the place itself or its declared destination.

    IDs are exact connector-owned keys, not sender addresses or display labels.
    An absent/wildcard account keeps the existing connector-wide scope.
    """
    return (place.account_id in ("", "*", account_id)
            or bool(place.destination and place.destination.get("account_id", "") in ("", "*", account_id)))


def place_for_target(drive_root: Any, *, connector: str, targets: Mapping[str, list[str]], conversation: str = "",
                     thread: str = "", provider: str = "", match: str = MATCH_SCOPE,
                     owner_bot: str = "") -> tuple[Place | None, bool]:
    """Resolve declared target values against stored account/conversation ids.

    Multiple destinations must be checked separately by the dispatch caller. An unresolved value inside an account's
    place scopes stays unknown. An explicit account outside every applicable scope is an ordinary, unbound tool
    target. ``match`` selects the matcher (``target_place``).
    """
    rows = [p for p in places_of_connector(drive_root, connector) if not provider or p.provider == provider]
    return target_place(rows, targets=targets, conversation=conversation, thread=thread, match=match, owner_bot=owner_bot)


def _target_rooms(targets, thread):
    return (str(value) for key, group in targets.items() if key not in {thread, "thread_id", "account_id"}
            for value in group if str(value))


def witnessed_target(siblings, witnesses, *, targets, conversation, thread, effect, touch=None,
                     match=MATCH_SCOPE, owner_bot="") -> tuple[Place | None, bool]:
    """Safety's view of one lookup, before effects at the same place are joined. Dispatch's winner
    establishes a binding only if the matching scopes agree on the provider and sending account.
    Keep every possible route for addressed messages, including a target with no conversation selector."""
    choices = {}
    place, known = target_place(siblings, targets=targets, conversation=conversation, thread=thread,
                                match=match, owner_bot=owner_bot, candidates=choices)
    rooms = tuple(targets.get(conversation, ()) if conversation else _target_rooms(targets, thread))
    threads, accounts = tuple(targets.get(thread, ())), tuple(targets.get("account_id", ()))
    broad = set()
    if place and not accounts:
        # A connector-wide fallback names no competing sender. Keep its restrictions when
        # dispatch chose a named room. A different provider or matched destination still counts.
        winner = place.provider, place.account_id, place.place_id
        if (match == MATCH_SCOPE and place.account_id not in ("", "*") and winner in choices
                and (place.conversation_id in rooms or (place.destination or {}).get("conversation_id") in rooms)):
            broad = {key for key, p in choices.items() if key[0] == place.provider and key[1] in ("", "*")
                     and p.account_id in ("", "*") and not p.conversation_id and not p.thread_id}
        # The guard infers the place's own account. A destination scope alone may have matched another.
        choices[winner] = place
    senders = choices.keys() - broad
    resolved = place is not None and len({route[:2] for route in senders}) == 1
    key = rooms, threads, accounts, match, touch
    witnesses.setdefault(key, set()).update(senders if resolved else choices)
    if not choices:
        return place, known
    if not resolved and touch is not None:
        witnesses.setdefault("possible_touches", {})[touch] = sorted({pid for _, _, pid in choices})
    for provider, account, pid in sorted(broad if resolved else choices):
        record = choices[provider, account, pid]
        row = witnesses.setdefault("possible", {}).setdefault(pid, {
            "place_id": pid, "place_label": record.label, "place_state": record.state,
            "provider": provider, "account_id": record.account_id, "candidate": True, "possible_routes": []})
        if not resolved:
            row["possible_routes"].append({"effect": effect, "account_id": account, **(
                {"touch": touch} if touch is not None else {"targets": list(rooms), "threads": list(threads)})})
    return (place, known) if resolved else (None, False)


def _owner_bot_eligible(place: Place, owner_bot: str, accounts: Iterable[str]) -> bool:
    """An ``owner_bot`` place, by its stored role whichever bot holds the bridge's token today, serves only a lookup
    naming the owner's own bot A now (``owner_bot``), and an ordinary place never serves A: the two contributions of
    one connector keep separate accounts, states and confirmations, and a lookup naming no A (none today, or a caller
    that names none) never lands in a place of the personal bridge. Other connectors have no such place."""
    from ouroboros.telegram_owner_bot import is_owner_bot_place
    want_owner = bool(owner_bot) and owner_bot in {str(account) for account in accounts if account}
    return is_owner_bot_place(place) == want_owner


def _named_rank(place: Place, accounts: set, conversations: set, threads: set, fold: bool, candidates=None) -> tuple | None:
    """How specifically the primary or destination scope naming one of ``conversations`` (casefolded when ``fold``;
    account and thread exact) matches: its own account (``*`` names none, as ``""``), then thread; None if neither."""
    destination = place.destination or {}
    scopes = [(place.account_id, place.conversation_id, place.thread_id),
              *([tuple(destination.get(key, "") for key in ("account_id", "conversation_id", "thread_id"))] if destination else [])]
    matches = [(account, topic) for account, room, topic in scopes
               if room and (room.casefold() if fold else room) in conversations
               and (not accounts or account in {"", "*"} or account in accounts) and (not topic or topic in threads)]
    if candidates is not None:
        for account, _ in matches:
            candidates.update({(place.provider, sender, place.place_id): place for sender in accounts or (account,)})
    return max(((account not in {"", "*"}, bool(topic)) for account, topic in matches), default=None)


def target_place(places: list[Place], *, targets: Mapping[str, list[str]],
                 conversation: str = "", thread: str = "", match: str = MATCH_SCOPE,
                 owner_bot: str = "", candidates: dict | None = None) -> tuple[Place | None, bool]:
    """Match outbound targets, including declared destinations, in the supplied scopes.

    Dispatch loads the connector's current places; a retained outbox also uses
    this matcher to validate its particular bound place. Ingress stays separate.
    ``match=exact`` (an extra address constraint, never a resource) takes only places whose primary or destination scope
    names the conversation, which it needs, ranked by that matched scope, a Silent/Paused one first among equals; none
    is a known absence, never a broad, account-only or unknown fallback (``exact_casefold``: those ids casefolded).
    Optional ``candidates`` maps (provider, account, place id) to each matching place, including the singleton
    fallback. Only the scope that matched contributes its account.
    """
    if match not in MATCHES:
        raise ValueError(f"match is {' or '.join(MATCHES)}, not {match!r}")
    places = [place for place in places if _owner_bot_eligible(place, owner_bot, targets.get("account_id", []))]
    if match != MATCH_SCOPE:
        fold = match == MATCH_EXACT_CASEFOLD
        conversations = {key.casefold() if fold else key for key in map(str, targets.get(conversation) or []) if key}
        if not conversations:
            raise ValueError("an exact match names its conversation")
        ranked = [((rank, place.state != STATE_ACTIVE), place) for place in places if (rank := _named_rank(
            place, set(targets.get("account_id", [])), conversations, set(targets.get(thread or "thread_id", [])),
            fold, candidates))]
        return max(ranked, key=lambda item: item[0], default=(None, None))[1], True
    if not places:
        return None, True
    values = set(_target_rooms(targets, thread))
    conversations = set(targets.get(conversation, [])) if conversation else values
    threads = set(targets.get(thread or "thread_id", []))
    accounts = set(targets.get("account_id", []))
    values |= accounts
    if not values and not any(conversations):
        return None, False
    def matches(account, room, topic):
        return ((not accounts or account in {"", "*"} or account in accounts)
                and (not topic or topic in threads)
                and ((room and room in conversations)
                     or (not room and account and (account in values or (accounts and account == "*")))))
    def account_scope(place):
        return (not place.conversation_id and not place.thread_id
                and (not accounts or place.account_id in {"", "*"} or place.account_id in accounts))

    exact = []
    for p in places:
        direct = matches(p.account_id, p.conversation_id, p.thread_id)
        dest = p.destination
        routed = dest and (not direct or candidates is not None) and matches(
            dest.get("account_id", ""), dest.get("conversation_id", ""), dest.get("thread_id", ""))
        if direct or routed:
            exact.append(p)
        if candidates is not None:
            if direct or account_scope(p):
                candidates.update({(p.provider, sender, p.place_id): p for sender in accounts or (p.account_id,)})
            if routed:
                candidates.update({(p.provider, sender, p.place_id): p for sender in accounts or (dest.get("account_id", ""),)})
    if exact:
        # A caller passing several targets must not hide a blocked one behind an active one.
        exact.sort(key=lambda p: (bool(p.account_id), bool(p.conversation_id), bool(p.thread_id),
                                  p.state != STATE_ACTIVE), reverse=True)
        return exact[0], True
    broad = [p for p in places if not p.account_id and not p.conversation_id and not p.thread_id]
    if len(broad) == 1:
        return broad[0], True
    if len(places) == 1 and account_scope(places[0]):
        return places[0], True
    if accounts and not accounts.intersection({"", "*"}) and not any(
            account_in_place_scope(place, account) for place in places for account in accounts):
        return None, True
    return None, False


def outbox_place(drive_root: Any, *, connector: str, provider: str, account_id: str,
                 conversation_id: str, thread_id: str = "", owner_bot: str = "") -> Place | None:
    """Current outbox scope; an opaque operation retains matching account holds. ``owner_bot`` fences the owner's own
    bot A from the connector's ordinary places (``_owner_bot_eligible``)."""
    if not conversation_id:
        restricted = next((p for p in places_of_connector(drive_root, connector)
                           if p.provider == provider and p.account_id in ("", "*", account_id)
                           and _owner_bot_eligible(p, owner_bot, [account_id] if account_id else [])
                           and p.state in {STATE_SILENT, STATE_PAUSED}), None)
        if restricted is not None:
            return restricted
    return resolve_place(drive_root, connector=connector, provider=provider, account_id=account_id,
                         conversation_id=conversation_id, thread_id=thread_id, owner_bot=owner_bot)


def observed_facts(event: Any) -> tuple[str, ...]:
    """The facts attention reads on an event: the connector's own (an event with none is a legacy addressed
    message), plus ``from_bot`` when the connector names its author a bot."""
    facts = tuple(event.facts) if event.facts is not None else (FACT_LEGACY_ADDRESSED,)
    return (*facts, FACT_FROM_BOT) if event.actor.get("is_bot") is True else facts


def writes_as_owner(place: Place, identity: Mapping[str, Any] | None, account_id: str = "",
                    accounts: Iterable[OwnerAccount] | None = None) -> bool:
    """The place writes from my human's own account (``sends_as`` confirmed as theirs; ``accounts``: the ones that
    count here, ``counted_owner_accounts``): its posts are theirs."""
    sending = (identity or {}).get("sends_as") or {}
    return sending.get("kind") == "user" and is_owner_account(place, str(sending.get("id") or ""), account_id, accounts)


def own_account_event(place: Place, event: Any, accounts: Iterable[OwnerAccount] | None = None) -> bool:
    """Written by the account this place writes as (``identity.sends_as``): by me, through the connector or any other
    tool that acts as that account (my posts; a provider that does not name an edit's or merge's actor reports those
    without one, and its connector keeps them from reading as replies). It stays in the room and my next own wake and
    never wakes me. Not where that account is my human's own (their posts there are their words), and never for an
    actor the connector reports unauthenticated (a mail From proves nothing) or an event without an identity."""
    identity = getattr(event, "identity", None) or {}
    sender = str((identity.get("sends_as") or {}).get("id") or "").strip()
    actor = str(event.actor.get("platform_actor_id") or event.actor.get("id") or "").strip()
    return (bool(sender) and actor == sender and event.actor.get("authenticated") is not False
            and not writes_as_owner(place, identity, event.account_id, accounts))


def wake_matches(place: Place, facts: Iterable[str], *, require_bot_opt_in: bool = False) -> tuple[WakeItem, ...]:
    """A checked kind matches its fact (``any_message`` matches any message) for either author kind.
    ``from_bot`` is additive for ordinary attention; the opening of a call keeps its explicit bot opt-in."""
    present = set(facts)
    if require_bot_opt_in and FACT_FROM_BOT in present and not any(item.fact == FACT_FROM_BOT for item in place.wakes):
        return ()
    return tuple(item for item in place.wakes if item.fact in present or item.fact == FACT_ANY_MESSAGE)


def is_owner_account(place: Place, platform_actor_id: str, account_id: str = "",
                     accounts: Iterable[OwnerAccount] | None = None) -> bool:
    """``accounts``: the ones that count in this place (``counted_owner_accounts``); None, its own rows alone."""
    return owner_account_matches(place.owner_accounts if accounts is None else accounts, platform_actor_id, account_id)


def owner_account_matches(owner_accounts: Iterable[OwnerAccount], platform_actor_id: str, account_id: str) -> bool:
    """Pure account-scoped owner match shared by actors and credential identities."""
    actor = str(platform_actor_id or "").strip()
    return bool(actor) and any(a.platform_actor_id == actor and (not a.account_id or a.account_id == account_id)
                               for a in owner_accounts)


def counted_owner_accounts(places: Iterable[Place]) -> dict[str, tuple[OwnerAccount, ...]]:
    """Each place's owner accounts that count there now: its own rows, then every account confirmed in another place
    of the same connector account (its connector and provider), scoped to the account that confirmation was for (its
    own ``account_id``, else that place's; neither: every account, as inside that place). One confirmation counts on
    the whole bot or app; a note may still say my human's words in one room are not orders, which is my reading,
    never a host gate. Derived at every read from the stored rows: nothing is copied into a place."""
    rows = list(places)
    shared, result = {}, {}
    for place, group, confirmations in _confirmation_groups(rows, rows):
        if place.owner_accounts:
            # Local confirmations keep their original scope and come first.
            result[place.place_id] = place.owner_accounts + tuple(
                account for source, account in confirmations if source.place_id != place.place_id)
        else:
            if group not in shared:
                shared[group] = tuple(account for _, account in confirmations)
            result[place.place_id] = shared[group]
    return result


def owner_account_sources(places: Iterable[Place], place: Place) -> Iterable[tuple[Place, OwnerAccount]]:
    """The counted accounts of this place, with each stored confirmation's source."""
    yield from ((place, account) for account in place.owner_accounts)
    yield from confirmed_elsewhere(places, place)


def confirmed_elsewhere(places: Iterable[Place], place: Place) -> list[tuple[Place, OwnerAccount]]:
    """``(other place, account)`` for each account another place of ``place``'s connector account confirms, scoped
    to the account it was confirmed for (``counted_owner_accounts``); the sheet names where each was confirmed.
    The owner's own bot (``owner_bot``) and the connector's ordinary bot never share confirmations across their
    contributions: a legacy whole-account confirmation of the separate bot is not the personal bot's owner."""
    _, _, confirmations = next(_confirmation_groups(places, [place]))
    return [(source, account) for source, account in confirmations if source.place_id != place.place_id]


def _confirmation_groups(places: Iterable[Place], targets: list[Place]):
    """Scope each confirmation once, in source order. Only personal bots need a separate group per bot id."""
    from ouroboros.telegram_owner_bot import is_owner_bot_place

    def scope(row):
        return row.connector, row.provider, is_owner_bot_place(row)

    groups = {}
    for target in targets:
        key = scope(target)
        groups.setdefault(key, {}).setdefault(target.account_id if key[2] else "", [])
    for other in places:
        if not other.owner_accounts or not (group := groups.get(scope(other))):
            continue
        for account in other.owner_accounts:
            scoped = replace(account, account_id=account.account_id or other.account_id)
            if is_owner_bot_place(other) and scoped.account_id not in ("", "*"):
                if scoped.account_id in group:
                    group[scoped.account_id].append((other, scoped))
            else:
                for entries in group.values():
                    entries.append((other, scoped))
    for target in targets:
        key = scope(target)
        bot = target.account_id if key[2] else ""
        yield target, (key, bot), groups[key][bot]


def place_rows(drive_root: Any) -> dict[str, Place]:
    """Every place as stored now, by id: one read, never a migration (``load_places`` may write). An
    unreadable document raises ``PlaceError``: unknown, never "no place"."""
    current = _read(drive_root)
    connections = current.get("connections", {})
    return {key: _decode(value, connections.get(key)) for key, value in current["places"].items()}


class OwnerAccounts(dict):
    """One ``place_owner_accounts`` snapshot: place id -> the owner accounts that count there, and ``sent``, the
    provider identities of messages I posted as an account (``own_sends``), which are never my human's words."""

    def __init__(self, accounts: Mapping[str, tuple[OwnerAccount, ...]] | None = None, sent: Iterable = ()) -> None:
        super().__init__(accounts or {})
        self.sent = frozenset(sent)


def place_owner_accounts(drive_root: Any, *, records: PlaceRecords | None = None) -> OwnerAccounts:
    """Every place's counted owner accounts as stored now (``counted_owner_accounts`` over ``place_rows``) with my
    recorded sends (``own_sends.sent_identities``): one read of each for a pass. Unknown, never "no owner"."""
    from ouroboros.own_sends import sent_identities

    rows = records.places if records is not None else place_rows(drive_root)
    return OwnerAccounts(counted_owner_accounts(rows.values()), sent_identities(drive_root))


def forwarded_message(message: Any) -> bool:
    """A connector's recorded forward carries another author's words, even when my human sent it: the account stays
    theirs (``owner_author``), the words never become theirs (``owner_words.owner_row``, ``place_confirmed_words``,
    ``dialogue_provenance.owner_speech``)."""
    return bool(_fields({"message": message}, "message").get("forward_origin"))


def accepted_source(row: Any) -> Mapping[str, Any]:
    """An inbound row, or the one a mailbox entry carries as its delivery's witness (``origin_message_row``)."""
    row = _fields({"row": row}, "row")
    return _fields(_fields(row, "origin_message_row"), "row") or row


def forwarded_row(row: Any) -> bool:
    """``forwarded_message`` of an inbound row, from a place or from my human's own door (their private bot, whose rows
    are Main's), or of the mailbox entry that delivers it. Whose words, never who sent them."""
    row = accepted_source(row)
    return row.get("direction") == "in" and forwarded_message(_fields(row, "transport").get("message"))


def owner_author(accounts: Mapping[str, Iterable[OwnerAccount]], place_id: str, actor: Any, account_id: str,
                 conversation_id: str = "", message: Any = None) -> bool:
    """A place message as my human's own words now: its actor is an account its place's connector account confirms
    (``accounts``, one ``place_owner_accounts`` snapshot), reported neither unauthenticated nor a program (``origin:
    "machine"``, or a linked Ouroboros, ``kind: "ouroboros"``: facts that only lower authority), and not a message I
    posted as an account (its provider identity
    among ``accounts.sent``, never compared by its words: my human repeating my words is still my human). Provenance
    of the words, never whom they are for; who sent a forward, never whose words it carries (``forwarded_message``)."""
    from ouroboros.own_sends import message_identity

    actor = actor if isinstance(actor, Mapping) else {}
    actor_id = str(actor.get("platform_actor_id") or actor.get("id") or "").strip()
    return (actor.get("authenticated") is not False and actor.get("origin") != "machine"
            and actor.get("kind") != "ouroboros"
            and owner_account_matches(accounts.get(place_id, ()), actor_id, str(account_id or ""))
            and message_identity(conversation_id, message) not in getattr(accounts, "sent", frozenset()))


def owner_event_now(drive_root: Any, place_id: str, event: Any) -> bool:
    """``owner_author`` for one place event (a captured event, or the facts its record keeps) over the stores as they
    stand now, so a confirmation made after a turn began counts for what that turn reads later and a message I posted
    there never does; without readable places nobody is confirmed."""
    facts = event if isinstance(event, Mapping) else {
        key: getattr(event, key, None) for key in ("actor", "account_id", "conversation_id", "message")}
    try:
        accounts = place_owner_accounts(drive_root) if drive_root is not None else OwnerAccounts()
    except PlaceError:
        return False
    return owner_author(accounts, str(place_id or ""), facts.get("actor"), str(facts.get("account_id") or ""),
                        str(facts.get("conversation_id") or ""), facts.get("message"))


def _fields(value: Any, key: str) -> Mapping[str, Any]:
    found = value.get(key) if isinstance(value, Mapping) else None
    return found if isinstance(found, Mapping) else {}


def row_place_id(row: Mapping[str, Any]) -> str:
    """The place a stored room row came through: its provenance stamp (kept beside the text), else its own field."""
    return str(_fields(row, "presence_provenance").get("place_id") or row.get("place_id") or "")


def owner_confirmed_row(row: Mapping[str, Any], accounts: Mapping[str, Iterable[OwnerAccount]]) -> bool:
    """A place row as my human's own words now (``owner_author`` over one ``place_owner_accounts`` read per pass).

    The answer is the current confirmation, as the room's history shows it (``gateway.place_history``): confirming
    an account names its earlier rows too, and withdrawing a mistaken confirmation unnames them; what caused a work
    is the admission's own snapshot instead (``focus.actor.owner_confirmed``), with the same rule. Only facts a
    stored row keeps beside its text are read (``memory_inventory._META_FIELDS``). An imported earlier message
    (``presence_history``) is never confirmed. A place where I write from my human's own account (``sends_as``
    confirmed, CREATING_SKILLS "Who the connector writes as") confirms their rows as theirs, as admission does; the
    connector filters its own sends, and a message I posted through another tool acting as that account is known by
    its provider identity (``own_sends``), never by its words.
    """
    transport = _fields(row, "transport")
    return not isinstance(row.get("historical_import"), Mapping) and owner_author(
        accounts, row_place_id(row), _fields(transport, "actor"), str(transport.get("account_id") or ""),
        str(transport.get("conversation_id") or ""), _fields(transport, "message"))


def note_identity(place_id: str, index: int, note: NoteEntry) -> str:
    return note.note_id or hashlib.sha256(f"{place_id}:{index}:{note.text}".encode()).hexdigest()[:24]


def place_summary(place: Place) -> Mapping[str, Any]:
    """The public and persisted row stays readable by bodies predating bindings."""
    row = asdict(place)
    row.pop("connected_revision")
    return row


def _expected(value: Any) -> int | None:
    if value is not None and (type(value) is not int or value < 0):
        raise PlaceError("place_revision_invalid", "expected_revision", "place_revision_invalid: expected_revision must be a whole number.")
    return value


def _transact(drive_root: Any, mutate: Any, author: str = "", by: Any = None) -> None:
    """One locked read-modify-write of the place document after the legacy import (same lock file): ``mutate(document)``
    returns the next document or None (nothing written); removed words are kept first (``place_words_history``)."""
    from ouroboros.place_words_history import keeping
    from ouroboros.places_migration import after_place_write

    def apply(before):
        return after_place_write(before, mutate(before))

    load_places(drive_root)
    update_json_locked(places_path(drive_root), keeping(drive_root, apply, author, by),
                       strict_existing_dict=True, reject_existing_empty_dict=True)


def _with_choices(document: dict, choices: dict) -> dict:
    document = {**document, "place_choices": choices}
    if not choices:
        document.pop("place_choices")
    return document


def _write(drive_root: Any, place_id: str, change: Any, expected_revision: int | None = None,
           choose: Any = None, author: str = "", by: Any = None) -> Place | None:
    """One place's change; ``choose(choice, document)`` updates its connection choices in the same transaction.
    A changed choice is a change of the place: its revision moves (its connection's written revision with it), so a
    sheet holding the older revision meets a conflict instead of overwriting."""
    _expected(expected_revision)
    result = None

    def mutate(current: dict) -> dict | None:
        nonlocal result
        connections = current.get("connections", {})
        old = (_decode(current["places"][place_id], connections.get(place_id))
               if place_id in current["places"] else None)
        if expected_revision is not None and (old.revision if old else 0) != expected_revision:
            raise PlaceError("place_revision_conflict", "revision", f"Current revision: {old.revision if old else 0}")
        result = change(old)
        choices = dict(current.get("place_choices", {}))
        stored = choices.get(place_id)
        before = ({key: value for key, value in stored.items() if key != "connected_revision"}
                  if old and stored and stored["connected_revision"] == old.connected_revision else {})
        after = {} if result is None else choose(before, current) if choose else before
        if result == old and after == before:
            return None
        revision = current["revision"] + 1
        rows = dict(current["places"])
        if result is None:
            rows.pop(place_id, None)
        else:
            result = _validate(replace(result, revision=revision,
                                       connected_revision=old.connected_revision if old else revision))
            rows[place_id] = place_summary(result)
        connections = {key: value for key, value in connections.items() if key in rows}
        choices.pop(place_id, None)
        if result is not None:
            connections[place_id] = {"connected_revision": result.connected_revision, "written_revision": result.revision}
            if after:
                choices[place_id] = {**after, "connected_revision": result.connected_revision}
        return _with_choices({**current, "revision": revision, "places": rows, "connections": connections}, choices)

    _transact(drive_root, mutate, author, by)
    return result


def connect_place(drive_root: Any, *, connector: str, provider: str, label: str = "", account_id: str = "",
                  conversation_id: str = "", scope: str = "account", wakes: Iterable[str] = (),
                  contribution_id: str = "", place_id: str = "", state: str = STATE_ACTIVE,
                  first: Mapping[str, Any] | None = None, author: str = AUTHOR_OWNER) -> Place:
    """A repeated Connect is idempotent; a refreshed connector cannot replace choices. ``first`` is what an Add says
    about a new place (``note``, ``circle_id``, ``description``), written by ``author`` in the connecting transaction;
    for a place connected already it is refused (``place_exists``), so a repeated Add never writes it twice."""
    identity = (connector, provider, account_id, conversation_id, contribution_id)
    place_id = place_id or uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(identity)).hex
    candidate = _validate(Place(place_id=place_id, connector=connector, provider=provider, label=label or provider,
                               account_id=account_id, conversation_id=conversation_id, scope=scope,
                               contribution_id=contribution_id, state=state,
                               wakes=tuple(WakeItem(fact, AUTHOR_CONNECTOR) for fact in dict.fromkeys(wakes))))
    first = {key: value for key, value in (first or {}).items() if value != ""}
    if set(first) - {"note", "circle_id", "description"}:
        raise PlaceError("place_connect_invalid", "first")
    if first:
        _author(author)
    if "note" in first:
        candidate = _change_place(candidate, "add_note", author, {"text": first["note"]})

    def change(old: Place | None) -> Place:
        if old is not None and first:
            raise PlaceError("place_exists", "place", "place_exists: this place is connected already; change it on its "
                             "sheet.", place_id=old.place_id)
        return old or candidate

    def choose(choice: dict, document: dict) -> dict:
        for action, key in (("set_circle", "circle_id"), ("set_description", "description")):
            if key in first:
                choice = _change_choice(choice, action, author, {key: first[key]}, document)
        return choice
    return _write(drive_root, place_id, change, choose=choose)


_CHOICE_ACTIONS = ("set_circle", "set_description", "set_peer")


def _author(author: str) -> None:
    if author not in {AUTHOR_OWNER, AUTHOR_OUROBOROS}:
        raise PlaceError("place_author_invalid")


def edit_place(drive_root: Any, place_id: str, action: str, *, author: str,
               expected_revision: int | None = None, by: Any = None, **values: Any) -> Place | None:
    """One writer shared by owner HTTP and the place verb; author is a host fact. ``update`` applies several changes
    (``values["changes"]``, ``(action, values)`` pairs) in one transaction, the place's circle and description too."""
    _author(author)
    changes = values["changes"] if action == "update" else [(action, values)]
    if author != AUTHOR_OWNER and any(name == "confirm_owner_account" for name, _args in changes):
        raise PlaceError("place_owner_confirmation_required", "owner_accounts",
                         "Confirm this account from the owner's door or the place sheet.")

    was: list[tuple[str, str, str]] = []

    def change(old: Place | None) -> Place | None:
        if old is None:
            raise PlaceError("place_not_found", "place_id")
        was[:] = [(old.state, old.connector, old.conversation_id)]
        for name, args in changes:
            if name not in _CHOICE_ACTIONS:
                old = _change_place(old, name, author, args)
        return old

    def choose(choice: dict, document: dict) -> dict:
        for name, args in changes:
            if name == "set_peer" and document["places"][place_id].get("connector") != "ouroboros":
                raise PlaceError("place_peer_invalid", "peer", "place_peer_invalid: only a linked Ouroboros's place "
                                 "holds mine and may_start; this place is another connector's.")
            if name in _CHOICE_ACTIONS:
                choice = _change_choice(choice, name, author, args, document)
            elif name in ("set_wakes", "add_wake", "remove_wake") and document["places"][place_id].get("legacy_binding_ids"):
                choice = {k: v for k, v in choice.items() if k != "wake_import"}
                choice["wakes_reviewed"] = True
        return choice
    place = _write(drive_root, place_id, change, expected_revision, choose, author, by)
    if (author == AUTHOR_OWNER and place is not None and place.connector == "ouroboros" and was
            and was[0][0] != STATE_ACTIVE and place.state == STATE_ACTIVE):  # my human made a link's place Active again
        from ouroboros.peer_replies import resume_returned

        resume_returned(drive_root, link_id=place.conversation_id)  # what that link is still owed goes now
    if was and was[0][1] == "ouroboros" and (place is None or place.state != was[0][0]):
        try:
            from ouroboros import peer_ssh_manager

            peer_ssh_manager.sync_place(drive_root, place_id, link_id=was[0][2])
        except Exception:  # noqa: BLE001 - place edit already landed; holder reconciles on next sync
            pass
    return place


def _change_choice(choice: dict, action: str, author: str, values: Mapping[str, Any], document: Mapping[str, Any]) -> dict:
    """A place's circle (``circle_id``, "" for none) or its description ("" clears it). The same circle or line saved
    again keeps an owner's authorship: only my human's deliberate save makes an earlier one of mine theirs.
    ``set_peer`` (a linked Ouroboros's ``mine`` and ``may_start``) is my human's alone, at their door."""
    if action == "set_peer":
        if author != AUTHOR_OWNER:
            raise PlaceError("place_peer_owner_only", "peer", "place_peer_owner_only: only your human sets these facts.")
        peer = {key: values.get(key) for key in ("mine", "may_start")}
        if any(type(value) is not bool for value in peer.values()):
            raise PlaceError("place_peer_invalid", "peer", "place_peer_invalid: mine and may_start are booleans.")
        return {**choice, "peer": peer, "peer_by": author, "peer_at": utc_now_iso()}
    key, by, at = (("circle_id", "placed_by", "placed_at") if action == "set_circle"
                   else ("description", "description_author", "description_at"))
    value = values.get(key, "")
    if not isinstance(value, str):
        raise PlaceError("place_invalid_string", key)
    value = value.strip() if key == "circle_id" else " ".join(value.split())
    if key == "circle_id" and value and not any(row["circle_id"] == value for row in document.get("circles", ())):
        raise PlaceError("circle_not_found", "circle_id", "circle_not_found: no circle has this id; list the circles first.")
    if key == "description" and len(value) > DESCRIPTION_MAX:
        raise PlaceError("place_description_invalid", "description",
                         f"place_description_invalid: a description is one short line of at most {DESCRIPTION_MAX} characters.")
    if not value:
        return {name: item for name, item in choice.items() if name not in (key, by, at)}
    if choice.get(key) == value and choice.get(by) in (*OWNER_VOICE, author):
        return choice
    return {**choice, key: value, by: author, at: utc_now_iso()}


def _circle_index(circles: list, circle_id: Any) -> int:
    index = next((i for i, row in enumerate(circles) if circle_id and row["circle_id"] == circle_id), None)
    if index is None:
        raise PlaceError("circle_not_found", "circle_id", "circle_not_found: no circle has this id; list the circles first.")
    return index


def _circle_name(value: Any, circles: Iterable[Mapping[str, Any]], own_id: str = "") -> str:
    if not isinstance(value, str) or not value.strip():
        raise PlaceError("circle_name_invalid", "name", "circle_name_invalid: a circle needs a name.")
    name = " ".join(value.split())
    if len(name) > CIRCLE_NAME_MAX:
        raise PlaceError("circle_name_invalid", "name", f"circle_name_invalid: a name is at most {CIRCLE_NAME_MAX} characters.")
    if any(row["circle_id"] != own_id and row["name"].casefold() == name.casefold() for row in circles):
        raise PlaceError("circle_name_taken", "name", "circle_name_taken: another circle has this name.")
    return name


def _circle_string(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise PlaceError("place_invalid_string", field)
    return value.strip()


def _validate_place_model(model: str) -> None:
    if not model:
        return
    from ouroboros.remote_recipients import place_model_refusal
    code, message = place_model_refusal(model)
    if code:
        raise PlaceError(code, "model", message)


def create_circle(drive_root: Any, *, name: str, text: str = "", model: str = "", author: str) -> dict:
    """A new circle at the end of the order; its words, when given, are ``author``'s."""
    _author(author)
    words, model, made = _circle_string(text, "text"), _circle_string(model, "model"), {}
    _validate_place_model(model)

    def mutate(current: dict) -> dict:
        circles, revision = list(current.get("circles", ())), current["revision"] + 1
        circle_id = uuid.uuid4().hex[:12]
        while any(row["circle_id"] == circle_id for row in circles):
            circle_id = uuid.uuid4().hex[:12]
        made.clear()
        made.update(circle_id=circle_id, name=_circle_name(name, circles), text=words, model=model,
                    text_author=author if words else "", text_at=utc_now_iso() if words else "", revision=revision)
        return {**current, "revision": revision, "circles": [*circles, dict(made)]}

    _transact(drive_root, mutate)
    return made


def edit_circle(drive_root: Any, circle_id: str, *, author: str, expected_revision: int | None = None,
                name: str | None = None, text: str | None = None, model: str | None = None, by: Any = None) -> dict:
    """Change a circle's name, words or model. Name/model edits keep word authorship; new words are ``author``'s.
    The same words saved again stay my human's unless my human saves them (then they become theirs)."""
    _author(author)
    _expected(expected_revision)
    if name is None and text is None and model is None:
        raise PlaceError("circle_update_invalid", "circle", "circle_update_invalid: give a name, words or model.")
    words, saved = None if text is None else _circle_string(text, "text"), {}
    model = None if model is None else _circle_string(model, "model")

    def mutate(current: dict) -> dict | None:
        circles = list(current.get("circles", ()))
        index = _circle_index(circles, circle_id)
        old = circles[index]
        if expected_revision is not None and old["revision"] != expected_revision:
            raise PlaceError("circle_revision_conflict", "revision", f"Current revision: {old['revision']}")
        row = {**old, **({"name": _circle_name(name, circles, circle_id)} if name is not None else {})}
        if model is not None:
            _validate_place_model(model)
            row["model"] = model
        if words is not None and (words != old["text"] or (words and old["text_author"] not in (*OWNER_VOICE, author))):
            row.update(text=words, text_author=author if words else "", text_at=utc_now_iso() if words else "")
        saved.clear()
        saved.update(old)
        if row == old:
            return None
        circles[index] = {**row, "revision": current["revision"] + 1}
        saved.update(circles[index])
        return {**current, "revision": current["revision"] + 1, "circles": circles}

    _transact(drive_root, mutate, author, by)
    return saved


def delete_circle(drive_root: Any, circle_id: str, *, author: str, expected_revision: int | None = None,
                  by: Any = None) -> dict:
    """Remove a circle. Its places stay connected and keep their notes, descriptions and states; they leave the
    circle in the same transaction (each one's revision moves). Returns the removed circle, its words included, and
    the places it detached; its words stay in their history (``place_words_history``)."""
    _expected(expected_revision)
    outcome: dict[str, Any] = {}

    def mutate(current: dict) -> dict:
        circles = list(current.get("circles", ()))
        index = _circle_index(circles, circle_id)
        if expected_revision is not None and circles[index]["revision"] != expected_revision:
            raise PlaceError("circle_revision_conflict", "revision", f"Current revision: {circles[index]['revision']}")
        removed, records, revision = circles.pop(index), _records(current), current["revision"] + 1
        rows, connections = dict(current["places"]), dict(current.get("connections", {}))
        choices, detached = dict(current.get("place_choices", {})), []
        for key, choice in list(choices.items()):
            if choice.get("circle_id") != circle_id:
                continue
            if key in records.choices:  # a member now, not a choice an older connection left
                place = replace(records.places[key], revision=revision)
                rows[key] = place_summary(place)
                connections[key] = {"connected_revision": place.connected_revision, "written_revision": revision}
                detached.append({"place_id": key, "label": place.label})
            rest = {name: value for name, value in choice.items() if name not in ("circle_id", "placed_by", "placed_at")}
            if set(rest) - {"connected_revision"}:
                choices[key] = rest
            else:
                choices.pop(key)
        outcome.clear()
        outcome.update(circle=removed, detached=detached)
        return _with_choices({**current, "revision": revision, "places": rows, "connections": connections,
                              "circles": circles}, choices)

    _transact(drive_root, mutate, author, by)
    return outcome


def _change_place(old: Place | None, action: str, author: str, values: dict) -> Place | None:
    if old is None:
        raise PlaceError("place_not_found", "place_id")
    if action == "disconnect":
        return None
    if action in {"set_state", "set_working_folder", "set_model"}:
        field = {"set_state": "state", "set_working_folder": "working_folder", "set_model": "model"}[action]
        value = values.get(field, "")
        if not isinstance(value, str):
            raise PlaceError("place_invalid_string", field)
        if field == "state" and value.strip() == STATE_ACTIVE and author != AUTHOR_OWNER:
            raise PlaceError("place_activation_owner_only", "state")
        if field == "model":
            _validate_place_model(value.strip())
        return replace(old, **{field: value.strip()})
    if action == "set_wakes":
        facts = values.get("wakes")
        if not isinstance(facts, list) or any(not valid_wake_fact(f) for f in facts):
            raise PlaceError("place_wake_invalid", "wakes")
        added_signals = {f for f in facts if is_wake_signal(f)} - {w.fact for w in old.wakes}
        if added_signals and not added_signals <= declared_fact_labels(old).keys():
            raise PlaceError("place_wake_undeclared", "wakes", "place_wake_undeclared: this connector has not declared that signal; turn it on or choose a listed kind.")
        return replace(old, wakes=tuple(next((w for w in old.wakes if w.fact == fact), WakeItem(fact, author)) for fact in dict.fromkeys(facts)))
    if action in {"add_wake", "remove_wake"}:
        fact = values.get("fact", "")
        if not valid_wake_fact(fact):
            raise PlaceError("place_wake_invalid", "fact")
        if action == "add_wake" and is_wake_signal(fact) and fact not in declared_fact_labels(old):
            raise PlaceError("place_wake_undeclared", "fact", "place_wake_undeclared: this connector has not declared that signal; turn it on or choose a listed kind.")
        items = tuple(w for w in old.wakes if w.fact != fact)
        if action == "add_wake":
            items += (WakeItem(fact, author),)
        return replace(old, wakes=items)
    if action == "add_note":
        text = values.get("text", "")
        if not isinstance(text, str) or not text.strip():
            raise PlaceError("place_note_invalid", "text")
        return replace(old, notes=old.notes + (NoteEntry(text, author, utc_now_iso(), uuid.uuid4().hex),))
    if action == "remove_note":
        index = values.get("index")
        if values.get("note_id"):
            index = next((i for i, note in enumerate(old.notes) if note_identity(old.place_id, i, note) == values["note_id"]), None)
        if type(index) is not int or not 0 <= index < len(old.notes):
            raise PlaceError("place_note_invalid", "index")
        return replace(old, notes=old.notes[:index] + old.notes[index + 1:])
    if action in {"confirm_owner_account", "revoke_owner_account"}:
        if action == "confirm_owner_account" and old.connector == "ouroboros":
            raise PlaceError("place_account_invalid", "confirm_owner_account",
                             "a linked Ouroboros is an agent, never an owner account")
        actor = values.get("platform_actor_id", "")
        account = values.get("account_id", old.account_id)
        if not isinstance(actor, str) or not actor.strip() or not isinstance(account, str):
            raise PlaceError("place_account_invalid", "platform_actor_id/account_id")
        entries = tuple(a for a in old.owner_accounts if (a.platform_actor_id, a.account_id) != (actor, account))
        if action == "confirm_owner_account":
            entries += (OwnerAccount(actor, str(values.get("label", "")), utc_now_iso(), account),)
        elif len(entries) == len(old.owner_accounts):
            scopes = [a.account_id for a in old.owner_accounts if a.platform_actor_id == actor]
            raise PlaceError("place_account_not_confirmed", "platform_actor_id/account_id",
                             f"place_account_not_confirmed: {actor} is not confirmed for account_id {account!r} here"
                             + (f"; it is for {', '.join(map(repr, scopes))}." if scopes else "."))
        return replace(old, owner_accounts=entries)
    raise PlaceError("place_action_invalid", "action")
