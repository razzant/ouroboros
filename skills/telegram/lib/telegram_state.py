"""Telegram bridge: settings/state file helpers + subagent-card rendering."""
from __future__ import annotations

import asyncio
import json
import pathlib
import threading
from functools import cache
from typing import Any, Dict

import httpx

# This native payload ships in lockstep with core. DEVELOPMENT.md requires this
# shared truncation/JSONL implementation to remain the single source of truth.
from ouroboros.utils import iter_jsonl_objects, truncate_review_artifact

from ..scripts.telegram_settings import load_settings
from .telegram_api import OUTBOUND_JOURNAL
from .telegram_i18n import Index
from .telegram_inbound import accepted_reply_target, owner_client_id, pending_reply_address, pending_work_reference
from .telegram_poll_binding import InjectNotAccepted


_RUNTIME_STATE_TIMEOUT_SEC = 2.0
_MAX_MESSAGE_REFS = 1000
_MESSAGE_REFS_LOCK = threading.RLock()


class TelegramDestinationUnavailable(RuntimeError):
    """A row's proven address names another bot or chat than this client's (``_carried_here``): nothing is sent
    through this one, and its outbox record ends not delivered."""

    cause = "telegram_destination_unavailable"

    def __init__(self) -> None:
        super().__init__("The Telegram bot or chat this message is addressed to is not the current one; "
                         "it stays in Ouroboros.")


def _reference_state(api) -> dict:
    data = _read_json_file(_state_file(api, "message_refs.json"))
    return data if isinstance(data, dict) else {}


def _bot_references(state: dict, bot: str) -> tuple:
    """Where one bot's references live, and the prefix of its keys there: a Telegram message id
    means something only within (bot id, chat id).

    ``bot`` is the numeric id of the client that polled or sent. Every named bot's references
    share ``bots``, keyed ``<bot id>:<chat id>...``, under the map's bounds in one order, as before
    the map named its bots: a reference stays while it is among the newest, however many bots
    wrote after it. ``""`` (a token naming no bot, which no Bot API server accepts) is the file's
    top level, unprefixed, where references saved before the map named its bots also stay as they
    were: who made them is unknown, and a matching message id proves nothing, so no named bot ever
    reads them as its own.
    """
    if not bot:
        return state, ""
    scoped = state.get("bots")
    return (scoped if isinstance(scoped, dict) else {}), f"{bot}:"


def _message_refs(api, bot: str) -> dict:
    """Bounded transport index, never authority for host routing or authorship: ``bot``'s own
    references, keyed ``<chat id>:<message id>``, oldest first."""
    scope, prefix = _bot_references(_reference_state(api), bot)
    return {key[len(prefix):]: record for key, record in scope.get("messages", {}).items()
            if key.startswith(prefix)}


def _remember_message(api, bot: str, chat_id: int, message_id: int, record: dict) -> None:
    if not message_id:
        return
    with _MESSAGE_REFS_LOCK:
        state = _reference_state(api)
        scope, prefix = (state.setdefault("bots", {}), f"{bot}:") if bot else (state, "")
        data = scope.setdefault("messages", {})
        key = f"{prefix}{chat_id}:{message_id}"
        data.pop(key, None)
        data[key] = dict(record)
        for stale in list(data)[:-_MAX_MESSAGE_REFS]:
            data.pop(stale, None)
        if record.get("direction") == "in":
            latest = scope.setdefault("latest_owner", {})
            chat = f"{prefix}{chat_id}"
            latest[chat] = max(message_id, latest.get(chat, 0))
            for stale in list(latest)[:-_MAX_MESSAGE_REFS]:
                latest.pop(stale, None)
        # The map is derived: losing an entry costs one reference, never the
        # owner's message or a confirmed chunk's later siblings.
        try:
            _write_json_file(_state_file(api, "message_refs.json"), state)
        except OSError as exc:
            api.log("warning", f"Telegram message reference was not saved ({type(exc).__name__}); "
                               "its reply reference may be unavailable or stale.")


def _owner_message_seen(api, bot: str, chat_id: int, message_id: int, *, client_message_id: str | None = None) -> None:
    """Even a local command is the latest owner message in this Telegram chat."""
    if not message_id:
        return
    record = {**_message_ref(api, bot, chat_id, message_id), "direction": "in", "chat_id": chat_id, "kind": "message"}
    if client_message_id is not None:
        record["client_message_id"] = client_message_id
    _remember_message(api, bot, chat_id, message_id, record)


def _owner_ingress_fields(api, bot: str, chat_id: int, message: dict, update_id: int, target=None) -> dict:
    """The owner message's identity at the host, under the bot that polled it: in a private
    chat the chat id is the owner's for every bot, and each bot numbers its own messages.
    ``reply_to`` is the address of what it replies to (``target``: its ``_reply_target``)."""
    message_id = int(message.get("message_id") or 0)
    client_id = owner_client_id(bot, chat_id, message_id or update_id)
    _owner_message_seen(api, bot, chat_id, message_id, client_message_id=client_id)
    address = target["address"] if target else ""
    return {"client_message_id": client_id, **({"reply_to": address} if address else {})}


def _reply_target(api, bot: str, chat_id: int, message: dict, observed: dict | None = None,
                  *, global_command: bool = False) -> dict:
    """Keep prior acceptance for mirrors that can gain or change their address, before choosing any new quote."""
    observed = _observe_reply(api, bot, chat_id, message) if observed is None else observed
    if "address" in observed:
        return observed  # stable target: no extra acceptance read
    try:
        if accepted := accepted_reply_target(_data_dir(api), bot, chat_id, int(message.get("message_id") or 0)):
            return accepted
        if "saved_target" in observed:
            return observed["saved_target"]
        return _pending_target(api, bot, chat_id, observed, global_command=global_command)
    except InjectNotAccepted as exc:
        exc.reply_observation = observed
        raise


def _observe_reply(api, bot: str, chat_id: int, message: dict) -> dict:
    """What the owner replied to in this bot's chat, before checking prior acceptance or a delayed original.

    ``address``: the host row or ``task:`` reference ("" for none). The owner's own words are quoted by
    their accepted row (``tg:<bot>:<chat>:<message>``) when it exists. A bot bubble no map holds names
    nothing: the Reply is an ordinary turn here without a quote, never refused (``unlinked``: a record naming
    no bot holds that number, so the owner is told rather than a link guessed). ``card_message_id``: a card
    the owner pressed (any ``work_card``, its record however old), else the card of the helper (``child``) a notice
    is about, as the maps hold it now; 0 when none is known.
    Only a pending source or a replaceable progress copy wraps those facts for the acceptance lookup.
    """
    reply = message.get("reply_to_message")
    target = int(reply.get("message_id") or 0) if isinstance(reply, dict) else 0
    if not target:
        return {"address": ""}
    record = _message_ref(api, bot, chat_id, target)
    author, sender = reply.get("from"), message.get("from")
    if not isinstance(author, dict):  # absent only outside a private chat's normal shape: the map decides
        own = record.get("direction") == "in"
    else:
        own = author.get("is_bot") is not True and isinstance(sender, dict) and author.get("id") == sender.get("id")
    if own:
        record = _bind_owner_row(api, bot, chat_id, target, {
            **record, "direction": "in", "chat_id": chat_id,
            "client_message_id": str(record.get("client_message_id") or owner_client_id(bot, chat_id, target))})
        return {"address": str(record.get("row_address") or "")}
    address = _mapped_reply_address(record)
    child, card = str(record.get("child_task_id") or ""), record.get("kind") == "work_card"
    if not address and record.get("pending_row"):
        # Freeze transport facts before the store read, without capturing the bubble's words or deciding its room.
        task = str(record.get("task_id") or "")
        if not task and (indexed_child := _subagent_for_message(api, bot, chat_id, target)):
            child, card, record = indexed_child, True, {**record, "task_id": indexed_child}
        indexed_card = _get_subagent_msg(api, bot, chat_id, child or task) if child or task else 0
        child = child or (task if indexed_card else "")
        anchor = target if card else indexed_card or _retained_child_card(api, bot, chat_id, child or task)
        return {"pending_source": record, "child": child, "card_message_id": anchor}
    if not address and (child := _subagent_for_message(api, bot, chat_id, target)):
        address, card = f"task:{child}", True
    if not address:
        resolved = {"address": "", "unlinked": bool(bot and _reply_reference(api, "", chat_id, target))}
    else:
        anchor = target if card else _child_card_message(api, bot, chat_id, child)
        if not (child or card) and (task := str(record.get("task_id") or "")):
            if anchor := _helper_card(api, bot, chat_id, task):
                child = task  # a saved helper notice may predate explicit helper attribution
        resolved = {"address": address, "child": child, "card_message_id": anchor}
    return {"saved_target": resolved} if record.get("progress") is True else resolved


def _pending_target(api, bot: str, chat_id: int, observed: dict, *, global_command: bool) -> dict:
    record = observed["pending_source"]
    try:
        root = _data_dir(api)
        address, room = pending_reply_address(root, record, api.log)
        if not address:
            address, room = pending_work_reference(root, bot, chat_id, record)
        elif room and (not bot or (record.get("also_rooms") and room not in record["also_rooms"])):
            address, room = "", None
    except InjectNotAccepted:
        if global_command:
            return {"address": ""}  # an optional quote does not hold a global control
        raise
    if not address:
        return {"address": "", **({"unavailable": True} if room is None and not global_command else {})}
    child, anchor = observed["child"], observed["card_message_id"]
    if anchor and not child:  # a legacy retained card needs proof that its task was a helper
        from ouroboros.store import acquisition_budget

        with acquisition_budget(0):
            child = str(record["task_id"]) if _is_helper(api, str(record["task_id"])) else ""
    return {"address": address, "child": child, "card_message_id": anchor if child else 0,
            **({"project_chat_id": room} if room else {})}


def _reply_ingress_transport(target: dict, bot: str, message_id: int) -> dict:
    """What the owner's message adds to its accepted row's transport: the bot that took it, which with the chat
    and its id is the address the host proves (``chat_references.proven_address``); for a Reply to a bot bubble
    also his message and the card the answer quotes (``_reply_target``). The host reads those only for its own
    exact Reply's turn (``chat_references.exact_reply_transport``); an ordinary turn keeps its usual quote."""
    facts = {"bot_id": bot} if bot else {}
    if target.get("project_chat_id"):
        facts["reply_project_chat_id"] = target["project_chat_id"]  # refusal guard, never a target supplied by the skill
    if target.get("address") and "child" in target and message_id:
        facts["owner_message_id"] = int(message_id)
        if target.get("card_message_id"):
            facts["reply_card_message_id"] = int(target["card_message_id"])
        if target.get("child"):
            facts["reply_child_task_id"] = target["child"]
    return facts


def _bind_owner_row(api, bot: str, chat_id: int, message_id: int, record: dict) -> dict:
    """An owner record with the accepted row's address, read by its exact id (never by text or order)."""
    if record.get("direction") != "in" or record.get("row_address") or not record.get("client_message_id"):
        return record
    from supervisor.message_bus import accepted_chat_message
    from ouroboros.chat_chain import format_address, row_address

    try:
        row = accepted_chat_message(_data_dir(api), int(record.get("chat_id") or chat_id), record["client_message_id"])
    except Exception:
        api.log("warning", "Telegram reply source could not be read; its exact quote is unavailable.")
        return record
    if row is not None:
        record = {**record, "row_address": format_address(row_address(row))}
        _remember_message(api, bot, chat_id, message_id, record)
    return record


def _is_routing_notice(event: dict) -> bool:
    """A routing act's owner notice: its typed ACK, or the System row its receipt selected as carrier."""
    return event.get("annotation_type") == "routing_ack" or (
        event.get("role") == "system" and event.get("routing_notice_carrier") == "system")


def _native_reply_id(api, bot: str, chat_id: int, event: dict) -> int:
    """Join host-derived owner references to exact, same-chat Telegram ingress.

    A reply may arrive while /chat/inject is still awaiting its HTTP receipt.
    Bind pending ids here from the canonical acceptance index, never by text or
    chat order. The index already serves the shared ingress and reads only deltas.
    Only the sending bot's own messages qualify: another bot cannot quote them.
    An answer quotes only an earlier owner message; a routing notice also quotes
    the latest one, since it says what became of that very message.
    """
    reply = event.get("reply_to")
    if not isinstance(reply, dict) or reply.get("role") != "user" or reply.get("unresolved"):
        return 0
    address = str(reply.get("address") or "")
    if not address:
        return 0
    # A decided Project Reply's ACK already binds the accepted row and its bot/chat.
    # Use that submission's number without reopening the dialogue or binding older rows.
    transport = event.get("transport")
    if (event.get("annotation_type") == event.get("routing_notice_carrier") == "routing_ack"
            and isinstance(transport, dict) and transport.get("kind") == "telegram"
            and transport.get("host_address") == "reply" and _carried_here(bot, transport, chat_id)
            and reply.get("chat_id") == chat_id and event.get("source_row_address") == address):
        client_id = str(event.get("client_message_id") or "")
        try:
            mid = int(client_id.rsplit(":", 1)[-1])
        except ValueError:
            mid = 0
        if mid > 0 and client_id == owner_client_id(bot, chat_id, mid):
            return mid
    with _MESSAGE_REFS_LOCK:
        owners = [(int(key.split(":", 1)[1]), record) for key, record in _message_refs(api, bot).items()
                  if key.startswith(f"{chat_id}:") and record.get("direction") == "in"]
        scope, prefix = _bot_references(_reference_state(api), bot)
        latest = scope.get("latest_owner", {}).get(f"{prefix}{chat_id}", 0)
    for mid, record in owners:
        record = _bind_owner_row(api, bot, chat_id, mid, record)
        if record.get("row_address") == address and record.get("chat_id") == reply.get("chat_id"):
            return mid if (latest and mid != latest) or _is_routing_notice(event) else 0
    return 0


def _quiet_progress(event: dict) -> bool:
    """A progress note Silent mode mutes and lets the next note of its episode replace: the
    model's own narration, or the host's typed technical progress (``host_progress``). A
    problem the host types as ``task_incident``, a reply that waits for the owner
    (``action_required``), and every other System row, keeps its sound and is never replaced."""
    if event.get("is_progress") is not True:
        return False
    return event.get("role") != "system" or (
        event.get("system_type") == "host_progress" and not event.get("task_incident")
        and _reply_wait_here(event) != "action_required")


def _child_of(event: dict) -> str:
    """The helper a mirrored row shows: an admitted helper's lifecycle card (``subagent_event``) or a
    separate row of that helper (its host notice, typed message or note); "" for every other row."""
    if event.get("subagent_event"):
        accepted = event.get("accepted") is not False
        return str(event.get("subagent_task_id") or event.get("task_id") or "") if accepted else ""
    return str(event.get("task_id") or "") if str(event.get("delegation_role") or "").lower() == "subagent" else ""


def _carried_here(bot: str, transport, chat_id: int, *, mirror_all: bool = False) -> bool:
    """Whether a row may leave through ``bot`` to ``chat_id``. A transport the host marks with a proven address
    (``chat_references.proven_address``) names the bot and chat that took its owner message, and only they carry
    it: an exact Reply's own turn and its notices (``reply``) in every mode; a helper's pre-answer card and notice
    (``root``) where the room's own rows would not reach the phone, since the common mirror (``mirror_all``)
    delivers them as before. Every other row: True. A message asks it where its client is built from one token
    (``_mirror_options``); typing, when it chooses its chats (plugin.py ``_typing_cue``)."""
    mark = transport.get("host_address") if isinstance(transport, dict) else None
    if mark not in ("reply", "root") or (mark == "root" and mirror_all):
        return True
    return bool(bot) and transport.get("bot_id") == bot and str(transport.get("conversation_id") or "") == str(chat_id)


def _bridged(event: dict) -> dict:
    """The row as this bridge delivers it. A helper's card or notice whose room another connector binds carries
    its root's proven address beside that binding (``telegram_root``, ``chat_references.live_transport``):
    here only that address counts, so the room's binding never suppresses or redirects it."""
    transport = event.get("transport")
    root = transport.get("telegram_root") if isinstance(transport, dict) else None
    return {**event, "transport": root} if isinstance(root, dict) else event


def _exact_anchor(api, bot: str, chat_id: int, event: dict):
    """``(anchor, fallback)`` for a part of an accepted exact Reply's own turn, ``None`` for any other row.

    The anchor is the card the owner's Reply pressed, else the card of the helper it was about, else his own
    message; the fallback (his own message) is used once, only after Telegram definitely refuses a missing card
    (lib/telegram_outbox.py). Its bot and chat are this client's (``_mirror_options``)."""
    transport = event.get("transport")
    exact = transport.get("exact_reply") if isinstance(transport, dict) else None
    if not isinstance(exact, dict):
        return None
    owner = exact.get("owner_message_id")
    if type(owner) is not int or owner <= 0:
        raise TelegramDestinationUnavailable()  # an address without the message it answers carries nothing
    card, child = exact.get("card_message_id"), str(exact.get("child_task_id") or "")
    anchor = card if type(card) is int and card > 0 else _child_card_message(api, bot, chat_id, child)
    return (anchor, owner) if anchor and anchor != owner else (owner, 0)


def _mirror_options(api, bot: str, event: dict, chat_id: int) -> dict:
    """A client mirrors one host row; all of its physical parts share this fact, and the bot of
    the token this client is built from: a token saved during a long send never moves a part.
    A row with a proven address leaves only through the bot and chat it names, judged on that same
    token (``_carried_here``). An exact Reply's own turn asks for its strict anchor (``_exact_anchor``);
    every other row keeps the ordinary one (``_native_reply_id``)."""
    transport = event.get("transport")
    mark = transport.get("host_address") if isinstance(transport, dict) else None
    if mark and not _carried_here(bot, transport, chat_id, mirror_all=mark == "root" and _mirrors_all(api)):
        raise TelegramDestinationUnavailable()
    child = _child_of(event)
    task_id = str(event.get("subagent_task_id") or event.get("task_id") or "")
    kind = str(event.get("kind") or event.get("type") or event.get("system_type") or "message")
    if (event.get("subagent_event") or kind == "task_summary"
            or event.get("role") == "system" and event.get("system_type") == "project_completion_summary"):
        # Telegram shows a status/salvage notice, not Main's completion_answer.
        kind = "work_card"
    elif event.get("quiz_id"):
        kind = "question"
    reply = event.get("reply_to")
    strict = _exact_anchor(api, bot, chat_id, event)
    native_reply_id, fallback = strict or (_native_reply_id(api, bot, chat_id, event), 0)
    record = {"row_address": str(event.get("row_address") or ""), "chat_id": event.get("chat_id"),
              "task_id": task_id, "kind": kind,
              "reply_to": str(reply.get("address") or "") if isinstance(reply, dict) else "",
              "native_reply_id": native_reply_id, **({"child_task_id": child} if child else {})}
    pending = event.get("pending_row")
    if not record["row_address"] and kind not in ("work_card", "question") and isinstance(pending, str) and pending:
        record["pending_row"] = pending
        if kind == "command_reply":
            # A System command reply carries its accepted connector's source, not necessarily a delivery transport.
            source = event.get("source")
            if event.get("role") == "system" and isinstance(source, str) and source.startswith("skill:"):
                record["connector_conversation"] = True
        elif isinstance(transport, dict) and not mark:
            carrier, conversation = transport.get("kind"), transport.get("conversation_id")
            if isinstance(carrier, str) and carrier.strip() and type(conversation) in (str, int) and str(conversation).strip():
                record["connector_conversation"] = True  # live transport does not decide the Project reservation
        if isinstance(event.get("also_rooms"), list):
            shown = [room for room in event["also_rooms"] if type(room) is int and room > 1]
            if shown:
                record["also_rooms"] = shown  # other appearances only constrain an independently proved room
    if _quiet_progress(event) and kind not in ("work_card", "question"):
        record["progress"] = True  # the type fact Silent mode's replacement requires
    options = {"on_message": lambda chat, mid: _remember_message(api, bot, chat, mid, record),
               "reply_to_message_id": native_reply_id}
    if strict:
        options.update(strict_reply=True, reply_fallback_id=fallback,
                       on_reply_changed=lambda anchor: record.update(native_reply_id=anchor))
    return options


def _message_ref(api, bot: str, chat_id: int, message_id: int) -> dict:
    with _MESSAGE_REFS_LOCK:
        scope, prefix = _bot_references(_reference_state(api), bot)
        value = scope.get("messages", {}).get(f"{prefix}{chat_id}:{message_id}")
        return dict(value) if isinstance(value, dict) else {}


def _reply_reference(api, bot: str, chat_id: int, message_id: int) -> str:
    return _mapped_reply_address(_message_ref(api, bot, chat_id, message_id))


def _mapped_reply_address(record: dict) -> str:
    """Only an already addressed row or a card/legacy reference, with no dialogue-store access."""
    task_id = str(record.get("task_id") or "")
    if record.get("kind") == "work_card" and task_id:
        return f"task:{task_id}"
    if record.get("pending_row"):
        return str(record.get("row_address") or "")
    return str(record.get("row_address") or (f"task:{task_id}" if task_id else ""))


def _data_dir(api) -> pathlib.Path:
    """Main Ouroboros data dir (state/logs live here), obtained safely from the PluginAPI."""
    try:
        data_dir = api.get_runtime_info().get("data_dir")
        if data_dir:
            return pathlib.Path(data_dir)
    except Exception:
        pass
    return pathlib.Path(api.get_state_dir()).parent.parent.parent


def _read_json_file(path: pathlib.Path) -> Dict[str, Any]:
    try:
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_json_file(path: pathlib.Path, data: Dict[str, Any]) -> None:
    """Replace ``path`` in one attempt, never waiting: these saves run on the loop that hears the owner's Panic, and
    ``write_text_atomic`` sleeps between retries while a Windows reader holds the file open."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _jsonl_tail(
    path: pathlib.Path,
    *,
    max_entries: int,
    tail_bytes: int,
) -> tuple[list[dict[str, Any]], bool]:
    """A bounded tail; canonical chat/progress come only from the dialogue store.

    The legacy path is an address, not a file fallback. Missing import coverage
    raises a typed outcome before a notifier can mark the window as observed.
    Other telemetry files still use the shared JSONL parser.
    """
    path = pathlib.Path(path)
    if path.parent.name == "logs" and path.name in {"chat.jsonl", "progress.jsonl"}:
        from ouroboros import dialogue_store as ds

        root, stream = path.parent.parent, path.stem
        upper = ds.stream_end(root, stream)
        lower = max(0, upper - tail_bytes)
        entries = [row for row in ds.newest(root, stream, before=upper, limit=max_entries + 1)
                   if row.seq >= lower]
        omitted_prefix = lower > 0 or len(entries) > max_entries
        if len(entries) > max_entries:
            entries = entries[-max_entries:]
            lower = entries[0].seq
        coverage = ds.range_coverage(root, stream, lower=lower, upper=upper)
        if coverage["mismatch"]:
            raise ds.StoreError(f"{stream}: a segment could not be imported")
        if coverage["pending"]:
            raise ds.StoreMigrating(f"{stream}: history is still importing")
        if coverage["gaps"]:
            raise ds.StoreError(f"{stream}: recorded invalid intervals in the requested window")
        return [entry.row for entry in entries], omitted_prefix
    try:
        omitted_prefix = path.stat().st_size > tail_bytes
    except OSError:
        omitted_prefix = False
    try:
        rows = list(
            iter_jsonl_objects(
                path,
                max_entries=max_entries + 1,
                tail_bytes=tail_bytes,
            )
        )
    except OSError:
        rows = []
    if len(rows) > max_entries:
        omitted_prefix = True
        rows = rows[-max_entries:]
    return rows, omitted_prefix


async def _load_runtime_state(api, path: str = "/api/state?view=compact", *, params=None) -> dict[str, Any]:
    """Read a runtime projection from the local gateway, never through a proxy."""
    try:
        info = api.get_runtime_info()
        port = int(info.get("server_port") or 0) if isinstance(info, dict) else 0
        if not 1 <= port <= 65_535:
            return {}
        async with httpx.AsyncClient(
            timeout=_RUNTIME_STATE_TIMEOUT_SEC,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            response = await client.get(f"http://127.0.0.1:{port}{path}", **({"params": params} if params else {}))
        if response.status_code != 200:
            return {}
        payload = response.json()
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _state_file(api, name: str) -> pathlib.Path:
    return pathlib.Path(api.get_state_dir()) / name


def _load_settings(api) -> Dict[str, Any]:
    return load_settings(pathlib.Path(api.get_state_dir()))


def _mirrors_all(api) -> bool:
    """Whether the common mirror carries every row to a pinned chat (plugin.py ``_target_chat``: mode ``all``)."""
    settings = _load_settings(api)
    return bool(str(settings.get("TELEGRAM_CHAT_ID") or "").strip()) and \
        str(settings.get("TELEGRAM_MIRROR_MODE") or "all").strip().lower() == "all"


def _is_silent_mode_enabled(settings: Dict[str, Any]) -> bool:
    """Silent mode sends replies, the final answer and progress without sound, and a
    progress note replaces the progress note just before it (``_silent_progress``);
    every authored message stays its own message. Default: off."""
    raw = str(settings.get("TELEGRAM_SILENT_MODE") or "off").strip().lower()
    return raw in ("on", "true", "1", "yes")


_SILENT_STATE = "silent_state.json"
_SUBAGENT_STATE = "subagent_state.json"
_ACTIVITY_POSITIONS = "activity_positions"


def _load_editable_state(api, filename: str) -> tuple[dict[str, int], dict[str, Any]]:
    """Keep legacy integer message ids at the top level; older bridges skip the positions map."""
    data = _read_json_file(_state_file(api, filename))
    if not isinstance(data, dict):
        return {}, {}
    positions = data.pop(_ACTIVITY_POSITIONS, None)
    messages = {}
    for key, value in data.items():
        try:
            messages[key] = int(value)
        except (TypeError, ValueError, OverflowError):
            continue
    return messages, positions if isinstance(positions, dict) else {}


def _save_editable_state(api, filename: str, messages: dict[str, int], positions: dict[str, Any]) -> None:
    """A position entry is kept only while it holds a position and its message is tracked."""
    positions = {key: entry for key, entry in positions.items() if entry and key in messages}
    data = {**messages, **({_ACTIVITY_POSITIONS: positions} if positions else {})}
    _write_json_file(_state_file(api, filename), data)


def _silent_key(bot: str, chat_id: int) -> str:
    return f"{bot}:{chat_id}" if bot else str(chat_id)


def _get_silent_msg(api, bot: str, chat_id: int) -> int:
    messages, _ = _load_editable_state(api, _SILENT_STATE)
    return messages.get(_silent_key(bot, chat_id), 0)


def _set_silent_msg(api, bot: str, chat_id: int, message_id: int, *, episode=None, positions=None,
                    editing: bool = False) -> None:
    messages, episodes = _load_editable_state(api, _SILENT_STATE)
    key = _silent_key(bot, chat_id)
    if editing and messages.get(key) != message_id:
        return  # intake may have ended this episode while Telegram answered the edit
    messages[key] = int(message_id)
    episodes[key] = {"episode": episode, "runs": positions} if positions else None
    try:
        _save_editable_state(api, _SILENT_STATE, messages, episodes)
    except OSError as exc:
        api.log("warning", f"Telegram progress index was not saved ({type(exc).__name__}); "
                           "its edit position may be unavailable or stale.")


def _clear_silent_msg(api, chat_id: int) -> None:
    """A new turn or a non-text message ends this chat's progress run, whichever bot tracked it; the outbox's
    decision run (``probing``) sends nothing, so it ends nothing."""
    if getattr(OUTBOUND_JOURNAL.get(), "probing", False):
        return
    messages, episodes = _load_editable_state(api, _SILENT_STATE)
    tracked = [key for key in messages if key == str(chat_id) or key.endswith(f":{chat_id}")]
    for key in tracked:
        messages.pop(key)
    try:
        if tracked:
            _save_editable_state(api, _SILENT_STATE, messages, episodes)
    except OSError as exc:  # the next progress may edit an ended run; what was sent or accepted meanwhile stands
        api.log("warning", f"Telegram progress index was not saved ({type(exc).__name__}); its edit position may be stale.")


def _subagent_key(bot: str, chat_id: int, child_id: str) -> str:
    return f"{bot}:{chat_id}:{child_id}" if bot else f"{chat_id}:{child_id}"


def _get_subagent_msg(api, bot: str, chat_id: int, child_id: str) -> int:
    messages, _ = _load_editable_state(api, _SUBAGENT_STATE)
    return messages.get(_subagent_key(bot, chat_id, child_id)) or 0


def _child_card_message(api, bot: str, chat_id: int, child_id: str) -> int:
    """The helper's lifecycle card in this bot's chat: the one edited now, else the newest confirmed card the
    larger reply map still holds after the card index let it go (a record saved before it named the helper
    included); 0 when neither does."""
    if not child_id:
        return 0
    return _get_subagent_msg(api, bot, chat_id, child_id) or _retained_child_card(api, bot, chat_id, child_id)


def _retained_child_card(api, bot: str, chat_id: int, child_id: str) -> int:
    if not child_id:
        return 0
    with _MESSAGE_REFS_LOCK:
        records = list(_message_refs(api, bot).items())
    prefix = f"{chat_id}:"
    for key, record in reversed(records):
        if key.startswith(prefix) and record.get("kind") == "work_card" and record.get("task_id") == child_id:
            return int(key[len(prefix):])
    return 0


def _helper_card(api, bot: str, chat_id: int, task_id: str) -> int:
    """The card of ``task_id`` when that work is a helper: the card index's, else, once the index let it go, the
    card the larger reply map still holds for it, confirmed a helper's by the host's own record of that work (a
    root's completion notice is a card of its own, never a helper's); 0 otherwise or when that record is unreadable."""
    if mid := _get_subagent_msg(api, bot, chat_id, task_id):
        return mid
    mid = _retained_child_card(api, bot, chat_id, task_id)
    return mid if mid and _is_helper(api, task_id) else 0


def _is_helper(api, task_id: str) -> bool:
    try:
        from ouroboros.task_status import load_effective_task_result

        task = load_effective_task_result(_data_dir(api), task_id, materialize_artifacts=False) or {}
    except Exception:
        return False
    return task.get("delegation_role") == "subagent" and bool(task.get("parent_task_id"))


def _subagent_for_message(api, bot: str, chat_id: int, message_id: int) -> str:
    """The helper whose card index names ``message_id`` in this bot's chat; "" when none does."""
    prefix = _subagent_key(bot, chat_id, "")
    messages, _ = _load_editable_state(api, _SUBAGENT_STATE)
    for key, mid in messages.items():
        child = key[len(prefix):] if key.startswith(prefix) else ""
        if mid == message_id and child and ":" not in child:
            return child
    return ""


def _set_subagent_msg(api, bot: str, chat_id: int, child_id: str, message_id: int,
                      shown: dict[str, int] | None = None) -> None:
    messages, positions = _load_editable_state(api, _SUBAGENT_STATE)
    key = _subagent_key(bot, chat_id, child_id)
    messages[key] = int(message_id)
    positions[key] = shown
    # Evict a position only with its editable card, never with a Reply reference.
    for stale in list(messages)[:-200]:
        messages.pop(stale)
    _save_editable_state(api, _SUBAGENT_STATE, messages, positions)


def _subagent_cards_enabled(settings: Dict[str, Any]) -> bool:
    """Render each subagent's lifecycle as one updating Telegram message. Default: on."""
    raw = str(settings.get("TELEGRAM_SUBAGENT_CARDS") or "on").strip().lower()
    return raw in ("on", "true", "1", "yes")


def _mirror_progress_enabled(settings: Dict[str, Any]) -> bool:
    """Mirror generic progress telemetry to Telegram. Default: off."""
    raw = str(settings.get("TELEGRAM_MIRROR_PROGRESS") or "off").strip().lower()
    return raw in ("on", "true", "1", "yes")


def _reply_wait_here(event: Dict[str, Any]) -> str:
    """The mark of a host line about a reply asked for in Telegram that waits for its model (``reply_wait``), or "":
    ``entered`` with what it waits for, ``action_required`` when only the owner can end that wait, ``recovered`` once
    the model answers again. The web shows the wait on a card; here typing has gone dark and nothing else says why, so
    these lines come with progress hidden too, under the address the host proved for the turn
    (``ReplyWait._facts``). A reply asked for on the web has its card there."""
    transport = event.get("transport")
    here = isinstance(transport, dict) and transport.get("kind") == "telegram" and transport.get("host_address")
    return str(transport.get("reply_wait") or "") if here else ""


def _root_finished(api, root: str) -> bool | None:
    """False while the root is active or still owes capture, synthesis or publication; None when unknown."""
    try:
        from ouroboros import task_status
        from ouroboros.task_results import load_task_result

        data_dir = _data_dir(api)
        stored = load_task_result(data_dir, root, strict=True) or {}
        status = stored.get("status")
        if status not in task_status.FINAL_STATUSES:
            return False if status in task_status.NONTERMINAL_STATUSES else None
        if status not in ("completed", "failed"):
            return True  # a cancelled or rejected root ends at once
        if task_status._normalize_workspace_artifact_status(stored).get("status") != status:
            return False
        from ouroboros import terminal_projection

        if terminal_projection._open(stored):
            return False
        from supervisor.terminal_delivery import _read_registry, terminal_answer_receipts

        @cache
        def registry():  # one reading for the view and the check after it; None when it failed
            try:
                return _read_registry(data_dir)
            except Exception:
                return None

        # A rolled-back core can lack the publication view; leave that state unknown.
        if terminal_projection.terminal_answer_page_view(data_dir, registry=registry)(root, stored):
            return False
        # A registry the view asked for and could not read told it "nothing owed"; here that is no answer.
        if registry.cache_info().currsize and \
                terminal_answer_receipts(data_dir, root, registry=registry).get("registry") == "unreadable":
            return None
        return True
    except Exception:
        return None


async def _child_row_held_for_root(api, event: Dict[str, Any]) -> bool:
    """Whether a child's card-internal host row stays out of this chat.

    The web renders such a row inside the child's card. Here the owner hears about a child from its root, so the row
    goes only once the root is known to have finished. Only typed lifecycle facts decide: the row's lineage, its card
    placement or incident type, and the root's durable state (``_root_finished``, read off the loop). A root read as
    finished is noted with this delivery alone (``seen``, lib/telegram_outbox.py): its retry still goes when that state
    cannot be read, never when the root is open again. A row naming no root is not held.
    """
    if str(event.get("delegation_role") or "").strip().lower() != "subagent":
        return False
    if not event.get("card_row") and str(event.get("system_type") or "") != "terminal_incident":
        return False
    root = str(event.get("root_task_id") or event.get("parent_task_id") or "").strip()
    if not root:
        return False
    finished = await asyncio.to_thread(_root_finished, api, root)
    seen = getattr(OUTBOUND_JOURNAL.get(), "seen", {})
    if finished is True:
        seen["finished_root"] = root
    elif finished is None:
        finished = seen.get("finished_root") == root
    return not finished


def _native_tables(event: Dict[str, Any], chat_id: int, text: str) -> bool:
    """Whether the tables of ``text`` (without the file lines the phone adds) go as Telegram's own: those of a message of
    Ouroboros's in the owner's private chat, unless parts already saved for it hold their earlier form."""
    source = event.get("text") if event.get("text") is not None else event.get("content")
    return (chat_id > 0 and text == source and event.get("role") in (None, "", "assistant")
            and event.get("system_type") in (None, "", "proactive_message", "main_notice", "relay_reply")
            and not any(event.get(key) for key in ("notice", "annotation_type", "is_progress", "card_row", "terminal_receipt"))
            and not getattr(OUTBOUND_JOURNAL.get(), "older_tables", False))


def _child_final_report(event: Dict[str, Any]) -> bool:
    """Whether a row is a child task's own final report to its parent, never sent here.

    Typed facts only: the child's lineage and no progress, card, lifecycle or host type. The
    author does not matter: a report the host wrote for a helper it could not start, or one it
    stopped, is an untyped System row (``supervisor/terminal_delivery.py``; only terminals stay
    untyped, ``tests/test_host_message_voice.py``) and speaks to the parent like the model's own.
    A child's deliberate message to the owner and a host notice about it are typed
    (``proactive_message``, ``relay_reply``, ``main_notice``, ...), and a row without lineage is
    never held back.
    """
    if str(event.get("delegation_role") or "").strip().lower() != "subagent":
        return False
    return not (event.get("is_progress") or event.get("card_row") or event.get("subagent_event")
                or event.get("system_type"))


_SUBAGENT_ICONS = {
    "scheduled": "🔵", "running": "🟡", "update": "🟡", "progress": "🟡",
    "completed": "✅", "completed_warn": "⚠️", "failed": "❌",
    "cancelled": "🚫", "rejected": "♻️", "interrupted": "⏸️",
}
# Terminal states lock the bubble's final look; 'interrupted' is retryable so its
# bubble stays editable for the resumed run.
_SUBAGENT_TERMINAL = {"completed", "completed_warn", "failed", "cancelled", "rejected"}
_SUBAGENT_LABELS_EN = {"scheduled": "queued", "running": "running", "update": "running", "progress": "running",
    "completed": "done", "completed_warn": "done (warn)", "failed": "failed",
    "cancelled": "stopped", "rejected": "rejected (duplicate)",
    "interrupted": "interrupted", "_title": "subagent"}
_SUBAGENT_LABELS = Index("subagent", _SUBAGENT_LABELS_EN, "the status words of a subagent card")
# A finished helper's icon and word are its outcome's, as in the app, never those of the lifecycle event that told it.
_SUBAGENT_ENDED_AS = {"done": "completed", "warn": "completed_warn", "error": "failed", "cancelled": "cancelled"}


def _told_event(event: Dict[str, Any], sub_event: str) -> str:
    if sub_event not in {"completed", "failed"}:
        return sub_event
    from ouroboros.project_dialogue import outcome_phase

    return _SUBAGENT_ENDED_AS.get(outcome_phase({}, event), sub_event)  # a frame without its facts keeps its own word


def _cut_cause(event: Dict[str, Any]) -> str:
    """Why a helper nobody stopped was cut off, in the host's own sentence; '' for every other ending."""
    from ouroboros.outcome_ending import outcome_ending
    from ouroboros.project_dialogue import _completion_verdict

    return _completion_verdict({}, event, include_review_details=False) if outcome_ending({}, event) == "cut" else ""


def _subagent_card_text(event: Dict[str, Any], sub_event: str, lang: str) -> str:
    """One subagent's card: a status header plus the latest work note.

    The card is a SINGLE Telegram message edited in place across the subagent's
    lifecycle. The header line carries icon/role/status/cost; the body mirrors
    the live progress commentary shown in the Ouroboros UI (the "I will read
    lines …" notes). Because the note changes every event, the edit always has
    fresh content — so the message updates in place instead of Telegram
    rejecting an identical edit and forcing a brand-new bubble. Sent verbatim
    as plain text (no HTML parse risk)."""
    labels, sub_event = _SUBAGENT_LABELS[lang], _told_event(event, sub_event)
    icon = _SUBAGENT_ICONS.get(sub_event, "🟡")
    role = str(event.get("subagent_role") or "").strip()
    child_ref = str(event.get("subagent_task_id") or event.get("task_id") or "").strip()
    child = child_ref[:8]
    who = role or labels["_title"]
    header = f"{icon} {who} — {labels.get(sub_event, sub_event)}"
    if child:
        header += f" [{child}]"
    try:
        cost = float(event.get("cost_usd") or 0)
    except (TypeError, ValueError):
        cost = 0.0
    if sub_event in _SUBAGENT_TERMINAL and cost > 0:
        header += f" · ${cost:.2f}"
    if sub_event == "cancelled" and (cause := _cut_cause(event)):
        header += f"\n{cause}"
    # Live work commentary: the in-flight note, or the result/summary on finish. A
    # delegated run's observation carries its typed parts: the card then leads with the
    # executor's attributed latest words (an earlier one when this batch had none), then
    # problems and the technical-event count, instead of the frame's joined labels.
    activity = event.get("delegated_activity")
    note = str(event.get("text") or event.get("result") or event.get("trace_summary") or "").strip()
    if isinstance(activity, dict) and activity.get("parts") is not None:
        from ouroboros.delegate_activity import card_text

        body = card_text(activity, 650).strip()
        if body:
            # The shared renderer already bounds speech around its diagnostic
            # tail. Never cut that tail again or lose the complete-source cue.
            full_ref = child_ref or str(activity.get("task_id") or "").strip()
            return f"{header}\n{body}" + (f"\nFull ref: task {full_ref}" if full_ref else "")
    if note:
        preview = truncate_review_artifact(note, 700)
        if preview != note and child_ref:
            preview += f"\nFull ref: task {child_ref}"
        return f"{header}\n{preview}"
    return header


def _activity_position(event: dict, task_id: str) -> tuple[str, int] | None:
    """The end of this task's actual journal read, not the run's observed fence."""
    activity = event.get("delegated_activity")
    if not task_id or not isinstance(activity, dict) or activity.get("task_id") != task_id:
        return None
    source, run_id = activity.get("source"), activity.get("run_id")
    if not isinstance(source, dict) or source.get("kind") != "run_events" or source.get("provisional"):
        return None
    after, read_through = activity.get("after_seq"), source.get("read_through")
    if (isinstance(run_id, str) and run_id and type(after) is int and type(read_through) is int
            and 0 <= after < read_through):
        return run_id, read_through
    return None


def _run_positions(stored: Any) -> dict[str, int]:
    """Read the run map or a previously saved single [run, position] pair."""
    entries = stored.items() if isinstance(stored, dict) else (
        (stored,) if isinstance(stored, list) and len(stored) == 2 else ())
    return {run: seq for run, seq in entries if isinstance(run, str) and run and type(seq) is int and seq > 0}


def _advance_positions(shown: dict[str, int], position: tuple[str, int] | None) -> dict[str, int] | None:
    """None means an older read of this run, which must neither edit nor send."""
    if position:
        run, seq = position
        previous = shown.get(run, 0)
        if seq < previous:
            return None
        if seq > previous:
            return {**shown, run: seq}
    return shown


def _confirmed_edit() -> bool:
    """The outbox's synthetic success for an unknown edit only forbids a replacement send."""
    journal = OUTBOUND_JOURNAL.get()
    return journal is None or (not journal.probing and journal.record["parts"][journal.ordinal - 1]["state"] == "confirmed")


def _progress_episode(task_id, address, native_reply_id: int) -> list:
    return [str(task_id or ""), str(address or ""), native_reply_id]


def _silent_progress(api, client, chat_id: int, event: dict, *, single: bool):
    """Plan a Silent progress send/edit from the active episode; do not change state while deciding.

    Keep its sequence evidence independent of Reply reference eviction. Editing still requires a
    positive progress reference and the same reply anchor, which Telegram cannot change in place.
    """
    messages, episodes = _load_editable_state(api, _SILENT_STATE)
    key = _silent_key(client.bot_id, chat_id)
    mid = messages.get(key, 0)
    reply = event.get("reply_to")
    address = reply.get("address") if isinstance(reply, dict) else ""
    episode = _progress_episode(event.get("task_id"), address, getattr(client, "reply_to_message_id", 0))
    entry = episodes.get(key) if mid else None
    shown = _run_positions(entry.get("runs")) if isinstance(entry, dict) and entry.get("episode") == episode else {}
    position = _activity_position(event, episode[0]) if event.get("accepted") is not False else None
    positions = _advance_positions(shown, position)
    if positions is None:
        return None
    old = _message_ref(api, client.bot_id, chat_id, mid) if single and mid else {}
    replaceable = old.get("progress") is True and episode == _progress_episode(
        old.get("task_id"), old.get("reply_to"), int(old.get("native_reply_id") or 0))
    return mid if replaceable else 0, episode, shown, positions


async def _render_subagent_card(api, client, chat_id: int, event: Dict[str, Any], sub_event: str, lang: str,
                                *, quiet: bool = False) -> None:
    """One Telegram message per subagent, edited in place across its lifecycle; in Silent
    mode (``quiet``) a new bubble is sent without sound, as other progress is."""
    child = str(event.get("subagent_task_id") or event.get("task_id") or "").strip()
    if not child:
        return

    key = _subagent_key(client.bot_id, chat_id, child)
    messages, entries = _load_editable_state(api, _SUBAGENT_STATE)
    msg_id = messages.get(key, 0)
    shown = _run_positions(entries.get(key)) if msg_id else {}
    accepted = event.get("accepted") is not False
    position = _activity_position(event, child) if accepted and sub_event == "progress" else None
    positions = _advance_positions(shown, position)
    if positions is None:
        # The history belongs in the app; this single bubble keeps its later view.
        return

    def remember_card(mid: int) -> None:  # only a confirmed send/edit advances the card index
        if mid != msg_id or positions is not shown:
            try:
                _set_subagent_msg(api, client.bot_id, chat_id, child, mid, positions)
            except OSError as exc:
                api.log("warning", f"Telegram helper card index was not saved ({type(exc).__name__}); "
                                   "its edit position may be unavailable or stale.")
        if accepted:
            record = _message_ref(api, client.bot_id, chat_id, mid)
            record.update(chat_id=event.get("chat_id"), kind="work_card", task_id=child, child_task_id=child)
            _remember_message(api, client.bot_id, chat_id, mid, record)

    text = _subagent_card_text(event, sub_event, lang)
    if msg_id:
        # Edit the subagent's existing bubble (plain text — no HTML parse risk).
        if await client.edit_message_text(chat_id, msg_id, text, parse_mode=""):
            if _confirmed_edit():
                remember_card(msg_id)
            return
        # Edit failed (message too old / deleted) → post a fresh bubble below.
    new_id = await client.send_message(chat_id, text, parse_mode="", **({"disable_notification": True} if quiet else {}))
    if new_id:
        remember_card(new_id)
