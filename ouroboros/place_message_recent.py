"""One message of a connected chat, read from that chat since it was sent (``place_arrivals.message_now``, ``another_hand``).

A change of a message is stored after the message was sent, and so is the receipt of a post of mine. Where the chat can still
be read back to that moment, the indexes every store has tell what the store's own index of messages tells, by the same rules,
and no writer waits while a large store first builds that index (#6221)."""
from __future__ import annotations

from datetime import timedelta
import json
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ouroboros import dialogue_store, place_arrivals as arrivals

_CLOCKS = timedelta(minutes=10)  # how far a chat's clock and this computer's may differ
_MY_RECEIPTS = "FROM dialogue INDEXED BY dialogue_kind WHERE stream='chat' AND kind='presence_delivery'"
_EDGE = f"SELECT seq,ts {_MY_RECEIPTS} ORDER BY seq DESC LIMIT 1 OFFSET ?"
_POSTS = (f"SELECT {arrivals._MESSAGE_KEY}, {arrivals._ACCOUNT}, json_extract(body,'$.transport.message'), json_extract(body,'$.text') "
          f"{_MY_RECEIPTS} AND seq>? AND direction='out' AND {arrivals._PROVIDER}=? AND {arrivals._CHAT}=? "
          f"AND ({arrivals._MESSAGE_KEY}) IN (SELECT value FROM json_each(?))")
_WINDOWS = (64, 512, 4096)  # my newest receipts, whatever the chat: the first window that reaches back far enough


def _my_posts(conn: Any, here: Tuple[str, ...], since: str, names: List[str]) -> Optional[List[Any]]:
    """My receipts for these message ids in this chat since then, as ``another_hand`` reads them; None: too many of mine."""
    for window in _WINDOWS:
        edge = conn.execute(_EDGE, (window,)).fetchone()
        if edge is None or edge["ts"] < since:
            provider, _account, conversation = here
            return conn.execute(_POSTS, (edge["seq"] if edge else -1, provider.lower(), conversation, json.dumps(names))).fetchall()
    return None


def _indexed(root: Any) -> bool:
    """Whether this store has built its index of messages (``place_arrivals._address_indexes``): a few seeks answer then."""
    with dialogue_store.transaction(root, write=False) as conn:
        return conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name IN "
                            "('dialogue_place_message','dialogue_place_previous')").fetchone()[0] == 2


def since_it_was_sent(root: Any, row: Mapping[str, Any], seq: int) -> Optional[Tuple[Tuple[Dict[int, Any], set, bool], List[Any]]]:
    """``(its versions, my posts under its ids)`` for this stored place row, or None where the store's index of messages is
    to answer: it is built, or the chat cannot tell (no sending time, more since then than one check reads,
    ``place_arrivals.CHAT_ROW_CAP``, or the message as it was sent, or an event a change names, is not among what was read)."""
    from ouroboros.presence_history import instant

    here, message, names = arrivals._told(row)
    sent = instant(arrivals.writing_key(row)[0]) if here else None
    if sent is None or not arrivals._dialogue_indexes(root) or _indexed(root):
        return None
    since = (sent - _CLOCKS).isoformat()
    stored, whole = arrivals._chat_since(root, row, here, since)
    events = {at: (event, *facts[1:]) for at, event in stored.items() if (facts := arrivals._told(event))[0] == here}
    if not whole or seq not in events:
        return None
    events[seq], by_name = (row, message, names), {}
    for at, (_event, _message, tied) in events.items():
        for name in tied:
            by_name.setdefault(name, []).append(at)
    linked, tied = arrivals._about(events, by_name, names)
    heard = {str(event.get("client_message_id") or "") for event, _message, _tied in linked.values()}
    named = {arrivals._id(told.get("previous_source_event_id")) for _event, told, _tied in linked.values()} - {""}
    if arrivals._original(linked)[1] is None or not named <= heard:
        return None
    with dialogue_store.transaction(root, write=False) as conn:
        posts = _my_posts(conn, here, since, sorted(name for kind, name in tied if kind == "message"))
    return None if posts is None else ((linked, tied, True), posts)
