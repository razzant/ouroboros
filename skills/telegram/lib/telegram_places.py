"""A links row's actions in Telegram: an address is a button; a place inside Ouroboros is a line saying where to go.

A place (``ouroboros/link_actions.py``) opens the owner's own interface on the computer running Ouroboros, such as a
skill's card where it signs in to a service, or an MCP server's card. A phone usually cannot finish that sign-in: the
provider returns it to that computer. So the bot says, before anything starts, where to finish it, instead of drawing a
button that leads nowhere (owner's vision of 2026-11-27).
"""
from __future__ import annotations

import re
from typing import Any, List, Tuple

_MAX = 12  # the shared link-action cap: ouroboros.link_actions._MAX_LINK_ACTIONS
# The core's place: a canonical skill name (letters, digits, "-", "_", "."; not starting or ending with "." or "_") and
# a declared service id (ouroboros.link_actions.sign_in_place).
_PLACE = re.compile(r"skill-sign-in/((?![._])[\w.-]{1,64}(?<![._]))/([a-z0-9_]{1,40})")
# An MCP server's card: its canonical id (ouroboros.link_actions.mcp_server_place; at most 24 of these characters).
_SERVER = re.compile(r"mcp-server/(?=[a-z0-9_]{1,24}\Z)[a-z0-9]+(?:_[a-z0-9]+)*")


def link_rows(raw_actions: Any) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """``(buttons, places)``: ``(label, url)`` for each address, ``(label, skill)`` for each skill's sign-in place and
    ``(label, "mcp-server/<id>")`` for each MCP server's card."""
    buttons: List[Tuple[str, str]] = []
    places: List[Tuple[str, str]] = []
    for action in raw_actions if isinstance(raw_actions, list) else []:
        if not isinstance(action, dict):
            continue
        label, url = str(action.get("label") or "").strip(), str(action.get("url") or "").strip()
        place = str(action.get("place") or "")
        skill = _PLACE.fullmatch(place.strip())
        if label and url:
            buttons.append((label, url))
        elif label and skill:
            places.append((label, skill.group(1)))
        elif label and _SERVER.fullmatch(place):
            places.append((label, place))
    return buttons[:_MAX], places[:_MAX]


def render_links(event: dict, texts: Any, limit: int) -> tuple[list[str], list[tuple[str, str]], str, dict]:
    """Plain messages, URL buttons, and the text and formatting to send with those buttons.

    An MCP notice keeps the explanation in the title once, above the directions. Put any buttons under the last
    part of that literal text. Without a server card, keep the separate skill directions and formatted title.
    """
    from .telegram_api import message_chunks

    buttons, places = link_rows(event.get("actions"))
    title = str(event.get("title") or "").strip()
    lines = finish_lines(places, texts)
    if not any(where.startswith("mcp-server/") for _, where in places):
        return [lines] if places else [], buttons, title or "Links", {}
    parts = message_chunks("\n".join(filter(None, (title, lines))), "", limit=limit)
    if buttons:
        return parts[:-1], buttons, parts[-1], {"parse_mode": ""}
    return parts, buttons, "", {}


def finish_lines(places: List[Tuple[str, str]], texts: Any) -> str:
    """One line per place, in the bridge's language table (``texts``: ``_LOCALIZED_TEXTS[lang]``)."""
    return "\n".join(texts.format("open_mcp_server", label=label, server=where.partition("/")[2])
                     if where.startswith("mcp-server/") else texts.format("finish_on_computer", label=label, skill=where)
                     for label, where in places)
