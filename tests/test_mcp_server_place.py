"""An MCP server's card offered as a button: the ``send_links`` place ``mcp-server/<server id>`` (``link_actions``).

The host's own facts name a server's card: a call refused for sign-in (``MCPAuthRequired``) and a server's line in
``capability_breakage`` (``tests/test_capability_breakage.py``). The mind gives the owner that card in its own room as
one links row, which is stored and read back as sent; Telegram, where the card cannot open, says where it is, under
the row's own title. Offline and synthetic: fictional servers, none configured, listed or contacted.
"""
from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace

import pytest

from ouroboros import config, link_actions, mcp_client
from ouroboros.link_actions import LinkActionsValidationError, validate_link_actions

PLACE = "mcp-server/notes"
DOCS = {"label": "Docs", "url": "https://example.com/docs"}


@pytest.fixture
def saved(tmp_path, monkeypatch):
    """Extensions → MCP servers as saved: a server that signs in, a switched-off one known by its name, and one whose
    settings do not parse. Nothing here may configure MCP or reach a server."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    config.SETTINGS_PATH.write_text(json.dumps({"MCP_ENABLED": True, "MCP_SERVERS": [
        {"id": "notes", "enabled": True, "url": "https://notes.example.test/mcp"},
        {"name": "Local Files", "enabled": False, "command": "local-files"},
        {"id": "keyed_api", "enabled": True}]}), encoding="utf-8")

    def untouched(*_args, **_kwargs):
        pytest.fail("checking a place configured MCP or reached a server")

    monkeypatch.setattr(mcp_client, "get_manager", untouched)
    monkeypatch.setattr(mcp_client, "ensure_configured_from_settings", untouched)
    return tmp_path


class _Events:
    def __init__(self):
        self.items = []

    def put_nowait(self, item):
        self.items.append(item)

    put = put_nowait


def _ctx(root, events=None):
    """A Main turn's tool context (chat 1), live when it has an event queue."""
    return SimpleNamespace(current_chat_id=1, pending_events=[], drive_root=root, task_id="t-main", task_metadata={},
                           event_queue=events)


class _Phone:
    """Telegram as the links handler meets it: each message in order, with its parse mode and any buttons."""

    def __init__(self, text_limit=4096):
        self.text_limit, self.sent = text_limit, []

    async def send_message(self, chat_id, text, parse_mode="HTML"):
        self.sent.append(("message", text, parse_mode))
        return 1

    async def send_message_with_inline_keyboard(self, chat_id, text, keyboard, parse_mode="HTML"):
        self.sent.append(("keyboard", text, parse_mode, keyboard))
        return 2


def _phone_copy(root, monkeypatch, event, **phone):
    from tests.test_telegram_format_parity import _configured_api, _load_skill

    plugin, _telegram_api = _load_skill()
    client = _Phone(**phone)
    monkeypatch.setattr(plugin, "TelegramClient", lambda _token, **_kwargs: client)
    root.mkdir(exist_ok=True)
    asyncio.run(plugin._make_links(_configured_api(root))({"chat_id": 1, "transport": {}, **event}))
    return client.sent


def _where(label, server):
    return f"{label}: on the computer running Ouroboros, open Extensions › MCP servers › {server}."


def test_a_server_place_is_exactly_a_canonical_server_id_and_a_batch_is_still_refused_whole():
    from skills.telegram.lib.telegram_places import link_rows

    assert validate_link_actions([{"label": "Open settings", "place": PLACE}, DOCS]) == [
        {"label": "Open settings", "place": PLACE}, DOCS]
    assert link_actions.mcp_server_place(PLACE) == "notes"
    cut = mcp_client.canonical_server_id("Notes from the team archive")  # a long name's id: its digest form
    assert link_actions.mcp_server_place(f"mcp-server/{cut}") == cut
    assert link_rows([{"label": "Open", "place": f"mcp-server/{cut}"}]) == ([], [("Open", f"mcp-server/{cut}")])
    for bad in ("mcp-server/Notes", "mcp-server/no-tes", "mcp-server/local__files", "mcp-server/_notes", "mcp-server/notes_",
                "mcp-server/notes/x", "mcp-server/", "mcp-server//notes", " mcp-server/notes", "mcp-server/notes ",
                "mcp-server/" + "n" * 25, "mcp_server/notes", "https://notes.example.test/mcp"):
        assert link_actions.mcp_server_place(bad) is None
        assert link_rows([{"label": "Open", "place": bad}]) == ([], [])
        with pytest.raises(LinkActionsValidationError, match="mcp-server/<server id>"):  # the good link refused too
            validate_link_actions([DOCS, {"label": "Open settings", "place": bad}])
    for bad in ({"label": "Open settings", "place": PLACE, "url": "https://example.com"},
                {"label": " ", "place": PLACE}, {"label": "Open\nsettings", "place": PLACE}):
        with pytest.raises(LinkActionsValidationError):
            validate_link_actions([DOCS, bad])
    assert link_actions.sign_in_place(PLACE) is None  # a server's card is no skill's sign-in (sign_in_offers)
    assert link_actions.mcp_server_place("skill-sign-in/calendar/google") is None


def test_a_server_place_names_a_saved_server_and_an_unsaved_one_sends_nothing(saved):
    from ouroboros.tools.core import _send_links
    from ouroboros.tools.core_artifacts import _known_mcp_servers

    # Switched off, known only by its name, or with settings that do not parse: each is still saved there.
    _known_mcp_servers([{"label": "Open settings", "place": f"mcp-server/{server}"}
                        for server in ("notes", "local_files", "keyed_api")])
    for ctx in (_ctx(saved, _Events()), _ctx(saved)):
        result = _send_links(ctx, links=[DOCS, {"label": "Open settings", "place": "mcp-server/new"}], title="new")
        assert result.startswith("⚠️ SEND_LINKS_ARG_ERROR: no MCP server new is saved in Extensions → MCP servers")
        assert result.endswith("No links were sent.")
        assert ctx.pending_events == [] and (ctx.event_queue is None or ctx.event_queue.items == [])


def test_the_card_a_refused_call_names_reaches_main_as_one_links_row_read_back_and_copied_to_telegram(
        saved, monkeypatch):
    from ouroboros.event_bus import CHAT_LINKS, get_global_event_bus
    from ouroboros.gateway.history_deliveries import delivery_fields
    from ouroboros.mcp_oauth import MCPAuthRequired
    from ouroboros.tools.core import _send_links
    from skills.telegram.lib import telegram_copies
    from supervisor import events_chat_delivery, message_bus
    from tests._dialogue import chat_rows

    fact = f"⚠️ {MCPAuthRequired('notes', 'token_rejected')}"  # what the mind reads from its refused call
    place = re.search(r"send_links with place (\S+)\)", fact).group(1)
    title, sent = "notes needs your sign-in again", {"label": "Sign in to notes", "place": "mcp-server/notes"}
    events = _Events()
    assert "accepted for delivery" in _send_links(_ctx(saved, events), links=[{**sent, "place": place}], title=title)
    [frame] = events.items
    monkeypatch.setattr(message_bus, "DATA_DIR", saved)
    bridge, shown, copies = message_bus.LocalChatBridge({}), [], []
    bridge._broadcast_fn = shown.append
    bus = get_global_event_bus()
    probe = bus.subscribe("mcp-card-probe", CHAT_LINKS, copies.append)
    try:  # the supervisor's own consumer of the frame, with the real chat bridge
        events_chat_delivery._handle_send_links(frame, SimpleNamespace(
            bridge=bridge, append_jsonl=lambda *_a, **_k: None, DRIVE_ROOT=None, RUNNING={}))
    finally:
        bus.unsubscribe(probe)
    [row] = chat_rows(saved)  # one reply in Main: no System row beside it
    assert (row["type"], row["chat_id"], row["title"], row["actions"]) == ("links", 1, title, [sent])
    assert delivery_fields(row) == {"msg_type": "links", "actions": [sent], "title": title}  # as history reads it
    assert [frame["actions"] for frame in shown] == [[sent]] and [copy["actions"] for copy in copies] == [[sent]]
    assert not (saved / "state" / "sign_in").exists()  # a server's card is no skill's sign-in offer
    assert telegram_copies.carries("links", copies[0])  # the outbox keeps a row with no address in it
    assert _phone_copy(saved / "telegram", monkeypatch, copies[0]) == [
        ("message", f"{title}\n{_where('Sign in to notes', 'notes')}", "")]


def test_telegram_keeps_a_server_cards_own_title_once_and_skill_rows_as_they_were(tmp_path, monkeypatch):
    card, title = {"label": "Open settings", "place": PLACE}, "notes stopped answering"
    line = _where("Open settings", "notes")
    assert _phone_copy(tmp_path, monkeypatch, {"title": title, "actions": [card]}) == [("message", f"{title}\n{line}", "")]
    assert _phone_copy(tmp_path, monkeypatch, {"title": " ", "actions": [card]}) == [("message", line, "")]  # no "Links"
    assert _phone_copy(tmp_path, monkeypatch, {"title": title, "actions": [card, DOCS]}) == [  # its address's button
        ("keyboard", f"{title}\n{line}", "", [[{"text": "Docs", "url": DOCS["url"]}]])]
    skill = {"label": "Sign in to Google", "place": "skill-sign-in/calendar/google"}
    [(kind, text, mode), keyboard] = _phone_copy(tmp_path, monkeypatch, {"title": "Calendar", "actions": [skill, DOCS]})
    assert (kind, mode) == ("message", "") and text.startswith("Sign in to Google: finish this on the computer")
    assert keyboard == ("keyboard", "Calendar", "HTML", [[{"text": "Docs", "url": DOCS["url"]}]])  # as before


def test_a_server_cards_copy_fits_telegrams_limit_and_splits_below_it_with_one_title_and_the_button_last(
        tmp_path, monkeypatch):
    title = "t" * 240  # the stored title's cap; a label's cap is 120
    cards = [{"label": f"{index:02d} " + "l" * 117, "place": f"mcp-server/server_{index:02d}"} for index in range(12)]
    [(kind, text, mode)] = _phone_copy(tmp_path, monkeypatch, {"title": title, "actions": cards})
    assert (kind, mode) == ("message", "") and len(text) <= 4096 and text.count(title) == 1  # the largest row: one message
    *head, (kind, last, mode, keyboard) = _phone_copy(tmp_path, monkeypatch, {"title": title, "actions": [*cards[:11], DOCS]},
                                                      text_limit=700)
    parts = [text for _kind, text, _mode in head] + [last]
    assert (kind, mode, keyboard) == ("keyboard", "", [[{"text": "Docs", "url": DOCS["url"]}]])
    assert len(parts) > 1 and all(len(part) <= 700 for part in parts) and {mode for *_, mode in head} == {""}
    assert "\n".join(parts) == "\n".join([title, *(_where(card["label"], card["place"][11:]) for card in cards[:11])])
    assert parts[0].startswith(title) and sum(part.count(title) for part in parts) == 1
