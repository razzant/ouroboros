"""Who becomes the Telegram bridge's owner: the setup wizard's one-time link, else the first private writer.

The shipped poller and owner gate run on synthetic updates (``tests/test_telegram_bridge_safety.py`` doubles); the
settings route runs on a request stand-in from the computer running Ouroboros or from the Mini App. Nothing reaches
Telegram, the core's Host Service or the live data root.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import io
import json
import types
import urllib.error
from pathlib import Path

import pytest

from tests.test_telegram_bridge_safety import FakeApi, FakeTelegramClient, _load_plugin

CODE = "Ab_-" + "x9" * 14  # 32 characters: the shape the wizard mints
DIGEST = hashlib.sha256(CODE.encode("utf-8")).hexdigest()


def _pairing_module():
    """The module as the host loads the card's function: by path, outside the skill's package."""
    path = Path(__file__).resolve().parents[1] / "skills" / "telegram" / "lib" / "telegram_pairing.py"
    spec = importlib.util.spec_from_file_location("telegram_pairing_by_path", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _private(update_id, chat, text):
    return {"update_id": update_id, "message": {"chat": {"id": chat, "type": "private"}, "from": {"id": chat},
                                                "text": text, "date": 2_000_000_000}}


def _run_poller(tmp_path, monkeypatch, settings, updates):
    plugin = _load_plugin(tmp_path)
    (tmp_path / "settings.json").write_text(json.dumps({"TELEGRAM_MAX_UPDATES_PER_POLL": 20, **settings}),
                                            encoding="utf-8")
    FakeTelegramClient.updates = updates
    FakeTelegramClient.instances = []
    monkeypatch.setattr(plugin, "TelegramClient", FakeTelegramClient)
    injected = []

    async def fake_inject(api, payload):
        injected.append(payload)

    async def stop_sleep(_delay):
        raise asyncio.CancelledError

    monkeypatch.setattr(plugin, "_inject", fake_inject)
    monkeypatch.setattr(plugin.asyncio, "sleep", stop_sleep)
    try:
        asyncio.run(plugin._make_poller(FakeApi(tmp_path))())
    except asyncio.CancelledError:
        pass
    texts = plugin._LOCALIZED_TEXTS["en"]
    sent = [item for client in FakeTelegramClient.instances for item in client.sent]
    return json.loads((tmp_path / "settings.json").read_text(encoding="utf-8")), injected, sent, texts


def test_start_payload_reads_only_a_start_and_only_a_minted_code():
    start_payload = _pairing_module().start_payload

    assert start_payload(f"/start {CODE}") == CODE and start_payload(f"/start@Some_bot {CODE}") == CODE
    assert start_payload("/start") == "" and start_payload("/START@Some_bot") == ""
    assert start_payload("/start short") == "" and start_payload(f"/start {CODE}!") == ""
    assert start_payload("hello") is None and start_payload("/started") is None and start_payload(None) is None


@pytest.mark.parametrize("mode", ["strict", "safe_commands", "full_access"])
def test_a_waiting_link_binds_only_its_own_start_and_the_bot_says_connected(tmp_path, monkeypatch, mode):
    settings, injected, sent, texts = _run_poller(tmp_path, monkeypatch,
                                                  {"TELEGRAM_COMMAND_MODE": mode, "TELEGRAM_PAIRING_DIGEST": DIGEST}, [
        _private(1, 99, "hello, who are you"),  # someone who found the bot first
        _private(2, 77, "/start"),  # a bare Start
        _private(3, 55, "/start " + "Z" * 32),  # someone else's link
        _private(4, 42, f"/start {CODE}"),  # the owner's link
        _private(5, 42, "привет"),
        _private(6, 99, "let me in"),
    ])
    assert settings["TELEGRAM_CHAT_ID"] == "42" and not settings["TELEGRAM_PAIRING_DIGEST"]
    assert [(item["chat_id"], item["text"]) for item in injected] == [(42, "привет")]  # Start itself never reaches Main
    assert (42, texts["connected"]) in sent
    waits = {chat: texts.format("pairing_waits", chat_id=chat) for chat in (99, 77, 55)}
    assert {chat for chat, text in sent if text == waits.get(chat)} == {99, 77, 55}
    assert "99" in waits[99] and "Telegram Chat ID" in waits[99], "the way out without the link names this chat's ID"
    assert not [item for item in sent if item[0] == 99 and item[1] != waits[99]]


def test_a_link_still_held_by_setup_binds_before_its_post_lands(tmp_path, monkeypatch):
    monkeypatch.setattr("ouroboros.onboarding_connections.awaited_code_digest",
                        lambda drive_root, skill: DIGEST if skill == "telegram" else None)
    settings, injected, sent, texts = _run_poller(tmp_path, monkeypatch, {"TELEGRAM_COMMAND_MODE": "strict"}, [
        _private(1, 99, "first!"),
        _private(2, 42, f"/start {CODE}"),
    ])
    assert settings["TELEGRAM_CHAT_ID"] == "42" and injected == []
    assert (99, texts.format("pairing_waits", chat_id=99)) in sent and (42, texts["connected"]) in sent


def test_where_no_link_was_shown_the_first_private_writer_is_the_owner(tmp_path, monkeypatch):
    settings, injected, sent, texts = _run_poller(tmp_path, monkeypatch, {"TELEGRAM_COMMAND_MODE": "strict"}, [
        _private(1, 99, "hello"),
        _private(2, 42, f"/start {CODE}"),  # a link nobody armed binds nobody once an owner exists
    ])
    assert settings["TELEGRAM_CHAT_ID"] == "99" and [item["chat_id"] for item in injected] == [99]
    assert not any("waits for its owner's link" in text for _chat, text in sent)


def test_an_unverified_setup_record_binds_nobody_and_the_writer_hears_that_the_bot_waits(tmp_path, monkeypatch):
    """A wizard record that exists but cannot be read names ``UNVERIFIED_LINK``: no writer becomes the owner on a guess,
    not even one sending a code, and each hears that the bot waits."""
    from ouroboros.onboarding_connections import UNVERIFIED_LINK

    monkeypatch.setattr("ouroboros.onboarding_connections.awaited_code_digest",
                        lambda drive_root, skill: UNVERIFIED_LINK if skill == "telegram" else None)
    settings, injected, sent, texts = _run_poller(tmp_path, monkeypatch, {"TELEGRAM_COMMAND_MODE": "strict"}, [
        _private(1, 99, "hello"),
        _private(2, 42, f"/start {CODE}"),  # a code nobody can verify against the unread record
    ])
    assert "TELEGRAM_CHAT_ID" not in settings and injected == []
    assert {(chat, texts.format("pairing_waits", chat_id=chat)) for chat in (99, 42)} <= set(sent)


def test_an_unknown_link_holds_every_new_binding_and_is_never_spent(tmp_path):
    """Pure decisions over synthetic settings: while either input is unknown (the wizard's record exists but cannot be
    read, or a link field of the skill's settings is malformed) nothing binds, not even a posted code; genuine absence
    keeps the first-writer rule, an owner already bound stays, and the owner's own Save never records the placeholder
    as the spent link."""
    from ouroboros.onboarding_connections import UNVERIFIED_LINK

    pairing = _pairing_module()
    posted = {"TELEGRAM_PAIRING_DIGEST": DIGEST}
    assert pairing.binding_patch({}, "hello", UNVERIFIED_LINK, 99) is None
    assert pairing.binding_patch(posted, f"/start {CODE}", UNVERIFIED_LINK, 42) is None
    for unknown in ({"TELEGRAM_PAIRING_DIGEST": 0}, {"TELEGRAM_PAIRING_DIGEST": None},
                    {"TELEGRAM_PAIRING_SPENT": False}, {"TELEGRAM_PAIRING_DIGEST": []}):
        assert pairing.binding_patch(unknown, "hello", None, 99) is None, unknown
    for key in (pairing.DIGEST_KEY, pairing.SPENT_KEY):
        for value in (" ", "short", "A" * 64, "a" * 64 + "\n"):
            assert pairing.link_unknown(None, {key: value}), (key, value)
        for value in ("", "a" * 64):
            assert not pairing.link_unknown(None, {key: value}), (key, value)
    assert pairing.binding_patch({"TELEGRAM_CHAT_ID": "7"}, "hello", UNVERIFIED_LINK, 99) is None  # bound stays
    # Genuine absence and a readable link keep their rules.
    assert pairing.binding_patch({}, "hello", None, 99) == {"TELEGRAM_CHAT_ID": "99", "TELEGRAM_PAIRING_DIGEST": ""}
    assert pairing.binding_patch({"TELEGRAM_PAIRING_DIGEST": ""}, "hello", None, 99)["TELEGRAM_CHAT_ID"] == "99"
    assert pairing.binding_patch(posted, f"/start {CODE}", DIGEST, 42) == {
        "TELEGRAM_CHAT_ID": "42", "TELEGRAM_PAIRING_DIGEST": "", "TELEGRAM_PAIRING_SPENT": DIGEST}
    plugin = _load_plugin(tmp_path)
    (tmp_path / "settings.json").write_text(json.dumps({}), encoding="utf-8")
    route = plugin._make_settings_save(FakeApi(tmp_path), setup_link=lambda: UNVERIFIED_LINK)
    assert json.loads(asyncio.run(route(_Request({"TELEGRAM_CHAT_ID": "42"}))).body)["ok"] is True
    stored = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert stored["TELEGRAM_CHAT_ID"] == "42" and "TELEGRAM_PAIRING_SPENT" not in stored


def test_unreadable_skill_settings_bind_nobody(tmp_path):
    """The binding reads the skill's own settings strictly inside their lock: a present file that is not a JSON
    object refuses the write, so no first writer is taken for the owner and the file stays as it was."""
    from skills.telegram.scripts.telegram_settings import TelegramSettingsError, merge_settings_if

    pairing = _pairing_module()
    path = tmp_path / "settings.json"
    for broken in ("{not json", "[]"):
        path.write_text(broken, encoding="utf-8")
        with pytest.raises(TelegramSettingsError):
            merge_settings_if(tmp_path, lambda settings: pairing.binding_patch(settings, "hi", None, 7))
        assert path.read_text(encoding="utf-8") == broken


@pytest.mark.parametrize("mode", ["strict", "safe_commands", "full_access"])
def test_start_from_the_bound_owner_is_answered_by_the_bridge_and_never_a_command(tmp_path, monkeypatch, mode):
    settings, injected, sent, texts = _run_poller(tmp_path, monkeypatch,
                                                  {"TELEGRAM_COMMAND_MODE": mode, "TELEGRAM_CHAT_ID": "42"},
                                                  [_private(1, 42, "/start")])
    assert injected == [] and sent == [(42, texts["connected"])]


class _Request:
    """A settings route request: from the computer running Ouroboros, or carrying the Mini App's mark."""

    def __init__(self, body, *, host="127.0.0.1", miniapp=False, method="POST"):
        self.method, self._body = method, body
        self.client = types.SimpleNamespace(host=host)
        self.headers = {"X-Ouroboros-Telegram-MiniApp": "1"} if miniapp else {}

    async def json(self):
        return self._body


def _save(tmp_path, body, **request):
    plugin = _load_plugin(tmp_path)
    route = plugin._make_settings_save(FakeApi(tmp_path))
    answer = asyncio.run(route(_Request(body, **request)))
    stored = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8")) if (tmp_path / "settings.json").exists() else {}
    return json.loads(answer.body), stored, plugin, route


def test_the_setup_post_arms_the_link_as_a_digest_only_from_this_computer(tmp_path):
    answer, stored, _plugin, route = _save(tmp_path, {"TELEGRAM_PAIRING_CODE": CODE, "TELEGRAM_NOTIFY_TASKS": "on"})
    assert answer["ok"] is True and answer["owner_ignored"] is False
    assert stored["TELEGRAM_PAIRING_DIGEST"] == DIGEST and stored["TELEGRAM_NOTIFY_TASKS"] == "on"
    assert CODE not in json.dumps(stored) and "TELEGRAM_PAIRING_CODE" not in stored
    form = json.loads(asyncio.run(route(_Request({}, method="GET"))).body)
    assert "TELEGRAM_PAIRING_DIGEST" not in form and CODE not in json.dumps(form)


@pytest.mark.parametrize("request_kind", [{"miniapp": True}, {"host": "192.168.1.5"}])
def test_a_link_cannot_be_armed_from_the_mini_app_or_another_computer(tmp_path, request_kind):
    answer, stored, *_ = _save(tmp_path, {"TELEGRAM_PAIRING_CODE": CODE}, **request_kind)
    assert answer["owner_ignored"] is True and "TELEGRAM_PAIRING_DIGEST" not in stored


def test_a_link_posted_after_the_owner_is_bound_arms_nothing(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps({"TELEGRAM_CHAT_ID": "42"}), encoding="utf-8")
    answer, stored, *_ = _save(tmp_path, {"TELEGRAM_PAIRING_CODE": CODE, "TELEGRAM_NOTIFY_TASKS": "on"})
    assert answer["ok"] is True and answer["owner_ignored"] is False
    assert "TELEGRAM_PAIRING_DIGEST" not in stored and stored["TELEGRAM_NOTIFY_TASKS"] == "on"


def test_a_binding_spends_the_setup_link_so_it_never_waits_again_beside_a_later_choice():
    """W4-9, pure functions over synthetic settings: a waiting link alone binds (fail-closed); the binding's own write
    spends it, so after a later unbind the core's record of a previous version's card (its digest kept for good) is
    no second way in, while a new setup's link is the owner's new choice. Token-only or first-writer bindings spend
    nothing."""
    pairing = _pairing_module()
    assert pairing.waiting_links(DIGEST, {}) == {DIGEST}
    spent = pairing.spent_by_binding(DIGEST)
    assert spent == {"TELEGRAM_PAIRING_DIGEST": "", "TELEGRAM_PAIRING_SPENT": DIGEST}
    unbound_later = {**spent, "TELEGRAM_CHAT_ID": ""}
    assert pairing.waiting_links(DIGEST, unbound_later) == set()
    assert pairing.waiting_links(None, {**unbound_later, "TELEGRAM_PAIRING_DIGEST": DIGEST}) == set()
    assert pairing.waiting_links("f" * 64, unbound_later) == {"f" * 64}
    assert pairing.spent_by_binding(None) == {"TELEGRAM_PAIRING_DIGEST": ""}
    # A posted link the settings hold is spent where the wizard's record confirms none; a sentinel is never a digest.
    armed = {"TELEGRAM_PAIRING_DIGEST": DIGEST}
    for setup in (None, "unverified"):
        assert pairing.spent_by_binding(setup, armed) == spent
        assert pairing.spent_by_binding(setup, {"TELEGRAM_PAIRING_DIGEST": "unverified"}) == {"TELEGRAM_PAIRING_DIGEST": ""}
    assert pairing.spent_by_binding("f" * 64, armed)["TELEGRAM_PAIRING_SPENT"] == "f" * 64
    assert pairing.binding_patch(armed, f"/start {CODE}", None, 42) == {"TELEGRAM_CHAT_ID": "42", **spent}


def test_a_binding_is_decided_inside_the_settings_lock_and_never_replaces_a_bound_owner(tmp_path):
    """W5-2, pure decisions over synthetic settings and a temporary folder (no poller, no update, no network): the
    binding write reads the settings inside their lock; an owner chat already saved there stays as it is, a link still
    waiting there binds only with its own code, and an unbound chat with no link keeps the first-writer rule."""
    pairing = _pairing_module()
    from skills.telegram.scripts.telegram_settings import merge_settings_if

    assert pairing.binding_patch({"TELEGRAM_CHAT_ID": "42"}, "hello", None, 99) is None
    assert pairing.binding_patch({"TELEGRAM_CHAT_ID": "42"}, f"/start {CODE}", DIGEST, 99) is None
    assert pairing.binding_patch({"TELEGRAM_PAIRING_DIGEST": DIGEST}, "hello", None, 99) is None
    assert pairing.binding_patch({}, "hello", DIGEST, 99) is None
    assert pairing.binding_patch({}, f"/start {CODE}", DIGEST, 42) == {
        "TELEGRAM_CHAT_ID": "42", "TELEGRAM_PAIRING_DIGEST": "", "TELEGRAM_PAIRING_SPENT": DIGEST}
    assert pairing.binding_patch({"TELEGRAM_CHAT_ID": " "}, "hello", None, 7)["TELEGRAM_CHAT_ID"] == "7"

    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"TELEGRAM_CHAT_ID": "42", "TELEGRAM_PAIRING_SPENT": DIGEST}), encoding="utf-8")
    before = path.read_bytes()
    applied, current = merge_settings_if(tmp_path, lambda settings: pairing.binding_patch(settings, "hi", None, 99))
    assert applied is None and current["TELEGRAM_CHAT_ID"] == "42" and path.read_bytes() == before
    path.write_text(json.dumps({}), encoding="utf-8")
    applied, current = merge_settings_if(tmp_path, lambda settings: pairing.binding_patch(settings, "hi", None, 7))
    assert applied == {"TELEGRAM_CHAT_ID": "7", "TELEGRAM_PAIRING_DIGEST": ""}
    assert json.loads(path.read_text(encoding="utf-8"))["TELEGRAM_CHAT_ID"] == "7"


def test_the_owners_own_save_of_an_owner_chat_spends_the_waiting_link_and_its_late_post(tmp_path):
    """W4-9: naming the owner chat in the local settings is a binding too: the posted code and the wizard's waiting
    link are spent in that write, and the same link's post arriving after a later unbind arms nothing."""
    plugin = _load_plugin(tmp_path)
    (tmp_path / "settings.json").write_text(json.dumps({"TELEGRAM_PAIRING_DIGEST": DIGEST}), encoding="utf-8")
    route = plugin._make_settings_save(FakeApi(tmp_path), setup_link=lambda: DIGEST)

    def stored():
        return json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))

    assert json.loads(asyncio.run(route(_Request({"TELEGRAM_CHAT_ID": "42"}))).body)["ok"] is True
    assert stored()["TELEGRAM_CHAT_ID"] == "42" and stored()["TELEGRAM_PAIRING_DIGEST"] == ""
    assert stored()["TELEGRAM_PAIRING_SPENT"] == DIGEST
    asyncio.run(route(_Request({"TELEGRAM_CHAT_ID": ""})))  # the owner clears the owner chat
    asyncio.run(route(_Request({"TELEGRAM_PAIRING_CODE": CODE})))  # that link's post lands late
    assert not stored()["TELEGRAM_CHAT_ID"] and not stored()["TELEGRAM_PAIRING_DIGEST"]
    assert _pairing_module().waiting_links(DIGEST, stored()) == set()


@pytest.mark.parametrize("setup", [None, "unverified", "f" * 64, OSError("unreadable")],
                         ids=["none", "unverified", "known", "raises"])
def test_the_owners_save_spends_the_armed_link_as_it_stands_inside_the_settings_lock(tmp_path, setup):
    """Synthetic settings in a temporary folder: the armed digest appears after the request was read and before the
    lock (a post in between). The decision reads it there; the wizard's confirmed link goes first, a sentinel is never
    stored, and a Save that names no owner chat, or comes from the Mini App, spends nothing."""
    plugin = _load_plugin(tmp_path)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"TELEGRAM_PAIRING_SPENT": "e" * 64}), encoding="utf-8")

    def link():
        path.write_text(json.dumps({"TELEGRAM_PAIRING_SPENT": "e" * 64, "TELEGRAM_PAIRING_DIGEST": DIGEST}), encoding="utf-8")
        if isinstance(setup, Exception):
            raise setup
        return setup

    def stored():
        return json.loads(path.read_text(encoding="utf-8"))

    route = plugin._make_settings_save(FakeApi(tmp_path), setup_link=link)
    asyncio.run(route(_Request({"TELEGRAM_NOTIFY_TASKS": "on"})))
    asyncio.run(route(_Request({"TELEGRAM_CHAT_ID": "42"}, miniapp=True)))
    assert stored()["TELEGRAM_PAIRING_SPENT"] == "e" * 64 and not stored().get("TELEGRAM_CHAT_ID")
    asyncio.run(route(_Request({"TELEGRAM_CHAT_ID": "42"})))
    assert stored()["TELEGRAM_CHAT_ID"] == "42" and stored()["TELEGRAM_PAIRING_DIGEST"] == ""
    assert stored()["TELEGRAM_PAIRING_SPENT"] == (setup if setup == "f" * 64 else DIGEST)


def test_the_owners_save_with_no_known_link_keeps_the_spent_mark_that_stands(tmp_path):
    plugin = _load_plugin(tmp_path)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"TELEGRAM_PAIRING_SPENT": "e" * 64, "TELEGRAM_PAIRING_DIGEST": "short"}), encoding="utf-8")
    asyncio.run(plugin._make_settings_save(FakeApi(tmp_path), setup_link=lambda: "unverified")(
        _Request({"TELEGRAM_CHAT_ID": "42"})))
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert (stored["TELEGRAM_CHAT_ID"], stored["TELEGRAM_PAIRING_DIGEST"], stored["TELEGRAM_PAIRING_SPENT"]) == (
        "42", "", "e" * 64)


class _Answer(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_the_cards_token_check_names_the_bot_and_never_the_token(monkeypatch):
    telegram_pairing = _pairing_module()
    asked = []

    class _Opener:
        def __init__(self, answer):
            self.answer = answer

        def open(self, url, timeout):
            asked.append(url)
            if isinstance(self.answer, Exception):
                raise self.answer
            return _Answer(json.dumps(self.answer).encode("utf-8"))

    def opener(answer):
        monkeypatch.setattr(telegram_pairing.urllib.request, "build_opener", lambda *handlers: _Opener(answer))

    opener({"ok": True, "result": {"id": 1, "username": "My_test_bot"}})
    assert telegram_pairing.bot_identity("123:SECRET") == {"ok": True, "username": "My_test_bot"}
    opener(urllib.error.HTTPError("https://example.invalid", 401, "Unauthorized", {}, None))
    assert telegram_pairing.bot_identity("123:SECRET") == {"ok": False, "cause": "refused"}
    opener(urllib.error.URLError("no route"))
    refused = telegram_pairing.bot_identity("123:SECRET")
    assert refused == {"ok": False, "cause": "unreachable"} and "SECRET" not in json.dumps(refused)
    asked.clear()
    assert telegram_pairing.bot_identity("not a token") == {"ok": False, "cause": "refused"} and asked == []


def test_a_code_moving_from_the_wizard_to_the_skill_between_two_reads_is_never_missed(tmp_path, monkeypatch):
    """The wizard's post writes the skill's settings before it leaves the wizard's record: reading the record first
    cannot see neither copy, so a stranger is never bound by the first-writer rule while a shown link waits."""
    def moved(drive_root, skill):  # the post lands right after the record is read: the record is already empty
        stored = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
        (tmp_path / "settings.json").write_text(json.dumps({**stored, "TELEGRAM_PAIRING_DIGEST": DIGEST}),
                                                encoding="utf-8")
        return None

    monkeypatch.setattr("ouroboros.onboarding_connections.awaited_code_digest", moved)
    settings, injected, sent, texts = _run_poller(tmp_path, monkeypatch, {"TELEGRAM_COMMAND_MODE": "strict"}, [
        _private(1, 99, "hello"),
    ])
    assert "TELEGRAM_CHAT_ID" not in settings and injected == []


def test_the_cards_check_asks_the_bot_api_server_the_skill_names(tmp_path):
    saved_api_base = _pairing_module().saved_api_base
    assert saved_api_base(tmp_path) is None
    (tmp_path / "settings.json").write_text(json.dumps({"TELEGRAM_API_BASE": "http://127.0.0.1:8081/"}), encoding="utf-8")
    assert saved_api_base(tmp_path) == "http://127.0.0.1:8081"
    (tmp_path / "settings.json").write_text(json.dumps({"TELEGRAM_API_BASE": "http://telegram_bot_api:8081/"}),
                                            encoding="utf-8")
    assert saved_api_base(tmp_path) == "http://telegram_bot_api:8081"  # a service name the poller accepts
    for refused in ("file:///etc", "https://user:pw@example.org", "https://example.org/path", "https://example.org/?q",
                    "https://bot.пример.рф"):  # a name in another script: the check asks the cloud, which knows the bot
        (tmp_path / "settings.json").write_text(json.dumps({"TELEGRAM_API_BASE": refused}), encoding="utf-8")
        assert saved_api_base(tmp_path) is None, refused
