from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPTS = Path(__file__).parents[1] / "skills" / "telegram" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import telegram_settings as telegram_settings_module  # noqa: E402
import sidecar as sidecar_module  # noqa: E402
from telegram_settings import (  # noqa: E402
    MINIAPP_MARKER_HEADER,
    TelegramSettingsError,
    TelegramSettingsObserver,
    load_settings,
    merge_settings,
    miniapp_enabled,
    owner_chat_id,
    request_may_change_owner,
    telegram_api_base,
    telegram_files_dir,
)


def _request(host: str, marker: str = "") -> SimpleNamespace:
    return SimpleNamespace(
        client=SimpleNamespace(host=host),
        headers={MINIAPP_MARKER_HEADER: marker},
    )


def _load_plugin():
    root = Path(__file__).parents[1] / "skills" / "telegram"
    package = types.ModuleType("telegram_settings_test")
    package.__path__ = [str(root)]
    sys.modules[package.__name__] = package
    spec = importlib.util.spec_from_file_location(package.__name__ + ".plugin", root / "plugin.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _RouteRequest:
    def __init__(self, payload, *, host=None, marker="", method="POST") -> None:
        self.payload = payload
        self.method = method
        self.headers = {MINIAPP_MARKER_HEADER: marker}
        self.client = None if host is None else SimpleNamespace(host=host)

    async def json(self):
        return self.payload


class _RouteApi:
    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir

    def get_state_dir(self):
        return str(self.state_dir)

    def get_settings(self, _keys):
        return {"TELEGRAM_BOT_TOKEN": "token"}


class _InvalidJsonRequest(_RouteRequest):
    async def json(self):
        raise ValueError("malformed body")


def test_settings_merge_is_atomic_and_preserves_unrelated_keys(tmp_path: Path) -> None:
    merge_settings(tmp_path, {"TELEGRAM_CHAT_ID": "42", "TELEGRAM_LANGUAGE": "en"})
    merge_settings(tmp_path, {"TELEGRAM_LANGUAGE": "ru"})
    assert load_settings(tmp_path) == {
        "TELEGRAM_CHAT_ID": "42",
        "TELEGRAM_LANGUAGE": "ru",
    }
    assert owner_chat_id(tmp_path) == 42
    assert miniapp_enabled(tmp_path) is True
    observer = TelegramSettingsObserver(tmp_path, 8765)
    assert observer.safe_for_exposure(42) is True
    merge_settings(tmp_path, {"TELEGRAM_MINIAPP_ENABLED": "off"})
    assert observer.safe_for_exposure(42) is False


@pytest.mark.parametrize("raw", ["{", "[]", "null"])
def test_existing_invalid_settings_fail_closed(tmp_path: Path, raw: str) -> None:
    (tmp_path / "settings.json").write_text(raw, encoding="utf-8")

    with pytest.raises(TelegramSettingsError, match="Telegram settings are invalid"):
        load_settings(tmp_path)


def test_existing_unreadable_settings_fail_closed(tmp_path: Path, monkeypatch) -> None:
    settings = tmp_path / "settings.json"
    settings.write_text("{}", encoding="utf-8")
    original_read_text = Path.read_text

    def unreadable(path, *args, **kwargs):
        if path == settings:
            raise OSError("private filesystem detail")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", unreadable)
    with pytest.raises(TelegramSettingsError) as captured:
        load_settings(tmp_path)

    assert str(captured.value) == "Could not read Telegram settings."
    assert "private filesystem detail" not in str(captured.value)


def test_existing_nonfile_settings_fail_closed(tmp_path: Path) -> None:
    (tmp_path / "settings.json").mkdir()

    with pytest.raises(TelegramSettingsError, match="Telegram settings are invalid"):
        load_settings(tmp_path)


def test_settings_persistence_error_is_bounded(tmp_path: Path, monkeypatch) -> None:
    def fail_replace(_source, _target):
        raise OSError("private filesystem detail")

    monkeypatch.setattr(telegram_settings_module.os, "replace", fail_replace)
    with pytest.raises(TelegramSettingsError) as captured:
        merge_settings(tmp_path, {"TELEGRAM_LANGUAGE": "ru"})
    assert str(captured.value) == "Could not persist Telegram settings."
    assert "private filesystem detail" not in str(captured.value)


def test_only_unmarked_loopback_request_may_reset_owner() -> None:
    assert request_may_change_owner(_request("127.0.0.1")) is True
    assert request_may_change_owner(_request("::1")) is True
    assert request_may_change_owner(_request("127.0.0.1", "1")) is False
    assert request_may_change_owner(_request("203.0.113.7")) is False


@pytest.mark.parametrize(
    ("host", "marker"),
    [
        ("127.0.0.1", "1"),
        ("203.0.113.7", ""),
        (None, ""),
    ],
)
def test_untrusted_settings_route_ignores_owner_but_saves_ordinary_fields(
    tmp_path: Path, host: str | None, marker: str
) -> None:
    plugin = _load_plugin()
    merge_settings(tmp_path, {"TELEGRAM_CHAT_ID": "42", "TELEGRAM_COMMAND_MODE": "full_access"})
    request = _RouteRequest(
        {"TELEGRAM_CHAT_ID": "99", "TELEGRAM_COMMAND_MODE": "strict"},
        host=host,
        marker=marker,
    )
    response = asyncio.run(plugin._make_settings_save(_RouteApi(tmp_path))(request))
    body = json.loads(response.body)
    assert response.status_code == 200
    assert body["ok"] is True and body["owner_ignored"] is True
    assert load_settings(tmp_path)["TELEGRAM_CHAT_ID"] == "42"
    assert load_settings(tmp_path)["TELEGRAM_COMMAND_MODE"] == "strict"


def test_unmarked_loopback_route_may_change_and_reset_owner(tmp_path: Path) -> None:
    plugin = _load_plugin()
    merge_settings(tmp_path, {"TELEGRAM_CHAT_ID": "42"})
    handler = plugin._make_settings_save(_RouteApi(tmp_path))
    changed = asyncio.run(handler(_RouteRequest({"TELEGRAM_CHAT_ID": "99"}, host="127.0.0.1")))
    assert json.loads(changed.body)["owner_ignored"] is False
    assert load_settings(tmp_path)["TELEGRAM_CHAT_ID"] == "99"
    observer = TelegramSettingsObserver(tmp_path, 8765)
    gateway = sidecar_module.TelegramProxySidecar(
        "12345678:" + "A" * 35,
        99,
        8765,
        seams=sidecar_module.SidecarSeams(exposure_guard=lambda: observer.safe_for_exposure(99)),
    )
    gateway.set_public_url("https://owner-reset.trycloudflare.com/")
    token, _session = gateway._issue_session()
    assert gateway._lookup_session(token) is not None
    reset = asyncio.run(handler(_RouteRequest({"TELEGRAM_CHAT_ID": ""}, host="::1")))
    assert json.loads(reset.body)["owner_ignored"] is False
    assert load_settings(tmp_path)["TELEGRAM_CHAT_ID"] == ""
    assert gateway._exposure_is_authorized() is False
    assert gateway.public_url is None
    assert gateway._lookup_session(token) is None


def test_settings_route_get_hydrates_only_stored_form_keys(tmp_path: Path) -> None:
    """The Settings form is rendered from THIS read, so it must carry exactly
    the form's own stored keys — never the token, never a foreign key, and
    never an absent key (whose runtime default is the schema's first option)."""
    plugin = _load_plugin()
    merge_settings(tmp_path, {
        "TELEGRAM_CHAT_ID": "42",
        "TELEGRAM_COMMAND_MODE": "strict",
        "TELEGRAM_MAX_UPDATES_PER_POLL": 20,
        "TELEGRAM_BOT_TOKEN": "12345678:" + "A" * 35,
        "UNRELATED_KEY": "keep-private",
    })
    handler = plugin._make_settings_save(_RouteApi(tmp_path))
    response = asyncio.run(handler(_RouteRequest(None, method="GET")))

    assert response.status_code == 200
    assert json.loads(response.body) == {
        "TELEGRAM_CHAT_ID": "42",
        "TELEGRAM_MAX_UPDATES_PER_POLL": "20",
        "TELEGRAM_COMMAND_MODE": "strict",
    }
    assert b"TELEGRAM_BOT_TOKEN" not in response.body
    assert b"keep-private" not in response.body
    # A read is a read: the stored document is untouched and the owner binding
    # survives, exactly as before any form is submitted.
    assert load_settings(tmp_path)["TELEGRAM_CHAT_ID"] == "42"
    assert load_settings(tmp_path)["UNRELATED_KEY"] == "keep-private"


def test_settings_route_get_on_empty_store_is_an_empty_document(tmp_path: Path) -> None:
    plugin = _load_plugin()
    response = asyncio.run(
        plugin._make_settings_save(_RouteApi(tmp_path))(_RouteRequest(None, method="GET"))
    )
    assert response.status_code == 200
    assert json.loads(response.body) == {}
    assert not (tmp_path / "settings.json").exists()


def test_settings_route_get_reports_an_unreadable_store(tmp_path: Path) -> None:
    (tmp_path / "settings.json").write_text("{", encoding="utf-8")
    plugin = _load_plugin()
    response = asyncio.run(
        plugin._make_settings_save(_RouteApi(tmp_path))(_RouteRequest(None, method="GET"))
    )
    assert response.status_code == 409
    assert json.loads(response.body)["ok"] is False


@pytest.mark.parametrize("route_request", [_InvalidJsonRequest({}), _RouteRequest([])])
def test_settings_route_rejects_invalid_payload(tmp_path: Path, route_request) -> None:
    plugin = _load_plugin()
    response = asyncio.run(plugin._make_settings_save(_RouteApi(tmp_path))(route_request))
    assert response.status_code == 400
    assert json.loads(response.body) == {
        "ok": False,
        "message": "Invalid Telegram settings payload.",
    }


def test_settings_route_returns_bounded_conflict_for_busy_store(tmp_path: Path, monkeypatch) -> None:
    plugin = _load_plugin()

    def busy(_state_dir, _payload, _api=None):  # merge_settings' signature: the writer's publication rides along
        raise plugin.TelegramSettingsError("Telegram settings are busy.")

    monkeypatch.setattr(sys.modules[plugin._make_settings_save.__module__], "merge_settings", busy)
    response = asyncio.run(
        plugin._make_settings_save(_RouteApi(tmp_path))(
            _RouteRequest({"TELEGRAM_COMMAND_MODE": "strict"})
        )
    )
    assert response.status_code == 409
    assert json.loads(response.body) == {
        "ok": False,
        "message": "Telegram settings are busy.",
    }


def test_two_writes_of_one_process_never_remove_each_others_file(tmp_path: Path, monkeypatch) -> None:
    """Two writers of one process (a Save and a toggle on another thread) take turns under the lock and share one
    temporary name. The first removed that file after letting the second in, so the second rename found nothing and
    its write was refused: one way to the refused Save of #4385, whose record does not say which it met. The first
    now removes it before it lets go of the lock."""
    module = telegram_settings_module
    commit, release = module._commit, module.release_file_lock
    paused, resumed, outcome = threading.Event(), threading.Event(), {}

    def second_writer() -> None:
        try:
            outcome["second"] = merge_settings(tmp_path, {"TELEGRAM_SILENT_MODE": "on"})
        except TelegramSettingsError as exc:
            outcome["second"] = exc

    def held_commit(api, write):  # the second writer waits at its rename until the first one has returned
        if threading.current_thread().name == "second-writer":
            paused.set()
            resumed.wait(5)
        return commit(api, write)

    def release_then_second(fd) -> None:
        release(fd)
        if "thread" not in outcome:  # the first writer lets go of the lock: the second takes it
            outcome["thread"] = threading.Thread(target=second_writer, name="second-writer")
            outcome["thread"].start()
            assert paused.wait(5), "the second writer reached its rename"

    monkeypatch.setattr(module, "_commit", held_commit)
    monkeypatch.setattr(module, "release_file_lock", release_then_second)
    merge_settings(tmp_path, {"TELEGRAM_LANGUAGE": "ru"})
    resumed.set()
    outcome["thread"].join(5)
    assert not isinstance(outcome["second"], Exception), repr(outcome["second"])
    assert load_settings(tmp_path) == {"TELEGRAM_LANGUAGE": "ru", "TELEGRAM_SILENT_MODE": "on"}
    assert not list(tmp_path.glob(".settings.json.tmp-*"))


class _LoggedRouteApi(_RouteApi):
    def __init__(self, state_dir: Path) -> None:
        super().__init__(state_dir)
        self.logs: list = []

    def log(self, level, message, **_fields):
        self.logs.append((level, message))


def _held_open_renames(monkeypatch, refusals: int, winerror: int | None = 32, meanwhile=None) -> list:
    """Renames onto the settings refused ``refusals`` times as Windows refuses one onto a file another handle holds
    open (a PermissionError with its ``winerror``; None: a POSIX permission refusal); every other rename passes.
    ``meanwhile(settings)`` runs at each refusal. Returns the temporary names each attempt renamed from."""
    real, sources = os.replace, []

    def replace(source, target, *args, **kwargs):
        if Path(target).name == "settings.json":
            sources.append(Path(source).name)
            if len(sources) <= refusals:
                if meanwhile is not None:
                    meanwhile(Path(target))
                error = PermissionError(13, "the rename was refused")
                if winerror is not None:
                    error.winerror = winerror
                raise error
        return real(source, target, *args, **kwargs)

    monkeypatch.setattr(telegram_settings_module.os, "replace", replace)
    return sources


def _route_save(tmp_path: Path, monkeypatch, payload: dict):
    plugin = _load_plugin()
    monkeypatch.setattr(sys.modules[plugin._make_settings_save.__module__], "_HELD_OPEN_RETRY_SEC", (0.0,) * 4)
    api = _LoggedRouteApi(tmp_path)
    return asyncio.run(plugin._make_settings_save(api)(_RouteRequest(payload))), api


_HELD_OPEN = "phase=replace error=PermissionError errno=13 winerror=32"


def test_a_save_writes_again_after_its_rename_met_the_settings_held_open(tmp_path: Path, monkeypatch) -> None:
    """A reader holding the settings open for a moment (the parked poller's check, a scanner) refuses the rename on
    Windows, another way to the refused Save of #4385. The Save writes again, each attempt with its own read and
    decision, and says what each refusal met; it sends nothing to Telegram, and what it saves is the request."""
    renamed = _held_open_renames(monkeypatch, refusals=2)
    response, api = _route_save(tmp_path, monkeypatch, {"TELEGRAM_COMMAND_MODE": "strict"})
    assert response.status_code == 200
    assert load_settings(tmp_path) == {"TELEGRAM_COMMAND_MODE": "strict"}
    assert len(renamed) == 3, "three attempts"
    assert api.logs == [("info", f"Telegram settings save retries after a refusal ({_HELD_OPEN}).")] * 2
    assert not list(tmp_path.glob(".settings.json.tmp-*")), "no attempt leaves its file behind"


def test_settings_held_open_past_every_retry_refuse_the_save_and_say_why(tmp_path: Path, monkeypatch) -> None:
    merge_settings(tmp_path, {"TELEGRAM_COMMAND_MODE": "full_access"})
    renamed = _held_open_renames(monkeypatch, refusals=99)
    response, api = _route_save(tmp_path, monkeypatch, {"TELEGRAM_COMMAND_MODE": "strict"})
    assert (response.status_code, json.loads(response.body)) == (
        409, {"ok": False, "message": "Could not persist Telegram settings."})
    assert load_settings(tmp_path) == {"TELEGRAM_COMMAND_MODE": "full_access"}, "nothing was saved"
    assert api.logs == [("info", f"Telegram settings save retries after a refusal ({_HELD_OPEN}).")] * 4 + [
        ("warning", f"Telegram settings were not saved ({_HELD_OPEN}).")]
    assert len(renamed) == 5 and not list(tmp_path.glob(".settings.json.tmp-*"))


def test_a_save_waiting_to_write_again_leaves_a_later_write_standing(tmp_path: Path, monkeypatch) -> None:
    """While a Save waits to write again, another Save (or a binding) writes the same setting: the waiting Save never
    puts its older decision over it. It answers its refusal and names the step, and the later write stands."""
    later = {"TELEGRAM_COMMAND_MODE": "full_access"}
    renamed = _held_open_renames(monkeypatch, refusals=1,
                                 meanwhile=lambda settings: settings.write_text(json.dumps(later), encoding="utf-8"))
    response, api = _route_save(tmp_path, monkeypatch, {"TELEGRAM_COMMAND_MODE": "strict"})
    assert (response.status_code, json.loads(response.body)["message"]) == (409, "Could not persist Telegram settings.")
    assert load_settings(tmp_path) == later and len(renamed) == 1
    assert api.logs == [("info", f"Telegram settings save retries after a refusal ({_HELD_OPEN})."),
                        ("warning", "Telegram settings were not saved (phase=recheck).")]


@pytest.mark.parametrize("meanwhile", ["a_save_of_the_same_value", "a_read"])
def test_a_save_writes_again_only_over_the_very_settings_it_read(tmp_path: Path, monkeypatch, meanwhile: str) -> None:
    """#4385: Strict stands. A Save of Full meets the settings held open; once it has let go of the lock, another tab
    saves Strict and is answered. The settings read as the waiting Save first read them, yet they are that later
    decision, so it refuses rather than put Full over it. The control: the form's read in that interval writes nothing,
    and the waiting Save lands."""
    merge_settings(tmp_path, {"TELEGRAM_COMMAND_MODE": "strict"})
    renamed = _held_open_renames(monkeypatch, refusals=1)
    plugin = _load_plugin()
    settings = sys.modules[plugin._make_settings_save.__module__]
    monkeypatch.setattr(settings, "_HELD_OPEN_RETRY_SEC", (0.0,) * 4)
    api = _LoggedRouteApi(tmp_path)
    save, release, other = plugin._make_settings_save(api), settings.release_file_lock, {}
    other_request = (_RouteRequest({"TELEGRAM_COMMAND_MODE": "strict"}) if meanwhile == "a_save_of_the_same_value"
                     else _RouteRequest(None, method="GET"))

    def other_tab() -> None:
        other["response"] = asyncio.run(save(other_request))

    def release_then_other_tab(fd) -> None:
        release(fd)
        if not other:  # the waiting Save's first attempt let go of the lock: the other request runs to its answer
            other["thread"] = threading.Thread(target=other_tab, name="other-tab")
            other["thread"].start()
            other["thread"].join(5)

    monkeypatch.setattr(settings, "release_file_lock", release_then_other_tab)
    response = asyncio.run(save(_RouteRequest({"TELEGRAM_COMMAND_MODE": "full_access"})))
    assert other["response"].status_code == 200, "the other tab was answered before the waiting Save wrote again"
    if meanwhile == "a_read":
        assert json.loads(other["response"].body) == {"TELEGRAM_COMMAND_MODE": "strict"}
        assert response.status_code == 200 and len(renamed) == 2
        assert load_settings(tmp_path) == {"TELEGRAM_COMMAND_MODE": "full_access"}
        assert api.logs == [("info", f"Telegram settings save retries after a refusal ({_HELD_OPEN}).")]
    else:
        assert (response.status_code, json.loads(response.body)["message"]) == (
            409, "Could not persist Telegram settings.")
        assert len(renamed) == 2, "the waiting Save's refused rename, then the other tab's"
        assert load_settings(tmp_path) == {"TELEGRAM_COMMAND_MODE": "strict"}
        assert api.logs == [("info", f"Telegram settings save retries after a refusal ({_HELD_OPEN})."),
                            ("warning", "Telegram settings were not saved (phase=recheck).")]


@pytest.mark.parametrize("observed", ["no_file_id", "stat_refused"])
def test_a_save_writes_again_only_over_a_file_it_can_tell(tmp_path: Path, monkeypatch, observed: str) -> None:
    """A volume that gives no file ID (``st_ino`` 0), or a refused stat of the Save's own look at the settings, cannot
    tell the file the Save read from a later write of the same values. A Save there lands as anywhere; one whose
    rename met the settings held open answers its refusal at once, naming that step, and writes nothing again."""
    merge_settings(tmp_path, {"TELEGRAM_COMMAND_MODE": "full_access"})
    real_stat = Path.stat

    def stat(path, *args, **kwargs):  # every other stat, the settings' read included, is the volume's own
        info = real_stat(path, *args, **kwargs)
        if sys._getframe(1).f_code.co_name != "_file_identity":
            return info
        if observed == "stat_refused":
            raise PermissionError(13, "the volume refused the stat")
        return SimpleNamespace(st_dev=info.st_dev, st_ino=0, st_mtime_ns=info.st_mtime_ns, st_size=info.st_size)

    monkeypatch.setattr(Path, "stat", stat)
    saved, api = _route_save(tmp_path, monkeypatch, {"TELEGRAM_COMMAND_MODE": "strict"})
    assert saved.status_code == 200 and api.logs == [], "a Save that meets no refusal lands there as anywhere"
    assert load_settings(tmp_path) == {"TELEGRAM_COMMAND_MODE": "strict"}
    renamed = _held_open_renames(monkeypatch, refusals=1)
    response, api = _route_save(tmp_path, monkeypatch, {"TELEGRAM_COMMAND_MODE": "full_access"})
    assert (response.status_code, json.loads(response.body)["message"]) == (409, "Could not persist Telegram settings.")
    assert len(renamed) == 1, "no second write over a file it cannot tell"
    assert load_settings(tmp_path) == {"TELEGRAM_COMMAND_MODE": "strict"}
    assert api.logs == [("warning", f"Telegram settings were not saved ({_HELD_OPEN}).")]


@pytest.mark.parametrize("refusal", ["posix_permission", "stale_publication"])
def test_a_refusal_that_is_no_brief_reader_answers_at_once_and_names_its_step(
    tmp_path: Path, monkeypatch, refusal: str,
) -> None:
    """Only a rename refused as Windows refuses one onto a file held open is tried again: a POSIX permission refusal
    and a reinstall that retired this publication answer at once, each naming the step that refused."""
    if refusal == "posix_permission":
        renamed = _held_open_renames(monkeypatch, refusals=99, winerror=None)
        message, facts = "Could not persist Telegram settings.", "phase=replace error=PermissionError errno=13"
    else:
        from ouroboros import extension_plugin_api

        renamed = []

        def retired(_api, _write):
            renamed.append("refused")
            raise extension_plugin_api.StalePublicationError("retired")

        monkeypatch.setattr(extension_plugin_api, "commit_while_published", retired)
        message = "This Telegram skill was reinstalled meanwhile; nothing was saved."
        facts = "phase=publication error=StalePublicationError"
    response, api = _route_save(tmp_path, monkeypatch, {"TELEGRAM_COMMAND_MODE": "strict"})
    assert (response.status_code, json.loads(response.body)["message"]) == (409, message)
    assert api.logs == [("warning", f"Telegram settings were not saved ({facts}).")]
    assert len(renamed) == 1 and load_settings(tmp_path) == {}


def test_bridge_status_reports_deferred_validation_as_degraded(tmp_path: Path) -> None:
    """#376: a dead network at startup defers getMe; the status must say so
    instead of `ready`/absent, in the SAME two-section body the UI renders."""
    plugin = _load_plugin()
    merge_settings(tmp_path, {"TELEGRAM_CHAT_ID": "42", "TELEGRAM_COMMAND_MODE": "full_access"})
    api = _RouteApi(tmp_path)
    # The poller records the deferral for this load's token; the same file read by another load proves nothing.
    plugin._save_bridge_status(api, "degraded", "telegram_startup_deferred")
    assert json.loads((tmp_path / "bridge_status.json").read_text(encoding="utf-8"))["state"] == "degraded"
    assert json.loads(asyncio.run(plugin._make_status(_RouteApi(tmp_path))(None)).body)["bridge"]["state"] == "connecting"
    response = asyncio.run(plugin._make_status(api)(None))
    body = json.loads(response.body)
    assert set(body) == {"bridge", "mini_app"}
    assert body["bridge"] == {
        "state": "degraded",
        "token": "configured",
        "owner_bound": True,
        "poller": "degraded",
        "command_mode": "full_access",
        "mirror_mode": "all",
        "reason_code": "telegram_startup_deferred",
    }
    # Validation later succeeds → the poller proves this binding and writes `ready`, and the overlay lifts.
    # A record alone, before this binding's getMe proved it, is configuration: it reads as connecting.
    plugin._save_bridge_status(api, "ready")
    body = json.loads(asyncio.run(plugin._make_status(api)(None)).body)
    assert body["bridge"]["state"] == "connecting"
    plugin.binding_for(api).mark_validated(plugin.binding_for(api).snapshot()[1])
    body = json.loads(asyncio.run(plugin._make_status(api)(None)).body)
    assert body["bridge"]["state"] == "ready" and "reason_code" not in body["bridge"]


def test_combined_status_has_only_bounded_bridge_and_mini_app_sections(tmp_path: Path) -> None:
    plugin = _load_plugin()
    merge_settings(tmp_path, {
        "TELEGRAM_CHAT_ID": "42",
        "TELEGRAM_COMMAND_MODE": "full_access",
        "TELEGRAM_MIRROR_MODE": "all",
    })
    response = asyncio.run(plugin._make_status(_RouteApi(tmp_path))(None))
    body = json.loads(response.body)
    assert set(body) == {"bridge", "mini_app"}
    # A saved token is configuration, not a connection: the bridge is ready only once its poller validated it.
    assert body["bridge"] == {
        "state": "connecting",
        "token": "configured",
        "owner_bound": True,
        "poller": "connecting",
        "command_mode": "full_access",
        "mirror_mode": "all",
    }
    assert set(body["mini_app"]) <= {
        "state", "message", "public_url", "cloudflared_version", "instance_id",
        "platform", "reason_code", "updated_at_epoch", "last_ready_at_epoch",
        "attempt", "next_retry_at_epoch", "security",
    }


@pytest.mark.parametrize("host,marker", [("127.0.0.1", ""), ("127.0.0.1", "1"), ("203.0.113.7", "")])
def test_proxy_form_is_masked_preserves_empty_and_explicitly_clears(tmp_path, host, marker):
    plugin = _load_plugin()
    handler = plugin._make_settings_save(_RouteApi(tmp_path))
    proxy = "socks5h://owner:proxy-secret@127.0.0.1:1080"
    def request(payload=None, method="POST"):
        return asyncio.run(handler(_RouteRequest(payload, host=host, marker=marker, method=method)))
    assert request({"TELEGRAM_PROXY": proxy}).status_code == 200
    assert load_settings(tmp_path)["TELEGRAM_PROXY"] == proxy
    hydrated = request(method="GET")
    assert b"TELEGRAM_PROXY" not in hydrated.body and b"proxy-secret" not in hydrated.body
    assert request({"TELEGRAM_PROXY": "", "TELEGRAM_COMMAND_MODE": "strict"}).status_code == 200
    assert load_settings(tmp_path)["TELEGRAM_PROXY"] == proxy
    assert load_settings(tmp_path)["TELEGRAM_COMMAND_MODE"] == "strict"
    # The language is the install's, not the bridge's: the form neither shows nor stores it.
    assert request({"TELEGRAM_LANGUAGE": "ru"}).status_code == 200
    assert "TELEGRAM_LANGUAGE" not in load_settings(tmp_path)
    refused = request({"TELEGRAM_PROXY": "socks5://owner:proxy-secret@bad-host"})
    assert refused.status_code == 400
    failure = json.loads(refused.body)
    assert failure["error"] == failure["message"]
    assert "TELEGRAM_PROXY must be" in failure["error"]
    assert b"proxy-secret" not in refused.body and b"bad-host" not in refused.body
    assert load_settings(tmp_path)["TELEGRAM_PROXY"] == proxy
    assert request({"clear_telegram_proxy": True, "TELEGRAM_PROXY": ""}).status_code == 200
    assert load_settings(tmp_path)["TELEGRAM_PROXY"] == ""
    assert "clear_telegram_proxy" not in load_settings(tmp_path)


def test_api_base_validator_canonicalizes_ipv6_with_brackets():
    plugin = _load_plugin()
    settings = sys.modules[plugin._make_settings_save.__module__]
    validate = settings.validate_telegram_api_base
    # IPv6 literals keep their brackets through canonicalization so the
    # origin round-trips settings persistence and client revalidation.
    assert validate("http://[::1]:8081") == "http://[::1]:8081"
    assert validate("https://[2001:db8::1]:8443") == "https://[2001:db8::1]:8443"
    # ...and the canonical form revalidates (no drift on reload).
    assert validate(validate("http://[::1]:8081")) == "http://[::1]:8081"
    # Bracket-less IPv6 with a port is malformed and rejected.
    with pytest.raises(ValueError):
        validate("http://::1:8081")


def test_api_base_form_keeps_what_it_shows_and_an_emptied_field_returns_to_the_cloud(tmp_path):
    plugin = _load_plugin()
    handler = plugin._make_settings_save(_RouteApi(tmp_path))
    base = "http://192.168.1.48:18085"

    def request(payload=None, method="POST"):
        return asyncio.run(handler(_RouteRequest(payload, host="127.0.0.1", method=method)))

    def message(payload):
        reply = request(payload)
        assert reply.status_code == 200
        return json.loads(reply.body)["message"]

    assert f"Bot API server: {base}." in message({"TELEGRAM_API_BASE": base})
    assert load_settings(tmp_path)["TELEGRAM_API_BASE"] == base
    # The field itself is hydrated with the saved value, so an untouched Save sends it back.
    assert json.loads(request(method="GET").body)["TELEGRAM_API_BASE"] == base
    assert "Bot API server" not in message({"TELEGRAM_API_BASE": base})
    # A request without the key leaves the saved value alone.
    assert "Bot API server" not in message({"TELEGRAM_COMMAND_MODE": "strict"})
    assert load_settings(tmp_path)["TELEGRAM_API_BASE"] == base
    # A fragment/query/base-with-path is rejected, and the stored value stands.
    for bad in ("https://host#", "https://host?x=1", "https://host/bot", "ftp://host"):
        refused = request({"TELEGRAM_API_BASE": bad})
        assert refused.status_code == 400, bad
        assert "TELEGRAM_API_BASE" in json.loads(refused.body)["message"]
        assert load_settings(tmp_path)["TELEGRAM_API_BASE"] == base
    # Canonicalization: trailing slash and :443-on-https normalize away.
    assert "Bot API server" not in message({"TELEGRAM_API_BASE": base + "/"})
    assert load_settings(tmp_path)["TELEGRAM_API_BASE"] == base
    assert "Bot API server: https://host.example." in message({"TELEGRAM_API_BASE": "https://host.example:443"})
    assert load_settings(tmp_path)["TELEGRAM_API_BASE"] == "https://host.example"
    # An emptied field returns to the cloud server, and the form then shows it empty.
    assert "Bot API server: https://api.telegram.org." in message({"TELEGRAM_API_BASE": "  "})
    assert load_settings(tmp_path)["TELEGRAM_API_BASE"] == ""
    assert json.loads(request(method="GET").body)["TELEGRAM_API_BASE"] == ""


def test_files_dir_form_keeps_a_canonical_path_and_an_emptied_field_clears_it(tmp_path):
    plugin = _load_plugin()
    handler = plugin._make_settings_save(_RouteApi(tmp_path))
    # Native absolute path for THIS platform (a POSIX literal would be
    # rejected at save time on Windows — see the validator tests below).
    store = str(tmp_path / "telegram-bot-api")
    (tmp_path / "telegram-bot-api").mkdir()

    def request(payload=None, method="POST"):
        return asyncio.run(handler(_RouteRequest(payload, host="127.0.0.1", method=method)))

    assert request({"TELEGRAM_API_FILES_DIR": store + os.sep}).status_code == 200
    assert load_settings(tmp_path)["TELEGRAM_API_FILES_DIR"] == store
    assert json.loads(request(method="GET").body)["TELEGRAM_API_FILES_DIR"] == store
    refused = request({"TELEGRAM_API_FILES_DIR": "relative/dir"})
    assert refused.status_code == 400
    assert "TELEGRAM_API_FILES_DIR" in json.loads(refused.body)["message"]
    assert request({"TELEGRAM_COMMAND_MODE": "strict"}).status_code == 200
    assert load_settings(tmp_path)["TELEGRAM_API_FILES_DIR"] == store
    assert request({"TELEGRAM_API_FILES_DIR": ""}).status_code == 200
    assert load_settings(tmp_path)["TELEGRAM_API_FILES_DIR"] == ""


def test_registered_form_offers_the_server_fields_as_plain_text(tmp_path):
    plugin = _load_plugin()

    class _RegisterApi(_RouteApi):
        sections: list = []

        def get_runtime_info(self):
            return {"data_dir": str(self.state_dir)}

        def register_settings_section(self, _section_id, **kwargs):
            self.sections.append(kwargs)

        def __getattr__(self, _name):
            return lambda *args, **kwargs: None

    api = _RegisterApi(tmp_path)
    plugin.register_miniapp = lambda _api: None
    plugin.register(api)
    fields = {field["name"]: field for component in api.sections[0]["schema"]["components"]
              if component.get("type") == "form" for field in component["fields"]}
    assert fields["TELEGRAM_API_BASE"]["type"] == fields["TELEGRAM_API_FILES_DIR"]["type"] == "text"
    assert set(telegram_settings_module._SETTINGS_FORM_KEYS) <= set(fields)


def test_files_dir_validator_accepts_native_absolute_paths():
    plugin = _load_plugin()
    settings = sys.modules[plugin._make_settings_save.__module__]
    validate = settings.validate_telegram_files_dir
    # Only spellings NATIVE to the running platform are accepted (round-6 A1):
    # on POSIX a Windows drive/UNC spelling is a relative name to pathlib and
    # would silently resolve against the working directory, so it is refused;
    # on Windows a POSIX spelling normalizes to a backslash root and is
    # refused as well.
    if os.name == "posix":
        assert validate("/store") == "/store"
        assert validate("/store/") == "/store"
        for foreign in ("C:\\store", "C:/store", "\\\\server\\share\\store"):
            with pytest.raises(ValueError):
                validate(foreign)
    else:
        assert validate("C:\\store") == "C:\\store"
        assert validate("C:/store") == "C:\\store"
        assert validate("\\\\server\\share\\store") == "\\\\server\\share\\store"
        for foreign in ("/store", "/store/"):
            with pytest.raises(ValueError):
                validate(foreign)
    assert validate("") is None
    assert validate(None) is None
    for bad in ("/", "C:\\", "//server/share", "store/path", "not a path!"):
        if os.name == "posix" and bad == "//server/share":
            continue  # legal double-slash POSIX path, not a foreign spelling
        with pytest.raises(ValueError):
            validate(bad)
    # Root aliases that only normalize down to a root are refused too
    # ("/tmp/.." -> "/" on POSIX, "C:/store/.." -> "C:\\" on Windows), and an
    # accepted value revalidates to itself (reload idempotency).
    if os.name == "posix":
        for alias in ("/tmp/..", "/tmp/../.."):
            with pytest.raises(ValueError):
                validate(alias)
        accepted = os.path.normpath("/store")
        assert validate(accepted) == accepted
    else:
        for alias in ("C:/store/..", "C:\\store\\..\\.."):
            with pytest.raises(ValueError):
                validate(alias)
        accepted = os.path.normpath("C:\\store")
        assert validate(accepted) == accepted


@pytest.mark.parametrize("host,marker", [("127.0.0.1", "1"), ("::1", "telegram"), ("203.0.113.7", ""), (None, "")])
def test_only_the_local_settings_page_may_change_the_bot_api_server(tmp_path: Path, host, marker) -> None:
    # The saved server supplies the updates and the sender IDs the owner check trusts.
    plugin = _load_plugin()
    store = str(tmp_path / "store")
    merge_settings(tmp_path, {"TELEGRAM_API_BASE": "http://127.0.0.1:8081", "TELEGRAM_API_FILES_DIR": store})
    handler = plugin._make_settings_save(_RouteApi(tmp_path))

    def save(payload, **request):
        reply = asyncio.run(handler(_RouteRequest(payload, **request)))
        assert reply.status_code == 200
        return json.loads(reply.body)

    refused = save({"TELEGRAM_API_BASE": "http://198.51.100.9:8081", "TELEGRAM_API_FILES_DIR": "",
                    "TELEGRAM_COMMAND_MODE": "strict"}, host=host, marker=marker)
    assert refused["ok"] is True and refused["server_ignored"] is True
    local_form = "Open the Telegram skill's settings on the computer running Ouroboros"
    assert local_form in refused["message"]
    saved = load_settings(tmp_path)
    assert (saved["TELEGRAM_API_BASE"], saved["TELEGRAM_API_FILES_DIR"]) == ("http://127.0.0.1:8081", store)
    assert saved["TELEGRAM_COMMAND_MODE"] == "strict"
    # The remote form sends back what it was shown: unchanged values pass without a notice.
    quiet = save({"TELEGRAM_API_BASE": "http://127.0.0.1:8081/", "TELEGRAM_API_FILES_DIR": store},
                 host=host, marker=marker)
    assert quiet["server_ignored"] is False and local_form not in quiet["message"]
    # So do values saved by hand in another spelling of the same server and store.
    merge_settings(tmp_path, {"TELEGRAM_API_BASE": "https://bot.example:443/", "TELEGRAM_API_FILES_DIR": store + os.sep})
    hand_edited = save({"TELEGRAM_API_BASE": "https://bot.example", "TELEGRAM_API_FILES_DIR": store},
                       host=host, marker=marker)
    assert hand_edited["server_ignored"] is False and local_form not in hand_edited["message"]
    assert load_settings(tmp_path)["TELEGRAM_API_BASE"] == "https://bot.example:443/"
    merge_settings(tmp_path, {"TELEGRAM_API_BASE": "http://127.0.0.1:8081", "TELEGRAM_API_FILES_DIR": store})
    local = save({"TELEGRAM_API_BASE": "http://198.51.100.9:8081"}, host="127.0.0.1")
    assert local["server_ignored"] is False
    assert load_settings(tmp_path)["TELEGRAM_API_BASE"] == "http://198.51.100.9:8081"


def test_server_notes_agree_on_timing_and_the_move_with_ouroboros_quit(tmp_path):
    # SKILL.md, the form help and the Save message describe one transition. A move is made with
    # Ouroboros quit: any request after logOut would launch the bot on that server again.
    plugin = _load_plugin()
    skill = (SCRIPTS.parent / "SKILL.md").read_text(encoding="utf-8")
    book = (SCRIPTS.parents[2] / "docs" / "architecture" / "13-live-calls-and-built-in-skills.md").read_text(encoding="utf-8")

    class _RegisterApi(_RouteApi):
        sections: list = []

        def get_runtime_info(self):
            return {"data_dir": str(self.state_dir)}

        def register_settings_section(self, _section_id, **kwargs):
            self.sections.append(kwargs)

        def __getattr__(self, _name):
            return lambda *args, **kwargs: None

    api = _RegisterApi(tmp_path)
    plugin.register_miniapp = lambda _api: None
    plugin.register(api)
    help_text = next(field["help"] for component in api.sections[0]["schema"]["components"]
                     if component.get("type") == "form" for field in component["fields"]
                     if field["name"] == "TELEGRAM_API_BASE")
    reply = asyncio.run(plugin._make_settings_save(_RouteApi(tmp_path))(
        _RouteRequest({"TELEGRAM_API_BASE": "http://127.0.0.1:8081"}, host="127.0.0.1")))
    message = json.loads(reply.body)["message"]
    for surface in (" ".join(skill.split()), help_text, message):
        assert "retry wait (up to about a minute)" in surface
    assert "quit first" in help_text
    assert "another address of the same server" in message and "Ouroboros quit" in message
    runbook = " ".join(skill.split())
    steps = ["Copy `<data>/state/skills/telegram/settings.json` to a backup", "Quit Ouroboros so that none",
             "Stop every other client of this token", "Log the bot out of the old server",
             "With Ouroboros still quit, edit only these two keys", "Start Ouroboros."]
    positions = [runbook.index(step) for step in steps]
    assert positions == sorted(positions)
    row = next(line for line in book.splitlines() if line.startswith("- `skills/telegram/SKILL.md`"))
    assert "`TELEGRAM_API_BASE`" in row and "`TELEGRAM_API_FILES_DIR`" in row


def _runbook_example() -> dict:
    skill = (SCRIPTS.parent / "SKILL.md").read_text(encoding="utf-8")
    return json.loads("{" + re.search(r"```json\n(.*?)```", skill, re.S).group(1) + "}")


def test_the_runbook_edit_is_what_the_skill_reads_and_empty_returns_to_the_cloud(tmp_path):
    # The runbook shows two keys an owner pastes into settings.json. Its store path is a
    # POSIX example; the edit itself is checked with this platform's own absolute path.
    example = _runbook_example()
    assert example == {"TELEGRAM_API_BASE": "http://127.0.0.1:8081",
                       "TELEGRAM_API_FILES_DIR": "/absolute/path/to/server-file-store"}
    store = tmp_path / "server-file-store"
    store.mkdir()
    edited = tmp_path / "edited"
    merge_settings(edited, {"TELEGRAM_CHAT_ID": "42"})
    merge_settings(edited, {**example, "TELEGRAM_API_FILES_DIR": str(store)})
    assert telegram_api_base(edited) == "http://127.0.0.1:8081"
    assert telegram_files_dir(edited) == os.path.normpath(str(store))
    assert load_settings(edited)["TELEGRAM_CHAT_ID"] == "42"
    merge_settings(edited, {"TELEGRAM_API_BASE": "", "TELEGRAM_API_FILES_DIR": ""})
    assert telegram_api_base(edited) == "https://api.telegram.org" and telegram_files_dir(edited) is None


def test_on_windows_the_runbook_store_needs_a_windows_path(monkeypatch):
    # With Windows path rules the POSIX example store is refused, as any foreign spelling is,
    # and a drive path of the same shape is kept.
    import ntpath

    monkeypatch.setattr(telegram_settings_module, "os", types.SimpleNamespace(name="nt", path=ntpath))
    validate = telegram_settings_module.validate_telegram_files_dir
    with pytest.raises(ValueError, match="native"):
        validate(_runbook_example()["TELEGRAM_API_FILES_DIR"])
    assert validate("C:/absolute/path/to/server-file-store/") == "C:\\absolute\\path\\to\\server-file-store"
