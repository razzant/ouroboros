"""A built-in skill's declared connection card (ouroboros/onboarding_connections.py; DESIGN §7, CREATING_SKILLS).

A fixture skill stands for the Telegram skill: its card reaches the Skills step without its function, keys or
routes; the token check calls the declared function of a built-in skill only and never echoes the token or the
address, and asks the server a declared reader names; the completion saves the token alone under its declared key in
its one write, keeps the code out of Settings, and refuses a card's values from the Telegram Mini App; after the write
the owner's consent is recorded and, once the skill serves, the code with the options is posted once to the route they
declare, after which the code leaves the record. Where the install grants reviewed skills on its own, the consent turns
on a skill its install never granted (a payload a Reset kept) through the lifecycle's grant; where it grants nothing
on its own, neither does the card, and the step is told the skill starts once the owner allows it.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pathlib
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import onboarding_connections as cards
from ouroboros import skill_starter
from tests.test_onboarding_complete_endpoint import WIZARD_PAYLOAD, onboarding  # noqa: F401 — isolated writer fixture

CODE = "A" * 10 + "b_-" + "9" * 19  # 32 characters, the shape a skill mints
CARD = """connection_card:
  title: "Phone via Demo"
  pitch: "Chat anywhere"
  steps:
    - {text: "Open the maker", link: "https://example.test/maker", action: "Open the maker"}
    - {text: "Paste the token here"}
  token: botToken
  pairing: {code: {key: DEMO_CODE, store: skill_settings, route: settings/save}, link: "https://example.test/{username}?start={code}", identity: "IDENTITY", hint: "Scan it", note: "Finish now"}
  options:
    - {key: DEMO_NOTIFY, label: "Send results here", "on": "on", "off": "off", new_connection: true, store: skill_settings, route: settings/save}
"""
MANIFEST = """---
name: demo
description: Test integration.
version: 1
type: script
runtime: python3
timeout_sec: 30
env_from_settings: [DEMO_TOKEN]
secret_fields:
  botToken: DEMO_TOKEN
CARD---
Demo.
"""
IDENT = '''
CALLS, BASES, FAIL = [], [], []


def base(state_dir):
    BASES.append(str(state_dir))
    if FAIL:
        raise RuntimeError("the skill's settings cannot be read")
    return "http://127.0.0.1:8081"


def check(token, api_base=None, *, timeout=8.0):
    CALLS.append((api_base, timeout))
    if token == "1:boom":
        raise RuntimeError("secret 1:boom at https://api.example.test/bot1:boom/getMe")
    if token.startswith("1:"):
        return {"ok": True, "username": "demo_bot", "id": 1}
    if token.startswith("3:"):
        return {"ok": False, "cause": "unreachable"}  # the skill's own answer: it asked and could not reach the service
    return {"ok": False, "cause": "refused"}
'''


def _skill(root: pathlib.Path, card: str = CARD, identity: str = "lib/ident.py:check") -> pathlib.Path:
    (root / "demo" / "lib").mkdir(parents=True, exist_ok=True)
    (root / "demo" / "SKILL.md").write_text(MANIFEST.replace("CARD", card.replace("IDENTITY", identity)), encoding="utf-8")
    (root / "demo" / "lib" / "ident.py").write_text(IDENT, encoding="utf-8")
    return root


@pytest.fixture
def skills(tmp_path, monkeypatch):
    root = _skill(tmp_path / "skills")
    monkeypatch.setattr("ouroboros.skill_builtin.bundled_skills_dir", lambda: root)
    return root


# The installation a settle binds a card to, as ``_installation`` names it (a stand-in: no payload, no grant).
CHOSEN = {"skill": "demo", "release": "r" * 64, "installation": "fixture-installation", "skill_dir": "/fixture/demo"}


def _telegram_pairing():
    """The shipped Telegram skill's pairing rule, loaded by path as the bridge loads it."""
    path = pathlib.Path(__file__).resolve().parents[1] / "skills" / "telegram" / "lib" / "telegram_pairing.py"
    spec = importlib.util.spec_from_file_location("telegram_pairing_for_cards", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stands(*_a):
    """``_installation`` for a stand-in: the consent's own installation stands."""
    return "", dict(CHOSEN)


def _entry(**changes):
    return {"demo": {"fields": {"botToken": "1:abc"}, "code": CODE, "options": {"DEMO_NOTIFY": "on"}, **changes}}


def test_the_step_sees_the_card_s_words_but_never_its_function_keys_or_routes(skills, monkeypatch):
    monkeypatch.setattr("ouroboros.config.get_auto_grant_enabled", lambda: True)
    seen = cards.starter_connection("demo")
    assert seen == {
        "skill": "demo", "token": "botToken", "title": "Phone via Demo", "pitch": "Chat anywhere",
        "steps": [{"text": "Open the maker", "link": "https://example.test/maker", "action": "Open the maker"},
                  {"text": "Paste the token here", "link": "", "action": ""}],
        "pairing": {"link": "https://example.test/{username}?start={code}", "hint": "Scan it", "note": "Finish now"},
        "options": [{"key": "DEMO_NOTIFY", "label": "Send results here", "on": "on", "off": "off", "new_connection": True}],
        "needs_allow": False,
    }
    # Where the install grants reviewed skills nothing on its own, the step learns the skill starts once allowed.
    monkeypatch.setattr("ouroboros.config.get_auto_grant_enabled", lambda: False)
    assert cards.starter_connection("demo") == {**seen, "needs_allow": True}
    assert cards.card_keys("demo") == ("DEMO_TOKEN", "DEMO_CODE")
    # A card missing any part the host needs is no card: the skill stays an ordinary row.
    for broken in (CARD.replace("?start={code}", ""), CARD.replace("store: skill_settings, route: settings/save}, link", "store: core, route: settings/save}, link"),
                   CARD.replace("store: skill_settings, route: settings/save}\n", "store: core, route: settings/save}\n"),
                   CARD.replace("key: DEMO_NOTIFY", "key: DEMO_CODE"), CARD.replace("token: botToken", "token: apiKey"),
                   CARD.replace("https://example.test/{username}", "http://example.test/{username}")):
        _skill(skills, broken)
        assert cards.declared_card("demo") is None and cards.starter_connection("demo") is None, broken
    _skill(skills, CARD, identity="../outside.py:check")
    assert cards.declared_card("demo") is None
    for reader in ("../outside.py:base", "base", ""):  # a declared reader out of shape is no card, never the cloud
        _skill(skills, CARD.replace('identity: "IDENTITY",', f'identity: "IDENTITY", api_base: "{reader}",'))
        assert cards.declared_card("demo") is None, reader
    _skill(skills, "")
    assert cards.declared_card("demo") is None, "no card declared"
    assert cards.declared_card("nope") is None and cards.declared_card("../demo") is None


def test_the_starter_item_carries_the_card_and_drops_the_code_from_its_prerequisites(skills, tmp_path, monkeypatch):
    rows = [{"id": "distribution", "name": "Built in", "kind": "builtin", "trust": "review"}]
    offer = [{"id": "distribution/demo", "name": "demo", "source_id": "distribution", "category": ["messaging"],
              "needs_keys": ["DEMO_TOKEN", "DEMO_CODE", "DEMO_REGION"]},
             {"id": "distribution/other", "name": "other", "source_id": "distribution", "category": ["messaging"],
              "needs_keys": ["DEMO_CODE"]}]
    monkeypatch.setattr(skill_starter, "_offer", lambda *a, **k: [dict(item) for item in offer])
    monkeypatch.setattr(skill_starter, "starter_ids", lambda *a, **k: [])
    monkeypatch.setattr("ouroboros.skill_source_catalog.snapshot_for", lambda *a, **k: (None, {}))
    groups = skill_starter.starter_groups(tmp_path, rows=rows)
    items = {item["name"]: item for group in groups["groups"] for item in group["items"]}
    assert items["demo"]["connection"]["skill"] == "demo"
    assert items["demo"]["needs_keys"] == ["DEMO_TOKEN", "DEMO_REGION"], "the code the card fills is no prerequisite"
    assert "connection" not in items["other"] and items["other"]["needs_keys"] == ["DEMO_CODE"]
    assert groups["catalog_more"] is None, "no source read: no count"


def _client(*routes: Route, drive_root: pathlib.Path | None = None) -> TestClient:
    app = Starlette(routes=list(routes))
    if drive_root is not None:
        app.state.drive_root = drive_root
    return TestClient(app)


def test_the_token_check_runs_the_declared_function_of_a_built_in_skill_and_names_nothing_else(skills):
    client = _client(Route("/check", endpoint=cards.api_connection_identity, methods=["POST"]))
    assert client.post("/check", json={"skill": "demo", "token": " 1:abc "}).json() == {"ok": True, "username": "demo_bot"}
    assert client.post("/check", json={"skill": "demo", "token": "2:abc"}).json() == {"ok": False, "cause": "refused"}
    # No token at all is this host's refusal, never the service's «refused»: the function is not called.
    module = cards._declared_function(cards.declared_card("demo")).__globals__
    calls = len(module["CALLS"])
    for draft in ("", "   ", "1:a b", "1:a\nb", "1:" + "a" * 511):
        refused = client.post("/check", json={"skill": "demo", "token": draft})
        assert refused.status_code == 400 and "cause" not in refused.json() and "1:a" not in refused.text, draft
    assert len(module["CALLS"]) == calls
    assert client.post("/check", json={"skill": "demo", "token": "1:" + "a" * 510}).json()["ok"] is True, "512 is a token"
    failed = client.post("/check", json={"skill": "demo", "token": "1:boom"})
    assert failed.status_code == 500 and "1:boom" not in failed.text and "example.test" not in failed.text
    assert client.post("/check", json={"skill": "nope", "token": "1:abc"}).status_code == 404
    assert client.post("/check", content=b"[1]").status_code == 400
    # The function is loaded from the app's own copy of the skill: a link out of it runs nothing.
    outside = skills.parent / "outside.py"
    outside.write_text(IDENT, encoding="utf-8")
    module = skills / "demo" / "lib" / "ident.py"
    module.unlink()
    os.symlink(outside, module)
    escaped = client.post("/check", json={"skill": "demo", "token": "1:abc"})
    assert escaped.status_code == 500 and "username" not in escaped.text


def test_a_host_deadline_is_could_not_be_checked_and_only_the_skills_own_unreachable_is_unreachable(skills, monkeypatch):
    """The host's watchdog covers its own worker's wait too: expiring before the declared function was reached (a busy
    worker pool) or while the function waits, the check did not finish (503; the page says it could not be checked):
    the host has no evidence a request reached the service, so never «unreachable». A function's own «unreachable»
    answer passes through (rv2 C7)."""
    import asyncio
    import time

    module = cards._declared_function(cards.declared_card("demo")).__globals__
    module["CALLS"].clear()
    client = _client(Route("/check", endpoint=cards.api_connection_identity, methods=["POST"]))
    monkeypatch.setattr(cards, "_IDENTITY_WAIT", 0.3)

    async def pool_still_full(*args, **kwargs):
        await asyncio.Event().wait()

    with monkeypatch.context() as patch:
        patch.setattr(asyncio, "to_thread", pool_still_full)
        held = client.post("/check", json={"skill": "demo", "token": "1:abc"})
    assert held.status_code == 503 and "cause" not in held.json() and "1:abc" not in held.text
    assert module["CALLS"] == []
    real = module["check"]

    def silent(token, api_base=None, *, timeout=8.0):
        time.sleep(1.0)  # past the watchdog: the service never answers in time
        return real(token, api_base, timeout=timeout)

    monkeypatch.setitem(module, "check", silent)
    answer = client.post("/check", json={"skill": "demo", "token": "1:abc"})
    assert answer.status_code == 503 and "cause" not in answer.json() and "1:abc" not in answer.text
    monkeypatch.setitem(module, "check", real)
    own = client.post("/check", json={"skill": "demo", "token": "3:down"})
    assert own.status_code == 200 and own.json() == {"ok": False, "cause": "unreachable"}


def test_a_declared_reader_names_the_server_the_check_asks_and_a_failing_one_asks_nobody(skills, tmp_path):
    """``pairing.api_base`` is read like ``identity``: given the skill's state directory (read, never made), its answer
    is the check's second argument. Without it the check is called as before."""
    from ouroboros.skill_loader import skill_state_dir_path

    drive = tmp_path / "data"
    client = _client(Route("/check", endpoint=cards.api_connection_identity, methods=["POST"]), drive_root=drive)
    assert client.post("/check", json={"skill": "demo", "token": "1:abc"}).json()["ok"] is True
    module = cards._declared_function(cards.declared_card("demo")).__globals__
    assert (module["CALLS"], module["BASES"]) == ([(None, 8.0)], []), "no reader declared: the function's own default"
    _skill(skills, CARD.replace('identity: "IDENTITY",', 'identity: "IDENTITY", api_base: "lib/ident.py:base",'))
    module = cards._declared_function(cards.declared_card("demo")).__globals__
    module["CALLS"].clear()
    assert client.post("/check", json={"skill": "demo", "token": "1:abc"}).json() == {"ok": True, "username": "demo_bot"}
    state_dir = skill_state_dir_path(drive, "demo")
    assert module["BASES"] == [str(state_dir)] and module["CALLS"] == [("http://127.0.0.1:8081", 8.0)]
    assert not state_dir.exists()
    assert "ident.py" not in str(cards.starter_connection("demo")), "the step never sees a declared function"
    module["FAIL"].append(True)
    failed = client.post("/check", json={"skill": "demo", "token": "1:abc"})
    assert failed.status_code == 500 and "1:abc" not in failed.text
    assert module["CALLS"] == [("http://127.0.0.1:8081", 8.0)], "a reader that fails sends the token nowhere"


def test_finish_saves_the_token_alone_and_refuses_anything_else(skills):
    body = {"connections": _entry(fields={"botToken": " 1:abc "}, options={"DEMO_NOTIFY": "off"})}
    assert cards.completion_settings(body) == {"DEMO_TOKEN": "1:abc"}, "the code and the options stay out of Settings"
    assert skill_starter.onboarding_skill_choices(body, {}) == {"DEMO_TOKEN": "1:abc"}
    assert cards.completion_settings({}) == {} and cards.completion_settings({"connections": {}}) == {}
    # A card whose QR was never drawn sends its token alone: saved, with no code and no options.
    alone = {"demo": {"fields": {"botToken": "1:abc"}}}
    assert cards.completion_settings({"connections": alone}) == {"DEMO_TOKEN": "1:abc"}
    assert cards.parse_connections(alone)[0][1:] == ("1:abc", "", {})
    assert cards.parse_connections({"demo": {"fields": {"botToken": "1:abc"}, "options": {}}})[0][2] == ""
    for bad in ({"nope": _entry()["demo"]},
                _entry(fields={}),
                _entry(fields={"botToken": "1:a", "pairingCode": CODE}),
                _entry(fields={"botToken": "1 a"}),
                _entry(code="short_code"),  # not the shape a skill mints
                _entry(code=CODE + "!"),
                {"demo": {"fields": {"botToken": "1:a"}, "options": {"DEMO_NOTIFY": "on"}}},  # options without their code
                _entry(code=None),
                _entry(options={"DEMO_NOTIFY": "yes"}),
                _entry(options={"OTHER": "on"}),
                ["demo"]):
        with pytest.raises(ValueError) as refused:
            cards.completion_settings({"connections": bad})
        assert CODE not in str(refused.value) and "1:a" not in str(refused.value)


def test_the_telegram_mini_app_cannot_arm_a_code_and_a_saved_completion_records_the_consent(skills, tmp_path, monkeypatch):
    reached, settled = [], []
    answer = {"status": 200, "body": {"ok": True, "status": "saved"}}

    async def completion(request):
        reached.append(await request.json())
        return JSONResponse(answer["body"], status_code=answer["status"])

    monkeypatch.setattr(cards, "settle_later", lambda drive_root, repo_dir=None: settled.append(drive_root))
    drive = tmp_path / "data"
    client = _client(Route("/complete", endpoint=cards.guard_completion(completion), methods=["POST"]), drive_root=drive)
    connections = {"connections": _entry()}
    refused = client.post("/complete", json=connections, headers={cards.MINIAPP_HEADER: "1"})
    assert refused.status_code == 403 and refused.json()["code"] == "connection_owner_only" and reached == []
    assert client.post("/complete", json={"OUROBOROS_MODEL": "x"}, headers={cards.MINIAPP_HEADER: "1"}).status_code == 200
    assert "connections" not in skill_starter.read_marker(drive) and settled == []
    # A completion that saved nothing records nothing; one that saved records the owner's consent and settles it.
    answer.update(status=400, body={"ok": False, "saved": False, "error": "no Main model"})
    assert client.post("/complete", json=connections).status_code == 400
    assert not skill_starter.read_marker(drive).get("connections") and settled == []  # noted first, then withdrawn
    answer.update(status=200, body={"ok": True, "status": "saved"})
    assert client.post("/complete", json=connections).status_code == 200, "the app and browsers pass"
    record = skill_starter.read_marker(drive)["connections"][0]
    assert (record["token_key"], record["code"], record["options"]) == ("DEMO_TOKEN", CODE, {"DEMO_NOTIFY": "on"})
    assert settled == [drive] and len(reached) == 3 and reached[-1] == connections


def test_after_finish_the_code_is_posted_once_the_skill_serves(skills, tmp_path, monkeypatch):
    drive = tmp_path / "data"
    assert len(cards.record_consent(drive, _entry())) == 1
    installed, posts = [False], []
    monkeypatch.setattr(cards, "_installation", lambda *_: _stands() if installed[0] else ("wait", {}))

    def grant(*_a, **_k):
        raise AssertionError("no payload on disk here: nothing for the consent to turn on")

    monkeypatch.setattr("ouroboros.skill_lifecycle_actions.run_skill_action", grant)
    answers = iter([(409, {}), (200, {"ok": True, "owner_ignored": False}), (200, {"ok": True})])

    def post(path, body, chosen):
        assert chosen == CHOSEN, "each post is sent to the installation the card was bound to"
        posts.append((path, dict(body)))
        return next(answers)

    record = cards.settle(drive, post=post)[0]
    assert (record["post"], posts, "grant" in record) == ("pending", [], False), "not installed yet"
    installed[0] = True  # installed, not serving yet: still loading, or a skill the owner has still to allow
    record = cards.settle(drive, post=post)[0]
    assert (record["post"], record["code"]) == ("waiting", CODE), "no timer, no retry: the next event posts"
    assert record["installation"] == CHOSEN["installation"], "the choice is saved before any effect"
    record = cards.settle(drive, post=post)[0]  # the extension's load
    assert posts == [("/api/extensions/demo/settings/save", {"DEMO_CODE": CODE, "DEMO_NOTIFY": "on"})] * 2, \
        "one body for the route, posted once it serves"
    assert (record["post"], "code" in record) == ("posted", False)
    assert "code" not in skill_starter.read_marker(drive)["connections"][0], "the code leaves the host's record"
    cards.settle(drive, post=post)
    assert len(posts) == 2, "settled cards are not settled again"


def test_where_reviewed_skills_are_granted_on_their_own_the_consent_turns_on_a_skill_its_install_never_granted(
        skills, tmp_path, monkeypatch):
    """A payload already on disk (a Reset keeps them) is installed but was never granted. Where the install grants
    reviewed skills on its own, the consent given at Finish grants what the skill asks through the lifecycle and turns
    it on, and the grant exists; where it does not, the card grants nothing; a skill granted and on is left alone."""
    import shutil

    from ouroboros import config, skill_lifecycle_actions
    from ouroboros.skill_loader import SkillReviewState, find_skill, load_enabled, load_skill_grants, save_review_state

    drive = tmp_path / "data"
    shutil.copytree(skills / "demo", drive / "skills" / "external" / "demo")  # first, a namesake a person added
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(tmp_path / "empty"))
    read = config.load_settings  # Finish saved the token: Settings now hold it, which is what makes it grantable
    monkeypatch.setattr(config, "load_settings", lambda *a, **k: {**read(*a, **k), "DEMO_TOKEN": "1:abc"})
    automatic = [False]
    monkeypatch.setattr(config, "get_auto_grant_enabled", lambda: automatic[0])
    save_review_state(drive, "demo", SkillReviewState(status="clean", content_hash=find_skill(drive, "demo").content_hash))
    calls, real = [], skill_lifecycle_actions.run_skill_action
    monkeypatch.setattr(skill_lifecycle_actions, "run_skill_action", lambda *a, **k: calls.append(k) or real(*a, **k))

    def post(path, body, chosen):  # the route does not serve here: the post waits for the next event
        return 409, {}

    cards.record_consent(drive, _entry())
    assert cards.settle(drive, post=post)[0]["post"] == "pending", "a namesake outside the built-in bucket gets nothing"
    (drive / "skills" / "native").mkdir()
    shutil.move(str(drive / "skills" / "external" / "demo"), str(drive / "skills" / "native" / "demo"))
    from ouroboros.skill_install_record import write_install_record

    write_install_record(drive, "demo", {"source": {"id": "builtin", "kind": "builtin", "name": "Built in"},
                                         "entry": "demo", "release": {"digest": cards._bundled_release(
                                             cards.declared_card("demo"))}, "basis": "review", "official": True,
                                         "installed_by": "owner", "turn_on_when_ready": False})
    record = cards.settle(drive, post=post)[0]
    assert (calls, "grant" in record, record["post"]) == ([], False, "waiting"), "the owner allows it in Extensions"
    assert load_skill_grants(drive, "demo")["granted_keys"] == [] and load_enabled(drive, "demo") is False
    # W4-6: on when the card queued its job, off by the time the job runs in the lane: the job reads it again.
    flips = iter([True])
    monkeypatch.setattr(config, "get_auto_grant_enabled", lambda: next(flips, False))
    record = cards.settle(drive, post=post)[0]
    assert len(calls) == 1 and calls[0]["_while_auto_grant"] is True
    assert ("grant" in record, record["post"]) == (False, "waiting")
    assert load_skill_grants(drive, "demo")["granted_keys"] == [] and load_enabled(drive, "demo") is False
    calls.clear()
    monkeypatch.setattr(config, "get_auto_grant_enabled", lambda: automatic[0])
    automatic[0] = True
    record = cards.settle(drive, post=post)[0]
    assert record["grant"] == "granted", record
    assert load_skill_grants(drive, "demo")["granted_keys"] == ["DEMO_TOKEN"] and load_enabled(drive, "demo") is True
    assert (calls[0]["items"], calls[0]["_enable_after_grant"], calls[0]["_owner_actor"]) == (["DEMO_TOKEN"], True, "owner_ui")
    bound = calls[0]["_expected_installation"]  # checked again inside the lifecycle job that grants
    assert bound["installation"] == record["installation"] and bound["release"] == record["release"]
    cards.settle(drive, post=post)
    assert len(calls) == 1, "granted and on: the next event grants nothing again"


def test_a_card_that_sent_its_token_alone_records_no_code_and_posts_nothing(skills, tmp_path, monkeypatch):
    drive = tmp_path / "data"
    monkeypatch.setattr(cards, "_installation", _stands)
    record = cards.record_consent(drive, {"demo": {"fields": {"botToken": "1:abc"}}})[0]
    assert "code" not in record and record["options"] == {} and record["post"] == "pending"
    posts = []
    settled = cards.settle(drive, post=lambda path, body, chosen: (posts.append(path), (200, {}))[1])[0]
    assert (settled["post"], posts) == ("none", []), "no code was armed: the skill's own first-writer rule applies"
    cards.record_consent(drive, _entry())  # with its drawn QR the code goes out as before
    assert cards.settle(drive, post=lambda path, body, chosen: (posts.append(path), (200, {}))[1])[0]["post"] == "posted"
    assert posts == ["/api/extensions/demo/settings/save"]


def test_failures_are_recorded_never_raised_and_a_refused_post_drops_the_code(skills, tmp_path, monkeypatch):
    drive = tmp_path / "data"
    monkeypatch.setattr(cards, "_installation", _stands)
    cards.record_consent(drive, _entry())
    refused = cards.settle(drive, post=lambda path, body, chosen: (400, {}))[0]
    assert refused["post"] == "failed: the route answered 400" and "code" not in refused
    # W5-3: a refused post never handed the code to the skill: the link the wizard showed stays the one it binds.
    awaited = hashlib.sha256(CODE.encode("utf-8")).hexdigest()
    assert refused["pairing_digest"] == awaited and cards.awaited_code_digest(drive, "demo") == awaited
    # A 200 that says the route left the owner's values unchanged saved nothing of them: never a success.
    cards.record_consent(drive, _entry())
    ignored = cards.settle(drive, post=lambda path, body, chosen: (200, {"ok": True, "owner_ignored": True}))[0]
    assert ignored["post"].startswith("failed:") and "owner_ignored" in ignored["post"] and "code" not in ignored
    cards.record_consent(drive, _entry())
    waiting = cards.settle(drive, post=lambda path, body, chosen: (409, {}))[0]
    assert waiting["post"] == "waiting" and waiting["code"] == CODE, "a route not serving yet is tried again at the next run"

    def boom(*_a, **_k):
        raise RuntimeError("route down")

    assert cards.settle(drive, post=boom) == []  # logged by type, never raised


def test_a_skill_finishing_its_load_in_the_server_settles_the_cards_waiting_for_it(tmp_path, monkeypatch):
    """The extension's load is one of the events a waiting card posts on (no timer): only a load in the server
    process, where the route lives; a failed load or a worker's reconcile settles nothing."""
    from ouroboros import extension_loader

    calls = []
    monkeypatch.setattr(cards, "settle_later", lambda drive_root, repo_dir=None: calls.append(drive_root))
    monkeypatch.setattr(extension_loader, "_announce_extension_state_change", lambda *a, **k: "")
    monkeypatch.setattr("ouroboros.extension_health.record_health_for_runtime_state", lambda *a, **k: None)
    for server, reason, expected in ((True, "loaded", [tmp_path]), (True, "load_error", []), (False, "loaded", [])):
        calls.clear()
        monkeypatch.setattr(extension_loader, "is_server_process", lambda server=server: server)
        extension_loader._finalize_extension_reconcile({"skill": "demo"}, tmp_path, None, reason=reason)
        assert calls == expected, (server, reason)


def test_the_consent_is_noted_before_the_write_and_withdrawn_when_the_write_did_not_land(skills, tmp_path, monkeypatch):
    """A skill started by the write that saves its token already sees the link it waits for; an unsaved completion
    leaves the marker as it was (none where there was none)."""
    import hashlib

    seen, answer = [], {"status": 200, "body": {"ok": True, "status": "saved"}}
    drive = tmp_path / "data"

    async def completion(request):
        seen.append(cards.awaited_code_digest(drive, "demo"))  # what the skill reads while this write runs
        return JSONResponse(answer["body"], status_code=answer["status"])

    monkeypatch.setattr(cards, "settle_later", lambda drive_root, repo_dir=None: None)
    monkeypatch.setattr(cards, "_installation", _stands)  # the skill asking is the consent's own installation
    client = _client(Route("/complete", endpoint=cards.guard_completion(completion), methods=["POST"]), drive_root=drive)
    skill_starter.write_marker(drive, state="running", requested=["demo"])  # a starter run already writes here
    answer.update(status=400, body={"ok": False, "saved": False})
    assert client.post("/complete", json={"connections": _entry()}).status_code == 400
    marker = skill_starter.read_marker(drive)
    assert seen == [hashlib.sha256(CODE.encode()).hexdigest()] and marker["connections"] == []
    assert (marker["state"], marker["requested"]) == ("running", ["demo"]), "only this completion's consent leaves"
    # An outcome nobody knows yet (a write still finishing: saved null) keeps the consent the shown QR stands for.
    answer.update(status=503, body={"ok": False, "saved": None, "code": "settings_save_timeout"})
    assert client.post("/complete", json={"connections": _entry()}).status_code == 503
    assert cards.awaited_code_digest(drive, "demo") == seen[0]
    answer.update(status=200, body={"ok": True, "status": "saved"})
    assert client.post("/complete", json={"connections": _entry()}).status_code == 200
    assert cards.awaited_code_digest(drive, "demo") == seen[0] and cards.awaited_code_digest(drive, "other") is None


@pytest.mark.parametrize("receipt, expected", [("chosen", True), ("another", False), (None, False)])
def test_only_committed_reset_card_receipts_promote_the_draft(receipt, expected):
    records = [{"skill": "demo"}]
    marker = {"reset_id": "reset", "pending_connections": {"receipt": "chosen", "records": records}}
    selection = {"reset_id": "reset", "ids": ["builtin/demo"] if receipt else []}
    if receipt:
        selection["connection_receipt"] = receipt
    update = cards.committed_reset_cards(marker, selection)
    assert update == ({"connections": records, "pending_connections": None}
                      if expected else {"pending_connections": None})


def test_card_requires_its_selected_builtin(tmp_path, monkeypatch):
    monkeypatch.setattr("ouroboros.skill_sources.load_sources", lambda _: [{"kind": "builtin", "id": "bundle"}])
    card = {"demo": {}}
    assert not cards.selected_reset_cards(tmp_path, card, [], {})
    assert cards.selected_reset_cards(tmp_path, card, ["bundle/demo"], {})


@pytest.mark.parametrize("selected", [False, True], ids=["first-empty-choice", "selected-card"])
def test_first_reset_finish_saves_its_choice(onboarding, skills, monkeypatch, selected):  # noqa: F811 - pytest fixture imported above
    from ouroboros.gateway import onboarding as routes
    from tests._shared import _finish_reset

    drive = onboarding.settings_path.parent
    reset_id = _finish_reset(drive)
    monkeypatch.setattr(cards, "settle_later", lambda *_: None)
    monkeypatch.setattr(skill_starter, "schedule_starter", lambda *a, **kw: None)
    ids = ["builtin/demo"] if selected else []
    draft = {**WIZARD_PAYLOAD, "starter_skills": ids}
    if selected:
        draft["connections"] = _entry()
    route = Route("/finish", endpoint=cards.guard_completion(routes.api_onboarding_complete), methods=["POST"])
    with _client(route, drive_root=drive) as client:
        response = client.post("/finish", json=draft)
    assert response.status_code == 200, response.text
    selection = json.loads(onboarding.saved()[skill_starter.RESET_SELECTION_SETTING])
    assert selection["reset_id"] == reset_id and selection["ids"] == ids
    recorded = skill_starter.read_marker(drive).get("connections") or []
    assert [(card["skill"], card["reset_id"]) for card in recorded] == ([("demo", reset_id)] if selected else [])


def test_reset_card_waits_for_its_own_builtin_landing(skills, tmp_path, monkeypatch):
    from ouroboros import skill_install_record

    reset_id = "fixture-reset"
    skill_starter.write_marker(tmp_path, reset_id=reset_id)
    chosen = {"reset_id": reset_id, "ids": ["builtin/demo"], "connection_receipt": "winning-finish"}
    cards.record_consent(tmp_path, _entry(), selection=chosen)
    assert cards.awaited_code_digest(tmp_path, "demo") is None
    staged = skill_starter.read_marker(tmp_path)
    other = {**chosen, "connection_receipt": "other-finish"}
    assert "connections" not in cards.committed_reset_cards(staged, other)
    skill_starter.update_marker(tmp_path, lambda marker: cards.committed_reset_cards(marker, chosen))
    landing, turned, posted = {}, [], []
    release = cards._bundled_release(cards.declared_card("demo"))
    assert release and skill_starter.read_marker(tmp_path)["connections"][0]["release"] == release
    monkeypatch.setattr(skill_install_record, "read_install_record", lambda *_: landing)
    folder = tmp_path / "skills" / "native" / "demo"
    monkeypatch.setattr(cards, "_installed_copy", lambda *_: SimpleNamespace(content_hash=release, skill_dir=folder))
    monkeypatch.setattr("ouroboros.skill_grant_follow.allow_installation", lambda *_: "fixture-installation")
    monkeypatch.setattr(cards, "_turn_on", lambda _root, name, since, chosen: turned.append((name, since, chosen)) or "")
    def post(route, body, chosen):
        posted.append((route, chosen))
        return 200, {"ok": True}
    for source, ident in [("builtin", ""), ("builtin", "old"), ("hub", reset_id)]:
        landing.update(source={"kind": source}, starter_reset_id=ident, release={"digest": release})
        assert cards.settle(tmp_path, post=post)[0]["post"] == "pending"
        assert not turned and not posted
    landing.update(source={"kind": "builtin"}, starter_reset_id=reset_id)
    settled = cards.settle(tmp_path, post=post)[0]
    chosen_installation = {"skill": "demo", "release": release, "installation": "fixture-installation",
                           "skill_dir": str(folder.resolve())}
    assert turned == [("demo", settled["at"], chosen_installation)] and posted[0][1] == chosen_installation
    assert len(posted) == 1 and settled["installation"] == "fixture-installation"
    assert "code" not in settled


def test_refused_reset_save_never_arms_its_prepared_card(onboarding, skills, monkeypatch):  # noqa: F811 - pytest fixture imported above
    from ouroboros.gateway import onboarding as routes
    from tests._shared import _finish_reset

    drive = onboarding.settings_path.parent
    _finish_reset(drive)
    draft = {**WIZARD_PAYLOAD, "starter_skills": ["builtin/demo"], "connections": _entry()}

    def refuse(_settings, *, precondition, **kwargs):
        assert not precondition()
        assert skill_starter.read_marker(drive)["pending_connections"]["receipt"]
        assert cards.awaited_code_digest(drive, "demo") is None
        raise routes.SettingsPreconditionFailed("Fixture refused the write")

    with monkeypatch.context() as patch:
        patch.setattr(routes, "_owner_write_settings", refuse)
        response = onboarding.client.post("/api/onboarding/complete", json=draft)
    assert response.status_code == 409 and response.json()["saved"] is False
    assert not skill_starter.read_marker(drive).get("pending_connections")
    assert cards.awaited_code_digest(drive, "demo") is None


def test_reset_recovers_card_after_committing_its_receipt(onboarding, skills, monkeypatch):  # noqa: F811 - pytest fixture imported above
    from tests._shared import _finish_reset

    drive = onboarding.settings_path.parent
    _finish_reset(drive)
    original = cards.committed_reset_cards

    def stopped(_marker, _selection):
        raise OSError("interrupted after settings were committed")

    monkeypatch.setattr(cards, "committed_reset_cards", stopped)
    draft = {**WIZARD_PAYLOAD, "starter_skills": ["builtin/demo"], "connections": _entry()}
    response = onboarding.client.post("/api/onboarding/complete", json=draft).json()
    assert response["saved"] and response["post_commit_failed"] == "connection card consent"
    assert cards.awaited_code_digest(drive, "demo") is None
    monkeypatch.setattr(cards, "committed_reset_cards", original)
    monkeypatch.setattr(skill_starter, "schedule_starter", lambda *a, **kw: None)
    assert skill_starter.after_onboarding(drive, None, reset_settings=onboarding.saved()) == "scheduled"
    # W5-1: from its first moment, before its own installation landed, the link the wizard showed is the one awaited.
    assert cards.awaited_code_digest(drive, "demo") == hashlib.sha256(CODE.encode("utf-8")).hexdigest()
    monkeypatch.setattr(cards, "_installation", lambda *_a: (_ for _ in ()).throw(OSError("unreadable")))
    assert cards.awaited_code_digest(drive, "demo"), "an unreadable installation never releases the link"
    assert not skill_starter.read_marker(drive).get("pending_connections")


def test_late_card_result_cannot_replace_the_next_reset(skills, tmp_path):
    skill_starter.write_marker(tmp_path, reset_id="next", state="fresh")
    before = skill_starter.read_marker(tmp_path)
    old = {"skill": "demo", "at": "t", "reset_id": "previous", "post": "pending"}
    assert not cards._replace_card(tmp_path, old, {**old, "post": "posted"})
    assert skill_starter.read_marker(tmp_path) == before


def test_a_code_is_awaited_only_until_its_post_lands_or_is_refused(skills, tmp_path, monkeypatch):
    drive = tmp_path / "data"
    assert cards.awaited_code_digest(drive, "demo") is None  # no marker
    cards.record_consent(drive, {"demo": {"fields": {"botToken": "1:abc"}}})
    assert cards.awaited_code_digest(drive, "demo") is None  # a card that sent its token alone armed no link
    cards.record_consent(drive, _entry())
    assert cards.awaited_code_digest(drive, "demo") is not None  # W5-1: awaited before its installation landed
    monkeypatch.setattr(cards, "_installation", _stands)
    assert cards.awaited_code_digest(drive, "demo") is not None
    monkeypatch.setattr(cards, "_turn_on", lambda _drive, _name, _since, _chosen: "")
    cards.settle(drive, post=lambda path, body, chosen: (200, {"ok": True}))
    assert cards.awaited_code_digest(drive, "demo") is None  # posted: the skill holds it now


def test_an_owner_uninstall_retires_the_card_on_an_ordinary_profile_too(skills, tmp_path, monkeypatch):
    """W5-4: on a profile no Reset governs (a first run, or one upgraded from a build without Reset offers) the
    owner's uninstall retires the removed installation's card as well: a retired card's digest and a pending card's
    code leave the record, so a later reinstall neither waits for a discarded link nor posts the old setup's code.
    A card of another skill is untouched. Inert: direct calls on the marker, nothing is sent."""
    drive = tmp_path / "data"
    awaited = hashlib.sha256(CODE.encode("utf-8")).hexdigest()
    retired = {"skill": "demo", "at": "t", "reset_id": None, "post": "failed: the route answered 400",
               "pairing_digest": awaited}
    other = {"skill": "other", "at": "t", "reset_id": None, "post": "pending", "code": CODE,
             "installation": "fixture-installation"}
    skill_starter.write_marker(drive, state="done", connections=[retired, other])
    assert not skill_starter.read_marker(drive).get("reset_id")
    assert cards.awaited_code_digest(drive, "demo") == awaited
    skill_starter.after_owner_uninstall(drive, "demo", {"source": {"kind": "builtin"}})
    connections = skill_starter.read_marker(drive)["connections"]
    assert "pairing_digest" not in connections[0] and connections[1] == other
    assert cards.awaited_code_digest(drive, "demo") is None

    pending = {"skill": "demo", "at": "t", "reset_id": None, "post": "pending", "code": CODE,
               "options": {"DEMO_NOTIFY": "on"}}
    skill_starter.update_marker(drive, lambda m: {"connections": [pending]})
    assert cards.awaited_code_digest(drive, "demo") == awaited
    skill_starter.after_owner_uninstall(drive, "demo", {"source": {"kind": "builtin"}})
    card = skill_starter.read_marker(drive)["connections"][0]
    assert card["post"] == "failed: the owner uninstalled the skill" and "code" not in card
    assert cards.awaited_code_digest(drive, "demo") is None
    assert skill_starter.read_marker(drive)["state"] == "done" and not skill_starter.read_marker(drive).get("withdrawn")


def test_the_shipped_telegram_card_reaches_the_step_and_its_check_asks_nothing_for_a_non_token(monkeypatch):
    monkeypatch.setattr("ouroboros.config.get_auto_grant_enabled", lambda: True)
    monkeypatch.setattr("ouroboros.skill_builtin.bundled_skills_dir",
                        lambda: pathlib.Path(__file__).resolve().parents[1] / "skills")  # this checkout's own bytes
    card = cards.declared_card("telegram")
    assert card is not None and card["token_key"] == "TELEGRAM_BOT_TOKEN"
    assert cards.card_keys("telegram") == ("TELEGRAM_BOT_TOKEN", "TELEGRAM_PAIRING_CODE")
    seen = cards.starter_connection("telegram")
    assert seen["pairing"]["link"] == "https://t.me/{username}?start={code}"
    assert [option["key"] for option in seen["options"]] == ["TELEGRAM_NOTIFY_TASKS"]
    assert cards._declared_function(card)("not a token") == {"ok": False, "cause": "refused"}


def test_a_consent_acts_only_on_the_release_and_installation_it_named(skills, tmp_path, monkeypatch):
    """W3-4, W3-7: before every grant and post the card reads its installation again; another release, or a starter
    item that ended skipped or failed, retires the card and drops its code without any effect. W5-1, W5-3: the link
    the wizard showed stays the one the skill binds throughout (the code's digest, kept on the retired card)."""
    from ouroboros import skill_install_record

    reset_id = "fixture-reset"
    skill_starter.write_marker(tmp_path, reset_id=reset_id)
    chosen = {"reset_id": reset_id, "ids": ["builtin/demo"], "connection_receipt": "winning-finish"}
    cards.record_consent(tmp_path, _entry(), selection=chosen)
    skill_starter.update_marker(tmp_path, lambda marker: cards.committed_reset_cards(marker, chosen))
    release = skill_starter.read_marker(tmp_path)["connections"][0]["release"]
    landing = {"source": {"kind": "builtin"}, "starter_reset_id": reset_id, "release": {"digest": release}}
    copy = SimpleNamespace(content_hash=release, skill_dir=tmp_path / "skills" / "native" / "demo")
    monkeypatch.setattr(skill_install_record, "read_install_record", lambda *_: landing)
    monkeypatch.setattr(cards, "_installed_copy", lambda *_: copy)
    monkeypatch.setattr("ouroboros.skill_grant_follow.allow_installation", lambda *_: "fixture-installation")
    effects = []
    monkeypatch.setattr(cards, "_turn_on", lambda *_a: effects.append("turn_on") or "")
    awaited = hashlib.sha256(CODE.encode("utf-8")).hexdigest()
    assert cards.awaited_code_digest(tmp_path, "demo") == awaited  # the consent's own installation
    copy.content_hash = "e" * 64  # the bytes in the folder are another release now
    assert cards.awaited_code_digest(tmp_path, "demo") == awaited
    settled = cards.settle(tmp_path, post=lambda *_a: effects.append("post") or (200, {}))[0]
    assert settled["post"].startswith("failed: the installed copy") and "code" not in settled and not effects
    assert settled["pairing_digest"] == awaited and cards.awaited_code_digest(tmp_path, "demo") == awaited

    cards.record_consent(tmp_path, _entry(), selection={**chosen, "connection_receipt": "second"})
    skill_starter.update_marker(tmp_path, lambda marker: {
        **cards.committed_reset_cards(marker, {**chosen, "connection_receipt": "second"}),
        "results": {"builtin/demo": {"status": "skipped", "code": "name_taken"}}})
    copy.content_hash = release
    assert cards.awaited_code_digest(tmp_path, "demo") == awaited
    settled = cards.settle(tmp_path, post=lambda *_a: effects.append("post") or (200, {}))[0]
    assert settled["post"] == "failed: the skill was not installed (name_taken)" and "code" not in settled
    assert not effects and settled["pairing_digest"] == awaited
    assert cards.awaited_code_digest(tmp_path, "demo") == awaited


def test_a_card_without_its_release_or_bound_to_another_installation_is_retired_without_effects(
        skills, tmp_path, monkeypatch):
    """W3-4: a settle binds the card to its installation before any effect; another installation of the same release
    there later (a reinstall, another folder) retires the card, and a consent that recorded no release names none,
    never today's install. Neither gets a grant or a post and the code leaves the record; every retired card keeps its
    code's digest (W4-9, W5-3), so the link it showed stays the one the skill binds."""
    from ouroboros import skill_install_record

    reset_id, token, effects = "fixture-reset", ["fixture-installation"], []
    skill_starter.write_marker(tmp_path, reset_id=reset_id)
    first = {"reset_id": reset_id, "ids": ["builtin/demo"], "connection_receipt": "first"}
    cards.record_consent(tmp_path, _entry(), selection=first)
    skill_starter.update_marker(tmp_path, lambda marker: cards.committed_reset_cards(marker, first))
    release = skill_starter.read_marker(tmp_path)["connections"][0]["release"]
    landing = {"source": {"kind": "builtin"}, "starter_reset_id": reset_id, "release": {"digest": release}}
    copy = SimpleNamespace(content_hash=release, skill_dir=tmp_path / "skills" / "native" / "demo")
    monkeypatch.setattr(skill_install_record, "read_install_record", lambda *_: landing)
    monkeypatch.setattr(cards, "_installed_copy", lambda *_: copy)
    monkeypatch.setattr("ouroboros.skill_grant_follow.allow_installation", lambda *_: token[0])
    monkeypatch.setattr(cards, "_turn_on", lambda *_a: effects.append("turn_on") or "")

    def post(*_a):
        effects.append("post")
        return 409, {}  # not serving yet: the card stays bound and waiting

    settled = cards.settle(tmp_path, post=post)[0]
    assert (settled["post"], settled["installation"], settled["code"]) == ("waiting", "fixture-installation", CODE)
    effects.clear()
    token[0] = "another-installation"
    awaited = hashlib.sha256(CODE.encode("utf-8")).hexdigest()
    assert cards.awaited_code_digest(tmp_path, "demo") == awaited
    settled = cards.settle(tmp_path, post=post)[0]
    assert settled["post"] == "failed: the installation the owner connected was replaced"
    assert "code" not in settled and effects == [] and settled["pairing_digest"] == awaited

    token[0] = "fixture-installation"
    second = {**first, "connection_receipt": "second"}
    cards.record_consent(tmp_path, _entry(), selection=second)
    skill_starter.update_marker(tmp_path, lambda marker: cards.committed_reset_cards(marker, second))
    skill_starter.update_marker(tmp_path, lambda marker: {"connections": [
        {key: value for key, value in record.items() if key != "release"} for record in marker["connections"]]})
    # W4-9: a card the previous version wrote (no release) still holds the pairing it showed: the skill keeps waiting
    # for the owner's own link, never the first private chat, before and after the card is retired.
    assert cards.awaited_code_digest(tmp_path, "demo") == awaited
    settled = cards.settle(tmp_path, post=post)[0]
    assert settled["post"] == "failed: the release the owner connected was not recorded"
    assert "code" not in settled and "installation" not in settled and effects == []
    assert settled["pairing_digest"] == awaited and cards.awaited_code_digest(tmp_path, "demo") == awaited
    pairing = _telegram_pairing()
    assert pairing.unbound_private("/start someone-else", {awaited}) == "wait"
    assert pairing.unbound_private(f"/start {CODE}", {awaited}) == "bind"


def test_the_loopback_post_reaches_only_the_chosen_installations_publication(monkeypatch):
    """W3-4: the post is sent only while the skill's live publication was loaded from the chosen installation's folder
    at its release, and names that publication's generation, which the dispatcher matches against the route it calls
    (a stand-in transport: nothing leaves the test)."""
    from ouroboros import extension_registry_state as registry

    live = {"generation": "gen-1", "content_hash": CHOSEN["release"], "skill_dir": CHOSEN["skill_dir"],
            "installation": CHOSEN["installation"]}
    monkeypatch.setattr(registry, "live_publication", lambda name: dict(live) if live and name == "demo" else None)
    monkeypatch.setattr(cards, "_resolved", lambda path: path)
    monkeypatch.setattr(cards, "_server_port", lambda: 1)
    sent = []

    class Answer:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def read(self, _limit):
            return b'{"ok": true}'

    monkeypatch.setattr(cards.urllib.request, "urlopen", lambda request, timeout: sent.append(request) or Answer())
    path, body = "/api/extensions/demo/settings/save", {"DEMO_CODE": CODE}
    assert cards._loopback_post(path, body, dict(CHOSEN)) == (200, {"ok": True})
    headers = {key.lower(): value for key, value in sent[0].header_items()}
    assert headers[registry.EXPECTED_GENERATION_HEADER.lower()] == "gen-1"
    # W4-10: the same folder and release loaded by another installation (a reinstall) is not the chosen publication.
    for field, other in [("content_hash", "e" * 64), ("skill_dir", "/fixture/elsewhere"),
                         ("installation", "another-installation"), ("installation", "")]:
        live.update({field: other})
        assert cards._loopback_post(path, body, dict(CHOSEN)) == (0, {}), field
        live.update(content_hash=CHOSEN["release"], skill_dir=CHOSEN["skill_dir"], installation=CHOSEN["installation"])
    live.clear()
    assert cards._loopback_post(path, body, dict(CHOSEN)) == (0, {})
    assert len(sent) == 1, "nothing is sent to another publication"
    assert registry.publication_matches({"extension_generation": "gen-1"}, None), "an ordinary request"
    assert registry.publication_matches({"extension_generation": "gen-1"}, "gen-1")
    assert not registry.publication_matches({"extension_generation": "gen-2"}, "gen-1")
    assert not registry.publication_matches({}, "")


def test_a_generation_bound_request_is_served_only_by_the_route_live_at_the_last_read(monkeypatch):
    """W5-12, a direct contract on toy objects (no server, no handler, nothing sent): the dispatcher's last check reads
    the live route again; a request naming no generation always passes, one naming a generation passes only while
    the route live at that mount carries it, and an absent route or an empty name refuses."""
    from ouroboros import extension_registry_state as registry
    from ouroboros.gateway import extensions

    live = {"/api/extensions/demo/settings/save": {"extension_generation": "gen-1"}}
    monkeypatch.setattr(extensions, "list_routes", lambda: {key: dict(value) for key, value in live.items()})
    mount, header = "/api/extensions/demo/settings/save", registry.EXPECTED_GENERATION_HEADER

    def request(**headers):
        return SimpleNamespace(headers=headers)

    assert extensions._names_live_publication(request(), mount)
    assert extensions._names_live_publication(request(**{header: "gen-1"}), mount)
    assert not extensions._names_live_publication(request(**{header: ""}), mount)
    live[mount] = {"extension_generation": "gen-2"}
    assert not extensions._names_live_publication(request(**{header: "gen-1"}), mount)
    live.clear()
    assert not extensions._names_live_publication(request(**{header: "gen-1"}), mount)
    assert extensions._names_live_publication(request(), mount)


def test_a_handler_of_a_retired_publication_never_writes_its_successors_settings(tmp_path, monkeypatch):
    """W5-12 r3, a direct contract on toy publications and an inert store (no server, no Telegram, nothing sent): a
    write bound to a publication lands only while that publication is still its skill's live one, checked and written
    inside the registry lock every publication and unload mutates under. A reinstall publishing a successor between a
    handler's admission and its write refuses the old handler's write; the successor's own write works."""
    from ouroboros.extension_loader import PluginAPIImpl, _PluginAPIConfig, unload_extension
    from ouroboros.extension_plugin_api import StalePublicationError, commit_while_published
    from skills.telegram.scripts.telegram_settings import TelegramSettingsError, merge_settings_if
    from tests._shared import clean_extension_runtime_state

    monkeypatch.delenv("OUROBOROS_EXTENSION_PROCESS_CHILD", raising=False)
    state = tmp_path / "state"

    def publication():
        api = PluginAPIImpl(_PluginAPIConfig(skill_name="demo", permissions=[], env_allowlist=[], state_dir=state,
                                             settings_reader=lambda: {}))
        api._publish_registrations()
        return api

    clean_extension_runtime_state()
    try:
        old = publication()
        writes = []
        commit_while_published(old, lambda: writes.append("old"))
        assert writes == ["old"], "a live publication writes"

        new = publication()  # the reinstall publishes a successor while the old handler still runs
        with pytest.raises(StalePublicationError):
            commit_while_published(old, lambda: writes.append("stale"))
        assert writes == ["old"], "the retired publication's write callback is never called"
        commit_while_published(new, lambda: writes.append("new"))
        assert writes == ["old", "new"]

        settings = state / "settings.json"
        merge_settings_if(state, lambda _current: {"owner_chat_id": 7}, new)
        before = settings.read_bytes()
        with pytest.raises(TelegramSettingsError):
            merge_settings_if(state, lambda _current: {"owner_chat_id": 99}, old)
        assert settings.read_bytes() == before, "nothing of the old handler lands in the successor's settings"
        assert not [p for p in state.iterdir() if ".tmp-" in p.name], "no stray temporary file"

        unload_extension("demo")
        with pytest.raises(StalePublicationError):
            commit_while_published(new, lambda: writes.append("unloaded"))
        assert writes == ["old", "new"]
    finally:
        clean_extension_runtime_state()


def test_a_reset_whose_offer_marker_is_lost_never_takes_the_ordinary_card_branch(onboarding, skills, monkeypatch):  # noqa: F811 - pytest fixture imported above
    """W3-13: the durable Reset receipt (or a committed Reset choice) still governs a late Finish after the offer
    marker is gone: no ordinary consent is recorded, and the completion refuses the card."""
    from tests._shared import _finish_reset

    drive = onboarding.settings_path.parent
    _finish_reset(drive)
    skill_starter.marker_path(drive).unlink(missing_ok=True)
    assert skill_starter.reset_governs(drive) and not skill_starter.reset_governs(drive.parent / "untouched")
    monkeypatch.setattr(cards, "settle_later", lambda *_a, **_k: pytest.fail("no ordinary consent to settle"))
    draft = {**WIZARD_PAYLOAD, "starter_skills": ["builtin/demo"], "connections": _entry()}
    response = onboarding.client.post("/api/onboarding/complete", json=draft)
    assert response.status_code == 409 and response.json()["code"] == "onboarding_state_changed"
    assert not skill_starter.read_marker(drive).get("connections")


def test_an_explicit_choice_after_the_headless_claim_is_refused_and_a_refreshed_wizard_finishes(
        onboarding, skills, monkeypatch):  # noqa: F811 - pytest fixture imported above
    """W4-4: the Skills step was shown while the offer was open, then the headless default claimed it. A Finish that
    carries the owner's ticks is refused in the writer's lock (nothing is saved), never completed with the ticks
    dropped; the refreshed wizard no longer offers the step, and its Finish without the field completes."""
    from tests._shared import _finish_reset

    drive = onboarding.settings_path.parent
    _finish_reset(drive)
    assert skill_starter.read_marker(drive)["state"] == "fresh"  # the step is offered
    skill_starter.update_marker(drive, lambda marker: {"state": "pending", "origin": "first_start", "requested": [],
                                                       "resolve_default": True, "reset_reselect": False, "results": {}})
    monkeypatch.setattr(skill_starter, "schedule_starter", lambda *_a, **_k: pytest.fail("the claimed list runs"))
    response = onboarding.client.post("/api/onboarding/complete",
                                      json={**WIZARD_PAYLOAD, "starter_skills": ["builtin/demo"]})
    assert response.status_code == 409 and response.json()["saved"] is False
    assert skill_starter.CLAIMED_REFUSAL in response.text
    assert "OUROBOROS_ONBOARDING_COMPLETED_AT" not in onboarding.saved()
    assert not skill_starter.starter_choice_open(drive, onboarding.saved())  # the refreshed wizard shows no step
    # W5-9: the same ticks sent again are refused again (never completed with them ignored), and the marker is not
    # written by the check; the reloaded wizard's form, without the step's field, completes.
    marker_before = skill_starter.marker_path(drive).read_bytes()
    response = onboarding.client.post("/api/onboarding/complete",
                                      json={**WIZARD_PAYLOAD, "starter_skills": ["builtin/demo"]})
    assert response.status_code == 409 and response.json()["saved"] is False
    assert "OUROBOROS_ONBOARDING_COMPLETED_AT" not in onboarding.saved()
    assert skill_starter.marker_path(drive).read_bytes() == marker_before
    response = onboarding.client.post("/api/onboarding/complete", json=dict(WIZARD_PAYLOAD))
    assert response.status_code == 200, response.text
    assert onboarding.saved().get("OUROBOROS_ONBOARDING_COMPLETED_AT")
    assert not onboarding.saved().get(skill_starter.RESET_SELECTION_SETTING)
    assert skill_starter.read_marker(drive)["origin"] == "first_start"
