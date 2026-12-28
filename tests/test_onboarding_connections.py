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
from tests._kimi_code_fixtures import PLAIN, ROUTE, ROW, save_document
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

    # Finish takes no card's values from the Telegram Mini App, so the step offers none there.
    from ouroboros.gateway import skill_sources as gateway

    monkeypatch.setattr("ouroboros.skill_sources.load_sources", lambda *_a, **_k: rows)
    client = _client(Route("/starter", endpoint=gateway.api_onboarding_starter_skills), drive_root=tmp_path)
    for headers, carried in (({}, True), ({cards.MINIAPP_HEADER: "1"}, False)):
        [demo, _other] = client.get("/starter", headers=headers).json()["groups"][0]["items"]
        assert (demo["name"], "connection" in demo) == ("demo", carried)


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


def test_the_telegram_mini_app_cannot_arm_a_code_and_a_saved_completion_records_the_consent(
        onboarding, skills, monkeypatch):  # noqa: F811 - pytest fixture imported above
    from ouroboros.gateway import onboarding as routes

    reached, settled = [], []

    async def completion(request):
        reached.append(await request.json())
        return JSONResponse({"ok": True, "status": "saved"})

    monkeypatch.setattr(cards, "settle_later", lambda drive_root, repo_dir=None: settled.append(drive_root))
    drive = onboarding.settings_path.parent
    client = _client(Route("/complete", endpoint=cards.guard_completion(completion), methods=["POST"]), drive_root=drive)
    refused = client.post("/complete", json={"connections": _entry()}, headers={cards.MINIAPP_HEADER: "1"})
    assert refused.status_code == 403 and refused.json()["code"] == "connection_owner_only" and reached == []
    assert client.post("/complete", json={"OUROBOROS_MODEL": "x"}, headers={cards.MINIAPP_HEADER: "1"}).status_code == 200
    assert "connections" not in skill_starter.read_marker(drive) and settled == [] and len(reached) == 1
    # The completion's own write records the owner's consent beside its token; the card settles once it is done.
    finish = Route("/finish", endpoint=cards.guard_completion(routes.api_onboarding_complete), methods=["POST"])
    with _client(finish, drive_root=drive) as app:
        response = app.post("/finish", json={**WIZARD_PAYLOAD, "connections": _entry()})
    assert response.status_code == 200, response.text
    record = skill_starter.read_marker(drive)["connections"][0]
    assert (record["token_key"], record["code"], record["options"]) == ("DEMO_TOKEN", CODE, {"DEMO_NOTIFY": "on"})
    assert CODE not in onboarding.settings_path.read_text(encoding="utf-8")
    assert settled == [drive] and len(reached) == 1, "the app and browsers pass"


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


def test_the_consent_is_noted_before_the_write_and_withdrawn_when_the_write_did_not_land(
        onboarding, skills, monkeypatch):  # noqa: F811 - pytest fixture imported above
    """A skill started by the write that saves its token already sees the link it waits for; a write refused before
    its bytes leaves the marker as it was (none where there was none), and one whose bytes landed before it reported
    no commit keeps the consent: an outcome nobody can call refused is no refusal."""
    from ouroboros.gateway import onboarding as routes

    drive, seen, write = onboarding.settings_path.parent, [], routes._owner_write_settings
    monkeypatch.setattr(cards, "settle_later", lambda *_a: pytest.fail("no committed write, nothing settles"))
    skill_starter.write_marker(drive, state="running", requested=["demo"])  # a starter run already writes here
    draft = {**WIZARD_PAYLOAD, "connections": _entry()}

    def refused(_settings, *, precondition, **_kwargs):
        assert not precondition()  # the write's own locked check notes the consent
        seen.append(cards.awaited_code_digest(drive, "demo"))  # what a skill started by this write reads
        raise routes.SettingsPreconditionFailed("Fixture refused the write")

    def landed(settings, *, boundary, **kwargs):
        write(settings, **kwargs)  # the bytes land; the writer then reports no commit
        raise routes.SettingsPreconditionFailed("Fixture failed after the bytes landed")

    with monkeypatch.context() as patch:
        patch.setattr(routes, "_owner_write_settings", refused)
        assert onboarding.client.post("/api/onboarding/complete", json=draft).json()["saved"] is False
    marker = skill_starter.read_marker(drive)
    assert seen == [AWAITED] and marker["connections"] == []
    assert (marker["state"], marker["requested"]) == ("running", ["demo"]), "only this Finish's consent leaves"
    with monkeypatch.context() as patch:
        patch.setattr(routes, "_owner_write_settings", landed)
        assert onboarding.client.post("/api/onboarding/complete", json=draft).json()["saved"] is False
    assert onboarding.saved()["OUROBOROS_ONBOARDING_COMPLETED_AT"], "its bytes are in the document"
    assert cards.awaited_code_digest(drive, "demo") == AWAITED and cards.awaited_code_digest(drive, "other") is None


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


def test_a_record_that_cannot_be_read_or_verified_names_an_unverified_link(tmp_path):
    """Pure reads of synthetic marker files (no skill, no network): only a marker that does not exist at all means no
    link waits; one present but unreadable, or a card that cannot be verified, never reads as "no link"."""
    drive = tmp_path / "data"
    marker = skill_starter.marker_path(drive)
    assert cards.awaited_code_digest(drive, "demo") is None  # no marker at all: the first-writer rule holds
    marker.parent.mkdir(parents=True)
    for broken in ("{cut short", "[]", "\"text\"", '{"connections": {"demo": 1}}', '{"connections": ["x"]}',
                   '{"connections": [{"skill": "demo", "pairing_digest": "short"}]}',
                   '{"connections": [{"skill": "demo", "post": "pending", "code": "short"}]}',
                   # A skill no declaration could name: another case, padding, none at all, a path:
                   '{"connections": [{"skill": "Demo", "post": "pending", "code": "x"}]}',
                   '{"connections": [{"skill": "demo ", "post": "posted"}]}', '{"connections": [{"skill": ""}]}',
                   '{"connections": [{"skill": "../demo", "post": "none", "options": {}}]}',
                   # Falsy values of the wrong type, a card without its skill, a code under a settled post:
                   '{"connections": 0}', '{"connections": ""}', '{"connections": null}', '{"connections": {}}',
                   '{"connections": [{"post": "pending", "code": "x"}]}',
                   f'{{"connections": [{{"skill": "demo", "post": "posted", "code": "{CODE}"}}]}}',
                   f'{{"connections": [{{"skill": "demo", "post": null, "code": "{CODE}"}}]}}'):
        marker.write_text(broken, encoding="utf-8")
        assert cards.awaited_code_digest(drive, "demo") == cards.UNVERIFIED_LINK, broken
    marker.unlink()
    marker.mkdir()  # not a file
    assert cards.awaited_code_digest(drive, "demo") == cards.UNVERIFIED_LINK
    marker.rmdir()
    for healthy in ("{}", '{"connections": []}', '{"connections": [{"skill": "other", "post": "pending", "code": 1}]}',
                    '{"connections": [{"skill": "demo", "post": "posted"}]}'):
        marker.write_text(healthy, encoding="utf-8")
        assert cards.awaited_code_digest(drive, "demo") is None, healthy
    marker.write_text(json.dumps({"connections": [{"skill": "demo", "post": "waiting", "code": CODE}]}),
                      encoding="utf-8")
    assert cards.awaited_code_digest(drive, "demo") == hashlib.sha256(CODE.encode("utf-8")).hexdigest()


def test_a_dangling_marker_symlink_names_an_unverified_link(tmp_path):
    drive = tmp_path / "data"
    marker = skill_starter.marker_path(drive)
    marker.parent.mkdir(parents=True)
    try:
        marker.symlink_to(tmp_path / "nowhere")
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        pytest.skip("Creating symlinks requires an unavailable Windows privilege")
    assert cards.awaited_code_digest(drive, "demo") == cards.UNVERIFIED_LINK


def test_reset_card_waits_for_its_own_builtin_landing(skills, tmp_path, monkeypatch):
    from ouroboros import skill_install_record

    reset_id = "fixture-reset"
    skill_starter.write_marker(tmp_path, reset_id=reset_id)
    chosen = {"reset_id": reset_id, "ids": ["builtin/demo"], "connection_receipt": "winning-finish"}
    cards.record_consent(tmp_path, _entry(), selection=chosen)
    assert cards.awaited_code_digest(tmp_path, "demo") == cards.UNVERIFIED_LINK  # its outcome is not known yet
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
        assert cards.awaited_code_digest(drive, "demo") == cards.UNVERIFIED_LINK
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
    assert cards.awaited_code_digest(drive, "demo") == cards.UNVERIFIED_LINK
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
    skill_starter.after_owner_uninstall(drive, "demo", {"source": {"kind": "builtin"}}, bucket="native")
    connections = skill_starter.read_marker(drive)["connections"]
    assert "pairing_digest" not in connections[0] and connections[1] == other
    assert cards.awaited_code_digest(drive, "demo") is None

    pending = {"skill": "demo", "at": "t", "reset_id": None, "post": "pending", "code": CODE,
               "options": {"DEMO_NOTIFY": "on"}}
    skill_starter.update_marker(drive, lambda m: {"connections": [pending]})
    assert cards.awaited_code_digest(drive, "demo") == awaited
    skill_starter.after_owner_uninstall(drive, "demo", {"source": {"kind": "builtin"}}, bucket="native")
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

    monkeypatch.setattr(cards, "open_url", lambda request, timeout: sent.append(request) or Answer())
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


AWAITED = hashlib.sha256(CODE.encode("utf-8")).hexdigest()


def _record(**changes):
    return {"skill": "demo", "at": "t", "post": "pending", "code": CODE, "options": {}, **changes}


@pytest.mark.parametrize("card, reset, expected", [
    ({}, None, AWAITED), ({"reset_id": None}, None, AWAITED), ({"reset_id": ""}, None, AWAITED),
    ({"reset_id": "now"}, "now", AWAITED), ({"reset_id": "before"}, "now", None),
    ({"reset_id": 7}, "now", cards.UNVERIFIED_LINK), ({"reset_id": []}, None, cards.UNVERIFIED_LINK),
    ({}, "now", cards.UNVERIFIED_LINK), ({"reset_id": "now"}, None, cards.UNVERIFIED_LINK),
    ({"reset_id": "now"}, 7, cards.UNVERIFIED_LINK)])
def test_only_another_explicit_reset_says_a_card_is_not_this_attempts(tmp_path, card, reset, expected):
    """Pure reads: the old spellings of "no Reset" are one attempt, two ids that differ are two, and an id nobody can
    read leaves the link unknown."""
    skill_starter.write_marker(tmp_path, connections=[_record(**card)], **({} if reset is None else {"reset_id": reset}))
    assert cards.awaited_code_digest(tmp_path, "demo") == expected


@pytest.mark.parametrize("code", ["short", "", 7, None])
def test_a_card_whose_code_cannot_be_read_stays_unknown_after_settling_and_ends_with_an_uninstall(
        tmp_path, monkeypatch, code):
    """Settling such a card turns nothing on and posts nothing; it never becomes "no link was shown"."""
    monkeypatch.setattr(cards, "_installation", _stands)
    monkeypatch.setattr(cards, "_turn_on", lambda *_a: pytest.fail("nothing is turned on"))
    skill_starter.write_marker(tmp_path, connections=[_record(code=code)])
    settled = cards.settle(tmp_path, post=lambda *_a: pytest.fail("nothing is posted"))[0]
    assert settled["post"].startswith("failed:") and "code" not in settled and settled["pairing_digest"] is None
    assert cards.awaited_code_digest(tmp_path, "demo") == cards.UNVERIFIED_LINK
    skill_starter.after_owner_uninstall(tmp_path, "demo", {"source": {"kind": "builtin"}}, bucket="native")
    assert cards.awaited_code_digest(tmp_path, "demo") is None


def test_a_card_whose_attempt_is_unknown_is_never_settled(tmp_path, monkeypatch):
    monkeypatch.setattr(cards, "_installation", lambda *_a: pytest.fail("no effect without its attempt"))
    skill_starter.write_marker(tmp_path, connections=[_record(reset_id=7)])
    assert cards.settle(tmp_path, post=lambda *_a: pytest.fail("nothing is posted")) == [_record(reset_id=7)]


def test_a_staged_draft_is_unknown_only_where_it_may_hold_this_skills_link(tmp_path):
    """Pure reads: a token-only draft, another skill's and another Reset's leave the rule as it was; a draft no writer
    stages (no card, or a card whose skill no declaration names) is unknown."""
    now = {"reset_id": "now"}
    token = {"skill": "demo", "at": "t", "post": "pending", "options": {}, **now}
    for pending, expected in [
            (None, None), ({"receipt": "r", "records": [token]}, None),
            ({"receipt": "r", "records": [_record(**now, skill="other")]}, None),
            ({"receipt": "r", "records": [_record(reset_id="before")]}, None),
            ({"receipt": "r", "records": []}, cards.UNVERIFIED_LINK),
            ({"receipt": "r", "records": [token, {**token, "skill": "Demo"}]}, cards.UNVERIFIED_LINK),
            ({"receipt": "r", "records": [_record(**now)]}, cards.UNVERIFIED_LINK),
            ({"receipt": "r", "records": [_record(**now, code=7)]}, cards.UNVERIFIED_LINK),
            ({"receipt": "r"}, cards.UNVERIFIED_LINK), ({"records": ["x"]}, cards.UNVERIFIED_LINK),
            ([], cards.UNVERIFIED_LINK), (False, cards.UNVERIFIED_LINK)]:
        skill_starter.write_marker(tmp_path, reset_id="now", pending_connections=pending)
        assert cards.awaited_code_digest(tmp_path, "demo") == expected, pending


def test_a_draft_is_cancelled_only_where_the_settings_positively_do_not_name_it():
    named = {skill_starter.RESET_SELECTION_SETTING: json.dumps({"reset_id": "now", "connection_receipt": "mine"})}
    cancelled = {"pending_connections": None}
    for pending, settings, expected in [
            (None, {}, {}), ({"receipt": "mine", "records": []}, {}, cancelled),
            ({"receipt": "mine", "records": []}, named, {}), ({"receipt": "late", "records": []}, named, cancelled),
            ({"receipt": "min", "records": []}, named, cancelled),  # the exact receipt, never a part of the text
            *(({"receipt": "late", "records": []}, {skill_starter.RESET_SELECTION_SETTING: raw}, {})
              for raw in ("{cut short", "[]", 7, '{"connection_receipt": 7}')),
            ({"records": []}, {}, {}), (False, named, {}), (False, {}, {})]:
        assert cards.uncommitted_reset_draft({"pending_connections": pending}, settings) == expected, (pending, settings)
    committed = {"reset_id": "now", "connection_receipt": "mine"}
    for pending in ({"records": []}, {"receipt": 7, "records": []}, {"receipt": "mine", "records": "x"}, False):
        assert cards.committed_reset_cards({"reset_id": "now", "pending_connections": pending}, committed) == {}
    unread = {**committed, "connection_receipt": 7}
    assert cards.committed_reset_cards({"reset_id": "now", "pending_connections": {"receipt": "mine", "records": []}}, unread) == {}


@pytest.mark.parametrize("records", [[], ["x"], [{"skill": "demo"}, {"skill": "Demo"}], [{"skill": "demo "}],
                                     [{"skill": 7}], "x"],
                         ids=["none", "text", "upper", "padded", "number", "not-a-list"])
def test_a_draft_its_reader_cannot_read_is_never_activated_under_its_own_receipt(tmp_path, records):
    """Pure decisions over inert markers, one rule for reading and accepting (``_staged``): no writer stages such a
    draft; it names an unknown link for every skill and stays one under its own receipt, while a Finish that
    committed another receipt still ends it."""
    chosen = {"reset_id": "now", "ids": [], "connection_receipt": "mine"}
    skill_starter.write_marker(tmp_path, reset_id="now")
    assert cards.record_consent(tmp_path, {}, selection=chosen) == []
    assert "pending_connections" not in skill_starter.read_marker(tmp_path), "a draft is staged only with its cards"
    skill_starter.update_marker(tmp_path, lambda _m: {"pending_connections": {"receipt": "mine", "records": records}})
    assert cards.awaited_code_digest(tmp_path, "other") == cards.UNVERIFIED_LINK
    marker = skill_starter.read_marker(tmp_path)
    assert cards.committed_reset_cards(marker, chosen) == {}
    assert cards.committed_reset_cards(marker, {**chosen, "connection_receipt": "late"}) == {"pending_connections": None}


def test_a_write_that_landed_then_failed_keeps_its_staged_card(onboarding, skills, monkeypatch):  # noqa: F811 - pytest fixture imported above
    """The document holds the receipt although the writer reported no commit: the draft stays unknown, then activates."""
    from ouroboros.gateway import onboarding as routes
    from tests._shared import _finish_reset

    drive = onboarding.settings_path.parent
    _finish_reset(drive)
    write = routes._owner_write_settings

    def landed(settings, *, boundary, **kwargs):
        write(settings, **kwargs)
        raise routes.SettingsPreconditionFailed("Fixture failed after the bytes landed")

    with monkeypatch.context() as patch:
        patch.setattr(routes, "_owner_write_settings", landed)
        onboarding.client.post("/api/onboarding/complete", json={
            **WIZARD_PAYLOAD, "starter_skills": ["builtin/demo"], "connections": _entry()})
    assert skill_starter.read_marker(drive)["pending_connections"]["receipt"]
    assert cards.awaited_code_digest(drive, "demo") == cards.UNVERIFIED_LINK
    monkeypatch.setattr(skill_starter, "schedule_starter", lambda *a, **kw: None)
    assert skill_starter.after_onboarding(drive, None, reset_settings=onboarding.saved()) == "scheduled"
    assert cards.awaited_code_digest(drive, "demo") == AWAITED


def test_a_headless_claim_cancels_the_draft_no_finish_saved(tmp_path, monkeypatch):
    from tests._shared import _finish_reset

    reset_id = _finish_reset(tmp_path)
    draft = {"receipt": "unsaved", "records": [_record(reset_id=reset_id)]}
    skill_starter.update_marker(tmp_path, lambda _m: {"pending_connections": draft})
    monkeypatch.setattr("ouroboros.config.load_settings_lock_held", lambda **_k: {})
    assert skill_starter._claim_headless_reset(tmp_path, reset_id, None) == "claimed"
    assert skill_starter.read_marker(tmp_path)["pending_connections"] is None
    assert cards.awaited_code_digest(tmp_path, "demo") is None


@pytest.mark.parametrize("broken", ["{cut short", '{"connections": {"demo": 1}}'])
def test_an_ordinary_finish_saves_no_token_where_the_shown_code_cannot_be_recorded(
        onboarding, skills, monkeypatch, broken):  # noqa: F811 - pytest fixture imported above
    """The write is refused inside its own lock, before its bytes, and the marker keeps its bytes; a token sent alone
    passes as before."""
    drive = onboarding.settings_path.parent
    marker = skill_starter.marker_path(drive)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(broken, encoding="utf-8")
    monkeypatch.setattr(cards, "settle_later", lambda *_a: None)
    refused = onboarding.client.post("/api/onboarding/complete", json={**WIZARD_PAYLOAD, "connections": _entry()})
    assert (refused.status_code, refused.json()["saved"], refused.json()["code"]) == (503, False, "connection_not_recorded")
    assert CODE not in refused.text and "1:abc" not in refused.text
    assert "OUROBOROS_ONBOARDING_COMPLETED_AT" not in onboarding.saved()
    alone = {**WIZARD_PAYLOAD, "connections": {"demo": {"fields": {"botToken": "1:abc"}}}}
    assert onboarding.client.post("/api/onboarding/complete", json=alone).status_code == 200
    assert onboarding.saved().get("OUROBOROS_ONBOARDING_COMPLETED_AT")
    assert marker.read_text(encoding="utf-8") == broken


def test_a_confirmed_uninstall_ends_the_link_of_a_card_that_will_never_land_and_nothing_before_it(tmp_path, monkeypatch):
    """Inert marker writes: the withdrawal before the removal, and the list's terminal outcome, keep the link required
    (the copy may still be there); only the confirmed uninstall ends it, recorded or staged."""
    fact = {"builtin/demo": {"name": "demo", "reset_id": "now"}}
    monkeypatch.setattr(skill_starter, "_uninstall_reads", lambda *_a: ([], {}))
    monkeypatch.setattr(skill_starter, "_withdrawal", lambda *_a: {})
    skill_starter.write_marker(tmp_path, reset_id="now", state="pending", requested=["builtin/demo"], withdrawn=fact,
                               connections=[_record(reset_id="now"), _record(reset_id="now", skill="other")])
    assert cards.awaited_code_digest(tmp_path, "demo") == AWAITED
    ended = {"builtin/demo": {"status": "skipped", "code": "owner_uninstalled"}}
    skill_starter.update_marker(tmp_path, lambda _m: {"results": ended})
    cards.settle(tmp_path, post=lambda *_a: pytest.fail("nothing is posted"))
    assert cards.awaited_code_digest(tmp_path, "demo") == AWAITED
    skill_starter.after_owner_uninstall(tmp_path, "demo", {}, bucket="native")
    assert cards.awaited_code_digest(tmp_path, "demo") is None
    assert cards.awaited_code_digest(tmp_path, "other") == AWAITED

    staged = {"receipt": "mine", "records": [_record(reset_id="now")]}
    document = {skill_starter.RESET_SELECTION_SETTING: json.dumps({"reset_id": "now", "connection_receipt": "mine"})}
    monkeypatch.setattr("ouroboros.config.load_settings_lock_held", lambda **_k: document)
    skill_starter.update_marker(tmp_path, lambda _m: {"state": "fresh", "connections": [], "pending_connections": staged})
    skill_starter.after_owner_uninstall(tmp_path, "demo", {}, bucket="native")
    marker = skill_starter.read_marker(tmp_path)
    assert marker["pending_connections"]["receipt"] == "mine" and "code" not in marker["pending_connections"]["records"][0]
    skill_starter.update_marker(tmp_path, lambda m: cards.committed_reset_cards(
        m, {"reset_id": "now", "connection_receipt": "mine"}))
    assert cards.awaited_code_digest(tmp_path, "demo") is None, "its later activation brings no link back"


def test_an_uninstall_leaves_a_card_still_to_land_and_a_draft_it_cannot_judge(tmp_path, monkeypatch):
    """A namesake from another source goes: the built-in this Reset is still to install keeps its link. A draft is
    dropped once the settings positively do not name it, never on settings that cannot be read."""
    monkeypatch.setattr(skill_starter, "_uninstall_reads", lambda *_a: ([], {}))
    monkeypatch.setattr(skill_starter, "_withdrawal", lambda *_a: {})
    skill_starter.write_marker(tmp_path, reset_id="now", state="fresh", connections=[_record(reset_id="now")])
    skill_starter.after_owner_uninstall(tmp_path, "demo", {"source": {"kind": "git"}}, bucket="ouroboroshub")
    assert cards.awaited_code_digest(tmp_path, "demo") == AWAITED

    def unreadable(**_k):
        raise OSError("unreadable")

    staged = {"receipt": "mine", "records": [_record(reset_id="now")]}
    skill_starter.update_marker(tmp_path, lambda _m: {"connections": [], "pending_connections": staged})
    monkeypatch.setattr("ouroboros.config.load_settings_lock_held", unreadable)
    skill_starter.after_owner_uninstall(tmp_path, "demo", {"source": {"kind": "git"}}, bucket="ouroboroshub")
    assert skill_starter.read_marker(tmp_path)["pending_connections"] == staged
    assert cards.awaited_code_digest(tmp_path, "demo") == cards.UNVERIFIED_LINK
    monkeypatch.setattr("ouroboros.config.load_settings_lock_held", lambda **_k: {})
    skill_starter.after_owner_uninstall(tmp_path, "demo", {"source": {"kind": "git"}}, bucket="ouroboroshub")
    assert cards.awaited_code_digest(tmp_path, "demo") is None


def test_an_uninstall_rewrites_nothing_of_cards_nobody_can_read(tmp_path):
    for connections, pending in (({"demo": 1}, False), (["x", {"skill": 7, "code": CODE}], {"records": ["x"]})):
        marker = {"reset_id": "now", "connections": connections, "pending_connections": pending}
        assert cards.retire_uninstalled_cards(marker, "demo", {"source": {"kind": "builtin"}}, bucket="native") == {}


@pytest.mark.parametrize("starter, ends", [
    ({}, True), ({"item": None}, True), ({"reset_id": "before"}, False), ({"bucket": "ouroboroshub"}, False),
    ({"item": "hub/demo"}, False), ({"key": "git:other"}, False), ({"entry": "other"}, False),
    ({"key": "builtin", "entry": "demo"}, True), (None, False)])
def test_a_start_takes_a_cut_short_uninstall_from_its_exact_mark_alone(tmp_path, starter, ends):
    """Synthetic marks: the built-in copy's own mark of this Reset, newer than the card, ends its link, recorded or
    staged; another Reset's, another bucket's or item's, none at all, or a card consented to later keeps it."""
    from ouroboros.skill_uninstall_state import UNINSTALL_TOMBSTONE_FILENAME

    path = tmp_path / "state" / "skills" / "demo" / UNINSTALL_TOMBSTONE_FILENAME
    path.parent.mkdir(parents=True)
    card = _record(reset_id="now", at="2026-12-01T10:00:00+00:00")
    skill_starter.write_marker(tmp_path, reset_id="now", state="fresh", connections=[card],
                               pending_connections={"receipt": "mine", "records": [card]})
    if starter is not None:
        fact = {"reset_id": "now", "bucket": "native", "item": "builtin/demo", **starter}
        path.write_text(json.dumps({"uninstalled_at": "2026-12-01T11:00:00+00:00", "starter": {
            key: value for key, value in fact.items() if value is not None}}), encoding="utf-8")
    before = skill_starter.marker_path(tmp_path).read_bytes()
    cards.retire_marked_uninstalls(tmp_path)
    marker = skill_starter.read_marker(tmp_path)
    assert ("code" in marker["connections"][0], "code" in marker["pending_connections"]["records"][0]) == (not ends, not ends)
    assert (cards.awaited_code_digest(tmp_path, "demo") is None) is ends
    assert (skill_starter.marker_path(tmp_path).read_bytes() == before) is not ends
    settled = skill_starter.marker_path(tmp_path).read_bytes()
    cards.retire_marked_uninstalls(tmp_path)
    assert skill_starter.marker_path(tmp_path).read_bytes() == settled, "a second start writes nothing"
    if ends:  # a later consent is the owner's newer choice
        skill_starter.update_marker(tmp_path, lambda _m: {"pending_connections": None, "connections": [
            _record(reset_id="now", at="2026-12-01T12:00:00+00:00")]})
        cards.retire_marked_uninstalls(tmp_path)
        assert cards.awaited_code_digest(tmp_path, "demo") == AWAITED


@pytest.mark.parametrize("card", [{}, {"reset_id": None}, {"reset_id": ""}], ids=["absent", "null", "empty"])
@pytest.mark.parametrize("marker", [{}, {"reset_id": None}, {"reset_id": ""}], ids=["absent", "null", "empty"])
def test_every_old_spelling_of_no_reset_settles_to_its_stored_outcome(skills, tmp_path, monkeypatch, card, marker):
    """Inert post: what the reading calls one attempt the guarded write stores, bound installation and outcome alike."""
    monkeypatch.setattr(cards, "_installation", _stands)
    monkeypatch.setattr(cards, "_turn_on", lambda *_a: "")
    skill_starter.write_marker(tmp_path, connections=[_record(**card)], **marker)
    posts = []
    cards.settle(tmp_path, post=lambda *a: posts.append(a) or (200, {"ok": True}))
    stored = skill_starter.read_marker(tmp_path)["connections"][0]
    assert (stored["post"], stored["installation"], "code" in stored) == ("posted", CHOSEN["installation"], False)
    assert len(posts) == 1 and cards.awaited_code_digest(tmp_path, "demo") is None


def test_a_stale_boot_snapshot_neither_drops_nor_activates_a_staged_card(tmp_path, monkeypatch):
    """The start judges a draft on the document read under its writer, by the draft's own receipt; the snapshot it was
    handed decides nothing about it, and a document or selection nobody can read leaves it unknown."""
    from tests._shared import _finish_reset

    reset_id = _finish_reset(tmp_path)
    draft = {"receipt": "mine", "records": [_record(reset_id=reset_id)]}

    def selection(receipt):
        return {"OUROBOROS_ONBOARDING_COMPLETED_AT": "fixture", skill_starter.RESET_SELECTION_SETTING: json.dumps(
            {"reset_id": reset_id, "ids": [], "connection_receipt": receipt})}

    document = [None]

    def read(**_k):
        if document[0] is None:
            raise OSError("unreadable")
        return document[0]

    monkeypatch.setattr("ouroboros.config.load_settings_lock_held", read)
    monkeypatch.setattr("ouroboros.skill_install_record.convert_legacy_records", lambda *_: None)
    monkeypatch.setattr("ouroboros.skill_source_install.settle_pending_updates_at_startup", lambda *_: None)
    monkeypatch.setattr(cards, "settle_later", lambda *_: None)
    unchosen = {"OUROBOROS_ONBOARDING_COMPLETED_AT": "fixture"}  # a snapshot older than the document
    for snapshot, outcome in ((unchosen, "upgrade"), (selection("older"), "done")):
        skill_starter.update_marker(tmp_path, lambda _m: {"state": "fresh", "pending_connections": draft})
        for current in (None, selection("mine"), {skill_starter.RESET_SELECTION_SETTING: "{cut short"}):
            document[0] = current
            skill_starter.update_marker(tmp_path, lambda _m: {"state": "fresh"})
            skill_starter.classify_first_start(tmp_path, snapshot)
            assert skill_starter.at_startup(tmp_path, snapshot, provider_ready=False) == outcome
            assert skill_starter.read_marker(tmp_path)["pending_connections"] == draft, (snapshot, current)
            assert cards.awaited_code_digest(tmp_path, "demo") == cards.UNVERIFIED_LINK
        document[0] = selection("another")
        skill_starter.at_startup(tmp_path, snapshot, provider_ready=False)
        assert skill_starter.read_marker(tmp_path)["pending_connections"] is None
    skill_starter.update_marker(tmp_path, lambda _m: {"state": "fresh", "pending_connections": draft})
    document[0] = selection("mine")
    assert skill_starter.at_startup(tmp_path, selection("mine"), provider_ready=False) == "done"
    assert cards.awaited_code_digest(tmp_path, "demo") == AWAITED, "the named receipt activates its own draft"


BUILTIN = {"source": {"id": "builtin", "kind": "builtin"}, "entry": "demo", "starter_reset_id": "now"}
BOUND, RETIRED = {"installation": "fixture-installation"}, {"pairing_digest": AWAITED, "post": "failed: x"}
EXACT = {"name": "demo", "reset_id": "now"}


@pytest.mark.parametrize("card, removed, bucket, fact, ends", [
    (BOUND, BUILTIN, "native", None, True), (BOUND, None, "native", None, True),
    (RETIRED, None, "native", None, True), ({}, BUILTIN, "native", None, True),
    # the same name removed from another folder, or a record that names something else, proves nothing of this copy
    (BOUND, {"source": {"kind": "hub"}}, "ouroboroshub", None, False), (BOUND, BUILTIN, "clawhub", None, False),
    (BOUND, BUILTIN, "", None, False), (RETIRED, None, "", None, False), (RETIRED, None, "external", None, False),
    (BOUND, {"source": {"kind": "hub"}}, "native", None, False), (BOUND, {**BUILTIN, "entry": "other"}, "native", None, False),
    # one whose own installation is still to land, unless exactly its choice was withdrawn and the copy then removed
    ({}, {**BUILTIN, "starter_reset_id": "before"}, "native", None, False), ({}, None, "native", None, False),
    ({}, None, "native", EXACT, True), ({}, None, "ouroboroshub", EXACT, False),
    ({}, None, "native", {**EXACT, "unproven": True}, False), ({}, None, "native", {**EXACT, "reset_id": "before"}, False),
    ({}, None, "native", {**EXACT, "name": "other"}, False),
    # the built-in folder itself, without a record: no Reset card's landing, and only exactly this name
    (BOUND, {"native_target": "demo"}, "native", None, True), ({}, {"native_target": "demo"}, "native", None, False),
    (BOUND, {"native_target": "other"}, "native", None, False),
    # an attempt nobody can tell
    ({**BOUND, "reset_id": 7}, BUILTIN, "native", EXACT, False), ({**RETIRED, "reset_id": None}, BUILTIN, "native", EXACT, False),
    ({**BOUND, "reset_id": "before"}, BUILTIN, "native", EXACT, False)])
def test_only_the_proven_removal_of_its_built_in_copy_ends_a_cards_link(card, removed, bucket, fact, ends):
    """Pure decisions over inert records, recorded and staged alike."""
    record = {**_record(reset_id="now"), **card}
    marker = {"reset_id": "now", "connections": [record], "pending_connections": {"receipt": "r", "records": [record]}}
    fields = cards.retire_uninstalled_cards(marker, "demo", removed, {"builtin/demo": fact} if fact else {}, bucket=bucket)
    if not ends:
        assert fields == {}
        return
    for kept in (*fields["connections"], *fields["pending_connections"]["records"]):
        assert not {"code", "pairing_digest"} & set(kept)


@pytest.mark.parametrize("bucket, removed, card, ends", [
    ("native", None, BOUND, True), ("clawhub", None, BOUND, False), ("ouroboroshub", None, BOUND, False),
    # a recordless built-in folder ends the ordinary card consented to it, never a namesake's or another folder's
    ("native", {"native_target": "demo"}, {}, True), ("native", {"native_target": "other"}, {}, False),
    ("clawhub", {"native_target": "demo"}, {}, False)])
def test_the_uninstall_mark_hands_the_removed_folders_bucket_to_the_cards(tmp_path, bucket, removed, card, ends):
    from ouroboros.skill_uninstall_state import write_uninstall_tombstone

    skill_starter.write_marker(tmp_path, state="done", connections=[_record(**card)])
    removed = removed or {"source": {"id": "builtin", "kind": "builtin"}, "entry": "demo"}
    write_uninstall_tombstone(tmp_path, "demo", source="builtin", removed=removed, bucket=bucket)
    assert cards.awaited_code_digest(tmp_path, "demo") == (None if ends else AWAITED)


# Cards no writer leaves as they are: still to post with options but without the code they came with, without the
# options its writer records, waiting with nothing to post, or under a status nobody wrote.
LOST = [{"post": "pending", "options": {"DEMO_NOTIFY": "on"}}, {"post": "pending"}, {"post": "waiting", "options": {}},
        {"options": {}}, {"post": None, "options": {}}, {"post": "posting", "options": {}}]
# Cards no link stands behind: a token sent alone still to settle, and the outcomes its writer records (a refused post
# an older release kept no digest of, and an uninstall's, included).
NO_LINK = [{"post": "pending", "options": {}}, {"post": "none", "options": {}},
           {"post": "posted", "options": {"DEMO_NOTIFY": "on"}}, {"post": "failed: the owner uninstalled the skill"},
           {"post": "failed: the route answered 400", "options": {"DEMO_NOTIFY": "on"}}]


@pytest.mark.parametrize("staged", [False, True], ids=["recorded", "staged"])
def test_only_a_token_sent_alone_or_a_settled_outcome_says_no_link(tmp_path, staged):
    """Pure reads of inert markers: a card that lost its code, or whose status nobody wrote, is an unknown link,
    recorded or staged; another skill's or another Reset's stays out of it, and a waiting code names its link."""
    def awaited(card, **marker):
        record = {"skill": "demo", "at": "t", **card}
        held = {"pending_connections": {"receipt": "r", "records": [record]}} if staged else {"connections": [record]}
        path = skill_starter.marker_path(tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**marker, **held}), encoding="utf-8")
        return cards.awaited_code_digest(tmp_path, "demo")

    for card in LOST:
        assert awaited(card) == cards.UNVERIFIED_LINK, card
        assert awaited({**card, "skill": "other"}) is None, card
        assert awaited({**card, "reset_id": "before"}, reset_id="now") is None, card
    for card in NO_LINK:
        assert awaited(card) is None, card
    assert awaited({"post": "waiting", "code": CODE, "options": {}}) == (cards.UNVERIFIED_LINK if staged else AWAITED)


@pytest.mark.parametrize("standing", ["", "failed: the skill was not installed (fixture)"], ids=["stands", "never"])
@pytest.mark.parametrize("card", LOST[:3], ids=["options", "no-options", "waiting"])
def test_settling_a_card_that_lost_its_code_keeps_its_link_unknown(tmp_path, monkeypatch, card, standing):
    """Stubbed installation, inert post: nothing is turned on or posted (its options never go alone), the retired card
    keeps an unknown link, and only the owner's confirmed uninstall ends it."""
    monkeypatch.setattr(cards, "_installation", lambda *_a: (standing, {} if standing else dict(CHOSEN)))
    monkeypatch.setattr(cards, "_turn_on", lambda *_a: pytest.fail("nothing is turned on"))
    skill_starter.write_marker(tmp_path, connections=[{"skill": "demo", "at": "t", **card}])
    settled = cards.settle(tmp_path, post=lambda *_a: pytest.fail("nothing is posted"))[0]
    assert settled["post"].startswith("failed:") and "code" not in settled and settled["pairing_digest"] is None
    assert cards.awaited_code_digest(tmp_path, "demo") == cards.UNVERIFIED_LINK
    skill_starter.after_owner_uninstall(tmp_path, "demo", {"source": {"kind": "builtin"}}, bucket="native")
    assert cards.awaited_code_digest(tmp_path, "demo") is None


@pytest.mark.parametrize("card", [{"post": None, "code": CODE, "options": {}}, {"post": "posting", "options": {}},
                                  {"options": {}}], ids=["null-with-code", "unknown-word", "no-post"])
def test_an_uninstall_ends_a_card_under_a_status_nobody_wrote_as_one_still_to_post(tmp_path, card):
    """Inert marker writes: no settle picks such a card up and its link stays unknown; the owner's confirmed uninstall
    of the copy it was bound to ends it with the outcome a card still to post gets."""
    record = {"skill": "demo", "at": "t", "installation": "fixture-installation", **card}
    skill_starter.write_marker(tmp_path, state="done", connections=[record])
    assert cards.settle(tmp_path, post=lambda *_a: pytest.fail("nothing is posted")) == [record]
    assert cards.awaited_code_digest(tmp_path, "demo") == cards.UNVERIFIED_LINK
    skill_starter.after_owner_uninstall(tmp_path, "demo", {"source": {"kind": "builtin"}}, bucket="native")
    ended = skill_starter.read_marker(tmp_path)["connections"][0]
    assert ended["post"] == "failed: the owner uninstalled the skill" and not {"code", "pairing_digest"} & set(ended)
    assert cards.awaited_code_digest(tmp_path, "demo") is None


def test_a_refused_ordinary_finish_puts_back_exactly_the_card_its_own_write_replaced(
        onboarding, skills, monkeypatch):  # noqa: F811 - pytest fixture imported above
    """Inert marker, a write refused before its bytes: the card the consent replaced returns exactly as that consent's
    own locked write read it, though a settle changed it after the page's Finish began and a read outside that write
    saw no cards; another skill's card stays as it is."""
    from ouroboros.gateway import onboarding as routes

    drive = onboarding.settings_path.parent
    waiting = {"skill": "demo", "at": "t0", "post": "waiting", "code": CODE, "options": {}}
    retired = {"skill": "demo", "at": "t0", "post": "failed: the route answered 400", "options": {},
               "pairing_digest": AWAITED}
    other = {"skill": "other", "at": "t0", "post": "pending", "options": {}}
    skill_starter.write_marker(drive, state="done", connections=[waiting, other])
    real, writes = skill_starter.update_marker, []

    def update(root, change, **kwargs):
        if not writes:  # a settle retires the waiting card just before the consent's own write
            real(root, lambda _marker: {"connections": [retired, other]})
        writes.append(change)
        return real(root, change, **kwargs)

    def refused(_settings, *, precondition, **_kwargs):
        assert not precondition()
        raise routes.SettingsPreconditionFailed("Fixture refused the write")

    monkeypatch.setattr(cards, "settle_later", lambda *_a: pytest.fail("nothing saved, nothing settles"))
    with monkeypatch.context() as patch:
        patch.setattr(skill_starter, "update_marker", update)
        patch.setattr(skill_starter, "read_marker", lambda *_a: {})  # a read outside that write sees no cards
        patch.setattr(routes, "_owner_write_settings", refused)
        finished = onboarding.client.post("/api/onboarding/complete", json={**WIZARD_PAYLOAD, "connections": _entry()})
    assert finished.status_code == 409, finished.text
    assert len(writes) == 2, "the consent, then its withdrawal"
    connections = skill_starter.read_marker(drive)["connections"]
    assert sorted(connections, key=lambda card: card["skill"]) == [retired, other]
    assert cards.awaited_code_digest(drive, "demo") == AWAITED


def test_a_withdrawal_never_takes_back_a_newer_choice(skills, tmp_path, monkeypatch):
    """Direct calls on an inert marker, every consent in one clock tick: where a later Finish replaced this
    completion's card with another choice, that choice stands; where this card still stands, exactly what its write
    replaced comes back."""
    drive = tmp_path / "data"
    monkeypatch.setattr(cards, "utc_now_iso", lambda: "t1")  # a coarse clock: every consent below has the same `at`
    earlier = {"skill": "demo", "at": "t0", "post": "waiting", "code": CODE, "options": {}}
    skill_starter.write_marker(drive, connections=[earlier])
    ours, superseded = cards._record_consent(drive, _entry())
    assert superseded == [earlier]
    for later in (_entry(code="B" * 32), {"demo": {"fields": {"botToken": "1:abc"}}}):  # another link; a token alone
        newer = cards.record_consent(drive, later)
        cards._withdraw(drive, ours, superseded)
        assert skill_starter.read_marker(drive)["connections"] == newer, "the newer choice stands"
    mine, superseded = cards._record_consent(drive, _entry())
    assert superseded == newer
    cards._withdraw(drive, mine, superseded)
    assert skill_starter.read_marker(drive)["connections"] == newer


@pytest.mark.parametrize("broken", ["{cut short", '{"connections": {"demo": 1}}'])
def test_cards_nobody_can_read_are_never_an_empty_preimage(skills, tmp_path, broken):
    """Inert marker bytes: a shown code is not recorded over cards nobody can read (so nothing is saved), a token sent
    alone records nothing and replaces nothing, and a withdrawal writes nothing over them."""
    drive = tmp_path / "data"
    marker = skill_starter.marker_path(drive)
    marker.parent.mkdir(parents=True)
    marker.write_text(broken, encoding="utf-8")
    with pytest.raises((skill_starter.MarkerUnreadable, ValueError)):
        cards._record_consent(drive, _entry())
    assert cards._record_consent(drive, {"demo": {"fields": {"botToken": "1:abc"}}}) == ([], [])
    cards._withdraw(drive, [{"skill": "demo", "at": "t"}], [{"skill": "demo", "at": "t0", "post": "posted"}])
    assert marker.read_text(encoding="utf-8") == broken


@pytest.mark.parametrize("removed", [{"source": {"kind": "builtin"}}, {"native_target": "demo"}],
                         ids=["recorded", "recordless-folder"])
def test_a_refused_finish_brings_nothing_back_over_an_uninstall_that_ended_its_card(
        onboarding, skills, monkeypatch, removed):  # noqa: F811 - pytest fixture imported above
    """Inert marker: the owner uninstalls the skill during the settings write, which is then refused before its bytes.
    That uninstall ended this Finish's own card, so the card the Finish replaced does not come back with a link the
    uninstall would have ended as well."""
    from ouroboros.gateway import onboarding as routes

    drive = onboarding.settings_path.parent
    older = {"skill": "demo", "at": "t0", "post": "failed: the route answered 400", "options": {},
             "pairing_digest": AWAITED}
    skill_starter.write_marker(drive, state="done", connections=[older])
    assert cards.awaited_code_digest(drive, "demo") == AWAITED

    def refused_after_an_uninstall(_settings, *, precondition, **_kwargs):
        assert not precondition()
        skill_starter.after_owner_uninstall(drive, "demo", removed, bucket="native")
        raise routes.SettingsPreconditionFailed("Fixture refused the write")

    monkeypatch.setattr(cards, "settle_later", lambda *_a: pytest.fail("nothing saved, nothing settles"))
    with monkeypatch.context() as patch:
        patch.setattr(routes, "_owner_write_settings", refused_after_an_uninstall)
        finished = onboarding.client.post("/api/onboarding/complete", json={**WIZARD_PAYLOAD, "connections": _entry()})
    assert finished.status_code == 409, finished.text
    (ended,) = skill_starter.read_marker(drive)["connections"]
    assert ended["post"] == "failed: the owner uninstalled the skill" and not {"code", "pairing_digest"} & set(ended)
    assert cards.awaited_code_digest(drive, "demo") is None


def test_an_ordinary_finish_holds_its_writers_document_lock_from_its_consent_to_its_withdrawal(
        onboarding, skills, monkeypatch):  # noqa: F811 - pytest fixture imported above
    """Inert writes, a save refused before its bytes: the consent and its withdrawal both run under the one in-process
    document lock every settings writer and every Finish holds through its write, so no other Finish of this profile
    comes between them; a Finish without a card records nothing."""
    from ouroboros.gateway import onboarding as routes
    from ouroboros.gateway import owner_settings

    held, lock = [], owner_settings._settings_document_lock

    def noted(name, real):
        return lambda *a, **k: held.append((name, lock.locked())) or real(*a, **k)

    def refused(_settings, *, precondition, **_kwargs):
        assert not precondition()
        raise routes.SettingsPreconditionFailed("Fixture refused the write")

    monkeypatch.setattr(cards, "_record_consent", noted("consent", cards._record_consent))
    monkeypatch.setattr(cards, "_withdraw", noted("withdrawal", cards._withdraw))
    monkeypatch.setattr(cards, "settle_later", lambda *_a: pytest.fail("no card saved, nothing settles"))
    with monkeypatch.context() as patch:
        patch.setattr(routes, "_owner_write_settings", refused)
        assert onboarding.client.post("/api/onboarding/complete",
                                      json={**WIZARD_PAYLOAD, "connections": _entry()}).status_code == 409
    assert held == [("consent", True), ("withdrawal", True)] and not lock.locked()
    assert onboarding.client.post("/api/onboarding/complete", json=dict(WIZARD_PAYLOAD)).status_code == 200
    assert len(held) == 2, "a Finish without a card records nothing"


@pytest.mark.parametrize("card", LOST[:3], ids=["options", "no-options", "waiting"])
def test_a_start_takes_a_cut_short_uninstall_to_a_card_that_lost_its_code(tmp_path, card):
    """Synthetic mark: the start judges the cards that may stand for a link by the readers' one rule. One of this
    Reset still to settle without its code, consented before the built-in copy's own uninstall mark, ends as one still
    to post; one consented after the mark keeps its unknown link; a token sent alone leaves it nothing to judge."""
    from ouroboros.skill_uninstall_state import UNINSTALL_TOMBSTONE_FILENAME

    path = tmp_path / "state" / "skills" / "demo" / UNINSTALL_TOMBSTONE_FILENAME
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"uninstalled_at": "2026-12-01T11:00:00+00:00", "starter": {
        "reset_id": "now", "bucket": "native", "item": "builtin/demo"}}), encoding="utf-8")
    alone = {"skill": "demo", "reset_id": "now", "at": "2026-12-01T10:00:00+00:00", "post": "pending", "options": {}}
    skill_starter.write_marker(tmp_path, reset_id="now", state="fresh", connections=[alone])
    before = skill_starter.marker_path(tmp_path).read_bytes()
    cards.retire_marked_uninstalls(tmp_path)
    assert skill_starter.marker_path(tmp_path).read_bytes() == before, "a token sent alone: nothing to judge"
    for at, ends in (("2026-12-01T12:00:00+00:00", False), ("2026-12-01T10:00:00+00:00", True)):
        skill_starter.write_marker(tmp_path, connections=[{"skill": "demo", "reset_id": "now", "at": at, **card}])
        assert cards.awaited_code_digest(tmp_path, "demo") == cards.UNVERIFIED_LINK
        cards.retire_marked_uninstalls(tmp_path)
        assert (cards.awaited_code_digest(tmp_path, "demo") is None) is ends, at
    assert skill_starter.read_marker(tmp_path)["connections"][0]["post"] == "failed: the owner uninstalled the skill"


@pytest.mark.parametrize("case", ["remove", "unnamed", "kept", "off"])
def test_setup_finishes_a_kimi_code_launch_key_as_any_launch_key(onboarding, monkeypatch, tmp_path, case):  # noqa: F811 - pytest fixture imported above
    """Setup shows a key of the launch environment without its secret, and Finish takes a Kimi Code membership key as
    any other launch key, with no refusal of its own: unnamed or kept it serves, turned off it does not, and a list
    saved empty ends the same way for both keys."""
    from ouroboros import config
    from ouroboros.gateway import onboarding_host
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import resolve_target

    outcomes = []
    for row, route in ((ROW, ROUTE), (PLAIN, "openai-compatible@plain::fixture")):
        save_document(OUROBOROS_CONNECTIONS=[])  # each Finish starts from the same document
        for key in ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([row]))
        bootstrap = Route("/api/onboarding/bootstrap", endpoint=onboarding_host.api_onboarding_bootstrap)
        with _client(bootstrap, drive_root=tmp_path) as client:
            shown = client.get("/api/onboarding/bootstrap").json()["bootstrap"]["initialState"]["connections"]
        assert [item["name"] for item in shown] == [row["name"]] and row["api_key"] not in json.dumps(shown)
        named = {} if case == "unnamed" else {"OUROBOROS_CONNECTIONS": {
            "kept": shown, "off": [{**shown[0], "enabled": False}]}.get(case, [])}
        answer = onboarding.client.post("/api/onboarding/complete",
                                        json={**WIZARD_PAYLOAD, "subscriptionsConnected": False, **named})
        try:
            serves = resolve_target(route, config.load_settings())["api_key"] == row["api_key"]
        except ConnectionUnavailable:
            serves = False
        outcomes.append((answer.status_code, answer.json().get("status"), serves))
    assert outcomes[0] == outcomes[1]
    assert case == "remove" or outcomes[0] == (200, "saved", case != "off")
