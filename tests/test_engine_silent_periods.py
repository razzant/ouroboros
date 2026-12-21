"""A trusted engine's silent period (``remote_session_policy``): its one writer, every revocation and the live read.

Each test runs over a temporary settings file through the real handlers: ``POST
/api/engine-connections/{name}/silent-period`` and the generic ``GET``/``POST /api/settings``. No host is contacted: the
rows name an address nobody reaches, and a renewed trust reads a stand-in published tunnel.
"""
from __future__ import annotations

import json

import pytest
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.remote_engines import DEFAULT_ENGINE_HOME, remote_ref
from tests._client_contract import assert_bound
from tests._settings_http import isolated_settings as isolated_settings
from tests._settings_http import settings_app

CONNECTIONS, TRUST = "OUROBOROS_ENGINE_CONNECTIONS", "OUROBOROS_ENGINE_TRUST"
PERIODS = "OUROBOROS_ENGINE_SILENT_PERIODS"
WRITER = "POST /api/engine-connections/{name}/silent-period"
ENDPOINT = "/api/engine-connections/vps/silent-period"
APP = {"X-Ouroboros-Surface": "app", "X-Ouroboros-Actor": "owner"}  # the app's own Settings page
ROW = {"name": "vps", "label": "Build box", "ssh_host": "ops@build.invalid", "trusted": True}
PAIR = {"store": "store-build-1", "principal": "SHA256:test-host-key/1000"}
TRUSTED = {CONNECTIONS: [ROW], TRUST: json.dumps({"vps": PAIR})}
SUBJECT = {"ssh_host": ROW["ssh_host"], "engine_home": DEFAULT_ENGINE_HOME, **PAIR}
REF = remote_ref({"connection": "vps", **SUBJECT, "remote_root": "/srv/work"})  # what a session's record keeps
FULL = dict.fromkeys((CONNECTIONS, TRUST, PERIODS), "test-token")


def _choice(period: int = 7200, **subject) -> str:
    """The key's text with one choice for ``vps``, as its writer saves it."""
    return json.dumps({"vps": {"period_sec": period, "subject": {**SUBJECT, **subject}}}, sort_keys=True,
                      separators=(",", ":"))


def _seed(path, document) -> None:
    path.write_text(json.dumps(document), encoding="utf-8")


def _disk(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _chosen(path) -> dict:
    """The saved choices; ``{}`` when there is none, an absent key included."""
    return json.loads(_disk(path).get(PERIODS) or "{}")


@pytest.fixture
def engines(isolated_settings, monkeypatch):
    """A temporary settings file; no row, trust or choice comes from this process's environment."""
    for key in (CONNECTIONS, TRUST, PERIODS):
        monkeypatch.delenv(key, raising=False)
    return isolated_settings


def _client(monkeypatch, path) -> TestClient:
    from ouroboros.gateway import settings
    from ouroboros.gateway.engine_connections import engine_connection_routes

    app = settings_app(monkeypatch, path)
    app.routes.append(Route("/api/settings", settings.api_settings_get, methods=["GET"]))
    app.routes.extend(route for route in engine_connection_routes() if route.path.endswith("/silent-period"))
    return TestClient(app)


def _read(client):
    """A Settings read and the read tokens of the three keys a choice names."""
    shown = client.get("/api/settings", headers=APP).json()
    return shown, {key: shown["_meta"]["tokens"][key] for key in (CONNECTIONS, TRUST, PERIODS)}


def _choose(client, period, tokens, name="vps"):
    return client.post(f"/api/engine-connections/{name}/silent-period",
                       json={"period_sec": period, "if_unchanged": tokens}, headers=APP)


def test_a_chosen_period_is_saved_for_the_trusted_subject_and_a_stale_read_cannot_replace_it(engines, monkeypatch):
    from ouroboros import remote_engines
    from ouroboros import remote_session_policy as policy

    _seed(engines, TRUSTED)
    client = _client(monkeypatch, engines)
    shown, tokens = _read(client)
    assert PERIODS not in shown and shown["_meta"]["engine_silent_periods"] == {"vps": 900}  # bindings unshown
    saved = _choose(client, 7200, tokens)
    assert assert_bound(WRITER, saved) == "EngineSilentPeriodResponse" and saved.json() == {"period_sec": 7200}
    assert _chosen(engines) == {"vps": {"period_sec": 7200, "subject": SUBJECT}}
    assert remote_engines.normalize_engine_connections(_disk(engines)[CONNECTIONS])[0] == [ROW]
    assert json.loads(_disk(engines)[TRUST]) == {"vps": PAIR}  # the rows and the trust stay as they were
    assert _read(client)[0]["_meta"]["engine_silent_periods"] == {"vps": 7200}
    assert policy.silent_period_sec(REF) == 7200

    stale = _choose(client, 14400, tokens)  # the read taken before that choice
    assert assert_bound(WRITER, stale) == "SettingsWriteRefusal"
    assert (stale.status_code, stale.json()["code"], stale.json()["saved"]) == (
        409, "settings_changed_elsewhere", False)
    assert _chosen(engines)["vps"]["period_sec"] == 7200

    back = _choose(client, 900, _read(client)[1])  # the default is the absence of a choice
    assert back.status_code == 200 and back.json() == {"period_sec": 900}
    assert _chosen(engines) == {} and policy.silent_period_sec(REF) == 900
    before = engines.read_bytes()
    assert _choose(client, 900, _read(client)[1]).status_code == 200 and engines.read_bytes() == before  # no write

    events = [json.loads(line) for line in (engines.parent / "logs" / "events.jsonl").read_text().splitlines()]
    pressed = [event["period_sec"] for event in events if event.get("action") == "engine_silent_period"]
    assert pressed == [7200, 900, 900]  # each accepted press, a no-change one included; the stale one none
    changes = [event["changes"] for event in events if event.get("action") == "settings_changed"]
    assert [change[PERIODS] for change in changes] == [{"withheld": "structure"}] * 2
    assert PAIR["store"] not in json.dumps(events)  # the record never carries the subject a choice binds


@pytest.mark.parametrize("body", [
    {"period_sec": 7200}, {"if_unchanged": FULL}, {"period_sec": 7200, "if_unchanged": FULL, "engine": "vps"},
    {"period_sec": 1800, "if_unchanged": FULL}, {"period_sec": "7200", "if_unchanged": FULL},
    {"period_sec": 7200.0, "if_unchanged": FULL}, {"period_sec": True, "if_unchanged": FULL},
    {"period_sec": 7200, "if_unchanged": None}, {"period_sec": 7200, "if_unchanged": {CONNECTIONS: "t", TRUST: "t"}},
    {"period_sec": 7200, "if_unchanged": {**FULL, PERIODS: ""}},
    {"period_sec": 7200, "if_unchanged": {**FULL, "TOTAL_BUDGET": "test-token"}},
])
def test_a_malformed_choice_is_refused_before_the_document_is_read(engines, monkeypatch, body):
    _seed(engines, TRUSTED)
    before = engines.read_bytes()
    refused = _client(monkeypatch, engines).post(ENDPOINT, json=body, headers=APP)
    assert assert_bound(WRITER, refused) == "SettingsWriteRefusal"
    assert (refused.status_code, refused.json()["code"], refused.json()["saved"]) == (
        400, "silent_period_invalid", False)
    assert engines.read_bytes() == before


def test_a_body_that_is_no_object_and_an_unknown_engine_save_nothing(engines, monkeypatch):
    _seed(engines, TRUSTED)
    before, client = engines.read_bytes(), _client(monkeypatch, engines)
    for content in (b"", b"[]", b"{", b"null"):
        refused = client.post(ENDPOINT, content=content, headers={**APP, "content-type": "application/json"})
        assert (refused.status_code, refused.json()["code"]) == (400, "silent_period_invalid"), content
    unknown = _choose(client, 7200, _read(client)[1], name="other")
    assert assert_bound(WRITER, unknown) == "SettingsWriteRefusal"
    assert (unknown.status_code, unknown.json()["code"], unknown.json()["saved"]) == (
        404, "engine_connection_unknown", False)
    assert engines.read_bytes() == before


@pytest.mark.parametrize("launch_only", [False, True])
def test_read_tokens_and_save_use_the_same_document_even_with_a_lagging_runtime(engines, monkeypatch, launch_only):
    from ouroboros import remote_engines
    from ouroboros.gateway import owner_settings

    if launch_only:
        monkeypatch.setenv(CONNECTIONS, json.dumps([ROW]))
    _seed(engines, {TRUST: TRUSTED[TRUST]} if launch_only else TRUSTED)
    rows = remote_engines.engine_connection_rows
    monkeypatch.setattr(remote_engines, "engine_connection_rows", lambda settings=None: [] if settings is None
                        else rows(settings))
    client = _client(monkeypatch, engines)
    shown, tokens = _read(client)
    assert shown["_meta"]["engine_silent_periods"] == {"vps": 900}

    read = owner_settings._owner_read_settings_raw
    source_reads = []

    def count_read(*args, **kwargs):
        if kwargs.get("strict") and kwargs.get("document_out") is not None:
            source_reads.append(True)
        return read(*args, **kwargs)

    monkeypatch.setattr(owner_settings, "_owner_read_settings_raw", count_read)
    response = _choose(client, 3600, tokens)
    assert response.status_code == 200 and response.json() == {"period_sec": 3600}
    assert len(source_reads) == 1
    assert _chosen(engines) == {"vps": {"period_sec": 3600, "subject": SUBJECT}}
    if launch_only:
        assert CONNECTIONS not in _disk(engines)  # a period write cannot author the operator's row


@pytest.mark.parametrize("next_host", [None, "ops@other.invalid"])
def test_a_changed_launch_row_invalidates_the_read_before_classifying_the_engine(engines, monkeypatch, next_host):
    _seed(engines, {TRUST: TRUSTED[TRUST]})
    monkeypatch.setenv(CONNECTIONS, json.dumps([ROW]))
    before, client = engines.read_bytes(), _client(monkeypatch, engines)
    _, old_tokens = _read(client)

    if next_host is None:
        monkeypatch.delenv(CONNECTIONS)
    else:
        monkeypatch.setenv(CONNECTIONS, json.dumps([{**ROW, "ssh_host": next_host}]))
    refused = _choose(client, 7200, old_tokens)
    assert assert_bound(WRITER, refused) == "SettingsWriteRefusal"
    assert (refused.status_code, refused.json()["code"], refused.json()["saved"]) == (
        409, "settings_changed_elsewhere", False)
    assert engines.read_bytes() == before

    shown, fresh_tokens = _read(client)
    if next_host is None:
        assert shown["_meta"]["engine_silent_periods"] == {}
        missing = _choose(client, 7200, fresh_tokens)
        assert (missing.status_code, missing.json()["code"], missing.json()["saved"]) == (
            404, "engine_connection_unknown", False)
        assert engines.read_bytes() == before
    else:
        assert shown["_meta"]["engine_silent_periods"] == {"vps": 900}
        assert _choose(client, 7200, fresh_tokens).status_code == 200
        assert _chosen(engines) == {"vps": {"period_sec": 7200, "subject": {**SUBJECT, "ssh_host": next_host}}}


def test_losing_the_launch_row_during_pruning_does_not_acknowledge_a_discarded_choice(engines, monkeypatch):
    from ouroboros import remote_session_policy as policy

    _seed(engines, {TRUST: TRUSTED[TRUST]})
    monkeypatch.setenv(CONNECTIONS, json.dumps([ROW]))
    before, client = engines.read_bytes(), _client(monkeypatch, engines)
    _, tokens = _read(client)
    prune = policy.prune_silent_periods

    def lose_launch(document, stored, unset):
        assert _chosen(engines) == {} and json.loads(document[PERIODS])["vps"]["period_sec"] == 7200
        monkeypatch.delenv(CONNECTIONS)
        return prune(document, stored, unset)

    monkeypatch.setattr(policy, "prune_silent_periods", lose_launch)
    refused = _choose(client, 7200, tokens)
    assert (refused.status_code, refused.json()["code"], refused.json()["saved"]) == (
        409, "settings_changed_elsewhere", False)
    assert engines.read_bytes() == before


def test_an_unreadable_projection_is_omitted_and_never_exposes_the_binding(engines, monkeypatch):
    from ouroboros import remote_session_policy as policy

    _seed(engines, {**TRUSTED, PERIODS: _choice(7200)})
    client = _client(monkeypatch, engines)
    assert _read(client)[0]["_meta"]["engine_silent_periods"] == {"vps": 7200}

    def unreadable(*_args, **_kwargs):
        raise RuntimeError("projection fault")

    monkeypatch.setattr(policy, "engine_silent_periods", unreadable)
    shown, tokens = _read(client)
    assert PERIODS not in shown and "engine_silent_periods" not in shown["_meta"]
    assert tokens[PERIODS]  # an opaque read token carries no bindings

    engines.write_bytes(b"{")
    shown, unreadable_tokens = _read(client)
    assert shown["_meta"]["unreadable"] is True and "engine_silent_periods" not in shown["_meta"]
    refused = _choose(client, 7200, unreadable_tokens)
    assert (refused.status_code, refused.json()["code"], refused.json()["saved"]) == (409, "settings_unreadable", False)
    assert engines.read_bytes() == b"{"


def test_only_the_trust_the_document_saved_lets_a_period_be_chosen_and_a_busy_document_saves_nothing(
        engines, monkeypatch):
    import ouroboros.config as config
    from ouroboros.gateway import owner_settings

    client = _client(monkeypatch, engines)
    for document, environment in (({CONNECTIONS: [{**ROW, "trusted": False}], TRUST: TRUSTED[TRUST]}, ""),
                                  ({CONNECTIONS: [ROW]}, TRUSTED[TRUST])):  # a trust only the environment holds
        _seed(engines, document)
        if environment:
            monkeypatch.setenv(TRUST, environment)
        shown, tokens = _read(client)
        assert shown["_meta"]["engine_silent_periods"] == {}
        refused = _choose(client, 7200, tokens)
        assert assert_bound(WRITER, refused) == "SettingsWriteRefusal"
        assert (refused.status_code, refused.json()["code"]) == (409, "settings_precondition_failed")
        assert PERIODS not in _disk(engines)
    monkeypatch.delenv(TRUST)

    _seed(engines, TRUSTED)
    tokens = _read(client)[1]
    monkeypatch.setattr(config, "get_settings_document_lock_timeout_sec", lambda: 1)
    assert owner_settings._settings_document_lock.acquire(timeout=5)
    try:
        busy = _choose(client, 7200, tokens)
    finally:
        owner_settings._settings_document_lock.release()
    assert assert_bound(WRITER, busy) == "SettingsWriteRefusal"
    assert (busy.status_code, busy.json()["code"], busy.json()["saved"]) == (503, "settings_busy", False)
    assert PERIODS not in _disk(engines)


def test_the_generic_save_neither_writes_nor_resets_a_choice_and_a_reset_of_the_trust_drops_it(engines, monkeypatch):
    from ouroboros import remote_session_policy as policy

    _seed(engines, {**TRUSTED, PERIODS: _choice(7200)})
    client = _client(monkeypatch, engines)
    forged = client.post("/api/settings", json={PERIODS: _choice(14400)}, headers=APP)
    assert forged.status_code == 200, forged.text
    assert forged.json()["ignored_keys"] == {PERIODS: WRITER}  # it names the key's one writer
    reset = client.post("/api/settings", json={"unset": [PERIODS]}, headers=APP)
    assert (reset.status_code, reset.json()["saved"]) == (400, False)
    ordinary = client.post("/api/settings", json={"TOTAL_BUDGET": 25}, headers=APP)
    assert ordinary.status_code == 200, ordinary.text
    assert _chosen(engines) == {"vps": {"period_sec": 7200, "subject": SUBJECT}}
    assert policy.silent_period_sec(REF) == 7200

    reset_trust = client.post("/api/settings", json={"unset": [TRUST]}, headers=APP)
    assert reset_trust.status_code == 200, reset_trust.text
    assert json.loads(_disk(engines).get(TRUST) or "{}") == {} and _chosen(engines) == {}
    assert policy.silent_period_sec(REF) == 900 and _read(client)[0]["_meta"]["engine_silent_periods"] == {}


MOVES = {
    "moved": {CONNECTIONS: [{**ROW, "ssh_host": "ops@other.invalid"}]},
    "rehomed": {CONNECTIONS: [{**ROW, "engine_home": "/srv/engine"}]},
    "untrusted": {CONNECTIONS: [{**ROW, "trusted": False}]},
    "removed": {CONNECTIONS: []},
    "reproved": {TRUST: json.dumps({"vps": {**PAIR, "principal": "SHA256:other-host-key/1000"}})},
    "unrelated": {"TOTAL_BUDGET": 25},
}


@pytest.mark.parametrize("writer", ["save_settings", "owner_update", "packaged_cli"])
@pytest.mark.parametrize("move", sorted(MOVES))
def test_every_writer_keeps_a_choice_only_while_its_engine_keeps_that_subject(engines, writer, move):
    from ouroboros import config, packaged_cli
    from ouroboros import remote_session_policy as policy
    from ouroboros.gateway.owner_settings import (
        _owner_update_settings,
        fields_on_saved_document,
        settings_document_mutation,
    )

    _seed(engines, {**TRUSTED, PERIODS: _choice(7200)})
    whole = {**_disk(engines), **MOVES[move]}
    if writer == "owner_update":
        with settings_document_mutation():
            _owner_update_settings(fields_on_saved_document(MOVES[move]))
    elif writer == "save_settings":
        config.save_settings(whole)
    else:
        packaged_cli._save_settings(engines, whole)
    kept = move == "unrelated"
    assert _chosen(engines) == ({"vps": {"period_sec": 7200, "subject": SUBJECT}} if kept else {})
    assert policy.silent_period_sec(REF) == (7200 if kept else 900)


def test_a_reset_drops_a_choice_even_where_a_launch_input_shows_the_same_engine(engines, monkeypatch):
    from ouroboros import remote_session_policy as policy

    monkeypatch.setenv(CONNECTIONS, json.dumps([ROW]))  # the operator's rows; the document saves only the trust
    stored = {TRUST: TRUSTED[TRUST], PERIODS: _choice(7200)}
    _seed(engines, stored)
    assert policy.silent_period_sec(REF) == 7200  # the rows as the loader reads them, with the launch inputs
    assert policy.prune_silent_periods(dict(stored), stored) == stored  # an ordinary write keeps the choice
    monkeypatch.setenv(TRUST, TRUSTED[TRUST])  # an identical trust map in the environment never stands in
    for reset in ((CONNECTIONS,), (TRUST,)):
        assert json.loads(policy.prune_silent_periods(dict(stored), stored, reset)[PERIODS]) == {}, reset
    assert json.loads(policy.prune_silent_periods({PERIODS: stored[PERIODS]}, stored)[PERIODS]) == {}  # trust left out


def test_a_later_trust_of_the_same_engine_starts_from_the_default(engines, monkeypatch):
    from ouroboros import remote_engines
    from ouroboros import remote_session_policy as policy

    _seed(engines, {**TRUSTED, PERIODS: _choice(7200)})
    client = _client(monkeypatch, engines)
    untrusted = client.post("/api/settings", json={CONNECTIONS: [{**ROW, "trusted": False}]}, headers=APP)
    assert untrusted.status_code == 200, untrusted.text
    assert json.loads(_disk(engines)[TRUST]) == {} and _chosen(engines) == {}
    live = {"ssh_host": ROW["ssh_host"], "engine_home": DEFAULT_ENGINE_HOME, **PAIR}  # the tunnel proves the pair
    monkeypatch.setattr(remote_engines, "published", lambda name, root=None: dict(live) if name == "vps" else None)
    trusted = client.post("/api/settings", json=TRUSTED, headers=APP)
    assert trusted.status_code == 200, trusted.text
    assert json.loads(_disk(engines)[TRUST]) == {"vps": PAIR} and _chosen(engines) == {}
    assert _read(client)[0]["_meta"]["engine_silent_periods"] == {"vps": 900}
    assert policy.silent_period_sec(REF) == 900


def test_a_new_start_reads_the_choice_now_only_for_the_exact_subject_the_document_trusts(engines, monkeypatch):
    from ouroboros import config, route_choice
    from ouroboros import remote_session_policy as policy
    from ouroboros.settings_integrity import task_settings_scope, task_settings_snapshot

    _seed(engines, {**TRUSTED, PERIODS: _choice(7200)})
    assert policy.silent_period_sec(REF) == 7200
    assert policy.silent_period_sec({**REF, "remote_root": "/srv/other"}) == 7200  # the root is no part of it
    for key in ("connection", "ssh_host", "engine_home", "store", "principal"):
        assert policy.silent_period_sec({**REF, key: "other"}) == 900, key
        assert policy.silent_period_sec({name: part for name, part in REF.items() if name != key}) == 900, key
    for ref in (None, {}, "vps", [REF]):
        assert policy.silent_period_sec(ref) == 900

    for document in ({**TRUSTED, PERIODS: _choice(7200, store="store-build-2")},  # chosen for another store
                     {**TRUSTED, PERIODS: json.loads(_choice(7200))},  # a saved choice is JSON text
                     {CONNECTIONS: [{**ROW, "trusted": False}], TRUST: TRUSTED[TRUST], PERIODS: _choice(7200)},
                     {CONNECTIONS: [ROW], TRUST: json.dumps({"vps": PAIR["store"]}), PERIODS: _choice(7200)},
                     {CONNECTIONS: [{**ROW, "ssh_host": "ops@other.invalid"}], TRUST: TRUSTED[TRUST],
                      PERIODS: _choice(7200)},
                     {CONNECTIONS: [], TRUST: TRUSTED[TRUST], PERIODS: _choice(7200)}, TRUSTED):
        _seed(engines, document)
        assert policy.silent_period_sec(REF) == 900, document
    _seed(engines, {CONNECTIONS: [ROW], PERIODS: _choice(7200)})
    monkeypatch.setenv(TRUST, TRUSTED[TRUST])  # a trust only the environment holds is no saved proof
    assert policy.silent_period_sec(REF) == 900
    monkeypatch.delenv(TRUST)
    engines.write_text("{", encoding="utf-8")
    assert policy.silent_period_sec(REF) == 900  # an unreadable document is the default, never an error

    _seed(engines, TRUSTED)
    without = config.load_settings()
    _seed(engines, {**TRUSTED, PERIODS: _choice(7200)})
    with_choice = config.load_settings()
    for snapshot, document, expected in ((without, {**TRUSTED, PERIODS: _choice(7200)}, 7200),
                                         (with_choice, TRUSTED, 900)):
        _seed(engines, document)
        with task_settings_scope(task_settings_snapshot(snapshot, {})), \
                route_choice.live_route_scope(read_only_settings=snapshot):
            assert policy.silent_period_sec(REF) == expected  # the document now, never a task's or a route's view


@pytest.mark.parametrize("raw", [
    "not json", "[]", "7200", json.dumps({"vps": 7200}), _choice(1800), _choice(900),  # only longer ones are kept
    json.dumps({"vps": {"period_sec": 7200}}), json.dumps({"vps": {"period_sec": True, "subject": SUBJECT}}),
    json.dumps({"vps": {"period_sec": 7200.0, "subject": SUBJECT}}),
    json.dumps({"vps": {"period_sec": 7200, "subject": {**SUBJECT, "store": ""}}}),
    json.dumps({"vps": {"period_sec": 7200, "subject": {**SUBJECT, "root": "/srv"}}}),
    json.dumps({"vps": {"period_sec": 7200, "subject": SUBJECT, "note": "kept"}}),
    json.dumps({"vps": {"period_sec": 7200, "subject": SUBJECT}, "spare": {"period_sec": 60, "subject": SUBJECT}}),
])
def test_a_malformed_saved_value_grants_no_choice(engines, raw):
    from ouroboros import remote_session_policy as policy

    _seed(engines, {**TRUSTED, PERIODS: raw})
    assert policy.silent_period_sec(REF) == 900
    assert policy.engine_silent_periods(_disk(engines)) == {"vps": 900}


def test_the_contract_pins_the_choices_the_effect_and_the_session_facts():
    import typing

    from ouroboros import remote_deadline
    from ouroboros import remote_session_policy as policy
    from ouroboros.gateway import engine_connection_contracts as contracts
    from ouroboros.settings_scales import IMMEDIATE_SETTINGS, setting_effect

    assert policy.period_choices() == (remote_deadline.PERIOD_SEC, 3600, 7200, 14400) == (900, 3600, 7200, 14400)
    assert setting_effect(PERIODS) == "now" and PERIODS not in IMMEDIATE_SETTINGS  # new starts read it; no snapshot
    facts = typing.get_type_hints(contracts.RemoteSessionFacts)
    assert set(typing.get_args(facts["bound_at"])) == {float, type(None)} and facts["deadline_origin"] is str
    assert set(typing.get_type_hints(contracts.EngineSilentPeriodRequest)) == {"period_sec", "if_unchanged"}
    assert typing.get_type_hints(contracts.EngineSilentPeriodResponse) == {"period_sec": int}
