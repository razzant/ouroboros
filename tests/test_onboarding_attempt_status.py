"""GET /api/onboarding/complete?attempt=<id> — reading back ONE completion attempt (#682).

The wizard makes the attempt id before it sends the completion, so it can still ask about
its own save when the answer is lost or outlives the writer bound (503
``settings_save_timeout``, ``saved: null``). The readiness probe cannot answer that: an
install whose older provider is still on disk passes it whatever happened to this save.

The server answers from two facts: the settings document names the attempt whose
completion write it holds (same write as the completion fact), and this process remembers
how the runs it served ended, around the writer's own ``CommitBoundary``. These tests drive
the REAL completion transaction against an isolated settings file.
"""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict

import pytest
from tests.test_onboarding_connections import CODE, _entry, cards, skills as skills
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.settings_setup_contract import ONBOARDING_ATTEMPT_KEY, ONBOARDING_COMPLETED_KEY
from tests._task_settings_helpers import assisted_update as assisted_update
from tests.test_onboarding_complete_endpoint import WIZARD_PAYLOAD
from tests.test_onboarding_complete_endpoint import onboarding as onboarding  # noqa: F401  (the real-write fixture)

ATTEMPT_A = "a" * 32
ATTEMPT_B = "b" * 32
ATTEMPT_C = "c" * 32
API_ONLY = {**WIZARD_PAYLOAD, "subscriptionsConnected": False}


@pytest.fixture
def wizard(onboarding, monkeypatch):  # noqa: F811
    """The completion POST and the attempt GET over the same isolated settings file."""
    from ouroboros.gateway import onboarding as gw_onboarding
    from ouroboros.gateway import onboarding_host

    monkeypatch.setattr(onboarding_host, "_runs", OrderedDict())  # this process's memory starts empty
    app = Starlette(routes=[
        Route("/api/onboarding/complete", endpoint=gw_onboarding.api_onboarding_complete, methods=["POST"]),
        Route("/api/onboarding/complete", endpoint=onboarding_host.api_onboarding_attempt, methods=["GET"]),
    ])
    app.state.drive_root = onboarding.settings_path.parent
    app.state.repo_dir = onboarding.settings_path.parent / "repo"
    with TestClient(app) as client:
        onboarding.wizard = client
        yield onboarding


def _post(wizard, attempt, **extra):
    return wizard.wizard.post("/api/onboarding/complete", json={**API_ONLY, "attempt_id": attempt, **extra})


def _read(wizard, attempt):
    response = wizard.wizard.get("/api/onboarding/complete", params={"attempt": attempt})
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def _wedge(monkeypatch, target, name):
    """Hold ``target.name`` until released; ``started``/``finished`` say where the episode is."""
    original = getattr(target, name)
    gate = {"release": threading.Event(), "started": threading.Event(), "finished": threading.Event()}

    def held(*args, **kwargs):
        gate["started"].set()
        gate["release"].wait(10)
        try:
            return original(*args, **kwargs)
        finally:
            gate["finished"].set()

    monkeypatch.setattr(target, name, held)
    return gate


def _wait_until(predicate, seconds=10.0):
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, "the abandoned episode did not finish"
        time.sleep(0.02)


def test_the_completion_write_carries_the_attempt_and_its_receipt_reads_back(wizard):
    response = _post(wizard, ATTEMPT_A)
    assert response.status_code == 200, response.text
    saved = wizard.saved()
    assert saved[ONBOARDING_ATTEMPT_KEY] == ATTEMPT_A and saved[ONBOARDING_COMPLETED_KEY]
    # The receipt is the attempt's own success envelope, byte-identical to the reply it replaces.
    assert _read(wizard, ATTEMPT_A) == {"saved": True, "receipt": response.json()}


def test_a_provider_saved_before_this_attempt_never_confirms_it(wizard):
    """The old Check status accepted the readiness 204. Here an existing install is READY (its earlier
    completion and provider are on disk), and the attempt that never reached the writer stays unknown."""
    from ouroboros.server_runtime import has_startup_ready_provider

    assert _post(wizard, ATTEMPT_A).status_code == 200
    assert has_startup_ready_provider(wizard.saved()), "the readiness probe would answer 204 here"
    assert _read(wizard, ATTEMPT_B) == {"saved": None}
    assert wizard.saved()[ONBOARDING_ATTEMPT_KEY] == ATTEMPT_A, "reading wrote nothing"


def test_a_save_that_outlives_its_wait_reads_unknown_then_stored_then_its_receipt(wizard, monkeypatch):
    """Before the commit the read stays unknown without claiming failure; after it the save is stored
    while its post-commit steps still run; only the finished episode yields the receipt."""
    import ouroboros.config as config
    import ouroboros.gateway.onboarding as gw_onboarding
    import ouroboros.gateway.settings as gw_settings

    monkeypatch.setattr(config, "get_settings_document_lock_timeout_sec", lambda: 0.2)
    before_commit = _wedge(monkeypatch, gw_onboarding, "_owner_write_settings")  # the one completion write
    after_commit = _wedge(monkeypatch, gw_settings, "_apply_settings_save_side_effects")
    try:
        response = _post(wizard, ATTEMPT_A, OUROBOROS_RUNTIME_MODE="pro")
        assert response.status_code == 503 and response.json()["saved"] is None
        assert response.json()["code"] == "settings_save_timeout"
        assert before_commit["started"].wait(10) and not wizard.settings_path.exists()
        assert _read(wizard, ATTEMPT_A) == {"saved": None}

        before_commit["release"].set()
        assert after_commit["started"].wait(10)
        assert wizard.saved()[ONBOARDING_ATTEMPT_KEY] == ATTEMPT_A
        assert _read(wizard, ATTEMPT_A) == {"saved": True}, "stored; completion and restart not yet confirmed"
    finally:
        before_commit["release"].set()
        after_commit["release"].set()
    assert after_commit["finished"].wait(10)
    _wait_until(lambda: "receipt" in _read(wizard, ATTEMPT_A))
    body = _read(wizard, ATTEMPT_A)
    assert body["saved"] is True and body["receipt"]["ok"] is True
    # The confirmed restart requirement is the receipt's: this process keeps the mode it booted with.
    assert config.get_runtime_mode() != "pro"
    assert body["receipt"]["runtime_mode"] == "pro" and body["receipt"]["restart_required"] is True


def test_retry_then_the_late_first_attempt_cannot_confirm_the_retry(wizard, monkeypatch):
    """A stays in its writer; the retry B is refused while A holds the document, and A landing
    afterwards confirms A only. A later save from another tab replaces A in turn."""
    import ouroboros.config as config
    import ouroboros.gateway.onboarding as gw_onboarding

    monkeypatch.setattr(config, "get_settings_document_lock_timeout_sec", lambda: 0.2)
    first = _wedge(monkeypatch, gw_onboarding, "_owner_write_settings")  # A holds the document, uncommitted
    try:
        assert _post(wizard, ATTEMPT_A).json()["saved"] is None
        assert first["started"].wait(10)
        retry = _post(wizard, ATTEMPT_B, OUROBOROS_RUNTIME_MODE="pro")
        assert retry.status_code == 503, retry.text
        assert retry.json() == {"error": retry.json()["error"], "saved": False, "code": "settings_busy"}
    finally:
        first["release"].set()
    assert first["finished"].wait(10)
    _wait_until(lambda: "receipt" in _read(wizard, ATTEMPT_A))
    assert wizard.saved()["OUROBOROS_RUNTIME_MODE"] == "advanced", "A's draft landed, not B's"
    assert _read(wizard, ATTEMPT_B) == {"saved": False, "error": retry.json()["error"], "code": "settings_busy"}

    other_tab = _post(wizard, ATTEMPT_C, OUROBOROS_RUNTIME_MODE="pro")
    assert other_tab.status_code == 200, other_tab.text
    assert _read(wizard, ATTEMPT_A) == {"saved": None}, "A's write is no longer the settings document"
    assert _read(wizard, ATTEMPT_C)["receipt"]["runtime_mode"] == "pro"


def test_a_refusal_before_the_write_reads_back_as_nothing_saved(wizard, monkeypatch):
    import ouroboros.config as config

    monkeypatch.setattr(config, "_acquire_settings_lock", lambda timeout=2.0: None)
    response = _post(wizard, ATTEMPT_A)
    assert response.status_code == 503 and response.json()["code"] == "settings_locked"
    assert _read(wizard, ATTEMPT_A) == {"saved": False, "error": response.json()["error"], "code": "settings_locked"}
    assert not wizard.settings_path.exists()


def test_start_can_restore_the_access_an_unfinished_assisted_update_needs(wizard, assisted_update):
    """That Update can end back at a version that would use an older Fast on the new access. Start asks about it once,
    saves nothing meanwhile, and takes the answer only beside the same body and attempt."""
    from ouroboros.settings_tier_boot import RECOVERY_CODE, RECOVERY_FIELD

    asked = _post(wizard, ATTEMPT_A)
    offer = asked.json()
    assert offer.keys() == {"error", "saved", "code", "message", RECOVERY_FIELD}, asked.text
    assert (asked.status_code, offer["saved"], offer["code"]) == (409, False, RECOVERY_CODE)
    assert "OpenRouter" in offer["message"] and API_ONLY["OPENROUTER_API_KEY"] not in asked.text
    assert _read(wizard, ATTEMPT_A) == {"saved": False, "error": offer["error"], "code": RECOVERY_CODE}

    answer = {RECOVERY_FIELD: offer[RECOVERY_FIELD]}
    for other in (_post(wizard, ATTEMPT_B, **answer), _post(wizard, ATTEMPT_A, TOTAL_BUDGET=26.0, **answer)):
        assert (other.status_code, other.json()["code"]) == (409, RECOVERY_CODE), other.text
        assert other.json()[RECOVERY_FIELD] != offer[RECOVERY_FIELD]
    assert not wizard.settings_path.exists()

    started = _post(wizard, ATTEMPT_A, **answer)
    assert started.status_code == 200, started.text
    saved = wizard.saved()
    assert (saved["OPENROUTER_API_KEY"], saved[ONBOARDING_ATTEMPT_KEY]) == (API_ONLY["OPENROUTER_API_KEY"], ATTEMPT_A)
    assert RECOVERY_FIELD not in saved and offer[RECOVERY_FIELD] not in json.dumps(saved)
    assert _read(wizard, ATTEMPT_A) == {"saved": True, "receipt": started.json()}


@pytest.mark.parametrize("retired_economy", [False, True])
def test_providerless_start_clears_only_main_ultrafast_after_both_choices(wizard, assisted_update, retired_economy):
    from ouroboros.gateway.onboarding import _setup_read
    from ouroboros.model_slots import model_role_option
    from ouroboros.settings_setup_contract import TIERS_READ_FIELD, setup_tier_read_token
    from ouroboros.settings_tier_boot import CODE, RECOVERY_CODE, RECOVERY_FIELD

    key = "OUROBOROS_MODEL_PROCESSING_PREFERENCES"
    original = {key: {"main": "ultrafast", "light": "economy"}}
    if retired_economy:
        original = {key: {"main": "ultrafast"}, "OUROBOROS_PROCESSING_PREFERENCE": "economy",
                    "OUROBOROS_MODEL_LIGHT": "openai/gpt-6-luna"}
    older = json.dumps(original).encode()
    wizard.settings_path.write_bytes(older)
    kept = _post(wizard, ATTEMPT_A)
    assert kept.status_code == 400 and "Ultrafast" in kept.text, kept.text
    current, stored = _setup_read()
    guard = {TIERS_READ_FIELD: setup_tier_read_token(current, stored)}
    changed = _post(wizard, ATTEMPT_A, **{key: {"light": "standard"}, **guard})
    assert (changed.status_code, changed.json()["code"]) == (409, CODE), changed.text
    selected = {key: {"light": "economy"}, **guard}
    asked = _post(wizard, ATTEMPT_A, **selected)
    assert (asked.status_code, asked.json()["code"]) == (409, RECOVERY_CODE), asked.text
    assert wizard.settings_path.read_bytes() == older
    started = _post(wizard, ATTEMPT_A, **{**selected, RECOVERY_FIELD: asked.json()[RECOVERY_FIELD]})
    assert started.status_code == 200, started.text
    saved = wizard.saved()
    assert "main" not in json.loads(saved[key])
    current, _ = _setup_read()
    assert model_role_option(key, "light", settings=current) == "economy"
    assert saved["OPENROUTER_API_KEY"] == API_ONLY["OPENROUTER_API_KEY"]


def test_providerless_start_cannot_clear_main_ultrafast_for_an_unrelated_provider(wizard, assisted_update):
    from ouroboros.gateway.onboarding import _setup_read
    from ouroboros.settings_setup_contract import TIERS_READ_FIELD, setup_tier_read_token
    from ouroboros.settings_tier_boot import CODE

    key = "OUROBOROS_MODEL_PROCESSING_PREFERENCES"
    model = "anthropic::claude-sonnet-4-6"
    older = json.dumps({"OUROBOROS_MODEL": model, key: {"main": "ultrafast"}}).encode()
    wizard.settings_path.write_bytes(older)
    current, stored = _setup_read()
    reply = _post(wizard, ATTEMPT_A, **{"OUROBOROS_MODEL": model, key: {},
                                        TIERS_READ_FIELD: setup_tier_read_token(current, stored)})
    assert (reply.status_code, reply.json()["code"], reply.json()["saved"]) == (409, CODE, False), reply.text
    assert wizard.settings_path.read_bytes() == older


def test_a_start_answered_after_the_update_ended_saves_nothing(wizard, assisted_update):
    from ouroboros.settings_tier_boot import CODE, LATE_ANSWER, RECOVERY_FIELD
    from supervisor import update_merge

    answer = {RECOVERY_FIELD: _post(wizard, ATTEMPT_A).json()[RECOVERY_FIELD]}
    update_merge._update_tx_marker_path().unlink()
    late = _post(wizard, ATTEMPT_A, **answer)
    assert (late.status_code, late.json()) == (409, {"error": LATE_ANSWER, "saved": False, "code": CODE}), late.text
    assert not wizard.settings_path.exists()
    assert _post(wizard, ATTEMPT_A).status_code == 200


def test_a_start_that_only_asks_leaves_an_older_document_as_it_was(wizard, assisted_update):
    """An ordinary Start first saves the upgrades its document still owes. One that may only ask keeps every byte."""
    from ouroboros import config
    from ouroboros.settings_tier_boot import RECOVERY_CODE

    older = json.dumps({"TOTAL_BUDGET": 25.0}).encode()
    wizard.settings_path.write_bytes(older)
    asked = _post(wizard, ATTEMPT_A)
    assert (asked.status_code, asked.json()["code"]) == (409, RECOVERY_CODE), asked.text
    assert wizard.settings_path.read_bytes() == older
    config.load_settings(migrate=True)
    assert wizard.settings_path.read_bytes() != older  # the step it left alone


def test_a_failure_after_the_commit_reads_back_as_saved_with_its_stage(wizard, monkeypatch):
    import ouroboros.gateway.settings as gw_settings

    def broken(*_args, **_kwargs):
        raise RuntimeError("extension reload failed")

    monkeypatch.setattr(gw_settings, "_apply_settings_save_side_effects", broken)
    response = _post(wizard, ATTEMPT_A)
    assert response.status_code == 500 and response.json()["saved"] is True
    assert _read(wizard, ATTEMPT_A) == {"saved": True, "error": response.json()["error"], "post_commit_failed": "hot-reload"}


def test_an_attempt_this_process_did_not_serve_stays_stored_without_a_receipt(wizard, monkeypatch):
    """After a restart the document still names the attempt, but no receipt is invented for it."""
    from ouroboros.gateway import onboarding_host

    assert _post(wizard, ATTEMPT_A).status_code == 200
    monkeypatch.setattr(onboarding_host, "_runs", OrderedDict())
    assert _read(wizard, ATTEMPT_A) == {"saved": True}


def test_attempt_ids_are_validated_and_a_save_without_one_clears_the_older_id(wizard):
    bad = _post(wizard, "not an id")
    assert bad.status_code == 400 and bad.json()["saved"] is False
    assert not wizard.settings_path.exists()
    for query in ({}, {"attempt": ""}, {"attempt": "short"}, {"attempt": "x" * 129}):
        assert wizard.wizard.get("/api/onboarding/complete", params=query).status_code == 400, query

    assert _post(wizard, ATTEMPT_A).status_code == 200
    legacy = wizard.wizard.post("/api/onboarding/complete", json=API_ONLY)  # an older client sends no id
    assert legacy.status_code == 200, legacy.text
    assert wizard.saved()[ONBOARDING_ATTEMPT_KEY] == ""
    assert _read(wizard, ATTEMPT_A) == {"saved": None}, "the document no longer holds A's write"


def test_the_attempt_id_is_disk_only_and_no_generic_save_authors_or_clears_it(monkeypatch):
    import ouroboros.config as config
    from ouroboros.gateway.settings import _merge_settings_payload

    assert ONBOARDING_ATTEMPT_KEY in config.ENDPOINT_AUTHORED_SETTINGS
    assert ONBOARDING_ATTEMPT_KEY not in config.settings_env_keys()
    assert _merge_settings_payload({ONBOARDING_ATTEMPT_KEY: ATTEMPT_A}, {ONBOARDING_ATTEMPT_KEY: ""})[
        ONBOARDING_ATTEMPT_KEY] == ATTEMPT_A
    assert not _merge_settings_payload({}, {ONBOARDING_ATTEMPT_KEY: ATTEMPT_B}).get(ONBOARDING_ATTEMPT_KEY)
    monkeypatch.setenv(ONBOARDING_ATTEMPT_KEY, ATTEMPT_C)
    assert json.dumps(config.load_settings()).count(ATTEMPT_C) == 0, "an environment value never becomes the receipt"


def test_a_finish_that_only_asks_about_its_provider_has_recorded_no_card(
        onboarding, skills, monkeypatch, assisted_update):
    """An unfinished Update may need that provider, so the first reply is a question and leaves nothing behind. The
    Finish it allows records the card as ever, before its bytes land."""
    from ouroboros import skill_starter
    from ouroboros.settings_tier_boot import RECOVERY_CODE, RECOVERY_FIELD

    drive, saved, real = onboarding.settings_path.parent, [], cards._record_consent
    monkeypatch.setattr(cards, "_record_consent",
                        lambda *a, **k: saved.append(onboarding.settings_path.exists()) or real(*a, **k))
    monkeypatch.setattr(cards, "settle_later", lambda *_a: None)
    draft = {**WIZARD_PAYLOAD, "subscriptionsConnected": False, "connections": _entry()}
    asked = onboarding.client.post("/api/onboarding/complete", json=draft)
    assert (asked.status_code, asked.json()["code"]) == (409, RECOVERY_CODE), asked.text
    assert CODE not in asked.text and "1:abc" not in asked.text
    assert saved == [] and not skill_starter.marker_path(drive).exists() and not onboarding.settings_path.exists()
    answered = {**draft, RECOVERY_FIELD: asked.json()[RECOVERY_FIELD]}
    finished = onboarding.client.post("/api/onboarding/complete", json=answered)
    assert finished.status_code == 200, finished.text
    [record] = skill_starter.read_marker(drive)["connections"]
    assert (record["skill"], record["code"], saved) == ("demo", CODE, [False])
