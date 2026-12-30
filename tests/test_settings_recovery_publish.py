"""Publication-boundary race regressions for Update provider recovery under ``state.lock``.

Accounts (``POST /api/settings``) and Setup (``POST /api/onboarding/complete``) validate the
one-shot ``processing_recovery_token`` under ``settings.json.lock`` and then wait on
``<drive_root>/locks/state.lock`` inside ``settings_publication_boundary``. If Managed Update
leaves or rotates that bound pre-commit window during the wait, ``RecoveryRequest.revalidate_window``
refuses with 409 ``LATE_ANSWER`` before ``write_text_atomic`` lands any byte.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from threading import Event

import pytest

from ouroboros import config, provider_connections, skill_starter
from ouroboros import settings_tier_boot as boot
from supervisor import update_merge
from tests import _onboarding_shared, _task_settings_helpers
from tests import test_onboarding_attempt_status as attempt_status
from tests import test_onboarding_connections as card_tests
from tests import test_processing_tier_choice as main
from tests import test_settings_tier_boot_http as tier_http
from tests import test_subagents_fast_settings as agents

isolated_runtime = _task_settings_helpers.isolated_runtime
assisted_update = _task_settings_helpers.assisted_update
isolated_settings = tier_http.isolated_settings
no_marker = tier_http.no_marker
row_client = agents.row_client
onboarding = _onboarding_shared.onboarding
wizard = attempt_status.wizard
skills = card_tests.skills

KEY = tier_http.KEY
LANDED = tier_http.LANDED


def _seed_legacy_main_fast(path: Path) -> None:
    stored = {**json.loads(path.read_bytes()), main.ROLES: json.dumps({"main": "fast"})}
    path.write_text(json.dumps(stored), encoding="utf-8")
    revisions = provider_connections.plan_connection_revisions(None, {}, stored)["after"]
    proof = provider_connections.fast_payer(
        (stored["OUROBOROS_MODEL"], False), revisions=revisions, settings=stored, document=stored,
    )
    assert proof
    provider_connections.record_connection_revisions(
        stored, revisions, role_fast={"main": proof}, payload=path.read_bytes(),
    )


def _post_while_state_locked(monkeypatch, root: Path, send, transition):
    """Hold ``<root>/locks/state.lock`` so ``send()`` passes both pre-boundary ``spelled`` checks
    and physically contends on ``state.lock``, run ``transition()``, release ``state.lock``, and
    return the response."""
    from ouroboros import platform_layer

    lock_path = Path(root) / "locks" / "state.lock"
    real_acquire = platform_layer.acquire_exclusive_file_lock
    real_release = platform_layer.release_exclusive_file_lock
    held, seen, released, abort = Event(), Event(), Event(), Event()
    holder_err: list[BaseException] = []

    class _OnContention(dict):
        def update(self, *args, **kwargs):
            super().update(*args, **kwargs)
            if self.get("reason") == "contention" and not seen.is_set():
                seen.set()
                assert released.wait(5.0)

    outcome = _OnContention()

    def hold_and_transition():
        fd = real_acquire(lock_path, owner_aware_stale=True)
        assert fd is not None
        held.set()
        try:
            assert seen.wait(5.0)
            if not abort.is_set():
                transition()
        except BaseException as exc:  # pragma: no cover
            holder_err.append(exc)
        finally:
            real_release(lock_path, fd)
            released.set()

    def acquire_with_hook(path, *args, **kwargs):
        if Path(path) == lock_path and not seen.is_set():
            kwargs = {**kwargs, "outcome": outcome, "poll_sec": 0.001}
        return real_acquire(path, *args, **kwargs)

    worker = threading.Thread(target=hold_and_transition, daemon=True)
    worker.start()
    assert held.wait(5.0)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(platform_layer, "acquire_exclusive_file_lock", acquire_with_hook)
            response = send()
    finally:
        if not seen.is_set():
            abort.set()
            seen.set()
        worker.join(5.0)
    if holder_err:
        raise holder_err[0]
    assert seen.is_set() and not abort.is_set() and outcome.get("reason") == "acquired"
    return response


def _apply_update_transition(assisted_update, change: str) -> None:
    if change == "postcommit_head":
        assisted_update(phase="committing_assisted", head=LANDED)
    elif change == "postcommit_merge":
        assisted_update(phase="committing_assisted", merge_commit=LANDED)
    elif change == "postcommit_resume":
        assisted_update(phase="committing_assisted", postcommit_resume={"stage": "smoke"})
    elif change == "pending_boot_smoke":
        assisted_update(phase="pending_boot_smoke", merge_commit=LANDED)
    elif change == "rolling_back":
        assisted_update(phase="rolling_back")
    elif change == "orphan_rollback":
        assisted_update(assisted_recovery_hold="orphan_rollback_pending")
    elif change in ("aborted_with_boot_latch", "cancelled_unlinked"):
        update_merge._update_tx_marker_path().unlink()
    elif change == "new_attempt":
        assisted_update(attempt_id="second")
    else:  # pragma: no cover
        raise AssertionError(f"unknown transition {change!r}")


@pytest.mark.parametrize("change", [
    "postcommit_head",
    "postcommit_merge",
    "postcommit_resume",
    "pending_boot_smoke",
    "rolling_back",
    "orphan_rollback",
    "aborted_with_boot_latch",
    "cancelled_unlinked",
    "new_attempt",
])
def test_settings_recovery_refuses_when_update_changes_during_state_lock_wait(
    row_client, assisted_update, monkeypatch, change,
):
    client, path, app = row_client
    app.state.bind_host = "127.0.0.1"
    _seed_legacy_main_fast(path)
    if change == "aborted_with_boot_latch":
        status, tx = boot.read_marker()
        boot.begin(config.DATA_DIR, Event(), status, tx, tx["pre_update_sha"])
    before = tier_http._files()
    assert before[1] is not None
    token = tier_http._offered(tier_http._save(client, KEY))

    reply = _post_while_state_locked(
        monkeypatch,
        config.DATA_DIR,
        lambda: tier_http._save(client, KEY, token),
        lambda: _apply_update_transition(assisted_update, change),
    )

    tier_http._late(reply)
    assert tier_http._files() == before
    assert token in boot._recoveries.values()


def test_settings_recovery_commits_when_same_assisted_window_stays_open_under_state_lock(
    row_client, assisted_update, monkeypatch,
):
    client, path, app = row_client
    app.state.bind_host = "127.0.0.1"
    _seed_legacy_main_fast(path)
    token = tier_http._offered(tier_http._save(client, KEY))

    reply = _post_while_state_locked(
        monkeypatch,
        config.DATA_DIR,
        lambda: tier_http._save(client, KEY, token),
        lambda: assisted_update(phase="committing_assisted"),
    )

    assert reply.status_code == 200, reply.text
    doc, proofs = tier_http._settings_state()
    assert doc["OPENROUTER_API_KEY"] == KEY["OPENROUTER_API_KEY"]
    assert json.loads(doc[main.ROLES])["main"] == "fast"
    assert "_role_acceleration" not in doc and "main" not in proofs
    assert token not in boot._recoveries.values()


def test_recovery_revalidation_requires_nonempty_bound_window_and_fresh_second_spelled_pass(
    row_client, assisted_update, monkeypatch,
):
    from ouroboros import review_pool_receipts

    client, path, _app = row_client
    with pytest.raises(boot.ProcessingUpdatePending) as unbound:
        boot.RecoveryRequest("settings", {**KEY, boot.RECOVERY_FIELD: "x"}).revalidate_window(config.DATA_DIR)
    assert str(unbound.value) == boot.LATE_ANSWER

    stored = {**json.loads(path.read_bytes()), "OUROBOROS_MODEL_VISION": "claudexor::codex=a",
              main.ROLES: json.dumps({"vision": "fast"})}
    path.write_text(json.dumps(stored), encoding="utf-8")
    edit = {"OUROBOROS_MODEL_VISION": "claudexor::codex=b"}
    before = tier_http._files()
    token = tier_http._offered(tier_http._save(client, edit), "Codex subscription")

    real_persist = review_pool_receipts.persist_write_receipts
    monkeypatch.setattr(
        review_pool_receipts, "persist_write_receipts",
        lambda *a, **k: (update_merge._update_tx_marker_path().unlink(), real_persist(*a, **k))[1],
    )
    tier_http._late(tier_http._save(client, edit, token))
    assert tier_http._files() == before
    assert token in boot._recoveries.values()


@pytest.mark.parametrize("change", [
    "postcommit_head",
    "pending_boot_smoke",
    "cancelled_unlinked",
    "new_attempt",
])
def test_setup_start_recovery_withdraws_card_and_writes_nothing_if_update_changes_under_state_lock(
    wizard, skills, monkeypatch, assisted_update, change,
):
    drive = wizard.settings_path.parent
    revisions_path = drive / "state" / "connection_revisions.json"
    draft = {**attempt_status.API_ONLY, "attempt_id": attempt_status.ATTEMPT_A, "connections": card_tests._entry()}

    asked = wizard.wizard.post("/api/onboarding/complete", json=draft)
    assert (asked.status_code, asked.json()["code"]) == (409, boot.RECOVERY_CODE), asked.text
    token = asked.json()[boot.RECOVERY_FIELD]
    assert not wizard.settings_path.exists() and not revisions_path.exists()

    seen_during_lock = []

    def transition_during_lock():
        seen_during_lock.append((
            wizard.settings_path.exists(),
            len(skill_starter.read_marker(drive).get("connections") or ()),
        ))
        _apply_update_transition(assisted_update, change)

    reply = _post_while_state_locked(
        monkeypatch,
        drive,
        lambda: wizard.wizard.post("/api/onboarding/complete", json={**draft, boot.RECOVERY_FIELD: token}),
        transition_during_lock,
    )

    assert seen_during_lock == [(False, 1)]
    tier_http._late(reply)
    assert not wizard.settings_path.exists() and not revisions_path.exists()
    assert (skill_starter.read_marker(drive).get("connections") or []) == []
    assert card_tests.cards.awaited_code_digest(drive, "demo") is None
    assert attempt_status._read(wizard, attempt_status.ATTEMPT_A) == {
        "saved": False, "error": boot.LATE_ANSWER, "code": boot.CODE,
    }
    assert token in boot._recoveries.values()
