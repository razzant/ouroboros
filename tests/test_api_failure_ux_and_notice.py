"""Targeted tests for Commit C5: generalized API refusal Main notice, Settings/Costs SSOT, and recovery hints."""
from __future__ import annotations

import json

import pytest

from ouroboros import (
    host_notice,
    llm_substitution,
    loop_transport,
    route_health,
    serving_preferences as sp,
)


@pytest.fixture
def isolated_root(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    monkeypatch.setenv(
        "OUROBOROS_CONNECTIONS",
        json.dumps([{"kind": "openrouter", "name": "or-anth", "label": "Claude credits", "api_key": "sk-or-test"}]),
    )
    route_health._CACHE.clear()
    sp._MEMO.clear()
    return root


def test_announce_api_connection_refusal_dedups_episode_and_respects_fixed_org_key(isolated_root, monkeypatch):
    enqueued: list[dict] = []
    monkeypatch.setattr(
        "supervisor.terminal_delivery.enqueue_terminal_delivery_outcome",
        lambda root, payload, event_queue=None: enqueued.append(dict(payload)),
    )
    monkeypatch.setattr("supervisor.schedule_notes.owner_chat_id", lambda root: 12345)

    # Active refusal episode on named OpenRouter connection.
    route_health.record_connection_refusal(
        isolated_root,
        provider="openrouter",
        connection="or-anth",
        connection_revision="api:openrouter@or-anth#rev1",
        status_code=402,
        words="This key has no credits left",
        upstream=[["Anthropic", 400]],
        model="openrouter@or-anth::anthropic/claude-opus-5.5",
        now="2026-12-09T11:00:00+00:00",
    )
    monkeypatch.setattr(
        "ouroboros.route_health._current_revision_for_id",
        lambda provider, conn: "api:openrouter@or-anth#rev1",
    )

    # Owner-managed key -> check_api_connection step; phrase carries connection_display + bounded reason!
    ok1 = llm_substitution.announce_api_connection_refusal(
        isolated_root,
        model="openrouter@or-anth::anthropic/claude-opus-5.5",
        failure={"model": "openrouter@or-anth::anthropic/claude-opus-5.5", "status_code": 402, "failure_code": "quota_exhausted"},
    )
    ok2 = llm_substitution.announce_api_connection_refusal(
        isolated_root,
        model="openrouter@or-anth::anthropic/claude-opus-5.5",
        failure={"model": "openrouter@or-anth::anthropic/claude-opus-5.5", "status_code": 402, "failure_code": "quota_exhausted"},
    )
    assert ok1 is True and ok2 is True
    assert len(enqueued) == 2
    assert enqueued[0]["delivery_id"] == enqueued[1]["delivery_id"]  # exact episode dedup key for outbox!
    assert enqueued[0]["system_type"] == "model_capability_notice"
    assert "OpenRouter · Claude credits" in enqueued[0]["text"]
    assert "HTTP 402" in enqueued[0]["text"]
    assert "no credits left" in enqueued[0]["text"]
    notice = enqueued[0]["progress_meta"]["notice"]
    assert notice["code"] == "api_connection_refusal"
    assert notice["step"] == "check_api_connection"
    assert "upstream=[['Anthropic', 400]]" in notice["details"]
    # Telegram/Copy one-line view includes both phrase (with connection & reason) and step!
    one_line = host_notice.notice_line({"role": "system", "text": enqueued[0]["text"], "notice": notice})
    assert "OpenRouter · Claude credits" in one_line and "no credits left" in one_line
    assert "Accounts and keys" in one_line

    # Org-managed fixed key -> contact_org_admin_key step (no edit instructions!).
    monkeypatch.setattr("ouroboros.route_health.is_org_fixed_connection", lambda cid: cid == "openrouter@or-anth")
    ok3 = llm_substitution.announce_api_connection_refusal(
        isolated_root,
        model="openrouter@or-anth::anthropic/claude-opus-5.5",
        failure={"model": "openrouter@or-anth::anthropic/claude-opus-5.5", "status_code": 402, "failure_code": "quota_exhausted"},
    )
    assert ok3 is True
    assert enqueued[2]["progress_meta"]["notice"]["step"] == "contact_org_admin_key"

    # One refused request on a connection that answers others is told by its own work, never as the connection's news.
    for status, kind, words in ((404, "provider_error", "No eligible endpoint remains for this request"),
                                (403, "auth_error", "Model fixture/banned is banned")):
        assert llm_substitution.announce_api_connection_refusal(isolated_root, model="fixture/banned", failure={
            "model": "fixture/banned", "status_code": status, "failure_code": kind, "physical_attempt_id": "refused",
            "provider_display": {"_last_llm_provider_message": words}}) is False
    # Nor may another failure lend its cause to the open episode the notice would quote.
    route_health.record_connection_refusal(isolated_root, provider="openrouter", connection_revision="api:openrouter@or-anth#rev1",
                                           status_code=404, words="No eligible endpoint", model="fixture/banned")
    assert llm_substitution.announce_api_connection_refusal(isolated_root, model="fixture/banned", failure={
        "model": "fixture/banned", "status_code": 429, "failure_code": "quota_exhausted"}) is False
    assert len(enqueued) == 3
    # The same 403 with a typed key cause is the key's news; a turn that cannot wait types it in its failure row alone.
    assert llm_substitution.announce_api_connection_refusal(isolated_root, model="fixture/banned", failure={
        "model": "fixture/banned", "status_code": 403, "failure_code": "auth_error", "provider_code": "",
        "resource_refusal": route_health.API_KEY_AUTH, "physical_attempt_id": "refused",
        "provider_display": {"_last_llm_provider_message": "Invalid API key"}}) is True
    assert "HTTP 403: Invalid API key" in enqueued.pop()["text"]

    # Transient 503 on a clean connection MUST NOT emit a connection refusal notice.
    ok_transient = llm_substitution.announce_api_connection_refusal(
        isolated_root,
        model="anthropic/claude-opus-5.5",
        failure={"model": "anthropic/claude-opus-5.5", "status_code": 503, "failure_code": "provider_transient"},
    )
    assert ok_transient is False

    # A later episode on the same saved key still deduplicates the notice, but cannot lend an earlier attempt its facts.
    primary = "openrouter@or-anth::fixture/primary"
    failure = {"model": primary, "status_code": 402, "failure_code": "quota_exhausted", "physical_attempt_id": "primary-attempt",
               "provider_code": "payment_required", "connection_revision": "api:openrouter@or-anth#rev1",
               "provider_display": {"_last_llm_provider_message": "The primary lacks credits"}}
    assert llm_substitution.announce_api_connection_refusal(isolated_root, model=primary, failure=failure)
    specific = enqueued[-1]
    assert specific["delivery_id"] == enqueued[0]["delivery_id"]
    assert "HTTP 402: The primary lacks credits" in specific["text"]
    details = specific["progress_meta"]["notice"]["details"]
    assert f"model={primary}" in details and "upstream=" not in details and "no credits left" not in details
    terminal = route_health.terminal_connection_refusal_fact(isolated_root, primary, failure)
    assert (terminal["status_code"], terminal["words"]) == (402, "The primary lacks credits")


def test_attach_connection_refusals_and_provider_recovery_hint_with_org_fixed_guard(isolated_root, monkeypatch):
    route_health.record_connection_refusal(
        isolated_root,
        provider="openrouter",
        connection="or-anth",
        connection_revision=route_health.connection_revision_key("openrouter@or-anth::anthropic/claude-opus-5.5"),
        status_code=402,
        words="Insufficient credits",
        model="openrouter@or-anth::anthropic/claude-opus-5.5",
    )
    rows = [
        {"id": "openrouter", "kind": "openrouter", "name": "", "enabled": True, "configured": True},
        {"id": "openrouter@or-anth", "kind": "openrouter", "name": "or-anth", "enabled": True, "configured": True},
    ]
    enriched = route_health.attach_connection_refusals(rows, isolated_root)
    assert "refusal_episode" not in enriched[0]
    assert enriched[1]["refusal_episode"]["status_code"] == 402
    assert enriched[1]["refusal_episode"]["words"] == "Insufficient credits"

    # provider_recovery_hint names exact connection_display and respects org-managed fixed keys.
    usage = {
        "_last_llm_error_kind": "quota_exhausted",
        "_last_llm_failure": {"model": "openrouter@or-anth::anthropic/claude-opus-5.5", "failure_code": "quota_exhausted"},
    }
    hint = loop_transport.provider_recovery_hint(usage)
    assert "OpenRouter · Claude credits" in hint and "Settings → Accounts and keys" in hint

    monkeypatch.setattr("ouroboros.route_health.is_org_fixed_connection", lambda cid: cid == "openrouter@or-anth")
    hint_fixed = loop_transport.provider_recovery_hint(usage)
    assert "OpenRouter · Claude credits" in hint_fixed and "managed by your organization" in hint_fixed
    assert "Settings → Accounts and keys" not in hint_fixed

    # HTTP 404 OpenRouter guardrail refusal (provider_error) also receives Connection recovery hint!
    monkeypatch.setattr("ouroboros.route_health.is_org_fixed_connection", lambda cid: False)
    usage_404 = {
        "_last_llm_error_kind": "provider_error",
        "_last_llm_failure": {
            "model": "openrouter@or-anth::anthropic/claude-opus-5.5",
            "status_code": 404,
            "failure_code": "provider_error",
        },
    }
    hint_404 = loop_transport.provider_recovery_hint(usage_404)
    assert "OpenRouter · Claude credits" in hint_404 and "Settings → Accounts and keys" in hint_404


def test_provider_unavailable_result_emits_notice_on_multi_round_salvage_and_skips_local(isolated_root, monkeypatch):
    from types import SimpleNamespace
    from ouroboros import loop

    emitted = []
    monkeypatch.setattr(
        "ouroboros.llm_substitution.announce_api_connection_refusal",
        lambda root, **kw: (emitted.append((root, kw)), True)[1],
    )
    ctx = SimpleNamespace(
        messages=[{"role": "assistant", "content": "Partial round 1 progress"}],
        accumulated_usage={
            "_last_llm_error_kind": "provider_error",
            "_last_llm_failure": {
                "model": "openrouter@or-anth::anthropic/claude-opus-5.5",
                "status_code": 404,
                "failure_code": "provider_error",
            },
        },
        round_idx=2,
        active_model="openrouter@or-anth::anthropic/claude-opus-5.5",
        active_use_local=False,
        drive_root=isolated_root,
        task_id="t-multi",
        event_queue=None,
        tools=SimpleNamespace(_ctx=SimpleNamespace(budget_drive_root=isolated_root)),
        llm_trace={"assistant_notes": [], "tool_calls": []},
    )
    monkeypatch.setattr(
        loop, "_forced_final_answer",
        lambda c, *, fallback_text="", reason_code="provider_unavailable", **kw: (
            fallback_text, {**c.accumulated_usage, "reason_code": reason_code}, c.llm_trace
        ),
    )
    _text, res_usage, _trace = loop._provider_unavailable_result(ctx, error_kind="provider_unavailable")
    assert len(emitted) == 1
    assert emitted[0][1]["model"] == "openrouter@or-anth::anthropic/claude-opus-5.5"
    assert emitted[0][1]["failure"]["use_local"] is False

    # Local turn propagates use_local=True even when failure dict omits use_local.
    emitted.clear()
    ctx_local = SimpleNamespace(
        **{**ctx.__dict__, "active_model": "qwen3.gguf", "active_use_local": True,
           "accumulated_usage": {"_last_llm_error_kind": "provider_error", "_last_llm_failure": {"model": "qwen3.gguf", "status_code": 404}}}
    )
    _text_l, res_usage_local, _trace_l = loop._provider_unavailable_result(ctx_local, error_kind="provider_unavailable")
    assert len(emitted) == 1 and emitted[0][1]["failure"]["use_local"] is True
    assert "terminal_connection_refusal" not in res_usage_local

    # Failed API refusal stamps terminal_connection_refusal -> completion_notice.connection_refusal for task card button!
    from ouroboros import terminal_projection

    assert res_usage["terminal_connection_refusal"]["connection_id"] == "openrouter@or-anth"
    assert res_usage["terminal_connection_refusal"]["status_code"] == 404
    fields = terminal_projection.provider_completion_fields({
        "status": "failed",
        "reason_code": "provider_unavailable",
        "terminal_connection_refusal": res_usage["terminal_connection_refusal"],
    })
    assert fields["completion_notice"]["connection_refusal"]["connection_id"] == "openrouter@or-anth"
    assert fields["completion_notice"]["connection_refusal"]["org_fixed"] is False


def test_a_waiting_works_refusal_is_said_whole_and_names_the_card_that_says_it_too(isolated_root, monkeypatch):
    """A key without money (owner 22.12.2026): the provider's sentence keeps the link that helps, a nameless work is not
    «seen in Task», and the line of a refusal that a work waits on names that work, whose card says it too."""
    enqueued: list[dict] = []
    monkeypatch.setattr("supervisor.terminal_delivery.enqueue_terminal_delivery_outcome",
                        lambda root, payload, event_queue=None: enqueued.append(dict(payload)))
    monkeypatch.setattr("supervisor.schedule_notes.owner_chat_id", lambda root: 1)
    words = ("This request requires more credits, or fewer max_tokens. You requested up to 65536 tokens, but can only afford 1204. "
             "To increase, visit https://openrouter.ai/settings/credits and upgrade to a paid account")
    failure = {"status_code": 402, "failure_code": "quota_exhausted", "provider_code": "api_key_billing", "connection_revision": "",
               "provider_display": {"_last_llm_provider_message": words}}
    for waits in (True, False):
        assert llm_substitution.announce_api_connection_refusal(
            isolated_root, model="google/gemini-4-hydrogen", task_id="first-work", task={"id": "first-work"}, failure=failure, waits=waits)
        assert f"(HTTP 402: {words})." in enqueued[-1]["text"] and "First seen" not in enqueued[-1]["text"]
        row = enqueued[-1]  # Main's own System line for every reader (Telegram, a terminal); only a page may fold it into the card
        assert row["task_id"] == "" and "card_row" not in row["progress_meta"]
        assert row["progress_meta"].get("about_work_task_id") == ("first-work" if waits else None)


def test_an_address_the_bound_would_cut_short_is_left_out_whole():
    """The words are a link on the card and in the notice: half an address opens another page."""
    link = "https://example.org/settings/credits"
    assert route_health.extract_provider_words(payload={"error": {"message": f"{'x' * 214} {link}"}}) == "x" * 214 + "…"
    assert route_health.extract_provider_words(payload={"error": {"message": f"Top up at {link}"}}) == f"Top up at {link}"


def test_a_reloaded_page_still_knows_the_work_a_refusal_is_about(tmp_path, monkeypatch):
    """The stored line stays Main's own and names that work, so a reload folds it into the work's card as the live line did."""
    from supervisor import message_bus
    from tests._dialogue import confirm_first_use
    from tests.test_history_read_cost import request

    confirm_first_use(tmp_path)
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"session_id": "notice"})
    kind = "model_capability_notice"
    message_bus.log_chat("system", 1, 1, "OpenRouter is refusing requests.", record_type=kind, require_write=True,
                         message_meta={"role": "system", "system_type": kind, "about_work_task_id": "held"})
    status, page = request(tmp_path)
    [row] = [row for row in page["messages"] if row.get("system_type") == kind]
    assert status == 200 and (row["task_id"], row["about_work_task_id"]) == ("", "held")
