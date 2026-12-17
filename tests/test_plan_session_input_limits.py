"""A sourced transport limit changes delivery, never the review's evidence horizon."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import review_native_episode
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable, DaemonEndpoint, run_failure_error
from ouroboros.review_execution import _REVIEW_SESSION_INSTRUCTIONS, ReviewRouteKind, SessionInvocation
from ouroboros.review_session_preparation import prepare_review_session_request, render_review_session_prompt
from ouroboros.review_substrate import ReviewSlot
from ouroboros.tools import plan_dialogue, review_synthesis
from ouroboros.tools.plan_packet import PLAN_REPLY_CONTRACT
from ouroboros.utils import append_jsonl
from tests import _dialogue
from tests._review_substrate_shared import user_text
from tests.test_plan_task_tool import _record, _slots, _write
from tests.test_plan_task_tool import harness as _harness

harness = _harness


def _native_limit(limit=12_000, overhead=315):
    return {"scope": "turn_text", "unit": "unicode_scalars", "limit": limit,
            "source": "native.turn/start", "verified_against": "native-cli 1.0",
            "askPromptBudget": {"shape": "ordinary_initial_attempt", "engineOverheadMax": overhead}}


def _gateway(monkeypatch, rows):
    gateway = ClaudexorGateway(DaemonEndpoint(host="127.0.0.1", port=1, token="fixture-token"))
    gateway._engine_version = "test-engine"
    gateway._engine_build_sha = "a" * 40
    monkeypatch.setattr(gateway, "agent_capabilities", lambda: {"harnesses": rows})
    return gateway


def _slot(sid="session", target="cursor=fixture-model"):
    return ReviewSlot(slot_id=sid, model="fixture-model", effort="high", role_hint="plan reviewer",
                      route=ReviewRouteKind.AGENT_SESSION, session_target=target)


def _prompt(slot, task):
    request = SimpleNamespace(surface="plan_review", policy={"output_contract": PLAN_REPLY_CONTRACT})
    return render_review_session_prompt(request, slot, task.strip())


def _turn(slot, task):
    """The text an engine's declared budget covers: the prompt and a read-only seat's instructions."""
    return _prompt(slot, task) + _REVIEW_SESSION_INSTRUCTIONS


def _assert_window(monkeypatch, tokens):
    from ouroboros import model_slots

    real = model_slots.model_role_option_with_owner  # the case asserts a window directly for the seat; 0: none is known
    monkeypatch.setattr(model_slots, "model_role_option_with_owner", lambda key, role, **k: (
        (tokens, role) if key == model_slots.MODEL_CONTEXT_WINDOWS_KEY else real(key, role, **k)))


def _delivery(harness, text, *, bound=None, asserted=0, monkeypatch):
    ctx = harness.make_ctx()
    ctx.current_chat_id = 1
    chat = harness.drive / "logs" / "chat.jsonl"
    for direction, body in [("in", "Preserve original files."), ("out", text), ("in", "LATEST: choose A.")]:
        append_jsonl(chat, {"direction": direction, "chat_id": 1, "text": body})
    manifest = plan_dialogue.attach_own_dialogue(ctx, harness.drive, {}, f"plan-ask-{ctx.task_id}-a1", persist=True)
    conversation, snapshot = plan_dialogue.render_dialogue(manifest)  # the plan sits between them in a packet
    packet = conversation + "OPERATIVE PLAN MUST STAY\n" + snapshot
    _assert_window(monkeypatch, asserted)
    slot = _slot()
    delivery = plan_dialogue.dialogue_slot_inputs([slot], system_prompt="g", user_content=packet,
        session_task=packet, manifest=manifest, slot_messages={}, native_mandatory_chars=len(packet),
        session_root=str(harness.workspace), task_id=ctx.task_id,
        session_limits={slot.slot_id: bound} if bound else {}, output_contract=PLAN_REPLY_CONTRACT)
    return slot, manifest, packet, delivery


def test_catalog_budget_has_unit_scope_framing_and_provenance(monkeypatch):
    declaration = _native_limit()
    rows = [{"id": "cursor", "inputLimits": [declaration]}, {"id": "claude"}]
    original = deepcopy(rows)
    gateway = _gateway(monkeypatch, rows)
    try:
        got = gateway.ask_input_limits()
        assert set(got) == {"cursor"}  # No harness-name or model-name inference.
        assert got["cursor"] == {**declaration, "prompt_budget": 11_685,
                                 "engine_version": "test-engine", "engine_build_sha": "a" * 40}
        assert rows == original
        got["cursor"]["askPromptBudget"]["engineOverheadMax"] = 1
        assert rows == original
    finally:
        gateway.close()


@pytest.mark.parametrize("changed", [
    {"unit": "tokens"}, {"limit": True}, {"verified_against": None},
])
def test_unknown_or_malformed_constraint_never_becomes_a_budget(monkeypatch, changed):
    gateway = _gateway(monkeypatch, [{"id": "codex", "inputLimits": [{**_native_limit(), **changed}]}])
    try:
        assert gateway.ask_input_limits() == {}
    finally:
        gateway.close()


def test_slot_probe_reads_once_and_uses_the_same_route_as_dispatch(monkeypatch):
    from ouroboros import claudexor_daemon

    calls = []
    bound = {**_native_limit(), "prompt_budget": 11_685}
    gateway = SimpleNamespace(ask_input_limits=lambda: calls.append("catalog") or {"cursor": bound},
                              close=lambda: calls.append("close"))
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: gateway)
    result = plan_dialogue.session_input_limits([_slot("one"), _slot("two"),
        ReviewSlot(slot_id="api", model="any-api-model")])
    assert result == {"one": bound, "two": bound} and calls == ["catalog", "close"]
    monkeypatch.setattr(gateway, "ask_input_limits", lambda: (_ for _ in ()).throw(OSError("offline")))
    assert plan_dialogue.session_input_limits([_slot()]) == {}
    assert calls[-1] == "close"


def test_large_room_fits_actual_session_wrapper_and_keeps_exact_source(harness, monkeypatch):
    bound = {**_native_limit(), "prompt_budget": 11_685, "engine_version": "test-engine"}
    slot, manifest, packet, delivery = _delivery(harness, "Older explanation 🐍 Кириллица\n" * 60_000,
                                               bound=bound, monkeypatch=monkeypatch)
    task = delivery["slot_session_tasks"][slot.slot_id]
    actual_turn = _turn(slot, task)
    assert len(actual_turn) + bound["askPromptBudget"]["engineOverheadMax"] <= bound["limit"]
    assert "LATEST: choose A." in task and "Older explanation" not in task
    assert "OPERATIVE PLAN MUST STAY" in task and "exact omitted prefix" in task
    source = read_actor_source_bytes(harness.drive, "task-1", manifest["own_dialogue"]["source_ref"])
    assert source.decode("utf-8") == manifest["own_dialogue"]["text"]
    assert "Preserve original files." in source.decode("utf-8")
    assert manifest["own_dialogue"]["file"] in task
    facts = delivery["dialogue_delivery"][slot.slot_id]
    assert facts["window"] == "unknown" and facts["input_limit"]["fits"] is True
    assert facts["input_limit"]["prompt_chars"] == delivery["slot_prompt_chars"][slot.slot_id] == len(actual_turn)
    assert len(packet) > 1_000_000


def test_small_unicode_room_is_not_fitted_by_bytes_or_utf16(harness, monkeypatch):
    slot, manifest, packet, whole = _delivery(harness, "😀я" * 120, monkeypatch=monkeypatch)
    original_task = whole["slot_session_tasks"][slot.slot_id]
    budget = len(_turn(slot, original_task))
    assert len(_turn(slot, original_task).encode("utf-8")) > budget
    bound = {**_native_limit(budget + 315), "prompt_budget": budget}
    fitted = plan_dialogue.dialogue_slot_inputs([slot], system_prompt="g", user_content=packet,
        session_task=packet, manifest=manifest, slot_messages={}, native_mandatory_chars=len(packet),
        session_limits={slot.slot_id: bound}, output_contract=PLAN_REPLY_CONTRACT)
    assert fitted["slot_session_tasks"][slot.slot_id] == original_task
    assert fitted["dialogue_delivery"][slot.slot_id]["conversation_inline_rows"] == 3
    # Tighten exactly one scalar: a row moves behind the pointer, never a chopped substring.
    bound["prompt_budget"] -= 1
    fitted = plan_dialogue.dialogue_slot_inputs([slot], system_prompt="g", user_content=packet,
        session_task=packet, manifest=manifest, slot_messages={}, native_mandatory_chars=len(packet),
        session_limits={slot.slot_id: bound}, output_contract=PLAN_REPLY_CONTRACT)
    assert len(_turn(slot, fitted["slot_session_tasks"][slot.slot_id])) <= budget - 1
    assert fitted["dialogue_delivery"][slot.slot_id]["conversation_inline_rows"] < 3


def test_immutable_core_overflow_is_disclosed_without_truncation(harness, monkeypatch):
    bound = {**_native_limit(100), "prompt_budget": 0}
    slot, _manifest, _packet, delivery = _delivery(harness, "An explanation", bound=bound, monkeypatch=monkeypatch)
    task = delivery["slot_session_tasks"][slot.slot_id]
    assert "OPERATIVE PLAN MUST STAY" in task and "snapshot" in task
    assert delivery["dialogue_delivery"][slot.slot_id]["input_limit"]["fits"] is False
    assert delivery["dialogue_delivery"][slot.slot_id]["conversation_inline_rows"] == 0


@pytest.mark.parametrize("asserted,transport_bound,expected_rows", [(40_000, 500_000, 1), (0, 12_000, 1)])
def test_asserted_and_transport_bounds_are_independent(harness, monkeypatch, asserted, transport_bound, expected_rows):
    bound = {**_native_limit(transport_bound), "prompt_budget": transport_bound - 315}
    slot, _manifest, _packet, delivery = _delivery(harness, "OLD " * 80_000, bound=bound,
        asserted=asserted, monkeypatch=monkeypatch)
    facts = delivery["dialogue_delivery"][slot.slot_id]
    assert facts["conversation_inline_rows"] == expected_rows
    assert facts["window"] == ("user_setting" if asserted else "unknown")
    assert facts["input_limit"]["limit"] == transport_bound


def _large_room(harness, rows, text):
    """Main as an upgraded installation imports it, each message named by its number: the ask's manifest, its one
    reading and its packet, built without rows as ``plan_ask.prepare_ask`` builds it."""
    _dialogue.seed(harness.drive, live={"chat": ({"direction": "in" if n % 2 else "out", "chat_id": 1,
        "ts": f"2026-12-01T10:00:00.{n:06d}Z", "text": f"row {n} {text}"} for n in range(rows))})
    _dialogue.import_all(harness.drive)
    ctx = harness.make_ctx()
    ctx.current_chat_id = 1
    manifest = plan_dialogue.attach_own_dialogue(ctx, harness.drive, {}, f"plan-ask-{ctx.task_id}-a1", persist=True)
    room = plan_dialogue.RoomReading(manifest["own_dialogue"])
    return manifest, room, _laid_out(manifest, room, 0, "")


def _laid_out(manifest, room, keep, seat="\n## YOUR PANEL SEAT\n\n`session`\n"):
    return "OPERATIVE PLAN MUST STAY\n".join(plan_dialogue.render_dialogue(manifest, room=room, keep=keep)) + seat


def _session_delivery(harness, manifest, room, packet, bound=None):
    slot = _slot()
    delivery = plan_dialogue.dialogue_slot_inputs([slot], system_prompt="g", user_content=packet, session_task=packet,
        manifest=manifest, slot_messages={}, native_mandatory_chars=len(packet), session_root=str(harness.workspace),
        task_id="task-1", session_limits={slot.slot_id: bound} if bound else {}, output_contract=PLAN_REPLY_CONTRACT,
        room=room)
    return slot, delivery["slot_session_tasks"][slot.slot_id], delivery["dialogue_delivery"][slot.slot_id]


@pytest.mark.parametrize("declared,ceiling", [(None, 400_000), (1_040_000, 400_000), (60_000, 60_000)])
def test_a_large_room_without_a_known_window_sends_the_newest_rows_a_session_brief_inlines(
        harness, monkeypatch, declared, ceiling):
    """A harness that evidences no window was sent the whole room, and a long Main's 37 MB came back HTTP 413 from
    every such seat. Its first send keeps the ceiling a review brief inlines for a session: the longest newest run of
    whole rows, the rest named by its exact line range. A wider declared turn text is a transport fact, never a window,
    and raises nothing; a tighter one binds."""
    manifest, room, packet = _large_room(harness, 3_000, "discussion " * 40)
    _assert_window(monkeypatch, 0)
    bound = {**_native_limit(declared + 315), "prompt_budget": declared} if declared else None
    slot, task, facts = _session_delivery(harness, manifest, room, packet, bound)
    keep, first = facts["conversation_inline_rows"], facts["conversation_first_inline_line"]
    assert 0 < keep < facts["conversation_rows"] == 3_000 and facts["window"] == "unknown"
    assert task == _laid_out(manifest, room, keep) and "row 2999 " in task and f"row {3_000 - keep - 1} " not in task
    assert len(_turn(slot, task)) <= ceiling < len(_turn(slot, _laid_out(manifest, room, keep + 1)))
    assert (f"{3_000 - keep} earlier conversation rows before line {first} (exact omitted prefix: "
            f"`{manifest['own_dialogue']['locator']}::lines=2-{first - 1}`)") in task
    assert facts.get("input_limit", {}).get("prompt_chars") == (len(_turn(slot, task)) if declared else None)


@pytest.mark.parametrize("asserted", [60_000, 2_000_000])
def test_a_known_window_sizes_the_room_below_and_above_that_ceiling(harness, monkeypatch, asserted):
    manifest, room, packet = _large_room(harness, 3_000, "discussion " * 40)
    _assert_window(monkeypatch, asserted)
    slot, task, facts = _session_delivery(harness, manifest, room, packet)
    assert facts["window"] == "user_setting" and "row 2999 " in task
    if asserted == 60_000:
        assert 0 < facts["conversation_inline_rows"] < 3_000 and len(_turn(slot, task)) < 4 * asserted < 400_000
    else:
        assert facts["conversation_inline_rows"] == 3_000 and len(_turn(slot, task)) > 1_000_000
        assert "row 0 " in task and "exact omitted prefix" not in task


@pytest.mark.parametrize("thread_id", ["", "thread-1"], ids=["run", "thread-turn"])
def test_a_wide_windows_multibyte_room_fits_the_post_its_daemon_accepts(harness, monkeypatch, thread_id):
    """A known window counts characters and the daemon counts the bytes of one JSON body: 3.2M characters of four bytes
    fit the first and not the second. The fitted turn goes through the real request and the gateway's own encoder, as
    a run and as a thread turn, whole and unpaged."""
    daemon_limit, seen = 10 * 1024 * 1024, []

    def daemon(request):
        seen.append((request.url.path, len(request.content)))
        if len(request.content) > daemon_limit:
            return httpx.Response(413, json={"code": "payload_too_large", "message": "request body too large"})
        return httpx.Response(202, json={"runId": "run-1"})

    manifest, room, packet = _large_room(harness, 40, "\U0001f40d" * 80_000)
    _assert_window(monkeypatch, 2_000_000)
    slot, task, facts = _session_delivery(harness, manifest, room, packet)
    keep = facts["conversation_inline_rows"]
    assert 0 < keep < 40 and "row 39 " in task and "OPERATIVE PLAN MUST STAY" in task

    def send(text, *, bypass_fit=False):
        delivered = {}
        invocation = SessionInvocation(task_id="task-1", surface="plan_review", slot_id=slot.slot_id, timeout_sec=60,
            instructions=_REVIEW_SESSION_INSTRUCTIONS, use_thread=bool(thread_id), source_delivery=delivered)
        route = SimpleNamespace(route_id="cursor", model="fixture-model", effort="high", profile_id="")
        request = prepare_review_session_request(invocation, route, prompt=_prompt(slot, task),
            root=str(harness.workspace), thread_id=thread_id, schema_asked=False)
        assert request["prompt"] == _prompt(slot, task) and "turn_sources" not in delivered
        if bypass_fit:  # control: same envelope but the entire room as in the earlier version
            request["prompt"] = _prompt(slot, text)
        answer = gateway.start_run(request, idempotency_key="key-1")
        assert delivered["first_send_bytes"] == seen[-1][1]
        return answer

    gateway = ClaudexorGateway(DaemonEndpoint(host="127.0.0.1", port=1, token="fixture-token"))
    gateway._client.close()
    gateway._client = httpx.Client(base_url="http://daemon.test", transport=httpx.MockTransport(daemon))
    try:
        assert send(task) == {"runId": "run-1"}
        with pytest.raises(ClaudexorUnavailable) as refused:  # what the character fit alone would have sent
            send(_laid_out(manifest, room, 40), bypass_fit=True)
        assert refused.value.status_code == 413
    finally:
        gateway.close()
    path = f"/v2/threads/{thread_id}/turns" if thread_id else "/v2/runs"
    assert [row[0] for row in seen] == [path, path]
    one_row = len("\U0001f40d".encode()) * 80_000
    assert daemon_limit - one_row - 100_000 < seen[0][1] <= daemon_limit < seen[1][1]  # no smaller than it must be


@pytest.mark.parametrize("thread", [False, True])
def test_final_plan_body_including_schema_pages_even_without_a_declared_window(tmp_path, monkeypatch, thread):
    from ouroboros import review_session_preparation as preparation
    from ouroboros.review_thread_continuity import thread_turn_request

    monkeypatch.setattr(preparation, "ENGINE_POST_BODY_BYTES", 24_000)
    prompt, facts = "Ж" * 11_000, {}
    root = tmp_path / "project"
    root.mkdir()
    invocation = SessionInvocation(task_id="t-size", surface="plan_review", slot_id="s", timeout_sec=90,
        use_thread=thread, instructions="Read the plan.", output_schema={"description": "я" * 2_000}, source_delivery=facts)
    route = SimpleNamespace(route_id="test-harness", model="model", effort="", profile_id="")
    request = prepare_review_session_request(invocation, route, prompt=prompt, root=str(root),
        thread_id="thread" if thread else "", schema_asked=True, source_root=tmp_path / "data")
    wire = thread_turn_request(request) if thread else request
    assert len(httpx.Request("POST", "http://daemon.test", json=wire).content) == facts["first_send_bytes"] <= 24_000
    source = facts["turn_sources"]["prompt"]
    assert (root / source["session_relative_path"]).read_bytes() == prompt.encode()
    assert source["sha256"] in request["prompt"] and wire["outputSchema"] == invocation.output_schema


def test_history_is_not_inserted_into_a_quotation_of_a_previous_brief(harness):
    manifest, room, packet = _large_room(harness, 2, "small")
    quote = "Quoted text:\n" + room.view(0)[0] + "End quote.\n"
    fitted, facts = plan_dialogue.fit_dialogue_view(quote + packet, manifest["own_dialogue"], 100_000, room=room)
    assert fitted == quote + _laid_out(manifest, room, None, "")
    assert facts["conversation_inline_rows"] == 2


def test_one_reading_of_the_room_serves_every_seat_of_an_ask(harness, monkeypatch):
    """Each delivery has its own measure: a packet counts characters, a native seat its serialized first send, a
    delegated one its turn. The room was parsed again for every seat and every probe of those fits; an ask now reads
    it once, and each seat still gets the longest newest run its own measure holds."""
    readings, rows = [], 2_000
    real = plan_dialogue._snapshot_rows
    monkeypatch.setattr(plan_dialogue, "_snapshot_rows", lambda own: readings.append(own["sha256"]) or real(own))
    monkeypatch.setattr(review_synthesis, "per_slot_input_token_limits",
                        lambda models, **kw: {slot.slot_id: 50_000 for slot in kw["slots"]})
    monkeypatch.setattr(review_native_episode, "review_native_transcript_bound", lambda *a, **k: 200_000)
    manifest, room, packet = _large_room(harness, rows, "discussion " * 40)
    readings.clear()
    packet_seat, session, native = _slots(("api1", "m/a"), ("sess1", "cursor=grok", "session"), ("nat1", "m/native"))
    native = replace(native, native_retrieval_override=True)
    harness.state["slots"] = [packet_seat, session, native]
    sub = harness.install({})
    ctx = harness.make_ctx()
    ctx.current_chat_id = 1
    _write(ctx, ask="council")
    assert readings == [manifest["own_dialogue"]["sha256"]]
    request = sub.calls[0]["request"]
    sent = {"api1": user_text(request.slot_messages["api1"][-1]["content"]), **request.slot_session_tasks}
    seats = {row["seat_id"]: row["room_delivery"] for row in _record(harness)["asks"][0]["participants"]}
    assert set(sent) == set(seats) == {"api1", "sess1", "nat1"}
    for sid, text in sent.items():
        keep = seats[sid]["conversation_inline_rows"]
        assert 0 < keep < rows and f"row {rows - 1} " in text, sid
        assert f"row {rows - keep} " in text and f"row {rows - keep - 1} " not in text, sid
        assert f"; {rows - keep} earlier conversation rows before line {rows - keep + 2} (exact omitted prefix: " in text, sid
    a_row = 600  # more than one of these rows takes: each measure below has no room for another
    assert 200_000 - a_row < sum(len(user_text(m["content"])) for m in request.slot_messages["api1"]) <= 200_000
    assert 400_000 - a_row < len(_turn(session, sent["sess1"])) <= 400_000

    def first_send(task):
        return review_native_episode.native_first_send_chars(str(harness.workspace), surface="plan_review",
            role_hint=native.role_hint, slot_id="nat1", session_task=task, output_contract=PLAN_REPLY_CONTRACT, task_id="task-1")

    alone = plan_dialogue.dialogue_slot_inputs([native], system_prompt="g", user_content=packet, session_task=packet,
        manifest=manifest, slot_messages={}, native_mandatory_chars=len(packet), session_root=str(harness.workspace),
        task_id="task-1", output_contract=PLAN_REPLY_CONTRACT, room=room)
    assert 160_000 - a_row < first_send(alone["slot_session_tasks"]["nat1"]) < 160_000
    # Nobody to send to is an empty projection that still declares the room it read.
    empty = plan_dialogue.dialogue_slot_inputs([], system_prompt="g", user_content="", session_task="", manifest=manifest,
        slot_messages={}, native_mandatory_chars=0, output_contract=PLAN_REPLY_CONTRACT)
    assert not empty["slot_messages"] and not empty["slot_session_tasks"] and not empty["dialogue_delivery"]
    assert empty["request_policy"]["observed_sources"][0]["file"] == manifest["own_dialogue"]["file"]


def test_input_refusal_has_no_borrowed_quota_reset():
    error = run_failure_error("r", "failed", {"code": "input_too_large", "category": "validation",
        "safeMessage": "Input exceeds the native limit", "resetsAt": "2099-01-01T00:00:00Z"})
    assert error.code == "input_too_large" and not getattr(error, "reset_at", "")
    quota = run_failure_error("r", "failed", {"code": "credential_pool_exhausted",
        "safeMessage": "Pool exhausted", "resetsAt": "2099-01-01T00:00:00Z"})
    assert quota.reset_at == "2099-01-01T00:00:00Z"


def test_unresolvable_slot_keeps_its_dispatch_refusal_without_hiding_sibling_health(monkeypatch):
    from tests.test_plan_panel_health import _patch_snapshot_health, _profile_slots, _SPENT
    from ouroboros.review_execution import ReviewRouteUnavailable, session_route_for_review_slot
    from ouroboros.tools.plan_review_runtime import plan_panel_health_snapshot

    asked = _patch_snapshot_health(monkeypatch, lambda rid, model, pin: _SPENT)
    slots = _profile_slots(("bad", "=gpt-6-astra", ""),
                           ("good", "codex=gpt-6-astra:low", "selected-account"))
    with pytest.raises(ReviewRouteUnavailable, match="unparsable session target"):
        session_route_for_review_slot(slots[0])
    assert plan_panel_health_snapshot(slots) == {
        "good": {"failure_code": "subscription_window_exhausted", "reset_at": _SPENT[1]}}
    assert asked == [("codex", "gpt-6-astra", "selected-account")]
    assert session_route_for_review_slot(slots[1]).effort == "high"
