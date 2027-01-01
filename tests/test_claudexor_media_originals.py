"""A video, audio or PDF original on a Claudexor route, from the vlm_query tool or an owner's Main message to the bytes
the engine's upload receives (an in-memory engine): it goes unchanged on that engine's own declarations, else nothing
of it goes; a Main send keeps its question and says why, and only a reply that names who answered publishes it."""
import base64
import hashlib
import json
import pathlib
from types import SimpleNamespace

import pytest

from ouroboros import llm_capability_policy as metadata
from ouroboros import llm_claudexor as transport
from ouroboros.tools import vision_media_recipient
from ouroboros import llm_claudexor_inputs as inputs
from ouroboros.tools import vision, vision_media
from tests._native_model_testing import (
    MODEL, SOURCES, _answered, live_wait as live_wait, receipt, refusal, result, setup as setup,
)
from tests._usage_store_testing import ledger_rows
from tests._vision_media_fixtures import GEMINI, M4A, MP3, MP4, OGG, PDF, PNG, _carried, _wav
from tests._claudexor_input_fixtures import CATALOG, CLASSES, M, S, WIDE, serve

DECLARED = {"id": "exact-model", "inputModalities": ["text", "image", "audio", "file"]}
AVI = b"RIFF\x24\x00\x00\x00AVI LIST" + bytes(range(64))
MKV = b"\x1aE\xdf\xa3\x9fB\x86\x81\x01B\xf7\x81\x01B\x82\x88matroska" + bytes(range(64))


@pytest.fixture
def ask(setup, tmp_path, monkeypatch):
    """``ask(name, raw, **arguments) -> (ToolResult, path)``: vlm_query on a file, its child in this process, the
    owner's Vision on the engine of ``setup`` declaring the five audio forms and PDF."""
    from ouroboros import safety
    from ouroboros.tools import vision_process
    from ouroboros.tools.registry import ToolRegistry

    root, gateway, client = setup
    gateway.results[0]["message"] = {"role": "assistant", "content": "fixture answer"}
    serve(gateway, models=[DECLARED]).sources = [{"id": "codex", "inputClasses": WIDE}]
    monkeypatch.setattr(metadata, "read_owned_gateway", lambda **_kw: gateway)  # metadata only: nothing is started
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", MODEL)
    folder = tmp_path / "uploads"
    folder.mkdir()
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=root)
    registry._ctx.task_id, registry._ctx.messages = "task-one", []
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_kw: (True, ""))
    monkeypatch.setattr(vision, "_allowed_file_roots", lambda *_a, **_kw: [folder])

    def in_process(*, child_timeout, subscription, child_end_ts=None, **kw):
        assert subscription
        return client.vision_query(**json.loads(json.dumps(kw)))  # what crosses to the child is plain JSON

    monkeypatch.setattr(vision_process, "run_vision_child", in_process)

    def call(name, raw, **arguments):
        (folder / name).write_bytes(raw)
        return registry.execute_result("vlm_query", {"prompt": "When does the tone start?",
                                                     "file_path": str(folder / name), **arguments}), folder / name

    return call


@pytest.mark.parametrize("name, raw, mime", [("voice.wav", _wav(), "audio/wav"), ("voice.mp3", MP3, "audio/mpeg"),
                                             ("voice.m4a", M4A, "audio/mp4"), ("voice.ogg", OGG, "audio/ogg"),
                                             ("scan.pdf", PDF, "application/pdf")])
def test_the_selected_claudexor_vision_takes_each_declared_original_unchanged(ask, setup, name, raw, mime):
    root, gateway, _client = setup
    result, path = ask(name, raw)
    assert result.status == "ok" and MODEL in result.text and "fixture answer" in result.text, result.text
    assert gateway.queries == [S, M, S, M]  # proven at the send's preparation, then on the engine its upload reached
    [payload] = gateway.uploaded_bytes
    request, modality = json.loads(payload), "file" if mime == "application/pdf" else "audio"
    assert request["account"] == {"mode": "auto"} and request["inputRequirements"] == {"modalities": [modality]}
    [message] = request["messages"]
    parts = message["content"]
    assert message["role"] == "user" and [p["type"] for p in parts] == ["text", "file" if modality == "file" else
                                                                        "input_audio"]
    assert _carried(parts[-1]) == raw and (modality == "file" or name.encode() not in payload)
    delivered = result.meta["attachment_delivered"]
    assert pathlib.Path(delivered.pop("source_path")).resolve() == path.resolve()
    assert delivered == {"source_sha256": hashlib.sha256(raw).hexdigest(), "access": "original", "by": MODEL}
    assert [row["state"] for row in ledger_rows(root)] == ["settled"]


@pytest.mark.parametrize("change", ["older_engine", "undeclared_mime", "model_without_audio"])
def test_without_the_engine_s_own_declaration_nothing_is_uploaded(ask, setup, change):
    root, gateway, _client = setup
    if change == "older_engine":
        gateway.operation_catalog = []
    elif change == "undeclared_mime":
        gateway.sources = [{"id": "codex", "inputClasses": CLASSES}]  # WAV only
    else:
        gateway.catalog = {**CATALOG, "models": [{"id": "exact-model", "inputModalities": ["text", "image"]}]}
    result, _path = ask("voice.mp3", MP3)
    assert "VLM_NO_MEDIA_ROUTE: nothing was sent" in result.text, result.text
    assert "attachment_delivered" not in (result.meta or {})
    assert not gateway.uploads and not gateway.creates and ledger_rows(root) == []  # refused before any reservation
    assert gateway.queries == ([] if change == "older_engine" else [S, M])


def test_no_other_route_is_walked_to_with_an_original(ask, setup, monkeypatch):
    _root, gateway, _client = setup
    assert "VLM_NO_MEDIA_ROUTE" in ask("clip.mp4", MP4)[0].text  # the model operation wire has no form for a video
    assert "VLM_NO_MEDIA_ROUTE" in ask("voice.mp3", MP3, model=GEMINI)[0].text  # a name the owner did not choose
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", "")
    assert "VLM_NO_MEDIA_ROUTE" in ask("voice.mp3", MP3)[0].text  # no Vision chosen: Main's route is no fallback here
    assert not gateway.uploads and not gateway.queries


def test_a_reply_that_does_not_name_its_taker_claims_no_delivery(ask, setup, monkeypatch):
    _root, gateway, _client = setup
    monkeypatch.setattr(transport, "accepted_recipient", lambda *_a: {})
    result, _path = ask("voice.mp3", MP3)
    assert len(gateway.uploads) == 1 and "fixture answer" in result.text
    assert "no receipt names the model that took it" in result.text and MODEL not in result.text
    assert "attachment_delivered" not in (result.meta or {})


@pytest.mark.parametrize("confirmed", [True, False], ids=["null", "absent"])
@pytest.mark.parametrize("asked, answered", [("opus[1m]", "claude-opus-5-6"), ("sonnet", "claude-sonnet-5-6")])
def test_a_picture_described_by_claude_code_is_credited_to_it_on_its_engine_s_own_null(
        ask, setup, monkeypatch, asked, answered, confirmed):
    """Vision on a Claude Code selector: the reply names the model in full, and the description counts as its own."""
    _root, gateway, _client = setup
    model = f"claudexor::claude={asked}"
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", model)
    monkeypatch.setattr(transport, "model_sources", lambda **_kw: SOURCES)
    reply = _answered("A cat on a mat.")
    reply["route"]["model"] = answered
    if not confirmed:
        del reply["modelMismatch"]
    gateway.results = [reply]
    result, _path = ask("cat.png", PNG)
    assert result.status == "ok" and "A cat on a mat." in result.text and gateway.uploads[0][0]["model"] == asked
    delivered = (result.meta or {}).get("attachment_delivered") or {}
    assert (delivered.get("by"), delivered.get("access")) == ((model, "original") if confirmed else (None, None))


def test_an_original_bound_to_auto_never_goes_to_a_pinned_account(ask, setup):
    _root, gateway, client = setup
    auto = vision_media_recipient.media_route_key(MODEL, role="vision")
    part = vision_media.pin_required_original(vision_media.media_part(PDF, "application/pdf", "file", "scan.pdf"),
                                              MODEL, auto)
    with pytest.raises(ValueError, match="VLM_MEDIA_RECIPIENT_CHANGED: nothing was sent"):
        client.vision_query("q", [], model=MODEL, media=[part], model_account_override="account-a")
    assert not gateway.uploads and S not in gateway.queries  # judged before the engine is asked what it takes


@pytest.mark.parametrize("moved", [False, True], ids=["same_account", "another_account"])
@pytest.mark.parametrize("caller", ["setup", "live_wait"], ids=["sealed_copy", "prepared_anew"])
def test_a_vision_original_goes_again_after_a_tier_refusal_only_to_the_account_first_proven(
        request, monkeypatch, caller, moved):
    """``vlm_query``'s child resends its sealed copy, a waiting caller prepares the query anew: either way the same
    profile answering for another account gets nothing."""
    _root, gateway, client = request.getfixturevalue(caller)[:3]
    serve(gateway, models=[DECLARED]).sources = [{"id": "codex", "inputClasses": WIDE}]
    monkeypatch.setattr(metadata, "read_owned_gateway", lambda **_kw: gateway)  # metadata only: nothing is started
    monkeypatch.setattr(transport, "model_sources", lambda **_kw: {
        "sources": [{"id": "codex", "processingPreferences": ["standard", "economy"]}]})
    gateway.results = [refusal("economy"), {**result(), "processing": receipt()}]
    gateway.dispatch = ["response_received"] * 2
    create = gateway.create_model_operation

    def created(*args, **kwargs):
        detail = create(*args, **kwargs)
        if moved and len(gateway.creates) == 1:
            gateway.catalog = {**gateway.catalog, "accountFingerprint": "fingerprint-b"}
        return detail

    monkeypatch.setattr(gateway, "create_model_operation", created)
    raw = _wav()
    part = vision_media.pin_required_original(vision_media.media_part(raw, "audio/wav", "audio", "tone.wav"), MODEL,
                                              account="account-a")

    def query():
        return client.vision_query("When?", [], model=MODEL, media=[part], model_account_override="account-a",
                                   processing_preference="economy")

    if moved:
        with pytest.raises((vision_media.MediaRecipientChanged, transport.ClaudexorModelNotDispatched),
                           match="profile account-a now answers for another account"):
            query()
    else:
        assert query()[0]
    assert [_carried(upload["messages"][0]["content"][-1]) for upload, _key in gateway.uploads] == [raw] * (
        1 if moved else 2)


@pytest.mark.parametrize("initial_pin", ["", "account-a"], ids=["auto", "pinned"])
def test_vision_original_holds_the_account_policy_during_consent(ask, setup, monkeypatch, initial_pin):
    from ouroboros import model_slots, remote_recipients

    _, gateway, _ = setup
    role_option = model_slots.model_role_option
    calls, setting = [], [initial_pin]

    def option(key, role, **kwargs):
        return setting[0] if key == model_slots.MODEL_ACCOUNTS_KEY and role == "vision" else role_option(key, role, **kwargs)

    def consent(*_args, **_kwargs):
        calls.append(setting[0])
        if len(calls) == 2:  # the send compared its destination, but has not yet asked for input declarations
            setting[0] = "account-b"
        return ""

    monkeypatch.setattr(model_slots, "model_role_option", option)
    monkeypatch.setattr(remote_recipients, "media_refusal", consent)
    raw = _wav()
    result, _path = ask("voice.wav", raw)
    assert result.status == "ok" and result.meta.get("attachment_delivered"), result.text
    request, = map(json.loads, gateway.uploaded_bytes)
    expected_account = {"mode": "pin", "profileId": initial_pin} if initial_pin else {"mode": "auto"}
    assert request["account"] == expected_account
    assert request["inputRequirements"] == {"modalities": ["audio"], **(
        {"accountFingerprint": CATALOG["accountFingerprint"]} if initial_pin else {})}
    assert _carried(request["messages"][0]["content"][-1]) == raw
    assert len(calls) == 2 and len(gateway.queries) == 4 and all("account-b" not in q for q in gateway.queries)


def test_recipient_witnesses_resolve_each_displayed_binding_once(monkeypatch):
    calls = []

    def chosen(choice, *, read, role=None):
        calls.append((choice["model"], choice["use_local"], role))
        return None if choice["use_local"] else {"model": choice["model"], "key": role or "lead"}

    monkeypatch.setattr(vision_media_recipient, "chosen_media_route", chosen)
    choices = [{"model": MODEL, "kind": "main"}, {"model": MODEL, "kind": "model"},
               {"model": MODEL, "kind": "model", "use_local": True}]
    view = vision_media_recipient.recipient_witnesses(choices * 20)
    assert calls == [(MODEL, False, "main"), (MODEL, False, None), (MODEL, True, None)]
    assert set(view) == {f"{MODEL}|0|main", f"{MODEL}|0|model"}  # never alias distinct policies onto a kind-less client
    assert len(set(view.values())) == 2


def test_a_file_and_an_image_share_the_task_window_even_when_their_models_differ(setup, monkeypatch):
    from ouroboros import vision_routing

    for key, value in {"OUROBOROS_MODEL_VISION": "", "OUROBOROS_MODEL": MODEL, "USE_LOCAL_MAIN": "false",
                       "OUROBOROS_MODEL_LIGHT": GEMINI, "USE_LOCAL_LIGHT": "false"}.items():
        monkeypatch.setenv(key, value)
    ctx = SimpleNamespace(active_model=MODEL, active_use_local=False)
    monkeypatch.setattr(vision_routing, "_image_input_verdict", lambda m, **kw: True if m == GEMINI else None)
    monkeypatch.setattr(vision, "_vision_execution_window", lambda: 900)
    assert vision._resolve_vlm_model(None, ctx=ctx) == GEMINI  # an image follows the image chain
    window = 900 + 2 * vision.NESTED_SETTLEMENT_MARGIN_SEC
    assert vision._vision_tool_timeout(ctx, {"file_path": "voice.mp3"}) == window
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", MODEL)
    monkeypatch.setattr(vision, "_resolve_vlm_model", lambda *_a, **_kw: GEMINI)
    monkeypatch.setattr(vision, "_get_llm_client", lambda: None)
    assert vision._vision_tool_timeout(ctx, {}) == window
    assert vision._vision_tool_timeout(ctx, {"file_path": "voice.mp3"}) == window
    monkeypatch.setattr(vision, "_vision_execution_window", lambda: None)
    assert vision._vision_tool_timeout(ctx, {"file_path": "voice.mp3"}) is None


# --- An owner's Main message: Main's own route takes what its engine declares --------------------------------------

def _main_message(root, name, raw):
    """One owner message with ``raw`` attached for Main on MODEL and the recipient its Send chose (Auto, as Main sends)."""
    from ouroboros.artifacts import stage_task_attachments
    from ouroboros.chat_uploads import staging_specs, store_upload
    from ouroboros.context import build_user_content

    ref = store_upload(raw, name, data_dir=root)[1]
    staged = stage_task_attachments(root, "task-one", staging_specs([ref], root))
    route = vision_media_recipient.chosen_media_route({"kind": "model", "model": MODEL, "use_local": False}, read=None)
    return build_user_content({"text": "When does the tone start?", "id": "task-one", "drive_root": root,
                               "attachment_images": staged, "metadata": {vision_media.ADMITTED_ROUTE_KEY: route}}), route


def _prepared(root, client, content):
    from ouroboros.loop_llm_call import _prepare_main_messages

    return _prepare_main_messages([{"role": "user", "content": content}], model=MODEL, llm=client, accumulated_usage={},
                                  drive_root=root, task_id="task-one", event_queue=None, use_local=False)


def _main_send(root, gateway, client, content):
    _message, usage = client.chat(messages=_prepared(root, client, content), model=MODEL, max_tokens=16,
                                  model_role="main")
    [request] = [json.loads(raw) for raw in gateway.uploaded_bytes]
    return request, [part for row in request["messages"] if isinstance(row.get("content"), list)
                     for part in row["content"]], usage


@pytest.mark.parametrize("phase", ["first", "server", "reprepare", "wrapup", "hard", "stop", "pause", "busy"])
def test_main_original_reads_share_one_dispatch_cutoff(setup, monkeypatch, tmp_path, request, phase):
    """Five seconds to dispatch. Ordinary Main can wrap up, but a true deadline or owner control still interrupts."""
    from datetime import datetime, timezone
    from ouroboros import deadline_utils, loop_llm_call, model_wait, task_pacing, vision_routing
    from ouroboros.llm_attempt import _PhysicalSendNotStarted
    from ouroboros.remote_engines import ENGINE_CONNECTIONS_KEY, TRUST_KEY

    root, gateway, client = setup
    if phase in {"first", "stop"}:
        request.getfixturevalue("live_wait")  # Main's wait owner reports the same clock through its control reader
    serve(gateway)
    model = MODEL
    if phase == "server":
        model = MODEL.replace("::", "@vps::")
        monkeypatch.setenv(ENGINE_CONNECTIONS_KEY, json.dumps([
            {"name": "vps", "ssh_host": "fixture-a", "engine_home": "/fixture/engine", "trusted": True}]))
        monkeypatch.setenv(TRUST_KEY, json.dumps({"vps": {"store": "s", "principal": "p"}}))
        monkeypatch.setattr("ouroboros.remote_recipients.media_refusal", lambda *_a, **_kw: "")
    path = tmp_path / "tone.wav"
    path.write_bytes(_wav())
    part = vision_media.attachment_reference(path, path.name, admitted={
        "model": model, "key": vision_media_recipient.media_route_key(model, role="main")})
    rows = [{"role": "user", "content": [part]}]
    now, bounds = [100.0], []

    def spend(seconds):
        now[0] += seconds
        assert now[0] <= 105, "the poll slept into the reserve"

    clock = SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[0], sleep=spend)
    for module in (deadline_utils, transport, inputs):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(now[0], timezone.utc))
    if phase == "stop":
        monkeypatch.setattr("ouroboros.cancel_intents.immediate_stop", lambda *_: {"policy": "immediate"} if now[0] >= 105 else None)
    if phase == "pause":
        monkeypatch.setattr("ouroboros.owner_pause.scope_fence", lambda: {"state": "requested"} if now[0] >= 105 else {})

    if phase == "busy":
        from ouroboros.store import StoreBusy

        def fence():
            if now[0] >= 103:
                raise StoreBusy("control read busy after source catalog")
            return {}

        monkeypatch.setattr("ouroboros.owner_pause.scope_fence", fence)

    def opening(engine="", *, timeout_sec=None, startup_wait_sec=None, admission_wait_sec=None, **kwargs):
        assert not bounds and engine == ("vps" if phase == "server" else "")
        bounds.append(timeout_sec if engine else startup_wait_sec)
        if not engine:
            assert admission_wait_sec == 5
        spend(1)
        return gateway

    operations, answer = gateway.operations, gateway._request

    def catalog(*, timeout_sec):
        bounds.append(timeout_sec)
        spend(1)
        return operations()

    def observe(method, target, *, timeout_sec):
        bounds.append(timeout_sec)
        spend(1 if target == S else 2)
        if target == M and phase != "wrapup":
            raise transport.ClaudexorUnavailable("daemon_not_answering", "catalog timed out")
        return answer(method, target, timeout_sec=timeout_sec)

    monkeypatch.setattr(transport, "model_gateway", lambda factory: factory())
    monkeypatch.setattr(transport, "ensure_owned_gateway", opening)
    monkeypatch.setattr(transport, "metadata_gateway", opening)
    monkeypatch.setattr(gateway, "operations", catalog)
    monkeypatch.setattr(gateway, "_request", observe)
    monkeypatch.setattr("ouroboros.model_concurrency.engine_wait_turn", lambda *_: pytest.fail("wait announced after cutoff"))
    monkeypatch.setattr(vision_media, "_read_original", lambda *_: pytest.fail("original read after cutoff"))
    monkeypatch.setattr(vision_routing, "withhold_images", lambda *_: pytest.fail("deadline became an omission"))
    monkeypatch.setattr(client, "chat", lambda **_kw: pytest.fail("send after cutoff"))

    usage = {}

    def ordinary_call():
        hard_deadline, reserve = (105, 0) if phase == "hard" else (225, 120)
        return loop_llm_call.call_llm_with_retry(client, rows, model, None, "medium", 3, root / "logs", "task-one",
                                                  1, None, usage, deadline_ts=hard_deadline, transport_reserve_sec=reserve)

    if phase in {"first", "server"}:
        assert ordinary_call() == (None, None)
        assert usage["reason_code"] == usage["_last_llm_error_kind"] == "deadline_exhausted"
    else:
        with pytest.raises(model_wait.ModelWaitInterrupted) as ended:
            if phase == "wrapup":  # the source of initial_messages, prepared before the forced call
                ctx = SimpleNamespace(active_model=model, active_use_local=False, messages=rows, task_id="task-one",
                                      llm=client, accumulated_usage={}, drive_root=root, event_queue=None, deadline_ts=105)
                task_pacing.prepared_wrapup_candidate(ctx, rows, allow_server_web_search=False)
            elif phase == "reprepare":  # inside chat, which already bound both clocks
                with model_wait.calendar_scope(datetime.fromtimestamp(105, timezone.utc).isoformat(), dispatch_only=True):
                    loop_llm_call._prepare_main_messages(rows, model=model, llm=client, accumulated_usage={}, drive_root=root,
                                                        task_id="task-one", event_queue=None, use_local=False, deadline_ts=225)
            else:
                ordinary_call()
        assert ended.value.control_reason == {
            "stop": "cancelled", "pause": "owner_pause", "busy": "owner_launch_authority_unavailable",
        }.get(phase, "deadline")
        if phase in {"hard", "reprepare", "wrapup"}:
            assert isinstance(ended.value.previous_error, _PhysicalSendNotStarted)
        assert "reason_code" not in usage
    assert (bounds, now) == (([5, 4, 3], [103]) if phase == "busy" else ([5, 4, 3, 2], [105]))
    assert model_wait.dispatch_deadline_remaining_sec() is None
    assert not gateway.uploads and not gateway.creates and ledger_rows(root) == []


@pytest.mark.parametrize(("control", "names"), [
    ("deadline", ("older.wav", "newer.wav")),
    ("owner_pause", ("older.wav", "newer.wav")),
    ("cancelled", ("older.wav", "newer.wav")),
    ("finalize_requested", ("older.wav", "newer.wav")),
    ("owner_pause", ("newer.wav",)),
])
def test_preparing_originals_stops_before_the_next_read_or_publishing_the_projection(
        live_wait, monkeypatch, tmp_path, control, names):
    from datetime import datetime, timezone
    from ouroboros import deadline_utils, model_wait
    from ouroboros.llm_attempt import _PhysicalSendNotStarted

    root, gateway, _client, waiter, *_ = live_wait
    serve(gateway)
    monkeypatch.setattr(transport, "model_gateway", lambda factory: factory())
    admitted = {"model": MODEL, "key": vision_media_recipient.media_route_key(MODEL, role="main")}
    blocks = []
    for name in names:
        path = tmp_path / name
        path.write_bytes(_wav())
        blocks.append(vision_media.attachment_reference(path, name, admitted=admitted))
    rows, usage = [{"role": "user", "content": blocks}], {}
    now, reads = [100.0], []
    read_original, encode = vision_media._read_original, vision_media.media_part

    def read(ref):
        reads.append(ref["name"])
        return read_original(ref)

    def encode_then_interrupt(raw, mime, kind, name):
        part = encode(raw, mime, kind, name)
        now[0] = 105.0  # the media's soft window expires at the same instant as the other control
        return part

    waiter.owner_control = lambda: control if now[0] == 105 and control != "owner_pause" else None
    monkeypatch.setattr("ouroboros.owner_pause.scope_fence", lambda: (
        {"state": "requested"} if now[0] == 105 and control == "owner_pause" else {}))
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(now[0], timezone.utc))
    monkeypatch.setattr(vision_media, "_read_original", read)
    monkeypatch.setattr(vision_media, "media_part", encode_then_interrupt)
    with model_wait.calendar_scope(datetime.fromtimestamp(105, timezone.utc).isoformat(), dispatch_only=True):
        with pytest.raises(_PhysicalSendNotStarted) as ended:
            vision_media.project_media_originals(rows, MODEL, usage=usage)
    assert ended.value.control_reason == control and reads == ["newer.wav"] and gateway.queries == [S, M]
    assert usage == {} and not gateway.uploads and not gateway.creates and ledger_rows(root) == []


@pytest.mark.parametrize("phase", ["between-catalog-reads", "at-cutoff-after-catalog-timeout", "busy-catalog-control"])
def test_inline_catalog_reads_hear_pause_without_the_main_loop(live_wait, monkeypatch, phase):
    from datetime import datetime, timezone
    from ouroboros import deadline_utils, queue_observation
    from ouroboros.store import StoreBusy

    root, gateway, *_ = live_wait
    serve(gateway)
    expires = phase == "at-cutoff-after-catalog-timeout"
    waits = []
    monkeypatch.setattr(queue_observation, "_sleep", waits.append)
    answer, now = gateway._request, [100.0]
    clock = SimpleNamespace(monotonic=lambda: now[0])
    for module in (transport, inputs):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(now[0], timezone.utc))
    monkeypatch.setattr(transport, "model_gateway", lambda factory: factory())
    def fence():
        if now[0] == 100:
            return {}
        if phase == "busy-catalog-control" and len(waits) < 2:  # another writer holds the store: waited out, then Pause is read
            raise StoreBusy("control lookup failed after reading the source catalog", reason="contention")
        return {"state": "requested"}

    monkeypatch.setattr("ouroboros.owner_pause.scope_fence", fence)

    def catalog(method, target, *, timeout_sec):
        row = answer(method, target, timeout_sec=timeout_sec)
        if not expires:
            assert target == S, "read exact-model catalog after Pause"
            now[0] = 101.0
        elif target == M:
            now[0] = 105.0
            raise transport.ClaudexorUnavailable("daemon_not_answering", "catalog timed out")
        return row

    monkeypatch.setattr(gateway, "_request", catalog)
    route = inputs.InputRoute("", "codex", "exact-model", "")
    with deadline_utils.caller_calendar_scope(225, dispatch_only=False), \
            deadline_utils.caller_calendar_scope(105, dispatch_only=True):
        with pytest.raises(transport.ClaudexorModelNotDispatched) as ended:
            transport.observe_inline_inputs(route)
    assert ended.value.control_reason == "owner_pause" and len(waits) == (2 if phase == "busy-catalog-control" else 0)
    assert gateway.queries == ([S, M] if expires else [S])
    assert not gateway.uploads and not gateway.creates and ledger_rows(root) == []


@pytest.mark.parametrize("hard", [False, True], ids=["soft-cutoff", "hard-deadline"])
def test_a_reprepared_send_checks_pause_before_its_soft_cutoff(live_wait, monkeypatch, hard):
    from datetime import datetime, timezone
    from ouroboros import deadline_utils, model_wait
    from tests._native_model_testing import _bounded_creates, _pool_quota

    root, gateway, client, waiter, *_ = live_wait
    gateway.results, gateway.dispatch = [_pool_quota()], ["not_started"]
    _bounded_creates(monkeypatch, gateway, 1)
    now, reprepared = [100.0], []
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(now[0], timezone.utc))
    monkeypatch.setattr("ouroboros.owner_pause.scope_fence", lambda: {"state": "requested"} if reprepared else {})

    def wait(_client, error, values):
        assert error.code == "subscription_window_exhausted"
        return values

    def reprepare(values):
        reprepared.append(values["model"])
        now[0] = 105.0
        return values

    monkeypatch.setattr(waiter, "wait", wait)
    with waiter.register_reprepare("main", reprepare), pytest.raises(model_wait.ModelWaitInterrupted) as ended:
        client.chat([{"role": "user", "content": "Read my attachment"}], MODEL, model_role="main",
                    caller_deadline_ts=105 if hard else 225, caller_dispatch_deadline_ts=105)
    assert ended.value.control_reason == ("deadline" if hard else "owner_pause")
    assert reprepared == [MODEL] and len(gateway.uploads) == len(gateway.creates) == 1
    assert [row["state"] for row in ledger_rows(root)] == ["released"]


@pytest.mark.parametrize("stage", ["media-catalog", "before-upload"])
@pytest.mark.parametrize("cause", ["contention", "uninspectable"])
def test_busy_control_read_while_waiting_for_the_media_engine_is_unsent(live_wait, monkeypatch, stage, cause):
    """Another writer's hold passes with the engine's own start: the call goes out once. Any other cause refuses it."""
    from ouroboros import owner_pause
    from ouroboros.llm_attempt import _PhysicalSendNotStarted
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.store import StoreBusy

    root, gateway, client, *_ = live_wait
    serve(gateway)
    opens, hits = [], []
    fail_at = 1 if stage == "media-catalog" else 2
    read_fence = owner_pause.read_fence
    busy = StoreBusy("synthetic control read during engine startup", reason=cause)

    def open_gateway(**_kw):
        opens.append(len(opens) + 1)
        if len(opens) == fail_at:
            raise transport.ClaudexorUnavailable("daemon_starting", "fixture engine is starting")
        return gateway

    def fence(*args, **kwargs):
        if len(opens) == fail_at and not hits:
            hits.append(len(opens))
            raise busy
        return read_fence(*args, **kwargs)

    monkeypatch.setattr(transport, "model_gateway", lambda factory: factory())
    monkeypatch.setattr(transport, "ensure_owned_gateway", open_gateway)
    monkeypatch.setattr(owner_pause, "read_fence", fence)
    part = vision_media.pin_required_original(vision_media.media_part(_wav(), "audio/wav", "audio", "tone.wav"), MODEL)
    if cause == "contention":
        client.vision_query("When does the tone start?", [], MODEL, media=[part])
        assert hits == [fail_at] and len(gateway.uploads) == len(gateway.creates) == 1
        assert [row["state"] for row in ledger_rows(root)][-1:] == ["settled"]
        return
    with pytest.raises(ModelWaitInterrupted) as ended:
        client.vision_query("When does the tone start?", [], MODEL, media=[part])
    assert ended.value.control_reason == "owner_launch_authority_unavailable"
    assert isinstance(ended.value.previous_error, _PhysicalSendNotStarted)
    assert ended.value.previous_error.__cause__ is busy
    assert getattr(getattr(ended.value, "physical_attempt_capture", None), "state", None) == (
        "released" if fail_at == 2 else None)
    assert len(opens) == fail_at and hits == [fail_at] and not gateway.uploads and not gateway.creates
    assert [row["state"] for row in ledger_rows(root)] == (["released"] if fail_at == 2 else [])


@pytest.mark.parametrize("name,raw", [("voice.wav", _wav()), ("voice.ogg", OGG)], ids=["wav", "ogg"])
def test_main_sends_a_declared_original_on_its_own_route_and_its_reply_names_who_took_it(ask, setup, name, raw):
    root, gateway, client = setup
    content, route = _main_message(root, name, raw)
    request, parts, usage = _main_send(root, gateway, client, content)
    [audio] = [part for part in parts if part["type"] == "input_audio"]
    assert _carried(audio) == raw and request["inputRequirements"] == {"modalities": ["audio"]}
    assert gateway.queries == [S, M, S, M] and usage[inputs.RECIPIENT_TARGET_KEY] == route


@pytest.mark.parametrize("older, name, raw, why", [
    (True, "voice.wav", _wav(), "this Claudexor engine does not declare inline model inputs"),
    (True, "voice.ogg", OGG, "this Claudexor engine does not declare inline model inputs"),
    (False, "clip.mp4", MP4, "no form for it"),  # what this wire cannot carry: a local excerpt may follow (view_media)
], ids=["older-wav", "older-ogg", "unsupported-mp4"])
def test_main_keeps_its_question_and_says_why_an_original_did_not_go(ask, setup, older, name, raw, why):
    root, gateway, client = setup
    if older:
        gateway.operation_catalog = []
    content, route = _main_message(root, name, raw)
    request, parts, usage = _main_send(root, gateway, client, content)
    said = json.dumps(parts)
    assert "When does the tone start?" in said and why in said
    assert not any(part["type"] in ("input_audio", "video_url", "file") for part in parts)
    assert base64.b64encode(raw).decode()[8:48] not in said and "inputRequirements" not in request
    assert not gateway.queries  # an older engine declares nothing to read; a video needs no engine to refuse it
    assert usage[inputs.RECIPIENT_TARGET_KEY] == route  # who answered is known; what it took is the note's


@pytest.mark.parametrize("name, raw, unsent", [("clip.mp4", MP4, "over_budget"),
                                               ("clip.avi", AVI, "unsupported_container"),
                                               ("clip.mkv", MKV, "unsupported_container")])
def test_an_original_no_request_carries_keeps_its_text_and_a_reference_for_a_local_excerpt(
        ask, setup, monkeypatch, name, raw, unsent):
    root, _gateway, client = setup
    if unsent == "over_budget":
        monkeypatch.setattr(vision_media, "MEDIA_MAX_BYTES", len(MP4) - 1)
    content, route = _main_message(root, name, raw)
    [ref] = [block[vision_media.MEDIA_REF_KEY] for block in content if vision_media.MEDIA_REF_KEY in block]
    assert (ref["unsent"], ref["size"], ref["sha256"], ref["route"]) == (
        unsent, len(raw), hashlib.sha256(raw).hexdigest(), route)  # the staging's digest, not a second read
    reads = []
    monkeypatch.setattr(vision_media, "_read_original", lambda held: reads.append(held) or raw)
    [row] = _prepared(root, client, content)
    texts = [part["text"] for part in row["content"] if part.get("type") == "text"]
    assert any(name in text and "extract_video_frames" in text and "view_media" in text  # a blank Vision's step too
               and "the owner's chosen Vision model" in text for text in texts)
    assert reads == [] and not any(part.get("type") in ("video_url", "input_audio", "file") for part in row["content"])


def test_a_giant_without_a_trusted_digest_is_text_alone_and_is_not_hashed_again(tmp_path, monkeypatch):
    monkeypatch.setattr(vision_media, "MEDIA_MAX_BYTES", len(MP4) - 1)
    path = tmp_path / "clip.mp4"
    path.write_bytes(MP4)
    block = vision_media.attachment_reference(path, "clip.mp4")
    assert vision_media.MEDIA_REF_KEY not in block and "extract_video_frames" in block["text"]
    stale = vision_media.attachment_reference(path, "clip.mp4", hashlib.sha256(b"other").hexdigest(), None,
                                              len(MP4) + 1)  # a digest recorded for another size is not this file's
    assert vision_media.MEDIA_REF_KEY not in stale
    monkeypatch.setattr(vision_media, "MEDIA_MAX_BYTES", 20 * 1024 * 1024)
    container = tmp_path / "clip.avi"
    container.write_bytes(AVI)
    ref = vision_media.attachment_reference(container, "clip.avi")[vision_media.MEDIA_REF_KEY]
    assert (ref["unsent"], ref["mime"], ref["sha256"]) == ("unsupported_container", "video/x-msvideo",
                                                           hashlib.sha256(AVI).hexdigest())


@pytest.mark.parametrize("phase", ["projection", "binding"])
def test_acting_round_switch_interrupts_the_original_probe(live_wait, tmp_path, monkeypatch, phase):
    from ouroboros.model_wait import ModelWaitInterrupted

    root, gateway, client, waiter, *_ = live_wait
    serve(gateway)
    opens = []

    def opening(**kwargs):
        opens.append(True)
        if len(opens) == 1:
            raise transport.ClaudexorUnavailable("daemon_starting", "starting")
        return gateway

    monkeypatch.setattr(transport, "model_gateway", lambda factory: factory())
    monkeypatch.setattr(transport, "ensure_owned_gateway", opening)
    monkeypatch.setattr("ouroboros.owner_model.waiting_wake", lambda _: "route_moved")
    path = tmp_path / "sample.wav"
    path.write_bytes(_wav())
    part = vision_media.attachment_reference(path, path.name, admitted={
        "model": MODEL, "key": vision_media_recipient.media_route_key(MODEL, role="main")})
    with waiter.register_reprepare("main", lambda kw: kw, owner_model_wake=True), pytest.raises(ModelWaitInterrupted) as ended:
        if phase == "projection":
            _prepared(root, client, [part])
        else:
            pinned = vision_media.pin_required_original(vision_media.media_part(_wav(), "audio/wav", "audio", path.name), MODEL)
            client.chat([{"role": "user", "content": [pinned]}], MODEL, model_role="main")
    assert ended.value.control_reason == "route_moved" and ended.value.model_role == "main"
    assert opens == [True] and not gateway.uploads and not gateway.creates and ledger_rows(root) == []
