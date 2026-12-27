"""The owner's chosen recipient of an original holds from the displayed Send to the wire (review of 2026-12-10).

Each case runs the real acceptance, staging, Main projection or ``vision_query`` and ``LLMClient.chat`` with the OpenAI
SDK; only the HTTP receiver is an in-memory double and every byte is an inert synthetic marker. A positive case sends
to the chosen destination; its changed-recipient twin shows that nothing (or only the text) reaches any other.
"""
from __future__ import annotations

import base64
import json
from types import SimpleNamespace

import pytest

from tests._ollama import install_http as install_http  # noqa: F401 - fixture
from tests._openrouter_wire import _keepalive_wire, _peer
from tests._openrouter_wire import isolated as isolated  # noqa: F401 - fixture
from tests._vision_media_fixtures import (
    _ALL, _GATEWAY, GEMINI, MP4, OGG, OTHER, PDF, PNG, _carried, _catalog, _media_parts, _turn, accepted_message,
    official, originals, prepared_turn, shown_route, viewed)
from tests._vision_media_fixtures import chat as chat

COMPATIBLE = "openai-compatible::google/gemini-fixture"


def _gateway(monkeypatch, key="dummy-gateway-key"):
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", _GATEWAY)
    if key:
        monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", key)
    else:
        monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY", raising=False)
    _catalog(_ALL, provider="openai-compatible", base_url=_GATEWAY, api_key=key)


# --- Transport: one destination, no redirect, no client that follows one --------------------------------------------

def test_an_original_goes_to_the_resolved_address_only_never_where_a_redirect_points(chat, monkeypatch):
    from ouroboros.llm import LLMClient

    _gateway(monkeypatch)
    sent: list = []
    _keepalive_wire(monkeypatch, _peer(sent, redirect_from="compatible.invalid"))
    client = LLMClient()  # one client, so a cached client of the text send is there to be reused
    client.chat(messages=[{"role": "user", "content": "plain words"}], model=COMPATIBLE, max_tokens=16)
    assert [request.url.host for request in sent] == ["compatible.invalid", "elsewhere.example"]  # control
    sent.clear()
    content = chat.message(("clip.mp4", MP4), turn=_turn(COMPATIBLE))
    with pytest.raises(Exception):
        client.chat(messages=chat.send(content, model=COMPATIBLE), model=COMPATIBLE, max_tokens=16)
    assert [request.url.host for request in sent] == ["compatible.invalid"]
    assert [_carried(part) for part in _media_parts(json.loads(sent[0].content))] == [MP4]
    target = client._resolve_remote_target(COMPATIBLE)
    assert client._remote_client_key(target) != client._remote_client_key({**target, "follow_redirects": False})


def test_a_messages_original_and_its_key_are_not_repeated_where_a_redirect_points(chat, monkeypatch):
    """The native lane sends with ``requests``, which would repeat a 307's body and the API's own key header."""
    from ouroboros.llm import LLMClient
    from ouroboros.tools.vision_media import media_part, pin_required_original

    model, url, sent = official(monkeypatch, "Anthropic Messages", redirect=True)
    prepared = chat.send(chat.message(("scan.pdf", PDF), turn=_turn(model)), model=model)
    part = pin_required_original(media_part(PDF, "application/pdf", "file", "scan.pdf"), model)
    for send in (lambda: LLMClient().chat(messages=prepared, model=model, max_tokens=16),
                 lambda: LLMClient().vision_query("What is in it?", [], model=model, media=[part])):
        with pytest.raises(Exception, match="redirect not followed"):
            send()
    assert [request.url for request in sent] == [url, url]
    assert [originals(request.body) for request in sent] == [[PDF], [PDF]]


def test_an_endpoint_configured_without_a_key_is_a_proven_recipient(chat, monkeypatch):
    from ouroboros.tools.vision_media_recipient import media_route_key

    _gateway(monkeypatch, key="")
    content = chat.message(("scan.pdf", PDF), turn=_turn(COMPATIBLE))
    request, body = chat.wire(chat.send(content, model=COMPATIBLE), model=COMPATIBLE)
    assert originals(body) == [PDF] and "authorization" not in request.headers
    monkeypatch.delenv("OPENAI_COMPATIBLE_BASE_URL")
    assert media_route_key(COMPATIBLE) == ""  # no configured endpoint: no destination, no original


# --- The displayed Send and the ingress ------------------------------------------------------------------------------

@pytest.mark.parametrize("case,why", [
    ("shown, same connection", ""),
    ("same name, another connection", "was another (endpoint, key or account)"),
    ("shown without a witness", "was not confirmed"),  # an older page, or a route the host confirmed no recipient for
    ("another model shown", f"the window showed {OTHER}"),
    ("nothing shown", "the window showed no model"),
])
def test_only_the_recipient_the_window_showed_at_send_receives_the_original(chat, monkeypatch, case, why):
    from ouroboros.context import build_user_content

    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)
    _catalog(_ALL)
    shown = {"shown, same connection": shown_route(GEMINI), "same name, another connection": shown_route(GEMINI),
             "shown without a witness": {"model": GEMINI, "use_local": False},
             "another model shown": shown_route(OTHER), "nothing shown": None}[case]
    if case == "same name, another connection":  # Settings moved GEMINI to another key after the page read its word
        monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-other-account-key")
    message = accepted_message(chat.data, monkeypatch, "media-task", [("clip.mp4", MP4)], shown=shown)
    _request, body = chat.wire(chat.send(build_user_content(prepared_turn(chat.data, "media-task", message))))
    assert "Files?" in json.dumps(body)  # the message itself is never lost
    assert originals(body) == ([] if why else [MP4])
    assert why in json.dumps(body["messages"])


def test_a_pdf_named_bin_is_a_pdf_from_its_upload_on(chat, monkeypatch):
    from ouroboros.context import build_user_content

    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)
    _catalog(_ALL)
    message = accepted_message(chat.data, monkeypatch, "media-task", [("scan.bin", PDF)])
    [ref] = message["accepted_source_row"]["attachments"]
    assert (ref["mime"], ref["kind"]) == ("application/pdf", "file")
    assert message["accepted_source_row"]["_attachment_route"]["model"] == GEMINI
    _request, body = chat.wire(chat.send(build_user_content(prepared_turn(chat.data, "media-task", message))))
    assert originals(body) == [PDF] and [part["type"] for part in _media_parts(body)] == ["file"]


# --- An addressed Reply: its work's route, no other reader's ---------------------------------------------------------

@pytest.mark.parametrize("reader", ["the addressed work", "another work", "a passive copy"])
def test_a_fresh_file_in_an_addressed_reply_reaches_only_the_addressed_work(chat, monkeypatch, reader):
    from ouroboros.chat_uploads import store_upload
    from ouroboros.owner_relay import quote_content
    from ouroboros.tools.vision_media_recipient import addressed_media_route

    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)
    _catalog(_ALL)
    _path, ref = store_upload(MP4, "clip.mp4", data_dir=chat.data)
    row = {"role": "user", "source": "web", "text": "Look at this", "attachments": [ref]}
    pin = addressed_media_route({"id": "work-a"}, "work-a", row["attachments"], chat.data)
    assert pin["model"] == GEMINI and pin["task_id"] == "work-a"
    entry = {"relay_canonical_root": str(chat.data), "_attachment_route": pin,
             **({} if reader == "a passive copy" else {"work_reply": True})}
    task_id = "work-b" if reader == "another work" else "work-a"
    content = quote_content(SimpleNamespace(task_id=task_id, drive_root=chat.data), entry, row, "Look at this")
    _request, body = chat.wire(chat.send(content))
    assert originals(body) == ([MP4] if reader == "the addressed work" else [])


def test_a_reply_without_an_original_pins_nothing(tmp_path, monkeypatch):
    from ouroboros import task_store
    from ouroboros.tools.vision_media_recipient import addressed_media_route

    monkeypatch.setattr(task_store, "read_document", lambda *_a: pytest.fail("no original needs a recipient read"))
    assert addressed_media_route({"id": "work-a"}, "work-a", [{"upload": "x_note.txt", "kind": "file",
                                                                "mime": "text/plain"}], tmp_path) is None


@pytest.mark.parametrize(("decision", "recipient"), [
    ("selected", OTHER), ("still choosing", None), ("recipient replaced", None),
    ("owner chose", OTHER), ("router unavailable", GEMINI), ("ordinary choice moved off this computer", None),
    ("my own choice after theirs", OTHER),
])
def test_a_reply_to_running_rules_work_pins_only_its_confirmed_primary(chat, monkeypatch, decision, recipient):
    """The accepted row pins its original to the work's durable primary, never to its queue display; delivery
    carries that pin and asks for no approval again."""
    from ouroboros import owner_relay, route_choice, route_rules, routing_policy, task_store, work_reply
    from ouroboros.chat_uploads import store_upload
    from ouroboros.conversation_lease import open_author_intake
    from ouroboros.owner_mailbox import _mailbox_path
    from ouroboros.task_results import write_task_result
    from supervisor import queue

    _catalog(_ALL, "google/gemini-fixture", "google/gemini-fallback-fixture")
    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)
    task_id, root = "work-a", chat.data
    ordinary = {"source": "room", "model": GEMINI, "use_local": False}
    admitted = {route_choice.LEAD_KEY: ordinary, route_rules.INTENT_KEY: {"revision": "r1", "room": ""}}
    write_task_result(root, task_id, "running", chat_id=1, delegation_role="root", root_task_id=task_id,
                      metadata=admitted)

    def settle(row):
        if decision in ("selected", "recipient replaced"):
            lead = {**ordinary, "source": "rules", "model": OTHER}
            return {**row, "metadata": {**admitted, route_choice.LEAD_KEY: lead, route_rules.APPROVAL_KEY: "a1"},
                    route_rules.RESULT_KEY: {"status": "selected", "model": OTHER, "reason": "Fixture decision"}}
        if decision == "owner chose":
            lead = {**ordinary, "source": "owner", "model": OTHER}
            return {**row, "metadata": {**admitted, route_choice.LEAD_KEY: lead},
                    "owner_model": {"request_id": "owner1", "action": "set", "receipts": {"owner1": {"ok": True}}}}
        if decision == "my own choice after theirs":  # Cyber Pro: the work left the ruled model by my decision, no approval stays
            return {**row, "metadata": {**admitted, route_choice.LEAD_KEY: {**ordinary, "source": "mind", "model": OTHER}},
                    route_rules.RESULT_KEY: {"status": "selected", "model": GEMINI, "reason": "Fixture decision"},
                    "owner_model": {"request_id": "own1", "action": "set", "own": True, "receipts": {"own1": {"ok": True}}}}
        if decision == "router unavailable":
            return {**row, route_rules.RESULT_KEY: {"status": "unavailable", "model": GEMINI, "reason": "Fixture"}}
        if decision == "ordinary choice moved off this computer":
            return {**row, "metadata": {**admitted, route_choice.LEAD_KEY: {"source": "main"}},
                    route_rules.LOCAL_KEY: True,
                    route_rules.RESULT_KEY: {"status": "unavailable", "model": "fixture.gguf", "reason": "Fixture"}}
        return None

    task_store.patch_document(root, task_id, settle)
    approvals = []

    def lead_approval(route):
        approvals.append(route["model"])
        return "a2" if decision == "recipient replaced" else "a1"

    monkeypatch.setattr(routing_policy, "lead_approval", lead_approval)
    _path, ref = store_upload(MP4, "clip.mp4", data_dir=root)
    owner = {"role": "user", "source": "web", "text": "Look at this", "attachments": [ref], "chat_id": 1}
    source = {"address": "row:1@2026-12-10T10:00:00Z#222222222222", "chat_id": 1, "ts": "2026-12-10T10:00:00Z"}
    monkeypatch.setattr(work_reply, "_host_quote", lambda *_a: {"source": source, "owner_row": owner,
                                                               "text": owner["text"], "attachments": [ref]})
    running = {"id": task_id, "chat_id": 1, "delegation_role": "root", "root_task_id": task_id, "metadata": admitted}
    # A display frame can lag or show the current fallback; the admitted carrier never learned the durable choice.
    host = SimpleNamespace(DRIVE_ROOT=root, PENDING=[], RUNNING={task_id: {"task": running, "attempt": 1,
                                                                         "lead": ordinary}})
    monkeypatch.setattr(queue, "PENDING", host.PENDING)
    monkeypatch.setattr(queue, "RUNNING", host.RUNNING)
    pin = owner["_attachment_route"] = work_reply.accepted_reply_attachment_route(root, task_id, [ref])
    assert open_author_intake(root, task_id, f"work:{task_id}", attempt=1)
    done = work_reply.route_work_reply(host, {"work_task_id": task_id, "address": f"task:{task_id}"},
                                      {"chat_id": 1, "row_sha256": "2" * 64}, None)
    assert (done.outcome, done.target) == ("delivered", task_id)
    [entry] = [json.loads(line) for line in _mailbox_path(root, task_id).read_text(encoding="utf-8").splitlines()]
    assert entry["_attachment_route"] == pin
    [row] = entry["owner_rows"]
    content = owner_relay.quote_content(SimpleNamespace(task_id=task_id, drive_root=root), entry, row, row["text"])
    assert approvals == ([OTHER] if decision in ("selected", "recipient replaced") else [])
    for model in (GEMINI, OTHER):
        _request, body = chat.wire(chat.send(content, model=model), model=model)
        assert originals(body) == ([MP4] if model == recipient else [])
        assert "Look at this" in json.dumps(body)
        assert ("original omitted" in json.dumps(body)) is (model != recipient)


# --- vlm_query: the destination chosen for that one call -------------------------------------------------------------

@pytest.mark.parametrize("change", ["none", "account", "owner's wait choice"])
def test_vision_query_sends_its_original_only_to_the_destination_chosen_for_it(chat, monkeypatch, tmp_path, change):
    from ouroboros import model_wait
    from ouroboros.llm import LLMClient
    from ouroboros.tools.vision_media import media_part, pin_required_original

    _catalog(_ALL, "google/gemini-fixture", "google/gemini-fallback-fixture")
    part = pin_required_original(media_part(MP4, "video/mp4", "video", "clip.mp4"), GEMINI)
    assert part is not None
    if change == "account":  # Settings moved the same model name to another key after the owner's choice
        monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-new-account-key")
    with model_wait.task_model_wait_scope(task={"id": "vlm"}, drive_root=tmp_path, event_queue=None,
                                          worker_slot_held=False, owner_control=lambda: None) as waiter:
        if change == "owner's wait choice":  # a Switch accepted while the call waits: a fresh entry, then the call anew
            send = LLMClient.chat

            def switched(client, **values):
                monkeypatch.setattr(LLMClient, "chat", send)
                waiter.overrides["vision"] = choice = {"model": OTHER, "use_local": False, "model_account_override": ""}
                return send(client, **waiter.reprepare("vision", {**values, **choice}))

            monkeypatch.setattr(LLMClient, "chat", switched)
        if change == "account":
            with pytest.raises(Exception, match="VLM_MEDIA_RECIPIENT_CHANGED: nothing was sent"):
                LLMClient().vision_query("When?", [], model=GEMINI, media=[part])
            assert chat.sent == []
            return
        LLMClient().vision_query("When?", [], model=GEMINI, media=[part])
    [request] = chat.sent
    body = json.loads(request.content)
    assert body["model"] == ("google/gemini-fallback-fixture" if change != "none" else "google/gemini-fixture")
    assert [_carried(p) for p in _media_parts(body)] == [MP4] and b"_media_send" not in request.content


# --- Forced wrap-up: priced on the payload its send dispatches -------------------------------------------------------

@pytest.mark.parametrize("priced", ["the dispatched copy", "the marked copy"])
def test_a_forced_wrap_up_is_priced_on_the_payload_its_send_dispatches(chat, monkeypatch, priced):
    import queue

    from ouroboros import usage_accounting
    from ouroboros.llm import LLMClient
    from ouroboros.loop_llm_call import call_llm_with_retry
    from ouroboros.task_pacing import forced_candidate_predicate, prospective_wrapup_attempt_request
    from ouroboros.tools import vision_media

    _catalog(_ALL)
    canonical = [{"role": "user", "content": chat.message(("clip.mp4", MP4))}]
    prepared = chat.send(canonical[0]["content"])  # what ``prepared_wrapup_candidate`` prices and the send dispatches
    assert "_media_send_recipient" in json.dumps(prepared)  # the projection's marker, which the wire never carries
    logs = chat.data / "logs"
    logs.mkdir()
    seen = []
    with usage_accounting.usage_scope(usage_accounting.UsageScope(drive_root=chat.data, task_id="media-task",
                                                                  root_task_id="media-task")):
        llm = LLMClient()
        with monkeypatch.context() as patch:
            if priced == "the marked copy":  # control: price the projection as it stands, marker and all
                patch.setattr(vision_media, "bind_projected_originals", lambda messages, *_a, **_kw: messages)
            admitted = prospective_wrapup_attempt_request(llm=llm, messages=prepared, model=GEMINI,
                                                          reasoning_effort="low", task_id="media-task")
        predicate = forced_candidate_predicate(admitted, None)
        try:
            call_llm_with_retry(llm, canonical, GEMINI, None, "low", 1, logs, "media-task", 1, queue.Queue(), {},
                                initial_messages=prepared,
                                candidate_predicate=lambda actual: seen.append(predicate(actual)) or seen[-1])
        except Exception:
            assert priced == "the marked copy"  # a refused candidate: nothing was dispatched on its price
    assert seen[:1] == ([True] if priced == "the dispatched copy" else [False])
    if priced == "the dispatched copy":
        [request] = chat.sent
        assert [_carried(p) for p in _media_parts(json.loads(request.content))] == [MP4]


# --- The wire the send actually takes, not the provider's name (Carbon, 2026-12-11) ----------------------------------

_DIRECT = "openai::gpt-fixture"
_OLLAMA = "openai-compatible::gemini-fixture"
_PRIVATE = "http://127.0.0.1:11434/v1"


def _wire(monkeypatch, wire):
    """``wire``: the direct OpenAI connection on Responses, or a compatible address saved as native Ollama (its
    evidence only: no read and no socket reaches a local server)."""
    from ouroboros import capability_evidence as ce
    from ouroboros.llm_ollama_policy import native_target_key
    from ouroboros.llm_routing import resolve_target

    if wire == "responses":
        monkeypatch.setenv("OPENAI_API_KEY", "dummy-openai-key")
        monkeypatch.setenv("OPENAI_API_SURFACE", "responses")
        _catalog(_ALL, "gpt-fixture", provider="openai", base_url="https://api.openai.com/v1", api_key="dummy-openai-key")
        return _DIRECT
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", _PRIVATE)
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "dummy-local-key")
    _catalog(_ALL, "gemini-fixture", provider="openai-compatible", base_url=_PRIVATE, api_key="dummy-local-key")
    ce._store_evidence(ce.canonical_evidence_root(), "native_protocols", native_target_key(resolve_target(_OLLAMA)),
                       {"protocol": "ollama"})
    return _OLLAMA


@pytest.mark.parametrize("wire,lane", [("responses", "OpenAI Responses"), ("native ollama", "native Ollama chat")])
def test_main_on_a_wire_without_a_form_for_the_file_keeps_its_words_and_image_and_omits_only_the_original(
        chat, monkeypatch, wire, lane):
    from ouroboros.tools.vision_media_recipient import chosen_media_route
    from ouroboros.route_choice import live_reader

    model = _wire(monkeypatch, wire)
    pin = chosen_media_route({"kind": "model", "model": model, "use_local": False}, read=live_reader())
    assert pin["model"] == model and pin["key"]  # confirmed on either wire: each send judges its own file
    content = chat.message(("clip.mp4", MP4), ("dot.png", PNG), turn=_turn(model))
    prepared = chat.send(content, model=model)
    words = json.dumps(prepared)
    assert "When does the tone start?" in words and f"{lane} wire" in words and "original omitted" in words
    assert [part["type"] for row in prepared for part in row["content"] if part.get("type") != "text"] == ["image_url"]


def test_a_picture_cut_from_a_file_goes_on_a_wire_that_has_a_form_for_pictures_alone(chat, tmp_path, monkeypatch):
    """Native Ollama takes no clip, and the owner's clip is confirmed for it all the same: a frame cut from it is an
    ordinary picture."""
    from ouroboros.llm import LLMClient
    from ouroboros.loop_llm_call import _prepare_main_messages

    model = _wire(monkeypatch, "native ollama")
    [raw], view = viewed(tmp_path, model, {"owner": True})
    rows = [{"role": "user", "content": chat.message(("clip.mp4", MP4), turn=_turn(model))}, *view]
    prepared = _prepare_main_messages(rows, model=model, llm=LLMClient(), accumulated_usage={}, drive_root=chat.data,
                                      task_id="media-task", event_queue=None, use_local=False)
    parts = [part for row in prepared if isinstance(row["content"], list) for part in row["content"]]
    assert [(part["type"], _carried(part)) for part in parts if part["type"] != "text"] == [("_tool_image", raw)]
    assert "Ouroboros's adapter for the native Ollama chat wire has no form for it" in json.dumps(prepared)


def test_a_send_whose_api_changes_after_projection_judges_each_original_by_the_wire_it_takes(chat, monkeypatch):
    from ouroboros.llm import LLMClient

    model = _wire(monkeypatch, "responses")
    content = chat.message(("voice.ogg", OGG), ("scan.pdf", PDF), ("dot.png", PNG), turn=_turn(model))
    prepared = chat.send(content, model=model)  # Responses when projected: both originals are in the copy
    assert len(_media_parts({"messages": prepared})) == 3
    monkeypatch.setenv("OPENAI_API_SURFACE", "")  # the connection's API changed before the send
    LLMClient().chat(messages=prepared, model=model, max_tokens=16)
    [request] = chat.sent
    body = request.content.decode()
    assert request.url.path.endswith("/chat/completions") and "When does the tone start?" in body
    assert originals(json.loads(body)) == [PDF] and "image_url" in body  # the PDF goes in Chat's own form
    assert "OpenAI Chat Completions wire has no form for it" in body
    assert base64.b64encode(OGG).decode()[8:48] not in body and "_media_send" not in body


def test_a_wire_read_only_at_dispatch_omits_the_original_and_keeps_text_and_images():
    from ouroboros.tools.vision_media import media_part, omit_unmapped_originals

    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    row = {"role": "user", "content": [{"type": "text", "text": "words"}, image,
                                        media_part(MP4, "video/mp4", "video", "clip.mp4")]}
    [out] = omit_unmapped_originals([row], "native Ollama chat")
    assert out["content"][:2] == row["content"][:2]
    assert out["content"][2] == {"type": "text", "text": (
        "[original omitted from this request: Ouroboros's adapter for the native Ollama chat wire has no form for it.]")}
    plain = [{"role": "user", "content": [{"type": "text", "text": "words"}, image]}]
    assert omit_unmapped_originals(plain, "native Ollama chat") is plain


@pytest.mark.parametrize("call", ["vision_query", "chat"])
def test_a_vision_call_whose_destination_moved_to_a_wire_without_the_form_refuses_before_any_byte_leaves(
        chat, monkeypatch, call):
    from ouroboros.llm import LLMClient
    from ouroboros.tools.vision_media import MediaRecipientChanged, media_part, pin_required_original

    model = _wire(monkeypatch, "responses")
    part = pin_required_original(media_part(OGG, "audio/ogg", "audio", "voice.ogg"), model)
    monkeypatch.setenv("OPENAI_API_SURFACE", "")
    with pytest.raises(MediaRecipientChanged, match="VLM_NO_MEDIA_ROUTE: nothing was sent: .*Chat Completions wire"):
        if call == "chat":  # the dispatch's own binding, when the API changed only after the call was prepared
            LLMClient().chat(messages=[{"role": "user", "content": [part]}], model=model, max_tokens=16)
        else:
            LLMClient().vision_query("When?", [], model=model, media=[part])
    assert chat.sent == []


# --- The account a direct OpenAI client sends as, and a transport that cannot refuse a redirect (Astra, 2026-12-11) ---

@pytest.mark.parametrize("change", ["none", "organization", "project"])
def test_a_direct_openai_original_goes_only_to_the_organization_and_project_it_was_chosen_for(chat, monkeypatch, change):
    from ouroboros.llm import LLMClient
    from ouroboros.tools.vision_media import media_part, pin_required_original
    from ouroboros.tools.vision_media_recipient import media_route_key

    monkeypatch.setenv("OPENAI_API_KEY", "dummy-openai-key")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-fixture-a")
    monkeypatch.delenv("OPENAI_PROJECT_ID", raising=False)
    monkeypatch.delenv("OPENAI_CUSTOM_HEADERS", raising=False)
    _catalog(_ALL, "gpt-fixture", provider="openai", base_url="https://api.openai.com/v1", api_key="dummy-openai-key")
    chosen = media_route_key(_DIRECT)
    part = pin_required_original(media_part(PDF, "application/pdf", "file", "scan.pdf"), _DIRECT)
    if change == "organization":  # the same key, another organization the SDK would send as
        monkeypatch.setenv("OPENAI_ORG_ID", "org-fixture-b")
    elif change == "project":
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "OpenAI-Project: proj-fixture-b")
    assert (media_route_key(_DIRECT) == chosen) is (change == "none")
    if change != "none":
        with pytest.raises(Exception, match="VLM_MEDIA_RECIPIENT_CHANGED: nothing was sent"):
            LLMClient().vision_query("When?", [], model=_DIRECT, media=[part])
        assert chat.sent == []
        return
    LLMClient().vision_query("When?", [], model=_DIRECT, media=[part])
    [request] = chat.sent
    assert request.headers.get("openai-organization") == "org-fixture-a"
    assert [_carried(p) for p in _media_parts(json.loads(request.content))] == [PDF]


def _sdk_without_redirect_refusal(monkeypatch):
    """An openai SDK without the Default client class: every SDK send takes the SDK's own client, recorded at the
    connection layer (never a network)."""
    from ouroboros import net_transport
    from tests._openrouter_wire import _socket_wire

    sent: list = []
    _socket_wire(monkeypatch, _peer(sent))
    monkeypatch.setattr(net_transport, "redirect_free_sdk_client", lambda: False)
    monkeypatch.setattr(net_transport, "sdk_http_client", lambda *_a, **_kw: None)
    return sent


_UNBOUND = "cannot build a client that refuses redirects"


def test_without_a_redirect_free_client_main_asks_its_question_and_says_why_the_original_stayed(chat, monkeypatch):
    from ouroboros.llm import LLMClient

    _gateway(monkeypatch)
    sent = _sdk_without_redirect_refusal(monkeypatch)
    prepared = chat.send(chat.message(("clip.mp4", MP4), ("dot.png", PNG), turn=_turn(COMPATIBLE)), model=COMPATIBLE)
    LLMClient().chat(messages=prepared, model=COMPATIBLE, max_tokens=16)
    [request] = sent  # the route's ordinary client carries the text
    body = json.loads(request.content)
    assert originals(body) == [] and "When does the tone start?" in request.content.decode()
    assert _UNBOUND in request.content.decode() and b"image_url" in request.content and b"_media_send" not in request.content


def test_without_a_redirect_free_client_a_vision_call_stops_before_any_send(chat, monkeypatch):
    from ouroboros.llm import LLMClient
    from ouroboros.tools.vision_media import media_part, pin_required_original

    _catalog(_ALL, "google/gemini-fixture")
    part = pin_required_original(media_part(MP4, "video/mp4", "video", "clip.mp4"), GEMINI)
    sent = _sdk_without_redirect_refusal(monkeypatch)
    with pytest.raises(Exception, match=f"VLM_NO_MEDIA_ROUTE: nothing was sent: .*{_UNBOUND}"):
        LLMClient().vision_query("When?", [], model=GEMINI, media=[part])
    assert sent == [] and chat.sent == []


def test_an_original_that_reaches_a_transport_without_redirect_refusal_is_not_sent(chat, monkeypatch):
    from ouroboros import llm_routing
    from ouroboros.llm import LLMClient
    from ouroboros.tools.vision_media import INLINE_ORIGINAL_TARGET_KEY
    from ouroboros.transport_custody import ProviderNotDispatched

    _gateway(monkeypatch)
    _sdk_without_redirect_refusal(monkeypatch)
    target = {**LLMClient()._resolve_remote_target(COMPATIBLE), "follow_redirects": False}
    assert llm_routing._remote_http_client(target)[0] is None  # control: without an original the old fallback stands
    with pytest.raises(ProviderNotDispatched, match="carries an attached original"):
        llm_routing._remote_http_client({**target, INLINE_ORIGINAL_TARGET_KEY: True})


# --- Where the client is built, and a wire read only at dispatch: one send, one history (integration, 2026-12-11) ---

def _held_only_by_ordinary_clients(monkeypatch):
    """An SDK that has the Default client class whose constructor still refuses the redirect-free form: only the
    route's ordinary client builds (recorded by the ``chat`` fixture's in-memory receiver, never a network)."""
    from ouroboros import net_transport

    built = net_transport.sdk_http_client
    monkeypatch.setattr(net_transport, "redirect_free_sdk_client", lambda: True)
    monkeypatch.setattr(net_transport, "sdk_http_client", lambda target, *, follow_redirects=True: (
        built(target, follow_redirects=True) if follow_redirects else None))


def test_a_redirect_free_client_that_cannot_be_built_still_sends_main_its_question_once(chat, monkeypatch):
    from ouroboros.llm import LLMClient
    from ouroboros.loop_llm_call import _prepare_main_messages
    from ouroboros.tools import vision_media

    _gateway(monkeypatch)
    _held_only_by_ordinary_clients(monkeypatch)
    usage: dict = {}
    content = chat.message(("clip.mp4", MP4), ("dot.png", PNG), turn=_turn(COMPATIBLE))
    prepared = _prepare_main_messages([{"role": "user", "content": content}], model=COMPATIBLE, llm=LLMClient(),
                                      accumulated_usage=usage, drive_root=chat.data, task_id="media-task",
                                      event_queue=None, use_local=False, model_account_override=None)
    assert len(_media_parts({"messages": prepared})) == 2  # bound as bytes: the class exists
    llm = LLMClient()
    llm.chat(messages=prepared, model=COMPATIBLE, max_tokens=16)
    [request] = chat.sent  # one send, on the route's ordinary client
    text = request.content.decode()
    assert originals(json.loads(request.content)) == [] and "When does the tone start?" in text
    assert _UNBOUND in text and "image_url" in text and "_media_send" not in text
    [rep] = usage["_media_projection"]["parts"].values()
    assert vision_media._UNHELD in rep["note"] and "bytes" not in rep  # what this answer read, recorded
    chat.sent.clear()
    llm.chat(messages=[{"role": "user", "content": "plain words"}], model=COMPATIBLE, max_tokens=16)
    assert len(chat.sent) == 1  # control: an ordinary send is untouched


def test_a_vision_original_whose_redirect_free_client_cannot_be_built_is_refused_not_replaced(chat, monkeypatch):
    from ouroboros.llm import LLMClient
    from ouroboros.tools.vision_media import MediaRecipientChanged, media_part, pin_required_original

    _catalog(_ALL, "google/gemini-fixture")
    _held_only_by_ordinary_clients(monkeypatch)
    part = pin_required_original(media_part(MP4, "video/mp4", "video", "clip.mp4"), GEMINI)
    messages = [{"role": "user", "content": [{"type": "text", "text": "When?"}, part]}]
    with pytest.raises(MediaRecipientChanged, match=f"VLM_NO_MEDIA_ROUTE: nothing was sent: .*{_UNBOUND}"):
        LLMClient().chat(messages=messages, model=GEMINI, max_tokens=16)  # where the SDK client is built
    assert chat.sent == []


@pytest.mark.parametrize("history", ["read by an earlier answer", "fresh"])
def test_a_wrap_up_priced_on_a_wire_read_only_at_dispatch_notes_the_original_as_its_send_does(
        isolated, install_http, monkeypatch, history):
    import copy
    import queue

    from ouroboros.llm import LLMClient
    from ouroboros.loop_llm_call import call_llm_with_retry
    from ouroboros.task_pacing import forced_candidate_predicate, prospective_wrapup_attempt_request
    from ouroboros.tools import vision_media
    from tests._ollama import TARGET, OllamaHTTP, _compatible_target

    _compatible_target(monkeypatch, TARGET["base_url"])
    model = "openai-compatible::mock-model"
    server = install_http(OllamaHTTP())
    monkeypatch.setattr(vision_media, "media_route_key", lambda *_a, **_kw: "fixture-recipient")
    part = vision_media.media_part(MP4, "video/mp4", "video", "clip.mp4")
    rep = vision_media._MediaRepresentation(bytes="fixture-recipient", tokens=vision_media.media_token_proxy(part),
                                            carried=history != "fresh", row=0, historical=False)
    messages = [{"role": "user", "content": [{"type": "text", "text": "Look"}, {
        **part, "_media_send_recipient": "fixture-recipient", "_media_rep": rep}]},
                {"role": "assistant", "content": "seen"}, {"role": "user", "content": "When?"}]
    notes, omit = [], vision_media.omit_unmapped_originals

    def noting(*args, **kwargs):  # the copy each side hands its native wire, recorded
        out = omit(*args, **kwargs)
        notes.append([p["text"] for row in out if isinstance(row.get("content"), list)
                      for p in row["content"] if "original" in p.get("text", "")])
        return out

    monkeypatch.setattr(vision_media, "omit_unmapped_originals", noting)
    llm, logs, admitted = LLMClient(), isolated / "logs", []
    logs.mkdir()
    priced = prospective_wrapup_attempt_request(llm=llm, messages=copy.copy(messages), model=model,
                                                reasoning_effort="low", task_id="media-task")
    assert dict(rep) == {"bytes": "fixture-recipient", "tokens": rep["tokens"], "carried": history != "fresh",
                         "row": 0, "historical": False}  # the estimate changed no history
    assert not server.posts
    # The forced send as the wrap-up makes it: admitted only if its sealed wire (clock-free SHA) is the priced one.
    predicate = forced_candidate_predicate(priced, None)
    call_llm_with_retry(llm, [{"role": "user", "content": "When?"}], model, None, "low", 1, logs, "media-task", 1,
                        queue.Queue(), {}, initial_messages=messages,
                        candidate_predicate=lambda actual: admitted.append(predicate(actual)) or admitted[-1])
    assert admitted[:1] == [True]
    [sent] = server.posts  # one send
    priced_note, dispatched_note = notes
    assert priced_note == dispatched_note and priced_note[0] in json.dumps(sent["messages"], ensure_ascii=False)
    assert ("carried in an earlier request" in priced_note[0]) is (history != "fresh") and "note" in rep


# --- What the SDK adds from its environment: a possible other account holds the original back (2026-12-11) ----------

_SDK_ADDS = {"OPENAI_CUSTOM_HEADERS": "X-Fixture-Tenant: fixture-b", "OPENAI_ORG_ID": "org-fixture-b"}


def test_with_nothing_added_by_its_environment_an_original_goes_as_the_routes_own_account(chat, monkeypatch):
    _gateway(monkeypatch)
    prepared = chat.send(chat.message(("clip.mp4", MP4), turn=_turn(COMPATIBLE)), model=COMPATIBLE)
    request, body = chat.wire(prepared, model=COMPATIBLE)
    assert originals(body) == [MP4] and request.headers.get_list("authorization") == ["Bearer dummy-gateway-key"]
    assert not {"openai-organization", "openai-project", "x-fixture-tenant"} & set(request.headers.keys())


def test_main_asks_its_question_without_the_original_when_the_sdk_environment_may_name_another_account(
        chat, monkeypatch):
    from ouroboros.llm import LLMClient

    _gateway(monkeypatch)
    prepared = chat.send(chat.message(("clip.mp4", MP4), ("dot.png", PNG), turn=_turn(COMPATIBLE)), model=COMPATIBLE)
    for name, value in _SDK_ADDS.items():
        monkeypatch.setenv(name, value)
    llm = LLMClient()
    llm.chat(messages=prepared, model=COMPATIBLE, max_tokens=16)
    [request] = chat.sent  # one send: the original became a note before it
    text = request.content.decode()
    assert originals(json.loads(request.content)) == [] and "When does the tone start?" in text and "image_url" in text
    assert "OPENAI_ORG_ID, OPENAI_CUSTOM_HEADERS" in text and "_media_send" not in text
    assert request.headers.get("x-fixture-tenant") == "fixture-b"  # the route is reached as configured


def test_a_vision_original_is_refused_before_any_send_when_the_sdk_environment_may_name_another_account(
        chat, monkeypatch):
    from ouroboros.llm import LLMClient
    from ouroboros.tools.vision_media import MediaRecipientChanged, media_part, pin_required_original

    _catalog(_ALL, "google/gemini-fixture")
    part = pin_required_original(media_part(MP4, "video/mp4", "video", "clip.mp4"), GEMINI)
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Fixture-Tenant: fixture-b")
    with pytest.raises(MediaRecipientChanged, match="VLM_NO_MEDIA_ROUTE: nothing was sent: .*OPENAI_CUSTOM_HEADERS"):
        LLMClient().vision_query("When?", [], model=GEMINI, media=[part])
    assert chat.sent == []


def test_a_direct_openai_original_goes_with_the_organization_and_project_its_account_names(chat, monkeypatch):
    from ouroboros.llm import LLMClient
    from ouroboros.tools.vision_media import media_part, pin_required_original

    monkeypatch.setenv("OPENAI_API_KEY", "dummy-openai-key")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-fixture-a")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "OpenAI-Project: proj-fixture-a")
    _catalog(_ALL, "gpt-fixture", provider="openai", base_url="https://api.openai.com/v1", api_key="dummy-openai-key")
    part = pin_required_original(media_part(PDF, "application/pdf", "file", "scan.pdf"), _DIRECT)
    LLMClient().vision_query("When?", [], model=_DIRECT, media=[part])
    [request] = chat.sent
    assert request.headers.get_list("authorization") == ["Bearer dummy-openai-key"]
    assert request.headers.get_list("openai-project") == ["proj-fixture-a"]
    assert request.headers.get("openai-organization") == "org-fixture-a"
    assert [_carried(p) for p in _media_parts(json.loads(request.content))] == [PDF]


def test_a_keyless_endpoint_takes_its_original_while_the_authorization_it_never_sends_is_set(chat, monkeypatch):
    _gateway(monkeypatch, key="")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer dummy-never-sent")
    prepared = chat.send(chat.message(("scan.pdf", PDF), turn=_turn(COMPATIBLE)), model=COMPATIBLE)
    request, body = chat.wire(prepared, model=COMPATIBLE)
    assert originals(body) == [PDF] and "authorization" not in request.headers
