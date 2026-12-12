"""An attached original's representation is decided once per conversation and stays honest (review of 2026-12-11).

A Main request whose inline original alone keeps it out of the window goes out with the same question and a note
naming why, instead of the turn stopping before dispatch; an original an answered request carried keeps its place,
and one it carried as a note never returns as bytes; a request that no longer carries what an earlier one did says so
to the model, to the observer of sent history and to its physical attempt's record; a ``vlm_query`` original whose
wire is found only at dispatch to have no form for it is not processed, and its caller is told so. Every byte is an
inert synthetic marker; the receiver is an in-memory double, and no key or network is used.
"""
from __future__ import annotations

import json
import socket
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests._openrouter_wire import isolated as isolated  # noqa: F401 - fixture
from tests._vision_media_fixtures import (
    _ALL,
    GEMINI,
    MP4,
    OGG,
    PDF,
    _carried,
    _catalog,
    _media_parts,
)
from tests._vision_media_fixtures import chat as chat

QUESTION = "When does the tone start?"


def _occurrences(content):
    from ouroboros.tools.vision_media import MEDIA_REF_KEY, _occurrence

    return [_occurrence(block[MEDIA_REF_KEY]) for block in content if isinstance(block, dict) and MEDIA_REF_KEY in block]


def _project(content, usage, model=GEMINI, *, rows=None):
    from ouroboros.tools.vision_media import project_media_originals

    return project_media_originals(rows or [{"role": "user", "content": content}], model, False, usage)


def _carried_bytes(prepared):
    return [_carried(part) for row in prepared if isinstance(row.get("content"), list)
            for part in row["content"] if part.get("type") in ("video_url", "input_audio", "file")]


# --- A size refusal its originals explain: the same question, with a note --------------------------------------------

@pytest.mark.parametrize("mib,withheld,long_chat", [(1, False, False), (4, True, False), (4, True, True),
                                                  (1, False, True)])
def test_a_window_the_original_alone_overfills_still_gets_the_question(chat, monkeypatch, mib, withheld, long_chat):
    """The real Main fit and Chat HTTP body keep the question. A long chat first has to reclaim replaceable host
    facts, then decide whether the same PDF now fits or whether only the text does."""
    from ouroboros import loop, loop_llm_call
    from ouroboros.context_budget import bound_host_row
    from ouroboros.context_view_facts import CONTEXT_FACTS_NAME
    from ouroboros.llm import LLMClient
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.tools.vision_media import _WITHHELD_KEY
    from tests._context_fit_fixtures import _plan
    from tests._openai_sse import streamed_reply
    from tests._openrouter_wire import _keepalive_wire

    _catalog(_ALL)
    _keepalive_wire(monkeypatch, lambda request: chat.sent.append(request) or streamed_reply())  # Main streams
    monkeypatch.setattr(socket.socket, "connect", lambda *_a, **_k: (_ for _ in ()).throw(OSError("no network")))
    monkeypatch.setattr(loop, "_server_web_allowed_by_task", lambda _ctx: False)
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_k: True)
    scan = PDF + bytes(mib * 1024 * 1024)
    content = chat.message(("scan.pdf", scan), words=QUESTION)
    canonical = [{"role": "system", "content": "SYS"}, {"role": "user", "content": content}]
    if long_chat:
        canonical.extend([
            bound_host_row(CONTEXT_FACTS_NAME, "[CONTEXT_FACTS] " + "old context capacity detail. " * 30_000),
            bound_host_row(CONTEXT_FACTS_NAME, "[CONTEXT_FACTS] Latest context capacity detail."),
        ])
    tools = ToolRegistry(repo_dir=chat.data.parent, drive_root=chat.data)
    tools._ctx.task_id = "media-task"
    (chat.data / "logs").mkdir(exist_ok=True)
    ctx = loop._RoundModelCallContext(
        llm=LLMClient(), messages=list(canonical), tools=tools,
        context_fit_plan=replace(_plan(preferred="max", window=128_000), model=GEMINI, provider="openrouter"),
        active_model=GEMINI, tool_schemas=[], active_effort="medium", max_retries=3, drive_logs=chat.data / "logs",
        task_id="media-task", round_idx=1, event_queue=None, accumulated_usage={}, task_type="task",
        active_use_local=False, active_context_mode="max", drive_root=chat.data, model_role="main")
    msg, _cost, _mode = loop._call_round_model(ctx)
    assert msg is not None, {k: str(v)[:400] for k, v in ctx.accumulated_usage.items() if "err" in k or "fail" in k}
    [request] = chat.sent
    body = json.loads(request.content)
    assert body["model"] == "google/gemini-fixture"  # same model, same route
    words = json.dumps(body["messages"])
    assert words.count(QUESTION) == 1
    if withheld:
        assert _media_parts(body) == [] and len(request.content) < len(scan)
        assert "would exceed the context window of" in words and "vlm_query file_path=" in words
        assert list(ctx.accumulated_usage[_WITHHELD_KEY]) == _occurrences(content)
    else:
        assert [_carried(part) for part in _media_parts(body)] == [scan]
        assert _WITHHELD_KEY not in ctx.accumulated_usage
    if withheld or long_chat:
        rows = [json.loads(line) for line in (chat.data / "logs" / "events.jsonl").read_text().splitlines()]
        refused = [row for row in rows if row.get("checkpoint_kind") == "context_fit_refused"]
        assert len(refused) == (2 if long_chat and withheld else 1)
        if long_chat:
            assert "old context capacity detail" not in words
            allowance = 32 * (len(scan) // 1024 + 1)
            assert -refused[0]["free_tokens"] > allowance
            if withheld:
                assert 0 < -refused[1]["free_tokens"] <= allowance
    # The original, its custody and its recipient stay: the transcript still names it, the file is untouched.
    assert ctx.messages[1]["content"] == content
    [ref] = [block["_media_original"] for block in content if "_media_original" in block]
    assert open(ref["path"], "rb").read() == scan


def test_withholding_needs_the_originals_to_explain_the_excess(chat):
    from ouroboros.tools.vision_media import _PROJECTED_KEY, _WITHHELD_KEY, withhold_for_fit

    _catalog(_ALL)
    content = chat.message(("clip.mp4", MP4), ("voice.ogg", OGG))
    usage: dict = {}
    _project(content, usage)
    share = sum(rep["tokens"] for rep in usage[_PROJECTED_KEY]["parts"].values())

    def refused(excess, density=1.0):
        return {"free_tokens": -excess, "physical_context": {"measurement_density": density}}

    assert not withhold_for_fit(dict(usage), refused(share + 1))  # the passes own a request too large without them
    assert not withhold_for_fit({}, refused(1))  # nothing carried
    small = dict(usage)
    assert withhold_for_fit(small, refused(1)) and len(small[_WITHHELD_KEY]) == 1  # the newest, only as much as needed
    assert withhold_for_fit(dict(usage), refused(share + 1, density=1.5))  # measured units
    provider = dict(usage)
    assert withhold_for_fit(provider, None) and len(provider[_WITHHELD_KEY]) == 2  # a provider's refusal names no excess
    assert all("refused the request that carried it" in why for why in provider[_WITHHELD_KEY].values())


# --- Stable decisions -----------------------------------------------------------------------------------------------

def test_an_original_an_answer_read_keeps_its_place_and_its_catalog_decision(chat, monkeypatch):
    """15+10 MiB in kind: an older original an answered request carried keeps its bytes when a newer one would
    displace it, and an expired catalog does not take it away; a note, once answered on, is never bytes again."""
    from ouroboros.tools import vision_media
    from ouroboros.tools.vision_media import settle_media_seen

    _catalog(_ALL)
    monkeypatch.setattr(vision_media, "MEDIA_MAX_BYTES", len(MP4) + len(OGG) - 1)
    usage: dict = {}
    old = chat.message(("old.mp4", MP4))
    rows = [{"role": "user", "content": old}]
    assert _carried_bytes(_project(old, usage, rows=rows)) == [MP4]
    settle_media_seen(usage, None, rows)
    rows += [{"role": "assistant", "content": "It starts at once."}, {"role": "user", "content": chat.message(("new.ogg", OGG))}]
    sent = _project(None, usage, rows=rows)
    assert _carried_bytes(sent) == [MP4]  # the newer one does not displace what the conversation already read
    assert "originals this conversation already carries and newer originals already fill" in json.dumps(sent)
    settle_media_seen(usage, None, rows)
    _catalog(["text"])  # the catalog now lists no video: the decision already taken stands for the same route
    monkeypatch.setattr(vision_media, "MEDIA_MAX_BYTES", 10 * len(MP4 + OGG))  # room for both again
    again = _project(None, usage, rows=rows)
    assert _carried_bytes(again) == [MP4]  # the voice note stays a note: never resurrected by new room
    assert "lists no audio input" not in json.dumps(again)


def test_the_same_bytes_attached_again_are_decided_afresh(chat):
    """Decisions bind one attachment, not its bytes: the same file attached again after an omission is new."""
    from ouroboros.tools.vision_media import _WITHHELD_KEY, settle_media_seen, withhold_for_fit

    _catalog(_ALL)
    usage: dict = {}
    first = chat.message(("clip.mp4", MP4))
    rows = [{"role": "user", "content": first}]
    _project(None, usage, rows=rows)
    assert withhold_for_fit(usage, {"free_tokens": -1})
    noted = _project(None, usage, rows=rows)
    assert _carried_bytes(noted) == [] and "would exceed the context window" in json.dumps(noted)
    settle_media_seen(usage, None, rows)
    second = chat.message(("clip.mp4", MP4), words="Here it is again.")
    assert _occurrences(second) != _occurrences(first)
    rows += [{"role": "assistant", "content": "I could not read it."}, {"role": "user", "content": second}]
    sent = _project(None, usage, rows=rows)
    assert _carried_bytes(sent) == [MP4] and list(usage[_WITHHELD_KEY]) == _occurrences(first)


# --- A changed representation is a named, measured break ------------------------------------------------------------

def test_a_request_that_no_longer_carries_what_an_answer_read_is_a_named_break(chat):
    from ouroboros.physical_attempt_context import PhysicalAttemptContext
    from ouroboros.tools.vision_media import changed_media_rows, settle_media_seen, withhold_for_fit
    from ouroboros.transcript_prefix import observe_send, prefix_class, refresh_attempt_prefix

    _catalog(_ALL)
    slot, usage = SimpleNamespace(), {}
    rows = [{"role": "system", "content": "SYS"}, {"role": "user", "content": chat.message(("clip.mp4", MP4))}]
    _project(None, usage, rows=rows)
    settle_media_seen(usage, slot, rows)
    assert observe_send(slot, rows, round_idx=1) is None
    rows = [*rows, {"role": "assistant", "content": "At 0:02."}, {"role": "user", "content": "And the second tone?"}]
    kept = _project(None, usage, rows=rows)  # still carried: a pure append
    assert _carried_bytes(kept) == [MP4] and changed_media_rows(usage) == []
    settle_media_seen(usage, slot, rows)
    assert observe_send(slot, rows, round_idx=2) is None
    rows = [*rows, {"role": "assistant", "content": "At 0:05."}, {"role": "user", "content": "And the third?"}]
    _project(None, usage, rows=rows)
    assert withhold_for_fit(usage, {"free_tokens": -1})
    noted = _project(None, usage, rows=rows)
    text = json.dumps(noted)
    assert "carried in an earlier request of this conversation, so replies above may have read it" in text
    assert "Answer about it only from what this conversation has read" in text
    # The physical attempt of the changed request departs at that row, before it is sent.
    assert changed_media_rows(usage) == [1]
    bound = PhysicalAttemptContext("owner_max", "max", "cold_estimate", "", "r", None, None, False, False,
                                   prefix={"departs": "append"})
    physical = refresh_attempt_prefix(bound, usage, GEMINI, False)
    assert physical.prefix["departs"] == "messages" and physical.prefix["index"] == 1
    assert prefix_class(physical.prefix) == ("history_rewritten", "media_original")
    # Its answer: the observer counts the break at that row, named.
    settle_media_seen(usage, slot, rows)
    fact = observe_send(slot, rows, round_idx=3)
    assert fact["index"] == 1 and fact["kind"] == "rewritten" and fact["sanctioned_by"] == "media_original"
    # Decided now: the next request extends it.
    rows = [*rows, {"role": "assistant", "content": "I cannot tell."}, {"role": "user", "content": "Fine."}]
    _project(None, usage, rows=rows)
    assert changed_media_rows(usage) == []
    settle_media_seen(usage, slot, rows)
    assert observe_send(slot, rows, round_idx=4) is None


# --- A wire found only at dispatch: Main keeps its words, a Vision call is not processed -----------------------------

def _late_ollama(monkeypatch, served):
    from ouroboros import llm_ollama

    monkeypatch.setattr(llm_ollama, "is_ollama", lambda *_a, **_k: True)
    monkeypatch.setattr(llm_ollama, "chat_ollama", lambda target, messages, *_a, **_k: served.append(messages) or (
        {"role": "assistant", "content": "ok"}, {"prompt_tokens": 1, "completion_tokens": 1}))


def test_a_vision_call_whose_wire_is_native_ollama_at_dispatch_is_not_processed(chat, monkeypatch):
    from ouroboros.llm import LLMClient
    from ouroboros.tools.vision_media import MediaRecipientChanged, media_part, pin_required_original

    _catalog(_ALL)
    served: list = []
    _late_ollama(monkeypatch, served)
    part = pin_required_original(media_part(MP4, "video/mp4", "video", "clip.mp4"), GEMINI)
    with pytest.raises(MediaRecipientChanged, match="VLM_NO_MEDIA_ROUTE: nothing was sent: .*the original was not processed"):
        LLMClient().vision_query("When?", [], model=GEMINI, media=[part])
    assert served == [] and chat.sent == []


def test_main_on_a_wire_found_only_at_dispatch_keeps_its_words_and_its_record_says_so(chat, monkeypatch):
    from ouroboros.llm import LLMClient
    from ouroboros.loop_llm_call import _prepare_main_messages
    from ouroboros.tools.vision_media import _PROJECTED_KEY, settle_media_seen

    _catalog(_ALL)
    served: list = []
    _late_ollama(monkeypatch, served)
    usage: dict = {}
    rows = [{"role": "user", "content": chat.message(("clip.mp4", MP4))}]
    prepared = _prepare_main_messages(rows, model=GEMINI, llm=LLMClient(), accumulated_usage=usage,
                                      drive_root=chat.data, task_id="media-task", event_queue=None, use_local=False)
    assert _carried_bytes(prepared) == [MP4]
    LLMClient().chat(messages=prepared, model=GEMINI, max_tokens=16)
    [sent] = served
    text = json.dumps(sent)
    assert QUESTION in text and "native Ollama chat wire has no form for it" in text and not _carried_bytes(sent)
    [rep] = usage[_PROJECTED_KEY]["parts"].values()
    assert "bytes" not in rep and "native Ollama" in rep["note"]  # what was actually sent, not what was prepared
    settle_media_seen(usage, None, rows)
    monkeypatch.undo()  # the gateway is an ordinary one again; the conversation's note stays a note
    _catalog(_ALL)
    again = _prepare_main_messages(rows, model=GEMINI, llm=LLMClient(), accumulated_usage=usage,
                                   drive_root=chat.data, task_id="media-task", event_queue=None, use_local=False)
    assert _carried_bytes(again) == [] and "native Ollama chat wire" in json.dumps(again)


def test_a_price_estimate_binds_a_copy_without_recording_a_send(chat):
    from ouroboros.llm import LLMClient
    from ouroboros.tools.vision_media import (_PROJECTED_KEY, bind_for_target, bind_projected_originals,
                                              omit_unmapped_originals)

    _catalog(_ALL)
    usage: dict = {}
    prepared = _project(chat.message(("clip.mp4", MP4)), usage)
    other = {"provider": "openai", "base_url": "https://elsewhere.invalid/v1", "resolved_model": "x"}
    priced = bind_projected_originals([dict(row) for row in prepared], GEMINI, other, record=False)
    assert not _carried_bytes(priced)
    [rep] = usage[_PROJECTED_KEY]["parts"].values()
    assert "bytes" in rep  # the estimate dispatched nothing: the record still holds what the copy carries
    bound, target = bind_for_target(prepared, GEMINI, LLMClient()._resolve_remote_target(GEMINI))
    unchanged = dict(target)
    priced = omit_unmapped_originals(bound, "native Ollama chat", target, record=False)
    assert not _carried_bytes(priced) and _carried_bytes(bound) == [MP4]
    assert QUESTION in json.dumps(priced) and target == unchanged and "bytes" in rep


# --- A change only the final dispatch makes reaches that attempt's own record ----------------------------------------

@pytest.mark.parametrize("change", ["connection", "native Ollama", "Ollama retired unsent"])
def test_an_original_only_the_dispatch_notes_departs_in_the_final_attempt(chat, monkeypatch, change):
    """An answered request carried the clip; the next is prepared carrying it too, so the loop's fact for it reads an
    append. Only then the connection moves (another key for the same model) or the gateway proves native Ollama: the
    final candidate carries the same words and a note, nothing of the clip, and the attempt built from it departs at
    the clip's row as ``media_original``. A native route retired before it sent leaves the clip and the append."""
    from ouroboros import llm_attempt, llm_fallback, llm_ollama
    from ouroboros.llm import LLMClient
    from ouroboros.physical_attempt_context import PhysicalAttemptContext
    from ouroboros.tools.vision_media import _PROJECTED_KEY, settle_media_seen
    from ouroboros.transcript_prefix import prefix_class, refresh_attempt_prefix
    from ouroboros.usage_accounting import bind_physical_attempt_context

    _catalog(_ALL)
    slot, usage = SimpleNamespace(), {}
    rows = [{"role": "system", "content": "SYS"}, {"role": "user", "content": chat.message(("clip.mp4", MP4))}]
    _project(None, usage, rows=rows)
    settle_media_seen(usage, slot, rows)
    rows = [*rows, {"role": "assistant", "content": "At 0:02."}, {"role": "user", "content": "And the second tone?"}]
    prepared = _project(None, usage, rows=rows)
    assert _carried_bytes(prepared) == [MP4]
    # Other preparations must not evict this live copy's disposition, even if none is answered.
    for _ in range(257):
        _project(None, {}, rows=rows)
    stale = refresh_attempt_prefix(PhysicalAttemptContext("owner_max", "max", "cold_estimate", "", "r", None, None,
                                                          False, False, prefix={"departs": "append"}), usage, GEMINI, False)
    assert stale.prefix == {"departs": "append"}  # what loop_llm_call binds before dispatch

    built, served, real = [], [], llm_attempt._attempt_request
    spy = lambda *a, **k: built.append(real(*a, **k)) or built[-1]  # noqa: E731 - the real constructor, observed
    for module in (llm_attempt, llm_fallback):
        monkeypatch.setattr(module, "_attempt_request", spy)
    if change == "connection":
        monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-moved-account-key")
    else:
        def native(target, messages, *_a, **_k):
            served.append(messages)
            spy(target, {"model": "gemini-fixture", "messages": messages})  # the native candidate's own request
            if change == "Ollama retired unsent":
                raise llm_ollama.OllamaProgramChanged("another program")
            return {"role": "assistant", "content": "ok"}, {"prompt_tokens": 1, "completion_tokens": 1}
        monkeypatch.setattr(llm_ollama, "is_ollama", lambda *_a, **_k: True)
        monkeypatch.setattr(llm_ollama, "chat_ollama", native)
    with bind_physical_attempt_context(stale):
        LLMClient().chat(messages=prepared, model=GEMINI, max_tokens=16)

    final = built[-1]
    [rep] = usage[_PROJECTED_KEY]["parts"].values()
    if change == "Ollama retired unsent":  # the /v1 send that served it carried the clip: its record and append stand
        [request] = chat.sent
        assert [_carried(p) for p in _media_parts(json.loads(request.content))] == [MP4]
        assert final.physical_context.prefix["departs"] == "append" and "bytes" in rep
        return
    sent = served[-1] if served else json.loads(chat.sent[-1].content)["messages"]
    text = json.dumps(sent)
    assert QUESTION in text and "And the second tone?" in text and not _carried_bytes(sent)
    assert "carried in an earlier request of this conversation, so replies above may have read it" in text
    assert final.physical_context.prefix["departs"] == "messages" and final.physical_context.prefix["index"] == 1
    assert prefix_class(final.physical_context.prefix) == ("history_rewritten", "media_original")
    assert "note" in rep and "bytes" not in rep  # and its answer is the observer's named break (above)


def _checkpoint_registry(root, task_id, attempt):
    """The real tool registry this consumer needs: a durable root, the attempt's identity and the
    fit plan the checkpoint restores. Nothing else of the loop's machinery is faked."""
    from ouroboros.tools.registry import ToolRegistry
    from tests._context_fit_fixtures import _plan

    registry = ToolRegistry(repo_dir=root, drive_root=root)
    ctx = registry._ctx
    ctx.task_id, ctx.task_attempt = task_id, attempt
    ctx.context_fit_plan = _plan(preferred="max", window=500_000)
    return registry


@pytest.mark.parametrize("prior", ["carried", "omitted", "unknown"])
def test_a_new_work_id_restores_only_evidenced_media_history(chat, monkeypatch, prior):
    from ouroboros import working_checkpoint as wc
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.vision_media import _PROJECTED_KEY, _WITHHELD_KEY, settle_media_seen

    _catalog(_ALL)
    rows = [{"role": "system", "content": "SYS"}, {"role": "user", "content": chat.message(("clip.mp4", MP4))}]
    saved_usage = {"cost": 3.0}
    if prior == "omitted":
        _catalog(["text"])
    prepared = _project(None, saved_usage, rows=rows)
    _, body = chat.wire(prepared)
    if prior != "unknown":
        assert [_carried(p) for p in _media_parts(body)] == ([MP4] if prior == "carried" else [])
        settle_media_seen(saved_usage, None, rows)
    else:
        # Keep an unconfirmed projection in the checkpoint to catch promotion into answered history.
        assert _PROJECTED_KEY in saved_usage
    rows += [{"role": "assistant", "content": "My earlier answer."}, {"role": "user", "content": "And now?"}]

    write_task_result(chat.data, "media-task", "running")
    tools = _checkpoint_registry(chat.data, "media-task", 1)
    assert wc.save_round(SimpleNamespace(tools=tools, messages=rows, llm_trace={"tool_calls": []},
        accumulated_usage=saved_usage, round_idx=2, tool_schemas=[], owner_msg_seen=set(), budget_tail="tool"), "ready")
    successor = {"id": "media-retry"}
    assert wc.attach_recovery(chat.data, successor, source_task_id="media-task", from_attempt=1, cause="worker_crash")
    tools = _checkpoint_registry(chat.data, "media-retry", 2)
    tools._ctx.working_recovery = successor["_working_recovery"]
    messages, usage = [], {}
    wc.resume_from_working(tools, wc.load_recovery(tools._ctx), messages, {}, usage, set())
    assert set(usage).isdisjoint({"cost", _PROJECTED_KEY, _WITHHELD_KEY})
    _catalog(_ALL)
    if prior != "omitted":  # a new recipient can't use the original despite the previous activity
        monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-new-account")
    _, body = chat.wire(_project(None, usage, rows=messages))
    assert _media_parts(body) == []
    words = json.dumps(body["messages"])
    assert "And now?" in words and "My earlier answer." in words
    assert ("carried in an earlier request" in words) is (prior == "carried")
    assert ("Earlier delivery is not established" in words) is (prior == "unknown")
    assert ("lists no video input" in words) is (prior == "omitted")
