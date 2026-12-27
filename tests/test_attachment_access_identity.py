"""Which call a read of an owner's file belongs to, and which request an answer names (``ouroboros/attachment_access.py``,
``ouroboros/tools/vision_media.py``). A provider may reuse its call ids, so the answer's receipt, the media projection
and what an answered Reply retires go by the host invocation. An answer keeps what the request that wrote it carried,
also when a later round or a forced wrap-up chooses it by digest; a wrap-up's own words name the wrap-up's request.
Declared files that share one staged copy stay apart: what names only that copy settles none of them.

Synthetic files, sends and outcomes only: no model or provider is asked."""
from __future__ import annotations

import copy
import hashlib
import json
import queue
from types import SimpleNamespace

import pytest

from ouroboros import attachment_access as aa
from ouroboros.context_compaction import context_units
from ouroboros.delivery_facts import release_candidate
from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY, make_tool_result_record, result_invocation_id
from ouroboros.tools import vision_media as media
from ouroboros.vision_routing import _image_digest
from tests._openrouter_wire import isolated  # noqa: F401 - fixture
from tests._vision_media_fixtures import GEMINI, _ALL, _carried, _catalog, _wav
from tests._vision_media_fixtures import chat as chat  # noqa: F401 - fixture
from tests.test_attachment_access import (
    SYSTEM, _answered, _entry, _image, _media, _owner, _read_exchange, _read_trace, _register, _rows, _slot,
)
from tests.test_owner_relay import _forced_reply_json, _replies
from tests.test_vision_media_local_read import _capture, _tool
from tests.test_vision_media_projection import _owner as _addressed
from tests.test_vision_media_projection import _parts
from tests.test_work_reply_finish import _finish


@pytest.fixture
def sealed(monkeypatch):
    """A synthetic send's manifest is its own reference (explicit: the ``chat`` tests make real physical attempts)."""
    monkeypatch.setattr("ouroboros.observability.read_call_manifest_ref", lambda _root, ref, **_kw: ref)


def _texts(slot, store, *names, source="opening", real=False):
    """``real``: declared by the digest of the bytes a real read opens, ``text of <name>``."""
    _register(slot, store, [_entry(n, name, name, mime="text/plain", image=False, sha=hashlib.sha256(
        f"text of {name}".encode()).hexdigest() if real else "") for n, name in enumerate(names, 1)], [],
              [(n, "not_selected_as_image") for n in range(1, len(names) + 1)], source=source)


def _read(store, name, run="", call_id="call_0"):
    """One whole read as the transcript and the trace hold it; ``run``: its host invocation, "" for one saved without it."""
    call, row = _read_exchange(call_id, name, f"text of {name}")
    if run:
        row[TOOL_RESULT_RECORD_KEY] = make_tool_result_record(
            {"tool_call_id": call_id, "fn_name": "read_file", "invocation_id": run}, row["content"], facts={"status": "ok"})
    return [call, row], _read_trace(store, call_id, name, 0, 100, 100, status="ok", result=row["content"],
                                    **({"invocation_id": run} if run else {}))


def _units(messages, *starts):
    return [{"unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256}
            for unit in context_units(messages, scope="dialogue") if unit.start in starts]


def _said(slot, usage, *calls):
    return {row["name"]: row["access"] for row in _rows(slot, usage, {"tool_calls": list(calls)})}


def _round(slot, usage, model, *exchange):
    """One ordinary request ``model`` answered that carried these rows; no later call observes it again."""
    slot._usable_main_capture = SimpleNamespace(model=model, candidate_image_digests=frozenset())
    _answered(slot, [SYSTEM, _owner(), *exchange], usage)
    slot._last_context_observation = slot._usable_main_capture = None


def _named(rows):
    return {row["name"]: (row["access"], row.get("by")) for row in rows}


def _final(slot, usage, trace):
    """The final's rows, once the loop has let its answer go."""
    release_candidate(slot)
    return _named(aa.answer_meta({}, usage, trace, slot, receipt=slot._answer_file_receipt)[aa.FIELD])


def test_a_reused_provider_id_proves_only_the_read_whose_result_the_request_carried(tmp_path, sealed):
    slot, usage = _slot(), {}
    _texts(slot, tmp_path, "a.txt", "b.txt")
    (first, call_a), (second, call_b) = _read(tmp_path, "a.txt", "run-a"), _read(tmp_path, "b.txt", "run-b")
    messages = [SYSTEM, _owner(), *first, *second]
    _answered(slot, messages, usage, exposed=_units(messages, 4))
    assert _said(slot, usage, call_a, call_b) == {"a.txt": "unknown", "b.txt": "read"}
    _answered(slot, messages, usage)
    assert _said(slot, usage, call_a, call_b) == {"a.txt": "read", "b.txt": "read"}


@pytest.mark.parametrize("rows, calls, read", [
    ("a", "a", {"a.txt"}), ("ab", "ab", set()), ("b", "ab", set()), ("ab", "b", set()), ("aB", "aB", {"b.txt"}),
    ("A", "a", {"a.txt"}), ("AB", "ab", set()),
], ids=["one_call", "two_calls", "the_other_row_folded", "the_other_call_of_an_earlier_attempt",
        "only_the_newer_names_its_run", "only_the_row_names_its_run", "two_rows_name_runs_their_calls_do_not"])
def test_a_call_saved_without_its_run_counts_only_while_its_provider_id_is_its_own(tmp_path, sealed, rows, calls, read):
    """A capital names its run. Trace entries saved before an update name none, though their rows may."""
    slot, usage = _slot(), {}
    _texts(slot, tmp_path, "a.txt", "b.txt")
    reads = {key: _read(tmp_path, f"{key.lower()}.txt", f"run-{key}" if key.isupper() else "") for key in "abAB"}
    _answered(slot, [SYSTEM, _owner(), *(row for key in rows for row in reads[key][0])], usage)
    said = _said(slot, usage, *(reads[key][1] for key in calls))
    assert {name for name, access in said.items() if access == "read"} == read


def test_a_row_changed_since_its_record_keeps_its_identity_and_proves_nothing(tmp_path, sealed):
    slot, usage = _slot(), {}
    _texts(slot, tmp_path, "a.txt")
    exchange, call = _read(tmp_path, "a.txt", "run-a")
    exchange[1]["content"] = "a shortened view"
    _answered(slot, [SYSTEM, _owner(), *exchange], usage)
    assert result_invocation_id(exchange[1]) == "run-a" and _said(slot, usage, call) == {"a.txt": "unknown"}


def test_two_real_reads_under_one_provider_id_keep_their_own_runs(tmp_path, monkeypatch, sealed):
    """The row and the trace entry name the invocation the real executor made, each read its own."""
    from ouroboros import artifacts
    from ouroboros.loop_tool_execution import StatefulToolExecutor, handle_tool_calls
    from tests.test_tool_output_source_retention import _registry

    tools = _registry(tmp_path, monkeypatch)
    ctx, slot, usage = tools._ctx, _slot(), {}
    store = artifacts.task_artifact_dir_path(ctx.drive_root, ctx.task_id, create=True)
    (store / "attachments").mkdir(exist_ok=True)
    (logs := tmp_path / "logs").mkdir(exist_ok=True)
    _texts(slot, store, "a.txt", "b.txt", real=True)
    messages, trace, executor = [SYSTEM, _owner()], {"tool_calls": []}, StatefulToolExecutor()
    try:
        for name in ("a.txt", "b.txt"):
            (store / "attachments" / name).write_text(f"text of {name}", encoding="utf-8")
            messages.append(_read_exchange("call_0", name)[0])
            assert handle_tool_calls(messages[-1]["tool_calls"], tools, logs, ctx.task_id, executor, messages, trace,
                                     lambda _line: None) == 0
    finally:
        executor.shutdown()
    runs = [result_invocation_id(row) for row in messages if row.get("role") == "tool"]
    assert all(runs) and len(set(runs)) == 2 and runs == [call["invocation_id"] for call in trace["tool_calls"]]
    _answered(slot, messages, usage, exposed=_units(messages, 4))
    assert _said(slot, usage, *trace["tool_calls"]) == {"a.txt": "unknown", "b.txt": "read"}


def _view(registry, run):
    """One real ``view_media`` read of voice.wav, its result processed as a round's under the one id ``call_local``."""
    from ouroboros.loop_tool_execution import process_tool_results

    args = {"paths": ["voice.wav"]}
    result = registry.execute_result("view_media", args)
    assert result.status == "ok", result.text
    process_tool_results([{"fn_name": "view_media", "tool_call_id": "call_local", "invocation_id": run, "result": result.text,
                           "is_error": False, "tool_result": result, "args_for_log": args, "tool_args": args,
                           "round_id": "read-round"}], registry._ctx.messages, {"tool_calls": []}, lambda _line: None,
                         tools=registry)


@pytest.mark.parametrize("ended", ["withheld", "unknown_outcome", "answered"])
def test_a_fresh_read_under_a_reused_id_inherits_nothing_from_the_earlier_one(chat, tmp_path, ended):
    """However the first read ended, the same file read again under the same provider id is a new occurrence and goes."""
    _catalog(_ALL)
    (tmp_path / "voice.wav").write_bytes(_wav())
    registry = _tool(tmp_path, _capture(GEMINI))
    messages, usage = registry._ctx.messages, {}
    messages[0], asked = _addressed("opening", "Inspect these files"), copy.deepcopy(messages[1])

    def sent():
        return [_carried(part) for part in _parts(media.project_media_originals(messages, GEMINI, usage=usage))]

    _view(registry, "run-1")
    assert sent() == [_wav()]
    if ended == "withheld":
        assert media.withhold_refused(usage, "the provider refused it")
    elif ended == "unknown_outcome":
        media.quarantine_unknown_tool_media(usage)
    if ended != "answered":
        assert sent() == []
    media.settle_media_seen(usage, registry._ctx, messages)
    if ended == "answered":
        media.mark_media_answered(usage)
    messages += [{"role": "assistant", "content": "OK"}, _addressed("newer", "Listen to it again")]
    assert sent() == []
    messages.append(asked)
    _view(registry, "run-2")
    assert sent() == [_wav()] and len(usage["_media_projection"]["parts"]) == 2


def test_a_live_keyed_reply_retires_every_read_of_its_own_file_and_no_other(tmp_path):
    from ouroboros.tools.owner_delivery import _record_attachment_answer

    slot, usage, occ = _slot(), {}, {}
    for name in ("clip.mp4", "other.mp4"):
        [fact] = _register(slot, tmp_path, [_entry(1, name, name, mime="video/mp4", image=False)],
                           [_media(tmp_path, name, sha=f"sha-{name}")], [(1, "media_original")], source=f"row:{name}")
        occ[name] = fact["occ"]

    def read(name, **more):
        return {"bytes": "route", "tool_source": {"source_path": str(tmp_path / "attachments" / name),
                                                  "source_sha256": f"sha-{name}", "access": "read", **more}}

    def carry(parts):  # one answered request that carried these
        usage["_media_projection"] = {"owner_input": "question", "parts": parts}
        media.settle_media_seen(usage, None, [])

    def retired():
        return {key for key, item in usage["_media_seen"].items() if "answered_input" in item}

    carry({occ["clip.mp4"]: {"bytes": "route"}, "clip-read": read("clip.mp4"),
           "clip-frame": read("clip.mp4", access="sample", sample_sha256="sha-frame"),
           occ["other.mp4"]: {"bytes": "route"}, "other-read": read("other.mp4"), "loose-read": read("loose.mp4")})
    _record_attachment_answer(usage, slot, {"row:clip.mp4"}, live=False, whole=False)
    assert retired() == set()  # owed, not shown yet
    _record_attachment_answer(usage, slot, {"row:clip.mp4"}, live=True, whole=False)
    assert retired() == {occ["clip.mp4"], "clip-read", "clip-frame"}
    carry({"clip-again": read("clip.mp4")})
    assert retired() == {occ["clip.mp4"], "clip-read", "clip-frame"}  # a fresh read is its own


HELD, WORDS, KEYED = "The earlier answer.", "The wrap-up's own words.", "It says yes."
DONE = {"finish_reason_present": True, "finish_reason": "stop", "tool_call_count": 0}
CALLED, CUT = {**DONE, "finish_reason": "tool_calls", "tool_call_count": 1}, {**DONE, "finish_reason": "length"}
CHOSEN = hashlib.sha256(HELD.encode()).hexdigest()
# An earlier answer held ("stale": from before the Reply came), the provider's finish, the reply, whether its own words
# are the final, whether it answers the open Reply too (only the text form can, and never after a Stop).
WRAPUPS = {
    "prose": ("", DONE, lambda rid: {"content": WORDS}, True, False),
    "prose_over_held": ("held", DONE, lambda rid: {"content": WORDS}, True, False),
    "native": ("", CALLED, lambda rid: _finish(WORDS), True, False),
    "text": ("held", DONE, lambda rid: _forced_reply_json(relay_replies={rid: KEYED}, answer=WORDS), True, True),
    "stopped": ("", DONE, lambda rid: _forced_reply_json(relay_replies={rid: KEYED}, answer=WORDS), True, False),
    "cut_alone": ("", CUT, lambda rid: {"content": WORDS}, True, False),
    "cut_beside_held": ("held", CUT, lambda rid: {"content": WORDS}, False, False),
    "digest": ("held", DONE, lambda rid: _forced_reply_json(relay_replies={rid: KEYED}, answer_sha256=CHOSEN), False, True),
    "digest_of_stale": ("stale", DONE, lambda rid: _forced_reply_json(relay_replies={rid: KEYED}, answer_sha256=CHOSEN),
                        False, True),
    "refused_digest": ("held", DONE, lambda rid: _forced_reply_json(relay_replies={rid: KEYED}, answer_sha256="0" * 64),
                       False, False),
    "no_reply": ("held", {}, lambda rid: None, False, False),
}


@pytest.mark.parametrize("case", list(WRAPUPS))
def test_a_wrapup_names_the_request_whose_words_go_out(tmp_path, monkeypatch, sealed, case):
    """The real forced rail and its real keyed send; only the provider call is scripted. The round that wrote the held
    answer carried the read of a.txt, an ordinary round after it the read of c.txt, and the forced request the read of
    b.txt, which came with a Reply still open; the three reads share one provider id."""
    import ouroboros.loop as loop
    from ouroboros.llm_messages import project_wire_messages
    from ouroboros.model_send_seal import counted_wire_exposure
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, write_owner_message
    from ouroboros.owner_relay import owner_quote, write_relay
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    held, meta, reply, own, answers = WRAPUPS[case]
    trace = {"tool_calls": [], "reasoning_notes": []}
    registry, ctx = _delivery_ctx(tmp_path, trace)
    slot, usage = registry._ctx, ctx.accumulated_usage
    slot._accumulated_usage, slot._execution_trace, slot.current_chat_id = usage, trace, 1
    slot.event_queue = ctx.event_queue = queue.Queue()
    ctx.tool_schemas = [registry.get_schema_by_name("finish_task")]
    (read_a, call_a), (read_b, call_b), (read_c, call_c) = (_read(tmp_path, f"{at}.txt", f"run-{at}") for at in "abc")
    trace["tool_calls"] += [call_a, call_b, call_c]  # before any answer is held: they are its evidence
    _texts(slot, tmp_path, "a.txt", "c.txt")
    _round(slot, usage, "round-model", *read_a)
    if held == "stale":
        loop._replace_delivery_candidate(registry, ctx, trace, HELD, control="candidate")
    [(row, address)] = _replies(tmp_path, "What does b.txt say?")
    rid = f"work-reply:{address}"
    write_relay(tmp_path, ctx.task_id, relay_id=rid, note="", chat_id=1, teller_task_id="",
                quotes=[owner_quote(tmp_path, row, address=address)], canonical_root=tmp_path, work_reply=True)
    loop._drain_forced_owner_directives(ctx, trace)
    _texts(slot, tmp_path, "b.txt", source=address)
    if held == "held":
        loop._replace_delivery_candidate(registry, ctx, trace, HELD, control="candidate")
    _round(slot, usage, "interim-model", *read_c)
    ctx.messages.extend(read_b)
    slot._forced_attachment_access = {"by": "stale"}  # an earlier forced call's record, never this one's

    def answer(_llm, _messages, *_a, response_meta_out, **_kw):
        if case == "stopped":  # Stop now lands while the reply is written: its complete words still go out
            write_owner_message(tmp_path, REASON_OWNER_STOPPED_DIRECT_TURN, ctx.task_id, kind=KIND_FINALIZE_NOW)
        response_meta_out.update(meta)
        said = reply(rid)
        return ({"role": "assistant", **said} if said else None), 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", answer)
    monkeypatch.setattr(loop, "last_physical_attempt_capture", lambda: SimpleNamespace(
        attempt_id="forced", model="forced-model", candidate_image_digests=frozenset(), candidate_manifest_ref={
            **counted_wire_exposure({"messages": project_wire_messages(ctx.messages)}),
            "model_send_seal": {"attempt_id": "forced"}}))
    text, _usage, _trace = loop._forced_final_answer(
        ctx, prompt="[ROUND_LIMIT]", fallback_text="host words", reason_code="round_limit_exceeded")
    keyed = [event for event in list(slot.event_queue.queue) if event.get("system_type") == "relay_reply"]
    assert [(event["text"], _named(event["progress_meta"][aa.FIELD])) for event in keyed] == (
        [(KEYED, {"b.txt": ("read", "forced-model")})] if answers else [])
    assert (slot._forced_attachment_access is None) == (case == "no_reply")
    assert text == (WORDS if own else HELD) and _final(slot, usage, trace) == {
        "c.txt": ("unknown", None),  # what the round between them carried is neither answer's
        **({"a.txt": ("unknown", None), "b.txt": ("read", "forced-model")} if own else
           {"a.txt": ("read", "round-model"), "b.txt": ("unknown", None)})}


def test_a_forced_request_is_kept_apart_until_its_words_are_the_answer(tmp_path, sealed):
    slot, usage = _slot(), {}
    _texts(slot, tmp_path, "a.txt")
    exchange, call = _read(tmp_path, "a.txt", "run-a")
    messages = [SYSTEM, _owner(), *exchange]
    _answered(slot, messages, usage)
    _texts(slot, tmp_path, "late.txt", source="row:late")
    before, pending = copy.deepcopy(usage[aa.KEY]), dict(slot._attachment_files)
    usage["_media_projection"] = {"parts": {"read": {"row": 3, "kind": "audio", "bytes": "route", "tool_source": {
        "source_path": str(tmp_path / "attachments" / "a.txt"), "source_sha256": "sha-a.txt", "access": "read"}}}}
    aa.observe_forced_answer(slot, messages, usage, None)  # answered, its attempt unknown: it proves nothing
    assert usage[aa.KEY] == before and slot._attachment_files == pending
    assert "_media_projection" not in usage and "read" in usage["_media_seen"]
    assert _said(slot, usage, call) == {"a.txt": "read", "late.txt": "unknown"}
    slot._accumulated_usage, slot._execution_trace = usage, {"tool_calls": [call]}
    aa.answer_by_forced(slot, usage, answer := SimpleNamespace(file_receipt=None))
    assert _said(slot, usage, call) == {"a.txt": "unknown", "late.txt": "unknown"}
    assert {row["name"]: row["access"] for row in answer.file_receipt.values()} == _said(slot, usage, call)


@pytest.mark.parametrize("offer,resumed,checkpoint_receipt", [
    pytest.param(offer, resumed, "current", id=f"{offer}-{'checkpoint' if resumed else 'live'}")
    for offer in ("kept", "kept_and_said_again", "kept_over_new_evidence", "held", "taken", "same_words_again", "fresh_prose")
    for resumed in (False, True)
] + [pytest.param("kept", True, kind, id=kind) for kind in ("legacy", "empty")])
def test_an_answer_chosen_by_its_digest_names_the_request_that_wrote_it(tmp_path, sealed, offer, resumed,
                                                                     checkpoint_receipt):
    """The real hold, selection and checkpoint. The first round carried the read of a.txt and wrote the answer; my
    human's later words brought b.txt, whose read the next ordinary round carried. Both reads share a provider id."""
    import ouroboros.loop as loop
    from ouroboros.delivery_facts import evidence_notice_control
    from ouroboros.loop_delivery import consume_completion_request, hold_completion_response
    from ouroboros.owner_wait import continuation_state, restore_continuation_state
    from ouroboros.tools.owner_delivery import work_reply_attachment_meta
    from tests.test_acceptance_preparation_loop import _delivery_ctx
    from tests.test_completion_selection import _new_input, _read_new_input, _stage

    def turn():
        trace = {"tool_calls": [], "reasoning_notes": []}
        registry, ctx = _delivery_ctx(tmp_path, trace)
        registry._ctx._accumulated_usage, registry._ctx._execution_trace = ctx.accumulated_usage, trace
        return registry, ctx, registry._ctx, ctx.accumulated_usage, trace

    registry, ctx, slot, usage, trace = turn()
    (read_a, call_a), (read_b, call_b) = _read(tmp_path, "a.txt", "run-a"), _read(tmp_path, "b.txt", "run-b")
    _texts(slot, tmp_path, "a.txt")
    trace["tool_calls"].append(call_a)
    _round(slot, usage, "first-model", *read_a)
    if offer == "held":
        hold_completion_response(HELD, registry, ctx, trace)
    elif offer == "taken":
        assert "completion_requested" in _stage(registry, trace, answer=HELD)
    else:
        loop._replace_delivery_candidate(registry, ctx, trace, HELD, control="candidate")
    _new_input(registry, tmp_path, "owner")
    _read_new_input(registry, ctx)
    _texts(slot, tmp_path, "b.txt", source="row:late")
    if offer == "taken":  # words that came while the finish was written refuse nothing: its answer stays the kept one
        assert consume_completion_request(registry, ctx, trace) is True and slot._delivery_candidate.full_text == HELD
    if resumed:
        saved = json.loads(json.dumps(continuation_state(slot, ctx.messages, trace, usage, 1, [], set())))
        if saved["delivery_candidate"]:
            from dataclasses import fields, make_dataclass
            from ouroboros.loop_delivery import DeliveryCandidate

            old_candidate = make_dataclass("OldCandidate", [f.name for f in fields(DeliveryCandidate)
                                                           if f.name != "file_receipt"])
            assert old_candidate(**saved["delivery_candidate"]).full_text == HELD
            if checkpoint_receipt == "legacy":
                del saved["delivery_candidate_file_receipt"]
            elif checkpoint_receipt == "empty":
                saved["delivery_candidate_file_receipt"] = {}
        registry, ctx, slot, usage, trace = turn()
        restore_continuation_state(registry, saved, ctx.messages, trace, usage, set())
        if saved["delivery_candidate"]:
            assert slot._delivery_candidate.file_receipt == saved.get("delivery_candidate_file_receipt")
    trace["tool_calls"].append(call_b)
    _round(slot, usage, "later-model", *read_b)
    if offer == "kept_and_said_again":  # two whole answers of one digest: the kept one, with its own files, is chosen
        hold_completion_response(HELD, registry, ctx, trace)
    before = slot._delivery_candidate if offer.startswith("kept") else None
    if offer == "kept_over_new_evidence":  # that evidence was shown, so the choice binds the same words anew
        trace["tool_calls"].append(
            {"tool": "plan_task", "args": {}, "plan_effect": "write", "result": "a plan", "is_error": False})
        loop._arm_delivery_control(registry, ctx, trace, control=evidence_notice_control(
            *loop._delivery_evidence_state(registry, ctx, trace)))
    anew = offer == "same_words_again"
    if offer == "fresh_prose":
        assert loop._replace_delivery_candidate(registry, ctx, trace, WORDS, control="candidate").full_text == WORDS
    else:
        _stage(registry, trace, **({"answer": HELD} if anew else {"answer_sha256": CHOSEN}))
        assert consume_completion_request(registry, ctx, trace) is True and slot._delivery_candidate.full_text == HELD
    assert before is None or (slot._delivery_candidate is before) == (offer != "kept_over_new_evidence")
    keyed = work_reply_attachment_meta(slot, {"work_reply": True, "source": {"address": "row:late"}})
    assert _named(keyed[aa.FIELD]) == {"b.txt": ("read", "later-model")}  # a keyed Reply is this round's own words
    assert _final(slot, usage, trace) == (
        {"a.txt": ("unknown", None), "b.txt": ("read", "later-model")} if anew or offer == "fresh_prose" else
        {"a.txt": ("read", "first-model") if checkpoint_receipt == "current" else ("unknown", None),
         "b.txt": ("unknown", None)})


def test_page_lists_too_long_for_a_results_metadata_still_add_up_from_the_calls_own_rows(tmp_path, monkeypatch, sealed):
    """Two overlapping selections under one provider id: the published receipts are cut, the rows keep them whole."""
    from ouroboros import artifacts
    from ouroboros.llm_messages import project_wire_messages
    from ouroboros.loop_tool_execution import StatefulToolExecutor, handle_tool_calls
    from ouroboros.tools.media import _published
    from tests.test_tool_output_source_retention import _registry

    def odd_pages(ctx, path, pages):
        first, last = map(int, pages.split("-"))
        return _published(ctx, "pdf_view", {
            "source": path, "source_path": str(book), "source_sha256": "sha-book.pdf", "pages_total": 10000,
            "output": "text", "delivered": ",".join(map(str, range(first, last + 1, 2))), "without_text": "",
            "folder": None, "files": [], "gaps": []}, f"text of pages {pages}")

    tools = _registry(tmp_path, monkeypatch)
    tools.override_handler("extract_pdf_text", odd_pages)
    ctx, slot, usage = tools._ctx, _slot(), {}
    store = artifacts.task_artifact_dir_path(ctx.drive_root, ctx.task_id, create=True)
    (book := store / "attachments" / "book.pdf").parent.mkdir(exist_ok=True)
    book.write_bytes(b"%PDF-1.7\n")
    (logs := tmp_path / "logs").mkdir(exist_ok=True)
    _register(slot, store, [_entry(1, "book.pdf", "book.pdf", mime="application/pdf", image=False)], [],
              [(1, "not_selected_as_image")])
    messages, trace, executor = [SYSTEM, _owner()], {"tool_calls": []}, StatefulToolExecutor()
    try:
        for pages in ("1-5999", "4001-9999"):
            messages.append({"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_0", "type": "function", "function": {"name": "extract_pdf_text", "arguments": json.dumps(
                    {"path": "attachments/book.pdf", "pages": pages})}}]})
            assert handle_tool_calls(messages[-1]["tool_calls"], tools, logs, ctx.task_id, executor, messages, trace,
                                     lambda _line: None) == 0
    finally:
        executor.shutdown()
    published = [call["tool_result_meta"]["attachment_delivered"]["coverage"] for call in trace["tool_calls"]]
    assert all(coverage["more"] > 2900 for coverage in published)
    assert "attachment_delivered" not in json.dumps(project_wire_messages(messages))
    messages, trace = json.loads(json.dumps([messages, trace]))  # as a saved transcript returns them

    def named():
        [row] = _rows(slot, usage, trace)
        part = row["part"]
        assert (row["access"], row["by"], part["of"]) == ("read", "model-a", 10000)
        shown = part["pages"].split(",")
        return shown[0], len(shown) + part["more"]

    _answered(slot, messages, usage, exposed=_units(messages, 4))
    assert named() == ("4001", 3000)  # the other selection never reached this request
    _answered(slot, messages, usage)
    assert named() == ("1", 5000)  # the pages both hold are counted once
    [earlier] = aa.earlier_usage(json.loads(json.dumps(usage)), trace)[aa.KEY]["earlier"].values()
    assert len(earlier["part"]["pages"].split(",")) == 5000 and "more" not in earlier["part"]


@pytest.mark.parametrize("sources, said", [(["row:1"], ["read"]), (["row:1", "row:2"], ["unknown", "unknown"])])
def test_a_read_of_a_copy_that_two_messages_declare_is_credited_to_neither(tmp_path, sealed, sources, said):
    slot, usage = _slot(), {}
    for source in sources:
        _texts(slot, tmp_path, "notes.txt", source=source)
    exchange, call = _read(tmp_path, "notes.txt", "run-a")
    _answered(slot, [SYSTEM, _owner(), *exchange], usage)
    assert [row["access"] for row in _rows(slot, usage, {"tool_calls": [call]})] == said


@pytest.mark.parametrize("paths, over", [(True, "path"), ({"first.png"}, "unknown")])
def test_equal_files_over_the_limit_speak_by_their_own_path_line_alone(tmp_path, sealed, paths, over):
    """One staged copy, two declared files: the pixels are the first one's, the other says why it had none."""
    slot, usage, block = _slot(), {}, _image(tmp_path, "frame.png")
    _register(slot, tmp_path, [_entry(1, "first.png", "frame.png"), _entry(2, "over.png", "frame.png")], [block],
              [(1, "prepared_pixels"), (2, "image_count_limit")])
    slot._usable_main_capture.candidate_image_digests = frozenset({_image_digest(block)})
    _answered(slot, [SYSTEM, _owner()], usage, paths=paths)
    assert _rows(slot, usage) == [
        {"n": 1, "name": "first.png", "kind": "image", "access": "original", "by": "model-a"},
        {"n": 2, "name": "over.png", "kind": "image", "access": over, "why": "image_count_limit", "limit": 5}]


@pytest.mark.parametrize("declared, said", [(1, ["original"]), (2, ["unknown", "unknown"])])
def test_a_picture_opened_by_path_is_credited_only_when_one_file_is_declared_there(tmp_path, sealed, declared, said):
    """The model opens a path, so the view of a copy two files share may have been meant as either."""
    slot, usage, block = _slot(), {}, _image(tmp_path, "frame.png")
    _register(slot, tmp_path, [_entry(n, f"name-{n}.png", "frame.png") for n in range(1, declared + 1)], [block],
              [(1, "prepared_pixels"), (2, "image_count_limit")][:declared])
    viewed = {**block, "_source_path": str(tmp_path / "kept" / "view.png"), "_admitted_path": block["_source_path"]}
    slot.initial_pixels = [viewed]  # the block the message itself brought is gone from this request
    slot._usable_main_capture.candidate_image_digests = frozenset({_image_digest(viewed)})
    _answered(slot, [SYSTEM, _owner()], usage)
    assert [row["access"] for row in _rows(slot, usage)] == said


@pytest.mark.parametrize("carried, row", [
    (True, {"access": "unknown"}), (False, {"access": "omitted", "why": "caption"})])
def test_a_claudexor_reply_without_a_recipient_still_names_what_replaced_a_picture(tmp_path, sealed, carried, row):
    """A form the send tried says nothing while the pixels were still in the request."""
    slot, usage, block = _slot(), {}, _image(tmp_path, "cat.png")
    _register(slot, tmp_path, [_entry(1, "cat.png", "cat.png")], [block], [(1, "prepared_pixels")])
    slot._usable_main_capture.provider = "claudexor"
    slot._usable_main_capture.candidate_image_digests = frozenset({_image_digest(block)} if carried else ())
    slot._context_image_projections = {1: (block, "caption")}
    _answered(slot, [SYSTEM, _owner()], usage)
    assert _rows(slot, usage) == [{"n": 1, "name": "cat.png", "kind": "image", **row}]
