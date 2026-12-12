"""A send that already stands under its identity keeps its stored words (#4927, owner choice of 5 Dec 2026).

A Presence message to Main is frozen on its task under its request; my human's Reply to a work is owed one answer
under the accepted relay; a finish_task staged in a response is that response's request, staged as written (its
diagrams wait for the consumer's choice); any other relay answer
delivered under its id is suppressed when sent again. Only the send first owed may check and repair a rejected
diagram. A retry that rejoins the frozen request, meets the standing answer, repeats the staged finish or meets the
delivered answer, and changed words under the same request, make no model call, and what is owed and sent stays the
first send's bytes. Every text here is invented.
"""
from __future__ import annotations

import copy
import json
import queue
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_store, mermaid_check, mermaid_repair
from ouroboros.loop_round_limits import _drain_incoming_messages
from ouroboros.owner_relay import held_owner_messages, owner_quote, write_relay
from ouroboros.presence_owner_contact import ContactRequestConflict, contact_identity, send_main_message
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.task_store import patch_document
from ouroboros.tools.control_runtime import _finish_task, _send_user_message
from supervisor import events_chat_delivery, terminal_delivery
from supervisor.terminal_delivery import pending_deliveries
from tests import _legacy_packs as legacy
from tests._delegate_start_shared import _ctx as tool_ctx
from tests.test_mermaid_delivery import _FIXED, _REJECTED, _rows, _World
from tests.test_owner_relay import _replies, context

_FIRSTS = ["repaired", "unavailable", "unknown", "held"]


def _first(now, world, kind):
    """The first send meets no verdict (no parser, an unknown one) or a held task (Stop, Pause, finalization)."""
    if kind == "unavailable":
        now.setattr(mermaid_check, "check", lambda _text: None)
    elif kind == "unknown":
        now.setattr(world, "verdicts", ["unknown"])
    elif kind == "held":
        now.setattr(mermaid_repair, "_held", lambda _ctx: True)


def _say(root, text=_REJECTED, request_id="note"):
    """One Presence message to Main from the root task: its receipt and the words its live event carries."""
    ctx = tool_ctx(root, "root")
    result = send_main_message(ctx, text, {"task_id": "root", "binding_id": "b-1", "source_event_id": "e-1"}, request_id)
    return result, [event["text"] for event in ctx.event_queue.queue]


def _frozen(root):
    return [row["event"]["text"] for row in load_task_result(root, "root")["owner_contacts"].values()]


@pytest.mark.parametrize("first", _FIRSTS)
def test_a_presence_retry_rejoins_its_frozen_words_and_pays_nothing(tmp_path, monkeypatch, first):
    write_task_result(tmp_path, "root", "running", root_task_id="root")
    world = _World(monkeypatch)
    with monkeypatch.context() as now:
        _first(now, world, first)
        result, sent = _say(tmp_path)
    shown, paid = (_FIXED, [[0]]) if first == "repaired" else (_REJECTED, [])
    assert result.startswith("OK: Main message") and (world.calls, sent, _frozen(tmp_path)) == (paid, [shown], [shown])
    result, again = _say(tmp_path)  # the same request once the check works, while the outbox still owes the first
    assert result.startswith("OK: rejoined existing Main delivery") and "(owed)" in result
    assert (world.calls, again, _frozen(tmp_path), len(_rows(tmp_path, "root"))) == (paid, [], [shown], len(paid))
    assert [row["text"] for row in pending_deliveries(tmp_path)] == [shown]  # owed once, as the first send showed it
    result, fresh = _say(tmp_path, request_id="other")  # a new request is its own message: checked and repaired once
    assert (world.calls, fresh) == (paid + [[0]], [_FIXED])


def test_a_presence_message_whose_record_cannot_be_read_is_not_frozen_until_a_retry_reads_it(tmp_path, monkeypatch):
    """Whether the request is already frozen cannot be read at that moment, though the freeze after it could read
    it: the store's error is the send's (its caller says ``OWNER_CONTACT_UNAVAILABLE``, retry the same request),
    before anything is frozen, owed or paid. The retry reads it: one repair, and the corrected words are what is
    frozen and owed."""
    from ouroboros import presence_owner_contact

    write_task_result(tmp_path, "root", "running", root_task_id="root")
    world, real, reads = _World(monkeypatch), presence_owner_contact._frozen_contacts, []

    def unreadable_once(row):  # the read before the freeze fails once; the freeze's own read would answer
        reads.append(row is not None)
        if len(reads) == 1:
            raise OSError("the task's record is unreadable")
        return real(row)

    with monkeypatch.context() as now:
        now.setattr(presence_owner_contact, "_frozen_contacts", unreadable_once)
        with pytest.raises(OSError, match="unreadable"):
            _say(tmp_path)
    assert (reads, world.calls, _rows(tmp_path, "root"), pending_deliveries(tmp_path)) == ([True], [], {}, [])
    result, sent = _say(tmp_path)
    assert result.startswith("OK: Main message")
    assert (world.calls, sent, _frozen(tmp_path)) == ([[0]], [_FIXED], [_FIXED])


def test_changed_presence_words_under_their_request_id_are_refused_before_any_repair(tmp_path, monkeypatch):
    write_task_result(tmp_path, "root", "running", root_task_id="root")
    world = _World(monkeypatch)
    result, sent = _say(tmp_path, "Готово, подробности в работе.")
    assert result.startswith("OK: Main message") and sent == ["Готово, подробности в работе."] and world.checks == []
    with pytest.raises(ContactRequestConflict):
        _say(tmp_path)  # the same request_id now names words with a rejected diagram
    assert (world.calls, _rows(tmp_path, "root"), _frozen(tmp_path)) == ([], {}, ["Готово, подробности в работе."])


@pytest.mark.parametrize("held", ["an empty entry", "pairs", "words", "no row"])
def test_presence_reads_whether_its_words_stand_as_its_freeze_does(tmp_path, monkeypatch, held):
    """``owner_contacts`` as ``send_main_message`` freezes it: an empty entry holds no request, pairs hold one, and a
    map it cannot read or a missing row raises there, so the read before it checks and pays nothing."""
    world = _World(monkeypatch)
    key = contact_identity("root", "message", {"text": _REJECTED}, "note")[0]
    if held != "no row":
        write_task_result(tmp_path, "root", "running", root_task_id="root")
    if held == "pairs":  # a first send without a verdict, its map then kept as pairs
        with monkeypatch.context() as now:
            now.setattr(mermaid_check, "check", lambda _text: None)
            _say(tmp_path)
        patch_document(tmp_path, "root", lambda row: {**row, "owner_contacts": list(row["owner_contacts"].items())})
    elif held != "no row":
        patch_document(tmp_path, "root", lambda row: {**row, "owner_contacts": {key: {}} if held == "an empty entry"
                                                      else "legacy words"})
    if held in {"words", "no row"}:
        with pytest.raises(ValueError):
            _say(tmp_path)
        assert (world.checks, world.calls, _rows(tmp_path, "root") if held == "words" else {}) == ([], [], {})
        return
    result, sent = _say(tmp_path)
    if held == "pairs":
        assert result.startswith("OK: rejoined existing Main delivery") and (world.checks, world.calls, sent) == ([], [], [])
    else:
        assert result.startswith("OK: Main message") and (world.calls, sent, _frozen(tmp_path)) == ([[0]], [_FIXED], [_FIXED])


def _attempt(root, llm_call_id):
    """An attempt of the work ``first``, on its own model call."""
    ctx = context(root)
    ctx.task_id, ctx.event_queue, ctx.task_metadata = "first", queue.Queue(), {"root_task_id": "first"}
    ctx._current_llm_call_meta = {"llm_call_id": llm_call_id}
    return ctx


def _work_reply(root):
    """My human's Reply to the work ``first``, held open by its first attempt: the relay id, that attempt, its open
    relays and owner directives as saved before any answer."""
    [(row, address)] = _replies(root, "Как устроен маршрут?")
    rid = f"work-reply:{address}"
    write_task_result(root, "first", "running")
    write_relay(root, "first", relay_id=rid, note="", quotes=[owner_quote(root, row, address=address)], chat_id=1,
                teller_task_id="", canonical_root=root, work_reply=True)
    attempt = _attempt(root, "llm-1")
    attempt._owner_directives = []
    _drain_incoming_messages([], queue.Queue(), root, "first", None, set(), owner_ctx=attempt)
    return rid, attempt, copy.deepcopy(attempt._open_relays), copy.deepcopy(attempt._owner_directives)


@pytest.mark.parametrize("first", _FIRSTS)
def test_a_work_reply_retry_meets_its_first_answer_and_pays_nothing(tmp_path, monkeypatch, first):
    world = _World(monkeypatch)
    rid, attempt, stale, checkpoint = _work_reply(tmp_path)
    did = f"relay-return:{rid}"
    with monkeypatch.context() as now:
        _first(now, world, first)
        assert _send_user_message(attempt, _REJECTED, reply_to_relay=rid).startswith(f"OK: answer to relay {rid} owed")
    shown, paid = (_FIXED, [[0]]) if first == "repaired" else (_REJECTED, [])
    assert (world.calls, [event["text"] for event in attempt.event_queue.queue]) == (paid, [shown])
    patch_document(tmp_path, "first", lambda current: {**current, "open_relays": stale})  # its close never saved
    retry = _attempt(tmp_path, "llm-2")
    retry._owner_directives = checkpoint
    held_owner_messages(retry)
    assert _send_user_message(retry, _REJECTED, reply_to_relay=rid) == (
        f"OK: relay {rid} already has its first answer (delivery {did}, owed: the outbox retries it until sent); "
        "these words were not sent and the relay is closed.")
    assert (world.calls, len(_rows(tmp_path, "first")), retry.event_queue.empty()) == (paid, len(paid), True)
    assert [(row["delivery_id"], row["text"]) for row in pending_deliveries(tmp_path)] == [(did, shown)]


def test_a_work_reply_whose_answer_history_cannot_rule_out_pays_no_repair_on_any_retry(tmp_path, monkeypatch):
    world = _World(monkeypatch)
    rid, attempt, _stale, _checkpoint = _work_reply(tmp_path)
    did = f"relay-return:{rid}"
    readable = dialogue_store.rows_by_client_id
    monkeypatch.setattr(dialogue_store, "rows_by_client_id", lambda root, name, **kw: (_ for _ in ()).throw(
        OSError("history unreadable")) if name == did else readable(root, name, **kw))
    for step in ("llm-1", "llm-2"):  # the model tries again later, on a new call
        attempt._current_llm_call_meta = {"llm_call_id": step}
        assert _send_user_message(attempt, _REJECTED, reply_to_relay=rid).startswith(
            f"⚠️ RELAY_RETURN_UNKNOWN: whether relay {rid} already has its answer cannot be read now")
    assert (world.calls, _rows(tmp_path, "first"), attempt.event_queue.empty()) == ([], {}, True)
    assert set(attempt._open_relays) == {rid} and pending_deliveries(tmp_path) == []


def _response(root, llm_call_id="llm-1", tool_count=3):
    """The root task inside one model response (its ``_completion_observation``), as finish_task meets it."""
    ctx = tool_ctx(root, "root")
    ctx.task_metadata, ctx._current_llm_call_meta = {"root_task_id": "root"}, {"llm_call_id": llm_call_id}
    ctx._completion_observation, ctx._completion_conflict = {"tool_count": tool_count}, False
    return ctx


def _status(result):
    """A staged request's status, or the refusal's own words."""
    return json.loads(result)["status"] if result.startswith("{") else result


def test_a_finish_stages_its_words_as_written_and_a_repeat_in_its_response_is_that_request(tmp_path, monkeypatch):
    """Staging buys nothing: the request keeps the author's words (its identity, as ``staged_request_identity`` reads
    a recorded call), so a repeat in the same response is that request and the next response's is its own. The one
    repair waits for the consumer's choice (``loop._first_display``; ``tests.test_mermaid_loop``)."""
    write_task_result(tmp_path, "root", "running", root_task_id="root")
    world = _World(monkeypatch)
    ctx = _response(tmp_path)
    for _ in range(2):  # the same call again in that response
        assert _status(_finish_task(ctx, "finish", answer=_REJECTED)) == "completion_requested"
        assert (world.checks, ctx._completion_request["answer"], ctx._completion_conflict) == ([], _REJECTED, False)
    ctx._current_llm_call_meta, ctx._completion_observation = {"llm_call_id": "llm-2"}, {"tool_count": 5}  # next response
    assert _status(_finish_task(ctx, "finish", answer=_REJECTED)) == "completion_requested"
    assert (world.checks, world.calls, ctx._completion_request["answer"], _rows(tmp_path, "root")) == (
        [], [], _REJECTED, {})


@pytest.mark.parametrize("second", ["the_repaired_words", "a_repeat_whose_record_is_unreadable"])
def test_a_finish_request_is_its_authors_words_whatever_a_repair_would_show(tmp_path, monkeypatch, second):
    """Two finishes in one response are one request only when their author wrote the same words: other words equal to
    what the first's repair would show are another answer (a conflict), and a repeat stays that request even when a
    repair's record cannot be read."""
    from ouroboros import task_store

    write_task_result(tmp_path, "root", "running", root_task_id="root")
    world = _World(monkeypatch)
    ctx = _response(tmp_path)
    assert _status(_finish_task(ctx, "finish", answer=_REJECTED)) == "completion_requested"
    if second == "the_repaired_words":
        world.verdicts = ["valid"]
        assert "COMPLETION_CONFLICT" in _finish_task(ctx, "finish", answer=_FIXED)
    else:
        real = task_store.handoff_row

        def unreadable(root, task_id, op_id, *args, **kwargs):
            if str(op_id).startswith("mermaid:"):
                raise OSError("the repair's record is unreadable")
            return real(root, task_id, op_id, *args, **kwargs)

        monkeypatch.setattr(task_store, "handoff_row", unreadable)
        assert _status(_finish_task(ctx, "finish", answer=_REJECTED)) == "completion_requested"
    assert (ctx._completion_request["answer"], ctx._completion_conflict) == (_REJECTED, second == "the_repaired_words")


@pytest.mark.parametrize("first", ["plain", "repaired"])
def test_other_words_finished_in_the_same_response_are_refused_before_any_repair(tmp_path, monkeypatch, first):
    write_task_result(tmp_path, "root", "running", root_task_id="root")
    world = _World(monkeypatch)
    ctx = _response(tmp_path)
    words = "Готово, подробности в работе." if first == "plain" else _REJECTED
    assert _status(_finish_task(ctx, "finish", answer=words)) == "completion_requested"
    staged, paid, checks = copy.deepcopy(ctx._completion_request), list(world.calls), len(world.checks)
    world.reply = "{}"  # whatever a repair would answer: a refused request must not pay for asking
    assert "COMPLETION_CONFLICT" in _finish_task(ctx, "finish", answer=_REJECTED + "\n\nИ ещё одна строка.")
    assert (world.calls, len(world.checks), ctx._completion_request, ctx._completion_conflict) == (paid, checks, staged, True)
    assert len(_rows(tmp_path, "root")) == len(paid)


def _teller_relay(root):
    """A teller's relay the task ``recipient`` holds open: any relay answer but my human's Reply to a work."""
    [(_row, address)] = _replies(root, "Что с маршрутом?")
    write_task_result(root, "recipient", "running")
    return {"teller": {"relay_id": "teller", "source": {"chat_id": 1, "address": address, "label": "Main"}}}


def _answer(root, relays, llm_call_id, text=_REJECTED):
    """``recipient`` answers the teller on its own model call, its open relays as saved before any answer."""
    ctx = context(root)
    ctx.task_id, ctx.event_queue, ctx._open_relays = "recipient", queue.Queue(), copy.deepcopy(relays)
    ctx._current_llm_call_meta = {"llm_call_id": llm_call_id}
    return ctx, _send_user_message(ctx, text, reply_to_relay="teller")


def test_a_relay_answer_already_delivered_pays_no_repair_and_its_copy_stays_unsent(tmp_path, monkeypatch):
    world = _World(monkeypatch)
    relays, did = _teller_relay(tmp_path), "relay-return:teller:recipient"
    first, receipt = _answer(tmp_path, relays, "llm-1")
    assert receipt.startswith("OK: answer to relay teller owed") and world.calls == [[0]]
    assert first.event_queue.get_nowait()["text"] == _FIXED
    terminal_delivery.register_delivery(tmp_path, did)  # the supervisor's receipt for that copy
    retry, receipt = _answer(tmp_path, relays, "llm-2")  # its close was never saved: a Continue answers again
    assert receipt.startswith("OK: answer to relay teller owed") and world.calls == [[0]]
    assert len(_rows(tmp_path, "recipient")) == 1 and pending_deliveries(tmp_path) == []
    sent = []
    supervisor = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, append_jsonl=lambda *a, **k: None,
                                 send_with_budget=lambda *a, **k: sent.append(a))
    events_chat_delivery._handle_send_message(retry.event_queue.get_nowait(), supervisor)
    assert sent == []  # a delivered id is suppressed: this copy's words were never going to be shown


@pytest.mark.parametrize("state", ["pending", "exhausted"])
def test_a_relay_answer_not_yet_delivered_shows_its_first_repair_again_and_buys_none(tmp_path, monkeypatch, state):
    """The same words answered again under the answer's own id (a Continue's other call) may still be shown: the
    copy carries the first repair's words, read from that repair's row, and no second repair is bought."""
    world = _World(monkeypatch)
    relays, did = _teller_relay(tmp_path), "relay-return:teller:recipient"
    _answer(tmp_path, relays, "llm-1")
    if state == "exhausted":
        terminal_delivery._retire_exhausted(tmp_path, [{"delivery_id": did}])
    retry, receipt = _answer(tmp_path, relays, "llm-2")
    assert receipt.startswith("OK: answer to relay teller owed")
    assert (world.calls, retry.event_queue.get_nowait()["text"]) == ([[0]], _FIXED)
    assert len(_rows(tmp_path, "recipient")) == 1


def test_a_relay_answer_whose_record_cannot_be_read_is_not_owed_until_a_retry_reads_it(tmp_path, monkeypatch):
    """Whether the answer already stands cannot be read at that moment: nothing is repaired, owed or sent, and the
    relay stays open (``RELAY_RETURN_NOT_OWED``). The retry reads the record: one repair, and the corrected words are
    what is owed."""
    from ouroboros import terminal_outbox

    world, relays = _World(monkeypatch), _teller_relay(tmp_path)

    def unreadable(*_a):
        raise OSError("the outbox record is unreadable")

    with monkeypatch.context() as now:
        now.setattr(terminal_outbox, "answer_stands", unreadable)
        _ctx, receipt = _answer(tmp_path, relays, "llm-1")
    assert "RELAY_RETURN_NOT_OWED" in receipt and (world.calls, _rows(tmp_path, "recipient")) == ([], {})
    assert pending_deliveries(tmp_path) == []
    retry, receipt = _answer(tmp_path, relays, "llm-2")
    assert receipt.startswith("OK: answer to relay teller owed") and world.calls == [[0]]
    assert retry.event_queue.get_nowait()["text"] == _FIXED


@pytest.mark.parametrize("record", [{"delivered": {"relay-return:teller:recipient": True}},
                                    {"pending": {"relay-return:teller:recipient": "owed"}},
                                    {"pending": ["relay-return:teller:recipient"]}])
def test_a_relay_answer_whose_outbox_record_is_malformed_pays_no_repair(tmp_path, monkeypatch, record):
    """A delivered map, an owed row or the owed map the registration would refuse is read as strictly before the
    repair (``terminal_outbox.answer_stands``)."""
    world = _World(monkeypatch)
    relays = _teller_relay(tmp_path)
    registry = tmp_path / "state" / "terminal_deliveries.json"
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text(json.dumps(record), encoding="utf-8")
    _ctx, receipt = _answer(tmp_path, relays, "llm-1")
    assert "RELAY_RETURN_NOT_OWED" in receipt, receipt  # the registration refuses the record its read could not trust
    assert (world.calls, _rows(tmp_path, "recipient")) == ([], {})  # and no repair was bought for words never owed


@pytest.mark.parametrize("send", ["presence", "relay", "quiz"])
def test_words_that_cannot_hold_a_diagram_read_no_record_of_whether_they_stand(tmp_path, monkeypatch, send):
    from ouroboros import owner_quiz, task_store, terminal_outbox
    from tests.test_mermaid_quiz_rejoin import _ask

    world, reads, plain = _World(monkeypatch), [], "Готово, подробности в работе."
    owner, name = {"presence": (task_store, "read_document"), "relay": (terminal_outbox, "answer_stands"),
                   "quiz": (owner_quiz, "asked_or_full")}[send]  # the read that says whether words already stand
    real = getattr(owner, name)
    monkeypatch.setattr(owner, name, lambda *a, **k: reads.append(name) or real(*a, **k))
    if send == "relay":
        ctx, receipt = _answer(tmp_path, _teller_relay(tmp_path), "llm-1", plain)
        result, words = receipt, [ctx.event_queue.get_nowait()["text"]]
    else:
        write_task_result(tmp_path, "root", "running", root_task_id="root")
        result, words = _say(tmp_path, plain) if send == "presence" else _ask(tmp_path, question=plain)
        words = words if send == "presence" else [row["question"] for row in words]
    assert result.startswith("OK:") and words == [plain]
    assert (reads, world.checks, world.calls) == ([], [], [])  # the cheap fence test came first: nothing was read


def test_a_repairs_words_are_a_private_source_no_projection_names(tmp_path, monkeypatch):
    """A repair's shown words are recorded before they are delivered: they are the task's own source, named by the
    row's key, and the row holds neither them nor a handle to them, so no projection of the row carries either (an
    earlier build's materializes every kind into the document: read statically, never run here). The real list and
    detail routes project the task without the row, its file listing never lists the source, and its own reader
    reads the words back, loose and once the ended task is packed (#4927). The words are invented."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import evidence_packs
    import pathlib

    from ouroboros.artifacts import collect_task_artifact_records
    from ouroboros.gateway.tasks import api_task_get, api_tasks_list
    from tests._source_store_helpers import list_retained_sources, retained_source_exists
    from tests.test_mermaid_delivery import _done, _words

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    unsent = "Слова, ещё не показанные человеку."
    write_task_result(tmp_path, "t1", "running", root_task_id="t1")
    op_id = mermaid_repair.operation_id("t1", "answer", "llm-1", _REJECTED)
    _done(tmp_path, op_id, {"answer": unsent})
    (name,) = list_retained_sources(tmp_path, "t1")  # a loose file or a row of the task's sources.sqlite (#5160)
    source = pathlib.PurePosixPath("source_handles", "context_checkpoints", name)
    assert source.name.startswith(mermaid_repair._source(op_id) + "-")
    app = Starlette(routes=[Route("/api/tasks", endpoint=api_tasks_list, methods=["GET"]),
                            Route("/api/tasks/{task_id}", endpoint=api_task_get, methods=["GET"])])
    app.state.drive_root = tmp_path
    with TestClient(app) as http:
        listed, detail = http.get("/api/tasks"), http.get("/api/tasks/t1")
    assert (listed.status_code, detail.status_code) == (200, 200)
    assert [row["task_id"] for row in listed.json()["tasks"]] == ["t1"] and detail.json()["task_id"] == "t1"
    for body in (listed.text, detail.text):
        assert mermaid_repair.KIND not in body and op_id not in body
    document = load_task_result(tmp_path, "t1")
    assert document[mermaid_repair.KIND][op_id] == {"state": "done"}  # the row as kept: no words, no handle
    for held in (json.dumps(document, ensure_ascii=False), listed.text, detail.text,
                 json.dumps(collect_task_artifact_records(tmp_path, "t1"), ensure_ascii=False)):
        assert unsent not in held and "source_handles" not in held and source.stem[-64:] not in held
    assert _words(tmp_path, op_id, {"answer": _REJECTED}) == {"answer": unsent}
    write_task_result(tmp_path, "t1", "completed", root_task_id="t1")
    legacy.pack_task(tmp_path, "t1")
    assert not retained_source_exists(tmp_path, "t1", source)
    assert evidence_packs.packed_handle_names(tmp_path, "t1") == [source.name]
    assert _words(tmp_path, op_id, {"answer": _REJECTED}) == {"answer": unsent}


@pytest.mark.parametrize("standing", [None, {"recorded": False}])
def test_whether_an_answer_stands_is_read_as_strictly_as_its_registration_reads_it(tmp_path, standing):
    """``answer_stands`` (whether a repair may be bought for words that may never be shown) reads the outbox as the
    locked registration reads it (``register_pending_delivery``): both kept maps, so a malformed one refuses even
    when the id is kept in the other, and never reads as an answer standing that the registration refuses to judge
    (it registers nothing and records the registry as corrupt)."""
    from ouroboros import terminal_outbox
    from supervisor.terminal_delivery import register_pending_delivery

    path = tmp_path / "state" / "terminal_deliveries.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"schema_version": 1, "delivered": [], "pending": {},
                                "exhausted": {"d1": {"delivery_id": "d1", "text": "kept"}}, "superseded": ["torn"]}))
    with pytest.raises(ValueError, match="'superseded' is malformed"):
        terminal_outbox.answer_stands(tmp_path, "d1", standing)
    judged = None if standing is None else dict(standing)
    assert register_pending_delivery(tmp_path, {"delivery_id": "d1", "task_id": "t1", "text": "kept"},
                                     standing=judged) is False
    assert judged is None or "state" not in judged  # no disposition was read from the torn registry
