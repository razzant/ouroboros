from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_import
from ouroboros.gateway.history import make_chat_history_endpoint
from tests._dialogue import healthy_main_fixture as healthy_main_fixture  # noqa: F401
from tests._store_shared import seed_result


@pytest.mark.parametrize(("summary", "opening", "line"), [
    ("Проверка завершена.", "Проверка завершена.", None),
    ("Проверка завершена.\n\n42 строки в /tmp/result.csv. Следующий шаг за владельцем.", "Проверка завершена.", None),
    ("Проверил оба формата, в т. ч. таблицы. Ошибок нет.", "Проверил оба формата, в т.", "Проверил оба формата, в т. ч. таблицы."),
    ("", "", None),
])
def test_completion_gist_is_short_on_cards_room_rows_and_live_frames(tmp_path, summary, opening, line, healthy_main):
    from ouroboros.gateway.ws import _encode
    from ouroboros.task_results import load_task_result
    from tests._wake_summary_shared import seed_wake
    from tests.test_task_list_selection import client_for

    title = "Authored title. Keep both sentences."
    stored = seed_wake(tmp_path, title=title, suggested_name=title, wake_summary=summary)
    task_id = stored["task_id"]
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    terminal = {"direction": "out", "chat_id": 1,
                "ts": stored["ts"], "task_id": task_id, "text": "Done", "wake_summary": summary,
                "task_terminal_status": "completed", "suggested_name": title}
    (logs / "chat.jsonl").write_text(json.dumps(terminal) + "\n", encoding="utf-8")
    response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"chat_id": "1"})))
    room_row = next(row for row in json.loads(response.body)["messages"] if row.get("task_id") == task_id)
    client = client_for(tmp_path)
    detail = client.get("/api/tasks/" + task_id)
    assert detail.status_code == 200
    listed = client.get("/api/tasks").json()["tasks"]
    card = next(row for row in listed if row["task_id"] == task_id)
    chat = json.loads(_encode({**terminal, "type": "chat"}))
    log = json.loads(_encode({"type": "log", "data": {**terminal, "type": "task_done"}}))["data"]
    for row in (room_row, detail.json(), card, chat, log):
        assert (row.get("wake_summary", ""), row.get("wake_line")) == (opening, line)
    for row in (detail.json(), card, chat, log):
        assert row["suggested_name"] == title
    assert load_task_result(tmp_path, task_id)["wake_summary"] == terminal["wake_summary"] == summary


_LINE = "Проверил оба формата, в т. ч. таблицы."
_GIST = _LINE + " Ошибок нет."
_CUT = "Проверил оба формата, в т."  # the gist's first sentence: the name task_finalization cuts for a run it names
_OWN_WAKE = {"initiator": "consciousness", "wake_cause": "own_clock", "consciousness_cause": "own",
             "work_kind": "consciousness"}  # a run whose closing sentence names it (summary_names_run)
# The real browser readers, as chat.js runs them for each carrier: the card holds the work's recorded name (a task_named,
# or the start row's on a portal, which bindRow writes on the card alone), takes the carrier's own ``suggested_name`` if it
# has one (a portal's completion row says only ``task_name``), then its closing sentence and episode facts
# (noteTaskDetails); its title and closingLine say the rest. With a subject, the work's first card also hands on to a
# Continue admitted under it.
_BROWSER = """import { closingLine, historicalTerminalFacts, syncClosingSentence } from './web/modules/settled_card.js';
import { createTaskEpisodes } from './web/modules/task_episodes.js';
globalThis.document = { createElement: () => ({ set textContent(value) {  // the text serializer escapeHtmlText reads
    this.innerHTML = String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;'); } }) };
let text = ''; for await (const chunk of process.stdin) text += chunk;
const { rows, names, receipts, subject, lateName, portal, start } = JSON.parse(text);
const card = (groupId) => ({ groupId, isSubagent: false, finished: false, suggestedName: start, titleEl: { textContent: start },
    root: { dataset: portal ? { portal: '1' } : {}, hidden: false, isConnected: true }, episodesEl: { innerHTML: '', hidden: true } });
const read = (episodes, record, row, name) => {
    const facts = receipts ? historicalTerminalFacts(row) : row;
    if (name) episodes.rename(record, name);
    if (facts.suggested_name) episodes.rename(record, facts.suggested_name);
    syncClosingSentence(record, facts);
    episodes.note(record, facts);
    if (lateName && name) episodes.rename(record, name);  // a raw task_named of the same name after the ending
    record.finished = true;
};
const heads = rows.map((row, index) => {
    const records = new Map([['work', card('work')]]);
    read(createTaskEpisodes({ records, reanchor: () => false, activity: () => null }), records.get('work'), row, names[index]);
    return [records.get('work').titleEl.textContent, closingLine(records.get('work'))];
});
let chain = null;
if (subject) {
    const records = new Map([['origin', card('origin')], ['next', card('next')]]);
    const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
    read(episodes, records.get('origin'), { ...rows[0], continued_by: { state: 'admitted', successor_task_id: 'next' } }, names[0]);
    episodes.rename(records.get('next'), 'Continue: ' + subject);
    chain = { title: records.get('next').titleEl.textContent, origin: records.get('origin').episode.name,
        history: records.get('next').episodesEl.innerHTML.split('data-episode="2"')[0] };
}
process.stdout.write(JSON.stringify({ heads, chain }));"""


def _browser(rows, *, name="", receipts=False, subject="", late_name=False, portal=False, start=""):
    """Each carrier's card head and closing line as the browser shows them once the card holds ``name`` (one name, or
    one per row; with ``late_name`` announced again after the ending), and with ``subject`` the Continue's card;
    ``portal``: Main's card of a work that moved into a Project, named ``start`` by its start row."""
    import pathlib
    import subprocess

    from ouroboros.preflight_node import resolve_node

    node = resolve_node()
    assert node, "the card's one-head proof requires Node"
    names = list(name) if isinstance(name, (list, tuple)) else [name] * len(rows)
    run = subprocess.run([node, "--input-type=module", "-e", _BROWSER],
                         input=json.dumps({"rows": rows, "names": names, "receipts": receipts, "subject": subject,
                                           "lateName": late_name, "portal": portal, "start": start}),
                         text=True, encoding="utf-8", cwd=pathlib.Path(__file__).resolve().parents[1], capture_output=True,
                         timeout=60)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_a_name_that_is_its_closing_sentence_shows_the_longer_line_once_on_every_carrier(tmp_path, healthy_main):
    """A wake's closing sentence names an untitled run (``task_finalization``): its name is the gist's first sentence,
    which every carrier keeps as ``wake_summary``, so the equality every name reader already uses still holds (a legacy
    root's included), and ``wake_line`` adds the longer line shown once in that name's place: on a task read, a list
    row, a reload, a live frame, a raw ``task_named`` after the ending, a Continue's first episode and a pruned
    result's receipt alike. Another name stays, its line under it, and so does a title of the same bytes (an admission's
    or a Continue's adoption, which every carrier of that record says as ``title``): neither gives way to a Continue's
    subject. Reads leave the stored rows as written."""
    from ouroboros import dialogue_store
    from ouroboros.gateway.completion_gist import short_gist
    from ouroboros.gateway.ws import _encode
    from ouroboros.project_dialogue import append_terminal_task_projection
    from ouroboros.project_naming import summary_stands_as_name
    from ouroboros.task_results import load_task_result, write_task_result
    from tests._dialogue import rows
    from tests._store_shared import delete_result
    from tests._wake_summary_shared import seed_wake
    from tests.test_task_list_selection import client_for

    other = "Проверил оба формата"
    cases = {"cut-0001": ("", _CUT, [_LINE, ""]), "like-0002": (other, other, [other, _LINE]),
             "titled-0003": (_CUT, _CUT, [_CUT, _LINE]),
             "coined-0004": ("Weekly report", _CUT, [_CUT, _LINE])}  # a titled work's other name is no sentence's
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    terminal = {}
    for task_id, (title, name, _head) in cases.items():
        stored = seed_wake(tmp_path, task_id=task_id, title=title, suggested_name=name, wake_summary=_GIST)
        terminal[task_id] = {"direction": "out", "chat_id": 1, "ts": stored["ts"], "task_id": task_id, "text": "Done",
                             "wake_summary": _GIST, "task_terminal_status": "completed", "suggested_name": name,
                             **({"title": title} if title else {})}  # as the stored ending and task_done carry it
    (logs / "chat.jsonl").write_text("".join(json.dumps(row) + "\n" for row in terminal.values()), encoding="utf-8")

    def reload():
        response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"chat_id": "1"})))
        return {row["task_id"]: row for row in json.loads(response.body)["messages"] if row.get("task_id") in cases}

    def written():  # the room's stored rows of each work, as the reads leave them
        return {task_id: [(row.get("wake_summary"), "wake_line" in row) for row in rows(tmp_path)
                          if row.get("task_id") == task_id] for task_id in cases}

    room, client = reload(), client_for(tmp_path)
    before = written()
    assert all(before.values()) and all(entry == (_GIST, False) for entries in before.values() for entry in entries)
    listed = {row["task_id"]: row for row in client.get("/api/tasks").json()["tasks"] if row["task_id"] in cases}
    for task_id, (title, name, head) in cases.items():
        detail = client.get("/api/tasks/" + task_id).json()
        frames = [json.loads(_encode({**terminal[task_id], "type": "chat"})),
                  json.loads(_encode({"type": "log", "data": {**terminal[task_id], "type": "task_done"}}))["data"]]
        told = [room[task_id], detail, listed[task_id], *frames]
        assert [(row["wake_summary"], row["wake_line"]) for row in told] == [(_CUT, _LINE)] * 5, task_id
        assert short_gist(room[task_id]) == room[task_id] and short_gist(detail) == detail, "a second projection"
        subject = "Why the weekly totals differ"
        shown = _browser(told, name=name, subject=subject, late_name=True)
        assert shown["heads"] == [head] * 5, (task_id, shown["heads"])
        assert (shown["chain"]["title"], shown["chain"]["origin"]) == (name if title else subject, name)
        assert shown["chain"]["history"].count(_LINE) == 1
        assert ("chat-live-episode-summary" in shown["chain"]["history"]) is bool(title), "the line once, beside a name"
        saved = load_task_result(tmp_path, task_id)
        assert (saved["wake_summary"], saved["suggested_name"], saved.get("title") or "") == (_GIST, name, title)
        assert summary_stands_as_name(saved) is (shown["heads"][0][0] == _LINE), "the server's reading of the same name"
    # A source gone for good: the publication's receipt (``historical_terminal``) keeps the recorded name and sentence.
    task = {"id": "gone-0003", "chat_id": 1, "root_task_id": "gone-0003", "delegation_role": "root"}
    result = write_task_result(tmp_path, task["id"], "completed", result="Done", wake_summary=_GIST, suggested_name=_CUT,
                               metadata=dict(_OWN_WAKE), **{key: value for key, value in task.items() if key != "id"})
    dialogue_store.append(tmp_path, "progress", {"task_id": task["id"], "chat_id": 1, "content": "Checking the formats",
                                                 "ts": "2026-09-06T00:00:00Z"})
    assert append_terminal_task_projection(tmp_path, task["id"], task, result, {"chat_id": 1})
    delete_result(tmp_path, task["id"])
    response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"chat_id": "1"})))
    [gone] = [row for row in json.loads(response.body)["messages"] if row.get("task_id") == task["id"]]
    assert (gone["historical_terminal"]["wake_summary"], gone["historical_terminal"]["wake_line"]) == (_CUT, _LINE)
    assert _browser([gone], name=_CUT, receipts=True)["heads"] == [[_LINE, ""]]
    assert written() == before, "reads and projections leave the recorded rows as written"


_READY = "Ready! also checked the tables."


# The work's stored name and gist, the card's [head, closing line], and the word each of its carriers says.
@pytest.mark.parametrize(("fields", "head", "word"), [
    ({"suggested_name": "Ready!", "model_coined_name": "Ready!", "wake_summary": _READY}, ["Ready!", _READY], False),
    ({"suggested_name": "Checked e.g. CSV.", "wake_summary": "Checked e.g. CSV."}, ["Checked e.g. CSV.", ""], True),
], ids=["coined-name", "older-whole-gist"])
def test_the_record_says_on_every_carrier_whether_its_name_stands_in_for_its_sentence(
        tmp_path, monkeypatch, healthy_main, fields, head, word):
    """Equal or unequal first sentences cannot tell where a name came from; the work's whole record can, and each of
    its carriers says it as ``named_by_summary``. A name its namer coined (the top-level ``model_coined_name``, the same
    bytes) stays the head with its longer line under it, even as the gist's first sentence; an older name that was the
    whole one-sentence gist stands in, though that first sentence is shorter, so a Continue takes its subject, as
    ``summary_stands_as_name`` reads the same record. A room row, its receipt once the result is gone, a task read, a
    list row, a live frame and both ``task_done`` writers' frames agree; reads leave the record and its rows as written."""
    from ouroboros import headless
    from ouroboros.gateway.ws import _encode
    from ouroboros.project_dialogue import append_terminal_task_projection
    from ouroboros.project_naming import summary_stands_as_name
    from ouroboros.task_results import load_task_result
    from supervisor import events, events_task_done
    from tests._dialogue import rows
    from tests._store_shared import delete_result
    from tests._wake_summary_shared import seed_wake
    from tests.test_task_list_selection import client_for

    task_id, name, subject = "work-0001", fields["suggested_name"], "Why the totals differ"
    monkeypatch.setattr(headless, "terminal_task_files_ready", lambda *a: True)
    monkeypatch.setattr(events, "_authoritative_terminal_cost", lambda *a: {})
    stored = seed_wake(tmp_path, task_id=task_id, canonical_terminal_projection=None, **fields)
    task = {"id": task_id, "chat_id": 1, "root_task_id": task_id, "delegation_role": "root"}
    assert append_terminal_task_projection(tmp_path, task_id, task, stored, {"chat_id": 1})

    def reload():
        response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"chat_id": "1"})))
        return {row["task_id"]: row for row in json.loads(response.body)["messages"] if row.get("task_id") == task_id}

    client = client_for(tmp_path)
    [own] = [row for row in rows(tmp_path) if row.get("task_id") == task_id]
    told = [reload()[task_id], client.get("/api/tasks/" + task_id).json(),
            next(row for row in client.get("/api/tasks").json()["tasks"] if row["task_id"] == task_id),
            json.loads(_encode({**own, "type": "chat"}))]
    for write in (events_task_done._handle_task_done,
                  lambda event, ctx: events_task_done._resolve_lifecycle_fault(event, ctx, "running")):
        captured = []
        monkeypatch.setattr(events, "_finish_task_done_dispatch", lambda *a, **kw: captured.append(kw["task_done_event"]))
        write({"task_id": task_id, "status": "completed"}, SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}))
        told.append(json.loads(_encode({"type": "log", "data": captured[-1]}))["data"])
    shown = _browser(told, name=name, subject=subject, late_name=True)
    assert (shown["heads"], shown["chain"]["title"]) == ([head] * 6, subject if word else name)
    assert [row.get("named_by_summary") for row in (own, *told)] == [word] * 7
    saved = load_task_result(tmp_path, task_id)
    assert summary_stands_as_name(saved) is word, "the server's reading of the same record"
    assert {key: saved.get(key) for key in fields} == fields and not saved.get("title")
    delete_result(tmp_path, task_id)
    gone = reload()[task_id]  # a source gone for good: its publication's receipt says the word it was written with
    assert (gone.get("named_by_summary"), gone["historical_terminal"].get("named_by_summary")) == (word, word)
    assert _browser([gone], name=name, receipts=True)["heads"] == [head]
    assert [row for row in rows(tmp_path) if row.get("task_id") == task_id][0] == own, "the row as written"


def test_each_ending_a_row_carries_is_projected_by_itself_and_the_source_stays_whole():
    """A row's receipt, nested outcome and current outcome may belong to other attempts: each is projected from its
    own gist, projecting changes none of the dicts it read, and a second projection moves nothing."""
    import copy

    from ouroboros.gateway.completion_gist import short_gist

    heading = "Итог\n\nПроверил оба формата, в т. ч. CSV. Ошибок нет."
    row = {"task_id": "t", "task_attempt": 3, "suggested_name": "Authored name", "wake_summary": "Done. Next.",
           "historical_terminal": {"task_attempt": 1, "wake_summary": _GIST},
           "task_outcome": {"task_attempt": 2, "wake_summary": heading},
           "current_outcome": {"task_attempt": 3, "wake_summary": "Done. Next.", "wake_line": "stale"}}
    source = copy.deepcopy(row)
    shown = short_gist(row)
    assert ("wake_line" in shown, shown["current_outcome"]) == (False, {"task_attempt": 3, "wake_summary": "Done."})
    assert (shown["historical_terminal"]["wake_summary"], shown["historical_terminal"]["wake_line"]) == (_CUT, _LINE)
    assert shown["task_outcome"]["wake_line"] == "Итог\n\nПроверил оба формата, в т. ч. CSV."
    assert row == source
    assert short_gist(shown) == shown
    untouched = {"task_id": "u", "historical_terminal": {"status": "done"}}
    assert short_gist(untouched) is untouched


def test_schedule_gists_shorten_listed_rows_and_leave_other_answers_as_they_are():
    from ouroboros.gateway.completion_gist import short_schedule_gists
    assert short_schedule_gists({"available": False}) == {"available": False}  # an unavailable reader's answer
    rows = {"available": True, "tasks": [{"id": "s1", "last_outcome": {"line": "Done. 42 rows in /tmp/r.csv."}},
                                         {"id": "s2", "last_outcome": {"line": "Host notice. Detail.", "notice": True}},
                                         {"id": "s3", "outcome": {"line": "Shipped the fix, e.g. Unicode stops. Tests pass."}}]}
    shown = short_schedule_gists(rows)
    assert shown["tasks"][0]["last_outcome"]["line"] == "Done." and shown["tasks"][1] == rows["tasks"][1]
    assert shown["tasks"][2]["outcome"]["line"] == "Shipped the fix, e.g."
    assert rows["tasks"][0]["last_outcome"]["line"] == "Done. 42 rows in /tmp/r.csv."  # the cached outcome stays whole


def test_chat_history_preserves_subagent_lane_group_metadata(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "chat.jsonl").write_text("", encoding="utf-8")
    (logs / "progress.jsonl").write_text(
        json.dumps(
            {
                "ts": "2026-06-05T00:00:00Z",
                "content": "subagent queued",
                "task_id": "child1",
                "subagent_event": "scheduled",
                "model_lane": "review",
                "requested_model_lane": "review",
                "effective_model_lane": "review",
                "model": "review-a",
                "task_group_id": "group1",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "10"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    rec = next(item for item in payload if item.get("task_id") == "child1")
    assert rec["model_lane"] == "review"
    assert rec["requested_model_lane"] == "review"
    assert rec["effective_model_lane"] == "review"
    assert rec["model"] == "review-a"
    assert rec["task_group_id"] == "group1"


def test_chat_history_replays_typed_direct_error_terminal_status(tmp_path, healthy_main):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "chat.jsonl").write_text(
        json.dumps({
            "ts": "2026-08-27T00:00:00Z",
            "direction": "out",
            "chat_id": 1,
            "user_id": 7,
            "text": "error",
            "task_id": "failed-task",
            "task_terminal_status": "failed",
        }) + "\n",
        encoding="utf-8",
    )
    (logs / "progress.jsonl").write_text("", encoding="utf-8")

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "10"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    rec = next(item for item in payload if item.get("task_id") == "failed-task")
    assert rec["task_terminal_status"] == "failed"


def test_chat_history_replays_delivered_document_row(tmp_path, healthy_main):
    """A persisted document chat row is replayed as a msg_type=document record so
    the frontend rebuilds the file bubble on reload from the durable URL."""
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "chat.jsonl").write_text(
        json.dumps(
            {
                "ts": "2026-07-09T00:00:00Z",
                "direction": "out",
                "chat_id": 1,
                "user_id": 7,
                "text": "quarterly numbers",
                "type": "document",
                "filename": "report.pdf",
                "mime": "application/pdf",
                "download_url": "/api/files/download?path=Desktop/report.pdf",
                "caption": "quarterly numbers",
                "task_id": "t-doc",
                "size_bytes": 4096,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (logs / "progress.jsonl").write_text("", encoding="utf-8")

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "10"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    rec = next(item for item in payload if item.get("msg_type") == "document")
    assert rec["role"] == "assistant"
    assert rec["filename"] == "report.pdf"
    assert rec["mime"] == "application/pdf"
    assert rec["download_url"] == "/api/files/download?path=Desktop/report.pdf"
    assert rec["caption"] == "quarterly numbers"
    assert rec["task_id"] == "t-doc"
    assert rec["size_bytes"] == 4096


def test_chat_history_replays_posix_document_labels_from_live_delivery(tmp_path, monkeypatch):
    from ouroboros.chat_chain import recorded_context
    from ouroboros.gateway.chat_search import make_chat_search_endpoint
    from ouroboros.gateway.ws import _encode
    from ouroboros.utils import path_for_prose
    from supervisor import message_bus

    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"session_id": "s", "owner_id": 7})
    monkeypatch.setattr(message_bus, "publish_event", lambda *_args: None)
    monkeypatch.setattr(message_bus, "utc_now_iso", lambda: "2026-07-09T00:00:00Z")
    bridge, live = message_bus.LocalChatBridge(), []
    bridge._broadcast_fn = lambda frame: live.append(json.loads(_encode(frame).encode("utf-8")))
    deliveries = (("report-\udcff.txt", ""), (r"report-\udcff.txt", ""), ("файл🪶.txt", ""),
                  ("report-weekly.txt", "Weekly notes — итоги"))
    filenames = tuple(name for name, _caption in deliveries)
    url = "/api/tasks/document/artifacts/captured.txt"
    for name, caption in deliveries:
        assert bridge.send_document(1, b"report\n", filename=name, caption=caption,
                                    download_url=url, task_id="document")[0]

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={})))
    assert response.status_code == 200
    wire = response.body.decode("utf-8")
    assert r'"report-\udcff.txt"' in wire and r'"report-\\udcff.txt"' in wire and "файл🪶.txt" in wire
    rows = {row["filename"]: row for row in json.loads(wire)["messages"] if row.get("msg_type") == "document"}
    assert set(rows) == set(filenames)
    assert len({row["row_address"] for row in rows.values()}) == len(filenames)
    for frame, (name, caption) in zip(live, deliveries, strict=True):
        row = rows[name]
        assert row["row_address"] == frame["row_address"] and frame["filename"] == name
        assert row["caption"] == caption and row["download_url"] == url and "file_base64" not in row
        _, source = recorded_context(tmp_path, row["row_address"])
        record = json.loads(source.decode("utf-8"))
        # The host-generated default text is UTF-8 prose (a byte name is spelled by path_for_prose,
        # an authored caption is recorded as given); the exact structured filename is established
        # independently by frame["filename"] above and by these history rows keyed on the raw name.
        assert record["text"] == (caption or f"📎 {path_for_prose(name)}")

    search = asyncio.run(make_chat_search_endpoint(tmp_path)(SimpleNamespace(query_params={"q": "report"})))
    assert search.status_code == 200
    candidates = json.loads(search.body.decode("utf-8"))["candidates"]
    assert {item["filename"]: item["row_address"] for item in candidates if item.get("msg_type") == "document"} == {
        name: row["row_address"] for name, row in rows.items()}


def test_chat_history_replays_links_with_task_grouping_fields(tmp_path, healthy_main):
    logs = tmp_path / "logs"
    logs.mkdir()
    actions = [
        {"label": "Report", "url": "https://example.com/report"},
        {"label": "Dashboard", "url": "http://example.com/dashboard"},
    ]
    (logs / "chat.jsonl").write_text(
        json.dumps({
            "ts": "2026-08-30T00:00:00Z",
            "direction": "out",
            "chat_id": 1,
            "user_id": 7,
            "text": "References",
            "type": "links",
            "title": "References",
            "actions": actions,
            "task_id": "task-links",
        }) + "\n",
        encoding="utf-8",
    )
    (logs / "progress.jsonl").write_text("", encoding="utf-8")

    response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(
        query_params={"limit": "10"},
    )))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    rec = next(item for item in payload if item.get("msg_type") == "links")
    assert rec["role"] == "assistant"
    assert rec["title"] == "References"
    assert rec["actions"] == actions
    assert rec["task_id"] == "task-links"


def test_chat_history_replays_durable_photo_and_keeps_legacy_row_as_text(tmp_path, healthy_main):
    logs = tmp_path / "logs"
    logs.mkdir()
    rows = [
        {
            "ts": "2026-08-21T00:00:00Z", "direction": "out", "chat_id": 1,
            "user_id": 7, "text": "durable shot", "type": "photo",
            "mime": "image/png", "caption": "durable shot", "task_id": "media-task",
            "download_url": "/api/tasks/media-task/artifacts/chat-media-" + "a" * 64 + ".png",
        },
        {
            "ts": "2026-08-21T00:01:00Z", "direction": "out", "chat_id": 1,
            "user_id": 7, "text": "durable clip", "type": "video",
            "mime": "video/mp4", "caption": "durable clip", "task_id": "media-task",
            "download_url": "/api/tasks/media-task/artifacts/chat-media-" + "b" * 64 + ".mp4",
        },
        {
            "ts": "2026-08-21T00:02:00Z", "direction": "out", "chat_id": 1,
            "user_id": 7, "text": "legacy shot", "type": "photo", "mime": "image/png",
            "task_id": "still-running",
        },
    ]
    (logs / "chat.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (logs / "progress.jsonl").write_text("", encoding="utf-8")

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "10"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    durable = next(item for item in payload if item["text"] == "durable shot")
    video = next(item for item in payload if item["text"] == "durable clip")
    legacy = next(item for item in payload if item["text"] == "legacy shot")
    assert durable["msg_type"] == "photo"
    assert durable["download_url"].endswith(".png")
    assert durable["task_id"] == "media-task"
    assert video["msg_type"] == "video"
    assert video["download_url"].endswith(".mp4")
    assert video["task_id"] == "media-task"
    assert "msg_type" not in legacy
    assert legacy["task_id"] == "still-running"


def test_chat_history_backfills_from_rotated_archive(tmp_path):
    """The live chat.jsonl is rotated to archive/chat_<ts>.jsonl at ~800KB. History
    replay must backfill from the most recent archive(s) so a rotation does not
    silently erase the visible conversation — including delivered file bubbles —
    that scrolled just before it (BIBLE P1: no silent loss)."""
    logs = tmp_path / "logs"
    logs.mkdir()
    archive = tmp_path / "archive"
    archive.mkdir()

    # Older conversation + a delivered document, now rotated into the archive.
    (archive / "chat_20260709T165729.jsonl").write_text(
        json.dumps(
            {
                "ts": "2026-07-09T16:00:00Z",
                "direction": "in",
                "chat_id": 1,
                "user_id": 1,
                "text": "older message before the rotation",
            }
        )
        + "\n"
        + json.dumps(
            {
                "ts": "2026-07-09T16:05:00Z",
                "direction": "out",
                "chat_id": 1,
                "user_id": 7,
                "text": "here is the old pdf",
                "type": "document",
                "filename": "archived_report.pdf",
                "mime": "application/pdf",
                "download_url": "/api/files/download?path=Desktop/archived_report.pdf",
                "caption": "here is the old pdf",
                "task_id": "t-old-doc",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    # Small live file written after the rotation.
    (logs / "chat.jsonl").write_text(
        json.dumps(
            {
                "ts": "2026-07-09T17:29:00Z",
                "direction": "in",
                "chat_id": 1,
                "user_id": 1,
                "text": "newest live message",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (logs / "progress.jsonl").write_text("", encoding="utf-8")

    assert dialogue_import.run_dialogue_import(tmp_path)["state"] == "done"
    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "50"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    texts = [item.get("text", "") for item in payload]
    # The archived human message survives the rotation.
    assert "older message before the rotation" in texts
    assert "newest live message" in texts
    # The archived delivered-document row is replayed as a document bubble.
    doc = next(item for item in payload if item.get("msg_type") == "document")
    assert doc["filename"] == "archived_report.pdf"
    assert doc["download_url"] == "/api/files/download?path=Desktop/archived_report.pdf"
    # Chronological reassembly: archived rows precede the newer live row.
    assert texts.index("older message before the rotation") < texts.index("newest live message")


def test_chat_history_marks_malformed_rows_incomplete(tmp_path, healthy_main):
    """A skipped JSONL row must not make the bounded window claim completeness."""
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "chat.jsonl").write_bytes(
        json.dumps({
            "ts": "2026-08-21T18:00:00Z",
            "direction": "in",
            "chat_id": 1,
            "text": "surviving row",
        }).encode("utf-8")
        + b"\n{malformed row\n"
    )
    (logs / "progress.jsonl").write_text("", encoding="utf-8")

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "10"})))
    payload = json.loads(response.body.decode("utf-8"))

    assert any(item.get("text") == "surviving row" for item in payload["messages"])
    assert payload["window"]["complete"] is False
    assert "chat_malformed_jsonl" in payload["window"]["truncated_by"]


def test_history_gap_metadata_keeps_reader_failures_fail_soft(tmp_path, monkeypatch):
    """Adding gap metadata must not turn the existing best-effort reader into a 500."""
    from ouroboros.gateway import history

    def fail(*_args, **_kwargs):
        raise RuntimeError("synthetic reader failure")

    monkeypatch.setattr(history, "_recent_entries", fail)
    rows, quota, gaps = history._collect_chat_rows(
        tmp_path / "chat.jsonl",
        tmp_path / "archive",
        10,
        lambda *_args: True,
        {},
        include_gaps=True,
    )

    assert rows == []
    assert quota == 0
    assert gaps == {"projection_failed"}, "fail-soft, yet disclosed: the missing rows are no clean window"


def test_history_gap_metadata_keeps_legacy_reader_call_shape(tmp_path, monkeypatch):
    """The opt-in metadata path must not change existing private helper callers."""
    from ouroboros.gateway import history

    row = {
        "direction": "in",
        "chat_id": 1,
        "text": "legacy helper row",
        "ts": "2026-08-21T18:01:00Z",
    }

    def legacy(_root, _stream, _want, _predicate):
        return [row]

    monkeypatch.setattr(history, "_recent_entries", legacy)
    rows, quota = history._collect_chat_rows(
        tmp_path / "chat.jsonl",
        tmp_path / "archive",
        10,
        lambda *_args: True,
        {},
    )

    assert rows[0]["text"] == "legacy helper row"
    assert quota == 1


def test_rotated_reader_legacy_mode_keeps_parser_call_shape(tmp_path, monkeypatch):
    """Non-metadata callers retain the old iterator signature and cost path."""
    from ouroboros.gateway import _helpers

    logs = tmp_path / "logs"
    logs.mkdir()
    live = logs / "chat.jsonl"
    live.write_text("{}\n", encoding="utf-8")

    def legacy(path, *, tail_bytes=None):
        assert tail_bytes is None or isinstance(tail_bytes, int)
        return iter([{"text": str(path), "direction": "in"}])

    monkeypatch.setattr(_helpers, "iter_jsonl_objects", legacy)
    entries = _helpers.read_rotated_jsonl_entries(
        live,
        tmp_path / "archive",
        "chat",
        10,
        lambda _entry: True,
    )

    assert isinstance(entries, list)
    assert entries[0]["direction"] == "in"


def test_progress_history_backfills_from_rotated_archive(tmp_path):
    """progress.jsonl now rotates to archive/progress_<ts>.jsonl like chat. History
    replay must backfill rotated progress rows (newest-first, until the n_progress
    quota) so a rotation does not silently erase live task cards (BIBLE P1)."""
    logs = tmp_path / "logs"
    logs.mkdir()
    archive = tmp_path / "archive"
    archive.mkdir()

    (archive / "progress_20260808T010000.jsonl").write_text(
        json.dumps({
            "ts": "2026-08-08T00:30:00Z",
            "content": "archived step",
            "task_id": "rotated-task",
        }) + "\n",
        encoding="utf-8",
    )
    (logs / "progress.jsonl").write_text(
        json.dumps({
            "ts": "2026-08-08T01:30:00Z",
            "content": "live step",
            "task_id": "live-task",
        }) + "\n",
        encoding="utf-8",
    )
    (logs / "chat.jsonl").write_text("", encoding="utf-8")

    assert dialogue_import.run_dialogue_import(tmp_path)["state"] == "done"
    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"n_progress": "10"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    texts = [item.get("text", "") for item in payload]
    assert "archived step" in texts
    assert "live step" in texts
    # Chronological reassembly: archived rows precede the newer live row.
    assert texts.index("archived step") < texts.index("live step")


def test_progress_archive_not_read_when_live_satisfies_quota(tmp_path):
    """Archive backfill stops once the live window already satisfies the filtered
    quota — the rotated segments are not touched on the common path."""
    logs = tmp_path / "logs"
    logs.mkdir()
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "progress_20260808T010000.jsonl").write_text(
        json.dumps({"ts": "2026-08-08T00:30:00Z", "content": "old archived", "task_id": "t-old"}) + "\n",
        encoding="utf-8",
    )
    (logs / "progress.jsonl").write_text(
        "\n".join(
            json.dumps({"ts": f"2026-08-08T01:00:{i:02d}Z", "content": f"live-{i}", "task_id": "t1"})
            for i in range(5)
        ) + "\n",
        encoding="utf-8",
    )
    (logs / "chat.jsonl").write_text("", encoding="utf-8")

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"n_progress": "3"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    texts = [item.get("text", "") for item in payload]
    assert "old archived" not in texts  # quota satisfied by the live window
    assert texts == ["live-2", "live-3", "live-4"]


def test_history_annotation_after_quota_resolves_in_window_card(tmp_path):
    """Post-quota annotation behavior change (v6.90.x P2): a terminal task whose
    truth-anchor rows fell OUTSIDE the emitted window (here: its task_summary chat
    row evicted by the n_human quota) still resolves its surviving in-window
    progress card with the full terminal truth. Pre-change, the summary row seen
    during the full parse suppressed the progress-row anchor and the truth was
    applied only to rows the quota then dropped."""
    logs = tmp_path / "logs"
    logs.mkdir()
    chat_rows = [
        json.dumps({
            "ts": "2026-08-08T00:00:00Z",
            "direction": "system",
            "type": "task_summary",
            "task_id": "windowed",
            "chat_id": 1,
            "text": "Task windowed finished.",
            "tool_calls": 1,
            "rounds": 1,
        })
    ]
    # Newer human rows push the summary row out of a small n_human window.
    chat_rows += [
        json.dumps({
            "ts": f"2026-08-08T00:10:{i:02d}Z",
            "direction": "in" if i % 2 else "out",
            "chat_id": 1,
            "text": f"newer human {i}",
        })
        for i in range(4)
    ]
    (logs / "chat.jsonl").write_text("\n".join(chat_rows) + "\n", encoding="utf-8")
    (logs / "progress.jsonl").write_text(
        json.dumps({
            "ts": "2026-08-08T00:05:00Z",
            "content": "still visible progress",
            "task_id": "windowed",
        }) + "\n",
        encoding="utf-8",
    )
    results = tmp_path / "task_results"
    results.mkdir()
    seed_result(tmp_path, "windowed", {
            "_schema_version": 1,
            "task_id": "windowed",
            "status": "completed",
            "cost_usd": 0.42,
            "cost_final": True,
            "reason_code": "",
        })

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(
        endpoint(SimpleNamespace(query_params={"n_human": "2", "n_progress": "10"}))
    )
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    assert not any(item.get("system_type") == "task_summary" for item in payload)
    rec = next(item for item in payload if item.get("task_id") == "windowed")
    assert rec["task_terminal_status"] == "completed"
    # Full terminal truth (cost) landed on the in-window progress anchor —
    # ABI-3: the stored legacy spelling replays under the honest name only.
    assert rec["accounted_upper_bound_usd"] == 0.42
    assert "cost_usd" not in rec
    assert rec["cost_final"] is True


def test_chat_history_backfill_quota_is_thread_aware(tmp_path):
    """Regression for the v6.58.5 review finding: the archive-backfill human-row
    quota must be counted with the SAME thread filter used at render time. A
    project-thread request whose LIVE file already holds `want` unrelated
    main-chat rows must still read the archive so rotated PROJECT rows/documents
    are recovered (they used to be skipped because the quota counted every live
    human row before the thread filter)."""
    from ouroboros import projects_registry
    from ouroboros.contracts.chat_id_policy import project_chat_id

    # A registered project so its chat_id classifies as a project thread.
    projects_registry.create_project(tmp_path, "proj_demo", name="Demo")
    pc = project_chat_id("proj_demo")

    logs = tmp_path / "logs"
    logs.mkdir()
    archive = tmp_path / "archive"
    archive.mkdir()

    # Rotated archive holds a PROJECT-thread delivered document.
    (archive / "chat_20260709T150000.jsonl").write_text(
        json.dumps(
            {
                "ts": "2026-07-09T14:00:00Z",
                "direction": "out",
                "chat_id": pc,
                "user_id": 7,
                "text": "project pdf",
                "type": "document",
                "filename": "project_report.pdf",
                "mime": "application/pdf",
                "download_url": "/api/files/download?path=Desktop/project_report.pdf",
                "caption": "project pdf",
                "task_id": "t-proj-doc",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    # Live file: only UNRELATED main-chat rows (chat_id defaults to 1).
    (logs / "chat.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "ts": f"2026-07-09T17:0{i}:00Z",
                    "direction": "in" if i % 2 else "out",
                    "chat_id": 1,
                    "user_id": 1,
                    "text": f"main chat row {i}",
                }
            )
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    (logs / "progress.jsonl").write_text("", encoding="utf-8")

    assert dialogue_import.run_dialogue_import(tmp_path)["state"] == "done"
    endpoint = make_chat_history_endpoint(tmp_path)
    # want=2 (< the 4 unrelated live rows): old quota would stop before reading
    # the archive; thread-aware quota reads it because 0 live rows match `pc`.
    response = asyncio.run(
        endpoint(SimpleNamespace(query_params={"chat_id": str(pc), "n_human": "2"}))
    )
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    doc = next(item for item in payload if item.get("msg_type") == "document")
    assert doc["filename"] == "project_report.pdf"
    # And unrelated main-chat rows do NOT leak into the project thread.
    assert not any(item.get("text", "").startswith("main chat row") for item in payload)


def test_chat_history_preserves_subagent_accept_markers(tmp_path):
    """WS8 accept/count markers must survive chat-history replay (gateway contract)."""
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "chat.jsonl").write_text("", encoding="utf-8")
    (logs / "progress.jsonl").write_text(
        json.dumps(
            {
                "ts": "2026-06-08T00:00:00Z",
                "content": "subagent queued",
                "task_id": "child2",
                "subagent_event": "scheduled",
                "accepted": True,
                "active_subagent_count": 3,
                "max_active_subagents": 6,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "10"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    rec = next(item for item in payload if item.get("task_id") == "child2")
    assert rec["accepted"] is True
    assert rec["active_subagent_count"] == 3
    assert rec["max_active_subagents"] == 6


def test_chat_history_preserves_subagent_reconciliation_metadata(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "chat.jsonl").write_text("", encoding="utf-8")
    (logs / "progress.jsonl").write_text(
        json.dumps(
            {
                "ts": "2026-06-27T00:00:00Z",
                "content": "subagent queued behind active cap",
                "task_id": "child3",
                "subagent_event": "scheduled",
                "queued_behind_active_cap": True,
                "required_capabilities": ["shell", "vcs"],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "10"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    rec = next(item for item in payload if item.get("task_id") == "child3")
    assert rec["queued_behind_active_cap"] is True
    assert rec["required_capabilities"] == ["shell", "vcs"]


def test_chat_history_task_summary_row_passes_flat_cost_fields_through(tmp_path, healthy_main):
    """v6.82 P1: agent_task_pipeline writes the pre-synthesis cost snapshot onto
    the task_summary chat row; history replay must pass those flat fields
    through so a reload still shows the card's cost (no result file present)."""
    logs = tmp_path / "logs"
    logs.mkdir()
    # A STORED legacy snapshot (retired with-children spelling): ABI-3 replay
    # converts it to the honest name instead of copying the alias out.
    row_cost = {
        "cost_accounting_status": "available",
        "cost_final": False,
        "cost_usd_with_children": 1.234567,
        "cost_with_children_partial": True,
        "reserved_usd": 0.25,
        "unresolved_upper_bound_usd": 0.5,
        "unknown_unmetered": 0,
    }
    (logs / "chat.jsonl").write_text(
        json.dumps({
            "ts": "2026-07-29T00:00:00Z",
            "direction": "system",
            "type": "task_summary",
            "task_id": "cost-summary",
            "chat_id": 1,
            "text": "Task cost-summary finished.",
            "tool_calls": 2,
            "rounds": 3,
            **row_cost,
        }) + "\n",
        encoding="utf-8",
    )
    (logs / "progress.jsonl").write_text("", encoding="utf-8")

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "10"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    rec = next(item for item in payload if item.get("task_id") == "cost-summary")
    # openness fields pass through; the legacy pair converts (deprecated-wins)
    for field in ("cost_accounting_status", "cost_final",
                  "cost_with_children_partial", "reserved_usd",
                  "unresolved_upper_bound_usd", "unknown_unmetered"):
        assert rec.get(field) == row_cost[field]
    assert rec["accounted_upper_bound_usd_with_children"] == 1.234567
    assert "cost_usd_with_children" not in rec
    # The snapshot honestly lacks an own-cost amount — replay must not
    # fabricate one under either spelling.
    assert "cost_usd" not in rec and "accounted_upper_bound_usd" not in rec


def test_chat_history_replays_task_summary_finality_without_task_result(tmp_path, healthy_main):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "chat.jsonl").write_text(
        json.dumps({
            "ts": "2026-09-03T00:00:00Z",
            "direction": "system",
            "type": "task_summary",
            "task_id": "open-summary",
            "chat_id": 1,
            "text": "Narrative written before finalization.",
            "outcome_phase": "warn",
            "outcome_final": False,
        }) + "\n",
        encoding="utf-8",
    )
    (logs / "progress.jsonl").write_text("", encoding="utf-8")

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "10"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    rec = next(item for item in payload if item.get("task_id") == "open-summary")
    assert rec["outcome_phase"] == "warn"
    assert rec["outcome_final"] is False
    assert "task_terminal_status" not in rec


def test_chat_history_settled_result_overrides_pre_final_summary_finality(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "chat.jsonl").write_text(
        json.dumps({
            "ts": "2026-09-03T00:00:00Z",
            "direction": "system",
            "type": "task_summary",
            "task_id": "settled-summary",
            "chat_id": 1,
            "text": "Narrative written before finalization.",
            "outcome_phase": "working",
            "outcome_final": False,
        }) + "\n",
        encoding="utf-8",
    )
    (logs / "progress.jsonl").write_text("", encoding="utf-8")
    results = tmp_path / "task_results"
    results.mkdir()
    seed_result(tmp_path, "settled-summary", {"_schema_version": 1, "task_id": "settled-summary", "status": "completed"})

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "10"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    rec = next(item for item in payload if item.get("task_id") == "settled-summary")
    assert rec["outcome_phase"] == "done"
    assert rec["outcome_final"] is True


def test_chat_history_replays_the_rows_current_custody_debt_beside_its_raw_history(tmp_path):
    """#1583: a summary written while a debt was open replays with the row's CURRENT list, so a
    healed older stamp reads Done while its raw reason and axes stay as written."""
    stamp = "delegated_custody_unreconciled"
    logs = tmp_path / "logs"
    logs.mkdir()
    rows = [{"ts": "2026-10-06T00:00:52Z", "direction": "system", "type": "task_summary", "task_id": task_id,
             "chat_id": 1, "text": "Summary written at the terminal.", "reason_code": stamp,
             "delegated_runs_unreconciled": ["run-1"], "outcome_phase": "warn", "outcome_final": True}
            for task_id in ("healed", "owed")]
    (logs / "chat.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (logs / "progress.jsonl").write_text("", encoding="utf-8")
    axes = {"execution": {"status": "ok", "reason_code": "final_message"},
            "objective": {"status": "not_evaluated", "source": "none", "warning": stamp, "warnings": [stamp]}}
    for task_id, debt in (("healed", []), ("owed", ["run-1"])):
        seed_result(tmp_path, task_id, {"_schema_version": 1, "task_id": task_id, "status": "completed",
                                        "reason_code": stamp, "outcome_axes": axes,
                                        "delegated_runs_unreconciled": debt})

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "10"})))
    replayed = {item["task_id"]: item for item in json.loads(response.body.decode("utf-8"))["messages"]
                if item.get("task_id") in {"healed", "owed"}}
    assert replayed["healed"]["delegated_runs_unreconciled"] == [] and replayed["healed"]["outcome_phase"] == "done"
    assert replayed["owed"]["delegated_runs_unreconciled"] == ["run-1"] and replayed["owed"]["outcome_phase"] == "warn"
    for record in replayed.values():
        assert record["reason_code"] == stamp and record["outcome_axes"]["objective"]["warning"] == stamp


def test_chat_history_gives_a_terminal_frame_beside_its_summary_the_rows_current_debt_list(tmp_path):
    """#1583 on the frame a card replays from: a child's terminal progress row stores the list its writer saw. Beside a
    task_summary row it replays the stored result's CURRENT list (an explicit [] too); a result with no list proves
    nothing, so the frame keeps what it stored. Only the list moves: the frame's own answer and status stay as written.
    A later body-adoption Reviews row that wins latest-progress for one task must not strand its notice on the stale list."""
    from ouroboros import dialogue_store
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(tmp_path, "debt-room", name="Debt room")
    room = int(project["chat_id"])
    parent = "proof-parent"
    bind_task_to_project(tmp_path, parent, project["id"], room, origin={"absent": "system"})
    written = {"healed": ["run-1"], "owed": [], "unlisted": ["run-9"]}  # the list each frame's writer saw at the terminal
    current = {"healed": [], "owed": ["run-1"]}  # the stored result's list now; "unlisted" holds none
    for task_id in written:
        bind_task_to_project(tmp_path, task_id, project["id"], room, origin={"absent": "system"})
    # An in-room parent progress row BEFORE the notices: the lineage floor must not
    # evict the dead children when the Reviews row is the newest non-lineage telemetry.
    dialogue_store.append(tmp_path, "progress", {
        "ts": "2026-11-20T00:00:50Z", "task_id": parent, "chat_id": room,
        "content": "Parent working.", "role": "assistant", "is_progress": True})
    for task_id, debt in written.items():
        dialogue_store.append(tmp_path, "chat", {
            "ts": "2026-11-20T00:00:52Z", "direction": "system", "type": "task_summary",
            "task_id": task_id, "chat_id": room, "text": "Summary written at the terminal."})
        dialogue_store.append(tmp_path, "progress", {
            "ts": "2026-11-20T00:00:51Z", "task_id": task_id, "chat_id": room,
            "content": f"Subagent {task_id} completed.", "role": "system",
            "system_type": "subagent_terminal_notice", "type": "send_message", "is_progress": True,
            "subagent_event": "completed", "status": "completed",
            "result": f"The answer of {task_id}.", "delegated_runs_unreconciled": debt,
            "parent_task_id": parent, "root_task_id": parent, "delegation_role": "subagent",
            "subagent_task_id": task_id})
    # A later Reviews row for one task: newer than its notice, it wins latest-progress for that task.
    dialogue_store.append(tmp_path, "progress", {
        "ts": "2026-11-20T00:00:53Z", "task_id": "healed", "chat_id": room,
        "content": "Body adopted.", "role": "system", "system_type": "body_adoption",
        "type": "send_message", "is_progress": True, "narration": False,
        "card_row": "reviews", "card_row_id": "body-adoption:healed", "card_row_revision": 1})
    for task_id in written:
        seed_result(tmp_path, task_id, {"_schema_version": 1, "task_id": task_id, "status": "completed",
                                        **({"delegated_runs_unreconciled": current[task_id]} if task_id in current else {})})

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(
        query_params={"chat_id": str(room), "n_human": "50", "n_progress": "50"})))
    replayed = json.loads(response.body.decode("utf-8"))["messages"]
    frames = {item["task_id"]: item for item in replayed if item.get("system_type") == "subagent_terminal_notice"}
    adoptions = {item["task_id"]: item for item in replayed if item.get("system_type") == "body_adoption"}
    assert set(frames) == set(written), frames
    assert {task_id: frame["delegated_runs_unreconciled"] for task_id, frame in frames.items()} == {
        "healed": [], "owed": ["run-1"], "unlisted": ["run-9"]}
    for task_id, frame in frames.items():
        assert frame["result"] == f"The answer of {task_id}." and frame["status"] == "completed"
        assert frame["text"] == f"Subagent {task_id} completed."
    # the later Reviews row is present, won latest-progress (it took the healed current list), and the
    # superseded notice still states the row's current list — old code left "healed"'s notice on ["run-1"]
    assert set(adoptions) == {"healed"} and adoptions["healed"]["delegated_runs_unreconciled"] == []


def test_chat_history_settles_a_card_from_the_reviews_row_it_stamps_with_canonical_truth(tmp_path):
    """R6 (3): the row a settled card replays from is the LAST status-stamped row the client keeps — a later
    Reviews progress row wins that slot over its own older terminal notice and full summary (the fixture row
    beside this one builds the same topology). It must carry the summary's canonical truth, one projection of
    the already-read result: before, only the summary was stamped and the card settled from the Reviews row's
    partial facts (a typed degraded execution read as plain Done; a proven first attempt lost with it).
    Independent facts stay independent: the notice keeps its own answer and status as written, an explicit []
    clears the custody list alone, and an absent list proves nothing."""
    from ouroboros import dialogue_store
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(tmp_path, "stamp-room", name="Stamp room")
    room = int(project["chat_id"])
    parent = "stamp-parent"
    bind_task_to_project(tmp_path, parent, project["id"], room, origin={"absent": "system"})
    stamp = "delegated_custody_unreconciled"
    first_fact = {"status": "unknown", "reason": "initial_execution_display_only",
                  "initial_execution": {"state": "interrupted", "run_id": "run-1"},
                  "delegated_runs_succeeded": 1}
    axes = {"execution": {"status": "ok", "reason_code": "final_message", "actor_first_terminal": first_fact},
            "objective": {"status": "not_evaluated", "source": "none", "warning": stamp, "warnings": [stamp]}}
    notice_debt = {"stamped": ["run-1"], "cleared": ["run-9"], "unlisted": ["run-5"]}  # each frame's writer saw
    current = {"stamped": ["run-1"], "cleared": []}                                  # the stored result's list now
    for task_id in notice_debt:
        bind_task_to_project(tmp_path, task_id, project["id"], room, origin={"absent": "system"})
    dialogue_store.append(tmp_path, "progress", {
        "ts": "2026-11-21T00:00:50Z", "task_id": parent, "chat_id": room,
        "content": "Parent working.", "role": "assistant", "is_progress": True})
    for task_id, debt in notice_debt.items():
        dialogue_store.append(tmp_path, "chat", {
            "ts": "2026-11-21T00:00:52Z", "direction": "system", "type": "task_summary",
            "task_id": task_id, "chat_id": room, "text": "Summary written at the terminal."})
        dialogue_store.append(tmp_path, "progress", {
            "ts": "2026-11-21T00:00:51Z", "task_id": task_id, "chat_id": room,
            "content": f"Subagent {task_id} completed.", "role": "system",
            "system_type": "subagent_terminal_notice", "type": "send_message", "is_progress": True,
            "subagent_event": "completed", "status": "completed",
            "result": f"The answer of {task_id}.", "delegated_runs_unreconciled": debt,
            "parent_task_id": parent, "root_task_id": parent, "delegation_role": "subagent",
            "subagent_task_id": task_id})
        # a later Reviews row: newer than its notice, it wins latest-progress for that task
        dialogue_store.append(tmp_path, "progress", {
            "ts": "2026-11-21T00:00:53Z", "task_id": task_id, "chat_id": room,
            "content": "Body adopted.", "role": "system", "system_type": "body_adoption",
            "type": "send_message", "is_progress": True, "narration": False,
            "card_row": "reviews", "card_row_id": f"body-adoption:{task_id}", "card_row_revision": 1})
    for task_id in current:
        seed_result(tmp_path, task_id, {"_schema_version": 1, "task_id": task_id, "status": "completed",
                                        "reason_code": stamp, "outcome_axes": axes,
                                        "delegated_runs_unreconciled": current[task_id]})
    seed_result(tmp_path, "unlisted", {"_schema_version": 1, "task_id": "unlisted", "status": "completed"})

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(
        query_params={"chat_id": str(room), "n_human": "50", "n_progress": "50"})))
    replayed = json.loads(response.body.decode("utf-8"))["messages"]
    chosen = {item["task_id"]: item for item in replayed if item.get("system_type") == "body_adoption"}
    notices = {item["task_id"]: item for item in replayed if item.get("system_type") == "subagent_terminal_notice"}
    summaries = {item["task_id"]: item for item in replayed if item.get("system_type") == "task_summary"}
    assert set(chosen) == set(notice_debt), chosen
    # canonical truth once, on the row the client actually settles from
    assert chosen["stamped"]["outcome_phase"] == summaries["stamped"]["outcome_phase"] == "warn"
    assert chosen["stamped"]["outcome_final"] is True and chosen["stamped"]["reason_code"] == stamp
    assert chosen["stamped"]["outcome_axes"]["execution"]["actor_first_terminal"]["reason"] == "initial_execution_display_only"
    assert chosen["cleared"]["outcome_phase"] == summaries["cleared"]["outcome_phase"] == "done"
    # the custody list alone: an explicit [] clears it, an absent list proves nothing
    assert chosen["stamped"]["delegated_runs_unreconciled"] == ["run-1"]
    assert chosen["cleared"]["delegated_runs_unreconciled"] == []
    assert "delegated_runs_unreconciled" not in chosen["unlisted"]
    # the superseded notice keeps its own answer and status as written, and its stated list stands
    for task_id, frame in notices.items():
        assert frame["result"] == f"The answer of {task_id}." and frame["status"] == "completed"
    assert {task_id: frame["delegated_runs_unreconciled"] for task_id, frame in notices.items()} == {
        "stamped": ["run-1"], "cleared": [], "unlisted": ["run-5"]}


def test_chat_history_never_turns_a_legacy_stamp_into_its_execution_cause(tmp_path):
    """R1 QA (consumer evidence ``synthetic-stamp-no-cause``): a stored older failed row with the stamp,
    no typed execution cause and a known-empty list replays with no execution reason, so neither
    reader names a debt; Continue still refuses for the unrecorded cause. Without a list the same
    failed row refuses alike, and an older finished row (``synthetic-debt-unknown``) keeps its
    warning: no list is no proof of reconciliation."""
    stamp = "delegated_custody_unreconciled"
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "chat.jsonl").write_text("".join(json.dumps({
        "ts": "2026-10-06T00:00:52Z", "direction": "system", "type": "task_summary", "task_id": task_id,
        "chat_id": 1, "text": "Summary written at the terminal.", "outcome_phase": "warn", "outcome_final": True,
    }) + "\n" for task_id in ("legacy", "no-list", "finished-no-list")), encoding="utf-8")
    (logs / "progress.jsonl").write_text("", encoding="utf-8")
    failed_axes = {"execution": {"status": "failed"}, "lifecycle": {"status": "failed"},
                   "objective": {"warning": stamp, "warnings": [stamp]}}
    for task_id, debt in (("legacy", {"delegated_runs_unreconciled": []}), ("no-list", {})):
        seed_result(tmp_path, task_id, {
            "_schema_version": 1, "task_id": task_id, "status": "failed", "reason_code": stamp,
            "delegation_role": "root", "root_task_id": task_id, "outcome_axes": failed_axes, **debt})
    seed_result(tmp_path, "finished-no-list", {
        "_schema_version": 1, "task_id": "finished-no-list", "status": "completed", "reason_code": stamp,
        "delegation_role": "root", "root_task_id": "finished-no-list",
        "outcome_axes": {"execution": {"status": "ok", "reason_code": "final_message"}, "lifecycle": {"status": "completed"},
                         "objective": {"source": "author_acceptance", "status": "pass", "warning": stamp,
                                       "warnings": [stamp]}}})

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "10"})))
    replayed = {item["task_id"]: item for item in json.loads(response.body.decode("utf-8"))["messages"]
                if item.get("task_id") in {"legacy", "no-list", "finished-no-list"}}
    assert set(replayed) == {"legacy", "no-list", "finished-no-list"}, replayed
    record = replayed["legacy"]
    assert record["outcome_axes"]["execution"].get("reason_code", "") != stamp
    assert record["outcome_phase"] == "cancelled" and record["delegated_runs_unreconciled"] == []
    assert record["reason_code"] == stamp and record["outcome_axes"]["objective"]["warning"] == stamp
    assert record["continuation_offer"] == {"eligible": False, "cause": stamp, "refusal": "interruption_cause_unrecorded"}
    unlisted = replayed["no-list"]
    assert unlisted["outcome_axes"]["execution"].get("reason_code", "") != stamp
    assert unlisted["outcome_phase"] == "cancelled" and unlisted["continuation_offer"] == record["continuation_offer"]
    finished = replayed["finished-no-list"]
    assert finished["outcome_axes"]["execution"]["reason_code"] == "final_message"
    assert finished["outcome_phase"] == "warn", "no list is no proof of reconciliation"


def test_chat_history_attaches_terminal_cost_truth_from_task_result(tmp_path):
    """v6.82 P1: a terminal task_results/<id>.json carries the final cost truth;
    it is attached to the surviving progress anchor on replay. ABI-3
    (fix-round-2 conversion of this OLD-ABI contract test): the stored row is
    LEGACY-spelled, and the outbound frame carries the honest names only."""
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "chat.jsonl").write_text("", encoding="utf-8")
    (logs / "progress.jsonl").write_text(
        json.dumps({
            "ts": "2026-07-29T00:00:00Z",
            "content": "working on it",
            "task_id": "cost-terminal",
            "chat_id": 1,
        }) + "\n",
        encoding="utf-8",
    )
    results = tmp_path / "task_results"
    results.mkdir()
    seed_result(tmp_path, "cost-terminal", {
            "_schema_version": 1,
            "task_id": "cost-terminal",
            "status": "completed",
            "cost_usd": 1.5,
            "cost_accounting_status": "available",
            "cost_final": True,
            "cost_usd_with_children": 2.75,
            "cost_with_children_partial": False,
        })

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "10"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    rec = next(item for item in payload if item.get("task_id") == "cost-terminal")
    assert rec["task_terminal_status"] == "completed"
    assert rec["accounted_upper_bound_usd"] == 1.5
    assert rec["cost_final"] is True
    assert rec["accounted_upper_bound_usd_with_children"] == 2.75
    assert rec["cost_with_children_partial"] is False
    assert rec["cost_accounting_status"] == "available"
    assert "cost_usd" not in rec and "cost_usd_with_children" not in rec


def test_chat_history_terminal_cost_truth_overrides_row_embedded_snapshot(tmp_path):
    """v6.82 P1 precedence: the persisted task result's cost fields OVERRIDE the
    row-embedded (pre-synthesis, non-final) task_summary snapshot on replay."""
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "chat.jsonl").write_text(
        json.dumps({
            "ts": "2026-07-29T00:00:00Z",
            "direction": "system",
            "type": "task_summary",
            "task_id": "cost-override",
            "chat_id": 1,
            "text": "Task cost-override finished.",
            "tool_calls": 1,
            "rounds": 2,
            "cost_accounting_status": "available",
            "cost_final": False,
            "cost_usd_with_children": 1.0,
            "cost_with_children_partial": True,
        }) + "\n",
        encoding="utf-8",
    )
    (logs / "progress.jsonl").write_text("", encoding="utf-8")
    results = tmp_path / "task_results"
    results.mkdir()
    seed_result(tmp_path, "cost-override", {
            "_schema_version": 1,
            "task_id": "cost-override",
            "status": "completed",
            "cost_usd": 0.9,
            "cost_accounting_status": "available",
            "cost_final": True,
            "cost_usd_with_children": 2.5,
            "cost_with_children_partial": False,
        })

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "10"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    rec = next(item for item in payload if item.get("task_id") == "cost-override")
    # ABI-3: both the row-embedded snapshot and the stored result are
    # legacy-spelled; the override lands under the honest names only.
    assert rec["cost_final"] is True
    assert rec["accounted_upper_bound_usd_with_children"] == 2.5
    assert rec["cost_with_children_partial"] is False
    assert rec["accounted_upper_bound_usd"] == 0.9
    assert "cost_usd" not in rec and "cost_usd_with_children" not in rec


def test_chat_history_preserves_nullable_cost_status_and_bounds(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "chat.jsonl").write_text("", encoding="utf-8")
    cost_meta = {
        "cost_usd": None,
        "cost_accounting_status": "unavailable",
        "cost_accounting_error": "ledger_unavailable",
        "cost_final": False,
        "cost_usd_with_children": None,
        "cost_with_children_partial": True,
        "reserved_usd": None,
        "unresolved_upper_bound_usd": None,
        "unknown_unmetered": None,
    }
    (logs / "progress.jsonl").write_text(
        json.dumps({
            "ts": "2026-07-14T00:00:00Z",
            "content": "terminal accounting status",
            "task_id": "cost-unavailable",
            **cost_meta,
        }) + "\n",
        encoding="utf-8",
    )

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "10"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    rec = next(item for item in payload if item.get("task_id") == "cost-unavailable")
    # ABI-3: the legacy null pair converts to the honest names (still null —
    # never fabricated into $0); every openness marker survives verbatim.
    assert rec["accounted_upper_bound_usd"] is None
    assert rec["accounted_upper_bound_usd_with_children"] is None
    assert "cost_usd" not in rec and "cost_usd_with_children" not in rec
    for field, expected in cost_meta.items():
        if field in ("cost_usd", "cost_usd_with_children"):
            continue
        assert field in rec
        assert rec[field] == expected


def test_chat_history_preserves_cancelable_marker(tmp_path):
    """v6.82 (P5): the supervisor's host-attested `cancelable` progress-meta marker
    must survive history replay, or a reloaded live root card would lose its
    "Cancel run" action while the task is still running."""
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "chat.jsonl").write_text("", encoding="utf-8")
    (logs / "progress.jsonl").write_text(
        json.dumps(
            {
                "ts": "2026-07-29T00:00:00Z",
                "content": "Scheduled task root1: do the thing",
                "task_id": "root1",
                "is_progress": True,
                "cancelable": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "10"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    rec = next(item for item in payload if item.get("task_id") == "root1")
    assert rec["cancelable"] is True


def test_main_history_keeps_only_host_project_root_completion_while_project_keeps_detail(
    tmp_path,
):
    from ouroboros.projects_registry import create_project

    project = create_project(tmp_path, "launch", name="Launch 🚀")
    project_chat = int(project["chat_id"])
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    (logs / "chat.jsonl").write_text(
        "\n".join(
            json.dumps(row, ensure_ascii=False)
            for row in (
                {
                    "ts": "2026-08-21T00:00:02Z",
                    "direction": "system",
                    "chat_id": project_chat,
                    "type": "task_summary",
                    "task_id": "root-project",
                    "text": "Detailed Project summary",
                    "tool_calls": 3,
                    "rounds": 4,
                },
                {
                    "ts": "2026-08-21T00:00:03Z",
                    "direction": "system",
                    "chat_id": 1,
                    "type": "project_completion_summary",
                    "task_id": "root-project",
                    "project_id": "launch",
                    "project_name": "Launch 🚀",
                    "target_label": "Launch 🚀 › Ship release",
                    "status": "completed",
                    "text": "Launch 🚀 › Ship release · Completed",
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )
    (logs / "progress.jsonl").write_text(
        json.dumps(
            {
                "ts": "2026-08-21T00:00:01Z",
                "chat_id": project_chat,
                "content": "Project-only progress",
                "task_id": "root-project",
                "is_progress": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    endpoint = make_chat_history_endpoint(tmp_path)
    main = json.loads(
        asyncio.run(endpoint(SimpleNamespace(query_params={"chat_id": "1"}))).body
    )["messages"]
    project_rows = json.loads(
        asyncio.run(
            endpoint(SimpleNamespace(query_params={"chat_id": str(project_chat)}))
        ).body
    )["messages"]

    assert [row["system_type"] for row in main if row.get("system_type")] == [
        "project_completion_summary"
    ]
    completion = main[0]
    assert completion["task_id"] == "root-project"
    assert completion["project_id"] == "launch"
    assert completion["project_name"] == "Launch 🚀"
    assert completion["target_label"] == "Launch 🚀 › Ship release"
    assert completion["status"] == "completed"
    assert any(row.get("is_progress") for row in project_rows)
    assert any(row.get("system_type") == "task_summary" for row in project_rows)


def test_main_history_admits_project_started_row_and_project_thread_excludes_it(
    tmp_path,
):
    """B1 admission: the durable `project_started` row is Main-only — admitted
    to the Main view with its event-time metadata passthrough (same keys as the
    completion row), excluded from the Project's own thread view, and stable
    across a replayed read."""
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(tmp_path, "launch", name="Launch 🚀")
    project_chat = int(project["chat_id"])
    bind_task_to_project(
        tmp_path, "root-project", project["id"], project_chat,
        origin={"absent": "system"},
    )
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    (logs / "chat.jsonl").write_text(
        "\n".join(
            json.dumps(row, ensure_ascii=False)
            for row in (
                {
                    "ts": "2026-08-21T00:00:01Z",
                    "direction": "system",
                    "chat_id": 1,
                    "type": "project_started",
                    "task_id": "root-project",
                    "project_id": "launch",
                    "project_name": "Launch 🚀",
                    "target_label": "Launch 🚀 › Ship release",
                    "text": "Launch 🚀 › Ship release · Started",
                },
                {
                    "ts": "2026-08-21T00:00:02Z",
                    "direction": "system",
                    "chat_id": project_chat,
                    "type": "task_summary",
                    "task_id": "root-project",
                    "text": "Detailed Project summary",
                    "tool_calls": 3,
                    "rounds": 4,
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )

    endpoint = make_chat_history_endpoint(tmp_path)

    def _messages(chat_id):
        return json.loads(
            asyncio.run(
                endpoint(SimpleNamespace(query_params={"chat_id": str(chat_id)}))
            ).body
        )["messages"]

    main = _messages(1)
    assert [row["system_type"] for row in main if row.get("system_type")] == [
        "project_started"
    ]
    started = next(row for row in main if row["system_type"] == "project_started")
    assert started["role"] == "system"
    assert started["task_id"] == "root-project"
    assert started["project_id"] == "launch"
    assert started["project_name"] == "Launch 🚀"
    assert started["target_label"] == "Launch 🚀 › Ship release"
    assert "status" not in started  # the started row carries no outcome yet

    project_rows = _messages(project_chat)
    assert all(
        row.get("system_type") != "project_started" for row in project_rows
    )
    assert any(row.get("system_type") == "task_summary" for row in project_rows)

    # Replay-safe: a second read of the same durable stream is identical.
    assert _messages(1) == main


def test_chat_history_replays_the_live_subtree_ceiling_for_a_running_root(tmp_path, monkeypatch):
    """#469: a root still running replays the SAME non-final subtree ceiling its
    heartbeat pushes live (one cost owner, `live_root_cost_projection`), stamped
    on its latest in-window progress row; a child never carries it and a root
    whose ledger has no attributable rows stays absent — unknown is never zero
    and never final."""
    from ouroboros import usage_accounting

    seen_roots = []

    def _breakdown(_drive, *, root_task_id="", allow_stale=False, custody_root=None, include_custody=False):
        # The live-root projection's one read: stale-allowed, with custody coverage.
        assert allow_stale is True and include_custody is True
        seen_roots.append(root_task_id)
        if root_task_id == "root-empty":
            return {"attempt_counts": {"metadata_only": 1}, "subscription_sessions": 0}
        return {
            "accounted_usd": 3.5, "reserved_usd": 0.25, "unresolved_upper_bound_usd": 0.5,
            "unknown_unmetered": 1, "non_final_rows": 2, "integrity_degraded": False,
            "attempt_counts": {"resolved": 4}, "subscription_sessions": 0,
        }

    monkeypatch.setattr(usage_accounting, "usage_breakdown", _breakdown)
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "chat.jsonl").write_text("", encoding="utf-8")
    rows = [
        {"ts": "2026-09-06T00:00:01Z", "content": "root working", "task_id": "root-live"},
        {"ts": "2026-09-06T00:00:02Z", "content": "root still working", "task_id": "root-live"},
        {"ts": "2026-09-06T00:00:03Z", "content": "child working", "task_id": "child-live",
         "delegation_role": "subagent", "parent_task_id": "root-live", "root_task_id": "root-live",
         "subagent_task_id": "child-live", "subagent_event": "running"},
        {"ts": "2026-09-06T00:00:04Z", "content": "quiet root", "task_id": "root-empty"},
        {"ts": "2026-09-06T00:00:05Z", "content": "done root", "task_id": "root-done"},
    ]
    (logs / "progress.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )
    results = tmp_path / "task_results"
    results.mkdir()
    for task_id, status, extra in (
        ("root-live", "running", {}),
        ("child-live", "running", {"delegation_role": "subagent", "parent_task_id": "root-live",
                                   "root_task_id": "root-live"}),
        ("root-empty", "running", {}),
        ("root-done", "completed", {"accounted_upper_bound_usd": 0.42, "cost_final": True}),
    ):
        seed_result(tmp_path, task_id, {
            "_schema_version": 1, "task_id": task_id, "status": status, "metadata": {}, **extra,
        })

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "50"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    live_rows = [m for m in payload if m.get("task_id") == "root-live"]
    assert len(live_rows) == 2
    first, latest = sorted(live_rows, key=lambda m: m["ts"])
    assert "accounted_upper_bound_usd_with_children" not in first
    # honest_accounted_amount: the projection's accounted upper bound (which
    # already folds settled + reserved + unresolved), never re-summed here.
    assert latest["accounted_upper_bound_usd_with_children"] == 3.5
    assert latest["cost_final"] is False
    assert latest["cost_with_children_partial"] is True
    assert latest["cost_accounting_status"] == "available"
    assert (latest["reserved_usd"], latest["unresolved_upper_bound_usd"]) == (0.25, 0.5)
    assert "task_terminal_status" not in latest  # still running, never finalized by replay
    child = next(m for m in payload if m.get("task_id") == "child-live")
    assert "accounted_upper_bound_usd_with_children" not in child
    empty = next(m for m in payload if m.get("task_id") == "root-empty")
    assert "accounted_upper_bound_usd_with_children" not in empty
    assert "cost_final" not in empty
    done = next(m for m in payload if m.get("task_id") == "root-done")
    assert done["task_terminal_status"] == "completed"
    assert done["accounted_upper_bound_usd"] == 0.42 and done["cost_final"] is True
    # Only ROOT lineage reaches the ledger; the finished root is served by its
    # durable terminal truth, not by a live read.
    assert sorted(seen_roots) == ["root-empty", "root-live"]


def test_user_annotation_projects_the_host_cause_sentence():
    """Q3=A: the owner-facing sentence for a refused routing act replays with the
    owner message; the reason code stays a model artefact off the live frame."""
    from ouroboros.gateway.history import _user_annotation

    projected = _user_annotation("user", "cm-1", {"cm-1": {
        "action": "promote_chat_to_task", "status": "needs_manual_target",
        "reason": "workspace_unusable", "cause": "Not started: the working folder can't be used",
        "detail": "explicit workspace_root is unusable: …",
    }})

    assert projected["cause"] == "Not started: the working folder can't be used"
    assert projected["status"] == "needs_manual_target"
    assert "reason" not in projected


def test_chat_history_replays_an_admission_notice_without_terminal_truth(tmp_path):
    """A host-issued promote that was refused leaves a `task_not_started` System
    row in the owner's chat AND a failed task result for the never-started id. On
    replay the row comes back in Main as a plain typed system row: no
    `task_terminal_status`, no `outcome_final` — a keyed typed row is neither a
    terminal fact nor a plain untyped final, so the client neither mints nor
    finishes a card for it (03-web-ui «admission-notice row»)."""
    from ouroboros.task_results import STATUS_FAILED, write_task_result

    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "chat.jsonl").write_text(
        json.dumps({
            "ts": "2026-09-16T01:00:00Z",
            "direction": "system",
            "type": "task_not_started",
            "task_id": "never-started",
            "chat_id": 1,
            "text": "Аудит · Not started: the working folder can't be used",
        }) + "\n",
        encoding="utf-8",
    )
    (logs / "progress.jsonl").write_text("", encoding="utf-8")
    write_task_result(
        tmp_path, "never-started", STATUS_FAILED, reason_code="workspace_unusable",
        result="Promotion was not scheduled: workspace_unusable. explicit workspace_root is unusable.",
        description="Аудит", chat_id=1,
    )

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "10"})))
    payload = json.loads(response.body.decode("utf-8"))["messages"]

    rec = next(item for item in payload if item.get("task_id") == "never-started")
    assert rec.get("system_type") == "task_not_started"
    assert rec["text"] == "Аудит · Not started: the working folder can't be used"
    assert "task_terminal_status" not in rec
    assert "outcome_final" not in rec


def test_history_preserves_relay_sender_target_summary_quotes_and_row_identity(tmp_path):
    """The deck receives every saved relay field, including unknown senders and the stamped receiver, unchanged."""
    from ouroboros import dialogue_store as ds
    from ouroboros.chat_references import projection_fields
    relay = {'relay_id': 'deck-note', 'summary': 'Check both browser engines',
             'sender': {'name': 'Verification', 'chat_id': 42, 'task_id': 'sender-task'},
             'target': {'task_id': 'receiver-task', 'title': 'Compare both engines'},
             'quotes': [{'text': 'Keep my words available', 'source': {'chat_id': 1, 'label': 'Main'}},
                        {'text': '', 'attachments': [{'name': 'instructions.txt'}], 'source': {'chat_id': 1}}]}
    row = {'chat_id': 1, 'ts': '2026-10-22T11:00:00Z', 'direction': 'out',
           'type': 'relay_entry', 'text': 'Full note as written', 'relay': relay}
    ds.append(tmp_path, 'chat', row, feed=True)
    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={'limit': '10'})))
    note = next(item for item in json.loads(response.body)['messages'] if item.get('relay'))
    assert note['relay'] == relay
    assert note['row_address'] == projection_fields(row)['row_address']
    assert note['text'] == row['text']
