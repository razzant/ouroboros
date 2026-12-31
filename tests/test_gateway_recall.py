"""``GET /api/recall``: the neighbour door over the conversation (``ouroboros/gateway/recall.py``).

The door projects the words reader (``dialogue_recall.search``) outward and reopens one row through the shared row
resolver: dialogue rows of the rooms a person reads (Main, Projects, places) and nothing else, each a closed ``RecallRow``; every printed reader is
the door's own; no model turn; one content-free event per admitted call. Who may call (the raw loopback peer) is
pinned in ``tests/test_browser_boundary.py``.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import urllib.parse

import pytest

from ouroboros import dialogue_recall, dialogue_store as ds
from ouroboros.gateway import recall
from ouroboros.gateway.history_contracts import RecallRowResponse, RecallSearchResponse
from ouroboros.gateway.schema import validate_ingress
from tests._bindings import break_bindings, load_bindings, save_bindings
from tests._dialogue import healthy_main_fixture  # noqa: F401 -- the "healthy_main" fixture

REPO = pathlib.Path(__file__).resolve().parents[1]
MARKERS = ("SECRETVALUEMARK", "SECRETLABELMARK", "SECRETQUESTIONMARK", "ATTACHMARK", "NOTEMARK", "SETTINGSMARK",
           "SEALPAGEMARK", "A2AMARK", "TRANSPORTRAWMARK")


def _say(root, ts, text, *, direction="in", chat_id=1, **extra):
    ds.append(root, "chat", {"ts": ts, "direction": direction, "chat_id": chat_id, "text": text, **extra})


def _ok(root, *items):
    status, body, mode = recall.answer(root, list(items))
    assert status == 200, body
    shape = RecallRowResponse if mode == "row" else RecallSearchResponse
    assert not validate_ingress(body, shape), validate_ingress(body, shape)
    return body


def _search(root, *words, **options):
    return _ok(root, *[("words", word) for word in words], *[(key, str(value)) for key, value in options.items()])


def _refused(root, *items):
    status, body, _mode = recall.answer(root, list(items))
    assert status != 200 and set(body) == {"error", "code"}, body
    return status, body


def _run(reader):
    """Run a printed reader as a caller would: its path through ``answer``, and its CLI form through the parser."""
    from ouroboros import cli

    parsed = urllib.parse.urlsplit(reader["path"])
    assert parsed.path == "/api/recall" and not parsed.scheme and not parsed.netloc
    args = cli.build_parser().parse_args(reader["cli"])
    assert args.func is cli._recall_command
    return urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)


def test_search_reads_every_admitted_room_in_the_callers_order_never_a2a(tmp_path):
    _say(tmp_path, "2026-11-01T10:00:00Z", "the archive decision, first said")
    _say(tmp_path, "2026-11-02T10:00:00Z", "archive decision restated in a project", chat_id=7)
    _say(tmp_path, "2026-11-03T10:00:00Z", "archive decision A2AMARK", chat_id=-3)
    newest = _search(tmp_path, "archive decision")
    oldest = _search(tmp_path, "archive decision", order="oldest")
    assert newest["total"] == 2 and newest["observed"] == 2 and newest["gaps"] == []
    assert [row["room_id"] for row in newest["rows"]] == ["7", "1"]
    assert [row["address"] for row in oldest["rows"]] == [row["address"] for row in reversed(newest["rows"])]
    assert "A2AMARK" not in json.dumps(newest)
    one_room = _search(tmp_path, "archive decision", room_id=7)
    assert [row["room_id"] for row in one_room["rows"]] == ["7"]
    first = oldest["rows"][0]
    assert first["address"].startswith("row:1@2026-11-01T10:00:00Z#") and len(first["address"].rsplit("#")[1]) == 64
    assert first["matched"] == ["text"] and first["fields"] == [
        {"name": "text", "speaker": "User", "text": "the archive decision, first said"}]


def test_a_row_reopens_whole_through_the_reader_its_search_line_printed(tmp_path, monkeypatch):
    long_text = "archive decision " + "padding words " * 40 + "the very end"
    _say(tmp_path, "2026-11-01T10:00:00Z", long_text)
    hit = _search(tmp_path, "archive")["rows"][0]
    assert hit["fields"][0]["text"].endswith(f"[{len(long_text)} chars in full]")
    assert _run(hit["reopen"]) == [("row", hit["address"])] and hit["reopen"]["cli"] == ["recall", "--row", hit["address"]]
    probes, read = [], ds.rows_by_identity
    monkeypatch.setattr(ds, "rows_by_identity", lambda root, chat, ts, **kwargs:
                        probes.append((chat, ts)) or read(root, chat, ts, **kwargs))
    reopened = _ok(tmp_path, *_run(hit["reopen"]))["row"]
    assert probes == [(1, "2026-11-01T10:00:00Z"), (None, "2026-11-01T10:00:00Z")]
    assert reopened["fields"] == [{"name": "text", "speaker": "User", "text": long_text}]
    assert reopened["address"] == hit["address"] and reopened["reopen"] == hit["reopen"]
    short = hit["address"][: hit["address"].index("#") + 13]  # the 12-hex form a mind's line prints
    assert _ok(tmp_path, ("row", short))["row"]["address"] == hit["address"]


@pytest.mark.parametrize("stamp", [0, 0.0, -0.0, False], ids=["integer", "float", "negative-zero", "flag"])
def test_an_imported_falsy_stamp_reopens_from_its_printed_address(tmp_path, stamp, healthy_main):
    from tests import _dialogue

    target = {"ts": stamp, "chat_id": 1, "direction": "in", "text": "Imported juniper seed"}
    _dialogue.seed(tmp_path, live={"chat": [
        {**target, "ts": "", "text": "An empty stamp in the same room"},
        {**target, "ts": str(stamp), "text": "An explicit scalar string in the same room"},
        target,
    ]})
    _dialogue.import_all(tmp_path)
    hit, = _search(tmp_path, "juniper seed", room_id=1)["rows"]
    assert hit["address"].startswith("row:1@#")
    reopened = _ok(tmp_path, *_run(hit["reopen"]))["row"]
    assert reopened["address"] == hit["address"] and reopened["fields"][0]["text"] == target["text"]


def test_an_unadmitted_row_is_not_found_even_by_its_known_address(tmp_path):
    _say(tmp_path, "2026-11-01T10:00:00Z", "archive A2AMARK", chat_id=-3)
    _say(tmp_path, "2026-11-01T10:00:00Z", "archive admitted")
    synthetic = next(entry.row for entry in ds.iter_rows(tmp_path, "chat") if entry.row["chat_id"] == -3)
    admitted = _search(tmp_path, "archive")["rows"][0]["address"]
    assert _ok(tmp_path, ("row", admitted))["row"]["fields"][0]["text"] == "archive admitted"
    from ouroboros.chat_chain import row_address

    address = row_address(synthetic)
    hidden = _refused(tmp_path, ("row", f"row:{address['chat_id']}@{address['ts']}#{address['row_sha256']}"))
    missing = _refused(tmp_path, ("row", "row:1@2026-11-01T10:00:00Z#" + "0" * 64))
    assert hidden == missing == (404, {"error": recall._NOT_FOUND, "code": "recall_row_not_found"})


def test_no_protected_bytes_or_internal_readers_in_search_reopen_or_errors(tmp_path, monkeypatch):
    (tmp_path / "settings.json").write_text(json.dumps({"OPENROUTER_API_KEY": "SETTINGSMARK"}), encoding="utf-8")
    (tmp_path / "memory" / "knowledge").mkdir(parents=True)
    (tmp_path / "memory" / "knowledge" / "plan.md").write_text("archive plan NOTEMARK", encoding="utf-8")
    _say(tmp_path, "2026-11-01T10:00:00Z", "archive plan with a file",
         attachments=[{"name": "a.txt", "content": "ATTACHMARK", "upload_id": "u1"}],
         transport={"provider": "telegram", "raw": {"payload": "TRANSPORTRAWMARK"}})
    ds.append(tmp_path, "chat", {
        "ts": "2026-11-01T11:00:00Z", "type": "quiz_answer", "direction": "system", "chat_id": 1, "task_id": "t1",
        "text": "archive plan secret SECRETVALUEMARK",
        "quiz": {"quiz_id": "q1", "question": "archive plan SECRETQUESTIONMARK", "options": ["archive SECRETLABELMARK"],
                 "answered_index": 0, "comment": "archive SECRETVALUEMARK",
                 "secret_request": {"plugin_name": "telegram", "fields": [{"id": "bot_token", "label": "SECRETLABELMARK"}]}}})
    monkeypatch.setattr(dialogue_recall, "_seals", lambda root, wanted: ({key: "SEALPAGEMARK" for key in wanted}, ""))
    from ouroboros.memory import Memory

    mind = dialogue_recall.words_history(Memory(drive_root=tmp_path), dialogue_recall.parse(["archive plan"]),
                                         room=None, filters={})
    assert "SEALPAGEMARK" in mind and "memory_read(" in mind  # the mind's line names its seal and its own reader
    found = _search(tmp_path, "archive plan")
    assert found["total"] == 1 and found["rows"][0]["fields"][0]["text"] == "archive plan with a file"
    receipt = _search(tmp_path, "secret request")["rows"]
    assert [field["name"] for field in receipt[0]["fields"]] == ["receipt"]
    answers = [found, receipt, _ok(tmp_path, ("row", found["rows"][0]["address"])),
               _ok(tmp_path, ("row", receipt[0]["address"]))]
    stale = _refused(tmp_path, ("words", "archive"), ("snapshot", "f" * 64))
    assert stale[0] == 409
    answers += [stale, _refused(tmp_path, ("row", "bogus")), _refused(tmp_path, ("row", "row:1@x#" + "a" * 12)),
                _refused(tmp_path, ("words", "archive"), ("room_id", "Main")), _refused(tmp_path, ("note", "plan"))]
    text = json.dumps(answers, ensure_ascii=False)
    assert not [marker for marker in MARKERS if marker in text]
    assert not [word for word in ("memory_read", "node_id", "knowledge_read", "sealed", "chat_history") if word in text]


def test_every_printed_reader_is_the_doors_own_and_continues_the_same_capture(tmp_path):
    for minute in range(5):
        _say(tmp_path, f"2026-11-01T10:0{minute}:00Z", f"archive note {minute} with a #hash and «кавычки»")
    first = _search(tmp_path, "archive", "«кавычки»", count=2, order="oldest")
    assert first["more"] == 3 and first["snapshot"]
    following = _run(first["next"])
    assert ("words", "archive") in following and ("words", "«кавычки»") in following
    assert dict(following)["snapshot"] == first["snapshot"] and dict(following)["offset"] == "2"
    second = _ok(tmp_path, *following)
    assert [row["ts"] for row in second["rows"]] == ["2026-11-01T10:02:00Z", "2026-11-01T10:03:00Z"]
    _say(tmp_path, "2026-11-01T10:09:00Z", "archive later")
    assert _refused(tmp_path, *following) == (409, {"code": "recall_snapshot_changed", "error": (
        "the conversation or the query changed since this snapshot; no mixed page was returned: "
        "start again without snapshot and offset")})


@pytest.mark.parametrize("items, said", [
    ([], "give words"), ([("words", "a"), ("row", "row:1@x#" + "a" * 12)], "give words"),
    ([("row", "row:1@x#" + "a" * 12), ("count", "3")], "one row address alone"),
    ([("words", "a"), ("voice", "mine")], "voice is owner"), ([("words", "a"), ("order", "best")], "order is newest"),
    ([("words", "a"), ("count", "500")], "count is a whole number from 1 to 100"),
    ([("words", "a"), ("count", "1"), ("count", "2")], "given twice: count"),
    ([("words", '"open')], "not closed"), ([("words", "a"), ("date_from", "yesterday")], "ISO-8601"),
])
def test_unusable_requests_are_typed_400_and_read_nothing(tmp_path, items, said):
    status, body = _refused(tmp_path, *items)
    assert status == 400 and body["code"] == "recall_bad_request" and said in body["error"]


def _events(root):
    path = root / "logs" / "supervisor.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    return [row for row in rows if row.get("type") == "dialogue_recall"]


def _call(root, query: str):
    import asyncio
    from types import SimpleNamespace

    from starlette.datastructures import QueryParams
    from ouroboros.server_auth import RECALL_PEER

    request = SimpleNamespace(scope={RECALL_PEER: True}, query_params=QueryParams(query))
    return asyncio.run(recall.make_recall_endpoint(root)(request))


def test_each_admitted_call_is_counted_once_without_content_and_a_failed_count_never_fails_it(tmp_path, monkeypatch):
    _say(tmp_path, "2026-11-01T10:00:00Z", "archive words")
    address = _search(tmp_path, "archive")["rows"][0]["address"]
    assert _events(tmp_path) == []  # ``answer`` alone counts nothing: the endpoint counts
    statuses = [_call(tmp_path, query).status_code for query in (
        "words=archive", "row=" + urllib.parse.quote(address), "words=archive&row=x", "row=" + "x" * 3)]
    assert statuses == [200, 200, 400, 400]
    events = _events(tmp_path)
    assert [(event["mode"], event["outcome"]) for event in events] == [
        ("search", "ok"), ("row", "ok"), ("invalid", "recall_bad_request"), ("row", "recall_bad_request")]
    assert all(set(event) == {"ts", "type", "mode", "outcome"} for event in events)
    assert "archive" not in json.dumps(events) and address not in json.dumps(events)
    import ouroboros.utils

    def broken(*_args, **_kwargs):
        raise OSError("log volume gone")

    monkeypatch.setattr(ouroboros.utils, "append_jsonl", broken)
    response = _call(tmp_path, "words=archive")
    assert response.status_code == 200 and json.loads(response.body)["total"] == 1
    assert response.headers["cache-control"] == "no-store"


def test_recall_search_and_reopen_keep_posix_name_bytes(tmp_path):
    texts = ("archive café-\udcff.txt", r"archive café-\udcff.txt")
    for text in texts:
        _say(tmp_path, "2026-11-01T10:00:00Z", text)
    response = _call(tmp_path, "words=archive")
    assert response.status_code == 200
    wire = response.body.decode("utf-8")
    assert r"-\udcff.txt" in wire and r"-\\udcff.txt" in wire and "café" in wire
    rows = json.loads(wire)["rows"]
    assert sorted(row["fields"][0]["text"] for row in rows) == sorted(texts)
    assert len({row["address"] for row in rows}) == 2
    for row in rows:
        reopened = _call(tmp_path, urllib.parse.urlsplit(row["reopen"]["path"]).query)
        assert reopened.status_code == 200
        result = json.loads(reopened.body.decode("utf-8"))["row"]
        assert result["address"] == row["address"] and result["fields"] == row["fields"]
    assert [(event["mode"], event["outcome"]) for event in _events(tmp_path)] == [
        ("search", "ok"), ("row", "ok"), ("row", "ok")]


def test_recall_serialization_failure_is_counted_once_without_content(tmp_path, monkeypatch):
    search = recall.search
    monkeypatch.setattr(recall, "search", lambda *args: {**search(*args), "notes": ["unencodable \ud800"]})
    with pytest.raises(UnicodeEncodeError):
        _call(tmp_path, "words=archive")
    event, = _events(tmp_path)
    assert {key: value for key, value in event.items() if key != "ts"} == {
        "type": "dialogue_recall", "mode": "search", "outcome": "serialization_failed"}
    assert event["ts"]


def test_a_request_without_the_raw_peer_admission_is_closed_before_any_read(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from ouroboros.server_auth import RECALL_CLOSED

    def touched(*_args, **_kwargs):
        raise AssertionError("the door read before admission")

    monkeypatch.setattr(recall, "answer", touched)
    monkeypatch.setattr(recall, "_count", touched)
    for scope in ({}, {"ouroboros.recall_peer": False}, {"ouroboros.recall_peer": "yes"}):
        request = SimpleNamespace(scope=scope, query_params=None)
        response = asyncio.run(recall.make_recall_endpoint(tmp_path)(request))
        assert response.status_code == 403 and json.loads(response.body) == RECALL_CLOSED
    assert not (tmp_path / "logs").exists()


_NO_TURN = r"""
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
from ouroboros import dialogue_store as ds
ds.append(root, "chat", {"ts": "2026-11-01T10:00:00Z", "direction": "in", "chat_id": 1, "text": "archive decision"})
rows = len(list(ds.iter_rows(root, "chat")))
from ouroboros.gateway import recall
status, body, _ = recall.answer(root, [("words", "archive")])
again, _, _ = recall.answer(root, [("row", body["rows"][0]["address"])])
print(json.dumps({"statuses": [status, again], "rows": [rows, len(list(ds.iter_rows(root, "chat")))],
                  "modules": sorted(m for m in sys.modules if m.startswith(("supervisor", "ouroboros.loop",
                                    "ouroboros.llm", "ouroboros.tools", "ouroboros.agent", "ouroboros.owner_continue")))}))
"""


def test_the_door_starts_no_model_turn_dispatches_nothing_and_writes_no_row(tmp_path, healthy_main):
    """In a fresh interpreter a search and a reopen import no turn, model, tool, queue or supervisor module (code
    that is not loaded cannot run) and append no dialogue row."""
    env = {**os.environ, "OUROBOROS_DATA_DIR": str(tmp_path), "HOME": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": str(REPO)}
    done = subprocess.run([sys.executable, "-c", _NO_TURN, str(tmp_path)], env=env, cwd=REPO, capture_output=True,
                          text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    facts = json.loads(done.stdout.strip().splitlines()[-1])
    assert facts == {"statuses": [200, 200], "rows": [1, 1], "modules": []}


def _answered_card(root, ts="2026-11-01T12:00:00Z"):
    ds.append(root, "chat", {
        "ts": ts, "type": "quiz_answer", "direction": "system", "chat_id": 1, "task_id": "asker-1",
        "text": "[answer q] chose (2) Archive now",
        "quiz": {"quiz_id": "q-card", "question": "When do we archive?", "options": ["Later", "Archive now"],
                 "answered_index": 1, "comment": "archive it now"}})


def test_a_place_room_is_named_by_the_rows_own_facts(tmp_path):
    """A conversation in which only I have written has no inbound row to name it: the row served names its room itself."""
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_runner import presence_chat_id
    from tests.test_place_owner_author import _place_row

    row = {**_place_row("p1"), "direction": "out", "task_id": "t1", "text": "The invoice is sent.",
           "chat_id": presence_chat_id(conversation_key("chat", "qa", "design"))}
    ds.append(tmp_path, "chat", row)
    [found] = _search(tmp_path, "invoice")["rows"]
    assert found["room_id"] == str(row["chat_id"]) and found["room"].endswith(f"[chat_id={row['chat_id']}]")
    assert "Unknown room" not in found["room"]


def test_outward_field_speakers_name_the_owner_never_my_human(tmp_path):
    _answered_card(tmp_path)
    from ouroboros.memory import Memory

    mind = dialogue_recall.words_history(Memory(drive_root=tmp_path), dialogue_recall.parse(["archive it now"]),
                                         room=None, filters={})
    assert "comment (my human): archive it now" in mind  # the mind's own reader speaks in the first person
    row = _search(tmp_path, "archive it now")["rows"][0]
    reopened = _ok(tmp_path, ("row", row["address"]))["row"]
    for view in (row, reopened):
        speakers = {field["name"]: field["speaker"] for field in view["fields"]}
        assert speakers == {"question": "task asker-1", "option 1": "task asker-1", "option 2": "task asker-1",
                            "press": "owner", "comment": "owner"}
    assert "my human" not in json.dumps([row, reopened])


def test_no_runnable_next_while_the_capture_is_unstable_and_dash_values_round_trip(tmp_path, monkeypatch):
    from ouroboros import cli

    for minute in range(3):
        _say(tmp_path, f"2026-11-01T10:0{minute}:00Z", f"-rf flag {minute}")
    stable = _search(tmp_path, "-rf", count=1, room_id=1)
    assert "--words=-rf" in stable["next"]["cli"] and stable["notes"] == []
    assert cli.build_parser().parse_args(stable["next"]["cli"]).words == ["-rf"]
    with pytest.raises(SystemExit):  # the plain two-argument form would be read as an option
        cli.build_parser().parse_args(["recall", "--words", "-rf"])
    capture = dialogue_recall.search

    def unstable(*args, **kwargs):
        return {**capture(*args, **kwargs), "snapshot": None}  # the reader's answer when the capture is unstable

    monkeypatch.setattr(dialogue_recall, "search", unstable)
    shaky = _search(tmp_path, "-rf", count=1)
    assert shaky["next"] is None and shaky["snapshot"] is None and shaky["more"] == 2 and shaky["observed"] == 3
    assert shaky["notes"] == [recall.UNSTABLE_READ]
    assert recall.UNSTABLE_READ == "The conversation changed during this read. Start again without snapshot or offset."


@pytest.mark.parametrize("items", [
    [("words", "a"), ("count", "9" * 5000)], [("words", "a"), ("offset", "1" * 25)],
    [("words", "a"), ("room_id", str(2**70))], [("words", "a"), ("room_id", str(-2**63 - 1))],
    [("row", f"row:{2**70}@2026-11-01T10:00:00Z#" + "a" * 12)],
])
def test_every_bad_number_is_a_typed_400_never_an_escaping_exception(tmp_path, items):
    _say(tmp_path, "2026-11-01T10:00:00Z", "a")
    status, body = _refused(tmp_path, *items)
    assert status == 400 and body["code"] == "recall_bad_request"


def test_the_largest_room_id_the_store_holds_is_still_a_search(tmp_path):
    assert _search(tmp_path, "a", room_id=2**63 - 1)["total"] == 0


@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "postings"])
def test_a_row_from_before_the_lineage_epoch_reopens_with_the_author_its_search_names(tmp_path, indexed):
    from ouroboros import dialogue_word_index as dwi
    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.registry import ToolContext

    ts = "2026-10-01T00:00:02+00:00"
    memo = "Archive the original memo."
    _say(tmp_path, ts, memo, direction="out", task_id="kid00001")
    _say(tmp_path, ts, "Archive the appendix.")
    _say(tmp_path, ts, "Archive the index.")
    _memory_read(ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root0001", current_chat_id=1),
                 rows=True)  # activates: the lineage epoch stands after these rows
    _say(tmp_path, ts, memo, direction="out", task_id="kid00001")  # identical physical copy across the epoch
    if indexed:
        if not dwi.fts5_available():
            pytest.skip("SQLite has no FTS5")
        assert dwi.run(tmp_path, lambda: False)["state"] == "done"
    for order, rest in (("newest", ["Archive the index.", "Archive the appendix."]),
                        ("oldest", ["Archive the appendix.", "Archive the index."])):
        result = _search(tmp_path, "archive", order=order)
        assert result["total"] == 3
        assert [row["fields"][0]["text"] for row in result["rows"]] == [memo, *rest]
        found = result["rows"][0]
        reopened = _ok(tmp_path, *_run(found["reopen"]))["row"]
        assert found["speaker"] == "outgoing, author not recorded"
        assert reopened["speaker"] == found["speaker"] and reopened["fields"] == found["fields"]
    from ouroboros.memory import Memory

    _say(tmp_path, ts, "Archive my own memo.", direction="out", task_id="root0001")  # the same time, written after the epoch
    for page in (Memory(tmp_path).chat_history(count=2), Memory(tmp_path).chat_history(count=2, search="memo.")):
        heads = [line for line in page.splitlines() if line.startswith("row:1@")]
        assert [head.rpartition(" · ")[2] for head in heads] == ["outgoing, author not recorded", "Ouroboros (task root0001)"], page


def test_unreadable_owner_accounts_are_noted_on_search_and_reopen(tmp_path, monkeypatch):
    _say(tmp_path, "2026-11-01T10:00:00Z", "archive words")
    address = _search(tmp_path, "archive")["rows"][0]["address"]
    assert _search(tmp_path, "archive")["notes"] == [] and _ok(tmp_path, ("row", address))["notes"] == []
    import ouroboros.places

    def broken(_root):
        raise OSError("places registry unreadable")

    monkeypatch.setattr(ouroboros.places, "place_owner_accounts", broken)
    unread = "owner accounts unreadable: no place row is labelled as the owner's"
    assert _search(tmp_path, "archive")["notes"] == [unread] and _ok(tmp_path, ("row", address))["notes"] == [unread]


def test_the_door_serves_the_rooms_not_hidden_work_and_the_mind_still_reads_everything(tmp_path):
    """The world of ``tests/test_chat_history_source_recovery.py``: Main, a Project's own row, a Main task bound to
    the Project, hidden work (chat 0) alone and bound, and synthetic A2A. The door answers what a room shows."""
    from ouroboros.memory import Memory
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(tmp_path, "room", name="Room")
    bind_task_to_project(tmp_path, "bound", project["id"], origin={"absent": "system"})
    bind_task_to_project(tmp_path, "hidden-bound", project["id"], origin={"absent": "system"})
    for minute, (text, chat, task) in enumerate([
            ("archive main", 1, ""), ("archive direct", project["chat_id"], ""), ("archive bound", 1, "bound"),
            ("archive hidden", 0, "hidden"), ("archive hidden bound", 0, "hidden-bound"), ("archive a2a", -100, "")]):
        _say(tmp_path, f"2026-11-01T10:0{minute}:00Z", text, chat_id=chat, direction="out",
             **({"task_id": task} if task else {}))
    found = _search(tmp_path, "archive", order="oldest")
    texts = [row["fields"][0]["text"] for row in found["rows"]]
    assert texts == ["archive main", "archive direct", "archive bound", "archive hidden bound"]
    assert found["total"] == 4 and found["observed"] == 4
    by_text = {row["fields"][0]["text"]: row for row in found["rows"]}
    assert by_text["archive bound"]["rooms"] == [str(project["chat_id"])]  # it shows in the Project now
    assert by_text["archive hidden bound"]["room_id"] == str(project["chat_id"])
    assert all("0" not in row["rooms"] for row in found["rows"])
    for row in found["rows"]:
        assert _ok(tmp_path, *_run(row["reopen"]))["row"]["address"] == row["address"]
    hidden = next(entry.row for entry in ds.iter_rows(tmp_path, "chat") if entry.row["text"] == "archive hidden")
    from ouroboros.chat_chain import row_address

    address = row_address(hidden)
    full = f"row:{address['chat_id']}@{address['ts']}#{address['row_sha256']}"
    assert _refused(tmp_path, ("row", full)) == _refused(tmp_path, ("row", "row:0@2026-11-01T10:03:00Z#" + "0" * 64))
    mind = dialogue_recall.words_history(Memory(drive_root=tmp_path), dialogue_recall.parse(["archive hidden"]),
                                         room=None, filters={})
    assert "archive hidden" in mind and "total=2" in mind  # the mind's own reader keeps every row


def test_voice_owner_at_the_door_finds_a_card_the_owner_answered_by_its_question(tmp_path):
    _answered_card(tmp_path)
    _say(tmp_path, "2026-11-01T12:01:00Z", "When do we archive? asked by Ouroboros", direction="out")
    owner = _search(tmp_path, "when do we archive", voice="owner")
    assert [row["matched"] for row in owner["rows"]] == [["question"]]
    assert _search(tmp_path, "when do we archive")["total"] == 2


def test_a_malformed_snapshot_is_a_typed_400_and_an_unstable_one_a_409_with_its_sentence(tmp_path, monkeypatch):
    for minute in range(3):
        _say(tmp_path, f"2026-11-01T10:0{minute}:00Z", f"archive {minute}")
    first = _search(tmp_path, "archive", count=1)
    token = first["snapshot"]
    for bad in ("nothex", token + ":x", token + ":5", token[:-1], "   "):  # a suffix or spaces are never a snapshot
        assert _refused(tmp_path, ("words", "archive"), ("snapshot", bad)) == (400, {
            "code": "recall_bad_snapshot",
            "error": "Invalid snapshot. Use the snapshot from a search response or start again without it."})
    assert _ok(tmp_path, ("words", "archive"), ("snapshot", token), ("offset", "1"))["rows"]
    revisions = iter([1, 2])
    monkeypatch.setattr(dialogue_recall, "_text_revision", lambda _root: next(revisions, 2))
    assert _refused(tmp_path, ("words", "archive"), ("snapshot", token), ("offset", "1")) == (409, {
        "code": "recall_snapshot_changed", "error": recall.UNSTABLE_READ})


def test_the_door_never_shows_the_time_or_address_of_a_row_it_does_not_serve(tmp_path, monkeypatch):
    from ouroboros import dialogue_word_index as dwi

    _say(tmp_path, "2026-11-01T10:00:00Z", "archive visible")
    _say(tmp_path, "2026-11-02T22:22:22Z", "archive hidden", chat_id=0)
    dwi.run(tmp_path, lambda: False)
    for bound in (50_000, 1):  # through the postings, and handed to the scan past the bound
        monkeypatch.setattr(dialogue_recall, "RECHECK_BOUND", bound)
        for order in ("newest", "oldest"):
            found = _search(tmp_path, "archive", order=order)
            assert "22:22:22" not in json.dumps(found) and "archive hidden" not in json.dumps(found)
            assert [row["ts"] for row in found["rows"]] == ["2026-11-01T10:00:00Z"] and found["total"] == 1


def test_a_projects_founding_message_is_found_and_reopened_in_both_its_rooms(tmp_path):
    from tests import _memory_inventory_shared as shared

    rooms = shared.world(tmp_path, activate=False)
    alpha = str(rooms["alpha"])
    found = _search(tmp_path, "inventory work")
    row, = found["rows"]
    assert set(row["rooms"]) == {"1", alpha}
    assert _search(tmp_path, "inventory work", room_id=alpha)["rows"][0]["address"] == row["address"]
    reopened = _ok(tmp_path, *_run(row["reopen"]))
    assert set(reopened["row"]["rooms"]) == {"1", alpha}


def test_legacy_numeric_binding_places_its_verified_opening_but_not_unproved_task_speech(tmp_path):
    from ouroboros import chat_chain
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.projects_registry import create_project

    project = create_project(tmp_path, "legacy-lanterns")
    room = project["chat_id"]
    opening = {"ts": "2026-11-01T09:00:00Z", "chat_id": 1, "direction": "in", "text": "Lantern opening"}
    ds.append(tmp_path, "chat", opening)
    ref, _words = owner_row_source(opening)
    binding = {"task_id": "opening-task", "project_id": project["id"], "project_chat_id": room, "source_ref": ref}
    save_bindings(tmp_path, {"bindings": {"opening-task": binding}})
    _say(tmp_path, "2026-11-01T10:00:00Z", "Lantern in the room", chat_id=room)
    _say(tmp_path, "2026-11-01T11:00:00Z", "A rehearsal narration", direction="out", task_id="opening-task")

    page = _search(tmp_path, "lantern", room_id=room, order="oldest", count=1)
    first, = page["rows"]
    assert page["total"] == 2 and page["snapshot"] and page["next"]
    follow = _ok(tmp_path, *_run(page["next"]))
    assert follow["rows"][0]["fields"][0]["text"] == "Lantern in the room"
    assert _search(tmp_path, "rehearsal narration", room_id=room)["total"] == 1

    save_bindings(tmp_path, {"bindings": {"opening-task": {**binding, "project_chat_id": str(room)}}})
    confirmed = _search(tmp_path, "lantern opening", room_id=room)
    hit, = confirmed["rows"]
    assert hit == first and confirmed["total"] is None and confirmed["next"] is None
    assert _search(tmp_path, "lantern opening")["rows"] == [hit]
    reopened = _ok(tmp_path, *_run(hit["reopen"]))["row"]
    assert reopened["address"] == hit["address"] and set(reopened["rooms"]) == {"1", str(room)}
    whole = list(chat_chain.iter_room_rows(tmp_path, str(room), from_addr=hit["address"], to_addr=hit["address"]))
    assert [row["text"] for _address, row, _pos in whole] == [opening["text"]]
    undecided = _search(tmp_path, "rehearsal narration", room_id=room)
    assert undecided["rows"] == [] and undecided["total"] is undecided["snapshot"] is None
    assert any("rooms_unreadable" in gap for gap in undecided["gaps"])


def _bound_world(root):
    """A Project founded by an owner message whose address names only its room and checksum, and a task bound to it
    that spoke in the hidden partition: both rows are the Project's by the room rule's sources alone."""
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.projects_registry import create_project

    project = create_project(root, "alpha", name="Alpha")
    founding = {"ts": "2026-11-01T09:00:00Z", "direction": "in", "chat_id": 1, "client_message_id": "",
                "text": "archive founding words"}
    ds.append(root, "chat", founding)
    ref = build_owner_message_ref(chat_id=1, client_message_id="", ts="", text=founding["text"])
    save_bindings(root, {"bindings": {
        "bound": {"project_id": project["id"], "project_chat_id": project["chat_id"], "chat_id": project["chat_id"],
                  "source_ref": ref, "source_text": founding["text"]}}})
    _say(root, "2026-11-01T10:00:00Z", "archive bound work", chat_id=0, direction="out", task_id="bound")
    _say(root, "2026-11-01T11:00:00Z", "archive loner reply", direction="out", task_id="loner")  # its room needs lineage
    return project


def _break(root, monkeypatch, source):
    from ouroboros import project_dialogue, projects_registry

    def broken(*_args, **_kwargs):
        raise OSError(f"{source} unreadable")

    if source == "reservations":
        real = projects_registry.list_reserved_projects

        def strict_broken(root, *args, strict=False, **kwargs):
            if strict:
                raise OSError("reservations unreadable")
            return real(root, *args, strict=strict, **kwargs)

        monkeypatch.setattr(projects_registry, "list_reserved_projects", strict_broken)
    elif source == "bindings":
        break_bindings(root)
    elif source == "lineage":
        monkeypatch.setattr(projects_registry, "_read_lineage", lambda *_a, **_kw: None)
    else:
        monkeypatch.setattr(project_dialogue, "physical_origin_refs", broken)


def test_main_project_started_hit_survives_unreadable_reservations(tmp_path, monkeypatch):
    _bound_world(tmp_path)
    _say(tmp_path, "2026-11-01T08:00:00Z", "Archive rehearsal · Started",
         type="project_started", direction="system", task_id="bound")
    ordinary = _search(tmp_path, "archive rehearsal", room_id=1)
    hit, = ordinary["rows"]
    assert _ok(tmp_path, *_run(hit["reopen"]))["row"]["rooms"] == ["1"]

    _break(tmp_path, monkeypatch, "reservations")
    for room in ({"room_id": 1}, {}):
        found = _search(tmp_path, "archive", **room)
        assert hit in found["rows"] and hit["rooms"] == ["1"]
        assert found["total"] is found["snapshot"] is found["next"] is None
        assert any("rooms_unreadable" in gap for gap in found["gaps"])


@pytest.mark.parametrize("source, words", [
    ("reservations", "archive bound"), ("bindings", "archive bound"), ("lineage", "archive loner"),
    ("founding", "archive founding"),
])
def test_every_unreadable_source_of_the_room_rule_is_one_gap_and_an_undecidable_reopen(tmp_path, monkeypatch,
                                                                                         source, words):
    project = _bound_world(tmp_path)
    readable = _search(tmp_path, words)
    row, = readable["rows"]
    assert readable["total"] == 1 and (source == "lineage") is (str(project["chat_id"]) not in row["rooms"])
    assert _ok(tmp_path, *_run(row["reopen"]))["row"]["address"] == row["address"]
    _break(tmp_path, monkeypatch, source)
    shaky = _search(tmp_path, words)
    assert shaky["total"] is None and sum("rooms_unreadable" in gap for gap in shaky["gaps"]) == 1, shaky
    assert not any("rooms_unreadable" in note for note in shaky["notes"])
    status, body = _refused(tmp_path, *_run(row["reopen"]))
    assert (status, body["code"]) == (503, "recall_source_unreadable")


def test_unscoped_recall_keeps_known_hits_but_cannot_page_a_partial_room_selection(tmp_path, monkeypatch):
    from ouroboros.memory import Memory

    _bound_world(tmp_path)
    _say(tmp_path, "2026-11-01T12:00:00Z", "archive newest ordinary row")
    full = _search(tmp_path, "archive", count=1)
    assert full["total"] == 4 and full["snapshot"] and full["next"]
    page_two, reopen = _run(full["next"]), _run(full["rows"][0]["reopen"])

    with monkeypatch.context() as transient:
        _break(tmp_path, transient, "reservations")
        partial = _search(tmp_path, "archive", count=1)
        # Without reservations the task reply's placement is unknown, but the taskless Main rows stand.
        assert (partial["total"], partial["observed"], partial["more"]) == (None, 2, 1)
        assert partial["rows"] == full["rows"]
        assert sum("rooms_unreadable" in gap for gap in partial["gaps"]) == 1
        assert partial["snapshot"] is None and partial["next"] is None
        assert partial["notes"] == [recall.ROOMS_INCOMPLETE]
        assert _refused(tmp_path, *page_two) == (409, {
            "code": "recall_snapshot_changed", "error": recall.ROOMS_INCOMPLETE})
        status, body = _refused(tmp_path, *reopen)
        assert (status, body["code"]) == (503, "recall_source_unreadable")

        # The mind's unscoped search selects rows by words, not by visible room membership.
        mind = dialogue_recall.words_history(Memory(tmp_path), dialogue_recall.parse(["archive"]),
                                             room=None, count=1, filters={})
        assert "observed=4; total_unknown" in mind and "Continue with offset=1, snapshot=" in mind
        assert "rooms_unreadable" in mind

    again = _search(tmp_path, "archive", count=1)
    assert again == full
    assert _ok(tmp_path, *_run(again["next"]))["rows"][0]["fields"][0]["text"] == "archive loner reply"
    assert _ok(tmp_path, *reopen)["row"]["address"] == full["rows"][0]["address"]


@pytest.mark.parametrize("source", ["reservations", "bindings"])
def test_scoped_main_word_search_keeps_independently_placed_rows(tmp_path, monkeypatch, source):
    from ouroboros.memory import Memory
    from ouroboros.projects_registry import create_project

    chat = create_project(tmp_path, "reserved")["chat_id"]
    for n in range(2):
        _say(tmp_path, f"2026-11-01T12:0{n}:00Z", f"public rehearsal {n}")
    _say(tmp_path, "2026-11-01T12:02:00Z", "public rehearsal by phone", chat_id=chat,
         source="skill:telegram", client_message_id=f"tg:123:{chat}:7")
    ordinary = _search(tmp_path, "public rehearsal", room_id=1, count=1)
    assert ordinary["total"] == 3 and ordinary["next"]
    assert ordinary["rows"][0]["address"].startswith(f"row:{chat}@")
    assert ordinary["rows"][0]["fields"][0]["text"] == "public rehearsal by phone"
    _break(tmp_path, monkeypatch, source)
    partial = _search(tmp_path, "public rehearsal", room_id=1, count=1)
    assert partial["rows"] == ordinary["rows"] and partial["rows"][0]["rooms"] == ["1"]
    assert (partial["total"], partial["observed"], partial["more"]) == (None, 3, 2)
    assert partial["snapshot"] is partial["next"] is None
    assert partial["notes"] == [recall.ROOMS_INCOMPLETE] and len(partial["gaps"]) == 1
    assert _refused(tmp_path, *_run(ordinary["next"])) == (409, {
        "code": "recall_snapshot_changed", "error": recall.ROOMS_INCOMPLETE})
    answer = dialogue_recall.words_history(Memory(tmp_path), dialogue_recall.parse(["public rehearsal"]),
                                           room=1, count=1, filters={})
    assert "observed=3; total_unknown" in answer and "public rehearsal by phone" in answer and "Continue with" not in answer


@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "postings"])
def test_main_stamp_still_uses_readable_bindings_when_reservations_fail(tmp_path, monkeypatch, indexed):
    from ouroboros import dialogue_word_index as index, room_appearances

    room = _bound_world(tmp_path)["chat_id"]
    for n, (task_id, text) in enumerate((("unbound", "chestnut relay unbound"), ("bound", "chestnut relay bound"))):
        ds.append(tmp_path, "chat", {"chat_id": room, "ts": f"2026-11-01T12:0{n}:00Z", "direction": "out",
                                     "task_id": task_id, "logical_room_chat_id": 1, "text": text}, appearances=None)
    _say(tmp_path, "2026-11-01T12:02:00Z", "chestnut relay in its own room", chat_id=room)
    assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
    if indexed:
        if not index.fts5_available():
            pytest.skip("SQLite has no FTS5")
        assert index.run(tmp_path, lambda: False)["state"] == "done"
    main_hit, = _search(tmp_path, "chestnut relay", room_id=1)["rows"]
    assert main_hit["address"].startswith(f"row:{room}@") and main_hit["rooms"] == ["1"]
    assert main_hit["fields"][0]["text"] == "chestnut relay unbound"

    with monkeypatch.context() as partial:
        _break(tmp_path, partial, "reservations")
        for scope, expected in (({"room_id": 1}, ["chestnut relay unbound"]),
                                ({"room_id": room}, ["chestnut relay in its own room"]),
                                ({}, ["chestnut relay in its own room", "chestnut relay unbound"])):
            found = _search(tmp_path, "chestnut relay", **scope)
            assert [row["fields"][0]["text"] for row in found["rows"]] == expected
            assert found["observed"] == len(expected) and found["total"] is found["snapshot"] is found["next"] is None
            assert sum("project reservations" in gap for gap in found["gaps"]) == 1
            if scope == {"room_id": 1}:
                assert found["rows"][0]["address"] == main_hit["address"] and found["rows"][0]["rooms"] == ["1"]
        status, body = _refused(tmp_path, *_run(main_hit["reopen"]))
        assert (status, body["code"]) == (503, "recall_source_unreadable")

    assert _ok(tmp_path, *_run(main_hit["reopen"]))["row"]["address"] == main_hit["address"]


def test_scoped_recall_can_page_when_only_other_room_labels_are_incomplete(tmp_path, monkeypatch):
    _bound_world(tmp_path)
    # Main's own rule can place these rows; resolving the founding row's other room is separate.
    _break(tmp_path, monkeypatch, "founding")
    found = _search(tmp_path, "archive", room_id=1, count=1, order="oldest")
    assert found["observed"] == 2 and found["total"] is None and found["notes"] == []
    assert any("rooms_unreadable" in gap for gap in found["gaps"])
    assert found["rows"][0]["rooms"] == ["1"]
    assert found["snapshot"] and found["next"]
    following = _ok(tmp_path, *_run(found["next"]))
    assert following["rows"][0]["fields"][0]["text"] == "archive loner reply"


def test_the_door_tells_an_import_still_running_from_an_observed_edit(tmp_path, monkeypatch):
    for minute in range(3):
        _say(tmp_path, f"2026-11-01T10:0{minute}:00Z", f"archive {minute}")
    token = _search(tmp_path, "archive", count=1)["snapshot"]
    assert recall.IMPORT_INCOMPLETE == ("History import is incomplete. Start again without snapshot or offset after "
                                        "it completes.")
    real = ds.range_coverage
    monkeypatch.setattr(ds, "range_coverage", lambda *a, **kw: {**real(*a, **kw), "imported": False, "pending": 1})
    importing = _search(tmp_path, "archive", count=1)
    assert importing["snapshot"] is None and importing["notes"] == [recall.IMPORT_INCOMPLETE]
    assert _refused(tmp_path, ("words", "archive"), ("snapshot", token), ("offset", "1")) == (409, {
        "code": "recall_snapshot_changed", "error": recall.IMPORT_INCOMPLETE})
    assert recall.IMPORT_FAILED == ("A history segment could not be imported. Retry without snapshot or offset after "
                                    "the import is repaired.")
    monkeypatch.setattr(ds, "range_coverage",
                        lambda *a, **kw: {**real(*a, **kw), "imported": False, "pending": 0, "mismatch": 1})
    failed = _search(tmp_path, "archive", count=1)
    assert failed["snapshot"] is None and failed["notes"] == [recall.IMPORT_FAILED]
    assert _refused(tmp_path, ("words", "archive"), ("snapshot", token), ("offset", "1")) == (409, {
        "code": "recall_snapshot_changed", "error": recall.IMPORT_FAILED})
    monkeypatch.setattr(ds, "range_coverage", real)
    revisions = iter([1, 2])
    monkeypatch.setattr(dialogue_recall, "_text_revision", lambda _root: next(revisions, 2))
    edited = _search(tmp_path, "archive", count=1)
    assert edited["snapshot"] is None and edited["notes"] == [recall.UNSTABLE_READ]



@pytest.mark.parametrize("damage", ["registry removed beside its witness", "registry malformed", "bindings unreadable"])
def test_a_read_scoped_to_a_room_never_certifies_an_absence_it_could_not_check(tmp_path, damage):
    from ouroboros import room_appearances
    from ouroboros.tools.control_runtime import _chat_history
    from types import SimpleNamespace

    project = _bound_world(tmp_path)
    room_appearances.run(tmp_path, lambda: False)
    alpha = str(project["chat_id"])
    healthy = _search(tmp_path, "archive bound", room_id=alpha)
    assert healthy["total"] == 1 and len(healthy["rows"]) == 1
    registry = tmp_path / "state" / "projects.json"
    assert registry.exists() and registry.with_name("projects.json.committed").exists()
    if damage == "registry removed beside its witness":
        registry.unlink()
    elif damage == "registry malformed":
        registry.write_text("{not json", encoding="utf-8")
    else:
        break_bindings(tmp_path)
    door = _search(tmp_path, "archive bound", room_id=alpha)  # typed: never an escaping exception
    assert door["total"] is None and door["rows"] == [] and sum("rooms_unreadable" in gap for gap in door["gaps"]) == 1
    assert door["observed"] == 0 and door["snapshot"] is None and door["next"] is None
    mind = str(_chat_history(SimpleNamespace(drive_root=tmp_path, task_metadata={}, pending_events=[], task_id="t"),
                             words=["archive bound"], room_id=alpha))
    assert "observed=0; total_unknown" in mind and "rooms_unreadable" in mind and "total=0" not in mind
    if damage == "bindings unreadable":
        assert any(gap.startswith("rooms_unreadable (StoreMigrating)") for gap in door["gaps"])
        assert "rooms_unreadable (StoreMigrating)" in mind



def test_one_strict_registry_read_however_many_bound_tasks_the_hits_hold(tmp_path):
    from unittest.mock import patch

    from ouroboros import project_admission
    from ouroboros.projects_registry import create_project

    project = create_project(tmp_path, "alpha", name="Alpha")
    reads = {}
    for many in (2, 8):
        bindings = {f"task{n}": {"project_id": project["id"], "project_chat_id": project["chat_id"],
                                 "chat_id": project["chat_id"]} for n in range(many)}
        save_bindings(tmp_path, {"bindings": bindings})
        for n in range(many):
            _say(tmp_path, f"2026-11-0{many}T10:0{n}:00Z", f"archive{many} bound {n}", chat_id=0, direction="out",
                 task_id=f"task{n}")
        # Both lists and addressed lookups validate here. Count all parses too, including display labels.
        with (patch.object(project_admission, "validated_registry", wraps=project_admission.validated_registry) as strict,
              patch.object(project_admission, "read_document", wraps=project_admission.read_document) as parsed):
            found = _search(tmp_path, f"archive{many}", count=100)
        assert found["total"] == many
        strict.assert_called_once()
        reads[many] = parsed.call_count
    assert reads[8] == reads[2] > 0, reads  # never one registry read per bound task


@pytest.mark.parametrize("damage", ["lineage", "null_binding"])
def test_scoped_words_distinguish_readable_matches_and_an_unknown_absence(tmp_path, monkeypatch, damage):
    from types import SimpleNamespace
    from ouroboros import projects_registry
    from ouroboros.store import StoreBusy
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.control_runtime import _chat_history

    project = _bound_world(tmp_path)
    room = str(project["chat_id"])
    write_task_result(tmp_path, "other-child", "running", chat_id=0, parent_task_id="bound", root_task_id="bound",
                      delegation_role="subagent")
    _say(tmp_path, "2026-11-01T10:20:00Z", "archive inherited heirloom", chat_id=0,
         direction="out", task_id="other-child")  # Only the current-store lineage can place it.
    _say(tmp_path, "2026-11-01T10:30:00Z", "archive still hidden", chat_id=0, direction="out", task_id="broken")
    _say(tmp_path, "2026-11-01T11:30:00Z", "archive unrelated traffic", chat_id=-3)

    def mind(words, **options):
        ctx = SimpleNamespace(drive_root=tmp_path, task_metadata={}, pending_events=[], task_id="t")
        return str(_chat_history(ctx, words=[words], room_id=room, **options))

    full = _search(tmp_path, "archive", room_id=room, count=1)
    assert full["total"] == 3 and full["next"] and "inherited heirloom" in json.dumps(full["rows"])
    assert "inherited heirloom" in mind("heirloom")
    assert _search(tmp_path, "doesnotoccur", room_id=room)["total"] == 0
    assert "total=0" in mind("doesnotoccur")
    projects_registry._TASK_LINEAGE.pop((str(tmp_path), "other-child"), None)  # force the next read to ask the store
    if damage == "lineage":
        real = projects_registry._read_lineage

        def busy(root, ids, *, strict=False, local=None):
            if "other-child" in ids:
                if strict:
                    raise StoreBusy("Synthetic task-lineage read timed out")
                return None
            return real(root, ids, strict=strict, local=local)

        monkeypatch.setattr(projects_registry, "_read_lineage", busy)
        hidden_words, partial_count = "heirloom", 2
    else:
        data = load_bindings(tmp_path)
        data["bindings"]["broken"] = None
        save_bindings(tmp_path, data)
        hidden_words, partial_count = "hidden", 3

    partial = _search(tmp_path, "archive", room_id=room)
    assert partial["total"] is None and partial["observed"] == partial_count
    assert partial["snapshot"] is None and partial["next"] is None
    assert partial["notes"] == ["Room membership could not be checked in full. Start again without snapshot or offset."]
    assert any("rooms_unreadable" in gap for gap in partial["gaps"])
    assert "bound work" in json.dumps(partial["rows"]) and "founding words" in json.dumps(partial["rows"])
    assert "still hidden" not in json.dumps(partial) and "unrelated traffic" not in json.dumps(partial)
    assert "bound work" in mind("archive") and "total_unknown" in mind("archive")
    missing = _search(tmp_path, hidden_words, room_id=room)
    assert missing["total"] is None and missing["observed"] == 0 and missing["rows"] == []
    assert "total_unknown" in mind(hidden_words) and "absence is not established" in mind(hidden_words)
    assert _refused(tmp_path, *_run(full["next"])) == (409, {
        "code": "recall_snapshot_changed", "error": partial["notes"][0]})


def test_scoped_postings_match_full_pages_and_read_fewer_bodies(tmp_path, monkeypatch):
    from ouroboros import dialogue_word_index as index
    from ouroboros.projects_registry import create_project
    from ouroboros.task_results import write_task_result

    if not index.fts5_available():
        pytest.skip("SQLite has no FTS5")
    project = create_project(tmp_path, "alpha", name="Alpha")
    room = project["chat_id"]
    from ouroboros.projects_registry import bind_task_to_project

    bind_task_to_project(tmp_path, "parent", project["id"], origin={"absent": "system"})
    write_task_result(tmp_path, "sub", "completed", parent_task_id="parent", root_task_id="parent",
                      delegation_role="subagent", chat_id=0)
    for n in range(60):
        _say(tmp_path, f"2026-11-01T10:{n:02d}:00Z", "unrelated local memo", chat_id=room)

    # The old posting must be rejected when a row now has different words.
    removed = ds.append(tmp_path, "chat", {"ts": "2026-11-01T11:00:00Z", "direction": "in", "chat_id": room,
                                           "text": "hazelnut no longer visible"})
    corrected = ds.append(tmp_path, "chat", {"ts": "2026-11-01T11:01:00Z", "direction": "in", "chat_id": room,
                                             "text": "wrong word"})
    _say(tmp_path, "2026-11-01T11:02:00Z", "hazelnut inherited reply", chat_id=0, direction="out", task_id="sub")
    _say(tmp_path, "2026-11-01T11:03:00Z", "hazelnut other room", chat_id=7)
    _say(tmp_path, "2026-11-01T11:04:00Z", "hazelnut synthetic", chat_id=-3)
    _say(tmp_path, "2026-11-01T11:05:00Z", "hazelnut hidden", chat_id=0)
    assert index.run(tmp_path, lambda: False)["state"] == "done"
    ds.revise_text(tmp_path, "chat", removed.seq, "replaced memo")
    ds.revise_text(tmp_path, "chat", corrected.seq, "hazelnut corrected")
    _say(tmp_path, "2026-11-01T11:06:00Z", "hazelnut newly added", chat_id=room)

    real, reads = ds._row, []

    def counted(record):
        row = real(record)
        reads.append(row.seq)
        return row

    monkeypatch.setattr(ds, "_row", counted)

    def pages(order):
        first = _search(tmp_path, "hazelnut", room_id=room, order=order, count=1)
        second = _ok(tmp_path, *_run(first["next"]))
        final = _ok(tmp_path, *_run(second["next"]))
        return first, second, final

    paths, bodies = {}, {}
    for order in ("newest", "oldest"):
        reads.clear()
        paths[order] = pages(order)
        bodies[order] = len(reads)
        with monkeypatch.context() as scan:
            scan.setattr(index, "candidates", lambda *_a, **_kw: None)
            reads.clear()
            assert pages(order) == paths[order]
            print(f"scoped {order}: {bodies[order]} postings vs {len(reads)} scan bodies across three pages")
            assert bodies[order] * 5 < len(reads)
    rows = [page["rows"][0]["fields"][0]["text"] for page in paths["oldest"]]
    assert rows == ["hazelnut corrected", "hazelnut inherited reply", "hazelnut newly added"]


def test_main_words_name_pending_appearances_only_when_a_written_chat_can_collide(tmp_path):
    from ouroboros import room_appearances
    from ouroboros.memory import Memory
    from ouroboros.projects_registry import create_project

    room = create_project(tmp_path, "alpha")["chat_id"]
    ds.append(tmp_path, "chat", {"ts": "2026-11-01T10:00:00Z", "direction": "in", "chat_id": 1,
                                 "text": "archive ordinary"}, appearances=None)
    assert room_appearances.pending_below(tmp_path, ds.stream_end(tmp_path, "chat"))
    ordinary = _search(tmp_path, "archive", room_id=1)
    assert ordinary["total"] == 1 and ordinary["snapshot"]

    ds.append(tmp_path, "chat", {"ts": "2026-11-01T11:00:00Z", "direction": "out", "chat_id": room,
                                 "logical_room_chat_id": 1, "source": "skill:telegram",
                                 "transport": {"kind": "telegram", "conversation_id": str(room), "bot_id": "123"},
                                 "text": "archive bridge answer"}, appearances=None)
    partial = _search(tmp_path, "archive", room_id=1, count=1)
    assert partial["rows"] == ordinary["rows"] and partial["observed"] == 1
    assert partial["total"] is partial["next"] is partial["snapshot"] is None
    assert partial["notes"] == [recall.ROOMS_INCOMPLETE]
    assert any(gap.startswith("appearances_deriving") and "Project" not in gap for gap in partial["gaps"])
    absent = dialogue_recall.words_history(Memory(tmp_path), dialogue_recall.parse(["bridge answer"]),
                                            room=1, filters={})
    assert "observed=0; total_unknown" in absent and "absence is not established" in absent
    assert "Continue with" not in absent

    assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
    caught_up = _search(tmp_path, "archive", room_id=1, count=1)
    assert caught_up["total"] == 2 and not caught_up["gaps"]
    assert caught_up["rows"][0]["fields"][0]["text"] == "archive bridge answer"
    assert _ok(tmp_path, *_run(caught_up["next"]))["rows"] == ordinary["rows"]
    bridge = caught_up["rows"][0]
    everywhere = _search(tmp_path, "archive bridge answer")["rows"][0]
    reopened = _ok(tmp_path, *_run(bridge["reopen"]))["row"]
    for result in (bridge, everywhere, reopened):
        assert result["rooms"] == ["1"] and result["room_id"] == "1"
        assert result["address"] == bridge["address"] and result["address"].startswith(f"row:{room}@")

    # A later unindexed Main-native row is found through its physical key; it cannot invent a collision.
    ds.append(tmp_path, "chat", {"ts": "2026-11-01T12:00:00Z", "direction": "in", "chat_id": 1,
                                 "text": "archive later ordinary"}, appearances=None)
    assert room_appearances.pending_below(tmp_path, ds.stream_end(tmp_path, "chat"))
    later = _search(tmp_path, "archive", room_id=1, count=1)
    assert later["total"] == 3 and not later["gaps"] and later["snapshot"] and later["next"]
    assert later["rows"][0]["fields"][0]["text"] == "archive later ordinary"
    assert _ok(tmp_path, *_run(later["next"]))["rows"] == [bridge]


def test_project_words_keep_proven_hits_during_appearance_derivation(tmp_path):
    from ouroboros import room_appearances
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(tmp_path, "alpha")
    room = project["chat_id"]
    bind_task_to_project(tmp_path, "bound", project["id"], origin={"absent": "system"})
    _say(tmp_path, "2026-11-01T10:00:00Z", "archive established", chat_id=room)
    ds.append(tmp_path, "chat", {"ts": "2026-11-01T11:00:00Z", "direction": "out", "chat_id": 1,
                                 "type": "main_notice", "task_id": "bound", "text": "archive old notice"},
              appearances=None)
    partial = _search(tmp_path, "archive", room_id=room)
    assert "archive established" in json.dumps(partial["rows"])
    assert partial["total"] is partial["next"] is partial["snapshot"] is None
    assert any(gap.startswith("appearances_deriving") for gap in partial["gaps"])
    assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
    full = _search(tmp_path, "archive", room_id=room)
    assert full["total"] == 2 and full["snapshot"] and not full["gaps"]


def test_project_words_keep_proven_hits_with_an_unreadable_reply_target(tmp_path):
    from ouroboros import room_appearances
    from ouroboros.chat_references import reference_from_row
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from tests._dialogue import import_all, seed

    project = create_project(tmp_path, "alpha")
    room = project["chat_id"]
    target = {"ts": "2026-10-01T05:00:00Z", "direction": "system", "chat_id": 1, "task_id": "bound",
              "type": "project_completion_summary", "text": "archive old award"}
    ref = {key: value for key, value in reference_from_row(target).items() if key != "target_home"}
    reply = {"ts": "2026-10-01T06:00:00Z", "direction": "in", "chat_id": 1, "client_message_id": "torn",
             "text": "archive unplaced reply", "reply_to": ref}
    seed(tmp_path, archives={"chat_20261001T000000.jsonl": [json.dumps(target)[:48] + "\n", reply]})
    import_all(tmp_path)
    bind_task_to_project(tmp_path, "bound", project["id"], origin={"absent": "system"})
    _say(tmp_path, "2026-11-01T10:00:00Z", "archive established", chat_id=room)
    assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
    partial = _search(tmp_path, "archive", room_id=room)
    row, = partial["rows"]
    assert row["fields"][0]["text"] == "archive established"
    assert partial["total"] is partial["next"] is partial["snapshot"] is None
    assert partial["notes"] == [recall.ROOMS_INCOMPLETE]
    assert any(gap.startswith("reply_target_unreadable") for gap in partial["gaps"])
    assert not any(gap.startswith("appearances_deriving") for gap in partial["gaps"])


def test_scoped_words_refuse_a_cursor_after_binding_an_existing_task(tmp_path):
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(tmp_path, "alpha")
    _say(tmp_path, "2026-11-01T10:00:00Z", "archive oldest")
    _say(tmp_path, "2026-11-01T11:00:00Z", "archive middle")
    _say(tmp_path, "2026-11-01T12:00:00Z", "archive newest", direction="out", task_id="bound")
    first = _search(tmp_path, "archive", room_id=1, count=1)
    assert first["total"] == 3 and first["next"]
    next_page = _run(first["next"])
    second = _ok(tmp_path, *next_page)
    assert second["snapshot"] == first["snapshot"]
    assert second["rows"][0]["fields"][0]["text"] == "archive middle"
    end = ds.stream_end(tmp_path, "chat")
    revision = ds.meta(tmp_path, "chat_text_revision")
    bind_task_to_project(tmp_path, "bound", project["id"], origin={"absent": "system"})
    assert ds.stream_end(tmp_path, "chat") == end and ds.meta(tmp_path, "chat_text_revision") == revision
    rebound = _search(tmp_path, "archive", room_id=1, count=1)
    assert rebound["total"] == 2 and rebound["snapshot"] != first["snapshot"]
    assert rebound["rows"][0]["fields"][0]["text"] == "archive middle"
    status, body = _refused(tmp_path, *next_page)
    assert (status, body["code"]) == (409, "recall_snapshot_changed")
