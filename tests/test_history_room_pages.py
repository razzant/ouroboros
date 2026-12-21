"""A room's pages are counted in its own rows (owner decisions 2026-10-05, 1A).

Opening a room returns its newest rows however many other rooms' archives were
written since. Older pages continue from the room's own history cut and can be
empty when the rows read do not project. ``RoomLens`` addresses the room's rows
in the store.
"""

import pytest

from ouroboros.gateway import history, history_paging
from tests.test_chat_history_paging import isolated_runtime, pages, request, row, write  # noqa: F401


@pytest.mark.parametrize(("in_span", "source", "project_room"), [(False, "chat", False), (True, "progress", True)])
def test_import_gap_follows_delivered_span_after_quota_deferral(tmp_path, project_room, source, in_span):
    from ouroboros.projects_registry import create_project

    chat_id = create_project(tmp_path, "gap-room", name="Gap room")["chat_id"] if project_room else 1
    path = tmp_path / "logs" / f"{source}.jsonl"
    write(path, [row(index, source, chat_id=chat_id, ts=f"2026-09-12T00:00:{index:02d}Z")
                 for index in range(20)])
    path.write_bytes(b"{broken\n" + path.read_bytes() + (b"{broken\n" if in_span else b""))
    if source == "progress":
        write(tmp_path / "logs" / "chat.jsonl", [row(0, chat_id=chat_id)])
    params = {"chat_id": str(chat_id), "n_human": "2", "n_progress": "2"}
    status, recent = request(tmp_path, **params)
    assert status == 200
    span = recent["coverage"]["spans"][source]
    assert span["from"] > len(b"{broken\n")
    assert span["gaps"] == (["malformed_jsonl"] if in_span else [])
    assert (f"{source}_malformed_jsonl" in recent["window"]["truncated_by"]) is in_span
    status, replay = request(tmp_path, cursor=recent["page_cursor"], **params)
    assert status == 200 and replay["messages"] == recent["messages"]
    assert replay["coverage"] == recent["coverage"]
    loaded = list(pages(tmp_path, **{**params, "n_human": "0" if source == "progress" else "2"}))
    assert any("malformed_jsonl" in page["coverage"]["spans"][source]["gaps"] for page in loaded)


def test_lineage_deferral_also_recomputes_gap_range(tmp_path):
    path = tmp_path / "logs" / "progress.jsonl"
    write(path, [row(index, "progress", delegation_role="subagent", parent_task_id="parent",
                     task_id="child", subagent_event="running") for index in range(310)])
    path.write_bytes(b"{broken\n" + path.read_bytes())
    status, page = request(tmp_path)
    assert status == 200 and len(page["messages"]) == 300
    assert "lineage_cap" in page["window"]["truncated_by"]
    assert page["coverage"]["spans"]["progress"]["from"] > len(b"{broken\n")
    assert page["coverage"]["spans"]["progress"]["gaps"] == []


@pytest.mark.parametrize("failure", [history_paging.StoreMigrating, OSError])
def test_final_gap_read_failure_remains_retryable_endpoint_error(tmp_path, monkeypatch, failure):
    write(tmp_path / "logs" / "progress.jsonl", [row(i, "progress") for i in range(20)])
    original, calls = history_paging.HistorySource.gaps, []

    def unavailable(self, lower, upper):
        if self.source == "progress" and lower > 0:
            calls.append((lower, upper))
            raise failure("controlled final-range read failure")
        return original(self, lower, upper)

    monkeypatch.setattr(history_paging.HistorySource, "gaps", unavailable)
    status, failed = request(tmp_path, n_progress="2")
    assert calls and status == 503
    assert failed["reason_code"] == ("migrating" if failure is history_paging.StoreMigrating
                                     else "history_source_unavailable")
    assert failed["window"]["complete"] is False and failed["has_more"] is True
    monkeypatch.setattr(history_paging.HistorySource, "gaps", original)
    status, recovered = request(tmp_path, n_progress="2")
    assert status == 200 and len(recovered["messages"]) == 2


def test_narrowed_import_gap_does_not_clear_projection_failure(tmp_path, monkeypatch):
    write(tmp_path / "logs" / "progress.jsonl", [row(i, "progress") for i in range(20)])
    original = history._collect_progress_rows

    def partial(*args, **kwargs):
        rows, count, gaps = original(*args, **kwargs)
        return rows, count, gaps | {history_paging.PROJECTION_FAILED}

    monkeypatch.setattr(history, "_collect_progress_rows", partial)
    status, page = request(tmp_path, n_progress="2")
    assert status == 200 and page["coverage"]["spans"]["progress"]["from"] > 0
    assert page["coverage"]["spans"]["progress"]["gaps"] == [history_paging.PROJECTION_FAILED]
    assert "progress_projection_failed" in page["window"]["truncated_by"]
    assert "after_cursor" not in page


def test_gap_refresh_only_reads_changed_spans_and_preserves_other_evidence(tmp_path, monkeypatch):
    calls = []

    class Reader:
        def __init__(self, root, source, lens, upper):
            assert root == tmp_path and source == "chat" and lens == "room" and upper == 100

        def gaps(self, lower, upper):
            calls.append((lower, upper))
            return {"invalid_jsonl_row"}

    monkeypatch.setattr(history_paging, "HistorySource", Reader)
    page = {"before": {"chat": 40, "progress": 10}, "selections": {"chat": ([], 0, set()),
            "progress": ([], 10, set())}, "lens": {"chat": "room"}, "upper": {"chat": 100},
            "page_ends": {"chat": 80}}
    gaps = {"chat": {"malformed_jsonl", "segment_unimportable", "projection_failed", "other"},
            "progress": {"malformed_jsonl"}}
    result = history_paging.delivered_history_gaps(tmp_path, page, gaps)
    assert calls == [(40, 80)]
    assert result == {"chat": {"invalid_jsonl_row", "projection_failed", "other"},
                      "progress": {"malformed_jsonl"}}


def foreign_archives(root, stamp, count=3):
    for index in range(count):
        write(root / "archive" / f"chat_{stamp}{index}.jsonl",
              [row(item, text="foreign" + "x" * 1500) for item in range(300)])


def test_older_pages_walk_back_in_room_rows_and_are_never_empty(tmp_path):
    from ouroboros.projects_registry import create_project

    project = create_project(tmp_path, "quiet", name="Quiet")
    chat = project["chat_id"]
    write(tmp_path / "archive" / "chat_20260901T000000.jsonl",
          [row(index, chat_id=chat, ts=f"2026-09-01T00:{index // 60:02d}:{index % 60:02d}Z") for index in range(200)])
    foreign_archives(tmp_path, "20260902T00000")
    write(tmp_path / "archive" / "chat_20260903T000000.jsonl",
          [row(200 + index, chat_id=chat, ts=f"2026-09-03T00:{index // 60:02d}:{index % 60:02d}Z")
           for index in range(200)])
    foreign_archives(tmp_path, "20260904T00000")
    write(tmp_path / "logs" / "chat.jsonl", [row(999, text="foreign live")])
    loaded = list(pages(tmp_path, chat_id=str(chat)))
    counts = [len(page["messages"]) for page in loaded]
    assert counts == [150, 150, 100], counts
    seen = [message["text"] for page in loaded for message in page["messages"]]
    assert len(set(seen)) == 400 and "foreign live" not in seen
    for newer, older in zip(loaded, loaded[1:]):
        assert max(m["ts"] for m in older["messages"]) <= min(m["ts"] for m in newer["messages"])
    assert loaded[-1]["has_more"] is False


def test_rows_admitted_by_task_binding_or_origin_are_never_skipped(tmp_path):
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(tmp_path, "lens", name="Lens")
    ask = "Please build the lens"
    bind_task_to_project(tmp_path, "root-1", project["id"], origin={
        "ref": build_owner_message_ref(chat_id=1, client_message_id="ask-1", ts="2026-09-01T00:00:00Z", text=ask),
        "text": ask})
    # The owner's row in Main, a bound task's row and its child's row, each in its own
    # archive among foreign ones: none of these archives names the Project's chat id.
    write(tmp_path / "archive" / "chat_20260901T000000.jsonl", [row(
        0, text=ask, client_message_id="ask-1", ts="2026-09-01T00:00:00Z")])
    foreign_archives(tmp_path, "20260901T00001")
    write(tmp_path / "archive" / "chat_20260902T000000.jsonl", [row(
        1, direction="out", text="bound answer", task_id="root-1", ts="2026-09-02T00:00:00Z")])
    foreign_archives(tmp_path, "20260902T00001")
    write(tmp_path / "archive" / "chat_20260903T000000.jsonl", [row(
        2, direction="out", text="child answer", task_id="kid-1", parent_task_id="root-1",
        root_task_id="root-1", ts="2026-09-03T00:00:00Z")])
    foreign_archives(tmp_path, "20260903T00001")
    write(tmp_path / "logs" / "chat.jsonl", [row(9, text="foreign live")])
    status, payload = request(tmp_path, chat_id=str(project["chat_id"]))
    assert status == 200
    texts = [message["text"] for message in payload["messages"]]
    assert {ask, "bound answer", "child answer"} <= set(texts), texts
    origin = next(message for message in payload["messages"] if message["text"] == ask)
    assert not origin.get("origin_projected"), "the canonical row adopts the retained origin"
    assert payload["window"]["complete"] is True


def test_project_progress_beyond_old_archives_opens_with_the_room(tmp_path):
    from ouroboros.projects_registry import create_project

    project = create_project(tmp_path, "narration", name="Narration")
    chat = project["chat_id"]
    write(tmp_path / "archive" / "progress_20260901T000000.jsonl",
          [row(index, "progress", chat_id=chat, task_id="room-task") for index in range(5)])
    for index in range(4):
        write(tmp_path / "archive" / f"progress_20260902T00000{index}.jsonl",
              [row(item, "progress", task_id="foreign", content="busy" + "x" * 1500) for item in range(300)])
    write(tmp_path / "logs" / "progress.jsonl", [row(9, "progress", task_id="foreign")])
    write(tmp_path / "logs" / "chat.jsonl", [row(0, chat_id=chat)])
    status, payload = request(tmp_path, chat_id=str(chat))
    assert status == 200
    narration = [message["text"] for message in payload["messages"] if message.get("is_progress")]
    assert narration == [f"progress-{index}" for index in range(5)]


def test_the_read_ceiling_bounds_each_request_but_loses_nothing(tmp_path, monkeypatch):
    """A request stops at the physical ceiling and its cursor resumes there; the client
    keeps reading until rows land, so a stop is latency, never a gap or a lost row."""
    from ouroboros.projects_registry import create_project

    project = create_project(tmp_path, "ceiling", name="Ceiling")
    chat = project["chat_id"]
    for index in range(4):
        write(tmp_path / "archive" / f"chat_20260901T00000{index}.jsonl",
              [row(index * 10 + item, chat_id=chat, ts=f"2026-09-01T0{index}:00:{item:02d}Z") for item in range(10)])
    write(tmp_path / "logs" / "chat.jsonl", [row(99, text="foreign live")])
    monkeypatch.setattr(history_paging, "_READ_CEILING_ROWS", 1)
    loaded = list(pages(tmp_path, chat_id=str(chat)))
    assert len(loaded) > 2 and loaded[0]["window"]["complete"] is False
    assert sorted(message["text"] for page in loaded for message in page["messages"]) == sorted(
        f"human-{index}" for index in range(40))


def test_newest_history_serves_the_cli_quota_past_both_recent_thresholds(tmp_path):
    # `ouroboros chat history --limit 1500` reads this one page, without paging.
    texts = [f"{index}: " + "x" * 600 for index in range(1502)]
    write(tmp_path / "logs" / "chat.jsonl", [row(index, text=text) for index, text in enumerate(texts)])
    status, page = request(tmp_path, n_human="1500")
    assert status == 200
    assert [message["text"] for message in page["messages"]] == texts[-1500:]
    assert page["has_more"] and page["after_cursor"]
    view = page["coverage"]["view"]
    assert "pending" not in history_paging.decode_cursor(page["next_cursor"], 1, view)
    assert "continues_page" not in page
    status, after = request(tmp_path, cursor=page["after_cursor"])
    assert status == 200 and "continues_page" not in after
    oldest = request(tmp_path, cursor=page["next_cursor"])[1]
    assert [message["text"] for message in oldest["messages"]] == texts[:2]
    assert oldest["has_more"] is False


@pytest.mark.parametrize("hidden", [False, True], ids=["split-child", "empty-checkpoint-pages"])
def test_capped_progress_finishes_its_batch_at_the_conversation_floor(tmp_path, monkeypatch, hidden):
    from ouroboros import dialogue_store as ds

    monkeypatch.setattr(history_paging, "_RECENT_WINDOW_ROWS", 2)
    monkeypatch.setattr(history_paging, "_PAGE_ROWS", 3)
    write(tmp_path / "logs" / "chat.jsonl", [row(0), row(1, task_id="root", direction="out")])
    children = [row(index, "progress", task_id="child", parent_task_id="root", delegation_role="subagent",
                    content="" if hidden else f"child-{index}") for index in range(8)]
    write(tmp_path / "logs" / "progress.jsonl", [
        row(0, "progress", content="older narration"),
        row(1, "progress", content="rest of the requested batch"), *children,
        row(2, "progress", content="start of the requested batch"),
        row(3, "progress"), row(4, "progress"),
    ])
    probes = []
    probe = ds.probe_rows

    def observed(root, stream, keys, **kwargs):
        found = probe(root, stream, keys, **kwargs)
        if stream == "progress" and kwargs.get("max_bytes") is not None:
            probes.append(found)
        return found

    monkeypatch.setattr(ds, "probe_rows", observed)
    loaded = list(pages(tmp_path, n_human="1", n_progress="2"))
    assert [len(batch) for batch in probes] == [3, 3, 3, 2]
    assert [page.get("continues_page") for page in loaded] == [None, True, True, True, None]
    assert loaded[1]["coverage"]["spans"]["chat"]["from"] == 0
    progress = [[message for message in page["messages"] if message.get("is_progress")] for page in loaded]
    assert progress[0] and [message["text"] for message in progress[0]] == ["progress-3", "progress-4"]
    assert [message["text"] for batch in reversed(progress) for message in batch] == [
        "rest of the requested batch", *([] if hidden else [f"child-{index}" for index in range(8)]),
        "start of the requested batch", "progress-3", "progress-4"]
    if hidden:
        assert all(not page["messages"] and page["has_more"] for page in loaded[2:4])
    assert len({m["history_id"] for batch in progress for m in batch}) == sum(map(len, progress))
    assert all(message["parent_task_id"] == "root" for batch in progress for message in batch
               if message["text"].startswith("child-"))
    for page in reversed(loaded):
        status, replayed = request(tmp_path, cursor=page["page_cursor"])
        assert status == 200
        assert (replayed["messages"], replayed["coverage"], replayed["next_cursor"], replayed.get("continues_page")) == (
            page["messages"], page["coverage"], page["next_cursor"], page.get("continues_page"))


def test_recent_lineage_deferral_does_not_start_a_narration_batch(tmp_path, monkeypatch):
    # Even when selection must pass its recent window to meet the counted
    # quota, the existing projection and conversation floor still decide what opens.
    monkeypatch.setattr(history_paging, "_RECENT_WINDOW_ROWS", 3)
    monkeypatch.setattr(history, "_LINEAGE_CAP", 1)
    write(tmp_path / "logs" / "chat.jsonl", [row(0, task_id="root", direction="out")])
    children = [row(index, "progress", task_id="child", parent_task_id="root", delegation_role="subagent",
                    content=f"child-{index}") for index in range(2)]
    write(tmp_path / "logs" / "progress.jsonl", [
        row(0, "progress", content="older narration"),
        row(1, "progress", content="owed narration"),
        row(2, "progress", content="newest narration"), *children,
    ])
    (first,) = list(pages(tmp_path, n_human="1", n_progress="2"))
    assert first["coverage"]["spans"]["chat"]["from"] == 0
    assert sorted(m["text"] for m in first["messages"] if m.get("is_progress")) == [
        "child-1", "newest narration", "owed narration"]
    assert "lineage_cap" in first["window"]["truncated_by"] and first["next_cursor"] is None
    status, replayed = request(tmp_path, cursor=first["page_cursor"])
    assert status == 200
    assert (replayed["messages"], replayed["coverage"], replayed["next_cursor"]) == (
        first["messages"], first["coverage"], first["next_cursor"])


def test_a_giant_older_row_is_read_whole_and_the_cursor_advances(tmp_path, monkeypatch):
    from ouroboros import dialogue_store as ds

    monkeypatch.setattr(history_paging, "_RECENT_WINDOW_ROWS", 1)
    monkeypatch.setattr(history_paging, "_PAGE_BYTES", 500)
    giant = "é" * 1500
    stored = [ds.append(tmp_path, "chat", row(i)) for i in range(4)]
    ds.revise_text(tmp_path, "chat", stored[1].seq, giant)
    assert sum(item.length for item in stored[:2]) < 500 < len(giant.encode("utf-8"))
    decoded = []
    probe = ds.probe_rows

    def observed(root, stream, keys, **kwargs):
        found = probe(root, stream, keys, **kwargs)
        if stream == "chat" and kwargs.get("max_bytes") is not None:
            decoded.append([item.row["text"] for item in found])
        return found

    monkeypatch.setattr(ds, "probe_rows", observed)
    loaded = list(pages(tmp_path, n_human="2", n_progress="0"))
    assert [[m["text"] for m in page["messages"]] for page in loaded] == [["human-2", "human-3"], [giant], ["human-0"]]
    assert decoded == [[giant], ["human-0"]]
    span = loaded[1]["coverage"]["spans"]["chat"]
    assert (span["from"], span["to"]) == (stored[1].seq, stored[2].seq)
    assert loaded[1]["messages"][0]["history_position"]["offset"] == stored[1].seq
    assert loaded[1]["continues_page"] is True and loaded[2]["has_more"] is False
    assert request(tmp_path, cursor=loaded[1]["page_cursor"])[1] == loaded[1]


def test_a_split_conversation_batch_does_not_open_extra_narration_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(history_paging, "_RECENT_WINDOW_ROWS", 1)
    monkeypatch.setattr(history_paging, "_PAGE_ROWS", 3)
    write(tmp_path / "logs" / "chat.jsonl", [
        row(0), row(1), *(row(index, type="routing_options", direction="out") for index in range(2, 10)), row(10),
    ])
    write(tmp_path / "logs" / "progress.jsonl", [row(index, "progress") for index in range(10)])
    loaded = list(pages(tmp_path, n_human="1", n_progress="1"))
    assert [page.get("continues_page") for page in loaded] == [None, True, True, None, None]
    assert loaded[2]["messages"] == [] and loaded[3]["has_more"]
    assert [message["text"] for page in loaded for message in page["messages"] if message.get("is_progress")] == [
        "progress-9", "progress-8", "progress-7"]
    assert [message["text"] for page in loaded for message in page["messages"] if not message.get("is_progress")] == [
        "human-10", "human-1", "human-0"]


@pytest.mark.parametrize("cut", ["rows", "bytes"])
def test_a_workload_cut_at_the_last_room_candidate_needs_no_empty_probe_page(tmp_path, monkeypatch, cut):
    from ouroboros.projects_registry import create_project

    chat = create_project(tmp_path, "last-cut", name="Last cut")["chat_id"]
    monkeypatch.setattr(history_paging, "_RECENT_WINDOW_ROWS", 1)
    monkeypatch.setattr(history_paging, "_PAGE_ROWS" if cut == "rows" else "_PAGE_BYTES", 1)
    write(tmp_path / "logs" / "chat.jsonl", [
        row(0),  # a foreign row leaves the Project's first candidate's byte offset above zero
        row(1, chat_id=chat, type="routing_options", direction="out"),
        row(2, chat_id=chat),
    ])
    newest, end = pages(tmp_path, chat_id=str(chat), n_human="1", n_progress="0")
    assert [msg["text"] for msg in newest["messages"]] == ["human-2"]
    assert not end["messages"] and end["coverage"]["spans"]["chat"]["from"] == 0
    assert "continues_page" not in end and end["next_cursor"] is None
    status, replay = request(tmp_path, chat_id=str(chat), cursor=end["page_cursor"])
    assert status == 200 and replay == end


def test_a_replayed_page_decodes_only_the_rooms_rows(tmp_path, monkeypatch):
    """A page re-read by its frozen handle (a released page coming back) costs what its
    first read did: the same room lens addresses the same rows, no foreign archive row is decoded."""
    from ouroboros.projects_registry import create_project

    project = create_project(tmp_path, "replay", name="Replay")
    chat = project["chat_id"]
    own = tmp_path / "archive" / "chat_20260901T000000.jsonl"
    write(own, [row(index, chat_id=chat) for index in range(3)])
    foreign_archives(tmp_path, "20260902T00000", count=4)
    write(tmp_path / "logs" / "chat.jsonl", [row(9, text="foreign live")])
    status, first = request(tmp_path, chat_id=str(chat))
    assert status == 200 and len(first["messages"]) == 3
    decoded, entries = [], history_paging.HistorySource._entries
    monkeypatch.setattr(history_paging.HistorySource, "_entries", lambda self, rows: (
        decoded.extend((self.source, entry.seq) for entry in rows), entries(self, rows))[1])
    status, again = request(tmp_path, chat_id=str(chat), cursor=first["page_cursor"])
    assert status == 200
    assert [message["history_id"] for message in again["messages"]] == [
        message["history_id"] for message in first["messages"]]
    assert decoded and all(seq < own.stat().st_size for source, seq in decoded if source == "chat"), decoded
