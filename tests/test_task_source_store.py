"""Tests for per-task chunked SQLite container (``sources.sqlite``), CDC dedup and streaming search."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
from pathlib import Path

import pytest

from ouroboros import artifacts, evidence_packs, saved_state_retirement as ssr
from ouroboros import task_source_store as tss
from ouroboros.tools import compact_context, core
from ouroboros.tools.registry import ToolContext


def _export_task(root, task_id):
    """One task's container written back as loose files through the rollback export's per-task step."""
    from ouroboros import task_source_export as tse

    report = {"packs": 0, "handles": 0, "bytes": 0}
    tse._materialize_container_rows(Path(root), task_id, tss.container_path_for_task(root, task_id), report)
    return report["handles"]


def test_lazy_creation_and_roundtrip_integrity(tmp_path):
    data = tmp_path / "data"
    tid = "task-lazy"
    db_path = tss.container_path_for_task(data, tid)

    assert tss.get_source_info(data, tid, "source_handles/context_checkpoints/a.json") is None
    assert tss.get_source_bytes(data, tid, "source_handles/context_checkpoints/a.json") is None
    assert tss.list_sources(data, tid) == []
    assert not db_path.exists()

    # Empty, small text, and large binary payloads round-trip cleanly.
    for name, payload in (
        ("empty.bin", b""),
        ("small.json", b'{"k":"v"}'),
        ("large.bin", bytes(range(256)) * 1200),
    ):
        rel = f"source_handles/context_checkpoints/{name}"
        tss.put_source(data, tid, rel, payload, category="context_checkpoints", source_id=name)
        assert tss.get_source_bytes(data, tid, rel) == payload
        assert b"".join(tss.iter_source_chunks(data, tid, rel)) == payload

    assert db_path.is_file()

    # Piece corruption fails closed on readback.
    with sqlite3.connect(str(db_path)) as conn:
        sha = conn.execute("SELECT sha256 FROM piece LIMIT 1").fetchone()[0]
        conn.execute("UPDATE piece SET payload = X'000102' WHERE sha256 = ?", (sha,))
        conn.commit()
    with pytest.raises(ValueError, match="piece|decompress|error"):
        tss.get_source_bytes(data, tid, "source_handles/context_checkpoints/large.bin")


_JOURNAL_SIDECARS = ("-wal", "-shm", "-journal")


def _sidecars(db_path):
    return [suffix for suffix in _JOURNAL_SIDECARS if Path(f"{db_path}{suffix}").exists()]


def test_a_new_container_uses_the_rollback_journal_and_a_read_leaves_no_wal_files(tmp_path):
    data = tmp_path / "data"
    rel = "source_handles/context_checkpoints/a.json"
    tss.put_source(data, "task-journal", rel, b'{"a":1}', category="context_checkpoints", source_id="a")
    db_path = tss.container_path_for_task(data, "task-journal")
    assert db_path.read_bytes()[18:20] == b"\x01\x01"  # the header's rollback-journal (DELETE) mode
    assert tss.get_source_bytes(data, "task-journal", rel) == b'{"a":1}'
    assert [row["path"] for row in tss.list_sources(data, "task-journal")] == [rel]
    assert _sidecars(db_path) == []


def _wal_container(data, task_id):
    """A container as a step 1 body left it: rows written, then the file switched to WAL by plain sqlite3."""
    rows = {f"source_handles/context_checkpoints/c{i}.json": (b'{"c":%d,"pad":"' % i) + b"x," * (3000 * (i + 1)) + b'"}'
            for i in range(3)}
    for rel, raw in rows.items():
        tss.put_source(data, task_id, rel, raw, category="context_checkpoints", source_id=rel)
    db_path = tss.container_path_for_task(data, task_id)
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        assert conn.execute("PRAGMA journal_mode = WAL").fetchone()[0] == "wal"
    assert db_path.read_bytes()[18:20] == b"\x02\x02"
    return db_path, rows


def test_a_container_left_in_wal_mode_is_converted_by_its_first_open_and_reads_byte_exact(tmp_path):
    data = tmp_path / "data"
    db_path, rows = _wal_container(data, "task-wal")
    assert sorted(row["path"] for row in tss.list_sources(data, "task-wal")) == sorted(rows)  # a read converts it
    assert db_path.read_bytes()[18:20] == b"\x01\x01" and _sidecars(db_path) == []
    for rel, raw in rows.items():
        assert tss.get_source_bytes(data, "task-wal", rel) == raw

    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:  # a write converts it as well
        conn.execute("PRAGMA journal_mode = WAL")
    tss.put_source(data, "task-wal", "source_handles/context_checkpoints/new.json", b'{"new":1}',
                   category="context_checkpoints", source_id="new")
    assert db_path.read_bytes()[18:20] == b"\x01\x01" and _sidecars(db_path) == []
    assert tss.get_source_bytes(data, "task-wal", "source_handles/context_checkpoints/new.json") == b'{"new":1}'
    for rel, raw in rows.items():
        assert tss.get_source_bytes(data, "task-wal", rel) == raw


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="the platform or uid cannot make a directory read-only")
def test_a_container_in_a_read_only_directory_reads_without_writing(tmp_path):
    data = tmp_path / "data"
    rel = "source_handles/context_checkpoints/ro.json"
    tss.put_source(data, "task-ro", rel, b'{"ro":1}', category="context_checkpoints", source_id="ro")
    db_path = tss.container_path_for_task(data, "task-ro")
    wal_path, wal_rows = _wal_container(data, "task-ro-wal")
    try:
        db_path.parent.chmod(0o555)
        wal_path.parent.chmod(0o555)
        assert tss.get_source_bytes(data, "task-ro", rel) == b'{"ro":1}'
        for wal_rel, raw in wal_rows.items():  # a WAL header with no log reads as it is, unconverted
            assert tss.get_source_bytes(data, "task-ro-wal", wal_rel) == raw
        assert _sidecars(db_path) == [] and _sidecars(wal_path) == []
        assert wal_path.read_bytes()[18:20] == b"\x02\x02"
    finally:
        db_path.parent.chmod(0o755)
        wal_path.parent.chmod(0o755)

    with contextlib.closing(sqlite3.connect(str(wal_path), isolation_level=None)) as holder:
        holder.execute("PRAGMA wal_autocheckpoint = 0")
        holder.execute("INSERT INTO meta(key, value) VALUES ('probe', '1')")  # a committed frame stays in the log
        assert Path(f"{wal_path}-wal").stat().st_size > 0
        try:
            wal_path.parent.chmod(0o555)
            with pytest.raises(tss.SourceContainerUnreadable):
                tss.get_source_bytes(data, "task-ro-wal", next(iter(wal_rows)))
        finally:
            wal_path.parent.chmod(0o755)


def _put_rows_in_turn(root, task_id, prefix, count):
    for index in range(count):
        tss.put_source(root, task_id, f"source_handles/context_checkpoints/{prefix}-{index}.json",
                       _row_bytes(prefix, index), category="context_checkpoints", source_id=f"{prefix}-{index}")


def _row_bytes(prefix, index):
    return (f'{{"{prefix}":{index},"pad":"' + "p," * (400 * (index + 1)) + '"}').encode("utf-8")


def _read_rows_until(root, task_id, stop, problems):
    import hashlib

    while not stop.is_set():
        try:
            for row in tss.list_sources(root, task_id):
                raw = tss.get_source_bytes(root, task_id, row["path"])
                if raw is None or hashlib.sha256(raw).hexdigest() != row["sha256"]:
                    problems.put(f"read {row['path']}")
        except Exception as exc:  # every failure is the test's finding
            problems.put(repr(exc))


def test_two_processes_writing_one_container_while_a_third_reads_lose_nothing(tmp_path):
    import multiprocessing
    import queue

    data = tmp_path / "data"
    tid = "task-concurrent"
    tss.put_source(data, tid, "source_handles/context_checkpoints/seed.json", b"{}", category="context_checkpoints",
                   source_id="seed")
    ctx = multiprocessing.get_context("spawn")
    stop, problems = ctx.Event(), ctx.Queue()
    writers = [ctx.Process(target=_put_rows_in_turn, args=(data, tid, prefix, 10)) for prefix in ("a", "b")]
    reader = ctx.Process(target=_read_rows_until, args=(data, tid, stop, problems))
    try:
        reader.start()
        for writer in writers:
            writer.start()
        for writer in writers:
            writer.join(180)
            assert writer.exitcode == 0
    finally:
        stop.set()
        reader.join(60)
        for process in (*writers, reader):
            if process.is_alive():
                process.terminate()
                process.join(10)
    found = []
    with contextlib.suppress(queue.Empty):
        while True:
            found.append(problems.get(timeout=0.5))
    assert found == []
    for prefix in ("a", "b"):
        for index in range(10):
            rel = f"source_handles/context_checkpoints/{prefix}-{index}.json"
            assert tss.get_source_bytes(data, tid, rel) == _row_bytes(prefix, index)
    assert len(tss.list_sources(data, tid)) == 21


def test_a_checkpoint_write_opens_its_container_once_and_skips_a_present_loose_copy(tmp_path, monkeypatch):
    from ouroboros import store

    data, tid = tmp_path / "data", "task-one-open"
    payload = b'{"turn":1,"text":"' + b"t," * 2000 + b'"}'
    ref = artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="cp", data=payload,
                                             extension="json")
    opens: list = []
    real_connect = store.counted_connect
    monkeypatch.setattr(store, "counted_connect", lambda *a, **k: (opens.append(a[1]), real_connect(*a, **k))[1])
    assert artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="cp", data=payload,
                                              extension="json") == ref  # an identical re-save: the write's own reuse
    assert len(opens) == 1
    opens.clear()
    newer = payload.replace(b'"turn":1', b'"turn":2')
    artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="cp", data=newer,
                                       extension="json")
    assert len(opens) == 1

    loose = b'{"loose":true}'
    loose_ref = artifacts.actor_source_reference(category="context_checkpoints", source_id="lo", data=loose,
                                                 extension="json")
    loose_path = artifacts.task_artifact_dir_path(data, tid, create=False) / loose_ref["path"]
    loose_path.parent.mkdir(parents=True, exist_ok=True)
    loose_path.write_bytes(loose)
    opens.clear()
    artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="lo", data=loose,
                                       extension="json")
    assert opens == [] and tss.get_source_info(data, tid, loose_ref["path"]) is None
    assert artifacts.read_actor_source_bytes(data, tid, loose_ref) == loose


def test_growing_checkpoints_store_about_the_new_bytes_each_time(tmp_path):
    """P2 invariant: 10 growing checkpoint writes stay linearly bounded via Anchor-CDC dedup."""
    data = tmp_path / "data"
    tid = "task-cdc"
    entries = []
    logical_total = 0
    stored_delta_total = 0
    for turn in range(1, 11):
        # Each turn appends new messages to a persistent growing ordinary-memory snapshot (~35 KB/turn -> ~350 KB).
        for step in range(40):
            entries.append({"turn": turn, "step": step, "text": f"entry-{turn}-{step}-" + ("abc123," * 120)})
        payload = json.dumps({"turn": turn, "messages": entries}, separators=(",", ":")).encode("utf-8")
        logical_total += len(payload)
        ref = tss.put_source(
            data, tid, f"source_handles/context_checkpoints/ordinary-memory-t{turn}.json",
            payload, category="context_checkpoints", source_id=f"ordinary-memory-t{turn}",
        )
        stored_delta_total += ref["stored_delta"]

    final_logical = len(payload)
    db_size = tss.container_path_for_task(data, tid).stat().st_size
    assert stored_delta_total < 2.0 * final_logical
    assert db_size < 2.5 * final_logical
    assert logical_total > 4 * final_logical


def test_artifacts_store_and_stream_route_checkpoints_into_container(tmp_path):
    data = tmp_path / "data"
    tid = "task-art"
    payload = b'{"checkpoint":1,"items":[1,2,3]}'
    ref = artifacts.store_actor_source_bytes(
        data, tid, category="context_checkpoints", source_id="ordinary-memory", data=payload, extension="json",
    )
    loose_dir = artifacts.task_artifacts_dir(data, tid, create=False) / "source_handles" / "context_checkpoints"
    assert not loose_dir.exists()
    assert tss.container_path_for_task(data, tid).is_file()
    assert artifacts.read_actor_source_bytes(data, tid, ref) == payload
    assert evidence_packs.handle_info(data, tid, ref["path"]) == {"size": len(payload), "sha256": ref["sha256"], "loose": False}
    assert tss.get_source_info(data, tid, ref["path"]) is not None
    assert artifacts.collect_task_artifact_records(data, tid) == []

    # Streaming checkpoint persistence also writes to sources.sqlite with no loose file left behind.
    stream_payload = b'{"streamed":true,"data":"' + (b"z" * 4096) + b'"}'
    s_ref = artifacts.stream_actor_source(
        data, tid, category="context_checkpoints", source_id="stream-cp", extension="json",
        fill=lambda sink: sink.write(stream_payload),
    )
    assert not (artifacts.task_artifacts_dir(data, tid, create=False) / s_ref["path"]).exists()
    assert artifacts.read_actor_source_bytes(data, tid, s_ref) == stream_payload


@pytest.mark.parametrize("linked", ["task_results", "task_folder"])
def test_symlinked_layout_writes_reads_lists_and_searches_container(tmp_path, monkeypatch, linked):
    from ouroboros import task_source_views as tsv
    from tests.test_task_download_confinement import _junction_or_link

    data, elsewhere, tid = tmp_path / "data", tmp_path / "elsewhere", "task-linked"
    elsewhere.mkdir()
    if linked == "task_results":
        data.mkdir()
        _junction_or_link(data / "task_results", elsewhere)
    else:
        (data / "task_results" / "artifacts").mkdir(parents=True)
        _junction_or_link(data / "task_results" / "artifacts" / tid, elsewhere)
    payload = b'{"turn":1,"text":"linked needle"}\n'
    ref = artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="cp-linked", data=payload, extension="json")
    assert artifacts.read_actor_source_bytes(data, tid, ref) == payload
    assert tss.get_source_bytes(data, tid, ref["path"]) == payload
    assert [row["path"] for row in tss.list_sources(data, tid)] == [ref["path"]]
    task_dir = data / "task_results" / "artifacts" / tid
    matches, *_rest = tsv.search_virtual_sources(task_dir, "linked needle", regex=False)
    assert [m.path for m in matches] == [task_dir / ref["path"]]
    # The mind's own file tools, through their public dispatch, find the checkpoint that exists only in the container.
    from ouroboros.tools.registry import ToolRegistry

    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    registry = ToolRegistry(repo_dir=repo, drive_root=data)
    registry.set_context(ToolContext(repo_dir=repo, drive_root=data, task_id=tid))
    assert not (task_dir / ref["path"]).exists()
    read = registry.execute("read_file", {"root": "artifact_store", "path": ref["path"]})
    assert "linked needle" in read, read
    listed = registry.execute("list_files", {"root": "artifact_store", "path": str(Path(ref["path"]).parent)})
    assert Path(ref["path"]).name in listed, listed
    tree = registry.execute("list_files", {"root": "artifact_store", "path": ".", "depth": 5})
    assert ref["path"] in tree, tree
    found = registry.execute("search_code", {"root": "artifact_store", "path": ".", "query": "linked needle"})
    assert f"{ref['path']}:1:" in found, found
    in_container = registry.execute("search_code", {"root": "artifact_store", "path": "source_handles/sources.sqlite", "query": "linked needle"})
    assert f"{ref['path']}:1:" in in_container, in_container
    assert not (task_dir / ref["path"]).exists()
    streamed = artifacts.stream_actor_source(data, tid, category="tool_results", source_id="tool-linked", extension="txt",
                                             fill=lambda sink: sink.write(b"tool output"))
    assert (task_dir / streamed["path"]).read_bytes() == b"tool output"
    assert artifacts.read_actor_source_bytes(data, tid, streamed) == b"tool output"
    # The rollback export for an older body, through the switch's own entry, follows the same link.
    from ouroboros import store_switch

    exported = store_switch._export_source_containers(data, check_space=True)
    assert exported["status"] == "restored" and not exported.get("skipped_containers"), exported
    assert (task_dir / ref["path"]).read_bytes() == payload
    assert (elsewhere / ("" if linked == "task_folder" else f"artifacts/{tid}/") / ref["path"]).read_bytes() == payload


def test_malformed_ledger_lines_are_skipped_and_a_retirement_line_still_hides_its_row(tmp_path):
    import hashlib

    from ouroboros import task_source_views as tsv

    data, tid = tmp_path / "data", "task-ledger"
    kept, gone = b'{"kept":1}\n', b'{"gone":2}\n'
    kept_rel, gone_rel = (f"source_handles/context_checkpoints/{hashlib.sha256(b).hexdigest()}.json" for b in (kept, gone))
    for rel, payload in ((kept_rel, kept), (gone_rel, gone)):
        tss.put_source(data, tid, rel, payload, category=tss.CHECKPOINT_CATEGORY, source_id=rel)
    gone_name, gone_sha = gone_rel.rsplit("/", 1)[1], hashlib.sha256(gone).hexdigest()
    ledger = ssr._ledger(data, tid)
    ledger.write_bytes(b"\xe2\x82 torn\n" + b'["not-an-object"]\n{"folder": "context_checkpoints"}\n{not json\n'
                       + json.dumps({"folder": "context_checkpoints", "name": gone_name, "sha256": gone_sha}).encode("utf-8") + b"\n")
    assert [line["name"] for line in ssr.retired_lines(data, tid)] == [gone_name]
    assert tsv.retired_keys(data, tid) == {("context_checkpoints", gone_name, gone_sha)}
    assert tsv.container_handle_bytes(data, tid, kept_rel) == kept
    assert tsv.container_handle_info(data, tid, kept_rel)["sha256"] == hashlib.sha256(kept).hexdigest()
    assert tsv.container_handle_bytes(data, tid, gone_rel) is None
    assert [name for name, _d in tsv.virtual_entries_at(data / "task_results" / "artifacts" / tid / "source_handles" / "context_checkpoints")] == [kept_rel.rsplit("/", 1)[1]]


def test_unreadable_container_is_not_packable_and_a_readable_one_is(tmp_path):
    import hashlib

    from ouroboros import task_source_views as tsv

    data = tmp_path / "data"
    payload = b'{"packable":1}\n'
    rel = f"source_handles/context_checkpoints/{hashlib.sha256(payload).hexdigest()}.json"
    for tid in ("task-readable", "task-broken"):
        tss.put_source(data, tid, rel, payload, category=tss.CHECKPOINT_CATEGORY, source_id=tid)
    assert tsv.container_has_packable_rows(data, "task-readable") is True
    assert tsv.has_packable_container(data / "task_results" / "artifacts" / "task-readable") is True
    tss.container_path_for_task(data, "task-broken").write_bytes(b"not a sqlite database" * 64)
    assert tsv.container_has_packable_rows(data, "task-broken") is False
    assert tsv.has_packable_container(data / "task_results" / "artifacts" / "task-broken") is False
    # The handle-name listing answers a damaged container with the readers' own (OSError, ValueError) classes.
    assert evidence_packs.packed_handle_names(data, "task-readable") == [rel.rsplit("/", 1)[1]]
    with pytest.raises((OSError, ValueError)) as unread:
        evidence_packs.packed_handle_names(data, "task-broken")
    assert not isinstance(unread.value, sqlite3.Error)


def test_a_container_search_reads_every_row_on_one_connection(tmp_path, monkeypatch):
    from ouroboros import store, task_source_views as tsv

    data, tid = tmp_path / "data", "task-one-search"
    for index in range(6):
        body = (f'{{"turn":{index},"text":"' + "w," * 500 + ("needle-six" if index == 5 else "") + '"}').encode("utf-8")
        tss.put_source(data, tid, f"source_handles/context_checkpoints/c{index}.json", body,
                       category="context_checkpoints", source_id=f"c{index}")
    opens: list = []
    real_connect = store.counted_connect
    monkeypatch.setattr(store, "counted_connect", lambda *a, **k: (opens.append(a[1]), real_connect(*a, **k))[1])
    matches, truncated, capped, deadline_hit, searched = tsv.search_container_sources(data, "needle-six", regex=False)
    assert [m.path.name for m in matches] == ["c5.json"] and searched == 6
    assert (truncated, capped, deadline_hit) == (False, False, False)
    assert len(opens) == 1


def test_regex_search_discloses_python_regex_on_container_sources(tmp_path, monkeypatch):
    from ouroboros import code_search_rg

    data, repo, tid = tmp_path / "data", tmp_path / "repo", "task-dialect"
    repo.mkdir()
    art_root = artifacts.task_artifacts_dir(data, tid, create=True)
    (art_root / "loose_note.txt").write_text("sample 47\n", encoding="utf-8")
    tss.put_source(data, tid, "workspace_residual/w/row.txt", b"sample 47\n", category="workspace_residual", source_id="w")
    ctx = ToolContext(repo_dir=repo, drive_root=data, task_id=tid)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    try:
        code_search_rg._rg_binary()
    except Exception:
        pytest.skip("ripgrep is not available on this host")
    regex_out = core._code_search(ctx, "[[:digit:]]+", root="artifact_store", regex=True)
    assert "loose_note.txt:1:" in regex_out
    assert "1 container/packed source(s) searched with Python regex" in regex_out
    literal_out = core._code_search(ctx, "sample 47", root="artifact_store")
    assert "loose_note.txt:1:" in literal_out and "workspace_residual/w/row.txt:1:" in literal_out
    assert "Python regex" not in literal_out and "(ripgrep)" in literal_out


def test_streaming_code_search_finds_virtual_checkpoint_without_materializing(tmp_path, monkeypatch):
    data = tmp_path / "data"
    repo = tmp_path / "repo"
    repo.mkdir()
    tid = "task-search"
    needle = "UNIQUE_STREAM_SEARCH_TOKEN_PR1"
    ref = artifacts.store_actor_source_bytes(
        data, tid, category="context_checkpoints", source_id="cp-search",
        data=json.dumps({"note": needle}).encode("utf-8"), extension="json",
    )
    ctx = ToolContext(repo_dir=repo, drive_root=data, task_id=tid)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))

    out_root = core._code_search(ctx, needle, root="artifact_store")
    assert f"{ref['path']}:1:" in out_root
    assert "stat_error" not in out_root
    out_dir = core._code_search(ctx, needle, path="source_handles/context_checkpoints", root="artifact_store")
    assert f"{Path(ref['path']).name}:1:" in out_dir or f"{ref['path']}:1:" in out_dir
    assert not (artifacts.task_artifacts_dir(data, tid, create=False) / ref["path"]).exists()

    # Virtual listing/reading covers both workspace_residual and packed archives without materializing,
    # emits truncation markers over max_entries, and ignores unrelated project sources.sqlite files.
    from ouroboros.tools import core_file_tools
    (repo / "sources.sqlite").write_bytes(b"SQLite format 3\0unrelated project db")
    assert f"{ref['path']}:1:" in core._code_search(ctx, needle, path=".", root="runtime_data")
    tss.put_source(data, tid, "workspace_residual/copy-1/manifest.json",
                   json.dumps({"token": "RESIDUAL_SEARCH_TOK"}).encode("utf-8"),
                   category="workspace_residual", source_id="res-1")
    art_root = artifacts.task_artifacts_dir(data, tid, create=False)
    listed_root = core_file_tools._list_dir(art_root, ".")
    assert "source_handles/" in listed_root and "workspace_residual/" in listed_root
    tree_out = core_file_tools._list_files(ctx, path=".", root="artifact_store", depth=3, include="*.json")
    assert "workspace_residual/copy-1/manifest.json" in tree_out and ref["path"] in tree_out
    res_bytes = core_file_tools._read_source_text(art_root / "workspace_residual/copy-1/manifest.json", {})
    assert "RESIDUAL_SEARCH_TOK" in res_bytes
    assert "workspace_residual/copy-1/manifest.json:1:" in core._code_search(ctx, "RESIDUAL_SEARCH_TOK", root="artifact_store")
    assert not (art_root / "workspace_residual").exists()

    # Exact-file search_code works even when a loose copy also sits on disk.
    loose_cp = art_root / ref["path"]
    loose_cp.parent.mkdir(parents=True, exist_ok=True)
    loose_cp.write_text(json.dumps({"note": needle}), encoding="utf-8")
    exact_out = core._code_search(ctx, needle, path=ref["path"], root="artifact_store")
    assert ":1:" in exact_out and needle in exact_out
    loose_cp.unlink()

    # Truncation marker over max_entries on virtual directory.
    for idx in range(4):
        tss.put_source(data, tid, f"source_handles/context_checkpoints/m-{idx}.json", b"{}",
                       category="context_checkpoints", source_id=f"m-{idx}")
    truncated_list = core_file_tools._list_dir(art_root, "source_handles/context_checkpoints", max_entries=2)
    assert truncated_list[-1] == "...(truncated at 2)"


@pytest.mark.parametrize("layout", ["task_drives", "headless_tasks"])
def test_search_from_a_child_drive_layout_folder_finds_its_container_checkpoint(tmp_path, monkeypatch, layout):
    data, repo = tmp_path / "data", tmp_path / "repo"
    repo.mkdir()
    if layout == "task_drives":
        drive, folders = data / "task_drives" / "child-1", ("task_drives", "task_drives/child-1", ".")
    else:
        drive = data / "state" / "headless_tasks" / "h-1" / "data"
        folders = ("state", "state/headless_tasks", "state/headless_tasks/h-1", ".")
    needle = f"CHILD_DRIVE_NEEDLE_{layout.upper()}"
    ref = artifacts.store_actor_source_bytes(drive, "task-child", category="context_checkpoints", source_id="cp-child",
                                             data=json.dumps({"note": needle}).encode("utf-8"), extension="json")
    assert not (drive / "task_results" / "artifacts" / "task-child" / ref["path"]).exists()
    ctx = ToolContext(repo_dir=repo, drive_root=data)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    for folder in folders:
        out = core._code_search(ctx, needle, path=folder, root="runtime_data")
        assert f"{ref['path']}:1:" in out, (folder, out)
    if os.name == "nt" or not hasattr(os, "geteuid") or os.geteuid() == 0:
        return  # the rest needs a folder this process cannot enter
    # A child whose result storage cannot be entered still answers with its loose files.
    (drive / "logs").mkdir()
    (drive / "logs" / "build.log").write_text(f"{needle} in a loose log\n", encoding="utf-8")
    (drive / "task_results").chmod(0)
    try:
        for folder in folders[:-1]:
            out = core._code_search(ctx, needle, path=folder, root="runtime_data")
            assert "logs/build.log:1:" in out and "TOOL_ERROR" not in out, (folder, out)
    finally:
        (drive / "task_results").chmod(0o755)


def test_retirement_vacuum_unlink_and_rollback_export(tmp_path):
    from ouroboros import task_source_views as tsv

    data = tmp_path / "data"
    tid = "task-retire"
    big_chunk = json.dumps({"pad": [("item", i) for i in range(6000)]}, separators=(",", ":")).encode("utf-8")
    ref = artifacts.store_actor_source_bytes(
        data, tid, category="context_checkpoints", source_id=f"owner-wait-{'a' * 32}", data=big_chunk, extension="json",
    )
    db_path = tss.container_path_for_task(data, tid)
    size_before = db_path.stat().st_size

    # Verify worked copy discovery inside sources.sqlite + _wait_attempt head reader.
    folder = artifacts.task_artifacts_dir(data, tid, create=False)
    assert ssr.holds_worked_copy(folder)
    assert len(ssr.worked_copies_in(folder)) == 1
    assert tsv.read_source_head(folder, ref["path"], 16) == big_chunk[:16]

    # Store-switch pending bytes and rollback export materialize cleanly.
    assert evidence_packs.pending_restore_bytes(data) == len(big_chunk)
    res = evidence_packs.restore_checkpoint_handles(data)
    assert res["handles"] == 1
    loose = folder / ref["path"]
    assert loose.read_bytes() == big_chunk
    loose.unlink()

    # Logical retirement drops spans & orphan pieces and shrinks/retains retired_note_for.
    assert tss.retire_source(data, tid, ref["path"], reason="completed", note="archived_ok")
    assert tss.get_source_bytes(data, tid, ref["path"]) is None
    assert db_path.stat().st_size <= size_before

    # Retiring an 8 MiB incompressible final source reclaims pages (< 10% of pre-retire size).
    import os as _os
    incomp = _os.urandom(8 * 1024 * 1024)
    tid_v = "task-vacuum"
    ref_v = tss.put_source(data, tid_v, "source_handles/context_checkpoints/big.bin", incomp, category="context_checkpoints", source_id="big")
    db_v = tss.container_path_for_task(data, tid_v)
    size_v_before = db_v.stat().st_size
    assert size_v_before > 8 * 1024 * 1024
    assert tss.retire_source(data, tid_v, ref_v["path"], reason="completed", note="reclaim")
    assert db_v.stat().st_size < size_v_before // 10, f"expected shrinkage from {size_v_before}, got {db_v.stat().st_size}"

    # Deleting last source row seals and unlinks sources.sqlite + sidecars cleanly.
    assert tss.delete_source(data, tid, ref["path"])
    assert not db_path.exists()
    assert not Path(f"{db_path}-wal").exists()


def test_compact_context_writes_ordinary_memory_as_compact_json():
    # Verify compact_context uses compact JSON separators (no indent spaces around ordinary-memory output).
    src_line = Path(compact_context.__file__).read_text(encoding="utf-8")
    assert 'separators=(",", ":")' in src_line


def test_read_file_virtual_zero_extraction_on_container_and_xz(tmp_path, monkeypatch):
    from ouroboros.tools import core_file_tools

    data, repo = tmp_path / "data", tmp_path / "repo"
    repo.mkdir()
    tid = "task-read-virtual"
    payload = b'{"virtual_token": "NO_DISK_EXTRACT"}\n'
    ref = artifacts.store_actor_source_bytes(
        data, tid, category="context_checkpoints", source_id="cp-v", data=payload, extension="json",
    )
    art_dir = artifacts.task_artifacts_dir(data, tid, create=False)
    loose = art_dir / ref["path"]
    assert not loose.exists()
    ctx = ToolContext(repo_dir=repo, drive_root=data, task_id=tid)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))

    out_art = core_file_tools._read_file(ctx, path=ref["path"], root="artifact_store")
    assert "NO_DISK_EXTRACT" in out_art and not loose.exists()
    rel_runtime = f"task_results/artifacts/{tid}/{ref['path']}"
    out_rt = core_file_tools._read_file(ctx, path=rel_runtime, root="runtime_data")
    assert "NO_DISK_EXTRACT" in out_rt and not loose.exists()

    # Now pack into .xz via PackSweep + pack_task and remove container row; _read_file still avoids loose extraction.
    from ouroboros import evidence_packer
    swp = evidence_packer.PackSweep(data)
    swp.unknown = False
    monkeypatch.setattr(evidence_packer, "plan_reader_proof", lambda *_a, **_k: None)
    pack_res = evidence_packs.pack_task(data, tid, sweep=swp)
    assert int(pack_res.get("packed") or 0) >= 1 or evidence_packs.has_packed_handle(data, tid, ref["path"])
    if tss.container_path_for_task(data, tid).exists():
        assert tss.delete_source(data, tid, ref["path"])
    assert not loose.exists()
    assert "NO_DISK_EXTRACT" in core_file_tools._read_file(ctx, path=ref["path"], root="artifact_store")
    assert not loose.exists()


def test_packed_copy_answers_every_reader_while_the_container_is_contended(tmp_path, monkeypatch):
    from ouroboros import evidence_packer, task_source_views as tsv
    from ouroboros.tools import core_file_tools

    data, repo, tid = tmp_path / "data", tmp_path / "repo", "task-contended"
    repo.mkdir()
    payload = b'{"packed_token": "XZ_ANSWERS"}\n'
    ref = artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="cp-c", data=payload, extension="json")
    swp = evidence_packer.PackSweep(data)
    swp.unknown = False
    monkeypatch.setattr(evidence_packer, "plan_reader_proof", lambda *_a, **_k: None)
    evidence_packs.pack_task(data, tid, sweep=swp)
    if tss.get_source_info(data, tid, ref["path"]) is not None:
        assert tss.delete_source(data, tid, ref["path"])
    assert evidence_packs._locate(data, task_id=tid, rel_path=ref["path"]) is not None
    tss.put_source(data, tid, ref["path"], payload, category=tss.CHECKPOINT_CATEGORY, source_id="cp-c")
    art_dir = artifacts.task_artifacts_dir(data, tid, create=False)
    vpath = art_dir / ref["path"]

    with monkeypatch.context() as mp:  # only the payload read is contended: search still finds the packed copy
        mp.setattr(tss, "_read_snapshot_chunks", lambda *_a, **_k: (_ for _ in ()).throw(tss.ContainerLockBusy("busy")))
        matches, *_rest = tsv.search_virtual_sources(art_dir, "XZ_ANSWERS", regex=False)
        assert [m.path for m in matches] == [vpath]

    def _busy(*_a, **_k):
        raise tss.ContainerLockBusy("container held by a writer")

    for name in ("get_source_info", "get_source_bytes", "list_sources", "_ro_conn"):
        monkeypatch.setattr(tss, name, _busy)
    assert evidence_packs.handle_bytes(data, tid, ref["path"]) == payload
    assert tsv.read_virtual_handle_bytes(vpath) == payload
    ctx = ToolContext(repo_dir=repo, drive_root=data, task_id=tid)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    assert "XZ_ANSWERS" in core_file_tools._read_file(ctx, path=ref["path"], root="artifact_store")
    assert evidence_packs.has_packed_handle(data, tid, ref["path"]) is True
    assert tsv.has_virtual_source(vpath) is True
    restored = evidence_packs.materialize_handle(data, tid, ref["path"])
    assert restored == vpath and restored.read_bytes() == payload
    restored.unlink()

    absent = "source_handles/context_checkpoints/absent-" + "0" * 64 + ".json"
    with pytest.raises(evidence_packs.EvidenceUnavailable):
        evidence_packs.has_packed_handle(data, tid, absent)
    with pytest.raises(evidence_packs.EvidenceUnavailable):
        evidence_packs.materialize_handle(data, tid, absent)
    with pytest.raises(evidence_packs.EvidenceUnavailable):
        tsv.read_virtual_handle_bytes(art_dir / absent)
    with pytest.raises(evidence_packs.EvidenceUnavailable):
        tsv.virtual_entries_at(art_dir / "source_handles" / "context_checkpoints")
    with contextlib.suppress(FileNotFoundError):
        (art_dir / "source_handles" / "context_checkpoints").rmdir()  # an emptied loose folder the packer may leave
    with pytest.raises(core_file_tools._ListingFailure, match="unavailable"):
        core_file_tools._list_dir(art_dir, "source_handles/context_checkpoints")
    (art_dir / "loose_note.txt").write_text("loose", encoding="utf-8")
    listed = core_file_tools._list_dir(art_dir, ".")
    assert "loose_note.txt" in listed and listed[-1].startswith("...(source container entries unavailable")


def test_anchored_read_reads_the_container_in_place(tmp_path, monkeypatch):
    import errno
    import os
    import tempfile

    from ouroboros import store, task_source_views as tsv

    data, tid = tmp_path / "data", "task-anchored"
    small = b'{"row":"three"}\n'
    ref = artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="cp-a", data=small, extension="json")
    tss.put_source(data, tid, "workspace_residual/big.bin", os.urandom(3 << 20), category="workspace_residual", source_id="big")

    def _enospc(*_a, **_k):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as mp:  # a full temp volume does not matter: nothing is copied
        for name in ("TemporaryDirectory", "mkstemp", "mkdtemp", "NamedTemporaryFile"):
            mp.setattr(tempfile, name, _enospc)
        assert evidence_packs.handle_bytes(data, tid, ref["path"], anchor=data) == small
        assert evidence_packs.handle_info(data, tid, ref["path"], anchor=data)["sha256"] == ref["sha256"]
    writer = sqlite3.connect(str(tss.container_path_for_task(data, tid)), isolation_level=None)
    try:  # a writer holding its transaction (and the rollback journal) does not turn the read into "busy"
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('probe', '1')")
        assert evidence_packs.handle_bytes(data, tid, ref["path"], anchor=data) == small
    finally:
        writer.execute("ROLLBACK")
        writer.close()
    outside = tmp_path / "other_anchor"
    outside.mkdir()
    with pytest.raises(PermissionError, match="escapes"):
        tsv.confined_container_handle(outside, data, tid, ref["path"])

    if os.name != "nt" and os.geteuid() != 0:  # a read-only directory on a lock-less volume is read in place too
        sh_dir = tss.container_path_for_task(data, tid).parent
        monkeypatch.setattr(evidence_packs, "index_tier", lambda _r: store.TIER_NAME)
        sh_dir.chmod(0o555)
        try:
            assert tsv.confined_container_handle(data, data, tid, ref["path"]) == small
            assert _sidecars(tss.container_path_for_task(data, tid)) == []
        finally:
            sh_dir.chmod(0o755)


def test_corrupt_shared_chunk_repair_and_streaming_memory(tmp_path):
    import hashlib
    import tracemalloc

    data, tid = tmp_path / "data", "task-repair"
    shared = b"SHARED_HEADER," * 12000  # > MAX_CHUNK_BYTES so seq=0 is pure shared chunk
    body_a = shared + b"TAIL_A," * 200
    body_b = shared + b"TAIL_B," * 200
    tss.put_source(data, tid, "source_handles/context_checkpoints/a.bin", body_a, category="context_checkpoints", source_id="a")
    tss.put_source(data, tid, "source_handles/context_checkpoints/b.bin", body_b, category="context_checkpoints", source_id="b")

    db_path = tss.container_path_for_task(data, tid)
    with sqlite3.connect(str(db_path)) as conn:
        sha_a = conn.execute("SELECT piece_sha FROM span WHERE rel_path = 'source_handles/context_checkpoints/a.bin' AND seq = 0").fetchone()[0]
        sha_b = conn.execute("SELECT piece_sha FROM span WHERE rel_path = 'source_handles/context_checkpoints/b.bin' AND seq = 0").fetchone()[0]
        assert sha_a == sha_b
        conn.execute("UPDATE piece SET payload = X'DEADBEEF' WHERE sha256 = ?", (sha_a,))
        conn.commit()
    with pytest.raises(ValueError):
        tss.get_source_bytes(data, tid, "source_handles/context_checkpoints/a.bin")

    # A duplicate write reuses the row without reading any piece back; reads still catch the damaged shared piece.
    decompressed: list = []
    real_decompress = tss._decompress_piece
    tss._decompress_piece, saved = (lambda *a, **k: (decompressed.append(1), real_decompress(*a, **k))[1]), tss._decompress_piece
    try:
        tss.put_source(data, tid, "source_handles/context_checkpoints/a.bin", body_a, category="context_checkpoints", source_id="a")
        tss.put_source(data, tid, "source_handles/context_checkpoints/c.bin", shared + b"TAIL_C," * 200, category="context_checkpoints", source_id="c")
    finally:
        tss._decompress_piece = saved
    assert decompressed == []
    for name in ("a.bin", "b.bin", "c.bin"):
        with pytest.raises(ValueError, match="piece failed sha256"):
            tss.get_source_bytes(data, tid, f"source_handles/context_checkpoints/{name}")

    # Streaming first chunk of ~2.5 MiB incompressible source allocates far below whole payload size.
    rng_bytes = b"".join(hashlib.sha256(i.to_bytes(4, "big")).digest() for i in range(80000))  # ~2.56 MB
    tss.put_source(data, tid, "workspace_residual/big.bin", rng_bytes, category="workspace_residual", source_id="big")
    tracemalloc.start()
    try:
        it = tss.iter_source_chunks(data, tid, "workspace_residual/big.bin")
        first_chunk = next(it)
        _cur, peak = tracemalloc.get_traced_memory()
        it.close()
    finally:
        tracemalloc.stop()
    assert len(first_chunk) > 0 and peak < 1_000_000


def test_partial_containers_concurrent_confined_reads_and_reserved_copy(tmp_path, monkeypatch):
    import threading
    from ouroboros import evidence_packer, store_switch

    data, repo = tmp_path / "data", tmp_path / "repo"
    repo.mkdir()
    z_db = tss.container_path_for_task(data, "t-zero")
    z_db.parent.mkdir(parents=True)
    z_db.write_bytes(b"")
    a_db = tss.container_path_for_task(data, "t-app")
    a_db.parent.mkdir(parents=True)
    with sqlite3.connect(str(a_db)) as c:
        c.execute(f"PRAGMA application_id = {tss._CONTAINER_APP_ID}")
        c.commit()

    # Global retirement hold & packer walk & rollback must never crash on 0-byte or app-id-only containers.
    assert ssr.holds_worked_copy(data / "task_results" / "artifacts" / "t-zero") is False
    assert ssr.holds_worked_copy(data / "task_results" / "artifacts" / "t-app") is True
    assert evidence_packer._task_loose(data, "t-app") is False  # an unreadable container is not re-queued every pass
    # 0-byte container reads as absent, repairs cleanly on checkpoint write, and never blocks store_switch or custody.
    assert tss.get_source_info(data, "t-zero", "source_handles/context_checkpoints/c.json") is None
    assert tss.list_sources(data, "t-zero") == []
    from ouroboros import task_custody
    z_drive = data / "task_drives" / "t-zdrv"
    (tss.container_path_for_task(z_drive, "t-zdrv").parent).mkdir(parents=True)
    tss.container_path_for_task(z_drive, "t-zdrv").write_bytes(b"")
    (z_drive / "task_results").mkdir(parents=True, exist_ok=True)
    (data / "task_results").mkdir(parents=True, exist_ok=True)
    from ouroboros.task_results import write_task_result
    write_task_result(data, "t-zdrv", "cancelled", result="done", child_drive_root=str(z_drive))
    write_task_result(z_drive, "t-zdrv", "cancelled", result="done")
    assert task_custody.settle_child_drive(data, "t-zdrv", z_drive, live=lambda _t: False)["status"] == "removed"
    monkeypatch.setattr(store_switch, "switch_needs", lambda *_a: {"facts": False, "money": False, "handles": False, "threads": False, "dialogue": False})
    monkeypatch.setattr(store_switch, "lacks_wake_chain_reader", lambda *_a: False)
    monkeypatch.setattr(store_switch, "lacks_bindings_reader", lambda *_a: False)
    monkeypatch.setattr(store_switch, "_target_file_bytes_probe", lambda *_a: ("absent", None))
    # An app-id-only corrupt container is skipped and recorded (left on disk), the switch proceeds; a 0-byte container
    # alone succeeds and later accepts writes.
    res_sw = store_switch.switch_or_reset(data, repo, target_sha="0" * 40, target_ref="HEAD", reason="t", door="ui_rollback", reset=lambda: (True, "ok"))
    assert res_sw[0] is True and a_db.exists()
    a_db.unlink()
    res_zero_sw = store_switch.switch_or_reset(data, repo, target_sha="0" * 40, target_ref="HEAD", reason="t", door="ui_rollback", reset=lambda: (True, "ok"))
    assert res_zero_sw[0] is True
    z_ref = artifacts.store_actor_source_bytes(data, "t-zero", category="context_checkpoints", source_id="z1", data=b'{"zero":1}', extension="json")
    assert tss.get_source_bytes(data, "t-zero", z_ref["path"]) == b'{"zero":1}'

    # Pre-upgrade user-named sources.sqlite stays listed/readable alongside source_handles/sources.sqlite & rollback.
    src_user = tmp_path / "sources.sqlite"
    src_user.write_bytes(b"SQLite format 3\0user")
    ctx_user = ToolContext(repo_dir=repo, drive_root=data, task_id="t-copy")
    rec = artifacts.copy_file_to_task_artifacts(ctx_user, src_user)
    assert rec is not None and Path(rec["path"]).name == "sources.sqlite"
    assert artifacts.artifact_store_path_block_reason(Path("source_handles/sources.sqlite")) != ""
    legacy_user = artifacts.task_artifacts_dir(data, "t-legacy-u") / "sources.sqlite"
    legacy_user.write_bytes(b"SQLite format 3\0legacy_user_db")
    listed_u = artifacts.collect_task_artifact_records(data, "t-legacy-u")
    assert any(r["name"] == "sources.sqlite" for r in listed_u)
    ctx_u = ToolContext(repo_dir=repo, drive_root=data, task_id="t-legacy-u")
    from ouroboros.tools.registry import ToolRegistry
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    reg_u = ToolRegistry(repo_dir=repo, drive_root=data)
    reg_u._ctx = ctx_u
    assert "legacy_user_db" in reg_u.execute("read_file", {"root": "artifact_store", "path": "sources.sqlite"})
    u_ref = artifacts.store_actor_source_bytes(data, "t-legacy-u", category="context_checkpoints", source_id="u1", data=b'{"u":1}', extension="json")
    assert tss.get_source_bytes(data, "t-legacy-u", u_ref["path"]) == b'{"u":1}'
    assert legacy_user.read_bytes() == b"SQLite format 3\0legacy_user_db"

    # Concurrent confined reads vs writer loop never leak raw sqlite3.Error.
    tid_r = "t-race"
    rel = "source_handles/context_checkpoints/race.json"
    tss.put_source(data, tid_r, rel, b'{"r":0}', category="context_checkpoints", source_id="r0")
    errors = []

    def writer():
        try:
            for i in range(15):
                tss.put_source(data, tid_r, rel, f'{{"r":{i}}}'.encode("utf-8"), category="context_checkpoints", source_id="r0")
        except Exception as exc:
            errors.append(exc)

    t = threading.Thread(target=writer)
    t.start()
    try:
        for _ in range(25):
            try:
                val = evidence_packs.handle_bytes(data, tid_r, rel, anchor=data)
                assert val is None or val.startswith(b'{"r":')
            except (evidence_packs.EvidenceUnavailable, evidence_packs.EvidenceCorrupt):
                pass
    finally:
        t.join(timeout=10)
    assert not errors


def test_registry_virtual_read_search_unlink_retry_and_corrupt_xz_repair(tmp_path, monkeypatch):
    import os
    from ouroboros import evidence_packer, store, task_source_export as tse, task_source_views as tsv
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.utils import utc_now_iso

    data, repo = tmp_path / "data", tmp_path / "repo"
    repo.mkdir()
    tid = "task-reg-v"
    payload = b'{"registry_token": "REG_ZERO_EXTRACT"}\n'
    ref = artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="reg1", data=payload, extension="json")
    with store.open_store(data, write=True) as txn:
        txn.store_task({"task_id": tid, "status": "completed", "_schema_version": 1, "updated_at": utc_now_iso()})
    loose = artifacts.task_artifacts_dir(data, tid, create=False) / ref["path"]
    ctx = ToolContext(repo_dir=repo, drive_root=data, task_id=tid)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    reg = ToolRegistry(repo_dir=repo, drive_root=data)
    reg._ctx = ctx

    # 1. Registry-dispatched read_file + search_code on container-only and xz-only handles NEVER extract loose files.
    out_r = reg.execute("read_file", {"root": "artifact_store", "path": ref["path"]})
    out_s = reg.execute("search_code", {"root": "artifact_store", "path": ref["path"], "query": "REG_ZERO_EXTRACT"})
    assert "REG_ZERO_EXTRACT" in out_r and "REG_ZERO_EXTRACT" in out_s and not loose.exists()

    with evidence_packer.pack_sweep(data) as swp:
        swp.unknown = False
        monkeypatch.setattr(evidence_packer, "plan_reader_proof", lambda *_a, **_k: None)
        evidence_packs.pack_task(data, tid, sweep=swp)
    assert not tss.container_path_for_task(data, tid).exists()
    out_r_xz = reg.execute("read_file", {"root": "artifact_store", "path": ref["path"]})
    out_s_xz = reg.execute("search_code", {"root": "artifact_store", "path": ref["path"], "query": "REG_ZERO_EXTRACT"})
    assert "REG_ZERO_EXTRACT" in out_r_xz and "REG_ZERO_EXTRACT" in out_s_xz and not loose.exists()

    # 2. store_checkpoint_if_absent repairs corrupt .xz member when .members.json exists without container row.
    xz_file = evidence_packs.packs_dir(data) / evidence_packs.pack_name(tid, 1)
    assert xz_file.is_file()
    orig_xz = xz_file.read_bytes()
    xz_file.write_bytes(b"corrupt_xz")
    tsv.store_checkpoint_if_absent(data, tid, ref["path"], payload, source_id="reg1", fence=lambda: None)
    assert tss.get_source_bytes(data, tid, ref["path"]) == payload
    xz_file.write_bytes(orig_xz)

    # 3. unlink_pending='1' retry in pack_task + container_has_packable_rows when _connect returns None.
    with monkeypatch.context() as mp:
        mp.setattr(tss, "_unlink_with_retry", lambda *_a, **_k: False)
        with evidence_packer.pack_sweep(data) as swp2:
            swp2.unknown = False
            r1 = evidence_packs.pack_task(data, tid, sweep=swp2)
    assert r1.get("busy", 0) >= 1 and tss.container_path_for_task(data, tid).exists()
    assert tsv.container_has_packable_rows(data, tid) is True
    with evidence_packer.pack_sweep(data) as swp3:
        swp3.unknown = False
        r2 = evidence_packs.pack_task(data, tid, sweep=swp3)
    assert r2.get("unlinked", 0) >= 1 and not tss.container_path_for_task(data, tid).exists()
    monkeypatch.setattr(tss, "_connect", lambda *_a, **_k: None)
    fake_db = tss.container_path_for_task(data, "t-gone")
    fake_db.parent.mkdir(parents=True, exist_ok=True)
    fake_db.write_bytes(b"x")
    assert tsv.container_has_packable_rows(data, "t-gone") is False

    # 4. strict _iter_task_containers yields a task folder it cannot enter (its caller skips and records it);
    #    the non-strict walk passes over it.
    if os.name != "nt" and os.geteuid() != 0:
        sh_p = artifacts.task_artifacts_dir(data, "t-perm") / "source_handles"
        sh_p.mkdir(parents=True)
        sh_p.chmod(0o000)
        try:
            assert "t-perm" in [tid for _r, tid, _p in tse._iter_task_containers((data,), strict=True)]
            assert "t-perm" not in [tid for _r, tid, _p in tse._iter_task_containers((data,))]
        finally:
            sh_p.chmod(0o755)


def test_fences_locks_repairs_piece_classification_and_vacuum_followup(tmp_path, monkeypatch):
    import os as _os, sqlite3, threading, time
    from ouroboros import delegate_output, observability, task_custody, task_finalization, task_source_export as tse, task_source_views as tsv
    from ouroboros.utils import write_bytes_atomic

    data = tmp_path / "data"

    # 1. Fence closing after lock wait or after row 1 of merge raises PublicationClosed and stores nothing.
    child = data / "task_drives" / "child-fence"
    tid_f = "task-fence"
    r1 = artifacts.store_actor_source_bytes(child, tid_f, category="context_checkpoints", source_id="f1", data=b"one", extension="txt")
    r2 = artifacts.store_actor_source_bytes(child, tid_f, category="context_checkpoints", source_id="f2", data=b"two", extension="txt")
    wait_closed = [False]
    real_cl = tss._container_lock

    @contextlib.contextmanager
    def close_during_lock(db_path, **kwargs):
        with real_cl(db_path, **kwargs):
            wait_closed[0] = True
            yield

    with monkeypatch.context() as mp, task_custody.publication_fence(lambda: wait_closed[0]):
        mp.setattr(tss, "_container_lock", close_during_lock)
        with pytest.raises(task_custody.PublicationClosed):
            tss.put_source(data, "task-wait-fence", "source_handles/context_checkpoints/w.txt", b"w", category="context_checkpoints", source_id="w")
    assert tss.get_source_bytes(data, "task-wait-fence", "source_handles/context_checkpoints/w.txt") is None

    with task_custody.publication_fence(lambda: tss.get_source_bytes(data, tid_f, r1["path"]) is not None):
        with pytest.raises(task_custody.PublicationClosed):
            tse.merge_child_container(data, child, tid_f)
    assert tss.get_source_bytes(data, tid_f, r1["path"]) == b"one"
    assert tss.get_source_bytes(data, tid_f, r2["path"]) is None

    # 2. Child writer vs settlement holding task_custody_lock never deadlocks on lock order.
    child_l = data / "task_drives" / "child-lock"
    tid_l = "task-lock-order"
    artifacts.store_actor_source_bytes(child_l, tid_l, category="context_checkpoints", source_id="init", data=b"seed", extension="txt")
    entered, w_err = threading.Event(), []

    def child_writer():
        try:
            assert entered.wait(5)
            artifacts.store_actor_source_bytes(child_l, tid_l, category="context_checkpoints", source_id="w2", data=b"from-writer", extension="txt")
        except BaseException as exc:
            w_err.append(exc)

    th = threading.Thread(target=child_writer)
    with task_custody.task_custody_lock(data, tid_l):
        th.start()
        entered.set()
        time.sleep(0.05)  # writer waits on task_custody_lock first, NOT _db_lock
        assert tse.merge_child_container(data, child_l, tid_l) == 1
    th.join(timeout=5)
    assert not th.is_alive()
    assert not w_err

    # 3. loose=True writes physical loose file even when bytes already exist in container.
    existing = b"already-in-sqlite"
    r_ex = artifacts.store_actor_source_bytes(data, "task-loose", category="context_checkpoints", source_id="pe", data=existing, extension="txt")
    loose_p = artifacts.task_artifacts_dir(data, "task-loose") / r_ex["path"]
    assert not loose_p.exists()
    r_loose = artifacts.store_actor_source_bytes(data, "task-loose", category="context_checkpoints", source_id="pe", data=existing, extension="txt", loose=True)
    assert loose_p.is_file() and loose_p.read_bytes() == existing and r_loose == r_ex

    # 4. Damaged legacy loose checkpoint is repaired into container from incoming bytes; corrupt SQLite fails closed.
    tid_rep = "task-rep-loose"
    good = b"known-good-repair-bytes"
    ref_rep = artifacts.actor_source_reference(category="context_checkpoints", source_id="rep", data=good, extension="json")
    bad_loose = artifacts.task_artifacts_dir(data, tid_rep) / ref_rep["path"]
    write_bytes_atomic(bad_loose, b"corrupt-legacy-loose")
    tsv.store_checkpoint_if_absent(data, tid_rep, ref_rep["path"], good, source_id="rep", fence=lambda: None)
    assert tss.get_source_bytes(data, tid_rep, ref_rep["path"]) == good
    bad_db = tss.container_path_for_task(data, "task-corrupt-db")
    bad_db.parent.mkdir(parents=True, exist_ok=True)
    bad_db.write_bytes(b"not a valid sqlite database at all")
    with pytest.raises(OSError) as refused:  # the write is unavailable, with the readers' own class
        tsv.store_checkpoint_if_absent(data, "task-corrupt-db", ref_rep["path"], good, source_id="rep", fence=lambda: None)
    assert isinstance(refused.value.__cause__, sqlite3.DatabaseError)

    # 5. Real piece damage (bit flip, bad codec, missing piece) -> source_identity_mismatch / digest_mismatch.
    for idx_p, sql_stmt in enumerate((
        "UPDATE piece SET payload = X'DEADBEEF'",
        "UPDATE piece SET codec = 'bogus'",
        "DELETE FROM piece",
    )):
        tid_p = f"task-piece-dmg-{idx_p}"
        r_p = artifacts.store_actor_source_bytes(data, tid_p, category="context_checkpoints", source_id="dmg", data=b"piece-integrity-body", extension="txt")
        conn = sqlite3.connect(tss.container_path_for_task(data, tid_p), isolation_level=None)
        conn.execute(sql_stmt)
        conn.close()
        res_obs = {"task_id": tid_p, "completion_observations": {"source_ref": r_p}}
        assert task_finalization.completion_source_projection(data, tid_p, res_obs)["reason"] == "source_identity_mismatch"
        del_res = {"delegate_terminal_reconciliation": {"terminal_runs": [{"run_id": "r1", "staged_output": {**r_p, "task_id": tid_p, "complete": True}}]}}
        assert delegate_output.delegated_output_source_projection(data, del_res, r_p["sha256"])["reason"] == "source_identity_mismatch"
        with pytest.raises(ValueError) as exc_info:
            artifacts.read_actor_source_bytes(data, tid_p, r_p)
        assert observability._task_source_failure_reason(exc_info.value) == "digest_mismatch"

    # 6. Multi-pass bounded vacuum_pending_container follow-up.
    tid_vac = "task-vac-multi"
    ref_vm = tss.put_source(data, tid_vac, "source_handles/context_checkpoints/mv.bin", _os.urandom(512 * 1024), category="context_checkpoints", source_id="mv")
    db_vm = tss.container_path_for_task(data, tid_vac)
    c_vm = tss._connect(db_vm, create=False)
    c_vm.execute("BEGIN IMMEDIATE")
    c_vm.execute("UPDATE source SET retired_at = 'now', retired_reason = 'test' WHERE rel_path = ?", (ref_vm["path"],))
    c_vm.execute("DELETE FROM span WHERE rel_path = ?", (ref_vm["path"],))
    tss._delete_orphan_pieces(c_vm)
    c_vm.execute("COMMIT")
    assert tss._vacuum_container(c_vm, max_pages=10) is False
    c_vm.close()
    assert tsv.container_has_packable_rows(data, tid_vac) is True
    assert tss.vacuum_pending_container(db_vm, max_pages=4096) is True
    assert tsv.container_has_packable_rows(data, tid_vac) is False


def test_fencing_vacuum_pending_loose_repair_and_confinement(tmp_path, monkeypatch):
    """Pre-mkdir fence, vacuum_pending meta, loose repair unlink, zero-decomp verify, and confined export."""
    import hashlib, os as _os, sqlite3
    from ouroboros import evidence_packs, task_custody, task_source_export as tse, task_source_views as tsv

    data = tmp_path / "data"

    # 1. Closed publication fence before _connect(create=True) prevents mkdir / container creation.
    tid_mk = "task-fence-mkdir"
    db_mk = tss.container_path_for_task(data, tid_mk)
    with task_custody.publication_fence(lambda: True):
        with pytest.raises(task_custody.PublicationClosed):
            tss.put_source(data, tid_mk, "source_handles/context_checkpoints/m.txt", b"m", category="context_checkpoints", source_id="m")
    assert not db_mk.parent.exists()

    # 2. retire_source and delete_source mark vacuum_pending='1' inside the commit even if incremental vacuum fails.
    tid_vp = "task-vp"
    r1 = tss.put_source(data, tid_vp, "workspace_residual/a.bin", _os.urandom(128 * 1024), category="workspace_residual", source_id="a")
    r2 = tss.put_source(data, tid_vp, "workspace_residual/b.bin", _os.urandom(128 * 1024), category="workspace_residual", source_id="b")
    r3 = tss.put_source(data, tid_vp, "workspace_residual/c.bin", _os.urandom(16 * 1024), category="workspace_residual", source_id="c")
    db_vp = tss.container_path_for_task(data, tid_vp)
    with monkeypatch.context() as mp:
        mp.setattr(tss, "_vacuum_container", lambda *_a, **_k: (_ for _ in ()).throw(sqlite3.OperationalError("busy")))
        assert tss.retire_source(data, tid_vp, r1["path"], reason="completed", note="ok") is True
        with sqlite3.connect(db_vp) as vc:
            assert vc.execute("SELECT value FROM meta WHERE key = 'vacuum_pending'").fetchone() == ("1",)
        assert tss.delete_source(data, tid_vp, r2["path"]) is True
    assert r3["path"] and tsv.container_has_packable_rows(data, tid_vp) is True
    assert tss.vacuum_pending_container(db_vp, max_pages=4096) is True
    assert tsv.container_has_packable_rows(data, tid_vp) is False

    # 3. store_checkpoint_if_absent writes the good bytes to the container beside a corrupt legacy loose file.
    tid_lr = "task-loose-repair"
    rel_lr = "source_handles/context_checkpoints/owner-wait-lr.json"
    loose_lr = evidence_packs._handle_path(data, tid_lr, rel_lr)
    loose_lr.parent.mkdir(parents=True, exist_ok=True)
    loose_lr.write_bytes(b'{"corrupt": ')
    good_lr = b'{"repaired": true}\n'
    tsv.store_checkpoint_if_absent(data, tid_lr, rel_lr, good_lr, source_id="lr", fence=lambda: None)
    assert tss.get_source_bytes(data, tid_lr, rel_lr) == good_lr

    # 4. verify_virtual_retained_handle validates sha256 without decompressing piece payloads.
    digest_lr = hashlib.sha256(good_lr).hexdigest()
    target_lr = artifacts.task_artifacts_dir(data, tid_lr, create=False) / rel_lr
    decomp = []
    real_decomp = tss._decompress_piece
    with monkeypatch.context() as mp:
        mp.setattr(tss, "_decompress_piece", lambda *a, **kw: decomp.append(1) or real_decomp(*a, **kw))
        assert tsv.verify_virtual_retained_handle(data, tid_lr, rel_lr, digest_lr, target_lr) == target_lr
    assert decomp == []
    with pytest.raises(ValueError, match="sha256"):
        tsv.verify_virtual_retained_handle(data, tid_lr, rel_lr, "0" * 64, target_lr)

    # A damaged loose copy is not removed on write: the rollback sizing and export skip that container until it goes.
    with pytest.raises(ValueError, match="conflicting loose file"):
        tse._container_pending_bytes(data, tid_lr, tss.container_path_for_task(data, tid_lr), (tss.CHECKPOINT_CATEGORY,))
    assert tse.container_pending_restore_bytes([data]) >= 0
    loose_lr.unlink()

    # 5. Residual rows are outside the rollback export; sized for all categories, a link below the task folder is refused.
    if hasattr(_os, "symlink"):
        tid_sym = "task-export-sym"
        tss.put_source(data, tid_sym, "workspace_residual/sub/file.txt", b"safe", category="workspace_residual", source_id="s")
        outside = tmp_path / "outside"
        outside.mkdir()
        task_dir = artifacts.task_artifacts_dir(data, tid_sym, create=True)
        (task_dir / "workspace_residual").mkdir(parents=True, exist_ok=True)
        (task_dir / "workspace_residual" / "sub").symlink_to(outside)
        sym_db = tss.container_path_for_task(data, tid_sym)
        assert tse._container_pending_bytes(data, tid_sym, sym_db, (tss.CHECKPOINT_CATEGORY,)) == 0
        with pytest.raises(ValueError, match="unsafe"):
            tse._container_pending_bytes(data, tid_sym, sym_db, None)
        report = {"packs": 0, "handles": 0, "bytes": 0}
        tse.materialize_containers_for_older_body([data], report)
        assert tid_sym not in [item["task_id"] for item in report.get("skipped_containers", [])]
        assert list(outside.iterdir()) == []

    # 6. A corrupt loose copy beside a verified container row: the write reuses the row and reads answer from it.
    tid_retry = "task-repair-retry"
    good_retry = b'{"ok": "repaired"}\n'
    sha_retry = hashlib.sha256(good_retry).hexdigest()
    rel_retry = f"source_handles/context_checkpoints/owner-wait-{sha_retry}.json"
    tss.put_source(data, tid_retry, rel_retry, good_retry, category="context_checkpoints", source_id="retry")
    corrupt_loose = evidence_packs._handle_path(data, tid_retry, rel_retry)
    corrupt_loose.parent.mkdir(parents=True, exist_ok=True)
    corrupt_loose.write_bytes(b'{"corrupt_interrupted": ')
    stored_at = tss.get_source_info(data, tid_retry, rel_retry)["stored_at"]
    tsv.store_checkpoint_if_absent(data, tid_retry, rel_retry, good_retry, source_id="retry", fence=lambda: None)
    assert tss.get_source_info(data, tid_retry, rel_retry)["stored_at"] == stored_at  # reused, not rewritten
    assert evidence_packs.handle_bytes(data, tid_retry, rel_retry) == good_retry


def test_container_export_merge_and_views_edge_cases(tmp_path: Path, monkeypatch):
    import os as _os, sqlite3, threading
    from ouroboros import evidence_packs, task_source_export as tse, task_source_store as tss, task_source_views as tsv

    data = tmp_path / "data"

    # 1. Dual-corrupt (corrupt container row + corrupt loose checkpoint): the write replaces the container row.
    tid_dual = "task-dual-corrupt"
    rel_dual = "source_handles/context_checkpoints/owner-wait-dual.json"
    good_dual = b'{"dual": "healed"}\n'
    tss.put_source(data, tid_dual, rel_dual, b"stale", category="context_checkpoints", source_id="dual-bad")
    db_dual = tss.container_path_for_task(data, tid_dual)
    with sqlite3.connect(db_dual) as conn:
        conn.execute("UPDATE piece SET payload = X'DEADBEEF'")
        conn.commit()
    loose_dual = evidence_packs._handle_path(data, tid_dual, rel_dual)
    loose_dual.parent.mkdir(parents=True, exist_ok=True)
    loose_dual.write_bytes(b'{"corrupt_loose": ')
    tsv.store_checkpoint_if_absent(data, tid_dual, rel_dual, good_dual, source_id="dual-fix", fence=lambda: None)
    assert tss.get_source_bytes(data, tid_dual, rel_dual) == good_dual

    # 3. A symlinked task_results is followed and refuses nothing (its target here holds no container).
    if hasattr(_os, "symlink"):
        sym_root = tmp_path / "sym_tr_root"
        sym_root.mkdir()
        target_tr = tmp_path / "outside_tr"
        target_tr.mkdir()
        (sym_root / "task_results").symlink_to(target_tr)
        assert list(tse._iter_task_containers([sym_root], strict=True)) == []
        sym_report = {"packs": 0, "handles": 0, "bytes": 0}
        tse.materialize_containers_for_older_body([sym_root], sym_report)
        assert sym_report == {"packs": 0, "handles": 0, "bytes": 0}

    # 4. _container_lock enforces bounded timeout across competing threads via ContainerLockBusy.
    tid_lock = "task-lock-busy"
    tss.put_source(data, tid_lock, "workspace_residual/x.txt", b"x", category="workspace_residual", source_id="lk")
    db_lock = tss.container_path_for_task(data, tid_lock)
    entered, release = threading.Event(), threading.Event()
    errors: list[Exception] = []

    def _holder():
        with tss._container_lock(db_lock, timeout_sec=5.0):
            entered.set()
            release.wait(timeout=5.0)

    def _contender():
        entered.wait(timeout=5.0)
        try:
            with tss._container_lock(db_lock, timeout_sec=0.05):
                pass
        except Exception as exc:
            errors.append(exc)

    t1, t2 = threading.Thread(target=_holder), threading.Thread(target=_contender)
    t1.start()
    t2.start()
    t2.join(timeout=2.0)
    release.set()
    t1.join(timeout=2.0)
    assert len(errors) == 1 and isinstance(errors[0], tss.ContainerLockBusy)


def test_merge_conflict_retired_preservation_and_namespace(tmp_path, monkeypatch):
    from ouroboros import artifacts, task_source_export as tse

    canonical = tmp_path / "canonical"
    child = tmp_path / "child"
    canonical.mkdir()
    child.mkdir()
    tid = "t-merge"

    # 1. Retired checkpoint on canonical stays retired when merged from child with matching payload.
    cp_bytes = b'{"checkpoint": "retired"}\n'
    cp_rel = "source_handles/context_checkpoints/cp-1.json"
    tss.put_source(canonical, tid, cp_rel, cp_bytes, category=tss.CHECKPOINT_CATEGORY, source_id="cp1")
    assert tss.retire_source(canonical, tid, cp_rel, reason="packed") is True
    tss.put_source(child, tid, cp_rel, cp_bytes, category=tss.CHECKPOINT_CATEGORY, source_id="cp1-child")

    # 2. Differing residual content at same rel_path redirects deterministically instead of clobbering canonical.
    res_rel = "workspace_residual/copy-1/manifest.json"
    tss.put_source(canonical, tid, res_rel, b'{"owner": "canonical"}\n', category="workspace_residual", source_id="c-res")
    child_res = b'{"owner": "child-newer"}\n'
    tss.put_source(child, tid, res_rel, child_res, category="workspace_residual", source_id="ch-res")

    merged = tse.merge_child_container(canonical, child, tid)
    assert merged == 1
    cp_info = tss.get_source_info(canonical, tid, cp_rel, include_retired=True)
    assert cp_info is not None and cp_info["retired_at"] is not None
    assert tss.get_source_bytes(canonical, tid, res_rel) == b'{"owner": "canonical"}\n'
    conflicts = [r for r in tss.list_sources(canonical, tid) if r["path"].startswith("workspace_residual/conflicts/")]
    assert len(conflicts) == 1 and tss.get_source_bytes(canonical, tid, conflicts[0]["path"]) == child_res
    assert tse.merge_child_container(canonical, child, tid) == 0

    # 3. Invalid container namespaces / reserved names are rejected on merge and export.
    bad_child = tmp_path / "bad_child"
    bad_child.mkdir()
    tss.put_source(bad_child, tid, "source_handles/sources.sqlite", b"bad", category="workspace_residual", source_id="bad")
    with pytest.raises(ValueError, match="reserved source container path"):
        tse.merge_child_container(canonical, bad_child, tid)
    with pytest.raises(evidence_packs.EvidenceCorrupt, match="reserved source container path"):
        tse._materialize_container_rows(bad_child, tid, tss.container_path_for_task(bad_child, tid),
                                        {"packs": 0, "handles": 0, "bytes": 0}, categories=None)
    with pytest.raises(ValueError, match="checkpoint path outside"):
        tse.validate_container_namespace("workspace_residual/cp.json", tss.CHECKPOINT_CATEGORY)
    with pytest.raises(ValueError, match="unsupported container category"):
        tse.validate_container_namespace("workspace_residual/x.json", "other_cat")

    # 4. Mixed-case source_handles/sources.sqlite is refused by artifact_store_path_block_reason.
    from ouroboros import config

    with monkeypatch.context() as mp:
        mp.setattr(config, "get_runtime_mode", lambda: "restricted")
        base_art = artifacts.task_artifacts_dir(canonical, tid, create=False)
        reason = artifacts.artifact_store_path_block_reason(base_art / "SOURCE_HANDLES" / "Sources.SQLite", base_path=base_art)
        assert "reserved" in reason


def test_store_export_and_confined_regressions(tmp_path, monkeypatch):
    import contextlib
    import errno
    import os
    import stat
    from ouroboros import artifacts, config, confined_files as cf, saved_state_retirement as ssr, task_source_export as tse

    canonical = tmp_path / "canonical"
    child = tmp_path / "child"
    canonical.mkdir()
    child.mkdir()

    # 1. Residual conflict manifest remaps both blobs and receipt consistently.
    tid_c = "t-conflict"
    tss.put_source(canonical, tid_c, "workspace_residual/copy-a/manifest.json", b'{"schema":1,"files":{}}\n', category="workspace_residual", source_id="c-man")
    tss.put_source(child, tid_c, "workspace_residual/copy-a/blobs/h1-app.py", b"print('hi')\n", category="workspace_residual", source_id="ch-blob")
    tss.put_source(child, tid_c, "workspace_residual/copy-a/residual_receipt.json", b'{"schema":1,"released_ignored":[]}\n', category="workspace_residual", source_id="ch-rec")
    ch_man = {"schema": 1, "source_tag": "copy-a", "files": {"app.py": {"type": "file", "blob": "workspace_residual/copy-a/blobs/h1-app.py"}}}
    tss.put_source(child, tid_c, "workspace_residual/copy-a/manifest.json", json.dumps(ch_man).encode("utf-8"), category="workspace_residual", source_id="ch-man")
    assert tse.merge_child_container(canonical, child, tid_c) == 3
    c_rows = [r for r in tss.list_sources(canonical, tid_c) if r["path"].startswith("workspace_residual/conflicts/")]
    c_manifests = [r for r in c_rows if r["path"].endswith("/manifest.json")]
    c_blobs = [r for r in c_rows if r["path"].endswith("/blobs/h1-app.py")]
    c_receipts = [r for r in c_rows if r["path"].endswith("/residual_receipt.json")]
    assert len(c_manifests) == 1 and len(c_blobs) == 1 and len(c_receipts) == 1
    remapped_man = json.loads(tss.get_source_bytes(canonical, tid_c, c_manifests[0]["path"]).decode("utf-8"))
    assert remapped_man["files"]["app.py"]["blob"] == c_blobs[0]["path"]
    assert tss.get_source_bytes(canonical, tid_c, c_blobs[0]["path"]) == b"print('hi')\n"

    # Checkpoint conflict remaps child checkpoint without mutating lookup key in child_db.
    cp_conf_rel = "source_handles/context_checkpoints/cp-conflict.json"
    tss.put_source(canonical, tid_c, cp_conf_rel, b'{"canonical":true}\n', category=tss.CHECKPOINT_CATEGORY, source_id="c-cp")
    tss.put_source(child, tid_c, cp_conf_rel, b'{"child":true}\n', category=tss.CHECKPOINT_CATEGORY, source_id="ch-cp")
    assert tse.merge_child_container(canonical, child, tid_c) == 1
    assert tss.get_source_bytes(canonical, tid_c, cp_conf_rel) == b'{"canonical":true}\n'
    cp_conflicts = [r for r in tss.list_sources(canonical, tid_c) if r["path"].startswith("source_handles/context_checkpoints/conflicts/")]
    assert len(cp_conflicts) == 1 and tss.get_source_bytes(canonical, tid_c, cp_conflicts[0]["path"]) == b'{"child":true}\n'

    # 2. delete_source preserves retired tombstones; retirement ledger blocks post-unlink resurrection.
    tid_ret = "t-retire"
    cp1 = "source_handles/context_checkpoints/cp-keep-tombstone.json"
    res1 = "workspace_residual/tmp/one.txt"
    tss.put_source(canonical, tid_ret, cp1, b'{"retired":1}\n', category=tss.CHECKPOINT_CATEGORY, source_id="cp1")
    tss.put_source(canonical, tid_ret, res1, b"res", category="workspace_residual", source_id="r1")
    assert tss.retire_source(canonical, tid_ret, cp1, reason="packed") is True
    assert tss.delete_source(canonical, tid_ret, res1) is True
    db_ret = tss.container_path_for_task(canonical, tid_ret)
    assert db_ret.exists()
    assert tss.get_source_info(canonical, tid_ret, cp1, include_retired=True)["retired_at"] is not None
    cp2 = "source_handles/context_checkpoints/cp-ledger-only.json"
    tss.put_source(canonical, tid_ret, cp2, b'{"retired":2}\n', category=tss.CHECKPOINT_CATEGORY, source_id="cp2")
    ssr._append_line(ssr._ledger(canonical, tid_ret), {"folder": "context_checkpoints", "name": "cp-ledger-only.json"})
    db_ret.unlink()
    tss.put_source(child, tid_ret, cp2, b'{"retired":2}\n', category=tss.CHECKPOINT_CATEGORY, source_id="cp2-child")
    assert tse.merge_child_container(canonical, child, tid_ret) == 0
    assert tss.get_source_bytes(canonical, tid_ret, cp2) is None

    # 3. A new task folder's entry is synced when it is created (SQLite syncs the journal's directory itself on the
    #    first commit), and an fsync EIO propagates.
    synced: list[Path] = []
    real_fsync = tss.fsync_folder
    with monkeypatch.context() as mp:
        mp.setattr(tss, "fsync_folder", lambda p: (synced.append(Path(p)), real_fsync(p)))
        tss.put_source(canonical, "t-ancestors", "workspace_residual/a/b.txt", b"ok", category="workspace_residual", source_id="anc")
    assert any(p.name == "t-ancestors" for p in synced)
    with monkeypatch.context() as mp:
        def _fail_eio(p):
            raise OSError(errno.EIO, "simulated disk error", str(p))
        mp.setattr(tss, "fsync_folder", _fail_eio)
        with pytest.raises(OSError) as exc_eio:
            tss.put_source(canonical, "t-eio", "workspace_residual/a/b.txt", b"fail", category="workspace_residual", source_id="eio")
        assert exc_eio.value.errno == errno.EIO

    # 4. A symlinked task artifact dir is followed by discovery (its target holds no container); broken child DB symlink refused.
    if hasattr(os, "symlink"):
        sym_root = tmp_path / "sym_root"
        (sym_root / "task_results" / "artifacts").mkdir(parents=True)
        outside = tmp_path / "outside_target"
        outside.mkdir()
        (sym_root / "task_results" / "artifacts" / "t-sym").symlink_to(outside)
        assert list(tse._iter_task_containers([sym_root], strict=True)) == []

        bad_child_sym = tmp_path / "bad_child_sym"
        c_db_dir = bad_child_sym / "task_results" / "artifacts" / "t-broken-db" / "source_handles"
        c_db_dir.mkdir(parents=True)
        (c_db_dir / "sources.sqlite").symlink_to(tmp_path / "nonexistent_target.sqlite")
        with pytest.raises((OSError, PermissionError, ValueError), match="unsafe child source container|symlink"):
            tse.merge_child_container(canonical, bad_child_sym, "t-broken-db")


    # 5. 240-byte long filename exports via bounded atomic_temp_path without ENAMETOOLONG.
    tid_long = "t-longname"
    long_leaf = "x" * 240 + ".txt"
    long_rel = f"workspace_residual/long/{long_leaf}"
    tss.put_source(canonical, tid_long, long_rel, b"long-ok", category="workspace_residual", source_id="lng")
    assert _export_task(canonical, tid_long) == 1
    assert (artifacts.task_artifacts_dir(canonical, tid_long, create=False) / long_rel).read_bytes() == b"long-ok"

    # 6. Reserved manifest/ledger names and nested sources.sqlite/<file>; Win32 confined write mock.
    for bad_rel, cat, art_rel in (
        ("workspace_residual/.artifact_manifest.json", "workspace_residual", "workspace_residual/.artifact_manifest.json"),
        ("workspace_residual/.artifact_manifest.json.lock", "workspace_residual", "workspace_residual/.artifact_manifest.json.lock"),
        ("workspace_residual/.scratch_manifest.json", "workspace_residual", "workspace_residual/.scratch_manifest.json"),
        ("workspace_residual/verification_receipts.jsonl", "workspace_residual", "verification_receipts.jsonl"),
        ("source_handles/sources.sqlite/nested.txt", tss.CHECKPOINT_CATEGORY, "source_handles/sources.sqlite/nested.txt"),
    ):
        with pytest.raises(ValueError, match="reserved"):
            tse.validate_container_namespace(bad_rel, cat)
        base_art = artifacts.task_artifacts_dir(canonical, tid_long, create=False)
        with monkeypatch.context() as mp:
            mp.setattr(config, "get_runtime_mode", lambda: "restricted")
            assert artifacts.artifact_store_path_block_reason(base_art / art_rel, base_path=base_art)

    win_dir = tmp_path / "win_sim"
    win_dir.mkdir()
    deleted_handles: list[str] = []
    closed_handles: list[str] = []
    bad_fd = False

    class _FakeWinApi:
        def identity(self, parent_h, name):
            p = parent_h / name
            st = p.lstat()
            if stat.S_ISLNK(st.st_mode):
                raise PermissionError("symlink")
            if stat.S_ISDIR(st.st_mode):
                raise IsADirectoryError(errno.EISDIR, "is a dir", str(p))
            return (st.st_dev, st.st_ino, 0)

        def ensure_child_dir(self, parent_h, name):
            p = parent_h / name
            if p.is_symlink():
                raise PermissionError("symlink")
            p.mkdir(exist_ok=True)
            return p

        def create_relative_file(self, parent_h, leaf):
            p = parent_h / leaf
            os.close(os.open(p, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600))
            return p

        def to_fd(self, h, *, flags=None):
            if bad_fd:
                return -1
            return os.open(h, os.O_RDWR)

        def rename_handle(self, h, parent_h, target_leaf, *, replace=False):
            target = parent_h / target_leaf
            if not replace and os.path.lexists(target):
                raise FileExistsError(target)
            os.replace(h, target)

        def mark_delete(self, h):
            deleted_handles.append(h.name)
            with contextlib.suppress(OSError):
                h.unlink()

        def close(self, h):
            closed_handles.append(h.name)

    d_win = cf.ConfinedDirectory.__new__(cf.ConfinedDirectory)
    d_win.api = _FakeWinApi()
    d_win.handle = win_dir
    with d_win.ensure_child("sub", fsync_on_create=True) as sub_d:
        assert sub_d.write_atomic_stream("leaf.bin", ".leaf.tmp.1", lambda f: f.write(b"win-confined")) is None
        (win_dir / "sub" / "adir").mkdir()
        with pytest.raises(IsADirectoryError):
            sub_d.write_atomic_stream("adir", ".adir.tmp.1", lambda f: f.write(b"no"))
        with pytest.raises(RuntimeError, match="boom"):
            sub_d.write_atomic_stream("fail.bin", ".fail.tmp.1", lambda _f: (_ for _ in ()).throw(RuntimeError("boom")))
        bad_fd = True
        with pytest.raises(OSError) as exc_badfd:
            sub_d.write_atomic_stream("badfd.bin", ".badfd.tmp.1", lambda f: f.write(b"never"))
        assert exc_badfd.value.errno == errno.EIO
        bad_fd = False
    assert (win_dir / "sub" / "leaf.bin").read_bytes() == b"win-confined"
    assert ".fail.tmp.1" in deleted_handles and ".badfd.tmp.1" in deleted_handles
    assert ".badfd.tmp.1" in closed_handles and "sub" in closed_handles
    assert not (win_dir / "sub" / ".fail.tmp.1").exists() and not (win_dir / "sub" / ".badfd.tmp.1").exists()


def test_checkpoint_repair_symlinks_export_guards_schema_and_retired_views(tmp_path: Path, monkeypatch):
    import errno
    import hashlib
    import os
    from ouroboros import confined_files as cf, evidence_packs, store, task_source_export as tse, task_source_views as tsv

    # 1. Pre-existing mismatching container row is repaired by store_checkpoint_if_absent / store_actor_source_bytes;
    #    filename-digest mismatches are rejected both locally and during child merge.
    data = tmp_path / "data"
    tid = "t-repair-digest"
    good_bytes = b'{"msg":"good-checkpoint-payload"}\n'
    good_sha = hashlib.sha256(good_bytes).hexdigest()
    ckpt_rel = f"source_handles/context_checkpoints/ck-{good_sha}.json"
    tss.put_source(data, tid, ckpt_rel, b'{"msg":"stale-mismatch"}\n', category=tss.CHECKPOINT_CATEGORY, source_id="bad")
    tsv.store_checkpoint_if_absent(data, tid, ckpt_rel, good_bytes, source_id="ck-repair", fence=lambda: None)
    assert tsv.container_handle_bytes(data, tid, ckpt_rel) == good_bytes

    good_bytes2 = b'{"msg":"actor-repair"}\n'
    good_sha2 = hashlib.sha256(good_bytes2).hexdigest()
    ckpt_rel2 = f"source_handles/context_checkpoints/ck-{good_sha2}.json"
    tss.put_source(data, tid, ckpt_rel2, b'{"msg":"corrupt-row"}\n', category=tss.CHECKPOINT_CATEGORY, source_id="bad2")
    ref2 = artifacts.store_actor_source_bytes(
        data, tid, category=tss.CHECKPOINT_CATEGORY, source_id="ck-actor", data=good_bytes2, extension=".json",
    )
    assert artifacts.read_actor_source_bytes(data, tid, ref2, retained=False) == good_bytes2
    assert tsv.container_handle_bytes(data, tid, ref2["path"]) == good_bytes2

    with pytest.raises(ValueError, match="digest"):
        tsv.store_checkpoint_if_absent(data, tid, ckpt_rel, b'{"wrong":"bytes"}\n', source_id="bad-digest", fence=lambda: None)

    child_drv = tmp_path / "task_drives" / "child-bad-digest"
    tss.put_source(child_drv, tid, ckpt_rel, b'{"tampered":"child"}\n', category=tss.CHECKPOINT_CATEGORY, source_id="c-bad")
    with pytest.raises(ValueError, match="digest"):
        tse.merge_child_container(data, child_drv, tid)

    # 2. A symlinked task artifact dir is followed for read and write; a container file that is a broken symlink is refused.
    if hasattr(os, "symlink"):
        outside_task = tmp_path / "outside_task_art"
        outside_sh = outside_task / "source_handles"
        outside_sh.mkdir(parents=True)
        outside_db = outside_sh / tss.SOURCE_CONTAINER_NAME
        tss.put_source(tmp_path / "seed_out", "t-out", "workspace_residual/o/a.txt", b"out", category="workspace_residual", source_id="o", container_path=outside_db)
        sym_tid = "t-sym-art"
        sym_art = data / "task_results" / "artifacts" / sym_tid
        sym_art.parent.mkdir(parents=True, exist_ok=True)
        sym_art.symlink_to(outside_task)
        assert tss.get_source_info(data, sym_tid, "workspace_residual/o/a.txt")["size"] == 3
        assert tss.get_source_bytes(data, sym_tid, "workspace_residual/o/a.txt") == b"out"
        tss.put_source(data, sym_tid, "workspace_residual/o/b.txt", b"new", category="workspace_residual", source_id="n")
        assert [r["path"] for r in tss.list_sources(data, sym_tid)] == ["workspace_residual/o/a.txt", "workspace_residual/o/b.txt"]
        assert tss.get_source_bytes(None, "t-out", "workspace_residual/o/b.txt", container_path=outside_db) == b"new"

        broken_db = data / "task_results" / "artifacts" / "t-broken-link" / "source_handles" / tss.SOURCE_CONTAINER_NAME
        broken_db.parent.mkdir(parents=True, exist_ok=True)
        broken_db.symlink_to(tmp_path / "missing_target.sqlite")
        with pytest.raises(ValueError, match="symlink"):
            tss.get_source_info(data, "t-broken-link", "workspace_residual/o/a.txt")

    # 3. POSIX-symlinked DATA_DIR succeeds on writes, reads, a WAL container's conversion, and rollback materialization.
    if hasattr(os, "symlink"):
        real_root = tmp_path / "real_sym_root"
        real_root.mkdir()
        sym_root = tmp_path / "sym_data_root"
        sym_root.symlink_to(real_root)
        sym_export_tid = "t-sym-root"
        tss.put_source(sym_root, sym_export_tid, "workspace_residual/t/note.txt", b"sym-root-body\n", category="workspace_residual", source_id="sr")
        assert tss.get_source_bytes(sym_root, sym_export_tid, "workspace_residual/t/note.txt") == b"sym-root-body\n"
        sym_db = tss.container_path_for_task(sym_root, sym_export_tid)
        with contextlib.closing(sqlite3.connect(str(sym_db))) as wal_conn:
            wal_conn.execute("PRAGMA journal_mode = WAL")
            wal_conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('wal_test', '1')")
            wal_conn.commit()
        assert store.wal_file(sym_db)
        assert tss.get_source_info(str(sym_root), sym_export_tid, "workspace_residual/t/note.txt") is not None
        assert not store.wal_file(sym_db)
        assert _export_task(sym_root, sym_export_tid) == 1
        loose_note = sym_root / "task_results" / "artifacts" / sym_export_tid / "workspace_residual" / "t" / "note.txt"
        assert loose_note.read_bytes() == b"sym-root-body\n"
        loose_note.unlink()
        report_sym = {"packs": 0, "handles": 0, "bytes": 0}
        tse.materialize_containers_for_older_body([sym_root], report_sym)
        assert report_sym["handles"] == 0 and not loose_note.exists()  # residual rows stay in the container

    # 4. Differing non-checkpoint loose residual blocks export/preflight/materialization; corrupt SHA-named checkpoint IS repaired.
    res_root = tmp_path / "loose_conflict_root"
    res_tid = "t-loose-conflict"
    tss.put_source(res_root, res_tid, "workspace_residual/tag1/manifest.json", b'{"v":1}\n', category="workspace_residual", source_id="m1")
    loose_m = res_root / "task_results" / "artifacts" / res_tid / "workspace_residual" / "tag1" / "manifest.json"
    loose_m.parent.mkdir(parents=True, exist_ok=True)
    loose_m.write_bytes(b'{"v":2}\n')
    res_db = tss.container_path_for_task(res_root, res_tid)
    with pytest.raises(ValueError, match="conflicting loose file"):
        tse._container_pending_bytes(res_root, res_tid, res_db, None)
    with pytest.raises(evidence_packs.EvidenceCorrupt, match="conflicting loose file"):
        tse._materialize_container_rows(res_root, res_tid, res_db, {"packs": 0, "handles": 0, "bytes": 0}, categories=None)
    assert tse.container_pending_restore_bytes([res_root]) == 0  # residual rows are outside the rollback export
    assert loose_m.read_bytes() == b'{"v":2}\n'

    loose_m.write_bytes(b'{"v":1}\n')
    ck_bytes = b'{"ck":"repair-loose"}\n'
    ck_sha = hashlib.sha256(ck_bytes).hexdigest()
    ck_rel = f"source_handles/context_checkpoints/ck-{ck_sha}.json"
    tss.put_source(res_root, res_tid, ck_rel, ck_bytes, category=tss.CHECKPOINT_CATEGORY, source_id="ckr")
    loose_ck = res_root / "task_results" / "artifacts" / res_tid / ck_rel
    loose_ck.parent.mkdir(parents=True, exist_ok=True)
    loose_ck.write_bytes(b"corrupt-checkpoint")
    rep_loose = {"packs": 0, "handles": 0, "bytes": 0}
    tse.materialize_containers_for_older_body([res_root], rep_loose)
    assert rep_loose["handles"] == 1 and loose_ck.read_bytes() == ck_bytes

    # 5. Simulated EIO in ConfinedDirectory.sync_dir() fails export and retries sync_dir even when loose bytes match.
    sync_calls = 0
    real_sync_dir = cf.ConfinedDirectory.sync_dir

    def _flaky_sync(self):
        nonlocal sync_calls
        sync_calls += 1
        if sync_calls == 1:
            raise OSError(errno.EIO, "simulated dir fsync failure")
        return real_sync_dir(self)

    with monkeypatch.context() as mp:
        mp.setattr(cf.ConfinedDirectory, "sync_dir", _flaky_sync)
        with pytest.raises(evidence_packs.EvidenceCorrupt, match="unsafe loose target"):
            _export_task(res_root, res_tid)
        assert sync_calls == 1
        assert _export_task(res_root, res_tid) == 0
        assert sync_calls > 1

    # 7. Schema version mismatch is refused; a WAL container another connection holds reads and writes as it is.
    bad_ver_db = tss.container_path_for_task(data, "t-bad-schema")
    tss.put_source(data, "t-bad-schema", "workspace_residual/v/a.txt", b"v1", category="workspace_residual", source_id="v")
    with contextlib.closing(sqlite3.connect(str(bad_ver_db))) as conn:
        conn.execute("UPDATE meta SET value = '2' WHERE key = 'schema_version'")
        conn.commit()
    with pytest.raises(tss.SourceContainerError, match="schema_version"):
        tss.get_source_info(data, "t-bad-schema", "workspace_residual/v/a.txt")
    with pytest.raises(tss.SourceContainerError, match="schema_version"):
        tss.put_source(data, "t-bad-schema", "workspace_residual/v/b.txt", b"v2", category="workspace_residual", source_id="v2")
    with contextlib.closing(sqlite3.connect(str(bad_ver_db))) as conn:  # another program's file at the reserved path
        conn.execute("PRAGMA application_id = 1")
    for refused_open in (lambda: tss.get_source_info(data, "t-bad-schema", "workspace_residual/v/a.txt"),
                         lambda: tss.put_source(data, "t-bad-schema", "workspace_residual/v/c.txt", b"v3",
                                                category="workspace_residual", source_id="v3")):
        with pytest.raises(tss.SourceContainerError, match="not an Ouroboros source container"):
            refused_open()

    wal_root = tmp_path / "wal_root"
    tss.put_source(wal_root, "t-wal", "workspace_residual/w/a.txt", b"wal", category="workspace_residual", source_id="w")
    wal_db = tss.container_path_for_task(wal_root, "t-wal")
    reader = sqlite3.connect(str(wal_db), isolation_level=None)
    try:
        reader.execute("PRAGMA journal_mode = WAL")
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM source").fetchone()
        assert tss.get_source_info(wal_root, "t-wal", "workspace_residual/w/a.txt")["size"] == 3
        tss.put_source(wal_root, "t-wal", "workspace_residual/w/b.txt", b"wal2", category="workspace_residual", source_id="w2")
        assert store.wal_file(wal_db)  # the conversion was refused while the reader held the file
    finally:
        with contextlib.suppress(sqlite3.Error):
            reader.execute("ROLLBACK")
        reader.close()
    assert tss.get_source_bytes(wal_root, "t-wal", "workspace_residual/w/b.txt") == b"wal2"
    assert not store.wal_file(wal_db)

    # 8. A torn retired_copies.jsonl line is skipped by child merge; post-downgrade retired checkpoint hidden across all views.
    ret_root = tmp_path / "retired_views_root"
    ret_tid = "t-retired-views"
    ret_bytes = b'{"needle":"unique-retired-needle-xyz"}\n'
    ret_sha = hashlib.sha256(ret_bytes).hexdigest()
    ret_rel = f"source_handles/context_checkpoints/{ret_sha}.json"
    tss.put_source(ret_root, ret_tid, ret_rel, ret_bytes, category=tss.CHECKPOINT_CATEGORY, source_id="rv")
    ledger = ret_root / "task_results" / "artifacts" / ret_tid / "source_handles" / "retired_copies.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text("{torn-json\n", encoding="utf-8")

    child_merge_src = tmp_path / "task_drives" / "child-torn"
    tss.put_source(child_merge_src, ret_tid, "workspace_residual/m/ok.txt", b"ok", category="workspace_residual", source_id="ok")
    assert tse.merge_child_container(ret_root, child_merge_src, ret_tid) == 1

    ledger.write_text(json.dumps({"folder": "context_checkpoints", "name": f"{ret_sha}.json", "sha256": ret_sha}) + "\n", encoding="utf-8")
    vpath = ret_root / "task_results" / "artifacts" / ret_tid / ret_rel
    assert tsv.container_handle_info(ret_root, ret_tid, ret_rel) is None
    assert tsv.container_handle_bytes(ret_root, ret_tid, ret_rel) is None
    assert tsv.container_loose_checkpoints(ret_root, ret_tid, lambda *_a: None, False, set()) == []
    assert tsv.read_virtual_handle_bytes(vpath) is None
    assert tsv.confined_container_handle(ret_root, ret_root, ret_tid, ret_rel) is None
    assert tsv.search_container_sources(ret_root, "unique-retired-needle-xyz", regex=False)[0] == []


def test_tier_name_vfs_wal_lifecycle_confined_export_and_ledger_recovery(tmp_path: Path, monkeypatch):
    import hashlib
    import os
    import sqlite3
    import time
    from ouroboros import (
        confined_files as cf,
        evidence_packs,
        saved_state_retirement as ssr,
        store,
        task_source_export as tse,
        task_source_views as tsv,
    )

    # 1. task_source_views no longer re-exports task_source_export symbols.
    for sym in ("merge_child_container", "materialize_containers_for_older_body"):
        assert not hasattr(tsv, sym)

    # 2. TIER_NAME routes _open_sqlite through unix-none/win32-none with timeout=0.0 across write and read.
    name_root = tmp_path / "name_root"
    seen_opens: list[tuple[str, bool, float]] = []
    real_counted = store.counted_connect

    def _spy_counted(target, db_path, *, uri=False, timeout=0.0, **kw):
        seen_opens.append((str(target), bool(uri), float(timeout)))
        return real_counted(target, db_path, uri=uri, timeout=timeout, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(evidence_packs, "index_tier", lambda _root: store.TIER_NAME)
        mp.setattr(store, "counted_connect", _spy_counted)
        tss.put_source(name_root, "t-name", "workspace_residual/a.txt", b"tier-name-payload", category="workspace_residual", source_id="n1")
        assert tss.get_source_bytes(name_root, "t-name", "workspace_residual/a.txt") == b"tier-name-payload"
    vfs_tok = "vfs=win32-none" if os.name == "nt" else "vfs=unix-none"
    assert seen_opens and all(u and t == 0.0 and vfs_tok in tgt for tgt, u, t in seen_opens)

    # 3. A conversion another connection refuses returns at once: the read answers from the WAL file as it is.
    busy_root = tmp_path / "busy_wal_fast"
    tss.put_source(busy_root, "t-bwal", "workspace_residual/b.txt", b"busy", category="workspace_residual", source_id="b1")
    b_db = tss.container_path_for_task(busy_root, "t-bwal")
    b_reader = sqlite3.connect(str(b_db), isolation_level=None)
    try:
        b_reader.execute("PRAGMA journal_mode = WAL")
        b_reader.execute("BEGIN")
        b_reader.execute("SELECT COUNT(*) FROM source").fetchone()
        t0 = time.monotonic()
        assert tss.get_source_bytes(busy_root, "t-bwal", "workspace_residual/b.txt") == b"busy"
        assert (time.monotonic() - t0) < 5.0 and store.wal_file(b_db)
    finally:
        with contextlib.suppress(sqlite3.Error):
            b_reader.execute("ROLLBACK")
        b_reader.close()

    # 4. Confined export collision detection (replace=False + cf.sync_file + ensure_child FileExistsError sync).
    exp_root = tmp_path / "exp_collide"
    tss.put_source(exp_root, "t-col", "workspace_residual/sub/f.txt", b"expected-bytes", category="workspace_residual", source_id="c1")
    exp_base = exp_root / "task_results" / "artifacts" / "t-col"
    with cf.ConfinedDirectory(exp_base) as root_cd:
        with root_cd.ensure_child("workspace_residual", fsync_on_create=True) as ws_cd:
            with ws_cd.ensure_child("sub", fsync_on_create=True) as sub_cd:
                sub_cd.write_atomic_stream("f.txt", ".tmp-a", lambda out: out.write(b"expected-bytes"), replace=False)
                with pytest.raises(FileExistsError):
                    sub_cd.write_atomic_stream("f.txt", ".tmp-b", lambda out: out.write(b"other"), replace=False)
                assert sub_cd.unlink_if_same("f.txt", (0, 0)) is False
    synced_files: list[int] = []
    real_sync_file = cf.sync_file
    with monkeypatch.context() as mp:
        mp.setattr(cf, "sync_file", lambda fh: (synced_files.append(fh.fileno()), real_sync_file(fh)))
        assert _export_task(exp_root, "t-col") == 0
    assert synced_files

    # 6. Torn ledger tail is skipped and a non-object line is skipped without raising;
    #    interrupted retirement remains visible in container_worked_copies; child ledger blocks merge resurrection.
    leg_root = tmp_path / "ledger_rec"
    leg_tid = "t-leg"
    leg_cp = b'{"v":1}\n'
    leg_sha = hashlib.sha256(leg_cp).hexdigest()
    leg_rel = f"source_handles/context_checkpoints/{leg_sha}.json"
    tss.put_source(leg_root, leg_tid, leg_rel, leg_cp, category=tss.CHECKPOINT_CATEGORY, source_id="l1")
    leg_path = leg_root / "task_results" / "artifacts" / leg_tid / "source_handles" / "retired_copies.jsonl"
    leg_path.parent.mkdir(parents=True, exist_ok=True)
    leg_path.write_text(json.dumps({"folder": "context_checkpoints", "name": f"{leg_sha}.json", "sha256": leg_sha}) + "\n{torn\n", encoding="utf-8")
    assert len(ssr.retired_lines(leg_root, leg_tid)) == 1
    wc = tsv.container_worked_copies(leg_root / "task_results" / "artifacts" / leg_tid, lambda _f, _n: "owner-wait", set())
    assert len(wc) == 1
    leg_path.write_text('["not-a-dict"]\n', encoding="utf-8")
    assert ssr.retired_lines(leg_root, leg_tid) == []

    c_drv = leg_root / "task_drives" / "child-retired"
    tss.put_source(c_drv, leg_tid, leg_rel, leg_cp, category=tss.CHECKPOINT_CATEGORY, source_id="c1")
    c_leg = c_drv / "task_results" / "artifacts" / leg_tid / "source_handles" / "retired_copies.jsonl"
    c_leg.parent.mkdir(parents=True, exist_ok=True)
    c_leg.write_text(json.dumps({"folder": "context_checkpoints", "name": f"{leg_sha}.json", "sha256": leg_sha}) + "\n", encoding="utf-8")
    leg_path.unlink()
    leg_root_clean = tmp_path / "canon_clean"
    leg_root_clean.mkdir()
    assert tse.merge_child_container(leg_root_clean, c_drv, leg_tid) == 0


def test_container_hardening_locks_races_bounds_and_linkless_export(tmp_path, monkeypatch):
    import contextlib, errno, hashlib, json, os, threading, time, zlib
    from ouroboros import artifacts, confined_files as cf, evidence_packs, saved_state_retirement as ssr, store, task_source_export as tse, task_source_views as tsv

    # 1. Win32 collision errnos and NTSTATUS collision mapping.
    assert cf._Win32Files._ERRNO[80] == errno.EEXIST and cf._Win32Files._ERRNO[183] == errno.EEXIST
    win_stub = object.__new__(cf._Win32Files)
    win_stub._nt_error = lambda _s: 183
    err_coll = win_stub._status_error(0xC0000035)
    assert isinstance(err_coll, FileExistsError) and err_coll.errno == errno.EEXIST

    # 2. POSIX linkless volume fallback in ConfinedDirectory.write_atomic_stream(..., replace=False).
    linkless_dir = tmp_path / "linkless"
    linkless_dir.mkdir()
    with cf.ConfinedDirectory(linkless_dir) as lcd:
        with monkeypatch.context() as mp:
            mp.setattr(os, "link", lambda *_a, **_k: (_ for _ in ()).throw(OSError(errno.ENOTSUP, "linkless")))
            lcd.write_atomic_stream("a.txt", ".tmp-a", lambda out: out.write(b"first"), replace=False)
            with pytest.raises(FileExistsError):
                lcd.write_atomic_stream("a.txt", ".tmp-b", lambda out: out.write(b"dup"), replace=False)
            lcd.write_atomic_stream("b.txt", ".tmp-c", lambda out: out.write(b"fuse"), replace=False)
            with pytest.raises(FileExistsError):
                lcd.write_atomic_stream("b.txt", ".tmp-d", lambda out: out.write(b"fuse-dup"), replace=False)
    assert (linkless_dir / "a.txt").read_bytes() == b"first" and (linkless_dir / "b.txt").read_bytes() == b"fuse"

    # 3. container_has_packable_rows uses _ro_conn on TIER_NAME; an unwritable dir reads without the lock.
    tier_root = tmp_path / "tier_name_packable"
    tss.put_source(tier_root, "t-tnp", "workspace_residual/r.txt", b"x", category="workspace_residual", source_id="s1")
    ro_hits = []
    real_ro = tss._ro_conn
    with monkeypatch.context() as mp:
        mp.setattr(evidence_packs, "index_tier", lambda _r: store.TIER_NAME)

        @contextlib.contextmanager
        def _spy_ro(*args, **kwargs):
            ro_hits.append(args[1])
            with real_ro(*args, **kwargs) as res:
                yield res

        mp.setattr(tss, "_ro_conn", _spy_ro)
        assert tsv.container_has_packable_rows(tier_root, "t-tnp") is False
        assert ro_hits == ["t-tnp", "t-tnp"]
        if os.name != "nt" and os.geteuid() != 0:
            pdir = tss.container_path_for_task(tier_root, "t-tnp").parent
            pdir.chmod(0o555)
            try:
                assert tsv.container_handle_info(tier_root, "t-tnp", "workspace_residual/r.txt")["size"] == 1
            finally:
                pdir.chmod(0o755)

    # 4. Mid-stream generator failure inside outer _container_lock on TIER_NAME cleanly releases .lock.
    lock_root = tmp_path / "lock_leak"
    tss.put_source(lock_root, "t-leak", "workspace_residual/big.txt", b"chunk,row," * 5000, category="workspace_residual", source_id="lk")
    db_ll = tss.container_path_for_task(lock_root, "t-leak")
    with monkeypatch.context() as mp:
        mp.setattr(evidence_packs, "index_tier", lambda _r: store.TIER_NAME)

        def _fail_write(chunks, *_a, **_k):
            next(iter(chunks))
            raise OSError(errno.EIO, "simulated mid-stream write failure")

        mp.setattr(tse, "_stream_verified_chunks", _fail_write)
        with pytest.raises(OSError, match="simulated"):
            _export_task(lock_root, "t-leak")
        with tss._container_lock(db_ll, create_parent=False, timeout_sec=0.5):
            assert tss._lock_box(db_ll).depth == 1

    # 5. _connect(create=False) never creates a 0-byte DB when missing/unlinked; busy classes translate to busy.
    race_db = tmp_path / "race_missing" / "sources.sqlite"
    race_db.parent.mkdir()
    assert tss._connect(race_db, create=False, readonly=False) is None
    assert not race_db.exists()
    tr_l = tsv._translate_container_error(tss.ContainerLockBusy(errno.EAGAIN, "busy"), "x")
    assert isinstance(tr_l, evidence_packs.EvidenceUnavailable) and tr_l.reason == "busy"

    # 6. search_container_sources respects deadline under contended TIER_NAME lock.
    s_root = tmp_path / "search_deadline"
    tss.put_source(s_root, "t-sd", "workspace_residual/f.txt", b"needle", category="workspace_residual", source_id="sd")
    s_db = tss.container_path_for_task(s_root, "t-sd")
    entered, release = threading.Event(), threading.Event()

    def _hold_lock():
        with tss._container_lock(s_db, create_parent=False):
            entered.set()
            release.wait(timeout=5.0)

    holder = threading.Thread(target=_hold_lock, daemon=True)
    holder.start()
    try:
        assert entered.wait(timeout=5.0)
        with monkeypatch.context() as mp:
            mp.setattr(evidence_packs, "index_tier", lambda _r: store.TIER_NAME)
            t0 = time.monotonic()
            matches, _t, _c, deadline_hit, _f = tsv.search_container_sources(s_root, "needle", regex=False, deadline=t0 + 0.12)
            assert deadline_hit is True and matches == [] and (time.monotonic() - t0) < 2.0
    finally:
        release.set()
        holder.join(timeout=5.0)

    # 7. Bounded zlib decompression, assert_test_data_path guard before mutation, torn UTF-8.
    bomb_raw = b"A" * (tss.MAX_CHUNK_BYTES + 1024)
    with pytest.raises(ValueError, match="exceeds"):
        tss._decompress_piece("zlib", zlib.compress(bomb_raw), hashlib.sha256(bomb_raw).hexdigest())

    guarded_root = tmp_path / "guarded"
    checked: list[Path] = []
    with monkeypatch.context() as mp:
        mp.setattr(tss, "assert_test_data_path", lambda p: (checked.append(Path(p)), (_ for _ in ()).throw(RuntimeError("guard_aborted"))))
        with pytest.raises(RuntimeError, match="guard_aborted"):
            tss.put_source(guarded_root, "t-guard", "workspace_residual/g.txt", b"hi", category="workspace_residual", source_id="g")
    assert checked and not guarded_root.exists()
    read_root = tmp_path / "guard_free_read"
    tss.put_source(read_root, "t-read", "workspace_residual/r.txt", b"read me", category="workspace_residual", source_id="r")
    with monkeypatch.context() as mp:
        mp.setattr(tss, "assert_test_data_path", lambda _p: (_ for _ in ()).throw(RuntimeError("read_guarded")))
        assert tss.get_source_bytes(read_root, "t-read", "workspace_residual/r.txt") == b"read me"
        assert [r["path"] for r in tss.list_sources(read_root, "t-read")] == ["workspace_residual/r.txt"]

    utf_root = tmp_path / "torn_utf8"
    utf_leg = ssr._ledger(utf_root, "t-utf8")
    utf_leg.parent.mkdir(parents=True)
    valid_entry = json.dumps({"folder": "context_checkpoints", "name": "ok.json", "sha256": "a" * 64}).encode("utf-8")
    utf_leg.write_bytes(b"\xe2\x82\n" + valid_entry + b"\n")
    assert [row["name"] for row in ssr.retired_lines(utf_root, "t-utf8")] == ["ok.json"]

    # 8. Overlapping TIER_NAME readers retain lock, mutator lock/guard safety, unreadable WAL, setup leak, tight deadline & size cap, XZ fallback.
    import sqlite3
    from ouroboros import code_search_rg, evidence_packer, utils

    tnp_db = tss.container_path_for_task(tier_root, "t-tnp")
    with monkeypatch.context() as mp:
        mp.setattr(evidence_packs, "index_tier", lambda _r: store.TIER_NAME)
        it1 = tss.iter_source_chunks(tier_root, "t-tnp", "workspace_residual/r.txt")
        it2 = tss.iter_source_chunks(tier_root, "t-tnp", "workspace_residual/r.txt")
        assert next(it1) == b"x" and next(it2) == b"x"
        it1.close()
        box = tss._lock_box(tnp_db)
        assert box.depth == 1 and box.fd is not None
        it2.close()
        assert box.depth == 0 and box.fd is None

    @contextlib.contextmanager
    def _unlocked(*_a, **_k):
        yield False

    with monkeypatch.context() as mp:
        mp.setattr(tss, "_container_lock", _unlocked)
        assert tss.delete_source(tier_root, "t-tnp", "workspace_residual/r.txt") is False
        assert tss.retire_source(tier_root, "t-tnp", "workspace_residual/r.txt", reason="test") is False

    for fn, call_args, kw in (
        (tss.delete_source, (tier_root, "t-tnp", "workspace_residual/r.txt"), {}),
        (tss.retire_source, (tier_root, "t-tnp", "workspace_residual/r.txt"), {"reason": "test"}),
        (tss.retry_unlink_empty_container, (tnp_db,), {}),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(tss, "assert_test_data_path", lambda _p: (_ for _ in ()).throw(RuntimeError("guard_hit")))
            with pytest.raises(RuntimeError, match="guard_hit"):
                fn(*call_args, **kw)

    stream_uncreated = tmp_path / "stream_guarded"
    with monkeypatch.context() as mp:
        mp.setattr(tss, "assert_test_data_path", lambda _p: (_ for _ in ()).throw(RuntimeError("stream_guard")))
        with pytest.raises(RuntimeError, match="stream_guard"):
            artifacts.stream_actor_source(stream_uncreated, "t-sg", category="context_checkpoints", source_id="sg1", extension="json", fill=lambda s: s.write(b"{}"))
    assert not tss.container_path_for_task(stream_uncreated, "t-sg").exists()

    wal_ro_root = tmp_path / "wal_ro_unreadable"
    tss.put_source(wal_ro_root, "t-wro", "workspace_residual/w.txt", b"hello", category="workspace_residual", source_id="w1")
    wro_db = tss.container_path_for_task(wal_ro_root, "t-wro")
    wro_conn = sqlite3.connect(str(wro_db), isolation_level=None)
    wro_conn.execute("PRAGMA journal_mode = WAL")
    wro_conn.execute("CREATE TABLE IF NOT EXISTS _keep(x)")
    wro_conn.close()
    Path(f"{wro_db}-wal").write_bytes(Path(f"{wro_db}-wal").read_bytes() if Path(f"{wro_db}-wal").exists() else b"wal")
    if os.name != "nt" and os.geteuid() != 0:
        wro_db.chmod(0o444)
        wro_db.parent.chmod(0o555)
        try:
            with pytest.raises(tss.SourceContainerUnreadable):
                tss.get_source_bytes(wal_ro_root, "t-wro", "workspace_residual/w.txt")
            tr_ro = tsv._translate_container_error(tss.SourceContainerUnreadable("ro wal"), "x")
            assert isinstance(tr_ro, evidence_packs.EvidenceUnavailable) and tr_ro.reason == "unreadable"
        finally:
            wro_db.parent.chmod(0o755)
            wro_db.chmod(0o644)

    if os.name != "nt":
        key = store._identity_key(os.stat(tnp_db))
        before_conns = store._INODES[key].conns if key in store._INODES else 0
        with monkeypatch.context() as mp:
            mp.setattr(tss, "_configure_conn", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("cfg_fail")))
            with pytest.raises(RuntimeError, match="cfg_fail"):
                tss._open_configured(tss._file_uri(tnp_db, "ro"), tnp_db, uri=True, readonly=True)
        assert (store._INODES[key].conns if key in store._INODES else 0) == before_conns

    excl_root = tmp_path / "excl_search"
    tss.put_source(excl_root, "t-ex", "workspace_residual/ex.txt", b"needle-row", category="workspace_residual", source_id="ex")
    excl_db = tss.container_path_for_task(excl_root, "t-ex")
    tss.put_source(excl_root, "t-ex-big", "workspace_residual/big.txt", b"Z" * (code_search_rg.MAX_FILE_SIZE_BYTES + 16), category="workspace_residual", source_id="bg")
    ex_conn = sqlite3.connect(str(excl_db), isolation_level=None)
    try:
        ex_conn.execute("BEGIN EXCLUSIVE")
        t0_ex = time.monotonic()
        ex_matches, _t2, _c2, ex_dl, _f2 = tsv.search_container_sources(excl_root, "needle-row", regex=False, deadline=t0_ex + 0.05)
        assert ex_dl is True and ex_matches == [] and (time.monotonic() - t0_ex) < 2.0
    finally:
        with contextlib.suppress(sqlite3.Error):
            ex_conn.execute("ROLLBACK")
        ex_conn.close()

    oversized_dropped: dict = {}
    real_list_rows = tss._list_rows
    with monkeypatch.context() as mp:
        def _small_reported(conn, db_path, **kwargs):
            rows = real_list_rows(conn, db_path, **kwargs)
            return [{**r, "size": 5} if "t-ex-big" in Path(db_path).parts else r for r in rows]

        mp.setattr(tss, "_list_rows", _small_reported)
        big_matches, _t3, _c3, _dl3, _f3 = tsv.search_container_sources(excl_root, "ZZZZ", regex=False, dropped=oversized_dropped)
        assert big_matches == [] and oversized_dropped.get("oversized", 0) >= 1

    xz_root = tmp_path / "xz_fallback"
    xz_ref = artifacts.store_actor_source_bytes(xz_root, "t-xz", category="context_checkpoints", source_id="xz1", data=b'{"xz": true}', extension="json")
    with store.open_store(xz_root, write=True) as txn:
        txn.store_task({"task_id": "t-xz", "status": "completed", "_schema_version": 1, "updated_at": utils.utc_now_iso()})
    with evidence_packer.pack_sweep(xz_root) as swp:
        swp.unknown = False
        with monkeypatch.context() as mp:
            mp.setattr(evidence_packer, "plan_reader_proof", lambda *_a, **_k: None)
            evidence_packs.pack_task(xz_root, "t-xz", sweep=swp)
    assert not tss.container_path_for_task(xz_root, "t-xz").exists()
    busy_exc = evidence_packs.EvidenceUnavailable("container busy", reason="busy")
    with monkeypatch.context() as mp:
        mp.setattr(tsv, "container_handle_bytes", lambda *_a, **_k: (_ for _ in ()).throw(busy_exc))
        mp.setattr(tsv, "container_handle_info", lambda *_a, **_k: (_ for _ in ()).throw(busy_exc))
        mp.setattr(tsv, "confined_container_handle", lambda *_a, **_k: (_ for _ in ()).throw(busy_exc))
        assert evidence_packs.handle_bytes(xz_root, "t-xz", xz_ref["path"]) == b'{"xz": true}'
        assert evidence_packs.handle_bytes(xz_root, "t-xz", xz_ref["path"], anchor=xz_root) == b'{"xz": true}'
        assert (evidence_packs.handle_info(xz_root, "t-xz", xz_ref["path"]) or {}).get("sha256") == xz_ref["sha256"]
        with pytest.raises(evidence_packs.EvidenceUnavailable, match="busy"):
            evidence_packs.handle_bytes(xz_root, "t-missing", xz_ref["path"])
        with pytest.raises(evidence_packs.EvidenceUnavailable, match="busy"):
            evidence_packs.handle_info(xz_root, "t-missing", xz_ref["path"])
        with pytest.raises(evidence_packs.EvidenceUnavailable, match="busy"):
            evidence_packs.handle_bytes(xz_root, "t-missing", xz_ref["path"], anchor=xz_root)
