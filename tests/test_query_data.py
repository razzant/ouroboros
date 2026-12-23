"""Typed sources, bounded reads, exact artifacts and real registry delivery."""
from __future__ import annotations

import errno
import gzip
import hashlib
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from ouroboros import artifacts, observability, store, store_import, tool_capabilities as caps
from ouroboros.tools.query_data import _query_data, get_tools
from ouroboros.tools.registry import ToolContext, ToolRegistry


@pytest.fixture
def ctx(tmp_path):
    store_import.ensure_current_store(tmp_path, with_children=False)
    store.update_task(tmp_path, "caller", lambda _: {"status": "completed", "result": "first"})
    store.update_task(tmp_path, "second", lambda _: {"status": "completed", "result": "second"})
    repo = tmp_path / "repo"
    repo.mkdir()
    return ToolContext(repo_dir=repo, drive_root=tmp_path, task_id="caller")


def write(ctx, relative, raw):
    path = ctx.drive_root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return path


def call(ctx, **kwargs):
    text = _query_data(ctx, **kwargs)
    assert isinstance(text, str)
    return json.loads(text)


def saved(ctx, result):
    receipt = result["saved"]
    path = ctx.drive_root / "task_results" / "artifacts" / ctx.task_id / receipt["path"]
    raw = path.read_bytes()
    assert receipt["sha256"] == hashlib.sha256(raw).hexdigest()
    assert receipt["size"] == len(raw)
    assert receipt["source"] == result["source"]
    return raw


def test_task_batches_use_store_and_canonical_projection(ctx):
    # A stale file must never override the public store document.
    write(ctx, "task_results/caller.json", b'{"result":"stale"}')
    result = call(ctx, op="json", kind="task_result", ids=["caller", "second"], select="result", save_as="batch.json")
    assert result["status"] == "ok" and result["data"] == {"caller": "first", "second": "second"}
    assert result["reconstructed"] is True
    assert saved(ctx, result) == b'{"caller":"first","second":"second"}'
    single = call(ctx, op="json", kind="task_result", ids=["caller"], save_as="whole.json")
    assert json.loads(saved(ctx, single))["result"] == "first"
    assert single["saved"]["reconstructed"] is True


def test_a_result_saved_under_a_name_that_looks_temporary_is_listed_and_never_swept(ctx):
    """``save_as`` takes any plain name, ``.report.tmp.2026`` included, and registers the published file: the task's
    listing offers it and the temp sweep leaves it however old, while a writer's leftover beside it stays unlisted
    and is reaped (``temp_sweep.is_atomic_temp`` names the writers' forms alone)."""
    import os
    import time

    from ouroboros.temp_sweep import atomic_temp_path, sweep_stale_temp_files

    result = call(ctx, op="json", kind="task_result", ids=["caller"], save_as=".report.tmp.2026")
    assert result["status"] == "ok" and json.loads(saved(ctx, result))["result"] == "first"
    published = artifacts.task_artifact_dir_path(ctx.drive_root, "caller") / ".report.tmp.2026"
    leftover = atomic_temp_path(published.with_name("other.json"))
    leftover.write_bytes(b"half a write")
    for path in (published, leftover):
        os.utime(path, (time.time() - 7200,) * 2)
    rows = artifacts.collect_task_artifact_records(ctx.drive_root, "caller")
    assert [row["name"] for row in rows] == [published.name]
    assert sweep_stale_temp_files(ctx.drive_root, scripts=False) == 1
    assert published.exists() and not leftover.exists()


@pytest.mark.parametrize("measure", [True, False], ids=["measured", "unmeasured"])
def test_a_result_saved_under_a_writers_temporary_form_is_listed_by_its_registration(ctx, monkeypatch, measure):
    """``save_as`` also accepts a name in a writer's own temporary form and registers the file it publishes, so the
    listing reads that registration before its temporary filter and offers the file, while an unregistered name in
    the same form stays out unopened, beside it and inside a capture folder (registrations name top-level files)."""
    from ouroboros import confined_files
    from ouroboros.temp_sweep import atomic_temp_path, is_atomic_temp

    name = ".report.tmp.1.2.abcdef12"
    assert is_atomic_temp(name)
    result = call(ctx, op="json", kind="task_result", ids=["caller"], save_as=name)
    assert result["status"] == "ok" and json.loads(saved(ctx, result))["result"] == "first"
    folder = artifacts.task_artifact_dir_path(ctx.drive_root, "caller")
    capture = folder / artifacts.DELEGATED_CAPTURE_PREFIX / "run-1"
    capture.mkdir(parents=True)
    unregistered = [atomic_temp_path(folder / "other.json"), folder / ".report.tmp.1.2.abcdef13", capture / name]
    for path in unregistered:
        path.write_bytes(b"half a write")
    opened, original = [], confined_files.ConfinedDirectory.open_for_read

    def recording(self, entry, *args, **kwargs):
        opened.append(entry)
        return original(self, entry, *args, **kwargs)

    monkeypatch.setattr(confined_files.ConfinedDirectory, "open_for_read", recording)
    rows = artifacts.collect_task_artifact_records(ctx.drive_root, "caller", measure=measure)
    assert [(row.get("relpath"), row["name"], row["size"], row["sha256"]) for row in rows] == [
        (None, name, result["saved"]["size"], result["saved"]["sha256"])]  # unmeasured: the immutable registration's
    assert opened == [name]


def test_exact_whole_document_and_string_projection(ctx):
    raw = b'{ "z": 2, "primary_output": {"text":"line\\r\\n\\u03bb\\n"}, "a": 1 }\n'
    write(ctx, "state/review_ledger/review-one.json", raw)
    whole = call(ctx, op="json", kind="review_ledger", ids=["review-one"], save_as="record.json")
    assert saved(ctx, whole) == raw and not whole["reconstructed"]
    text = call(ctx, op="json", kind="review_ledger", ids=["review-one"], select="primary_output.text",
                format="text", save_as="output.txt")
    assert saved(ctx, text) == "line\r\nλ\n".encode("utf-8")
    projection = call(ctx, op="json", kind="review_ledger", ids=["review-one"], select="primary_output", save_as="projection.json")
    assert saved(ctx, projection) == '{"text":"line\\r\\nλ\\n"}'.encode("utf-8")
    assert call(ctx, op="json", kind="review_ledger", ids=["review-one"], format="text")["status"] == "error"
    collision = call(ctx, op="json", kind="review_ledger", ids=["review-one"], select="a", save_as="record.json")
    assert collision["status"] == "error" and "collision" in collision["message"]
    assert saved(ctx, whole) == raw


@pytest.mark.parametrize(("link_error", "same_bytes"), [
    (None, True),
    pytest.param(errno.EOPNOTSUPP, True, id='102-True'),
    pytest.param(errno.ENOTSUP, False, id='45-False'),
    pytest.param(errno.EPERM, False, id='1-False'),
    pytest.param(errno.EXDEV, True, id='18-True'),
    pytest.param(errno.ENOSYS, False, id='78-False'),
    ("win32", True),
])
def test_concurrent_exports_publish_exclusively(ctx, monkeypatch, same_bytes, link_error):
    if link_error is not None:
        def unsupported(*_args, **_kwargs):
            exc = OSError(errno.EINVAL if link_error == "win32" else link_error, "fixture link unsupported")
            if link_error == "win32":
                exc.winerror = 50  # ERROR_NOT_SUPPORTED
            raise exc
        monkeypatch.setattr(artifacts.os, "link", unsupported)
    payloads = [b'{"value":"first"}', b'{"value":"first"}' if same_bytes else b'{"value":"second"}']
    for index, raw in enumerate(payloads):
        write(ctx, f"state/review_ledger/source-{index}.json", raw)
    ready, first_done, worker = threading.Barrier(2), threading.Event(), threading.local()
    original_write = artifacts.write_bytes_atomic

    def publish(path, data):
        ready.wait(timeout=10)  # Both writers reach publication before either publishes.
        if worker.index == 1:
            assert first_done.wait(timeout=10)
        return original_write(path, data)

    def export(index):
        worker.index = index
        try:
            result = call(ctx, op="json", kind="review_ledger", ids=[f"source-{index}"], save_as="shared.json")
            if index == 0:
                assert result["status"] == "ok", result
                assert saved(ctx, result) == payloads[0]
            return result
        finally:
            if index == 0:
                first_done.set()

    monkeypatch.setattr(artifacts, "write_bytes_atomic", publish)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(export, range(2)))
    if same_bytes:
        assert second["status"] == "ok", second
        assert saved(ctx, second) == payloads[0]
    else:
        assert second["status"] == "error" and "collision" in second["message"], second
    assert saved(ctx, first) == payloads[0]
    artifact_dir = artifacts.task_artifact_dir_path(ctx.drive_root, ctx.task_id)
    assert not list(artifact_dir.glob(".*.tmp"))


def test_export_link_io_failure_preserves_absence(ctx, monkeypatch):
    def broken(*_args, **_kwargs):
        raise OSError(errno.EIO, "fixture link IO failure")
    monkeypatch.setattr(artifacts.os, "link", broken)
    with pytest.raises(OSError, match="fixture link IO failure"):
        artifacts.store_task_artifact_bytes(ctx.drive_root, ctx.task_id, "io.json", b"{}")
    artifact_dir = artifacts.task_artifact_dir_path(ctx.drive_root, ctx.task_id)
    assert not (artifact_dir / "io.json").exists()
    assert not list(artifact_dir.glob(".*.tmp"))


def test_artifact_publication_failure_removes_temporary(ctx, monkeypatch):
    def fail_link(*args):
        raise OSError("publication failed")

    monkeypatch.setattr(artifacts.os, "link", fail_link)
    with pytest.raises(OSError, match="publication failed"):
        artifacts.store_task_artifact_bytes(ctx.drive_root, ctx.task_id, "failed.json", b"{}")
    artifact_dir = artifacts.task_artifact_dir_path(ctx.drive_root, ctx.task_id)
    assert not (artifact_dir / "failed.json").exists()
    assert not list(artifact_dir.glob(".*.tmp"))


@pytest.mark.parametrize("kind,path", [("queue_snapshot", "state/queue_snapshot.json"),
                                      ("queue_dispatch", "state/queue_dispatch.json"),
                                      ("advisory_review", "state/advisory_review.json")])
def test_fixed_names_and_selectors(ctx, kind, path):
    write(ctx, path, b'{"rows":[{"items":[1,2]},{"items":[3,4]}]}')
    value = call(ctx, op="json", kind=kind, select="rows[*].items[1]")
    assert value["data"] == [2, 4]
    for selector in ("rows..items", "rows[-1]", "rows[0]items", "rows[8]", "rows[*].missing"):
        assert call(ctx, op="json", kind=kind, select=selector)["status"] == "error"


@pytest.mark.parametrize("name", ["supervisor", "tools"])
def test_jsonl_filter_tail_and_exact_rows(ctx, name):
    lines = [b'{ "type": "read", "n": 1 }\r\n', b'{"type":"write","n":2}\n', b'{"type":"read","n":3}\n']
    write(ctx, f"logs/{name}.jsonl", b"".join(lines))
    result = call(ctx, op="jsonl", kind=name + "_log", filter={"field": "type", "op": "eq", "value": "read"}, tail=1, save_as="row.jsonl")
    assert result["data"] == [{"type": "read", "n": 3}]
    assert saved(ctx, result) == lines[-1]
    contains = call(ctx, op="jsonl", kind=name + "_log", filter={"field": "type", "op": "contains", "value": "rea"}, select="[*].n")
    assert contains["data"] == [1, 3]
    assert call(ctx, op="jsonl", kind=name + "_log", filter={"field": "missing", "op": "eq", "value": 1})["data"] == []
    assert call(ctx, op="jsonl", kind=name + "_log", filter={"bad": 1})["status"] == "error"


def test_whole_jsonl_blank_lines_and_receipts(ctx):
    raw = b'\n {"pass":true}\n\n'
    write(ctx, "task_results/artifacts/caller/verification_receipts.jsonl", raw)
    result = call(ctx, op="jsonl", kind="verification_receipts", tail=0, save_as="receipt.jsonl")
    assert saved(ctx, result) == raw
    assert result["data"] == [{"pass": True}]


# What POSIX `surrogateescape` reads back for the name bytes FF FE, spelled out so the value is the same on
# every platform (Windows `os.fsdecode` refuses such bytes instead of escaping them).
BYTE_NAME = "report_\udcff\udcfe.txt"


def test_canonical_projections_keep_posix_name_bytes_inside_the_json_value(ctx):
    """A stored result that names a file by non-UTF-8 POSIX bytes stays a readable document: the projection
    escapes them inside the string value instead of failing the whole read at its UTF-8 encode."""
    stated = f"wrote {BYTE_NAME}; обычная λ; and a literal \\udcff in prose"
    store.update_task(ctx.drive_root, "bytey", lambda _: {"status": "completed", "result": stated})

    delivery = _query_data(ctx, op="json", kind="task_result", ids=["bytey"], save_as="whole.json")
    delivery.encode("utf-8")  # the journal, an HTTP response and the model request are all UTF-8
    row = json.loads(delivery)
    assert row["status"] == "ok" and row["data"]["result"] == stated == json.loads(saved(ctx, row))["result"]
    # The name's bytes ride escaped, ordinary Unicode keeps its own bytes, a typed backslash stays doubled.
    assert "wrote report_\\udcff\\udcfe.txt; обычная λ; and a literal \\\\udcff in prose" in delivery
    projection = call(ctx, op="json", kind="task_result", ids=["bytey"], select="result", save_as="name.json")
    assert json.loads(saved(ctx, projection)) == stated  # a projection is retained whatever it names
    # `format=text` saves one selected string EXACTLY: a name with no UTF-8 carrier is refused, never rewritten.
    refused(call(ctx, op="json", kind="task_result", ids=["bytey"], select="result", format="text"),
            "surrogates not allowed")


def test_receipt_rows_that_name_byte_paths_stay_readable_and_exact(ctx):
    """The JSONL reader on the same class: a durable row holds the name escaped, a read returns the name itself,
    the saved rows are the durable bytes, and a projection of the names is retained as well."""
    raw = ('{"status":"pass","paths":["report_\\udcff\\udcfe.txt"]}\n'
           '{"status":"fail","paths":["обычная λ.md"]}\n').encode("utf-8")
    write(ctx, "task_results/artifacts/caller/verification_receipts.jsonl", raw)

    delivery = _query_data(ctx, op="jsonl", kind="verification_receipts", tail=0, save_as="rows.jsonl")
    delivery.encode("utf-8")
    whole = json.loads(delivery)
    assert whole["status"] == "ok" and saved(ctx, whole) == raw
    assert whole["data"] == [{"status": "pass", "paths": [BYTE_NAME]}, {"status": "fail", "paths": ["обычная λ.md"]}]
    named = call(ctx, op="jsonl", kind="verification_receipts", tail=0, select="[*].paths[*]",
                 filter={"field": "status", "op": "eq", "value": "pass"}, save_as="paths.json")
    assert named["data"] == [[BYTE_NAME]] == json.loads(saved(ctx, named))


def refused(result, *fragments):
    """A pre-existing typed refusal whose message carries each fragment."""
    assert (result["status"], result["code"]) == ("error", "query_failed"), result
    for fragment in fragments:
        assert fragment in result["message"], (fragment, result["message"])
    return result["message"]


def test_stream_and_document_byte_limits(ctx, monkeypatch):
    """#1801: the fixed input budget is spent before select and max_bytes apply; its refusal names the
    budget, the measured size where it is known (a bounded read proves only a lower bound) and a repair
    valid for that stage. The output budget is the caller's max_bytes: a larger result is cut, not refused."""
    from ouroboros import query_data_sql
    monkeypatch.setattr(query_data_sql, "MAX_BYTES", 512)
    write(ctx, "logs/tools.jsonl", b'{"n":1}\n' * 200)
    tail = call(ctx, op="jsonl", kind="tools_log", tail=2, max_bytes=512)
    assert tail["data"] == [{"n": 1}, {"n": 1}] and tail["source"]["scan_truncated"]
    scan = "tools_log scan (tail=0) is larger than the fixed 512-byte input budget"
    repair = "a nonzero tail scans only the newest bytes and reports scan_truncated"
    message = refused(call(ctx, op="jsonl", kind="tools_log", tail=0, max_bytes=512), scan, repair)
    assert "read at least 513 bytes" in message
    # A filter still reads every row, so it is not offered as a repair for the scan.
    refused(call(ctx, op="jsonl", kind="tools_log", tail=0, max_bytes=512,
                 filter={"field": "n", "op": "eq", "value": 2}), scan)
    assert "filter" not in message and "max_bytes" not in message
    write(ctx, "state/queue_snapshot.json", json.dumps({"large": "x" * 600}).encode("utf-8"))
    for narrowed in ({}, {"select": "large"}):  # select applies after the read and cannot admit it
        refused(call(ctx, op="json", kind="queue_snapshot", max_bytes=512, **narrowed),
                "queue_snapshot is larger than the fixed 512-byte input budget",
                "select and max_bytes apply after this read and cannot admit it")
    write(ctx, "logs/tools.jsonl", b'{"value":"' + b"x" * 600 + b'"}\n')
    refused(call(ctx, op="jsonl", kind="tools_log", tail=0, max_bytes=512), scan)
    write(ctx, "state/queue_snapshot.json", json.dumps({"large": "x" * 300}).encode("utf-8"))
    cut = call(ctx, op="json", kind="queue_snapshot", max_bytes=256)["cut"]
    assert cut["rest"] == ("raise max_bytes to at least 312 (at most 512); narrow it with select; "
                           "keep it whole in a file with save_as")
    assert call(ctx, op="json", kind="queue_snapshot", max_bytes=312)["data"] == {"large": "x" * 300}
    # Canonical JSON can outgrow the bytes read: 1e5 is reprojected as 100000.0. Past the
    # ceiling no max_bytes admits it, and only the controls of this operation are offered.
    write(ctx, "logs/tools.jsonl", b'{"n":1e5}\n' * 40)
    rows = call(ctx, op="jsonl", kind="tools_log", tail=0, max_bytes=512, save_as="rows.jsonl")
    assert rows["status"] == "ok" and rows["data"] == [{"n": 100000.0}] * 34 and saved(ctx, rows) == b'{"n":1e5}\n' * 40
    assert rows["cut"] == {"complete": False, "older_rows_left_out": 6, "shown_bytes": 511, "total_bytes": 601,
                           "rest": "no max_bytes admits it (at most 512); narrow it with select, filter or tail"}
    assert len(call(ctx, op="jsonl", kind="tools_log", tail=30, max_bytes=512)["data"]) == 30


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@pytest.mark.parametrize("value, asked", [
    ({"note": 'строка "é"\n' * 200, "id": 7, "rows": list(range(300))}, {}),
    ([{"n": n, "word": "слово"} for n in range(100)], {}),
    ('первая "строка"\n' * 100, {}),
    ('первая "строка"\n' * 100, {"format": "text"}),
], ids=["object", "array", "string", "text"])
def test_a_result_over_max_bytes_is_its_beginning_and_says_so(ctx, value, asked):
    """One rule for every shape: data is the longest beginning of the selected text that fits, cut between characters,
    beside facts that it is not the whole; a file named by save_as holds the whole. What fits is unchanged."""
    write(ctx, "state/queue_snapshot.json", json.dumps({"wanted": value}).encode("utf-8"))
    read = dict(op="json", kind="queue_snapshot", select="wanted", **asked)
    text, need = value if isinstance(value, str) else _json(value), len(_json(value).encode("utf-8"))
    budget = 600
    assert need > budget
    part = call(ctx, **read, max_bytes=budget, save_as="whole.txt")
    data, cut = part["data"], part["cut"]
    assert part["status"] == "ok" and isinstance(data, str) and data and text.startswith(data)
    assert (cut["complete"], cut["shown_bytes"], cut["total_bytes"]) == (
        False, len(data.encode("utf-8")), len(text.encode("utf-8")))
    sizes = {key: len(_json(item).encode("utf-8")) for key, item in value.items()} if isinstance(value, dict) else None
    assert cut.get("keys") == sizes  # what select needs; an array or a string has no names to give
    room = budget - (len(_json(sizes).encode("utf-8")) if sizes else 0)
    assert len(_json(data).encode("utf-8")) <= room < len(_json(text[:len(data) + 1]).encode("utf-8"))
    assert saved(ctx, part) == (text if asked else _json(value)).encode("utf-8") and "save_as" not in cut["rest"]
    assert cut["rest"].startswith(f"raise max_bytes to at least {need} ")
    assert "cut" in call(ctx, **read, max_bytes=need - 1)
    whole = call(ctx, **read, max_bytes=need)  # the recipe, followed as printed
    assert whole["data"] == value and "cut" not in whole


def test_a_cut_log_read_keeps_its_newest_whole_rows(ctx):
    """A tail asks for the latest rows, so those stay, whole and in order, and the older ones are counted. Only a newest
    row that does not fit by itself comes back as the beginning of its text."""
    rows = [{"n": n, "text": "x" * (n % 7 * 10)} for n in range(100)]
    write(ctx, "logs/tools.jsonl", b"".join(json.dumps(row).encode("utf-8") + b"\n" for row in rows))
    part = call(ctx, op="jsonl", kind="tools_log", tail=60, max_bytes=900, save_as="rows.jsonl")
    data, cut = part["data"], part["cut"]
    assert part["status"] == "ok" and data and data == rows[-len(data):]
    assert len(_json(data)) == cut["shown_bytes"] <= 900 < len(_json(rows[-len(data) - 1:]))
    assert (cut["complete"], cut["older_rows_left_out"], cut["total_bytes"]) == (False, 60 - len(data), len(_json(rows[-60:])))
    assert len(saved(ctx, part).splitlines()) == 60
    texts = call(ctx, op="jsonl", kind="tools_log", tail=60, select="[*].text", max_bytes=300)
    assert texts["data"] == [row["text"] for row in rows[-len(texts["data"]):]]  # one value a row: still the newest
    assert texts["cut"]["older_rows_left_out"] == 60 - len(texts["data"]) > 0
    write(ctx, "logs/tools.jsonl", b'{"n":1}\n' + json.dumps({"text": "y" * 5000}).encode("utf-8") + b"\n")
    huge = call(ctx, op="jsonl", kind="tools_log", max_bytes=900)
    assert huge["data"].startswith('{"text":"yyy') and huge["cut"]["older_rows_left_out"] == 1
    assert huge["cut"]["keys"] == {"text": 5002} and huge["cut"]["total_bytes"] == len(_json({"text": "y" * 5000}))
    write(ctx, "logs/tools.jsonl", json.dumps({"items": list(range(500))}).encode("utf-8") + b"\n")
    inner = call(ctx, op="jsonl", kind="tools_log", select="[0].items", max_bytes=300)
    assert inner["data"].startswith("[0,1,2,") and "older_rows_left_out" not in inner["cut"]  # no rows: the one rule


def test_a_cut_object_with_many_keys_names_the_largest_and_keeps_room_for_its_text(ctx):
    value = {f"key_{n:03d}": "x" * n for n in range(200)}
    write(ctx, "state/queue_snapshot.json", json.dumps(value).encode("utf-8"))
    part = call(ctx, op="json", kind="queue_snapshot", max_bytes=512)
    named = part["cut"]["keys"]
    assert named and set(named) == {f"key_{n:03d}" for n in range(200 - len(named), 200)}
    assert part["cut"]["keys_left_out"] == 200 - len(named) and named["key_199"] == 201
    assert len(_json(named)) <= 256 and part["data"].startswith('{"key_000":"","key_001":"x"')
    assert len(_json(part["data"])) + len(_json(named)) <= 512


def test_positive_tail_input_refusal_after_controlled_growth(ctx, monkeypatch):
    import os
    from pathlib import Path

    from ouroboros import query_data_sql

    monkeypatch.setattr(query_data_sql, "MAX_BYTES", 512)
    path = write(ctx, "logs/tools.jsonl", b'{"n":1}\n')
    original_stat = os.fstat
    original_open = Path.open
    observed = []
    scan_fd = None

    def open_for_scan(self, mode="r", *args, **kwargs):
        nonlocal scan_fd
        stream = original_open(self, mode, *args, **kwargs)
        if self == path and mode == "rb":
            scan_fd = stream.fileno()
        return stream

    def grow_after_stat(fd):
        stat = original_stat(fd)
        if fd == scan_fd and not observed:
            observed.append(stat.st_size)
            with path.open("ab") as stream:
                stream.write(b'{"n":2}\n' * 200)
        return stat

    with monkeypatch.context() as growing:
        growing.setattr(Path, "open", open_for_scan)
        growing.setattr(os, "fstat", grow_after_stat)
        result = call(ctx, op="jsonl", kind="tools_log", tail=2, max_bytes=512)
    print(result)
    assert observed == [8]  # No seek: the size check saw an input below the cap.
    message = refused(result, "tools_log scan (tail=2)", "at least 513 bytes",
                      "fixed 512-byte input budget", "retry")
    assert "tail=0" not in message and "a nonzero tail" not in message
    assert "max_bytes" not in message and "filter" not in message
    # With the append finished, the same request selects a bounded newest window.
    retried = call(ctx, op="jsonl", kind="tools_log", tail=2, max_bytes=512)
    assert retried["data"] == [{"n": 2}, {"n": 2}] and retried["source"]["scan_truncated"]


def _rotated_log(ctx, name, *segments):
    """``logs/<name>.jsonl`` and the archive ``rotate_jsonl_log_if_needed`` leaves: each segment but
    the last is rotated to ``archive/<name>_<stamp>[_<n>].jsonl``. Returns the archive, oldest first."""
    from supervisor.state import rotate_jsonl_log_if_needed

    for index, raw in enumerate(segments):
        write(ctx, f"logs/{name}.jsonl", raw)
        if index < len(segments) - 1:
            rotate_jsonl_log_if_needed(ctx.drive_root, f"{name}.jsonl", name, max_bytes=0)
    return sorted((ctx.drive_root / "archive").glob(f"{name}_*.jsonl"))


def test_a_rotated_log_tail_continues_into_its_newest_archive_segments(ctx):
    """#1701: rotation moves the live file to archive/, so its rows alone read like the whole
    history. A tail they cannot fill continues into the newest segments, exact rows oldest first;
    the files read are named, the unopened rest counted, and tail=0 says it read only the live file."""
    lines = [b'{"n":%d}\n' % n for n in range(6)]
    archived = _rotated_log(ctx, "events", *(b"".join(lines[at:at + 2]) for at in (0, 2, 4)))
    assert len(archived) == 2
    newest = call(ctx, op="jsonl", kind="events_log", tail=3, save_as="tail.jsonl")
    assert newest["data"] == [{"n": 3}, {"n": 4}, {"n": 5}] and saved(ctx, newest) == b"".join(lines[3:])
    assert newest["source"]["rotation"] == {"segments": [f"archive/{archived[1].name}", "logs/events.jsonl"],
                                            "unopened": 1, "gaps": []}
    assert newest["source"]["scan_truncated"] is False  # the three newest rows are all there
    assert call(ctx, op="jsonl", kind="events_log", tail=4, select="[*].n")["data"] == [2, 3, 4, 5]
    oldest = call(ctx, op="jsonl", kind="events_log", filter={"field": "n", "op": "eq", "value": 1})
    assert oldest["data"] == [{"n": 1}] and oldest["source"]["scan_truncated"] is False
    assert oldest["source"]["rotation"] == {
        "segments": [*(f"archive/{path.name}" for path in archived), "logs/events.jsonl"], "unopened": 0, "gaps": []}
    live = call(ctx, op="jsonl", kind="events_log", tail=0, save_as="live.jsonl")
    assert live["data"] == [{"n": 4}, {"n": 5}] and saved(ctx, live) == b"".join(lines[4:])
    assert live["source"]["scan_truncated"] is True  # rows older than the live file were not read
    assert live["source"]["rotation"] == {"segments": ["logs/events.jsonl"], "unopened": 2, "gaps": []}


@pytest.mark.parametrize("rotations", [1, 2])
@pytest.mark.parametrize("missing_anchor", [False, True])
def test_backfill_uses_the_observed_live_generation(ctx, monkeypatch, rotations, missing_anchor):
    """Use real rename-based rotations between reading live and listing older files."""
    from ouroboros.tools import query_data
    from supervisor.state import rotate_jsonl_log_if_needed

    older = b'{"n":0}\n'
    current = json.dumps({"n": 1, "padding": "x" * 800_000}).encode() + b"\n"
    _rotated_log(ctx, "tools", older, current)
    original = query_data._jsonl

    def rotate_after_read(*args, **kwargs):
        result = original(*args, **kwargs)
        for n in range(rotations):
            rotate_jsonl_log_if_needed(ctx.drive_root, "tools.jsonl", "tools")
            write(ctx, "logs/tools.jsonl", current.replace(b'"n": 1', b'"n": %d' % (n + 2)))
        if missing_anchor:
            for segment in (ctx.drive_root / "archive").glob("tools_*.jsonl"):
                stat = segment.stat()
                if (stat.st_dev, stat.st_ino) == result[-1]:
                    segment.rename(segment.with_name("not-listed.jsonl"))
                    break
        return result

    monkeypatch.setattr(query_data, "_jsonl", rotate_after_read)
    result = call(ctx, op="jsonl", kind="tools_log", tail=10, max_bytes=2_000_000,
                  save_as="observed-generation.jsonl")
    assert [row["n"] for row in result["data"]] == ([1] if missing_anchor else [0, 1])
    assert saved(ctx, result) == (b"" if missing_anchor else older) + current
    assert result["source"]["scan_truncated"] is missing_anchor
    assert result["source"]["rotation"]["gaps"] == (["live_generation_unresolved"] if missing_anchor else [])


def test_archive_rows_spend_the_same_input_budget_and_a_clipped_window_says_so(ctx, monkeypatch):
    from ouroboros import query_data_sql

    monkeypatch.setattr(query_data_sql, "MAX_BYTES", 512)
    archived = _rotated_log(ctx, "tools", b'{"n":0}\n' * 100, b'{"n":1}\n' * 100, b'{"n":2}\n' * 10)
    result = call(ctx, op="jsonl", kind="tools_log", tail=100, select="[*].n", max_bytes=512)
    # The 80 live bytes leave 432 of 512: exactly 54 complete rows from the newer segment.
    # A boundary on LF must not discard the first complete row; the older segment stays unopened.
    assert result["data"] == [1] * 54 + [2] * 10 and result["source"]["scan_truncated"] is True
    assert result["source"]["rotation"] == {"segments": [f"archive/{archived[1].name}", "logs/tools.jsonl"],
                                            "unopened": 1, "gaps": []}


@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize("budget", [512, 511])
def test_clipped_tail_keeps_complete_boundary_rows_and_exact_saved_bytes(ctx, monkeypatch, rotated, budget):
    """Both live and archived windows keep a whole first row, but omit a genuinely partial one."""
    from ouroboros import query_data_sql

    monkeypatch.setattr(query_data_sql, "MAX_BYTES", budget)
    one, two = b'{"n":1}        \n', b'{"n":2}        \n'
    live_count = 10 if rotated else 0
    if rotated:
        _rotated_log(ctx, "tools", one * 100, two * live_count)
    else:
        write(ctx, "logs/tools.jsonl", one * 100)
    count = (budget - len(two) * live_count) // len(one)
    result = call(ctx, op="jsonl", kind="tools_log", tail=100, max_bytes=budget, save_as="boundary.jsonl")
    assert result["data"] == [{"n": 1}] * count + [{"n": 2}] * live_count
    assert saved(ctx, result) == one * count + two * live_count
    assert result["source"]["scan_truncated"] is True


def test_archive_gaps_are_named_and_never_leave_a_hole(ctx, tmp_path_factory):
    """A torn or malformed archived row is skipped and named (the live file stays strict); the live
    file, already rotated into the archive, is not read twice; a segment the actor may not open ends
    the window there instead of leaving a hole in it."""
    import os

    archived = _rotated_log(ctx, "supervisor", b'{"n":1}\n', b'{"n":2}\nnot json\n{"n":3}', b'{"n":4}\n')
    os.link(ctx.drive_root / "logs/supervisor.jsonl", ctx.drive_root / "archive/supervisor_99991231T235959.jsonl")
    result = call(ctx, op="jsonl", kind="supervisor_log", tail=10)
    assert result["data"] == [{"n": 1}, {"n": 2}, {"n": 4}] and result["source"]["scan_truncated"] is False
    assert result["source"]["rotation"] == {
        "segments": [*(f"archive/{path.name}" for path in archived), "logs/supervisor.jsonl"],
        "unopened": 0, "gaps": ["malformed_jsonl", "torn_archive_line"]}
    outside = tmp_path_factory.mktemp("outside") / "supervisor.jsonl"
    outside.write_bytes(b'{"n":"outside"}\n')
    archived[0].unlink()
    archived[0].symlink_to(outside)
    stopped = call(ctx, op="jsonl", kind="supervisor_log", tail=10)
    assert stopped["data"] == [{"n": 2}, {"n": 4}] and stopped["source"]["scan_truncated"] is True
    assert stopped["source"]["rotation"]["unopened"] == 1 and "refused_source" in stopped["source"]["rotation"]["gaps"]
    assert "outside" not in json.dumps(stopped)


def test_ids_share_one_input_budget_and_a_single_document_is_bound_by_the_fixed_one(ctx, monkeypatch):
    from ouroboros import query_data_sql

    store.update_task(ctx.drive_root, "caller", lambda _: {"status": "completed", "result": "a" * 300})
    store.update_task(ctx.drive_root, "second", lambda _: {"status": "completed", "result": "b" * 300})
    with store.open_store(ctx.drive_root, write=False) as txn:
        stored = dict(txn.conn.execute("SELECT task_id, length(CAST(body AS BLOB)) FROM task_bodies").fetchall())
    first = len(json.dumps(call(ctx, op="json", kind="task_result", ids=["caller"])["data"], ensure_ascii=False,
                           sort_keys=True, separators=(",", ":")).encode("utf-8"))
    budget = max(stored["caller"], stored["second"], first) + 10
    assert first + stored["second"] > budget  # each fits alone, stored and reconstructed; together they do not
    monkeypatch.setattr(query_data_sql, "MAX_BYTES", budget)
    refused(call(ctx, op="json", kind="task_result", ids=["caller", "second"], max_bytes=budget),
            f"task_result second as stored is {stored['second']} bytes, over the {budget - first} bytes "
            f"earlier ids left of the {budget}-byte input budget; query fewer ids per call")
    assert call(ctx, op="json", kind="task_result", ids=["second"], select="result", max_bytes=budget)["data"] == "b" * 300
    monkeypatch.setattr(query_data_sql, "MAX_BYTES", 256)
    for narrowed in ({}, {"select": "status"}):
        refused(call(ctx, op="json", kind="task_result", ids=["second"], max_bytes=256, **narrowed),
                f"task_result second as stored is {stored['second']} bytes, over the fixed 256-byte input budget",
                "select and max_bytes apply after this read and cannot admit it")


def test_text_output_counts_its_canonical_json_and_saves_its_exact_bytes(ctx):
    text = "é" * 150  # 300 UTF-8 bytes; 302 as a canonical JSON string
    write(ctx, "state/queue_snapshot.json", json.dumps({"note": text}, ensure_ascii=False).encode("utf-8"))
    part = call(ctx, op="json", kind="queue_snapshot", select="note", format="text", max_bytes=301)
    assert part["data"] == "é" * 149 and "raise max_bytes to at least 302 " in part["cut"]["rest"], part
    result = call(ctx, op="json", kind="queue_snapshot", select="note", format="text", max_bytes=302, save_as="note.txt")
    assert result["status"] == "ok" and saved(ctx, result) == text.encode("utf-8")


def _shared_queue(ctx, rows=6, filler=""):
    """A queue snapshot as queue_publication writes it: a repeated task value once, under $shared."""
    from ouroboros.shared_values import SHARED_KEY, token

    digest = hashlib.sha256(b"shared objective").hexdigest()
    document = {"worker_pool": {"total": 3}, "filler": filler, SHARED_KEY: {digest: "o" * 300},
                "running": [{"id": f"t{n}", "task": {"objective": token(digest), "metadata": {"note": token(digest)}}}
                            for n in range(rows)]}
    raw = json.dumps(document).encode("utf-8")
    write(ctx, "state/queue_snapshot.json", raw)
    return raw


def test_a_selected_shared_queue_snapshot_is_measured_after_select(ctx, monkeypatch):
    """#1701: a shared queue value is stored once, so the whole expansion's canonical JSON can pass the
    input budget its file fits. A selection, through shared values too, runs on the same in-memory
    expansion; only it is canonicalized and bounded by max_bytes. The file still spends the input
    budget, and a reference its table lacks still refuses, whatever is selected."""
    from ouroboros import query_data_sql
    from ouroboros.queue_observation import expand_shared
    from ouroboros.tools.query_data import SelectorError, _select

    raw = _shared_queue(ctx)
    expanded = expand_shared(json.loads(raw))
    whole = len(json.dumps(expanded, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    budget = 2048
    assert len(raw) < budget < whole
    monkeypatch.setattr(query_data_sql, "MAX_BYTES", budget)
    refused(call(ctx, op="json", kind="queue_snapshot", max_bytes=budget),
            f"queue_snapshot as canonical JSON is {whole} bytes, over the fixed {budget}-byte input budget",
            "select the part you need")
    pool = call(ctx, op="json", kind="queue_snapshot", select="worker_pool", max_bytes=256, save_as="pool.json")
    assert pool["status"] == "ok" and pool["reconstructed"] is True and saved(ctx, pool) == b'{"total":3}'
    for selector in ("running[*].task.metadata.note", "running[5].task", "running[*].id"):
        through = call(ctx, op="json", kind="queue_snapshot", select=selector, max_bytes=budget)
        assert through["status"] == "ok" and through["data"] == _select(expanded, selector), (selector, through)
    with pytest.raises(SelectorError) as expected:
        _select(expanded, "running[0].task.objective.text")
    refused(call(ctx, op="json", kind="queue_snapshot", select="running[0].task.objective.text", max_bytes=budget),
            str(expected.value))
    running = call(ctx, op="json", kind="queue_snapshot", select="running", max_bytes=budget)
    assert running["status"] == "ok" and running["data"].startswith('[{"id":"t0"'), running
    assert running["cut"]["rest"].startswith(f"no max_bytes admits it (at most {budget}); narrow it with select; ")
    broken = json.loads(raw)
    broken["$shared"] = {}
    write(ctx, "state/queue_snapshot.json", json.dumps(broken).encode("utf-8"))
    refused(call(ctx, op="json", kind="queue_snapshot", select="worker_pool", max_bytes=256),
            "names a shared value it does not carry")
    _shared_queue(ctx, filler="x" * budget)  # the file itself past the budget: select cannot admit it
    refused(call(ctx, op="json", kind="queue_snapshot", select="worker_pool", max_bytes=256),
            f"queue_snapshot is larger than the fixed {budget}-byte input budget",
            "select and max_bytes apply after this read and cannot admit it")


def test_plane_selects_only_a_log_and_never_beside_a_child(ctx):
    write(ctx, "logs/events.jsonl", b'{"n":1}\n')
    refused(call(ctx, op="jsonl", kind="events_log", plane="installation"), 'plane="installation": use canonical')
    refused(call(ctx, op="json", kind="queue_snapshot", plane="canonical"),
            'plane="canonical" applies only to a kind=*_log; omit it')
    refused(call(ctx, op="jsonl", kind="events_log", plane="canonical", child_task_id="second"), "give one")
    # This caller's drive is the installation's: the selector reads the same file under the owner's name.
    own = call(ctx, op="jsonl", kind="events_log", plane="canonical")
    assert own["data"] == [{"n": 1}] and own["source"]["plane"] == "canonical"
    assert call(ctx, op="jsonl", kind="events_log")["source"]["plane"] == "caller"
    gone = call(ctx, op="jsonl", kind="tools_log")
    assert gone["code"] == "not_found" and "plane=" not in gone["message"]  # no other installation log to name


def child(ctx, identity, parent="caller"):
    from ouroboros.task_custody import HEADLESS_TASKS_DIR
    store.update_task(ctx.drive_root, identity, lambda _: {"parent_task_id": parent, "root_task_id": "caller", "status": "completed"})
    root = ctx.drive_root / HEADLESS_TASKS_DIR / identity / "data"
    root.mkdir(parents=True)
    path = root / "task_drives" / identity / "delegated_runs" / "run-one.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"primary_output":{"text":"exact child output"}}', encoding="utf-8")
    return root


def test_owned_child_grandchild_and_nonowned_drive(ctx):
    owned = child(ctx, "child")
    child(ctx, "grandchild", parent="child")
    child(ctx, "stranger", parent="unrelated")
    for identity in ("child", "grandchild"):
        result = call(ctx, op="json", kind="run", child_task_id=identity, ids=["run-one"],
                      select="primary_output.text", format="text", save_as=identity + ".txt")
        assert result["status"] == "ok", result
        assert saved(ctx, result) == b"exact child output"
    assert not (owned / "task_results/artifacts/caller/child.txt").exists()
    blocked = call(ctx, op="json", kind="run", child_task_id="stranger", ids=["run-one"])
    assert blocked["status"] == "blocked" and blocked["code"] == "access_denied"
    # A child's shared root_task_id never grants a sibling's drive.
    child_ctx = ToolContext(repo_dir=ctx.repo_dir, drive_root=owned, task_id="child", budget_drive_root=str(ctx.drive_root))
    assert call(child_ctx, op="json", kind="run", child_task_id="stranger", ids=["run-one"])["status"] == "blocked"
    assert call(child_ctx, op="json", kind="task_result", ids=["caller"], select="result")["data"] == "first"


def test_shared_drive_run_uses_the_delegate_writer_location(ctx):
    """#1573: the writer retains a run's terminal JSON once in the staging task's canonical
    store and the run's custody row names it; a pre-retention run keeps its task-drive file."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_output import _stage_full_output
    from ouroboros.task_custody import HEADLESS_TASKS_DIR

    store.update_task(ctx.drive_root, "child", lambda _: {"parent_task_id": "caller", "status": "completed"})
    child_ctx = ToolContext(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root, task_id="child")
    raw = '{ "primary_output": {"text": "shared child output"} }\n'
    staged = _stage_full_output(child_ctx, "run-one", raw)
    retained = ctx.drive_root / "task_results" / "artifacts" / "child" / staged["source"]["path"]
    assert staged["abs_path"] == str(retained) and retained.read_bytes() == raw.encode("utf-8")
    for run_id, owner in (("run-one", "child"), ("run-legacy", "child"), ("run-other", "second")):
        assert custody.record_started(ctx.drive_root, custody.RunCustody(
            run_id=run_id, task_id=owner, route_id="r", ledger_root=str(ctx.drive_root)))
    assert custody.emit(ctx.drive_root, custody.OUTPUT_SPILLED, {
        "run_id": "run-one", "task_id": "child", "artifact": staged["source"]["path"], "source": staged["source"],
        "staged": True, "full_content": True, "sha256": staged["sha256"]})
    assert not (ctx.drive_root / HEADLESS_TASKS_DIR / "child").exists()
    result = call(ctx, op="json", kind="run", child_task_id="child", ids=["run-one"], save_as="shared-run.json")
    assert result["status"] == "ok", result
    assert saved(ctx, result) == raw.encode("utf-8")
    legacy = write(ctx, "task_drives/child/delegated_runs/run-legacy.json", b'{"legacy": true}\n')
    assert call(ctx, op="json", kind="run", child_task_id="child", ids=["run-legacy"])["data"] == {"legacy": True}
    # Another task's retained run is not the selected child's: no path reaches it here.
    other = _stage_full_output(ToolContext(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root, task_id="second"),
                               "run-other", raw)
    assert custody.emit(ctx.drive_root, custody.OUTPUT_SPILLED, {
        "run_id": "run-other", "task_id": "second", "artifact": other["source"]["path"], "source": other["source"],
        "staged": True, "full_content": True, "sha256": other["sha256"]})
    assert call(ctx, op="json", kind="run", child_task_id="child", ids=["run-other"])["status"] != "ok"
    # Retained bytes that no longer match the custody ref are refused, never served.
    retained.write_bytes(raw.replace("shared", "SHARED").encode("utf-8"))
    assert call(ctx, op="json", kind="run", child_task_id="child", ids=["run-one"])["status"] != "ok"
    assert legacy.exists()


@pytest.mark.parametrize("identity", ["../caller", "a\\b", "C:caller"])
def test_names_refuse_paths(ctx, identity):
    assert call(ctx, op="json", kind="task_result", ids=[identity])["status"] == "error"
    assert call(ctx, op="json", kind="task_result", ids=["caller"], save_as=identity)["status"] == "error"
    assert call(ctx, op="sql", db=identity, query="SELECT 1")["status"] == "error"


def test_symlink_escapes_and_secrets_but_skill_reads_work(ctx, tmp_path):
    from ouroboros.tools.core_secret_paths import is_runtime_secret_target
    state = write(ctx, "state/skills/example/review_job.json", b'{"status":"done"}')
    assert is_runtime_secret_target(state, ctx.repo_dir, data_root=ctx.drive_root, ctx=ctx)
    assert call(ctx, op="json", kind="skill_state", ids=["example"])["data"] == {"status": "done"}
    secret = write(ctx, "settings.json", b'{"value":"fake-key-for-tests"}')
    state.unlink()
    state.symlink_to(secret)
    assert call(ctx, op="json", kind="skill_state", ids=["example"])["status"] == "blocked"
    outside = tmp_path.parent / (tmp_path.name + "-outside.json")
    outside.write_text('{"ordinary":true}', encoding="utf-8")
    target = ctx.drive_root / "state" / "queue_snapshot.json"
    target.symlink_to(outside)
    assert call(ctx, op="json", kind="queue_snapshot")["status"] == "blocked"
    target.unlink()
    target.hardlink_to(secret)
    assert call(ctx, op="json", kind="queue_snapshot")["status"] == "blocked"


def test_blob_exact_bytes_projection_limits_and_packed_resolver(ctx, monkeypatch):
    raw = '{ "text": "λ\\r\\n", "z":2 }\n'.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    path = write(ctx, f"observability/blobs/{digest}.json.gz", gzip.compress(raw))
    result = call(ctx, op="blob", sha256=digest, save_as="blob.json")
    assert saved(ctx, result) == raw
    projected = call(ctx, op="blob", sha256=digest, select="text", format="text", save_as="blob.txt")
    assert saved(ctx, projected) == "λ\r\n".encode("utf-8")
    ref = observability.write_blob(ctx.drive_root, {"big": "x" * 10000})
    assert observability.read_blob_ref(ctx.drive_root, ref) == {"big": "x" * 10000}
    with pytest.raises(ValueError, match="byte limit"):
        observability.read_blob_ref(ctx.drive_root, ref, max_bytes=100)
    with pytest.raises(ValueError, match="size"):
        observability.read_blob_ref(ctx.drive_root, {key: value for key, value in ref.items() if key != "size"})
    path.write_bytes(gzip.compress(b'{"changed":true}'))
    assert call(ctx, op="blob", sha256=digest)["status"] == "error"
    path.unlink()
    seen = []

    def packed(root, ref, **kwargs):
        seen.append((root, ref, kwargs))
        return raw

    monkeypatch.setattr(observability, "read_blob_ref", packed)
    assert call(ctx, op="blob", sha256=digest)["data"]["z"] == 2
    assert seen[0][2]["raw_bytes"] and seen[0][2]["max_bytes"] > 0


def test_money_defaults_direct_and_missing_packs_are_typed(ctx, monkeypatch):
    from ouroboros import query_data_sql, usage_store
    usage_store.migrate_from_journal(ctx.drive_root)
    requests = []
    monkeypatch.setattr(query_data_sql, "run_sql", lambda *a, **kw: requests.append(kw) or {"status": "ok", "data": 1})
    for snapshot in (None, False, True):
        assert call(ctx, op="sql", db="money", query="SELECT 1", snapshot=snapshot)["status"] == "ok"
    assert [request["snapshot"] for request in requests] == [False, False, True]
    no_packs = call(ctx, op="sql", db="packs", query="SELECT 1")
    assert no_packs["status"] == "unavailable" and no_packs["code"] == "no_packs"
    assert not (ctx.drive_root / "observability/packs").exists()


@pytest.mark.parametrize("cache", ["valid", "missing", "quick_check"])
def test_pack_index_sql_answers_the_cache_the_packing_pass_rebuilds(ctx, cache):
    """The plane reads the cache as the packing pass left it and never repairs it: a missing cache is a typed
    ``evidence_unavailable`` refusal the pass owes a rebuild (from the sidecars, which nothing touches); damage
    only a whole-file check sees is answered as the cache stands."""
    from ouroboros import evidence_packs as packs
    from tests import _legacy_packs as legacy
    from tests.test_evidence_packs import _task

    raw = b'{"same": true}'
    _task(ctx.drive_root, "packed", blobs=1, payloads=[raw], handle=raw)
    pack_path, sidecar = legacy.write_pack(ctx.drive_root, "packed", 1, legacy.task_members(ctx.drive_root, "packed"))
    packs.ensure_index(ctx.drive_root)  # the pass's one rebuild, before its writer recorded the pack's rows
    legacy.index(ctx.drive_root, pack_path, sidecar)
    path = packs.packs_dir(ctx.drive_root) / packs.INDEX_NAME
    authority = {p: p.read_bytes() for p in (pack_path, path.parent / "packed.members.json")}
    if cache == "missing":
        path.unlink()
    elif cache == "old_version":
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.executescript("""
                ALTER TABLE members RENAME TO previous_members;
                CREATE TABLE members (sha256 TEXT, task_id TEXT, generation INTEGER, offset INTEGER,
                    size INTEGER, kind TEXT, PRIMARY KEY (sha256, task_id, generation));
                INSERT OR REPLACE INTO members SELECT * FROM previous_members;
                DROP TABLE previous_members;
                UPDATE meta SET value='1' WHERE key='schema_version';
            """)
            assert conn.execute("SELECT count(*) FROM members").fetchone() == (1,)
    elif cache == "quick_check":
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.executescript("""
                CREATE TABLE damaged(value INTEGER CHECK(value=0));
                PRAGMA ignore_check_constraints=ON;
                INSERT INTO damaged VALUES (1);
                DELETE FROM members WHERE kind='checkpoint';
                PRAGMA ignore_check_constraints=OFF;
            """)
            assert conn.execute("PRAGMA quick_check").fetchall() != [("ok",)]
    query = "SELECT kind, size FROM members ORDER BY kind"
    result = call(ctx, op="sql", db="packs", query=query, timeout_sec=5)
    if cache == "missing":
        assert (result["status"], result["code"], result["reason"]) == ("unavailable", "evidence_unavailable", "damaged")
        assert not path.exists() and packs.index_owed(ctx.drive_root)
        packs.ensure_index(ctx.drive_root)  # the packing pass's builder
        result = call(ctx, op="sql", db="packs", query=query, timeout_sec=5)
    assert result["status"] == "ok", result
    if cache == "quick_check":  # damage only a whole-file check sees: no reader runs one, the cache answers as it stands
        assert result["data"]["rows"] == [["json", len(raw)]], result
        return
    assert result["data"]["rows"] == [["checkpoint", len(raw)], ["json", len(raw)]], result
    assert authority == {p: p.read_bytes() for p in authority}
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA quick_check").fetchall() == [("ok",)]
        assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone() == (str(packs.INDEX_SCHEMA_VERSION),)


def test_a_blob_whose_place_is_unknown_now_answers_typed_apart_from_absence_and_damage(ctx):
    """``op=blob`` over a packed blob while the packer holds the index past the read's wait: the typed
    ``evidence_unavailable`` answer with its reason (the address stays good; nothing is retried or read
    from the owner plane). A sha no pack holds stays ``not_found``, a damaged pack stays an error, and once
    the index is free the same call returns the bytes."""
    from ouroboros import evidence_packs as packs
    from tests import _legacy_packs as legacy
    from tests.test_evidence_packs import _task

    refs, _ = _task(ctx.drive_root, "packed", blobs=1)
    assert legacy.pack_settled(ctx.drive_root)["packed"] == 1
    sha = refs[0]["sha256"]
    with store.name_lock(ctx.drive_root, packs.INDEX_LOCK_NAME, timeout_sec=0), store.acquisition_budget(0.1):
        held = call(ctx, op="blob", sha256=sha, blob_kind="json")
    assert (held["status"], held["code"], held["reason"]) == ("unavailable", "evidence_unavailable", "busy"), held
    answered = call(ctx, op="blob", sha256=sha, blob_kind="json")
    assert answered["status"] == "ok" and answered["data"]["message"]["content"].startswith("answer packed"), answered
    assert call(ctx, op="blob", sha256="0" * 64, blob_kind="json")["code"] == "not_found"
    pack = packs.packs_dir(ctx.drive_root) / "packed.xz"
    damaged = bytearray(pack.read_bytes())
    damaged[len(damaged) // 2] ^= 0xFF
    pack.write_bytes(bytes(damaged))
    packs._READERS.clear()
    broken = call(ctx, op="blob", sha256=sha, blob_kind="json")
    assert (broken["status"], broken["code"]) == ("error", "query_failed") and "evidence_corrupt" in broken["message"]


def test_no_packs_depends_on_sidecars_not_an_empty_cache(ctx):
    from ouroboros import evidence_packs as packs
    packs.ensure_index(ctx.drive_root)
    result = call(ctx, op="sql", db="packs", query="SELECT count(*) FROM members")
    assert result["status"] == "unavailable" and result["code"] == "no_packs", result


@pytest.mark.parametrize("kwargs,message", [
    ({"select": "rows..value"}, "select/filter fields accept dotted keys"),
    ({"max_bytes": 0}, "max_bytes=0: use an integer from 256 to 8388608"),
    ({"max_bytes": "4096"}, 'max_bytes="4096": use an integer from 256 to 8388608'),
])
def test_invalid_requests_are_rejected_before_reading(ctx, kwargs, message):
    assert call(ctx, op="jsonl", kind="events_log")["status"] == "unavailable"
    refused(call(ctx, op="jsonl", kind="events_log", **kwargs), message)


@pytest.mark.parametrize("kwargs,message", [
    ({"op": "sql", "query": "SELECT 1", "kind": "tools_log"}, 'kind="tools_log" applies only to op=json or op=jsonl'),
    ({"op": "sql", "query": "SELECT 1", "tail": 5}, "tail=5 applies only to op=jsonl; omit it; max_rows bounds rows for op=sql"),
    ({"op": "json", "kind": "queue_snapshot", "tail": 5}, "tail=5 applies only to op=jsonl; omit it"),
    ({"op": "json", "kind": "queue_snapshot", "filter": {"field": "a", "op": "eq", "value": 1}},
     'filter={"field": "a", "op": "eq", "value": 1} applies only to op=jsonl; omit it'),
    ({"op": "blob", "sha256": "0" * 64, "ids": ["caller"]}, 'ids=["caller"] applies only to op=json or op=jsonl'),
    ({"op": "json", "kind": "queue_snapshot", "blob_kind": "txt"}, 'blob_kind="txt" applies only to op=blob'),
    ({"op": "json"}, 'kind="": op=json needs one of task_result, review_ledger'),
    ({"op": "jsonl", "kind": "queue_snapshot", "tail": 5},
     'kind=queue_snapshot requires op=json; tail=5 applies only to op=jsonl: send op="json" without it'),
    ({"op": "lines"}, 'op="lines": use sql, json, jsonl or blob'),
])
def test_another_operations_parameter_is_named_with_its_owner(ctx, kwargs, message):
    """#1801: applicability is answered before any read, with the operation's own alternative."""
    write(ctx, "state/queue_snapshot.json", b'{"a":1}')
    message_text = refused(call(ctx, **kwargs), message)
    if kwargs["op"] in {"json", "blob"}:
        assert "bounds rows" not in message_text  # these operations have no row control to offer


def test_the_one_operation_a_kind_takes_is_read_for_the_other_and_named(ctx):
    """A kind exactly one of json/jsonl reads names its operation: the other one takes it, disclosed;
    jsonl's own filter or tail on a JSON kind still asks for rows it lacks and is refused with the call."""
    write(ctx, "task_results/artifacts/caller/verification_receipts.jsonl", b'{"pass":true}\n{"pass":false}\n')
    write(ctx, "state/queue_snapshot.json", b'{"a":1}')
    plain = call(ctx, op="jsonl", kind="verification_receipts", tail=1)
    assert plain["data"] == [{"pass": False}] and "notes" not in plain
    lines = call(ctx, op="json", kind="verification_receipts", tail=1)  # the tail is kept, not dropped
    assert lines["status"] == "ok" and lines["data"] == plain["data"] and lines["source"]["op"] == "jsonl"
    assert lines["notes"] == ["op='json' read as op='jsonl': kind=verification_receipts is read only by op=jsonl; "
                              "tail=1 limits the read to its last 1 rows"]
    default = call(ctx, op="json", kind="verification_receipts")  # the default tail is named in the note
    assert default["data"] == [{"pass": True}, {"pass": False}] and default["notes"][0].endswith(
        "; tail=100 limits the read to its last 100 rows")
    # The note describes the request, so it stays true when nothing could be read (a refused bound, a missing file).
    bounded = call(ctx, op="json", kind="verification_receipts", max_rows=0)
    assert bounded["status"] != "ok" and all("were read" not in note for note in bounded.get("notes", []))
    document = call(ctx, op="jsonl", kind="queue_snapshot")
    assert document["data"] == {"a": 1} and document["source"]["op"] == "json"
    assert document["notes"] == ["op='jsonl' read as op='json': kind=queue_snapshot is read only by op=json"]
    canonical = call(ctx, op="json", kind="queue_snapshot")
    assert (canonical["status"], canonical["data"]) == ("ok", {"a": 1}) and "notes" not in canonical
    refused(call(ctx, op="jsonl", kind="queue_snapshot", filter={"field": "a", "op": "eq", "value": 1}),
            'filter={"field": "a", "op": "eq", "value": 1} applies only to op=jsonl: send op="json" without it')
    # A filter the kind cannot take is refused for the kind first, so the advice is one call, not two refusals.
    message = refused(call(ctx, op="jsonl", kind="queue_snapshot", filter={"field": "", "op": "eq", "value": 1}),
                      'kind=queue_snapshot requires op=json; filter=')
    assert "select/filter fields" not in message and "filter requires" not in message


def test_a_default_valued_parameter_of_another_operation_takes_the_omitted_path(ctx):
    """Naming a documented default is never a different request (DEVELOPMENT 02)."""
    write(ctx, "logs/events.jsonl", b'{"n":1}\n')
    write(ctx, "state/queue_snapshot.json", b'{"a":1}')
    defaults = {"db": "current", "query": "", "max_rows": 100, "timeout_sec": 1, "sha256": "",
                "blob_kind": "json", "state_file": "review_job"}
    assert call(ctx, op="jsonl", kind="events_log", **defaults)["data"] == [{"n": 1}]
    assert call(ctx, op="json", kind="queue_snapshot", tail=100, timeout_sec=1.0)["data"] == {"a": 1}
    assert call(ctx, op="sql", query="SELECT 1 AS one", kind="", tail=100)["data"]["rows"] == [[1]]


def test_schema_states_where_each_limit_and_parameter_applies():
    properties = get_tools()[0].schema["parameters"]["properties"]
    max_bytes = properties["max_bytes"]["description"]
    assert "Output budget after select/filter/tail (canonical JSON counts)" in max_bytes
    assert "op=sql stops fetching rows at it (truncated=true) before select" in max_bytes
    assert "fixed 8 MiB input budget, shared by ids, is separate and precedes select" in max_bytes
    assert "8 MiB scan window shared by ids (256 MiB for knowledge_history)" in properties["tail"]["description"]
    assert "A *_log tail continues into its newest archive segments" in properties["tail"]["description"]
    assert "a selected queue_snapshot spends only its file there" in max_bytes
    assert properties["plane"]["enum"] == ["canonical"] and "default" not in properties["plane"]
    assert properties["plane"]["description"].startswith("*_log kinds only: the installation's log")
    assert properties["filter"]["description"] == "op=jsonl only; keeps whole rows before tail."
    assert properties["state_file"]["description"] == "kind=skill_state only."
    assert properties["blob_kind"]["description"] == "op=blob only."


def test_real_registry_light_children_and_typed_errors(ctx, monkeypatch):
    from ouroboros import safety
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    assert registry._module_load_omissions == []
    assert "query_data" in registry._FROZEN_TOOL_MODULES
    assert safety.TOOL_POLICY["query_data"] == safety.POLICY_SKIP
    for names in (caps.CORE_TOOL_NAMES, caps.LOCAL_READONLY_SUBAGENT_TOOL_NAMES,
                  caps.ACTING_SUBAGENT_TOOL_NAMES, caps.READ_ONLY_PARALLEL_TOOLS, caps.PAGEABLE_TOOL_RESULTS):
        assert "query_data" in names
    for constraint in ({}, {"mode": "local_readonly_subagent"},
                       {"mode": "acting_subagent", "surface": "self_worktree", "root_task_id": "caller"}):
        ctx.task_constraint = constraint
        registry.set_context(ctx)
        assert registry.get_schema_by_name("query_data") is not None
        result = registry.execute_result("query_data", {"op": "json", "kind": "task_result", "ids": ["caller"]})
        assert result.status == "ok", result.text
        denied = registry.execute_result("query_data", {"op": "sql", "query": "DELETE FROM tasks"})
        assert denied.status == "error", denied.text
        # A schema-valid argument of another operation is refused typed, with this operation's repair.
        misplaced = registry.execute_result("query_data", {"op": "jsonl", "kind": "events_log", "max_rows": 20})
        assert (misplaced.status, misplaced.code) == ("error", "TOOL_ERROR"), misplaced.text
        assert json.loads(misplaced.text)["message"] == "max_rows=20 applies only to op=sql; omit it; tail bounds rows for op=jsonl"
    schema = get_tools()[0].schema["parameters"]
    assert "path" not in schema["properties"] and "root" not in schema["properties"]


@pytest.mark.parametrize("retained_store", [True, False])
def test_native_inspection_queries_stay_on_selected_data_plane(ctx, retained_store):
    from ouroboros.review_native_episode import inspection_registry
    from ouroboros.task_results import write_task_result
    from ouroboros.tool_access import canonical_data_root
    from ouroboros.usage_accounting import UsageScope, usage_scope

    write_task_result(ctx.drive_root, "caller", "running", root_task_id="caller")
    retained = ctx.drive_root / "retained-review"
    retained.mkdir()
    if retained_store:
        store_import.ensure_current_store(retained, with_children=False)
        store.update_task(retained, "caller", lambda _: {"status": "failed", "result": "retained"})
    retained_ctx = ToolContext(repo_dir=ctx.repo_dir, drive_root=retained, task_id="caller")
    for relative in ("state/review_ledger/record.json", "state/skills/example/review_job.json"):
        write(ctx, relative, b'{"plane":"live"}')
        write(retained_ctx, relative, b'{"plane":"retained"}')
    with usage_scope(UsageScope(drive_root=ctx.drive_root, task_id="caller", root_task_id="caller")):
        registry, inspection, _ = inspection_registry(str(ctx.repo_dir), retained, "reviewer")
        assert inspection.drive_root == retained
        assert inspection.task_id == "caller" and inspection.task_lifecycle_bound
        assert canonical_data_root(inspection) == ctx.drive_root  # Budget/Pause keep their owner.
        task = registry.execute_result("query_data", {"op": "json", "kind": "task_result", "ids": ["caller"], "select": "result"})
        facts = registry.execute_result("query_data", {"op": "sql", "query": "SELECT status FROM tasks"})
        if retained_store:
            assert task.status == "ok" and json.loads(task.text)["data"] == "retained", task.text
            assert facts.status == "ok" and json.loads(facts.text)["data"]["rows"] == [["failed"]], facts.text
        else:
            for result in (task, facts):
                assert result.status == "unavailable", result.text
                assert json.loads(result.text)["code"] == "not_found"
            assert not store.store_path(retained).exists()
        file_read = registry.execute_result("read_file", {"root": "runtime_data", "path": "state/review_ledger/record.json"})
        assert file_read.status == "ok" and '"plane":"retained"' in file_read.text, file_read.text
        for kind, identity in (("review_ledger", "record"), ("skill_state", "example")):
            result = registry.execute_result("query_data", {"op": "json", "kind": kind, "ids": [identity]})
            assert result.status == "ok" and json.loads(result.text)["data"] == {"plane": "retained"}, result.text


def test_delivery_retains_the_complete_query_before_cut(ctx):
    from tests.test_tool_result_delivery import _deliver, _row, _source_ref, _view_json
    from tests._tool_result_delivery_shared import measured_fit
    write(ctx, "state/queue_snapshot.json", json.dumps({"text": "large data " * 12000}).encode("utf-8"))
    full = _query_data(ctx, op="json", kind="queue_snapshot", max_bytes=200000)
    assert json.loads(full)["status"] == "ok"
    messages, trace = _deliver(ctx, [_row("query", "query_data", full)], measured_fit(window=12000, reserve=2000))
    shown = messages[0]["content"]
    assert _view_json(shown)["complete_chars"] == len(full)
    ref = _source_ref(shown)
    assert artifacts.read_actor_source_bytes(ctx.drive_root, ctx.task_id, ref) == full.encode("utf-8")
    assert trace["tool_calls"][0]["result_partial"]


def test_direct_current_reads_stop_within_half_the_writers_wait(ctx):
    # A direct current-store read holds the lock task writes wait on; a longer query goes to a snapshot.
    from ouroboros import query_data_sql as sql

    refused = call(ctx, op="sql", query="SELECT 1", timeout_sec=sql.CURRENT_HOLD_SEC + 1)
    assert refused["status"] == "error" and "snapshot=true" in refused["message"]
    assert call(ctx, op="sql", query="SELECT 1", timeout_sec=sql.CURRENT_HOLD_SEC)["status"] == "ok"
    assert call(ctx, op="sql", query="SELECT 1", timeout_sec=sql.CURRENT_HOLD_SEC + 1, snapshot=True)["status"] == "ok"


def test_storage_kind_reads_the_saved_count_from_the_installation_root_and_refuses_a_child(ctx, monkeypatch):
    """``kind="storage"`` is installation-wide: the saved count comes from the canonical root
    through the existing admission; a child selector is refused before any read."""
    from ouroboros import storage

    ctx.is_direct_chat = True
    (ctx.drive_root / "observability").mkdir()
    (ctx.drive_root / "observability" / "a.bin").write_bytes(b"x" * 4096)
    table = [{"id": "model_calls", "group": "records", "roots": [(str(ctx.drive_root), ("observability",))]}]
    record = storage.measure(ctx.drive_root, places=table, sleep=lambda _s: None)
    storage.save_count(ctx.drive_root, record)
    from ouroboros import maintenance_jobs
    from ouroboros.storage_removers import place_removers

    maintenance_jobs.record(ctx.drive_root, "runtime_retirement", state="done", last_error={"class": "OSError", "at": "T"})
    maintenance_jobs.record(ctx.drive_root, "record_compression", state="pending", totals={
        "evidence": {"compressed": 12, "saved_bytes": 4096}, "seats": {"compressed": 3, "saved_bytes": None}})
    result = call(ctx, op="json", kind="storage")
    assert result["status"] == "ok" and result["source"]["kind"] == "storage" and result["reconstructed"] is True
    assert result["data"]["storage_free"] == {}
    assert result["data"]["latest"]["finished_at"] == record["finished_at"] and result["data"]["previous"] is None
    assert set(result["data"]["disk"]) == {"free_bytes", "free_gb", "volume_total_bytes", "volume_total_gb", "disk_read_at"}
    removers = result["data"]["removers"]
    assert removers == place_removers(ctx.drive_root) == storage.count.projection(ctx.drive_root)["removers"], \
        "the per-place facts GET /api/storage serves"
    assert removers["app_state"][0]["last_error"] == {"class": "OSError", "at": "T"}
    assert {place: [fact["compressed"] for fact in removers[place] if fact["id"] == "record_compression"]
            for place in ("task_results", "app_state")} == {"task_results": [12], "app_state": [3]}
    assert call(ctx, op="json", kind="storage", select="latest.places[*].id")["data"] == ["model_calls"]
    monkeypatch.setattr("ouroboros.tools.query_data._child_root", lambda *_a: pytest.fail("storage must not resolve a child"))
    refused = call(ctx, op="json", kind="storage", child_task_id="second")
    assert refused["status"] == "error" and "installation-wide" in refused["message"]
    assert call(ctx, op="json", kind="storage", ids=["x"])["status"] == "error"
    maintenance_jobs.record(ctx.drive_root, "storage_free", state="done", request_id="free-1")
    (ctx.drive_root / "state" / "storage_measurement.json").unlink()
    uncounted = call(ctx, op="json", kind="storage")
    assert uncounted["status"] == "ok" and set(uncounted["data"]) == {"removers", "storage_free", "disk"}, \
        "the removers, the Free receipt and the disk read now come before any count"
    assert uncounted["data"]["storage_free"]["request_id"] == "free-1"
    disk = uncounted["data"]["disk"]
    assert disk["free_gb"] == round(disk["free_bytes"] / 1e9, 1) and disk["disk_read_at"], "the Storage page's decimal GB, dated"
    monkeypatch.setattr("shutil.disk_usage", lambda _path: (_ for _ in ()).throw(OSError("volume gone")))
    assert call(ctx, op="json", kind="storage")["data"]["disk"] == {}, "an unreadable disk is absent, never zero"


@pytest.mark.parametrize("metadata", [{"parent_task_id": "root"}, {"presence": {"binding_id": "place"}}, {"presence": {}}])
def test_scoped_storage_count_does_not_publish_another_tasks_free_receipt(ctx, metadata):
    from ouroboros.storage_free_receipts import write_receipt

    write_receipt(ctx.drive_root, {"request_id": "foreign-request", "state": "done", "actor": "mind:another-root",
                                   "preview": {"plan_id": "foreign-plan", "groups": [{"items": ["private item"]}]}})
    ctx.task_metadata = metadata
    tools = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    tools.set_context(ctx)
    response = json.loads(tools.execute("query_data", {"op": "json", "kind": "storage"}))
    assert response["status"] == "ok" and "disk" in response["data"]
    assert response["data"]["storage_free"] == {"status": "access_blocked"}
    assert "foreign-plan" not in json.dumps(response) and "private item" not in json.dumps(response)


def test_knowledge_history_lists_writes_without_bodies_from_the_installation_root(ctx, monkeypatch):
    """``kind="knowledge_history"``: global knowledge writes, newest first-in-window, bodies left
    out; a fact an old row lacks stays absent; a child selector is refused; a window past the
    read budget is said as truncated."""
    from ouroboros.tools import query_data

    rows = [{"ts": "2026-10-20T00:00:00Z", "topic": "patterns", "mode": "overwrite", "writer": "turn",
             "old_content": "OLD_BODY", "new_content": "NEW_BODY", "new_chars": 8, "summary": "Classes."},
            {"ts": "2026-10-21T00:00:00Z", "topic": "lessons/tests", "mode": "edit", "publication": "source_capture",
             "old_content": "A", "new_content": "B", "new_chars": 1, "summary": "Exit codes."}]
    write(ctx, "memory/knowledge_history.jsonl", b"".join(json.dumps(r).encode() + b"\n" for r in rows))
    result = call(ctx, op="jsonl", kind="knowledge_history", tail=10)
    assert result["status"] == "ok" and result["source"]["kind"] == "knowledge_history"
    assert result["reconstructed"] is True and result["source"]["scan_truncated"] is False
    assert [r["topic"] for r in result["data"]] == ["patterns", "lessons/tests"]
    assert "OLD_BODY" not in json.dumps(result) and "NEW_BODY" not in json.dumps(result)
    assert "publication" not in result["data"][0] and result["data"][1]["publication"] == "source_capture"
    narrowed = call(ctx, op="jsonl", kind="knowledge_history", filter={"field": "topic", "op": "contains", "value": "lessons"})
    assert [r["summary"] for r in narrowed["data"]] == ["Exit codes."]
    assert call(ctx, op="jsonl", kind="knowledge_history", tail=1, select="[0].topic")["data"] == "lessons/tests"
    as_json = call(ctx, op="json", kind="knowledge_history", tail=10)  # a log reads as JSONL, named
    assert as_json["data"] == result["data"] and as_json["notes"][0].startswith("op='json' read as op='jsonl'")
    monkeypatch.setattr("ouroboros.tools.query_data._child_root", lambda *_a: pytest.fail("history has no child"))
    refused = call(ctx, op="jsonl", kind="knowledge_history", child_task_id="second")
    assert refused["status"] == "error" and "global knowledge" in refused["message"]
    monkeypatch.setattr(query_data, "_HISTORY_SCAN_BYTES", 120)
    clipped = call(ctx, op="jsonl", kind="knowledge_history")
    assert clipped["status"] == "ok" and clipped["source"]["scan_truncated"] is True


def test_knowledge_history_input_budget_counts_rows_without_their_bodies(ctx, monkeypatch):
    """The 256 MiB scan window reads whole rows; what spends the input budget is the rows kept
    after bodies are left out, measured before select. Bodies far past the budget are no refusal."""
    from ouroboros import query_data_sql

    row = {"topic": "lessons/tests", "mode": "edit", "summary": "Exit codes.", "old_content": "B" * 4000,
           "new_content": "B" * 4000}
    write(ctx, "memory/knowledge_history.jsonl", b"".join(json.dumps(dict(row, n=n)).encode() + b"\n" for n in range(12)))
    monkeypatch.setattr(query_data_sql, "MAX_BYTES", 512)
    kept = call(ctx, op="jsonl", kind="knowledge_history", tail=5, max_bytes=512)
    assert kept["status"] == "ok" and [r["n"] for r in kept["data"]] == [7, 8, 9, 10, 11]
    stripped = len(json.dumps([{k: v for k, v in dict(row, n=n).items() if not k.endswith("_content")} for n in range(12)],
                              ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for narrowed in ({}, {"select": "[0].topic"}):  # select applies only after the budget check
        refused(call(ctx, op="jsonl", kind="knowledge_history", tail=0, max_bytes=512, **narrowed),
                f"knowledge_history without note bodies is {stripped} bytes, over the fixed 512-byte input budget",
                "keep fewer rows with tail or filter; select applies only after this check")
    narrowed = call(ctx, op="jsonl", kind="knowledge_history", tail=0, max_bytes=512,
                    filter={"field": "n", "op": "eq", "value": 3})
    assert [r["n"] for r in narrowed["data"]] == [3]


def test_knowledge_history_leaves_out_a_change_rows_texts_and_keeps_its_base(ctx, monkeypatch):
    """A row that stores a change carries the removed and added text of a note: like whole bodies it is left out
    before filtering and before the input budget is spent; the row's ``base``, an address, stays."""
    from ouroboros import query_data_sql

    base = {"offset": 0, "sha256": "a" * 64}
    rows = [{"ts": "2026-11-12T00:00:00Z", "topic": "lessons/tests", "mode": "edit", "publication": "source_capture",
             "base": base, "change": [[0, "REMOVED_TEXT " * 300, "ADDED_TEXT " * 300]], "chain_bytes": 7200,
             "summary": "Exit codes.", "n": n} for n in range(6)]
    write(ctx, "memory/knowledge_history.jsonl", b"".join(json.dumps(r).encode() + b"\n" for r in rows))
    result = call(ctx, op="jsonl", kind="knowledge_history", tail=10)
    assert result["status"] == "ok" and "REMOVED_TEXT" not in json.dumps(result) and "ADDED_TEXT" not in json.dumps(result)
    assert [(r["base"], r["chain_bytes"], "change" in r) for r in result["data"]] == [(base, 7200, False)] * 6
    assert call(ctx, op="jsonl", kind="knowledge_history",  # a filter never sees the texts it would return
                filter={"field": "change", "op": "contains", "value": "REMOVED"})["data"] == []
    monkeypatch.setattr(query_data_sql, "MAX_BYTES", 2048)  # six rows' 7.2 KB changes would not fit; their facts do
    kept = call(ctx, op="jsonl", kind="knowledge_history", tail=0, max_bytes=2048)
    assert kept["status"] == "ok" and [r["n"] for r in kept["data"]] == list(range(6))


def test_the_retired_chat_log_kind_names_the_conversation_readers(ctx):
    """logs/chat.jsonl froze at the dialogue-store cutover; the kind that advertised it is gone from the
    schema, a call that still names it is told where the conversation lives (13 not_found reads in
    05–08.11), and the kept log kinds read as before."""
    [entry] = get_tools()
    assert "chat_log" not in entry.schema["parameters"]["properties"]["kind"]["enum"]
    refused(call(ctx, op="jsonl", kind="chat_log"), 'kind="chat_log"', "frozen since the dialogue store cutover",
            "chat_history", "memory_read(rows=true, room_id=...)")
    write(ctx, "logs/tools.jsonl", b'{"n": 1}\n')
    assert call(ctx, op="jsonl", kind="tools_log")["data"] == [{"n": 1}]


def test_a_failed_sql_statement_names_the_readable_schema_and_a_served_one_does_not(ctx, monkeypatch):
    """A statement SQLite refused (16 "no such column", 10 table-valued pragma denials in 05–08.11)
    carries the way to learn the real schema, read from the typed phase, never from the message; a
    budget expiry before the statement and a served statement carry none."""
    from ouroboros import query_data_sql

    answers = iter([
        {"status": "error", "code": "query_failed", "exception_class": "ValueError", "message": "no such column: id", "phase": "sql"},
        {"status": "error", "code": "deadline", "phase": "acquire", "timeout_sec": 1, "elapsed_sec": 1.5},
        {"status": "ok", "data": {"columns": ["n"], "rows": [[1]], "truncated": False}},
    ])
    monkeypatch.setattr(query_data_sql, "run_sql", lambda *a, **kw: next(answers))
    failed = call(ctx, op="sql", query="SELECT id FROM tasks")
    assert (failed["code"], failed["message"]) == ("query_failed", "no such column: id")
    assert failed["schema"] == ("db=current SQL reads rows of tasks, task_bindings, binding_texts, sqlite_master, "
                                "sqlite_schema only; columns: "
                                "PRAGMA table_info(tasks) or SELECT * FROM pragma_table_info('tasks'); "
                                "task bodies and cards: op=json kind=task_result")
    assert "schema" not in call(ctx, op="sql", query="SELECT 1")
    assert "schema" not in call(ctx, op="sql", query="SELECT 1")
    money_hint = query_data_sql.schema_hint("money")
    assert "FROM summaries WHERE scope='global' AND key=''" in money_hint and "extra" in money_hint


def test_a_malformed_knowledge_history_line_is_a_named_gap_and_later_rows_still_return(ctx):
    rows = [{"ts": "2026-11-01T00:00:00Z", "topic": "before", "mode": "edit"},
            {"ts": "2026-11-02T00:00:00Z", "topic": "after", "mode": "overwrite"}]
    head = json.dumps(rows[0]).encode() + b"\n"
    write(ctx, "memory/knowledge_history.jsonl", head + b'{"topic": "torn\n' + json.dumps(rows[1]).encode() + b"\n")
    result = call(ctx, op="jsonl", kind="knowledge_history", tail=10)
    assert result["status"] == "ok" and [r["topic"] for r in result["data"]] == ["before", "after"]
    assert result["source"]["gaps"] == {"malformed_lines": 1, "first_malformed_offset": len(head)}
    write(ctx, "memory/knowledge_history.jsonl", b"".join(json.dumps(r).encode() + b"\n" for r in rows))
    assert "gaps" not in call(ctx, op="jsonl", kind="knowledge_history", tail=10)["source"]


def test_a_packed_blob_behind_an_index_of_another_lock_tier_answers_typed_until_its_rebuild(ctx, monkeypatch):
    """After a move to another filesystem the packs index's header names the old lock tier: ``op=blob`` answers the
    typed ``evidence_unavailable`` with reason ``tier_mismatch``, neither damage nor absence, and marks nothing; the
    boot, the index's canonical writer, owes the rebuild, and the index job's next run makes the same call return
    the exact bytes."""
    from ouroboros import evidence_packs as packs, maintenance, store_journal
    from tests import _legacy_packs as legacy
    from tests.test_evidence_packs import _task

    monkeypatch.setattr(packs, "index_tier", lambda _root: store.TIER_ENFORCED)
    raw = json.dumps({"message": {"content": "kept across the move"}}).encode()
    refs, _ = _task(ctx.drive_root, "packed", blobs=1, payloads=[raw])
    assert legacy.pack_settled(ctx.drive_root)["packed"] == 1
    sha = refs[0]["sha256"]
    assert not (ctx.drive_root / "observability" / "blobs").exists() or not any((ctx.drive_root / "observability" / "blobs").iterdir())
    monkeypatch.setattr(packs, "index_tier", lambda _root: store.TIER_NAME)  # the new filesystem's
    moved = call(ctx, op="blob", sha256=sha, blob_kind="json")
    assert (moved["status"], moved["code"], moved["reason"]) == ("unavailable", "evidence_unavailable", "tier_mismatch"), moved
    assert not packs.index_owed(ctx.drive_root)
    store_journal.prepare_archive(ctx.drive_root)
    assert packs.index_owed(ctx.drive_root)
    assert maintenance.run_job(ctx.drive_root, "evidence_index")["state"] == "done"
    answered = call(ctx, op="blob", sha256=sha, blob_kind="json", save_as="moved.json")
    assert answered["status"] == "ok" and saved(ctx, answered) == raw, answered
    assert store.header_tier(packs.packs_dir(ctx.drive_root) / packs.INDEX_NAME, packs._APPLICATION_ID) == store.TIER_NAME
