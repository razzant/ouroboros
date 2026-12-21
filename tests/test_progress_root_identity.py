"""Progress ownership follows the selected dialogue store, not its path spelling."""

import os
import threading
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_retry, dialogue_store, task_activity_facts
from ouroboros.gateway.task_events import _TaskEventFollower
from ouroboros.task_results import load_task_result, write_task_result
from supervisor import message_bus, progress_delivery, progress_writer, workers


@pytest.fixture(params=["relative", "symlink"] + (["windows-case"] if os.name == "nt" else []))
def roots(tmp_path, monkeypatch, request):
    real = tmp_path / "DataRoot"
    other = tmp_path / "another"
    real.mkdir()
    other.mkdir()
    monkeypatch.chdir(tmp_path)
    if request.param == "symlink":
        alias = Path("alias")
        try:
            alias.symlink_to(real, target_is_directory=True)
        except OSError as exc:
            if os.name != "nt" or getattr(exc, "winerror", None) != 1314:
                raise
            pytest.skip("creating directory symlinks needs an additional privilege on this Windows runner")
    elif request.param == "windows-case":
        alias = tmp_path / "dataroot"
        if not alias.is_dir():
            pytest.skip("the Windows test directory is case-sensitive")
    else:
        alias = Path("another") / ".." / "DataRoot"

    for name, value in {
        "_rows": OrderedDict(), "_counts": dict.fromkeys(dialogue_retry._counts, 0),
        "_bytes": 0, "_wake": None, "_offer_seq": 0, "_retry_after": 0.0,
        "_in_flight": None, "_requested": threading.Event(), "_eviction_burst": False,
    }.items():
        monkeypatch.setattr(dialogue_retry, name, value)
    for name, value in {"_newest": OrderedDict(), "_owed": OrderedDict(), "_late": {}, "_arrivals": 0}.items():
        monkeypatch.setattr(task_activity_facts, name, value)
    monkeypatch.setattr(message_bus, "_DIALOGUE_ROOT", None)
    monkeypatch.setattr(progress_writer, "_ACTIVE", {})
    monkeypatch.setattr(progress_delivery, "_fences", {})
    monkeypatch.setattr(workers, "get_event_q", lambda *, create: object())
    return alias, real, other


def _step(text, second):
    return {"chat_id": 1, "task_id": "work", "ts": f"2026-01-01T00:00:{second:02d}Z",
            "text": text, "direction": "out", "narration": True}


def test_alias_shares_writer_retry_fence_sse_and_card(roots, monkeypatch):
    alias, real, other = roots
    write_task_result(real, "work", "running")
    dialogue_store.create(real)
    first, second, third = _step("retry predecessor", 10), _step("legacy progress", 12), _step("writer slot", 14)
    assert dialogue_retry.retain_progress(real, first)
    with monkeypatch.context() as checks:
        # Storage is still writable, so a bypass would commit the legacy row early.
        checks.setattr(dialogue_store, "_stream_live", lambda _row: None)
        assert dialogue_store.append_quietly(alias, "progress", second) is None
    writer = progress_writer.ProgressWriter(alias, signal=threading.Condition(), stopping=lambda: False)
    visible = []
    try:
        writer.offer(third, visible.append, None)
        assert writer.ready  # the same store's retry owns the write ahead of the current slot
        assert progress_writer.physical_pending_for(real, {"work"})
        assert not progress_writer.physical_pending_for(other, {"work"})
        event = {"delivery_id": "final:work:answer", "task_id": "work"}
        key = progress_delivery.delivery_key(real, event)
        assert progress_delivery.hold(key, event, {}, ("work",), root=alias)
        (seen_key, fence), = progress_delivery._snapshot(real)
        assert seen_key == key and fence.waiting()
        assert progress_delivery.unsaved_count(alias) == 1
        assert progress_delivery.unsaved_count(other) == 0

        follower = _TaskEventFollower(real, "work")
        follower.roots = [real]
        follower.capture_progress_cut()
        with monkeypatch.context() as checks:
            def unexpected(_path):
                pytest.fail("a bound progress observation must not resolve a path again")

            checks.setattr(dialogue_retry, "os", SimpleNamespace(path=SimpleNamespace(realpath=unexpected)))
            assert follower._progress_pending()
        assert writer.publish_ready() and visible == [None]
        assert follower._progress_pending() and fence.waiting()
        assert dialogue_retry.held_rows(real, "progress") == [first, second, third]
        assert dialogue_retry.drain(wait_sec=1) == 3
        assert not follower._progress_pending() and not fence.waiting()
        assert load_task_result(real, "work")["last_line"] == "writer slot"
    finally:
        writer.close()
