"""The real worker reports entry before the potentially slow extension load, and is in custody before any work."""

import json
import multiprocessing
import os
from functools import partial

import pytest

from supervisor import worker_process
from tests.test_terminal_file_boundary import worker as worker


@pytest.mark.parametrize("progress_write_fails", [False, True])
def test_entry_progress_precedes_extensions_and_logging_failure_does_not_block_ready(
    worker, monkeypatch, progress_write_fails,
):
    import ouroboros.extension_loader as extensions
    import ouroboros.utils as utils

    worker.task["type"] = "shutdown"
    events = worker.root / "logs" / "events.jsonl"
    real_append = utils.append_jsonl
    attempts, loads = [], []

    def append(path, row, **kwargs):
        if row.get("type") == "worker_starting":
            attempts.append(row)
            if progress_write_fails:
                raise OSError("entry log unavailable")
        return real_append(path, row, **kwargs)

    def load(*_args, **_kwargs):
        loads.append(True)
        assert len(attempts) == 1 and attempts[0]["pid"] == os.getpid()
        assert attempts[0]["worker_id"] == 0 and attempts[0]["phase"] == "entry"
        rows = events.read_text(encoding="utf-8") if events.exists() else ""
        assert '"worker_ready"' not in rows
        assert ('"worker_starting"' in rows) is not progress_write_fails

    monkeypatch.setattr(utils, "append_jsonl", append)
    monkeypatch.setattr(extensions, "reload_all", load)
    worker.run()

    rows = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    assert loads == [True] and worker.crashes == [] and worker.calls == []
    assert [row["type"] for row in rows] == (
        ["worker_ready"] if progress_write_fails else ["worker_starting", "worker_ready"]
    )
    assert rows[-1]["pid"] == os.getpid() and rows[-1]["git_sha"] == "test-sha"


@pytest.mark.parametrize("refused", [False, True, "missing-session"])
def test_a_worker_is_in_custody_before_any_work_or_ends_there(worker, monkeypatch, refused):
    """The next start asks the ledger which workers may still write. A child enters it under its server's session and
    behind its lifeline, before it leaves the server's process group, loads an extension or builds an agent; one the
    ledger refuses does none of these."""
    import ouroboros.agent as agent_module
    import ouroboros.extension_loader as extensions
    from ouroboros import context_timing, platform_layer, process_custody

    worker.task["type"] = "shutdown"
    steps, make_agent = [], agent_module.make_agent

    def record(root, *, pid, purpose, **_row):  # this process's own number reaches no ledger
        steps.append(("custody", root, pid, purpose))
        if refused:
            raise OSError("process custody record could not be written")

    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())  # as in a real pool child
    monkeypatch.setattr(worker_process, "_configure_worker_logging", lambda: None)
    monkeypatch.setattr(process_custody, "adopt_session_id", lambda value: steps.append(("session", value)))
    monkeypatch.setattr(platform_layer, "create_new_session", lambda: steps.append("own group"))
    monkeypatch.setattr(process_custody, "start_parent_lifeline", lambda **_kw: steps.append("lifeline"))
    monkeypatch.setattr(process_custody, "record_process", record)
    monkeypatch.setattr(extensions, "reload_all", lambda *_a, **_kw: steps.append("extensions"))
    monkeypatch.setattr(agent_module, "make_agent", lambda **kw: steps.append("agent") or make_agent(**kw))
    session = "" if refused == "missing-session" else "server"
    monkeypatch.setattr(worker_process, "worker_main", partial(worker_process.worker_main, custody_session_id=session, stop_socket=object()))
    if refused:
        with pytest.raises(SystemExit) as stopped:
            worker.run()
        assert stopped.value.code == worker_process.WORKER_CUSTODY_FAILED
    else:
        worker.run()

    rows = [json.loads(line) for line in (worker.root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    entered = [("session", "server"), "lifeline", ("custody", worker.root, os.getpid(), "worker:0")]
    if not session:
        entered = []
    assert steps == entered + ([] if refused else ["own group", "extensions", "agent"])
    assert [row["type"] for row in rows] == ["worker_starting"] + ([] if refused else ["worker_ready"])
    assert [phase for _wid, _root, phase, *_error in worker.crashes] == (["process_custody"] if refused else [])
    assert worker.reads == ([] if refused else [True]), "a child outside custody takes no task"
    assert context_timing.section_spans() == {}


def test_ready_row_carries_the_birth_receipt_and_its_window_ends_there(worker, monkeypatch):
    """``worker_ready`` names the birth's steps (wall and thread CPU) and the work they counted (K5's catalog and
    hash counts come from ``reload_all``); the window ends with readiness, so no task's work joins it."""
    import ouroboros.extension_loader as extensions
    from ouroboros import context_timing

    worker.task["type"] = "shutdown"
    monkeypatch.setattr(extensions, "reload_all", lambda *_a, **_kw: context_timing.counted("catalog_reused", 6))
    worker.run()

    ready = json.loads((worker.root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert (ready["type"], ready["work"], worker.crashes) == ("worker_ready", {"catalog_reused": 6}, [])
    for spans in (ready["sections_ms"], ready["sections_cpu_ms"]):
        assert set(spans) == {"import", "reload_all", "make_agent", "total"}
    assert context_timing.section_spans() == {}
