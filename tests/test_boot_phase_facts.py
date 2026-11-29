"""Boot leaves durable phase facts in ``logs/supervisor.jsonl`` (facts, never a gate)."""
from __future__ import annotations

import inspect
import json

from ouroboros import server_liveness


def _rows(root):
    path = root / "logs" / "supervisor.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def test_readiness_records_the_process_age(tmp_path, monkeypatch):
    monkeypatch.setattr(server_liveness, "DATA_DIR", tmp_path)
    server_liveness.note_supervisor_ready()
    rows = [row for row in _rows(tmp_path) if row.get("type") == "supervisor_ready"]
    assert len(rows) == 1 and rows[0]["ts"]
    assert isinstance(rows[0]["process_age_sec"], float) and rows[0]["process_age_sec"] >= 0


def test_an_unwritable_log_never_blocks_readiness(tmp_path, monkeypatch):
    (tmp_path / "logs").write_text("a file where the directory should be", encoding="utf-8")
    monkeypatch.setattr(server_liveness, "DATA_DIR", tmp_path)
    server_liveness.note_supervisor_ready()  # must not raise: the fact is optional, readiness is not


def test_the_supervisor_records_the_fact_only_after_it_is_ready():
    import server

    source = inspect.getsource(server._run_supervisor)
    ready, note = source.index("_supervisor_ready.set()"), source.index("note_supervisor_ready(_loop_liveness)")
    assert ready < note < source.index("offset = 0")


def test_readiness_records_each_startup_phase_with_both_clocks(tmp_path, monkeypatch):
    """Each phase ``run_startup_phase`` ran keeps the wall and loop-thread CPU seconds its closing stamp
    measured, in order, and the readiness row carries them as ``phases``: a phase that waited shows wall
    without CPU, one that computed shows the CPU it burned."""
    import time

    monkeypatch.setattr(server_liveness, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server_liveness, "BOOT", server_liveness.BootDocument())  # this test's own boot steps
    monkeypatch.setattr(server_liveness, "_daemon_pin_matched", lambda: None)  # no engine import inside a stamp
    liveness = [time.monotonic(), {}, time.thread_time(), None, {}]  # the generation's list (server._run_supervisor)

    def burn():
        until = time.thread_time() + 0.05
        while time.thread_time() < until:
            pass

    assert server_liveness.run_startup_phase(liveness, "startup:wait", lambda: time.sleep(0.05) or "waited") == "waited"
    server_liveness.run_startup_phase(liveness, "startup:burn", burn)
    server_liveness.note_supervisor_ready(liveness)
    [row] = [row for row in _rows(tmp_path) if row.get("type") == "supervisor_ready"]
    assert list(row["phases"]) == ["startup:wait", "startup:burn"]
    wait, compute = row["phases"]["startup:wait"], row["phases"]["startup:burn"]
    assert set(wait) == set(compute) == {"wall_sec", "loop_thread_cpu_sec"}
    assert wait["wall_sec"] >= 0.05 and wait["loop_thread_cpu_sec"] < wait["wall_sec"]
    assert compute["loop_thread_cpu_sec"] >= 0.04 and compute["wall_sec"] >= compute["loop_thread_cpu_sec"] - 0.01
