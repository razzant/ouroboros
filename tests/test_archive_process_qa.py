"""Linux QA: Storage and the dispatcher read the real state of one packing child."""
from __future__ import annotations

import os
from pathlib import Path
import select
import subprocess
import sys
import time

import pytest

from ouroboros import evidence_packs as packs, maintenance, maintenance_jobs, store_import
from ouroboros.process_identity import process_kernel_birth, same_birth
from ouroboros.storage_removers import place_removers
from tests.test_evidence_packs import REPO, _result
from tests.test_evidence_packs import root as root

NAME = "evidence_packing"
TASK = "qa-no-loose-evidence"
CHILD = """
from pathlib import Path
import sys

from ouroboros import evidence_packer, maintenance


def leave_before_census(*args, **kwargs):
    # The real job has claimed the sweep, written its runner and prepared the index.
    print("ready", flush=True)
    if sys.stdin.buffer.read(1) != b"":
        raise RuntimeError("expected EOF")
    raise SystemExit(0)  # normal OS exit; leave the job's completion write undone


evidence_packer.run_pass = leave_before_census
maintenance.run_job(Path(sys.argv[1]), "evidence_packing")
raise RuntimeError("the packing pass never reached the QA barrier")
"""


def _archives(root):
    rows = place_removers(root, engine=False)["archives"]
    return next(row for row in rows if row["id"] == NAME)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux /proc and waitid WNOWAIT")
def test_storage_distinguishes_running_from_exited_unreaped_archiver(root):
    store_import.ensure_current_store(root, with_children=False, body_sha="a" * 40)
    _result(root, TASK)  # a settled synthetic task with no loose files
    maintenance_jobs.record(root, NAME, state="pending", pending=[TASK], packet_reader_backfill=True)
    packs.packs_dir(root).mkdir(parents=True, exist_ok=True)
    assert packs.owe_index(root)  # a real initial reason to run, discharged before the barrier
    assert maintenance.due(root, lane="packing") == [NAME]

    child = subprocess.Popen(
        [sys.executable, "-B", "-c", CHILD, str(root)], cwd=REPO,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    try:
        assert select.select([child.stdout], [], [], 30)[0], "packing child did not reach the QA barrier"
        assert child.stdout.readline() == b"ready\n"
        row = maintenance_jobs.job(root, NAME)
        assert row["state"] == "running" and row["runner"]["pid"] == child.pid
        birth = row["runner"]["birth"]
        assert same_birth(birth, process_kernel_birth(child.pid)) is True
        assert (root / "state" / "packs_sweep.lock").exists()
        inputs = maintenance._packing_inputs(root)
        assert not any(inputs[k] for k in ("loose", "index_owed", "archive_pending", "publication_pending"))
        fact = _archives(root)
        assert (fact["state"], fact["waiting"]) == ("running", 1)
        assert fact["observed_at"] >= fact["at"] == row["updated_at"]
        assert maintenance.due(root, lane="packing") == []

        child.stdin.close()
        flags = os.WEXITED | os.WNOWAIT | os.WNOHANG
        deadline = time.monotonic() + 30
        while (exited := os.waitid(os.P_PID, child.pid, flags)) is None:
            assert time.monotonic() < deadline, "packing child did not exit after EOF"
            time.sleep(0.01)
        assert (exited.si_pid, exited.si_code, exited.si_status) == (child.pid, os.CLD_EXITED, 0)
        assert Path(f"/proc/{child.pid}/stat").is_file()
        assert same_birth(birth, process_kernel_birth(child.pid)) is True

        fact = _archives(root)
        assert (fact["state"], fact["waiting"]) == ("pending", 1)
        assert fact["observed_at"] >= fact["at"] == row["updated_at"]
        assert maintenance.due(root, lane="packing") == [NAME]
        assert maintenance_jobs.job(root, NAME) == row  # both observations leave the row alone
        assert os.waitid(os.P_PID, child.pid, flags).si_pid == child.pid  # neither reader reaped it
    finally:
        child.stdin.close()  # also unblock the child if an assertion failed before EOF
        try:
            child.wait(timeout=30)
        finally:
            child.stdout.close()
    assert child.returncode == 0

    assert maintenance.run_job(root, NAME) == {"state": "done", "items": 0}
    fact = _archives(root)
    assert (fact["state"], fact["waiting"]) == ("done", 0)
    assert "observed_at" not in fact and maintenance.due(root, lane="packing") == []
