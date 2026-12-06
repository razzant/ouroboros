"""Tests for PR 1 custody adopt-first, packer refresh, maintenance order, worktree unlock, #3010, and Fork 2A."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

from ouroboros import (
    evidence_packer,
    maintenance,
    observability,
    preflight_runner,
    review_checking_prune as rcp,
    session_scratch,
    subagent_worktrees as sw,
    task_custody,
    task_source_store as tss,
    test_environment,
    workspace_residual as wr,
)
from ouroboros.store import open_store
from ouroboros.task_results import load_task_result
from tests._store_shared import seed_result
from tests.test_storage_free import _init_repo


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True, text=True).stdout


def test_adopt_first_recovers_unadopted_child_drive_and_respects_budget(tmp_path):
    canonical = tmp_path / "data"
    canonical.mkdir()
    tid = "task-adopt-009a"
    child_drive = canonical / "task_drives" / tid
    child_drive.mkdir(parents=True)

    # Child finished with settled result, canonical row has settled placeholder without child_ref_promotion (unadopted).
    seed_result(canonical, tid, {"id": tid, "task_id": tid, "status": "completed", "result": ""})
    seed_result(child_drive, tid, {
        "id": tid, "task_id": tid, "status": "completed", "result": "ADOPTED_FROM_CHILD_009A",
        "artifacts": [],
    })

    # Exhausted budget retains child_result_unadopted.
    exhausted = task_custody.settle_child_drive(
        canonical, tid, child_drive, live=lambda _t: False,
        adopt_budget={"attempts": 10, "limit": 10, "deadline": time.monotonic() + 30.0},
    )
    assert exhausted["status"] == "retained" and exhausted["reason"] == "child_result_unadopted"

    # With budget available, settle_child_drive auto-adopts, verifies canonical answer, and removes child drive.
    settled = task_custody.settle_child_drive(
        canonical, tid, child_drive, live=lambda _t: False,
        adopt_budget={"attempts": 0, "limit": 10, "deadline": time.monotonic() + 30.0},
    )
    assert settled["status"] == "removed", settled
    assert (load_task_result(canonical, tid) or {}).get("result") == "ADOPTED_FROM_CHILD_009A"


def test_evidence_packer_refreshes_legacy_backfill_across_portions(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    with open_store(root, write=True):
        pass

    backfill_state = {"active": True}
    monkeypatch.setattr(evidence_packer, "keep_rows", lambda *_a, **_k: {})
    monkeypatch.setattr(evidence_packer, "_legacy_keep_rows", lambda *_a, **_k: ({}, backfill_state["active"]))

    sweep = evidence_packer.PackSweep(root)
    sweep.take_keep()
    assert sweep.legacy_backfill is True and sweep.unknown is True

    # While backfill still active, refresh keeps unknown=True.
    sweep.refresh_legacy_backfill()
    assert sweep.unknown is True

    # Once hot_facts backfill clears, next portion refresh clears unknown=False.
    backfill_state["active"] = False
    sweep.refresh_legacy_backfill()
    assert sweep.legacy_backfill is False and sweep.unknown is False


def test_maintenance_job_order_and_promotion_time_slice_cursor(tmp_path, monkeypatch):
    assert maintenance.JOB_NAMES.index("child_ref_promotion") < maintenance.JOB_NAMES.index("runtime_retirement")

    parent = tmp_path / "data"
    parent.mkdir()
    with open_store(parent, write=True):
        pass
    seen_order = []
    candidates = {"t-a": {"child_drive_root": str(parent / "c1")},
                  "t-b": {"child_drive_root": str(parent / "c2")},
                  "t-c": {"child_drive_root": str(parent / "c3")}}
    for name in ("c1", "c2", "c3"):
        (parent / name).mkdir()
    for tid in candidates:
        seed_result(parent, tid, {
            "id": tid, "task_id": tid, "status": "completed",
            "child_ref_promotion": {"schema_version": 1, "status": "incomplete", "pending_refs": [{"kind": "task_source", "path": "x"}]},
        })

    monkeypatch.setattr("ouroboros.obligations.members", lambda *_a, **_k: candidates)
    monkeypatch.setattr("ouroboros.source_retention.retention_memo", lambda *_a, **_k: {})
    monkeypatch.setattr("ouroboros.source_retention.unchanged_unavailable_retry", lambda *_a, **_k: False)
    monkeypatch.setattr("ouroboros.source_retention.remember_unavailable_retry", lambda *_a, **_k: None)
    monkeypatch.setattr("ouroboros.source_retention.log_retention_change", lambda *_a, **_k: None)

    clock = {"now": 0.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])

    def fake_retry(_parent, _child, tid, result, **_kw):
        seen_order.append(tid)
        clock["now"] += 0.6
        return result

    monkeypatch.setattr(observability, "_retry_pending_child_ref_promotion", fake_retry)

    first = observability.retry_pending_child_ref_promotions(parent, max_seconds=0.5)
    assert first.get("budget_sliced") is True
    assert first["retried"] == ["t-a"]
    assert first["deferred"] == ["t-b", "t-c"]
    cursor_file = parent / "state" / "child_ref_promotion_cursor.json"
    assert json.loads(cursor_file.read_text(encoding="utf-8"))["cursor"] == "t-a"

    # Next pass rotates to t-b, t-c first and clears cursor once finished.
    second = observability.retry_pending_child_ref_promotions(parent, max_seconds=10.0)
    assert second.get("budget_sliced") is not True
    assert seen_order[1:] == ["t-b", "t-c", "t-a"]
    assert not cursor_file.exists()


def test_locked_worktree_removal_and_abandoned_preflight_sweep(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    _init_repo(repo)
    wt = tmp_path / "locked_wt"
    _git(repo, "worktree", "add", "--lock", "--reason", "initializing", "-B", "b-lock", str(wt))
    assert wt.is_dir()

    # preflight_runner._release_hermetic_tree removes locked initializing worktree cleanly.
    temp_root = tmp_path / "preflight_tmp"
    temp_root.mkdir()
    preflight_runner._release_hermetic_tree(repo, temp_root, wt, True, "")
    assert not wt.exists()

    # review_checking_prune._remove_checkout also removes locked checkout cleanly.
    checkout_entry = tmp_path / "checkouts" / "seat-1"
    checkout_wt = checkout_entry / "repo.noindex"
    checkout_entry.mkdir(parents=True)
    _git(repo, "worktree", "add", "--lock", "--reason", "initializing", "-B", "b-seat-lock", str(checkout_wt))
    assert rcp._remove_checkout(checkout_entry) == ""
    assert not checkout_entry.exists()

    # Abandoned /tmp/obs-preflight-* cleanup removes stale unmarked dirs and spares retained ones.
    temp_parent = tmp_path / "tmp_parent"
    temp_parent.mkdir()
    dead_dir = temp_parent / "obs-preflight-dead"
    dead_wt = dead_dir / "repo"
    dead_dir.mkdir()
    _git(repo, "worktree", "add", "--lock", "--reason", "initializing", "-B", "b-dead", str(dead_wt))
    kept_dir = temp_parent / "obs-preflight-kept"
    kept_dir.mkdir()
    (kept_dir / test_environment.RETENTION_MARKER).write_text("keep\n", encoding="utf-8")
    old = time.time() - 7200.0
    os.utime(dead_dir, (old, old))
    os.utime(kept_dir, (old, old))
    monkeypatch.setattr(test_environment, "default_temp_parent", lambda: temp_parent)
    monkeypatch.setattr(test_environment, "session_scratch_parent", lambda: temp_parent)

    assert wr.sweep_abandoned_preflight_trees(repo, min_age_sec=3600.0) == 1
    assert not dead_dir.exists() and kept_dir.is_dir()
    from tests._shared import retire_synthetic_retention
    assert retire_synthetic_retention(kept_dir, "keep")


def test_opt_in_shared_qa_caches(tmp_path):
    root, repo = tmp_path / "iso", tmp_path / "repo"
    repo.mkdir()
    default_env = test_environment.isolated_environment(root, repo, source={})
    assert default_env["UV_CACHE_DIR"] == str(root.resolve() / "cache" / "uv")
    assert "PLAYWRIGHT_BROWSERS_PATH" not in default_env

    shared_uv = tmp_path / "shared_uv"
    shared_pw = tmp_path / "shared_pw"
    shared_uv.mkdir()
    shared_pw.mkdir()
    shared_env = test_environment.isolated_environment(root, repo, source={
        "OUROBOROS_SHARED_UV_CACHE_DIR": str(shared_uv),
        "OUROBOROS_SHARED_PLAYWRIGHT_BROWSERS_PATH": str(shared_pw),
    })
    assert shared_env["UV_CACHE_DIR"] == str(shared_uv)
    assert shared_env["PLAYWRIGHT_BROWSERS_PATH"] == str(shared_pw)


def test_schema1_macos_apfs_reboot_shift_3010():
    dev_before = os.makedev(1, 15)
    dev_after = os.makedev(1, 14)
    other_major = os.makedev(2, 14)
    seen = SimpleNamespace(st_dev=dev_after, st_ino=4773647818)

    # Matches macOS APFS minor shift when st_ino, parent_dev, and os.major agree.
    assert session_scratch._legacy_identity_matches(seen, [dev_before, 4773647818], darwin=True, windows=False, parent_dev=dev_after)
    # Spoofs / wrong-parent / wrong-inode / wrong-major / parentless checks stay rejected.
    assert not session_scratch._legacy_identity_matches(seen, [dev_before, 9999999], darwin=True, windows=False, parent_dev=dev_after)
    assert not session_scratch._legacy_identity_matches(seen, [dev_before, 4773647818], darwin=True, windows=False, parent_dev=other_major)
    assert not session_scratch._legacy_identity_matches(seen, [other_major, 4773647818], darwin=True, windows=False, parent_dev=dev_after)
    assert not session_scratch._legacy_identity_matches(seen, [dev_before, 4773647818], darwin=True, windows=False, parent_dev=None)


def test_fork_2a_structural_caches_vs_non_cache_ignored_and_seat_auto_capture(tmp_path, monkeypatch):
    data, repo, wtroot = tmp_path / "data", tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    data.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(wtroot))

    # 1. Verified rebuildable caches (.venv + pyvenv.cfg, node_modules + package.json, .cache) release with disclosed receipt.
    h1 = sw.provision_worktree(repo_dir=repo, task_id="t-cache", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-cache", {"id": "t-cache", "task_id": "t-cache", "status": "completed"})
    p1 = Path(h1.path)
    (p1 / ".gitignore").write_text(".venv/\nnode_modules/\n.cache/\n", encoding="utf-8")
    (p1 / ".venv").mkdir()
    (p1 / ".venv" / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (p1 / "package.json").write_text('{"name":"x"}', encoding="utf-8")
    (p1 / "node_modules" / "pkg").mkdir(parents=True)
    (p1 / "node_modules" / "pkg" / "index.js").write_text("module.exports = 1;\n", encoding="utf-8")
    (p1 / ".cache").mkdir()
    (p1 / ".cache" / "c.bin").write_bytes(b"123")

    # Preview writes ZERO container bytes.
    verdict_preview = wr.plain_copy_verdict(sw._record_at(h1.path, data), data, prepare=False)
    assert verdict_preview["remove"] is True and not tss.container_path_for_task(data, "t-cache").exists()

    assert sw.prune_orphans(data_dir=data, worktree_root=wtroot, retention_days=0, live=lambda _t: False)["removed"] == 1
    assert not p1.exists()
    sources = tss.list_sources(data, "t-cache", category="workspace_residual")
    receipt = next(json.loads(tss.get_source_bytes(data, "t-cache", s["path"]).decode("utf-8"))
                   for s in sources if s["path"].endswith("/residual_receipt.json"))
    released = {item["path"] for item in receipt["released_caches"]}
    assert any(p.startswith(".venv/") for p in released)
    assert any(p.startswith("node_modules/") for p in released)

    # 2. Fake .venv (no pyvenv.cfg), ungrounded node_modules, and .gitignore'd .env stay held for manual Free.
    h2 = sw.provision_worktree(repo_dir=repo, task_id="t-hold", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-hold", {"id": "t-hold", "task_id": "t-hold", "status": "completed"})
    p2 = Path(h2.path)
    (p2 / ".gitignore").write_text(".venv/\nnode_modules/\n.env\n", encoding="utf-8")
    (p2 / ".venv").mkdir()
    (p2 / ".venv" / "secret.bin").write_bytes(b"no pyvenv.cfg")
    (p2 / "node_modules").mkdir()
    (p2 / "node_modules" / "data.bin").write_bytes(b"no lockfile")
    (p2 / ".env").write_text("API_KEY=keepme\n", encoding="utf-8")
    assert sw.prune_orphans(data_dir=data, worktree_root=wtroot, retention_days=0, live=lambda _t: False)["removed"] == 0
    assert (p2 / ".env").is_file()
    offer = wr.discard_offer(sw._record_at(h2.path, data), data, lambda _t: False, wtroot)
    assert not offer["refusal"] and {p for p, _ in offer["unsaved"]} >= {".env", ".venv/secret.bin", "node_modules/data.bin"}

    # 3. Review-seat auto-capture captures uncommitted work to sources.sqlite.
    seat_home = data / "seats" / "seat-1"
    seat_area = seat_home / "area"
    seat_home.mkdir(parents=True)
    _git(repo, "worktree", "add", "--detach", str(seat_area))
    (seat_area / "seat_note.txt").write_text("captured seat note\n", encoding="utf-8")
    res = wr.prepare_review_seat_release(data, "t-seat", seat_area, seat_home)
    assert res["ok"] is True
    seat_sources = tss.list_sources(data, "t-seat", category="workspace_residual")
    assert any(tss.get_source_bytes(data, "t-seat", s["path"]) == b"captured seat note\n"
               for s in seat_sources if "/blobs/" in s["path"])
