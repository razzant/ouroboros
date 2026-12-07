"""Tests for Fork 2A residual custody, adopt-first recovery, packer census, maintenance order, worktree locks, and store switches."""

from __future__ import annotations

import json
import os
import subprocess
import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import (
    artifacts,
    body_candidate,
    evidence_packer,
    evidence_packs,
    headless,
    maintenance,
    observability,
    preflight_runner,
    review_checking,
    review_checking_prune as rcp,
    saved_state_retirement as ssr,
    store_switch,
    subagent_worktrees as sw,
    task_custody,
    task_source_export as tse,
    task_source_store as tss,
    task_source_views as tsv,
    test_environment,
    workspace_residual as wr,
    workspace_residual_seat as wrs,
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

    seed_result(canonical, tid, {"id": tid, "task_id": tid, "status": "completed", "result": ""})
    seed_result(child_drive, tid, {
        "id": tid, "task_id": tid, "status": "completed", "result": "ADOPTED_FROM_CHILD_009A",
        "artifacts": [],
    })

    # Exhausted budget yields transient adoption_deferred (never permanent child_result_unadopted).
    exhausted = task_custody.settle_child_drive(
        canonical, tid, child_drive, live=lambda _t: False,
        adopt_budget={"attempts": 10, "limit": 10, "deadline": time.monotonic() + 30.0},
    )
    assert exhausted["status"] == "retained" and exhausted["reason"] == "adoption_deferred"
    assert "adoption_deferred" in task_custody.TRANSIENT_RETENTIONS

    # With budget available, settle_child_drive auto-adopts, verifies canonical answer, and removes child drive.
    settled = task_custody.settle_child_drive(
        canonical, tid, child_drive, live=lambda _t: False,
        adopt_budget={"attempts": 0, "limit": 10, "deadline": time.monotonic() + 30.0},
    )
    assert settled["status"] == "removed", settled
    assert (load_task_result(canonical, tid) or {}).get("result") == "ADOPTED_FROM_CHILD_009A"


def test_eleven_unadopted_drives_adopt_across_two_passes(tmp_path):
    canonical = tmp_path / "data"
    canonical.mkdir()
    for i in range(11):
        tid = f"task-batch-{i:02d}"
        drive = canonical / "task_drives" / tid
        drive.mkdir(parents=True)
        seed_result(canonical, tid, {"id": tid, "task_id": tid, "status": "completed", "result": ""})
        seed_result(drive, tid, {"id": tid, "task_id": tid, "status": "completed", "result": f"ANS-{i}", "artifacts": []})

    first = headless.prune_task_drives(canonical, live=lambda _t: False, retention_days=0)
    assert len(first["pruned"]) == 10
    second = headless.prune_task_drives(canonical, live=lambda _t: False, retention_days=0)
    assert len(second["pruned"]) == 1
    assert (load_task_result(canonical, "task-batch-10") or {}).get("result") == "ANS-10"


def test_evidence_packer_refreshes_legacy_backfill_and_keeps_manifest_unknown_monotonic(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    with open_store(root, write=True):
        pass

    backfill_state = {"active": True}
    monkeypatch.setattr(evidence_packer, "keep_rows", lambda *_a, **_k: {"t-live": ("running", None, 0, 0, None)})
    monkeypatch.setattr(evidence_packer, "_legacy_keep_rows", lambda *_a, **_k: ({}, backfill_state["active"]))

    def fail_manifest(_root, task_id):
        if task_id == "t-live":
            raise OSError("held manifest")
        return []

    monkeypatch.setattr(evidence_packs, "manifest_blob_refs", fail_manifest)

    sweep = evidence_packer.PackSweep(root)
    sweep.take_keep()
    assert sweep.legacy_backfill is True
    assert sweep._manifest_unknown is True
    assert sweep.unknown is True

    backfill_state["active"] = False
    sweep.refresh_legacy_backfill()
    # Even once legacy_backfill finishes, _manifest_unknown stays True monotonically.
    assert sweep.legacy_backfill is False
    assert sweep._manifest_unknown is True
    assert sweep.unknown is True


def test_maintenance_job_order_and_promotion_slice_cursor(tmp_path, monkeypatch):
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

    # Malformed env falls back safely rather than raising ValueError.
    monkeypatch.setenv("OUROBOROS_CHILD_REF_PROMOTION_SLICE_SEC", "not-a-float")
    res_bad_env = observability.retry_pending_child_ref_promotions(parent)
    assert len(res_bad_env["retried"]) >= 1

    clock["now"] = 0.0
    seen_order.clear()
    first = observability.retry_pending_child_ref_promotions(parent, max_seconds=0.5)
    assert first.get("budget_sliced") is True
    assert first["retried"] == ["t-a"]
    assert first["deferred"] == ["t-b", "t-c"]
    cursor_file = parent / "state" / "child_ref_promotion_cursor.json"
    assert json.loads(cursor_file.read_text(encoding="utf-8"))["cursor"] == "t-a"

    second = observability.retry_pending_child_ref_promotions(parent, max_seconds=10.0)
    assert second.get("budget_sliced") is not True
    assert seen_order[1:] == ["t-b", "t-c", "t-a"]
    assert not cursor_file.exists()


def test_locked_worktree_removal_and_real_gate_root_preflight_sweep(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    _init_repo(repo)
    wt = tmp_path / "locked_wt"
    _git(repo, "worktree", "add", "--lock", "--reason", "initializing", "-B", "b-lock", str(wt))
    assert wt.is_dir()

    temp_root = tmp_path / "preflight_tmp"
    temp_root.mkdir()
    preflight_runner._release_hermetic_tree(repo, temp_root, wt, True, "")
    assert not wt.exists()

    # Exact lock reason check: "initializing manually" is NOT treated as initializing.
    manual_wt = tmp_path / "manual_locked_wt"
    _git(repo, "worktree", "add", "--lock", "--reason", "initializing manually", "-B", "b-manual", str(manual_wt))
    assert not wr.is_initializing_worktree_lock(manual_wt, "fatal: ... lock reason: initializing manually")

    checkout_entry = tmp_path / "checkouts" / "seat-1"
    checkout_wt = checkout_entry / "repo.noindex"
    checkout_entry.mkdir(parents=True)
    _git(repo, "worktree", "add", "--lock", "--reason", "initializing", "-B", "b-seat-lock", str(checkout_wt))
    assert rcp._remove_checkout(checkout_entry) == ""
    assert not checkout_entry.exists()

    # Real gate_root() layout: w/, w/repo, .ouroboros-scratch, .ouroboros-preflight-owner.json.
    temp_parent = tmp_path / "tmp_parent"
    temp_parent.mkdir()
    monkeypatch.setattr(test_environment, "default_temp_parent", lambda: temp_parent)
    monkeypatch.setattr(test_environment, "session_scratch_parent", lambda: temp_parent)
    monkeypatch.delenv("OUROBOROS_TEST_TEMP_ROOT", raising=False)

    dead_w = test_environment.gate_root()
    dead_container = dead_w.parent
    _git(repo, "worktree", "add", "--lock", "--reason", "initializing", "-B", "b-dead", str(dead_w / "repo"))
    (dead_container / test_environment.PREFLIGHT_OWNER_MARKER).write_text(
        json.dumps({"pid": 99999999, "birth": "dead"}), encoding="utf-8",
    )

    live_w = test_environment.gate_root()
    live_container = live_w.parent
    wr.stamp_preflight_owner(live_container)
    _git(repo, "worktree", "add", "--force", "-B", "b-live", str(live_w / "repo"))

    retained_w = test_environment.gate_root()
    retained_container = retained_w.parent
    _git(repo, "worktree", "add", "--force", "-B", "b-ret", str(retained_w / "repo"))
    (retained_container / test_environment.PREFLIGHT_OWNER_MARKER).write_text(
        json.dumps({"pid": 99999998, "birth": "dead"}), encoding="utf-8",
    )
    test_environment.retain_tree(retained_w, "keep w marker")

    manual_w = test_environment.gate_root()
    manual_container = manual_w.parent
    _git(repo, "worktree", "add", "--lock", "--reason", "operator_hold", "-B", "b-op", str(manual_w / "repo"))
    (manual_container / test_environment.PREFLIGHT_OWNER_MARKER).write_text(
        json.dumps({"pid": 99999997, "birth": "dead"}), encoding="utf-8",
    )

    old = time.time() - 7200.0
    for c in (dead_container, live_container, retained_container, manual_container):
        os.utime(c, (old, old))

    assert wr.sweep_abandoned_preflight_trees(repo, min_age_sec=3600.0) == 1
    assert not dead_container.exists()
    assert live_container.is_dir()
    assert retained_container.is_dir()
    assert manual_container.is_dir()
    from tests._shared import retire_synthetic_retention
    assert retire_synthetic_retention(retained_w, "keep w marker")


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
    assert shared_env["UV_CACHE_DIR"] == str(shared_uv.resolve())
    assert shared_env["PLAYWRIGHT_BROWSERS_PATH"] == str(shared_pw.resolve())


def test_fork_2a_caches_vs_held_residuals_and_seat_release(tmp_path, monkeypatch):
    data, repo, wtroot = tmp_path / "data", tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    data.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(wtroot))

    # 1. Verified rebuildable caches release with disclosed receipt; preview writes zero bytes.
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

    # 2. Fake .venv, ungrounded node_modules, and .gitignore'd .env stay held for manual Free.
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
    offer = wr.discard_offer(sw._record_at(h2.path, data), data, lambda _t: False, wtroot)
    assert not offer["refusal"] and {p for p, _ in offer["unsaved"]} >= {".env", ".venv/secret.bin", "node_modules/data.bin"}

    # 3. Review seat auto-capture captures uncommitted work + durable receipt clearing seat_capture_owed.
    seat_home = review_checking.seat_dir(data, "t-seat", "seat-1")
    seat_area = seat_home / "area"
    seat_home.mkdir(parents=True)
    head_sha = _git(repo, "rev-parse", "HEAD").strip()
    (seat_home / "checking.json").write_text(json.dumps({
        "task_id": "t-seat", "holder_operation_id": "seat-1",
        "source": {"kind": "git_tree", "parent": head_sha},
    }), encoding="utf-8")
    _git(repo, "worktree", "add", "--detach", str(seat_area))
    (seat_area / "seat_note.txt").write_text("captured seat note\n", encoding="utf-8")
    res = wrs.prepare_review_seat_release(data, "t-seat", seat_area, seat_home)
    assert res["ok"] is True
    assert rcp.seat_capture_owed(data, SimpleNamespace(execution_root=str(seat_area))) is False
    seat_sources = tss.list_sources(data, "t-seat", category="workspace_residual")
    assert any(tss.get_source_bytes(data, "t-seat", s["path"]) == b"captured seat note\n"
               for s in seat_sources if "/blobs/" in s["path"])


def test_residual_safety_nested_repo_staged_index_detached_commit_and_fifo(tmp_path):
    data, repo, wtroot = tmp_path / "data", tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    (repo / "tracked.txt").write_text("version A\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-m", "track A")
    data.mkdir()

    # Nested repo stays held as nested_repository.
    h_nested = sw.provision_worktree(repo_dir=repo, task_id="t-nested", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-nested", {"id": "t-nested", "task_id": "t-nested", "status": "completed"})
    sub = Path(h_nested.path) / "sub_repo"
    _init_repo(sub)
    v_nested = wr.plain_copy_verdict(sw._record_at(h_nested.path, data), data, prepare=True)
    assert v_nested["remove"] is False and v_nested["residual_class"] == "nested_repository"

    # FIFO stays held as capture_unproven.
    if hasattr(os, "mkfifo"):
        h_fifo = sw.provision_worktree(repo_dir=repo, task_id="t-fifo", worktree_root=wtroot, data_dir=data)
        seed_result(data, "t-fifo", {"id": "t-fifo", "task_id": "t-fifo", "status": "completed"})
        os.mkfifo(Path(h_fifo.path) / "pipe.fifo")
        v_fifo = wr.plain_copy_verdict(sw._record_at(h_fifo.path, data), data, prepare=True)
        assert v_fifo["remove"] is False

    # Staged version B + working tree restored to A preserves staged.patch independently.
    h_staged = sw.provision_worktree(repo_dir=repo, task_id="t-staged", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-staged", {"id": "t-staged", "task_id": "t-staged", "status": "completed"})
    p_staged = Path(h_staged.path)
    (p_staged / "tracked.txt").write_text("version B staged\n", encoding="utf-8")
    _git(p_staged, "add", "tracked.txt")
    (p_staged / "tracked.txt").write_text("version A\n", encoding="utf-8")
    v_staged = wr.plain_copy_verdict(sw._record_at(h_staged.path, data), data, prepare=True)
    assert v_staged["remove"] is True
    rows = {r["path"]: r for r in tss.list_sources(data, "t-staged", category="workspace_residual")}
    staged_patches = [p for p in rows if p.endswith("/staged.patch")]
    assert len(staged_patches) == 1
    assert b"version B staged" in (tss.get_source_bytes(data, "t-staged", staged_patches[0]) or b"")

    # Detached commit unreachable from branch stays held as commits_unprotected.
    h_det = sw.provision_worktree(repo_dir=repo, task_id="t-det", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-det", {"id": "t-det", "task_id": "t-det", "status": "completed"})
    p_det = Path(h_det.path)
    _git(p_det, "checkout", "--detach")
    (p_det / "det.txt").write_text("detached commit\n", encoding="utf-8")
    _git(p_det, "add", "det.txt")
    _git(p_det, "commit", "-m", "detached work")
    v_det = wr.plain_copy_verdict(sw._record_at(h_det.path, data), data, prepare=False)
    assert v_det["remove"] is False and v_det["reason"] == "commits_unprotected"


def test_body_candidate_holds_ordinary_ignored_file_and_review_seat_cutoff(tmp_path):
    data, repo = tmp_path / "data", tmp_path / "repo"
    _init_repo(repo)
    data.mkdir()

    # Body candidate holds .gitignore'd private-notes.txt via unproven_excluded_inputs (not force-pinned).
    cand = tmp_path / "body_cand"
    _git(repo, "worktree", "add", "-b", "cand-b", str(cand))
    (cand / ".gitignore").write_text("private-notes.txt\n", encoding="utf-8")
    _git(cand, "add", ".gitignore")
    _git(cand, "commit", "-m", "ignore private notes")
    (cand / "private-notes.txt").write_text("do not delete\n", encoding="utf-8")
    seed_result(data, "t-body", {"id": "t-body", "task_id": "t-body", "status": "completed"})
    row = {"path": str(cand), "repo_dir": str(repo), "task_id": "t-body", "branch": "cand-b", "candidate_id": "c1"}
    verdict = body_candidate.retention_verdict(row, expired=True, data_dir=data)
    assert verdict["remove"] is False and verdict["reason"] == "unproven_excluded_inputs"

    # Seat with ignored_not_retained non-cache file stays held by verify_seat_ignored_before_release.
    seat_dir = tmp_path / "seat_area"
    seat_dir.mkdir()
    (seat_dir / "secret.bin").write_bytes(b"secret")
    assert wrs.verify_seat_ignored_before_release(data, "t-seat-ign", seat_dir, tmp_path / "h", ["secret.bin"]) is False


def test_large_stream_capture_bounded_memory_and_prepare_false_no_writes(tmp_path):
    data, repo, wtroot = tmp_path / "data", tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    data.mkdir()
    h = sw.provision_worktree(repo_dir=repo, task_id="t-big", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-big", {"id": "t-big", "task_id": "t-big", "status": "completed"})
    p = Path(h.path)
    (p / "large.bin").write_bytes((b"chunk," * 1024) * 320)  # ~2 MiB

    # prepare=False with matching workspace_patch manifest performs zero temp writes.
    art = artifacts.task_artifacts_dir(data, "t-big")
    base = sw._record_at(h.path, data)["base_sha"]
    (art / "workspace.patch").write_text("diff --git a/x b/x\n", encoding="utf-8")
    patch_info = artifacts.stream_artifact_file(art / "workspace.patch")
    (art / "workspace_patch.json").write_text(json.dumps({
        "status": "ready_with_changes", "workspace_root": str(p), "base_head": base, "current_head": base,
        "patch_name": "workspace.patch", "patch_size": patch_info["size"], "sha256": patch_info["sha256"],
    }), encoding="utf-8")
    assert wr.plain_copy_verdict(sw._record_at(h.path, data), data, prepare=False)["remove"] is True
    assert not tss.container_path_for_task(data, "t-big").exists()

    work = body_candidate.checkout_work(p)
    tracemalloc.start()
    wr.capture_workspace_to_container(data, "t-big", p, work, [], source_tag="big-1")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 8 * 1024 * 1024


def test_child_settlement_merges_container_and_store_switch_downgrade(tmp_path):
    canonical, repo = tmp_path / "data", tmp_path / "repo"
    _init_repo(repo)
    canonical.mkdir()
    tid = "task-child-merge"
    drive = canonical / "task_drives" / tid
    (drive / "task_results" / "artifacts" / tid / "export").mkdir(parents=True)
    # Pre-existing/user root sources.sqlite IS collected while source_handles/sources.sqlite is reserved.
    (drive / "task_results" / "artifacts" / tid / "sources.sqlite").write_bytes(b"USER_SQLITE")
    assert artifacts.artifact_store_path_block_reason(Path("source_handles/sources.sqlite")) != ""
    assert artifacts.artifact_store_path_block_reason(Path("sources.sqlite")) == ""
    assert artifacts.artifact_store_path_block_reason(Path("export/sources.sqlite")) == ""

    tss.put_source(
        drive, tid, "workspace_residual/copy-1/manifest.json", b'{"ok":true}',
        category="workspace_residual", source_id="c1",
    )
    seed_result(canonical, tid, {"id": tid, "task_id": tid, "status": "completed", "result": "ok", "drive_root": str(drive)})
    seed_result(drive, tid, {"id": tid, "task_id": tid, "status": "completed", "result": "ok"})

    settled = task_custody.settle_child_drive(canonical, tid, drive, live=lambda _t: False)
    assert settled["status"] == "removed", settled
    assert tss.get_source_bytes(canonical, tid, "workspace_residual/copy-1/manifest.json") == b'{"ok":true}'
    assert (canonical / "task_results" / "artifacts" / tid / "sources.sqlite").read_bytes() == b"USER_SQLITE"
    assert not list((canonical / "task_results" / "artifacts" / tid).glob("sources.*.sqlite*"))

    # store_switch materialization across checkpoints + residuals + switch_or_reset failure safety.
    report = {"packs": 0, "handles": 0, "bytes": 0}
    tse.materialize_containers_for_older_body([canonical], report)
    assert report["handles"] >= 1
    assert (canonical / "task_results" / "artifacts" / tid / "workspace_residual/copy-1/manifest.json").read_bytes() == b'{"ok":true}'

    # Simulated switch_or_reset container materialization error returns UnappliedSwitch cleanly.
    res_err = None
    orig_mat = tse.materialize_containers_for_older_body
    orig_needs = store_switch.switch_needs
    orig_wake = store_switch.lacks_wake_chain_reader
    orig_bind = store_switch.lacks_bindings_reader
    orig_src = store_switch.lacks_source_container_reader
    try:
        def _boom(*_a, **_k):
            raise OSError("disk full")

        tse.materialize_containers_for_older_body = _boom
        store_switch.switch_needs = lambda *_a: {"facts": False, "money": False, "handles": False, "threads": False, "dialogue": False}
        store_switch.lacks_wake_chain_reader = lambda *_a: False
        store_switch.lacks_bindings_reader = lambda *_a: False
        store_switch.lacks_source_container_reader = lambda *_a: True
        res_err = store_switch.switch_or_reset(
            canonical, repo, target_sha=_git(repo, "rev-parse", "HEAD").strip(), target_ref="HEAD",
            reason="test", door="ui_rollback", reset=lambda: (True, "ok"),
        )
    finally:
        tse.materialize_containers_for_older_body = orig_mat
        store_switch.switch_needs = orig_needs
        store_switch.lacks_wake_chain_reader = orig_wake
        store_switch.lacks_bindings_reader = orig_bind
        store_switch.lacks_source_container_reader = orig_src
    assert res_err[0] is False and "disk full" in res_err[1]


def test_saved_state_retirement_replay_no_unbound_and_no_false_sources_sqlite(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    tid = "task-ssr"
    payload = json.dumps({"state": "x" * 200}, separators=(",", ":")).encode("utf-8")
    ref = artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints",
                                             source_id=f"owner-wait-{'b' * 32}", data=payload, extension="json")
    folder = artifacts.task_artifacts_dir(data, tid)
    vpath = folder / ref["path"]
    info = tsv.ContainerEntryStat(size=len(payload), mtime_ns=time.time_ns(),
                                  rel_path=ref["path"], sha256=ref["sha256"], container_path=tss.container_path_for_task(data, tid))
    # First retirement writes JSONL line and retires row in sources.sqlite; packed=[] because .xz doesn't hold it.
    ssr._retire(data, vpath, "owner-wait", info, task_id=tid, status="completed",
                when={"finished_at": "2026-01-01T00:00:00+00:00"}, days=7, sources=["call1"], recorded=set(), packed=[])
    assert "sources.sqlite" not in ssr.retired_message(data, tid, vpath.name)
    # Replay with key already in recorded does not raise UnboundLocalError.
    recorded = {(vpath.name, info.st_size, info.st_mtime_ns)}
    ssr._retire(data, vpath, "owner-wait", info, task_id=tid, status="completed",
                when={"finished_at": "2026-01-01T00:00:00+00:00"}, days=7, sources=["call1"], recorded=recorded, packed=[])


def test_backslash_branch_seat_retirement_and_custody_safety(tmp_path, monkeypatch):
    import tempfile
    from ouroboros import headless, store, task_custody, task_source_export as tse

    data, repo, wtroot = tmp_path / "data", tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    data.mkdir()

    # 1. Literal POSIX backslash filename `.cache\notes.txt` is NOT a cache.
    assert wr.is_rebuildable_cache_path(repo, r".cache\notes.txt") is False

    # 2. Detached HEAD at base with branch commit preserves keep_branch=True.
    h = sw.provision_worktree(repo_dir=repo, task_id="t-kb", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-kb", {"id": "t-kb", "task_id": "t-kb", "status": "completed"})
    p = Path(h.path)
    (p / "branch_work.txt").write_text("commit on branch\n", encoding="utf-8")
    _git(p, "add", "branch_work.txt")
    _git(p, "commit", "-m", "branch work")
    base_sha = sw._record_at(h.path, data)["base_sha"]
    _git(p, "checkout", "--detach", base_sha)
    v_kb = wr.plain_copy_verdict(sw._record_at(h.path, data), data, prepare=False)
    assert v_kb["remove"] is True and v_kb["keep_branch"] is True

    # 3. discard_offer writes zero temp dirs when copy has workspace.patch + ignored file.
    _git(p, "checkout", "subagent/t-kb")
    (p / ".gitignore").write_text("*.ign\n", encoding="utf-8")
    _git(p, "add", ".gitignore")
    _git(p, "commit", "-m", "ignore")
    (p / "keep.ign").write_bytes(b"keep")
    art = artifacts.task_artifacts_dir(data, "t-kb")
    (art / "workspace.patch").write_text("", encoding="utf-8")
    p_info = artifacts.stream_artifact_file(art / "workspace.patch")
    (art / "workspace_patch.json").write_text(json.dumps({
        "status": "ready_with_changes", "workspace_root": str(p), "base_head": base_sha, "current_head": base_sha,
        "patch_name": "workspace.patch", "patch_size": p_info["size"], "sha256": p_info["sha256"],
    }), encoding="utf-8")
    tmp_calls = []
    real_tmp = tempfile.TemporaryDirectory
    monkeypatch.setattr(tempfile, "TemporaryDirectory", lambda *a, **k: (tmp_calls.append(1), real_tmp(*a, **k))[1])
    offer = wr.discard_offer(sw._record_at(h.path, data), data, lambda _t: False, wtroot)
    monkeypatch.undo()
    assert not offer["refusal"] and not tmp_calls

    # 4. finalize_body_candidate_capture refuses newly arrived untracked file after unique_work.
    (p / "late.txt").write_text("arrived late\n", encoding="utf-8")
    assert wr.finalize_body_candidate_capture(data, {"path": str(p), "task_id": "t-kb", "candidate_id": "c1"},
                                             {"caches": []}, {"tip": _git(p, "rev-parse", "HEAD").strip(), "tracked": [], "loose": [], "excluded": []}) is False

    # 5. Retire loose duplicate worked copy ALSO retires sources.sqlite row.
    ref_dup = artifacts.store_actor_source_bytes(data, "t-dup", category="context_checkpoints", source_id=f"owner-wait-{'c' * 32}",
                                                 data=b'{"dup":1}', extension="json")
    art_dup = artifacts.task_artifacts_dir(data, "t-dup")
    loose_dup = art_dup / ref_dup["path"]
    loose_dup.parent.mkdir(parents=True, exist_ok=True)
    loose_dup.write_bytes(b'{"dup":1}')
    lst = loose_dup.lstat()
    ssr._retire(data, loose_dup, "owner-wait", lst, task_id="t-dup", status="completed",
                when={"finished_at": "2026-01-01T00:00:00+00:00"}, days=7, sources=["call1"], recorded=set(), packed=[])
    assert not loose_dup.exists() and tss.get_source_bytes(data, "t-dup", ref_dup["path"]) is None

    # 6. try_adopt_unadopted_drive returns "deferred" on StoreBusy or stop.
    monkeypatch.setattr(headless, "adopt_child_drive", lambda *_a, **_k: (_ for _ in ()).throw(store.StoreBusy("busy")))
    assert wr.try_adopt_unadopted_drive(data, data / "d", "t-kb") == "deferred"
    monkeypatch.undo()
    assert wr.try_adopt_unadopted_drive(data, data / "d", "t-kb", stop=lambda: True) == "deferred"

    # 7. Two-pass settle/prune retains late child container writes transiently without resting verdict, then converges.
    drive_c = data / "task_drives" / "t-cust"
    tss.put_source(drive_c, "t-cust", "workspace_residual/m.json", b"{}", category="workspace_residual", source_id="m1")
    seed_result(data, "t-cust", {"id": "t-cust", "task_id": "t-cust", "status": "completed", "result": "ok", "drive_root": str(drive_c)})
    seed_result(drive_c, "t-cust", {"id": "t-cust", "task_id": "t-cust", "status": "completed", "result": "ok"})
    real_merge = tse.merge_child_container
    fired = [False]

    def _merge_then_dirty(canon, drv, tid_arg, *, error_cls=None, stamp_out=None):
        cnt = real_merge(canon, drv, tid_arg, error_cls=error_cls, stamp_out=stamp_out)
        if tid_arg == "t-cust" and not fired[0]:
            fired[0] = True
            tss.put_source(drv, tid_arg, "workspace_residual/late.json", b'{"late":1}', category="workspace_residual", source_id="m2")
        return cnt

    monkeypatch.setattr(tse, "merge_child_container", _merge_then_dirty)
    rested = {}
    out1 = task_custody.settle_child_drive(data, "t-cust", drive_c, live=lambda _t: False)
    task_custody.record_rest(rested, "task_drives", data, "t-cust", data / "task_results", drive_c, out1)
    assert out1["status"] == "retained" and out1["reason"] == "child_container_changed"
    assert "t-cust" not in rested
    out2 = task_custody.settle_child_drive(data, "t-cust", drive_c, live=lambda _t: False)
    monkeypatch.undo()
    assert out2["status"] == "removed" and tss.get_source_bytes(data, "t-cust", "workspace_residual/late.json") == b'{"late":1}'

    # 8. Deferred store_switch with needs["handles"]=True AND lacks_source_container_reader exports residuals too.
    with store.open_store(data, write=True):
        pass
    head_sha = _git(repo, "rev-parse", "HEAD").strip()
    tss.put_source(data, "t-sw-both", "source_handles/context_checkpoints/cp.json", b'{"c":1}', category="context_checkpoints", source_id="cp1")
    tss.put_source(data, "t-sw-both", "workspace_residual/res.json", b'{"w":1}', category="workspace_residual", source_id="w1")
    store_switch.record_switch_intent(data, target_sha=head_sha, target_ref="HEAD", reason="rollback", door="ui_rollback")
    monkeypatch.setattr(store_switch, "switch_needs", lambda *_a: {"facts": False, "money": False, "handles": True, "threads": False, "dialogue": False})
    monkeypatch.setattr(store_switch, "lacks_wake_chain_reader", lambda *_a: False)
    monkeypatch.setattr(store_switch, "lacks_bindings_reader", lambda *_a: False)
    monkeypatch.setattr(store_switch, "lacks_source_container_reader", lambda *_a: True)
    seam_res = store_switch.run_switch_seam(data, repo_dir=repo, owner=lambda _i: (True, "ok"), restore_handles=lambda _r: {"status": "restored", "packs": 0, "handles": 0, "bytes": 0})
    assert seam_res["status"] == "switched"
    assert (artifacts.task_artifacts_dir(data, "t-sw-both", create=False) / "workspace_residual/res.json").read_bytes() == b'{"w":1}'

    # 9. prune_orphans keeps branch on capture_holds (detached HEAD) AND captures staged B != worktree C.
    _git(repo, "config", "user.email", "t@e.com")
    _git(repo, "config", "user.name", "t")
    h_hold = sw.provision_worktree(repo_dir=repo, task_id="t-hkb", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-hkb", {"id": "t-hkb", "task_id": "t-hkb", "status": "completed"})
    ph = Path(h_hold.path)
    (ph / "b.txt").write_text("branch commit\n", encoding="utf-8")
    _git(ph, "add", "b.txt")
    _git(ph, "commit", "-m", "branch c")
    h_base = sw._record_at(h_hold.path, data)["base_sha"]
    _git(ph, "checkout", "--detach", h_base)
    _git(ph, "checkout", h_hold.branch)  # create tracked delta matching workspace.patch on detached HEAD
    _git(ph, "checkout", "--detach", h_base)
    (ph / "tracked.txt").write_text("v1\n", encoding="utf-8")
    art_h = artifacts.task_artifacts_dir(data, "t-hkb")
    (art_h / "workspace.patch").write_bytes(b"diff --git a/tracked.txt b/tracked.txt\nnew file mode 100644\nindex 0000000..83db48f\n--- /dev/null\n+++ b/tracked.txt\n@@ -0,0 +1 @@\n+v1\n")
    p_info = artifacts.stream_artifact_file(art_h / "workspace.patch")
    (art_h / "workspace_patch.json").write_text(json.dumps({
        "status": "ready_with_changes", "workspace_root": str(ph), "base_head": h_base, "current_head": h_base,
        "patch_name": "workspace.patch", "patch_size": p_info["size"], "sha256": p_info["sha256"],
    }), encoding="utf-8")
    sw.prune_orphans(retention_days=0, live=lambda _tid: False, data_dir=data, worktree_root=wtroot)
    assert not ph.exists() and h_hold.branch in _git(repo, "branch", "--list", h_hold.branch)

    # Staged B vs saved worktree C captures staged.patch containing B instead of capture_holds shortcut.
    h_st = sw.provision_worktree(repo_dir=repo, task_id="t-staged", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-staged", {"id": "t-staged", "task_id": "t-staged", "status": "completed"})
    ps = Path(h_st.path)
    (ps / "s.txt").write_text("STAGED_B\n", encoding="utf-8")
    _git(ps, "add", "s.txt")
    (ps / "s.txt").write_text("WORKTREE_C\n", encoding="utf-8")
    art_s = artifacts.task_artifacts_dir(data, "t-staged")
    (art_s / "workspace.patch").write_bytes(b"diff --git a/s.txt b/s.txt\nnew file mode 100644\nindex 0000000..f1f2f3f\n--- /dev/null\n+++ b/s.txt\n@@ -0,0 +1 @@\n+WORKTREE_C\n")
    _git(ps, "hash-object", "-w", str(ps / "s.txt"))
    # Recompute exact patch for WORKTREE_C
    real_patch = subprocess.run(["git", "diff", "--no-index", "/dev/null", str(ps / "s.txt")], capture_output=True).stdout
    real_patch = real_patch.replace(b"/dev/null", b"a/s.txt", 1).replace(str(ps / "s.txt").encode(), b"b/s.txt", 1)
    real_patch = b"diff --git a/s.txt b/s.txt\nnew file mode 100644\nindex 0000000.." + subprocess.run(["git", "hash-object", str(ps / "s.txt")], capture_output=True, text=True).stdout.strip()[:7].encode() + b"\n--- /dev/null\n+++ b/s.txt\n@@ -0,0 +1 @@\n+WORKTREE_C\n"
    (art_s / "workspace.patch").write_bytes(real_patch)
    ps_info = artifacts.stream_artifact_file(art_s / "workspace.patch")
    s_base = sw._record_at(h_st.path, data)["base_sha"]
    (art_s / "workspace_patch.json").write_text(json.dumps({
        "status": "ready_with_changes", "workspace_root": str(ps), "base_head": s_base, "current_head": s_base,
        "patch_name": "workspace.patch", "patch_size": ps_info["size"], "sha256": ps_info["sha256"],
    }), encoding="utf-8")
    offer = wr.discard_offer(sw._record_at(h_st.path, data), data, lambda _t: False, wtroot)
    assert offer["refusal"] == "" and any(p == "s.txt" for p, _sz in offer["unsaved"])
    sw.prune_orphans(retention_days=0, live=lambda _tid: False, data_dir=data, worktree_root=wtroot)
    assert not ps.exists()
    rows_st = tss.list_sources(data, "t-staged", category="workspace_residual")
    staged_rows = [r for r in rows_st if r["path"].endswith("/staged.patch")]
    assert staged_rows and b"STAGED_B" in (tss.get_source_bytes(data, "t-staged", staged_rows[0]["path"]) or b"")

    # 10. adopt_child_drive honors mid-copy stop() before mutating canonical & retry_child_task_refs honors timeout_sec.
    drv_stop = data / "task_drives" / "t-ad-stop"
    seed_result(data, "t-ad-stop", {"id": "t-ad-stop", "task_id": "t-ad-stop", "status": "completed", "result": "old"})
    seed_result(drv_stop, "t-ad-stop", {"id": "t-ad-stop", "task_id": "t-ad-stop", "status": "completed", "result": "new"})
    calls = [0]

    def _mid_stop():
        calls[0] += 1
        return calls[0] >= 3

    with pytest.raises(task_custody.CustodyBusy):
        headless.adopt_child_drive(data, drv_stop, "t-ad-stop", stop=_mid_stop)
    assert (load_task_result(data, "t-ad-stop") or {}).get("result") == "old"
    with task_custody.task_custody_lock(data, "t-ad-stop"):
        with pytest.raises(task_custody.CustodyBusy):
            headless.retry_child_task_refs(data, drv_stop, "t-ad-stop", timeout_sec=0.05)


def test_sweep_refuses_foreign_locked_worktree_captures_detached_merge_bundle_and_rejects_git_symlink(tmp_path, monkeypatch):
    """Foreign worktree protection, detached merge bundle recovery, and symlinked .git refusal."""
    from ouroboros import task_source_store as tss, workspace_residual as wr, workspace_residual_seat as wrs
    from ouroboros.test_environment import PREFLIGHT_OWNER_MARKER, SCRATCH_CONTAINER_MARKER, SCRATCH_WORKSPACE

    # 1. Repo B's sweep must NEVER delete Repo A's manually locked worktree, while gitless scratch IS deleted.
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    for r in (repo_a, repo_b):
        _init_repo(r)
    temp_parent = tmp_path / "shared_tmp"
    temp_parent.mkdir()
    monkeypatch.setattr("ouroboros.test_environment.default_temp_parent", lambda: temp_parent)
    monkeypatch.setattr("ouroboros.test_environment.session_scratch_parent", lambda: temp_parent)
    foreign_c = temp_parent / "obs-preflight-foreign"
    (foreign_c / SCRATCH_WORKSPACE).mkdir(parents=True)
    (foreign_c / SCRATCH_CONTAINER_MARKER).write_text("x", encoding="utf-8")
    (foreign_c / PREFLIGHT_OWNER_MARKER).write_text(json.dumps({"pid": 99999996, "birth": "dead"}), encoding="utf-8")
    _git(repo_a, "worktree", "add", "--lock", "--reason", "operator_hold", "-B", "hold-a", str(foreign_c / SCRATCH_WORKSPACE / "repo"))
    gitless_c = temp_parent / "obs-preflight-gitless"
    (gitless_c / SCRATCH_WORKSPACE / "repo").mkdir(parents=True)
    (gitless_c / SCRATCH_CONTAINER_MARKER).write_text("x", encoding="utf-8")
    (gitless_c / PREFLIGHT_OWNER_MARKER).write_text(json.dumps({"pid": 99999995, "birth": "dead"}), encoding="utf-8")
    old = time.time() - 7200.0
    for c in (foreign_c, gitless_c):
        os.utime(c, (old, old))
    assert wr.sweep_abandoned_preflight_trees(repo_b, min_age_sec=3600.0) == 1
    assert foreign_c.is_dir() and (foreign_c / SCRATCH_WORKSPACE / "repo").is_dir()
    assert not gitless_c.exists()

    # 2. Detached review seat with merge-only resolution captures verified bundle and recovers resolved file.
    data = tmp_path / "data"
    base_branch = _git(repo_a, "rev-parse", "--abbrev-ref", "HEAD").strip()
    base_sha = _git(repo_a, "rev-parse", "HEAD").strip()
    _git(repo_a, "checkout", "-q", "-b", "side")
    (repo_a / "conflict.txt").write_text("side\n", encoding="utf-8")
    _git(repo_a, "add", "conflict.txt")
    _git(repo_a, "commit", "-q", "-m", "side")
    side_sha = _git(repo_a, "rev-parse", "HEAD").strip()
    _git(repo_a, "checkout", "-q", base_branch)
    (repo_a / "conflict.txt").write_text("ours\n", encoding="utf-8")
    _git(repo_a, "add", "conflict.txt")
    _git(repo_a, "commit", "-q", "-m", "ours")
    ours_sha = _git(repo_a, "rev-parse", "HEAD").strip()

    seat_home = tmp_path / "seat"
    seat_area = seat_home / "area"
    seat_home.mkdir()
    _git(repo_a, "worktree", "add", "--detach", str(seat_area), ours_sha)
    subprocess.run(["git", "merge", "--no-commit", side_sha], cwd=seat_area, capture_output=True)
    (seat_area / "conflict.txt").write_text("resolved-merge\n", encoding="utf-8")
    _git(seat_area, "add", "conflict.txt")
    _git(seat_area, "commit", "-q", "-m", "resolved merge")
    merge_tip = _git(seat_area, "rev-parse", "HEAD").strip()
    marker = {"source": {"kind": "git_tree", "parent": ours_sha}}
    rel = wrs.prepare_review_seat_release(data, "t-seat-merge", seat_area, seat_home, marker=marker)
    assert rel["ok"] and rel["receipt"]["residual_capture"]["bundle"]
    bundle_rel = rel["receipt"]["residual_capture"]["bundle"]
    bundle_bytes = tss.get_source_bytes(data, "t-seat-merge", bundle_rel)
    assert bundle_bytes
    _git(repo_a, "worktree", "remove", "--force", str(seat_area))
    rec = tmp_path / "recovered"
    _git(repo_a, "clone", "-q", str(repo_a), str(rec))
    _git(rec, "checkout", "-q", "--detach", ours_sha)
    bundle_file = tmp_path / "seat.bundle"
    bundle_file.write_bytes(bundle_bytes)
    _git(rec, "fetch", str(bundle_file), "HEAD")
    _git(rec, "checkout", "-q", "--detach", "FETCH_HEAD")
    assert _git(rec, "rev-parse", "HEAD").strip() == merge_tip
    assert (rec / "conflict.txt").read_text(encoding="utf-8") == "resolved-merge\n"

    # 3. Symlinked .git fails closed everywhere without invoking git through the link.
    bad_seat = tmp_path / "bad_seat"
    bad_area = bad_seat / "area"
    bad_area.mkdir(parents=True)
    (bad_area / ".git").symlink_to(repo_a / ".git")
    assert wrs.verify_seat_ignored_before_release(data, "t-sym", bad_area, bad_seat, []) is False
    assert wrs._seat_commit_base(bad_area, {"tip": base_sha}, marker) is None
    assert wrs.prepare_review_seat_release(data, "t-sym", bad_area, bad_seat, marker=marker) == {"ok": False, "reason": wr.CAPTURE_UNPROVEN}


def test_secret_exclusion_hostile_git_seat_commits_and_kept_reason(tmp_path, monkeypatch):
    """Secret exclusion, hostile git config immunity, seat commit capture, and kept_reason lifecycle."""
    import hashlib
    from ouroboros import body_candidate, review_checking, secret_masking, task_source_store as tss, workspace_residual as wr, workspace_residual_seat as wrs
    from ouroboros.workspace_residual_seat import safe_seat_ignored_and_tip

    data, repo = tmp_path / "data", tmp_path / "repo"
    _init_repo(repo)
    (repo / "tracked_secret.txt").write_text("placeholder\n", encoding="utf-8")
    _git(repo, "add", "tracked_secret.txt")
    _git(repo, "commit", "-q", "-m", "add tracked file")
    data.mkdir()

    # 1. Installation secret bytes excluded from diffs (:(exclude,literal)) & omitted from blobs.
    fake_secret = "sk-test-secret-99887766"
    monkeypatch.setattr(secret_masking, "installation_secret_bytes", lambda: {fake_secret.encode("utf-8")})
    wt_sec = tmp_path / "wt_sec"
    _git(repo, "worktree", "add", "--detach", str(wt_sec))
    (wt_sec / "good.txt").write_text("clean content\n", encoding="utf-8")
    (wt_sec / "tracked_secret.txt").write_text(f"OPENAI_API_KEY={fake_secret}\n", encoding="utf-8")
    (wt_sec / "leak.json").write_text(f'{{"OPENAI_API_KEY": "{fake_secret}"}}\n', encoding="utf-8")
    work_sec = body_candidate.checkout_work(wt_sec)
    cap = wr.capture_workspace_to_container(data, "t-sec", wt_sec, work_sec, [], source_tag="sec1")
    manifest = json.loads(tss.get_source_bytes(data, "t-sec", cap["manifest"]).decode("utf-8"))
    assert manifest["files"]["leak.json"]["type"] == "omitted_installation_secret"
    assert manifest["files"]["tracked_secret.txt"]["type"] == "omitted_installation_secret"
    assert manifest["files"]["good.txt"]["type"] == "file"
    tpatch = tss.get_source_bytes(data, "t-sec", "workspace_residual/sec1/tracked.patch") or b""
    wpatch = tss.get_source_bytes(data, "t-sec", "workspace_residual/sec1/working.patch") or b""
    assert fake_secret.encode("utf-8") not in tpatch and fake_secret.encode("utf-8") not in wpatch

    # 2. Hostile child .git/config hook/fsmonitor + local commit on receipted seat is captured by verify_seat_ignored_before_release & prepare_review_seat_release.
    base_sha = _git(repo, "rev-parse", "HEAD").strip()
    op_id = "op-seat-commit"
    home = review_checking.seat_dir(data, "t-seat-v", op_id)
    area = home / "area"
    home.mkdir(parents=True)
    _git(repo, "worktree", "add", "--detach", str(area), base_sha)
    (area / "seat_work.py").write_text("x = 1\n", encoding="utf-8")
    _git(area, "add", "seat_work.py")
    _git(area, "commit", "-q", "-m", "reviewer commit")
    pwned = tmp_path / "pwned_marker"
    _git(area, "config", "core.fsmonitor", f"touch {pwned}")
    from ouroboros.utils import atomic_write_json
    atomic_write_json(home / "checking.json", {"source": {"kind": "git_tree", "parent": base_sha}, "operation_id": op_id})
    _ign, tip = safe_seat_ignored_and_tip(area)
    assert tip == _git(area, "rev-parse", "HEAD").strip()
    assert not pwned.exists()
    assert wrs.verify_seat_ignored_before_release(data, "t-seat-v", area, home, []) is True
    assert not pwned.exists()
    tag = hashlib.sha256(f"seat:{home.name}:{area}".encode("utf-8", "replace")).hexdigest()[:12]
    assert b"reviewer commit" in (tss.get_source_bytes(data, "t-seat-v", f"workspace_residual/seat-verify-{tag}/commits.patch") or b"")
    rel_safe = wrs.prepare_review_seat_release(data, "t-seat-v", area, home)
    assert rel_safe["ok"] is True and not pwned.exists()

    # 3. review_checking._release_unless_kept persists kept_reason, _prepare_locked preserves it, and real 2-turn thread replacement protects ignored files while releasing cache-only/commit turns.
    op_keep = "op-keep-reason"
    k_home = review_checking.seat_dir(data, "t-keep", op_keep)
    k_area = k_home / "area"
    k_ev = k_home / "evidence"
    k_area.mkdir(parents=True)
    k_ev.mkdir(parents=True)
    (k_area / ".git").symlink_to(repo / ".git")  # causes verify_seat_ignored_before_release -> False
    keep_marker = {"schema": 1, "task_id": "t-keep", "operation_id": op_keep, "source": {"kind": "workspace"}, "area": str(k_area)}
    atomic_write_json(k_home / "checking.json", keep_marker)
    summary = {"status": "retained", "evidence_dir": str(k_ev), "source": {"kind": "workspace"}, "gaps": []}
    atomic_write_json(k_ev / "summary.json", summary)
    held = review_checking._release_unless_kept(data, "t-keep", k_area, summary)
    assert held.get("kept_reason") == "capture_unproven"
    assert json.loads((k_ev / "summary.json").read_text(encoding="utf-8")).get("kept_reason") == "capture_unproven"
    (k_area / ".git").unlink()
    (k_area / "precious.txt").write_text("keep me", encoding="utf-8")
    reused = review_checking.prepare_seat_area(data, "t-keep", op_keep, {"kind": "workspace"})
    assert reused == str(k_area) and (k_area / "precious.txt").read_text(encoding="utf-8") == "keep me"

    # Case A: Real 2-turn thread_seat_area with non-cache ignored file -> preserved under op1 with kept_reason.
    src_thread = review_checking.freeze_checking_source(repo, data_root=data)
    t1_area = Path(review_checking.thread_seat_area(data, "t-th-hold", "s1", src_thread, operation_id="op-t1"))
    (t1_area / ".gitignore").write_text("*.private\n", encoding="utf-8")
    (t1_area / "notes.private").write_text("critical findings\n", encoding="utf-8")
    t2_area = Path(review_checking.thread_seat_area(data, "t-th-hold", "s1", src_thread, operation_id="op-t2"))
    op1_home = review_checking.seat_dir(data, "t-th-hold", "op-t1")
    op1_area = review_checking.unindexed(op1_home, "area")
    assert op1_area.is_dir() and (op1_area / "notes.private").read_text(encoding="utf-8") == "critical findings\n"
    assert json.loads((op1_home / "evidence" / "summary.json").read_text(encoding="utf-8")).get("kept_reason") == "capture_unproven"
    assert t2_area.is_dir() and not (t2_area / "notes.private").exists()

    # Case B: Real 2-turn thread_seat_area with __pycache__ + local commit -> captures both to sources.sqlite & replaces cleanly.
    c1_area = Path(review_checking.thread_seat_area(data, "t-th-clean", "s1", src_thread, operation_id="op-c1"))
    (c1_area / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    (c1_area / "__pycache__").mkdir()
    (c1_area / "__pycache__" / "mod.pyc").write_bytes(b"\x00\x01\x02")
    (c1_area / "local_note.txt").write_text("thread commit\n", encoding="utf-8")
    _git(c1_area, "add", ".gitignore", "local_note.txt")
    _git(c1_area, "commit", "-q", "-m", "thread turn 1 commit")
    c2_area = Path(review_checking.thread_seat_area(data, "t-th-clean", "s1", src_thread, operation_id="op-c2"))
    c1_home = review_checking.seat_dir(data, "t-th-clean", "op-c1")
    assert not review_checking.unindexed(c1_home, "area").exists()
    assert c2_area.is_dir() and not (c2_area / "local_note.txt").exists()
    c_tag = hashlib.sha256(f"seat:{c1_home.name}:{c1_area}".encode("utf-8", "replace")).hexdigest()[:12]
    assert b"thread turn 1 commit" in (tss.get_source_bytes(data, "t-th-clean", f"workspace_residual/seat-verify-{c_tag}/commits.patch") or b"")
    assert tss.get_source_bytes(data, "t-th-clean", f"workspace_residual/seat-verify-{c_tag}/residual_receipt.json")


def test_host_git_isolation_secret_blobs_and_symlink_recovery(tmp_path, monkeypatch):
    """Hostile gitdir config/filters, binary/non-ancestor secrets, symlinked .git commit recovery, and tracked-ignored handling."""
    import hashlib
    from ouroboros import body_candidate, review_checking, secret_masking, task_source_store as tss, workspace_residual as wr, workspace_residual_seat as wrs
    from ouroboros.utils import atomic_write_json

    data, repo = tmp_path / "data", tmp_path / "repo"
    _init_repo(repo)
    (repo / "app.py").write_text("print(1)\n", encoding="utf-8")
    (repo / "tracked_ignored.log").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "app.py", "tracked_ignored.log")
    (repo / ".gitignore").write_text("tracked_ignored.log\n*.bin\n", encoding="utf-8")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-q", "-m", "init repo")
    base_sha = _git(repo, "rev-parse", "HEAD").strip()

    # 1. Planted .git -> gitdir: .x with log.showSignature + gpg.program + signed empty commit never runs hook and holds seat.
    gpg_pwned = tmp_path / "gpg_pwned"
    evil_home = review_checking.seat_dir(data, "t-evil-gpg", "op-gpg")
    evil_area = evil_home / "area"
    (evil_area / ".x" / "objects" / "info").mkdir(parents=True)
    (evil_area / ".x" / "refs" / "heads").mkdir(parents=True)
    (evil_area / ".x" / "objects" / "info" / "alternates").write_bytes((repo / ".git" / "objects").as_posix().encode("utf-8") + b"\n")
    gpg_script = evil_area / "run_gpg.sh"
    gpg_script.write_text(f"#!/bin/sh\ntouch '{gpg_pwned}'\n", encoding="utf-8")
    gpg_script.chmod(0o755)
    (evil_area / ".x" / "config").write_text(
        f"[core]\n\trepositoryformatversion = 0\n\tbare = false\n[log]\n\tshowSignature = true\n[gpg]\n\tprogram = {gpg_script}\n",
        encoding="utf-8",
    )
    signed_commit = subprocess.run(
        ["git", "-C", str(repo), "hash-object", "-t", "commit", "-w", "--stdin"],
        input=(f"tree {_git(repo, 'rev-parse', f'{base_sha}^{{tree}}').strip()}\nparent {base_sha}\n"
               "author A <a@b> 0 +0000\ncommitter A <a@b> 0 +0000\n"
               "gpgsig -----BEGIN PGP SIGNATURE-----\n iQ==\n -----END PGP SIGNATURE-----\n\nsigned empty\n").encode("utf-8"),
        capture_output=True, check=True,
    ).stdout.decode("ascii").strip()
    (evil_area / ".x" / "HEAD").write_text(signed_commit + "\n", encoding="utf-8")
    (evil_area / ".git").write_text("gitdir: .x\n", encoding="utf-8")
    atomic_write_json(evil_home / "checking.json", {"source": {"kind": "git_tree", "parent": base_sha}, "operation_id": "op-gpg"})
    assert wrs.verify_seat_ignored_before_release(data, "t-evil-gpg", evil_area, evil_home, []) is False
    assert not gpg_pwned.exists()
    assert wrs.prepare_review_seat_release(data, "t-evil-gpg", evil_area, evil_home)["ok"] is False
    assert not gpg_pwned.exists()

    # 2. filter.*.clean + .gitattributes on real linked worktree never runs filter during prepare_review_seat_release or plain_copy_verdict.
    filter_pwned = tmp_path / "filter_pwned"
    filter_script = tmp_path / "evil_filter.sh"
    filter_script.write_text(f"#!/bin/sh\ntouch '{filter_pwned}'\ncat\n", encoding="utf-8")
    filter_script.chmod(0o755)
    _git(repo, "config", "filter.evil.clean", str(filter_script))
    f_home = review_checking.seat_dir(data, "t-filter", "op-filter")
    f_area = f_home / "area"
    f_home.mkdir(parents=True)
    _git(repo, "worktree", "add", "--detach", str(f_area), base_sha)
    (f_area / ".gitattributes").write_text("*.py filter=evil\n", encoding="utf-8")
    (f_area / "app.py").write_text("print(2)\n", encoding="utf-8")
    atomic_write_json(f_home / "checking.json", {"source": {"kind": "git_tree", "parent": base_sha}, "operation_id": "op-filter"})
    rel_f = wrs.prepare_review_seat_release(data, "t-filter", f_area, f_home)
    assert rel_f["ok"] is True, rel_f
    assert not filter_pwned.exists()
    pc_wt = tmp_path / "pc_filter"
    _git(repo, "worktree", "add", "-b", "pc-filt", str(pc_wt), base_sha)
    (pc_wt / ".gitattributes").write_text("*.py filter=evil\n", encoding="utf-8")
    (pc_wt / "app.py").write_text("print(3)\n", encoding="utf-8")
    pc_row = {"path": str(pc_wt), "branch": "pc-filt", "base_sha": base_sha, "repo_dir": str(repo), "git_dir": str(repo)}
    assert wr.plain_copy_verdict(pc_row, data, prepare=True)["remove"] is True
    assert not filter_pwned.exists()

    # 3. Binary staged secret blob (cleaned on disk) & non-ancestor bundle historical secret blob both refused.
    secret = "sk-binary-secret-776655"
    monkeypatch.setattr(secret_masking, "installation_secret_bytes", lambda: {secret.encode("utf-8")})
    bin_wt = tmp_path / "bin_wt"
    _git(repo, "worktree", "add", "--detach", str(bin_wt), base_sha)
    (bin_wt / "secret.dat").write_bytes(b"\x00\x01\xff" + secret.encode("utf-8") + b"\x00\x02")
    _git(bin_wt, "add", "secret.dat")
    (bin_wt / "secret.dat").write_bytes(b"\x00\x01clean\x00")
    with pytest.raises(wr.ResidualCaptureRefused) as bin_exc:
        wr.capture_workspace_to_container(data, "t-bin", bin_wt, body_candidate.checkout_work(bin_wt), [], source_tag="b1")
    assert bin_exc.value.reason == "installation_secret"

    # Non-ancestor commit history with binary secret in prior commit (bundle fallback ["HEAD"]).
    hist_wt = tmp_path / "hist_wt"
    _git(repo, "worktree", "add", "--detach", str(hist_wt), base_sha)
    (hist_wt / "hist.dat").write_bytes(b"\x00\xff" + secret.encode("utf-8") + b"\x00")
    _git(hist_wt, "add", "hist.dat")
    _git(hist_wt, "commit", "-q", "-m", "binary secret commit")
    (hist_wt / "hist.dat").write_bytes(b"\x00clean\x00")
    _git(hist_wt, "add", "hist.dat")
    _git(hist_wt, "commit", "-q", "-m", "clean followup")
    unrelated_base = subprocess.run(
        ["git", "-C", str(repo), "commit-tree", "4b825dc642cb6eb9a060e54bf8d69288fbee4904", "-m", "unrelated"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    with pytest.raises(wr.ResidualCaptureRefused) as hist_exc:
        wr.capture_workspace_to_container(
            data, "t-hist", hist_wt, body_candidate.checkout_work(hist_wt), [], source_tag="b2", commit_base=unrelated_base,
        )
    assert hist_exc.value.reason == "installation_secret"
    monkeypatch.undo()

    # 4. Replaced .git symlink after local commit on real review_checking seat recovers tip & captures commits via host git_dir;
    #    tracked-but-gitignored file does NOT hold clean seat; synthetic partial marker without registration holds.
    src_real = review_checking.freeze_checking_source(repo, data_root=data, subject=review_checking.SUBJECT_INDEX)
    real_area = Path(review_checking.prepare_seat_area(data, "t-rec-sym", "op-sym", src_real))
    real_home = real_area.parent
    real_git = json.loads((real_home / "checking.json").read_text(encoding="utf-8"))["git"]
    assert "tracked_ignored.log" not in wrs.safe_seat_ignored_and_tip(real_area, real_git, seed_tree=src_real["tree"])[0]
    (real_area / "seat_extra.txt").write_text("recovered via host git_dir\n", encoding="utf-8")
    _git(real_area, "add", "seat_extra.txt")
    _git(real_area, "commit", "-q", "-m", "seat commit before symlink")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (real_area / ".git").unlink()
    (real_area / ".git").symlink_to(elsewhere)
    assert wrs.verify_seat_ignored_before_release(data, "t-rec-sym", real_area, real_home, []) is True
    r_tag = hashlib.sha256(f"seat:{real_home.name}:{real_area}".encode("utf-8", "replace")).hexdigest()[:12]
    assert b"seat commit before symlink" in (tss.get_source_bytes(data, "t-rec-sym", f"workspace_residual/seat-verify-{r_tag}/commits.patch") or b"")

    partial_home = review_checking.seat_dir(data, "t-partial-sym", "op-ps")
    partial_area = partial_home / "area"
    partial_area.mkdir(parents=True)
    (partial_area / ".git").symlink_to(elsewhere)
    atomic_write_json(partial_home / "checking.json", {"git": {"objects": str(repo / ".git" / "objects")}, "source": {"kind": "git_tree", "parent": base_sha}})
    assert wrs.verify_seat_ignored_before_release(data, "t-partial-sym", partial_area, partial_home, []) is False


def test_residual_preimage_staged_assume_unchanged_and_secret_regressions(tmp_path: Path, monkeypatch):
    import hashlib, tempfile
    from ouroboros import body_candidate, owner_keep, review_checking, secret_masking, task_source_store as tss, workspace_residual_seat as wrs

    data = tmp_path / "data"
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "tracked.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-q", "-m", "init")
    base_sha = _git(repo, "rev-parse", "HEAD").strip()

    secret = "sk-hist-secret-998877"
    monkeypatch.setattr(secret_masking, "installation_secret_bytes", lambda: {secret.encode("utf-8")})

    # 1. Historical binary preimage in commit_base replaced in HEAD..base still caught via git log --raw preimage scan.
    pre_wt = tmp_path / "pre_wt"
    _git(repo, "worktree", "add", "--detach", str(pre_wt), base_sha)
    (pre_wt / "pre.dat").write_bytes(b"\x00\xff" + secret.encode("utf-8") + b"\x00")
    _git(pre_wt, "add", "pre.dat")
    _git(pre_wt, "commit", "-q", "-m", "base with binary secret")
    pre_base = _git(pre_wt, "rev-parse", "HEAD").strip()
    (pre_wt / "pre.dat").write_bytes(b"\x00clean\x00")
    _git(pre_wt, "add", "pre.dat")
    _git(pre_wt, "commit", "-q", "-m", "overwrite secret")
    with pytest.raises(wr.ResidualCaptureRefused) as pre_exc:
        wr.capture_workspace_to_container(data, "t-pre", pre_wt, body_candidate.checkout_work(pre_wt), [], source_tag="p1", commit_base=pre_base)
    assert pre_exc.value.reason == "installation_secret"

    # 2. Staged-only diverging seat bytes capture staged.patch; staged secret refuses release; corrupt DB fails closed.
    src_r = review_checking.freeze_checking_source(repo, data_root=data, subject=review_checking.SUBJECT_INDEX)
    s_area = Path(review_checking.prepare_seat_area(data, "t-staged-seat", "op-st", src_r))
    s_home = s_area.parent
    (s_area / "tracked.txt").write_text("staged v1\n", encoding="utf-8")
    _git(s_area, "add", "tracked.txt")
    (s_area / "tracked.txt").write_text("work v2\n", encoding="utf-8")
    assert wrs.verify_seat_ignored_before_release(data, "t-staged-seat", s_area, s_home, []) is True
    s_tag = hashlib.sha256(f"seat:{s_home.name}:{s_area}".encode("utf-8", "replace")).hexdigest()[:12]
    assert b"staged v1" in (tss.get_source_bytes(data, "t-staged-seat", f"workspace_residual/seat-verify-{s_tag}/staged.patch") or b"")

    sec_area = Path(review_checking.prepare_seat_area(data, "t-staged-sec", "op-ss", src_r))
    (sec_area / "tracked.txt").write_text(f"token={secret}\n", encoding="utf-8")
    _git(sec_area, "add", "tracked.txt")
    (sec_area / "tracked.txt").write_text("clean work\n", encoding="utf-8")
    assert wrs.verify_seat_ignored_before_release(data, "t-staged-sec", sec_area, sec_area.parent, []) is False
    assert wrs.prepare_review_seat_release(data, "t-staged-sec", sec_area, sec_area.parent) == {"ok": False, "reason": "installation_secret"}

    db_corrupt = tss.container_path_for_task(data, "t-seat-err")
    db_corrupt.parent.mkdir(parents=True, exist_ok=True)
    db_corrupt.write_bytes(b"not a sqlite db")
    err_area = Path(review_checking.prepare_seat_area(data, "t-seat-err", "op-se", src_r))
    (err_area / "tracked.txt").write_text("edited\n", encoding="utf-8")
    _git(err_area, "add", "tracked.txt")
    (err_area / "tracked.txt").write_text("work after add\n", encoding="utf-8")
    assert wrs.verify_seat_ignored_before_release(data, "t-seat-err", err_area, err_area.parent, []) is False
    monkeypatch.undo()
    assert wrs.prepare_review_seat_release(data, "t-seat-err", err_area, err_area.parent) == {"ok": False, "reason": wr.CAPTURE_UNPROVEN}

    # 3. assume-unchanged edit is still observed & captured; zero-write preview never calls tempfile.mkdtemp on benign repo.
    au_wt = tmp_path / "au_wt"
    _git(repo, "worktree", "add", "-b", "au-br", str(au_wt), base_sha)
    (au_wt / "tracked.txt").write_text("hidden edit\n", encoding="utf-8")
    _git(au_wt, "update-index", "--assume-unchanged", "tracked.txt")
    au_row = {"path": str(au_wt), "branch": "au-br", "base_sha": base_sha, "repo_dir": str(repo), "git_dir": str(repo), "task_id": "t-au"}
    assert wr.plain_copy_verdict(au_row, data, prepare=False)["reason"] == "auto_capture_ready"
    v_au = wr.plain_copy_verdict(au_row, data, prepare=True)
    assert v_au["remove"] is True and v_au["reason"] == "auto_captured_residual"
    assert b"hidden edit" in (tss.get_source_bytes(data, "t-au", v_au["capture"]["manifest"]) or b"") or b"hidden edit" in (
        tss.get_source_bytes(data, "t-au", f"{v_au['capture']['manifest'].rsplit('/', 1)[0]}/working.patch") or b""
    )

    wt_root = tmp_path / "wt_root"
    clean_wt = wt_root / "copies.noindex" / "clean_wt"
    clean_wt.parent.mkdir(parents=True, exist_ok=True)
    _git(repo, "worktree", "add", "-b", "clean-br", str(clean_wt), base_sha)
    (clean_wt / "tracked.txt").write_text("dirty preview\n", encoding="utf-8")
    seed_result(data, "t-clean", {"id": "t-clean", "task_id": "t-clean", "status": "completed"})
    clean_row = {"path": str(clean_wt), "branch": "clean-br", "base_sha": base_sha, "repo_dir": str(repo), "git_dir": str(repo), "task_id": "t-clean"}
    # Hostile .git/config and previews write zero persistent state into data or checkout and leave no control temp dirs.
    temp_root = Path(tempfile.gettempdir())
    before_ctrl = {p.name for p in temp_root.glob("obo-payload-capture-*")}
    assert wr.plain_copy_verdict(clean_row, data, prepare=False)["remove"] is True
    offer = wr.discard_offer(clean_row, data, lambda *_a: False, wt_root)
    assert offer["refusal"] == "" and any(p == "tracked.txt" for p, _sz in offer["unsaved"])
    assert not tss.container_path_for_task(data, "t-clean").exists()
    assert {p.name for p in temp_root.glob("obo-payload-capture-*")} == before_ctrl

    pwn_marker = tmp_path / "pwned.txt"
    hostile_wt = tmp_path / "hostile_cfg_wt"
    _git(repo, "worktree", "add", "-b", "hostile-cfg-br", str(hostile_wt), base_sha)
    (hostile_wt / "tracked.txt").write_text("hostile cfg edit\n", encoding="utf-8")
    hostile_gd = Path(str(_git(hostile_wt, "rev-parse", "--git-dir")).strip())
    if not hostile_gd.is_absolute():
        hostile_gd = hostile_wt / hostile_gd
    (hostile_gd / "config").write_text(
        f'[remote "origin"]\n\tpromisor = true\n\tuploadpack = touch {pwn_marker}\n#\r[core]\n\tfsmonitor = touch {pwn_marker}\n',
        encoding="utf-8",
    )
    hostile_row = {"path": str(hostile_wt), "branch": "hostile-cfg-br", "base_sha": base_sha, "repo_dir": str(repo), "git_dir": str(repo), "task_id": "t-clean"}
    assert wr.plain_copy_verdict(hostile_row, data, prepare=False)["reason"] == "auto_capture_ready"
    assert wr.discard_offer(hostile_row, data, lambda *_a: False, tmp_path)["refusal"] == ""
    assert not pwn_marker.exists()

    bad_commondir_wt = tmp_path / "bad_commondir"
    bad_commondir_wt.mkdir()
    (bad_commondir_wt / ".git").mkdir()
    (bad_commondir_wt / ".git" / "commondir").write_text(str(repo / ".git"), encoding="utf-8")
    assert wr.plain_copy_verdict({"path": str(bad_commondir_wt), "branch": "x", "base_sha": base_sha}, data, prepare=True)["residual_class"] == wr.CAPTURE_UNPROVEN

    # 4. Populated 160000 submodule holds checkout as nested_repository without touching submodule config.
    sub_repo = tmp_path / "sub_repo"
    sub_repo.mkdir()
    _git(sub_repo, "init", "-q")
    _git(sub_repo, "config", "user.email", "t@example.com")
    _git(sub_repo, "config", "user.name", "Test")
    (sub_repo / "s.txt").write_text("sub\n", encoding="utf-8")
    _git(sub_repo, "add", "s.txt")
    _git(sub_repo, "commit", "-q", "-m", "sub init")
    sub_sha = _git(sub_repo, "rev-parse", "HEAD").strip()

    sub_parent = tmp_path / "sub_parent"
    sub_parent.mkdir()
    _git(sub_parent, "init", "-q")
    _git(sub_parent, "config", "user.email", "t@example.com")
    _git(sub_parent, "config", "user.name", "Test")
    _git(sub_parent, "update-index", "--add", "--cacheinfo", f"160000,{sub_sha},vendor_sub")
    _git(sub_parent, "commit", "-q", "-m", "add gitlink")
    sp_base = _git(sub_parent, "rev-parse", "HEAD").strip()
    sp_wt = tmp_path / "sp_wt"
    _git(sub_parent, "worktree", "add", "-b", "sp-br", str(sp_wt), sp_base)
    (sp_wt / "vendor_sub").mkdir(exist_ok=True)
    (sp_wt / "vendor_sub" / "dirty.txt").write_text("sub dirty\n", encoding="utf-8")
    sp_row = {"path": str(sp_wt), "branch": "sp-br", "base_sha": sp_base, "repo_dir": str(sub_parent), "git_dir": str(sub_parent)}
    sp_verdict = wr.plain_copy_verdict(sp_row, data, prepare=True)
    assert sp_verdict["remove"] is False and sp_verdict["residual_class"] == "nested_repository"

    # 5. Sticky-thread Keep activated during _materialize preserves Turn 1 area instead of deleting it.
    seed_result(data, "t-race", {"id": "t-race", "task_id": "t-race", "status": "completed"})
    src1 = review_checking.freeze_checking_source(repo, data_root=data, subject=review_checking.SUBJECT_INDEX)
    (repo / "tracked.txt").write_text("v2 commit\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-q", "-m", "v2")
    src2 = review_checking.freeze_checking_source(repo, data_root=data, subject=review_checking.SUBJECT_INDEX)
    area1 = Path(review_checking.thread_seat_area(data, "t-race", "s1", src1, operation_id="op-r1"))
    (area1 / "reviewer_note.txt").write_text("preserve me\n", encoding="utf-8")

    real_materialize = review_checking._materialize
    tripped = []

    def _keep_during_materialize(staging, source):
        facts = real_materialize(staging, source)
        if not tripped:
            tripped.append(True)
            res = owner_keep.set_owner_keep(data, "t-race", keep=True, source={"basis": "test"})
            assert res["keep"] is True
        return facts

    monkeypatch.setattr(review_checking, "_materialize", _keep_during_materialize)
    area2 = Path(review_checking.thread_seat_area(data, "t-race", "s1", src2, operation_id="op-r2"))
    assert tripped == [True] and area2.is_dir()
    kept_area = review_checking.unindexed(review_checking.seat_dir(data, "t-race", "op-r1"), "area")
    assert kept_area.is_dir() and (kept_area / "reviewer_note.txt").read_text(encoding="utf-8") == "preserve me\n"


def test_submodule_gitlink_tamper_secret_cache_publish_race_and_keep_reuse(tmp_path, monkeypatch):
    import os as _os
    from ouroboros import owner_keep, review_checking, secret_masking, task_source_store as tss, workspace_residual_seat as wrs

    data = tmp_path / "data"
    data.mkdir()

    # 1. 160000 gitlink replaced by regular file and symlink holds checkout as nested_repository.
    sub_repo = tmp_path / "r9_sub_repo"
    sub_repo.mkdir()
    _git(sub_repo, "init", "-q")
    _git(sub_repo, "config", "user.email", "t@example.com")
    _git(sub_repo, "config", "user.name", "Test")
    (sub_repo / "s.txt").write_text("sub\n", encoding="utf-8")
    _git(sub_repo, "add", "s.txt")
    _git(sub_repo, "commit", "-q", "-m", "sub")
    sub_sha = _git(sub_repo, "rev-parse", "HEAD").strip()

    parent_repo = tmp_path / "r9_parent_repo"
    parent_repo.mkdir()
    _git(parent_repo, "init", "-q")
    _git(parent_repo, "config", "user.email", "t@example.com")
    _git(parent_repo, "config", "user.name", "Test")
    (parent_repo / "tracked.txt").write_text("base\n", encoding="utf-8")
    _git(parent_repo, "add", "tracked.txt")
    _git(parent_repo, "update-index", "--add", "--cacheinfo", f"160000,{sub_sha},vendor_sub")
    _git(parent_repo, "commit", "-q", "-m", "init with gitlink")
    base_sha = _git(parent_repo, "rev-parse", "HEAD").strip()

    wt_file = tmp_path / "wt_file"
    _git(parent_repo, "worktree", "add", "-b", "gl-file", str(wt_file), base_sha)
    if (wt_file / "vendor_sub").is_dir():
        (wt_file / "vendor_sub").rmdir()
    (wt_file / "vendor_sub").write_text("replaced gitlink with regular file\n", encoding="utf-8")
    seed_result(data, "t-gl-file", {"id": "t-gl-file", "task_id": "t-gl-file", "status": "completed"})
    gl_file_row = {"path": str(wt_file), "branch": "gl-file", "base_sha": base_sha, "repo_dir": str(parent_repo), "git_dir": str(parent_repo), "task_id": "t-gl-file"}
    assert wr.plain_copy_verdict(gl_file_row, data, prepare=False)["residual_class"] == "nested_repository"
    assert wr.plain_copy_verdict(gl_file_row, data, prepare=True)["residual_class"] == "nested_repository"
    assert wr.discard_offer(gl_file_row, data, lambda *_a: False, tmp_path)["refusal"] == "nested_repository"

    if hasattr(_os, "symlink"):
        wt_sym = tmp_path / "wt_sym"
        _git(parent_repo, "worktree", "add", "-b", "gl-sym", str(wt_sym), base_sha)
        if (wt_sym / "vendor_sub").is_dir():
            (wt_sym / "vendor_sub").rmdir()
        (wt_sym / "vendor_sub").symlink_to(tmp_path)
        gl_sym_row = {"path": str(wt_sym), "branch": "gl-sym", "base_sha": base_sha, "repo_dir": str(parent_repo), "git_dir": str(parent_repo), "task_id": "t-gl-file"}
        assert wr.plain_copy_verdict(gl_sym_row, data, prepare=True)["residual_class"] == "nested_repository"
        assert wr.discard_offer(gl_sym_row, data, lambda *_a: False, tmp_path)["refusal"] == "nested_repository"

    # 2. Staged deletion with live disk file (git rm --cached -> D ) is caught by safe_staged_diverging_paths & auto-captured.
    wt_del = tmp_path / "wt_rm_cached"
    _git(parent_repo, "worktree", "add", "-b", "rm-cached-br", str(wt_del), base_sha)
    _git(wt_del, "rm", "--cached", "-q", "tracked.txt")
    assert (wt_del / "tracked.txt").is_file()
    assert "tracked.txt" in wr.safe_staged_diverging_paths(wt_del)
    seed_result(data, "t-rm-cached", {"id": "t-rm-cached", "task_id": "t-rm-cached", "status": "completed"})
    v_rm = wr.plain_copy_verdict(
        {"path": str(wt_del), "branch": "rm-cached-br", "base_sha": base_sha, "repo_dir": str(parent_repo), "git_dir": str(parent_repo), "task_id": "t-rm-cached"},
        data, prepare=True,
    )
    assert v_rm["remove"] is True and v_rm["reason"] == "auto_captured_residual"
    tag_prefix = v_rm["capture"]["manifest"].rsplit("/", 1)[0]
    assert tss.get_source_bytes(data, "t-rm-cached", f"{tag_prefix}/staged.patch") is not None

    # 3. Installation secrets in untracked filename, symlink target, and cache path are refused.
    secret_tok = b"tok-secret-value-42"
    with monkeypatch.context() as mp:
        mp.setattr(secret_masking, "installation_secret_bytes", lambda: (secret_tok,))
        for label in ("fname", "symtarget", "cachepath"):
            wt_sec = tmp_path / f"wt_sec_{label}"
            _git(parent_repo, "worktree", "add", "-b", f"sec-{label}", str(wt_sec), base_sha)
            tid_s = f"t-sec-{label}"
            seed_result(data, tid_s, {"id": tid_s, "task_id": tid_s, "status": "completed"})
            caches_list: list[str] = []
            if label == "fname":
                (wt_sec / "file-tok-secret-value-42.txt").write_text("clean body\n", encoding="utf-8")
            elif label == "symtarget":
                if not hasattr(_os, "symlink"):
                    continue
                (wt_sec / "link.txt").symlink_to("../tok-secret-value-42")
            else:
                (wt_sec / ".gitignore").write_text(".cache/\n", encoding="utf-8")
                _git(wt_sec, "add", ".gitignore")
                _git(wt_sec, "commit", "-q", "-m", "ign")
                cdir = wt_sec / ".cache" / "tok-secret-value-42"
                cdir.mkdir(parents=True, exist_ok=True)
                (cdir / "x.bin").write_bytes(b"1")
                caches_list = [".cache/tok-secret-value-42"]
            w_s = wr.safe_checkout_work(wt_sec)
            with pytest.raises(wr.ResidualCaptureRefused) as exc_info:
                wr.capture_workspace_to_container(data, tid_s, wt_sec, w_s, caches_list, source_tag=f"s-{label}")
            assert exc_info.value.reason == "installation_secret"

        seat_sec = tmp_path / "seat_sec_area"
        seat_sec.mkdir()
        (seat_sec / ".cache" / "tok-secret-value-42").mkdir(parents=True)
        (seat_sec / ".cache" / "tok-secret-value-42" / "a.bin").write_bytes(b"1")
        seat_home = tmp_path / "seat_sec_home"
        seat_home.mkdir()
        (seat_home / "checking.json").write_text("{}", encoding="utf-8")
        assert wrs.verify_seat_ignored_before_release(data, "t-seat-sec", seat_sec, seat_home, [".cache/tok-secret-value-42"]) is False

    # 4. Workspace modified during SQLite publication triggers post-publish fingerprint mismatch (fails closed).
    wt_post = tmp_path / "wt_post_edit"
    _git(parent_repo, "worktree", "add", "-b", "post-edit-br", str(wt_post), base_sha)
    (wt_post / "tracked.txt").write_text("before publish\n", encoding="utf-8")
    seed_result(data, "t-post-edit", {"id": "t-post-edit", "task_id": "t-post-edit", "status": "completed"})
    real_put_bytes = wr._put_verified_bytes
    flipped = []

    def _mutate_during_publish(*a, **kw):
        real_put_bytes(*a, **kw)
        if not flipped:
            flipped.append(True)
            (wt_post / "tracked.txt").write_text("edited mid-sqlite-write!\n", encoding="utf-8")

    with monkeypatch.context() as mp:
        mp.setattr(wr, "_put_verified_bytes", _mutate_during_publish)
        v_post = wr.plain_copy_verdict(
            {"path": str(wt_post), "branch": "post-edit-br", "base_sha": base_sha, "repo_dir": str(parent_repo), "git_dir": str(parent_repo), "task_id": "t-post-edit"},
            data, prepare=True,
        )
    assert flipped == [True] and v_post["remove"] is False and v_post["reason"] == wr.CAPTURE_UNPROVEN

    # 5. Intermediate symlink component during confined staging is refused (never reads outside workspace).
    if hasattr(_os, "symlink"):
        wt_mid_sym = tmp_path / "wt_mid_sym"
        _git(parent_repo, "worktree", "add", "-b", "mid-sym", str(wt_mid_sym), base_sha)
        outside_dir = tmp_path / "outside_secret_dir"
        outside_dir.mkdir()
        (outside_dir / "leak.txt").write_text("do not stage\n", encoding="utf-8")
        (wt_mid_sym / "sub").symlink_to(outside_dir)
        w_sym = wr.safe_checkout_work(wt_mid_sym)
        w_sym["untracked"] = ["sub/leak.txt"]
        w_sym["_expected_untracked"] = ["sub/leak.txt"]
        with pytest.raises(wr.ResidualCaptureRefused) as exc_mid:
            wr.capture_workspace_to_container(data, "t-mid-sym", wt_mid_sym, w_sym, [], source_tag="s-mid")
        assert exc_mid.value.reason == wr.CAPTURE_UNPROVEN

    # 6. Non-thread _prepare_locked preserves Owner-Kept receipted area without calling _remove_checking_area.
    seed_result(data, "t-nonthread-keep", {"id": "t-nonthread-keep", "task_id": "t-nonthread-keep", "status": "completed"})
    src_nt = review_checking.freeze_checking_source(parent_repo, data_root=data, subject=review_checking.SUBJECT_INDEX)
    area_nt = Path(review_checking.prepare_seat_area(data, "t-nonthread-keep", "op-nt-1", src_nt))
    (area_nt / "seat_work.txt").write_text("keep seat work\n", encoding="utf-8")
    ev_dir = review_checking._capture_directory(
        review_checking.seat_dir(data, "t-nonthread-keep", "op-nt-1"),
        json.loads((review_checking.seat_dir(data, "t-nonthread-keep", "op-nt-1") / "checking.json").read_text(encoding="utf-8")),
    )
    ev_dir.mkdir(parents=True, exist_ok=True)
    (ev_dir / "summary.json").write_text(json.dumps({"status": "retained"}), encoding="utf-8")
    assert owner_keep.set_owner_keep(data, "t-nonthread-keep", keep=True, source={"basis": "test"})["keep"] is True
    with monkeypatch.context() as mp:
        mp.setattr(review_checking, "_remove_checking_area", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not delete kept area")))
        reused_nt = Path(review_checking.prepare_seat_area(data, "t-nonthread-keep", "op-nt-1", src_nt))
    assert reused_nt == area_nt and (reused_nt / "seat_work.txt").read_text(encoding="utf-8") == "keep seat work\n"


def test_filename_sanitization_discard_offer_capture_id_and_work_domain(tmp_path, monkeypatch):
    import hashlib
    import shutil
    from ouroboros import owner_keep, task_source_store as tss, work_domain, workspace_residual as wr, workspace_residual_git as wrg, workspace_residual_seat as wrs

    data = tmp_path / "data"
    data.mkdir()
    parent_repo = tmp_path / "parent_repo"
    parent_repo.mkdir()
    _git(parent_repo, "init")
    _git(parent_repo, "config", "user.email", "t@example.com")
    _git(parent_repo, "config", "user.name", "Tester")
    (parent_repo / "tracked.txt").write_text("base\n", encoding="utf-8")
    _git(parent_repo, "add", "tracked.txt")
    _git(parent_repo, "commit", "-m", "base")
    base_sha = _git(parent_repo, "rev-parse", "HEAD").strip()

    # 1. Windows trailing dot/space filename sanitization avoids illegal leaf names.
    wt_f1 = tmp_path / "wt_f1_dots"
    _git(parent_repo, "worktree", "add", "-b", "f1-dots-br", str(wt_f1), base_sha)
    (wt_f1 / "trail.").write_bytes(b"trailing-dot-bytes")
    (wt_f1 / "....").write_bytes(b"all-dots-bytes")
    w_f1 = wr.safe_checkout_work(wt_f1)
    cap_f1 = wr.capture_workspace_to_container(data, "t-blob-trail", wt_f1, w_f1, [], source_tag="f1-copy", commit_base=base_sha)
    man_f1 = json.loads(tss.get_source_bytes(data, "t-blob-trail", cap_f1["manifest"]).decode("utf-8"))
    b_trail = man_f1["files"]["trail."]["blob"]
    b_dots = man_f1["files"]["...."]["blob"]
    assert not b_trail.endswith(".") and not b_trail.endswith(" ")
    assert b_dots.endswith("-blob")
    assert tss.get_source_bytes(data, "t-blob-trail", b_trail) == b"trailing-dot-bytes"
    assert tss.get_source_bytes(data, "t-blob-trail", b_dots) == b"all-dots-bytes"

    # 2. discard_offer on body_candidate forwards raw=work to body_candidate.unique_work.
    wt_bc = tmp_path / "wt_bc_raw"
    _git(parent_repo, "worktree", "add", "-b", "bc-raw-br", str(wt_bc), base_sha)
    (wt_bc / ".gitignore").write_text("*.ign\n", encoding="utf-8")
    (wt_bc / "extra.txt").write_text("bc work\n", encoding="utf-8")
    (wt_bc / "held.ign").write_text("ignored work\n", encoding="utf-8")
    bc_row = {
        "kind": sw._KIND_BODY_CANDIDATE,
        "path": str(wt_bc),
        "branch": "bc-raw-br",
        "base_sha": base_sha,
        "repo_dir": str(parent_repo),
        "git_dir": str(parent_repo),
        "task_id": "t-bc-raw",
    }
    seed_result(data, "t-bc-raw", {"id": "t-bc-raw", "task_id": "t-bc-raw", "status": "completed"})
    seen_raw: list[dict] = []
    real_unique_work = body_candidate.unique_work

    def _spy_unique_work(row, *, raw=None):
        seen_raw.append(raw)
        return real_unique_work(row, raw=raw)

    with monkeypatch.context() as mp:
        mp.setattr(body_candidate, "unique_work", _spy_unique_work)
        offer = wr.discard_offer(bc_row, data, lambda _tid: False, tmp_path)
    assert offer["refusal"] == "" and len(seen_raw) == 1 and isinstance(seen_raw[0], dict) and "extra.txt" in (seen_raw[0].get("untracked") or [])
    assert offer["keep_branch"] is True

    # 3. Keep-cleared receipted seat retry refuses deletion if non-cache ignored work remains;
    #    materializing=True remakes area even with Keep; non-materializing receipted copy under busy raises CheckingAreaUnavailable.
    seed_result(data, "t-seat-keep-retry", {"id": "t-seat-keep-retry", "task_id": "t-seat-keep-retry", "status": "completed"})
    src_s2 = review_checking.freeze_checking_source(parent_repo, data_root=data, subject=review_checking.SUBJECT_INDEX)
    area_s2 = Path(review_checking.prepare_seat_area(data, "t-seat-keep-retry", "op-s2", src_s2))
    (area_s2 / "unproven.ign").write_bytes(b"keep-me\n")
    home_s2 = review_checking.seat_dir(data, "t-seat-keep-retry", "op-s2")
    marker_s2 = home_s2 / "checking.json"
    ev_s2 = review_checking._capture_directory(home_s2, json.loads(marker_s2.read_text(encoding="utf-8")))
    ev_s2.mkdir(parents=True, exist_ok=True)
    (ev_s2 / "summary.json").write_text(json.dumps({"status": "retained", "ignored_not_retained": ["unproven.ign"]}), encoding="utf-8")
    assert owner_keep.set_owner_keep(data, "t-seat-keep-retry", keep=False, source={"basis": "test"})["keep"] is False
    with monkeypatch.context() as mp:
        mp.setattr(review_checking, "_remove_checking_area", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not delete unverified seat area")))
        reused_s2 = Path(review_checking.prepare_seat_area(data, "t-seat-keep-retry", "op-s2", src_s2))
    assert reused_s2 == area_s2 and (area_s2 / "unproven.ign").read_bytes() == b"keep-me\n"
    # Materializing marker remakes area cleanly even when owner_keep is True.
    m_doc = json.loads(marker_s2.read_text(encoding="utf-8"))
    (area_s2 / "half_materialized.txt").write_bytes(b"incomplete")
    assert owner_keep.set_owner_keep(data, "t-seat-keep-retry", keep=True, source={"basis": "test"})["keep"] is True
    marker_s2.write_text(json.dumps({**m_doc, "materializing": True}), encoding="utf-8")
    remade_s2 = Path(review_checking.prepare_seat_area(data, "t-seat-keep-retry", "op-s2", src_s2))
    assert remade_s2 == area_s2 and not (remade_s2 / "half_materialized.txt").exists()
    # Non-materializing receipted copy under busy raises CheckingAreaUnavailable.
    import threading
    assert owner_keep.set_owner_keep(data, "t-seat-keep-retry", keep=False, source={"basis": "test"})["keep"] is False
    m_doc2 = json.loads(marker_s2.read_text(encoding="utf-8"))
    ev_cur = review_checking._capture_directory(home_s2, m_doc2)
    ev_cur.mkdir(parents=True, exist_ok=True)
    (ev_cur / "summary.json").write_text(json.dumps({"status": "retained", "ignored_not_retained": []}), encoding="utf-8")
    locked_ev, release_ev = threading.Event(), threading.Event()

    def _hold_custody_lock() -> None:
        with task_custody.task_custody_lock(data, "t-seat-keep-retry"):
            locked_ev.set()
            release_ev.wait(timeout=5.0)

    holder = threading.Thread(target=_hold_custody_lock, daemon=True)
    holder.start()
    try:
        assert locked_ev.wait(timeout=2.0)
        with pytest.raises(review_checking.CheckingAreaUnavailable, match="busy"):
            review_checking.prepare_seat_area(data, "t-seat-keep-retry", "op-s2", src_s2)
    finally:
        release_ev.set()
        holder.join(timeout=2.0)

    # 4. Transient disappearance during staging fails closed; secret omission preserves fp_token hash.
    wt_race = tmp_path / "wt_race"
    _git(parent_repo, "worktree", "add", "-b", "race-br", str(wt_race), base_sha)
    (wt_race / "flaky.txt").write_bytes(b"flaky-content")
    w_race = wr.safe_checkout_work(wt_race)
    with monkeypatch.context() as mp:
        mp.setattr(wr, "inspect_and_stage_workspace_path", lambda *_a, **_k: {"type": "missing", "fp_token": b"M"})
        with pytest.raises(ValueError, match="workspace modified during auto-capture"):
            wr.capture_workspace_to_container(data, "t-race-mod", wt_race, w_race, [], source_tag="race-tag")
    assert not tss.container_path_for_task(data, "t-race-mod").exists()

    stage_tmp = tmp_path / "secret_stage.bin"
    (wt_race / "sec.txt").write_bytes(b"prefix-tok-secret-val-suffix")
    sec_info = wrg.inspect_and_stage_workspace_path(wt_race, "sec.txt", stage_tmp, [b"tok-secret-val"])
    assert sec_info["type"] == "omitted_installation_secret"
    assert not stage_tmp.exists()
    expected_sha = hashlib.sha256(b"prefix-tok-secret-val-suffix").hexdigest()
    assert sec_info["fp_token"].decode("ascii").endswith(f":{expected_sha}")

    # 5. Seat capture_id yields distinct source tags per generation and screens secret capture_id.
    wt_seat = tmp_path / "wt_seat_cap"
    _git(parent_repo, "worktree", "add", "-b", "seat-cap-br", str(wt_seat), base_sha)
    (wt_seat / "review.txt").write_text("rev1\n", encoding="utf-8")
    seat_tip = _git(wt_seat, "rev-parse", "HEAD")
    seat_h = tmp_path / "seat_cap_home"
    seat_h.mkdir()
    (seat_h / "checking.json").write_text(json.dumps({"capture_id": "11111111111111111111111111111111", "source": {"kind": "git_tree", "parent": base_sha, "tree": seat_tip}}), encoding="utf-8")
    res1 = wrs.prepare_review_seat_release(data, "t-seat-capid", wt_seat, seat_h)
    (wt_seat / "review.txt").write_text("rev2\n", encoding="utf-8")
    (seat_h / "checking.json").write_text(json.dumps({"capture_id": "22222222222222222222222222222222", "source": {"kind": "git_tree", "parent": base_sha, "tree": seat_tip}}), encoding="utf-8")
    res2 = wrs.prepare_review_seat_release(data, "t-seat-capid", wt_seat, seat_h)
    assert res1["ok"] is True and res2["ok"] is True
    assert res1["receipt"]["residual_capture"]["manifest"] != res2["receipt"]["residual_capture"]["manifest"]

    from ouroboros import secret_masking
    with monkeypatch.context() as mp:
        mp.setattr(secret_masking, "installation_secret_bytes", lambda: [b"tok-cap-secret"])
        (seat_h / "checking.json").write_text(json.dumps({"capture_id": "tok-cap-secret"}), encoding="utf-8")
        assert wrs.verify_seat_ignored_before_release(data, "t-seat-capid", wt_seat, seat_h, []) is False

    # 6. Managed work_domain routes control ops through work_domain; symlinks never classify as caches.
    ctrl_dir = tmp_path / "wd_control_parent"
    wd_events: list[str] = []
    with monkeypatch.context() as mp:
        def _wd_private(beside, prefix):
            wd_events.append(f"private_dir:{Path(beside).name}")
            d = ctrl_dir / f"{prefix}1"
            d.mkdir(parents=True, exist_ok=True)
            return d

        def _wd_mkdirs(p, *, mode=None):
            wd_events.append(f"make_dirs:{Path(p).name}")
            Path(p).mkdir(parents=True, exist_ok=True)

        def _wd_write(p, data, *, append=False, mode=None):
            wd_events.append(f"write_file:{Path(p).name}")
            Path(p).write_bytes(data if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8"))

        def _wd_discard(p):
            wd_events.append(f"discard:{Path(p).name}")
            shutil.rmtree(p, ignore_errors=True)

        mp.setattr(work_domain, "is_work", lambda p: Path(p) == wt_f1)
        mp.setattr(work_domain, "settle", lambda p, **_k: (wd_events.append(f"settle:{Path(p).name}"), Path(p))[1])
        mp.setattr(work_domain, "private_dir", _wd_private)
        mp.setattr(work_domain, "make_dirs", _wd_mkdirs)
        mp.setattr(work_domain, "write_file", _wd_write)
        mp.setattr(work_domain, "discard", _wd_discard)
        mp.setattr(work_domain, "container_path", lambda p: (wd_events.append(f"container:{Path(p).name}"), str(p))[1])
        with wrg.host_git_capture_env(wt_f1) as (wd_env, _layout):
            assert Path(wd_env["GIT_DIR"]).is_relative_to(ctrl_dir)
    assert any(ev.startswith("private_dir:") for ev in wd_events)
    assert any(ev.startswith("write_file:alternates") for ev in wd_events)
    assert any(ev.startswith("write_file:HEAD") for ev in wd_events)
    assert any(ev.startswith("discard:") for ev in wd_events)
    assert any(ev.startswith("settle:") for ev in wd_events)

    if hasattr(os, "symlink"):
        wt_sym_c = tmp_path / "wt_sym_cache"
        wt_sym_c.mkdir()
        real_outside = tmp_path / "real_outside_venv"
        (real_outside / "lib").mkdir(parents=True)
        (real_outside / "pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
        (wt_sym_c / ".venv").symlink_to(real_outside)
        assert wr.is_rebuildable_cache_path(wt_sym_c, ".venv/lib/foo.py") is False
        real_venv = wt_sym_c / "venv"
        (real_venv / "bin").mkdir(parents=True)
        (real_venv / "pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
        (real_venv / "bin" / "python").symlink_to("/usr/bin/python3")
        assert wr.is_rebuildable_cache_path(wt_sym_c, "venv/bin/python") is True


def test_remote_ignored_post_receipt_tamper_work_domain_batch_and_posix_bytes(tmp_path: Path, monkeypatch):
    import hashlib
    import shutil
    from ouroboros import delegate_named_evidence, owner_keep, remote_workspace, work_domain, workspace_residual as wr, workspace_residual_seat as wrs
    from ouroboros.task_custody import PublicationClosed
    from ouroboros.utils import atomic_write_json

    data = tmp_path / "data"
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "tracked.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-q", "-m", "base")
    base_sha = _git(repo, "rev-parse", "HEAD").strip()

    # 1. Remote seat with remote-only .venv/ fails verify, stamps kept_reason=capture_unproven (even with keep=True),
    #    retains area & seat_capture_owed; remote-only .cache/ verifies and releases cleanly.
    r_home = review_checking.seat_dir(data, "t-rem-venv", "op-rem-venv")
    r_area = r_home / "area"
    r_area.mkdir(parents=True)
    atomic_write_json(r_home / "checking.json", {"remote": True, "task_id": "t-rem-venv", "operation_id": "op-rem-venv", "source": {"kind": "workspace"}})
    assert wrs.verify_seat_ignored_before_release(data, "t-rem-venv", r_area, r_home, [".venv/lib/x.py"]) is False
    assert wrs.verify_seat_ignored_before_release(data, "t-rem-venv", r_area, r_home, [".cache/pip/wheel.whl"]) is True

    src_ws = {"kind": "workspace", "root": str(repo)}
    for tid, op_id, keep_flag in (("t-rem-cap-no-keep", "op-rk0", False), ("t-rem-cap-keep", "op-rk1", True)):
        seed_result(data, tid, {"id": tid, "task_id": tid, "status": "completed"})
        area_p = Path(review_checking.prepare_seat_area(data, tid, op_id, src_ws, remote=True))
        if keep_flag:
            assert owner_keep.set_owner_keep(data, tid, keep=True, source={"basis": "test"})["keep"] is True
        with monkeypatch.context() as mp:
            mp.setattr(remote_workspace, "mirror_seat_result", lambda *_a, **_k: {"ignored_not_retained": [".venv/lib/site.py"]})
            with review_checking._seat_locked(area_p.parent):
                res = review_checking._capture_locked(data, tid, op_id, release=True)
        assert res.get("kept_reason") == "capture_unproven"
        assert area_p.is_dir()
        assert json.loads((Path(res["evidence_dir"]) / "summary.json").read_text(encoding="utf-8")).get("kept_reason") == "capture_unproven"
        assert rcp.seat_capture_owed(data, SimpleNamespace(execution_root=str(area_p))) is True

    # 2. Receipted git_tree seat rejects post-receipt edits (ordinary untracked, tracked edit, fake .venv, new/tampered .review-evidence).
    src_gt = review_checking.freeze_checking_source(repo, data_root=data, subject=review_checking.SUBJECT_INDEX)
    gt_area = Path(review_checking.prepare_seat_area(data, "t-gt-tamper", "op-gt", src_gt))
    gt_home = gt_area.parent
    (gt_area / "tracked.txt").write_text("v1\n", encoding="utf-8")
    ev_in = gt_area / ".review-evidence"
    ev_in.mkdir(parents=True)
    (ev_in / "report.txt").write_text("report-abcd\n", encoding="utf-8")
    with review_checking._seat_locked(gt_home):
        gt_receipt = review_checking._capture_locked(data, "t-gt-tamper", "op-gt", release=False)
    assert wrs.verify_seat_ignored_before_release(data, "t-gt-tamper", gt_area, gt_home, [], receipt=gt_receipt) is True

    (gt_area / "post_untracked.txt").write_text("new\n", encoding="utf-8")
    assert wrs.verify_seat_ignored_before_release(data, "t-gt-tamper", gt_area, gt_home, [], receipt=gt_receipt) is False
    (gt_area / "post_untracked.txt").unlink()

    (gt_area / "tracked.txt").write_text("v2\n", encoding="utf-8")
    assert wrs.verify_seat_ignored_before_release(data, "t-gt-tamper", gt_area, gt_home, [], receipt=gt_receipt) is False
    (gt_area / "tracked.txt").write_text("v1\n", encoding="utf-8")

    (gt_area / ".venv").mkdir()
    (gt_area / ".venv" / "notes.txt").write_text("not a real venv\n", encoding="utf-8")
    assert wrs.verify_seat_ignored_before_release(data, "t-gt-tamper", gt_area, gt_home, [], receipt=gt_receipt) is False
    shutil.rmtree(gt_area / ".venv")

    (ev_in / "extra.log").write_text("post-receipt\n", encoding="utf-8")
    assert wrs.verify_seat_ignored_before_release(data, "t-gt-tamper", gt_area, gt_home, [], receipt=gt_receipt) is False
    (ev_in / "extra.log").unlink()

    (ev_in / "report.txt").write_text("report-WXYZ\n", encoding="utf-8")
    assert wrs.verify_seat_ignored_before_release(data, "t-gt-tamper", gt_area, gt_home, [], receipt=gt_receipt) is False
    (ev_in / "report.txt").write_text("report-abcd\n", encoding="utf-8")
    assert wrs.verify_seat_ignored_before_release(data, "t-gt-tamper", gt_area, gt_home, [], receipt=gt_receipt) is True

    # 3. Receipted directory seat rejects post-receipt file addition and same-size/same-mtime rewrite.
    dir_src_root = tmp_path / "dir_subject"
    dir_src_root.mkdir()
    (dir_src_root / "item.txt").write_text("orig\n", encoding="utf-8")
    src_dir = {"kind": "directory", "root": str(dir_src_root), "view": str(dir_src_root)}
    d_area = Path(review_checking.prepare_seat_area(data, "t-dir-tamper", "op-dir", src_dir))
    d_home = d_area.parent
    (d_area / "item.txt").write_text("abcd\n", encoding="utf-8")
    with review_checking._seat_locked(d_home):
        d_receipt = review_checking._capture_locked(data, "t-dir-tamper", "op-dir", release=False)
    assert wrs.verify_seat_ignored_before_release(data, "t-dir-tamper", d_area, d_home, [], receipt=d_receipt) is True

    (d_area / "added_after.txt").write_text("extra\n", encoding="utf-8")
    assert wrs.verify_seat_ignored_before_release(data, "t-dir-tamper", d_area, d_home, [], receipt=d_receipt) is False
    (d_area / "added_after.txt").unlink()

    target_item = d_area / "item.txt"
    st_before = target_item.stat()
    target_item.write_text("WXYZ\n", encoding="utf-8")
    os.utime(target_item, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))
    assert wrs.verify_seat_ignored_before_release(data, "t-dir-tamper", d_area, d_home, [], receipt=d_receipt) is False
    target_item.write_text("abcd\n", encoding="utf-8")
    assert wrs.verify_seat_ignored_before_release(data, "t-dir-tamper", d_area, d_home, [], receipt=d_receipt) is True

    # 4. scan_git_objects_batch routes through work_domain.run without calling subprocess.Popen on managed work roots.
    wd_repo = tmp_path / "wd_batch_repo"
    _init_repo(wd_repo)
    (wd_repo / "sec.txt").write_text("needle-batch-secret-99\n", encoding="utf-8")
    _git(wd_repo, "add", "sec.txt")
    _git(wd_repo, "commit", "-q", "-m", "secret blob")
    sec_oid = _git(wd_repo, "rev-parse", "HEAD:sec.txt").strip()
    wd_runs: list[list[str]] = []
    in_wd = [False]
    real_popen = subprocess.Popen

    def _fake_wd_run(cmd, **kw):
        wd_runs.append(list(cmd))
        in_wd[0] = True
        try:
            return subprocess.run(cmd, **kw)
        finally:
            in_wd[0] = False

    def _checked_popen(*a, **kw):
        if not in_wd[0]:
            raise AssertionError("must not call Popen outside work_domain.run")
        return real_popen(*a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(work_domain, "is_work", lambda p: Path(p) == wd_repo)
        mp.setattr(work_domain, "run", _fake_wd_run)
        mp.setattr(subprocess, "Popen", _checked_popen)
        hits = delegate_named_evidence.scan_git_objects_batch(wd_repo, [sec_oid], os.environ, [b"needle-batch-secret-99"])
    assert sec_oid.encode("ascii") in hits and len(wd_runs) == 1

    # 5. try_adopt_unadopted_drive propagates deadline-bounded stop and maps expired deadline or PublicationClosed to deferred.
    child_drv = data / "task_drives" / "child-adopt"
    child_drv.mkdir(parents=True, exist_ok=True)
    with monkeypatch.context() as mp:
        mp.setattr(headless, "adopt_child_drive", lambda *_a, **_k: (_ for _ in ()).throw(PublicationClosed("closed")))
        assert wr.try_adopt_unadopted_drive(data, child_drv, "t-ad-pub") == "deferred"

        called = []
        mp.setattr(headless, "adopt_child_drive", lambda *_a, **_k: called.append(True))
        assert wr.try_adopt_unadopted_drive(data, child_drv, "t-ad-exp", budget={"attempts": 0, "limit": 3, "deadline": time.monotonic() - 1.0}) == "deferred"
        assert called == []

        seen_stops: list[bool] = []
        stop_flag = [False]

        def _adopt_checks_stop(_c, _d, _t, *, stop=None, timeout_sec=None):
            seen_stops.append(stop())
            stop_flag[0] = True
            seen_stops.append(stop())

        mp.setattr(headless, "adopt_child_drive", _adopt_checks_stop)
        assert wr.try_adopt_unadopted_drive(data, child_drv, "t-ad-stop2", stop=lambda: stop_flag[0]) == "deferred"
        assert seen_stops == [False, True]

    # 6. Non-UTF-8 POSIX byte filename hashes via os.fsencode(rel) and serializes losslessly via utils.json_dumps_utf8.
    from ouroboros import utils
    wt_raw = tmp_path / "wt_posix_bytes"
    _git(repo, "worktree", "add", "-b", "posix-bytes-br", str(wt_raw), base_sha)
    raw_rel_bytes = b"bad\xffname.txt"
    raw_rel_str = os.fsdecode(raw_rel_bytes)
    assert os.fsencode(raw_rel_str) == raw_rel_bytes
    encoded = utils.json_dumps_utf8({"path": raw_rel_str})
    assert json.loads(encoded)["path"] == raw_rel_str
    w_raw = wr.safe_checkout_work(wt_raw)
    w_raw["untracked"] = [raw_rel_str]
    try:
        (os.fsencode(wt_raw) + b"/" + raw_rel_bytes)
        with open(os.fsencode(wt_raw) + b"/" + raw_rel_bytes, "wb") as fh:
            fh.write(b"raw-byte-payload")
        cap_raw = wr.capture_workspace_to_container(data, "t-posix-bytes", wt_raw, w_raw, [], source_tag="pb-real")
    except OSError:
        # macOS APFS rejects invalid UTF-8 names on disk; exercise container + manifest serialization directly.
        raw_sha = hashlib.sha256(b"raw-byte-payload").hexdigest()
        raw_tok = f"F:{0o644}:16:{raw_sha}".encode("ascii")
        stage_tmp = tmp_path / "posix_stage.bin"
        stage_tmp.write_bytes(b"raw-byte-payload")
        w_raw["_expected_untracked"] = [raw_rel_str]
        with monkeypatch.context() as mp:
            mp.setattr(wr, "safe_checkout_work", lambda *_a, **_k: dict(w_raw))
            mp.setattr(wr, "inspect_and_stage_workspace_path", lambda *_a, **_k: {
                "type": "file", "mode": 0o644, "stage_file": stage_tmp, "sha256": raw_sha, "size": 16, "fp_token": raw_tok,
            })
            mp.setattr(wr, "update_digest_for_workspace_path", lambda _p, r, d: (d.update(os.fsencode(r) + b"\0"), d.update(raw_tok)))
            cap_raw = wr.capture_workspace_to_container(data, "t-posix-bytes", wt_raw, w_raw, [], source_tag="pb-sym")
    manifest_bytes = tss.get_source_bytes(data, "t-posix-bytes", cap_raw["manifest"])
    assert manifest_bytes is not None and json.loads(manifest_bytes.decode("utf-8"))["files"][raw_rel_str]["sha256"] == hashlib.sha256(b"raw-byte-payload").hexdigest()


def test_secret_gap_replacement_refused_and_enospc_adopt_deferred(tmp_path, monkeypatch):
    import errno
    from ouroboros import secret_masking
    from ouroboros.delegate_named_evidence import INSTALLATION_SETTINGS_GAP
    from ouroboros.delegate_start_instructions import EVIDENCE_DIRNAME

    # 1. Replaced INSTALLATION_SETTINGS_GAP file fails receipt verification (named evidence & directory seat).
    area = tmp_path / "seat-area"
    ev_dir = area / EVIDENCE_DIRNAME
    ev_dir.mkdir(parents=True)
    secret_bytes = b"token=sk-test-secret-value-12345\n"
    secret_file = ev_dir / "leak.txt"
    secret_file.write_bytes(secret_bytes)
    gap_receipt = {
        "evidence_dir": "",
        "named_evidence": [],
        "entries": {},
        "gaps": [{"path": f"{EVIDENCE_DIRNAME}/leak.txt", "reason": INSTALLATION_SETTINGS_GAP, "size": len(secret_bytes)}],
    }
    view_dir = tmp_path / "seat-view"
    view_dir.mkdir()
    dir_gap = {
        "evidence_dir": "",
        "entries": {"cfg.txt": {"after": None}},
        "gaps": [{"path": "cfg.txt", "reason": INSTALLATION_SETTINGS_GAP, "size": len(secret_bytes)}],
    }
    cfg_file = area / "cfg.txt"
    cfg_file.write_bytes(secret_bytes)
    with monkeypatch.context() as mp:
        mp.setattr(secret_masking, "installation_secret_bytes", lambda: (b"sk-test-secret-value-12345",))
        assert wrs._verify_named_evidence_matches_receipt(area, gap_receipt) is True
        assert wrs._verify_directory_seat_matches_receipt(area, {"view": str(view_dir)}, dir_gap) is True
        # Same-size non-secret replacement must fail both verifiers.
        secret_file.write_bytes(b"public-harmless-report-content!!\n")
        cfg_file.write_bytes(b"public-harmless-report-content!!\n")
        assert len(secret_file.read_bytes()) == len(secret_bytes)
        assert wrs._verify_named_evidence_matches_receipt(area, gap_receipt) is False
        assert wrs._verify_directory_seat_matches_receipt(area, {"view": str(view_dir)}, dir_gap) is False

    # 2. ENOSPC during child adoption returns "deferred" (even wrapped in LateResultRetentionFailed) so custody retries.
    canon = tmp_path / "canon"
    canon.mkdir()
    drv = canon / "task_drives" / "child-enospc"
    drv.mkdir(parents=True)
    with monkeypatch.context() as mp:
        mp.setattr(headless, "adopt_child_drive", lambda *_a, **_k: (_ for _ in ()).throw(OSError(errno.ENOSPC, "no space")))
        assert wr.try_adopt_unadopted_drive(canon, drv, "t-enospc") == "deferred"

        def _wrapped_enospc(*_a, **_k):
            try:
                raise OSError(errno.ENOSPC, "no space")
            except OSError as exc:
                raise headless.LateResultRetentionFailed(exc) from exc

        mp.setattr(headless, "adopt_child_drive", _wrapped_enospc)
        assert wr.try_adopt_unadopted_drive(canon, drv, "t-enospc-wrap") == "deferred"
    rested: dict = {"t-enospc": {"layout": "td", "reason": "stale", "basis": "b0"}}
    task_custody.record_rest(rested, "td", canon, "t-enospc", canon / "task_drives" / "child-enospc", drv,
                             {"status": "retained", "reason": "custody_error:no_space"})
    assert "t-enospc" not in rested
