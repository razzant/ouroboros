"""Checkout facts belong to the addressed pair. Workers check the published baseline after HEAD moves."""
from __future__ import annotations

import json
import queue as stdqueue
import subprocess
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from ouroboros import body_adoption, startup_migrations, utils
from ouroboros.utils import append_jsonl
from supervisor import git_ops, git_ops_reset, state, workers
from tests.body_candidate_support import bind_boot_checkout, bind_git_checkout

FACTS = ("state/state.json", "state/state.last_good.json", "state/git_bootstrap.json", "state/migrations.json")
SMOKE = "import ouroboros, ouroboros.agent; print('import_ok')"


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "commit.gpgsign=false", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo, text):
    (repo / "value.txt").write_text(text + "\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", text)
    return _git(repo, "rev-parse", "HEAD")


def _repo(path, label):
    """Commits carrying ``label`` in their content: two installations never share a SHA by committing the same
    tree in the same second."""
    path.mkdir(parents=True)
    _git(path, "-c", "init.defaultBranch=ouroboros", "init", "-q")
    _git(path, "config", "user.email", "fixture@example.invalid")
    _git(path, "config", "user.name", "Fixture")
    return _commit(path, f"{label} old"), _commit(path, f"{label} head")


def _facts(root):
    return {rel: (root / rel).read_bytes() if (root / rel).exists() else None for rel in FACTS}


def _changed(root, before):
    """Which of a root's four facts are no longer byte-identical to ``before``."""
    return sorted(rel for rel, raw in _facts(root).items() if raw != before[rel])


def _state_of(root, name="state.json"):
    return json.loads((root / "state" / name).read_text(encoding="utf-8"))


def _rows(root, kind):
    path = root / "logs" / "supervisor.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    return [row for row in rows if row.get("type") == kind]


def _smoke_passes(monkeypatch):
    run = subprocess.run

    def measured(cmd, *args, **kwargs):
        if list(cmd[1:3]) == ["-c", SMOKE]:
            return subprocess.CompletedProcess(cmd, 0, "import_ok\n", "")
        return run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", measured)
    monkeypatch.setattr(git_ops_reset, "_SMOKED", {})  # this process's smoke record stays the test's


@pytest.fixture
def world(tmp_path, monkeypatch):
    for name in ("OUROBOROS_MANAGED_BY_LAUNCHER", "OUROBOROS_MANAGED_REPO_DIR", "OUROBOROS_DISABLE_MANAGED_UPDATES",
                 "OUROBOROS_EXTERNAL_HOST_UPDATE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(git_ops, "BRANCH_DEV", "ouroboros")
    a_repo, b_repo = tmp_path / "checkouts" / "a", tmp_path / "elsewhere" / "b-checkout"
    a_data, b_data = tmp_path / "drives" / "a-data", tmp_path / "volume" / "b-data"  # one profile, no shared parent
    (a_old, a_head), (b_old, b_head) = _repo(a_repo, "A"), _repo(b_repo, "B")
    assert len({a_old, a_head, b_old, b_head}) == 4, "the two installations' commits must differ"
    for data, repo, old, owner in ((b_data, b_repo, b_old, 8), (a_data, a_repo, a_old, 7)):
        monkeypatch.setattr(state, "DRIVE_ROOT", data)
        monkeypatch.setattr(state, "STATE_PATH", data / "state" / "state.json")
        monkeypatch.setattr(state, "STATE_LAST_GOOD_PATH", data / "state" / "state.last_good.json")
        monkeypatch.setattr(state, "STATE_LOCK_PATH", data / "locks" / "state.lock")
        state.save_state({"owner_chat_id": owner, "current_branch": "ouroboros", "current_sha": old})  # published
        (data / "state" / "git_bootstrap.json").write_text(json.dumps(
            {"schema_version": 1, "repo": str(repo.resolve()), "head": old, "branch": "ouroboros",
             "dependencies": "fixture"}), encoding="utf-8")
        startup_migrations.stamp(data, observed_state_sha=old)
    bind_boot_checkout(monkeypatch, a_repo, a_data)
    monkeypatch.setattr(workers, "REPO_DIR", a_repo)
    monkeypatch.setattr(workers, "DRIVE_ROOT", a_data)
    return SimpleNamespace(a_repo=a_repo, a_data=a_data, a_old=a_old, a_head=a_head,
                           b_repo=b_repo, b_data=b_data, b_old=b_old, b_head=b_head)


def test_another_whole_pair_publishes_into_its_own_root_and_a_stays(world, monkeypatch):
    """Repository and data both B's while the state module still serves A: every fact lands in B."""
    before = _facts(world.a_data)
    bind_git_checkout(monkeypatch, world.b_repo, world.b_data)
    _git(world.b_repo, "checkout", "-q", "--detach", world.b_old)

    assert git_ops.checkout_and_reset("ouroboros", reason="ui_update_apply", unsynced_policy="ignore") == (True, "ok")
    assert _changed(world.a_data, before) == []
    assert (_state_of(world.b_data)["current_sha"], _state_of(world.b_data, "state.last_good.json")["current_sha"]) == (
        world.b_head, world.b_head)
    assert startup_migrations.watermarks(world.b_data)["observed_state_sha"] == world.b_head
    assert not (world.b_data / "state" / "git_bootstrap.json").exists()  # B's own receipt, invalidated by B's move
    _smoke_passes(monkeypatch)
    assert git_ops.import_test()["ok"]
    receipt = json.loads((world.b_data / "state" / "git_bootstrap.json").read_text(encoding="utf-8"))
    assert receipt["repo"] == str(world.b_repo.resolve())
    assert git_ops.rollback_to_version(world.b_old)[0]
    assert _state_of(world.b_data)["current_sha"] == world.b_old

    assert _changed(world.a_data, before) == []
    assert _rows(world.a_data, "checkout_facts_refused") == []  # nothing was refused: B was addressed


def test_another_repository_over_this_launchs_data_publishes_nothing_there(world, monkeypatch):
    """Only the repository is B's: the data root is A's, which this launch binds to A's repository."""
    before = _facts(world.a_data)
    monkeypatch.setattr(git_ops, "REPO_DIR", world.b_repo)  # git_ops.DRIVE_ROOT stays A's data root
    _git(world.b_repo, "checkout", "-q", "--detach", world.b_old)

    # The bootstrap branch forgets a mismatched receipt before any tree step; A's must survive it.
    assert git_ops.checkout_and_reset("ouroboros", reason="bootstrap", unsynced_policy="ignore")[0]
    assert _git(world.b_repo, "rev-parse", "HEAD") == world.b_head  # the operation on B itself ran
    assert _changed(world.a_data, before) == []
    _smoke_passes(monkeypatch)
    assert git_ops.import_test()["ok"]  # a passing smoke of B never certifies A's root
    git_ops_reset._record_checkout_facts({"current_sha": world.b_head})  # the seam every rollback and Update use

    assert _changed(world.a_data, before) == []
    refused = _rows(world.a_data, "checkout_facts_refused")
    assert [row["refused"] for row in refused] == ["checkout facts", "bootstrap receipt", "checkout facts"]
    assert {(row["repo"], row["drive"]) for row in refused} == {(str(world.b_repo), str(world.a_data))}
    assert all(str(world.a_repo) in row["reason"] and row["pid"] for row in refused)
    assert {key for row in refused for key in row} == {"ts", "type", "refused", "repo", "drive", "reason", "pid"}


def test_the_launch_pair_keeps_publishing_bootstrap_update_and_restore(world, monkeypatch):
    assert _state_of(world.a_data)["current_sha"] == world.a_old
    _git(world.a_repo, "checkout", "-q", "--detach", world.a_old)

    assert git_ops.checkout_and_reset("ouroboros", reason="ui_update_apply", unsynced_policy="ignore") == (True, "ok")
    assert (_state_of(world.a_data)["current_sha"], _state_of(world.a_data, "state.last_good.json")["current_sha"]) == (
        world.a_head, world.a_head)
    assert startup_migrations.watermarks(world.a_data)["observed_state_sha"] == world.a_head
    assert not (world.a_data / "state" / "git_bootstrap.json").exists()
    _smoke_passes(monkeypatch)
    assert git_ops.import_test()["ok"]
    assert json.loads((world.a_data / "state" / "git_bootstrap.json").read_text())["head"] == world.a_head
    assert git_ops.checkout_and_reset("ouroboros", reason="bootstrap") == (True, "unchanged bootstrap")
    assert git_ops.rollback_to_version(world.a_old)[0]
    assert _state_of(world.a_data)["current_sha"] == world.a_old
    assert not (world.a_data / "state" / "git_bootstrap.json").exists()
    assert _rows(world.a_data, "checkout_facts_refused") == []


def _pip(monkeypatch, tmp_path):
    """Dependency sync with pip at its boundary: ``sync()`` runs it, ``sync.calls`` the install commands it was
    handed; Git and every other child stay real outside the call."""
    monkeypatch.setattr("ouroboros.platform_layer.pip_install_target_args", lambda _exe: ["--target", str(tmp_path / "env")])
    calls = []

    def sync(exit_code=0):
        with monkeypatch.context() as during:
            during.delenv("OUROBOROS_PYTEST_ACTIVE", raising=False)
            during.setattr("ouroboros.tools.shell_process.tracked_start", lambda: nullcontext(lambda proc: proc))
            during.setattr("ouroboros.tools.shell_process.retire_tracked", Mock())
            during.setattr("ouroboros.tools.shell_process.contained_popen",
                           lambda _popen, cmd, **kw: calls.append(cmd) or Mock(wait=lambda **kw: exit_code))
            return git_ops_reset.sync_runtime_dependencies("test")

    sync.calls = calls
    return sync


def _update_check(monkeypatch, latest):
    """The official tip at ``latest`` behind a remote this test names; Git itself stays real."""
    monkeypatch.setattr("ouroboros.update_channels.get_update_channel", lambda settings=None: "dev")
    target = ("origin", "ouroboros", "refs/remotes/origin/ouroboros")
    monkeypatch.setattr(git_ops, "_managed_update_target", lambda _channel: target)
    monkeypatch.setattr(git_ops, "ensure_official_update_remote", lambda: (True, ""))
    monkeypatch.setattr(git_ops, "git_fetch_bounded", lambda _remote: (0, "", ""))
    monkeypatch.setattr(git_ops, "_has_remote", lambda _remote: True)
    monkeypatch.setattr(git_ops, "_resolve_managed_update_target", lambda *_a: (target[2], latest, ""))


def test_a_whole_other_pair_keeps_its_watermark_cache_and_recovery_in_its_own_root(world, monkeypatch, tmp_path):
    """B's interpreter facts and update cache are B's; a corrupt B primary recovers from B's backup under B's lock,
    with B's audit and preserved copy, while this process holds A's lock throughout."""
    sync = _pip(monkeypatch, tmp_path)
    (world.b_repo / "requirements-runtime.lock").write_text("example==1\n", encoding="utf-8")
    bind_git_checkout(monkeypatch, world.b_repo, world.b_data)
    before = _facts(world.a_data)

    assert sync()[0] and len(sync.calls) == 1
    assert sync()[1].startswith("unchanged:") and len(sync.calls) == 1
    assert startup_migrations.watermarks(world.b_data)["dependencies"]
    _update_check(monkeypatch, world.b_head)
    assert git_ops.compute_managed_update_status(fetch=True)["check_ok"]
    checked = _state_of(world.b_data)["managed_update_cache"]
    assert (checked["latest_sha"], checked["checked_head_sha"]) == (world.b_head, world.b_head)
    assert git_ops.compute_managed_update_status(fetch=False)["checked_at"] == checked["checked_at"]  # read from B

    a_events = (world.a_data / "logs" / "events.jsonl").read_bytes() if (world.a_data / "logs" / "events.jsonl").exists() else None
    (world.b_data / "state" / "state.json").write_bytes(b"{torn")
    taken, take = [], state.acquire_file_lock
    monkeypatch.setattr(state, "acquire_file_lock", lambda path, **kw: taken.append(path) or take(path, **kw))
    a_lock = take(world.a_data / "locks" / "state.lock", timeout_sec=1)
    try:
        git_ops_reset._record_checkout_facts({"current_sha": world.b_head})
    finally:
        state.release_file_lock(world.a_data / "locks" / "state.lock", a_lock)

    assert (_state_of(world.b_data)["current_sha"], _state_of(world.b_data, "state.last_good.json")["current_sha"]) == (
        world.b_head, world.b_head)
    [corrupt] = (world.b_data / "state").glob("state.corrupt-*.json")
    assert corrupt.read_bytes() == b"{torn" and taken == [world.b_data / "locks" / "state.lock"]
    audit = [json.loads(line) for line in (world.b_data / "logs" / "events.jsonl").read_text().splitlines()]
    assert [(row["primary"], row["corrupt_copy"]) for row in audit if row["type"] == "state_recovered_from_backup"] == [
        ("invalid", corrupt.name)]
    assert _changed(world.a_data, before) == [] and not list((world.a_data / "state").glob("state.corrupt-*"))
    assert ((world.a_data / "logs" / "events.jsonl").read_bytes()
            if (world.a_data / "logs" / "events.jsonl").exists() else None) == a_events


@pytest.mark.parametrize("local", [True, False], ids=["serving", "addressed"])
def test_backup_recovery_and_dependency_results_stream_only_for_launch_data(world, monkeypatch, tmp_path, local):
    repo, data = (world.a_repo, world.a_data) if local else (world.b_repo, world.b_data)
    bind_git_checkout(monkeypatch, repo, data)
    live = []
    monkeypatch.setattr(utils, "_log_sink", live.append)
    # Resume from a backup in a disposable profile with no primary.
    (data / "state" / "state.json").unlink()
    state.update_state(lambda saved: saved.update(last_owner_message_at="now"), drive_root=data)
    sync = _pip(monkeypatch, tmp_path)
    (repo / "requirements-runtime.lock").write_text("example==1\n", encoding="utf-8")
    assert not sync(exit_code=1)[0]
    assert sync()[0]

    types = ["state_recovered_from_backup", "deps_sync_error", "deps_sync_ok"]
    disk = [json.loads(line)["type"] for filename in ("events", "supervisor")
            for line in (data / "logs" / f"{filename}.jsonl").read_text().splitlines()]
    assert [kind for kind in disk if kind in types] == types
    assert [row["type"] for row in live if row.get("type") in types] == (types if local else [])


def test_another_repository_over_this_launchs_data_installs_and_reads_nothing_there(world, monkeypatch, tmp_path):
    """B's tree over A's data: no pip into this interpreter, A's watermark survives B's failed smoke, and A's update
    cache is neither read for B nor written with B's facts. Then A itself: pip, an unchanged skip, an
    invalidation after a real change, A's own cache."""
    sync = _pip(monkeypatch, tmp_path)
    calls = sync.calls
    for repo, text in ((world.a_repo, "example==1\n"), (world.b_repo, "example==9\n")):
        (repo / "requirements-runtime.lock").write_text(text, encoding="utf-8")
    monkeypatch.setattr(git_ops, "REPO_DIR", world.b_repo)
    startup_migrations.stamp(world.a_data, dependencies="a-fingerprint")
    state.update_state(lambda st: st.__setitem__("managed_update_cache", {
        "remote": "origin", "remote_branch": "ouroboros", "target_ref": "refs/remotes/origin/ouroboros",
        "update_channel": "dev", "latest_sha": world.b_head, "checked_at": "2026-01-01T00:00:00Z"}))
    before = _facts(world.a_data)

    assert sync() == (True, "foreign_checkout") and calls == []
    with monkeypatch.context() as during:  # B's smoke fails in this interpreter
        during.setattr(git_ops_reset.subprocess, "run", lambda *_a, **_kw: subprocess.CompletedProcess([], 1, "", "boom"))
        assert not git_ops_reset.import_test()["ok"]
    _update_check(monkeypatch, world.b_head)
    assert "checked_at" not in git_ops.compute_managed_update_status(fetch=False)  # A's cache does not answer for B
    assert git_ops.compute_managed_update_status(fetch=True)["check_ok"]

    assert _changed(world.a_data, before) == []
    assert [row["refused"] for row in _rows(world.a_data, "checkout_facts_refused")] == ["dependency sync"]

    monkeypatch.setattr(git_ops, "REPO_DIR", world.a_repo)
    assert sync()[0] and len(calls) == 1
    assert sync()[1].startswith("unchanged:") and len(calls) == 1
    (world.a_repo / "requirements-runtime.lock").write_text("example==2\n", encoding="utf-8")
    assert sync()[0] and len(calls) == 2
    assert all(str(world.b_repo) not in " ".join(cmd) for cmd in calls)
    _update_check(monkeypatch, world.a_head)
    assert git_ops.compute_managed_update_status(fetch=True)["check_ok"]
    assert _state_of(world.a_data)["managed_update_cache"]["checked_head_sha"] == world.a_head


def test_another_repositorys_rescue_stays_out_of_this_datas_evolution_and_reader(world, monkeypatch):
    """The checkout's one ownership decision: B's dirty tree over A's data is rescued, but A's active Evolution
    transaction keeps its own recovery pointers and A's history reader is not retired; A's own dirty checkout
    still links and retires as before."""
    from ouroboros.gateway import history_reader

    retired = []
    monkeypatch.setattr(history_reader, "reader", SimpleNamespace(retire_for_checkout=lambda root: retired.append(root) or ""))
    campaign = world.a_data / "state" / "evolution_campaign.json"
    campaign.write_text(json.dumps({"status": "active", "active_transaction": {"id": "tx-a", "rescue_ref": "a-own"}}))
    kept = campaign.read_bytes()
    for repo in (world.b_repo, world.a_repo):
        monkeypatch.setattr(git_ops, "REPO_DIR", repo)
        (repo / "value.txt").write_text("unsaved\n", encoding="utf-8")
        assert git_ops.checkout_and_reset("ouroboros", reason="ui_update_apply", unsynced_policy="rescue_and_reset")[0]
        if repo == world.b_repo:
            assert campaign.read_bytes() == kept and retired == []
            assert len(list((world.a_data / "archive" / "rescue").iterdir())) == 1  # B's edits are kept all the same
    assert json.loads(campaign.read_text())["active_transaction"]["rescue_ref"] != "a-own"
    assert retired == [world.a_data]


@pytest.mark.parametrize("binding", ["providerless", "attached", "declared_repo", "declared_data",
                                     "writer_repo", "writer_data", "other_launch"])
def test_boot_settlement_uses_the_launch_and_writer_pair(tmp_path, monkeypatch, binding):
    from supervisor import message_bus, update_merge

    repo, data = tmp_path / "repo", tmp_path / "data"
    bind_boot_checkout(monkeypatch, repo, data)
    if binding == "declared_repo":
        repo = tmp_path / "other-repo"
    elif binding == "declared_data":
        data = tmp_path / "other-data"
    elif binding == "writer_repo":
        monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path / "other-repo")
    elif binding == "writer_data":
        monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "other-data")
    elif binding == "other_launch":
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "other-data"))

    ready = binding == "attached"
    monkeypatch.setattr(message_bus, "DATA_DIR", data if ready else None)
    monkeypatch.setattr(workers, "_EVENT_Q", stdqueue.Queue() if ready else None)
    finish, smoke = Mock(return_value={}), Mock()
    monkeypatch.setattr(body_adoption, "finalize_on_boot", finish)
    monkeypatch.setattr(update_merge, "external_host_restart_smoke", smoke)
    assert body_adoption.settle_on_boot(data, repo, supervisor_ready=ready) == {}
    if binding in ("providerless", "attached"):
        finish.assert_called_once_with(data, repo, supervisor_ready=ready, native_smoke=smoke)
    else:
        finish.assert_not_called()


class _Proc:
    def __init__(self, pid):
        self.pid, self.exitcode, self.daemon = pid, None, False

    def is_alive(self):
        return True


def test_readiness_reads_the_published_baseline_and_keeps_its_diagnostic_contract(world, monkeypatch):
    """The real consumer: expected comes from the state an ordinary A→B checkout published, not an argument."""
    from supervisor import queue, task_reaper, workers
    from supervisor import worker_pool_lifecycle as lifecycle

    assert _state_of(world.a_data)["current_sha"] == world.a_old  # the old body is the published baseline
    _git(world.a_repo, "checkout", "-q", "--detach", world.a_old)
    assert git_ops.checkout_and_reset("ouroboros", reason="ui_update_apply", unsynced_policy="ignore") == (True, "ok")
    baseline = world.a_head
    assert _state_of(world.a_data)["current_sha"] == baseline  # the checkout published the new one
    _git(world.a_repo, "checkout", "-q", "-b", "side")
    descendant = _commit(world.a_repo, "A later line of the published baseline")
    _git(world.a_repo, "checkout", "-q", "ouroboros")
    late = _commit(world.a_repo, "A later HEAD nobody published")
    assert _git(world.a_repo, "rev-parse", "HEAD") == late != _state_of(world.a_data)["current_sha"]

    monkeypatch.setattr(queue, "_reap_queue", stdqueue.Queue())
    monkeypatch.setattr(queue, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(task_reaper, "_deferred_reap_jobs", [])
    for name, value in (("WORKERS", {}), ("_WORKER_POOL_DISABLED_REASON", ""), ("_EVENT_Q_SHUTDOWN", False)):
        monkeypatch.setattr(workers, name, value)
    told = []
    monkeypatch.setattr(workers, "send_with_budget", lambda chat, text, **_kw: told.append((chat, text)))
    events = world.a_data / "logs" / "events.jsonl"
    append_jsonl(events, {"type": "noise"})
    cursor = lifecycle.events_log_cursor()
    observed = {0: world.a_old, 1: descendant, 2: "f" * 40, 3: baseline}
    slots = {}
    for wid, sha in observed.items():
        slots[wid] = workers.WORKERS[wid] = workers.Worker(
            wid=wid, proc=_Proc(6000 + wid), in_q=MagicMock(), busy_task_id=None, reaping=True, booting=True,
            process_birth="test-birth")
        append_jsonl(events, {"type": "worker_ready", "process_birth": "test-birth", "worker_id": wid,
                              "pid": 6000 + wid, "git_sha": sha})

    lifecycle._verify_worker_sha_after_spawn(slots, cursor, 1)

    rows = {row["worker_id"]: row for row in _rows(world.a_data, "worker_sha_verify")}
    assert {wid: rows[wid]["expected_sha"] for wid in observed} == dict.fromkeys(observed, baseline)
    assert {wid: rows[wid]["relation"] for wid in observed} == {
        0: "non_descendant", 1: "descendant", 2: "unavailable", 3: "equal"}
    assert all(rows[wid]["slot_opened"] and not slot.reaping for wid, slot in slots.items())
    assert [chat for chat, _text in told] == [7, 7]  # the older body and the unknown one; quiet otherwise
    assert {"not a descendant" in text for _chat, text in told} == {True, False}
