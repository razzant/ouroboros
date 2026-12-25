"""v6.91 coop checkpoint at tree quiescence (supervisor/events.py).

A root-scope budget death always terminalizes the ROOT before its children, so
the root-done checkpoint call saw live tree tasks and never re-ran — a wave's
coop tree stayed an uncommitted pile (live evidence: coop_bf850dfa6b00 held
only its genesis commit two days after the death). These pin the closed class:
the LAST live subtree member's terminal event re-triggers the checkpoint, the
detect runs after the finishing child left RUNNING, and the git chain runs OFF
the supervisor event-drain thread with an in-flight latch per root.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
from types import SimpleNamespace

from tests._workspace_git import git_repository



def _init_git_repo(path: pathlib.Path) -> None:
    git_repository(path, unborn=True)
    (path / "README.md").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(path), check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@local", "commit", "-qm", "init"],
        cwd=str(path), check=True,
    )


def _ctx(data: pathlib.Path, *, pending=None, running=None) -> SimpleNamespace:
    return SimpleNamespace(
        DRIVE_ROOT=data,
        PENDING=list(pending or []),
        RUNNING=dict(running or {}),
    )


def _subagent_task(task_id: str, root_id: str) -> dict:
    return {
        "id": task_id,
        "root_task_id": root_id,
        "parent_task_id": root_id,
        "delegation_role": "subagent",
    }


# --- detection (no git; pure fake ctx) --------------------------------------


def test_quiescence_detect_fires_for_settled_root_and_empty_tree(tmp_path, monkeypatch):
    from supervisor import events
    from supervisor import events_coop_checkpoint as events_coop
    from ouroboros.task_results import write_task_result

    data = tmp_path / "data"
    data.mkdir()
    write_task_result(data, "root1", "failed", reason_code="budget_exhausted", title="Sunken city")
    spawned = []
    monkeypatch.setattr(
        events_coop, "_spawn_coop_checkpoint",
        lambda ctx, root_tid, *, title, trigger: spawned.append((root_tid, title, trigger)),
    )
    events._maybe_checkpoint_coop_on_tree_quiescence(
        _ctx(data), _subagent_task("child1", "root1"), "child1",
    )
    assert spawned == [("root1", "Sunken city", "tree_quiescence")]


def test_quiescence_detect_skips_while_siblings_live(tmp_path, monkeypatch):
    from supervisor import events
    from supervisor import events_coop_checkpoint as events_coop
    from ouroboros.task_results import write_task_result

    data = tmp_path / "data"
    data.mkdir()
    write_task_result(data, "root1", "failed", reason_code="budget_exhausted")
    spawned = []
    monkeypatch.setattr(
        events_coop, "_spawn_coop_checkpoint",
        lambda *a, **k: spawned.append(a),
    )
    # A sibling subagent still RUNNING under the same root.
    running = {"sib": {"task": _subagent_task("sib", "root1")}}
    events._maybe_checkpoint_coop_on_tree_quiescence(
        _ctx(data, running=running), _subagent_task("child1", "root1"), "child1",
    )
    assert spawned == []


def test_quiescence_detect_skips_while_root_still_running_or_pending(tmp_path, monkeypatch):
    from supervisor import events
    from supervisor import events_coop_checkpoint as events_coop
    from ouroboros.task_results import write_task_result

    data = tmp_path / "data"
    data.mkdir()
    write_task_result(data, "root1", "failed")
    spawned = []
    monkeypatch.setattr(events_coop, "_spawn_coop_checkpoint", lambda *a, **k: spawned.append(a))
    events._maybe_checkpoint_coop_on_tree_quiescence(
        _ctx(data, running={"root1": {"task": {"id": "root1"}}}),
        _subagent_task("child1", "root1"), "child1",
    )
    events._maybe_checkpoint_coop_on_tree_quiescence(
        _ctx(data, pending=[{"id": "root1", "task": {"id": "root1"}}]),
        _subagent_task("child1", "root1"), "child1",
    )
    assert spawned == []


def test_quiescence_detect_requires_truly_settled_root(tmp_path, monkeypatch):
    """cancel_requested is NOT settled: its cancellation custody is still in
    flight and the root's own terminal event re-triggers later."""
    from supervisor import events
    from supervisor import events_coop_checkpoint as events_coop
    from ouroboros.task_results import write_task_result

    data = tmp_path / "data"
    data.mkdir()
    write_task_result(data, "root1", "cancel_requested")
    spawned = []
    monkeypatch.setattr(events_coop, "_spawn_coop_checkpoint", lambda *a, **k: spawned.append(a))
    events._maybe_checkpoint_coop_on_tree_quiescence(
        _ctx(data), _subagent_task("child1", "root1"), "child1",
    )
    assert spawned == []
    # Missing root result (never registered) is also not proof of a settled root.
    events._maybe_checkpoint_coop_on_tree_quiescence(
        _ctx(data), _subagent_task("child2", "ghost-root"), "child2",
    )
    assert spawned == []


# --- off-loop execution (real git; spawns subprocesses) ---------------------


def test_spawned_checkpoint_commits_budget_dead_tree_off_loop(tmp_path, monkeypatch):
    """End-to-end wave shape: root died budget_exhausted, last child terminal,
    tree dirty — the off-loop run commits it and appends a triggered receipt."""
    from supervisor import events
    from ouroboros.task_results import write_task_result

    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(projects_root))
    data = tmp_path / "data"
    (data / "logs").mkdir(parents=True)

    tree = projects_root / "coop_root1"
    _init_git_repo(tree)
    write_task_result(
        data, "root1", "failed", reason_code="budget_exhausted", title="Sunken city",
    )
    write_task_result(
        data, "child1", "failed",
        delegation_role="subagent", parent_task_id="root1", root_task_id="root1",
        task_constraint={"mode": "acting_subagent", "surface": "external_workspace", "write_root": str(tree)},
    )
    (tree / "paid-work.txt").write_text("do not lose me\n", encoding="utf-8")

    ctx = _ctx(data)
    events._maybe_checkpoint_coop_on_tree_quiescence(
        ctx, _subagent_task("child1", "root1"), "child1",
    )
    # The detect spawned an off-loop thread; join it via the latch drain.
    import time

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        with events._COOP_CHECKPOINT_LOCK:
            busy = "root1" in events._COOP_CHECKPOINT_INFLIGHT
        if not busy:
            break
        time.sleep(0.05)
    assert not busy, "off-loop checkpoint did not finish"

    log_out = subprocess.run(
        ["git", "log", "-1", "--format=%s"], cwd=str(tree),
        capture_output=True, text=True, encoding="utf-8",
    ).stdout
    assert "ouroboros: checkpoint after task root1" in log_out
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=str(tree), capture_output=True, text=True,
    ).stdout.strip()
    assert status == ""  # the paid work is committed, not a dirty pile
    rows = [
        json.loads(line)
        for line in (data / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    receipts = [r for r in rows if r.get("type") == "coop_checkpoint_commit"]
    assert receipts and receipts[-1]["trigger"] == "tree_quiescence"
    assert receipts[-1]["committed"] is True


def test_spawned_checkpoint_revalidates_quiescence_before_git(tmp_path, monkeypatch):
    """A tree member admitted between detect and run wins: the off-loop body
    re-reads liveness and the helper skips entirely."""
    from supervisor import events

    data = tmp_path / "data"
    (data / "logs").mkdir(parents=True)
    ctx = _ctx(data)
    thread = events._spawn_coop_checkpoint(ctx, "rootX", title="", trigger="tree_quiescence")
    assert thread is not None
    thread.join(timeout=30)
    # Now with a racing live member the helper must be invoked with live=True.
    calls = {}

    def _fake_commit(drive_root, root_tid, *, title="", has_live_tree_tasks=False):
        calls["live"] = has_live_tree_tasks
        return []

    import ouroboros.coop_checkpoint as coop

    monkeypatch.setattr(coop, "checkpoint_commit_coop_roots", _fake_commit)
    ctx_live = _ctx(data, running={"sib": {"task": _subagent_task("sib", "rootY")}})
    thread = events._spawn_coop_checkpoint(ctx_live, "rootY", title="", trigger="tree_quiescence")
    assert thread is not None
    thread.join(timeout=30)
    assert calls["live"] is True


def test_spawned_checkpoint_revalidation_survives_a_racing_running_pop(tmp_path, monkeypatch):
    """The off-loop re-validation must read PENDING/RUNNING under the queue lock.

    Off the drain thread those are LIVE containers that the drain's own
    ``ctx.RUNNING.pop`` (supervisor/events.py, under ``_queue_lock``), queue
    admission and the worker reaper all mutate. Counting them unlocked raises
    ``RuntimeError: dictionary changed size during iteration``, which the body's
    broad ``except`` converts into a loud-fail receipt and returns WITHOUT
    committing — and since this trigger fires on the LAST live tree member it is
    the last trigger there is, so the coop pile stays uncommitted: exactly the
    defect the off-loop move exists to close.
    """
    import ouroboros.coop_checkpoint as coop
    from supervisor import events
    from supervisor import events_subagent_admission as admission
    from supervisor.queue import _queue_lock

    data = tmp_path / "data"
    (data / "logs").mkdir(parents=True)
    running = {f"sib{i}": {"task": _subagent_task(f"sib{i}", "rootR")} for i in range(6)}
    ctx = _ctx(data, running=running)
    observed: dict = {}
    real_predicate = events._is_active_subagent_task

    def _racing_predicate(task, root_task_id):
        # Model a racing pop landing mid-count, as the drain thread does.
        observed.setdefault("lock_held", _queue_lock._is_owned())
        if ctx.RUNNING:
            ctx.RUNNING.pop(next(iter(ctx.RUNNING)), None)
        return real_predicate(task, root_task_id)

    def _fake_commit(drive_root, root_tid, *, title="", has_live_tree_tasks=False):
        observed["live"] = has_live_tree_tasks
        return [{"committed": True, "root": str(root_tid)}]

    monkeypatch.setattr(admission, "_is_active_subagent_task", _racing_predicate)
    monkeypatch.setattr(coop, "checkpoint_commit_coop_roots", _fake_commit)
    thread = events._spawn_coop_checkpoint(ctx, "rootR", title="", trigger="tree_quiescence")
    assert thread is not None
    thread.join(timeout=30)

    # The convention every other RUNNING reader in supervisor/events.py follows.
    assert observed.get("lock_held") is True, "re-validation must hold supervisor.queue._queue_lock"
    rows = [
        json.loads(line)
        for line in (data / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    receipts = [r for r in rows if r.get("type") == "coop_checkpoint_commit"]
    assert receipts, "the racing pop aborted the run before any commit"
    assert receipts[-1].get("committed") is True
    assert not receipts[-1].get("error")  # not the loud-fail receipt


def test_inflight_latch_defers_duplicate_trigger_for_replay(tmp_path):
    """A trigger hitting the latch mid-flight is not lost: it is remembered
    (per root, last-wins) for a single replay after the run completes."""
    from supervisor import events

    data = tmp_path / "data"
    (data / "logs").mkdir(parents=True)
    ctx = _ctx(data)
    with events._COOP_CHECKPOINT_LOCK:
        events._COOP_CHECKPOINT_INFLIGHT.add("rootZ")
    try:
        assert events._spawn_coop_checkpoint(ctx, "rootZ", title="t", trigger="root_done") is None
        with events._COOP_CHECKPOINT_LOCK:
            assert events._COOP_CHECKPOINT_DROPPED.get("rootZ") == {
                "title": "t", "trigger": "root_done",
            }
    finally:
        with events._COOP_CHECKPOINT_LOCK:
            events._COOP_CHECKPOINT_INFLIGHT.discard("rootZ")
            events._COOP_CHECKPOINT_DROPPED.pop("rootZ", None)


def test_dropped_quiescence_trigger_is_replayed_after_latch_clear(tmp_path, monkeypatch):
    """G4-4 regression — the lost-trigger interleaving:

    1. an earlier trigger spawns the off-loop worker; it samples liveness and
       sees the LAST child still live, so the helper skips the commit;
    2. that child terminalizes and its ``tree_quiescence`` trigger fires while
       the latch is still held — before the fix it was dropped outright;
    3. the worker clears the latch having committed nothing, and no further
       tree event exists: the quiescence commit never happened.

    The fix replays the dropped trigger once after the latch clears; the
    replayed run re-validates liveness (now zero) and commits."""
    import threading as _threading
    import time

    import ouroboros.coop_checkpoint as coop
    from supervisor import events

    data = tmp_path / "data"
    (data / "logs").mkdir(parents=True)
    # ONE shared ctx, as in production: the drain thread mutates RUNNING live.
    ctx = _ctx(data, running={"lastchild": {"task": _subagent_task("lastchild", "rootQ")}})

    first_call_entered = _threading.Event()
    release_first_call = _threading.Event()
    calls = []

    def _fake_commit(drive_root, root_tid, *, title="", has_live_tree_tasks=False):
        calls.append(has_live_tree_tasks)
        if len(calls) == 1:
            first_call_entered.set()
            release_first_call.wait(timeout=30)
        return []

    monkeypatch.setattr(coop, "checkpoint_commit_coop_roots", _fake_commit)

    t1 = events._spawn_coop_checkpoint(ctx, "rootQ", title="wave", trigger="root_done")
    assert t1 is not None
    assert first_call_entered.wait(timeout=30)
    assert calls == [True]  # worker sampled the last child while it was live

    # The last child terminalizes NOW: the drain thread pops it from RUNNING and
    # its quiescence trigger hits the still-held latch.
    ctx.RUNNING.clear()
    assert events._spawn_coop_checkpoint(
        ctx, "rootQ", title="wave", trigger="tree_quiescence",
    ) is None

    release_first_call.set()
    t1.join(timeout=30)

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        with events._COOP_CHECKPOINT_LOCK:
            busy = (
                "rootQ" in events._COOP_CHECKPOINT_INFLIGHT
                # getattr: on pre-fix code the memo does not exist — let the
                # semantic assert below report the lost trigger instead.
                or "rootQ" in getattr(events, "_COOP_CHECKPOINT_DROPPED", {})
            )
        if not busy and len(calls) >= 2:
            break
        time.sleep(0.02)
    assert calls == [True, False], (
        "dropped tree_quiescence trigger was not replayed after the latch cleared"
    )


def test_root_done_path_defers_to_quiescence_when_children_live(tmp_path, monkeypatch):
    """The root-done handler must NOT permanently skip a live tree — the skip
    is now a deferral to the quiescence trigger."""
    from supervisor import events
    from supervisor import events_coop_checkpoint as events_coop

    data = tmp_path / "data"
    data.mkdir()
    spawned = []
    monkeypatch.setattr(events_coop, "_spawn_coop_checkpoint", lambda *a, **k: spawned.append(a))
    running = {"child": {"task": _subagent_task("child", "root1")}}
    events._checkpoint_coop_roots_on_root_done(
        _ctx(data, running=running), {"id": "root1", "root_task_id": "root1"}, "root1",
    )
    assert spawned == []  # deferred, not executed
    events._checkpoint_coop_roots_on_root_done(
        _ctx(data), {"id": "root1", "root_task_id": "root1"}, "root1",
    )
    assert [s[1] for s in spawned] == ["root1"]


# --- interrupted git operations (P6-4) --------------------------------------
#
# The host checkpoint-committed a coop tree in the middle of `git merge
# --no-commit`: `git add -A` consumed MERGE_HEAD, baked the conflict markers
# into history and added 51 scaffold files, 98 seconds before the worker whose
# contract preconditions those were started. An interrupted operation is a
# state its owner is halfway through, not an uncommitted pile.


def _dirty_coop_tree(tmp_path, monkeypatch):
    """A host-minted coop tree holding paid uncommitted work, plus the task
    results that qualify it for the checkpoint."""
    from ouroboros.task_results import write_task_result

    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(projects_root))
    data = tmp_path / "data"
    (data / "logs").mkdir(parents=True)
    tree = projects_root / "coop_root1"
    _init_git_repo(tree)
    write_task_result(data, "root1", "failed", reason_code="budget_exhausted", title="Sunken city")
    write_task_result(
        data, "child1", "failed",
        delegation_role="subagent", parent_task_id="root1", root_task_id="root1",
        task_constraint={"mode": "acting_subagent", "surface": "external_workspace",
                         "write_root": str(tree)},
    )
    (tree / "paid-work.txt").write_text("do not lose me\n", encoding="utf-8")
    return data, tree


def _interrupt(tree: pathlib.Path, marker: str) -> None:
    """The on-disk trace git leaves while an operation is mid-flight."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(tree),
                          capture_output=True, text=True).stdout.strip()
    (tree / ".git" / marker).write_text(head + "\n", encoding="utf-8")


def _porcelain(tree: pathlib.Path) -> str:
    return subprocess.run(["git", "status", "--porcelain"], cwd=str(tree),
                          capture_output=True, text=True).stdout.strip()


def _subjects(tree: pathlib.Path) -> str:
    return subprocess.run(["git", "log", "--format=%s"], cwd=str(tree),
                          capture_output=True, text=True).stdout


def test_checkpoint_skips_a_root_mid_merge_and_the_receipt_is_loud(tmp_path, monkeypatch):
    from supervisor import events

    data, tree = _dirty_coop_tree(tmp_path, monkeypatch)
    _interrupt(tree, "MERGE_HEAD")

    events._maybe_checkpoint_coop_on_tree_quiescence(
        _ctx(data), _subagent_task("child1", "root1"), "child1",
    )
    import time

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        with events._COOP_CHECKPOINT_LOCK:
            busy = "root1" in events._COOP_CHECKPOINT_INFLIGHT
        if not busy:
            break
        time.sleep(0.05)
    assert not busy, "off-loop checkpoint did not finish"

    assert "checkpoint after task" not in _subjects(tree)
    assert "paid-work.txt" in _porcelain(tree)  # still the owner's pile, untouched
    assert (tree / ".git" / "MERGE_HEAD").exists()  # their merge survives
    rows = [
        json.loads(line)
        for line in (data / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    receipts = [r for r in rows if r.get("type") == "coop_checkpoint_commit"]
    assert receipts, "the skip must be visible, not silent"
    assert receipts[-1]["skipped"] == "merge_in_progress"
    assert receipts[-1]["committed"] is False


def test_checkpoint_skips_a_root_mid_cherry_pick(tmp_path, monkeypatch):
    from ouroboros.coop_checkpoint import checkpoint_commit_coop_roots

    data, tree = _dirty_coop_tree(tmp_path, monkeypatch)
    _interrupt(tree, "CHERRY_PICK_HEAD")

    receipts = checkpoint_commit_coop_roots(data, "root1", title="Sunken city")
    assert [r.get("skipped") for r in receipts] == ["cherry_pick_in_progress"], receipts
    assert not any(r["committed"] for r in receipts)
    assert "paid-work.txt" in _porcelain(tree)


def test_a_clean_state_dirty_root_still_commits(tmp_path, monkeypatch):
    """The skip is about interrupted operations only: an ordinary dirty coop
    tree keeps its checkpoint."""
    from ouroboros.coop_checkpoint import checkpoint_commit_coop_roots

    data, tree = _dirty_coop_tree(tmp_path, monkeypatch)

    receipts = checkpoint_commit_coop_roots(data, "root1", title="Sunken city")
    assert [r.get("skipped", "") for r in receipts] == [""], receipts
    assert all(r["committed"] for r in receipts)
    assert "ouroboros: checkpoint after task root1" in _subjects(tree)
    assert _porcelain(tree) == ""


def test_checkpoint_keeps_a_key_named_deck_and_unstages_key_material_by_content(
    tmp_path, monkeypatch,
):
    """The checkpoint decides by content, not by spelling: the owner's deck.key
    is committed with the rest of the paid work, while notes.txt carrying a PEM
    private-key header is unstaged and disclosed in the receipt (owner answer
    3=A)."""
    from ouroboros.coop_checkpoint import checkpoint_commit_coop_roots

    data, tree = _dirty_coop_tree(tmp_path, monkeypatch)
    (tree / "deck.key").write_text("Keynote deck, ordinary bytes\n", encoding="utf-8")
    (tree / "notes.txt").write_text(
        "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEA\n-----END OPENSSH PRIVATE KEY-----\n",
        encoding="utf-8",
    )

    receipts = checkpoint_commit_coop_roots(data, "root1", title="Sunken city")
    assert [r.get("skipped", "") for r in receipts] == [""], receipts
    assert all(r["committed"] for r in receipts)
    assert receipts[0]["skipped_sensitive"] == [
        {"path": "notes.txt", "reason": "private key material (PEM private-key header)"}
    ]
    committed = subprocess.run(
        ["git", "show", "--name-only", "--format=", "HEAD"], cwd=str(tree),
        capture_output=True, text=True,
    ).stdout.split()
    assert "deck.key" in committed and "paid-work.txt" in committed
    assert "notes.txt" not in committed


def test_checkpoint_leaves_out_a_key_whose_name_git_quotes(tmp_path, monkeypatch):
    """Git prints a name that is not plain ASCII in quotes and escapes. Read as printed, a key was committed and reported
    as left out, or its content was looked for under a name that no file has."""
    from ouroboros import coop_checkpoint

    data, tree = _dirty_coop_tree(tmp_path, monkeypatch)
    pem = ("ключ сервера.txt", "key[1].txt") + (() if os.name == "nt" else ("cr\r.txt",))
    keys = ("ключ.env", "тест/.env") + pem + (() if os.name == "nt" else ("crlf\r\n.env",))
    ordinary = {"paid-work.txt", "key1.txt", "письмо.txt", "HEAD"}  # beside a file called HEAD Git takes no such word
    for name in (*keys, *sorted(ordinary)):
        (tree / name).parent.mkdir(exist_ok=True)
        (tree / name).write_text("-----BEGIN OPENSSH PRIVATE KEY-----\n" if name in pem else "ordinary\n", encoding="utf-8")

    def committed():
        listed = subprocess.run(["git", "ls-tree", "-r", "-z", "--name-only", "HEAD"], cwd=str(tree), capture_output=True)
        return set(listed.stdout.decode("utf-8").split("\0"))

    # A list cut short, or a key that could not be taken out, stops the commit: history keeps what it once took.
    run = coop_checkpoint._run_git
    for broken_step, answer in (("diff", "ключ.env\0"), ("reset", "")):
        with monkeypatch.context() as broken:
            broken.setattr(coop_checkpoint, "_run_git", lambda cmd, root, **kwargs: (
                subprocess.CompletedProcess(cmd, 128, answer, "index.lock: File exists") if broken_step in cmd
                else run(cmd, root, **kwargs)))
            [refused] = coop_checkpoint.checkpoint_commit_coop_roots(data, "root1")
        assert not refused["committed"] and "index.lock" in refused["error"] and not refused["skipped_sensitive"], refused
        assert "paid-work.txt" not in committed()

    [receipt] = coop_checkpoint.checkpoint_commit_coop_roots(data, "root1")
    assert receipt["committed"] and {row["path"] for row in receipt["skipped_sensitive"]} == set(keys), receipt
    assert committed().isdisjoint(keys) and ordinary <= committed()
    [again] = coop_checkpoint.checkpoint_commit_coop_roots(data, "root1")  # the keys alone are left: nothing went wrong
    assert not again["committed"] and "error" not in again and len(again["skipped_sensitive"]) == len(keys), again


def test_checkpoint_before_a_first_commit_leaves_a_key_out(tmp_path, monkeypatch):
    from ouroboros.coop_checkpoint import checkpoint_commit_coop_roots

    data, tree = _dirty_coop_tree(tmp_path, monkeypatch)
    subprocess.run(["git", "checkout", "-q", "--orphan", "fresh"], cwd=str(tree), check=True)
    (tree / ".env").write_text("TOKEN=1\n", encoding="utf-8")
    [receipt] = checkpoint_commit_coop_roots(data, "root1")
    assert receipt["committed"] and [row["path"] for row in receipt["skipped_sensitive"]] == [".env"], receipt
    assert _porcelain(tree).split() == ["??", ".env"]
