"""Review checkouts nothing could retire (owner 3A).

C8: an isolated checkout (``state/review_checkouts/<token>/repo``) that its wave kept for open custody,
or that a crash left, is retired on the 600 s custody pass once no review can still read it: a marked
one (``checkout.json``) when its task is terminal and not live, no active review custody names its
round, no live review operation runs for the task and no retained seat checks from it; an unmarked
older one under the same conditions only past the GC retention wait and only when a recorded round
names its task. C9: a dead controller's open review pointer is removed by the maintenance pass, never
settled; a live controller keeps it.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from ouroboros import obligations, review_checking_prune as rp, review_operation
from ouroboros.force_remove import force_rmtree
from ouroboros.review_copy_write import OWNED_STOP_EXIT
from ouroboros.startup_migrations import prepare_startup_state
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.tools.review_subject import CHECKOUT_MARKER, ReviewSubjectSpec, checkout_token, isolated_checkout
from tests._slow_git import posix_git, slow_git  # noqa: F401
from tests._task_controls import (ENDINGS, LETTERS, ask_to_stop, copies_recorded, end_the_work, forget, last_turn_asked,
                                  running)

TASK = "t-reviewer"
RETRY_KEY = "review:round-1"


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def _registered(repo) -> set:
    """The worktree paths Git registers for REPO, as paths: Git prints them with forward slashes on Windows."""
    lines = _git(repo, "worktree", "list", "--porcelain").splitlines()
    return {pathlib.Path(line[len("worktree "):]) for line in lines if line.startswith("worktree ")}


def _rewrite(path: pathlib.Path, data: bytes) -> None:
    """Rewrite a file in place. Git for Windows hides a ``.git`` it creates, and Windows refuses a
    create-always open (``write_text``/``write_bytes``) of a hidden file with EACCES."""
    with path.open("r+b") as handle:
        handle.write(data)
        handle.truncate()


def _repo(path):
    path.mkdir(parents=True)
    _git(path, "init", "-q")
    # The blob is b"two\n" and a checkout of it holds exactly those bytes: on Windows a text-mode write would add
    # "\r" and ``core.autocrlf`` would convert the line end on checkout.
    for key, value in (("user.email", "t@example.com"), ("user.name", "t"), ("commit.gpgsign", "false"),
                       ("core.autocrlf", "false")):
        _git(path, "config", key, value)
    (path / "a.txt").write_bytes(b"one\n")
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", "base")
    (path / "a.txt").write_bytes(b"two\n")
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", "proposal")
    return path


def _dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def _alive_controller() -> dict:
    from ouroboros.platform_layer import process_start_time

    return {"pid": os.getppid(), "birth": process_start_time(os.getppid()), "session": "another-process"}


@pytest.fixture
def subject(tmp_path):
    """A prepared data root, a foreign repository with a proposal, and a reviewer task context."""
    data = tmp_path / "data"
    prepare_startup_state(data)
    repo = _repo(tmp_path / "subject")
    system = _repo(tmp_path / "system")
    ctx = SimpleNamespace(repo_dir=str(system), drive_root=str(data), task_id=TASK, task_metadata=None)
    spec = ReviewSubjectSpec(root_kind="active_workspace", root=str(repo), kind="base..head", base="HEAD~1",
                             head="HEAD", governance_root=str(system), surface="change")
    return SimpleNamespace(data=data.resolve(), repo=repo, ctx=ctx, spec=spec,
                           name=checkout_token(RETRY_KEY, task_id=TASK))


def _retain(subject, *, task_status="completed"):
    """The wave of TASK's round exits with custody open: its checkout stays, marked."""
    with isolated_checkout(subject.ctx, subject.spec, retain=lambda: {"seats": ["late seat"]},
                           token=lambda _identity: subject.name) as frozen:
        checkout = pathlib.Path(frozen.checkout)
    write_task_result(subject.data, TASK, task_status, result="done")
    assert checkout.is_dir() and len(_git(subject.repo, "worktree", "list").splitlines()) == 2
    return checkout.parent


def _attempt(subject, status):
    """One review-state attempt row of TASK's round (``reviewing`` keeps custody active)."""
    path = subject.data / "state" / "advisory_review.json"
    path.write_text(json.dumps({"attempts": [{"task_id": TASK, "review_retry_key": RETRY_KEY, "status": status,
                                              "tool_name": "review_change", "repo_key": "subject",
                                              "ts": "2026-10-17T00:00:00+00:00"}]}), encoding="utf-8")


def _prune(subject, live=()):
    return rp.prune_review_checkouts(subject.data, set(live))


def test_the_marker_names_the_task_and_a_reused_checkout_keeps_it(subject):
    entry = _retain(subject)
    marker = json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))
    assert marker["task_id"] == TASK and marker["schema_version"] == 1 and marker["created_at"]
    with isolated_checkout(subject.ctx, subject.spec, retain=lambda: {"seats": ["late seat"]},
                           token=lambda _identity: subject.name) as again:  # a rejoin reads it in place
        assert pathlib.Path(again.checkout).parent == entry
    assert json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8")) == marker


def test_a_marked_checkout_no_review_can_read_is_removed_and_its_worktree_pruned(subject):
    entry = _retain(subject)
    report = _prune(subject)
    assert not entry.exists() and report["checkouts_removed"] == 1, report
    assert len(_git(subject.repo, "worktree", "list").splitlines()) == 1, "the subject's worktree entry is pruned"


def test_the_registration_and_detached_checkout_agree_on_an_admin_parent_alias(subject):
    """Git's forward pointer may spell the registry through an alias, but its last component may not be a link."""
    from ouroboros.tools.review_checkout import _checkout_marker, _detached_finished
    from ouroboros.worktree_removal import worktree_gitdir, worktree_registration_identity

    alias = subject.repo.with_name("checkout-parent-alias")
    try:
        alias.symlink_to(subject.repo, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks unavailable")
    entry = _retain(subject)
    checkout, common, marker = entry / "repo.noindex", subject.repo / ".git", _checkout_marker(entry)
    gitfile = checkout / ".git"
    original = gitfile.read_bytes()
    admin = worktree_gitdir(checkout).resolve(strict=True)
    original_identity = worktree_registration_identity(common, checkout)
    assert original_identity[0] == str(admin)
    stashed = admin.with_name("fixture-retained-admin")
    try:
        _rewrite(gitfile, os.fsencode(f"gitdir: {alias / '.git' / 'worktrees' / admin.name}\n"))
        assert worktree_registration_identity(common, checkout) == original_identity
        assert not _detached_finished(checkout, marker, common), "the recorded admin still exists"
        admin.rename(stashed)
        assert _detached_finished(checkout, marker, common) and _detached_finished(checkout, marker, None)

        admin.symlink_to(stashed, target_is_directory=True)
        with pytest.raises(ValueError, match="not a directory"):
            worktree_registration_identity(common, checkout)
        assert not _detached_finished(checkout, marker, common)
        admin.unlink()
        _rewrite(gitfile, b"invalid Git forward pointer\n")
        assert not _detached_finished(checkout, marker, common)
    finally:
        _rewrite(gitfile, original)
        if admin.is_symlink():
            admin.unlink()
        if stashed.is_dir():
            stashed.rename(admin)


@pytest.mark.parametrize("hold", ["task_live", "seat_checking", "operation_live"])
def test_a_checkout_a_review_may_still_read_stays(subject, hold):
    entry = _retain(subject, task_status="running" if hold == "task_running" else "completed")
    live = {TASK} if hold == "task_live" else set()
    if hold == "custody_active":
        _attempt(subject, "reviewing")
    elif hold == "seat_checking":
        seat = subject.data / "state" / "review_checkouts" / "seats" / "seat-1"
        (seat / "area.noindex").mkdir(parents=True)
        (seat / "checking.json").write_text(json.dumps({"task_id": TASK, "operation_id": "op-1", "source": {
            "kind": "git_tree", "root": str(entry / "repo.noindex")}}), encoding="utf-8")
    elif hold == "operation_live":
        write_task_result(subject.data, TASK, "completed", review_operations={"op-live": {
            "state": "dispatched", "surface": "multi_model_review", "retry_key": RETRY_KEY,
            "controller": _alive_controller()}})
    elif hold == "no_owner":
        marker = entry / CHECKOUT_MARKER
        marker.write_text(json.dumps({**json.loads(marker.read_text(encoding="utf-8")), "task_id": ""}),
                          encoding="utf-8")
    report = _prune(subject, live)
    assert entry.is_dir() and report["checkouts_removed"] == 0 and not report["errors"], report


@pytest.mark.parametrize("area_leaf", ["area", "area.noindex", None], ids=["legacy", "noindex", "no-area"])
def test_prune_and_free_agree_on_the_source_of_an_occupied_seat(subject, monkeypatch, area_leaf):
    from ouroboros import delegate_custody_current as current

    entry = _retain(subject)
    checkout = entry / "repo.noindex"
    home = entry.parent / "seats" / "seat-with-source-gap"
    home.mkdir(parents=True)
    record = home / "checking.json"
    marker = {"task_id": TASK, "operation_id": "op-1", "source": {"kind": "git_tree"} if area_leaf else {}}
    record.write_text(json.dumps(marker), encoding="utf-8")

    def live(_task):
        return False

    if area_leaf:
        area = home / area_leaf
        area.mkdir()
        monkeypatch.setattr(current, "task_snapshot", lambda *_: {
            "runs": {"run-active": SimpleNamespace(execution_root=str(area), terminal_state="", settled=False)}, "pending": []})
        causes = {}
        assert dict(rp.orphan_review_checkouts(subject.data, live, causes=causes))[entry] == "unreadable"
        assert causes == {entry: "review_state_unreadable"}
        assert rp.retire_orphan_checkouts(subject.data, [entry], live, lambda: False) == causes
        report = _prune(subject)
        assert report["checkouts_removed"] == 0 and report["partial"], report
        assert any(hold["class"] == "run_open" for hold in report["holds"])
        assert checkout in _registered(subject.repo) and (checkout / "a.txt").read_bytes() == b"two\n"
        marker["source"]["root"] = str(subject.repo)  # the same active seat is now known to read another root
        record.write_text(json.dumps(marker), encoding="utf-8")

    assert dict(rp.orphan_review_checkouts(subject.data, live))[entry] == "offer"
    report = rp.prune_review_checkouts(subject.data, set(), views_since=0.0)  # reads the no-area marker too
    assert report["checkouts_removed"] == 1 and not report.get("partial") and not report["errors"], report
    assert not entry.exists() and checkout not in _registered(subject.repo)
    if area_leaf:
        assert area.is_dir(), "learning where the active seat reads did not release its area"


@pytest.mark.parametrize("probe_result, expected", [(True, "in_use"), (False, "offer"), (None, "in_use")])
def test_orphan_checkout_unknown_liveness_is_not_reported_as_live(subject, probe_result, expected):
    """An unknown census is distinct from a live owner and is sampled only once."""
    entry = _retain(subject)
    calls = []

    def live(task_id):
        calls.append(task_id)
        return probe_result

    causes = {}
    verdict = dict(rp.orphan_review_checkouts(subject.data, live, homes=[], causes=causes))[entry]
    assert verdict == expected and calls == [TASK], (verdict, calls, causes)
    if probe_result is not False:
        cause = "liveness_unknown" if probe_result is None else "task_live"
        assert causes[entry] == cause
        calls.clear()
        outcome = rp.retire_orphan_checkouts(subject.data, [entry], live, lambda: False)
        assert outcome[entry] == cause and calls == [TASK]
    assert entry.is_dir()


@pytest.mark.parametrize("failure, expected", [("marker", "marker_unreadable"),
                                                ("store", "store_busy"),
                                                ("result", "task_result_unreadable")])
def test_orphan_checkout_preview_and_run_keep_the_read_failure_boundary(subject, monkeypatch, failure, expected):
    """A checkout stays, while Storage receives the source-specific reason that blocked its proof."""
    entry = _retain(subject)
    monkeypatch.setattr(rp, "is_kept", lambda *_args, **_kwargs: False)
    if failure == "marker":
        (entry / CHECKOUT_MARKER).write_text("{torn", encoding="utf-8")
    else:
        from ouroboros import task_results
        from ouroboros.store import StoreBusy

        error = StoreBusy("busy") if failure == "store" else ValueError("torn result")
        monkeypatch.setattr(task_results, "load_task_result", lambda *args, **kwargs: (_ for _ in ()).throw(error))
    causes = {}
    listed = dict(rp.orphan_review_checkouts(subject.data, lambda _task: False, homes=[], causes=causes))
    assert listed[entry] in {"in_use", "unreadable"} and causes[entry] == expected
    outcome = rp.retire_orphan_checkouts(subject.data, [entry], lambda _task: False, lambda: False)
    assert outcome[entry] == expected and entry.is_dir()


def test_an_unmarked_checkout_goes_only_past_the_wait_when_a_recorded_round_names_its_task(subject):
    entry = _retain(subject)
    (entry / CHECKOUT_MARKER).unlink()  # made by a body before the marker
    assert _prune(subject)["checkouts_removed"] == 0 and entry.is_dir(), "no recorded round: owner unknown"
    _attempt(subject, "succeeded")
    assert _prune(subject)["checkouts_removed"] == 0 and entry.is_dir(), "younger than the retention wait"
    later = rp.prune_review_checkouts(subject.data, set(), now=time.time() + 30 * 86400)  # the wait has passed
    assert later["checkouts_removed"] == 1 and not entry.exists(), later


@pytest.mark.parametrize("seat", ["late_settled_token", "in_flight", "adviser_running"])
def test_a_settled_reviewer_row_keeping_its_start_token_no_longer_holds_its_checkout(subject, seat):
    """#2710, the live shape (225 of 287 held checkouts on 03.11): a reviewer row that settled late yet kept its start
    token holds nothing, so its round's checkout goes once its task ended; a reviewer still in flight, or a running
    additional adviser beside the settled seat, keeps it."""
    entry = _retain(subject)
    settled = {"slot_id": "s1", "operation_id": "op-1", "status": "ok", "operation_state": "late_settled",
               "late_result_pending": False, "pending_invocation_id": "inv-1"}
    running = {**settled, "status": "error", "operation_state": "in_flight", "late_result_pending": True}
    adviser = {**running, "slot_id": "a1", "operation_id": "op-a1", "pending_invocation_id": "inv-a1",
               "review_plan": {"additional": True}}
    rows = {"late_settled_token": [settled], "in_flight": [running], "adviser_running": [settled, adviser]}[seat]
    (subject.data / "state" / "advisory_review.json").write_text(json.dumps({"attempts": [{
        "task_id": TASK, "review_retry_key": RETRY_KEY, "status": "reviewed", "tool_name": "review_change",
        "repo_key": "subject", "paid": True, "ts": "2026-10-17T00:00:00+00:00", "triad_raw_results": rows}]}),
        encoding="utf-8")
    report = _prune(subject)
    if seat == "late_settled_token":
        assert not entry.exists() and report["checkouts_removed"] == 1, report
    else:
        assert entry.is_dir() and report["checkouts_removed"] == 0 and not report["errors"], report


def test_an_unreadable_review_state_removes_no_checkout(subject):
    entry = _retain(subject)
    (subject.data / "state" / "advisory_review.json").write_text("{torn", encoding="utf-8")
    report = _prune(subject)
    assert entry.is_dir() and report["checkouts_removed"] == 0 and report["errors"], report


def test_a_dead_controllers_pointer_is_removed_never_settled(tmp_path):
    """Both directions: an open pointer whose controller is proven dead is removed (the retired task
    acceptance's open pointer too: nothing settles it any more), a live controller's stays, and a closed
    pointer is history the pass never touches."""
    prepare_startup_state(tmp_path)
    dead = {"pid": _dead_pid(), "birth": "gone", "session": "gone"}
    pointers = {owner: {"state": state, "surface": surface, "retry_key": f"{surface}:{owner}", "controller": controller}
                for owner, surface, state, controller in (
                    ("op-dead", "multi_model_review", "dispatched", dead),
                    ("op-live", "plan_review", "dispatched", _alive_controller()),
                    ("op-acceptance", "task_acceptance", "retained", dead),
                    ("op-closed", "task_acceptance", "closed", dead))}
    write_task_result(tmp_path, TASK, "completed", result="done", review_operations=pointers)
    assert obligations.review_collection_pending(load_task_result(tmp_path, TASK)), "an open liveness pointer is found"

    report = review_operation.retire_dead_review_pointers(tmp_path)
    assert report["retired"] == [{"task_id": TASK, "owner_id": "op-dead"},
                                 {"task_id": TASK, "owner_id": "op-acceptance"}], report
    left = load_task_result(tmp_path, TASK)["review_operations"]
    assert set(left) == {"op-live", "op-closed"}, "a live controller keeps its pointer, a closed one stays history"
    assert left["op-closed"] == pointers["op-closed"]
    assert review_operation.retire_dead_review_pointers(tmp_path)["retired"] == []
    assert obligations.review_collection_pending(load_task_result(tmp_path, TASK)), "the live pointer still holds"


def test_a_row_an_older_body_flagged_with_nothing_open_is_written_back_and_packs(tmp_path):
    """Both directions: a terminal row whose stored review_collection_pending is 1 only because an older body
    flagged it for its acceptance collection (here a closed acceptance pointer) is written back to 0 by one
    pass, its body untouched; a row with an open live pointer keeps its 1."""
    from ouroboros import store

    prepare_startup_state(tmp_path)
    closed = {"op-closed": {"state": "closed", "surface": "task_acceptance", "retry_key": "task_acceptance:closed",
                            "controller": {"pid": _dead_pid(), "birth": "gone", "session": "gone"}}}
    live = {"op-live": {"state": "dispatched", "surface": "plan_review", "retry_key": "plan_review:live",
                        "controller": _alive_controller()}}
    write_task_result(tmp_path, "old-flag", "completed", result="done", review_operations=closed)
    write_task_result(tmp_path, "open-review", "completed", result="done", review_operations=live)
    with store.open_store(tmp_path, write=True) as txn:  # the column as the older body derived it
        txn.conn.execute("UPDATE tasks SET review_collection_pending=1 WHERE task_id='old-flag'")

    def column(task):
        with store.open_store(tmp_path, write=False) as txn:
            return txn.row(task, "review_collection_pending")

    assert (column("old-flag"), column("open-review")) == (1, 1)
    report = review_operation.retire_dead_review_pointers(tmp_path)
    assert report["reclassified"] == ["old-flag"] and report["retired"] == [], report
    assert (column("old-flag"), column("open-review")) == (0, 1)
    assert review_operation.retire_dead_review_pointers(tmp_path)["reclassified"] == []
    assert load_task_result(tmp_path, "old-flag")["review_operations"] == closed


def test_checkout_retirement_targets_only_its_registration_and_keeps_an_offline_owner_worktree(subject):
    entry = _retain(subject)
    offline = subject.repo.parent / "owners-offline-checkout"
    _git(subject.repo, "worktree", "add", "--detach", str(offline), "HEAD")
    offline.rename(offline.with_name("temporarily-unmounted"))
    before = _registered(subject.repo)
    assert offline in before and entry / "repo.noindex" in before

    report = _prune(subject)
    after = _registered(subject.repo)
    assert report["checkouts_removed"] == 1 and not entry.exists(), report
    assert entry / "repo.noindex" not in after
    assert offline in after, "another owner's unavailable checkout must retain its registration"


def test_checkout_retirement_keeps_a_git_locked_checkout_until_its_registration_can_be_removed(subject, monkeypatch):
    from ouroboros import server_maintenance as sm

    entry = _retain(subject)
    _git(subject.repo, "worktree", "lock", "--reason", "reader retains this copy", str(entry / "repo.noindex"))
    causes = {}
    assert dict(rp.orphan_review_checkouts(subject.data, lambda _: False, homes=[], causes=causes))[entry] == "in_use"
    assert causes == {entry: "checkout_git_locked"}
    assert rp.retire_orphan_checkouts(subject.data, [entry], lambda _: False, lambda: False) == causes
    with pytest.raises(subprocess.CalledProcessError) as refusal:
        _git(subject.repo, "worktree", "remove", "--force", str(entry / "repo.noindex"))
    message = refusal.value.stderr.strip()
    assert "reader retains this copy" in message
    monkeypatch.setattr(sm, "DATA_DIR", subject.data)
    monkeypatch.setattr(sm, "_REVIEW_VIEWS_OWED", [False])
    monkeypatch.setattr(sm, "_startup_live_task_ids", lambda *_args, **_kwargs: set())
    sm._prune_review_checkouts()
    events = [json.loads(line) for line in (subject.data / "logs" / "events.jsonl").read_text().splitlines()]
    report = [event for event in events if event["type"] == "review_checkout_prune"][-1]["report"]
    [error] = report["errors"]
    assert entry.name in error and "Git keeps the worktree registered, locked (reader retains this copy)" in error
    assert report["checkouts_removed"] == 0
    assert (entry / "repo.noindex" / "a.txt").read_text() == "two\n"
    _git(subject.repo, "worktree", "unlock", str(entry / "repo.noindex"))
    assert dict(rp.orphan_review_checkouts(subject.data, lambda _: False, homes=[]))[entry] == "offer"
    report = _prune(subject)
    assert not report["errors"] and report["checkouts_removed"] == 1 and not entry.exists()


@pytest.mark.parametrize("name", ["repo.noindex", "repo"])
def test_free_reads_the_registration_lock_of_a_finished_checkout_moved_outside_its_token(subject, monkeypatch, name):
    from ouroboros import worktree_removal
    from ouroboros.tools import review_checkout
    from ouroboros.tools.review_subject import restore_released_subject

    if name == "repo":  # Continue restores a recorded legacy address and writes the current finished marker.
        entry = subject.data / "state" / "review_checkouts" / subject.name
        tree = _git(subject.repo, "rev-parse", "HEAD^{tree}")
        mapping = {"root": str(entry / name), "owner_task": TASK, "subject": _recorded(subject, tree)}
        assert restore_released_subject(subject.data, mapping) is True
        write_task_result(subject.data, TASK, "completed", result="done")
    else:
        entry = _retain(subject)
    checkout = entry / name
    marker_path = entry / CHECKOUT_MARKER
    marker = marker_path.read_bytes()
    finished_marker = json.loads(marker)
    assert "writer_checkout" not in finished_marker
    folder, admin_name = finished_marker["finished_checkout"]
    assert pathlib.Path(folder[0]) == checkout
    admin = pathlib.Path(admin_name)
    original = (checkout / "a.txt").read_bytes()
    moved = subject.repo.parent / "moved-review-checkout"
    _git(subject.repo, "worktree", "lock", "--reason", "owner retains this checkout", str(checkout))
    checkout.rename(moved)  # only the folder moved; Git still registers its old address
    assert not (entry / "repo").exists() and not (entry / "repo.noindex").exists()
    assert checkout in _registered(subject.repo) and (admin / "locked").is_file()

    def live(_task):
        return False

    def no_git_or_walk(*_args, **_kwargs):
        pytest.fail("Free must read only the recorded registration")

    def preview(causes):
        with monkeypatch.context() as reads:
            reads.setattr(worktree_removal, "_registry_entries", no_git_or_walk)
            reads.setattr(review_checkout, "_git_run", no_git_or_walk)
            reads.setattr(review_checkout, "_git_bytes", no_git_or_walk)
            return dict(rp.orphan_review_checkouts(subject.data, live, causes=causes))[entry]

    causes = {}
    assert preview(causes) == "in_use" and causes == {entry: "checkout_git_locked"}
    assert rp.retire_orphan_checkouts(subject.data, [entry], live, lambda: False) == causes
    assert marker_path.read_bytes() == marker and (admin / "locked").is_file()

    other = entry / ("repo" if name == "repo.noindex" else "repo.noindex")
    other.mkdir()
    conflict = {}
    assert preview(conflict) == "in_use" and conflict == {entry: "checkout_ownership_unproven"}
    assert rp.retire_orphan_checkouts(subject.data, [entry], live, lambda: False) == conflict
    assert marker_path.read_bytes() == marker and (admin / "locked").is_file()
    other.rmdir()

    _git(subject.repo, "worktree", "unlock", str(checkout))
    assert preview({}) == "offer"
    assert rp.retire_orphan_checkouts(subject.data, [entry], live, lambda: False) == {entry: ""}
    assert not entry.exists() and not admin.exists() and checkout not in _registered(subject.repo)
    assert (moved / "a.txt").read_bytes() == original


@pytest.mark.parametrize("replacement", [False, True], ids=["deleted", "recloned"])
def test_checkout_of_a_deleted_subject_retires_only_after_review_custody_ends(subject, replacement):
    entry = _retain(subject)
    force_rmtree(subject.repo)  # its Git objects are read-only (Windows refuses a plain rmtree)
    assert not subject.repo.exists()
    if replacement:
        _repo(subject.repo)  # the new repository has no registration for this old checkout
    _attempt(subject, "reviewing")
    held = _prune(subject)
    assert held["checkouts_kept"] == 1 and not held["errors"] and entry.is_dir(), held

    _attempt(subject, "succeeded")
    assert dict(rp.orphan_review_checkouts(subject.data, lambda _: False, homes=[]))[entry] == "offer"
    report = _prune(subject)
    assert not report["errors"] and report["checkouts_removed"] == 1 and not entry.exists(), report
    if replacement:
        assert len(_git(subject.repo, "worktree", "list").splitlines()) == 1
        assert (subject.repo / "a.txt").read_text() == "two\n"


@pytest.mark.parametrize("damage", ["common_dir", "git_pointer"])
def test_existing_broken_git_metadata_keeps_the_checkout_and_reports_the_git_error(subject, damage):
    entry = _retain(subject)
    gitfile = entry / "repo.noindex" / ".git"
    registration = pathlib.Path(gitfile.read_text().removeprefix("gitdir: ").strip())
    metadata = registration / "commondir" if damage == "common_dir" else gitfile
    original = metadata.read_bytes()
    _rewrite(metadata, b"unavailable-metadata\n")
    with pytest.raises(subprocess.CalledProcessError) as refusal:
        _git(entry / "repo.noindex", "rev-parse", "--git-common-dir")

    causes = {}
    assert dict(rp.orphan_review_checkouts(subject.data, lambda _: False, homes=[], causes=causes))[entry] == "in_use"
    assert causes[entry] == "checkout_ownership_unproven"
    report = _prune(subject)
    assert report["errors"] == [f"{entry.name}: Git common directory unavailable: {refusal.value.stderr.strip()}"]
    assert report["checkouts_removed"] == 0 and (entry / "repo.noindex" / "a.txt").read_text() == "two\n"
    assert registration.is_dir(), "a Git refusal alone does not prove the registration is gone"
    _rewrite(metadata, original)
    report = _prune(subject)
    assert not report["errors"] and report["checkouts_removed"] == 1 and not entry.exists(), report


def test_published_rejoin_custody_keeps_the_copy_and_a_retired_rejoin_rebuilds_the_frozen_tree(subject, monkeypatch):
    entry = _retain(subject)
    with isolated_checkout(subject.ctx, subject.spec, retain=lambda: {"seats": ["rejoined"]},
                           token=lambda _identity: subject.name) as rejoined:
        _attempt(subject, "reviewing")  # published before the retirement judgment
        report = _prune(subject)
        assert report["checkouts_removed"] == 0 and report["checkouts_kept"] == 1, report
        assert report["holds"] == [{"class": "review_custody_active", "count": 1, "example": entry.name}]
        causes = {}
        assert dict(rp.orphan_review_checkouts(subject.data, lambda _: False, causes=causes))[entry] == "in_use"
        assert causes == {entry: "review_custody_active"}
        from ouroboros import server_maintenance as sm
        monkeypatch.setattr(sm, "DATA_DIR", subject.data)
        monkeypatch.setattr(sm, "_REVIEW_VIEWS_OWED", [False])
        monkeypatch.setattr(sm, "_startup_live_task_ids", lambda *_a, **_kw: set())
        sm._prune_review_checkouts()
        events = [json.loads(line) for line in (subject.data / "logs/events.jsonl").read_text().splitlines()]
        recorded = [event for event in events if event["type"] == "review_checkout_prune"][-1]["report"]
        assert recorded["holds"] == report["holds"] and recorded["checkouts_removed"] == 0
        assert pathlib.Path(rejoined.checkout) == entry / "repo.noindex"
        assert (entry / "repo.noindex" / "a.txt").read_text() == "two\n"
        tree = rejoined.tree_sha
    _attempt(subject, "succeeded")
    assert _prune(subject)["checkouts_removed"] == 1 and not entry.exists()
    with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name) as rebuilt:
        assert pathlib.Path(rebuilt.checkout) == entry / "repo.noindex"
        assert (entry / "repo.noindex" / "a.txt").read_text() == "two\n"
        assert rebuilt.tree_sha == tree == _git(rebuilt.checkout, "write-tree")
    assert not entry.exists()


def _add_ends(monkeypatch, calls, *, timeout: bool):
    """#2602 fault injection at the subprocess seam: ``worktree add`` either ends unconfirmed (it ran, Git's
    ``locked``=initializing restored as a killed add leaves it, then TimeoutExpired) or is refused outright."""
    from ouroboros import work_domain

    real = work_domain.run

    def run(cmd, **kwargs):
        words = [str(word) for word in cmd]
        calls.append(words[1:3])
        if words[1:3] != ["worktree", "add"]:
            return real(cmd, **kwargs)
        if not timeout:
            return subprocess.CompletedProcess(words, 128, b"", b"fatal: invalid reference")
        real(cmd, **kwargs)
        common = pathlib.Path(_git(kwargs["cwd"], "rev-parse", "--path-format=absolute", "--git-common-dir"))
        for registration in (common / "worktrees").iterdir():
            (registration / "locked").write_text("initializing", encoding="utf-8")
        raise subprocess.TimeoutExpired(words, 300)
    monkeypatch.setattr(work_domain, "run", run)


def _wave(subject):
    with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name):
        pytest.fail("no wave reads an unprepared checkout")


def test_a_checkout_cut_off_while_writing_files_holds_the_round_without_a_permanent_git_lock(subject, monkeypatch):
    """#5070: files are written after the registration's ``initializing`` lock is gone; ``materializing`` still holds
    the round and retirement, even with a valid ``.git`` and an unlocked registration."""
    from ouroboros import work_domain
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed

    real = work_domain.run

    def run(cmd, **kwargs):
        if str(cmd[1]) == "read-tree":
            raise subprocess.TimeoutExpired(cmd, 300)
        return real(cmd, **kwargs)
    monkeypatch.setattr(work_domain, "run", run)
    entry = subject.data / "state" / "review_checkouts" / subject.name
    with pytest.raises(CheckoutPreparationUnconfirmed, match="files could not be written: TimeoutExpired") as first:
        _wave(subject)
    assert "Git registration registered)" in str(first.value), first.value
    assert json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))["preparing"] is True
    with pytest.raises(CheckoutPreparationUnconfirmed, match="records a preparation begun at"):
        _wave(subject)
    (entry / "repo.noindex" / "still-writing").write_bytes(b"a read-tree child may still write here")
    write_task_result(subject.data, TASK, "completed", result="done")
    report = _prune(subject)
    assert report["checkouts_removed"] == 0 and not report["errors"], report
    assert report["holds"] == [{"class": "preparation_unconfirmed", "count": 1, "example": entry.name}]
    assert (entry / "repo.noindex" / "still-writing").read_bytes() == b"a read-tree child may still write here"
    assert entry / "repo.noindex" in _registered(subject.repo)
    assert json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))["materializing"] is True
    assert rp._remove_checkout(entry).endswith("file materialization whose end no wave confirmed")
    _git(subject.repo, "worktree", "remove", "--force", str(entry / "repo.noindex"))
    force_rmtree(entry)
    assert entry / "repo.noindex" not in _registered(subject.repo)


@posix_git
def test_a_shared_copy_written_past_the_old_five_minute_limit_is_ready(subject, slow_git):  # noqa: F811
    slow_git.lasting(400)
    with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name) as frozen:
        assert slow_git.writing and _git(frozen.checkout, "write-tree") == frozen.tree_sha
        assert (pathlib.Path(frozen.checkout) / "a.txt").read_bytes() == b"two\n"


@posix_git
@pytest.mark.parametrize("ending", ENDINGS)
def test_a_pooled_works_ending_stops_the_shared_copy_and_the_same_round_prepares_again(
        subject, monkeypatch, slow_git, ending):  # noqa: F811
    """#5070: an ordinary pooled worker hears here what it hears while it waits for a reviewer's answer. Git and the
    process it started are gone, the marker says so, nobody waited for the partial copy's removal, and Wrap up still
    lies in the mailbox for the work's last turn."""
    from ouroboros.platform_layer import pid_provably_gone
    from ouroboros.tools import review_checkout, shell_process

    calls, real, (cause, outcome) = [], review_checkout._checkout_git, ENDINGS[ending]

    def recorded(repo, args, **options):
        calls.append(list(args))
        return real(repo, args, **options)
    monkeypatch.setattr(review_checkout, "_checkout_git", recorded)
    write_task_result(subject.data, TASK, "running", root_task_id=TASK)
    slow_git.mode("waiting")
    entry = subject.data / "state" / "review_checkouts" / subject.name
    with running(subject.ctx, subject.data, TASK) as waiter:
        slow_git.once_writing(lambda: end_the_work(ending, waiter, monkeypatch))
        with pytest.raises(shell_process.CommandStopped if outcome == "stopped" else review_checkout.CheckoutTimeOver) as ended:
            _wave(subject)
    if outcome == "time_over":
        from ouroboros.review_copy_write import TIME_WORDS

        assert TIME_WORDS[cause] in str(ended.value) and "live index" not in str(ended.value)
    assert all(pid_provably_gone(pid) for pid in slow_git.pids())
    assert ["worktree", "remove"] not in [args[:2] for args in calls] and (entry / "repo.noindex" / "a.txt").is_file()
    assert json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8")).get("materializing") is not True
    [copy] = copies_recorded(subject.data)
    assert (copy["outcome"], copy["cause"], copy["task_id"]) == (outcome, cause, TASK)
    assert last_turn_asked(subject.data, TASK) is (ending in LETTERS)
    forget(subject.data, subject.ctx)
    slow_git.mode("plain")
    with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name) as frozen:
        assert _git(frozen.checkout, "write-tree") == frozen.tree_sha
    assert copies_recorded(subject.data)[-1]["outcome"] == "ready"


@posix_git
@pytest.mark.parametrize("ending", [None, "stop", "deadline"])
def test_a_work_that_ends_as_git_fails_is_not_answered_as_a_copy_that_could_not_be_made(
        subject, monkeypatch, slow_git, ending):  # noqa: F811
    from ouroboros.tools import review_checkout, shell_process

    entry = subject.data / "state" / "review_checkouts" / subject.name
    slow_git.mode("failing")
    refusal = {None: review_checkout.StagedDiffUnavailable, "stop": shell_process.CommandStopped,
               "deadline": review_checkout.CheckoutTimeOver}[ending]
    with running(subject.ctx, subject.data, TASK) as waiter:
        control = waiter.control_reason

        def asked(**options):  # the work ends in the moment in which Git gives up
            if ending and slow_git.writing:
                end_the_work(ending, waiter, monkeypatch)
            return control(**options)
        monkeypatch.setattr(waiter, "control_reason", asked)
        with pytest.raises(refusal) as ended:
            _wave(subject)
    assert (type(ended.value) is refusal) and entry.exists() is bool(ending), "only a failed copy is removed at once"
    if ending:
        assert json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))["materializing"] is False


def test_a_signalled_add_that_registered_its_copy_before_stop_can_be_retried(subject, monkeypatch):
    """A work domain may return a negative status with both exits confirmed just as the author stops."""
    from ouroboros import work_domain
    from ouroboros.tools.shell_process import CommandStopped
    from ouroboros.worktree_removal import worktree_registration_identity

    entry = subject.data / "state" / "review_checkouts" / subject.name
    real = work_domain.run

    def interrupted(cmd, **kwargs):
        ended = real(cmd, **kwargs)
        if list(cmd[1:3]) == ["worktree", "add"]:
            assert ended.returncode == 0
            ask_to_stop(subject.data, TASK)
            ended.returncode = -9
            ended.backend_settled = ended.cli_settled = True
        return ended

    with monkeypatch.context() as patch, running(subject.ctx, subject.data, TASK):
        patch.setattr(work_domain, "run", interrupted)
        with pytest.raises(CommandStopped):
            _wave(subject)
    saved = json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))
    proof = worktree_registration_identity(pathlib.Path(saved["writer_common"][0]), entry / "repo.noindex")
    assert proof and saved["writer_registration"] == proof and not saved["materializing"]
    forget(subject.data)
    with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name) as frozen:
        assert _git(frozen.checkout, "write-tree") == frozen.tree_sha


def test_an_add_that_git_refuses_as_the_work_ends_claims_nobodys_registration(subject, monkeypatch):
    """The path was taken a moment earlier: the next round keeps what it did not make."""
    from ouroboros.tools import review_checkout, shell_process

    entry = subject.data / "state" / "review_checkouts" / subject.name
    taken, seen, real = entry / "repo.noindex", [], review_checkout._checkout_git

    def add(repo, args, **options):
        if args[:2] == ["worktree", "add"] and not seen:
            seen.append(_git(subject.repo, "worktree", "add", "--detach", str(taken), "HEAD"))
            ask_to_stop(subject.data, TASK)
        return real(repo, args, **options)
    monkeypatch.setattr(review_checkout, "_checkout_git", add)
    with running(subject.ctx, subject.data, TASK), pytest.raises(shell_process.CommandStopped):
        _wave(subject)
    assert json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))["writer_registration"] == []
    forget(subject.data)
    with pytest.raises(review_checkout.CheckoutPreparationUnconfirmed, match="registration no longer matches"):
        _wave(subject)
    assert (taken / "a.txt").is_file() and taken in _registered(subject.repo)


@pytest.mark.parametrize("ending", [None, *ENDINGS])
def test_a_work_that_ended_while_reviewers_read_leaves_its_copy_to_the_retirement_pass(subject, monkeypatch, ending):
    """The removal can last five minutes on a loaded disk, longer than a Wrap up leaves for the last answer."""
    from ouroboros.tools import review_checkout

    removals, real = [], review_checkout._checkout_git
    monkeypatch.setattr(review_checkout, "_checkout_git", lambda repo, args, **options: (
        "remove" in args and removals.append(options["timeout"])) or real(repo, args, **options))
    write_task_result(subject.data, TASK, "running", root_task_id=TASK)
    with running(subject.ctx, subject.data, TASK) as waiter:
        with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name) as frozen:
            if ending:
                end_the_work(ending, waiter, monkeypatch)
        entry = pathlib.Path(frozen.checkout).parent
        assert (entry.exists(), removals) == ((True, []) if ending else (False, [300]))
    if ending:
        forget(subject.data)
        write_task_result(subject.data, TASK, "completed", result="done")
        assert _prune(subject)["checkouts_removed"] == 1 and not entry.exists()


@posix_git
@pytest.mark.parametrize("system, chosen", [("macos", ""), ("macos", "3"), ("another", "")])
def test_macos_writes_the_shared_copy_with_several_processes_unless_a_setting_says_how_many(
        subject, monkeypatch, slow_git, system, chosen):  # noqa: F811
    from ouroboros.platform_layer import IS_MACOS

    if chosen:
        _git(subject.repo, "config", "checkout.workers", chosen)
    if IS_MACOS is not (system == "macos"):
        monkeypatch.setattr("ouroboros.review_copy_write.IS_MACOS", system == "macos")
    with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name) as frozen:
        assert _git(frozen.checkout, "write-tree") == frozen.tree_sha
    assert slow_git.workers == (chosen or (str(min(8, os.cpu_count() or 1)) if system == "macos" else ""))


def test_a_stop_between_two_clones_settles_the_shared_copys_marker_and_the_same_round_is_cloned_whole(
        subject, monkeypatch, tmp_path):
    """``ready_copy`` (macOS; a plain copy stands in for the clone): no Git of ours runs between two clones, and the
    marker of a copy whose writer's end is unknown would hold the round until another boot."""
    from ouroboros import ready_copy
    from ouroboros.tools import shell_process

    if subprocess.run(["git", "var", "GIT_ATTR_GLOBAL"], capture_output=True).returncode not in (0, 1):
        pytest.skip("a Git before 2.42 does not say which attribute files it reads")
    (subject.repo / "pkg").mkdir()
    (subject.repo / "pkg" / "b.txt").write_bytes(b"b\n")
    _git(subject.repo, "config", "core.fileMode", "true")
    _git(subject.repo, "add", "-A")
    _git(subject.repo, "commit", "-qm", "a folder")
    monkeypatch.setenv("OUROBOROS_WORK_ROOT_BASIS", "home")  # as a server pins it for its workers
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(tmp_path / "copies"))
    monkeypatch.setattr(ready_copy, "IS_MACOS", True)
    entry, stopping = subject.data / "state" / "review_checkouts" / subject.name, [True]

    def clone(source, target):
        shutil.copytree(source, target) if source.is_dir() else shutil.copy2(source, target)
        if stopping and target.parent.name == "repo.noindex":
            ask_to_stop(subject.data, TASK)
        return True
    monkeypatch.setattr(ready_copy, "_clone", clone)
    write_task_result(subject.data, TASK, "running", root_task_id=TASK)
    with running(subject.ctx, subject.data, TASK), pytest.raises(shell_process.CommandStopped):
        _wave(subject)
    assert sorted(os.listdir(entry / "repo.noindex")) == [".git", "a.txt"]
    assert json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))["materializing"] is False
    forget(subject.data, subject.ctx)
    stopping.clear()
    with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name) as frozen:
        assert _git(frozen.checkout, "write-tree") == frozen.tree_sha and _git(frozen.checkout, "status", "--porcelain") == "A  pkg/b.txt"
    assert [(row["outcome"], row["cloned"]) for row in copies_recorded(subject.data)] == [("stopped", False), ("ready", True)]


@posix_git
@pytest.mark.parametrize("ending", ["ready", "stop", "deadline"])
def test_replacing_a_stopped_copy_takes_the_time_git_needs_until_a_stop_or_the_deadline(
        subject, monkeypatch, slow_git, ending):  # noqa: F811
    """The removal before the second try has no five-minute end that would send the round to the live index."""
    from ouroboros.tools import review_checkout, shell_process

    calls, real = [], review_checkout._checkout_git

    def recorded(repo, args, **options):
        calls.append(" ".join(args[-4:-1] if "remove" in args else args[:1]))
        return real(repo, args, **options)
    monkeypatch.setattr(review_checkout, "_checkout_git", recorded)
    slow_git.mode("waiting")
    with running(subject.ctx, subject.data, TASK) as waiter:
        slow_git.once_writing(lambda: end_the_work("stop", waiter, monkeypatch))
        with pytest.raises(shell_process.CommandStopped):
            _wave(subject)
    forget(subject.data)
    calls.clear()
    slow_git.mode("plain")
    slow_git.looking("worktree remove")
    if ending == "ready":
        slow_git.lasting(400)
    else:
        with running(subject.ctx, subject.data, TASK) as waiter:
            slow_git.once_writing(lambda: end_the_work(ending, waiter, monkeypatch))
            with pytest.raises(shell_process.CommandStopped if ending == "stop" else review_checkout.CheckoutTimeOver) as ended:
                _wave(subject)
        assert calls == ["worktree remove --force"], "the removal itself was ended, and nothing was written after it"
        assert ending == "stop" or "the task deadline expired" in str(ended.value)
        forget(subject.data, subject.ctx)
        slow_git.looking("never")
    with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name) as frozen:
        assert _git(frozen.checkout, "write-tree") == frozen.tree_sha


@posix_git
@pytest.mark.parametrize("ending", ["seat's window", "continuation's window", "stop"])
def test_a_continued_reviewers_window_or_stop_ends_its_returned_copy_in_its_own_words(
        subject, monkeypatch, slow_git, ending):  # noqa: F811
    """Its window is not the task's deadline, and a later try puts the copy back."""
    from ouroboros import review_session_preparation as preparation
    from ouroboros.review_continuation import PREFIX
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.review_session_custody import prepare_continuation_send

    entry = _retain(subject)
    checkout, tree = entry / "repo.noindex", _git(subject.repo, "rev-parse", "HEAD^{tree}")
    _git(subject.repo, "worktree", "remove", "--force", str(checkout))
    force_rmtree(entry)
    record = {"review_subject_restore": {"root": str(checkout), "owner_task": "t-successor", "record_id": "round-1",
                                         "subject": _recorded(subject, tree)}}
    monkeypatch.setattr("ouroboros.review_ledger.load_record", lambda *_a: {
        "task_id": TASK, "subject": {"checkout": str(checkout)}, "rows": [{"slot_id": "first", "status": "responded"}]})
    deciding = SimpleNamespace(task_id="t-successor", root_task_id="t-successor", drive_root=subject.data)
    write_task_result(subject.data, deciding.task_id, "running", root_task_id=deciding.task_id)
    invocation = SimpleNamespace(operation_id=f"{PREFIX}synthetic", reviewer="Result reviewer Astra", progress=(told := []).append)
    if ending == "stop":
        slow_git.once_writing(lambda: ask_to_stop(subject.data, deciding.task_id))
    else:
        slow_git.passing(120)
    slow_git.mode("waiting")
    began = time.monotonic()
    own_window = preparation.review_first_start_window(60.0 if ending == "seat's window" else 600.0, began, time.monotonic)
    with own_window, review_operation.bind_review_operation(SimpleNamespace(continuation_author=deciding)):
        with pytest.raises(ReviewRouteUnavailable) as refused:
            prepare_continuation_send(invocation, subject.data, record, "", end=began + (
                60.0 if ending == "continuation's window" else 600.0))
    assert refused.value.code == {"seat's window": "deadline_exhausted", "stop": "review_continuation_author_fenced",
                                  "continuation's window": "continuation_window_ended"}[ending], refused.value
    assert "task deadline" not in str(refused.value) and "live index" not in str(refused.value)
    if ending == "seat's window":
        assert "the review's time ran out while the reviewer's code copy was being written" in str(refused.value)
        assert "copy is kept" in str(refused.value)
    assert ending == "stop" or len(told) == 1 and "Result reviewer Astra" in told[0], told
    assert (checkout / "a.txt").is_file()
    forget(subject.data)
    slow_git.mode("plain")
    prepare_continuation_send(invocation, subject.data, record, "")
    assert _git(checkout, "write-tree") == tree


def test_an_unconfirmed_preparation_is_left_to_its_writer_by_the_wave_a_rerun_and_retirement(subject, monkeypatch):
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed

    calls = []
    _add_ends(monkeypatch, calls, timeout=True)
    entry = subject.data / "state" / "review_checkouts" / subject.name
    with pytest.raises(CheckoutPreparationUnconfirmed, match=r"could not be created: TimeoutExpired\(\['git', 'worktree', 'add'") as first:
        _wave(subject)
    assert "folder present, .git present, Git registration registered, locked (initializing)" in str(first.value)
    assert ["worktree", "remove"] not in calls and entry / "repo.noindex" in _registered(subject.repo)
    assert json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))["preparing"] is True
    (entry / "repo.noindex" / "still-writing").write_bytes(b"a Git child may still write here")
    calls.clear()
    with pytest.raises(CheckoutPreparationUnconfirmed, match="records a preparation begun at .* whose end no wave confirmed") as refusal:
        _wave(subject)  # the same round's rerun: refused before any removal, rebuild or read
    assert "locked (initializing)" in str(refusal.value)
    assert ["worktree", "add"] not in calls and ["worktree", "remove"] not in calls
    write_task_result(subject.data, TASK, "completed", result="done")
    report = _prune(subject)
    assert report["checkouts_removed"] == 0 and not report["errors"], report
    assert report["holds"] == [{"class": "preparation_unconfirmed", "count": 1, "example": entry.name}]
    assert (entry / "repo.noindex" / "still-writing").is_file() and json.loads(
        (entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))["task_id"] == TASK


def test_a_refused_preparation_still_removes_what_it_made(subject, monkeypatch):
    from ouroboros.tools.review_binary_context import StagedDiffUnavailable
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed

    _add_ends(monkeypatch, [], timeout=False)
    with pytest.raises(StagedDiffUnavailable, match="invalid reference") as refusal:
        _wave(subject)
    assert not isinstance(refusal.value, CheckoutPreparationUnconfirmed)
    assert not (subject.data / "state" / "review_checkouts" / subject.name).exists()


@pytest.mark.parametrize("spawned", [False, True])
def test_the_local_git_runner_keeps_spawn_provenance(subject, monkeypatch, spawned):
    from ouroboros.tools import shell_process
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed, StagedDiffUnavailable

    real = shell_process.contained_popen
    entry = subject.data / "state" / "review_checkouts" / subject.name

    def launch(popen, args, **kwargs):
        if args[1:3] == ["worktree", "add"]:
            error = OSError("checkout Git launch refused")
            if spawned:  # e.g. Windows created a process but could not resume/settle it
                error.process_not_started = False
            raise error
        return real(popen, args, **kwargs)

    monkeypatch.setattr(shell_process, "contained_popen", launch)
    with pytest.raises(StagedDiffUnavailable, match="checkout Git launch refused") as failure:
        _wave(subject)
    assert isinstance(failure.value, CheckoutPreparationUnconfirmed) is spawned
    assert entry.exists() is spawned and (entry / "repo.noindex") not in _registered(subject.repo)


def test_the_checkout_populates_only_the_pinned_tree_in_its_own_domain(subject, monkeypatch):
    binary = b"\x00\xff\r\ntest\n"
    (subject.repo / "a.txt").rename(subject.repo / "moved.txt")
    (subject.repo / "payload.bin").write_bytes(binary)
    _git(subject.repo, "add", "-A")
    _git(subject.repo, "update-index", "--chmod=+x", "moved.txt")
    _git(subject.repo, "commit", "-qm", "binary, rename, mode")
    real_base, tree = _git(subject.repo, "rev-parse", "HEAD~2"), _git(subject.repo, "rev-parse", "HEAD^{tree}")
    calls = _git_calls(monkeypatch)
    from dataclasses import replace

    with isolated_checkout(subject.ctx, replace(subject.spec, base=real_base)) as frozen:
        checkout = pathlib.Path(frozen.checkout)
        assert _git(checkout, "rev-parse", "HEAD") == real_base and _git(checkout, "write-tree") == tree
        assert not (checkout / "a.txt").exists() and (checkout / "moved.txt").read_bytes() == b"two\n"
        assert _git(checkout, "ls-files", "--stage", "moved.txt").startswith("100755 ")
        assert (checkout / "payload.bin").read_bytes() == binary
    assert sum(call[:1] == ("read-tree",) for call in calls) == 1
    assert not any(call[:1] in {("apply",), ("reset",)} for call in calls)


@pytest.mark.parametrize("retire", ["retry", "background", "free", "no_git_or_producer", "replaced_registration"])
def test_a_measured_abnormal_add_releases_only_its_own_initializing_registration(subject, monkeypatch, retire):
    from dataclasses import replace

    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed
    from ouroboros.work_domain import WorkDomainRefused

    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout = entry / "repo.noindex"
    unrelated = subject.repo.parent / "another-worktree"
    _git(subject.repo, "worktree", "add", "--detach", str(unrelated), "HEAD")
    _git(subject.repo, "worktree", "lock", "--reason", "initializing", str(unrelated))
    if retire == "no_git_or_producer":
        producer = subject.repo.parent / "producer"
        _git(subject.repo, "worktree", "add", "--detach", str(producer), "HEAD")
        subject.spec = replace(subject.spec, root=str(producer))

    def abnormal(real):
        assert real().returncode == 0
        _git(subject.repo, "worktree", "lock", "--reason", "initializing", str(checkout))
        err = subprocess.SubprocessError("timed out, writer tree measured gone")
        err.tree_ended = True
        raise err

    with monkeypatch.context() as fault:
        _fault(fault, "worktree add", abnormal)
        _fault(fault, "worktree remove", _raises(WorkDomainRefused("cannot remove now")))
        with pytest.raises(CheckoutPreparationUnconfirmed, match="writer tree measured gone"):
            _wave(subject)
    marker = json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))
    assert marker["materializing"] is False and checkout in _registered(subject.repo)
    if retire == "no_git_or_producer":
        _git(subject.repo, "worktree", "remove", str(producer))
        (checkout / ".git").unlink()
    elif retire == "replaced_registration":
        _git(subject.repo, "worktree", "remove", "--force", "--force", str(checkout))
        replacement = _repo(subject.repo.parent / "replacement")
        _git(replacement, "worktree", "add", "--lock", "--reason", "initializing", "--detach", str(checkout), "HEAD")
        write_task_result(subject.data, TASK, "completed", result="done")
        report = _prune(subject)
        assert report["checkouts_removed"] == 0 and report["errors"], report
        assert checkout in _registered(replacement) and json.loads((entry / CHECKOUT_MARKER).read_bytes()) == marker
        return
    if retire == "retry":
        with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name) as frozen:
            assert pathlib.Path(frozen.checkout) == checkout and (checkout / "a.txt").read_bytes() == b"two\n"
    else:
        write_task_result(subject.data, TASK, "completed", result="done")
        assert dict(rp.orphan_review_checkouts(subject.data, lambda _: False, homes=[]))[entry] == "offer"
        if retire in {"background", "no_git_or_producer"}:
            assert _prune(subject)["checkouts_removed"] == 1
        else:
            assert rp.retire_orphan_checkouts(subject.data, [entry], lambda _task: False,
                                               lambda: False)[entry] == ""
    assert not entry.exists() and checkout not in _registered(subject.repo)
    assert unrelated in _registered(subject.repo) and "locked initializing" in _git(subject.repo, "worktree", "list", "--porcelain")


@pytest.mark.parametrize("file_arrival", ["before_registration", "after_unregister"])
def test_a_settled_failed_add_does_not_discard_unowned_files(subject, monkeypatch, file_arrival):
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed
    from ouroboros.worktree_removal import worktree_registration_identity

    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout, marker = entry / "repo.noindex", entry / CHECKOUT_MARKER
    evidence = checkout / "unowned"
    data = b"not an owned part of the failed Git checkout\n"

    def failed_add(real):
        if file_arrival == "before_registration":
            checkout.mkdir()
            evidence.write_bytes(data)
        else:
            assert real().returncode == 0
            _git(subject.repo, "worktree", "lock", "--reason", "initializing", str(checkout))
            (checkout / ".git").unlink()
        error = subprocess.SubprocessError("worktree add interrupted; writer tree measured gone")
        error.tree_ended = True
        raise error

    def repopulate(real):
        result = real()
        if result.returncode == 0:  # after exact unregistration, before token cleanup
            checkout.mkdir()
            evidence.write_bytes(data)
        return result

    _fault(monkeypatch, "worktree add", failed_add)
    if file_arrival == "after_unregister":
        _fault(monkeypatch, "worktree remove", repopulate, times=2)
    with pytest.raises(CheckoutPreparationUnconfirmed, match="writer tree measured gone"):
        _wave(subject)
    held = json.loads(marker.read_bytes())
    assert held["materializing"] is False and bool(held["writer_registration"]) == (file_arrival == "after_unregister")
    assert not (checkout / ".git").exists() and evidence.read_bytes() == data
    assert worktree_registration_identity(pathlib.Path(held["writer_common"][0]), checkout) == []
    with pytest.raises(CheckoutPreparationUnconfirmed, match="isolated checkout could not be replaced"):
        _wave(subject)
    write_task_result(subject.data, TASK, "completed", result="done")
    assert _prune(subject)["checkouts_removed"] == 0
    assert evidence.read_bytes() == data and json.loads(marker.read_bytes()) == held


def test_an_add_refused_an_existing_registration_does_not_adopt_it(subject, monkeypatch):
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed

    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout = entry / "repo.noindex"

    def conflict(real):
        _git(subject.repo, "worktree", "add", "--lock", "--reason", "initializing", "--detach", str(checkout), "HEAD")
        return real()

    calls = _fault(monkeypatch, "worktree add", conflict)
    with pytest.raises(CheckoutPreparationUnconfirmed, match="registered, locked \\(initializing\\)"):
        _wave(subject)
    write_task_result(subject.data, TASK, "completed", result="done")
    assert _prune(subject)["checkouts_removed"] == 0
    assert "worktree remove" not in calls and checkout in _registered(subject.repo)
    assert (checkout / "a.txt").read_bytes() == b"two\n"


class _Interrupted(BaseException):
    """An interruption the preparation does not catch (a signal's exception, a cancelled thread)."""


@pytest.mark.parametrize("left", ["no_git_yet", "list_unreadable", "read_tree_interrupted"])
def test_a_rerun_and_a_restore_never_remove_or_read_a_preparation_whose_end_no_wave_confirmed(subject, monkeypatch, left):
    """The rerun's verdict comes from the preparation's own marker, never from re-entry: whatever Git or the
    folder look like (no ``.git`` yet, an unreadable registry, a registered checkout interrupted while populating),
    nothing is removed, rebuilt or read, and each fact the message names was observed or says unknown."""
    from ouroboros import work_domain
    from ouroboros.tools import review_subject
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed, restore_released_subject

    entry, real_run = subject.data / "state" / "review_checkouts" / subject.name, work_domain.run
    if left == "read_tree_interrupted":
        with monkeypatch.context() as fault:
            _fault(fault, "read-tree", _raises(_Interrupted()))
            with pytest.raises(_Interrupted):
                _wave(subject)
        assert entry / "repo.noindex" in _registered(subject.repo), "the interrupted preparation stays registered"
    else:  # a preparation that stopped before its add finished: marker and partial folder only
        (entry / "repo.noindex").mkdir(parents=True)
        (entry / "repo.noindex" / "partial").write_bytes(b"written before .git")
        (entry / CHECKOUT_MARKER).write_text(json.dumps({"task_id": TASK, "created_at": "then", "schema_version": 1,
                                                          "preparing": True}), encoding="utf-8")
    calls = []

    def run(cmd, **kwargs):
        calls.append([str(word) for word in cmd][1:3])
        if left == "list_unreadable" and calls[-1] == ["worktree", "list"]:
            return subprocess.CompletedProcess(cmd, 128, b"", b"fatal: registry unreadable")
        return real_run(cmd, **kwargs)
    monkeypatch.setattr(work_domain, "run", run)
    before = sorted(path.name for path in (entry / "repo.noindex").iterdir())
    with pytest.raises(CheckoutPreparationUnconfirmed) as refusal:
        _wave(subject)
    text = str(refusal.value)
    expected = {"no_git_yet": ".git absent, Git registration not listed",
                "list_unreadable": "Git registration unknown (worktree list failed: fatal: registry unreadable)",
                "read_tree_interrupted": ".git present, Git registration registered)"}[left]
    assert "whose end no wave confirmed" in text and "folder present" in text and expected in text, text
    base, tree = _git(subject.repo, "rev-parse", "HEAD~1"), _git(subject.repo, "rev-parse", "HEAD^{tree}")
    recorded = {"root": str(subject.repo), "base": base, "tree_sha": tree,
                "diff_sha": review_subject._patch(str(subject.repo), base, tree)[1]}
    with pytest.raises(ValueError, match="could not be materialized again.*whose end no wave confirmed"):
        restore_released_subject(subject.data, {"root": str(entry / "repo.noindex"), "owner_task": TASK,
                                                "subject": recorded})
    assert not {("worktree", "add"), ("worktree", "remove")} & {tuple(call) for call in calls}, calls
    assert sorted(path.name for path in (entry / "repo.noindex").iterdir()) == before
    assert json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))["preparing"] is True


@pytest.mark.parametrize("ends", ["refused", "completed"])
def test_a_read_tree_that_returned_is_confirmed_either_way(subject, monkeypatch, ends):
    """``git read-tree`` returned: a refusal removes what the preparation made, a completion clears ``preparing`` so the
    round's rerun reads the copy in place. One that never returned is judged below, as ``worktree add`` is."""
    from ouroboros.tools.review_binary_context import StagedDiffUnavailable
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed

    entry = subject.data / "state" / "review_checkouts" / subject.name
    if ends == "refused":
        _fault(monkeypatch, "read-tree", lambda _real: subprocess.CompletedProcess([], 1, b"", b"error: disk full"))
        with pytest.raises(StagedDiffUnavailable, match="files could not be written: error: disk full") as refusal:
            _wave(subject)
        assert not isinstance(refusal.value, CheckoutPreparationUnconfirmed)
        assert not entry.exists() and entry / "repo.noindex" not in _registered(subject.repo)
        return
    entry = _retain(subject)
    marker = json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))
    assert "preparing" not in marker and "materializing" not in marker
    with isolated_checkout(subject.ctx, subject.spec, retain=lambda: {"seats": ["late seat"]},
                           token=lambda _identity: subject.name) as again:
        assert pathlib.Path(again.checkout) == entry / "repo.noindex"
        assert (entry / "repo.noindex" / "a.txt").read_text() == "two\n"


def _git_calls(monkeypatch) -> list:
    """Each Git verb pair the review subject runs from here on (``worktree add``, ``worktree remove``, ...)."""
    from ouroboros import work_domain

    calls, real = [], work_domain.run
    monkeypatch.setattr(work_domain, "run", lambda cmd, **kw: (calls.append(tuple(str(w) for w in cmd[1:3])),
                                                               real(cmd, **kw))[1])
    return calls


def _recorded(subject, tree: str) -> dict:
    """The subject a released read-only seat's record names: the round's parent and frozen tree, with their diff."""
    from ouroboros.tools import review_subject

    base = _git(subject.repo, "rev-parse", "HEAD~1")
    return {"root": str(subject.repo), "base": base, "tree_sha": tree,
            "diff_sha": review_subject._patch(str(subject.repo), base, tree)[1]}


@pytest.mark.parametrize("marker", ["missing", "unreadable"])
def test_a_copy_at_the_frozen_tree_is_read_without_a_marker_never_with_one_no_reader_parses(subject, monkeypatch, marker):
    """#2602: no ``checkout.json`` alone is no unfinished Git. A copy an older body made before the marker, at the
    round's frozen tree, is read where it is (nothing added or removed) and a continuation's restore gives it a clean
    marker naming the deciding task. A marker that is there and cannot be read stays a preparation whose end no one
    knows: no wave reads it, nothing replaces or rebuilds it, and a restore refuses it."""
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed, restore_released_subject

    entry = _retain(subject)
    tree = _git(subject.repo, "rev-parse", "HEAD^{tree}")
    if marker == "missing":
        (entry / CHECKOUT_MARKER).unlink()
    else:
        (entry / CHECKOUT_MARKER).write_text("{torn", encoding="utf-8")
    calls = _git_calls(monkeypatch)
    mapping = {"root": str(entry / "repo.noindex"), "owner_task": "t-successor", "subject": _recorded(subject, tree)}
    if marker == "unreadable":
        with pytest.raises(CheckoutPreparationUnconfirmed, match=r"its checkout.json is unreadable \(JSONDecodeError\)"):
            _wave(subject)
        with pytest.raises(ValueError, match="could not be materialized again.*its checkout.json is unreadable"):
            restore_released_subject(subject.data, mapping)
        assert (entry / CHECKOUT_MARKER).read_text(encoding="utf-8") == "{torn"
    else:
        with isolated_checkout(subject.ctx, subject.spec, retain=lambda: {"seats": ["rejoined"]},
                               token=lambda _identity: subject.name) as rejoined:
            assert pathlib.Path(rejoined.checkout) == entry / "repo.noindex" and rejoined.tree_sha == tree
            assert (entry / "repo.noindex" / "a.txt").read_text() == "two\n"
        assert not (entry / CHECKOUT_MARKER).exists(), "a rejoin reads the copy; it does not re-own it"
        assert restore_released_subject(subject.data, mapping) is False  # the tree was there: nothing put back
        written = json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))
        assert written["task_id"] == "t-successor" and written["schema_version"] == 1 and "preparing" not in written
    assert not {("worktree", "add"), ("worktree", "remove")} & set(calls), calls
    assert (entry / "repo.noindex" / "a.txt").read_text() == "two\n" and entry / "repo.noindex" in _registered(subject.repo)


@pytest.mark.parametrize("registration", ["registered", "not_listed", "locked", "list_unreadable"])
def test_an_unmarked_copy_of_another_tree_is_replaced_only_once_git_confirms_its_registration_gone(
        subject, monkeypatch, registration):
    """An unmarked copy of another tree can be replaced through its live registration or once Git confirms its
    exact linked admin entry is gone. A lock or an unreadable list grants no right to delete the files."""
    from ouroboros import work_domain
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed

    entry = _retain(subject)
    checkout, tree = entry / "repo.noindex", _git(subject.repo, "rev-parse", "HEAD^{tree}")
    (entry / CHECKOUT_MARKER).unlink()
    (checkout / "older.txt").write_text("an older round's file\n", encoding="utf-8")
    _git(checkout, "add", "older.txt")
    if registration == "not_listed":
        force_rmtree(pathlib.Path((checkout / ".git").read_text().removeprefix("gitdir: ").strip()))
    elif registration == "locked":
        _git(subject.repo, "worktree", "lock", "--reason", "an older reader holds it", str(checkout))
    calls, real = [], work_domain.run

    def run(cmd, **kwargs):
        calls.append(tuple(str(word) for word in cmd[1:3]))
        if registration == "list_unreadable" and calls[-1] in {("worktree", "remove"), ("worktree", "list")}:
            return subprocess.CompletedProcess(cmd, 128, b"", b"fatal: registry unreadable")
        return real(cmd, **kwargs)
    monkeypatch.setattr(work_domain, "run", run)
    if registration in ("registered", "not_listed"):
        with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name) as rebuilt:
            assert pathlib.Path(rebuilt.checkout) == checkout and _git(checkout, "write-tree") == tree == rebuilt.tree_sha
            assert not (checkout / "older.txt").exists() and (checkout / "a.txt").read_text() == "two\n"
        assert ("worktree", "add") in calls and not entry.exists()
        return
    with pytest.raises(CheckoutPreparationUnconfirmed) as refusal:
        _wave(subject)
    expected = {"locked": "Git registration registered, locked (an older reader holds it)",
                "list_unreadable": "Git registration unknown (worktree list failed: fatal: registry unreadable)"}
    assert expected[registration] in str(refusal.value) and "no reviewer read it" in str(refusal.value), refusal.value
    assert ("worktree", "add") not in calls and (checkout / "older.txt").is_file() and not (entry / CHECKOUT_MARKER).exists()


@pytest.mark.parametrize("owner", [TASK, ""], ids=["task_over", "no_owner"])
def test_a_preparation_that_left_no_git_is_held_whatever_its_task(subject, owner):
    """#2602: ``preparing`` beside no ``.git``: ``worktree add`` may still be writing, and Git shows no registration
    that could prove it ended, so neither a task proven over nor an unknown owner lets it go. The pass keeps it under
    its own hold, Storage shows it in use (never offered), an owner's removal is refused and so is a direct removal."""
    entry = subject.data / "state" / "review_checkouts" / subject.name
    (entry / "repo.noindex").mkdir(parents=True)
    (entry / "repo.noindex" / "partial").write_bytes(b"written before .git")
    (entry / CHECKOUT_MARKER).write_text(json.dumps({"task_id": owner, "created_at": "then", "schema_version": 1,
                                                     "preparing": True}), encoding="utf-8")
    write_task_result(subject.data, TASK, "completed", result="done")
    report = _prune(subject)
    assert report["checkouts_removed"] == 0 and not report["errors"], report
    assert report["holds"] == [{"class": "preparation_unconfirmed", "count": 1, "example": entry.name}]
    causes = {}
    assert dict(rp.orphan_review_checkouts(subject.data, lambda _task: False, homes=[], causes=causes))[entry] == "in_use"
    assert causes == {entry: "preparation_unconfirmed"}
    assert rp.retire_orphan_checkouts(subject.data, [entry], lambda _task: False, lambda: False) == {
        entry: "preparation_unconfirmed"}
    assert rp._remove_checkout(entry) == (f"{entry.name}: no .git, and its checkout.json records a preparation begun "
                                          "at then whose end no wave confirmed")
    assert (entry / "repo.noindex" / "partial").read_bytes() == b"written before .git"


@pytest.mark.parametrize("tree_ended", [False, True], ids=["unknown", "measured_tree"])
def test_an_interrupted_read_tree_retires_only_after_its_tree_ended(subject, monkeypatch, tree_ended):
    """An unlocked registration and task end cannot replace the population writer's tree measurement."""
    from ouroboros.tools import review_checkout

    monkeypatch.setattr(review_checkout, "_local_writer_boot", lambda *_args: None)
    interrupted = _Interrupted()
    interrupted.tree_ended = tree_ended
    with monkeypatch.context() as fault:
        _fault(fault, "read-tree", _raises(interrupted))
        calls = _fault(fault, "worktree remove", _raises(AssertionError("no remove during unwind")))
        with pytest.raises(_Interrupted) as caught:
            _wave(subject)
    assert caught.value is interrupted and "worktree remove" not in calls
    entry = subject.data / "state" / "review_checkouts" / subject.name
    marker = json.loads((entry / CHECKOUT_MARKER).read_bytes())
    assert marker["preparing"] is True and marker["materializing"] is not tree_ended
    assert bool(marker.get("writer_registration")) is tree_ended
    assert (entry / "repo.noindex" / ".git").is_file() and entry / "repo.noindex" in _registered(subject.repo)
    write_task_result(subject.data, TASK, "completed", result="done")
    report = _prune(subject)
    assert report["checkouts_removed"] == int(tree_ended) and not report["errors"], report
    if not tree_ended:
        assert report["holds"][0]["class"] == "preparation_unconfirmed"
    assert entry.exists() is not tree_ended
    assert (entry / "repo.noindex" in _registered(subject.repo)) is not tree_ended


def test_a_legacy_preparing_checkout_locked_initializing_stays(subject):
    from ouroboros.tools.review_checkout import _left_facts
    entry = _retain(subject)  # also writes the completed task result
    checkout = entry / "repo.noindex"
    (entry / CHECKOUT_MARKER).write_text(json.dumps({"schema_version": 1, "task_id": TASK, "preparing": True}))
    _git(subject.repo, "worktree", "lock", "--reason", "initializing", str(checkout))
    assert "no wave or retirement removes it" in _left_facts(str(subject.repo), checkout)
    causes = {}
    assert dict(rp.orphan_review_checkouts(subject.data, lambda _: False, homes=[], causes=causes))[entry] == "in_use"
    assert causes == {entry: "checkout_git_locked"}
    report = _prune(subject)
    assert report["checkouts_removed"] == 0 and checkout in _registered(subject.repo)


def test_a_legacy_unlocked_preparing_checkout_with_a_git_link_can_still_retire(subject):
    from ouroboros.tools.review_checkout import _left_facts

    entry = _retain(subject)
    (entry / CHECKOUT_MARKER).write_text(json.dumps({"schema_version": 1, "task_id": TASK, "preparing": True}))
    assert "retirement can unregister this legacy checkout" in _left_facts(str(subject.repo), entry / "repo.noindex")
    assert _prune(subject)["checkouts_removed"] == 1
    assert not entry.exists() and entry / "repo.noindex" not in _registered(subject.repo)


def test_retained_checkout_names_an_unreadable_marker_at_its_final_check(subject, monkeypatch):
    from ouroboros.tools import review_checkout

    entry = _retain(subject)
    checkout, marker_path = entry / "repo.noindex", entry / CHECKOUT_MARKER
    recorded = _recorded(subject, _git(subject.repo, "rev-parse", "HEAD^{tree}"))
    marker = json.loads(marker_path.read_bytes())
    assert review_checkout._retained_checkout_proof(checkout, recorded, marker)
    real = review_checkout._git_bytes

    def tear_after_files(repo, args):
        result = real(repo, args)
        if args[0] == "--no-optional-locks":
            marker_path.write_bytes(b"{torn")
        return result

    monkeypatch.setattr(review_checkout, "_git_bytes", tear_after_files)
    with pytest.raises(ValueError, match=r"its checkout\.json is unreadable"):
        review_checkout._retained_checkout_proof(checkout, recorded, marker)
    assert marker_path.read_bytes() == b"{torn" and checkout in _registered(subject.repo)


@pytest.mark.parametrize("case", ["registered", "locked", "add_refused"])
def test_a_restore_after_a_removal_outside_git_unregisters_through_git_and_a_refused_add_leaves_no_preparation(
        subject, monkeypatch, case):
    """#2796 over #2602, the normal path: a continuation's restore puts its released copy back. A folder removed
    outside Git keeps its registration, which ``worktree add`` refuses, so Git removes that first; a lock Git keeps
    refuses the restore before anything is made, with what was observed. A ``worktree add`` Git refused made nothing,
    so no ``preparing`` marker stays to block the next try or to be held by retirement."""
    from ouroboros import work_domain
    from ouroboros.tools.review_subject import restore_released_subject

    entry = _retain(subject)
    checkout, tree = entry / "repo.noindex", _git(subject.repo, "rev-parse", "HEAD^{tree}")
    mapping = {"root": str(checkout), "owner_task": "t-successor", "subject": _recorded(subject, tree)}
    if case == "locked":
        _git(subject.repo, "worktree", "lock", "--reason", "a reader elsewhere", str(checkout))
    elif case == "add_refused":
        _git(subject.repo, "worktree", "remove", "--force", str(checkout))
    force_rmtree(entry)  # outside Git: unless Git removed it above, Git still lists it
    assert (checkout in _registered(subject.repo)) is (case != "add_refused")
    calls, real = [], work_domain.run

    def run(cmd, **kwargs):
        calls.append(tuple(str(word) for word in cmd[1:3]))
        if case == "add_refused" and calls[-1] == ("worktree", "add") and calls.count(calls[-1]) == 1:
            return subprocess.CompletedProcess(cmd, 128, b"", b"fatal: unable to create the worktree")
        return real(cmd, **kwargs)
    monkeypatch.setattr(work_domain, "run", run)
    if case != "registered":
        refused = {"locked": r"(?s)could not be replaced: worktree remove failed .*\(folder absent, \.git absent, Git "
                             r"registration registered, locked \(a reader elsewhere\)\)",
                   "add_refused": "could not be created: fatal: unable to create the worktree"}[case]
        with pytest.raises(ValueError, match=refused):
            restore_released_subject(subject.data, mapping)
        assert not entry.exists(), "nothing it made stays, so no preparation record blocks the next try"
        assert (("worktree", "add") in calls) is (case == "add_refused")
        if case == "locked":
            _git(subject.repo, "worktree", "unlock", str(checkout))
    assert restore_released_subject(subject.data, mapping) is True
    assert _git(checkout, "write-tree") == tree and (checkout / "a.txt").read_text() == "two\n"
    written = json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))
    assert written["task_id"] == "t-successor" and "preparing" not in written and checkout in _registered(subject.repo)


def _fault(monkeypatch, verb, act, *, times=1):
    """Replace the first ``times`` runs of one checkout Git verb; every other command is real."""
    from ouroboros import work_domain
    calls, real = [], work_domain.run

    def run(cmd, **kwargs):
        words = [str(word) for word in cmd]
        if words[0] == "git":
            argv = words[3:] if words[1:2] == ["--git-dir"] else words[1:]
            name = " ".join(argv[:2] if argv[:1] == ["worktree"] else argv[:1])
            calls.append(name)
            if name == verb and calls.count(verb) <= times:
                return act(lambda: real(cmd, **kwargs))
        return real(cmd, **kwargs)
    monkeypatch.setattr(work_domain, "run", run)
    return calls


def _raises(exc):
    def act(_real):
        raise exc
    return act


def _index_sha(checkout) -> str:
    """``""`` while there is no index yet: the add registers without files."""
    import hashlib

    index = pathlib.Path(_git(checkout, "rev-parse", "--path-format=absolute", "--git-path", "index"))
    return hashlib.sha256(index.read_bytes()).hexdigest() if index.exists() else ""


@pytest.mark.parametrize("refusal", ["locked", "never_started", "list_unreadable"])
def test_a_finished_copy_git_would_not_unregister_outlives_its_wave_unchanged(subject, monkeypatch, refusal):
    """The ordinary exit of a wave with no custody left. Git refused the removal, it never started, or Git cannot say
    whether the registration is gone: the folder, its index and ``checkout.json`` stay, the lock is not released, and
    the identical next wave reads the same copy, whose ordinary exit then removes it."""
    from ouroboros.work_domain import WorkDomainRefused

    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout = entry / "repo.noindex"
    wave = lambda: isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name)  # noqa: E731
    with monkeypatch.context() as patch:
        with wave():
            index, marker = _index_sha(checkout), (entry / CHECKOUT_MARKER).read_bytes()
            if refusal == "locked":
                _git(subject.repo, "worktree", "lock", "--reason", "another reader", str(checkout))
            elif refusal == "never_started":
                calls = _fault(patch, "worktree remove", _raises(WorkDomainRefused("the domain is closed")))
            else:  # the removal is refused and the list cannot be read
                calls = _fault(patch, "worktree remove", lambda _real: subprocess.CompletedProcess([], 128, b"", b"fatal: busy"))
                _fault(patch, "worktree list", lambda _real: subprocess.CompletedProcess([], 128, b"", b"fatal: unreadable"))
    if refusal != "locked":
        assert calls.count("worktree remove") == (refusal == "never_started")
    assert (checkout / "a.txt").read_text() == "two\n" and _index_sha(checkout) == index
    assert (entry / CHECKOUT_MARKER).read_bytes() == marker and checkout in _registered(subject.repo)
    if refusal == "locked":
        assert "another reader" in _git(subject.repo, "worktree", "list", "--porcelain")
        _git(subject.repo, "worktree", "unlock", str(checkout))
    with wave() as again:
        assert pathlib.Path(again.checkout) == checkout and (checkout / "a.txt").read_text() == "two\n"
    assert not entry.exists() and checkout not in _registered(subject.repo)


@pytest.mark.parametrize("end", ["timeout", "unsettled", "os_error", "timeout_after_unregistering"])
def test_a_removal_whose_end_is_unknown_is_neither_finished_by_hand_nor_repeated(subject, monkeypatch, end):
    """``worktree remove`` did not confirm its end, so a writer may still be there, whatever Git lists now. The wave
    deletes nothing; the round's next wave does not read the half-removed copy at the right index, remove it again or
    build over it; retirement keeps it after task end even when a partial removal has left a Git link."""
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed
    from ouroboros.work_domain import WorkDomainUnsettled

    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout, gone = entry / "repo.noindex", end == "timeout_after_unregistering"

    def act(real):
        if gone:  # Git dropped the registration and the folder it knew; its writer still holds a file there
            real()
            checkout.mkdir(parents=True)
            (checkout / "still-there").write_bytes(b"x")
        else:
            (checkout / "a.txt").unlink()
        raise (WorkDomainUnsettled("its group is not confirmed ended") if end == "unsettled" else
               OSError("the call broke") if end == "os_error" else subprocess.TimeoutExpired(["git"], 300))
    calls = _fault(monkeypatch, "worktree remove", act)
    with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name):
        pass
    left = sorted(path.name for path in checkout.iterdir())
    assert left == (["still-there"] if gone else [".git"]) and (checkout in _registered(subject.repo)) is not gone
    marker = json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))
    assert marker["task_id"] == TASK and marker["preparing"] is True and marker["removal_unconfirmed"]
    calls.clear()
    with pytest.raises(CheckoutPreparationUnconfirmed, match="records a removal at .* whose end no wave confirmed"):
        _wave(subject)
    assert not {"worktree add", "worktree remove"} & set(calls) and sorted(p.name for p in checkout.iterdir()) == left
    write_task_result(subject.data, TASK, "completed", result="done")
    report = _prune(subject)
    assert report["checkouts_removed"] == 0 and entry.exists(), report
    assert report["holds"][0]["class"] == "preparation_unconfirmed"


KNOWN = ["returned_error", "never_started", "another_tree"]


@pytest.mark.parametrize("end", [*KNOWN, "add_never_started"])
@pytest.mark.parametrize("caller", ["wave", "restore"])
def test_a_known_refusal_clears_its_own_preparation_and_the_identical_call_prepares(subject, monkeypatch, caller, end):
    """One materialization, two callers. The step returned an error, gave another tree or provably never started: the
    refusal leaves no folder, marker or registration, and the same call again prepares the frozen tree."""
    import hashlib

    from ouroboros.tools.review_binary_context import StagedDiffUnavailable
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed, restore_released_subject
    from ouroboros.work_domain import WorkDomainRefused

    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout, tree = entry / "repo.noindex", _git(subject.repo, "rev-parse", "HEAD^{tree}")
    never = _raises(WorkDomainRefused("the domain is closed"))
    parent_tree = _git(subject.repo, "rev-parse", "HEAD~1^{tree}").encode("ascii")
    verb, act, said = {
        "returned_error": ("read-tree", lambda _real: subprocess.CompletedProcess([], 1, b"", b"error: no"),
                           "files could not be written.*error: no"),
        "never_started": ("read-tree", never, "files could not be written.*WorkDomainRefused"),
        "another_tree": ("write-tree", lambda _real: subprocess.CompletedProcess([], 0, parent_tree, b""),
                         f"tree {parent_tree[:12].decode()} is not the frozen subject tree {tree[:12]}"),
        "add_never_started": ("worktree add", never, "could not be created.*WorkDomainRefused")}[end]
    calls = _fault(monkeypatch, verb, act)
    mapping = {"root": str(checkout), "owner_task": TASK, "subject": _recorded(subject, tree)}
    if caller == "wave":
        with pytest.raises(StagedDiffUnavailable, match=said) as refusal:
            _wave(subject)
        assert not isinstance(refusal.value, CheckoutPreparationUnconfirmed)
    else:
        with pytest.raises(ValueError, match=said) as refusal:
            restore_released_subject(subject.data, mapping)
        assert "Unconfirmed" not in str(refusal.value)
    assert not entry.exists() and checkout not in _registered(subject.repo)
    assert ("worktree remove" in calls) is (end != "add_never_started"), "nothing Git made, nothing to ask Git about"
    if caller == "wave":
        with isolated_checkout(subject.ctx, subject.spec, retain=lambda: {"seats": ["reads it"]},
                               token=lambda _identity: subject.name):
            pass
    else:
        assert restore_released_subject(subject.data, mapping) is True
    assert hashlib.sha256((checkout / "a.txt").read_bytes()).hexdigest() == hashlib.sha256(b"two\n").hexdigest()
    assert _git(checkout, "write-tree") == tree and "preparing" not in json.loads((entry / CHECKOUT_MARKER).read_text())


@pytest.mark.parametrize("listed", ["unreadable", "registered"])
def test_an_add_that_never_started_keeps_its_marker_while_git_may_list_the_copy(subject, monkeypatch, listed):
    """``worktree add`` provably never started, but Git's list cannot be read or names the copy when the refusal looks:
    the marker claims no registration. Nothing is started until a readable list proves the path free."""
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed
    from ouroboros.work_domain import WorkDomainRefused

    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout, looks = entry / "repo.noindex", []

    def listing(real):
        looks.append(1)
        if len(looks) == 1:
            return real()  # the wave's own look before it prepares: nothing listed yet
        return (subprocess.CompletedProcess([], 128, b"", b"fatal: unreadable") if listed == "unreadable" else
                subprocess.CompletedProcess([], 0, f"worktree {checkout}\0HEAD {'0' * 40}\0detached\0\0".encode(), b""))
    calls = _fault(monkeypatch, "worktree add", _raises(WorkDomainRefused("the domain is closed")), times=9)
    _fault(monkeypatch, "worktree list", listing, times=99)
    seen = "Git answers unknown" if listed == "unreadable" else "Git answers registered"
    with pytest.raises(CheckoutPreparationUnconfirmed, match=f"(?s)WorkDomainRefused.*preparation is kept because {seen}"):
        _wave(subject)
    marker = (entry / CHECKOUT_MARKER).read_bytes()
    assert json.loads(marker)["preparing"] is True and json.loads(marker)["task_id"] == TASK
    assert json.loads(marker)["materializing"] is False and json.loads(marker)["writer_registration"] == []
    calls.clear()
    with pytest.raises(CheckoutPreparationUnconfirmed, match="isolated checkout could not be replaced"):
        _wave(subject)
    assert not {"worktree add", "worktree remove"} & set(calls) and (entry / CHECKOUT_MARKER).read_bytes() == marker
    monkeypatch.undo()
    with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name):
        assert (checkout / "a.txt").read_bytes() == b"two\n"
    assert not entry.exists()


@pytest.mark.parametrize("step", ["worktree add", "read-tree", "write-tree"])
@pytest.mark.parametrize("end", ["timeout", "unsettled", "os_error"])
@pytest.mark.parametrize("caller", ["wave", "restore"])
def test_a_step_whose_end_is_unknown_keeps_its_preparation_and_the_identical_call_does_not_repeat_it(
        subject, monkeypatch, caller, step, end):
    """The step ran and its end never came back: a timeout, a group the domain did not confirm, a plain ``OSError``,
    which proves neither that nothing started nor that it died. The folder, index, registration and ``preparing`` stay
    with the cause; the identical call is refused from the marker, without another Git step or removal."""
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed, restore_released_subject
    from ouroboros.work_domain import WorkDomainUnsettled

    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout, tree = entry / "repo.noindex", _git(subject.repo, "rev-parse", "HEAD^{tree}")
    mapping = {"root": str(checkout), "owner_task": TASK, "subject": _recorded(subject, tree)}

    def act(real):
        real()
        raise {"timeout": subprocess.TimeoutExpired(["git"], 300), "os_error": OSError("the call broke"),
               "unsettled": WorkDomainUnsettled("its group is not confirmed ended")}[end]
    # ``write-tree`` also reads an existing copy's index; the preparation's own is the one after the add.
    calls = _fault(monkeypatch, step, act)

    def attempt(*, repeated=False):
        if caller == "wave":
            with pytest.raises(CheckoutPreparationUnconfirmed) as refusal:
                _wave(subject)
        else:
            expected = (r"^the reviewed checkout could not be materialized again: its checkout\.json records a preparation begun at "
                        if repeated else r"^the reviewed checkout could not be materialized again \(CheckoutPreparationUnconfirmed: ")
            with pytest.raises(ValueError, match=expected) as refusal:
                restore_released_subject(subject.data, mapping)
        return str(refusal.value)
    first = attempt()
    cause = {"timeout": "TimeoutExpired", "unsettled": "WorkDomainUnsettled", "os_error": "OSError('the call broke')"}[end]
    assert cause in first and "its end is not confirmed, so it is kept as it is" in first, first
    index, marker = _index_sha(checkout), (entry / CHECKOUT_MARKER).read_bytes()
    assert json.loads(marker)["preparing"] is True and checkout in _registered(subject.repo)
    assert "worktree remove" not in calls
    calls.clear()
    assert "whose end no wave confirmed" in attempt(repeated=True)
    assert not {"worktree add", "read-tree", "write-tree", "worktree remove"} & set(calls)
    assert _index_sha(checkout) == index and (entry / CHECKOUT_MARKER).read_bytes() == marker


def test_a_tree_write_that_returned_an_error_can_retire_after_a_refused_removal(subject, monkeypatch):
    """An ordinary nonzero writer exit is measured. It leaves no readable subject, but cleanup can retry."""
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed

    entry = subject.data / "state" / "review_checkouts" / subject.name
    calls = _fault(monkeypatch, "read-tree", lambda _real: subprocess.CompletedProcess([], 128, b"", b"fatal: disk full"))
    # The refusal persists if Git retries with the path spelling from its own listing.
    _fault(monkeypatch, "worktree remove", lambda _real: subprocess.CompletedProcess([], 128, b"", b"fatal: busy"), times=2)
    with pytest.raises(CheckoutPreparationUnconfirmed, match="files could not be written: fatal: disk full") as refusal:
        _wave(subject)
    assert calls.count("read-tree") == 1
    assert "fatal: busy" in str(refusal.value)
    marker = json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))
    assert marker["preparing"] is True and marker["materializing"] is False, marker
    assert entry / "repo.noindex" in _registered(subject.repo)
    monkeypatch.undo()
    write_task_result(subject.data, TASK, "completed", result="done")
    report = _prune(subject)
    assert report["checkouts_removed"] == 1 and not report["holds"] and not report["errors"], report
    assert not entry.exists() and entry / "repo.noindex" not in _registered(subject.repo)


def test_a_known_refusal_git_will_not_unregister_stays_with_both_reasons(subject, monkeypatch):
    """Population returned an error, but another holder locked the new worktree: the copy and its ``preparing`` marker
    stay, the message names the refusal and the lock, and the lock is still there."""
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed

    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout = entry / "repo.noindex"

    def act(real):
        assert real().returncode == 0  # a failing population can already have written tracked files
        _git(subject.repo, "worktree", "lock", "--reason", "another reader", str(checkout))
        return subprocess.CompletedProcess([], 1, b"", b"error: disk full")
    _fault(monkeypatch, "read-tree", act)
    with pytest.raises(CheckoutPreparationUnconfirmed, match="error: disk full; worktree remove failed") as refusal:
        _wave(subject)
    assert "registered, locked (another reader)" in str(refusal.value)
    assert (checkout / "a.txt").is_file() and checkout in _registered(subject.repo)
    assert json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))["preparing"] is True


@pytest.mark.parametrize("left", ["folder_absent", "folder_absent_locked", "no_git", "locked", "ordinary"])
def test_left_checkout_diagnosis_and_retirement_report_the_observed_state(subject, left):
    """Keep folder, link and lock facts separate from the subsequent retirement effect."""
    from ouroboros.tools.review_checkout import _left_facts

    entry = _retain(subject)
    checkout = entry / "repo.noindex"
    if "locked" in left:
        _git(subject.repo, "worktree", "lock", "--reason", "another reader", str(checkout))
    if left.startswith("folder_absent"):
        force_rmtree(entry)
    elif left == "no_git":
        force_rmtree(checkout / ".git") if (checkout / ".git").is_dir() else (checkout / ".git").unlink()
    text = _left_facts(str(subject.repo), checkout)
    folder = "absent" if left.startswith("folder_absent") else "present"
    git_link = "absent" if left == "no_git" else folder
    registration = "registered, locked (another reader)" if "locked" in left else "registered"
    assert f"folder {folder}, .git {git_link}, Git registration {registration})" in text
    report = _prune(subject)
    removed, listed = {"ordinary": (1, False)}.get(left, (0, True))
    assert report["checkouts_removed"] == removed and (checkout in _registered(subject.repo)) is listed, report
    stays = left in {"locked", "no_git"}
    assert entry.exists() is stays and bool(report["errors"]) is stays, report
    if "locked" in left:
        assert "another reader" in _git(subject.repo, "worktree", "list", "--porcelain")


@pytest.mark.parametrize("end", ["stopped", 128, 129])
@pytest.mark.parametrize("then", ["wave", "retirement", "foreign_files"])
def test_a_removal_git_began_and_ended_is_never_read_again_only_removed_again(subject, monkeypatch, end, then):
    """A measured Stop or Git's own fatal exit may leave partial files. Retry only the original registration."""
    from ouroboros import worktree_removal
    from ouroboros.tools import review_checkout
    from ouroboros.tools.review_checkout import CheckoutPreparationUnconfirmed, _retained_checkout_proof
    from ouroboros.tools.review_subject import round_checkout_ready
    from ouroboros.worktree_removal import worktree_admin_path, worktree_registration_identity

    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout, tree = entry / "repo.noindex", _git(subject.repo, "rev-parse", "HEAD^{tree}")

    def partial(_real):
        (checkout / "a.txt").unlink(missing_ok=True)
        if end != "stopped":
            return subprocess.CompletedProcess([], end, b"", b"fatal: failed to delete")
        stopped = subprocess.SubprocessError("worktree remove: its tree measured ended by a Stop")
        stopped.tree_ended = True
        raise stopped
    with monkeypatch.context() as fault:
        _fault(fault, "worktree remove", partial, times=9)
        with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name):
            pass
    marker = json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))
    assert marker["task_id"] == TASK and marker["removal_ended"] and marker["materializing"] is False, marker
    assert "removal_unconfirmed" not in marker and (checkout / ".git").is_file() and not (checkout / "a.txt").exists()
    with pytest.raises(ValueError, match="left its files partial"):
        _retained_checkout_proof(checkout, _recorded(subject, tree), marker)
    assert not round_checkout_ready(subject.ctx, RETRY_KEY, TASK)
    if then == "foreign_files":
        _git(subject.repo, "worktree", "remove", "--force", str(checkout))
        checkout.mkdir()
        (checkout / "unrelated").write_bytes(b"do not remove")
        with pytest.raises(CheckoutPreparationUnconfirmed, match="unlinked folder"):
            _wave(subject)
        write_task_result(subject.data, TASK, "completed", result="done")
        causes = {}
        assert dict(rp.orphan_review_checkouts(subject.data, lambda _: False, homes=[], causes=causes))[entry] == "in_use"
        assert causes[entry] == "checkout_ownership_unproven"
        assert not _prune(subject)["checkouts_removed"]
        assert (checkout / "unrelated").read_bytes() == b"do not remove"
        assert json.loads((entry / CHECKOUT_MARKER).read_bytes()) == marker
        return
    if then == "wave":
        with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name) as rebuilt:
            assert pathlib.Path(rebuilt.checkout) == checkout and (checkout / "a.txt").read_bytes() == b"two\n"
            assert "removal_ended" not in json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))
    else:
        write_task_result(subject.data, TASK, "completed", result="done")
        assert dict(rp.orphan_review_checkouts(subject.data, lambda _: False, homes=[]))[entry] == "offer"
        if end == "stopped":
            # The address and both link contents stay the same, but the recorded admin directory did not survive.
            admin = worktree_admin_path(checkout)
            saved = subject.repo.parent / "saved-admin"
            saved_checkout = subject.repo.parent / "saved-checkout"

            def no_git_or_walk(*_args, **_kwargs):
                pytest.fail("Free must read the retry's recorded registration directly")

            def preview(causes):
                with monkeypatch.context() as reads:
                    reads.setattr(worktree_removal, "_registry_entries", no_git_or_walk)
                    reads.setattr(review_checkout, "_git_run", no_git_or_walk)
                    reads.setattr(review_checkout, "_git_bytes", no_git_or_walk)
                    return dict(rp.orphan_review_checkouts(subject.data, lambda _: False, homes=[], causes=causes))[entry]

            _git(subject.repo, "worktree", "lock", str(checkout))  # a lock without a reason also holds
            checkout.rename(saved_checkout)
            try:
                causes = {}
                assert preview(causes) == "in_use"
                assert causes == {entry: "checkout_git_locked"}
                assert rp.retire_orphan_checkouts(subject.data, [entry], lambda _: False, lambda: False) == causes
                assert json.loads((entry / CHECKOUT_MARKER).read_bytes()) == marker and admin.is_dir()
                _rewrite(admin / "locked", b"initializing\n")
                assert preview({}) == "offer"  # the exact, ended removal still qualifies without its forward link
            finally:
                saved_checkout.rename(checkout)
                _git(subject.repo, "worktree", "unlock", str(checkout))
            admin.rename(saved)
            try:
                shutil.copytree(saved, admin)
                current = worktree_registration_identity(subject.repo / ".git", checkout)
                assert current[0] == marker["removal_registration"][0] and current != marker["removal_registration"]
                causes = {}
                assert dict(rp.orphan_review_checkouts(
                    subject.data, lambda _: False, homes=[], causes=causes))[entry] == "in_use"
                assert causes == {entry: "checkout_ownership_unproven"}
                assert rp.retire_orphan_checkouts(subject.data, [entry], lambda _: False, lambda: False) == causes
                assert json.loads((entry / CHECKOUT_MARKER).read_bytes()) == marker
                assert (checkout / ".git").is_file()
                checkout.rename(saved_checkout)
                try:
                    for empty in (False, True):
                        if empty:
                            checkout.mkdir()
                        causes = {}
                        assert preview(causes) == "in_use"
                        assert causes == {entry: "checkout_ownership_unproven"}
                        assert rp.retire_orphan_checkouts(subject.data, [entry], lambda _: False, lambda: False) == causes
                        assert json.loads((entry / CHECKOUT_MARKER).read_bytes()) == marker
                        assert admin.is_dir()
                finally:
                    if checkout.is_dir():
                        checkout.rmdir()
                    saved_checkout.rename(checkout)
            finally:
                if admin.exists():
                    force_rmtree(admin)
                saved.rename(admin)
        report = _prune(subject)
        assert report["checkouts_removed"] == 1 and not report["errors"], report
    assert not entry.exists() and checkout not in _registered(subject.repo)


@pytest.mark.parametrize("phase", ["read-tree", "worktree remove"])
@pytest.mark.parametrize("proof", ["measured", "same_boot", "different_host", "unreadable", "same_host_reboot"])
def test_checkout_interruption_recovery_requires_writer_proof_and_retires_only_its_copy(subject, monkeypatch, phase, proof):
    from ouroboros.tools import review_checkout
    from ouroboros.tools.review_subject import round_checkout_ready

    measured, can_retire = proof == "measured", proof in ("measured", "same_host_reboot")
    observation = ("a" * 64, "b" * 64)
    monkeypatch.setattr(review_checkout, "_local_writer_boot",
                        lambda _root, _common, nonce: [nonce, *observation] if observation else None)
    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout = entry / "repo.noindex"
    sibling = subject.repo.parent / "other-worktree"
    if phase == "worktree remove":
        _retain(subject)
    _git(subject.repo, "worktree", "add", "--detach", str(sibling), "HEAD")
    interrupted = _Interrupted()
    interrupted.tree_ended = measured

    def partial(_real):
        if phase == "worktree remove":
            (checkout / "a.txt").unlink()
        raise interrupted

    with monkeypatch.context() as fault:
        calls = _fault(fault, phase, partial)
        with pytest.raises(_Interrupted) as caught:
            if phase == "worktree remove":
                review_checkout._discard_checkout(str(subject.repo), entry, checkout, task_id=TASK)
            else:
                _wave(subject)
    assert caught.value is interrupted and calls.count(phase) == 1
    assert not round_checkout_ready(subject.ctx, RETRY_KEY, TASK)
    marker_bytes = (entry / CHECKOUT_MARKER).read_bytes()
    marker = json.loads(marker_bytes)
    assert marker["materializing"] is not measured
    if phase == "worktree remove":
        assert bool(marker.get("removal_ended")) is measured
    write_task_result(subject.data, TASK, "completed", result="done")
    if not measured:
        assert marker["writer_boot"][1:] == ["a" * 64, "b" * 64]
        assert _prune(subject)["checkouts_removed"] == 0  # this writer may still be alive on the original boot
    observation = {"same_host_reboot": ("a" * 64, "c" * 64), "different_host": ("d" * 64, "c" * 64),
                   "unreadable": None}.get(proof, observation)
    if can_retire:
        assert _prune(subject, live={TASK})["checkouts_removed"] == 0  # reboot evidence is not reader authority
    assert dict(rp.orphan_review_checkouts(subject.data, lambda _task: False))[entry] == (
        "offer" if can_retire else "in_use")
    assert (entry / CHECKOUT_MARKER).read_bytes() == marker_bytes  # preview never repairs a marker
    assert _prune(subject)["checkouts_removed"] == int(can_retire)
    assert _registered(subject.repo) == {subject.repo.resolve(), sibling.resolve()} | ({checkout} if not can_retire else set())


@pytest.mark.parametrize("left", ["nothing_removed", "folder_only", "git_finished"])
@pytest.mark.parametrize("then", ["wave", "retirement"])
def test_an_unconfirmed_removal_is_held_even_when_both_spellings_and_registrations_are_gone(
        subject, monkeypatch, left, then):
    """Even exact absence cannot show whether the interrupted remover has yet reached Git."""
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed

    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout = entry / "repo.noindex"
    with monkeypatch.context() as fault:
        _fault(fault, "worktree remove", _raises(subprocess.TimeoutExpired(["git"], 300)))
        with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name):
            pass
    assert json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))["removal_unconfirmed"]
    if left == "folder_only":
        force_rmtree(checkout)
    elif left == "git_finished":
        _git(subject.repo, "worktree", "remove", "--force", str(checkout))
    assert (checkout in _registered(subject.repo)) is (left != "git_finished")
    if then == "retirement":
        write_task_result(subject.data, TASK, "completed", result="done")
        report = _prune(subject)
        assert report["checkouts_removed"] == 0 and entry.exists(), report
        assert report["holds"] == [{"class": "preparation_unconfirmed", "count": 1, "example": entry.name}]
        return
    with pytest.raises(CheckoutPreparationUnconfirmed, match="records a removal at .* whose end no wave confirmed"):
        _wave(subject)
    assert entry.exists() and (checkout in _registered(subject.repo)) is (left != "git_finished")


@pytest.mark.parametrize("keep", ["kept", "unreadable", "busy"])
def test_a_direct_removal_reads_keep_under_its_task_custody_lock(subject, monkeypatch, keep):
    """A wave's or a refusal's own removal reads the owner's Keep as retirement does, under the custody lock of
    the task its marker names (``owner_keep.gate``): a kept task, a document with no readable Keep or a busy lock
    keeps the copy as it is, and Git removes a copy only while that lock is held."""
    import contextlib

    from ouroboros import owner_keep
    from ouroboros.task_custody import holds_task_custody_lock
    from ouroboros.tools.review_checkout import _discard_checkout, _left_facts

    entry = _retain(subject)
    checkout, marker = entry / "repo.noindex", (entry / CHECKOUT_MARKER).read_bytes()
    with monkeypatch.context() as patch:
        if keep == "busy":
            @contextlib.contextmanager
            def busy(*_args, **_kwargs):
                yield "busy"
            patch.setattr(owner_keep, "gate", busy)
        else:
            patch.setattr(owner_keep, "is_kept", lambda _root, task_id: task_id == TASK)
            patch.setattr(owner_keep, "kept_at", lambda _root, _task_id: "2026-12-13T00:00:00+00:00" * (keep == "kept"))
        calls = _fault(patch, "worktree remove", _raises(AssertionError("nothing is removed while it is kept")))
        why = _discard_checkout(str(subject.repo), entry, checkout, task_id=TASK)
        assert "Keep is clear" in _left_facts(str(subject.repo), checkout)
    assert why == {"kept": f"the owner kept task {TASK}'s materials", "unreadable":
                   f"task {TASK}'s document shows no readable Keep, so it is kept as if the owner kept it",
                   "busy": f"task {TASK}'s custody lock is busy"}[keep] and "worktree remove" not in calls
    assert (entry / CHECKOUT_MARKER).read_bytes() == marker and (checkout / "a.txt").read_bytes() == b"two\n"
    assert checkout in _registered(subject.repo)
    held = []
    _fault(monkeypatch, "worktree remove",
           lambda real: (held.append(holds_task_custody_lock(subject.data, TASK)), real())[1])
    assert _discard_checkout(str(subject.repo), entry, checkout, task_id=TASK) == "" and held == [True]
    assert not entry.exists() and checkout not in _registered(subject.repo)


@pytest.mark.parametrize("removal", ["git_removes", "git_refuses"])
def test_a_call_with_no_task_removes_only_the_failed_preparation_it_wrote(subject, monkeypatch, removal):
    """A call with no task proves a failed preparation its own only by the marker it wrote itself. Git removes
    it and nothing is left; Git refuses and it stays, and no other call with no task (retirement, Storage's Free, the
    next wave) removes it on an empty owner."""
    from ouroboros.tools.review_binary_context import StagedDiffUnavailable
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed

    subject.ctx.task_id = ""
    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout = entry / "repo.noindex"
    with monkeypatch.context() as fault:
        _fault(fault, "read-tree", lambda _real: subprocess.CompletedProcess([], 128, b"", b"fatal: disk full"))
        if removal == "git_refuses":
            _fault(fault, "worktree remove", lambda _real: subprocess.CompletedProcess([], 128, b"", b"fatal: busy"),
                   times=9)
        with pytest.raises(StagedDiffUnavailable, match="files could not be written: fatal: disk full") as refusal:
            _wave(subject)
    if removal == "git_removes":
        assert not isinstance(refusal.value, CheckoutPreparationUnconfirmed)
        assert not entry.exists() and checkout not in _registered(subject.repo)
        return
    assert isinstance(refusal.value, CheckoutPreparationUnconfirmed) and "fatal: busy" in str(refusal.value)
    marker = (entry / CHECKOUT_MARKER).read_bytes()
    assert json.loads(marker)["task_id"] == "" and json.loads(marker)["writer_registration"]
    report = _prune(subject)
    assert report["checkouts_removed"] == 0 and report["holds"] == [
        {"class": "owner_unknown", "count": 1, "example": entry.name}], report
    assert rp.retire_orphan_checkouts(subject.data, [entry], lambda _task: False, lambda: False) == {
        entry: "checkout_ownership_unproven"}
    with pytest.raises(CheckoutPreparationUnconfirmed,
                       match="earlier preparation at this path is left because its checkout.json records a prep"):
        _wave(subject)
    assert (entry / CHECKOUT_MARKER).read_bytes() == marker and checkout in _registered(subject.repo)


@pytest.mark.parametrize("verb", ["worktree add", "read-tree", "worktree remove"])
@pytest.mark.parametrize("proven", [True, False], ids=["not_started", "unknown"])
def test_an_executor_runtime_error_is_a_refusal_only_when_it_proves_nothing_started(subject, monkeypatch, verb, proven):
    """An execution domain refuses with a ``RuntimeError`` carrying ``process_not_started``
    (``execution_domain._network_none``). That proof makes it an ordinary refusal: a preparation step's leaves nothing
    behind, and a removal's keeps the finished copy for the next wave. Without it the step's end stays unknown, held."""
    from ouroboros.tools.review_binary_context import StagedDiffUnavailable
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed

    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout = entry / "repo.noindex"
    error = RuntimeError("the executor's network could not be checked")
    if proven:
        error.process_not_started = True
    with monkeypatch.context() as fault:
        calls = _fault(fault, verb, _raises(error))
        if verb == "worktree remove":
            with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name):
                finished = (entry / CHECKOUT_MARKER).read_bytes()
        else:
            with pytest.raises(StagedDiffUnavailable, match="RuntimeError") as refusal:
                _wave(subject)
    assert calls.count(verb) == 1
    if verb != "worktree remove":
        assert isinstance(refusal.value, CheckoutPreparationUnconfirmed) is not proven
        assert entry.exists() is not proven
        assert (checkout in _registered(subject.repo)) is (verb == "read-tree" and not proven)
        return
    if not proven:
        assert json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))["removal_unconfirmed"]
        with pytest.raises(CheckoutPreparationUnconfirmed, match="records a removal at .* whose end no wave confirmed"):
            _wave(subject)
        return
    assert (entry / CHECKOUT_MARKER).read_bytes() == finished and (checkout / "a.txt").read_bytes() == b"two\n"
    added = _git_calls(monkeypatch)
    with isolated_checkout(subject.ctx, subject.spec, token=lambda _identity: subject.name) as again:
        assert pathlib.Path(again.checkout) == checkout
    assert ("worktree", "add") not in added and not entry.exists() and checkout not in _registered(subject.repo)


@pytest.mark.parametrize("sibling", ["finder_file", "no_gitdir", "stale_backlink", "link"])
def test_registry_entries_git_lists_nowhere_do_not_hide_a_failed_preparations_own(subject, monkeypatch, sibling):
    """With no ``.git`` left, a failed preparation's registration is found among Git's entries by its backlink.
    A Finder file, a folder without ``gitdir`` or a backlink to another path is an entry Git lists nowhere and is
    skipped, so retirement removes only the preparation's own; a link there is evidence this cannot read, and holds."""
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed

    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout, registry = entry / "repo.noindex", subject.repo / ".git" / "worktrees"

    def abnormal(real):
        assert real().returncode == 0
        error = subprocess.SubprocessError("timed out, writer tree measured gone")
        error.tree_ended = True
        raise error
    with monkeypatch.context() as fault:
        _fault(fault, "worktree add", abnormal)
        _fault(fault, "worktree remove", lambda _real: subprocess.CompletedProcess([], 128, b"", b"fatal: busy"),
               times=9)
        with pytest.raises(CheckoutPreparationUnconfirmed, match="writer tree measured gone"):
            _wave(subject)
    (checkout / ".git").unlink()
    other = registry / {"finder_file": ".DS_Store", "no_gitdir": "half-made", "stale_backlink": "elsewhere",
                        "link": "linked"}[sibling]
    if sibling == "finder_file":
        other.write_bytes(b"\0\0\0\1Bud1")
    elif sibling == "link":
        try:
            other.symlink_to(registry / "repo.noindex", target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"this host makes no symlink: {exc}")
    else:
        other.mkdir()
        if sibling == "stale_backlink":
            (other / "gitdir").write_text(str(subject.repo.parent / "gone" / ".git") + "\n", encoding="utf-8")
    write_task_result(subject.data, TASK, "completed", result="done")
    report = _prune(subject)
    held = sibling == "link"
    assert report["checkouts_removed"] == (not held) and bool(report["errors"]) is held, report
    assert entry.exists() is held and (checkout in _registered(subject.repo)) is held and os.path.lexists(other)


def test_retirement_does_not_adopt_a_replacement_with_the_old_finished_checkouts_gitfile(subject):
    entry = _retain(subject)
    checkout = entry / "repo.noindex"
    link = (checkout / ".git").read_bytes()
    checkout.rename(entry.parent / "old-checkout")  # keep the original inode allocated
    force_rmtree(subject.repo)
    checkout.mkdir()
    (checkout / ".git").write_bytes(link)
    (checkout / "unrelated").write_bytes(b"foreign files")
    report = _prune(subject)
    assert report["checkouts_removed"] == 0 and report["errors"], report
    assert (checkout / "unrelated").read_bytes() == b"foreign files"


def test_a_measured_removal_preserves_the_legacy_spelling_until_both_names_are_clear(subject, monkeypatch):
    from ouroboros.tools.review_checkout import _discard_checkout

    entry = _retain(subject)
    legacy = entry / "repo"
    _git(subject.repo, "worktree", "move", str(entry / "repo.noindex"), str(legacy))
    (entry / CHECKOUT_MARKER).unlink()  # before the marker and .noindex rule
    assert (legacy / "a.txt").read_bytes() == b"two\n"
    with monkeypatch.context() as fault:
        def partial(_real):
            (legacy / "a.txt").unlink(missing_ok=True)
            return subprocess.CompletedProcess([], 128, b"", b"partial removal")
        _fault(fault, "worktree remove", partial, times=2)
        assert "partial removal" in _discard_checkout(str(subject.repo), entry, legacy, task_id=TASK)
    marker = json.loads((entry / CHECKOUT_MARKER).read_bytes())
    assert marker["removal_checkout"] == legacy.name and marker["removal_ended"] and not (legacy / "a.txt").exists()
    other = entry / "repo.noindex"
    other.mkdir()
    (other / "unrelated").write_bytes(b"another copy")
    report = _prune(subject)
    assert not report["checkouts_removed"] and "other checkout spelling" in report["errors"][0]
    assert (other / "unrelated").read_bytes() == b"another copy" and legacy in _registered(subject.repo)
    (other / "unrelated").unlink()
    other.rmdir()
    assert _prune(subject)["checkouts_removed"] == 1 and not entry.exists()
    assert legacy not in _registered(subject.repo)


def test_removal_never_switches_to_a_new_markers_owner_during_keep_acquisition(subject, monkeypatch):
    from contextlib import contextmanager

    from ouroboros import owner_keep
    from ouroboros.tools.review_checkout import _checkout_marker, _discard_checkout

    entry = _retain(subject)
    checkout, gate = entry / "repo.noindex", owner_keep.gate
    marker_path = entry / CHECKOUT_MARKER
    new_owner = "t-next-owner"
    write_task_result(subject.data, new_owner, "completed", result="done")
    marker = _checkout_marker(entry)

    @contextmanager
    def handoff(data, task):
        assert task == TASK
        marker_path.write_text(json.dumps({**marker, "task_id": new_owner}), encoding="utf-8")
        with gate(data, task) as held:
            yield held

    monkeypatch.setattr(owner_keep, "gate", handoff)
    calls = _fault(monkeypatch, "worktree remove", _raises(AssertionError("Git must not start")))
    assert "changed" in _discard_checkout(str(subject.repo), entry, checkout, task_id=TASK)
    assert "worktree remove" not in calls and _checkout_marker(entry)["task_id"] == new_owner
    assert (checkout / "a.txt").read_bytes() == b"two\n"


@pytest.mark.parametrize("contained", [True, False], ids=["measured_job", "root_exit_only"])
def test_windows_checkout_stop_is_not_an_ordinary_git_exit(subject, monkeypatch, contained):
    from contextlib import contextmanager

    from ouroboros import platform_layer
    from ouroboros.tools import review_checkout, shell_process

    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout = entry / "repo.noindex"
    real_start = shell_process.contained_popen
    requests, tracked = [], set()

    class Add:
        pid = 2**31 - 2
        returncode = stdin = stdout = stderr = None

        def poll(self):
            return self.returncode

        def communicate(self, **_kwargs):
            with monkeypatch.context() as native:
                for module in (shell_process, platform_layer):
                    native.setattr(module, "IS_WINDOWS", True)
                shell_process._end_tree(self)
            return b"", b"interrupted fixture"

    child = Add()
    if contained:
        child._ouroboros_job = "fake Git Job"

    def start(popen, args, **kwargs):
        if args[1:3] != ["worktree", "add"]:
            return real_start(popen, args, **kwargs)
        _git(subject.repo, "worktree", "add", "--detach", "--no-checkout", "--lock", "--reason", "initializing",
             str(checkout), "HEAD")
        return child

    def stop_job(job, code=1):
        requests.append((job, code))
        child.returncode = code

    def stop_root(proc):
        assert proc is child
        requests.append(("root", 1))
        child.returncode = 1

    def unexpected(*_args, **_kwargs):
        pytest.fail("this fixture must never send a real signal")

    @contextmanager
    def publish():
        yield lambda proc: tracked.add(proc) if proc is child else None

    with monkeypatch.context() as fault:
        fault.setattr(shell_process, "contained_popen", start)
        fault.setattr(shell_process, "tracked_start", publish)
        fault.setattr(shell_process, "_active_subprocesses", tracked)
        fault.setattr(shell_process, "job_has_running_member", lambda _job: child.returncode is None)
        fault.setattr(platform_layer, "terminate_job", stop_job)
        fault.setattr(platform_layer, "kill_process_tree", stop_root)
        fault.setattr(platform_layer, "kill_pid_tree", unexpected)
        fault.setitem(sys.modules, "_winapi", SimpleNamespace(TerminateProcess=unexpected))
        with pytest.raises(review_checkout.StagedDiffUnavailable, match="interrupted fixture") as error:
            _wave(subject)
    assert requests == ([("fake Git Job", OWNED_STOP_EXIT)] if contained else [("root", 1)])
    assert tracked == (set() if contained else {child})
    assert entry.exists() is (not contained) and (checkout in _registered(subject.repo)) is (not contained)
    assert isinstance(error.value, review_checkout.CheckoutPreparationUnconfirmed) is (not contained)


@pytest.mark.parametrize("phase", ["before_remove", "nonstart", "stopped_and_measured", "stopped_unknown",
                                   "recheck_nonstart", "recheck_unconfirmed"])
def test_manual_stop_preserves_the_exact_checkout_writer_evidence(subject, monkeypatch, phase):
    """The recheck and removal use the real marker/Keep path, with separate simulated command exits."""
    from ouroboros import work_domain
    from ouroboros.storage_free import FreeSpace, _Stopped
    from ouroboros.tools import review_checkout
    from ouroboros.tools.shell_process import CommandStopped
    from ouroboros.work_domain_commands import CommandOwner, own_commands

    entry = _retain(subject)
    marker = review_checkout._checkout_marker(entry)
    owner = FreeSpace(live=lambda _task: False)
    owner._operation = "review-checkout-removal"
    outcome, attempted = {}, []
    during_recheck = phase.startswith("recheck_")

    def checkpoint():
        if phase == "before_remove" and review_checkout._checkout_marker(entry).get("removal_unconfirmed"):
            raise _Stopped()

    def write(_repo, argv, **_kwargs):
        attempted.append(argv)
        assert outcome == {}  # the durable marker records intent; it is not proof that Git started
        assert review_checkout._checkout_marker(entry)["removal_registration"]
        if phase == "nonstart":
            stopped = CommandStopped(argv, "", "", exit_observed=True)
            stopped.process_not_started = True
            raise stopped
        if during_recheck:
            (entry / "repo.noindex" / "a.txt").unlink()
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        stopped = CommandStopped(argv, "", "", exit_observed=phase == "stopped_and_measured")
        stopped.tree_ended = stopped.exit_observed
        raise stopped

    read_git = review_checkout._git_run

    def read(repo, argv, **kwargs):
        if during_recheck and attempted:
            assert argv[-4:] == ["worktree", "list", "--porcelain", "-z"]
            if phase == "recheck_unconfirmed":
                with owner._watch_command():
                    owner._cancel.set()
                    raise CommandStopped(argv, "", "", exit_observed=False)
            stopped = _Stopped()
            stopped.process_not_started = True
            raise stopped
        return read_git(repo, argv, **kwargs)

    error = _Stopped if phase == "before_remove" or during_recheck else CommandStopped
    with monkeypatch.context() as fault:
        fault.setattr(review_checkout, "_checkout_git", write)
        fault.setattr(review_checkout, "_git_run", read)
        with own_commands(CommandOwner(checkpoint, owner._closed, subprocess.run, work_domain.run_in_work)):
            with pytest.raises(error) as raised:
                rp.retire_orphan_checkouts(subject.data, [entry], owner._probe(), owner._closed, outcome=outcome)
    seen = review_checkout._checkout_marker(entry)
    if phase == "before_remove":
        assert seen == marker and outcome == {} and not attempted
    elif phase == "nonstart":
        assert seen == marker and outcome == {} and len(attempted) == 1
    elif phase == "stopped_and_measured" or during_recheck:
        assert len(attempted) == 1 and outcome == {entry: "other"}
        assert seen["removal_ended"] and not seen.get("removal_unconfirmed")
    else:
        assert len(attempted) == 1 and outcome == {entry: "other"}
        assert seen["removal_unconfirmed"] and not seen.get("removal_ended")
    assert bool(getattr(raised.value, "interrupted", False)) is bool(outcome)
    file = entry / "repo.noindex" / "a.txt"
    if during_recheck:
        assert not file.exists()
    else:
        assert file.read_bytes() == b"two\n"
    if phase == "recheck_unconfirmed":
        assert raised.value.unconfirmed and owner._unconfirmed_exits == 1
        owner._stop_finished("running")
        assert owner._last_stop == {"operation": "review-checkout-removal", "phase": "running",
                                    "state": "exit_unconfirmed"}
        # A later operation can finish that exact checkout without treating the unfinished read as a writer.
        assert rp.retire_orphan_checkouts(subject.data, [entry], lambda _task: False,
                                          lambda: False) == {entry: ""}
        assert not entry.exists() and len(_registered(subject.repo)) == 1


def test_a_late_storage_stop_keeps_the_unconfirmed_local_review_remover(subject, monkeypatch):
    from ouroboros import work_domain
    from ouroboros.storage_free import FreeSpace
    from ouroboros.tools import review_checkout
    from ouroboros.work_domain_commands import CommandOwner, own_commands
    from supervisor import git_ops

    entry = _retain(subject)
    owner, seen = FreeSpace(live=lambda _task: False), []

    def unresolved(argv, **options):
        assert argv[-4:-1] == ["worktree", "remove", "--force"]
        assert options["require_settled"] and options["stop_code"] == OWNED_STOP_EXIT
        assert options["stop"] == owner._closed and not owner._closed()
        seen.append(argv[-1])
        error = subprocess.SubprocessError("normal process tree exit not proven")
        error.tree_ended = False
        raise error

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", unresolved)
    with own_commands(CommandOwner(owner._checkpoint, owner._closed, subprocess.run, work_domain.run_in_work,
                                   owner._watch_command)):
        assert rp.retire_orphan_checkouts(subject.data, [entry], owner._probe(), owner._closed) == {entry: "other"}
    assert seen == [str(entry / "repo.noindex")]
    assert review_checkout._checkout_marker(entry)["removal_unconfirmed"]
    owner._operation = "test-removal"
    owner._cancel.set()
    owner._stop_finished("running")
    assert owner._last_stop == {"operation": "test-removal", "phase": "running", "state": "exit_unconfirmed"}
