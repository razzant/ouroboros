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
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from ouroboros import obligations, review_checking_prune as rp, review_operation
from ouroboros.force_remove import force_rmtree
from ouroboros.startup_migrations import prepare_startup_state
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.tools.review_subject import CHECKOUT_MARKER, ReviewSubjectSpec, checkout_token, isolated_checkout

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
    assert report["errors"] == [f"{entry.name}: Git worktree removal failed: {message}"]
    assert report["checkouts_removed"] == 0
    assert (entry / "repo.noindex" / "a.txt").read_text() == "two\n"
    _git(subject.repo, "worktree", "unlock", str(entry / "repo.noindex"))
    report = _prune(subject)
    assert not report["errors"] and report["checkouts_removed"] == 1 and not entry.exists()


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
        if str(cmd[1]) == "reset":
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
    (entry / "repo.noindex" / "still-writing").write_bytes(b"a reset child may still write here")
    write_task_result(subject.data, TASK, "completed", result="done")
    report = _prune(subject)
    assert report["checkouts_removed"] == 0 and not report["errors"], report
    assert report["holds"] == [{"class": "preparation_unconfirmed", "count": 1, "example": entry.name}]
    assert (entry / "repo.noindex" / "still-writing").read_bytes() == b"a reset child may still write here"
    assert entry / "repo.noindex" in _registered(subject.repo)
    assert json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))["materializing"] is True
    assert rp._remove_checkout(entry).endswith("file materialization whose end no wave confirmed")
    _git(subject.repo, "worktree", "remove", "--force", str(entry / "repo.noindex"))
    force_rmtree(entry)
    assert entry / "repo.noindex" not in _registered(subject.repo)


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


class _Interrupted(BaseException):
    """An interruption the preparation does not catch (a signal's exception, a cancelled thread)."""


@pytest.mark.parametrize("left", ["no_git_yet", "list_unreadable", "apply_interrupted"])
def test_a_rerun_and_a_restore_never_remove_or_read_a_preparation_whose_end_no_wave_confirmed(subject, monkeypatch, left):
    """The rerun's verdict comes from the preparation's own marker, never from re-entry: whatever Git or the
    folder look like (no ``.git`` yet, an unreadable registry, a complete add whose apply was interrupted),
    nothing is removed, rebuilt or read, and each fact the message names was observed or says unknown."""
    from ouroboros import work_domain
    from ouroboros.tools import review_subject
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed, restore_released_subject

    entry, real_run, real_sub = subject.data / "state" / "review_checkouts" / subject.name, work_domain.run, subprocess.run
    if left == "apply_interrupted":
        def interrupted(cmd, **kwargs):
            if list(cmd[:2]) == ["git", "apply"]:
                raise _Interrupted()
            return real_sub(cmd, **kwargs)
        monkeypatch.setattr(review_subject.subprocess, "run", interrupted)
        with pytest.raises(_Interrupted):
            _wave(subject)
        monkeypatch.setattr(review_subject.subprocess, "run", real_sub)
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
                "apply_interrupted": ".git present, Git registration registered)"}[left]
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
def test_an_apply_that_returned_is_confirmed_either_way(subject, monkeypatch, ends):
    """``git apply`` returned: a refusal removes what the preparation made, a completion clears ``preparing`` so the
    round's rerun reads the copy in place. One that never returned is judged below, as ``worktree add`` is."""
    from ouroboros.tools import review_subject
    from ouroboros.tools.review_binary_context import StagedDiffUnavailable
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed

    entry, real_sub = subject.data / "state" / "review_checkouts" / subject.name, subprocess.run
    if ends == "refused":
        def refused(cmd, **kwargs):
            if list(cmd[:2]) == ["git", "apply"]:
                return subprocess.CompletedProcess(cmd, 1, b"", b"error: patch does not apply")
            return real_sub(cmd, **kwargs)
        monkeypatch.setattr(review_subject.subprocess, "run", refused)
        with pytest.raises(StagedDiffUnavailable, match="patch does not apply") as refusal:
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
    """#2602: an unmarked copy whose index is another tree is replaced once Git removed its registration or confirms
    it lists none; a lock Git keeps, or a list Git cannot give, keeps it as it is, unread, with what was observed."""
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


def test_a_preparation_git_lists_without_a_lock_is_retired_through_git_once_its_task_is_over(subject, monkeypatch):
    """The visible half of #2602: the add completed and the apply was interrupted, so ``.git`` and a registration with
    no lock show the copy. Once the task is over Git's own removal ends it and the folder goes; a ``locked``
    registration keeps it with Git's message (``test_an_unconfirmed_preparation_is_left_to_its_writer...``)."""
    from ouroboros.tools import review_subject

    real = subprocess.run

    def interrupted(cmd, **kwargs):
        if list(cmd[:2]) == ["git", "apply"]:
            raise _Interrupted()
        return real(cmd, **kwargs)
    monkeypatch.setattr(review_subject.subprocess, "run", interrupted)
    with pytest.raises(_Interrupted):
        _wave(subject)
    monkeypatch.setattr(review_subject.subprocess, "run", real)
    entry = subject.data / "state" / "review_checkouts" / subject.name
    assert json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))["preparing"] is True
    assert (entry / "repo.noindex" / ".git").is_file() and entry / "repo.noindex" in _registered(subject.repo)
    write_task_result(subject.data, TASK, "completed", result="done")
    report = _prune(subject)
    assert report["checkouts_removed"] == 1 and not report["errors"] and not entry.exists(), report
    assert entry / "repo.noindex" not in _registered(subject.repo)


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
    """Replace the first ``times`` runs of one Git verb (``worktree remove``, ``worktree add``, ``reset``, ``apply``,
    ``write-tree``)
    by ``act(real run)``; every other command is real. Returns the verbs run."""
    from ouroboros import work_domain
    from ouroboros.tools import review_subject

    calls, real_domain, real_sub = [], work_domain.run, subprocess.run

    def seam(real):
        def run(cmd, **kwargs):
            words = [str(word) for word in cmd]
            name = " ".join(words[1:3]) if words[1:2] == ["worktree"] else "".join(words[1:2])
            if words[0] == "git" and real is real_domain or name == "apply":
                calls.append(name)
                if name == verb and calls.count(verb) <= times:
                    return act(lambda: real(cmd, **kwargs))
            return real(cmd, **kwargs)
        return run
    monkeypatch.setattr(work_domain, "run", seam(real_domain))
    monkeypatch.setattr(review_subject.subprocess, "run", seam(real_sub))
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
        assert calls.count("worktree remove") == 1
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
    build over it; retirement ends it through Git once the task is over, or keeps it where no ``.git`` is left."""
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
    assert report["checkouts_removed"] == (0 if gone else 1) and entry.exists() is gone, report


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
    verb, act, said = {
        "returned_error": ("apply", lambda _real: subprocess.CompletedProcess([], 1, b"", b"error: no"), "did not apply.*error: no"),
        "never_started": ("apply", never, "did not apply.*WorkDomainRefused"),
        "another_tree": ("apply", lambda _real: subprocess.CompletedProcess([], 0, b"", b""), "is not the frozen subject tree"),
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
    the marker stays ``preparing`` with the answer, and the identical wave starts no Git step and removes nothing."""
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed
    from ouroboros.work_domain import WorkDomainRefused

    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout, looks = entry / "repo.noindex", []

    def listing(real):
        looks.append(1)
        if listed == "registered" and len(looks) == 1:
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
    calls.clear()
    with pytest.raises(CheckoutPreparationUnconfirmed, match="earlier preparation at this path is left"):
        _wave(subject)
    assert not {"worktree add", "worktree remove"} & set(calls) and (entry / CHECKOUT_MARKER).read_bytes() == marker


@pytest.mark.parametrize("step", ["worktree add", "reset", "apply", "write-tree"])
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

    def attempt():
        if caller == "wave":
            with pytest.raises(CheckoutPreparationUnconfirmed) as refusal:
                _wave(subject)
        else:
            with pytest.raises(ValueError, match=r"could not be materialized again \(CheckoutPreparationUnconfirmed") as refusal:
                restore_released_subject(subject.data, mapping)
        return str(refusal.value)
    first = attempt()
    cause = {"timeout": "TimeoutExpired", "unsettled": "WorkDomainUnsettled", "os_error": "OSError('the call broke')"}[end]
    assert cause in first and "its end is not confirmed, so it is kept as it is" in first, first
    index, marker = _index_sha(checkout), (entry / CHECKOUT_MARKER).read_bytes()
    assert json.loads(marker)["preparing"] is True and checkout in _registered(subject.repo)
    assert "worktree remove" not in calls
    calls.clear()
    assert "whose end no wave confirmed" in attempt()
    assert not {"worktree add", "reset", "apply", "worktree remove"} & set(calls)
    assert _index_sha(checkout) == index and (entry / CHECKOUT_MARKER).read_bytes() == marker


def test_a_reset_that_returned_an_error_ends_materializing_even_if_the_removal_is_refused_once(subject, monkeypatch):
    """A ``reset`` whose Git returned nonzero has ended: the copy keeps ``preparing`` (and with it the round's refusal),
    but not ``materializing``, so a removal Git refused once does not hold retirement for good."""
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed

    entry = subject.data / "state" / "review_checkouts" / subject.name
    calls = _fault(monkeypatch, "reset", lambda _real: subprocess.CompletedProcess([], 128, b"", b"fatal: disk full"))
    _fault(monkeypatch, "worktree remove", lambda _real: subprocess.CompletedProcess([], 128, b"", b"fatal: busy"))
    with pytest.raises(CheckoutPreparationUnconfirmed, match="files could not be written: fatal: disk full"):
        _wave(subject)
    assert calls.count("reset") == 1
    marker = json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))
    assert marker["preparing"] is True and "materializing" not in marker, marker
    assert entry / "repo.noindex" in _registered(subject.repo)
    monkeypatch.undo()
    write_task_result(subject.data, TASK, "completed", result="done")
    report = _prune(subject)
    assert report["checkouts_removed"] == 1 and not report["holds"] and not report["errors"], report
    assert not entry.exists() and entry / "repo.noindex" not in _registered(subject.repo)


def test_a_known_refusal_git_will_not_unregister_stays_with_both_reasons(subject, monkeypatch):
    """The apply returned an error, but another holder locked the new worktree: the copy and its ``preparing`` marker
    stay, the message names the refusal and the lock, and the lock is still there."""
    from ouroboros.tools.review_subject import CheckoutPreparationUnconfirmed

    entry = subject.data / "state" / "review_checkouts" / subject.name
    checkout = entry / "repo.noindex"

    def act(_real):
        _git(subject.repo, "worktree", "lock", "--reason", "another reader", str(checkout))
        return subprocess.CompletedProcess([], 1, b"", b"error: patch does not apply")
    _fault(monkeypatch, "apply", act)
    with pytest.raises(CheckoutPreparationUnconfirmed, match="(?s)error: patch does not apply; worktree remove failed") as refusal:
        _wave(subject)
    assert "registered, locked (another reader)" in str(refusal.value)
    assert (checkout / "a.txt").is_file() and checkout in _registered(subject.repo)
    assert json.loads((entry / CHECKOUT_MARKER).read_text(encoding="utf-8"))["preparing"] is True


@pytest.mark.parametrize("left", ["folder_absent", "folder_absent_locked", "no_git", "locked", "ordinary"])
def test_what_a_left_copys_message_promises_is_what_retirement_does(subject, left):
    """Each state's sentence beside the real pass over it once the task is over."""
    from ouroboros.tools.review_subject import _left_facts

    entry = _retain(subject)
    checkout = entry / "repo.noindex"
    if "locked" in left:
        _git(subject.repo, "worktree", "lock", "--reason", "another reader", str(checkout))
    if left.startswith("folder_absent"):
        force_rmtree(entry)
    elif left == "no_git":
        force_rmtree(checkout / ".git") if (checkout / ".git").is_dir() else (checkout / ".git").unlink()
    text = _left_facts(str(subject.repo), checkout)
    promised = {"folder_absent": "goes by folders and finds none here", "no_git": "deletes only the folder",
                "locked": "never releases a lock", "ordinary": "once Git unregisters it"}
    assert [said for said in promised.values() if said in text] == [promised[left.removesuffix("_locked") if
                                                                             left != "locked" else left]], text
    report = _prune(subject)
    removed, listed = {"no_git": (1, True), "ordinary": (1, False)}.get(left, (0, True))
    assert report["checkouts_removed"] == removed and (checkout in _registered(subject.repo)) is listed, report
    assert entry.exists() is (left == "locked") and bool(report["errors"]) is (left == "locked"), report
    if "locked" in left:
        assert "another reader" in _git(subject.repo, "worktree", "list", "--porcelain")
