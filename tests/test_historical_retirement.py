"""The one historical walk (#1180 with #2821): old finished reviewer threads archived, verified and released once,
then the engine registrations Ouroboros minted for its own one-shot folders retired through the engine's own removal.

The engines here are in-memory MOCKS of the Claudexor seams (``tests/test_review_thread_retention.Engine`` for threads;
a project registry with a strict listing, bound inspection and release, and typed refusals). The host's own stores, Keep, task
records and receipts are real. Fixture paths are neutral temporary folders."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import delegate_continuation, delegate_custody_current, maintenance_jobs, owner_keep, task_status
from ouroboros import historical_retirement as hr
from ouroboros import review_thread_retention as rt
from ouroboros.delegate_continuation import still_continuable
from ouroboros.delegate_custody import RunCustody
from ouroboros.delegate_custody_current import runs as stored_runs
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.maintenance_retirement import JOB
from tests import _dialogue as dialogue_test
from tests._bound_registration import BoundRegistry, binding, release
from tests._store_shared import seed_result
from tests.test_delegate_result_taken import owner_chat  # noqa: F401 -- the real owner-chat fixture
from tests.test_review_thread_retention import KEEP, TASK, THREAD, world  # noqa: F401 -- the real thread world
from tests.test_store import document

OLD = "2000-01-01T00:00:00+00:00"


def _walked(root):
    return (maintenance_jobs.job(root, JOB) or {}).get(hr.WALK) or {}


def _upgraded(root):
    """The step as an installation activated it before this walk shipped: its row holds no ``historical_walk``."""
    from ouroboros import store

    with store.open_store(root, write=True) as txn:
        maintenance_jobs.forget_in(txn, JOB, hr.WALK)


def _review_custody(root, *rows):
    """Publish the thread discovery rows to the real store; the engine stays a double."""
    from ouroboros import store

    with store.open_store(root, write=True) as txn:
        for row in rows:
            txn.put_custody(row.run_id, vars(row), state="closed" if row.settled else "held")


@pytest.fixture
def old_thread(world):  # noqa: F811
    """The thread world with its host run older than activation and the task's review seat in custody."""
    world.custody["runs"]["run-1"].started_ts = OLD
    _review_custody(world.root, RunCustody(run_id="run-1", task_id=TASK, root_task_id=TASK, settled=True,
                                         terminal_state="succeeded", source="review_substrate"))
    _upgraded(world.root)
    return world


def test_the_ordinary_pass_holds_an_old_thread_and_the_walk_archives_then_releases_it_once(old_thread):
    report = old_thread.run()
    release = old_thread.release()
    assert report["holds"]["predates_activation"] == 1, "the ordinary pass never releases older material"
    assert release["state"] == "accepted" and old_thread.engine.purged
    receipt = rt.read_thread_export(old_thread.root, TASK, release["receipt"])
    assert receipt["verified"] and receipt["coverage"] == "complete", "the whole export was kept before release"
    walked = _walked(old_thread.root)
    assert walked["threads"]["accepted"] == 1 and walked["threads"]["asked"] == 1 and walked["done_at"]
    assert walked["waiting"] == [] and walked["task_holds"] == {}
    text = hr.receipt(walked)
    assert "1 finished reviewer session was archived" in text and "cannot be resumed" in text
    assert [entry for entry in report["observed"] if hr.WALK in entry] == [{hr.WALK: text}]
    calls = list(old_thread.engine.calls)
    old_thread.touch()
    old_thread.run()
    old_thread.run()
    assert [call for call in old_thread.engine.calls[len(calls):] if call[0] in ("export", "retire")] == [], (
        "an accepted thread is never exported again, and the walk is over")


def test_thread_discovery_bounds_each_body_read_to_its_initial_run_ids(old_thread, monkeypatch):
    from contextlib import closing

    from ouroboros import store
    from tests._store_journal_shared import exclusive_hold, use_journal

    r = old_thread
    use_journal(monkeypatch, "PERSIST")
    helpers = [RunCustody(run_id=f"earlier-helper-{i:03}", task_id=f"helper-{i:03}", settled=True)
               for i in range(140)]
    _review_custody(r.root, *helpers,
                    RunCustody(run_id="run-2", task_id=TASK, source="review_substrate_followup", settled=True))
    assert not store.wal_file(store.store_path(r.root))
    seed_result(r.root, "after-list", document("after-list", "completed"))
    batches, inserted = [], []
    raw, decode = store.Txn.custody_raw_rows, delegate_custody_current._decode

    def body_batch(txn, where="", params=()):
        rows = raw(txn, where, params)
        if any(rid.startswith("earlier-helper-") or rid in ("run-1", "run-2", "z-late") for rid in rows):
            batches.append(set(rows))
        return rows

    def after_capture(row):
        if row["run_id"].startswith("earlier-helper-") and not inserted:
            with closing(exclusive_hold(store.store_path(r.root), wait_sec=0)) as writer:
                writer.rollback()  # an independent writer could take the actual PERSIST database
            _review_custody(r.root, RunCustody(run_id="z-late", task_id="after-list", source="review_substrate",
                                             settled=True))
            inserted.append(True)
        return decode(row)

    monkeypatch.setattr(store.Txn, "custody_raw_rows", body_batch)
    monkeypatch.setattr(delegate_custody_current, "_decode", after_capture)
    r.run()
    assert inserted == [True] and r.release()["state"] == "accepted"
    assert _walked(r.root)["threads"]["asked"] == 1  # one preexisting reviewer task, despite two runs
    assert set.union(*batches) == {*(row.run_id for row in helpers), "run-1", "run-2"}
    assert len(batches) > 1 and max(map(len, batches)) <= 128, [len(batch) for batch in batches]


def test_a_kept_task_is_held_once_and_never_waits(old_thread):
    owner_keep.set_owner_keep(old_thread.root, TASK, keep=True, source=KEEP)
    old_thread.run()
    walked = _walked(old_thread.root)
    assert not old_thread.release() and not old_thread.engine.purged
    assert walked["task_holds"] == {TASK: ["owner_keep"]} and walked["waiting"] == [] and walked["done_at"]
    assert "sessions of 1 task stay as they are" in hr.receipt(walked)


def test_work_not_over_waits_in_the_walk_and_is_released_with_the_cutoff_lifted_when_it_ends(old_thread):
    old_thread.continuable["value"] = True
    old_thread.run()
    walked = _walked(old_thread.root)
    assert walked["waiting"] == [TASK] and walked["task_holds"] == {TASK: ["continuable"]}
    assert hr.owed(maintenance_jobs.job(old_thread.root, JOB)), "the step owes the waiting task"
    assert "1 task with sessions waits for work that is not over and is released" in hr.receipt(walked)
    old_thread.continuable["value"] = False
    report = old_thread.run()  # no new terminal write: the walk's own waiting set asks it, historically
    assert old_thread.release()["state"] == "accepted" and report["accepted"] == 1
    walked = _walked(old_thread.root)
    assert walked["waiting"] == [] and walked["task_holds"] == {} and walked["threads"]["accepted"] == 1
    assert not hr.owed(maintenance_jobs.job(old_thread.root, JOB))


def test_a_partial_export_is_held_with_its_receipt_and_nothing_is_released(old_thread):
    old_thread.engine.coverage, old_thread.engine.gaps = "partial", [{"code": "native_unreadable"}]
    old_thread.run()
    release = old_thread.release()
    assert release["state"] == "held" and release["holds"] == ["export_partial"] and not old_thread.engine.purged
    assert not [call for call in old_thread.engine.calls if call[0] in ("item", "retire")]
    assert _walked(old_thread.root)["task_holds"] == {TASK: ["export_partial"]}


def test_a_stop_keeps_the_walk_open_at_its_cursor(old_thread):
    rt.retire_finished_review_threads(
        old_thread.root, engine=old_thread.engine, live=lambda _t: False, census=set(), should_stop=lambda: True)
    assert not old_thread.release() and not _walked(old_thread.root).get("threads_done_at")
    old_thread.run()
    assert old_thread.release()["state"] == "accepted" and _walked(old_thread.root)["done_at"]


# ---- registrations ------------------------------------------------------------------------------------------


class Registry(BoundRegistry):
    """An in-memory registry with guarded release, addressed reads and independent list snapshots."""

    def __init__(self, projects):
        self.store_identity, self.projects, self.deleted, self.refuse = "store-1", dict(projects), [], {}
        self.listed, self.lost, self.malformed = 0, [], False
        self.lose_after_effect = set()  # removed by the engine, but the answer never reaches the host
        self.bad_receipt = set()  # an answer that names no removal
        self.linger = {}  # id -> root the list still shows after a removal (a readback mismatch)

    def thread_retirement_supported(self):
        return True

    def project_registrations(self):
        self.listed += 1
        if self.malformed:
            raise ClaudexorUnavailable("malformed_response", "Claudexor project list is malformed")
        rows = {**self.linger, **self.projects}
        return [{"id": pid, "root": root} for pid, root in sorted(rows.items())]

    def registered_root(self, project_id):
        return self.projects.get(project_id)

    def release_registered(self, project_id):
        self.deleted.append(project_id)
        if self.lost:
            raise self.lost.pop(0)
        if project_id in self.refuse:
            raise ClaudexorUnavailable(self.refuse[project_id], "refused", status_code=409)
        if project_id not in self.projects:
            return "absent"
        self.projects.pop(project_id)
        if project_id in self.lose_after_effect:
            raise ClaudexorUnavailable("daemon_unreachable", "answer lost", status_code=0)
        if project_id in self.bad_receipt:
            return {}
        return "released"

    def close(self):
        pass


LOST = ClaudexorUnavailable("daemon_unreachable", "lost", status_code=0)


@pytest.fixture
def registrations(tmp_path, monkeypatch):
    """An upgraded install on a real store; custody rows name engine projects bound to store-1; real task records."""
    from ouroboros import store
    from ouroboros.utils import machine_json

    root = tmp_path / "data"
    (root / "state" / "review_checkouts").mkdir(parents=True)
    rows, continuable, waits = [], {"value": False}, set()
    mirrored = {}

    def sync():
        """Publish fixture mutations via the real store before an observation; other writers keep their own rows."""
        wanted = {row.run_id: machine_json(vars(row)) for row in rows}
        if wanted != mirrored:
            with store.open_store(root, write=True) as txn:
                for row in rows:
                    if wanted[row.run_id] != mirrored.get(row.run_id):
                        txn.put_custody(row.run_id, vars(row), state="closed" if row.settled else "held")
                for rid in mirrored.keys() - wanted.keys():
                    txn.conn.execute("DELETE FROM custody_runs WHERE run_id=?", (rid,))
            mirrored.clear()
            mirrored.update(wanted)

    monkeypatch.setattr(delegate_continuation, "still_continuable", lambda *_a, **_k: continuable["value"])
    monkeypatch.setattr(task_status, "task_subtree_has_live_queue_rows", lambda _root, _task: False)
    task = rt._Pass.task
    monkeypatch.setattr(rt._Pass, "task", lambda self, task_id, historical=False: rt.WAIT if task_id in waits
                        else task(self, task_id, historical))

    def minted(name):
        folder = root / "state" / "review_checkouts" / name
        folder.mkdir()
        return str(folder)

    def custody(run_id, project_id, task="task-r1", status="completed", **facts):
        seed_result(root, task, document(task, status))
        if project_id in engine.projects and not facts.get("invocation_id"):
            facts.setdefault("project_resolution", {**binding("store-1", engine.projects[project_id]),
                                                    "registration_created": True})
            facts.setdefault("request_event", {"invocation_id": "", "project_id": project_id,
                                               "registration_workspace": ""})  # direct project use only
        rows.append(RunCustody(run_id=run_id, task_id=task, root_task_id=task, project_id=project_id, settled=True,
                               terminal_state="succeeded", **{"daemon_store_id": "store-1", **facts}))

    engine = Registry({})
    rt.retire_finished_review_threads(root, engine=engine, live=lambda _t: False, census=set())  # activation
    _upgraded(root)
    install = SimpleNamespace(root=root, engine=engine, rows=rows, minted=minted, custody=custody,
                              continuable=continuable, waits=waits, sync=sync)

    def run(**kw):
        sync()
        return rt.retire_finished_review_threads(root, engine=engine, live=lambda _t: False,
                                                 census=kw.get("census", set()))

    install.run = run
    return install


def _outcomes(report):
    return {entry["historical_registration"]["project_id"]: entry["historical_registration"]
            for entry in report["observed"] if "historical_registration" in entry}


def _case_variant(folder):
    """The same folder spelled with the first character of its name in the other case."""
    path = Path(folder)
    flipped = path.name[0].swapcase() + path.name[1:]
    assert path.name and flipped != path.name, "a minted folder name has a flippable first character"
    return str(path.with_name(flipped))


def test_a_recorded_root_spelling_the_folder_in_another_case_is_not_a_mismatch(registrations, monkeypatch):
    """The engine's list may spell a folder in another case (a Windows drive letter) than the creator's receipt,
    which names the engine's own record: the walk retires it, asking and releasing at the receipt's exact root,
    never the list's spelling; only a genuinely different folder is kept as root_mismatch."""
    import os

    r = registrations
    folder, other, elsewhere = r.minted("c1"), r.minted("c2"), r.minted("c3")
    receipt = _case_variant(folder)
    r.engine.projects.update({"p-1": receipt, "p-2": other})  # the engine's records, as its POST answered
    r.custody("run-a", "p-1", project_resolution={**binding("store-1", receipt), "registration_created": True})
    r.custody("run-b", "p-2", project_resolution={**binding("store-1", elsewhere), "registration_created": True})
    listing = r.engine.project_registrations
    monkeypatch.setattr(r.engine, "project_registrations", lambda: [
        {**row, "root": folder} if row["id"] == "p-1" else row for row in listing()])
    monkeypatch.setattr(os.path, "normcase", lambda path: path.lower() if isinstance(path, str) else path)
    outcomes = _outcomes(r.run())
    assert outcomes["p-1"]["outcome"] == "removed", "the same folder in another case retires"
    assert r.engine.deleted == ["p-1"] and outcomes["p-1"]["receipt"]["root"] == receipt != folder
    assert (outcomes["p-2"]["outcome"], outcomes["p-2"].get("code")) == ("held", "root_mismatch")


def test_a_recorded_alias_spelling_of_the_same_folder_is_held_never_resolved(registrations):
    """Recorded roots are compared lexically and never resolved per row (the folder may be gone): an alias
    spelling of the same folder stays held as root_mismatch, the fail-safe keep."""
    r = registrations
    real = r.minted("real")
    alias = r.root / "alias"
    alias.symlink_to(real, target_is_directory=True)
    r.engine.projects["p-1"] = real
    r.custody("run-a", "p-1", project_resolution={**binding("store-1", str(alias)),
                                                   "registration_created": True})
    outcomes = _outcomes(r.run())
    assert (outcomes["p-1"]["outcome"], outcomes["p-1"].get("code")) == ("held", "root_mismatch")


def test_only_proven_minted_registrations_of_this_store_whose_work_ended_are_removed(registrations, tmp_path):
    owner_repo = tmp_path / "owner-repo"
    owner_repo.mkdir()
    r = registrations
    r.engine.projects.update({"p-minted": r.minted("c1"), "p-owner": str(owner_repo), "p-foreign": r.minted("c2"),
                              "p-persistent": r.minted("c3"), "p-owned": r.minted("c4"), "p-open": r.minted("c5"),
                              "p-unbound": r.minted("c6"), "p-other": r.minted("c7"), "p-moved": r.minted("c8")})
    r.custody("run-a", "p-minted")
    r.custody("foreign-store", "p-minted", task="foreign", daemon_store_id="store-2", project_owned=True)
    r.custody("foreign-work", "p-minted", task="foreign", project_persistent=True, engine_ref={
        "kind": "work", "descriptor": "/work/engine.json", "store": "store-1"})
    r.rows[-1].settled = False
    owner_keep.set_owner_keep(r.root, "foreign", keep=True, source=KEEP)
    r.custody("run-b", "p-owner")  # a delegated run on the owner's own project: never ours to retire
    r.custody("run-c", "p-persistent", project_persistent=True)
    r.custody("run-d", "p-owned", project_owned=True)  # still owned: the ordinary sweep's
    r.custody("run-e", "p-open", task="task-r2")
    r.rows[-1].settled = False
    r.custody("run-f", "p-unbound", daemon_store_id="")  # a legacy run never bound to a store
    r.custody("run-g", "p-other", daemon_store_id="store-2")  # the same id another store named
    elsewhere = r.minted("c9")
    r.custody("run-h", "p-moved", invocation_id="inv-h", request_event={  # its scope named another folder
        "invocation_id": "inv-h", "project_id": "p-moved", "registration_workspace": "",
        "request": {"scope": {"kind": "project", "root": elsewhere}}})
    report = r.run()
    outcomes = _outcomes(report)
    assert r.engine.deleted == ["p-minted"], "nothing custody does not prove ours, ended and of this store goes"
    assert outcomes["p-minted"]["outcome"] == "removed" and outcomes["p-minted"]["receipt"]["state"] == "released"
    assert {pid: (o["outcome"], o.get("code")) for pid, o in outcomes.items() if pid != "p-minted"} == {
        "p-owner": ("held", "ownership_unproven"), "p-persistent": ("held", "persistent"),
        "p-owned": ("held", "custody_owned"), "p-open": ("held", "run_unsettled"),
        "p-unbound": ("held", "store_unproven"), "p-other": ("held", "store_unproven"),
        "p-moved": ("held", "root_mismatch")}
    assert "p-foreign" not in outcomes, "a project no custody row names is not a candidate at all"
    walked = _walked(r.root)
    assert walked["registrations"] == {"candidates": 8, "removed": 1, "absent": 0, "kept": {}, "listed_after_removal": 0,
                                       "held": {"ownership_unproven": 1, "persistent": 1, "custody_owned": 1,
                                                "run_unsettled": 1, "store_unproven": 2, "root_mismatch": 1}}
    assert walked["done_at"] and "removed_ids" not in walked and "pending" not in walked
    text = hr.receipt(walked)
    assert "1 engine project Ouroboros had registered for its own temporary folders was removed" in text
    assert "7 projects stay registered" in text and "not bound to this engine store" in text
    listed, deleted = r.engine.listed, list(r.engine.deleted)
    r.run()
    r.run()
    assert (r.engine.listed, r.engine.deleted) == (listed, deleted), "once: an over walk asks the engine nothing"


@pytest.mark.parametrize("change", ["legacy", "root_changed"])
def test_historical_release_needs_support_and_the_same_binding_at_mutation(registrations, monkeypatch, change):
    r = registrations
    folder = r.engine.projects["p"] = r.minted("old")
    r.custody("ended", "p")
    if change == "legacy":
        monkeypatch.setattr(r.engine, "operations", lambda: [])
    else:
        # Keep the discovery snapshot and the addressed read valid, then move the registration.
        read_or_release = r.engine.bound_registration

        def moved(pid, store, root, *, release=False):
            if release:
                r.engine.projects[pid] = r.minted("new-folder")
            return read_or_release(pid, store, root, release=release)
        monkeypatch.setattr(r.engine, "bound_registration", moved)
    r.run()
    assert not r.engine.deleted and _walked(r.root)["registrations"]["removed"] == 0
    assert "p" in r.engine.projects and (r.engine.projects["p"] == folder) == (change == "legacy")
    assert not delegate_custody_current.removal_status(r.root, "p", {"daemon_store_id": "store-1"})[0]


def test_the_engines_typed_answers_decide_and_a_kept_or_live_task_holds(registrations):
    r = registrations
    r.engine.projects.update({"p-threads": r.minted("c1"), "p-run": r.minted("c2"), "p-kept": r.minted("c3"),
                              "p-live": r.minted("c4"), "p-gone": r.minted("c5")})
    r.engine.refuse.update({"p-threads": "project_has_threads", "p-run": "project_has_active_run"})
    r.custody("run-a", "p-threads")
    r.custody("run-b", "p-run")
    r.custody("run-c", "p-kept", task="task-kept")
    owner_keep.set_owner_keep(r.root, "task-kept", keep=True, source=KEEP)
    # An unlisted project is not itself a candidate. Its START proves no separate workspace use;
    # the absent registry entry alone says nothing about other folders its run may have used.
    r.custody("run-d", "p-unlisted", task="task-gone", request_event={"registration_workspace": ""})
    r.custody("run-e", "p-live", task="task-live", status="running")
    r.custody("run-f", "p-gone")
    r.engine.linger["p-gone"] = r.engine.projects.pop("p-gone")  # listed in the snapshot, absent in the addressed read
    report = r.run()
    walked = _walked(r.root)["registrations"]
    assert walked["kept"] == {"project_has_threads": 1, "project_has_active_run": 1} and walked["absent"] == 1
    assert walked["held"] == {"owner_keep": 1, "task_not_proven_over": 1} and walked["removed"] == 0
    assert sorted(r.engine.deleted) == ["p-run", "p-threads"]
    assert "p-unlisted" not in _outcomes(report)
    text = hr.receipt(_walked(r.root))
    assert "the engine kept 2 projects" in text and "still hold sessions" in text and "already gone" in text


@pytest.mark.parametrize(("lane", "kept"), [("custody_kept", True), ("custody", False)])
def test_a_remembered_refusal_is_kept_and_an_unanswered_removal_holds(registrations, lane, kept):
    """The lane the ordinary sweep left behind decides: the engine's proven keep (``custody_kept``) is
    a keep for its threads, never an unanswered removal; a release whose answer never came stays held."""
    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    delegate_custody_current.mark_removal(r.root, "p-1", {"daemon_store_id": "store-1"}, lane)
    r.run()
    walked = _walked(r.root)["registrations"]
    assert r.engine.deleted == [] and walked["removed"] == 0
    if kept:
        assert walked["kept"] == {"project_has_threads": 1} and walked["held"] == {}
        assert "the engine kept 1 project" in hr.receipt(_walked(r.root))
    else:
        assert walked["kept"] == {} and walked["held"] == {"engine_unanswered": 1}


@pytest.mark.parametrize(('hold_by', 'kind', 'why'), [
    ('owned', 'held', 'custody_owned'), ('owed-unknown', 'held', 'custody_owned'),
    ('persistent', 'held', 'persistent'), ('custody', 'held', 'engine_unanswered'),
    ('custody_kept', 'kept', 'project_has_threads'),
])
def test_a_known_registration_hold_never_opens_the_workspace_window(registrations, monkeypatch, hold_by, kind, why):
    from ouroboros import delegate_registration_policy as policy, delegate_workspace_hold as workspace

    r = registrations
    folder = r.engine.projects['p-1'] = r.minted('already-held')
    r.custody('run-a', 'p-1', project_owned=hold_by == 'owned', project_persistent=hold_by == 'persistent')
    if hold_by == 'owed-unknown':
        assert policy.owe_registration(r.root, 'p-1', binding('store-1', folder), uses=({workspace.UNKNOWN: True},))
    if hold_by.startswith('custody'):
        # The remembered engine answer or outstanding release takes precedence over the ordinary duty.
        assert policy.owe_registration(r.root, 'p-1', binding('store-1', folder))
        delegate_custody_current.mark_removal(r.root, 'p-1', {'daemon_store_id': 'store-1'}, hold_by)
    monkeypatch.setattr(workspace.FolderView, 'observe', lambda _self: pytest.fail('no workspace work is owed'))
    outcome = _outcomes(r.run())['p-1']
    assert (outcome['outcome'], outcome['code']) == (kind, why)
    assert not r.engine.deleted and not _walked(r.root).get('workspace_waits')


@pytest.mark.parametrize(("binding", "holds"), [
    ({}, True),
    ({"daemon_store_id": "store-1"}, True),
    ({"store_identity_unproven": True, "handshake_store_id": "store-2"}, True),
    ({"daemon_store_id": "store-2"}, False),
    ({"engine_ref": {"kind": "work", "descriptor": "different-engine", "store": "store-1"}}, False),
], ids=["unbound", "this-store", "handshake-only", "other-store", "other-engine"])
def test_a_start_still_pending_on_a_registration_holds_it(registrations, binding, holds):
    """A start request naming the project whose POST answer never came (its outcome unknown) may have a run there,
    or land one: the walk holds the registration as it holds one an unsettled run names."""
    from ouroboros import delegate_custody

    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    assert delegate_custody.record_start_requested(
        r.root, run_id="", task_id="task-r2", invocation_id="inv-r2", idempotency_key="inv-r2",
        request={"prompt": "p", "scope": {"kind": "project", "root": r.engine.projects["p-1"]}},
        project_id="p-1", route="r", **binding)
    r.run()
    assert r.engine.deleted == ([] if holds else ["p-1"])
    assert _walked(r.root)["registrations"]["held"] == ({"run_unsettled": 1} if holds else {})


@pytest.mark.parametrize("change", ["keep", "persistent", "continuable"])
def test_a_proof_lost_between_the_check_and_the_effect_sends_nothing(registrations, monkeypatch, change):
    """Keep, persistence or a Continue offer that lands after the first check and before the removal: every proof
    is made again under the project lock, and Keep's own gate is held across the effect."""
    from ouroboros import delegate_custody_usage

    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    lock = delegate_custody_usage.project_retirement_lock

    def racing(root, project_id, **kwargs):
        if project_id == "p-1":
            if change == "keep":
                owner_keep.set_owner_keep(root, "task-r1", keep=True, source=KEEP)
            elif change == "persistent":
                r.rows[0].project_persistent = True
                r.sync()
            else:
                r.continuable["value"] = True
        return lock(root, project_id, **kwargs)

    monkeypatch.setattr(delegate_custody_usage, "project_retirement_lock", racing)
    r.run()
    expected = {"keep": "owner_keep", "persistent": "persistent", "continuable": "continuable"}[change]
    assert r.engine.deleted == [] and _walked(r.root)["registrations"]["held"] == {expected: 1}


@pytest.mark.parametrize("burst", [False, True], ids=["one-refresh", "every-observation"])
def test_late_terminal_cost_refresh_does_not_abandon_a_registration(registrations, monkeypatch, burst):
    """The actual cost writer changes the document stamp without asking for Continue."""
    from ouroboros import task_store
    from ouroboros.delegate_workspace_hold import ROUNDS
    from supervisor.events_task_done import _refresh_terminal_task_cost
    from tests.test_terminal_cost_reconciliation import attempt

    r = registrations
    pid, task_id = "p-1", "task-r1"
    r.engine.projects[pid] = r.minted("late-cost")
    r.custody("run-a", pid)
    gate, refreshed = owner_keep.gate, []
    monkeypatch.setattr(delegate_continuation, "still_continuable", still_continuable)

    def before_gate(root, task, **kw):
        if task == task_id and (burst or not refreshed):
            before = task_store.signature(root, task)
            attempt(r, task)
            assert _refresh_terminal_task_cost(root, task)
            refreshed.append(task_store.signature(root, task) != before)
        return gate(root, task, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(owner_keep, "gate", before_gate)
        first = r.run()
    assert refreshed and all(refreshed), "the real terminal projection rewrote the task during retirement"
    assert _walked(r.root)["registrations"]["held"] == {}
    if burst:
        assert 1 < len(refreshed) <= ROUNDS + 1, "churn consumes only the existing attempt budget"
        assert first["holds"]["run_unsettled"] == 1 and not r.engine.deleted
        assert _walked(r.root)["deferred"] == {pid: []}
        r.run()
    else:
        assert refreshed == [True] and r.engine.deleted == [pid], "quiet re-observation in the same pass"
    r.run()
    assert r.engine.deleted == [pid] and _walked(r.root)["registrations"]["removed"] == 1


def test_terminal_cost_refresh_between_negative_continue_checks_is_not_a_continue(registrations, monkeypatch):
    from ouroboros import task_store
    from supervisor.events_task_done import _refresh_terminal_task_cost
    from tests.test_terminal_cost_reconciliation import attempt

    r = registrations
    pid, task = 'p-main', 'task-r1'
    folder = r.engine.projects[pid] = r.minted('shared-direct-task')
    r.custody('run-a', pid, task=task)
    r.custody('run-b', pid, task=task,
              project_resolution={**binding('store-1', folder), 'registration_created': False})
    reads = []

    def observe(root, row, *args, ownership, **kw):
        verdict = still_continuable(root, row, *args, ownership=ownership, **kw)
        reads.append((row.run_id, verdict, ownership.stamps[task]))
        if len(reads) == 1:
            attempt(r, task)
            assert _refresh_terminal_task_cost(root, task)
            assert task_store.signature(root, task) != reads[0][2]
        return verdict

    monkeypatch.setattr(delegate_continuation, 'still_continuable', observe)
    r.run()
    assert {reads[0][0], reads[1][0]} == {'run-a', 'run-b'}
    assert not reads[0][1] and not reads[1][1] and reads[0][2] != reads[1][2]
    assert _walked(r.root)['registrations']['held'] == {}
    assert len(reads) >= 4, 'the mismatched proofs require another observation'
    r.run()
    assert r.engine.deleted == [pid] and _walked(r.root)['registrations']['removed'] == 1


def test_a_terminal_cost_refresh_inside_a_continue_check_is_not_a_continue(registrations, monkeypatch):
    """The real cost writer rewrites the task while the walk's own Continue check reads it: a yes that says only that
    the read moved is proved again, never kept as a Continue."""
    from ouroboros import owner_continue
    from supervisor.events_task_done import _refresh_terminal_task_cost
    from tests.test_terminal_cost_reconciliation import attempt

    r = registrations
    pid, task = 'p-1', 'task-r1'
    r.engine.projects[pid] = r.minted('refresh-in-check')
    r.custody('run-a', pid)
    offer, refreshed = owner_continue.continuation_offer, []

    def refreshing(result, task_id):
        if task_id == task and not refreshed:
            attempt(r, task)
            refreshed.append(_refresh_terminal_task_cost(r.root, task))
        return offer(result, task_id)

    def observe(drive, row, *args, **kw):
        with monkeypatch.context() as patch:
            if row.run_id == 'run-a':  # the walk's own check of the direct run, after it read the task
                patch.setattr(owner_continue, 'continuation_offer', refreshing)
            return still_continuable(drive, row, *args, **kw)

    monkeypatch.setattr(delegate_continuation, 'still_continuable', observe)
    r.run()
    assert refreshed == [True] and r.engine.deleted == [pid]
    assert _walked(r.root)['registrations']['held'] == {} and _walked(r.root)['registrations']['removed'] == 1


def test_keep_saved_while_the_gate_check_runs_is_read_inside_the_gate(registrations, monkeypatch):
    """The last check before the request is Keep's own gate: a Keep saved after every other proof still stops it."""
    from ouroboros import owner_keep as keep_module

    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    gate = keep_module.gate

    def gate_after_keep(root, task_id, **kw):
        keep_module.set_owner_keep(root, task_id, keep=True, source=KEEP)
        return gate(root, task_id, **kw)

    monkeypatch.setattr(keep_module, "gate", gate_after_keep)
    r.run()
    assert r.engine.deleted == [] and _walked(r.root)["registrations"]["held"] == {"owner_keep": 1}


def test_a_busy_task_gate_sends_nothing_and_holds_after_a_second_pass(registrations):
    from ouroboros.task_custody import task_custody_lock

    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    with task_custody_lock(r.root, "task-r1", timeout_sec=5) as locked:  # another holder of the task's custody
        assert locked
        r.run()
        assert r.engine.deleted == [] and not _walked(r.root).get("done_at")
        r.run()
    assert r.engine.deleted == [] and _walked(r.root)["registrations"]["held"] == {"busy": 1}


def test_a_malformed_list_proves_nothing_and_a_valid_empty_list_is_an_answer(registrations):
    r = registrations
    r.custody("run-a", "p-1")
    r.engine.malformed = True
    report = r.run()
    assert report["holds"].get("historical_projects_unread") == 1 and not _walked(r.root).get("done_at")
    r.engine.malformed = False
    r.run()  # valid and empty: custody's project is not in this store's list
    assert _walked(r.root)["done_at"] and r.engine.deleted == [] and _walked(r.root)["registrations"]["candidates"] == 0


def test_an_unverified_receipt_is_unknown_and_reconciled_by_address(registrations):
    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    r.engine.bad_receipt.add("p-1")  # the engine removed it but answered with no receipt
    r.run()
    walked = _walked(r.root)
    assert walked["pending"]["project_id"] == "p-1" and walked["registrations"]["removed"] == 0
    r.run()
    walked = _walked(r.root)
    assert r.engine.deleted == ["p-1"], "an unknown effect is never repeated before the list answers"
    assert walked["registrations"]["gone_after_unknown"] == 1 and walked["registrations"]["removed"] == 0
    assert "whether that request removed it is unknown" in hr.receipt(walked) and walked["done_at"]


def test_a_lost_answer_after_the_effect_is_gone_after_unknown_never_removed(registrations):
    r = registrations
    folder = r.minted("c1")  # the native spelling the host minted and the engine lists, recorded as it is
    r.engine.projects["p-1"] = folder
    r.custody("run-a", "p-1")
    r.engine.lose_after_effect.add("p-1")
    r.run()
    assert _walked(r.root)["pending"] == {"project_id": "p-1", "root": folder, "store_id": "store-1", "shared": True}
    facts = {"daemon_store_id": "store-1"}
    assert delegate_custody_current.removal_status(r.root, "p-1", facts)[0] == "historical"
    r.run()
    assert not delegate_custody_current.removal_status(r.root, "p-1", facts)[0]
    assert r.engine.deleted == ["p-1"] and _walked(r.root)["registrations"]["gone_after_unknown"] == 1


@pytest.mark.parametrize(("lane", "saved"), [("historical_walk", True), ("historical", True), ("historical", False),
                                             ("historical_walk", False)],
                         ids=["older-walk-lane", "carried-historical-mark", "mark-without-intent",
                              "older-walk-mark-without-intent"])
def test_what_no_shared_intent_proves_is_only_read_and_never_sent_again(registrations, lane, saved):
    """The lane alone proves nothing about the request that left: only a ``shared`` intent saved before it does. An older
    walk's id-only DELETE, a ``historical`` mark carried over from that format and a mark whose saved intent is missing
    or already cleared are read: a present registration is held, no second request leaves from the walk or from
    custody, and the walk goes on with its cursor past the project."""
    r = registrations
    root = r.engine.projects["p"] = r.minted("old")
    r.custody("run", "p")
    facts = {"daemon_store_id": "store-1"}
    if saved:
        maintenance_jobs.record(r.root, JOB, **{hr.WALK: {"pending": {"project_id": "p", "root": root, "store_id": "store-1"}}})
    if not (saved and lane == "historical_walk"):  # an older walk's saved intent is itself that lane; else a mark was written
        delegate_custody_current.mark_removal(r.root, "p", facts, lane)
    assert delegate_custody_current.removal_status(r.root, "p", facts)[0] == lane

    def custody_cannot_repeat():
        with pytest.raises(ClaudexorUnavailable, match="unconfirmed"):
            release(r.root, r.engine, "p", facts, registration_root=root)
        assert r.engine.deleted == []

    custody_cannot_repeat()
    r.run()
    walked = _walked(r.root)
    assert r.engine.deleted == [], "a second request would be of a kind nobody proved the first was"
    assert walked["registrations"]["held"] == {"engine_unanswered": 1} and "pending" not in walked
    assert walked["project_cursor"] == "p" and walked["done_at"] and walked["registrations"]["removed"] == 0
    if saved and lane == "historical_walk":  # carried on as the lane that is only read
        assert delegate_custody_current.removal_status(r.root, "p", facts)[0] == "historical_walk"
    custody_cannot_repeat()


@pytest.mark.parametrize("case", ["proven", "historical_walk-mark", "no-intent", "unshared", "no-root", "other-id",
                                  "other-root", "other-store", "other-engine"])
def test_a_saved_intent_proves_a_repeat_only_for_its_own_store_id_and_root(case):
    """Only the ``historical`` mark with a ``shared`` intent naming exactly this store, id and root proves a repeat."""
    pending = {"project_id": "p-1", "root": "/f", "store_id": "store-1", "shared": True}
    record, project, facts, lane = {"pending": pending}, {"id": "p-1", "root": "/f"}, {"daemon_store_id": "store-1"}, "historical"
    if case == "historical_walk-mark":
        lane = "historical_walk"
    elif case == "no-intent":
        record = {}
    elif case == "unshared":
        record = {"pending": {key: value for key, value in pending.items() if key != "shared"}}
    elif case == "no-root":
        record = {"pending": {**pending, "root": ""}}
    elif case == "other-id":
        project = {**project, "id": "p-2"}
    elif case == "other-root":
        project = {**project, "root": "/g"}
    elif case == "other-store":
        facts = {"daemon_store_id": "store-2"}
    elif case == "other-engine":
        facts = {**facts, "engine_ref": {"kind": "work", "descriptor": "other-engine"}}
    assert hr._repeats(record, project, facts, lane) is (case == "proven")


def test_settling_an_absent_legacy_intent_invalidates_earlier_resolutions(registrations):
    r = registrations
    facts = {"daemon_store_id": "store-1"}
    pending = {"project_id": "p", "root": r.minted("old"), "store_id": "store-1"}
    maintenance_jobs.record(r.root, JOB, **{hr.WALK: {"pending": pending}})
    lane, before = delegate_custody_current.removal_status(r.root, "p", facts)
    assert lane == "historical_walk"
    r.run()
    lane, after = delegate_custody_current.removal_status(r.root, "p", facts)
    assert lane == "" and after and after != before
    assert _walked(r.root)["registrations"]["gone_after_unknown"] == 1
    assert r.engine.deleted == []


def test_legacy_unanswered_release_without_store_remains_unresolved(registrations):
    r = registrations
    pending = {"project_id": "p", "root": r.minted("old")}
    maintenance_jobs.record(r.root, JOB, **{hr.WALK: {"pending": pending}})
    r.run()
    assert _walked(r.root)["registrations"]["held"] == {"store_changed": 1}
    assert delegate_custody_current.removal_status(r.root, "p", {"daemon_store_id": "store-1"})[0] == "store_unproven"
    assert r.engine.deleted == []


def test_a_still_listed_project_after_a_lost_answer_gets_the_same_release_once_more(registrations):
    r = registrations
    r.engine.projects.update({"p-1": r.minted("c1"), "p-2": r.minted("c2")})
    r.custody("run-a", "p-1")
    r.custody("run-b", "p-2")
    r.engine.lost = [TimeoutError("unanswered DELETE")]
    r.run()
    listed = r.engine.listed
    assert r.engine.deleted == ["p-1"] and _walked(r.root)["pending"]["project_id"] == "p-1"
    with pytest.raises(ClaudexorUnavailable, match="unconfirmed"):
        release(r.root, r.engine, "p-1", {"daemon_store_id": "store-1"})
    r.engine.linger["p-2"] = r.engine.projects["p-2"]  # removed, yet the next listing still names it
    r.run()  # still present: the same bound release again, after the same checks, and this time answered
    walked = _walked(r.root)["registrations"]
    assert r.engine.deleted == ["p-1", "p-1", "p-2"] and r.engine.listed > listed
    assert walked["held"] == {} and walked["removed"] == 2 and walked["listed_after_removal"] == 1
    assert "still appeared in the engine's list" in hr.receipt(_walked(r.root))
    r.run()
    assert r.engine.deleted == ["p-1", "p-1", "p-2"], "answered: the one-time walk sends nothing more"


@pytest.mark.parametrize("listed", [True, False])
def test_route_404_never_proves_absence(registrations, listed):
    r = registrations
    folder = r.minted("old")
    if listed:
        r.engine.projects["p"] = folder
    r.engine.lost = [ClaudexorUnavailable("not_found", "missing", status_code=404)]
    assert hr._mapped(lambda: release(r.root, r.engine, "p", {"daemon_store_id": "store-1"}, registration_root=folder,
                                      lane="historical"))[0] == "unknown"
    assert r.engine.deleted == ["p"] and r.engine.listed == 0


def test_a_404_that_is_not_the_projects_own_absence_proves_nothing(registrations):
    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    r.engine.lost = [ClaudexorUnavailable("route_not_found", "no such route", status_code=404)]
    r.run()
    walked = _walked(r.root)
    assert walked["pending"]["project_id"] == "p-1" and walked["registrations"]["absent"] == 0
    r.run()  # the 404 proved nothing either way: still present, the same release goes again and is answered
    walked = _walked(r.root)["registrations"]
    assert r.engine.deleted == ["p-1", "p-1"] and walked["removed"] == 1 and walked["held"] == {}


def test_an_unanswered_release_waits_at_its_project_while_held_then_goes_again(registrations, monkeypatch):
    """Neither an unreadable readback nor a Keep saved after the lost answer writes the release off: the intent,
    the cursor and done_at wait; once the read answers and the Keep is withdrawn, the same release goes again."""
    r = registrations
    r.engine.projects.update({"p-1": r.minted("c1"), "p-2": r.minted("c2")})
    r.custody("run-a", "p-1")
    r.custody("run-b", "p-2", task="task-r2")
    r.engine.lost = [LOST]
    r.run()
    read = r.engine.bound_registration

    def unreadable(project_id, store_id, root, *, release=False):
        if not release:
            raise ClaudexorUnavailable("daemon_unreachable", "no answer", status_code=0)
        return read(project_id, store_id, root, release=True)

    monkeypatch.setattr(r.engine, "bound_registration", unreadable)
    assert r.run()["holds"]["historical_release_unanswered"] == 1, "a waiting pass says why"
    monkeypatch.setattr(r.engine, "bound_registration", read)
    owner_keep.set_owner_keep(r.root, "task-r1", keep=True, source=KEEP)
    assert r.run()["holds"]["historical_release_unanswered"] == 1
    walked = _walked(r.root)
    assert walked["pending"]["project_id"] == "p-1" and not walked.get("done_at") and "project_cursor" not in walked
    assert r.engine.deleted == ["p-1"] and walked["registrations"]["held"] == {}, "nothing written off, nothing sent"
    owner_keep.set_owner_keep(r.root, "task-r1", keep=False, source=KEEP)
    r.run()
    walked = _walked(r.root)
    assert r.engine.deleted == ["p-1", "p-1", "p-2"] and walked["registrations"]["removed"] == 2 and walked["done_at"]


def test_a_root_changed_after_a_lost_answer_is_held_without_a_second_request(registrations):
    from ouroboros.delegate_workspace_hold import folder_release

    r = registrations
    folder = r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    r.engine.lost = [LOST]
    r.run()
    facts = {"daemon_store_id": "store-1"}
    assert folder_release(r.root, folder, facts) == "p-1", "the folder waits for the answer"
    r.engine.projects["p-1"] = r.minted("c-relinked")  # the engine relinked the same id to another folder
    r.run()
    assert r.engine.deleted == ["p-1"] and _walked(r.root)["registrations"]["held"] == {"root_changed": 1}
    assert not delegate_custody_current.removal_status(r.root, "p-1", facts)[0], "a dead binding ends the mark"
    assert not folder_release(r.root, folder, facts)


def _waits(r, report):
    """The conditional request still waits: its intent, the cursor and ``done_at`` stay, and the pass says why."""
    walked = _walked(r.root)
    assert report["holds"]["historical_release_unanswered"] == 1
    assert walked["pending"]["project_id"] == "p-1" and walked["pending"]["shared"] is True
    assert "project_cursor" not in walked and not walked.get("done_at") and hr.owed(maintenance_jobs.job(r.root, JOB))
    assert walked["registrations"]["held"] == {} and walked["registrations"].get("gone_after_unknown", 0) == 0
    assert delegate_custody_current.removal_status(r.root, "p-1", {"daemon_store_id": "store-1"})[0] == "historical"


def _answered_again(r):
    walked = _walked(r.root)
    assert r.engine.deleted == ["p-1", "p-1"] and walked["registrations"]["removed"] == 1 and walked["done_at"]
    assert "pending" not in walked and not delegate_custody_current.removal_status(r.root, "p-1", {"daemon_store_id": "store-1"})[0]


def test_a_changed_served_base_keeps_a_conditional_request_waiting_for_its_own(registrations, monkeypatch):
    """The base now served is not the one that took the request: that is no addressed answer, and another base's
    empty list is none either. The intent, the cursor and ``done_at`` wait; the original base's return settles it."""
    from ouroboros import delegate_custody_usage
    from ouroboros.delegate_registration_policy import engine_facts

    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    r.engine.lost = [LOST]
    r.run()
    assert _walked(r.root)["pending"]["store_id"] == "store-1"
    r.engine.store_identity = "store-2"
    registered = dict(r.engine.projects)
    r.engine.projects.clear()
    locked = []
    retirement_lock = delegate_custody_usage.project_retirement_lock

    def observe(root, project_id, *, engine, **kwargs):
        locked.append((project_id, engine_facts(engine)))
        return retirement_lock(root, project_id, engine=engine, **kwargs)

    monkeypatch.setattr(delegate_custody_usage, "project_retirement_lock", observe)
    _waits(r, r.run())
    assert r.engine.deleted == ["p-1"] and locked == [("p-1", {"daemon_store_id": "store-1"})]
    r.engine.store_identity = "store-1"  # its own base is back and still holds the registration
    r.engine.projects.update(registered)
    r.run()
    _answered_again(r)


def test_an_away_original_store_costs_one_addressed_question_never_the_whole_inventory(registrations):
    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    r.engine.lost = [LOST]
    r.run()
    listed = r.engine.listed
    r.engine.store_identity = "store-2"
    assert r.run()["holds"]["historical_release_unanswered"] == 1
    _waits(r, r.run())  # a pass that waits rechecks the saved address alone: no custody walk, no inventory read
    assert r.engine.listed == listed
    r.engine.store_identity = "store-1"
    r.run()
    _answered_again(r)
    assert r.engine.listed > listed, "the answered pass resumes the discovery and reads the list"


def test_a_conditional_request_waits_while_the_engine_does_not_offer_the_bound_operations(registrations, monkeypatch):
    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    r.engine.lost = [LOST]
    r.run()
    offered = r.engine.operations
    monkeypatch.setattr(r.engine, "operations", lambda: [])  # an engine that cannot be asked or told to release
    _waits(r, r.run())
    assert r.engine.deleted == ["p-1"]
    monkeypatch.setattr(r.engine, "operations", offered)
    r.run()
    _answered_again(r)


def test_another_stores_mismatch_on_the_read_answers_nothing_and_the_intent_waits(registrations, monkeypatch):
    """A 409 ``store_mismatch`` is the answer of the base that serves now, and only that base's word: it cannot
    establish whether the store that took the request applied the release (that base returned later with the
    registration still present). The intent, its marks and the folder fence wait, claiming nothing; the
    original base's return settles the same release again."""
    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    r.engine.lost = [LOST]
    r.run()
    offered = r.engine.operations

    def base_swapped_before_the_read():  # after the walk saw the base it asks about, before its addressed read
        r.engine.store_identity = "store-2"
        return offered()

    monkeypatch.setattr(r.engine, "operations", base_swapped_before_the_read)
    _waits(r, r.run())  # another base's refusal is no answer: the pass holds and the intent stays
    r.engine.store_identity = "store-1"  # its own base is back and still holds the registration
    monkeypatch.setattr(r.engine, "operations", offered)
    r.run()
    _answered_again(r)


def test_a_repeat_release_refused_by_another_store_waits_for_the_one_that_took_it(registrations, monkeypatch):
    """The read is answered by the original base, then the base swaps before the repeated release: another
    store's refusal clears no mark and settles nothing — the intent waits, and the original base's return
    answers the same release again."""
    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    r.engine.lost = [LOST]
    r.run()
    read = r.engine.bound_registration

    def swapped_base_refuses_only_the_release(project_id, store_id, root, *, release=False):
        if release:  # the base restored between the read and the release: not the one that took the request
            raise ClaudexorUnavailable("store_mismatch", "different store", status_code=409)
        return read(project_id, store_id, root, release=release)

    monkeypatch.setattr(r.engine, "bound_registration", swapped_base_refuses_only_the_release)
    _waits(r, r.run())
    monkeypatch.setattr(r.engine, "bound_registration", read)
    r.run()
    _answered_again(r)


def test_a_repeat_asks_about_the_address_its_intent_saved_never_the_one_the_list_shows_now(registrations, monkeypatch):
    r = registrations
    folder = r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    r.engine.lost = [LOST]
    r.run()
    elsewhere = r.minted("elsewhere")
    monkeypatch.setattr(r.engine, "project_registrations", lambda: [{"id": "p-1", "root": elsewhere}])
    asked, bound = [], r.engine.bound_registration

    def spy(project_id, store_id, root, *, release=False):
        asked.append((root, release))
        return bound(project_id, store_id, root, release=release)

    monkeypatch.setattr(r.engine, "bound_registration", spy)
    r.run()
    assert asked == [(folder, False), (folder, False), (folder, True)], "the saved folder, the read and the release"
    _answered_again(r)


def test_failed_final_readback_remains_owed_after_custody_rows_are_gone(registrations, monkeypatch):
    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    reader = r.engine.project_registrations
    calls = []

    def readback_fails_once():
        calls.append(True)
        if len(calls) == 2:
            raise LOST
        return reader()

    monkeypatch.setattr(r.engine, "project_registrations", readback_fails_once)
    r.run()
    assert _walked(r.root)["removed_ids"] == ["p-1"]
    assert hr.owed(maintenance_jobs.job(r.root, JOB))
    r.rows.clear()
    r.run()
    assert "removed_ids" not in _walked(r.root)
    assert not hr.owed(maintenance_jobs.job(r.root, JOB))
    assert r.engine.deleted == ["p-1"], "readback is retried, never the successful deletion"


def test_a_project_kept_by_the_walks_own_pending_release_is_deferred_then_retired(registrations, monkeypatch):
    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1", task="task-slow")
    discover, scans = delegate_custody_current.registration_project_ids, []
    monkeypatch.setattr(delegate_custody_current, "registration_project_ids", lambda root: (
        scans.append(root), discover(root))[1])
    maintenance_jobs.record(r.root, JOB, **{hr.WALK: {"threads": {}, "task_holds": {}, "waiting": ["task-slow"],
                                                      "threads_done_at": "2026-11-09T00:00:00+00:00"}})
    r.waits.add("task-slow")  # its admitted thread release still waits
    report = r.run()
    walked = _walked(r.root)
    assert r.engine.deleted == [] and walked["deferred"] == {"p-1": ["task-slow"]} and walked["done_at"]
    assert scans == [r.root]
    text = [entry[hr.WALK] for entry in report["observed"] if hr.WALK in entry][0]
    assert "1 project waits until its sessions' release settles and is not cleaned up yet" in text
    assert "removed through the engine" not in text, "no completed cleanup is claimed for it"
    assert hr.owed(maintenance_jobs.job(r.root, JOB))
    listed, scans[:] = r.engine.listed, []
    r.run()
    assert r.engine.deleted == [], "still waiting: nothing is asked"
    assert r.engine.listed == listed and not scans, "an unchanged wait reads no custody or engine list"
    r.waits.discard("task-slow")
    r.run()  # the release settled: the walk asks its deferred project, nothing else
    walked = _walked(r.root)
    assert r.engine.deleted == ["p-1"] and walked["deferred"] == {} and walked["registrations"]["removed"] == 1
    assert not scans and r.engine.listed == listed + 1, "one listing for removal readback only"
    assert not hr.owed(maintenance_jobs.job(r.root, JOB))
    r.custody("run-new", "p-new")
    r.engine.projects["p-new"] = r.minted("c-new")
    r.run()
    assert r.engine.deleted == ["p-1"], "a registration that appears after the walk is never touched by it"


def test_a_deferred_project_that_is_now_absent_is_proven_by_its_address_not_the_list(registrations):
    """A deferred project whose sessions settled must be checked by its saved address, not the inventory."""
    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1", task="task-slow")
    maintenance_jobs.record(r.root, JOB, **{hr.WALK: {"threads": {}, "task_holds": {}, "waiting": ["task-slow"],
                                                      "threads_done_at": "2026-11-09T00:00:00+00:00"}})
    r.waits.add("task-slow")
    r.run()  # deferred: its sessions' release still waits
    r.waits.discard("task-slow")
    listed = r.engine.listed
    r.engine.projects.pop("p-1")
    r.run()
    walked = _walked(r.root)
    assert walked["deferred"] == {} and walked["registrations"]["absent"] == 1
    assert r.engine.listed == listed and r.engine.deleted == []
    text = hr.receipt(walked)
    assert "1 such project was already gone" in text
    assert "stay registered" not in text, "an unconfirmed presence is never claimed as retention"


@pytest.mark.parametrize("failure", ["contention", "unreadable"])
def test_unreadable_final_task_signatures_do_not_invent_continue(registrations, monkeypatch, failure):
    from contextlib import closing

    from ouroboros import store, task_store
    from ouroboros.delegate_workspace_hold import HISTORICAL_WINDOWS, HistoricalWindow, folder_release
    from tests._store_journal_shared import exclusive_hold, use_journal

    use_journal(monkeypatch, "PERSIST")
    r = registrations
    pid = "p-1"
    folder = r.engine.projects[pid] = r.minted("signatures-busy")
    r.custody("run-a", pid)
    checked, read = [], task_store.signatures

    def signatures(root, ids):
        if store.bounded_wait(1) != 0 or checked:
            return read(root, ids)
        assert ids == {"task-r1"}
        if failure == "unreadable":
            checked.append("unreadable")
            raise store.StoreLost("the final task proof could not be read")
        with closing(exclusive_hold(store.store_path(root), wait_sec=0)) as blocker:
            try:
                return read(root, ids)
            except store.StoreBusy as exc:
                assert exc.rollback_confirmed is True
                checked.append(exc.reason)
                raise
            finally:
                blocker.rollback()

    monkeypatch.setattr(task_store, "signatures", signatures)
    report = r.run()
    assert checked == [failure] and not r.engine.deleted
    reason = "registration_store_busy" if failure == "contention" else "custody_unreadable"
    assert report["holds"].get(reason) == 1 and pid not in _outcomes(report)
    walked = _walked(r.root)
    assert walked["workspace_waits"] == {pid: reason} and not walked.get("pending")
    assert not walked["registrations"]["held"].get("continuable")
    with store.open_store(r.root, write=False) as txn:
        assert txn.get_row(HISTORICAL_WINDOWS, HistoricalWindow(pid).key) is not None
    facts = {"daemon_store_id": r.engine.store_identity}
    assert not delegate_custody_current.removal_status(r.root, pid, facts)[0]
    assert not folder_release(r.root, folder, facts)
    r.run()
    r.run()
    assert r.engine.deleted == [pid]
    assert _walked(r.root)["registrations"]["removed"] == 1


@pytest.mark.parametrize("checkpoint", ["intent-landed", "intent-absent", "closed-window"])
def test_local_checkpoint_with_lost_ack_is_not_overwritten(registrations, monkeypatch, checkpoint):
    """The real final job writer must not replace SQLite's WALK with the pass's stale one."""
    import sqlite3

    from ouroboros import store
    from ouroboros.delegate_workspace_hold import folder_release

    r = registrations
    pid = "p-1"
    folder = r.engine.projects[pid] = r.minted("lost-local-ack")
    r.custody("run-a", pid)
    prior = _walked(r.root)
    write, commit = maintenance_jobs.record_in, store.commit
    armed, injected = [], []

    def record_in(txn, name, **fields):
        row = write(txn, name, **fields)
        walk = fields.get(hr.WALK) or {}
        if name == JOB and not injected and rt.JOB_FIELD not in fields and walk:
            intended = (walk.get("pending") or {}).get("project_id") == pid
            closed = not walk.get("pending") and walk.get("project_cursor") == pid
            if (checkpoint == "closed-window" and closed) or (checkpoint.startswith("intent") and intended):
                armed.append(txn.conn)
        return row

    def finish(conn):
        if armed and conn is armed[0]:
            armed.clear()
            if checkpoint == "intent-absent":
                conn.rollback()
            else:
                commit(conn)
            injected.append(checkpoint)
            # After SQLite ended the transaction, the store's outer rollback cannot confirm its outcome.
            raise sqlite3.OperationalError("database is locked at injected commit acknowledgement")
        commit(conn)

    monkeypatch.setattr(maintenance_jobs, "record_in", record_in)
    monkeypatch.setattr(store, "commit", finish)
    report = r.run()
    assert injected == [checkpoint]
    assert r.engine.deleted == ([pid] if checkpoint == "closed-window" else [])
    walked = _walked(r.root)
    facts = {"daemon_store_id": r.engine.store_identity}
    lane = delegate_custody_current.removal_status(r.root, pid, facts)[0]
    if checkpoint == "intent-landed":
        assert walked["pending"] == {"project_id": pid, "root": folder, "store_id": "store-1", "shared": True}
        assert (lane, folder_release(r.root, folder, facts)) == ("historical", pid)
    else:
        assert not walked.get("pending") and not lane and not folder_release(r.root, folder, facts)
        if checkpoint == "intent-absent":
            assert walked == prior
        else:
            assert walked["project_cursor"] == pid and walked["registrations"]["removed"] == 1
    assert report["holds"].get("historical_checkpoint_unconfirmed") == 1
    assert not report["holds"].get("historical_release_unanswered")
    r.run()
    r.run()
    walked = _walked(r.root)
    assert r.engine.deleted == [pid] and walked["registrations"]["removed"] == 1
    assert walked["done_at"] and not walked.get("pending")


def test_timeout_inside_the_final_hold_keeps_the_saved_intent(registrations, monkeypatch):
    """The hold was acquired, and its saved intent already names an address. A timeout from the body is not busy
    acquisition or proof of no send. The next pass settles by that address, without discovery."""
    r = registrations
    folder = r.engine.projects["p-1"] = r.minted("intent")
    r.custody("run-a", "p-1")
    real, failed = hr._decide, []

    def decide(*a, **kw):
        result = real(*a, **kw)
        if not failed and isinstance(result, dict) and "pending" in result:
            failed.append(True)
            raise TimeoutError("the saved intent's caller did not finish the hold")
        return result

    monkeypatch.setattr(hr, "_decide", decide)
    report = r.run()
    assert report["holds"]["historical_release_unanswered"] == 1
    assert not r.engine.deleted and _walked(r.root)["pending"]["root"] == folder
    assert not _walked(r.root).get("retry")
    r.run()
    r.run()
    assert r.engine.deleted == ["p-1"] and not _walked(r.root).get("pending")


@pytest.mark.parametrize("blockage", ["older_folder_mark", "changed_store"])
def test_a_first_release_blocked_before_its_intent_does_not_owe_an_engine_answer(registrations, monkeypatch, blockage):
    from ouroboros import delegate_registration_policy as policy, delegate_workspace_hold as hold

    r = registrations
    folder = r.engine.projects["p-1"] = r.minted("before-intent")
    r.custody("run-a", "p-1")
    facts = policy.engine_facts(r.engine)
    if blockage == "older_folder_mark":
        delegate_custody_current.mark_removal(r.root, hold.FOLDER + folder, facts, "p-old")
    else:
        mark = policy.mark_release

        def changed_store(drive, engine, *a, **kw):
            with monkeypatch.context() as patch:
                patch.setattr(engine, "store_identity", "another-store")
                return mark(drive, engine, *a, **kw)

        monkeypatch.setattr(policy, "mark_release", changed_store)
    report = r.run()
    reason = "registration_unconfirmed" if blockage == "older_folder_mark" else "store_changed"
    assert report["holds"].get(reason) == 1 and not report["holds"].get("historical_release_unanswered")
    assert not r.engine.deleted and not _walked(r.root).get("pending")
    if blockage == "older_folder_mark":
        delegate_custody_current.mark_removal(r.root, hold.FOLDER + folder, facts, "")
    else:
        monkeypatch.setattr(policy, "mark_release", mark)
    r.run()
    r.run()
    assert r.engine.deleted == ["p-1"]


def test_an_unknown_outcome_left_by_the_walk_is_counted_once_whoever_settles_it(registrations, monkeypatch):
    """The deferred wait above, then an unanswered removal: the next pass reads the list (no resend)."""
    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1", task="task-slow")
    maintenance_jobs.record(r.root, JOB, **{hr.WALK: {"threads": {}, "task_holds": {}, "waiting": ["task-slow"],
                                                      "threads_done_at": "2026-11-09T00:00:00+00:00"}})
    r.waits.add("task-slow")
    r.run()
    r.waits.discard("task-slow")
    r.engine.lose_after_effect.add("p-1")
    r.run()
    assert _walked(r.root)["pending"]["project_id"] == "p-1" and r.engine.deleted == ["p-1"]
    listed = r.engine.listed
    r.run()  # the unknown intent still progresses after done_at: read back addressed, never sent again
    assert r.engine.deleted == ["p-1"] and r.engine.listed == listed, "one addressed readback, no resend, no inventory"
    assert _walked(r.root)["registrations"]["gone_after_unknown"] == 1 and "pending" not in _walked(r.root)


@pytest.mark.parametrize("settler", ["ordinary_pass", "the_walk"])
def test_an_acceptance_the_walk_left_bound_is_counted_once_whoever_reads_it(old_thread, settler):
    """The walk's release answer is lost (``bound``: requested, not accepted). The step's ordinary pass may read the
    operation's acceptance first (a later terminal write of the task) or the walk's own ask does; either way it is
    the walk's one acceptance, counted once across passes, and the owner's receipt names it."""
    old_thread.engine.faults.add("lost_after")  # the engine accepted; the answer never arrived
    old_thread.run()
    walked = _walked(old_thread.root)
    assert old_thread.release()["state"] == "bound" and walked["waiting"] == [TASK]
    assert old_thread.release()["historical"] is True, "the release says itself that this walk made it"
    assert walked["threads"]["accepted"] == 0 and walked["threads"]["unknown"] == 1
    assert "archived" not in hr.receipt(walked), "a bound request is no acceptance"
    if settler == "ordinary_pass":
        old_thread.touch()
    report = old_thread.run()
    assert old_thread.release()["state"] == "accepted" and report["accepted"] == 1
    walked = _walked(old_thread.root)
    assert walked["threads"]["accepted"] == 1 and walked["waiting"] == [] and "counted" not in walked
    assert "1 finished reviewer session was archived" in hr.receipt(walked)
    for _ in range(2):  # later passes and the step's restarts read the same records: no second count, no resend
        old_thread.touch()
        old_thread.run()
    assert _walked(old_thread.root)["threads"]["accepted"] == 1
    assert [call for call in old_thread.engine.calls if call[0] == "retire"] == [call for call in old_thread.engine.calls
                                                                                if call[0] == "retire"][:1]


def test_a_crash_after_the_release_settled_recovers_the_count_from_the_release_record(old_thread, monkeypatch):
    """The engine accepted and the task record says so, then the process dies before the step's job row lands. The next
    pass re-asks the task from the persisted cursor: the attributed release is counted once, the owner's receipt names
    it, and the engine is never asked to retire that thread again."""
    real = maintenance_jobs.record

    def died(root, job, **fields):
        if hr.WALK in fields:
            raise RuntimeError("the process died before the job row landed")
        return real(root, job, **fields)

    monkeypatch.setattr(maintenance_jobs, "record", died)
    with pytest.raises(RuntimeError, match="died before the job row"):
        old_thread.run()
    assert old_thread.release()["state"] == "accepted" and old_thread.release()["historical"] is True
    assert hr.WALK not in (maintenance_jobs.job(old_thread.root, JOB) or {}), "nothing of the walk's pass landed"
    retires = [call for call in old_thread.engine.calls if call[0] == "retire"]
    assert len(retires) == 1
    monkeypatch.setattr(maintenance_jobs, "record", real)
    report = old_thread.run()  # the restarted maintenance child: same cursor, the attributed record answers
    assert report["accepted"] == 0, "no new settlement happened"
    walked = _walked(old_thread.root)
    assert walked["threads"]["accepted"] == 1 and walked["threads"]["asked"] == 1 and walked["done_at"], walked
    assert "1 finished reviewer session was archived" in hr.receipt(walked)
    assert [call for call in old_thread.engine.calls if call[0] == "retire"] == retires, "no second deletion request"
    old_thread.touch()
    old_thread.run()
    assert _walked(old_thread.root)["threads"]["accepted"] == 1, "counted once, however often it is read back"


def test_orphan_window_closes_only_with_the_discovery_checkpoint(registrations, monkeypatch):
    from ouroboros import delegate_workspace_hold as hold, store

    r = registrations
    r.engine.projects["p-1"] = r.minted("orphan")
    r.custody("run-a", "p-1")

    def interrupted(*args, **kwargs):
        raise SystemExit("before the binding answer")

    with monkeypatch.context() as patch:
        patch.setattr(r.engine, "bound_registration", interrupted)
        with pytest.raises(SystemExit, match="before the binding answer"):
            r.run()

    def windows():
        with store.open_store(r.root, write=False) as txn:
            return txn.set_rows(hold.HISTORICAL_WINDOWS)

    saved = windows()
    assert set(saved) == {"!p-1"} and not _walked(r.root).get("done_at")
    r.engine.projects.pop("p-1")  # no longer listed on the next discovery; there is no release to send
    real = maintenance_jobs.record_in

    def abort_commit(txn, job, **fields):
        row = real(txn, job, **fields)
        if (fields.get(hr.WALK) or {}).get("done_at"):
            assert not txn.set_rows(hold.HISTORICAL_WINDOWS)
            raise SystemExit("before the discovery checkpoint commits")
        return row

    with monkeypatch.context() as patch:
        patch.setattr(maintenance_jobs, "record_in", abort_commit)
        with pytest.raises(SystemExit, match="before the discovery checkpoint commits"):
            r.run()
    assert windows() == saved and not _walked(r.root).get("done_at")
    r.run()
    assert windows() == {} and _walked(r.root)["done_at"] and r.engine.deleted == []


def test_parked_session_observes_a_burst_by_bounded_pages_even_after_a_busy_checkpoint(registrations, monkeypatch):
    from ouroboros import delegate_custody as c, delegate_workspace_hold as hold, owner_keep, store

    r = registrations
    folder = r.engine.projects["p-1"] = r.minted("paged")
    artifact = Path(folder) / "retained.txt"
    artifact.write_text("saved", encoding="utf-8")
    r.engine.aliases = {"/fixture/alias-b": folder}
    r.custody("run-o", "p-1", task="task-slow")
    maintenance_jobs.record(r.root, JOB, **{hr.WALK: {"threads": {}, "task_holds": {}, "waiting": ["task-slow"],
                                                      "threads_done_at": "2026-11-09T00:00:00+00:00"}})
    r.waits.add("task-slow")
    r.run()
    with store.open_store(r.root, write=False) as txn:
        parked = txn.set_rows(hold.HISTORICAL_WINDOWS)
    assert set(parked) == {"!p-1"}
    listed = r.engine.listed
    monkeypatch.setattr(hold, "_STARTS_PER_PAGE", 2)
    # All four different uses completed while the owner's session was still waiting. The second page is tied,
    # as can happen in old/imported order facts. A separately kept alias appears beyond the first page.
    for n, path in enumerate([*(f"/fixture/other{i}" for i in range(4)), "/fixture/alias-b"]):
        t, iid, rid = f"task-{n}", f"inv-{n}", f"run-{n}"
        seed_result(r.root, t, document(t, "completed"))
        payload = {"task_id": t, "project_id": f"other-{n}", "invocation_id": iid, "daemon_store_id": "store-1"}
        assert c.emit(r.root, c.START_REQUESTED, {**payload, "registration_workspace": path})
        assert c.emit(r.root, c.STARTED, {**payload, "run_id": rid})
        assert c.emit(r.root, c.SETTLED, {"task_id": t, "run_id": rid})
    owner_keep.set_owner_keep(r.root, "task-4", keep=True, source=KEEP)
    with store.open_store(r.root, write=True) as txn:
        assert txn.set_rows(hold.HISTORICAL_WINDOWS) == parked, "no STARTED writes into a parked comparison"
        tied = txn.custody_row("run-1")["_invocation_started_ordinal"]
        for rid in ("run-2", "run-3"):
            txn.put_custody(rid, {**txn.custody_row(rid), "_invocation_started_ordinal": tied}, state="closed")
    r.run()  # no inventory or comparisons while sessions are still waiting
    assert r.engine.listed == listed and not getattr(r.engine, "asked", [])
    r.waits.clear()
    real_advance = hold.HistoricalWindow.advance

    def busy_once(self, *args):
        monkeypatch.setattr(hold.HistoricalWindow, "advance", real_advance)
        raise store.StoreBusy("checkpoint busy")

    monkeypatch.setattr(hold.HistoricalWindow, "advance", busy_once)
    assert r.run()["holds"].get("custody_unreadable") == 1
    with store.open_store(r.root, write=False) as txn:
        assert txn.set_rows(hold.HISTORICAL_WINDOWS) == parked
    assert r.run()["holds"].get("workspace_observations_pending") == 1
    assert r.run()["holds"].get("workspace_observations_pending") == 1
    assert r.run()["holds"].get("owner_keep") == 1
    assert r.engine.listed == listed and not r.engine.deleted
    asked = [path for pid, path in r.engine.asked if pid == "p-1"]
    assert asked == ["/fixture/other0", "/fixture/other1"] * 2 + [
        "/fixture/other2", "/fixture/other3", "/fixture/alias-b"]
    assert "workspace-use checks" in hr.receipt(_walked(r.root))
    assert "sessions' release" not in hr.receipt(_walked(r.root))
    owner_keep.set_owner_keep(r.root, "task-4", keep=False, source=KEEP)
    r.run()
    r.run()
    assert r.engine.deleted == ["p-1"] and artifact.read_text(encoding="utf-8") == "saved"
    with store.open_store(r.root, write=False) as txn:
        assert txn.set_rows(hold.HISTORICAL_WINDOWS) == {}


def test_an_unordered_old_writer_alias_is_observed_after_the_window_opens(registrations, monkeypatch):
    from ouroboros import delegate_workspace_hold as hold, owner_keep, store

    r = registrations
    folder = r.engine.projects["p-1"] = r.minted("legacy")
    alias = "/fixture/old-writer"
    r.engine.aliases = {alias: folder}
    r.custody("run-o", "p-1")
    seed_result(r.root, "task-legacy", document("task-legacy", "completed"))
    original = r.engine.bound_registration
    inserted = []

    def bound(pid, store_id, root, *, release=False, candidate=""):
        if not (release or candidate or inserted):
            inserted.append(pid)
            # Writers predating the order fact put the same ordinary run body without the ordinal.
            with store.open_store(r.root, write=True) as txn:
                txn.put_custody("run-legacy", vars(RunCustody(run_id="run-legacy", task_id="task-legacy",
                    project_id="p-legacy", daemon_store_id="store-1", settled=True, execution_root=alias)), state="closed")
            owner_keep.set_owner_keep(r.root, "task-legacy", keep=True, source=KEEP)
        return original(pid, store_id, root, release=release, candidate=candidate)

    monkeypatch.setattr(r.engine, "bound_registration", bound)
    assert r.run()["holds"].get("owner_keep") == 1 and not r.engine.deleted
    with store.open_store(r.root, write=False) as txn:
        assert txn.get_row(hold.HISTORICAL_WINDOWS, '"p-1"\nrun-legacy') == {"same": True}
    owner_keep.set_owner_keep(r.root, "task-legacy", keep=False, source=KEEP)
    r.run()
    assert r.engine.deleted == ["p-1"]


def _started(r, name, folder, **started):
    """Another project's run ``run-<name>`` in FOLDER through the custody events, settled at once: its order is the
    one its STARTED took."""
    from ouroboros import delegate_custody as c

    task = f"task-{name}"
    request = {"task_id": task, "project_id": f"p-{name}", "invocation_id": f"inv-{name}", "daemon_store_id": "store-1"}
    seed_result(r.root, task, document(task, "completed"))
    assert c.emit(r.root, c.START_REQUESTED, {**request, "registration_workspace": folder})
    assert c.emit(r.root, c.STARTED, {**request, "run_id": f"run-{name}", **started})
    assert c.emit(r.root, c.SETTLED, {"task_id": task, "run_id": f"run-{name}", "route": "r"})
    return task


@pytest.mark.parametrize('late', [False, True])
def test_a_direct_keep_with_an_unkept_alias_defers_then_releases_once(registrations, monkeypatch, late):
    r = registrations
    folder = r.engine.projects['p-main'] = r.minted('direct-keeper')
    r.custody('run-main', 'p-main', task='task-main')
    r.engine.aliases = {'/fixture/alias': folder}
    _started(r, 'alias', '/fixture/alias')

    gate = owner_keep.gate

    def late_keep(root, task_id, **kw):
        if task_id == 'task-main':
            owner_keep.set_owner_keep(root, task_id, keep=True, source=KEEP)
        return gate(root, task_id, **kw)

    with monkeypatch.context() as patch:
        if late:
            patch.setattr(owner_keep, 'gate', late_keep)
        else:
            owner_keep.set_owner_keep(r.root, 'task-main', keep=True, source=KEEP)
        assert r.run()['holds'].get('owner_keep') == 1
    assert ('p-main', '/fixture/alias') in r.engine.asked and not r.engine.deleted
    assert _walked(r.root)['workspace_waits'] == {'p-main': 'owner_keep'}
    owner_keep.set_owner_keep(r.root, 'task-main', keep=False, source=KEEP)
    r.run()
    r.run()
    assert r.engine.deleted == ['p-main'] and not _walked(r.root)['workspace_waits']


@pytest.mark.parametrize(('phase', 'withdraw_first'), [
    *((phase, first) for phase in ('early', 'late-gate', 'already-deferred') for first in ('direct', 'alias')),
    ('store-busy', 'alias'), ('live-use', 'alias'),
])
def test_overlapping_direct_and_alias_keep_stay_deferred_until_both_withdraw(
        registrations, monkeypatch, phase, withdraw_first):
    from ouroboros import store
    from ouroboros.delegate_workspace_hold import FolderView, open_windows

    r = registrations
    pid, direct, alias = 'p-main', 'task-main', '/fixture/alias'
    folder = r.engine.projects[pid] = r.minted('overlapping-keepers')
    payload = Path(folder) / 'work.txt'
    payload.write_bytes(b'kept work')
    r.custody('run-main', pid, task=direct)
    r.engine.aliases = {alias: folder}
    related = _started(r, 'z-alias', alias)  # sorts after the direct task at the final gate

    def kept(task, value=True):
        owner_keep.set_owner_keep(r.root, task, keep=value, source=KEEP)
        assert owner_keep.is_kept(r.root, task) is value

    def wait():
        outcome = r.run()
        record = _walked(r.root)
        assert outcome['holds'].get('owner_keep') == 1 and not r.engine.deleted
        assert record['registrations']['held'] == {} and record['workspace_waits'] == {pid: 'owner_keep'}
        assert record['deferred'] == {pid: []} and record['project_cursor'] == pid and record['done_at']
        assert pid in open_windows(r.root)

    if phase == 'late-gate':
        gate, pressed = owner_keep.gate, []

        def late_keep(root, task_id, **kw):
            if task_id in (direct, related) and not pressed:
                pressed.append(task_id)
                kept(direct)
                kept(related)
            return gate(root, task_id, **kw)

        with monkeypatch.context() as patch:
            patch.setattr(owner_keep, 'gate', late_keep)
            wait()
        assert pressed
    else:
        kept(related)
        if phase == 'already-deferred':
            wait()
        kept(direct)
        wait()
    assert (pid, alias) in r.engine.asked
    r.engine.aliases.clear()  # the already proved relationship, not a fresh alias lookup, owns the hold
    first, last = (direct, related) if withdraw_first == 'direct' else (related, direct)
    kept(first, False)
    if phase in ('store-busy', 'live-use'):
        # The most recent reason is a report of this pass, not the policy for the next Keep check.
        def busy(_view):
            raise store.StoreBusy('fixture contention', reason='contention')

        with monkeypatch.context() as patch:
            if phase == 'store-busy':
                patch.setattr(FolderView, 'final', busy)
                reason = 'registration_store_busy'
            else:
                patch.setattr(delegate_continuation, 'still_continuable',
                              lambda _drive, row, *_a, **_kw: row.task_id == related)
                reason = 'run_unsettled'
            assert r.run()['holds'].get(reason) == 1 and not r.engine.deleted
        assert _walked(r.root)['workspace_waits'] == {pid: reason}
    wait()
    kept(last, False)
    r.run()
    r.run()
    record = _walked(r.root)
    assert r.engine.deleted == [pid] and record['registrations']['removed'] == 1
    assert not record['workspace_waits'] and not record['deferred'] and pid not in open_windows(r.root)
    assert payload.read_bytes() == b'kept work'


def test_a_direct_keep_reads_every_page_before_it_ends_the_walk(registrations, monkeypatch):
    """A direct Keep at a folder whose third START page holds a kept alias user: the walk reads on, a page a pass,
    instead of ending held at the first page, and releases once, after both Keeps went."""
    from ouroboros import delegate_workspace_hold as hold

    r = registrations
    pid, alias = 'p-main', '/fixture/alias'
    folder = r.engine.projects[pid] = r.minted('paged-direct-keep')
    r.custody('run-main', pid, task='task-main')
    r.engine.aliases = {alias: folder}
    monkeypatch.setattr(hold, '_STARTS_PER_PAGE', 2)
    others = [f'/fixture/other{n}' for n in range(4)]
    for n, other in enumerate(others):
        _started(r, f'other{n}', other)
    related = _started(r, 'z-alias', alias)
    for task in ('task-main', related):
        owner_keep.set_owner_keep(r.root, task, keep=True, source=KEEP)
    for _page in range(3):
        assert r.run()['holds'].get('owner_keep') == 1 and not r.engine.deleted
        assert _walked(r.root).get('workspace_waits') == {pid: 'owner_keep'}
    assert [path for _pid, path in r.engine.asked] == [*others, alias]
    owner_keep.set_owner_keep(r.root, 'task-main', keep=False, source=KEEP)
    assert r.run()['holds'].get('owner_keep') == 1 and not r.engine.deleted
    owner_keep.set_owner_keep(r.root, related, keep=False, source=KEEP)
    r.run()
    r.run()
    assert r.engine.deleted == [pid] and _walked(r.root)['registrations']['removed'] == 1


def test_a_settled_review_run_whose_task_still_runs_keeps_the_walk_waiting(registrations, monkeypatch):
    """A review panel's run at an alias of the folder has settled (it offers no Continue), but its task still runs: the
    walk waits for that task line at the shared folder, never ends held, and releases once it is over."""
    r = registrations
    pid, alias = 'p-main', '/fixture/review-alias'
    folder = r.engine.projects[pid] = r.minted('review-alias')
    r.custody('run-main', pid)
    r.engine.aliases = {alias: folder}
    monkeypatch.setattr(delegate_continuation, 'still_continuable', still_continuable)
    task = _started(r, 'review', alias, source='review_substrate')
    seed_result(r.root, task, document(task, 'running'))
    assert r.run()['holds'].get('task_not_proven_over') == 1 and not r.engine.deleted
    assert _walked(r.root).get('workspace_waits') == {pid: 'task_not_proven_over'}
    seed_result(r.root, task, document(task, 'completed'))
    r.run()
    r.run()
    assert r.engine.deleted == [pid] and _walked(r.root)['registrations']['held'] == {}


@pytest.mark.parametrize('change', ['pending-start', 'same-run-rewritten'])
def test_direct_custody_changes_during_the_addressed_read_refuse_the_release(registrations, monkeypatch, change):
    from ouroboros import delegate_custody as c, store

    r = registrations
    r.engine.projects['p-main'] = r.minted('direct-custody')
    r.custody('run-main', 'p-main')
    real = r.engine.bound_registration
    changed = []

    def read(project_id, store_id, root, **kw):
        reply = real(project_id, store_id, root, **kw)
        if not kw and not changed:
            changed.append(True)
            if change == 'pending-start':
                assert c.emit(r.root, c.START_REQUESTED, {'project_id': 'p-main', 'task_id': 't-b',
                    'invocation_id': 'already-sending', 'daemon_store_id': store_id, 'registration_workspace': ''})
            else:
                with store.open_store(r.root, write=True) as txn:
                    row = txn.custody_row('run-main')
                    txn.put_custody('run-main', {**row, 'project_persistent': True}, state='closed')
        return reply

    monkeypatch.setattr(r.engine, 'bound_registration', read)
    outcome = _outcomes(r.run())['p-main']
    assert changed and not r.engine.deleted and not _walked(r.root).get('pending')
    assert (outcome['outcome'], outcome['code']) == ('held', 'custody_changed')


def _requested(r, name, project_id, folder, *, workspace=None):
    """A START of ``task-<name>`` (``inv-<name>``) for ``project_id`` scoped to ``folder`` whose answer never came."""
    from ouroboros import delegate_custody

    request = {'prompt': 'p', 'scope': {'kind': 'project', 'root': folder}}
    if workspace is not None:
        request['execution'] = {'workspaceRoot': workspace}
    assert delegate_custody.record_start_requested(
        r.root, run_id='', task_id=f'task-{name}', invocation_id=f'inv-{name}', idempotency_key=f'inv-{name}',
        request=request, project_id=project_id, route='r', daemon_store_id='store-1')


@pytest.mark.parametrize('spelling', ['alias', 'exact'])
@pytest.mark.parametrize('first', ['adopter', 'alias'])
def test_an_adopters_start_beside_another_projects_start_waits_until_both_close(registrations, first, spelling):
    """A direct adopter and another project working in the folder (``execution.workspaceRoot``: an alias of it, or
    its exact path from that project's own scope) both await their START answers: whichever closes unsent first,
    before any run, the walk waits for the other, and it releases once, after both closed."""
    from ouroboros.delegate_resume import close_unsent_start

    r = registrations
    pid, alias = 'p-main', '/fixture/alias'
    folder = r.engine.projects[pid] = r.minted('adopted-beside-alias')
    r.custody('run-main', pid)
    r.engine.aliases = {alias: folder}
    _requested(r, 'adopter', pid, folder)
    _requested(r, 'alias', 'p-alias', '/fixture/other', workspace=alias if spelling == 'alias' else folder)
    for name in (first, 'alias' if first == 'adopter' else 'adopter'):
        assert r.run()['holds'].get('run_unsettled') == 1 and not r.engine.deleted
        assert _walked(r.root).get('workspace_waits') == {pid: 'run_unsettled'}
        assert close_unsent_start(r.root, f'task-{name}', f'inv-{name}', 'fixture')
    r.run()
    r.run()
    assert r.engine.deleted == [pid] and _walked(r.root)['registrations']['removed'] == 1


def test_an_adopters_start_closed_unsent_during_a_comparison_is_read_again(registrations, monkeypatch):
    """The first read found a direct adopter's START pending; it closed unsent while the engine compared another
    project's folder. That proof is stale: the walk reads the registration again instead of ending held."""
    from ouroboros.delegate_resume import close_unsent_start

    r = registrations
    pid = 'p-main'
    folder = r.engine.projects[pid] = r.minted('adopter-closed')
    r.custody('run-main', pid)
    _requested(r, 'adopter', pid, folder)
    _started(r, 'elsewhere', '/fixture/elsewhere')
    real, closed = r.engine.bound_registration, []

    def compare(project_id, store_id, root, *, release=False, candidate=''):
        if candidate and not closed:
            closed.append(close_unsent_start(r.root, 'task-adopter', 'inv-adopter', 'fixture'))
        return real(project_id, store_id, root, release=release, candidate=candidate)

    monkeypatch.setattr(r.engine, 'bound_registration', compare)
    assert r.run()['holds'].get('custody_recheck') == 1 and closed == [True] and not r.engine.deleted
    assert _walked(r.root)['registrations']['held'] == {}
    r.run()
    r.run()
    assert r.engine.deleted == [pid] and _walked(r.root)['registrations']['removed'] == 1


@pytest.mark.parametrize('phase', ['before-project-lock', 'during-addressed-read'])
def test_settled_direct_adopter_output_does_not_look_like_a_new_run(registrations, monkeypatch, phase):
    from ouroboros import delegate_custody as c, delegate_custody_usage
    from ouroboros.delegate_output import retain_terminal_bytes

    r = registrations
    pid = 'p-main'
    folder = r.engine.projects[pid] = r.minted('adopter-output')
    r.custody('run-main', pid)
    r.custody('run-adopter', pid, task='adopter',
              project_resolution={**binding('store-1', folder), 'registration_created': False})
    seen = []

    def publish():
        before = delegate_custody_current.registration_run_stamps(r.root, pid)
        text = '{"text":"settled result"}'
        artifact = retain_terminal_bytes(r.root, 'adopter', 'run-adopter', text, text.encode())
        assert artifact is not None
        assert c.emit(r.root, c.OUTPUT_SPILLED, {'run_id': 'run-adopter', 'task_id': 'adopter',
            'artifact': artifact['source']['path'], 'source': artifact['source'], 'bytes': artifact['bytes'],
            'sha256': artifact['sha256'], 'total_chars': len(text), 'staged': True, 'full_content': True})
        adopted = delegate_custody_current.run(r.root, 'run-adopter')
        assert adopted.settled and adopted.output_sha == artifact['sha256'] and not adopted.project_owned
        seen.append(delegate_custody_current.registration_run_stamps(r.root, pid) != before)

    with monkeypatch.context() as patch:
        if phase == 'before-project-lock':
            lock = delegate_custody_usage.project_retirement_lock

            def racing(root, project_id, **kw):
                if project_id == pid and not seen:
                    publish()
                return lock(root, project_id, **kw)

            patch.setattr(delegate_custody_usage, 'project_retirement_lock', racing)
        else:
            bound = r.engine.bound_registration

            def read(project_id, store_id, root, **kw):
                reply = bound(project_id, store_id, root, **kw)
                if project_id == pid and not kw and not seen:
                    publish()
                return reply

            patch.setattr(r.engine, 'bound_registration', read)
        report = r.run()
    walk = _walked(r.root)
    assert seen == [True] and walk['registrations']['held'] == {}
    if phase == 'during-addressed-read':
        assert not r.engine.deleted and not walk.get('pending')
        assert report['holds']['custody_recheck'] == 1 and walk['workspace_waits'] == {pid: 'custody_recheck'}
        notice = hr.receipt(walk)
        assert 'workspace-use checks' in notice and 'custody_recheck' not in notice
    else:
        assert r.engine.deleted == [pid], 'the fresh first body read already includes that revision'
    r.run()
    r.run()
    assert r.engine.deleted == [pid] and _walked(r.root)['registrations']['removed'] == 1


@pytest.mark.parametrize("late_keep", [False, True])
def test_legacy_alias_keepers_before_first_walk(registrations, monkeypatch, late_keep):
    """Two settled, disposed users of an old registration were already out of custody's held set."""
    from ouroboros import delegate_custody as c

    r = registrations
    pid = "p-1"
    folder = r.engine.projects[pid] = r.minted("legacy-keepers")
    artifact = Path(folder) / "result.txt"
    artifact.write_bytes(b"retained work")
    r.custody("run-o", pid)
    tasks = []
    aliases = ["/fixture/alias-a", "/fixture/alias-b"]
    r.engine.aliases = dict.fromkeys(aliases, folder)
    for n, alias in enumerate(aliases):
        task = _started(r, f"legacy-{n}", alias, snapshot_id=f"snapshot-{n}")
        assert c.emit(r.root, c.PATCH_DISPOSED, {"task_id": task, "run_id": f"run-legacy-{n}",
                                                 "snapshot_id": f"snapshot-{n}", "disposition": "discarded"})
        tasks.append(task)
    for task in tasks[:1] if late_keep else tasks:
        owner_keep.set_owner_keep(r.root, task, keep=True, source=KEEP)
    if late_keep:
        real = r.engine.bound_registration

        def bound(project_id, store_id, root, *, release=False, candidate=""):
            verdict = real(project_id, store_id, root, release=release, candidate=candidate)
            if candidate == aliases[-1]:
                owner_keep.set_owner_keep(r.root, tasks[-1], keep=True, source=KEEP)
            return verdict

        monkeypatch.setattr(r.engine, "bound_registration", bound)
    assert r.run()["holds"].get("owner_keep") == 1 and not r.engine.deleted
    assert {(pid, alias) for alias in aliases}.issubset(r.engine.asked)
    assert owner_keep.is_kept(r.root, tasks[1])
    owner_keep.set_owner_keep(r.root, tasks[0], keep=False, source=KEEP)
    assert r.run()["holds"].get("owner_keep") == 1 and r.engine.projects[pid] == folder
    owner_keep.set_owner_keep(r.root, tasks[1], keep=False, source=KEEP)
    if late_keep:
        monkeypatch.setattr(r.engine, "bound_registration", real)
    r.run()
    r.run()
    assert r.engine.deleted == [pid] and artifact.read_bytes() == b"retained work"


@pytest.mark.parametrize("interruption", ["legacy_intent_only", "atomic_intent_and_marks"])
def test_a_matched_predecessor_survives_its_lost_relation_and_an_interrupted_intent(registrations, monkeypatch, interruption):
    """The walk's first page holds a settled run in another spelling of the folder; the engine matched it. Later the
    engine can no longer relate that spelling, and a release intent is interrupted: the run's Keep still holds."""
    from ouroboros import delegate_registration_policy as policy, delegate_workspace_hold as hold, store

    r = registrations
    pid, alias = "p-1", "/fixture/prior-page"
    folder = r.engine.projects[pid] = r.minted("prior-page")
    payload = Path(folder) / "retained.txt"
    payload.write_text("saved", encoding="utf-8")
    r.engine.aliases = {alias: folder}
    r.custody("run-o", pid)
    task = _started(r, "prior-page", alias)
    _started(r, "next-page", "/fixture/not-q")
    monkeypatch.setattr(hold, "_STARTS_PER_PAGE", 1)

    assert r.run()["holds"].get("workspace_observations_pending") == 1
    assert r.engine.asked == [(pid, alias)] and r.engine.deleted == []
    r.engine.aliases.clear()  # a later engine lookup can no longer establish the relation
    owner_keep.set_owner_keep(r.root, task, keep=True, source=KEEP)
    assert r.run()["holds"].get("owner_keep") == 1 and r.engine.deleted == []
    owner_keep.set_owner_keep(r.root, task, keep=False, source=KEEP)

    real_mark = policy.mark_release

    def interrupt(*a, **kw):
        if interruption == "legacy_intent_only":
            # A pre-atomic installation could stop immediately after saving its intent and before either mark.
            with store.open_store(r.root, write=True) as txn:
                kw["checkpoint"](txn)
        else:
            assert real_mark(*a, **kw)[0] is None
        raise SystemExit("interrupted after saving the bound intent")

    with monkeypatch.context() as patch:
        patch.setattr(policy, "mark_release", interrupt)
        with pytest.raises(SystemExit, match="interrupted after saving the bound intent"):
            r.run()
    assert _walked(r.root)["pending"]["project_id"] == pid and r.engine.deleted == []
    facts = policy.engine_facts(r.engine)
    assert (delegate_custody_current.removal_status(r.root, pid, facts)[0], hold.folder_release(r.root, folder, facts)) == (
        ("", "") if interruption == "legacy_intent_only" else ("historical", pid))
    owner_keep.set_owner_keep(r.root, task, keep=True, source=KEEP)
    cause = "owner_keep" if interruption == "legacy_intent_only" else "historical_release_unanswered"
    assert r.run()["holds"].get(cause) == 1 and r.engine.deleted == []
    assert _walked(r.root)["pending"]["root"] == folder
    owner_keep.set_owner_keep(r.root, task, keep=False, source=KEEP)
    r.run()
    r.run()
    assert r.engine.deleted == [pid] and payload.read_text(encoding="utf-8") == "saved"


def test_unconfirmed_legacy_folder_does_not_free_the_last_page(registrations):
    r = registrations
    r.engine.compares_candidates = False  # valid response from an engine without the comparison field
    r.engine.projects["p-1"] = r.minted("unconfirmed-legacy")
    r.custody("run-o", "p-1")
    _started(r, "unconfirmed-legacy", "/fixture/unconfirmed-legacy")
    assert r.run()["holds"].get("workspace_unconfirmed") == 1
    assert r.engine.asked == [("p-1", "/fixture/unconfirmed-legacy")] and r.engine.deleted == []
    r.engine.compares_candidates = True
    r.run()
    assert r.engine.deleted == ["p-1"]


def test_recovering_an_intent_waits_with_the_observed_folder_users(registrations, monkeypatch):
    """A restarted pass must not replace its addressed answer with the empty discovery map after done_at."""
    from ouroboros import delegate_custody as c, delegate_registration_policy as policy, store
    from ouroboros.delegate_workspace_hold import HISTORICAL_WINDOWS, folder_release

    r = registrations
    pid, alias = "p-1", "/fixture/remembered-alias"
    folder = r.engine.projects[pid] = r.minted("interrupted")
    artifact = Path(folder) / "retained.txt"
    artifact.write_text("saved", encoding="utf-8")
    r.engine.aliases = {alias: folder}
    r.custody("run-o", pid, task="task-slow")
    with store.open_store(r.root, write=True) as txn:
        txn.put_custody("run-o", vars(r.rows[-1]), state="closed")
    monkeypatch.setattr(delegate_custody_current, "runs", stored_runs)
    task = _started(r, "u", alias, snapshot_id="snapshot-u")
    maintenance_jobs.record(r.root, JOB, **{hr.WALK: {"threads": {}, "waiting": ["task-slow"],
                                                      "threads_done_at": OLD}})
    r.waits.add("task-slow")
    r.run()
    assert _walked(r.root)["deferred"] == {pid: ["task-slow"]} and _walked(r.root)["done_at"]
    assert (pid, alias) in r.engine.asked

    def windows():
        with store.open_store(r.root, write=False) as txn:
            return txn.set_rows(HISTORICAL_WINDOWS)

    observed = windows()
    assert set(observed) == {'!p-1', '"p-1"\nrun-u'}
    assert c.emit(r.root, c.PATCH_DISPOSED, {"run_id": "run-u", "task_id": task, "snapshot_id": "snapshot-u",
                                             "disposition": "discarded"})
    r.waits.clear()

    def interrupted(*_args, checkpoint, **_kwargs):
        # Before atomic marking, the walk could commit just this checkpoint and then die.
        with store.open_store(r.root, write=True) as txn:
            checkpoint(txn)
        raise SystemExit("after saving the intent, before marking the release")

    with monkeypatch.context() as patch:
        patch.setattr(policy, "mark_release", interrupted)
        with pytest.raises(SystemExit, match="after saving the intent"):
            r.run()

    pending = {"project_id": pid, "root": folder, "store_id": "store-1", "shared": True}
    assert _walked(r.root)["pending"] == pending
    facts = policy.engine_facts(r.engine)
    assert delegate_custody_current.removal_status(r.root, pid, facts)[0] == ""
    assert not folder_release(r.root, folder, facts)
    assert windows() == observed and not r.engine.deleted
    owner_keep.set_owner_keep(r.root, task, keep=True, source=KEEP)
    before = r.engine.listed
    for _ in range(2):  # each pass reopens the saved state, with no observations from the interrupted pass in memory
        report = r.run()
        walked = _walked(r.root)
        assert (windows(), walked.get("pending"), walked.get("deferred"), walked["registrations"]["held"]) == (
            observed, pending, {pid: []}, {})
        assert report["holds"].get("owner_keep") == 1 and not _outcomes(report)
        assert r.engine.projects[pid] == folder and not r.engine.deleted and r.engine.listed == before
        assert hr.owed(maintenance_jobs.job(r.root, JOB))

    owner_keep.set_owner_keep(r.root, task, keep=False, source=KEEP)
    r.run()
    r.run()
    walked = _walked(r.root)
    assert "pending" not in walked and walked["deferred"] == {} and not windows()
    assert walked["registrations"]["removed"] == 1 and r.engine.deleted == [pid]
    assert pid not in r.engine.projects and artifact.read_text(encoding="utf-8") == "saved"
    assert not hr.owed(maintenance_jobs.job(r.root, JOB))


def _unordered(r, run_id, folder, *, store, task="", **facts):
    """A settled run of another project as a body older than the start order wrote it: no STARTED ordinal."""
    from ouroboros import store as current

    if task:
        seed_result(r.root, task, document(task, "completed"))
    with current.open_store(r.root, write=True) as txn:
        txn.put_custody(run_id, {**vars(RunCustody(run_id=run_id, task_id=task, project_id=f"p-{run_id}",
                                                   daemon_store_id=store, settled=True, execution_root=folder)),
                                 **facts}, state="closed")


ENGINE_B = {"kind": "work", "descriptor": "engine-b"}  # a route other than the owned engine the fixture's Q is on
# Starts no registration of the owned engine's store-1 can share (``may_share_registration`` says so) ...
UNRELATED = {"other_store": {"store": "store-other"},
             "other_route_same_store": {"store": "store-1", "engine_ref": {**ENGINE_B, "store": "store-1"}},
             "other_route_unknown_store": {"store": "", "engine_ref": ENGINE_B},
             "other_route_unproven_store": {"store": "store-1", "store_identity_unproven": True, "engine_ref": ENGINE_B}}
# ... and ones it can: its store, an unknown one, and another store's name that is marked unproven.
RELATED = {"own_store": {"store": "store-1"}, "unknown_store": {"store": ""},
           "unproven_store": {"store": "store-other", "store_identity_unproven": True}}


@pytest.mark.parametrize("hold_by", ["keep", "continue"])
@pytest.mark.parametrize("seen_as", ["pending_patch", "live_task", "predecessor"])
def test_an_alias_use_first_seen_for_a_passing_reason_holds_after_that_reason_ends(registrations, monkeypatch,
                                                                                  seen_as, hold_by):
    """The window's first observation sees a settled run in another spelling of Q's folder only because custody
    holds it for its patch, or because its task is live. That reason ends later (the patch is resolved, the task
    ends) while the run's Keep or Continue still holds: Q stays registered. Once that last hold ends, Q is released
    once and its folder's files stay."""
    from ouroboros import delegate_custody as c

    r = registrations
    folder = r.engine.projects["p-1"] = r.minted("passing")
    artifact = Path(folder) / "retained.txt"
    artifact.write_text("saved", encoding="utf-8")
    r.engine.aliases = {"/fixture/passing-alias": folder}
    r.custody("run-o", "p-1")
    patch = {"snapshot_id": "snapshot-u"} if seen_as == "pending_patch" else {}
    task = _started(r, "u", "/fixture/passing-alias", **patch)  # started before the window: behind its cursor
    holding = [True]
    if hold_by == "keep":
        owner_keep.set_owner_keep(r.root, task, keep=True, source=KEEP)
    else:
        monkeypatch.setattr(delegate_continuation, "still_continuable",
                            lambda _drive, row, *_a, **_k: row.run_id == "run-u" and holding[0])
    reason = "owner_keep" if hold_by == "keep" else "run_unsettled"
    first = r.run(census={task} if seen_as == "live_task" else set())
    assert first["holds"].get(reason) == 1 and not r.engine.deleted
    if patch:
        assert c.emit(r.root, c.PATCH_DISPOSED, {"run_id": "run-u", "task_id": task, "snapshot_id": "snapshot-u",
                                                 "disposition": "discarded"})
        assert stored_runs(r.root, "run_id=?", ("run-u",))["run-u"].patch_disposed == "discarded"
    assert r.run()["holds"].get(reason) == 1, "the use left custody's held set or the census, not Q's holds"
    assert not r.engine.deleted
    if hold_by == "keep":
        owner_keep.set_owner_keep(r.root, task, keep=False, source=KEEP)
    holding[0] = False
    r.run()
    r.run()
    assert r.engine.deleted == ["p-1"] and artifact.read_text(encoding="utf-8") == "saved"


@pytest.mark.parametrize("shape, count, released", [
    *((name, 65, True) for name in UNRELATED), *((name, 65, False) for name in RELATED),
    ("own_project", 64, True), ("own_project", 65, True), ("own_store", 64, True)])
def test_unordered_starts_defer_q_only_where_they_may_share_its_registration(registrations, shape, count, released):
    """Unread outside users defer Q only until compared. Known foreign rows and Q's separately checked users
    cost none of the outside page (even when the own rows fill it on the uncorrected code)."""
    r = registrations
    folder = r.engine.projects["p-1"] = r.minted("unordered")
    artifact = Path(folder) / "retained.txt"
    artifact.write_text("saved", encoding="utf-8")
    alias = "/fixture/unordered-alias"
    r.engine.aliases = {alias: folder}
    r.custody("run-o", "p-1")
    facts = {**UNRELATED, **RELATED, "own_project": {"store": "store-1", "project_id": "p-1"}}[shape]
    for n in range(count):
        _unordered(r, f"run-old-{n:02}", alias if shape in UNRELATED else f"/fixture/elsewhere-{n}", **facts)
    report = r.run()
    if released:
        assert r.engine.deleted == ["p-1"] and artifact.read_text(encoding="utf-8") == "saved"
        assert alias not in [path for _pid, path in getattr(r.engine, "asked", [])]
    else:
        assert report["holds"].get("workspace_order_unproven") == 1 and not r.engine.deleted
        assert len(r.engine.asked) == 64
        r.run()
        assert r.engine.deleted == ["p-1"] and artifact.read_text(encoding="utf-8") == "saved"
        assert len(r.engine.asked) == 65  # no repeated comparisons of the answered first page
        assert not hr.owed(maintenance_jobs.job(r.root, JOB))


@pytest.mark.parametrize("late", ["insert", "rewrite"])
def test_legacy_progress_rewinds_for_a_keeper_behind_the_saved_page(registrations, late):
    """An older writer can insert a missing-id use or recover a different folder for a passed run.
    Neither goes behind the cursor; Keep holds the registration until it ends (not the folder's files)."""
    from ouroboros import store
    from ouroboros.delegate_workspace_hold import HISTORICAL_WINDOWS

    r = registrations
    pid = "p-1"
    folder = r.engine.projects[pid] = r.minted("unordered-rewind")
    artifact = Path(folder) / "retained.txt"
    artifact.write_text("saved", encoding="utf-8")
    alias = "/fixture/unordered-kept-alias"
    r.engine.aliases = {alias: folder}
    r.custody("run-o", pid)
    for n in range(65):
        _unordered(r, f"run-old-{n:02}", f"/fixture/elsewhere-{n}", store="store-1")
    assert r.run()["holds"].get("workspace_order_unproven") == 1 and not r.engine.deleted
    with store.open_store(r.root, write=False) as txn:
        saved = txn.get_row(HISTORICAL_WINDOWS, "!" + pid)
    assert saved["unordered_after"][1].endswith("run-old-63")
    keep = "task-legacy-keeper"
    if late == "insert":
        # Null in both the SQL column and the fact body: absence cannot prove it was Q's own member.
        _unordered(r, "run-early", alias, store="store-1", task=keep, project_id=None)
        with store.open_store(r.root, write=True) as txn:
            txn.conn.execute("UPDATE custody_runs SET project_id=NULL WHERE run_id='run-early'")
    else:
        _unordered(r, "run-old-00", alias, store="store-1", task=keep)
    owner_keep.set_owner_keep(r.root, keep, keep=True, source=KEEP)
    assert r.run()["holds"].get("owner_keep") == 1 and not r.engine.deleted
    assert (pid, alias) in r.engine.asked
    owner_keep.set_owner_keep(r.root, keep, keep=False, source=KEEP)
    r.run()
    r.run()
    assert r.engine.deleted == [pid] and artifact.read_text(encoding="utf-8") == "saved"
    assert not hr.owed(maintenance_jobs.job(r.root, JOB))
    with store.open_store(r.root, write=False) as txn:
        assert not txn.set_rows(HISTORICAL_WINDOWS)


@pytest.mark.parametrize("keeper", list(RELATED))
@pytest.mark.parametrize("late", [False, True])
def test_a_related_unordered_keeper_holds_q_among_unrelated_unordered_starts(registrations, monkeypatch,
                                                                            keeper, late):
    """Other stores and engine routes left more unordered starts in Q's folder than one probe reads. A start without
    order that may share Q (its store, an unknown or unproven one), already there or written by an older body after
    the window opened, sorting after all of them, is still compared: its Keep holds Q, and Q goes once it ends."""
    from ouroboros import delegate_workspace_hold as hold

    r = registrations
    folder = r.engine.projects["p-1"] = r.minted("kept-unordered")
    artifact = Path(folder) / "retained.txt"
    artifact.write_text("saved", encoding="utf-8")
    alias = "/fixture/kept-alias"
    r.engine.aliases = {alias: folder}
    r.custody("run-o", "p-1")
    unrelated = list(UNRELATED.values())
    for n in range(hold._STARTS_PER_PAGE + 1):
        _unordered(r, f"run-other-{n:02}", alias, **unrelated[n % len(unrelated)])

    def keeper_starts():
        _unordered(r, "run-zkeeper", alias, task="task-keeper", **RELATED[keeper])
        owner_keep.set_owner_keep(r.root, "task-keeper", keep=True, source=KEEP)

    if late:
        original, written = r.engine.bound_registration, []

        def bound(pid, store, root, *, release=False, candidate=""):
            if not (release or candidate or written):  # the binding read, outside the lock: the window is open
                written.append(pid)
                keeper_starts()
            return original(pid, store, root, release=release, candidate=candidate)

        monkeypatch.setattr(r.engine, "bound_registration", bound)
    else:
        keeper_starts()
    assert r.run()["holds"].get("owner_keep") == 1 and not r.engine.deleted
    owner_keep.set_owner_keep(r.root, "task-keeper", keep=False, source=KEEP)
    r.run()
    r.run()
    assert r.engine.deleted == ["p-1"] and artifact.read_text(encoding="utf-8") == "saved"


def _put_unordered(txn, run_id, **facts):
    store_id = facts.pop("store", None)
    body = {"run_id": run_id, "settled": True, **({"daemon_store_id": store_id} if store_id is not None else {}), **facts}
    txn.put_custody(run_id, body, state="closed")


def test_the_unordered_probe_seeks_by_index_and_unrelated_history_adds_no_work(tmp_path):
    """The probe of starts without order reads by three index seeks, never a scan: the rows it returns and the work
    it does stay the same however many such starts other stores and engine routes left."""
    from ouroboros import delegate_workspace_hold as hold, store
    from ouroboros.store_import import ensure_current_store

    ensure_current_store(tmp_path, with_children=False)

    def probe(txn):
        steps, statements = [], []
        txn.conn.set_progress_handler(lambda: steps.append(1), 1)  # one per SQLite VM instruction
        txn.conn.set_trace_callback(statements.append)
        try:
            rows = [row[2] for row in hold._unordered(txn, {"daemon_store_id": "store-1"}, "p-1", hold._STARTS_PER_PAGE + 1)]
        finally:
            txn.conn.set_progress_handler(None, 1)
            txn.conn.set_trace_callback(None)
        plans = [row[3] for sql in statements if "FROM custody_runs" in sql
                 for row in txn.conn.execute("EXPLAIN QUERY PLAN " + sql)]
        return rows, len(steps), plans

    unrelated = list(UNRELATED.values())
    with store.open_store(tmp_path, write=True) as txn:
        for n, shape in enumerate(("own_store", "unknown_store", "own_store")):
            _put_unordered(txn, f"mine-{n}", **RELATED[shape])
        probe(txn)  # its statements prepared once
        before = probe(txn)
        for n in range(2000):
            _put_unordered(txn, f"another-{n:04}", **unrelated[n % len(unrelated)])
            _put_unordered(txn, f"own-{n:04}", store="store-1", project_id="p-1")
        after = probe(txn)
    assert before[0] == after[0] == ["mine-0", "mine-2", "mine-1"]
    # Stepping over the 2000 would cost at least one instruction each; a seek's own count varies by a few.
    assert abs(after[1] - before[1]) <= 8, ("unrelated and own unordered starts cost the probe nothing", before, after)
    assert len(after[2]) == 4 and all(plan.startswith("SEARCH custody_runs USING INDEX custody_started_unordered")
                                      for plan in after[2]), after[2]


@pytest.mark.parametrize("engine", [{"daemon_store_id": "store-1"},
                                    {"daemon_store_id": "store-1",
                                     "engine_ref": {"kind": "work", "descriptor": "engine-a", "store": "store-1"}}])
def test_the_unordered_probe_reads_every_start_that_may_share_and_skips_only_proven_strangers(tmp_path, engine):
    """Against ``may_share_registration`` itself, for a registration of the owned engine and of a work engine: the
    probe reads every start without order that may share it, and leaves out only what the start's own facts prove
    cannot (another route, another known store from the run or its engine reference). Facts that settle no route are
    read for everyone."""
    import json

    from ouroboros import delegate_workspace_hold as hold, store
    from ouroboros.execution_domain import may_share_registration
    from ouroboros.store_import import ensure_current_store

    a, b = {"kind": "work", "descriptor": "engine-a"}, {"kind": "work", "descriptor": "engine-b"}
    shapes = {
        "owned-same": {"store": "store-1"}, "owned-other": {"store": "store-other"}, "owned-empty": {"store": ""},
        "owned-missing": {}, "owned-unproven": {"store": "store-other", "store_identity_unproven": True},
        "a-same": {"store": "store-1", "engine_ref": {**a, "store": "store-1"}},
        "a-other": {"store": "store-other", "engine_ref": a}, "a-unknown": {"engine_ref": a},
        "a-ref-same": {"store": "", "engine_ref": {**a, "store": "store-1"}},
        "a-ref-other": {"engine_ref": {**a, "store": "store-other"}},
        "a-ref-other-unproven": {"store_identity_unproven": True, "engine_ref": {**a, "store": "store-other"}},
        "b-same": {"store": "store-1", "engine_ref": {**b, "store": "store-1"}}, "b-unknown": {"engine_ref": b},
        "b-unproven": {"store": "store-1", "store_identity_unproven": True, "engine_ref": b},
        "work-unnamed": {"store": "store-1", "engine_ref": {"kind": "work"}},
        "peer": {"engine_ref": {"kind": "peer", "place_id": "place", "link_id": "link"}},
        "string-ref": {"store": "store-1", "engine_ref": "engine-a"},
    }
    unsettled = {"numbered-descriptor": {"store": "store-1", "engine_ref": {**a, "descriptor": 7}},
                 "top-level-kind": {"store": "store-1", **a}, "numbered-store": {"store": 5}}
    ensure_current_store(tmp_path, with_children=False)
    with store.open_store(tmp_path, write=True) as txn:
        for name, facts in {**shapes, **unsettled}.items():
            _put_unordered(txn, name, **dict(facts))
        # A row is excluded as this registration's own only when both project facts agree.
        ref = engine.get("engine_ref")
        _put_unordered(txn, "self-run", store="store-1", project_id="p-1", engine_ref=ref)
        _put_unordered(txn, "neighbor-run", store="store-1", project_id="p-10", engine_ref=ref)
        _put_unordered(txn, "unbound-run", store="store-1", engine_ref=ref)
        txn.conn.execute("UPDATE custody_runs SET project_id='p-1' WHERE run_id='unbound-run'")
        txn.conn.execute("INSERT INTO custody_runs(run_id,task_id,project_id,invocation_id,state,facts,updated_at) "
                         "VALUES ('corrupt','','','','closed','{not json','')")
        read = {row[2] for row in hold._unordered(txn, engine, "p-1", 100)}
        bodies = {run_id: json.loads(raw) for run_id, raw in txn.custody_raw_rows("run_id<>'corrupt'").items()}
    related = {run_id for run_id, body in bodies.items()
               if run_id != "self-run" and may_share_registration(body, engine)}
    assert related <= read, "a start that may share is never left out"
    assert read - related <= set(unsettled) | {"corrupt"}, "beyond those, only facts the index cannot settle"
    assert {"corrupt", "numbered-descriptor", "top-level-kind"} <= read, "an unsettled route is read for everyone"
    assert "self-run" not in read and {"neighbor-run", "unbound-run"} <= read
    strangers = {"owned-other", "a-ref-other", "b-same", "b-unknown", "b-unproven", "peer", "work-unnamed"}
    assert not strangers & read and strangers <= set(bodies) - related


def test_a_waiting_tasks_counted_release_is_not_counted_again_when_it_is_asked_again(monkeypatch):
    """A task still waiting keeps the operations already counted: each ask adds only what is new."""
    class Ask:
        stopped, root = False, "data-root"

        def __init__(self, answers):
            self.answers, self.report, self.walk_states = answers, {"holds": {}, "errors": [], "observed": []}, {}

        def task(self, _task, historical=False):
            verdict, self.walk_states = self.answers.pop(0)
            return verdict

    monkeypatch.setattr(hr, "_walk_states", lambda _root, _task: {})  # the records read before the ask name nothing settled
    run, record = Ask([("wait", {"op-1": "accepted"}), ("wait", {"op-1": "accepted", "op-2": "refused"}),
                       ("done", {"op-1": "accepted", "op-2": "refused"})]), hr._copy({})
    assert hr._ask(run, record, "t-1") == "wait"
    assert record["threads"]["accepted"] == 1 and record["counted"] == {"t-1": ["op-1"]}
    assert hr._ask(run, record, "t-1") == "wait"
    assert (record["threads"]["accepted"], record["threads"]["refused"]) == (1, 1)
    assert record["counted"] == {"t-1": ["op-1", "op-2"]}
    assert hr._ask(run, record, "t-1") == "done"
    assert (record["threads"]["accepted"], record["threads"]["refused"]) == (1, 1) and "counted" not in record


def test_the_walks_count_reads_only_its_own_releases_from_the_task_records(monkeypatch):
    """``historical`` on the record is the attribution: an ordinary pass's settled release is not the walk's."""
    from ouroboros import task_store

    records = {"thread-1": {"operation_id": "op-1", "state": "accepted", "historical": True},
               "thread-2": {"operation_id": "op-2", "state": "accepted"}, "thread-3": "not a record",
               "thread-4": {"state": "accepted", "historical": True}}
    monkeypatch.setattr(task_store, "read_document", lambda _root, _task: {rt.RELEASES: records})
    assert hr._walk_states("data-root", "t-1") == {"op-1": "accepted"}
    monkeypatch.setattr(task_store, "read_document", lambda _root, _task: {rt.RELEASES: "not a mapping"})
    assert hr._walk_states("data-root", "t-1") == {}


def test_an_ordinary_passes_release_the_walk_happens_to_settle_is_not_the_walks_count(world):  # noqa: F811
    """The ordinary pass bound the release of a thread younger than activation and lost its answer. The walk asks the
    same task and reads the settlement; the receipt counts only what this walk released."""
    world.custody["runs"]["run-1"].source = "review_substrate"
    _review_custody(world.root, RunCustody(run_id="run-1", task_id=TASK, root_task_id=TASK, settled=True,
                                         terminal_state="succeeded", source="review_substrate"))
    _upgraded(world.root)
    world.engine.faults.add("lost_after")
    world.run()  # the ordinary pass binds it and loses the answer; the walk's own ask reads the settlement
    release = world.release()
    assert release["state"] in ("bound", "accepted") and "historical" not in release
    world.touch()
    world.run()
    assert world.release()["state"] == "accepted"
    walked = _walked(world.root)
    assert int(walked["threads"].get("accepted") or 0) == 0, walked
    assert "archived" not in hr.receipt(walked), "the walk did not release it"


def test_a_saved_acceptance_needs_no_second_task_read_to_reach_the_receipt(old_thread, monkeypatch):
    from ouroboros import task_store

    reconcile, read = rt._Pass.reconcile, task_store.read_document
    accepted = []

    def settle(self, task_id, record, **kwargs):
        result = reconcile(self, task_id, record, **kwargs)
        if task_id == TASK and self.report["accepted"]:
            accepted.append(record["operation_id"])

            def temporarily_unreadable(root, target, *args, **kwargs):
                if target == TASK:
                    raise OSError("task read failed after the acceptance was saved")
                return read(root, target, *args, **kwargs)

            monkeypatch.setattr(task_store, "read_document", temporarily_unreadable)
        return result

    monkeypatch.setattr(rt._Pass, "reconcile", settle)
    report = old_thread.run()
    assert accepted and report["accepted"] == 1
    assert _walked(old_thread.root)["threads"]["accepted"] == 1
    monkeypatch.setattr(task_store, "read_document", read)
    assert old_thread.release()["state"] == "accepted"
    old_thread.run()
    assert _walked(old_thread.root)["threads"]["accepted"] == 1
    assert len([call for call in old_thread.engine.calls if call[0] == "retire"]) == 1


@pytest.mark.parametrize(('invocation', 'why'), [
    ('inv-gap', 'custody_unreadable'), ('inv-none', 'custody_unreadable'), ('inv-unread', 'custody_unreadable'),
    ('inv-thread', 'ownership_unproven'), ('inv-match', None),
])
def test_custody_without_a_readable_request_proves_no_root(registrations, monkeypatch, invocation, why):
    from ouroboros import delegate_invocation

    r = registrations
    folder = r.engine.projects['p'] = r.minted(invocation)
    r.custody('run-a', 'p', invocation_id=invocation)
    records = {"inv-gap": {"state": "legacy_gap", "reason": "no_request_row"},
               "inv-unread": {"state": "started", "request": None},  # its body reference could not be read
               "inv-thread": {"state": "started", "request": {"_thread_id": "thr-9"}},  # a thread turn: no scope
               "inv-match": {"state": "started", "project_owned": True,
                             "project_resolution": binding("store-1", folder),
                             "request": {"scope": {"kind": "project", "root": folder}}}}
    monkeypatch.setattr(delegate_invocation, "read", lambda _root, inv, _project: (
        {**records[inv], 'project_id': 'p', 'run_id': 'run-a'} if inv in records else None))
    r.run()
    assert r.engine.deleted == (['p'] if why is None else [])
    assert _walked(r.root)['registrations']['held'] == ({} if why is None else {why: 1})


@pytest.mark.parametrize("proof,removed", [("created", True), ("adopted", False), ("original-owner", True),
    ("old-adopter", False), ("unknown-store", False), ("handshake-only", False), ("run-store-only", False),
    ("already-released", False), ("creator-duty", True)])
def test_historical_minted_folder_requires_original_registration_ownership(registrations, proof, removed):
    r = registrations
    folder = r.engine.projects["p"] = r.minted("old")
    invocation_id = "invoke-original"
    origin = binding("store-1", folder)
    if proof in ("created", "adopted"):
        origin["registration_created"] = proof == "created"
    if proof == "creator-duty":
        origin["creator_invocation"] = invocation_id
    if proof in ("old-adopter", "unknown-store", "handshake-only", "run-store-only"):
        origin = {}  # the legacy event has no registration receipt but keeps its original scope
    r.custody("run", "p", invocation_id=invocation_id, project_resolution=origin,
              registration_outcome="removed" if proof == "already-released" else "kept", request_event={
                  "invocation_id": invocation_id, "project_id": "p",
                  "project_owned": proof in ("original-owner", "unknown-store", "handshake-only", "run-store-only", "already-released"),
                  "handshake_store_id": "store-1" if proof == "handshake-only" else "",
                  "daemon_store_id": "store-1" if proof == "run-store-only" else "",
                  "request": {"scope": {"kind": "project", "root": folder}}})
    result = _outcomes(r.run())["p"]
    assert r.engine.deleted == (["p"] if removed else [])
    assert result["outcome"] == ("removed" if removed else "held")
    if not removed:
        assert result["code"] == "ownership_unproven"


def test_an_intent_that_was_not_written_sends_nothing_and_leaves_no_unknown(registrations, monkeypatch):
    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    write, failed = maintenance_jobs.record_in, []

    def record(txn, job, **fields):
        if not failed and (fields.get(hr.WALK) or {}).get("pending") and rt.JOB_FIELD not in fields:
            failed.append(True)
            raise OSError("disk full")  # the intent write alone fails; the pass's final save succeeds
        return write(txn, job, **fields)

    monkeypatch.setattr(maintenance_jobs, "record_in", record)
    report = r.run()
    walked = _walked(r.root)
    assert failed and r.engine.deleted == [] and "pending" not in walked and report["errors"]
    r.run()  # healthy again: the candidate is asked anew, its intent written, one removal sent
    walked = _walked(r.root)
    assert r.engine.deleted == ["p-1"] and walked["registrations"]["removed"] == 1
    assert walked["registrations"].get("gone_after_unknown", 0) == 0 and walked["done_at"]


def test_a_crash_after_the_written_intent_stays_unknown_and_is_never_resent(registrations, monkeypatch):
    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")

    def crash(project_id):
        r.engine.deleted.append(project_id)
        r.engine.projects.pop(project_id)
        raise RuntimeError("the pass died with the request in flight")

    monkeypatch.setattr(r.engine, "release_registered", crash)
    r.run()
    assert _walked(r.root)["pending"]["project_id"] == "p-1"
    r.run()
    counts = _walked(r.root)["registrations"]
    assert r.engine.deleted == ["p-1"] and counts["gone_after_unknown"] == 1 and counts["removed"] == 0


@pytest.mark.parametrize("late_store,removed", [("store-1", False), ("", False), ("store-2", True)])
def test_locked_reread_distinguishes_local_ambiguous_and_foreign_runs(registrations, monkeypatch, late_store, removed):
    from ouroboros import delegate_custody_usage

    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    lock = delegate_custody_usage.project_retirement_lock

    def racing(root, project_id, **kwargs):
        if project_id == "p-1":  # the sibling's STARTED lands before the candidate's own lock
            r.rows.append(RunCustody(run_id="run-late", task_id="task-r9", project_id=project_id, settled=True,
                                     terminal_state="succeeded", daemon_store_id=late_store))
            r.sync()
        return lock(root, project_id, **kwargs)

    monkeypatch.setattr(delegate_custody_usage, "project_retirement_lock", racing)
    r.run()
    assert r.engine.deleted == (["p-1"] if removed else [])
    assert _walked(r.root)["registrations"]["held"] == ({} if removed else {"custody_changed": 1})


def test_start_binding_at_the_locked_snapshot_keeps_its_registration(registrations, monkeypatch):
    from ouroboros import delegate_custody as custody
    from ouroboros import delegate_custody_usage, store

    r = registrations
    folder = r.engine.projects["p"] = r.minted("old")
    r.custody("old-run", "p")
    monkeypatch.setattr(delegate_custody_current, "runs", stored_runs)
    with store.open_store(r.root, write=True) as txn:
        txn.put_custody("old-run", vars(r.rows[0]), state=delegate_custody_current.CLOSED)
    request = {"project_id": "p", "task_id": "sibling", "invocation_id": "i", "daemon_store_id": "store-1"}
    lock = delegate_custody_usage.project_retirement_lock
    observe = delegate_custody_current.registration_observation
    pending = False

    @contextmanager
    def race(root, project_id, **kw):
        nonlocal pending
        assert custody.emit(root, custody.START_REQUESTED, {**request, "request": {"scope": {"root": folder}}})
        pending = True
        with lock(root, project_id, **kw):
            yield

    def binding_snapshot(root, project_id, engine, **kw):
        nonlocal pending
        if pending:
            # STARTED atomically replaces the pending row just before the walk reads its requests.
            assert custody.emit(root, custody.STARTED, {**request, "run_id": "sibling-run"})
            pending = False
        return observe(root, project_id, engine, **kw)

    monkeypatch.setattr(delegate_custody_usage, "project_retirement_lock", race)
    monkeypatch.setattr(delegate_custody_current, "registration_observation", binding_snapshot)
    r.run()
    named, requests, _, _ = observe(r.root, "p", request)
    assert not requests and not named["sibling-run"].settled
    assert r.engine.deleted == [] and _walked(r.root)["registrations"]["held"] == {"custody_changed": 1}


def test_no_census_waits_without_asking_the_engine(registrations):
    r = registrations
    r.engine.projects["p-1"] = r.minted("c1")
    r.custody("run-a", "p-1")
    r.run(census=None)
    assert r.engine.deleted == [] and not _walked(r.root).get("done_at")
    r.run()
    assert r.engine.deleted == ["p-1"] and _walked(r.root)["done_at"]


def test_an_unreadable_private_copy_record_proves_nothing(registrations, tmp_path, monkeypatch):
    from ouroboros import private_copy_read

    r = registrations
    copy = tmp_path / "copies" / "dlg-1"
    copy.mkdir(parents=True)
    r.engine.projects.update({"p-copy": str(copy), "p-unknown": str(tmp_path)})
    r.custody("run-a", "p-copy")
    r.custody("run-b", "p-unknown")
    answers = {str(copy): "registered", str(tmp_path): "unknown"}
    monkeypatch.setattr(private_copy_read, "checkout_registration", lambda path, _data=None: answers.get(str(path), "absent"))
    r.run()
    assert r.engine.deleted == ["p-copy"] and _walked(r.root)["registrations"]["held"] == {"ownership_unproven": 1}


def test_an_install_with_nothing_delegated_closes_the_walk_at_activation(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    engine = Registry({"p-1": str(tmp_path)})
    assert rt.retire_finished_review_threads(root, engine=engine, live=lambda _t: False, census=set()) == {
        "activated": True}
    assert _walked(root)["done_at"] and not hr.owed(maintenance_jobs.job(root, JOB))


def test_an_upgraded_install_whose_custody_names_nothing_closes_the_walk_without_the_engine(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    engine = Registry({"p-1": str(tmp_path)})
    rt.retire_finished_review_threads(root, engine=engine, live=lambda _t: False, census=set())
    _upgraded(root)
    assert hr.owed(maintenance_jobs.job(root, JOB)), "an activated step without the walk's record has it open"
    report = rt.retire_finished_review_threads(root, engine=engine, live=lambda _t: False, census=set())
    assert _walked(root)["done_at"] and engine.listed == 0 and engine.deleted == []
    assert hr.receipt(_walked(root)) == "" and not [e for e in report["observed"] if hr.WALK in e]


def test_the_receipt_reaches_the_owners_chat_once(owner_chat):  # noqa: F811
    record = {"threads": {"accepted": 3}, "waiting": [], "task_holds": {"t-1": ["owner_keep"]},
              "registrations": {"removed": 40, "absent": 2, "kept": {"project_has_threads": 1},
                                "gone_after_unknown": 1, "held": {"ownership_unproven": 5}, "listed_after_removal": 0}}
    maintenance_jobs.record(owner_chat.root, JOB, **{hr.WALK: record})
    owner_chat.child_ran()

    def notices():
        return [row for row in dialogue_test.chat_rows(owner_chat.root) if row.get("type") == hr.NOTICE]

    assert notices() == [], "not over yet: nothing to tell"
    maintenance_jobs.record(owner_chat.root, JOB, **{hr.WALK: {**record, "done_at": "2026-11-09T00:00:00+00:00"}})
    owner_chat.child_ran()
    owner_chat.child_ran()
    [row] = notices()
    assert row["direction"] == "system" and row["chat_id"] == 7
    for fact in ("3 finished reviewer sessions were archived", "cannot be resumed", "sessions of 1 task stay",
                 "40 engine projects", "kept their artifacts", "2 such projects were already gone",
                 "the engine kept 1 project (1 because they still hold sessions)",
                 "5 projects stay registered (5 because Ouroboros could not prove it registered them)",
                 "1 project disappeared after a request whose answer was lost"):
        assert fact in row["text"], (fact, row["text"])
    assert "project_has" not in row["text"], "engine codes reach the owner in words"


def test_a_matched_alias_user_outlives_arrivals_and_its_spellings_new_folder(registrations, monkeypatch):
    """A kept run in another spelling of Q's folder is matched by the engine, and three unrelated starts arrive while
    the walk asks, so the pass ends before its page is answered: the match is kept at once. Later that spelling names
    another folder and a second run uses it: asked afresh, it holds nothing, while the kept run still holds Q. Once
    its Keep is withdrawn Q goes once and its folder's files stay."""
    from ouroboros import delegate_workspace_hold as hold, store

    r = registrations
    folder = r.engine.projects["p-1"] = r.minted("arrivals")
    artifact = Path(folder) / "retained.txt"
    artifact.write_text("saved", encoding="utf-8")
    alias = "/fixture/arrivals-alias"
    r.engine.aliases = {alias: folder}
    r.custody("run-o", "p-1")
    task = _started(r, "kept", alias)
    owner_keep.set_owner_keep(r.root, task, keep=True, source=KEEP)
    real, arrivals = r.engine.bound_registration, []

    def bound(project_id, store_id, root, *, release=False, candidate=""):
        if candidate and len(arrivals) < 3:  # each question meets one more start, read only after it
            arrivals.append(_started(r, f"arrival-{len(arrivals)}", f"/fixture/elsewhere-{len(arrivals)}"))
        return real(project_id, store_id, root, release=release, candidate=candidate)

    monkeypatch.setattr(r.engine, "bound_registration", bound)
    assert r.run()["holds"].get("run_unsettled") == 1 and not r.engine.deleted
    with store.open_store(r.root, write=False) as txn:
        assert txn.get_row(hold.HISTORICAL_WINDOWS, '"p-1"\nrun-kept') == {"same": True}, "kept before the pass ended"
    r.engine.aliases = {alias: "/fixture/another-folder"}  # the same spelling, another folder now
    _started(r, "second", alias)
    assert r.run()["holds"].get("owner_keep") == 1 and not r.engine.deleted
    assert r.engine.asked.count(("p-1", alias)) == 2, "the second run was asked; the matched one never again"
    owner_keep.set_owner_keep(r.root, task, keep=False, source=KEEP)
    r.run()
    r.run()
    assert r.engine.deleted == ["p-1"] and artifact.read_text(encoding="utf-8") == "saved"


@pytest.mark.parametrize("envelope", ["inline", "referenced", "thread_turn", "unreadable"])
def test_an_older_start_is_asked_where_its_envelope_says_it_ran(registrations, envelope):
    """A settled START of another project recorded before the workspace fact, with no execution folder: a readonly
    review seat or helper, or a thread's turn. Its envelope names the scope root it ran in, the engine rules that root
    out and Q goes on that pass: no observation waits for a word nobody can give. A body that cannot be read is no
    proof of non-use: Q stays registered."""
    from ouroboros import delegate_custody as c
    from ouroboros.observability import write_blob

    r = registrations
    folder = r.engine.projects["p-1"] = r.minted("older-readonly")
    artifact = Path(folder) / "retained.txt"
    artifact.write_text("saved", encoding="utf-8")
    r.custody("run-o", "p-1")
    body = {"prompt": "review", "mode": "ask", "access": "readonly",
            "scope": {"kind": "project", "root": "/fixture/review-root"},
            **({"_use_thread": True, "_thread_id": "thread-1"} if envelope == "thread_turn" else {})}
    ref = write_blob(r.root, body, kind="json")
    source = {"inline": {"request": body}, "thread_turn": {"request": body}, "referenced": {"request_ref": ref},
              "unreadable": {"request_ref": {**ref, "sha256": "0" * 64}}}[envelope]
    task = "task-older"
    seed_result(r.root, task, document(task, "completed"))
    request = {"task_id": task, "project_id": "p-older", "invocation_id": "inv-older", "daemon_store_id": "store-1"}
    assert c.emit(r.root, c.START_REQUESTED, {**request, **source})
    assert c.emit(r.root, c.STARTED, {**request, "run_id": "run-older"})
    assert c.emit(r.root, c.SETTLED, {"task_id": task, "run_id": "run-older", "route": "r"})
    if envelope == "unreadable":
        for _ in range(2):
            assert r.run()["holds"].get("workspace_unconfirmed") == 1 and not r.engine.deleted
        return
    r.run()
    assert ("p-1", "/fixture/review-root") in getattr(r.engine, "asked", []), "asked where its envelope says it ran"
    assert r.engine.deleted == ["p-1"] and artifact.read_text(encoding="utf-8") == "saved"


def test_an_exact_user_named_only_by_its_referenced_request_holds_after_its_page_and_a_restart(registrations,
                                                                                              monkeypatch):
    """A settled START of another project whose complete referenced request names Q's exact folder (an explicit
    execution override; no recorded workspace, no execution root, nothing holds or links it): the exact-folder index
    cannot see it, so only the walk's page finds it. Its page is answered (``same`` by equality) and passed, and a Keep
    lands on its task afterwards. New passes, each reopening the observation from the store as after a restart, hold Q
    until that Keep is withdrawn; then Q goes once and its folder's files stay."""
    from ouroboros import delegate_custody as c, delegate_workspace_hold as hold, store
    from ouroboros.observability import write_blob
    from ouroboros.store_hot_facts import CUSTODY_WORKSPACE

    r = registrations
    folder = r.engine.projects["p-1"] = r.minted("exact-referenced")
    artifact = Path(folder) / "retained.txt"
    artifact.write_text("saved", encoding="utf-8")
    r.custody("run-o", "p-1")
    body = {"prompt": "work", "mode": "agent", "access": "workspace_write",
            "scope": {"kind": "project", "root": "/fixture/u-scope"},
            "execution": {"isolation": "live", "delegated": True, "workspaceRoot": folder}}
    task = "task-u"
    seed_result(r.root, task, document(task, "completed"))
    request = {"task_id": task, "project_id": "p-u", "invocation_id": "inv-u", "daemon_store_id": "store-1"}
    assert c.emit(r.root, c.START_REQUESTED, {**request, "request_ref": write_blob(r.root, body, kind="json")})
    assert c.emit(r.root, c.STARTED, {**request, "run_id": "run-u"})
    assert c.emit(r.root, c.SETTLED, {"task_id": task, "run_id": "run-u", "route": "r"})
    _started(r, "later", "/fixture/not-q")  # the next page
    monkeypatch.setattr(hold, "_STARTS_PER_PAGE", 1)
    assert r.run()["holds"].get("workspace_observations_pending") == 1 and not r.engine.deleted
    with store.open_store(r.root, write=False) as txn:
        assert txn.get_row(hold.HISTORICAL_WINDOWS, "!p-1")["after"][1] == "run-u", "its page was answered and passed"
        indexed = txn.conn.execute(f"SELECT registration_workspace, ({CUSTODY_WORKSPACE}) FROM custody_runs "
                                   "WHERE run_id='run-u'").fetchone()
    assert folder not in tuple(indexed), "the exact-folder index cannot find it: only its referenced request names it"
    owner_keep.set_owner_keep(r.root, task, keep=True, source=KEEP)
    for _ in range(2):
        assert r.run()["holds"].get("owner_keep") == 1 and not r.engine.deleted, "its Keep must hold Q"
    owner_keep.set_owner_keep(r.root, task, keep=False, source=KEEP)
    r.run()
    r.run()
    assert r.engine.deleted == ["p-1"] and artifact.read_text(encoding="utf-8") == "saved"


def test_an_exact_use_the_folder_index_finds_adds_no_window_row(registrations):
    """A settled START of another project recorded Q's exact folder: the exact-folder index finds it on every pass,
    so the walk's window keeps no row for it, and its Keep holds Q until withdrawn."""
    from ouroboros import delegate_workspace_hold as hold, store

    r = registrations
    folder = r.engine.projects["p-1"] = r.minted("exact-indexed")
    r.custody("run-o", "p-1")
    task = _started(r, "exact", folder)
    owner_keep.set_owner_keep(r.root, task, keep=True, source=KEEP)
    assert r.run()["holds"].get("owner_keep") == 1 and not r.engine.deleted
    with store.open_store(r.root, write=False) as txn:
        assert set(txn.set_rows(hold.HISTORICAL_WINDOWS)) == {"!p-1"}, "no row beside the cursor"
    owner_keep.set_owner_keep(r.root, task, keep=False, source=KEEP)
    r.run()
    assert r.engine.deleted == ["p-1"]
