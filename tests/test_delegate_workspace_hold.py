"""Who holds the release of a temporary registration on this side: the runs registered under it, nobody else.

Another project's work in the same folder never needs that registration, and the engine refuses the release by itself
while accepted work names the folder. A stateful in-memory fixture engine stands for Claudexor
(``tests.test_delegate_shared_registration.Engine``); its folder identity is an alias table set by hand. The rest pins
the short local lock a release shares with a creation: what may run under it, and what goes on beside it. What the
registration's own runs hold is pinned in ``tests/test_delegate_registration_lifetime.py`` and
``tests/test_delegate_shared_registration.py``."""

from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

import pytest

from ouroboros import delegate_custody as custody
from ouroboros import delegate_custody_current as current
from ouroboros import delegate_registration_policy as policy
from ouroboros import delegate_workspace_hold as hold
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from tests._bound_registration import STORE, binding
from tests._delegated_transport_shared import _owned_gateway_uses_each_test_transport  # noqa: F401 -- autouse
from tests._store_shared import seed_result
from tests.test_delegate_shared_registration import Engine, _finish, _owed, _rows, _settle, w  # noqa: F401 -- fixture
from tests.test_historical_retirement import registrations  # noqa: F401 -- the historical walk's real install

X = "prj-x"  # a temporary registration another project's start created


def _own(env):
    """Project P's own folder: one native absolute address under the test's own root, the same in the fixture engine's
    catalog and in every request, which the claim resolves as a fresh root before comparing it on any system."""
    return str(env.root / "own")


@pytest.fixture
def x(w):  # noqa: F811
    """X names ``<tmp>/Repo`` in the catalog; ``<tmp>/Other`` is another folder. A file in X's folder stands for the
    work it holds."""
    w.root_x, w.other = str(w.root / "Repo"), str(w.root / "Other")
    (w.root / "Repo").mkdir()
    (w.root / "Repo" / "work.txt").write_text("kept", encoding="utf-8")
    w.engine.projects[w.root_x] = X
    assert policy.owe_registration(w.root, X, binding(root=w.root_x), task_id="t-a")
    return w


def _pending(env, task, folder, invocation):
    """A START the host recorded for P in ``folder`` whose answer never came: no STARTED row, no refusal."""
    own = _own(env)
    project_id = env.engine.projects.setdefault(own, "prj-p")
    body = {"prompt": "work", "scope": {"kind": "project", "root": own},
            "execution": {"isolation": "live", "delegated": True, "workspaceRoot": folder}}
    assert custody.record_start_requested(env.root, gateway=env.engine, run_id="", task_id=task, root_task_id=task,
        invocation_id=invocation, idempotency_key=invocation, project_id=project_id, route="r", request=body)
    return body


def _bound(env, task, folder, invocation, run_id, **facts):
    """The same START answered later: its run is bound to the recorded request (STARTED copies it)."""
    from ouroboros.delegate_custody_reconcile import recovered_custody

    _pending(env, task, folder, invocation)
    record = custody.invocation_record(env.root, invocation)
    entry, shape = recovered_custody(env.root, env.engine, {**record, "invocation_id": invocation}, run_id,
                                     daemon_store_id=STORE)
    for key, value in facts.items():
        setattr(entry, key, value)
    assert custody.bind_started(env.root, entry, shape=shape, exclusive=True).durable


def _prepare(env, folder, invocation, preparing):
    return policy.resolve_for_start(env.root, env.engine, _own(env), folder, "workspace_write", task_id="t-b",
                                    invocation_id=invocation, preparation=preparing)[0]


def _create(env, folder, invocation, preparing):
    """A start that creates a temporary registration of ``folder`` for itself."""
    return policy.resolve_for_start(env.root, env.engine, folder, "", "readonly", task_id="t-a",
                                    invocation_id=invocation, preparation=preparing)


def _sweep(env, live=()):
    custody.retire_settled_registrations(env.root, env.engine, live_task_ids=set(live))


# -- the rule: only the runs registered under X hold it here ----------------------------------------------------------


def _cleaner(env, cleaner):
    """X over one minted folder, met by the ordinary duty (it is owed) or by the one-time walk (an old registration its
    own settled run created): ``(folder, one pass of that cleaner)``."""
    folder, _ = _walked(env)
    if cleaner == "ordinary":
        assert policy.owe_registration(env.root, X, binding(root=str(folder)), task_id="t-a")
        return folder, lambda record=None, live=(): _sweep(env, live)
    return folder, lambda record=None, live=(): _registration_walk(env, record)


@pytest.mark.parametrize("cleaner", ["ordinary", "historical"])
@pytest.mark.parametrize("use", ["preparing", "pending", "pending_in_a_deleted_folder", "unsettled", "live_task",
                                 "continue_offer", "owner_keep"])
def test_another_projects_use_of_the_folder_holds_nothing_here(w, cleaner, use):  # noqa: F811
    """#5845: whatever P does or did in X's folder, X goes in one pass and nothing of P's changes: not a start being
    prepared, not one whose answer never came (its folder standing or deleted since), not a run the host has not
    settled, not an ended run whose task lives, offers Continue or is kept. The folder's files stay."""
    from ouroboros.owner_continue import continuation_offer
    from ouroboros.task_results import load_task_result, write_task_result
    from tests._owner_continue_helpers import _interrupted

    folder, retire = _cleaner(w, cleaner)
    write_task_result(w.root, "t-p", "running", root_task_id="t-p")
    (folder / "work.txt").write_text("kept", encoding="utf-8")
    place = str(w.root / "state" / "task_drives" / "gone") if use == "pending_in_a_deleted_folder" else str(folder)
    with ExitStack() as preparing:
        if use == "preparing":
            _prepare(w, place, "inv-b", preparing)
        elif use.startswith("pending"):
            _pending(w, "t-p", place, "inv-b")
        else:
            _bound(w, "t-p", place, "inv-b", "run-b", snapshot_id="snap-b")
        if use not in ("preparing", "pending", "pending_in_a_deleted_folder", "unsettled"):
            _settle(w.root, "run-b", "t-p")
        if use == "continue_offer":
            _interrupted(w.root, "t-p")
            assert continuation_offer(load_task_result(w.root, "t-p"), "t-p")["eligible"]
        if use == "owner_keep":
            seed_result(w.root, "t-p", {"status": "completed", "root_task_id": "t-p", "owner_keep": {"scope": "task"}})

        def of_p():
            entry = current.run(w.root, "run-b")
            return custody.invocation_record(w.root, "inv-b"), entry and vars(entry), load_task_result(w.root, "t-p")

        before = of_p()
        retire(live={"t-p"} if use == "live_task" else ())
        assert w.engine.deletes == [X] and X not in w.engine.projects.values() and X not in _owed(w.root)
        assert of_p() == before, "nothing of the other project was read as X's or changed"
    assert (folder / "work.txt").read_text(encoding="utf-8") == "kept"


@pytest.mark.parametrize("cleaner", ["ordinary", "historical"])
def test_the_engines_refusal_while_other_work_runs_there_leaves_x_for_the_next_pass(w, monkeypatch, cleaner):  # noqa: F811
    """The engine refuses X's release while P's accepted run names its folder, however spelled. Nothing was released:
    X stays registered, neither mark is left behind, so a start may use X meanwhile, and the next pass asks again;
    once that run ended X goes once, whichever cleaner met it."""
    from types import SimpleNamespace

    from ouroboros import historical_retirement

    folder, retire = _cleaner(w, cleaner)
    clock = [600.0]  # each pass finds the wait over
    monkeypatch.setattr(policy, "_now", lambda: clock[0])
    monkeypatch.setattr(historical_retirement, "time", SimpleNamespace(time=lambda: clock[0]))
    w.engine.aliases = {str(w.root / "alias"): str(folder)}
    w.engine.working = {"run-b": str(w.root / "alias")}
    facts, record = policy.engine_facts(w.engine), None
    for asked in (1, 2):
        record = retire(record)
        clock[0] *= 3
        assert w.engine.deletes == [X] * asked and w.engine.projects[str(folder)] == X
        assert not hold.folder_release(w.root, str(folder), facts) and not current.removal_status(w.root, X, facts)[0]
        if cleaner == "historical":
            assert record["workspace_waits"] == {X: "project_has_active_run"} and not record.get("pending")
            assert not record["registrations"]["kept"], "a run that ends is no reason to keep it for good"
        else:
            assert _owed(w.root) == [X] and not _rows(w.root, custody.PROJECT_RETIRE_FAILED), "an ordinary answer"
    row = {"project_id": X, "invocation_id": "c", "request": {"scope": {"kind": "project", "root": str(folder)}}}
    with policy.registration_held(w.root, w.engine, row) as refusal:
        assert not refusal, "a refused release holds back no start of X's own"
    w.engine.working.clear()
    record = retire(record)
    assert w.engine.deletes == [X] * 3 and X not in w.engine.projects.values() and X not in _owed(w.root)
    if cleaner == "historical":
        assert record["registrations"]["removed"] == 1 and not record["deferred"]


def test_a_refused_release_is_asked_again_after_as_long_as_it_has_waited(w, monkeypatch):  # noqa: F811
    """A run whose folder is gone bars every release at the engine, for as long as it lasts. Each registration is asked
    about at once and then ever more rarely, on its own count: a day of passes ten minutes apart costs nine questions, not
    144, and no failure is recorded. A registration that was never refused asks at once. After the work ended each goes
    within as long as it had waited."""
    _finish(w.root, "t-a")
    clock = [0.0]
    monkeypatch.setattr(policy, "_now", lambda: clock[0])

    def owe(name):
        w.engine.projects[str(w.root / name)] = name
        assert policy.owe_registration(w.root, name, binding(root=str(w.root / name)), task_id="t-a")

    def asked(minutes):
        times = {}
        for _ in range(minutes // 10):
            before = len(w.engine.deletes)
            _sweep(w)
            for name in w.engine.deletes[before:]:
                times.setdefault(name, []).append(int(clock[0] // 60))
            clock[0] += 600
        return times

    owe("q1")
    owe("q2")
    w.engine.refuse = dict.fromkeys(("q1", "q2", "q3"), "project_has_active_run")
    day = [0, 10, 20, 40, 80, 160, 320, 640, 1280]
    assert asked(1440) == {"q1": day, "q2": day}
    assert len(_rows(w.root, current.REMOVAL_EVENT)) == 2 * 4 * len(day) and not _rows(w.root, custody.PROJECT_RETIRE_FAILED)
    owe("q3")
    assert asked(10) == {"q3": [1440]}
    w.engine.refuse = {}
    assert asked(10) == {"q3": [1450]} and _owed(w.root) == ["q1", "q2"]
    assert asked(1280) == {"q1": [2560], "q2": [2560]} and not _owed(w.root) and not w.engine.projects


def test_a_keep_landing_while_the_release_passes_its_gates_keeps_x(x, monkeypatch):
    """An adopter's run has ended, its task neither kept nor able to go on when the release reads X's runs. A Keep of
    that task landing before its gate is taken holds X; withdrawn, X goes."""
    from ouroboros import owner_keep

    row = custody.RunCustody(run_id="run-c", task_id="t-c", project_id=X, daemon_store_id=STORE, settled=True)
    from ouroboros import store
    with store.open_store(x.root, write=True) as txn:
        txn.put_custody(row.run_id, vars(row), state="closed")
    _finish(x.root, "t-a", "t-c")
    gate, kept = owner_keep.gate, []

    def before_gate(root, task, **kwargs):
        if task == "t-c" and not kept:
            kept.append(task)
            seed_result(x.root, task, {"status": "completed", "root_task_id": task, "owner_keep": {"scope": "task"}})
        return gate(root, task, **kwargs)

    monkeypatch.setattr(owner_keep, "gate", before_gate)
    _sweep(x)
    assert kept and x.engine.deletes == [] and _owed(x.root) == [X] and _rows(x.root, current.REMOVAL_EVENT) == []
    _finish(x.root, "t-c")
    _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root)


def test_two_preparations_of_one_start_each_hold_x_until_their_own_end(x):
    """A retry racing its original prepares the same start twice: the first to end lets go only of its own mark."""
    with ExitStack() as first, ExitStack() as second:
        for preparing in (first, second):
            assert _create(x, x.root_x, "a", preparing)[0] == X
        first.close()
        _finish(x.root, "t-a")
        _sweep(x)
        assert x.engine.deletes == [] and _owed(x.root) == [X], "the other preparation still holds X"
    _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root)


def test_a_start_of_its_own_recorded_while_the_release_passes_its_gates_keeps_x(x, monkeypatch):
    """A START of X's own lands after the release read X's runs and before its short hold. That hold reads X's revision
    again: nothing is marked or sent, and once the start closed unsent X goes."""
    from ouroboros import owner_keep
    from ouroboros.delegate_resume import close_unsent_start

    gate, landed = owner_keep.gate, []

    def before_gate(root, task, **kwargs):
        if not landed:
            landed.append(custody.record_start_requested(
                x.root, run_id="", task_id="t-c", invocation_id="own", idempotency_key="own", project_id=X, route="r",
                daemon_store_id=STORE, request={"prompt": "p", "scope": {"kind": "project", "root": x.root_x}}))
        return gate(root, task, **kwargs)

    monkeypatch.setattr(owner_keep, "gate", before_gate)
    _sweep(x)
    assert landed == [True] and x.engine.deletes == [] and _owed(x.root) == [X]
    assert _rows(x.root, current.REMOVAL_EVENT) == []
    assert close_unsent_start(x.root, "t-c", "own", "fixture")
    _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root)


def test_a_start_in_the_folder_goes_on_beside_an_unanswered_release(x, monkeypatch):
    """X's release left and its answer was lost. A start of P in X's folder needs nothing of X: it is prepared and
    recorded at once, with no question to the engine and no wait. A start on X itself is still refused, nothing sent,
    until the next pass has the answer."""
    real, plan = x.engine.release_registered, ["lost"]

    def release(project_id):
        if plan and plan.pop():
            x.engine.deletes.append(project_id)
            raise TimeoutError("the answer was lost")
        return real(project_id)

    monkeypatch.setattr(x.engine, "release_registered", release)
    _sweep(x)
    facts = policy.engine_facts(x.engine)
    assert hold.folder_release(x.root, x.root_x, facts) == X, "the folder mark waits for the answer"
    with ExitStack() as preparing:
        _prepare(x, x.root_x, "b", preparing)
        _pending(x, "t-b", x.root_x, "b")
    assert len(_rows(x.root, custody.START_REQUESTED, "t-b")) == 1
    copy = {"project_id": "", "invocation_id": "e", "request": {
        "scope": {"kind": "project", "root": x.root_x, "ephemeral": True}, "execution": {"workspaceRoot": x.root_x}}}
    with policy.registration_held(x.root, x.engine, copy) as refusal:
        assert not refusal, "nor does a start with no registration of its own"
    posts = list(x.engine.posts)
    with ExitStack() as preparing, pytest.raises(ClaudexorUnavailable) as refused:
        _create(x, x.root_x, "a", preparing)
    assert refused.value.registration_claim_refused and _rows(x.root, custody.START_REQUESTED, "t-a") == []
    assert set(x.engine.posts[len(posts):]) <= {x.root_x} and x.engine.run_posts == []
    _sweep(x)
    [retired] = _rows(x.root, custody.PROJECT_RETIRED)
    assert retired["removal_outcome"] == "removed" and x.engine.deletes == [X, X]
    assert not hold.folder_release(x.root, x.root_x, facts) and not _owed(x.root)


def test_what_a_release_reads_does_not_grow_with_other_projects_history(tmp_path_factory, monkeypatch):
    """The cost pin of #5845: beside 2 or 200 ended runs of another project in X's own folder, a release makes the same
    store transactions with the same SQLite work, and asks the engine only for the release."""
    from types import SimpleNamespace

    from ouroboros import store

    def released(older):
        root = tmp_path_factory.mktemp(f"older-{older}")
        folder = str(root / "Repo")
        env = SimpleNamespace(root=root, engine=Engine())
        env.engine.projects[folder] = X
        seed_result(root, "t-a", {"status": "completed", "root_task_id": "t-a"})
        assert policy.owe_registration(root, X, binding(root=folder), task_id="t-a")
        with store.open_store(root, write=True) as txn:
            for number in range(older):
                row = custody.RunCustody(run_id=f"run-{number}", task_id=f"t-{number}", project_id="prj-p", settled=True,
                                         daemon_store_id=STORE, invocation_id=f"inv-{number}", execution_root=folder,
                                         request_event={"registration_workspace": folder})
                txn.put_custody(row.run_id, vars(row), state="closed")
        with monkeypatch.context() as patch:
            reads = _read_steps(patch)
            _sweep(env)
        assert env.engine.deletes == [X] and not _owed(root)
        return reads

    few, many = released(2), released(200)
    assert few and many == few


def _read_steps(monkeypatch):
    """The SQLite work (virtual-machine instructions, by tens) of each store transaction from now on."""
    from ouroboros import store

    reads, real_open = [], store.open_store

    @contextmanager
    def open_store(root, **kwargs):
        with real_open(root, **kwargs) as txn:
            steps = [0]
            txn.conn.set_progress_handler(lambda: steps.__setitem__(0, steps[0] + 1), 10)
            try:
                yield txn
            finally:
                txn.conn.set_progress_handler(None, 0)
                reads.append(steps[0])

    monkeypatch.setattr(store, "open_store", open_store)
    return reads


# -- #4365: what goes on beside a slow release ------------------------------------------------------------------------


class _SlowEngine(Engine):
    """Fixture engine whose release of X waits on a barrier while recording call order."""

    def __init__(self, slow=True):
        import threading
        super().__init__()
        self.slow, self.events, self.state = slow, [], "succeeded"
        self.entered, self.release = threading.Event(), threading.Event()

    def agent_capabilities(self):
        return {"harnesses": [{"id": "some-route", "enabled": True, "status": "ok",
                               "accessProfilesSupported": ["readonly", "workspace_write"]}]}

    def release_registered(self, project_id):
        if self.slow and project_id == X:
            self.slow = False
            self.events.append("barrier_enter")
            self.entered.set()
            assert self.release.wait(30), f"the barrier on {project_id} was never released"
            self.events.append("barrier_exit")
        return super().release_registered(project_id)

    def start_run(self, request, *, idempotency_key=""):
        self.events.append(("start_run", idempotency_key))
        return super().start_run(request, idempotency_key=idempotency_key)

    def get_run(self, run_id, *, timeout_sec=None):
        return {**super().get_run(run_id, timeout_sec=timeout_sec), "primaryOutput": {"text": "{}", "truncated": False}}


def _bound_real_lock_wait(monkeypatch, limit=0.25):
    """Keep the real exclusive OS file lock; cap only positive wait timeouts so contention resolves promptly."""
    from ouroboros import delegate_custody_usage as usage
    from ouroboros.platform_layer import acquire_exclusive_file_lock
    def take(path, timeout, **facts):
        bounded = min(float(timeout), limit) if float(timeout) > 0 else float(timeout)
        return acquire_exclusive_file_lock(path, timeout_sec=bounded, stale_sec=120.0, owner_aware_stale=True, **facts)
    monkeypatch.setattr(usage, "_take_project_lock", take)


def _start_independent_r(x, consumer, attempt, retry_state=None):
    """Invoke the real helper or review entry point for independent R; returns (dispatched, outcome)."""
    import json
    from ouroboros import review_checking
    from ouroboros.review_execution import SessionInvocation, run_delegated_review_session
    from ouroboros.tools import delegate
    from tests._delegated_transport_shared import _nanny_ctx
    if consumer in ("helper", "helper_writable"):
        ctx = _nanny_ctx(x.root, "t-c")
        ctx.repo_dir = x.root / "Other"
        outcome = json.loads(delegate._delegate_start(ctx, "inspect R").text)
        return outcome.get("status") == "started", outcome
    writable = consumer == "review_writable"
    root = x.root / "state" / "review_checkouts" / "tok-r" / "repo" if writable else x.root / "Other"
    root.mkdir(parents=True, exist_ok=True)
    source = review_checking.freeze_checking_source(x.root / "Other", data_root=x.root) if writable else None
    inv = SessionInvocation(task_id="t-c", surface="scope_review", slot_id=f"{consumer}-{attempt}", timeout_sec=30,
                            operation_id=f"op-{consumer}-{attempt}", access="workspace_write" if writable else "readonly",
                            checking_source=source, retry_state=retry_state)
    try:
        facts = run_delegated_review_session(prompt="review R", root=str(root), custody_drive=x.root, invocation=inv)
        return bool(facts.get("run_id") and facts.get("custody_durable")), facts
    except ClaudexorUnavailable as exc:
        return False, {"reason": exc.code, "delegated_start_unrequested": getattr(exc, "delegated_start_unrequested", False),
                       "registration_claim_refused": getattr(exc, "registration_claim_refused", False),
                       "delegated_start_attempted": getattr(exc, "delegated_start_attempted", False)}


_START_FILE, _START_BYTES = "b.txt", b"independent work"


def _seed_start_workspace(env, consumer):
    other = env.root / "Other"
    if consumer.endswith("_writable"):
        from tests._workspace_git import seeded_repository

        seeded_repository(other, {_START_FILE: _START_BYTES})
    else:
        other.mkdir()
        (other / _START_FILE).write_bytes(_START_BYTES)


def _see_start_workspace(monkeypatch, engine, consumer):
    """Observe the filesystem named by the actual START, not its review subject or intended source."""
    seen, real = [], engine.start_run

    def start(request, *, idempotency_key=""):
        explicit = (request.get("execution") or {}).get("workspaceRoot") or ""
        root = Path(explicit or request["scope"]["root"])
        tracked = b""
        if consumer == "review_writable":
            from tests._workspace_git import git

            assert explicit and "seats" in root.parts
            tracked = git(root, "ls-files", "--error-unmatch", _START_FILE).strip()
        seen.append((idempotency_key, explicit, (root / _START_FILE).read_bytes(), tracked))
        return real(request, idempotency_key=idempotency_key)

    monkeypatch.setattr(engine, "start_run", start)
    return seen


@pytest.mark.parametrize("consumer", ["helper", "review_readonly", "review_writable"])
def test_independent_start_and_review_advance_while_q_retires_slowly(x, monkeypatch, consumer):
    """#4365 regression: while independent registration Q waits on its ``release``, an unrelated helper start or review
    seat for R must advance to ``start_run`` before Q's barrier exits, while Q's exact record retires once with its
    files untouched."""
    from concurrent.futures import ThreadPoolExecutor
    (x.root / "Other").mkdir()
    monkeypatch.setenv("OUROBOROS_REVIEW_SESSION_ROUTE", "some-route=weak-model:low")
    _bound_real_lock_wait(monkeypatch)
    engine = x.use(_SlowEngine())
    engine.projects[x.root_x] = X
    with ThreadPoolExecutor(max_workers=1) as pool:
        sweep = pool.submit(_sweep, x, {"t-c"})
        try:
            assert engine.entered.wait(30), "Q never reached its release"
            dispatched, outcome = _start_independent_r(x, consumer, "1")
        finally:
            engine.release.set()
        sweep.result(timeout=30)
    assert dispatched and len(engine.run_posts) == 1, (outcome, engine.events)
    assert engine.events == ["barrier_enter", ("start_run", engine.run_posts[0]), "barrier_exit"]
    assert engine.deletes == [X] and X not in _owed(x.root) and x.root_x not in engine.projects
    assert (x.root / "Repo" / "work.txt").read_text(encoding="utf-8") == "kept"
    [retired_q] = [r for r in _rows(x.root, custody.PROJECT_RETIRED) if r.get("project_id") == X]
    assert retired_q["daemon_store_id"] == STORE and retired_q["removal_outcome"] == "removed"


# -- #4365: no engine call under the route's lock ---------------------------------------------------------------------


_ENGINE_CALLS = ("bound_registration", "release_registered", "find_project_id", "project_registrations",
                 "project_registration", "project_registration_receipt", "register_project", "start_run",
                 "operations")  # the route catalog: a request on the first read of a descriptor generation
_CREATION_CALLS = ("project_registration", "project_registration_receipt", "register_project")


def _probe(monkeypatch, engine):
    """Every engine call made while this thread holds the route's workspace lock: ``(call, holder)``, the holder
    ``creation`` only for the forming POST, not its lookup or any other read; and every wait for a scope or project lock under
    it (``("lock_wait", id)``), which no holder may make. Recorded, not raised, so a caller that swallows a failure (a
    question read as ``unknown``, a busy lock) cannot hide it."""
    import inspect
    import threading

    from ouroboros import delegate_custody_usage as usage

    held, calls = threading.local(), []
    real_lock, real_project_lock = hold.workspace_lock, usage.project_retirement_lock

    @contextmanager
    def project_lock(drive, project_id, **kwargs):
        inner = getattr(held, "depth", 0)
        if inner and project_id != hold.FOLDER and kwargs.get("timeout_sec", 20.0) > 0:
            calls.append(("lock_wait", project_id))
        elif not inner and project_id.startswith("root:"):
            calls.append(("root_lock", "outside"))
        with real_project_lock(drive, project_id, **kwargs):
            yield

    monkeypatch.setattr(usage, "project_retirement_lock", project_lock)

    @contextmanager
    def lock(drive, engine_facts, **kwargs):
        with real_lock(drive, engine_facts, **kwargs):
            held.depth = getattr(held, "depth", 0) + 1
            try:
                yield
            finally:
                held.depth -= 1

    def watched(name, call):
        def run(*args, **kwargs):
            if getattr(held, "depth", 0):
                creating = name in _CREATION_CALLS and any(
                    frame.function == "resolve_registration" for frame in inspect.stack(0))
                calls.append((name, "creation" if creating else "other"))
            return call(*args, **kwargs)
        return run

    monkeypatch.setattr(hold, "workspace_lock", lock)
    for name in _ENGINE_CALLS:
        if callable(getattr(engine, name, None)):
            monkeypatch.setattr(engine, name, watched(name, getattr(engine, name)))
    return calls


def test_no_engine_call_runs_under_the_routes_lock_on_release_preparation_and_claim(x, monkeypatch):
    """The structural probe: a claim, a preparation, X's release sent, its lost answer repeated; every engine call
    happens with the route's lock let go. Only a creating request runs under it, and the probe sees that one."""
    calls = _probe(monkeypatch, x.engine)
    real, plan = x.engine.release_registered, ["lost"]

    def release(project_id):
        if plan and plan.pop(0) == "lost":
            x.engine.deletes.append(project_id)
            raise TimeoutError("the answer was lost")
        return real(project_id)

    monkeypatch.setattr(x.engine, "release_registered", release)
    _pending(x, "t-c", x.other, "c")
    with ExitStack() as preparing:
        _prepare(x, x.root_x, "b", preparing)
        _sweep(x)  # marks, sends: the answer is lost
    assert hold.folder_release(x.root, x.root_x, policy.engine_facts(x.engine)) == X
    _sweep(x)  # the same release once more, answered
    assert x.engine.deletes == [X, X] and not _owed(x.root) and x.engine.run_posts == []
    with ExitStack() as creating:  # a temporary registration's creation: the one request the lock may cover
        _create(x, str(x.root / "Fresh"), "a", creating)
    assert [call for call in calls if call[1] not in ("creation", "outside") or call[0] == "lock_wait"] == []
    assert any(holder == "creation" for _name, holder in calls), "the probe sees what runs under the lock"
    assert ("root_lock", "outside") in calls, "a process's first creating start took its scope root's lock first"


def test_the_probe_sees_a_lock_wait_under_the_workspace_lock(x, monkeypatch):
    """The probe's own control: a wait for a project lock made while the workspace lock is held is recorded."""
    from ouroboros import delegate_custody_usage as usage

    calls = _probe(monkeypatch, x.engine)
    facts = policy.engine_facts(x.engine)
    with hold.workspace_lock(x.root, facts):
        with usage.project_retirement_lock(x.root, X, engine=facts):
            pass
        with usage.project_retirement_lock(x.root, X, engine=facts, timeout_sec=0):
            pass  # a lock taken without waiting is no wait
    assert calls == [("lock_wait", X)]


def test_no_engine_call_runs_under_the_workspace_lock_on_the_historical_walk(registrations, monkeypatch):  # noqa: F811
    """The same probe over the historical walk: its marks set under a short hold, the binding's read
    and its bound release outside it."""
    from tests.test_historical_retirement import _outcomes

    r = registrations
    folder = r.minted("c1")
    r.engine.projects["p-1"] = folder
    r.custody("run-a", "p-1")
    calls = _probe(monkeypatch, r.engine)
    outcomes = _outcomes(r.run())
    assert outcomes["p-1"]["outcome"] == "removed" and r.engine.deleted == ["p-1"]
    assert calls == []


def test_a_start_on_the_releasing_registrations_own_root_never_runs_on_the_removed_id(x, monkeypatch):
    """A start whose scope is X's own folder while X's bound release is in flight: it starts on a registration the
    engine still has (a fresh one, X having gone) or is refused typed before anything is sent; nothing of it ever
    names X, and X is released exactly once."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from ouroboros import delegate_custody_usage as usage

    engine = x.use(_SlowEngine())
    engine.projects[x.root_x] = X
    waiting, real = Event(), usage.project_retirement_lock

    @contextmanager
    def observed(root, project_id, **kw):
        if project_id == X and engine.entered.is_set():
            waiting.set()
        with real(root, project_id, **kw):
            yield

    monkeypatch.setattr(usage, "project_retirement_lock", observed)
    with ThreadPoolExecutor(max_workers=2) as pool:
        sweep = pool.submit(_sweep, x)
        try:
            assert engine.entered.wait(30), "X's release never left"
            stack = ExitStack()
            start = pool.submit(_create, x, x.root_x, "b", stack)
            assert waiting.wait(30), "the start waits for X's own lock"
            assert engine.run_posts == [] and _rows(x.root, custody.START_REQUESTED) == []
        finally:
            engine.release.set()
        sweep.result(timeout=30)
        try:
            project_id = start.result(timeout=30)[0]
        except ClaudexorUnavailable as refusal:
            assert refusal.registration_claim_refused and getattr(refusal, "delegated_start_unrequested", True)
            project_id = ""
        finally:
            stack.close()
    assert project_id != X and engine.deletes == [X] and engine.run_posts == []
    assert [row["project_id"] for row in _rows(x.root, custody.PROJECT_RETIRED)].count(X) == 1


@contextmanager
def _busy(*_args, **_kwargs):
    raise TimeoutError("the route's lock is busy")
    yield  # pragma: no cover


def test_a_creation_that_cannot_enter_its_fence_sends_nothing_and_no_other_start_needs_it(w, monkeypatch):  # noqa: F811
    """Only a start that may create a temporary registration enters the route's lock. Busy, it sends nothing that could
    create one: refused typed, no registration and no duty. A registration its lookup already found is adopted all the
    same, and a START's claim is recorded: neither takes that lock."""
    root_x, root_z = str(w.root / "Repo"), str(w.root / "Found")
    w.engine.projects[root_z] = "prj-found"
    with monkeypatch.context() as patch:
        patch.setattr(hold, "workspace_lock", _busy)
        with ExitStack() as creating, pytest.raises(ClaudexorUnavailable) as refused:
            _create(w, root_x, "a", creating)
        with ExitStack() as adopting:
            found = _create(w, root_z, "b", adopting)
        _pending(w, "t-b", root_x, "c")
    assert refused.value.code == "registration_busy" and refused.value.registration_claim_refused is True
    assert root_x not in w.engine.posts and root_x not in w.engine.projects and not _owed(w.root)
    assert found[:2] == ("prj-found", ""), "the registration the lookup found is adopted, never lost or owned"
    assert len(_rows(w.root, custody.START_REQUESTED, "t-b")) == 1
    with ExitStack() as creating:
        made = _create(w, root_x, "d", creating)[0]
        assert _owed(w.root) == [made]
        _sweep(w)
        assert w.engine.deletes == [], "the duty and the start's own preparation landed under one hold"
    _sweep(w)
    assert w.engine.deletes == [made] and not _owed(w.root)


def test_a_busy_fence_names_its_holder_and_a_lock_the_system_refuses_is_never_busy(x, monkeypatch):
    """The fence's file names the function holding it, its ``pid=`` first: a start refused busy says who holds it. A
    lock the system refuses (no contention) is a typed refusal before anything is sent, through the delegate tool
    too, never ``registration_busy``."""
    from ouroboros import delegate_custody_usage as usage

    (x.root / "Other").mkdir()
    _bound_real_lock_wait(monkeypatch, limit=0.2)
    facts = policy.engine_facts(x.engine)

    def a_release_holding_the_fence():
        with hold.workspace_lock(x.root, facts):
            stamp = usage._project_lock_path(x.root, hold.FOLDER, facts).read_text(encoding="utf-8")
            with ExitStack() as preparing, pytest.raises(ClaudexorUnavailable) as busy:
                _create(x, x.other, "b", preparing)
        return stamp, busy.value

    stamp, busy = a_release_holding_the_fence()
    assert stamp.startswith(f"pid={os.getpid()} ") and stamp.split()[-1] == "op=a_release_holding_the_fence"
    assert busy.code == "registration_busy" and busy.registration_claim_refused
    assert f"held by op a_release_holding_the_fence pid {os.getpid()}" in str(busy)
    real, fence = usage._take_project_lock, usage._project_lock_path(x.root, hold.FOLDER, facts)

    def refused(path, timeout, **lock_facts):
        if path == fence:
            lock_facts["outcome"].update(reason="kernel_refused", errno=5)
            return None
        return real(path, timeout, **lock_facts)

    monkeypatch.setattr(usage, "_take_project_lock", refused)
    with ExitStack() as preparing, pytest.raises(ClaudexorUnavailable) as refusal:
        _create(x, x.other, "c", preparing)
    assert refusal.value.code == "registration_unconfirmed" and refusal.value.registration_claim_refused
    assert "kernel_refused" in str(refusal.value)
    dispatched, outcome = _start_independent_r(x, "helper", "1")
    assert not dispatched and outcome["reason"] == "registration_unconfirmed", outcome
    assert x.engine.run_posts == [] and _rows(x.root, custody.START_REQUESTED, "t-c") == []


# -- #4365: every custody read of one project's runs is an index search -----------------------------------------------


def _traced(monkeypatch):
    """The SQL the store's connections run from now on, values in place (SQLite's own trace)."""
    from ouroboros import store

    statements, real = [], store.open_store

    @contextmanager
    def traced(*args, **kwargs):
        with real(*args, **kwargs) as txn:
            txn.conn.set_trace_callback(statements.append)
            try:
                yield txn
            finally:
                txn.conn.set_trace_callback(None)

    monkeypatch.setattr(store, "open_store", traced)
    return statements


def _plans(root, statements):
    """``(statement, plan steps)`` of each traced read of custody_runs, planned on the same store."""
    from ouroboros import store

    reads = [sql for sql in statements if sql.lstrip().upper().startswith("SELECT") and "FROM custody_runs" in sql]
    with store.open_store(root, write=False) as txn:
        return [(sql, [step[-1] for step in txn.conn.execute("EXPLAIN QUERY PLAN " + sql)]) for sql in reads]


def _scans(plans):
    return [(sql, plan) for sql, plan in plans if any(step.startswith("SCAN custody_runs") for step in plan)]


def test_a_project_s_runs_are_read_by_its_partial_index_and_an_empty_id_as_before(x, monkeypatch):
    """One project's runs (``runs(..., "project_id=?")``: the registration's snapshot, the walk's saved release; the
    reducer's PROJECT_RETIRED) read through ``custody_project``, partial on ``project_id<>''``. An empty id, a legal
    input, reads as before; every read finds the rows the plain equality read finds."""
    from ouroboros import store

    with store.open_store(x.root, write=True) as txn:
        for run, project in (("run-1", "prj-a"), ("run-2", "prj-a"), ("run-3", "prj-b"), ("run-4", ""), ("run-5", "")):
            txn.put_custody(run, {"run_id": run, "project_id": project, "task_id": "t"}, state="closed")
    statements = _traced(monkeypatch)
    found = {pid: sorted(current.runs(x.root, "project_id=?", (pid,))) for pid in ("prj-a", "", "prj-none")}
    snapshot = sorted(current.registration_snapshot(x.root, "prj-a", {"daemon_store_id": STORE})[0])
    custody.emit(x.root, custody.PROJECT_RETIRED, {"run_id": "run-1", "task_id": "t", "project_id": "prj-a"})
    traced = list(statements)
    assert found == {"prj-a": ["run-1", "run-2"], "": ["run-4", "run-5"], "prj-none": []}
    assert snapshot == ["run-1", "run-2"]
    with store.open_store(x.root, write=False) as txn:
        assert {pid: sorted(txn.custody_raw_rows("project_id=?", (pid,))) for pid in found} == found
    plans = _plans(x.root, traced)
    project_reads = [(sql, plan) for sql, plan in plans if "project_id<>'' AND project_id='prj-a'" in sql]
    assert len(project_reads) == 3, plans  # the runs read, the snapshot's, the reducer's
    assert all(any("USING INDEX custody_project" in step for step in plan) for _sql, plan in project_reads)
    assert [sql for sql, _plan in _scans(plans)] == [sql for sql, _plan in plans if "project_id=''" in sql]


# -- both cleaners: one short hold, both marks in one write, the archive outside it ------------------------------------


def _walked(env):
    """X, an old registration of ``<tmp>/state/review_checkouts/q`` that its own settled run created, as the historical
    walk meets it (no owed duty); ``(q, one attempt of the walk)``."""
    from types import SimpleNamespace

    from ouroboros import historical_retirement, store

    q = env.root / "state" / "review_checkouts" / "q"
    q.mkdir(parents=True)
    env.engine.projects[str(q)] = X
    _finish(env.root, "t-a", "t-b")
    own = custody.RunCustody(run_id="run-q", task_id="t-a", project_id=X, daemon_store_id=STORE,
                            project_resolution={**binding(root=str(q)), "registration_created": True}, settled=True)
    with store.open_store(env.root, write=True) as txn:
        txn.put_custody(own.run_id, vars(own), state="closed")
    run = SimpleNamespace(root=env.root, census=lambda: {"t-c"}, live=lambda _task: False)
    return q, lambda: historical_retirement._attempt(run, historical_retirement._copy({}), env.engine,
                                                     policy.engine_facts(env.engine), {"id": X, "root": str(q)})


def _registration_walk(env, record=None):
    """The historical job's outside entry, with its thread walk already complete."""
    from types import SimpleNamespace

    from ouroboros import historical_retirement as history, review_thread_retention as threads

    record = {"threads_done_at": "done", **(record or {})}
    holds = []
    run = SimpleNamespace(root=env.root, census=lambda: {"t-c"}, live=lambda _task: False, stop=lambda: False,
                          stopped=False, engine=lambda: env.engine, usable=lambda: False, hold=holds.append,
                          task=lambda *_a, **_k: threads.WAIT, report={"errors": [], "observed": [], "holds": {}})
    changed = history.walk(run, {threads.JOB_FIELD: {"activated_at": "yes"}, history.WALK: record})
    assert not run.report["errors"], run.report
    return changed.get(history.WALK, record)


def _cold_read(monkeypatch, invocation):
    """Park ``request_body`` for one invocation's referenced body: ``(opened, resume)`` events."""
    from threading import Event

    from ouroboros import delegate_pending

    original, opened, resume = delegate_pending.request_body, Event(), Event()

    def read(drive, row, **kw):
        if row.get("invocation_id") == invocation:
            opened.set()
            assert resume.wait(30), "the cold read's barrier was not released"
        return original(drive, row, **kw)

    monkeypatch.setattr(delegate_pending, "request_body", read)
    return opened, resume


@pytest.mark.parametrize("consumer", ["helper", "review_readonly", "review_writable"])
def test_independent_start_while_the_walk_reads_its_own_adopters_cold_request(w, monkeypatch, consumer):  # noqa: F811
    """The walk proves the roots its own runs name before it holds the route's lock: an adopter recorded before the
    registration receipt names its folder only in its referenced request, and while that read is slow an unrelated
    helper or review seat reaches its START; the root matches the creator's receipt and the registration goes."""
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from ouroboros import historical_retirement, store
    from ouroboros.observability import write_blob

    _bound_real_lock_wait(monkeypatch)
    monkeypatch.setenv("OUROBOROS_REVIEW_SESSION_ROUTE", "some-route=weak-model:low")
    engine = w.use(_SlowEngine(slow=False))
    q = w.root / "state" / "review_checkouts" / "q"
    q.mkdir(parents=True)
    (w.root / "Other").mkdir()
    engine.projects[str(q)] = X
    _finish(w.root, "t-a", "t-b")
    ref = write_blob(w.root, {"scope": {"kind": "project", "root": str(q)}}, kind="json")
    own = custody.RunCustody(run_id="run-q", task_id="t-a", project_id=X, daemon_store_id=STORE,
                            project_resolution={**binding(root=str(q)), "registration_created": True}, settled=True)
    adopter = custody.RunCustody(run_id="run-adopt", task_id="t-b", project_id=X, daemon_store_id=STORE,
                                 invocation_id="adopt", settled=True, request_event={
                                     "invocation_id": "adopt", "project_id": X, "task_id": "t-b", "request_ref": ref})
    with store.open_store(w.root, write=True) as txn:
        for row in (own, adopter):
            txn.put_custody(row.run_id, vars(row), state="closed")
    opened, resume = _cold_read(monkeypatch, "adopt")
    run = SimpleNamespace(root=w.root, census=lambda: {"t-c"}, live=lambda _task: False)
    with ThreadPoolExecutor(max_workers=1) as pool:
        retire = pool.submit(historical_retirement._attempt, run, historical_retirement._copy({}), engine,
                             policy.engine_facts(engine), {"id": X, "root": str(q)})
        try:
            assert opened.wait(10), "the walk skipped its adopter's referenced request"
            dispatched, outcome = _start_independent_r(w, consumer, "cold-own")
            assert dispatched and len(engine.run_posts) == 1 and not retire.done(), outcome
        finally:
            resume.set()
        assert retire.result(timeout=30)[0] == "removed"
    assert engine.deletes == [X] and q.is_dir()


@pytest.mark.parametrize("path", ["discovery", "deferred", "saved"])
def test_the_outside_walk_reads_candidate_bodies_once_in_persist(w, monkeypatch, path):  # noqa: F811
    """The actual walk has no wide read of run bodies before the bounded observation. Under rollback journaling a
    writer in another folder gets its START between those reads, not while any read transaction is forced open."""
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, get_ident

    from ouroboros import store, store_capture
    from tests._store_journal_shared import use_journal

    use_journal(monkeypatch, "PERSIST")
    folder, _ = _walked(w)
    (w.root / "Other").mkdir()
    (w.root / "Other" / "input.txt").write_text("independent work", encoding="utf-8")
    direct = {"run-q", *(f"run-adopter-{n}" for n in range(64))}
    with store.open_store(w.root, write=True) as txn:
        for rid in sorted(direct - {"run-q"}):
            row = custody.RunCustody(run_id=rid, task_id="t-a", project_id=X, daemon_store_id=STORE, settled=True)
            txn.put_custody(rid, vars(row), state="closed")
        unrelated = custody.RunCustody(run_id="run-unlisted", task_id="t-b", project_id="unlisted", settled=True,
                                       request_event={"registration_workspace": ""})
        txn.put_custody(unrelated.run_id, vars(unrelated), state="closed")
    assert not store.wal_file(store.store_path(w.root))
    record = {"registrations": {"candidates": 0, "removed": 0, "absent": 0, "kept": {}, "held": {}}}
    if path == "deferred":
        record.update(done_at="done", deferred={X: []}, deferred_roots={X: str(folder)})
    if path == "saved":
        facts = policy.engine_facts(w.engine)
        with hold.workspace_lock(w.root, facts):
            assert policy.mark_release(w.root, w.engine, X, facts, registration_root=str(folder),
                                       lane="historical")[0] is None
        record.update(done_at="done", pending={"project_id": X, "root": str(folder), "store_id": STORE, "shared": True})

    batches, captures, thread = [], [], []
    opened, resume = Event(), Event()
    real_raw, real_capture, real_decode = store.Txn.custody_raw_rows, store_capture.capture, current._decode

    def capture(conn, sql, params=(), columns=()):
        result = real_capture(conn, sql, params, columns)
        if thread and thread[0] == get_ident() and tuple(columns) == ("run_id", "facts") and "FROM custody_runs" in sql:
            captures.append(result)
        return result

    def raw_rows(txn, where="", params=()):
        rows = real_raw(txn, where, params)
        if thread and thread[0] == get_ident():
            batches.append(set(rows))
        return rows

    def decoded(row):
        if thread and thread[0] == get_ident() and row.get("run_id") in direct and not opened.is_set():
            opened.set()  # the real observation decodes outside the read
            assert resume.wait(15), "the start's barrier was not released"
        return real_decode(row)

    def retire():
        thread.append(get_ident())
        return _registration_walk(w, record)

    monkeypatch.setattr(store_capture, "capture", capture)
    monkeypatch.setattr(store.Txn, "custody_raw_rows", raw_rows)
    monkeypatch.setattr(current, "_decode", decoded)
    with ThreadPoolExecutor(max_workers=1) as pool:
        retiring = pool.submit(retire)
        try:
            assert opened.wait(10), retiring.result(timeout=5)
            dispatched, outcome = _start_independent_r(w, "helper", path)
            [claim] = _rows(w.root, custody.START_REQUESTED, "t-c")
            assert dispatched and w.engine.run_posts == [claim["invocation_id"]] and not retiring.done(), outcome
        finally:
            resume.set()
        result = retiring.result(timeout=15)
    assert not result.get("pending") and w.engine.deletes == [X] and folder.is_dir()
    batches.extend({rid for rid, _ in rows.tuples()} for rows in captures)
    counts = Counter(rid for batch in batches for rid in batch & direct)
    print(f"{path}: body reads {[len(batch) for batch in batches]}, direct fetched {sum(counts.values())}, B sent once")
    assert counts == dict.fromkeys(direct, 1) and max(map(len, batches)) <= 64


@pytest.mark.parametrize("cleaner", ["historical", "ordinary"])
def test_only_a_busy_final_workspace_lock_defers_to_a_later_pass(w, monkeypatch, cleaner):  # noqa: F811
    """Two attempts find the actual route lock taken at the final nonwaiting acquisition; neither forfeits the
    historical project or records a failed removal. After the lock is available the same registration goes once."""
    folder, _ = _walked(w)
    artifact = folder / "work.txt"
    artifact.write_bytes(b"saved work")
    if cleaner == "ordinary":
        assert policy.owe_registration(w.root, X, binding(root=str(folder)), task_id="t-a")
    record = {}
    real, attempts = hold.workspace_lock, []

    @contextmanager
    def contended(drive, facts, *, timeout_sec=None):
        if timeout_sec == 0 and len(attempts) < 2:
            attempts.append(True)
            with real(drive, facts), real(drive, facts, timeout_sec=0):
                pytest.fail("the already-held route lock was taken a second time")
        with real(drive, facts, timeout_sec=timeout_sec) as taken:
            yield taken

    monkeypatch.setattr(hold, "workspace_lock", contended)
    for _ in range(2):
        if cleaner == "historical":
            record = _registration_walk(w, record)
        else:
            _sweep(w)
        assert not w.engine.deletes
    assert len(attempts) == 2
    for _ in range(2):
        if cleaner == "historical":
            record = _registration_walk(w, record)
        else:
            _sweep(w)
    assert (w.engine.deletes, _rows(w.root, custody.PROJECT_RETIRE_FAILED)) == ([X], [])
    assert artifact.read_bytes() == b"saved work"


@pytest.mark.parametrize("cleaner", ["historical", "ordinary"])
def test_bound_release_rolls_back_both_marks_and_the_intent_on_store_busy(w, monkeypatch, cleaner):  # noqa: F811
    """If SQLite refuses the second event, the first event and historical checkpoint were not committed either.
    Nothing went to the engine; a later pass is a first release, not reconciliation of an invented unanswered POST."""
    import sqlite3

    from ouroboros import historical_retirement as history, maintenance_jobs, store
    from ouroboros.maintenance_retirement import JOB

    folder, _ = _walked(w)
    artifact = folder / "kept.txt"
    artifact.write_bytes(b"retained bytes")
    if cleaner == "ordinary":
        assert policy.owe_registration(w.root, X, binding(root=str(folder)), task_id="t-a")
    real, failed = store.Txn.outbox_put, []

    def put(txn, event):
        real(txn, event)
        if event.get("type") == current.REMOVAL_EVENT and event.get("project_id") == hold.FOLDER + str(folder) \
                and event.get("removal_lane") == X and not failed:
            failed.append(event["event_id"])
            raise sqlite3.OperationalError("database is locked during the second removal event")

    monkeypatch.setattr(store.Txn, "outbox_put", put)
    if cleaner == "historical":
        record = _registration_walk(w)
        assert record.get("workspace_waits") == {X: "registration_store_busy"} and not record.get("pending")
    else:
        _sweep(w)
        assert not _rows(w.root, custody.PROJECT_RETIRE_FAILED) and _owed(w.root) == [X]
    facts = policy.engine_facts(w.engine)
    assert failed and not w.engine.deletes
    assert not current.removal_status(w.root, X, facts)[0] and not hold.folder_release(w.root, str(folder), facts)
    assert not (maintenance_jobs.job(w.root, JOB) or {}).get(history.WALK, {}).get("pending")
    assert not _rows(w.root, current.REMOVAL_EVENT)
    with store.open_store(w.root, write=False) as txn:
        assert not any(row.get("type") == current.REMOVAL_EVENT for row in txn.outbox_rows())
    for _ in range(2):
        if cleaner == "historical":
            record = _registration_walk(w, record)
        else:
            _sweep(w)
    assert w.engine.deletes == [X] and artifact.read_bytes() == b"retained bytes"
    marks = _rows(w.root, current.REMOVAL_EVENT)
    assert [(e["project_id"], e["removal_lane"]) for e in marks[:2]] == [(X, "custody" if cleaner == "ordinary" else cleaner),
                                                                       (hold.FOLDER + str(folder), X)]
    assert marks[1]["custody_ordinal"] == marks[0]["custody_ordinal"] + 1
    assert failed[0] not in {row["event_id"] for row in marks}
    assert not current.removal_status(w.root, X, facts)[0] and not hold.folder_release(w.root, str(folder), facts)


@pytest.mark.parametrize("cleaner", ["historical", "ordinary"])
def test_bound_release_archives_its_marks_without_holding_the_route(w, monkeypatch, cleaner):  # noqa: F811
    """Pause the release before appending its own first mark to the archive, not inside a SQLite transaction or
    the log's append lock. An independent helper claims and sends once while that archive write is still waiting."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, get_ident

    engine = w.use(_SlowEngine(slow=False))
    folder, _ = _walked(w)
    if cleaner == "ordinary":
        assert policy.owe_registration(w.root, X, binding(root=str(folder)), task_id="t-a")
    (w.root / "Other").mkdir()
    (w.root / "Other" / "input.txt").write_text("independent work", encoding="utf-8")
    _bound_real_lock_wait(monkeypatch)
    real, worker = current._append_durable, []
    reached, resume = Event(), Event()

    def append(path, event):
        if (worker and worker[0] == get_ident() and event.get("type") == current.REMOVAL_EVENT
                and event.get("project_id") == X and event.get("removal_lane") and not reached.is_set()):
            reached.set()
            assert resume.wait(15), "the archive barrier was not released"
        return real(path, event)

    def retire():
        worker.append(get_ident())
        if cleaner == "historical":
            _registration_walk(w)
        else:
            _sweep(w)

    monkeypatch.setattr(current, "_append_durable", append)
    with ThreadPoolExecutor(max_workers=1) as pool:
        retiring = pool.submit(retire)
        try:
            assert reached.wait(10), retiring.result(timeout=5)
            dispatched, outcome = _start_independent_r(w, "helper", "archive")
            assert dispatched and not retiring.done(), outcome
            [claim] = _rows(w.root, custody.START_REQUESTED, "t-c")
            assert engine.run_posts == [claim["invocation_id"]]
        finally:
            resume.set()
        retiring.result(timeout=15)
    assert engine.deletes == [X] and folder.is_dir()


@pytest.mark.parametrize("consumer", ["helper", "helper_writable", "review_readonly", "review_writable"])
def test_a_start_does_not_drain_a_parked_releases_archive_under_admission_locks(x, monkeypatch, consumer):
    """A has committed both removal marks and waits for the engine. While B tries to drain those same marks,
    a separate observer can take the real route lock and B's owner's launch lock. Neither archive writer is
    exempt from these checks. After the drain is let go, B submits once while A still waits for the engine."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, get_ident

    from ouroboros import owner_pause
    from tests._delegated_transport_shared import _select_transport_access

    _seed_start_workspace(x, consumer)
    _select_transport_access(monkeypatch, "workspace_write" if consumer == "helper_writable" else "readonly")
    monkeypatch.setenv("OUROBOROS_REVIEW_SESSION_ROUTE", "some-route=weak-model:low")
    _bound_real_lock_wait(monkeypatch)
    engine = x.use(_SlowEngine())
    engine.projects[x.root_x] = X
    engine_facts = policy.engine_facts(engine)
    seen = _see_start_workspace(monkeypatch, engine, consumer)
    appending, resume = Event(), Event()
    real_append = current._append_durable
    lock_faults, appenders, failed = [], set(), []

    def append(path, event):
        appenders.add(get_ident())
        first = not appending.is_set() and event.get("project_id") == X and event.get("removal_lane") == "custody"
        if first:
            appending.set()
            assert resume.wait(15), "the archive barrier was not released"
        # Both threads actually append (or replay) under this probe, including the retirement thread.
        try:
            with hold.workspace_lock(x.root, engine_facts, timeout_sec=0), owner_pause.launch_lock(x.root, "t-c", wait=False):
                pass
        except (OSError, owner_pause.OwnerPauseRefused) as exc:
            lock_faults.append((event["type"], str(exc)))
        if first:
            failed.append(event["event_id"])
            raise OSError("the fixture could not append A's mark")
        return real_append(path, event)

    monkeypatch.setattr(current, "_append_durable", append)
    with ThreadPoolExecutor(max_workers=2) as pool:
        retiring = pool.submit(_sweep, x, {"t-c"})
        try:
            assert engine.entered.wait(10), "A never reached its release POST"
            assert current.outbox_depth(x.root) == 2 and not appending.is_set()
            start = pool.submit(_start_independent_r, x, consumer, "archive-claim")
            assert appending.wait(10), "B never reached A's parked archive rows"
            with hold.workspace_lock(x.root, engine_facts, timeout_sec=0), owner_pause.launch_lock(x.root, "t-c", wait=False):
                assert hold.folder_release(x.root, x.root_x, engine_facts) == X
            resume.set()
            assert start.result(timeout=15)[0], start.result()
            assert not retiring.done(), "B had to submit before A's release answered"
        finally:
            resume.set()
            engine.release.set()
    retiring.result()
    assert len(appenders) == 2 and not lock_faults, (appenders, lock_faults)
    [claim] = _rows(x.root, custody.START_REQUESTED, "t-c")
    [started] = _rows(x.root, custody.STARTED, "t-c")
    assert engine.run_posts == [claim["invocation_id"]] == [started["invocation_id"]]
    assert bool(claim["registration_workspace"]) is consumer.endswith("_writable")
    assert seen == [(claim["invocation_id"], claim["registration_workspace"], _START_BYTES,
                     b"b.txt" if consumer == "review_writable" else b"")]
    marks = _rows(x.root, current.REMOVAL_EVENT)
    assert [(event["project_id"], event["removal_lane"]) for event in marks[:2]] == [(X, "custody"),
                                                                                 (hold.FOLDER + x.root_x, X)]
    assert failed == [marks[0]["event_id"]], "the drain recovered the same committed event"
    assert marks[0]["custody_ordinal"] + 1 == marks[1]["custody_ordinal"] < claim["custody_ordinal"] < started["custody_ordinal"]
    assert engine.deletes == [X] and current.outbox_depth(x.root) == 0
