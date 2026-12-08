"""A start of another project in a temporary registration's folder holds that registration's release, and only the
engine rules a folder out (``candidateMatch``). A stateful in-memory fixture engine stands for Claudexor
(``tests.test_delegate_shared_registration.Engine``). In the protocol tests its folder identity is an alias table set
by hand: it exercises the host's protocol, never proves that two spellings name one folder. The real-folder control
at the end lets the engine's domain decide from the folders themselves (two temporary directories, each reached
through other spellings); the host's own code never resolves a folder in either."""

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
KEY = current.owed_key(X, {"daemon_store_id": STORE})  # X's owed duty, where every use it meets is kept


def _own(env):
    """Project P's own folder: one native absolute address under the test's own root, the same in the fixture engine's
    catalog and in every request, which the claim resolves as a fresh root before comparing it on any system."""
    return str(env.root / "own")


@pytest.fixture
def x(w):  # noqa: F811
    """X names ``<tmp>/Repo`` in the catalog; the engine also answers ``<tmp>/repo`` for that folder, while
    ``<tmp>/Other`` is another folder. A file in X's folder stands for the work it holds."""
    w.root_x, w.alias, w.other = str(w.root / "Repo"), str(w.root / "repo"), str(w.root / "Other")
    (w.root / "Repo").mkdir()
    (w.root / "Repo" / "work.txt").write_text("kept", encoding="utf-8")
    w.engine.projects[w.root_x] = X
    w.engine.aliases = {w.alias: w.root_x}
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


def _sweep(env, live=()):
    custody.retire_settled_registrations(env.root, env.engine, live_task_ids=set(live))


def test_a_start_through_another_spelling_holds_the_registration_until_its_last_use(x):
    """P's start in X's folder, spelled otherwise, holds X from its preparation through a START whose answer never
    came to its live run; after its last use X is released exactly once, its folder's files untouched, and the
    host never sent a START of its own. The engine was asked about the folder exactly as the start names it."""
    with ExitStack() as preparing:
        _prepare(x, x.alias, "b", preparing)
        _sweep(x)
        assert x.engine.deletes == [] and _owed(x.root) == [X], "the preparation holds X before any START"
        body = _pending(x, "t-b", x.alias, "b")  # the START row takes the hold over before the preparation ends
    _sweep(x)
    assert x.engine.deletes == [] and _owed(x.root) == [X], "an unknown START holds X"
    [request] = _rows(x.root, custody.START_REQUESTED, "t-b")
    assert request["registration_workspace"] == x.alias, "recorded exactly as sent, never respelled"
    from ouroboros.delegate_pending import request_body

    assert request_body(x.root, request)["execution"] == body["execution"], "nothing of the check rides the START"
    record = custody.invocation_record(x.root, "b")
    from ouroboros.delegate_custody_reconcile import recovered_custody

    entry, shape = recovered_custody(x.root, x.engine, {**record, "invocation_id": "b"}, "run-b", daemon_store_id=STORE)
    assert custody.bind_started(x.root, entry, shape=shape, exclusive=True).durable
    _sweep(x)
    assert x.engine.deletes == [], "the live run holds X"
    _settle(x.root, "run-b", "t-b")
    _finish(x.root, "t-b")
    for _ in range(2):
        _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root) and x.engine.run_posts == []
    assert (x.root / "Repo" / "work.txt").read_text(encoding="utf-8") == "kept"
    assert set(x.engine.asked) == {(X, x.alias)}


def test_a_start_in_another_folder_holds_nothing(x):
    """P's start in another folder R (pending, its answer unknown) leaves X free. Its claim named X's duty without
    asking the engine (the duty keeps the use); the release asked and the engine said ``different``."""
    _pending(x, "t-b", x.other, "b")
    [request] = _rows(x.root, custody.START_REQUESTED, "t-b")
    assert request["registration_links"] == [KEY] and _uses(x) == [{"invocation_id": "b"}]
    _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root) and x.engine.asked == [(X, x.other)]


def test_two_preparations_of_one_start_each_hold_and_release_only_their_own_mark(x):
    """Two preparations of one logical start (a retry racing its original) each hold their own mark, on the folder and
    on the registration: the first one ending releases only its own, the other still holds X, and only when both are
    over does X go."""
    facts = policy.engine_facts(x.engine)

    def marks():
        with hold.workspace_lock(x.root, facts):
            return [folder for folder, _start in hold._prepared(x.root, facts)]

    with ExitStack() as first, ExitStack() as second:
        own = _prepare(x, x.alias, "b", first)
        assert _prepare(x, x.alias, "b", second) == own
        assert marks() == [x.alias, x.alias]
        first.close()
        assert marks() == [x.alias], "the other preparation keeps its own mark"
        from ouroboros.delegate_custody_usage import project_preparing, project_retirement_lock

        with project_retirement_lock(x.root, own, engine=facts), hold.workspace_lock(x.root, facts):
            assert project_preparing(x.root, own, facts), "its mark on its registration is its own too"
        _sweep(x)
        assert x.engine.deletes == [] and _owed(x.root) == [X], "the remaining preparation still holds X"
    assert marks() == []
    _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root)


@pytest.mark.parametrize("answer", ["unknown", "silent", "another_store", "lost"])
def test_an_answer_that_rules_nothing_out_keeps_the_registration(x, monkeypatch, answer):
    """Only ``different`` (or X absent) frees a folder. The engine's ``unknown``, no field from an engine that
    ignores ``candidate``, a 409 from another store and a read whose answer never came all keep X, even for a
    folder the engine would rule out; nothing is released and nothing is sent again."""
    _pending(x, "t-b", x.other, "b")
    real = x.engine.bound_registration

    def reading(project_id, store_id, root, *, release=False, candidate=""):
        if candidate and answer == "another_store":
            raise ClaudexorUnavailable("store_mismatch", "another base serves", status_code=409)
        if candidate and answer == "lost":
            raise ClaudexorUnavailable("daemon_unreachable", "the answer never came", status_code=0)
        reply = real(project_id, store_id, root, release=release, candidate=candidate)
        if candidate and answer == "unknown":
            reply["candidateMatch"] = "unknown"
        if candidate and answer == "silent":
            reply.pop("candidateMatch", None)
        return reply

    monkeypatch.setattr(x.engine, "bound_registration", reading)
    _sweep(x)
    assert x.engine.deletes == [] and _owed(x.root) == [X] and x.engine.run_posts == []


@pytest.mark.parametrize("effect", ["lost", "applied"])
def test_an_unanswered_release_holds_back_a_start_in_its_folder_until_answered(x, monkeypatch, effect):
    """X's release left and its answer was lost. A start in X's folder, however spelled, waits before anything is
    sent while the engine still has X; once X is absent the release can no longer land, and the folder serves.
    A start in another folder proceeds. The next pass sends the same bound release, under the same proofs."""
    real, plan = x.engine.release_registered, [effect]

    def release(project_id):
        step = plan.pop(0) if plan else "answer"
        if step == "lost":
            x.engine.deletes.append(project_id)
            raise TimeoutError("the answer was lost")
        state = real(project_id)
        if step == "applied":
            raise TimeoutError("the answer was lost after the effect")
        return state

    monkeypatch.setattr(x.engine, "release_registered", release)
    _sweep(x)
    facts = policy.engine_facts(x.engine)
    assert hold.folder_release(x.root, x.root_x, facts) == X, "the folder mark waits for the answer"
    posts = list(x.engine.posts)
    with ExitStack() as preparing:
        if effect == "lost":
            with pytest.raises(ClaudexorUnavailable) as refused:
                _prepare(x, x.alias, "b-1", preparing)
            assert refused.value.code == "registration_unconfirmed" and x.engine.posts == posts, "nothing was sent"
            assert refused.value.registration_claim_refused, "a refused preparation claims nothing, typed"
        else:
            _prepare(x, x.alias, "b-1", preparing)
    with ExitStack() as preparing:
        _prepare(x, x.other, "b-2", preparing)
    row = {"project_id": x.engine.projects[_own(x)], "invocation_id": "b-3",
           "request": {"scope": {"kind": "project", "root": _own(x)}, "execution": {"workspaceRoot": x.alias}}}
    with policy.registration_held(x.root, x.engine, row) as refusal:
        assert refusal.get("reason") == ("registration_unconfirmed" if effect == "lost" else None)
    _sweep(x)
    [retired] = _rows(x.root, custody.PROJECT_RETIRED)
    assert retired["removal_outcome"] == ("removed" if effect == "lost" else "gone_after_unknown")
    assert not hold.folder_release(x.root, x.root_x, facts) and not _owed(x.root) and x.engine.run_posts == []


@pytest.mark.parametrize("why", ["live_census", "continue_offer", "owner_keep"])
def test_a_settled_run_in_another_spelling_keeps_holding_while_it_may_go_on(x, why):
    """After settlement P's run in X's folder, spelled otherwise, still holds X while its task line may continue it
    (the task is in the live census, or the owner may Continue it) or the owner kept its task. It is found by a
    bounded read (the live census, or custody still holding its private copy's changes), and the engine relates its
    folder to X. The same run in another folder holds nothing."""
    from ouroboros.owner_continue import continuation_offer
    from ouroboros.task_results import load_task_result
    from tests._owner_continue_helpers import _interrupted

    live = {"t-b", "t-c"} if why == "live_census" else set()
    for folder, task, run_id in ((x.alias, "t-b", "run-b"), (x.other, "t-c", "run-c")):
        # In the census the closed run is found through its live task; otherwise custody still holds its copy.
        _bound(x, task, folder, f"inv-{task}", run_id, **({} if live else {"snapshot_id": f"snap-{task}"}))
        _settle(x.root, run_id, task)
    if why == "continue_offer":
        _interrupted(x.root, "t-b")
        assert continuation_offer(load_task_result(x.root, "t-b"), "t-b")["eligible"]
    if why == "owner_keep":
        seed_result(x.root, "t-b", {"status": "completed", "root_task_id": "t-b", "owner_keep": {"scope": "task"}})
    _sweep(x, live)
    assert x.engine.deletes == [] and _owed(x.root) == [X]
    assert (X, x.alias) in x.engine.asked, "the engine, not the spelling, related the settled run's folder to X"
    _finish(x.root, "t-b", "t-c")
    for _ in range(2):
        _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root)


# -- a run that ended: found by the link its START or the registration's creation kept ------------------------------


def _ended(env, task, folder, run_id, end=_finish):
    """P's run in ``folder``: started, answered, settled; its task ended (``end``). Custody no longer holds the row
    (no private copy, no collection debt) and the task is in no live census: only the kept link can find it."""
    _bound(env, task, folder, f"inv-{task}", run_id)
    _settle(env.root, run_id, task)
    end(env.root, task)
    entry = current.run(env.root, run_id)
    assert entry.settled and not entry.snapshot_id and not current.collection_pending(entry)
    from ouroboros import store

    with store.open_store(env.root, write=False) as txn:
        assert txn.conn.execute("SELECT state FROM custody_runs WHERE run_id=?", (run_id,)).fetchone()[0] == "closed"


def _links(env, task):
    return [row["registration_links"] for row in _rows(env.root, custody.START_REQUESTED, task)]


def _holds(env, live=frozenset()):
    """X's release reading its folder's uses as it does: local reads under the route's lock, the engine asked after."""
    facts, answers = policy.engine_facts(env.engine), {}
    for _round in range(hold.ROUNDS + 1):
        with hold.workspace_lock(env.root, facts):
            uses = hold.folder_uses(env.root, X, env.root_x, facts, live_task_ids=set(live))
            if uses is None:
                return True, set()
            if not hold.unasked(uses, answers):
                return hold.judged(env.root, uses, answers, live_task_ids=set(live))
        hold.ask_folders(env.engine, X, env.root_x, facts, uses, answers, exhaustive=True)
    raise AssertionError("the uses never settled")


def _uses(env, key=KEY):
    """The uses X's duty keeps: those its creation met, then each linked START's own row (None: none, as after X)."""
    from ouroboros import store

    with store.open_store(env.root, write=False) as txn:
        return current.linked_uses(txn, key) or None


@pytest.mark.parametrize("hold_by", ["late_keep", "technical_continue"])
def test_an_ended_run_in_another_spelling_holds_through_its_tasks_keep_or_continue(x, hold_by):
    """P's run in X's folder spelled otherwise ended long ago: its START linked it to X (the engine did not rule the
    folder out), and the link finds it again. A Keep its task gets later, or a Continue its task line may still take
    after a technical break, holds X; once that hold ends X goes exactly once. The same ended run in another folder R
    was never linked and holds nothing, even when its own task is kept."""
    from ouroboros.owner_continue import continuation_offer
    from ouroboros.task_results import load_task_result
    from tests._owner_continue_helpers import _interrupted

    _ended(x, "t-b", x.alias, "run-b", end=_finish if hold_by == "late_keep" else _interrupted)
    _ended(x, "t-c", x.other, "run-c")
    assert _links(x, "t-b") == _links(x, "t-c") == [[KEY]], "each claim named the duty alive on its engine"
    assert _uses(x) == [{"invocation_id": "inv-t-b"}, {"invocation_id": "inv-t-c"}], "kept in X's own duty"
    seed_result(x.root, "t-c", {"status": "completed", "root_task_id": "t-c", "owner_keep": {"scope": "task"}})
    if hold_by == "late_keep":
        seed_result(x.root, "t-b", {"status": "completed", "root_task_id": "t-b", "owner_keep": {"scope": "task"}})
    else:  # a technical break: the owner may still Continue the line, the author's own stop would add no hold
        assert continuation_offer(load_task_result(x.root, "t-b"), "t-b")["eligible"]
    for _ in range(2):
        _sweep(x)
    assert x.engine.deletes == [] and _owed(x.root) == [X], f"{hold_by} holds X through the ended run"
    _finish(x.root, "t-b")  # the Keep withdrawn, or the line done: R's kept task still holds nothing
    for _ in range(2):
        _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root) and x.engine.run_posts == []
    assert (x.root / "Repo" / "work.txt").read_text(encoding="utf-8") == "kept"


def test_a_keep_landing_after_the_uses_are_read_still_holds_through_the_related_users_gate(x, monkeypatch):
    """An ended run in X's folder (spelled otherwise), its task neither kept nor able to go on when the release reads
    the folder's uses, is still a related user: its task's Keep gate is taken before the release, so a Keep that lands
    between that read and the release holds X. The same ended run in another folder is never gated."""
    _ended(x, "t-b", x.alias, "run-b")
    _ended(x, "t-c", x.other, "run-c")
    assert _holds(x) == (False, {"t-b"})
    read = hold.judged

    def keep_lands(*args, **kwargs):  # the uses' last read decided; the Keep lands before the gates are taken
        found = read(*args, **kwargs)
        seed_result(x.root, "t-b", {"status": "completed", "root_task_id": "t-b", "owner_keep": {"scope": "task"}})
        return found

    with monkeypatch.context() as late:
        late.setattr(hold, "judged", keep_lands)
        _sweep(x)
    assert x.engine.deletes == [] and _owed(x.root) == [X], "the related user's gate read the late Keep"
    _finish(x.root, "t-b")  # the Keep withdrawn: nothing else holds X
    _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root)


def test_a_registration_created_while_a_use_runs_keeps_that_use_in_its_duty(w):  # noqa: F811
    """P's run in a folder started before any temporary registration named it, so its START linked nothing. A start
    of another task then creates the temporary registration X of that folder: its owed duty keeps the live use the
    engine did not rule out, and after P's run ended a Keep on P's task still holds X until it is withdrawn."""
    root_x, alias = str(w.root / "Repo"), str(w.root / "repo")
    (w.root / "Repo").mkdir()
    w.engine.aliases = {alias: root_x}
    _bound(w, "t-b", alias, "inv-b", "run-b")
    assert _links(w, "t-b") == [[]], "no temporary registration was alive at its START"
    with ExitStack() as creating:
        project_id = policy.resolve_for_start(w.root, w.engine, root_x, "", "readonly", task_id="t-a",
                                              invocation_id="a", preparation=creating)[0]
    [owed] = current.owed_registrations(w.root)
    assert (owed["project_id"], owed["workspace_uses"]) == (project_id, [{"run_id": "run-b"}])
    _settle(w.root, "run-b", "t-b")
    seed_result(w.root, "t-b", {"status": "completed", "root_task_id": "t-b", "owner_keep": {"scope": "task"}})
    custody.retire_settled_registrations(w.root, w.engine, live_task_ids=set())
    assert w.engine.deletes == [] and _owed(w.root) == [project_id]
    _finish(w.root, "t-b")
    custody.retire_settled_registrations(w.root, w.engine, live_task_ids=set())
    assert w.engine.deletes == [project_id] and not _owed(w.root)


# -- one fence per side: what is observed is recorded before the lock goes; busy is never empty -------------------


@contextmanager
def _busy(*_args, **_kwargs):
    raise TimeoutError("the workspace lock is busy")
    yield  # pragma: no cover


def _unreadable(*_args, **_kwargs):
    raise OSError("the custody store cannot be read")


@pytest.mark.parametrize("broken", ["busy", "unreadable"])
def test_a_creation_that_cannot_observe_its_folder_s_uses_sends_nothing(w, monkeypatch, broken):  # noqa: F811
    """A start that may create a temporary registration observes the live uses before its request. Its fence busy, or
    its observation unreadable, it sends nothing that could create one: refused typed, no registration and no duty.
    A registration its lookup already found is adopted all the same; one created with the fence free, no use alive,
    goes as soon as nothing uses it."""
    root_x, root_y, root_z = str(w.root / "Repo"), str(w.root / "Other"), str(w.root / "Found")
    w.engine.projects[root_z] = "prj-found"
    with monkeypatch.context() as patch:
        patch.setattr(*((hold, "workspace_lock", _busy) if broken == "busy" else (hold, "_live_uses", _unreadable)))
        with ExitStack() as creating, pytest.raises(ClaudexorUnavailable) as refused:
            policy.resolve_for_start(w.root, w.engine, root_x, "", "readonly", task_id="t-a", invocation_id="a",
                                     preparation=creating)
        with ExitStack() as adopting:
            found = policy.resolve_for_start(w.root, w.engine, root_z, "", "readonly", task_id="t-b",
                                             invocation_id="b", preparation=adopting)
    assert refused.value.code == ("registration_busy" if broken == "busy" else "registration_unconfirmed")
    assert refused.value.registration_claim_refused is True, "typed before any request: a first start never ran"
    assert root_x not in w.engine.posts and root_x not in w.engine.projects and not _owed(w.root)
    assert found[:2] == ("prj-found", ""), "the registration the lookup found is adopted, never lost or owned"
    with ExitStack() as creating:
        free_id = policy.resolve_for_start(w.root, w.engine, root_y, "", "readonly", task_id="t-c",
                                           invocation_id="c", preparation=creating)[0]
    duties = {owed["project_id"]: owed.get("workspace_uses") for owed in current.owed_registrations(w.root)}
    assert duties == {free_id: None}, "observed before the request, under the hold that wrote the duty"
    custody.retire_settled_registrations(w.root, w.engine, live_task_ids=set())
    assert w.engine.deletes == [free_id] and not _owed(w.root)


def test_a_busy_fence_refuses_the_start_claim_and_records_nothing(x, monkeypatch):
    """A START claim whose fence is busy fails typed before its START_REQUESTED (nothing was sent: a first start
    definitely never ran): no row, no use added to X's duty, nothing sent and nothing retried."""
    monkeypatch.setattr(hold, "workspace_lock", _busy)
    with pytest.raises(ClaudexorUnavailable) as refused:
        _pending(x, "t-b", x.alias, "b")
    assert refused.value.code == "registration_busy" and refused.value.registration_claim_refused is True
    assert _rows(x.root, custody.START_REQUESTED, "t-b") == [] and _uses(x) is None and x.engine.run_posts == []


@pytest.mark.parametrize("replace", [True, False])
def test_a_restart_fold_rebuilds_the_uses_a_duty_keeps_and_they_end_with_it(x, replace):
    """The uses X's duty keeps come back exactly from the retained chain after a restart's fold, whole or merged,
    and still hold X through a late Keep; once X is released they are gone with its duty, and a fold names none."""
    _ended(x, "t-b", x.alias, "run-b")
    seed_result(x.root, "t-b", {"status": "completed", "root_task_id": "t-b", "owner_keep": {"scope": "task"}})
    kept = _uses(x)
    assert kept == [{"invocation_id": "inv-t-b"}]
    custody._CUSTODY.clear()
    current.rebuild(x.root, replace=replace)
    assert _uses(x) == kept
    _sweep(x)
    assert x.engine.deletes == [], "the rebuilt use holds X through the Keep"
    _finish(x.root, "t-b")
    _sweep(x)
    current.rebuild(x.root, replace=replace)
    assert x.engine.deletes == [X] and _uses(x) is None and not _owed(x.root)


def test_a_review_continuation_without_a_registration_of_its_own_is_kept_by_x(x):
    """A continued review starts in its already admitted folder with no registration of its own (its claim carries
    no gateway). Its claim still names X's duty under the fence, so its run, ended, holds X through a late Keep;
    nothing registers a folder for it."""
    posts = list(x.engine.posts)
    body = {"prompt": "continue", "scope": {"kind": "project", "root": "/fixture/review", "ephemeral": True},
            "execution": {"isolation": "live", "delegated": True, "workspaceRoot": x.alias}}
    assert custody.record_start_requested(x.root, gateway=None, run_id="", task_id="t-r", root_task_id="t-r",
        invocation_id="rev-1", idempotency_key="rev-1", project_id="", route="r", request=body)
    assert _links(x, "t-r") == [[KEY]] and _uses(x) == [{"invocation_id": "rev-1"}] and x.engine.posts == posts
    from ouroboros.delegate_custody_reconcile import recovered_custody

    record = custody.invocation_record(x.root, "rev-1")
    entry, shape = recovered_custody(x.root, x.engine, {**record, "invocation_id": "rev-1"}, "run-r", daemon_store_id=STORE)
    assert custody.bind_started(x.root, entry, shape=shape, exclusive=True).durable
    _settle(x.root, "run-r", "t-r")
    seed_result(x.root, "t-r", {"status": "completed", "root_task_id": "t-r", "owner_keep": {"scope": "task"}})
    _sweep(x)
    assert x.engine.deletes == []
    _finish(x.root, "t-r")
    _sweep(x)
    assert x.engine.deletes == [X] and x.engine.posts == posts


# -- the real-folder control -------------------------------------------------------------------------------------


class _FolderEngine(Engine):
    """The engine's domain decided by the folders themselves: a spelling names the directory ``os.stat`` reaches
    through it (device, inode), so another spelling of one folder is that folder and two folders stay two."""

    def folder(self, path):
        try:
            found = os.stat(path)
        except OSError:
            return path
        return found.st_dev, found.st_ino


@pytest.mark.parametrize("spelling", ["symlink", "parent_step"])
def test_two_real_folders_are_told_apart_by_the_engine_not_by_the_spelling(w, spelling):  # noqa: F811
    """Two temporary directories: A, the folder X names, and B. Each is also reached through another spelling, a
    directory symlink or a ``..`` step through the other folder. The engine's domain compares what each spelling
    reaches; nothing names the answer in advance. P's ended run through A's other spelling holds X by its task's
    late Keep until it is withdrawn; the run through B's holds nothing though its task is kept too.

    OS boundaries: a directory symlink needs symlink rights (Windows without them: that case is skipped); the
    ``..`` spelling needs none. Device and inode identify a directory on POSIX filesystems and NTFS; a FAT or network
    volume may not give stable inodes. Case aliases exist only on case-insensitive volumes and are not used here."""
    base = w.root / "neutral"
    a, b = base / "A", base / "B"
    for folder in (a, b):
        folder.mkdir(parents=True)
    (a / "work.txt").write_text("kept", encoding="utf-8")
    if spelling == "symlink":
        try:
            (base / "qa").symlink_to(a, target_is_directory=True)
            (base / "rb").symlink_to(b, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"no directory symlink here: {exc}")
        q, r = str(base / "qa"), str(base / "rb")
    else:
        q, r = str(b / ".." / "A"), str(a / ".." / "B")
    assert q != str(a) and r != str(b), "neither run names its folder the way the catalog does"
    engine = w.use(_FolderEngine())
    engine.projects[str(a)] = X
    assert policy.owe_registration(w.root, X, binding(root=str(a)), task_id="t-a")
    _ended(w, "t-b", q, "run-b")
    _ended(w, "t-c", r, "run-c")
    assert _links(w, "t-b") == _links(w, "t-c") == [[KEY]], "the engine, at the release, tells the two apart"
    for task in ("t-b", "t-c"):
        seed_result(w.root, task, {"status": "completed", "root_task_id": task, "owner_keep": {"scope": "task"}})
    custody.retire_settled_registrations(w.root, engine, live_task_ids=set())
    assert engine.deletes == [] and _owed(w.root) == [X]
    _finish(w.root, "t-b")
    custody.retire_settled_registrations(w.root, engine, live_task_ids=set())
    assert engine.deletes == [X] and (a / "work.txt").read_text(encoding="utf-8") == "kept"
    assert {(X, q), (X, r)} <= set(engine.asked), "each run's folder exactly as sent"


# -- #4365 regression: independent helper/review starts must advance while Q is slowly serviced ----------------------


class _SlowEngine(Engine):
    """Fixture engine whose Q folder-check or release waits on a barrier while recording call order."""

    def __init__(self, phase):
        import threading
        super().__init__()
        self.phase, self.events, self.state = phase, [], "succeeded"
        self.entered, self.release = threading.Event(), threading.Event()

    def _pause(self, phase, project_id):
        if self.phase == phase and project_id == X:
            self.phase = ""
            self.events.append(("barrier_enter", phase, project_id))
            self.entered.set()
            assert self.release.wait(30), f"{phase} barrier on {project_id} was never released"
            self.events.append(("barrier_exit", phase, project_id))

    def agent_capabilities(self):
        return {"harnesses": [{"id": "some-route", "enabled": True, "status": "ok",
                               "accessProfilesSupported": ["readonly", "workspace_write"]}]}

    def bound_registration(self, project_id, store_id, root, *, release=False, candidate=""):
        if candidate:
            self._pause("workspace_holds", project_id)
        return super().bound_registration(project_id, store_id, root, release=release, candidate=candidate)

    def release_registered(self, project_id):
        self._pause("release", project_id)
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


@pytest.mark.parametrize("consumer", ["helper_writable", "review_writable"])
@pytest.mark.parametrize("fate", ["unsent", "started", "lost_reply"])
def test_preparation_note_cleanup_does_not_change_start_outcome(x, monkeypatch, caplog, consumer, fate):
    import errno

    from ouroboros import review_execution
    from ouroboros.tools import delegate
    from tests._delegated_transport_shared import _select_transport_access
    from tests._workspace_git import git_repository

    git_repository(x.root / "Other")
    engine = x.use(_SlowEngine(""))
    _select_transport_access(monkeypatch, "workspace_write")
    monkeypatch.setenv("OUROBOROS_REVIEW_SESSION_ROUTE", "some-route=weak-model:low")
    bucket = hold._bucket(x.root, policy.engine_facts(engine))
    real_unlink, refused_notes = Path.unlink, set()

    def unlink(note, *args, **kw):
        if note.parent == bucket and note.suffix == ".folder" and note.exists():
            refused_notes.add(note)
            raise PermissionError(errno.EACCES, "fixture note cannot be removed", str(note))
        return real_unlink(note, *args, **kw)

    def refuse_preparation(*_args, **_kw):
        assert len(list(bucket.glob("*.folder"))) == 1, "the refusal must follow preparation"
        raise ClaudexorUnavailable("daemon_recovery_only", "fixture original pre-claim refusal", status_code=503)

    retry_state = {}
    with monkeypatch.context() as fault:
        fault.setattr(Path, "unlink", unlink)
        if fate == "unsent":
            if consumer == "helper_writable":
                fault.setattr(delegate, "attach_selected_documents", refuse_preparation)
            else:
                fault.setattr(review_execution, "prepare_review_session_request", refuse_preparation)
        elif fate == "lost_reply":
            engine.start_error = ClaudexorUnavailable("daemon_unreachable", "fixture START reply lost", status_code=0)
        started, outcome = _start_independent_r(x, consumer, "note-cleanup", retry_state=retry_state)

    assert len(refused_notes) == 1, outcome
    [note] = refused_notes
    assert note.is_file() and "workspace preparation note" in caplog.text
    assert not note.with_suffix(".lock").exists(), "a leftover note does not keep the lock alive"
    with hold.workspace_lock(x.root, policy.engine_facts(engine)):
        assert hold._prepared(x.root, policy.engine_facts(engine)) == []
    assert not note.exists(), "the next ordinary workspace-hold scan reaps the orphan note"

    requests = _rows(x.root, custody.START_REQUESTED, "t-c")
    failed = _rows(x.root, custody.START_FAILED, "t-c")
    if fate == "unsent":
        assert not started and outcome["reason"] == "daemon_recovery_only"
        assert not requests and not engine.run_posts and not retry_state
        flag = "delegated_start_unrequested" if consumer == "review_writable" else "definitely_unrun"
        assert outcome[flag] is True
        assert len(failed) == 1 and failed[0]["reason"] == "daemon_recovery_only" and failed[0]["definite"] is True
    else:
        [request] = requests
        token = request["invocation_id"]
        assert engine.run_posts == [token], "including the next hold scan: no replay"
        if fate == "started":
            assert started and current.run(x.root, outcome["run_id"]).invocation_id == token
            assert not failed and not retry_state
        else:
            assert not started and outcome["reason"] == "daemon_unreachable"
            assert (outcome if consumer == "helper_writable" else retry_state)["pending_invocation_id"] == token
            if consumer == "review_writable":
                assert outcome["delegated_start_attempted"] and not outcome["delegated_start_unrequested"]
            else:
                assert not outcome.get("definitely_unrun")
            assert custody.invocation_record(x.root, token)["state"] == "pending"
            assert len(failed) == 1 and failed[0]["reason"] == "daemon_unreachable" and failed[0]["definite"] is False
            assert engine.started == [], "the fixture knows of no handle; the host still cannot prove non-admission"


@pytest.mark.parametrize("phase", ["workspace_holds", "release"])
@pytest.mark.parametrize("consumer", ["helper", "review_readonly", "review_writable"])
def test_independent_start_and_review_advance_while_q_retires_slowly(x, monkeypatch, phase, consumer):
    """#4365 regression (RED before repair): while independent registration Q waits on the engine's word about a use's
    folder (phase ``workspace_holds``) or on its ``release``, an unrelated helper start or review seat for R must
    advance to ``start_run`` before Q's barrier exits, while Q's exact record retires once with its files untouched."""
    from concurrent.futures import ThreadPoolExecutor
    (x.root / "Other").mkdir()
    monkeypatch.setenv("OUROBOROS_REVIEW_SESSION_ROUTE", "some-route=weak-model:low")
    _bound_real_lock_wait(monkeypatch)
    engine = x.use(_SlowEngine(phase))
    engine.projects[x.root_x], engine.aliases = X, {x.alias: x.root_x}
    if phase == "workspace_holds":
        _pending(x, "t-b", str(x.root / "P"), "p")
    with ThreadPoolExecutor(max_workers=1) as pool:
        sweep = pool.submit(_sweep, x, {"t-c"})
        try:
            assert engine.entered.wait(30), f"Q never reached {phase} barrier"
            dispatched, outcome = _start_independent_r(x, consumer, "1")
            during_q = (list(engine.lookups), list(engine.posts), list(engine.run_posts))
        finally:
            engine.release.set()
        sweep.result(timeout=30)
    assert engine.deletes == [X] and X not in _owed(x.root) and x.root_x not in engine.projects
    assert (x.root / "Repo" / "work.txt").read_text(encoding="utf-8") == "kept"
    if phase == "workspace_holds":
        assert (X, str(x.root / "P")) in engine.asked
    [retired_q] = [r for r in _rows(x.root, custody.PROJECT_RETIRED) if r.get("project_id") == X]
    assert retired_q["daemon_store_id"] == STORE and retired_q["removal_outcome"] == "removed"
    if not dispatched:
        assert not during_q[2]
        second_ok, second_outcome = _start_independent_r(x, consumer, "2")
        assert second_ok, f"subsequent pass for {consumer} failed after Q retired: {second_outcome}"
    assert len(engine.run_posts) == 1 and len(engine.started) == 1 and engine.deletes == [X]
    assert dispatched and len(during_q[2]) == 1, (
        f"#4365 RED: {consumer} for independent R blocked while Q waited in {phase!r}; outcome={outcome}; "
        f"during_q(lookups,reg_posts,run_posts)={during_q}; events={engine.events}"
    )
    assert (engine.events.index(("barrier_enter", phase, X))
            < engine.events.index(("start_run", engine.run_posts[0]))
            < engine.events.index(("barrier_exit", phase, X)))


# -- #4365: no engine call under the route's workspace lock; what arrives while the engine is asked ------------------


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
    def lock(drive, engine_facts):
        with real_lock(drive, engine_facts):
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


def test_no_engine_call_runs_under_the_routes_workspace_lock_on_release_preparation_and_claim(x, monkeypatch):
    """The structural probe: a claim, a preparation beside a live release and one beside an unanswered one, X's
    release asking about every use and sending, a lost answer repeated; every engine call happens with the route's
    workspace lock let go. Only a creating request runs under it, and the probe sees that one."""
    calls = _probe(monkeypatch, x.engine)
    real, plan = x.engine.release_registered, ["lost"]

    def release(project_id):
        if plan and plan.pop(0) == "lost":
            x.engine.deletes.append(project_id)
            raise TimeoutError("the answer was lost")
        return real(project_id)

    monkeypatch.setattr(x.engine, "release_registered", release)
    _pending(x, "t-c", x.other, "c")  # a claim under the fence
    with ExitStack() as preparing:
        _prepare(x, x.alias, "b", preparing)  # a preparation in X's folder
        _sweep(x)
        assert x.engine.deletes == [], "the preparation holds X"
    _sweep(x)  # asks, marks, sends: the answer is lost
    facts = policy.engine_facts(x.engine)
    assert hold.folder_release(x.root, x.root_x, facts) == X
    with ExitStack() as preparing, pytest.raises(ClaudexorUnavailable) as refused:
        _prepare(x, x.alias, "b-2", preparing)  # beside the unanswered release: asked outside, then refused
    assert refused.value.code == "registration_unconfirmed"
    _sweep(x)  # the same release once more, answered
    assert x.engine.deletes == [X, X] and not _owed(x.root) and x.engine.run_posts == []
    with ExitStack() as creating:  # a temporary registration's creation: the one request the lock may cover
        policy.resolve_for_start(x.root, x.engine, str(x.root / "Fresh"), "", "readonly", task_id="t-a",
                                 invocation_id="a", preparation=creating)
    assert [call for call in calls if call[1] not in ("creation", "outside") or call[0] == "lock_wait"] == []
    assert any(holder == "creation" for _name, holder in calls), "the probe sees what runs under the lock"
    assert ("root_lock", "outside") in calls, "a process's first creating start took its scope root's lock first"
    assert {(X, x.alias), (X, x.other)} <= set(x.engine.asked)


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
    """The same probe over the historical walk: its uses read and its marks set under short holds, its questions,
    the binding's read and its bound release outside them."""
    from tests.test_historical_retirement import _outcomes

    r = registrations
    folder = r.minted("c1")
    r.engine.projects["p-1"] = folder
    r.custody("run-a", "p-1")
    calls = _probe(monkeypatch, r.engine)
    outcomes = _outcomes(r.run())
    assert outcomes["p-1"]["outcome"] == "removed" and r.engine.deleted == ["p-1"]
    assert calls == []


class _ParkedEngine(Engine):
    """Parks chosen engine calls at a barrier: ``park[(kind, key)]`` an event set on arrival, waits for its release."""

    def __init__(self):
        import threading
        super().__init__()
        self.parked, self.lock = {}, threading.Lock()

    def park(self, kind, key):
        import threading
        self.parked[(kind, key)] = (threading.Event(), threading.Event())
        return self.parked[(kind, key)]

    def _wait(self, kind, key):
        with self.lock:
            gate = self.parked.pop((kind, key), None)
        if gate:
            gate[0].set()
            assert gate[1].wait(30), f"{kind} {key} never released"

    def bound_registration(self, project_id, store_id, root, *, release=False, candidate=""):
        if candidate:
            self._wait("candidate", candidate)
        return super().bound_registration(project_id, store_id, root, release=release, candidate=candidate)

    def release_registered(self, project_id):
        self._wait("release", project_id)
        return super().release_registered(project_id)

    def agent_capabilities(self):
        return _SlowEngine.agent_capabilities(self)

    def get_run(self, run_id, *, timeout_sec=None):
        return {**super().get_run(run_id, timeout_sec=timeout_sec), "primaryOutput": {"text": "{}", "truncated": False}}


@pytest.mark.parametrize("consumer", ["helper", "review_readonly"])
def test_independent_start_while_the_walk_reads_a_cold_predecessor(w, monkeypatch, consumer):  # noqa: F811
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    from ouroboros import delegate_pending, historical_retirement, store
    from ouroboros.observability import write_blob

    _bound_real_lock_wait(monkeypatch)
    monkeypatch.setenv("OUROBOROS_REVIEW_SESSION_ROUTE", "some-route=weak-model:low")
    engine = w.use(_SlowEngine(""))
    q = w.root / "state" / "review_checkouts" / "q"
    q.mkdir(parents=True)
    (w.root / "Other").mkdir()
    engine.projects[str(q)] = X
    _finish(w.root, "t-a", "t-b")
    own = custody.RunCustody(run_id="run-q", task_id="t-a", project_id=X, daemon_store_id=STORE,
                            project_resolution={**binding(root=str(q)), "registration_created": True}, settled=True)
    ref = write_blob(w.root, {"execution": {"workspaceRoot": str(w.root / "old-unrelated")}}, kind="json")
    request = {"task_id": "t-b", "invocation_id": "prior", "project_id": "prj-prior", "daemon_store_id": STORE}
    with store.open_store(w.root, write=True) as txn:
        txn.put_custody(own.run_id, vars(own), state="closed")
    assert custody.emit(w.root, custody.START_REQUESTED, {**request, "request_ref": ref})
    assert custody.emit(w.root, custody.STARTED, {**request, "run_id": "run-prior"})
    _settle(w.root, "run-prior", "t-b")
    original, opened, resume = delegate_pending.request_body, Event(), Event()

    def read(drive, row, **kw):
        if row.get("invocation_id") == "prior":
            opened.set()
            assert resume.wait(30), "the cold read's barrier was not released"
        return original(drive, row, **kw)

    monkeypatch.setattr(delegate_pending, "request_body", read)
    run = SimpleNamespace(root=w.root, census=lambda: {"t-c"}, live=lambda _task: False)
    with ThreadPoolExecutor(max_workers=1) as pool:
        retire = pool.submit(historical_retirement._attempt, run, historical_retirement._copy({}), engine,
                             policy.engine_facts(engine), {"id": X, "root": str(q)}, [own])
        try:
            assert opened.wait(10), "the walk skipped the settled predecessor's referenced body"
            dispatched, outcome = _start_independent_r(w, consumer, "cold")
            assert dispatched and len(engine.run_posts) == 1 and not retire.done(), outcome
        finally:
            resume.set()
        assert retire.result(timeout=30)[0] == "removed"
    assert engine.deletes == [X] and q.is_dir()


def _parked(x):
    engine = x.use(_ParkedEngine())
    engine.projects[x.root_x], engine.aliases = X, {x.alias: x.root_x}
    return engine


def test_a_second_start_reaches_its_run_while_the_first_ones_question_is_unanswered(x, monkeypatch):
    """X's release is in flight (its answer not back). A first start in X's folder asks the engine about it, and that
    answer is slow; a second, independent start reaches ``start_run`` meanwhile. Then the first one waits for X's
    release to end and goes on once its mark is gone; X went once."""
    from concurrent.futures import ThreadPoolExecutor

    (x.root / "Other").mkdir()
    _bound_real_lock_wait(monkeypatch, limit=10)
    engine = _parked(x)
    posting, posted = engine.park("release", X)
    asked, answer = engine.park("candidate", x.alias)
    with ThreadPoolExecutor(max_workers=2) as pool:
        sweep = pool.submit(_sweep, x)
        try:
            assert posting.wait(30), "X's release never left"
            stack = ExitStack()
            first = pool.submit(_prepare, x, x.alias, "b", stack)
            assert asked.wait(30), "the first start never asked about its folder"
            dispatched, outcome = _start_independent_r(x, "helper", "1")
            assert dispatched and len(engine.run_posts) == 1, outcome
        finally:
            answer.set()
            posted.set()
        sweep.result(timeout=30)
        first.result(timeout=30)  # it went on once X's release was answered and its mark was gone
        stack.close()
    assert engine.deletes == [X] and len(_rows(x.root, custody.PROJECT_RETIRED)) == 1


@pytest.mark.parametrize("phase", ["question", "release"])
def test_a_start_on_the_releasing_registrations_own_root_never_runs_on_the_removed_id(x, monkeypatch, phase):
    """A start whose scope is X's own folder, with no execution folder of its own, while X's release asks the engine
    about a use (``question``) or while its bound release is in flight (``release``): it starts on a registration
    the engine still has (a fresh one, X having gone) or is refused typed before anything is sent; nothing of it ever
    names X, and X is released exactly once."""
    from concurrent.futures import ThreadPoolExecutor

    from ouroboros import delegate_custody_usage as usage

    engine = _parked(x)
    _pending(x, "t-c", x.other, "c")  # a use the release asks about
    parked = engine.park("candidate", x.other) if phase == "question" else engine.park("release", X)
    waiting, real = __import__("threading").Event(), usage.project_retirement_lock

    @contextmanager
    def observed(root, project_id, **kw):
        if project_id == X and parked[0].is_set():
            waiting.set()
        with real(root, project_id, **kw):
            yield

    monkeypatch.setattr(usage, "project_retirement_lock", observed)
    with ThreadPoolExecutor(max_workers=2) as pool:
        sweep = pool.submit(_sweep, x)
        try:
            assert parked[0].wait(30), f"X's release never reached its {phase}"
            stack = ExitStack()
            start = pool.submit(policy.resolve_for_start, x.root, engine, x.root_x, "", "readonly", task_id="t-b",
                                invocation_id="b", preparation=stack)
            assert waiting.wait(30), "the start waits for X's own lock"
            assert engine.run_posts == [] and _rows(x.root, custody.START_REQUESTED, "t-b") == []
        finally:
            parked[1].set()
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


@pytest.mark.parametrize("spelling", ["alias", "symlink", "parent_step"])
def test_x_s_folder_spelled_otherwise_holds_in_both_phases(w, monkeypatch, spelling):  # noqa: F811
    """X's folder reached through another spelling (an engine alias, a directory symlink, a ``..`` step). While X's
    release asks about another use, a preparation published in that spelling is read on the release's next hold and
    asked: X is held. While X's bound release is in flight, a preparation in that spelling waits for X's lock and,
    not getting it in time, is refused typed for that folder only; once answered, the folder serves."""
    from concurrent.futures import ThreadPoolExecutor

    _bound_real_lock_wait(monkeypatch)
    base = w.root / "neutral"
    a, b = base / "A", base / "B"
    for folder in (a, b):
        folder.mkdir(parents=True)
    if spelling == "symlink":
        try:
            (base / "qa").symlink_to(a, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"no directory symlink here: {exc}")
        q = str(base / "qa")
    else:
        q = str(base / "a-alias") if spelling == "alias" else str(b / ".." / "A")

    class Parked(_ParkedEngine, _FolderEngine):
        def folder(self, path):
            return _FolderEngine.folder(self, str(a) if path == str(base / "a-alias") else path)

    engine = w.use(Parked())
    engine.projects[str(a)] = X
    assert policy.owe_registration(w.root, X, binding(root=str(a)), task_id="t-a")
    env = type("Env", (), {"root": w.root, "engine": engine})()
    _pending(env, "t-c", str(b), "c")
    asked, answer = engine.park("candidate", str(b))
    with ThreadPoolExecutor(max_workers=1) as pool, ExitStack() as preparing:
        sweep = pool.submit(custody.retire_settled_registrations, w.root, engine, live_task_ids=set())
        try:
            assert asked.wait(30)
            policy.resolve_for_start(w.root, engine, str(w.root / "own"), q, "workspace_write", task_id="t-b",
                                     invocation_id="b", preparation=preparing)
        finally:
            answer.set()
        sweep.result(timeout=30)
        assert engine.deletes == [] and (X, q) in engine.asked, "the late preparation was read and asked: held"
    posting, posted = engine.park("release", X)
    with ThreadPoolExecutor(max_workers=1) as pool:
        sweep = pool.submit(custody.retire_settled_registrations, w.root, engine, live_task_ids=set())
        try:
            assert posting.wait(30)
            with ExitStack() as preparing, pytest.raises(ClaudexorUnavailable) as refused:
                policy.resolve_for_start(w.root, engine, str(w.root / "own"), q, "workspace_write", task_id="t-b",
                                         invocation_id="b-2", preparation=preparing)
            assert refused.value.code == "registration_busy" and refused.value.registration_claim_refused
            with ExitStack() as preparing:  # another folder is not held
                policy.resolve_for_start(w.root, engine, str(w.root / "own"), str(b), "workspace_write",
                                         task_id="t-c", invocation_id="c-2", preparation=preparing)
        finally:
            posted.set()
        sweep.result(timeout=30)
    assert engine.deletes == [X] and engine.run_posts == []
    with ExitStack() as preparing:
        policy.resolve_for_start(w.root, engine, str(w.root / "own"), q, "workspace_write", task_id="t-b",
                                 invocation_id="b-3", preparation=preparing)


@pytest.mark.parametrize("answer", ["unknown", "silent"])
def test_an_answer_that_rules_nothing_out_holds_a_preparation_beside_an_unanswered_release(x, monkeypatch, answer):
    """Beside a release whose answer was lost, a preparation whose folder the engine answers ``unknown`` (or with no
    field at all) is refused typed: nothing sent. The next pass repeats the same release, answered; then it serves."""
    real, plan = x.engine.release_registered, ["lost"]

    def release(project_id):
        if plan and plan.pop(0) == "lost":
            x.engine.deletes.append(project_id)
            raise TimeoutError("the answer was lost")
        return real(project_id)

    monkeypatch.setattr(x.engine, "release_registered", release)
    _sweep(x)
    bound = x.engine.bound_registration

    def reading(project_id, store_id, root, *, release=False, candidate=""):
        reply = bound(project_id, store_id, root, release=release, candidate=candidate)
        if candidate and answer == "unknown":
            reply["candidateMatch"] = "unknown"
        if candidate and answer == "silent":
            reply.pop("candidateMatch", None)
        return reply

    with monkeypatch.context() as patch:
        patch.setattr(x.engine, "bound_registration", reading)
        with ExitStack() as preparing, pytest.raises(ClaudexorUnavailable) as refused:
            _prepare(x, x.other, "b", preparing)
    assert refused.value.code == "registration_unconfirmed" and x.engine.run_posts == []
    assert hold.folder_release(x.root, x.root_x, policy.engine_facts(x.engine)) == X, "the marks stay"
    _sweep(x)
    assert x.engine.deletes == [X, X] and not _owed(x.root)
    with ExitStack() as preparing:
        _prepare(x, x.other, "b-2", preparing)


def test_a_release_that_dies_before_its_request_leaves_no_mark(x, monkeypatch):
    """A release that ends while the engine is being asked (its process gone) set nothing: no mark on X or its
    folder, nothing sent; the next pass decides afresh and X goes once."""
    _pending(x, "t-c", x.other, "c")
    bound = x.engine.bound_registration

    def dying(project_id, store_id, root, *, release=False, candidate=""):
        if candidate:
            raise SystemExit("the process died while the engine was asked")
        return bound(project_id, store_id, root, release=release, candidate=candidate)

    with monkeypatch.context() as patch:
        patch.setattr(x.engine, "bound_registration", dying)
        with pytest.raises(SystemExit):
            _sweep(x)
    facts = policy.engine_facts(x.engine)
    assert not hold.folder_release(x.root, x.root_x, facts) and not current.removal_status(x.root, X, facts)[0]
    assert x.engine.deletes == [] and hold.unanswered_releases(x.root, facts) == []
    _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root)


@pytest.mark.parametrize("late", ["same_row", "x_folder"])
def test_a_use_read_after_a_question_is_asked_again(x, monkeypatch, late):
    """While X's release asks about a pending START in R, another START arrives: in R too (``same_row``: the same
    folder string, another use) or in X's folder spelled otherwise. The release's next hold reads it and asks again,
    never letting the earlier answer free it: R is ruled out again and X goes; X's folder holds X."""
    engine = _parked(x)
    _pending(x, "t-c", x.other, "c")
    asked, answer = engine.park("candidate", x.other)

    def arrive():
        assert asked.wait(30)
        _pending(x, "t-b", x.other if late == "same_row" else x.alias, "b-late")
        answer.set()

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        arriving = pool.submit(arrive)
        _sweep(x)
        arriving.result(timeout=30)
    if late == "same_row":
        assert engine.asked.count((X, x.other)) == 2 and engine.deletes == [X]
    else:
        assert (X, x.alias) in engine.asked and engine.deletes == [] and _owed(x.root) == [X]


@pytest.mark.parametrize("pending_before,interrupted", [(False, False), (True, True)])
def test_a_use_through_q_s_alias_that_ends_while_the_walk_asks_still_holds_with_its_keep(
        registrations, monkeypatch, pending_before, interrupted):  # noqa: F811
    """While the historical walk's addressed read of Q's binding is outside the workspace lock, a run of another
    project through another spelling of Q's folder starts, ends at once and its task is kept. Q stays registered, and
    that task's Keep is what holds it."""
    from pathlib import Path

    from ouroboros import delegate_continuation, owner_keep, store
    from tests.test_historical_retirement import KEEP, _walked, document

    r = registrations
    folder = r.minted("c1")
    alias = str(r.root / "alias-c1")
    r.engine.projects["p-1"] = folder
    r.engine.aliases = {alias: folder}
    r.custody("run-a", "p-1")
    seed_result(r.root, "task-k", document("task-k", "completed"))
    artifact = Path(folder) / "retained.txt"
    artifact.write_text("saved", encoding="utf-8")
    real, window = r.engine.bound_registration, []
    request = {"project_id": "p-k", "task_id": "task-k", "invocation_id": "inv-k", "daemon_store_id": "store-1"}

    def request_start():
        assert custody.emit(r.root, custody.START_REQUESTED, {**request, "registration_workspace": alias,
                            "request": {"scope": {"root": alias}, "execution": {"workspaceRoot": alias}}})

    if pending_before:
        request_start()

    def bound(project_id, store_id, root, *, release=False, candidate=""):
        if project_id == "p-1" and not (release or candidate or window):
            window.append(project_id)  # outside the lock: the use starts, ends and is kept before the answer
            if not pending_before:
                request_start()
            assert custody.emit(r.root, custody.STARTED, {**request, "run_id": "run-k"})
            assert custody.emit(r.root, custody.SETTLED, {"run_id": "run-k", "task_id": "task-k", "route": "r"})
            owner_keep.set_owner_keep(r.root, "task-k", keep=True, source=KEEP)
            if interrupted:
                raise SystemExit("the pass ended before the binding answer")
        return real(project_id, store_id, root, release=release, candidate=candidate)

    monkeypatch.setattr(r.engine, "bound_registration", bound)
    if interrupted:
        with pytest.raises(SystemExit):
            r.run()
        with store.open_store(r.root, write=False) as txn:
            stamp = txn.get_row(hold.HISTORICAL_WINDOWS, "!p-1")
            assert set(txn.set_rows(hold.HISTORICAL_WINDOWS)) == {"!p-1"}
            assert txn.custody_row("run-k")["_invocation_started_ordinal"] >= stamp["after"][0]
    assert r.run()["holds"].get("owner_keep") == 1
    assert window and r.engine.deleted == [], "Q's folder may still serve the kept task's Continue"
    assert _walked(r.root)["deferred"] == {"p-1": []}
    with store.open_store(r.root, write=False) as txn:
        saved = txn.set_rows(hold.HISTORICAL_WINDOWS)
    assert set(saved) == {"!p-1", '"p-1"\nrun-k'} and saved['"p-1"\nrun-k'] == {"same": True}

    # A second, independently kept task can finish through a *different* alias while the walk is parked.
    alias_b = str(r.root / "alias-b")
    r.engine.aliases[alias_b] = folder
    seed_result(r.root, "task-b", document("task-b", "completed"))
    second = {**request, "project_id": "p-b", "task_id": "task-b", "invocation_id": "inv-b"}
    assert custody.emit(r.root, custody.START_REQUESTED, {**second, "registration_workspace": alias_b})
    assert custody.emit(r.root, custody.STARTED, {**second, "run_id": "run-b"})
    assert custody.emit(r.root, custody.SETTLED, {"run_id": "run-b", "task_id": "task-b", "route": "r"})
    owner_keep.set_owner_keep(r.root, "task-b", keep=True, source=KEEP)
    with store.open_store(r.root, write=False) as txn:
        assert txn.set_rows(hold.HISTORICAL_WINDOWS) == saved

    owner_keep.set_owner_keep(r.root, "task-k", keep=False, source=KEEP)
    assert r.run()["holds"].get("owner_keep") == 1
    assert not r.engine.deleted, "releasing A's Keep cannot release the registration while B still keeps it"
    owner_keep.set_owner_keep(r.root, "task-b", keep=False, source=KEEP)
    continued = [True]
    monkeypatch.setattr(delegate_continuation, "still_continuable",
                        lambda _drive, row, *_a, **_kw: row.run_id == "run-k" and continued[0])
    assert r.run()["holds"].get("run_unsettled") == 1
    assert r.engine.deleted == [] and _walked(r.root)["deferred"] == {"p-1": []}
    with store.open_store(r.root, write=False) as txn:
        assert txn.set_rows(hold.HISTORICAL_WINDOWS) == {**saved, '"p-1"\nrun-b': {"same": True}}, (
            "the cursor remains parked; only the walk's new confirmed comparison was saved")
    continued[0] = False
    r.run()
    r.run()
    assert r.engine.deleted == ["p-1"]
    assert artifact.read_text(encoding="utf-8") == "saved"
    assert _walked(r.root)["deferred"] == {}
    with store.open_store(r.root, write=False) as txn:
        assert txn.set_rows(hold.HISTORICAL_WINDOWS) == {}
        assert set(txn.custody_raw_rows("invocation_id=?", ("inv-k",))) == {"run-k"}


@pytest.mark.parametrize("fate", ["answered", "lost", "busy"])
def test_a_start_claim_beside_an_unconfirmed_release_waits_for_it_and_asks_again(x, monkeypatch, fate):
    """A START's claim in R while X's bound release is in flight, the engine's first word on R ``unknown``: the claim
    waits for X's own lock outside the workspace lock, then reads X's mark again. Answered, the mark is gone and the
    claim lands; the answer lost, the mark stays and the engine is asked once more (X is gone: ``absent``), and the
    claim lands; X's lock not had in time, ``registration_busy``: nothing recorded, nothing sent."""
    from concurrent.futures import ThreadPoolExecutor

    _bound_real_lock_wait(monkeypatch, limit=0.5 if fate == "busy" else 10)
    engine = _parked(x)
    posting, posted = engine.park("release", X)
    if fate == "lost":
        real_release = engine.release_registered

        def losing(project_id):
            real_release(project_id)
            raise TimeoutError("the answer was lost")

        monkeypatch.setattr(engine, "release_registered", losing)
    words, real_answer = ["unknown"], hold.candidate_answer

    def answer(gateway, project_id, store_id, root, folder):
        if folder == x.other and words:
            return words.pop(0)
        return real_answer(gateway, project_id, store_id, root, folder)

    monkeypatch.setattr(hold, "candidate_answer", answer)
    with ThreadPoolExecutor(max_workers=2) as pool:
        sweep = pool.submit(_sweep, x)
        try:
            assert posting.wait(30), "X's release never left"
            claim = pool.submit(_pending if fate != "busy" else _claim_refused, x, "t-b", x.other, "b")
            if fate == "busy":
                claim.result(timeout=30)
            else:
                for _ in range(100):  # it waits for X's lock while the release is unanswered
                    if not words:
                        break
                    __import__("time").sleep(0.01)
                assert not words and not claim.done(), "the claim waits for X's release"
        finally:
            posted.set()
        sweep.result(timeout=30)
        claim.result(timeout=30)
    rows = _rows(x.root, custody.START_REQUESTED, "t-b")
    assert len(rows) == (0 if fate == "busy" else 1) and engine.run_posts == []
    if fate == "lost":
        assert hold.folder_release(x.root, x.root_x, policy.engine_facts(engine)) == X, "the marks stay unanswered"
        assert (X, x.other) in engine.asked, "asked once more after the wait"


def _claim_refused(env, task, folder, invocation):
    with pytest.raises(ClaudexorUnavailable) as refused:
        _pending(env, task, folder, invocation)
    assert refused.value.code == "registration_busy" and refused.value.registration_claim_refused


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
                _prepare(x, x.other, "b", preparing)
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
        _prepare(x, x.other, "c", preparing)
    assert refusal.value.code == "registration_unconfirmed" and refusal.value.registration_claim_refused
    assert "kernel_refused" in str(refusal.value)
    dispatched, outcome = _start_independent_r(x, "helper", "1")
    assert not dispatched and outcome["reason"] == "registration_unconfirmed", outcome
    assert x.engine.run_posts == [] and _rows(x.root, custody.START_REQUESTED, "t-c") == []


# -- #4365: every custody read of a release's uses and of one project's runs is an index search ----------------------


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


def test_a_duty_s_many_uses_are_read_by_index_and_as_the_per_use_reads_found_them(x, monkeypatch):
    """The uses a duty met are addressed in one indexed read per column (``_named_rows``), never a scan of custody_runs
    per use: the partial index on ``invocation_id`` serves only a query that spells its predicate. The rows are the
    ones an equality read per id found: both ids of one run, a duplicate, another project's run, the releasing
    project's own run (left out), ids no row has, empty and missing ids (none)."""
    from ouroboros import store

    with store.open_store(x.root, write=True) as txn:
        for run, project, invocation in (("run-1", "prj-a", "inv-1"), ("run-2", "prj-b", "inv-2"),
                                         ("run-x", X, "inv-x"), ("run-0", "", "")):
            txn.put_custody(run, {"run_id": run, "project_id": project, "invocation_id": invocation, "task_id": "t"},
                            state="closed")
    named = [("run-1", "inv-1"), ("", "inv-2"), ("run-2", ""), ("run-1", None), ("run-x", "inv-x"),
             ("run-9", "inv-9"), ("", ""), (None, None)]

    def per_id(txn):  # the reads before #4365: one equality read per id
        rows = {}
        for run_id, invocation_id in named:
            for column, value in (("run_id", run_id), ("invocation_id", invocation_id)):
                if isinstance(value, str) and value:
                    rows.update(txn.custody_raw_rows(f"{column}=? AND project_id IS NOT ?", (value, X)))
        return rows

    statements = _traced(monkeypatch)
    with store.open_store(x.root, write=False) as txn:
        batched = hold._named_rows(txn, named, X)
    traced = list(statements)
    with store.open_store(x.root, write=False) as txn:
        assert batched == per_id(txn) and sorted(batched) == ["run-1", "run-2"]
        control = [step[-1] for step in txn.conn.execute("EXPLAIN QUERY PLAN " + next(
            sql for sql in statements if "invocation_id='inv-1'" in sql))]
    plans = _plans(x.root, traced)
    assert len(plans) == 2 and not _scans(plans), plans
    assert any("USING INDEX custody_invocation" in step for _sql, plan in plans for step in plan), plans
    assert any(step.startswith("SCAN custody_runs") for step in control), "the equality read scans: the control"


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


def test_a_start_goes_on_beside_releases_that_keep_arriving_while_each_is_ruled_out(x, monkeypatch):
    """A release pass marks its registrations one after another. A start that meets a new mark on each hold, every
    one ruled out for its folder (``different``), is never refused by their count: it publishes its preparation."""
    arrivals, real_releases, real_answer, asked = [], hold.unanswered_releases, hold.candidate_answer, []

    def releases(drive, engine):
        if len(arrivals) < hold.ROUNDS + 3:
            arrivals.append((str(x.root / f"Q{len(arrivals)}"), f"prj-q{len(arrivals)}", STORE))
            return [arrivals[-1]]
        return real_releases(drive, engine)

    def answer(gateway, project_id, store_id, root, folder):
        if project_id.startswith("prj-q"):
            asked.append(project_id)
            return "different"
        return real_answer(gateway, project_id, store_id, root, folder)

    monkeypatch.setattr(hold, "unanswered_releases", releases)
    monkeypatch.setattr(hold, "candidate_answer", answer)
    with ExitStack() as preparing:
        _prepare(x, x.other, "b", preparing)
    assert asked == [mark[1] for mark in arrivals] and len(arrivals) == hold.ROUNDS + 3


# -- the engine's word belongs to the use it was asked for; an older use's body is read off the route lock ---------


def test_an_answered_use_keeps_its_own_answer_when_its_spelling_is_asked_again(x):
    """Within one release a use read later through the same spelling is asked afresh, and its word never changes the
    answer an earlier use already has: the spelling was made to name another folder between the two questions."""
    facts, ended = policy.engine_facts(x.engine), custody.RunCustody(run_id="run-a", task_id="t-a", settled=True)
    first, answers, said = [("run:run-a", x.alias, ended)], {}, {}
    hold.ask_folders(x.engine, X, x.root_x, facts, first, answers, exhaustive=True, classifications=said)
    x.engine.aliases = {x.alias: x.other}
    later = [*first, ("run:run-c", x.alias, None)]
    hold.ask_folders(x.engine, X, x.root_x, facts, later, answers, exhaustive=True, classifications=said)
    assert answers == {("run:run-a", x.alias): False, ("run:run-c", x.alias): True}
    assert said == {("run:run-a", x.alias): "same", ("run:run-c", x.alias): "different"}
    assert x.engine.asked == [(X, x.alias), (X, x.alias)], "the later use was asked, never given the earlier word"


@pytest.mark.parametrize("replace", [True, False])
def test_a_run_the_engine_matched_keeps_holding_after_its_spelling_names_another_folder(x, replace):
    """P's ended run in X's folder, spelled otherwise and kept by its owner, holds X, and the engine's ``same`` for it
    is kept in X's duty at once. Then the spelling names another folder and a second run uses it: that run is asked
    afresh and holds nothing, while the first never loses its match across deferred passes and a restart's fold. Once
    its Keep is withdrawn X goes exactly once and its folder's files stay."""
    _ended(x, "t-b", x.alias, "run-b")
    seed_result(x.root, "t-b", {"status": "completed", "root_task_id": "t-b", "owner_keep": {"scope": "task"}})
    _sweep(x)
    assert x.engine.deletes == [] and x.engine.asked == [(X, x.alias)]
    assert {"run_id": "run-b", "same": True} in _uses(x), "the match is kept in X's duty before the release defers"
    x.engine.aliases = {x.alias: x.other}  # the same spelling now names another folder
    _ended(x, "t-c", x.alias, "run-c")
    custody._CUSTODY.clear()
    current.rebuild(x.root, replace=replace)  # a restart folds the chain: the match is a custody fact
    for _ in range(2):
        _sweep(x)
    assert x.engine.deletes == [] and _owed(x.root) == [X], "the matched, kept run still holds X"
    assert x.engine.asked[1:] == [(X, x.alias)] * 2, "only the new use is asked again, on each pass"
    _finish(x.root, "t-b")  # the Keep withdrawn: the second run, ruled out, holds nothing
    for _ in range(2):
        _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root) and _uses(x) is None
    assert (x.root / "Repo" / "work.txt").read_text(encoding="utf-8") == "kept"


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
def test_independent_start_while_a_release_reads_an_older_uses_cold_body(x, monkeypatch, consumer):
    """X's duty links an older START (no folder recorded beside it) whose request body is referenced. The release reads
    that body with the route's lock let go, so an unrelated helper or review seat reaches its START meanwhile; the body
    names another folder, the engine rules it out, and X goes once with its files kept."""
    from concurrent.futures import ThreadPoolExecutor

    from ouroboros.observability import write_blob

    (x.root / "Other").mkdir()
    _bound_real_lock_wait(monkeypatch)
    monkeypatch.setenv("OUROBOROS_REVIEW_SESSION_ROUTE", "some-route=weak-model:low")
    engine = x.use(_SlowEngine(""))
    engine.projects[x.root_x], engine.aliases = X, {x.alias: x.root_x}
    elsewhere = str(x.root / "Elsewhere")
    ref = write_blob(x.root, {"scope": {"kind": "project", "root": _own(x)},
                              "execution": {"isolation": "live", "workspaceRoot": elsewhere}}, kind="json")
    request = {"task_id": "t-b", "invocation_id": "older", "project_id": "prj-older", "daemon_store_id": STORE}
    assert custody.emit(x.root, custody.START_REQUESTED, {**request, "request_ref": ref, "registration_links": [KEY]})
    assert custody.emit(x.root, custody.STARTED, {**request, "run_id": "run-older"})
    _settle(x.root, "run-older", "t-b")
    _finish(x.root, "t-b")
    opened, resume = _cold_read(monkeypatch, "older")
    with ThreadPoolExecutor(max_workers=1) as pool:
        sweep = pool.submit(_sweep, x, {"t-c"})
        try:
            assert opened.wait(10), "the release skipped the older use's referenced body"
            dispatched, outcome = _start_independent_r(x, consumer, "cold")
            assert dispatched and len(engine.run_posts) == 1 and not sweep.done(), outcome
        finally:
            resume.set()
        sweep.result(timeout=30)
    assert engine.deletes == [X] and (X, elsewhere) in engine.asked
    assert (x.root / "Repo" / "work.txt").read_text(encoding="utf-8") == "kept"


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
    engine = w.use(_SlowEngine(""))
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
                             policy.engine_facts(engine), {"id": X, "root": str(q)}, [own, adopter])
        try:
            assert opened.wait(10), "the walk skipped its adopter's referenced request"
            dispatched, outcome = _start_independent_r(w, consumer, "cold-own")
            assert dispatched and len(engine.run_posts) == 1 and not retire.done(), outcome
        finally:
            resume.set()
        assert retire.result(timeout=30)[0] == "removed"
    assert engine.deletes == [X] and q.is_dir()


def test_an_older_start_names_the_folder_its_producer_would_have_recorded(tmp_path):
    """An older START (no ``registration_workspace``) names what ``start_workspace`` would have recorded from its
    envelope: its execution folder, else the scope root it ran in, a thread's turn included (a thread is made on its
    first start's scope root). A body that cannot be read names an unknown folder, never none; a START that recorded ""
    names none. Under the route lock a referenced body is only named; it is read once the lock went."""
    from ouroboros.observability import write_blob

    readonly = {"prompt": "review", "mode": "ask", "access": "readonly", "scope": {"kind": "project", "root": "/r/scope"}}
    ref = write_blob(tmp_path, readonly, kind="json")
    gone = {**ref, "sha256": "0" * 64}
    cases = {
        "recorded_none": ({}, {"registration_workspace": ""}, []),
        "recorded": ({}, {"registration_workspace": "/r/copy"}, ["/r/copy"]),
        "inline_readonly": ({}, {"request": readonly}, ["/r/scope"]),
        "referenced_without_execution": ({}, {"request_ref": ref, "request_shape": {"execution": False}}, ["/r/scope"]),
        "thread_turn": ({}, {"request": {**readonly, "_use_thread": True, "_thread_id": "thread-1"}}, ["/r/scope"]),
        "external_execution": ({}, {"request": {**readonly, "execution": {"workspaceRoot": "/r/copy"}}}, ["/r/copy"]),
        "execution_root": ({"execution_root": "/r/copy"}, {"request_ref": gone, "request_shape": {"execution": False}},
                           ["/r/copy"]),
        "unreadable": ({}, {"request_ref": gone}, [None]),
        # row root A, request root B, body workspace C: every distinct folder its records name, never one of them
        "three_folders": ({"execution_root": "/r/a"}, {"execution_root": "/r/b", "request": {
            **readonly, "execution": {"workspaceRoot": "/r/c"}}}, ["/r/a", "/r/b", "/r/c"]),
        "no_scope": ({}, {"request": {"prompt": "x"}}, [None]),
        "nothing_recorded": ({}, {}, []),  # only the walk holds such an examined run as unknown (``run_uses``)
    }
    for name, (row, request, folders) in cases.items():
        assert hold._recorded_folders(tmp_path, row, request) == folders, name
    bodies, request = hold.Bodies(), {"request_ref": ref, "request_shape": {"execution": False}}
    assert hold._recorded_folders(tmp_path, {}, request, bodies) == [None] and bodies.cold, "named, not read"
    bodies.read(tmp_path)
    assert hold._recorded_folders(tmp_path, {}, request, bodies) == ["/r/scope"] and not bodies.cold
    assert list(bodies._read.values()) == [("", "/r/scope")], "only what the body says about its folders is kept"


def test_an_older_starts_body_is_read_once_per_process_and_an_unreadable_one_at_every_decision(tmp_path, monkeypatch):
    """Every registration's decision names the same older START bodies, and a sweep repeats every ten minutes: what a
    body says about its folders is kept for the process per drive and source (``Bodies``), so each is read once. Only
    a body that read is kept: an unreadable one is unknown for that decision and read again at the next, then kept.
    Another source (other held heads) and another drive are other bodies. The historical walk, which can name far
    more bodies than the live held set, neither reads from that memory nor adds to it."""
    from ouroboros import delegate_pending

    drive, other = tmp_path / "drive", tmp_path / "other"
    said = {f"{n:064x}": {"prompt": "p", "scope": {"kind": "project", "root": f"/r/scope-{n}"},
                          "execution": {"workspaceRoot": f"/r/copy-{n}"}} for n in range(3)}
    requests = [{"task_id": "t-old", "request_ref": {"sha256": sha}} for sha in said]
    folders = [["/r/row", f"/r/copy-{n}"] for n in range(3)]  # the row's root and the body's: all distinct, in order
    reads, unreadable = [], set()

    def request_body(root, row, **_how):
        reads.append((str(root), row["request_ref"]["sha256"], bool(row.get("held_heads"))))
        return None if row["request_ref"]["sha256"] in unreadable else said[row["request_ref"]["sha256"]]

    monkeypatch.setattr(delegate_pending, "request_body", request_body)
    monkeypatch.setattr(hold, "_BODY_FACTS", {})

    def decide(root, rows, **how):  # one registration's decision: named under the lock, read after it, then asked
        bodies = hold.Bodies(**how)
        assert all(hold._recorded_folders(root, {"execution_root": "/r/row"}, row, bodies) == [None] for row in rows)
        bodies.read(root)
        assert not bodies.cold
        return [hold._recorded_folders(root, {"execution_root": "/r/row"}, row, bodies) for row in rows]

    for _sweep in range(2):
        for _project in range(2):
            assert decide(drive, requests) == folders
    assert sorted(reads) == [(str(drive), sha, False) for sha in said], "each body once, whatever the passes"

    reads.clear()
    late = {"task_id": "t-old", "request_ref": {"sha256": "f" * 64}}
    said["f" * 64], unreadable = {"prompt": "p", "scope": {"kind": "project", "root": "/r/late"}}, {"f" * 64}
    assert decide(drive, [late]) == [[None]] and decide(drive, [late]) == [[None]]
    assert len(reads) == 2, "an unreadable body is never kept: the next decision reads it again"
    unreadable.clear()
    assert decide(drive, [late]) == [["/r/row"]] and decide(drive, [late]) == [["/r/row"]]
    assert len(reads) == 3, "and it is kept once it reads"

    reads.clear()
    assert decide(drive, [{**requests[0], "held_heads": [{"sha256": "a" * 64}]}]) == folders[:1]
    assert reads == [(str(drive), next(iter(said)), True)], "other held heads are another source"
    assert decide(other, requests[:1]) == folders[:1] and reads[-1][0] == str(other), "another drive shares nothing"

    reads.clear()
    walked = {"task_id": "t-old", "request_ref": {"sha256": "e" * 64}}
    said["e" * 64] = {"prompt": "p", "scope": {"kind": "project", "root": "/r/walked"}}
    assert decide(drive, [requests[0], walked], shared=False) == [folders[0], ["/r/row"]]
    assert len(reads) == 2, "the walk reads its own bodies, a kept one included"
    assert decide(drive, [walked]) == [["/r/row"]] and len(reads) == 3, "and leaves nothing behind for a live decision"


@pytest.mark.parametrize("consumer", ["helper", "review_readonly"])
def test_a_note_no_scan_can_remove_holds_nothing_on_this_scan_or_the_next(x, monkeypatch, caplog, consumer):
    """A preparation ended and the system keeps refusing to remove its note. Every later scan logs it and leaves it:
    an unrelated start (whose creating fence scans the route) reaches its START, and on the next scan X's release goes.
    A live preparation whose note cannot be read still holds X meanwhile. Once removal works the note goes."""
    import errno

    (x.root / "Other").mkdir()
    monkeypatch.setenv("OUROBOROS_REVIEW_SESSION_ROUTE", "some-route=weak-model:low")
    engine = x.use(_SlowEngine(""))
    engine.projects[x.root_x], engine.aliases = X, {x.alias: x.root_x}
    facts = policy.engine_facts(engine)
    bucket, real_unlink = hold._bucket(x.root, facts), Path.unlink

    def unlink(path, *args, **kw):
        if path.parent == bucket and path.suffix == ".folder" and path.exists():
            raise PermissionError(errno.EACCES, "fixture note cannot be removed", str(path))
        return real_unlink(path, *args, **kw)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "unlink", unlink)
        with ExitStack() as ended:
            _prepare(x, str(x.root / "Elsewhere"), "d", ended)
        [dead] = list(bucket.glob("*.folder"))
        assert not dead.with_suffix(".lock").exists(), "its preparation is over"
        with ExitStack() as live:
            _prepare(x, x.alias, "live", live)
            [note] = [path for path in bucket.glob("*.folder") if path != dead]
            note.write_text("{", encoding="utf-8")  # unreadable while its lock is held: unknown, holds
            _sweep(x)
            assert engine.deletes == [] and _owed(x.root) == [X]
        dispatched, outcome = _start_independent_r(x, consumer, "1")  # its creating fence scans the route
        assert dispatched and len(engine.run_posts) == 1, outcome
        _sweep(x)  # the next scan: the release reads the uses, the notes stay, nothing holds
        assert engine.deletes == [X] and X not in _owed(x.root), "the consumer's own new registration stays"
        assert dead.exists() and "workspace preparation note" in caplog.text
    with hold.workspace_lock(x.root, facts):
        assert hold._prepared(x.root, facts) == []
    assert not list(bucket.glob("*.folder")), "a scan once removal works reaps them"


def test_an_exact_user_named_only_by_its_referenced_request_keeps_holding_after_it_leaves_custody(x):
    """A foreign run recorded before the workspace fact whose referenced request names X's exact folder (no recorded
    workspace, no execution root, no link to X's duty) is found only while custody holds its private copy: the
    exact-folder index cannot see it. Its Keep holds X then, and still once the copy is disposed (it left every read
    that found it) and a restart folds the chain; once the Keep is withdrawn X goes once and its files stay."""
    from ouroboros.observability import write_blob

    body = {"prompt": "work", "scope": {"kind": "project", "root": _own(x)},
            "execution": {"isolation": "live", "delegated": True, "workspaceRoot": x.root_x}}
    request = {"task_id": "t-b", "invocation_id": "inv-u", "project_id": "prj-u", "daemon_store_id": STORE}
    assert custody.emit(x.root, custody.START_REQUESTED,
                        {**request, "request_ref": write_blob(x.root, body, kind="json")})
    assert custody.emit(x.root, custody.STARTED, {**request, "run_id": "run-u", "snapshot_id": "snap-u"})
    _settle(x.root, "run-u", "t-b")
    seed_result(x.root, "t-b", {"status": "completed", "root_task_id": "t-b", "owner_keep": {"scope": "task"}})
    _sweep(x)
    assert x.engine.deletes == [] and _owed(x.root) == [X], "the held run's Keep holds X"
    assert custody.emit(x.root, custody.PATCH_DISPOSED, {"task_id": "t-b", "run_id": "run-u", "snapshot_id": "snap-u",
                                                         "disposition": "discarded"})
    from ouroboros import store

    with store.open_store(x.root, write=False) as txn:
        assert txn.conn.execute("SELECT state FROM custody_runs WHERE run_id='run-u'").fetchone()[0] == "closed"
    custody._CUSTODY.clear()
    current.rebuild(x.root, replace=True)
    for _ in range(2):
        _sweep(x)
    assert x.engine.deletes == [] and _owed(x.root) == [X], "its kept use in X's exact folder still holds X"
    _finish(x.root, "t-b")
    for _ in range(2):
        _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root)
    assert (x.root / "Repo" / "work.txt").read_text(encoding="utf-8") == "kept"


def test_an_exact_use_a_durable_read_finds_adds_no_match_row(x):
    """P's ended run recorded X's exact folder and its START linked it to X's duty: the exact-folder index and the
    duty's own row find it on every pass, so its ``same`` adds no row of its own. Its Keep holds X until withdrawn."""
    _ended(x, "t-b", x.root_x, "run-b")
    seed_result(x.root, "t-b", {"status": "completed", "root_task_id": "t-b", "owner_keep": {"scope": "task"}})
    for _ in range(2):
        _sweep(x)
    assert x.engine.deletes == [] and _uses(x) == [{"invocation_id": "inv-t-b"}]
    assert not _rows(x.root, current.USE_MATCHED) and not getattr(x.engine, "asked", []), "equal to the root: unasked"
    _finish(x.root, "t-b")
    _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root)
