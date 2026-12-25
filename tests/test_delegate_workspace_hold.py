"""A start of another project in a temporary registration's folder holds that registration's release, and only the
engine rules a folder out (``candidateMatch``). A stateful in-memory fixture engine stands for Claudexor
(``tests.test_delegate_shared_registration.Engine``). In the protocol tests its folder identity is an alias table set
by hand: it exercises the host's protocol, never proves that two spellings name one folder. The real-folder control
at the end lets the engine's domain decide from the folders themselves (two temporary directories, each reached
through other spellings); the host's own code never resolves a folder in either."""

from __future__ import annotations

import json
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
    _pending(env, task, folder, invocation)
    _bind(env, invocation, run_id, **facts)


def _bind(env, invocation, run_id, **facts):
    """The answer of a START recorded earlier: its run, bound to that request."""
    from ouroboros.delegate_custody_reconcile import recovered_custody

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


@pytest.mark.parametrize("claim", ["during_comparison", "after_comparison", "never"])
def test_a_preparation_match_follows_only_its_own_start_in_its_recorded_folder(x, monkeypatch, claim):
    """Same across both handoff orders and rebuild; a never-claimed preparation and a new invocation hold nothing."""
    original = x.engine.bound_registration

    def compare(*args, **kwargs):
        reply = original(*args, **kwargs)
        if kwargs.get("candidate") == x.alias and claim == "during_comparison":
            monkeypatch.setattr(x.engine, "bound_registration", original)
            _bound(x, "t-b", x.alias, "b", "run-b")
        return reply

    with ExitStack() as preparing:
        _prepare(x, x.alias, "b", preparing)
        monkeypatch.setattr(x.engine, "bound_registration", compare)
        _sweep(x)
        assert x.engine.deletes == [] and x.engine.asked == [(X, x.alias)]
        if claim == "after_comparison":
            _pending(x, "t-b", x.alias, "b")

    x.engine.aliases[x.alias] = x.other
    _bound(x, "t-c", x.alias, "c", "run-c")  # a new invocation through the same spelling is not a matched use
    _finish(x.root, "t-a")
    custody._CUSTODY.clear()
    current.rebuild(x.root, replace=True)
    if claim == "after_comparison":
        _sweep(x)
        assert x.engine.deletes == [], "a matched preparation's START still holds X while its response is unknown"
        _bind(x, "b", "run-b")
    if claim in ("during_comparison", "after_comparison"):
        _sweep(x)
        assert x.engine.deletes == [], "the matched preparation's live run still holds X"
        _settle(x.root, "run-b", "t-b")
        seed_result(x.root, "t-b", {"status": "completed", "root_task_id": "t-b", "owner_keep": {"scope": "task"}})
        _sweep(x)
        assert x.engine.deletes == [], "after settlement the matched run still holds X through Keep"
        _finish(x.root, "t-b")
    for _ in range(2):
        _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root) and _uses(x) is None


def test_a_preparations_different_does_not_free_its_later_start(x, monkeypatch):
    """A new use still asks the engine, even for the same invocation and spelling it just ruled out."""
    x.engine.aliases[x.alias] = x.other
    original = x.engine.bound_registration

    def compare(*args, **kwargs):
        reply = original(*args, **kwargs)
        if kwargs.get("candidate") == x.alias:
            monkeypatch.setattr(x.engine, "bound_registration", original)
            x.engine.aliases[x.alias] = x.root_x
            _bound(x, "t-b", x.alias, "b", "run-b")
        return reply

    with ExitStack() as preparing:
        _prepare(x, x.alias, "b", preparing)
        monkeypatch.setattr(x.engine, "bound_registration", compare)
        _sweep(x)
    assert x.engine.asked == [(X, x.alias)] * 2 and x.engine.deletes == []
    _settle(x.root, "run-b", "t-b")
    _finish(x.root, "t-b")
    _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root)


def test_the_walk_remembers_a_preparation_by_its_start(w):  # noqa: F811
    from ouroboros import store

    q, walk = _walked(w)
    alias = str(q) + "-alias"
    w.engine.aliases = {alias: str(q)}
    with ExitStack() as preparing:
        _prepare(w, alias, "inv-p", preparing)
        assert walk() == ("workspace_wait", "run_unsettled")
        with store.open_store(w.root, write=False) as txn:
            assert txn.get_row(hold.HISTORICAL_WINDOWS, hold._window_range(X)[0] + "invocation:inv-p") == {"same": True}
        _bound(w, "t-p", alias, "inv-p", "run-p")
    w.engine.aliases[alias] = str(w.root / "Other")
    _settle(w.root, "run-p", "t-p")
    _kept(w.root, "t-p")
    assert walk() == ("workspace_wait", "owner_keep") and w.engine.deletes == []
    _finish(w.root, "t-p")
    assert walk()[0] == "removed" and w.engine.deletes == [X] and q.is_dir()


@pytest.mark.parametrize("then", ["claim", "no_start", "another_start"])
def test_a_matched_live_preparation_holds_after_its_spelling_names_another_folder(x, then):
    """P's preparation in X's folder spelled otherwise is matched (``same``), and X's duty keeps the match by its
    START's invocation. The spelling then names another folder while the preparation still runs: a sweep before its
    claim holds X at its root and never asks about that spelling again, and so do its START and run until its task
    ends. A preparation that ends without a START leaves nothing that holds, and another start's preparation through
    the same spelling is asked afresh and ruled out: either way X goes exactly once, its files kept."""
    with ExitStack() as preparing:
        _prepare(x, x.alias, "b", preparing)
        _sweep(x)
        assert x.engine.deletes == [] and {"invocation_id": "b", "same": True} in _uses(x)
        x.engine.aliases[x.alias] = x.other  # the same spelling now names another folder
        _sweep(x)
        assert x.engine.deletes == [] and x.engine.asked == [(X, x.alias)], "the live matched preparation holds X"
        if then == "claim":
            _pending(x, "t-b", x.alias, "b")
        if then == "another_start":
            with ExitStack() as another:
                _prepare(x, x.alias, "c", another)
                preparing.close()  # the matched preparation ends without a START
                _sweep(x)
                assert x.engine.deletes == [X] and x.engine.asked == [(X, x.alias)] * 2, "asked afresh, ruled out"
    if then == "claim":
        _sweep(x)
        assert x.engine.deletes == [], "its START holds X at the root"
        _bind(x, "b", "run-b")
        _settle(x.root, "run-b", "t-b")
        _kept(x.root, "t-b")
        _sweep(x)
        assert x.engine.deletes == [] and x.engine.asked == [(X, x.alias)], "its run holds X through its Keep"
        _finish(x.root, "t-b")
    for _ in range(2):
        _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root)
    assert (x.root / "Repo" / "work.txt").read_text(encoding="utf-8") == "kept"


@pytest.mark.parametrize("then", ["claim", "no_start", "another_start"])
def test_the_walk_holds_a_matched_live_preparation_after_its_spelling_names_another_folder(w, then):  # noqa: F811
    """The historical walk's counterpart: its window keeps the preparation's match by its START's invocation. After
    the spelling names another folder a walk before the claim holds and never asks about it again, and so do the
    START and run until the task ends; no START, or another start ruled out, and the registration goes once."""
    q, walk = _walked(w)
    alias = str(q) + "-alias"
    w.engine.aliases = {alias: str(q)}
    with ExitStack() as preparing:
        _prepare(w, alias, "inv-p", preparing)
        assert walk() == ("workspace_wait", "run_unsettled")
        w.engine.aliases[alias] = str(w.root / "Other")  # the same spelling now names another folder
        assert walk() == ("workspace_wait", "run_unsettled") and w.engine.asked == [(X, alias)], "it still holds"
        if then == "claim":
            _bound(w, "t-p", alias, "inv-p", "run-p")
        if then == "another_start":
            with ExitStack() as another:
                _prepare(w, alias, "inv-q", another)
                preparing.close()  # the matched preparation ends without a START
                assert walk()[0] == "removed" and w.engine.asked == [(X, alias)] * 2, "asked afresh, ruled out"
    if then == "claim":
        _settle(w.root, "run-p", "t-p")
        _kept(w.root, "t-p")
        assert walk() == ("workspace_wait", "owner_keep") and w.engine.asked == [(X, alias)]
        _finish(w.root, "t-p")
    if then != "another_start":
        assert walk()[0] == "removed"
    assert w.engine.deletes == [X] and q.is_dir()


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
    assert _state(env, run_id) == "closed"


def _state(env, run_id):
    """Custody's hold of a run's row: ``held`` while the run owes work, ``closed`` after."""
    from ouroboros import store

    with store.open_store(env.root, write=False) as txn:
        return txn.conn.execute("SELECT state FROM custody_runs WHERE run_id=?", (run_id,)).fetchone()[0]


def _links(env, task):
    return [row["registration_links"] for row in _rows(env.root, custody.START_REQUESTED, task)]


def _holds(env, live=frozenset()):
    """X's release reading its folder's uses as it does (``remove_custody_registration``): each round observed outside
    the route's lock and read again under it (``FolderView``), the engine asked after."""
    facts, answers = policy.engine_facts(env.engine), {}
    view = hold.FolderView(env.root, X, env.root_x, facts, live_task_ids=set(live))
    for _round in range(hold.ROUNDS + 1):
        view.observe()
        with hold.workspace_lock(env.root, facts):
            uses = view.final()
            if uses is None:
                return True, set()
            if uses is not hold.MOVED and not hold.unasked(uses, answers):
                return hold.judged(env.root, uses, answers, live_task_ids=set(live))
        if uses is not hold.MOVED:
            hold.ask_folders(env.engine, X, env.root_x, facts, uses, answers, exhaustive=True)
    raise AssertionError("the uses never settled")


def _uses(env, key=KEY):
    """The uses X's duty keeps: those its creation met, then each linked START's or match's own row, as a release
    pages them (None: none, as after X)."""
    from ouroboros import store

    with store.open_store(env.root, write=False) as txn:
        duty = txn.get_row(current.OWED, key) or {}
    return [*(duty.get("workspace_uses") or ()),
            *hold._pages(env.root, current._USES, *current._use_range(key)).values()] or None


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
        explicit = hold.request_workspace(request)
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
                             policy.engine_facts(engine), {"id": X, "root": str(q)})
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
    """The uses a duty met are addressed in one indexed read per column (``_named_ids``), never a scan of custody_runs
    per use: the partial index on ``invocation_id`` serves only a query that spells its predicate. The runs are the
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
        batched = hold._named_ids(txn, named, X)
    traced = list(statements)
    with store.open_store(x.root, write=False) as txn:
        assert set(batched) == set(per_id(txn)) and batched == ["run-1", "run-2"]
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
                             policy.engine_facts(engine), {"id": X, "root": str(q)})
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


def test_a_pending_exact_user_named_only_by_its_referenced_request_holds_after_its_run_leaves_custody(x):
    """The same older START, read while still pending: equal to X's root, so the engine is not asked, yet no durable
    read will find its run once bound (no link, and the exact-folder index projects no referenced body). Its match is
    kept, so after its run starts, ends kept and its copy is disposed with no release in between, X still holds; once
    the Keep is withdrawn X goes once and its files stay."""
    from ouroboros.observability import write_blob

    body = {"prompt": "work", "scope": {"kind": "project", "root": _own(x)},
            "execution": {"isolation": "live", "delegated": True, "workspaceRoot": x.root_x}}
    request = {"task_id": "t-b", "invocation_id": "inv-u", "project_id": "prj-u", "daemon_store_id": STORE}
    assert custody.emit(x.root, custody.START_REQUESTED,
                        {**request, "request_ref": write_blob(x.root, body, kind="json")})
    _sweep(x)
    assert x.engine.deletes == [] and _owed(x.root) == [X], "its pending START holds X"
    assert custody.emit(x.root, custody.STARTED, {**request, "run_id": "run-u", "snapshot_id": "snap-u"})
    _settle(x.root, "run-u", "t-b")
    _kept(x.root, "t-b")
    assert custody.emit(x.root, custody.PATCH_DISPOSED, {"task_id": "t-b", "run_id": "run-u", "snapshot_id": "snap-u",
                                                         "disposition": "discarded"})
    assert _state(x, "run-u") == "closed"
    for _ in range(2):
        _sweep(x)
    assert x.engine.deletes == [] and _owed(x.root) == [X], f"its kept run left every read: uses {_uses(x)}"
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



# -- a release observes its folder's uses outside the route lock; its last hold reads only what moved ----------------
# An owed duty keeps a link for every START its route claimed while the registration lived, and the historical walk
# pages every STARTED run, so what a release reads grows with the drive's history. A start waits at most 20 s for
# ``workspace_lock`` and is then refused ``registration_busy``, nothing sent. ``FolderView.observe`` reads that history
# outside the lock, the facts of its runs in reads of at most ``_FACTS_PER_READ`` rows; ``final``, under the last hold,
# reads the current sets by id and the facts of the runs that moved since, at most ``_FACTS_PER_READ`` (else ``MOVED``:
# observe again). Here settled runs of finished tasks in ``<tmp>/Old``, a folder the engine rules out, are that history.


def _older_uses(env, count=4):
    """``count`` settled runs of P's finished tasks in ``<tmp>/Old``, each START linked to the owed duties alive then:
    the history a release reads (the historical walk finds them by their start order)."""
    (env.root / "Old").mkdir(exist_ok=True)
    for n in range(count):
        _ended(env, f"t-old-{n}", str(env.root / "Old"), f"run-old-{n}")
    return {f"run-old-{n}" for n in range(count)}


def _kept(root, task):
    seed_result(root, task, {"status": "completed", "root_task_id": task, "owner_keep": {"scope": "task"}})


def _observing(monkeypatch, events, older, where="page"):
    """Park a release once while it observes ``older`` outside the route lock: ``page`` between two short reads of
    their facts, some read and some not (no read open), ``decode`` at an older run's uses. One read fetches at most 2
    rows here (``_FACTS_PER_READ``), each read's count in ``per_read``; ``events`` gets the barrier's entry and exit.
    ``(entered, release, per_read)``."""
    import threading

    entered, release, once, per_read, seen = threading.Event(), threading.Event(), [True], [], set()
    real_facts, real_read, real_uses = hold._facts, hold._read_facts, hold.run_uses
    monkeypatch.setattr(hold, "_FACTS_PER_READ", 2)

    def park():
        if once:
            once.clear()
            events.append(("barrier_enter", where, X))
            entered.set()
            assert release.wait(30), "the release's observation was never let go"
            events.append(("barrier_exit", where, X))

    def facts(txn, run_ids):
        found = real_facts(txn, run_ids)
        per_read.append(len(found))
        return found

    def read_facts(drive, run_ids):
        found = real_read(drive, run_ids)
        seen.update(found)
        if where == "page" and older & seen and older - seen:
            park()
        return found

    def run_uses(drive, run_id, *args, **kwargs):
        if where == "decode" and run_id in older:
            park()
        return real_uses(drive, run_id, *args, **kwargs)

    monkeypatch.setattr(hold, "_facts", facts)
    monkeypatch.setattr(hold, "_read_facts", read_facts)
    monkeypatch.setattr(hold, "run_uses", run_uses)
    return entered, release, per_read


_FENCES = ("prepare_workspace_use", "creation_fence", "start_fence")  # where a start takes the route lock


def _start_beside(env, monkeypatch, engine, older, retire, consumer, where="page"):
    """``retire`` in a thread; while it is parked observing ``older`` (``_observing``) an unrelated start in another
    folder passes the route lock and sends its START. A read-only helper or review seat (this module's transport is
    read-only) registers its real folder ``<tmp>/Other`` at the creating fence and claims naming no folder
    (``registration_workspace`` "", no start fence); a writable review seat, scoped to its checkout of it, prepares its
    seat's own folder and claims it at the start's fence. Before the repair the release's hold refused either path
    (``registration_busy``). ``retire``'s result."""
    import inspect
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    _seed_start_workspace(env, consumer)
    seen = _see_start_workspace(monkeypatch, engine, consumer)
    monkeypatch.setenv("OUROBOROS_REVIEW_SESSION_ROUTE", "some-route=weak-model:low")
    _bound_real_lock_wait(monkeypatch)
    entered, release, per_read = _observing(monkeypatch, engine.events, older, where)
    real_lock, starter = hold.workspace_lock, threading.get_ident()

    @contextmanager
    def lock(drive, facts, **kwargs):
        with real_lock(drive, facts, **kwargs) as held:
            if threading.get_ident() == starter:
                fences = [frame.function for frame in inspect.stack(0) if frame.function in _FENCES]
                engine.events.append(("route_lock", fences[0] if fences else ""))
            yield held

    monkeypatch.setattr(hold, "workspace_lock", lock)
    with ThreadPoolExecutor(max_workers=1) as pool:
        retiring = pool.submit(retire)
        try:
            deadline = time.monotonic() + 30
            while not entered.wait(0.05):
                assert not retiring.done() and time.monotonic() < deadline, (
                    f"the release never parked observing its older uses: {retiring.result() if retiring.done() else ''}")
            dispatched, outcome = _start_independent_r(env, consumer, "1")
            claims, posts, registered = (_rows(env.root, custody.START_REQUESTED, "t-c"), list(engine.run_posts),
                                         list(engine.posts))
        finally:
            release.set()
        retired = retiring.result(timeout=60)
    assert dispatched and len(posts) == 1 and engine.run_posts == posts and len(engine.started) == 1, outcome
    from ouroboros.delegate_pending import request_body

    [claim] = claims  # recorded while the release was still parked
    assert posts == [claim["invocation_id"]], (posts, claim)  # the one START the engine received is the claimed one
    writable = consumer == "review_writable"
    assert seen == [(posts[0], claim["registration_workspace"], _START_BYTES, b"b.txt" if writable else b"")]
    assert (env.root / "Other" / _START_FILE).read_bytes() == _START_BYTES
    folder = str(env.root / ("state/review_checkouts/tok-r/repo" if writable else "Other"))
    assert request_body(env.root, claim)["scope"]["root"] == folder, request_body(env.root, claim)["scope"]
    enter, sent = engine.events.index(("barrier_enter", where, X)), engine.events.index(("start_run", posts[0]))
    assert enter < sent < engine.events.index(("barrier_exit", where, X)), engine.events
    fences = [event[1] for event in engine.events[enter:sent] if event[0] == "route_lock"]
    if writable:
        assert claim["registration_workspace"].startswith(str(env.root / "state" / "review_checkouts" / "seats")), claim
        assert fences == ["prepare_workspace_use", "start_fence"], fences
    else:
        assert claim["registration_workspace"] == "" and registered == [folder], (claim, registered)
        assert fences == ["creation_fence"], fences
    assert max(per_read) <= hold._FACTS_PER_READ, per_read
    return retired


@pytest.mark.parametrize(("journal", "where"), [("WAL", "page"), ("PERSIST", "page"), ("WAL", "decode")])
@pytest.mark.parametrize("consumer", ["helper", "review_readonly", "review_writable"])
def test_independent_start_and_review_advance_while_x_observes_its_older_uses(x, monkeypatch, journal, where, consumer):
    """While X's release observes the older uses its duty keeps, an unrelated helper start or review seat (read-only or
    writable) in another folder claims and sends its START, and X retires once afterwards with its files kept. ``page``
    parks the release between two short reads of their facts with some still unread (under a rollback journal,
    PERSIST, an open read would hold the start's COMMIT), ``decode`` at an older run's uses. Before the repair the
    release read them all under ``workspace_lock`` and the start was refused ``registration_busy``, nothing sent."""
    from ouroboros import store
    from tests._store_journal_shared import use_journal

    use_journal(monkeypatch, journal)
    engine = x.use(_SlowEngine(""))
    engine.projects[x.root_x], engine.aliases = X, {x.alias: x.root_x}
    older = _older_uses(x)
    assert store.wal_file(store.store_path(x.root)) is (journal == "WAL")
    _start_beside(x, monkeypatch, engine, older, lambda: _sweep(x, {"t-c"}), consumer, where)
    assert engine.deletes == [X] and X not in _owed(x.root) and (X, str(x.root / "Old")) in engine.asked
    assert (x.root / "Repo" / "work.txt").read_text(encoding="utf-8") == "kept"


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


@pytest.mark.parametrize("journal", ["WAL", "PERSIST"])
@pytest.mark.parametrize("consumer", ["helper", "review_readonly", "review_writable"])
def test_independent_start_and_review_advance_while_the_walk_observes_older_starts(w, monkeypatch, journal, consumer):  # noqa: F811
    """The historical walk observes every STARTED run its window pages outside the route lock; between two short reads
    of their facts an unrelated helper or review seat (read-only or writable) claims and sends its START, and the old
    registration goes once, its folder kept."""
    from tests._store_journal_shared import use_journal

    use_journal(monkeypatch, journal)
    engine = w.use(_SlowEngine(""))
    q, walk = _walked(w)
    older = _older_uses(w)
    assert _start_beside(w, monkeypatch, engine, older, walk, consumer)[0] == "removed"
    assert engine.deletes == [X] and q.is_dir() and (X, str(w.root / "Old")) in engine.asked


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

    engine = w.use(_SlowEngine(""))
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
    engine = x.use(_SlowEngine("release"))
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


def _after_observation(monkeypatch, number, action):
    """``action`` once, right after a release's ``number``-th observation returns and before its hold of the route
    lock: what moves then is what only that hold can read. ``action``'s result lands in the returned list."""
    real, calls, done = hold.FolderView.observe, [], []

    def observe(view):
        uses = real(view)
        calls.append(None)
        if len(calls) == number:
            done.append(action())
        return uses

    monkeypatch.setattr(hold.FolderView, "observe", observe)
    return done


def test_a_closed_use_custody_holds_again_between_observation_and_hold_is_read_under_the_hold(x, monkeypatch):
    """P's run in X's folder, spelled otherwise, ended unlinked to X's duty and left every read (closed: settled, its
    task finished with a Keep, no copy, no debt). X's release asks about its older use and observes again; right then a
    terminal observation with a new source, and no START, makes custody hold the run again (its output owed). The
    deciding hold reads custody's held set again by id and the facts of the run new to it: the engine matches its
    folder and the Keep holds X; once the Keep is withdrawn X goes once."""
    _older_uses(x, 1)  # asked first, so that the next hold could decide
    request = {"task_id": "t-r", "invocation_id": "inv-r", "project_id": "prj-p", "daemon_store_id": STORE}
    assert custody.emit(x.root, custody.START_REQUESTED, {**request, "registration_workspace": x.alias})
    assert custody.emit(x.root, custody.STARTED, {**request, "run_id": "run-r"})
    _settle(x.root, "run-r", "t-r")
    _kept(x.root, "t-r")
    assert _state(x, "run-r") == "closed" and {"invocation_id": "inv-r"} not in _uses(x)

    def observed():
        assert custody.emit(x.root, custody.TERMINAL_OBSERVED, {"run_id": "run-r", "task_id": "t-r", "state": "succeeded",
                                                                "observation_seq": 1, "source_ref": {"sha256": "1" * 64}})
        return _state(x, "run-r")

    held = _after_observation(monkeypatch, 2, observed)
    _sweep(x)
    assert held == ["held"], "custody held the run again only after that observation read it closed"
    assert x.engine.deletes == [] and _owed(x.root) == [X] and (X, x.alias) in x.engine.asked
    _finish(x.root, "t-r")
    for _ in range(2):
        _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root)


@pytest.mark.parametrize("why", ["owner_keep", "continue_offer"])
def test_a_pending_start_answered_and_ended_before_the_hold_holds_through_its_keep_or_continue(x, monkeypatch, why):
    """X's release asks about its older use; meanwhile P claims a START in X's folder spelled otherwise (linked to X's
    duty), and the release's next observation reads it pending. Right after that observation the START's run is bound,
    settles and its task ends kept, or with a Continue its line may still take: no pending START and no current read
    finds it any more. The deciding hold reads it as a run started since the observation: X stays while that holds,
    then goes once."""
    from ouroboros.owner_continue import continuation_offer
    from ouroboros.task_results import load_task_result
    from tests._owner_continue_helpers import _interrupted

    _older_uses(x, 1)
    real_ask, claimed = hold.ask_folders, []

    def ask_folders(*args, **kwargs):
        holds = real_ask(*args, **kwargs)
        if not claimed:
            claimed.append(_pending(x, "t-p", x.alias, "inv-p"))
        return holds

    def answered():
        _bind(x, "inv-p", "run-p")
        _settle(x.root, "run-p", "t-p")
        if why == "owner_keep":
            _kept(x.root, "t-p")
        else:
            _interrupted(x.root, "t-p")
            assert continuation_offer(load_task_result(x.root, "t-p"), "t-p")["eligible"]
        return _state(x, "run-p")

    monkeypatch.setattr(hold, "ask_folders", ask_folders)
    ended = _after_observation(monkeypatch, 2, answered)
    _sweep(x)
    assert claimed and _links(x, "t-p") == [[KEY]] and ended == ["closed"], "no held set, census or handle finds it"
    assert x.engine.deletes == [] and _owed(x.root) == [X] and (X, x.alias) in x.engine.asked
    _finish(x.root, "t-p")
    for _ in range(2):
        _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root)


def test_a_run_that_starts_and_ends_between_two_observations_holds_a_registration_without_a_duty(w, monkeypatch):  # noqa: F811
    """An older owner: its creating start predates the owed duty a creation records now (its rows are dropped here), so
    a START in its folder links to none and the engine's match keeps nothing (``matched``). Right after the release's
    first observation P's run starts there, spelled otherwise, settles and its task ends kept: that hold reads it as
    started since, and asks. No later read by id finds it (custody's held set, the census, the exact folder, a link):
    it is still one of the uses, as every run started since the first observation is, and its Keep holds the
    registration through that release."""
    from ouroboros import store
    from tests.test_delegate_shared_registration import _creator_run_ended

    _creator_run_ended(w)
    [owner] = custody.owned_project_registrations(w.root)
    key = current.owed_key(owner.project_id, {"daemon_store_id": STORE})
    with store.open_store(w.root, write=True) as txn:
        txn.delete_row(current.OWED, key)
        txn.conn.execute("DELETE FROM obligations WHERE set_name=? AND id>=? AND id<?",
                         (current._USES, *current._use_range(key)))
    assert _owed(w.root) == []
    root = next(path for path, project in w.engine.projects.items() if project == owner.project_id)
    alias = root + "-spelled-otherwise"
    w.engine.aliases = {alias: root}
    ended = _after_observation(monkeypatch, 1, lambda: _ended(w, "t-n", alias, "run-n", end=_kept))
    _sweep(w)
    assert ended == [None] and w.engine.deletes == [] and (owner.project_id, alias) in w.engine.asked
    _finish(w.root, "t-n")
    _sweep(w)
    assert w.engine.deletes == [owner.project_id]


def test_a_kept_alias_user_that_ended_before_the_first_observation_holds_a_registration_without_a_duty(w):  # noqa: F811
    """The same older owner without a duty, but P's run in its folder spelled otherwise started, settled and ended
    kept before any release observed the registration: no link, no match, no passing read and no start since the first
    observation names it. Its Keep must still hold the registration; once withdrawn the registration goes once and
    the folder's files stay."""
    from ouroboros import store
    from tests.test_delegate_shared_registration import _creator_run_ended

    _creator_run_ended(w)
    [owner] = custody.owned_project_registrations(w.root)
    key = current.owed_key(owner.project_id, {"daemon_store_id": STORE})
    with store.open_store(w.root, write=True) as txn:
        txn.delete_row(current.OWED, key)
        txn.conn.execute("DELETE FROM obligations WHERE set_name=? AND id>=? AND id<?",
                         (current._USES, *current._use_range(key)))
    assert _owed(w.root) == []
    root = w.engine.registered_root(owner.project_id)
    artifact = Path(root) / "work.txt"
    artifact.write_bytes(b"saved work")
    alias = root + "-spelled-otherwise"
    w.engine.aliases = {alias: root}
    _ended(w, "t-n", alias, "run-n", end=_kept)
    _sweep(w)
    assert w.engine.deletes == [], "a kept user that no release observed was released"
    _finish(w.root, "t-n")
    for _ in range(2):
        _sweep(w)
    assert w.engine.deletes == [owner.project_id] and artifact.read_bytes() == b"saved work"


@pytest.fixture
def legacy_workspace(w):  # noqa: F811 -- pytest fixture
    """An original bound creator's receipt, written before creation published a separate duty."""
    w.root_x, w.alias, w.other = (str(w.root / name) for name in ("Repo", "repo-alias", "Other"))
    Path(w.root_x).mkdir()
    (Path(w.root_x) / "work.txt").write_bytes(b"saved work")
    w.engine.projects[w.root_x], w.engine.aliases = X, {w.alias: w.root_x}
    assert custody.emit(w.root, custody.STARTED, {"run_id": "legacy-creator", "task_id": "t-a", "project_id": X,
        "daemon_store_id": STORE, "project_owned": True, "project_resolution": binding(root=w.root_x)})
    _settle(w.root, "legacy-creator", "t-a")
    _finish(w.root, "t-a")
    assert not _owed(w.root)
    return w


@pytest.mark.parametrize("which", ["ordered", "unordered"])
def test_legacy_workspace_coverage_pages_and_notices_older_writers(legacy_workspace, monkeypatch, which):
    """Do not release after one page. Remember a match past page 64, or behind the saved unordered cursor after
    an older writer appends. Renaming the verified alias neither loses the match nor requires repeating that page."""
    from ouroboros import store
    from ouroboros.delegate_invocation import ORDINAL

    env, page_sizes, facts_sizes = legacy_workspace, [], []
    real_ordered, real_unordered, real_read = hold._start_page, hold._unordered, hold._read_facts
    kept = custody.RunCustody(run_id="early-alias", task_id="t-kept", project_id="p-other", daemon_store_id=STORE,
                              settled=True, execution_root=env.alias)
    cursor = current._use_range(KEY)[0]
    history_count = 68
    with store.open_store(env.root, write=True) as txn:
        ordinal = int(txn.meta(ORDINAL) or 0)
        for n in range(history_count):
            user = custody.RunCustody(run_id=f"other-{n:03d}", task_id="t-other", project_id=kept.project_id,
                                      daemon_store_id=STORE, settled=True, execution_root=env.other)
            facts = {**vars(user), "_invocation_started_ordinal": ordinal + n + 1} if which == "ordered" else vars(user)
            txn.put_custody(user.run_id, facts, state="closed")
        if which == "ordered":
            end = ordinal + history_count + 1
            txn.put_custody(kept.run_id, {**vars(kept), "_invocation_started_ordinal": end}, state="closed")
            txn.set_meta(ORDINAL, end)
    _finish(env.root, "t-other")
    _kept(env.root, "t-kept")

    def count(call, counts):
        def measured(*args, **kwargs):
            rows = call(*args, **kwargs)
            counts.append(len(rows))
            return rows
        return measured

    monkeypatch.setattr(hold, "_start_page", count(real_ordered, page_sizes))
    monkeypatch.setattr(hold, "_unordered", count(real_unordered, page_sizes))
    monkeypatch.setattr(hold, "_read_facts", count(real_read, facts_sizes))
    locks = _last_holds(monkeypatch)
    _sweep(env)
    assert not env.engine.deletes and (X, env.alias) not in env.engine.asked
    with store.open_store(env.root, write=True) as txn:
        first = txn.get_row(current._USES, cursor)
        assert first and (first["after"][0] > 0 if which == "ordered" else first["unordered_after"][0] < 3)
        if which == "unordered":  # the writer does not know about the cursor it lands behind
            txn.put_custody(kept.run_id, vars(kept), state="closed")
    _sweep(env)
    assert not env.engine.deletes and (X, env.alias) in env.engine.asked
    env.engine.aliases = {env.alias: env.other}
    _sweep(env)
    assert not env.engine.deletes and env.engine.asked.count((X, env.alias)) == 1 and not _owed(env.root)
    _finish(env.root, "t-kept")
    _sweep(env)
    _sweep(env)
    assert env.engine.deletes == [X] and (Path(env.root_x) / "work.txt").read_bytes() == b"saved work"
    with store.open_store(env.root, write=False) as txn:
        assert txn.get_row(current._USES, cursor) is None
    assert max(page_sizes) == hold._STARTS_PER_PAGE + 1 and max(facts_sizes) <= hold._FACTS_PER_READ
    assert all(not (lock["pages"] or lock["window"]) for lock in locks), locks
    print(f"legacy {which}: page rows {page_sizes}, largest body read {max(facts_sizes)}, "
          f"locked history reads {sum(lock['pages'] + lock['window'] for lock in locks)}")


@pytest.mark.parametrize("interruption", ["cursor_busy", "fold", "import"])
def test_legacy_workspace_match_outlives_its_cursor(legacy_workspace, monkeypatch, tmp_path, interruption):
    """The positive match is already in the custody ledger when the page checkpoint fails. Rebuilding the fold or
    importing an exported save also drops/invalidates that cursor, not the evidence about the moved alias."""
    import shutil

    from ouroboros import store, store_import

    env, cursor = legacy_workspace, current._use_range(KEY)[0]
    _ended(env, "t-kept", env.alias, "run-kept", end=_kept)
    written = []
    put = store.Txn.put_row

    def busy(txn, name, identity, value):
        if name == current._USES and identity == cursor:
            written.append(value)
            raise store.StoreBusy("fixture blocked the cursor commit", reason="contention")
        return put(txn, name, identity, value)

    with monkeypatch.context() as patch:
        if interruption == "cursor_busy":
            patch.setattr(store.Txn, "put_row", busy)
        _sweep(env)
    assert len(written) == (1 if interruption == "cursor_busy" else 0)
    assert not env.engine.deletes and not _owed(env.root)
    [match] = _rows(env.root, current.USE_MATCHED)
    assert match["run_id"] == "legacy-creator" and match["matched_runs"] == ["run-kept"]
    if interruption == "fold":
        assert current.rebuild(env.root, replace=True) > 0
    if interruption == "import":
        store_import.export_facts(env.root)
        clone = tmp_path / "reimported"
        for relative in ("logs", "task_results", "state/obligations"):
            shutil.copytree(env.root / relative, clone / relative)
        assert store_import.ensure_current_store(clone, with_children=False)["status"] == "completed"
        env.root = clone
    with store.open_store(env.root, write=False) as txn:
        saved = txn.get_row(current._USES, cursor)
        if interruption == "import":
            assert saved and saved["generation"] != txn.meta("freeze_utc")
        else:
            assert saved is None
    env.engine.aliases = {env.alias: env.other}
    _sweep(env)
    assert not env.engine.deletes and not _owed(env.root) and env.engine.asked == [(X, env.alias)]
    _finish(env.root, "t-kept")
    _sweep(env)
    _sweep(env)
    assert env.engine.deletes == [X] and (Path(env.root_x) / "work.txt").read_bytes() == b"saved work"


@pytest.mark.parametrize("journal", ["WAL", "PERSIST"])
@pytest.mark.parametrize("consumer", ["helper", "review_writable"])
def test_independent_start_during_legacy_workspace_coverage(legacy_workspace, monkeypatch, journal, consumer):
    """A real helper or writable review START gets through the admission fences between bounded history reads."""
    from ouroboros import store
    from tests._store_journal_shared import use_journal

    env = legacy_workspace
    use_journal(monkeypatch, journal)
    engine = env.use(_SlowEngine(""))
    engine.projects[env.root_x], engine.aliases = X, {env.alias: env.root_x}
    older = _older_uses(env)
    assert store.wal_file(store.store_path(env.root)) is (journal == "WAL")
    _start_beside(env, monkeypatch, engine, older, lambda: _sweep(env, {"t-c"}), consumer)
    assert engine.deletes == [X] and X not in _owed(env.root)  # B's newly created registration is its own
    assert (Path(env.root_x) / "work.txt").read_bytes() == b"saved work"


def test_legacy_workspace_pending_match_survives_binding_and_rename(legacy_workspace):
    """A pending alias still uses the registration. Its recorded match finds the run after it binds and settles,
    even though the alias now points elsewhere and no OWED ever linked that START."""
    env = legacy_workspace
    _pending(env, "t-kept", env.alias, "inv-kept")
    _sweep(env)
    assert not env.engine.deletes and env.engine.asked == [(X, env.alias)]
    [match] = _rows(env.root, current.USE_MATCHED)
    assert match["matched_invocations"] == ["inv-kept"]
    env.engine.aliases = {env.alias: env.other}
    _bind(env, "inv-kept", "run-kept")
    _settle(env.root, "run-kept", "t-kept")
    _kept(env.root, "t-kept")
    _sweep(env)
    assert not env.engine.deletes and not _owed(env.root) and env.engine.asked == [(X, env.alias)]
    _finish(env.root, "t-kept")
    _sweep(env)
    _sweep(env)
    assert env.engine.deletes == [X] and (Path(env.root_x) / "work.txt").read_bytes() == b"saved work"


def test_more_starts_than_its_last_hold_reads_send_the_release_back_to_observe(x, monkeypatch):
    """Right after X's release observed, three runs of P start in another folder: more than one read of the last hold
    fetches (``_FACTS_PER_READ``, 2 here). That hold reads none of them (``MOVED``); the release observes them outside
    the lock, asks, and X goes in the same pass."""
    monkeypatch.setattr(hold, "_FACTS_PER_READ", 2)
    _older_uses(x, 1)
    finals, real_final, per_read, real_facts = [], hold.FolderView.final, [], hold._facts

    def final(view):
        uses = real_final(view)
        finals.append(uses is hold.MOVED)
        return uses

    def facts(txn, run_ids):
        found = real_facts(txn, run_ids)
        per_read.append(len(found))
        return found

    monkeypatch.setattr(hold.FolderView, "final", final)
    monkeypatch.setattr(hold, "_facts", facts)
    _after_observation(monkeypatch, 1, lambda: [_bound(x, f"t-m{n}", x.other, f"inv-m{n}", f"run-m{n}") for n in range(3)])
    _sweep(x)
    assert finals[0] is True and not any(finals[1:]), finals
    assert max(per_read) <= 2 and x.engine.deletes == [X] and (X, x.other) in x.engine.asked


def _last_holds(monkeypatch):
    """What this thread reads in each hold of ``workspace_lock``: the runs whose custody facts it fetches (``_facts``)
    and whose uses it decodes (``run_uses``), the runs the store's wide custody reads return (``custody_raw_rows``,
    ``custody_row``), how often it pages the history an observation reads outside the lock (the duty's uses, the
    window's addresses, the runs they name, the unprojected folders: ``pages``) or the window's members (``window``),
    the SQLite virtual machine's work in its reads (``steps``, per 100 instructions) and the SQL it ran (``sql``). The
    hold that marked the release has ``marked``."""
    import threading

    from ouroboros import store

    holds, inside, me = [], [], threading.get_ident()
    real = {"lock": hold.workspace_lock, "put_row": store.Txn.put_row, "facts": hold._facts,
            "uses": hold.run_uses, "raw": store.Txn.custody_raw_rows, "row": store.Txn.custody_row,
            "open": store.open_store, "window": hold.HistoricalWindow.members,
            **{name: getattr(hold, name) for name in ("_pages", "_runs_named", "_legacy_at_root")}}

    def now():
        return inside[-1] if inside and threading.get_ident() == me else None

    @contextmanager
    def lock(drive, engine, **kwargs):
        with real["lock"](drive, engine, **kwargs) as held:
            mine = threading.get_ident() == me and not inside
            if mine:
                inside.append({"facts": [], "decoded": [], "wide": [], "pages": 0, "window": 0, "marked": False,
                               "steps": 0, "sql": []})
                holds.append(inside[-1])
            try:
                yield held
            finally:
                if mine:
                    inside.clear()

    @contextmanager
    def open_store(root, **kwargs):
        with real["open"](root, **kwargs) as txn:
            counts = now()
            if counts is not None:
                txn.conn.set_progress_handler(lambda: counts.__setitem__("steps", counts["steps"] + 1), 100)
                txn.conn.set_trace_callback(counts["sql"].append)
            try:
                yield txn
            finally:
                if counts is not None:
                    txn.conn.set_progress_handler(None, 0)
                    txn.conn.set_trace_callback(None)

    def put_row(txn, set_name, key, value):
        if ((counts := now()) is not None and set_name == current._REMOVALS and value
                and json.loads(key)[0].startswith(hold.FOLDER)):
            counts["marked"] = True
        return real["put_row"](txn, set_name, key, value)

    def facts(txn, run_ids):
        found = real["facts"](txn, run_ids)
        if (counts := now()) is not None:
            counts["facts"] += list(found)
        return found

    def run_uses(drive, run_id, *args, **kwargs):
        if (counts := now()) is not None:
            counts["decoded"].append(run_id)
        return real["uses"](drive, run_id, *args, **kwargs)

    def raw_rows(txn, where="", params=()):
        rows = real["raw"](txn, where, params)
        if (counts := now()) is not None:
            counts["wide"] += list(rows)
        return rows

    def row(txn, run_id):
        found = real["row"](txn, run_id)
        if (counts := now()) is not None and found is not None:
            counts["wide"].append(run_id)
        return found

    def counted(name, field):
        def call(*args, **kwargs):
            if (counts := now()) is not None:
                counts[field] += 1
            return real[name](*args, **kwargs)
        return call

    for owner, name, value in ((hold, "workspace_lock", lock), (store.Txn, "put_row", put_row),
                               (hold, "_facts", facts), (hold, "run_uses", run_uses), (store, "open_store", open_store),
                               (store.Txn, "custody_raw_rows", raw_rows), (store.Txn, "custody_row", row),
                               (hold.HistoricalWindow, "members", counted("window", "window")),
                               *((hold, name, counted(name, "pages"))
                                 for name in ("_pages", "_runs_named", "_legacy_at_root"))):
        monkeypatch.setattr(owner, name, value)
    return holds


def _start_with_no_folder(env, run_id):
    """A live start of another project that names no folder (``registration_workspace`` ""): it moves custody without
    being a use."""
    request = {"task_id": "t-c", "invocation_id": "inv-" + run_id, "project_id": "prj-m", "daemon_store_id": STORE,
               "registration_workspace": ""}
    assert custody.emit(env.root, custody.START_REQUESTED, request)
    assert custody.emit(env.root, custody.STARTED, {**request, "run_id": run_id})


@pytest.mark.parametrize("older", [1, 30])
@pytest.mark.parametrize("cleaner", ["custody", "historical"])
def test_the_hold_that_decides_reads_what_moved_never_the_history(w, monkeypatch, older, cleaner):  # noqa: F811
    """Each hold of ``workspace_lock`` in a release, the one that decides included, reads the same whatever history
    it observed: with 1 older foreign run or 30 each first hold fetches and decodes the run started immediately after
    its observation. The final hold can reuse that view: no later START lands in this test. No hold fetches older
    facts, pages a duty's links or a window's addresses, or returns an older run in a wide read. The custody sweep's
    X also has a related ended user in its folder spelled otherwise, its task ended with no Keep."""
    if cleaner == "custody":
        w.root_x, w.alias = str(w.root / "Repo"), str(w.root / "repo")
        w.engine.projects[w.root_x], w.engine.aliases = X, {w.alias: w.root_x}
        assert policy.owe_registration(w.root, X, binding(root=w.root_x), task_id="t-a")
        _ended(w, "t-h", w.alias, "run-h")
    else:
        q, walk = _walked(w)
    older_ids = _older_uses(w, older)
    holds, starts, real_observe = _last_holds(monkeypatch), [], hold.FolderView.observe

    def observe(view):
        uses = real_observe(view)
        starts.append(f"run-moved-{len(starts)}")
        _start_with_no_folder(w, starts[-1])
        return uses

    monkeypatch.setattr(hold.FolderView, "observe", observe)
    if cleaner == "custody":
        _sweep(w, {"t-c"})
    else:
        assert walk()[0] == "removed"
    [deciding] = [counts for counts in holds if counts["marked"]]
    print(f"{cleaner} with {older} older: {len(holds)} holds after {len(starts)} observations, the last deciding; per "
          f"hold fetched {[len(c['facts']) for c in holds]} facts, decoded {[len(c['decoded']) for c in holds]} runs, "
          f"read {[len(c['wide']) for c in holds]} rows widely, {[c['pages'] for c in holds]} history pages and "
          f"{[c['window'] for c in holds]} window reads, {[c['steps'] for c in holds]} x100 SQLite steps")
    assert w.engine.deletes == [X] and (X, str(w.root / "Old")) in w.engine.asked and deciding is holds[-1]
    # The first holds must see every START after observation; the recheck need not decode it twice.
    assert len(starts) == 2 and len(holds) == len(starts) + 1
    for start, counts in zip(starts, holds[:-1], strict=True):
        assert counts["facts"] == counts["decoded"] == [start], counts
    assert deciding["facts"] == deciding["decoded"] and deciding["facts"] in ([], [starts[-1]]), deciding
    for counts in holds:
        assert counts["pages"] == counts["window"] == 0 and not older_ids & set(counts["wide"]), counts


@pytest.mark.parametrize("journal", ["WAL", "PERSIST"])
def test_what_an_open_read_of_the_older_facts_holds_in_each_journal(x, monkeypatch, journal):
    """Why an observation reads at most ``_FACTS_PER_READ`` rows at a time: while X's release is parked inside one of
    its reads of the older runs' facts (its read transaction open), a plain write that takes no route lock commits
    under WAL, and under a rollback journal (PERSIST) its COMMIT waits for that read and is busy. Once let go the
    release goes on and X goes once."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from ouroboros import store
    from tests._store_journal_shared import use_journal

    use_journal(monkeypatch, journal)
    older = _older_uses(x)
    entered, release, real = threading.Event(), threading.Event(), hold._facts

    def facts(txn, run_ids):
        found = real(txn, run_ids)
        if older & found.keys() and not entered.is_set():
            entered.set()
            assert release.wait(30), "the read of the older facts was never let go"
        return found

    monkeypatch.setattr(hold, "_facts", facts)
    with ThreadPoolExecutor(max_workers=1) as pool:
        sweep = pool.submit(_sweep, x)
        try:
            assert entered.wait(30), "X's release never read its older uses"
            try:
                with store.open_store(x.root, write=True, wait_sec=0.2) as txn:
                    txn.put_row("test_beside_the_release", "probe", {"written": True})
                wrote = True
            except store.StoreBusy:
                wrote = False
        finally:
            release.set()
        sweep.result(timeout=60)
    assert wrote is (journal == "WAL")
    assert x.engine.deletes == [X] and X not in _owed(x.root)


# -- what a release keeps between its observations and its holds ---------------------------------------------------


def _finals(monkeypatch):
    """What each ``FolderView.final`` returned, with the runs its view kept right after."""
    finals, real = [], hold.FolderView.final

    def final(view):
        uses = real(view)
        finals.append((uses, set(view.members)))
        return uses

    monkeypatch.setattr(hold.FolderView, "final", final)
    return finals


@pytest.mark.parametrize("cleaner", ["custody", "historical"])
def test_an_unknown_use_in_the_owed_duty_holds_at_the_first_hold(w, monkeypatch, cleaner):  # noqa: F811
    """X's duty keeps an unknown use: the first custody hold reads ``None`` and the historical walk sees the
    existing owner before opening a window. Neither asks the engine. Before the repair the observation stopped
    there unread and each hold sent the release back to observe (``MOVED``) until its rounds ran out: the custody sweep
    held only then, and the historical walk reported a live run that was never there (``run_unsettled``)."""
    unknown = [{hold.UNKNOWN: "preparation_unreadable"}]
    finals = _finals(monkeypatch)
    if cleaner == "custody":
        root = str(w.root / "Repo")
        w.engine.projects[root] = X
        assert policy.owe_registration(w.root, X, binding(root=root), task_id="t-a", uses=unknown)
        _sweep(w)
    else:
        q, walk = _walked(w)
        assert policy.owe_registration(w.root, X, binding(root=str(q)), task_id="t-a", uses=unknown)
        assert walk() == ("held", "custody_owned")
    assert [uses for uses, _members in finals] == ([None] if cleaner == "custody" else [])
    assert w.engine.deletes == []
    assert not getattr(w.engine, "asked", None), "nothing asked"
    assert _owed(w.root) == [X] and _uses(w) == unknown


def test_a_settled_user_that_leaves_every_read_during_a_burst_of_starts_keeps_holding(w, monkeypatch):  # noqa: F811
    """An older owner without a duty (its rows are dropped: no link or match keeps anything) and P's run in its folder
    spelled otherwise: settled, its task kept, custody holding it for its undisposed copy, so only custody's held set
    finds it. Right after the release's first observation three runs start elsewhere (more than the last hold reads,
    ``_FACTS_PER_READ`` 2 here) and the run's copy is disposed: it leaves every read. That hold sends the release back
    to observe (``MOVED``) keeping what it found; the run is still one of the uses, is asked, and its Keep holds the
    registration through that release. Before the repair each observation replaced the uses the last one kept."""
    from ouroboros import store
    from tests.test_delegate_shared_registration import _creator_run_ended

    _creator_run_ended(w)
    [owner] = custody.owned_project_registrations(w.root)
    key = current.owed_key(owner.project_id, {"daemon_store_id": STORE})
    with store.open_store(w.root, write=True) as txn:
        txn.delete_row(current.OWED, key)
        txn.conn.execute("DELETE FROM obligations WHERE set_name=? AND id>=? AND id<?",
                         (current._USES, *current._use_range(key)))
    root = next(path for path, project in w.engine.projects.items() if project == owner.project_id)
    alias = root + "-spelled-otherwise"
    w.engine.aliases = {alias: root}
    _bound(w, "t-h", alias, "inv-h", "run-h", snapshot_id="snap-h")
    _settle(w.root, "run-h", "t-h")
    _kept(w.root, "t-h")
    assert _state(w, "run-h") == "held"
    monkeypatch.setattr(hold, "_FACTS_PER_READ", 2)
    finals = _finals(monkeypatch)

    def burst():
        for n in range(3):
            _start_with_no_folder(w, f"run-burst-{n}")
        assert custody.emit(w.root, custody.PATCH_DISPOSED, {"run_id": "run-h", "task_id": "t-h",
                                                             "snapshot_id": "snap-h", "disposition": "discarded"})
        return _state(w, "run-h")

    left = _after_observation(monkeypatch, 1, burst)
    _sweep(w)
    assert left == ["closed"] and finals[0][0] is hold.MOVED, finals
    assert {"run-h", "run-burst-0", "run-burst-1", "run-burst-2"} <= finals[0][1], "kept by the hold that moved"
    assert w.engine.deletes == [] and (owner.project_id, alias) in w.engine.asked
    w.engine.aliases[alias] = str(w.root / "Elsewhere")
    _sweep(w)  # no longer in the held set or a known start link
    assert w.engine.deletes == [], "a prior pass's same-folder match still belongs to the old creator"
    lo, hi = current._use_range(key)
    rows = hold._pages(w.root, current._USES, lo, hi)
    cursor = rows.pop("")  # coverage, not a use or proof of ownership
    assert (cursor["creator"], cursor["binding"]["root"]) == (owner.run_id, root)
    assert rows == {"run:run-h": {"run_id": "run-h", "same": True, "registration_root": root}}
    _finish(w.root, "t-h")
    _sweep(w)
    _sweep(w)
    assert w.engine.deletes == [owner.project_id]
    assert _uses(w, key) is None
    assert hold._pages(w.root, current._USES, lo, hi) == {}


@pytest.mark.parametrize("race", [False, True])
def test_a_matched_start_and_its_run_hold_x_after_their_spelling_names_another_folder(x, monkeypatch, race):
    """P's pending START in X's folder spelled otherwise holds X, and the engine's ``same`` for it is kept in X's duty
    at once, across a restart's fold too. Then that spelling names another folder: the START, still pending, holds X
    at its root, and so does its run once bound, settled and kept, never asked about the spelling again. ``race`` binds
    it right after the observation that resolved the match (no run then): the hold finds the run only by its start,
    and by its invocation that it stands at the root. A second START, matched and then refused definitely, never ran
    and holds nothing: once the first one's Keep is withdrawn X goes exactly once, its files kept."""
    _pending(x, "t-p", x.alias, "inv-p")
    _sweep(x)
    assert x.engine.deletes == [] and x.engine.asked == [(X, x.alias)]
    assert {"invocation_id": "inv-p", "same": True} in _uses(x), "the match is kept before the release defers"
    for replace in (True, False):
        custody._CUSTODY.clear()
        current.rebuild(x.root, replace=replace)  # a restart folds the chain: the match is a custody fact
        assert {"invocation_id": "inv-p", "same": True} in _uses(x)
    x.engine.aliases = {x.alias: x.other}  # the same spelling now names another folder
    _sweep(x)
    assert x.engine.deletes == [] and x.engine.asked == [(X, x.alias)], "the pending START holds at X's root"

    def answered():
        _bind(x, "inv-p", "run-p")
        _settle(x.root, "run-p", "t-p")
        _kept(x.root, "t-p")

    if race:
        _after_observation(monkeypatch, 1, answered)
    else:
        answered()
    _sweep(x)
    assert x.engine.deletes == [] and x.engine.asked == [(X, x.alias)], "its run holds at X's root through its Keep"
    again = x.root_x + "-again"
    x.engine.aliases[again] = x.root_x
    _pending(x, "t-q", again, "inv-q")
    _sweep(x)
    assert {"invocation_id": "inv-q", "same": True} in _uses(x) and x.engine.asked[-1] == (X, again)
    assert custody.emit(x.root, custody.START_FAILED, {"invocation_id": "inv-q", "task_id": "t-q", "definite": True,
                                                       "error": "refused"})
    _finish(x.root, "t-p")
    for _ in range(2):
        _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root) and _uses(x) is None
    assert (x.root / "Repo" / "work.txt").read_text(encoding="utf-8") == "kept"


def test_the_walk_keeps_a_matched_start_at_its_folder_through_its_run(w):  # noqa: F811
    """The historical walk's counterpart: P's pending START in the old registration's folder spelled otherwise is
    matched and its window keeps it (``invocation:<id>``). After the spelling names another folder the START, then its
    run once bound, settled and kept, holds the walk at that folder, never asked about the spelling again. A second
    START matched and then refused definitely holds nothing, and once the Keep is withdrawn the registration goes."""
    from ouroboros import store

    q, walk = _walked(w)
    alias = str(q) + "-spelled-otherwise"
    w.engine.aliases = {alias: str(q)}
    _pending(w, "t-p", alias, "inv-p")
    assert walk() == ("workspace_wait", "run_unsettled")
    with store.open_store(w.root, write=False) as txn:
        assert txn.get_row(hold.HISTORICAL_WINDOWS, hold._window_range(X)[0] + "invocation:inv-p") == {"same": True}
    asked = list(w.engine.asked)
    assert asked == [(X, alias)], asked
    w.engine.aliases = {alias: str(w.root / "Other")}
    assert walk() == ("workspace_wait", "run_unsettled") and w.engine.asked == asked
    _bind(w, "inv-p", "run-p")
    _settle(w.root, "run-p", "t-p")
    _kept(w.root, "t-p")
    assert walk() == ("workspace_wait", "owner_keep") and w.engine.asked == asked
    again = str(q) + "-again"
    w.engine.aliases[again] = str(q)
    _pending(w, "t-q", again, "inv-q")
    assert walk() == ("workspace_wait", "run_unsettled") and w.engine.asked[-1] == (X, again)
    assert custody.emit(w.root, custody.START_FAILED, {"invocation_id": "inv-q", "task_id": "t-q", "definite": True,
                                                       "error": "refused"})
    _finish(w.root, "t-p")
    assert walk()[0] == "removed" and w.engine.deletes == [X] and q.is_dir()


def _matched_in_the_window_only(drive, project_id, root, engine, verdicts, **_):
    """``hold.matched`` as an installed writer had it: the confirmed address went only to the walk's window, even for
    a registration with an ordinary duty."""
    window = hold.HistoricalWindow(project_id)
    window.open(drive, root, engine, ())
    window.remember(drive, verdicts)
    return True


@pytest.mark.parametrize("observed,upgrade", [
    ("pending", ""), ("run", ""), ("run", "ordinary_first"), ("run", "historical_first"),
    ("run", "historical_first_rewrite"),
    ("run", "wrong_root"), ("run", "wrong_store"), ("run", "missing_run"),
])
def test_an_ordinary_sweep_honors_the_walks_match_until_keep_is_withdrawn(w, monkeypatch, observed, upgrade):  # noqa: F811
    """A temporary registration has an ordinary duty, but its creator also has a waiting review session. The walk
    matches P first. Once P's spelling moves, the ordinary sweep must still protect its saved work."""
    from ouroboros import delegate_custody_usage, store
    from tests.test_delegate_shared_registration import _creator_run_ended

    _creator_run_ended(w)
    [creator] = custody.owned_project_registrations(w.root)
    project, folder = creator.project_id, w.engine.registered_root(creator.project_id)
    artifact = Path(folder) / "work.txt"
    artifact.write_bytes(b"saved work")
    alias = folder + "-spelled-otherwise"
    w.engine.aliases = {alias: folder}
    facts = policy.engine_facts(w.engine)
    key = current.owed_key(project, facts)
    assert _owed(w.root) == [project]
    _pending(w, "t-p", alias, "inv-p")
    assert {"invocation_id": "inv-p"} in _uses(w, key)
    if observed == "run":
        _bind(w, "inv-p", "run-p")
        _settle(w.root, "run-p", "t-p")
        _kept(w.root, "t-p")

    with monkeypatch.context() as patch:
        if upgrade:
            patch.setattr(hold, "matched", _matched_in_the_window_only)
        walked = _registration_walk(w, {"waiting": ["t-c"]})
    assert walked.get("deferred") == {project: ["t-c"]}
    assert w.engine.asked == [(project, alias)] and not w.engine.deletes
    if upgrade:
        assert not any(use.get("same") for use in _uses(w, key))
        with store.open_store(w.root, write=True) as txn:
            assert txn.get_row(hold.HISTORICAL_WINDOWS, hold._window_range(project)[0] + "run-p") == {"same": True}
            if upgrade.startswith("wrong_"):
                window = hold.HistoricalWindow(project)
                record = txn.get_row(hold.HISTORICAL_WINDOWS, window.key)
                field = "root" if upgrade == "wrong_root" else "daemon_store_id"
                txn.put_row(hold.HISTORICAL_WINDOWS, window.key,
                            {**record, "binding": {**record["binding"], field: "other-binding"}})
            elif upgrade == "missing_run":
                txn.conn.execute("DELETE FROM custody_runs WHERE run_id='run-p'")

    w.engine.aliases = {alias: str(w.root / "Elsewhere")}
    if observed == "pending":
        _bind(w, "inv-p", "run-p")
        _settle(w.root, "run-p", "t-p")
        _kept(w.root, "t-p")
    if upgrade.startswith("historical_first"):
        lock = delegate_custody_usage.project_retirement_lock
        rewrites = []

        def racing(drive, pid, **kwargs):
            if pid == project:
                before = current.registration_run_stamps(drive, pid)
                assert custody.emit(drive, custody.SETTLED, {"run_id": creator.run_id, "task_id": "t-c",
                    "state": creator.terminal_state, "model": "late-settlement"})
                rewrites.append(current.registration_run_stamps(drive, pid) != before)
            return lock(drive, pid, **kwargs)

        with monkeypatch.context() as patch:
            if upgrade == "historical_first_rewrite":
                patch.setattr(delegate_custody_usage, "project_retirement_lock", racing)
            walked = _registration_walk(w, {**walked, "waiting": []})
        assert rewrites == ([True] if upgrade == "historical_first_rewrite" else [])
        assert walked["registrations"]["held"]["custody_owned"] == 1 and not walked["deferred"]
    _sweep(w)
    if upgrade.startswith("wrong_"):
        assert w.engine.deletes == [project] and not _owed(w.root)
        assert artifact.read_bytes() == b"saved work"
        return
    assert not w.engine.deletes and _owed(w.root) == [project], (
        f"ordinary custody discarded a kept folder after the walk matched a {observed}: "
        f"asked {w.engine.asked}, released {w.engine.deletes}")
    assert w.engine.asked == [(project, alias)], "the known match has no new question about its spelling"
    if upgrade == "missing_run":
        assert artifact.read_bytes() == b"saved work"
        return
    if upgrade:
        assert {"run_id": "run-p", "same": True} in _uses(w, key)
    if upgrade == "ordinary_first":
        walked = _registration_walk(w, {**walked, "waiting": []})
        assert walked["registrations"]["held"]["custody_owned"] == 1 and not walked["deferred"]
        _sweep(w)
        assert not w.engine.deletes
    if upgrade:
        with store.open_store(w.root, write=False) as txn:
            assert txn.get_row(hold.HISTORICAL_WINDOWS, hold.HistoricalWindow(project).key) is None
        assert len(_rows(w.root, current.USE_MATCHED)) == 1
    _finish(w.root, "t-p")
    _sweep(w)
    _sweep(w)
    assert w.engine.deletes == [project] and not _owed(w.root)
    assert artifact.read_bytes() == b"saved work"


@pytest.mark.parametrize("observed,adopter", [
    ("run", "unbound"), ("pending", "unbound"), ("pending", ""), ("run", "legacy_unreadable"),
])
def test_the_walk_hands_its_match_to_the_proven_owner_before_any_exit_closes_its_window(w, monkeypatch, observed, adopter):  # noqa: F811
    """An installed writer kept P's match, its run or its pending START, only in the walk's window of a temporary
    registration whose creator's task waited. When the walk comes back an adopter's run without a store (``unbound``)
    proves no release, or the creator's custody owns it, and the walk closes the window: first it hands the match to
    the creator's own duty at its exact root and store. P's spelling then names another folder, the adopter's store is
    bound, and the ordinary sweep honours the match until P's Keep is withdrawn; the registration goes once and the
    folder's files stay. A legacy adopter with no readable request cannot supply a root, but does not invalidate
    the creator's own receipt even when it predates OWED."""
    from ouroboros import store
    from tests.test_delegate_shared_registration import _creator_run_ended

    _creator_run_ended(w)
    [creator] = custody.owned_project_registrations(w.root)
    project, folder = creator.project_id, w.engine.registered_root(creator.project_id)
    artifact = Path(folder) / "work.txt"
    artifact.write_bytes(b"saved work")
    alias = folder + "-spelled-otherwise"
    w.engine.aliases = {alias: folder}
    key = current.owed_key(project, policy.engine_facts(w.engine))
    if adopter == "legacy_unreadable":
        with store.open_store(w.root, write=True) as txn:
            txn.delete_row(current.OWED, key)
            txn.conn.execute("DELETE FROM obligations WHERE set_name=? AND id>=? AND id<?",
                             (current._USES, *current._use_range(key)))
    _pending(w, "t-p", alias, "inv-p")

    def ran():
        _bind(w, "inv-p", "run-p")
        _settle(w.root, "run-p", "t-p")
        _kept(w.root, "t-p")

    if observed == "run":
        ran()

    with monkeypatch.context() as patch:
        patch.setattr(hold, "matched", _matched_in_the_window_only)
        walked = _registration_walk(w, {"waiting": ["t-c"]})
    address = "run-p" if observed == "run" else "invocation:inv-p"
    with store.open_store(w.root, write=False) as txn:
        assert txn.get_row(hold.HISTORICAL_WINDOWS, hold._window_range(project)[0] + address) == {"same": True}
    assert walked.get("deferred") == {project: ["t-c"]} and not any(use.get("same") for use in (_uses(w, key) or ()))
    w.engine.aliases = {alias: str(w.root / "Elsewhere")}
    if observed == "pending":
        ran()
    sibling = custody.RunCustody(run_id="run-s", task_id="t-s", root_task_id="t-s", project_id=project,
                                 daemon_store_id="", settled=True, terminal_state="succeeded")
    if adopter == "legacy_unreadable":
        sibling.invocation_id = "no-retained-adopter-request"
    _finish(w.root, "t-s")
    if adopter:
        with store.open_store(w.root, write=True) as txn:
            txn.put_custody(sibling.run_id, vars(sibling), state="closed")
    walked = _registration_walk(w, {**walked, "waiting": []})
    assert walked["registrations"]["held"].get("store_unproven" if adopter else "custody_owned") == 1
    assert not walked["deferred"]
    with store.open_store(w.root, write=True) as txn:
        assert txn.get_row(hold.HISTORICAL_WINDOWS, hold.HistoricalWindow(project).key) is None
        if adopter:  # its store is bound later
            txn.put_custody(sibling.run_id, {**vars(sibling), "daemon_store_id": STORE}, state="closed")
    if adopter == "legacy_unreadable":
        assert {"run_id": "run-p", "same": True, "registration_root": folder} in (_uses(w, key) or ())
    _sweep(w)
    assert not w.engine.deletes and _owed(w.root) == ([] if adopter == "legacy_unreadable" else [project]), (
        f"the walk closed its window without handing its match over: uses {_uses(w, key)}")
    assert w.engine.asked == [(project, alias)], "the known match has no new question about its spelling"
    _finish(w.root, "t-p")
    for _ in range(2):
        _sweep(w)
    assert w.engine.deletes == [project] and not _owed(w.root)
    assert artifact.read_bytes() == b"saved work"


def _window(env, project):
    """The walk's window of ``project``: its record and its addresses, ``(None, {})`` once it ended."""
    from ouroboros import store

    with store.open_store(env.root, write=False) as txn:
        record = txn.get_row(hold.HISTORICAL_WINDOWS, hold.HistoricalWindow(project).key)
    return record, hold._pages(env.root, hold.HISTORICAL_WINDOWS, *hold._window_range(project))


def _older_walk(env, monkeypatch, observed="run"):
    """P ran in an owed registration's folder spelled otherwise and its ended task is kept. While the creator's task
    waited, an installed writer's walk matched P (``observed``: its run, or its START still pending) and kept that
    only in its window; then the spelling names another folder. ``(project, folder, alias, the walk's next record)``."""
    from tests.test_delegate_shared_registration import _creator_run_ended

    _creator_run_ended(env)
    [creator] = custody.owned_project_registrations(env.root)
    project, folder = creator.project_id, env.engine.registered_root(creator.project_id)
    (Path(folder) / "work.txt").write_bytes(b"saved work")
    alias = folder + "-spelled-otherwise"
    env.engine.aliases = {alias: folder}
    _pending(env, "t-p", alias, "inv-p")

    def ran():
        _bind(env, "inv-p", "run-p")
        _settle(env.root, "run-p", "t-p")
        _kept(env.root, "t-p")

    if observed == "run":
        ran()
    with monkeypatch.context() as patch:
        patch.setattr(hold, "matched", _matched_in_the_window_only)
        walked = _registration_walk(env, {"waiting": ["t-c"]})
    if observed == "pending":
        ran()
    assert walked["deferred"] == {project: ["t-c"]} and env.engine.asked == [(project, alias)]
    assert {"same": True} in _window(env, project)[1].values()
    env.engine.aliases = {alias: str(env.root / "Elsewhere")}
    return project, folder, alias, {**walked, "waiting": []}


@pytest.mark.parametrize("ending,held,observed", [
    ("other_store", "store_unproven", "run"), ("not_listed", "not_listed", "run"), ("orphan", None, "run"),
    ("orphan", None, "pending"), ("busy", "busy", "run"), ("busy_beside_a_release", "busy", "run"),
    ("lock_refused", "project_lock_refused", "run"), ("unanswered", "engine_unanswered", "run"),
])
def test_a_walk_window_ends_only_after_its_match_reached_its_own_owner(w, monkeypatch, ending, held, observed):  # noqa: F811
    """P's match stands only in the walk's window when the walk ends it without observing that binding: another store
    is served (its own duty for the same id gains nothing) and its list names no such candidate, deferred or left by
    a pass that recorded none (``orphan``); the registration's lock is refused, or stays busy, also while an ordinary
    release reads the window; or an earlier release is unanswered. Whatever ends it, the match first reaches the duty
    of the window's own store and root: the ordinary sweep asks nothing again and keeps P's work until its Keep is
    withdrawn, and then the registration goes once."""
    from ouroboros import delegate_custody_usage as usage

    project, folder, alias, record = _older_walk(w, monkeypatch, observed)
    original, real_lock, real_pages = w.engine, usage.project_retirement_lock, hold._pages
    key, other = (current.owed_key(project, {"daemon_store_id": store_id}) for store_id in (STORE, "another-store"))
    if ending in ("other_store", "not_listed", "orphan"):
        w.use(Engine(store_identity="another-store"))
        assert policy.owe_registration(w.root, project, binding("another-store", folder), task_id="t-a")
    if ending == "not_listed":  # an older body's checkpoint named the candidate, never its root
        record = {**record, "deferred_roots": {}}
    elif ending == "orphan":
        record = {}
    elif ending.startswith("busy"):  # a crashed pass recorded its first busy attempt, not the window's wait
        record = {"retry": {"project_id": project, "attempts": 1}}
    elif ending == "unanswered":
        current.mark_removal(w.root, project, {"daemon_store_id": STORE}, "custody")

    @contextmanager
    def unavailable(drive, pid, **kwargs):
        if pid == project:
            raise (usage.LockRefused if ending == "lock_refused" else TimeoutError)("this registration's lock")
        with real_lock(drive, pid, **kwargs) as entered:
            yield entered

    def end():
        with monkeypatch.context() as patch:
            if ending.startswith(("busy", "lock")):
                patch.setattr(usage, "project_retirement_lock", unavailable)
            ended = _registration_walk(w, record)
        assert ended["done_at"] and (held is None or ended["registrations"]["held"][held] == 1), ended
        assert _window(w, project) == (None, {}), "the one-time walk decided its candidate"

    beside = [end] if ending == "busy_beside_a_release" else []

    def pages(drive, set_name, *args, **kwargs):  # after the release read the window's record, before its addresses
        if set_name == hold.HISTORICAL_WINDOWS and beside:
            beside.pop()()
        return real_pages(drive, set_name, *args, **kwargs)

    if beside:
        monkeypatch.setattr(hold, "_pages", pages)
    else:
        end()
    w.use(original)
    for _ in range(2):
        _sweep(w)
    assert not original.deletes, f"the sweep discarded a kept folder after the walk's window ended: {original.asked}"
    assert not beside and original.asked == [(project, alias)], "the known match has no new question"
    assert not _rows(w.root, custody.PROJECT_RETIRE_FAILED) and _uses(w, other) is None
    _finish(w.root, "t-p")
    for _ in range(2):
        _sweep(w)
    assert original.deletes == [project] and _uses(w, key) is None
    assert (Path(folder) / "work.txt").read_bytes() == b"saved work"


@pytest.mark.parametrize("ending,failed", [("decided", "write"), ("orphan", "write"), ("orphan", "read")])
def test_a_window_whose_match_was_not_kept_stays_open_with_its_candidate_undecided(w, monkeypatch, ending, failed):  # noqa: F811
    """The duty's write is refused, or its custody moves while it is read, as the walk decides the candidate or ends
    a discovery that lists it no longer: the window, its match and the walk's checkpoint stay as they were, the job
    does not fail, and the next pass hands over and ends both."""
    from ouroboros import store

    project, _folder, _alias, record = _older_walk(w, monkeypatch)
    if ending == "orphan":
        record = {}
        w.use(Engine())
    before, real_emit = _window(w, project), custody.emit

    def moved(*_args):
        raise store.StoreError("the registration's custody changed during observation")

    with monkeypatch.context() as patch:
        if failed == "read":
            patch.setattr(current, "registration_observation", moved)
        else:
            patch.setattr(custody, "emit", lambda root, kind, payload, **kwargs: (
                kind != current.USE_MATCHED and real_emit(root, kind, payload, **kwargs)))
        undecided = _registration_walk(w, record)
    assert _window(w, project) == before, "the window ended while its match stood nowhere else"
    assert not undecided.get("done_at") if ending == "orphan" else project in undecided["deferred"]
    ended = _registration_walk(w, undecided)
    assert ended["done_at"] and not ended.get("deferred") and _window(w, project) == (None, {})
    assert {"run_id": "run-p", "same": True} in _uses(w, current.owed_key(project, {"daemon_store_id": STORE}))


def test_an_older_writers_run_landing_before_the_walks_hold_is_observed_again(registrations, monkeypatch):  # noqa: F811
    """An older writer (no start order) records a run in the old registration's folder spelled otherwise, its task
    kept, right as the walk takes the route lock after an observation: only the unordered revision moved. That hold
    reads nothing more (``MOVED``); the next observation finds the run, the engine matches it and its Keep holds the
    registration, never deleted, until withdrawn."""
    import inspect

    from ouroboros import owner_keep, store
    from ouroboros.delegate_custody import RunCustody
    from tests.test_historical_retirement import KEEP, document

    r = registrations
    folder = r.engine.projects["p-1"] = r.minted("legacy")
    alias = "/fixture/old-writer"
    r.engine.aliases = {alias: folder}
    r.custody("run-o", "p-1")
    seed_result(r.root, "task-legacy", document("task-legacy", "completed"))
    finals = _finals(monkeypatch)
    real_bound, real_lock, read, inserted = r.engine.bound_registration, hold.workspace_lock, [], []

    def bound(pid, store_id, root, *, release=False, candidate=""):
        if not (release or candidate):
            read.append(pid)  # the binding's read: the next hold of the walk is the one this run lands before
        return real_bound(pid, store_id, root, release=release, candidate=candidate)

    @contextmanager
    def lock(drive, facts, **kwargs):
        with real_lock(drive, facts, **kwargs) as held:
            if read and not inserted and any(frame.function == "_attempt" for frame in inspect.stack(0)):
                inserted.append(len(finals))
                with store.open_store(r.root, write=True) as txn:
                    txn.put_custody("run-legacy", vars(RunCustody(
                        run_id="run-legacy", task_id="task-legacy", project_id="p-legacy", daemon_store_id="store-1",
                        settled=True, execution_root=alias)), state="closed")
                owner_keep.set_owner_keep(r.root, "task-legacy", keep=True, source=KEEP)
            yield held

    monkeypatch.setattr(r.engine, "bound_registration", bound)
    monkeypatch.setattr(hold, "workspace_lock", lock)
    assert r.run()["holds"].get("owner_keep") == 1 and not r.engine.deleted
    [landed] = inserted
    assert finals[landed][0] is hold.MOVED, finals
    with store.open_store(r.root, write=False) as txn:
        assert txn.get_row(hold.HISTORICAL_WINDOWS, '"p-1"\nrun-legacy') == {"same": True}
    owner_keep.set_owner_keep(r.root, "task-legacy", keep=False, source=KEEP)
    r.run()
    assert r.engine.deleted == ["p-1"]


# -- how much a release reads, and where ----------------------------------------------------------------------------


def test_the_hold_that_decides_never_reads_the_unprojected_history(x, monkeypatch):
    """Runs an older writer recorded with no projected folder (``registration_workspace`` NULL) are read outside the
    route lock in short reads (``_legacy_at_root``), and a run of another project found so at X's exact root holds X
    through its Keep. The hold that decides costs the same SQLite work beside 4,000 such runs elsewhere as beside none,
    names neither their index nor their predicate and pages nothing; the one read of them that the hold made before
    the repair costs more than that whole hold."""
    from ouroboros import store
    from ouroboros.store_hot_facts import CUSTODY_WORKSPACE, CUSTODY_WORKSPACE_UNDERIVED

    holds, deleted = _last_holds(monkeypatch), []

    def decides(registration, root, task):
        row = {"run_id": "run-" + task, "task_id": task, "project_id": "prj-u", "daemon_store_id": STORE,
               "settled": True}
        with store.open_store(x.root, write=True) as txn:
            txn.put_custody(row["run_id"], row, state="closed")
            # An older writer's UPSERT: its folder is in the request it copied; the projected column is not derived.
            txn.conn.execute("UPDATE custody_runs SET facts=?, write_seq=write_seq+1 WHERE run_id=?", (json.dumps(
                {**row, "request_event": {"request": {"execution": {"workspaceRoot": root}}}}), row["run_id"]))
            assert txn.conn.execute("SELECT registration_workspace FROM custody_runs WHERE run_id=?",
                                    (row["run_id"],)).fetchone()[0] is None
        _kept(x.root, task)
        _sweep(x)
        assert x.engine.deletes == deleted and registration in _owed(x.root), "found at the exact root: kept"
        _finish(x.root, task)
        _sweep(x)
        deleted.append(registration)
        assert x.engine.deletes == deleted
        return [counts for counts in holds if counts["marked"]][-1]["steps"]

    small = decides(X, x.root_x, "t-u")
    count, root_y = 4_000, str(x.root / "Repo2")
    with store.open_store(x.root, write=True) as txn:
        txn.conn.execute(
            "WITH RECURSIVE n(i) AS (SELECT 0 UNION ALL SELECT i+1 FROM n WHERE i<?) INSERT INTO custody_runs"
            "(run_id,task_id,project_id,invocation_id,state,facts) SELECT printf('run-e-%05d',i),'t-e','prj-e','',"
            "'closed',json_object('run_id',printf('run-e-%05d',i),'task_id','t-e','project_id','prj-e','settled',"
            "json('true'),'request_event',json_object('request',json_object('execution',json_object('workspaceRoot',"
            "?||i)))) FROM n", (count - 1, str(x.root / "elsewhere") + os.sep))
    x.engine.projects[root_y] = "prj-y"
    assert policy.owe_registration(x.root, "prj-y", binding(root=root_y), task_id="t-a")
    large = decides("prj-y", root_y, "t-v")
    with store.open_store(x.root, write=False) as txn:  # the read the hold made of them before the repair
        underived = txn.conn.execute(f"SELECT count(*) FROM custody_runs WHERE {CUSTODY_WORKSPACE_UNDERIVED}"
                                     ).fetchone()[0]
        before = [0]
        txn.conn.set_progress_handler(lambda: before.__setitem__(0, before[0] + 1), 100)
        txn.conn.execute(f"SELECT run_id FROM custody_runs INDEXED BY custody_workspace_underived WHERE "
                         f"{CUSTODY_WORKSPACE_UNDERIVED} AND ({CUSTODY_WORKSPACE})=? AND project_id IS NOT ?",
                         (root_y, "prj-y")).fetchall()
        txn.conn.set_progress_handler(None, 0)
    print(f"deciding hold beside 1 and {underived} unprojected runs: {small} and {large} x100 SQLite steps; the read "
          f"of them under the hold before the repair: {before[0]}")
    assert underived > count and large <= small * 1.25 + 20 and before[0] > large, (small, large, before)
    for counts in holds:
        assert counts["pages"] == 0 and not any("custody_workspace_underived" in sql or "registration_workspace IS "
                                                "NULL" in sql for sql in counts["sql"]), counts


def _read_steps(monkeypatch):
    """The SQLite work (per 100 virtual-machine instructions) of each store transaction: ``(where, steps)``, where
    ``hold`` inside ``workspace_lock``, ``history`` inside a read of a duty's links or a window's addresses
    (``_pages``, ``_runs_named``), else ``other``."""
    import threading

    from ouroboros import store

    reads, here = [], threading.local()
    real_open, real_lock = store.open_store, hold.workspace_lock

    @contextmanager
    def open_store(root, **kwargs):
        with real_open(root, **kwargs) as txn:
            steps = [0]
            txn.conn.set_progress_handler(lambda: steps.__setitem__(0, steps[0] + 1), 100)
            try:
                yield txn
            finally:
                txn.conn.set_progress_handler(None, 0)
                reads.append((getattr(here, "where", "other"), steps[0]))

    @contextmanager
    def lock(drive, engine, **kwargs):
        with real_lock(drive, engine, **kwargs) as held:
            outer, here.where = getattr(here, "where", "other"), "hold"
            try:
                yield held
            finally:
                here.where = outer

    def history(call):
        def read(*args, **kwargs):
            outer = getattr(here, "where", "other")
            here.where = "history" if outer == "other" else outer
            try:
                return call(*args, **kwargs)
            finally:
                here.where = outer
        return read

    monkeypatch.setattr(store, "open_store", open_store)
    monkeypatch.setattr(hold, "workspace_lock", lock)
    for name in ("_pages", "_runs_named"):
        monkeypatch.setattr(hold, name, history(getattr(hold, name)))
    return reads


@pytest.mark.parametrize("where", ["page", "decode"])
def test_a_duty_s_long_history_is_read_in_short_pages_each_decoded_after_its_read(x, monkeypatch, where):
    """X's duty keeps 10,700 links (each START claimed on its route while it lived; 300 bound to closed runs of P in
    ``<tmp>/Old``, the rest never started). Its release reads them outside the route lock in pages of
    ``_IDS_PER_READ``: no read of that history costs a third of the one read that held them all before the repair,
    every hold costs less than a tenth, and X goes once. Under a rollback journal (PERSIST) a plain write beside the
    release waits for nothing but a page being read (``page``, parked inside that read) and commits while a page is
    decoded once its read closed (``decode``)."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from ouroboros import store, store_capture
    from tests._store_journal_shared import use_journal

    use_journal(monkeypatch, "PERSIST")
    links, bound = 10_700, 300
    (x.root / "Old").mkdir()
    lo, hi = current._use_range(KEY)
    with store.open_store(x.root, write=True) as txn:
        txn.conn.execute("WITH RECURSIVE n(i) AS (SELECT 0 UNION ALL SELECT i+1 FROM n WHERE i<?) INSERT INTO "
                         "obligations(set_name,id,facts) SELECT ?,?||'inv-l-'||i,json_object('invocation_id',"
                         "'inv-l-'||i) FROM n", (links - 1, current._USES, lo))
        for n in range(bound):
            entry = custody.RunCustody(run_id=f"run-l-{n}", task_id="t-l", project_id="prj-l", daemon_store_id=STORE,
                                       invocation_id=f"inv-l-{n}", settled=True, execution_root=str(x.root / "Old"))
            txn.put_custody(entry.run_id, vars(entry), state="closed")
    _finish(x.root, "t-l")
    with store.open_store(x.root, write=False) as txn:  # before the repair: every link and its runs in one read
        whole = [0]
        txn.conn.set_progress_handler(lambda: whole.__setitem__(0, whole[0] + 1), 100)
        named = [(None, json.loads(facts)["invocation_id"]) for _id, facts in txn.conn.execute(
            "SELECT id,facts FROM obligations WHERE set_name=? AND id>=? AND id<?", (current._USES, lo, hi))]
        assert len(named) == links and len(hold._named_ids(txn, named, X)) == bound
        txn.conn.set_progress_handler(None, 0)
    reads = _read_steps(monkeypatch)
    entered, release, real_capture = threading.Event(), threading.Event(), store_capture.capture

    def park():
        if not entered.is_set():
            entered.set()
            assert release.wait(60), "the release was never let go"

    class Parked(store_capture.Captured):
        def tuples(self):
            park()  # its read closed: decoding it holds no lock
            return super().tuples()

    def capture(conn, sql, params=(), columns=()):
        found = real_capture(conn, sql, params, columns)
        if list(params)[:1] == [current._USES] and not entered.is_set():
            if where == "page":
                park()  # inside the page's read, its transaction open
            else:
                found = Parked(found.text, found.columns)
        return found

    monkeypatch.setattr(store_capture, "capture", capture)
    with ThreadPoolExecutor(max_workers=1) as pool:
        sweep = pool.submit(_sweep, x)
        try:
            assert entered.wait(120), "X's release never read its duty's links"
            try:
                with store.open_store(x.root, write=True, wait_sec=0.2) as txn:
                    txn.put_row("test_beside_the_release", "probe", {"written": True})
                wrote = True
            except store.StoreBusy:
                wrote = False
        finally:
            release.set()
        sweep.result(timeout=300)
    history = [steps for kind, steps in reads if kind == "history"]
    held = [steps for kind, steps in reads if kind == "hold"]
    print(f"{where}: {len(history)} history reads, at most {max(history)} x100 SQLite steps each; {len(held)} hold "
          f"reads, at most {max(held)}; the whole history in one read: {whole[0]}")
    assert wrote is (where == "decode")
    assert max(history) * 3 < whole[0] and max(held) * 10 < whole[0], (max(history), max(held), whole[0])
    assert x.engine.deletes == [X] and not _owed(x.root)


@pytest.mark.parametrize("interruption", ["store_busy", "unexpected"])
def test_the_window_opens_in_short_writes_and_a_pass_failing_midway_resumes(w, monkeypatch, interruption):  # noqa: F811
    """The historical walk's first observation keeps every run it read in its window in writes of at most
    ``_FACTS_PER_READ`` addresses (2 here), its record ``opening`` until the last one. A typed store failure waits;
    an unexpected failure escapes the attempt. Either rolls back the current batch and keeps earlier commits."""
    from collections import Counter

    from ouroboros import store

    q, walk = _walked(w)
    for n in range(5):
        _start_with_no_folder(w, f"run-c-{n}")
    live = {f"run-c-{n}" for n in range(5)}
    monkeypatch.setattr(hold, "_FACTS_PER_READ", 2)
    real_keep, real_open, kept, failing, opened = hold.HistoricalWindow._keep, hold.HistoricalWindow.open, [], [4], []

    def keep(window, txn, address, **kwargs):
        if failing and len(kept) + 1 == failing[0]:
            failing.clear()
            if interruption == "store_busy":
                raise store.StoreBusy("window write interrupted")
            raise RuntimeError("the pass ended midway")
        kept.append((txn, address))
        return real_keep(window, txn, address, **kwargs)

    def window_rows():
        with store.open_store(w.root, write=False) as txn:
            lo, hi = hold._window_range(X)
            ids = txn.conn.execute("SELECT id FROM obligations WHERE set_name=? AND id>=? AND id<?",
                                   (hold.HISTORICAL_WINDOWS, lo, hi)).fetchall()
            return txn.get_row(hold.HISTORICAL_WINDOWS, hold._BINDING + X), {key[len(lo):] for key, in ids}

    def open_(window, *args, **kwargs):
        real_open(window, *args, **kwargs)
        opened.append(window_rows())
        # A complete window is reusable even when no new writer can enter.
        original = store.open_store

        def read_only(*a, **kw):
            assert kw.get("write") is False
            return original(*a, **kw)

        resumed = hold.HistoricalWindow(X)
        with monkeypatch.context() as patch:
            patch.setattr(store, "open_store", read_only)
            real_open(resumed, *args, **kwargs)
        assert resumed.record == window.record

    monkeypatch.setattr(hold.HistoricalWindow, "_keep", keep)
    monkeypatch.setattr(hold.HistoricalWindow, "open", open_)
    if interruption == "store_busy":
        assert walk() == ("workspace_wait", "custody_unreadable")
    else:
        with pytest.raises(RuntimeError, match="the pass ended midway"):
            walk()
    record, addresses = window_rows()
    assert record.get("opening") is True and addresses == {address for _, address in kept[:2]}, (record, addresses)
    assert kept[2][1] not in addresses and not w.engine.deletes
    assert walk()[0] == "removed" and w.engine.deletes == [X] and q.is_dir()
    [(record, addresses)] = opened
    assert "opening" not in record and addresses == live, (record, addresses)
    assert max(Counter(id(txn) for txn, _address in kept).values()) <= 2, kept


def _second_write_fails(monkeypatch, set_name):
    """Fail the first row of a second write of matches (``same``) to ``set_name``, as a pass ending midway between two
    writes of one answer; ``[(write, key)]`` of the rows put, the failed one included."""
    from ouroboros import store

    put, writes = store.Txn.put_row, []

    def interrupted(txn, name, identity, value):
        if name == set_name and isinstance(value, dict) and value.get("same") is True:
            writes.append((txn, identity))
            if len({id(write) for write, _key in writes}) > 1:
                raise store.StoreBusy("the second write of one answer was interrupted")
        return put(txn, name, identity, value)

    monkeypatch.setattr(store.Txn, "put_row", interrupted)
    return writes


def _fail_second_match_row(monkeypatch, set_name):
    """Interrupt after SQLite executed the first match upsert, before the answer can commit."""
    from ouroboros import store

    put, attempted = store.Txn.put_row, []

    def interrupted(txn, name, identity, value):
        if name == set_name and value.get("same") is True:
            attempted.append(identity)
            if len(attempted) == 2:
                raise store.StoreBusy("the second row of one answer was interrupted")
        return put(txn, name, identity, value)

    monkeypatch.setattr(store.Txn, "put_row", interrupted)
    return attempted


@pytest.mark.parametrize("seen", [False, True])
def test_the_window_keeps_one_answers_matches_whole_in_one_write(w, monkeypatch, seen):  # noqa: F811
    """Five matches exceed a read page (two here) but commit once, even over rows already seen by the window.
    Splitting their write lost run-p-3 under interruption; after a spelling change its task's Keep must still hold.
    A later partially written answer rolls back both its matches, preserving the earlier answer."""
    q, walk = _walked(w)
    alias = str(q) + "-spelled-otherwise"
    w.engine.aliases = {alias: str(q)}
    ends, runs = {n: _kept if n == 3 else _finish for n in range(5)}, [f"run-p-{n}" for n in range(5)]
    for n, end in ends.items():
        if seen:
            _bound(w, f"t-p-{n}", alias, f"inv-t-p-{n}", f"run-p-{n}")
        else:
            _ended(w, f"t-p-{n}", alias, f"run-p-{n}", end=end)
    monkeypatch.setattr(hold, "_FACTS_PER_READ", 2)
    with monkeypatch.context() as patch:
        writes = _second_write_fails(patch, hold.HISTORICAL_WINDOWS)
        first = walk()
    for n, end in ends.items() if seen else ():  # the runs end after the window kept them
        _settle(w.root, f"run-p-{n}", f"t-p-{n}")
        end(w.root, f"t-p-{n}")
    w.engine.aliases[alias] = str(w.root / "Other")  # the same spelling now names another folder
    assert walk() == ("workspace_wait", "owner_keep") and w.engine.deletes == [], "run-p-3's Keep still holds"
    assert first == ("workspace_wait", "run_unsettled" if seen else "owner_keep") and w.engine.asked == [(X, alias)]
    lo = hold._window_range(X)[0]
    assert len({id(write) for write, _key in writes}) == 1
    assert [key for _write, key in writes] == [lo + run for run in runs]
    rows = _window(w, X)[1]
    assert {key: value for key, value in rows.items() if value.get("same")} == dict.fromkeys(runs, {"same": True})
    again = str(q) + "-again"
    w.engine.aliases[again] = str(q)
    _ended(w, "t-r", again, "run-r", end=_kept)
    _ended(w, "t-s", again, "run-s", end=_finish)
    with monkeypatch.context() as patch:
        attempted = _fail_second_match_row(patch, hold.HISTORICAL_WINDOWS)
        assert walk() == ("workspace_wait", "custody_unreadable")
    assert attempted == [lo + "run-r", lo + "run-s"]
    assert _window(w, X)[1] == rows, "the partial answer rolled back, the older answer survived"
    assert walk() == ("workspace_wait", "owner_keep") and w.engine.asked == [(X, alias), (X, again), (X, again)]
    assert _window(w, X)[1] == {**rows, "run-r": {"same": True}, "run-s": {"same": True}}
    _finish(w.root, "t-p-3", "t-r")
    assert walk()[0] == "removed" and w.engine.deletes == [X] and q.is_dir()


@pytest.mark.parametrize("restart", ["", "fold", "import"])
def test_a_duty_keeps_one_answers_matches_whole_in_one_write(x, monkeypatch, tmp_path, restart):
    """The ordinary duty retains the same per-run matches on the current store, fold and import paths. A failed later
    transaction adds no match or forensic event. Withdrawn Keeps still permit exactly one release."""
    import shutil

    from ouroboros import store_import

    for n in range(5):
        _ended(x, f"t-p-{n}", x.alias, f"run-p-{n}", end=_kept if n == 3 else _finish)
    monkeypatch.setattr(hold, "_FACTS_PER_READ", 2)
    emit, matches = custody.emit, []

    def writing(drive, kind, payload, **kwargs):  # a second write of the same answer would lose matches
        if kind == current.USE_MATCHED:
            matches.append(payload)
            if len(matches) > 1:
                return False
        return emit(drive, kind, payload, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(custody, "emit", writing)
        _sweep(x)
    runs = [f"run-p-{n}" for n in range(5)]
    rows = [{"run_id": run, "same": True} for run in runs]
    if restart == "fold":
        custody._CUSTODY.clear()
        assert current.rebuild(x.root, replace=True) > 0
    if restart == "import":
        store_import.export_facts(x.root)
        clone = tmp_path / "reimported"
        for relative in ("logs", "task_results", "state/obligations"):
            shutil.copytree(x.root / relative, clone / relative)
        assert store_import.ensure_current_store(clone, with_children=False)["status"] == "completed"
        x.root = clone
    x.engine.aliases = {x.alias: x.other}  # the same spelling now names another folder
    _sweep(x)
    assert x.engine.deletes == [] and _owed(x.root) == [X], "run-p-3's Keep still holds X"
    assert x.engine.asked == [(X, x.alias)] and [use for use in _uses(x) if use.get("same")] == rows
    assert [match["matched_runs"] for match in matches] == [runs]
    again = x.root_x + "-again"
    x.engine.aliases[again] = x.root_x
    _ended(x, "t-r", again, "run-r", end=_kept)
    _ended(x, "t-s", again, "run-s", end=_finish)
    history = _rows(x.root, current.USE_MATCHED)
    with monkeypatch.context() as patch:
        attempted = _fail_second_match_row(patch, current._USES)
        _sweep(x)
    assert attempted == [KEY + "\nrun:run-r", KEY + "\nrun:run-s"]
    assert x.engine.deletes == [] and [use for use in _uses(x) if use.get("same")] == rows
    assert _rows(x.root, current.USE_MATCHED) == history
    _sweep(x)
    assert x.engine.asked == [(X, x.alias), (X, again), (X, again)]
    assert [use for use in _uses(x) if use.get("same")] == [
        *rows, {"run_id": "run-r", "same": True}, {"run_id": "run-s", "same": True}]
    _finish(x.root, "t-p-3", "t-r")
    for _ in range(2):
        _sweep(x)
    assert x.engine.deletes == [X] and not _owed(x.root) and _uses(x) is None
    assert (Path(x.root_x) / "work.txt").read_text(encoding="utf-8") == "kept"


@pytest.mark.parametrize("schema", ["projected", "unmigrated"])
def test_every_page_an_observation_reads_seeks_a_range_and_stops_at_its_limit(x, monkeypatch, schema):
    """The history an observation pages outside the route lock: a duty's uses (``_pages``) and the runs at the exact
    root no projected column names (``_legacy_at_root``: by the partial index, or by the table's key on a drive this
    boot has not migrated). Each page seeks an index range and stops at its limit: no read scans or sorts the whole
    set, however long it grew."""
    from ouroboros import store, store_hot_facts

    if schema == "unmigrated":  # the passive read of a drive below the projected column's schema
        monkeypatch.setattr(store_hot_facts, "WORKSPACE_VERSION", 10 ** 6)
    statements = _traced(monkeypatch)
    hold._pages(x.root, current._USES, *current._use_range(KEY))
    hold._legacy_at_root(x.root, x.root_x, X)
    reads = [sql for sql in statements if sql.lstrip().upper().startswith("SELECT") and " LIMIT " in sql]
    with store.open_store(x.root, write=False) as txn:
        plans = {sql: [step[-1] for step in txn.conn.execute("EXPLAIN QUERY PLAN " + sql)] for sql in reads}
    assert len(plans) == 2, plans
    for sql, plan in plans.items():
        assert any(step.startswith("SEARCH") for step in plan), (sql, plan)
        assert not any(step.startswith(("SCAN obligations", "SCAN custody_runs")) or "TEMP B-TREE" in step
                       for step in plan), (sql, plan)
    indexes = " ".join(step for plan in plans.values() for step in plan)
    assert ("custody_workspace_underived" in indexes) is (schema == "projected"), plans
