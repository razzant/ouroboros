"""The alarm clock of Background Consciousness (redesign P2): ``tick`` decides WHEN an
ordinary Main turn starts on its own; the wake's RUNNING row under the conversation lane (or a
disclosed inline executor's registered actor) is the only liveness truth; nothing but the
schedule moves the next wake (#1603); a wake's own finish never re-arms it. The clock admits
with a placeholder and the facts only its process holds; the carrier's first step renders and
binds the observation, and the accepted boundary reaches the clock with the wake's pooled
terminal (owner decision 1A). The lane that runs the turn is pinned in
``test_consciousness_wake_lane.py``.
"""

from __future__ import annotations

import datetime
import itertools
import json
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import consciousness as clock_module
from ouroboros import dialogue_store
from ouroboros.consciousness import (
    ARCHIVED_INBOX_REL,
    INTERVAL_STATE_KEY,
    LAST_SKIP_STATE_KEY,
    LAST_WAKE_STATE_KEY,
    LEGACY_INBOX_REL,
    NEXT_WAKE_STATE_KEY,
    BackgroundConsciousness,
)
from supervisor.active_activity import get_direct_activity_registry
from tests._store_shared import seed_result

T0 = 1_800_000_000.0


def _iso(ts):
    return clock_module._iso(ts)
FLOOR, CEILING, DEFAULT = 900, 14400, 3300
WEEK, RETRY = 7 * 86400, 4 * 3600
AVAILABLE = {"status": "available", "limit_usd": 20.0, "settled_usd": 2.5, "accounted_usd": 2.5,
             "remaining_usd": 17.5, "resets_at": "", "unknown_unmetered": 0}


@pytest.fixture
def clock(monkeypatch, tmp_path):
    """A constructed alarm clock over an in-memory runtime state and a stubbed lane.

    The stub admits as ``worker_chat_lane.handle_wake_direct`` does: the clock's binder runs once the
    wake has its id, the RUNNING row under the conversation lane is the wake's custody
    (``consciousness_carriers.queued_wakes``), and the server renders nothing. The carrier's first
    step (``consciousness_wake.prepare_wake`` over the clock's ``_wake_prepare`` facts) then runs in
    place, so ``launch["text"]`` is the rendered observation and ``launch["task"]`` the prepared task,
    while ``launch["admitted_text"]`` is the clock's placeholder. ``clock.finish(task_id, ok)`` is the
    wake's pooled terminal as the task_done handler delivers it (``finish_pooled_wake`` over the
    carrier's terminal row, then the row's release); the lane calls no finish callback.
    """
    from supervisor import queue, state, workers
    from supervisor.consciousness_carriers import finish_pooled_wake
    from ouroboros.consciousness_wake import prepare_wake
    from ouroboros.task_carrier import EXECUTOR_WORKER, LANE_CONVERSATION
    from ouroboros.task_results import write_task_result
    from tests._store_shared import read_result, result_exists

    store = {"bg_consciousness_enabled": True, "owner_chat_id": 7}
    monkeypatch.setattr(state, "load_state", lambda: dict(store))

    def update_state(mutator, **_kwargs):
        mutator(store)
        return dict(store)

    monkeypatch.setattr(state, "update_state", update_state)
    monkeypatch.setenv("OUROBOROS_BG_WAKEUP_MIN", str(FLOOR))
    monkeypatch.setenv("OUROBOROS_BG_WAKEUP_MAX", str(CEILING))
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_AUTONOMY", "act")
    monkeypatch.setenv("OUROBOROS_PER_TASK_COST_USD", "50")
    monkeypatch.delenv("OUROBOROS_CONSCIOUSNESS_MAX_TASKS", raising=False)
    (tmp_path / "logs").mkdir()
    (tmp_path / "repo" / "prompts").mkdir(parents=True)
    (tmp_path / "repo" / "prompts" / "CONSCIOUSNESS.md").write_text(
        "[Wake-up · {reason}] since {last_wake_ago}: {events} level={level} withheld={withheld_tools} "
        "spent={spent_usd}/{daily_usd} running={running}/{max_tasks} interval={interval} line={level_line}",
        encoding="utf-8")
    running: dict = {}
    pending: list = []
    for module in (workers, queue):  # the pool the clock reads its own wake from
        monkeypatch.setattr(module, "RUNNING", running)
        monkeypatch.setattr(module, "PENDING", pending)
    launches: list = []
    receipt = {"admitted": True, "task_id": "wake0001", "reason": ""}

    def handle_wake_direct(chat_id, text, task_metadata, on_finished=None, bind_input=None, *, admit_if_current=None):
        launch = {"chat_id": chat_id, "text": text, "admitted_text": text, "metadata": task_metadata,
                  "on_finished": on_finished}
        launches.append(launch)
        if not receipt.get("admitted"):
            return dict(receipt)
        task = {"id": receipt["task_id"], "type": "task", "chat_id": chat_id, "text": text, "_is_direct_chat": True,
                "metadata": dict(task_metadata)}
        if bind_input is not None:  # the real lane binds once the wake has its id, before its row exists
            bind_input(task)
        def admit():
            task["_execution_owner"] = {"kind": "direct", "lane": LANE_CONVERSATION, "executor": EXECUTOR_WORKER}
            meta = {"task": dict(task), "worker_id": 90, "attempt": 1, "lane": LANE_CONVERSATION,
                    "started_at": time.time(), "last_heartbeat_at": time.time()}
            running[task["id"]] = meta
            return meta
        if (admit() if admit_if_current is None else admit_if_current(admit)) is None:
            return {"admitted": False, "task_id": "", "reason": "wake_preparation_changed"}
        launch["task"], launch["prepare"] = task, dict(task.get("_wake_prepare") or {})
        try:
            prepare_wake(task, tmp_path)  # the carrier's first step (worker_chat_lane.prepare_conversation_task)
        except Exception:
            task.pop("_wake_prepare", None)  # the admitted text stays the wake's only input
        launch["text"] = task["text"]
        return dict(receipt)

    def finish(task_id, ok, *, alarm=None, **fields):
        """The pooled terminal: the carrier's row (unless the test wrote one), the clock's settlement, the release."""
        launch = next((entry for entry in launches if (entry.get("task") or {}).get("id") == task_id), None)
        task = (launch or {}).get("task") or {}
        if launch is not None and not result_exists(tmp_path, task_id):
            write_task_result(tmp_path, task_id, "completed" if ok else "failed", chat_id=7, _is_direct_chat=True,
                              metadata=task.get("metadata") or {}, execution_owner=task.get("_execution_owner"),
                              **fields)
        row = read_result(tmp_path, task_id) or {}
        finish_pooled_wake(SimpleNamespace(consciousness=alarm or clock), task_id, row, dict(task))
        running.pop(task_id, None)

    monkeypatch.setattr(workers, "handle_wake_direct", handle_wake_direct)
    monkeypatch.setattr(clock_module, "allowance_window", lambda root, now=None, **_display_read: dict(AVAILABLE))
    monkeypatch.setattr("supervisor.queue.live_consciousness_roots", lambda: [
        {"task_id": "root", "title": "Root", "consciousness_cause": "started"}])
    get_direct_activity_registry().clear()
    # The server's own reader (``owner_chat_of``): the bound chat, None for a known empty slot, an unknown one raises.
    clock = BackgroundConsciousness(tmp_path, tmp_path / "repo", lambda: clock_module.owner_chat_of(dict(store)), now=T0)
    yield SimpleNamespace(clock=clock, store=store, launches=launches, receipt=receipt, root=tmp_path,
                          running=running, finish=finish)
    get_direct_activity_registry().clear()


def _events(root):
    path = root / "logs" / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def _register(task_id, *, initiator=""):
    actor = SimpleNamespace(_busy=True, _current_task_id=task_id, _accepting_owner_messages=True,
                            _current_task_metadata={"initiator": initiator, "wake_cause": "own_clock"} if initiator else {},
                            _current_chat_id=7, _current_task_text="x", _task_started_ts=T0)
    return get_direct_activity_registry().register(task_id, 7, actor=actor)


# --- boot -----------------------------------------------------------------------


def test_headline_while_the_launched_own_wake_runs(clock, monkeypatch):
    from ouroboros import consciousness_view as view

    due = clock.clock.next_wake_at
    assert clock.clock.tick(now=due + 1) == "launched"
    assert set(clock.running) == {"wake0001"}  # the lane's RUNNING row is the wake's liveness
    monkeypatch.setattr(view, "time", SimpleNamespace(time=lambda: due + 120))
    snapshot = clock.clock.status_snapshot()
    assert snapshot["live_wake_task_id"] == "wake0001"
    assert snapshot["next_wake_at"] == _iso(due)
    described = view.describe_consciousness_state(snapshot, True)
    assert described["status"] == "thinking"
    assert described["detail"] == "Wake-up wake0001 is running."


def test_status_details_and_launch_use_only_stored_places(clock, monkeypatch):
    from ouroboros import consciousness_view as view, places

    place = places.connect_place(clock.root, connector="bridge", provider="chat", label="Research room")
    places.edit_place(clock.root, place.place_id, "add_note", author="owner", text="Watch releases.")
    reads = []

    def forbidden(*args, **kwargs):
        pytest.fail("status and launch must not discover connectors or reread the allowance")

    for target in ("ouroboros.skill_loader.discover_skills", "ouroboros.place_projection.place_declarations",
                   "ouroboros.place_projection.migration_problems", "ouroboros.consciousness_allowance.allowance_window"):
        monkeypatch.setattr(target, forbidden)

    # The launch's one brief read of the stores for the places: open turns and the newest arrival, from the room index.
    asked = []

    def brief_facts(root, rows, full=True):
        assert full is False, "status and launch must not read activity"
        asked.append(full)
        return {place.place_id: {"rooms": [
            {"room_chat_id": 123, "unanswered_count": 1, "last_at": "2027-01-15T11:00:00Z"},
            {"room_chat_id": 124, "unanswered_count": 2, "last_at": "2027-01-15T12:00:00Z"}]} for place in rows}
    monkeypatch.setattr("ouroboros.place_arrivals.place_facts", brief_facts)
    original = view.place_views

    def project(*args, **kwargs):
        result = original(*args, **kwargs)
        reads.append(result)
        return result

    monkeypatch.setattr(view, "place_views", project)
    window = {**AVAILABLE, "spend_by_cause": [{"cause": "place:" + place.place_id, "usd": 1.25, "unmetered_calls": 0}]}
    monkeypatch.setattr(clock_module, "allowance_window", lambda *a, **kw: window)
    snapshot = clock.clock.status_snapshot()
    assert snapshot["places_brief"] == [{"place_id": place.place_id, "label": "Research room", "state": "active"}]
    assert len(reads) == 1 and reads[0][0]["spent_24h_usd"] == 1.25
    assert reads[0][0]["notes"][0]["note_id"]
    assert not {"icon", "readiness", "account_candidates"} & reads[0][0].keys()
    reads.clear()
    panel = clock.clock.details_snapshot(True)
    assert len(reads) == 1 and "places" not in panel
    assert asked == [], "a state read opens no store for the places: it walked every captured room for a number no one read"
    clock.root.joinpath("repo/prompts/CONSCIOUSNESS.md").write_text(
        "Places: {places}", encoding="utf-8")
    assert clock.clock.tick(clock.clock.next_wake_at) == "launched"
    text = clock.launches[-1]["text"]
    assert f"Research room [{place.place_id}]: active; open turns: 3; rooms: 2" in text
    assert len(asked) == 1 and reads[-1][0]["last_activity_at"] == "2027-01-15T12:00:00Z"
    assert "note (owner): Watch releases." in text and "a place's rooms: configure_presence(action='inspect'," in text


@pytest.mark.parametrize("captured", [True, False])
def test_wake_identity_uses_its_own_root_not_configured_root(clock, monkeypatch, captured):
    from ouroboros import places
    from tests.test_place_arrivals import seed_identity_arrival

    other_root = clock.root / "other-installation"
    for root, label in [(clock.root, "Wake mailbox"), (other_root, "Other mailbox")]:
        place = places.connect_place(root, place_id="mail", connector="bridge", provider="mail", account_id="account")
        if root == other_root or captured:
            seed_identity_arrival(root, place, {"sends_as": {"id": "writer", "label": label, "kind": "user"}})
    monkeypatch.setattr("ouroboros.config.DATA_DIR", other_root)
    clock.root.joinpath("repo/prompts/CONSCIOUSNESS.md").write_text("Places: {places}", encoding="utf-8")

    assert clock.clock.tick(clock.clock.next_wake_at) == "launched"
    launch = clock.launches[-1]
    for text in (launch["text"], launch["task"]["text"]):
        assert ("writes as Wake mailbox" in text) is captured
        assert "Other mailbox" not in text
        assert ("writes as" in text) is captured


def test_boot_floor_never_wakes_in_the_first_second(clock):
    """An overdue persisted next_wake_at is pushed past now + floor; a later one is kept."""
    assert clock.clock.next_wake_at == T0 + FLOOR
    clock.store[NEXT_WAKE_STATE_KEY] = T0 + 5000
    later = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: 7, now=T0)
    assert later.next_wake_at == T0 + 5000
    assert later.enabled is True


def test_boot_restores_the_previous_wake_boundary_for_context_since_window(clock):
    clock.store[LAST_WAKE_STATE_KEY] = T0 - 3600
    later = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: 7, now=T0)
    assert later.status_snapshot()["last_wake_at"].startswith("2027-")
    assert later._last_wake_at == T0 - 3600


def test_boot_discloses_invalid_wake_boundary_and_uses_process_start(caplog, clock):
    for raw in ("not-a-timestamp", "NaN", "Infinity", T0 + 3600):
        clock.store[LAST_WAKE_STATE_KEY] = raw
        with caplog.at_level("WARNING"):
            later = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: 7, now=T0)
        assert later._last_wake_at == 0.0
    assert any("invalid persisted last wake boundary" in record.message for record in caplog.records)


def _chat_row(**row):
    """A chat row the dialogue writers would have stored, in the canonical store."""
    return dialogue_store.append(row.pop("root"), "chat", row)


def _observed(clock):
    """The last launched wake's observation as its bound source stores it: every event line whole (its text
    counts my human's words, which my view holds)."""
    from ouroboros.artifacts import read_actor_source_bytes

    source = clock.launches[-1]["task"]["metadata"]["wake_observation"]["source"]
    return read_actor_source_bytes(clock.root, source["task_id"], source).decode("utf-8")


def test_restored_boundary_reaches_the_launched_wake_text(clock):
    """Without an accepted observation boundary yet, the first window starts at the last wake."""
    clock.store[LAST_WAKE_STATE_KEY] = T0 - 3600
    (clock.root / "task_results").mkdir()
    seed_result(clock.root, "settled", {
        "task_id": "settled", "status": "completed", "updated_at": _iso(T0 - 1800),
        "ts": _iso(T0 - 1800), "description": "settled before restart", "_schema_version": 1,
    })
    _chat_row(root=clock.root, ts=_iso(T0 - 7200), direction="system", type="task_summary", task_id="older",
              status="completed")
    _chat_row(root=clock.root, ts=_iso(T0 - 1800), direction="system", type="task_summary", task_id="settled",
              status="completed")
    later = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: 7, now=T0)
    assert later.tick(T0 + FLOOR + 1) == "launched"
    assert "- task settled Done" in clock.launches[-1]["text"]
    assert "older" not in clock.launches[-1]["text"]
    assert "no wake since this process started" not in clock.launches[-1]["text"]


def test_an_accepted_wake_advances_the_observation_boundary_and_a_refused_one_does_not(clock):
    from ouroboros.consciousness import OBSERVATION_STATE_KEY

    _chat_row(root=clock.root, ts=_iso(T0 + 5), direction="in", chat_id=1, source="web", text="first")
    clock.receipt.update({"admitted": False, "task_id": "", "reason": "budget_exhausted"})
    assert clock.clock.tick(T0 + FLOOR + 1) == "rejected:budget_exhausted"
    assert OBSERVATION_STATE_KEY not in clock.store  # a refused launch consumed nothing
    clock.receipt.update({"admitted": True, "task_id": "wake0001", "reason": ""})
    clock.clock._next_wake_at = T0 + FLOOR + 2
    assert clock.clock.tick(T0 + FLOOR + 2) == "launched"
    assert clock.launches[-1]["admitted_text"] == "[Wake-up · heartbeat]"  # the clock admits a placeholder
    assert '] first' in _observed(clock)  # the refused window is observed again, whole, by the carrier
    assert "1 owner message (counted, not listed: my view holds the words)" in clock.launches[-1]["text"]
    # The carrier bound the observation to the admitted wake before its turn could run, and accepted
    # the boundary on the task; the clock persists nothing until the wake's terminal carries it.
    bound = clock.launches[-1]["task"]["metadata"]["wake_observation"]
    assert bound["composition"] == {"owner_message": 1} and bound["source"]["sha256"]
    accepted = bound["accepted_boundary"]
    # The boundary is the chain coordinate the next row takes (the file size, when the chain was a file).
    assert accepted["task_id"] == "wake0001" and accepted["upper"] == dialogue_store.stream_end(clock.root, "chat")
    assert OBSERVATION_STATE_KEY not in clock.store
    # A line appended while that wake runs — stamped even before its capture — reaches the next wake.
    _chat_row(root=clock.root, ts=_iso(T0 + 10), direction="in", chat_id=1, source="web", text="second")
    clock.finish("wake0001", True)
    assert clock.store[OBSERVATION_STATE_KEY] == accepted  # persisted at the terminal, from the terminal row
    clock.receipt["task_id"] = "wake0002"
    clock.clock._next_wake_at = T0 + 2 * FLOOR
    assert clock.clock.tick(T0 + 2 * FLOOR) == "launched"
    observed = _observed(clock)
    assert '] second' in observed and '] first' not in observed


def test_a_refused_wake_consumes_no_transition_and_the_admitted_one_persists_observed_identities(clock):
    """The accepted boundary carries the task-result transition state beside the chat position:
    a child that settles with no chat row is reported by the next ADMITTED wake, not lost to a
    refused one. The complete inventory lives in the accepted transition chain."""
    from ouroboros.consciousness import OBSERVATION_STATE_KEY
    from ouroboros.consciousness_transitions import read_chain

    (clock.root / "task_results").mkdir()
    row = {"task_id": "kid", "status": "running", "ts": _iso(T0 - 100), "updated_at": _iso(T0 - 100),
           "_schema_version": 1, "metadata": {}, "description": "child work"}
    seed_result(clock.root, "kid", row)
    assert clock.clock.tick(T0 + FLOOR + 1) == "launched"
    accepted = clock.launches[-1]["task"]["metadata"]["wake_observation"]["accepted_boundary"]["transition_chain"]
    inventory = read_chain(clock.root, accepted).state
    assert inventory["inventory"] == {"kid": []} and inventory["scan_at"] == _iso(T0 + FLOOR + 1)
    seed_result(clock.root, "kid", {**row, "status": "failed", "updated_at": _iso(T0 + FLOOR + 50)})  # the orphan sweep
    clock.finish("wake0001", True)
    assert clock.store[OBSERVATION_STATE_KEY]["transition_chain"] == accepted  # the terminal carried the accepted identities
    clock.receipt.update({"admitted": False, "task_id": "", "reason": "budget_exhausted"})
    clock.clock._next_wake_at = T0 + 2 * FLOOR
    assert clock.clock.tick(T0 + 2 * FLOOR) == "rejected:budget_exhausted"
    assert clock.store[OBSERVATION_STATE_KEY]["transition_chain"] == accepted
    clock.receipt.update({"admitted": True, "task_id": "wake0002", "reason": ""})
    clock.clock._next_wake_at = T0 + 3 * FLOOR
    assert clock.clock.tick(T0 + 3 * FLOOR) == "launched"
    assert "- task kid Stopped (cut off, nobody stopped it), completion time not recorded" in clock.launches[-1]["text"]
    clock.finish("wake0002", True)
    # The carried wake's own terminal row is a transition like any task's.
    chain = read_chain(clock.root, clock.store[OBSERVATION_STATE_KEY]["transition_chain"])
    assert set(chain.state["inventory"]) == {"kid", "wake0001"}


@pytest.mark.parametrize('failure', ['write', 'corrupt_previous', 'missing_previous'])
def test_inventory_source_failure_never_advances_accepted_boundary(clock, monkeypatch, failure):
    from ouroboros import artifacts, chat_chain
    from ouroboros.consciousness import OBSERVATION_STATE_KEY
    from ouroboros.consciousness_transitions import CHAIN_REL

    _chat_row(root=clock.root, ts=_iso(T0 + 1), direction='in', chat_id=1, source='web', text='first')
    assert clock.clock.tick(T0 + FLOOR + 1) == 'launched'
    clock.finish('wake0001', True)
    accepted = clock.store[OBSERVATION_STATE_KEY]
    path = clock.root / CHAIN_REL / f"{accepted['transition_chain']['link']}.json"
    original = path.read_bytes()
    _chat_row(root=clock.root, ts=_iso(T0 - 100), direction='in', chat_id=1, source='web', text='late old row')
    clock.receipt['task_id'] = 'wake0002'
    with monkeypatch.context() as fault:
        if failure == 'corrupt_previous':
            path.write_bytes(b'corrupt')
        elif failure == 'missing_previous':
            path.unlink()
        elif failure == 'write':
            fault.setattr(chat_chain, 'retain_memory_source', lambda *a, **kw: (_ for _ in ()).throw(OSError('write failed')))
        else:
            read = artifacts.read_actor_source_bytes
            fault.setattr(artifacts, 'read_actor_source_bytes', lambda root, task, ref: read(root, task, ref)
                          if task == 'wake0001' else b'bad readback')
        clock.clock._next_wake_at = T0 + 2 * FLOOR
        assert clock.clock.tick(T0 + 2 * FLOOR) == 'launched'
        if failure in {'corrupt_previous', 'missing_previous'}:
            assert 'unreadable_transition_source' in clock.launches[-1]['text']
        assert 'accepted_boundary' not in clock.launches[-1]['task']['metadata']['wake_observation']
        clock.finish('wake0002', True)  # its terminal carries no accepted boundary: nothing advances
        assert clock.store[OBSERVATION_STATE_KEY] == accepted
    path.write_bytes(original)
    clock.receipt['task_id'] = 'wake0003'
    clock.clock._next_wake_at = T0 + 3 * FLOOR
    assert clock.clock.tick(T0 + 3 * FLOOR) == 'launched'
    assert 'late old row' in _observed(clock)
    clock.finish('wake0003', True)
    assert clock.store[OBSERVATION_STATE_KEY] != accepted


@pytest.mark.parametrize('version', [1, 2])
def test_inline_inventory_migrates_to_a_base_of_the_transition_chain(clock, version):
    """An inline inventory (v1, a late-review wake of a closed task left with the acceptance
    machine; or v2) migrates to a base of the transition chain the boundary names; the migration stays."""
    from ouroboros import consciousness_wake as wake
    from ouroboros.consciousness import OBSERVATION_STATE_KEY
    from ouroboros.consciousness_transitions import read_chain
    from tests.test_consciousness_wake import _write

    _write(clock.root, 'old', status='completed', ts=_iso(T0 - 86400))
    prior = wake.observe_wake(clock.root, boundary=None, since=T0 - 10, now=T0).boundary
    if version == 1:
        prior['transitions'] = {'version': 1, 'inventory': {}, 'observed': [], 'scan_at': _iso(T0)}
    clock.store[OBSERVATION_STATE_KEY] = prior
    assert clock.clock.tick(T0 + FLOOR + 1) == 'launched'
    assert ('task old Done' in clock.launches[-1]['text']) is (version == 1)
    clock.finish('wake0001', True)
    accepted = clock.store[OBSERVATION_STATE_KEY]
    chain = read_chain(clock.root, accepted['transition_chain'])
    assert 'transitions' not in accepted and accepted['transition_chain']['version'] == 3
    assert len(chain.names) == 1 and set(chain.state['inventory']) == {'old'}  # one base, the whole state


def test_a_wake_that_could_not_read_the_chat_leaves_its_messages_to_the_next_one(clock, monkeypatch):
    """A busy store, or an older archive still being imported: the wake's boundary holds no chat position, so the time
    the next wake starts from must not pass what nobody read."""
    from ouroboros import consciousness_wake as wake
    from ouroboros.consciousness import OBSERVATION_BOOTSTRAP_STATE_KEY, OBSERVATION_STATE_KEY
    from ouroboros.store import StoreBusy

    _chat_row(root=clock.root, ts=_iso(T0 + 1), direction='in', chat_id=1, source='web', text='before the first wake')
    with monkeypatch.context() as fault:
        fault.setattr(wake, '_chat_window', lambda *_a, **_k: (_ for _ in ()).throw(StoreBusy('busy')))
        assert clock.clock.tick(T0 + FLOOR) == 'launched'
    clock.finish('wake0001', True)
    assert clock.store[OBSERVATION_STATE_KEY] and clock.store[OBSERVATION_BOOTSTRAP_STATE_KEY] == T0
    clock.receipt['task_id'] = 'wake0002'
    assert clock.clock.tick(clock.clock.next_wake_at) == 'launched'
    assert 'before the first wake' in _observed(clock)


@pytest.mark.parametrize(("restart", "failure"), [(False, 'readback'), (True, 'write'), (True, 'bootstrap_write')])
def test_first_failed_source_preserves_intervening_events(clock, monkeypatch, failure, restart):
    from ouroboros import artifacts, chat_chain
    from ouroboros.consciousness import OBSERVATION_BOOTSTRAP_STATE_KEY, OBSERVATION_STATE_KEY
    from tests.test_consciousness_wake import _write

    _chat_row(root=clock.root, ts=_iso(T0 - 1), direction='in', chat_id=1, source='web', text='before bootstrap')
    with monkeypatch.context() as fault:
        if failure in {'write', 'bootstrap_write'}:
            fault.setattr(chat_chain, 'retain_memory_source', lambda *a, **kw: (_ for _ in ()).throw(OSError('write failed')))
        else:
            fault.setattr(artifacts, 'read_actor_source_bytes', lambda *a, **kw: b'bad readback')
        if failure == 'bootstrap_write':
            from supervisor import state

            update = state.update_state

            def fail_bootstrap(mutator):
                staged = dict(clock.store)
                mutator(staged)
                if OBSERVATION_BOOTSTRAP_STATE_KEY in staged:
                    raise OSError('bootstrap write failed')
                return update(mutator)

            fault.setattr(state, 'update_state', fail_bootstrap)
        assert clock.clock.tick(T0 + FLOOR) == 'launched'
        assert not clock.store.get(OBSERVATION_STATE_KEY)
    event_at, finish_at = T0 + FLOOR + 1, T0 + FLOOR + 2
    _chat_row(root=clock.root, ts=_iso(event_at), direction='in', chat_id=1, source='web', text='during first wake')
    _write(clock.root, 'intervening', status='completed', ts=_iso(event_at), updated_at=_iso(event_at))
    monkeypatch.setattr(clock_module.time, 'time', lambda: finish_at)
    clock.finish('wake0001', not restart)
    assert not clock.store.get(OBSERVATION_STATE_KEY)  # the failed source rode no accepted boundary to the clock
    assert clock.store[OBSERVATION_BOOTSTRAP_STATE_KEY] == T0  # nothing accepted: the bootstrap stays
    alarm = BackgroundConsciousness(clock.root, clock.root / 'repo', lambda: 7, now=finish_at + 1) if restart else clock.clock
    clock.receipt['task_id'] = 'wake0002'
    assert alarm.tick(alarm.next_wake_at) == 'launched'
    assert 'during first wake' in _observed(clock)
    assert 'task intervening Done' in clock.launches[-1]['text']
    assert 'before bootstrap' not in _observed(clock)
    clock.finish('wake0002', True, alarm=alarm)
    assert clock.store[OBSERVATION_STATE_KEY]
    # An accepted boundary moves the bootstrap to its capture: a body without the chain reader starts there.
    captured = clock_module.parse_deadline_ts(clock.store[OBSERVATION_STATE_KEY]['captured_at']).timestamp()
    assert clock.store[OBSERVATION_BOOTSTRAP_STATE_KEY] == captured == alarm._observation_bootstrap_since > T0
    clock.receipt['task_id'] = 'wake0003'
    assert alarm.tick(alarm.next_wake_at + DEFAULT) == 'launched'
    assert 'during first wake' not in _observed(clock)
    assert 'task intervening Done' not in clock.launches[-1]['text']


def test_full_inventory_moves_out_of_hot_state_without_forgetting_closed_tasks(clock):
    from ouroboros.consciousness import OBSERVATION_STATE_KEY
    from ouroboros.consciousness_transitions import read_chain
    from ouroboros.task_results import write_task_result

    for index in range(160):
        write_task_result(clock.root, f'closed-{index}', 'completed', ts=_iso(T0 - 86400))
    assert clock.clock.tick(T0 + FLOOR + 1) == 'launched'
    clock.finish('wake0001', True)
    accepted = clock.store[OBSERVATION_STATE_KEY]
    assert len(json.dumps(accepted)) < 1800
    assert len(read_chain(clock.root, accepted['transition_chain']).state['inventory']) == 160
    write_task_result(clock.root, 'new-old', 'completed', ts=_iso(T0 - 86400))
    clock.receipt['task_id'] = 'wake0002'
    clock.clock._next_wake_at = T0 + 2 * FLOOR
    assert clock.clock.tick(T0 + 2 * FLOOR) == 'launched'
    assert 'new-old Done' in clock.launches[-1]['text']
    assert 'closed-0 Done' not in clock.launches[-1]['text']
    clock.finish('wake0002', True)
    clock.receipt['task_id'] = 'wake0003'
    clock.clock._next_wake_at = T0 + 3 * FLOOR
    assert clock.clock.tick(T0 + 3 * FLOOR) == 'launched'
    assert 'new-old Done' not in clock.launches[-1]['text']


def test_legacy_inbox_is_archived_once_without_being_read(clock):
    inbox = clock.root / LEGACY_INBOX_REL
    inbox.parent.mkdir(parents=True, exist_ok=True)
    inbox.write_bytes(b'{"op":"enqueue"\n not json at all\n')
    BackgroundConsciousness(clock.root, clock.root / "repo", lambda: 7, now=T0)
    assert not inbox.exists()
    assert (clock.root / ARCHIVED_INBOX_REL).read_bytes() == b'{"op":"enqueue"\n not json at all\n'
    # A second legacy file (an older archive already there) gets its own name, nothing is overwritten.
    inbox.write_bytes(b"second")
    BackgroundConsciousness(clock.root, clock.root / "repo", lambda: 7, now=T0 + 1)
    assert (clock.root / ARCHIVED_INBOX_REL).read_bytes().startswith(b'{"op":"enqueue"')
    assert (clock.root / "archive" / f"consciousness_observations_{int(T0 + 1)}.jsonl").read_bytes() == b"second"


# --- tick branches ----------------------------------------------------------------


def test_disabled_clock_does_nothing(clock):
    clock.clock.stop()
    assert clock.clock.tick(T0 + FLOOR + 1) == "disabled"
    assert clock.launches == []


def test_not_due_before_next_wake_at(clock):
    assert clock.clock.tick(T0 + FLOOR - 1) == "not_due"
    assert clock.launches == []


@pytest.mark.parametrize("carrier", ["lane_row", "inline_actor"])
def test_a_live_own_wake_defers_the_wake(clock, carrier):
    if carrier == "lane_row":  # the pool carries it: a RUNNING row under the conversation lane
        clock.running["wakeXYZ"] = {"task": {"id": "wakeXYZ", "chat_id": 7, "metadata": {
            "initiator": "consciousness", "wake_cause": "own_clock"}}, "worker_id": 90, "lane": "conversation"}
    else:  # a disclosed inline executor's registered actor
        _register("wakeXYZ", initiator="consciousness")
    assert clock.clock.tick(T0 + FLOOR + 1) == "wake_live"
    assert clock.clock.status_snapshot()["live_wake_task_id"] == "wakeXYZ"
    assert clock.launches == []


def test_allowance_unknown_skips_with_a_typed_status_and_the_floor(clock, monkeypatch):
    monkeypatch.setattr(clock_module, "allowance_window",
                        lambda root, now=None, **_display_read: {"status": "allowance_unknown", "error": "OSError: ledger"})
    now = T0 + FLOOR + 1
    assert clock.clock.tick(now) == "skipped:allowance_unknown"
    assert clock.clock.next_wake_at == now + FLOOR
    assert clock.store[NEXT_WAKE_STATE_KEY] == now + FLOOR
    snapshot = clock.clock.status_snapshot()
    assert snapshot["last_wake_outcome"] == "skipped:allowance_unknown" and "OSError" in snapshot["last_error"]
    assert [row["reason"] for row in _events(clock.root) if row["type"] == "consciousness_wake_skipped"] == ["allowance_unknown"]
    assert clock.launches == []


def test_allowance_exhausted_skips_until_the_window_frees(clock, monkeypatch):
    from ouroboros.deadline_utils import parse_deadline_ts

    resets_at = "2027-02-01T00:00:00+00:00"
    monkeypatch.setattr(clock_module, "allowance_window", lambda root, now=None, **_display_read: {
        **AVAILABLE, "status": "exhausted", "accounted_usd": 21.0, "remaining_usd": 0.0, "resets_at": resets_at})
    assert clock.clock.tick(T0 + FLOOR + 1) == "skipped:allowance_exhausted"
    assert clock.clock.next_wake_at == parse_deadline_ts(resets_at).timestamp()
    assert clock.clock.status_snapshot()["last_wake_outcome"] == "skipped:allowance_exhausted"
    # A reset instant already in the past (or none: DAILY_USD=0) still waits at least the floor.
    monkeypatch.setattr(clock_module, "allowance_window", lambda root, now=None, **_display_read: {
        **AVAILABLE, "status": "exhausted", "resets_at": ""})
    clock.clock._next_wake_at = T0
    assert clock.clock.tick(T0 + 5) == "skipped:allowance_exhausted"
    assert clock.clock.next_wake_at == T0 + 5 + FLOOR


def test_a_skipped_wake_records_the_allowance_window_it_met(clock, monkeypatch):
    """A46: "did it stop for money?" is answered by the skip itself. Its event and the one overwritten
    ``consciousness_last_skip`` key, written with the next wake time, carry the projection of the window a
    wake's preparation carries (``allowance_fact``); unknown stays null, never 0, and a later ordinary wake
    leaves the newest skip as it was."""
    resets_at = "2027-02-01T00:00:00+00:00"
    causes = [{"cause": "own", "label": "Its own wakes", "usd": 20.4, "unmetered_calls": 2}]
    exhausted = {**AVAILABLE, "status": "exhausted", "settled_usd": 20.4, "remaining_usd": 0.0,
                 "resets_at": resets_at, "unknown_unmetered": 2, "spend_by_cause": causes}
    monkeypatch.setattr(clock_module, "allowance_window", lambda root, now=None, **_display_read: dict(exhausted))
    now = T0 + FLOOR + 1
    assert clock.clock.tick(now) == "skipped:allowance_exhausted"
    met = {"settled_usd": 20.4, "unknown_unmetered": 2, "limit_usd": 20.0, "spend_by_cause": causes, "resets_at": resets_at}
    [event] = [row for row in _events(clock.root) if row["type"] == "consciousness_wake_skipped"]
    assert {key: event[key] for key in ("reason", "next_wake_at", "error", "allowance")} == {
        "reason": "allowance_exhausted", "next_wake_at": resets_at, "error": "", "allowance": met}
    assert clock.store[LAST_SKIP_STATE_KEY] == {"at": _iso(now), "reason": "allowance_exhausted",
                                                "next_wake_at": resets_at, "error": "", "allowance": met}
    assert clock.store[NEXT_WAKE_STATE_KEY] == clock.clock.next_wake_at
    # An unreadable ledger: the configured limit is known, the spend is not.
    monkeypatch.setattr(clock_module, "allowance_window", lambda root, now=None, **_display_read: {
        "status": "allowance_unknown", "error": "OSError: ledger", "limit_usd": 20.0, "settled_usd": None,
        "accounted_usd": None, "remaining_usd": None, "resets_at": "", "spend_by_cause": None})
    later = now + 10
    clock.clock._next_wake_at = later
    assert clock.clock.tick(later) == "skipped:allowance_unknown"
    skip = clock.store[LAST_SKIP_STATE_KEY]
    assert skip["reason"] == "allowance_unknown" and skip["error"] == "OSError: ledger" and skip["at"] == _iso(later)
    assert skip["allowance"] == {"settled_usd": None, "unknown_unmetered": None, "limit_usd": 20.0,
                                 "spend_by_cause": None, "resets_at": None}
    # The wake that is admitted later is prepared with the same projection, and the skip stays the newest skip.
    monkeypatch.setattr(clock_module, "allowance_window", lambda root, now=None, **_display_read: dict(AVAILABLE))
    clock.clock._next_wake_at = later + 20
    assert clock.clock.tick(later + 20) == "launched"
    assert clock.launches[-1]["prepare"]["window"] == clock_module.allowance_fact(AVAILABLE)
    assert set(clock.launches[-1]["prepare"]["window"]) == set(skip["allowance"])
    assert clock.store[LAST_SKIP_STATE_KEY] == skip


def _spent_window(resets_at, settled=20.4):
    """The ledger as ``allowance_window`` reads it, against whatever daily limit the setting holds now. ``reads``
    are the wake admission's exact reads (the tick's), ``shown`` the status view's display reads."""
    from ouroboros.config import get_consciousness_daily_usd

    def window(root, now=None, **display_read):
        limit = float(get_consciousness_daily_usd())
        (window.shown if display_read.get("forecast") else window.reads).append(now)
        return {**AVAILABLE, "limit_usd": limit, "settled_usd": settled, "accounted_usd": settled,
                "remaining_usd": max(0.0, limit - settled), "resets_at": resets_at,
                "status": "exhausted" if settled >= limit else "available"}

    window.reads, window.shown = [], []
    return window


def test_a_changed_daily_limit_is_checked_at_the_next_tick(clock, monkeypatch):
    """A46 (R2_fable_arch §1 №20): an exhausted allowance waits for its window to free, a time chosen under
    the limit it met; raising the limit in Settings left the clock asleep until that reset. A changed limit
    ends that wait: the same window is checked at the next tick, not a quarter of an hour later, and admits or
    skips again under the new limit. The same limit stays not due, and a not-due tick reads only the settings
    (no ledger, no window)."""
    from ouroboros.deadline_utils import parse_deadline_ts

    resets_at = "2027-02-01T00:00:00+00:00"
    window = _spent_window(resets_at)
    monkeypatch.setattr(clock_module, "allowance_window", window)
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    now = T0 + FLOOR + 1
    assert clock.clock.tick(now) == "skipped:allowance_exhausted"
    assert clock.clock.next_wake_at == parse_deadline_ts(resets_at).timestamp()
    assert clock.clock.tick(now + 60) == "not_due" and len(window.reads) == 1
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "19")  # lowered: still spent, skipped again under it
    skipped = now + 61
    assert clock.clock.tick(skipped) == "skipped:allowance_exhausted"
    assert clock.store[LAST_SKIP_STATE_KEY]["allowance"]["limit_usd"] == 19.0
    assert clock.clock.tick(skipped + 60) == "not_due" and len(window.reads) == 2
    # the status and its line show the time the clock will act on: the reset while the limit stands ...
    from ouroboros import consciousness_view as view

    monkeypatch.setattr(view, "time", SimpleNamespace(time=lambda: skipped + 60))
    assert clock.clock.status_snapshot()["next_wake_at"] == clock_module._iso(parse_deadline_ts(resets_at).timestamp())
    line = view.describe_consciousness_state(clock.clock.status_snapshot(), True)["detail"]
    assert line.endswith(f"next check at {view._clock_of(resets_at)}."), line
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "50")  # raised: due at once, not at the reset
    # ... and says it is due once the limit changed
    assert clock.clock.status_snapshot()["next_wake_at"] == clock_module._iso(skipped)
    line = view.describe_consciousness_state(clock.clock.status_snapshot(), True)["detail"]
    assert line.endswith(f"next check due since {view._clock_of(clock_module._iso(skipped))}."), line
    # The status view read its own display windows, a changed limit included; a tick never read for it.
    assert len(window.shown) >= 2
    assert clock.clock.tick(skipped + 61) == "launched"
    assert clock.launches[-1]["metadata"]["root_cost_ceiling_usd"] == pytest.approx(29.6)


def test_a_money_skip_is_rechecked_after_a_restart_from_its_key(clock, monkeypatch):
    """The skip's time and limit are restored from ``consciousness_last_skip`` when that skip still sets the
    next wake; a limit changed while the app was off still waits for MIN after boot (the boot floor)."""
    resets_at = "2027-02-01T00:00:00+00:00"
    monkeypatch.setattr(clock_module, "allowance_window", _spent_window(resets_at))
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    now = T0 + FLOOR + 1
    assert clock.clock.tick(now) == "skipped:allowance_exhausted"
    restarted = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: clock.store.get("owner_chat_id"),
                                        now=now + 10)
    assert restarted.tick(now + 20 + FLOOR) == "not_due"  # the same limit waits for the reset
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "50")  # changed while the app is off
    booted = now + 30 + FLOOR
    rebooted = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: clock.store.get("owner_chat_id"),
                                       now=booted)
    assert rebooted.tick(booted + 1) == "not_due"
    assert rebooted.tick(booted + FLOOR - 1) == "not_due"
    assert rebooted.tick(booted + FLOOR) == "launched"


@pytest.mark.parametrize("stored", [
    "not a record", {"reason": "allowance_unknown", "next_wake_at": "2027-02-01T00:00:00+00:00"},
    {"reason": "allowance_exhausted", "next_wake_at": "2027-02-01T00:00:00+00:00", "allowance": {"limit_usd": None}},
])
def test_a_restart_restores_no_recheck_from_any_other_record(clock, monkeypatch, stored):
    """Only an exhausted-allowance skip with a known time and limit that set the stored next wake is restored."""
    from ouroboros.deadline_utils import parse_deadline_ts

    clock.store.update({NEXT_WAKE_STATE_KEY: parse_deadline_ts("2027-02-01T00:00:00+00:00").timestamp(),
                        LAST_SKIP_STATE_KEY: stored})
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "50")
    restarted = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: 7, now=T0)
    assert restarted.tick(T0 + FLOOR + 1) == "not_due"


@pytest.mark.parametrize("before", ["allowance_unknown", "owner_chat_unknown", "a finished wake"])
def test_a_changed_limit_rechecks_only_a_money_skip(clock, monkeypatch, before):
    """The other side: a skip for another reason and an ordinary wake keep their time whatever the limit."""
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    now = T0 + FLOOR + 1
    if before == "allowance_unknown":
        monkeypatch.setattr(clock_module, "allowance_window", lambda root, now=None, **_display_read: {
            "status": "allowance_unknown", "error": "OSError: ledger", "limit_usd": 20.0})
        assert clock.clock.tick(now) == "skipped:allowance_unknown"
    elif before == "owner_chat_unknown":
        clock.store["_recovery"] = {"unconfirmed": ["owner_chat_id"]}
        assert clock.clock.tick(now) == "skipped:owner_chat_unknown"
    else:
        assert clock.clock.tick(now) == "launched"
        clock.finish("wake0001", True)
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "50")
    assert clock.clock.tick(clock.clock.next_wake_at - 1) == "not_due"


@pytest.mark.parametrize("slot", ["bound", "known_empty", "read_once", "unconfirmed", "unreadable", "holds_zero"])
def test_a_wake_speaks_in_the_bound_chat_or_main_while_known_empty_and_skips_an_unknown_one(clock, slot):
    """Where a wake speaks is read once and passed to its launch: the bound owner chat, or Main while the slot is
    KNOWN empty (the wake binds nothing; the person's first message does). A binding that cannot be read, or a slot
    that holds no chat, is the disclosed skip ``owner_chat_unknown`` with its reason, never a guessed chat or chat 0
    (``gateway.control._admit_description_task`` places a press by the same known-empty rule)."""
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros import consciousness_view as view
    from supervisor.state import STATE_READ_KEY

    if slot in ("known_empty", "read_once"):
        clock.store["owner_chat_id"] = None
    if slot == "read_once":  # a second read would fail: the launch keeps the destination its tick observed
        answers = iter([None])
        clock.clock._owner_chat_id_fn = lambda: next(answers)
    elif slot == "unconfirmed":
        clock.store["_recovery"] = {"unconfirmed": ["owner_chat_id"]}
    elif slot == "unreadable":
        clock.clock._owner_chat_id_fn = lambda: clock_module.owner_chat_of(
            {**clock.store, STATE_READ_KEY: {"quality": "unavailable", "reason": "primary unreadable"}})
    elif slot == "holds_zero":
        clock.store["owner_chat_id"] = 0
    now = T0 + FLOOR + 1
    outcome = clock.clock.tick(now)
    if slot in ("bound", "known_empty", "read_once"):
        assert outcome == "launched"
        assert [launch["chat_id"] for launch in clock.launches] == [7 if slot == "bound" else WEB_UI_CHAT_ID]
        assert clock.store["owner_chat_id"] == (7 if slot == "bound" else None)  # the wake binds nothing
        return
    why = {"unconfirmed": "the owner chat binding is not confirmed", "holds_zero": "the owner chat slot holds 0",
           "unreadable": "runtime state unavailable: primary unreadable"}[slot]
    assert outcome == "skipped:owner_chat_unknown" and clock.launches == []
    assert clock.clock.next_wake_at == now + FLOOR
    [skipped] = [row for row in _events(clock.root) if row["type"] == "consciousness_wake_skipped"]
    assert (skipped["reason"], skipped["error"]) == ("owner_chat_unknown", why)
    described = view.describe_consciousness_state(clock.clock.status_snapshot(), True)
    assert described["status"] == "owner_chat_unknown"
    assert described["detail"].startswith(f"The owner chat could not be read ({why}); retry ")


def test_the_servers_owner_chat_reader_keeps_bound_known_empty_and_unknown_apart():
    """``owner_chat_of`` is the reader the server hands the clock: a failed read never reads as an empty slot."""
    from supervisor.state import STATE_READ_KEY

    assert clock_module.owner_chat_of({"owner_chat_id": 7}) == 7
    assert clock_module.owner_chat_of({"owner_chat_id": None}) is None
    for st, why in (({"owner_chat_id": 7, STATE_READ_KEY: {"quality": "unavailable", "reason": "primary missing"}},
                     "runtime state unavailable: primary missing"),
                    ({"owner_chat_id": None, "_recovery": {"unconfirmed": ["owner_chat_id"]}},
                     "the owner chat binding is not confirmed"),
                    ({}, "the owner chat binding is not confirmed"),
                    ({"owner_chat_id": "main"}, "the owner chat slot holds 'main'")):
        with pytest.raises(LookupError) as raised:
            clock_module.owner_chat_of(st)
        assert str(raised.value) == why


# --- launch -----------------------------------------------------------------------


def test_launch_starts_an_ordinary_main_turn_with_the_wake_envelope(clock):
    clock.store[INTERVAL_STATE_KEY] = 1200
    now = T0 + FLOOR + 1
    assert clock.clock.tick(now) == "launched"
    [launch] = clock.launches
    assert launch["chat_id"] == 7
    meta = launch["metadata"]
    assert meta["initiator"] == "consciousness" and meta["usage_category"] == "consciousness"
    assert meta["wake_reason"] == "heartbeat" and meta["consciousness_autonomy"] == "act"
    assert meta["model_role"] == "consciousness" and meta["runtime_mode_cap"] == "light"
    assert "toggle_evolution" in meta["disabled_tools"] and "tell_task" not in meta["disabled_tools"]
    # В26=A: the wake tree's GRACEFUL ceiling = min(per-task cap 50, remaining 17.5); the
    # ledger fence keeps the per-task cap (a fence narrowed below one Main attempt's
    # reservation refused every wake of a nearly spent day before its first call).
    assert meta["root_cost_ceiling_usd"] == 17.5
    assert "root_limit_usd" not in meta
    # The clock admits a placeholder with the facts only its process holds; the carrier's first
    # step renders the wake from them (``consciousness_wake.prepare_wake``), never this thread.
    assert launch["admitted_text"] == "[Wake-up · heartbeat]"
    prepare = launch["prepare"]
    assert prepare["reason"] == "heartbeat" and prepare["level"] == "act" and prepare["interval"] == 1200
    assert prepare["window"]["limit_usd"] == 20.0 and prepare["window"]["settled_usd"] == 2.5
    assert prepare["counted_roots"] == [{"task_id": "root", "title": "Root", "consciousness_cause": "started"}]
    assert prepare["disabled_tools"] == meta["disabled_tools"] and prepare["repo_dir"] == str(clock.root / "repo")
    text = launch["text"]
    assert text.startswith("[Wake-up · heartbeat]") and "level=Acts" in text and "spent=2.50/20.00" in text
    assert "running=1/2" in text and "interval=1200" in text and "toggle_evolution" in text
    assert "no wake since this process started" in text
    assert launch["on_finished"] is None  # no callback: the wake's end is its pooled terminal
    assert set(clock.running) == {"wake0001"}
    snapshot = clock.clock.status_snapshot()
    assert snapshot["last_wake_task_id"] == "wake0001" and snapshot["last_wake_outcome"] == "running"
    started = [row for row in _events(clock.root) if row["type"] == "consciousness_wake_started"]
    assert started and started[0]["task_id"] == "wake0001" and started[0]["wake_reason"] == "heartbeat"


def test_launch_text_names_the_schedule_as_the_only_cause(clock):
    """#1603: no event pulls a wake, so every wake's cause is its scheduled time."""
    assert clock.clock.tick(T0 + FLOOR + 1) == "launched"
    assert "- wake cause: the scheduled wake time; events never move it" in clock.launches[-1]["text"]
    assert clock.launches[-1]["metadata"]["wake_reason"] == "heartbeat"


def test_launch_carries_the_main_lane_routing_facts_an_owner_turn_gets(clock):
    """P3c: a wake is an ordinary Main turn, so it is handed the host's routing manifest —
    without it every predecessor it names is refused as not addressable and it cannot
    continue prior work. The wake's own markers win the merge."""
    asked: list = []
    facts = {"main_routing_manifest": {"final_results": [{"task_id": "root-9"}]},
             "current_chat": {"chat_id": 7}, "initiator": "owner", "model_role": "main"}

    def routing_metadata_fn(chat_id):
        asked.append(chat_id)
        return dict(facts)

    alarm = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: 7,
                                    routing_metadata_fn=routing_metadata_fn, now=T0)
    assert alarm.tick(T0 + FLOOR + 1) == "launched"
    meta = clock.launches[-1]["metadata"]
    assert asked == [7]
    assert meta["main_routing_manifest"] == facts["main_routing_manifest"]
    assert meta["current_chat"] == {"chat_id": 7}
    assert meta["initiator"] == "consciousness" and meta["model_role"] == "consciousness"


def test_a_failing_routing_seam_is_disclosed_and_the_wake_still_starts(clock, caplog):
    """The facts are a courtesy, not a gate: the wake can always start fresh work."""

    def broken(_chat_id):
        raise RuntimeError("routing facts unreadable")

    alarm = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: 7,
                                    routing_metadata_fn=broken, now=T0)
    with caplog.at_level("WARNING"):
        assert alarm.tick(T0 + FLOOR + 1) == "launched"
    meta = clock.launches[-1]["metadata"]
    assert "main_routing_manifest" not in meta and meta["initiator"] == "consciousness"
    assert any("Main routing facts unavailable" in record.message for record in caplog.records)


def test_launch_without_a_routing_seam_keeps_the_bare_wake_envelope(clock):
    assert clock.clock.tick(T0 + FLOOR + 1) == "launched"
    assert "main_routing_manifest" not in clock.launches[-1]["metadata"]


def test_launch_cap_is_the_remaining_allowance_when_no_per_task_cap(clock, monkeypatch):
    monkeypatch.setenv("OUROBOROS_PER_TASK_COST_USD", "0")
    assert clock.clock.tick(T0 + FLOOR + 1) == "launched"
    assert clock.launches[0]["metadata"]["root_cost_ceiling_usd"] == 17.5
    # A disabled per-task cap leaves the allowance alone to set it.
    assert clock.launches[0]["metadata"]["root_cost_ceiling_source"] == "allowance"


@pytest.mark.parametrize("per_task,ceiling,source", [("50", 17.5, "allowance"), ("10", 10.0, "per_task_cap"),
                                                     ("17.5", 17.5, "both")])
def test_launch_stamps_which_limit_set_the_ceiling(clock, monkeypatch, per_task, ceiling, source):
    """Observed at launch, where min(per-task cap, allowance left) is taken (17.5 left of the day here): the views
    that explain a pause read it; no stop, fence or Resume does."""
    monkeypatch.setenv("OUROBOROS_PER_TASK_COST_USD", per_task)
    assert clock.clock.tick(T0 + FLOOR + 1) == "launched"
    metadata = clock.launches[0]["metadata"]
    assert (metadata["root_cost_ceiling_usd"], metadata["root_cost_ceiling_source"]) == (ceiling, source)
    started = [row for row in _events(clock.root) if row["type"] == "consciousness_wake_started"]
    assert (started[0]["root_cost_ceiling_usd"], started[0]["root_cost_ceiling_source"]) == (ceiling, source)
    # The durable row keeps it as the queue's park and a restart's restore copy metadata (queue_snapshot).
    clock.finish("wake0001", True)
    from tests._store_shared import read_result
    assert read_result(clock.root, "wake0001")["metadata"]["root_cost_ceiling_source"] == source


def test_a_thin_allowance_still_wakes_and_only_known_exhaustion_skips(clock, monkeypatch):
    """Owner 2026-10-07: no extra $3 margin skip. $0.50 of known allowance left is a
    wake under a $0.50 producer ceiling; only known spend at the limit skips."""
    thin = dict(AVAILABLE, remaining_usd=0.5, settled_usd=19.5, accounted_usd=60.0)
    monkeypatch.setattr(clock_module, "allowance_window", lambda root, now=None, **_display_read: dict(thin))
    assert clock.clock.tick(T0 + FLOOR + 1) == "launched"
    assert clock.launches[-1]["metadata"]["root_cost_ceiling_usd"] == 0.5
    clock.finish("wake0001", True)
    clock.launches.clear()
    clock.clock._last_wake_task_id, clock.clock._next_wake_at = "", 0.0
    clock.live = None
    spent = dict(AVAILABLE, status="exhausted", remaining_usd=0.0, settled_usd=20.0, accounted_usd=20.0)
    monkeypatch.setattr(clock_module, "allowance_window", lambda root, now=None, **_display_read: dict(spent))
    assert clock.clock.tick(T0 + FLOOR + 1) == "skipped:allowance_exhausted"
    assert clock.launches == []
    assert clock.clock.next_wake_at == T0 + FLOOR + 1 + FLOOR  # the skip's own retry, nothing sooner


def test_launch_cap_rides_the_started_event_too(clock):
    """The durable row says what the wake was allowed to spend, under the same key
    the scope binds — a reader must not have to know a second name for the cap."""
    assert clock.clock.tick(T0 + FLOOR + 1) == "launched"
    started = [row for row in _events(clock.root) if row["type"] == "consciousness_wake_started"]
    assert started and started[0]["root_cost_ceiling_usd"] == 17.5
    assert "root_limit_usd" not in started[0]


def test_the_clock_has_no_early_wake_entry(clock):
    """#1603 (owner 12 Oct: no accelerated wake, only the scheduled time): no notify, no pending
    reason; every wake is the heartbeat, at the scheduled time."""
    assert not hasattr(clock.clock, "notify") and not hasattr(clock.clock, "pending_reason")
    assert not hasattr(clock.clock, "_pending_reason") and not hasattr(clock.clock, "_last_skip_at")
    assert clock.clock.tick(T0 + FLOOR + 1) == "launched"
    assert clock.launches[0]["metadata"]["wake_reason"] == "heartbeat"
    assert clock.launches[0]["text"].startswith("[Wake-up · heartbeat]")


def test_rejected_wake_is_typed_and_retried_on_its_schedule(clock):
    clock.receipt.update({"admitted": False, "task_id": "", "reason": "budget_exhausted"})
    now = T0 + FLOOR + 1
    assert clock.clock.tick(now) == "rejected:budget_exhausted"
    assert clock.clock.next_wake_at == now + DEFAULT  # the owner's budget is out: quietly, at the interval
    assert clock.clock.status_snapshot()["last_wake_outcome"] == "rejected:budget_exhausted"
    assert [row["reason"] for row in _events(clock.root) if row["type"] == "consciousness_wake_rejected"] == ["budget_exhausted"]
    clock.receipt["reason"], clock.clock._next_wake_at = "repo_writer_gate_closed", now
    assert clock.clock.tick(now) == "rejected:repo_writer_gate_closed"
    assert clock.clock.next_wake_at == now + FLOOR  # a transient door: the floor
    # The lane could not admit the turn and already reported the error in the chat: back
    # off like a failed wake, so a broken install is not told so every 15 minutes forever.
    clock.receipt["reason"], clock.clock._next_wake_at = "admission_failed", now
    assert clock.clock.tick(now) == "rejected:admission_failed"
    assert clock.clock.next_wake_at == now + DEFAULT * 2
    clock.clock._next_wake_at = now
    assert clock.clock.tick(now) == "rejected:admission_failed"
    assert clock.clock.next_wake_at == now + DEFAULT * 4


@pytest.mark.parametrize("met, now_rules", [
    ((40000.0, "2026-12"), (40000.0, "2027-01")), ((40000.0, "2026-12"), (50000.0, "2026-12")), ((10.0, ""), (20.0, ""))])
def test_a_wake_the_spent_limit_refused_looks_again_as_soon_as_it_is_another_limit(clock, monkeypatch, met, now_rules):
    """On the first of the month and after a raise, not at the retry up to four hours later; the same limit keeps it."""
    now, limit = T0 + FLOOR + 1, [met]
    monkeypatch.setattr(clock_module, "limit_identity", lambda: limit[0])
    clock.receipt.update({"admitted": False, "task_id": "", "reason": "budget_exhausted"})
    assert clock.clock.tick(now) == "rejected:budget_exhausted"
    assert clock.clock.tick(now + 60) == "not_due"
    limit[0] = now_rules
    clock.receipt.update({"admitted": True, "task_id": "wake0001", "reason": ""})
    assert clock.clock.tick(now + 61) == "launched"


@pytest.mark.parametrize("now_rules, launched", [((40000.0, "2027-01"), True), ((50000.0, "2026-12"), True), ((40000.0, "2026-12"), False)])
def test_a_restart_keeps_what_the_refused_wake_waits_for(clock, monkeypatch, now_rules, launched):
    """The computer shut down on the last evening of the month: the first start of the new one does not wait for the old retry."""
    now, limit = T0 + FLOOR + 1, [(40000.0, "2026-12")]
    monkeypatch.setattr(clock_module, "limit_identity", lambda: limit[0])
    clock.receipt.update({"admitted": False, "task_id": "", "reason": "budget_exhausted"})
    assert clock.clock.tick(now) == "rejected:budget_exhausted"
    clock.store.update(json.loads(json.dumps({LAST_SKIP_STATE_KEY: clock.store[LAST_SKIP_STATE_KEY]})))  # as the disk gives it back
    limit[0], booted = now_rules, now + 60
    restarted = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: clock.store.get("owner_chat_id"), now=booted)
    clock.receipt.update({"admitted": True, "task_id": "wake0001", "reason": ""})
    assert restarted.tick(booted + FLOOR - 1) == "not_due"  # the boot floor
    assert restarted.tick(booted + FLOOR) == ("launched" if launched else "not_due")


@pytest.mark.parametrize("why", ["repo_writer_gate_closed", "admission_failed"])
def test_another_limit_hurries_no_wake_that_money_did_not_refuse(clock, monkeypatch, why):
    now, limit = T0 + FLOOR + 1, [(20.0, "")]
    monkeypatch.setattr(clock_module, "limit_identity", lambda: limit[0])
    clock.receipt.update({"admitted": False, "task_id": "", "reason": why})
    assert clock.clock.tick(now) == f"rejected:{why}"
    limit[0] = (50.0, "")
    assert clock.clock.tick(now + 60) == "not_due"


def test_a_wake_whose_tariff_is_being_read_is_due_again_at_the_next_tick(clock):
    """#5062: at a reached limit the own wake's tariff may still be read off the loop (``tariff_reading``): no
    back-off, no rejection record, the outcome unchanged; the next tick asks again and launches once it is known."""
    now = T0 + FLOOR + 1
    clock.receipt.update({"admitted": False, "task_id": "", "reason": "tariff_reading"})
    assert clock.clock.tick(now) == "rejected:tariff_reading"
    assert clock.clock.next_wake_at <= now and clock.clock.status_snapshot()["last_wake_outcome"] != "rejected:tariff_reading"
    assert not [row for row in _events(clock.root) if row["type"] == "consciousness_wake_rejected"]
    clock.receipt.update({"admitted": True, "task_id": "wake0001", "reason": ""})
    assert clock.clock.tick(now + 0.5) == "launched"


# --- finish -----------------------------------------------------------------------


def _launched(clock, now=T0 + FLOOR + 1):
    """Launch one wake; the way its end reaches the clock (the pooled terminal: ``clock.finish``)."""
    assert clock.clock.tick(now) == "launched"
    assert clock.launches[-1]["on_finished"] is None  # the lane calls nothing back
    return clock.finish


@pytest.mark.parametrize(("interval", "expected"), [(100, FLOOR), (10 ** 6, CEILING), (None, DEFAULT)])
def test_finish_schedules_the_chosen_interval_clamped(clock, monkeypatch, interval, expected):
    from ouroboros.task_results import write_task_result
    write_task_result(clock.root, "wake0001", "completed", result="Finished")
    finished = _launched(clock)
    monkeypatch.setattr(clock_module.time, "time", lambda: T0 + 5000)
    if interval is not None:
        clock.store[INTERVAL_STATE_KEY] = interval
    finished("wake0001", True)
    assert clock.clock.next_wake_at == T0 + 5000 + expected
    assert clock.store[LAST_WAKE_STATE_KEY] == T0 + 5000
    snapshot = clock.clock.status_snapshot()
    assert snapshot["last_wake_outcome"] == "done" and snapshot["last_error"] == ""
    assert snapshot["last_wake_at"].startswith("2027-")


def test_a_chosen_week_stands_and_only_a_wake_that_did_not_happen_is_tried_again_within_four_hours(clock, monkeypatch):
    """Owner 22.12.2026: the shipped four-hour ceiling is gone, so with no longest wait of my human's a week is a week.
    A wake that failed or was refused is no sleep: it is tried again within four hours, whatever was chosen."""
    monkeypatch.delenv("OUROBOROS_BG_WAKEUP_MAX")
    monkeypatch.setattr(clock_module.time, "time", lambda: T0 + 5000)
    clock.store[INTERVAL_STATE_KEY], now = WEEK, T0 + FLOOR + 1
    for index, ok, delay in [(1, True, WEEK), (2, False, RETRY), (3, False, RETRY), (4, True, WEEK)]:
        clock.receipt["task_id"] = f"wake000{index}"
        _launched(clock, now=now)(clock.receipt["task_id"], ok)
        now = clock.clock.next_wake_at
        assert now == T0 + 5000 + delay
    clock.receipt.update({"admitted": False, "task_id": "", "reason": "budget_exhausted"})
    assert clock.clock.tick(now) == "rejected:budget_exhausted" and clock.clock.next_wake_at == now + RETRY
    # A budget that stops a wake after its admission leaves no backoff, and no week to wait either.
    clock.receipt.update({"admitted": True, "task_id": "wake0009", "reason": ""})
    monkeypatch.setattr("ouroboros.consciousness_hold.is_budget_stopped_wake", lambda row: True)
    _launched(clock, now=clock.clock.next_wake_at)("wake0009", False)
    assert clock.clock.next_wake_at == T0 + 5000 + RETRY and clock.clock._backoff == 1


def test_a_longest_wait_my_human_gives_reaches_the_sleep_under_way_once_and_no_skips_wait(clock, monkeypatch):
    """A week under way when they give an hour: the next wake comes within an hour of that, saved with its appointment
    and not moved again by each tick. A wait for the allowance is not a sleep and keeps the window's own time."""
    alarm, now = clock.clock, T0 + 1000
    alarm._next_wake_at = alarm._appointment_at = T0 + WEEK
    monkeypatch.setenv("OUROBOROS_BG_WAKEUP_MAX", "")
    assert alarm.tick(now) == "not_due" and alarm.next_wake_at == T0 + WEEK, "no longest wait: the week stands"
    passes = []
    with monkeypatch.context() as pass_only:  # the supervisor's own pass: nothing is due, yet this sleep is too long
        pass_only.setattr(alarm, "_tick", lambda when, **_kw: passes.append(when))
        alarm.tick_background(now, stopping=lambda: False)
        monkeypatch.setenv("OUROBOROS_BG_WAKEUP_MAX", "3600")
        alarm.tick_background(now, stopping=lambda: False)
        assert clock_module.finish_tick(time.monotonic() + 5) and passes == [now]
    for later in (0, 1800, 3599):
        assert alarm.tick(now + later) == "not_due" and alarm.next_wake_at == alarm._appointment_at == now + 3600
    assert clock.store[NEXT_WAKE_STATE_KEY] == clock.store[clock_module.APPOINTMENT_STATE_KEY] == now + 3600
    freed = now + 3600 + 20 * 3600
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", str(AVAILABLE["limit_usd"]))  # the limit that window met
    monkeypatch.setattr(clock_module, "allowance_window", lambda root, now=None, **_read: {
        **AVAILABLE, "status": "exhausted", "remaining_usd": 0.0, "resets_at": _iso(freed)})
    assert alarm.tick(now + 3600) == "skipped:allowance_exhausted" and alarm.next_wake_at == freed
    assert alarm.tick(now + 3700) == "not_due" and alarm.next_wake_at == freed
    # Off and on again carry that wait as the appointment: still the window's, so a raised limit still finds it.
    monkeypatch.setattr(clock_module.time, "time", lambda: now + 3800)
    alarm.stop()
    alarm.start()
    assert alarm.tick(now + 3900) == "not_due" and alarm.next_wake_at == freed
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "40")
    retry, done = now + 3600 + FLOOR, now + 3600 + FLOOR + 60
    assert alarm._due_at() == now + 3600, "the next tick, as before the switch"
    # That check is a wake like any other: the next one, chosen for the very hour the skip had named, is a sleep of
    # its own, here and after a restart, not that skip's wait due again at once.
    monkeypatch.setattr(clock_module, "allowance_window", lambda root, now=None, **_read: AVAILABLE)
    monkeypatch.setenv("OUROBOROS_BG_WAKEUP_MAX", "")
    clock.store[clock_module.INTERVAL_STATE_KEY] = freed - done
    clock.receipt["task_id"] = "wake0002"
    finished = _launched(clock, now=retry)
    monkeypatch.setattr(clock_module.time, "time", lambda: done)
    finished("wake0002", True)
    assert alarm.next_wake_at == alarm._due_at() == freed and alarm.tick(done + FLOOR) == "not_due"
    restarted = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: clock.store.get("owner_chat_id"), now=done + 1)
    assert restarted._due_at() == freed


def test_events_during_a_wake_never_shorten_the_next_interval(clock, monkeypatch):
    """The old finish-while-pending pull (``floor if pending_reason``) is gone: a task or
    project event during a wake waits for the chosen interval as an observed fact."""
    finished = _launched(clock)
    monkeypatch.setattr(clock_module.time, "time", lambda: T0 + 5000)
    finished("wake0001", True)
    assert clock.clock.next_wake_at == T0 + 5000 + DEFAULT


def test_runner_failure_backs_off_by_doubling_until_a_wake_succeeds(clock, monkeypatch):
    finished = _launched(clock)
    monkeypatch.setattr(clock_module.time, "time", lambda: T0 + 5000)
    finished("wake0001", False)
    assert clock.clock.next_wake_at == T0 + 5000 + DEFAULT * 2
    snapshot = clock.clock.status_snapshot()
    assert snapshot["last_wake_outcome"] == "failed" and "wake0001" in snapshot["last_error"]
    # Each failure belongs to a distinct admitted wake; duplicate callbacks do nothing.
    for index, ok, delay in [(2, False, DEFAULT * 4), (3, False, CEILING), (4, True, DEFAULT)]:
        clock.receipt["task_id"] = f"wake000{index}"
        finished = _launched(clock, now=clock.clock.next_wake_at)
        finished(clock.receipt["task_id"], ok)
        assert clock.clock.next_wake_at == T0 + 5000 + delay


# --- events never move the wake (#1603) --------------------------------------------


def test_a_root_finishing_and_a_project_digest_never_reach_the_clock(clock, monkeypatch):
    """The producers of the old early wake are gone: a root's task_done and the live
    project_letters publication path leave the armed alarm alone (while marking both
    completions in the project and its journal), and the healed-orphan sweep still
    heals with no callback left to report a count through."""
    import inspect

    from ouroboros import agent_task_pipeline, obligations, projects_registry, server_maintenance, task_results
    from ouroboros.task_status import execution_owner_record
    from ouroboros.tools import project_journal
    from supervisor import events, queue, terminal_delivery
    from supervisor.event_observation import ObservedEventQueue
    from tests._task_done_host import task_done_host

    clock.clock.stop()
    clock.clock.start()
    due, saved = clock.clock.next_wake_at, dict(clock.store)
    assert saved[NEXT_WAKE_STATE_KEY] == saved[clock_module.APPOINTMENT_STATE_KEY] == due
    for target in ("ouroboros.config.DATA_DIR", "ouroboros.task_tree_ledger.DATA_DIR"):
        monkeypatch.setattr(target, clock.root)
    monkeypatch.setattr(queue, "DRIVE_ROOT", clock.root)
    monkeypatch.setattr(queue, "QUEUE_SNAPSHOT_PATH", clock.root / "state" / "queue_snapshot.json")
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda **_kw: None)
    monkeypatch.setattr(queue, "BUDGET_ROOT_FENCES", {})
    monkeypatch.setattr(queue, "ACCEPTANCE_FENCES", {})
    monkeypatch.setattr("supervisor.message_bus.try_get_bridge", lambda: None)
    monkeypatch.setattr(events, "_checkpoint_coop_roots_on_root_done", lambda *_a: None)
    monkeypatch.setattr("supervisor.update_merge.abort_orphaned_assisted_tx", lambda *_a: None)
    monkeypatch.setattr("supervisor.update_merge.release_assisted_writer_gate_after_task", lambda *_a: None)
    bus, deliveries, sent, pushed = ObservedEventQueue(), [], [], []

    def enqueue_delivery(root, event, **_kw):
        deliveries.append(event)
        terminal_delivery.register_delivery(root, event["delivery_id"], emitted=event)
        return True

    monkeypatch.setattr("supervisor.workers.get_event_q", lambda *, create=True: bus)
    monkeypatch.setattr(terminal_delivery, "enqueue_terminal_delivery", enqueue_delivery)
    monkeypatch.setattr(projects_registry, "utc_now_iso", lambda: _iso(T0))
    room = projects_registry.create_project(clock.root, "p9")["chat_id"]
    worker = SimpleNamespace(busy_task_id=None, reaping=False, proc=SimpleNamespace(is_alive=lambda: True))
    ctx = task_done_host(clock.root, sent, pushed)
    ctx.RUNNING, ctx.PENDING, ctx.WORKERS, ctx.consciousness = clock.running, queue.PENDING, {7: worker}, clock.clock
    events.dispatch_event({"type": "project_digest", "project_id": "p9", "task_id": "t10", "initiator": "consciousness"}, ctx)
    assert projects_registry.get_project(clock.root, "p9", dialogue_facts=False)["last_active_at"] == _iso(T0)
    env = SimpleNamespace(drive_root=clock.root, repo_dir=clock.root / "repo")
    for tid, meta, ts in (
        ("t9", {}, _iso(T0 + 10)),
        ("t10", {"initiator": "consciousness", "work_kind": "consciousness"}, _iso(T0 + 20)),
    ):
        monkeypatch.setattr(agent_task_pipeline, "utc_now_iso", lambda now=ts: now)
        monkeypatch.setattr(task_results, "utc_now_iso", lambda now=ts: now)
        owner = execution_owner_record(clock.root, {"id": tid, "_attempt": 1}, "pooled")
        task = {"id": tid, "type": "task", "_attempt": 1, "project_id": "p9", "chat_id": room,
                "delegation_role": "root", "metadata": meta, "_execution_owner": owner}
        ctx.RUNNING[tid], worker.busy_task_id = {"task": task, "attempt": 1, "worker_id": 7}, tid
        stored = agent_task_pipeline._store_task_result(
            env, task, "Done.", {"rounds": 1},
            {"tool_calls": [], "reasoning_notes": [], "root_phase_checkpoint": {"post_task_synthesis": "completed"}},
        )
        assert stored["status"] == "completed" and tid in obligations.members(clock.root, obligations.PROJECT_LETTERS)
        events.dispatch_event({"type": "task_done", "task_id": tid, "worker_id": 7, "status": "completed",
                               "_files_prepared_attempt": 1, "chat_id": room}, ctx)
        assert tid not in ctx.RUNNING and worker.busy_task_id is None
        assert tid not in obligations.members(clock.root, obligations.PROJECT_LETTERS)
        project = projects_registry.get_project(clock.root, "p9", dialogue_facts=False)
        assert project["last_active_at"] == ts and project["last_task_result_id"] == tid
    journal_rows = [
        json.loads(line)
        for line in project_journal.project_journal_path("p9").read_text(encoding="utf-8").splitlines()
    ]
    assert [(row["kind"], row["task_id"]) for row in journal_rows] == [("done", "t9"), ("done", "t10")]
    monkeypatch.setattr("ouroboros.skill_review_runner.reconcile_stale_review_jobs", lambda root: None)
    healed: list = []
    monkeypatch.setattr("ouroboros.task_status.reconcile_orphaned_running_tasks",
                        lambda root, **kw: healed.append(root) or 2)
    monkeypatch.setattr("ouroboros.projects_registry.reconcile_projects", lambda root: None)
    monkeypatch.setattr(server_maintenance, "_resume_interrupted_project_deletions", lambda: None)
    server_maintenance._periodic_zombie_reconcile()
    assert healed == [server_maintenance.DATA_DIR]
    assert clock.clock.next_wake_at == clock.clock._appointment_at == due
    assert clock.store == saved and not clock.launches
    for name in ("_periodic_supervisor_maintenance", "_run_periodic_reconcile_sweep", "_periodic_zombie_reconcile"):
        assert "on_orphans_healed" not in inspect.signature(getattr(server_maintenance, name)).parameters, name


# --- owner controls ---------------------------------------------------------------


def test_start_and_stop_flip_the_flag_and_stop_arms_a_graceful_stop_of_a_live_wake(clock, monkeypatch):

    assert clock.clock.start() == "Consciousness is already on."
    assert clock.clock.stop() == "Consciousness off: Ouroboros acts only when you write to it."  # no place, nothing live: nothing else to say
    assert clock.clock.enabled is False and clock.clock.tick(T0 + FLOOR + 1) == "disabled"
    assert clock.clock.stop() == "Consciousness is already off."
    assert clock.clock.start().startswith("Consciousness on: Ouroboros also acts on its own; next wake at ")
    assert clock.clock.enabled is True
    # A spent window and a $0 allowance name no wake in the receipt (review r3): start reads both.
    import ouroboros.consciousness as consciousness_module
    import ouroboros.consciousness_allowance as allowance_module
    window, daily = allowance_module.allowance_window, consciousness_module.get_consciousness_daily_usd
    reads = []
    clock.clock.stop()
    # The display read (short wait), never the admission's long one that would hold the next command (review r5).
    monkeypatch.setattr(allowance_module, "allowance_window", lambda *a, **k: reads.append(k) or {"status": "exhausted"})
    assert clock.clock.start().startswith("Consciousness on, but its allowance for the last 24 hours is spent")
    assert reads and reads[-1].get("allow_stale") is True
    clock.clock.stop()
    monkeypatch.setattr(consciousness_module, "get_consciousness_daily_usd", lambda: 0.0)
    assert clock.clock.start().startswith("Consciousness on, but its allowance is $0.00")
    monkeypatch.setattr(consciousness_module, "get_consciousness_daily_usd", daily)
    monkeypatch.setattr(allowance_module, "allowance_window", window)
    _launched(clock)
    stopped: list = []
    done = threading.Event()

    def stop_pooled_wake(task_id):  # the lane's wake is a RUNNING row: pooled custody stops it
        stopped.append(task_id)
        done.set()

    monkeypatch.setattr("supervisor.consciousness_carriers.stop_pooled_wake", stop_pooled_wake)
    monkeypatch.setattr("supervisor.worker_chat_lane.stop_direct_chat_turn",
                        lambda *a, **k: pytest.fail("a carried wake has no in-process actor to stop"))
    message = clock.clock.stop()
    assert message == "Consciousness off: Ouroboros acts only when you write to it. Stopping now: its wake-up."
    assert done.wait(5) and stopped == ["wake0001"]


@pytest.mark.parametrize("stored,said", [
    ((("active", "active"), ("silent", "silent"), ("paused", "paused")),
     "Consciousness off: Ouroboros acts only when you write to it. 2 places are heard, not answered."),
    ((("silent", "silent"),), "Consciousness off: Ouroboros acts only when you write to it. 1 place is heard, not answered."),
    ((("paused", "paused"),), "Consciousness off: Ouroboros acts only when you write to it."),
    (None, "Consciousness off: Ouroboros acts only when you write to it. Its places are heard, not answered."),
])
def test_off_says_how_many_places_are_heard_until_it_is_turned_on(clock, monkeypatch, stored, said):
    """Owner 06.11: he pressed Off to stop one place's replies, and nothing said that every place that is not Paused
    then only hears until Start. The Main row (and the Telegram /bg reply) says it in the switch's words (15.11, 5A); an
    unreadable place store changes only the words, never the switch."""
    from ouroboros import places
    if stored is None:
        monkeypatch.setattr(places, "load_places", lambda _root: (_ for _ in ()).throw(OSError("places unreadable")))
    for place_id, state in stored or ():
        places.connect_place(clock.root, place_id=place_id, connector="bridge", provider="chat",
                             conversation_id=place_id, label=place_id, state=state)
    assert clock.clock.stop() == said
    assert clock.clock.enabled is False, "an unreadable place store never holds the switch"
    assert clock.clock.stop() == "Consciousness is already off."


# --- who stopped it (owner 11.11, 5A): the owner's and Panic's stops are the owner's to lift -----------------------


@pytest.fixture
def held(monkeypatch, tmp_path):
    """A clock over the REAL state store (locked writes, recovery, unavailability), consciousness on, nothing live."""
    from supervisor import queue, state, workers

    prior = state.DRIVE_ROOT
    state.init(tmp_path)
    state.save_state({"owner_chat_id": 7, "bg_consciousness_enabled": True})
    for module in (workers, queue):
        monkeypatch.setattr(module, "RUNNING", {})
        monkeypatch.setattr(module, "PENDING", [])
    get_direct_activity_registry().clear()

    def saved():
        projection = state.read_state(tmp_path).projection()
        return (state.control_value(projection, "bg_consciousness_enabled"),
                state.control_value(projection, clock_module.STOP_SOURCE_KEY))

    yield SimpleNamespace(clock=BackgroundConsciousness(tmp_path, tmp_path, lambda: 7, now=T0), root=tmp_path,
                          saved=saved, state=state)
    state.init(prior)


@pytest.mark.parametrize("mode", ["advanced", "cyber_pro"])  # cyber_pro: no mode makes the owner's stop the mind's
def test_the_owners_stop_holds_against_the_minds_start_until_the_owners_own_start(held, monkeypatch, mode):
    from ouroboros.consciousness import AGENT_STOP, OWNER_STOP, held_stop_text

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", mode)
    held.clock.stop(source=OWNER_STOP)
    assert held.saved() == ((True, False), (True, "owner"))
    assert held.clock.start(source=AGENT_STOP) == held_stop_text("owner") and held.clock.enabled is False
    restarted = BackgroundConsciousness(held.root, held.root, lambda: 7, now=T0)  # a restart reads the saved stop
    assert restarted.start(source=AGENT_STOP).startswith("Background consciousness stayed off: the owner turned it off")
    assert held.saved() == ((True, False), (True, "owner")) and restarted.enabled is False
    assert restarted.start().startswith("Consciousness on: Ouroboros also acts on its own; next wake at ")  # /bg start, any door
    assert held.saved() == ((True, True), (True, None)) and restarted.enabled is True


def test_the_minds_own_stop_stays_its_own_and_never_relabels_another(held):
    from ouroboros.consciousness import AGENT_STOP, OWNER_STOP, held_stop_text

    held.clock.stop(source=AGENT_STOP)
    assert held.saved() == ((True, False), (True, "agent_tool"))
    assert held.clock.start(source=AGENT_STOP).startswith("Consciousness on:")
    assert held.saved() == ((True, True), (True, None))
    held.clock.stop(source=OWNER_STOP)
    held.clock.stop(source=AGENT_STOP)  # a later stop of its own never makes the owner's stop the mind's
    assert held.saved() == ((True, False), (True, "owner"))
    assert held.clock.start(source=AGENT_STOP) == held_stop_text("owner")


def test_panic_and_an_unrecorded_stop_need_the_owners_start(held):
    from ouroboros import server_control
    from ouroboros.consciousness import AGENT_STOP, held_stop_text

    held.state.update_state(server_control._panic_controls, confirm=server_control.PANIC_CONTROL_KEYS)
    clock = BackgroundConsciousness(held.root, held.root, lambda: 7, now=T0)
    clock.stop(source=AGENT_STOP)
    assert held.saved() == ((True, False), (True, "panic"))
    assert clock.start(source=AGENT_STOP) == held_stop_text("panic") and "Panic turned it off" in held_stop_text("panic")
    door = "/bg start (Start in the app or in Telegram)"  # every stop's door, Panic's too (the owner 27.11)
    assert all(door in held_stop_text(by) for by in ("panic", "unknown", "owner"))
    # Migration: off with no recorded source (an earlier body's stop) is unknown until the owner starts it once.
    held.state.update_state(lambda st: st.pop(clock_module.STOP_SOURCE_KEY))
    assert clock.start(source=AGENT_STOP) == held_stop_text("")
    assert "who turned it off is not recorded" in held_stop_text("") and clock.enabled is False
    assert clock.start().startswith("Consciousness on:") and held.saved()[1] == (True, None)


def test_only_my_humans_start_after_a_panic_returns_what_linked_ouroboroses_are_owed(held, monkeypatch):
    """My human's start after a Panic is their return (``peer_replies.resume_returned``, every link); their start after
    an ordinary Off, and the mind's own start, resume nothing new."""
    from ouroboros import server_control
    from ouroboros.consciousness import AGENT_STOP, OWNER_STOP
    from ouroboros import peer_replies

    returned: list = []
    monkeypatch.setattr(peer_replies, "resume_returned", lambda root, **kw: returned.append(kw))
    held.clock.stop(source=OWNER_STOP)
    assert held.clock.start().startswith("Consciousness on:") and returned == []
    held.state.update_state(server_control._panic_controls, confirm=server_control.PANIC_CONTROL_KEYS)
    clock = BackgroundConsciousness(held.root, held.root, lambda: 7, now=T0)
    clock.stop(source=AGENT_STOP)
    assert held.saved()[1] == (True, "panic")
    clock.start(source=AGENT_STOP)
    assert returned == [] and clock.enabled is False
    # After Panic my human's plain Start from any door turns it on as in 7.12.1 (the owner 27.11): the replies linked
    # Ouroboroses are owed go, and no choice of Panic-stopped work is handed over (only the desktop's confirmed press).
    from supervisor.panic_choice import active_choice
    assert clock.start().startswith("Consciousness on:") and returned == [{}]
    assert clock.enabled is True and held.saved()[1] == (True, None) and active_choice() is None


def test_unknown_or_unwritable_state_refuses_the_mind_and_the_owners_stop_still_holds_here(held, monkeypatch):
    from ouroboros.consciousness import AGENT_STOP, OWNER_STOP, held_stop_text
    from supervisor.state import StateUnavailable, mark_unconfirmed

    def recovered(st):  # a backup recovery: the mind's own earlier stop is no longer proven
        st.update(bg_consciousness_enabled=False, bg_consciousness_stop_source="agent_tool")
        mark_unconfirmed(st, "bg_consciousness_enabled")
        mark_unconfirmed(st, clock_module.STOP_SOURCE_KEY)

    held.state.update_state(recovered)
    clock = BackgroundConsciousness(held.root, held.root, lambda: 7, now=T0)
    assert clock.start(source=AGENT_STOP) == held_stop_text("") and clock.enabled is False
    from supervisor.panic_choice import active_choice
    # how it was stopped cannot be read: my human's plain Start from any door confirms both again, handing over nothing
    assert clock.start().startswith("Consciousness on:") and clock.enabled is True and active_choice() is None
    assert held.saved() == ((True, True), (True, None))
    real = held.state.update_state

    def unwritable(*_args, **_kwargs):
        raise StateUnavailable("lock_timeout", "update")

    monkeypatch.setattr(held.state, "update_state", unwritable)
    assert clock.start().startswith("The clock was already on. This Start was not saved") and clock.enabled
    said = clock.stop(source=OWNER_STOP)
    assert said.startswith("Consciousness off") and clock.enabled is False
    assert " Not saved (runtime state unavailable, lock_timeout): the stop holds in this process only." in said
    assert clock.start(source=AGENT_STOP) == held_stop_text("owner")
    stayed = "Background consciousness stayed off: runtime state is unavailable (lock_timeout); nothing was started."
    assert clock.start() == stayed and clock.enabled is False, "a failed enable never turns the clock on first"
    monkeypatch.setattr(held.state, "update_state", real)
    assert held.saved()[0] == (True, True), "the stale saved choice: only this process holds the owner's stop"
    assert clock.start(source=AGENT_STOP) == held_stop_text("owner") and clock.enabled is False
    assert held.saved()[0] == (True, True), "a refused start writes nothing"
    clock.stop(source=AGENT_STOP)  # the mind's next stop saves the stop this process holds as the owner's
    assert held.saved() == ((True, False), (True, "owner"))
    assert clock.start(source=AGENT_STOP) == held_stop_text("owner")


def test_a_test_clocks_local_stop_and_the_own_time_gate_agree(held, monkeypatch):
    from ouroboros.consciousness import OWNER_STOP
    from ouroboros.consciousness_view import describe_consciousness_state
    from supervisor import panic_choice
    from supervisor.consciousness_carriers import observe_own_time, own_time_enabled
    from supervisor.queue_schedules import own_time_waits
    from supervisor.state import StateUnavailable

    monkeypatch.setattr(panic_choice, "_START_HANDLER", [lambda: held.clock])
    row = {"writer_kind": "consciousness", "assignment_writer_recorded": True,
           "writer_origin": {"work_kind": "consciousness", "initiator": "consciousness"}}
    assert own_time_enabled(held.root) and not own_time_waits(row, held.root)
    real = held.state.update_state

    def refuse_write(*_args, **_kwargs):
        raise StateUnavailable("lock_timeout")

    monkeypatch.setattr(held.state, "update_state", refuse_write)
    assert "holds in this process only" in held.clock.stop(source=OWNER_STOP)
    assert held.saved()[0] == (True, True)  # the synthetic store still reports the old value
    assert observe_own_time(held.root) == "off" and own_time_waits(row, held.root)
    from supervisor.consciousness_carriers import _stopped_here

    assert not _stopped_here(held.root / "other-profile")  # a different profile has no local veto from this clock
    assert not own_time_waits({"writer_kind": "owner", "assignment_writer_recorded": True}, held.root)
    assert describe_consciousness_state(held.clock.status_snapshot(), True)["enabled"] is False
    monkeypatch.setattr(held.state, "update_state", real)
    assert held.clock.start().startswith("Consciousness on:")
    assert observe_own_time(held.root) == "on" and not own_time_waits(row, held.root)


def test_a_backup_only_failure_says_what_was_saved_and_the_next_tick_agrees(held, monkeypatch):
    """The primary copy holds the change and only its backup failed (``primary_written``): the reply says it was
    saved, never "nothing was started" or "this process only", and the clock, then and on its next tick, is what the
    saved state says; a restart reads the same."""
    from ouroboros.consciousness import AGENT_STOP, OWNER_STOP

    real = held.state.atomic_write_text

    def no_backup(path, content):
        if path == held.state.STATE_LAST_GOOD_PATH:
            raise OSError("backup unwritable")
        return real(path, content)

    note = " Saved, but the state's backup copy was not written (backup_write_failed)."
    held.clock.stop(source=AGENT_STOP)
    clock = BackgroundConsciousness(held.root, held.root, lambda: 7, now=T0)  # a fresh process over the mind's own stop
    monkeypatch.setattr(held.state, "atomic_write_text", no_backup)
    said = clock.start(source=AGENT_STOP)
    assert said.startswith("Consciousness on: Ouroboros also acts on its own; next wake at ") and said.endswith(note), said
    assert held.saved() == ((True, True), (True, None)) and clock.enabled is True
    clock.tick(now=T0)
    assert clock.enabled is True, "the next tick reads the enable the reply named"
    said = clock.stop(source=OWNER_STOP)
    assert note in said and "this process only" not in said, said
    assert held.saved() == ((True, False), (True, "owner"))
    clock.tick(now=T0)
    restarted = BackgroundConsciousness(held.root, held.root, lambda: 7, now=T0)
    assert clock.enabled is False and restarted.enabled is False, "the stop the reply named is the saved one"


@pytest.mark.parametrize("action", ["start", "stop"])
@pytest.mark.parametrize("failure", ["recovery_backup", "decision_primary"])
def test_switch_receipt_requires_the_requested_decision_on_disk(held, monkeypatch, action, failure):
    from ouroboros.consciousness import OWNER_STOP

    state, clock = held.state, held.clock
    if action == "start":
        clock.stop(source=OWNER_STOP)
    assert clock.enabled is (action == "stop")
    prior = state.STATE_PATH.read_bytes()
    real_write = state.atomic_write_text
    recovering = failure == "recovery_backup"
    failed_path = state.STATE_LAST_GOOD_PATH if recovering else state.STATE_PATH
    if recovering:
        state.STATE_PATH.unlink()  # the next write restores the old primary before it runs the switch mutator

    def fail_one_copy(path, content):
        if path == failed_path:
            raise OSError("unwritable")
        return real_write(path, content)

    monkeypatch.setattr(state, "atomic_write_text", fail_one_copy)
    said = getattr(clock, action)(source=OWNER_STOP)
    reason = "backup_write_failed" if recovering else "primary_write_failed"
    assert reason in said and "Saved, but" not in said, said
    assert ("nothing was started" if action == "start" else "the stop holds in this process only") in said, said
    assert clock.enabled is False
    current = state.STATE_PATH.read_bytes()
    if recovering:
        assert json.loads(current)["bg_consciousness_enabled"] is (action == "stop")
        assert held.saved() == ((False, None), (False, None)), "restoring a copy confirms neither switch control"
    else:
        assert current == prior


def test_a_queued_tool_start_meets_the_stop_the_owner_placed_after_it(held):
    """The tool only queues; the clock decides when the supervisor runs the event, against the stop standing then."""
    from ouroboros.consciousness import OWNER_STOP, held_stop_text
    from ouroboros.tools import control
    from supervisor import events_runtime_controls

    tool = SimpleNamespace(task_id="t1", pending_events=[], drive_root=held.root, task_metadata={})
    assert control._toggle_consciousness(tool, "start") == "OK: consciousness 'start' requested."
    held.clock.stop(source=OWNER_STOP)  # /bg stop from the phone lands before the event is drained
    sent: list = []
    ctx = SimpleNamespace(consciousness=held.clock, load_state=held.state.load_state,
                          send_with_budget=lambda chat, text, **kw: sent.append((chat, text, kw)))
    events_runtime_controls._handle_toggle_consciousness(tool.pending_events[-1], ctx)
    assert sent == [(7, f"🧠 {held_stop_text('owner')}", {"role": "system", "system_type": "consciousness_notice"})]
    assert held.clock.enabled is False and held.saved() == ((True, False), (True, "owner"))


def test_status_snapshot_carries_the_alarm_facts(clock):
    snapshot = clock.clock.status_snapshot()
    assert set(snapshot) == {
        "enabled", "level", "next_wake_at", "last_wake_at", "last_wake_task_id",
        "last_wake_outcome", "last_error", "spent_24h_usd", "daily_usd", "allowance_resets_at",
        "tasks_running", "max_tasks", "live_wake_task_id", "unknown_unmetered", "integrity_degraded",
        "spend_by_cause", "counted_roots", "places_brief", "appointment_at", "live_wake_held",
        "live_wake_hold", "allowance_status", "allowance_open_rows", "allowance_room_after", "model_route", "stop_held_here",
    }
    assert snapshot["enabled"] is True and snapshot["level"] == "act"
    assert snapshot["stop_held_here"] is False
    assert snapshot["unknown_unmetered"] == 0 and snapshot["integrity_degraded"] is False
    assert snapshot["next_wake_at"].startswith("2027-") and snapshot["last_wake_at"] == ""
    assert snapshot["spent_24h_usd"] == 2.5 and snapshot["daily_usd"] == 20.0
    assert snapshot["tasks_running"] == 1 and snapshot["max_tasks"] == 2 and snapshot["live_wake_task_id"] == ""
    # The current window's own verdict; no held wake, so no hold; an absent count stays absent, never 0.
    assert snapshot["allowance_status"] == "available" and snapshot["live_wake_hold"] is None
    assert snapshot["allowance_open_rows"] is None and snapshot["allowance_room_after"] == ""


def test_status_snapshot_names_the_model_its_next_wake_thinks_with(clock, monkeypatch):
    """``model_route``: the route the next wake takes, with its local flag; ``layer`` ``consciousness`` when its own
    slot decides it (``route_choice.model_role_slot_override``), else ``main``; a route that cannot be read is null,
    never a guess."""
    from ouroboros import route_choice

    monkeypatch.setenv("OUROBOROS_MODEL", "openai/gpt-6-astra")
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv("OUROBOROS_MODEL_CONSCIOUSNESS", "anthropic/claude-opus-5-5")
    monkeypatch.setenv("USE_LOCAL_CONSCIOUSNESS", "")
    route = lambda: clock.clock.status_snapshot()["model_route"]  # noqa: E731
    assert route() == {"value": "anthropic/claude-opus-5-5", "layer": "consciousness", "local": False}
    monkeypatch.setenv("OUROBOROS_MODEL_CONSCIOUSNESS", "")
    assert route() == {"value": "openai/gpt-6-astra", "layer": "main", "local": False}
    # An empty slot's own box, checked under a cloud Main, decides the route: Main's model, run locally.
    monkeypatch.setenv("USE_LOCAL_CONSCIOUSNESS", "true")
    assert route() == {"value": "openai/gpt-6-astra", "layer": "consciousness", "local": True}
    monkeypatch.setenv("USE_LOCAL_MAIN", "true")  # equal flags: Main's own route, local
    assert route() == {"value": "openai/gpt-6-astra", "layer": "main", "local": True}
    monkeypatch.setenv("USE_LOCAL_CONSCIOUSNESS", "false")  # an unchecked box follows a local Main (owner, #3272)
    assert route() == {"value": "openai/gpt-6-astra", "layer": "main", "local": True}
    monkeypatch.setattr(route_choice, "following_route", lambda *_a, **_k: (_ for _ in ()).throw(OSError("unreadable")))
    assert route() is None


def test_the_status_view_may_ride_a_snapshot_and_a_wake_admission_never_does(clock, monkeypatch):
    """The status view shows money, so it may lag behind a contended ledger lock, and asks for the display's
    forecast; the wake ADMISSION spends it, so it reads exactly and computes none. One reader, two callers."""
    reads: list = []

    def window(root, now=None, **display_read):
        reads.append(dict(display_read))
        return dict(AVAILABLE)

    monkeypatch.setattr(clock_module, "allowance_window", window)
    clock.clock.status_snapshot()
    assert reads == [{"allow_stale": True, "forecast": True}]
    clock.clock._read_allowance(T0, admits=True)
    assert reads[-1] == {"allow_stale": False}


@pytest.fixture
def windows(clock, monkeypatch):
    """The clock's window reads: ``row`` is the next answer (as ``allowance_window``: the limit it read), ``None`` a
    failure the reader does not type; each read is kept with its kind, may take ``takes`` seconds of the monotonic
    clock, no two of whose instants are equal, and may wait at ``gate``."""
    seen = SimpleNamespace(row=dict(AVAILABLE), reads=[], takes=0.0, gate=None, clock=clock.clock, mono=0.0)
    instants = itertools.count(1)

    def window(root, now=None, allow_stale=False, forecast=False):
        row, gate = seen.row and dict(seen.row, limit_usd=float(clock_module.get_consciousness_daily_usd())), seen.gate
        seen.reads.append("display" if forecast else "wake")  # its rows are read: only the landing is left
        if gate is not None:
            assert gate.wait(30), "the test never released the read"
        if row is None:
            raise OSError("untyped")
        seen.mono += seen.takes
        return row if forecast else {key: value for key, value in row.items() if key != "room_after"}

    monkeypatch.setattr(clock_module, "allowance_window", window)
    monkeypatch.setattr(clock_module, "time", SimpleNamespace(
        time=time.time, monotonic=lambda: seen.mono + next(instants) * 1e-6))
    return seen


SPENT = dict(AVAILABLE, status="exhausted", settled_usd=20.0, remaining_usd=0.0, integrity_degraded=False)


def _reader():
    """The thread that reads behind an answer; None when there is none."""
    return next((thread for thread in threading.enumerate() if thread.name == "consciousness-allowance"), None)


def _landed(thread):
    """The read this thread carries is kept or dropped (nothing to wait for without a thread)."""
    if thread is not None:
        thread.join(10)
        assert not thread.is_alive()


def _reading(windows, count):
    """Until ``count`` reads have begun."""
    deadline = time.monotonic() + 10
    while len(windows.reads) < count:
        assert time.monotonic() < deadline, f"{len(windows.reads)} of {count} reads began"
        time.sleep(0.001)


def test_a_shown_window_stands_until_room_returns_and_is_dated_from_the_end_of_its_read(windows, monkeypatch):
    """A row that leaves moves nothing but ``room_after``, so the window outlives it; a changed limit, a passed
    ``room_after`` and a TTL after the read ended do end it. A read longer than the TTL is reused like a short one."""
    view, windows.row, windows.takes = windows.clock._allowance_view, dict(SPENT, room_after=_iso(T0 + 100)), 80.0
    first = view(T0)
    assert view(T0 + 80 + 19) is first and len(windows.reads) == 1, "19 s after an 80 s read ended"
    windows.row = dict(SPENT, room_after=_iso(T0 + 900))
    view(T0 + 101)
    assert len(windows.reads) == 2, "the room its forecast named has returned"
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "40")
    view(T0 + 182)
    assert len(windows.reads) == 3, "a changed limit is another window"
    view(T0 + 182 + 80 + 61)
    assert windows.reads == ["display"] * 4


def test_a_wakes_check_is_shown_unless_it_lacks_the_spent_days_forecast(windows):
    view, admit = windows.clock._allowance_view, windows.clock._read_allowance
    assert view(T0 + 10) and admit(T0 + 20, admits=True) is view(T0 + 30), "the same numbers a display reads"
    assert windows.reads == ["display", "wake"]
    windows.row = dict(SPENT, room_after=_iso(T0 + 900))
    admit(T0 + 40, admits=True)
    assert view(T0 + 41)["room_after"] and windows.reads == ["display", "wake", "wake", "display"]


def test_a_window_is_due_after_its_minute_whichever_way_the_clock_was_set(windows):
    view = windows.clock._allowance_view
    view(T0)
    windows.row = dict(AVAILABLE, settled_usd=3.0)
    assert view(T0 - 3600)["settled_usd"] == 3.0, "read in what is now the future: due, not fresh for an hour"
    assert view(T0 - 3600 + 59)["settled_usd"] == 3.0 and len(windows.reads) == 2


def test_a_polling_reader_takes_the_last_numbers_while_one_thread_reads_the_next(windows):
    view = windows.clock._allowance_view
    first = view(T0)
    windows.gate, windows.row = threading.Event(), dict(AVAILABLE, settled_usd=3.0)
    assert view(T0 + 61, behind=True) is first and view(T0 + 5000, behind=True) is first, "however old: it never waits"
    reader = threading.Thread(target=view, args=(T0 + 5000,), daemon=True)  # a reader that asks once wants its own
    reader.start()
    reader.join(0.05)
    assert reader.is_alive(), "it waits for its own read"
    windows.gate.set()
    _landed(reader)
    _landed(_reader())
    assert windows.reads == ["display"] * 3, "two polls shared one read behind them"
    assert view(T0 + 5001, behind=True)["settled_usd"] == 3.0


def test_one_display_read_runs_in_the_process_whoever_asks(windows, clock, monkeypatch):
    """Neither a second caller that asks before the first one's thread has run, nor the next supervisor generation's
    clock starts another; a stop and a store switch count that read, and where it ends the process may read again."""
    view, again, start = windows.clock._allowance_view, [], threading.Thread.start
    later = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: 7, now=T0)
    first = view(T0)
    later._allowance_view(T0)

    def asked_again(thread):
        if thread.name == "consciousness-allowance" and not again:
            again.append(view(T0 + 61, behind=True))
        start(thread)

    windows.gate = threading.Event()
    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", asked_again)
        assert view(T0 + 61, behind=True) is first and again == [first]
    later._allowance_view(T0 + 61, behind=True)
    _reading(windows, 3)
    assert len(windows.reads) == 3 and clock_module.tick_in_flight()
    windows.gate.set()
    _landed(_reader())
    assert not clock_module.tick_in_flight()
    later._allowance_view(T0 + 62, behind=True)
    _landed(_reader())
    assert len(windows.reads) == 4


def test_no_display_read_begins_once_a_stop_has(windows, monkeypatch):
    from ouroboros import owned_shutdown

    view = windows.clock._allowance_view
    first = view(T0)
    monkeypatch.setattr(owned_shutdown._GENERATION_STOP, "deadline", 1.0)
    assert view(T0 + 61, behind=True) is first
    _landed(_reader())
    assert len(windows.reads) == 1 and not clock_module.tick_in_flight()


@pytest.mark.parametrize("lands_first", ["older", "newer"])
@pytest.mark.parametrize("newer", ["a page that asked once", "a wake's check", "a failed read"])
def test_of_two_reads_the_one_that_began_later_is_kept(windows, newer, lands_first):
    """Whoever asked and whichever lands last: an older read hides neither newer spend nor a newer failure."""
    view = windows.clock._allowance_view
    view(T0)
    older = windows.gate = threading.Event()
    view(T0 + 61, behind=True)
    _reading(windows, 2)
    windows.row = None if newer == "a failed read" else dict(AVAILABLE, settled_usd=9.0)
    windows.gate = threading.Event()
    asking = threading.Thread(target=windows.clock._read_allowance, args=(T0 + 62,),
                              kwargs={"admits": newer == "a wake's check"}, daemon=True)
    asking.start()
    _reading(windows, 3)
    landings = [(older, _reader()), (windows.gate, asking)]
    for gate, thread in landings if lands_first == "older" else landings[::-1]:
        gate.set()
        _landed(thread)
    assert view(T0 + 63).get("settled_usd") == (None if newer == "a failed read" else 9.0)
    assert len(windows.reads) == 3, "what was kept is reused for its minute, a failure too"


def test_a_display_read_never_covers_a_check_that_came_after_it_began(windows):
    view = windows.clock._allowance_view
    view(T0)
    older = windows.gate = threading.Event()
    view(T0 + 61, behind=True)  # reads "available" ...
    _reading(windows, 2)
    windows.row, windows.gate = dict(SPENT, room_after=_iso(T0 + 900)), None
    windows.clock._read_allowance(T0 + 62, admits=True)  # ... and a wake finds the day spent meanwhile
    older.set()
    _landed(_reader())
    assert view(T0 + 63, behind=True)["status"] == "exhausted"


@pytest.mark.parametrize("ended", ["another limit was saved", "its room returned"])
@pytest.mark.parametrize("newer_lands", ["last", "first"])
def test_a_read_begun_for_a_window_that_has_ended_never_costs_a_second_wait(windows, monkeypatch, ended, newer_lands):
    """The shown window ends while a read of it is in the air: one answer waits for the window that follows, and
    whichever of the two reads lands last, that window is the one the next answer has."""
    view, windows.row = windows.clock._allowance_view, dict(SPENT, room_after=_iso(T0 + 100))
    view(T0)
    older = windows.gate = threading.Event()
    view(T0 + 61, behind=True)
    _reading(windows, 2)
    if ended == "another limit was saved":
        monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "40")
    windows.row, windows.gate = dict(AVAILABLE, settled_usd=19.0), threading.Event()
    answer = threading.Thread(target=view, args=(T0 + 101,), kwargs={"behind": True}, daemon=True)
    answer.start()
    _reading(windows, 3)
    landings = [(older, _reader()), (windows.gate, answer)]
    for gate, thread in landings if newer_lands == "last" else landings[::-1]:
        gate.set()
        _landed(thread)
    assert view(T0 + 104, behind=True)["settled_usd"] == 19.0 and len(windows.reads) == 3


def test_an_answer_that_can_start_no_thread_reads_for_itself(windows, monkeypatch):
    """A PID-limited container: the money line costs its answer one read a TTL, never the answer."""
    view = windows.clock._allowance_view
    view(T0)
    windows.row = dict(AVAILABLE, settled_usd=3.0)
    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", lambda _thread: (_ for _ in ()).throw(RuntimeError("can't start new thread")))
        assert [view(T0 + at, behind=True)["settled_usd"] for at in (61, 64)] == [3.0, 3.0]
    assert len(windows.reads) == 2
    windows.row = dict(AVAILABLE, settled_usd=4.0)
    assert view(T0 + 130, behind=True)["settled_usd"] == 3.0, "with a thread to be had it reads behind again"
    _landed(_reader())
    assert view(T0 + 131, behind=True)["settled_usd"] == 4.0


def test_an_unread_ledger_has_no_last_numbers_to_show(windows):
    view, windows.row = windows.clock._allowance_view, {"status": "allowance_unknown", "settled_usd": None}
    assert view(T0, behind=True) is view(T0 + 59, behind=True) and len(windows.reads) == 1
    windows.row = dict(AVAILABLE)
    assert view(T0 + 61, behind=True)["status"] == "available" and len(windows.reads) == 2


def test_a_spent_day_on_a_degraded_ledger_is_read_again_after_its_minute(windows):
    """It names no ``room_after``, so only a read can tell that its room has returned: no answer shows it for longer."""
    view, windows.row = windows.clock._allowance_view, dict(SPENT, integrity_degraded=True, room_after=None)
    view(T0)
    windows.row = dict(AVAILABLE, settled_usd=19.0)
    assert view(T0 + 59, behind=True)["status"] == "exhausted" and len(windows.reads) == 1
    assert view(T0 + 61, behind=True)["settled_usd"] == 19.0


def test_only_the_polled_state_shows_the_last_numbers(windows, monkeypatch):
    """Costs, the Dashboard and ``/bg status`` ask once: none is given a window whose read ended a TTL ago."""
    import server

    monkeypatch.setattr(server, "_consciousness", windows.clock)
    monkeypatch.setattr(server, "_supervisor_ready", SimpleNamespace(is_set=lambda: True))
    windows.row = dict(AVAILABLE, settled_usd=7.0)
    windows.clock._read_allowance(time.time() - 3600)
    old, windows.row = windows.clock._allowance, dict(AVAILABLE)
    assert server.app.app.state.describe_bg_consciousness_state(True)["spent_24h_usd"] == 7.0
    _landed(_reader())
    for once in (lambda: server._describe_bg_consciousness_state(True), server.app.app.state.describe_consciousness):
        windows.clock._allowance = old
        assert once()["spent_24h_usd"] == AVAILABLE["settled_usd"]


def test_a_spent_day_names_the_clocks_own_next_check_though_its_first_row_has_left(windows, monkeypatch):
    """The window outlives the reset it was read with, and MIN can hold the check past it: neither is the next check."""
    from ouroboros import consciousness_view as view

    windows.row = dict(SPENT, resets_at=_iso(T0 + FLOOR + 10), room_after=_iso(T0 + 9 * FLOOR))
    assert windows.clock.tick(T0 + FLOOR + 1) == "skipped:allowance_exhausted"
    for now in (T0 + FLOOR + 2, T0 + FLOOR + 50):  # before and after that row left
        monkeypatch.setattr(view, "time", SimpleNamespace(time=lambda now=now: now))
        line = view.describe_consciousness_state(windows.clock.status_snapshot(), True)["detail"]
        assert line.endswith(f"next check at {view._clock_of(_iso(T0 + 2 * FLOOR + 1))}."), line


def _held_wake(clock, monkeypatch, *, metadata=None, pause=None, members=()):
    """My own wake parked in the pool as the queue parks it, its durable pause row beside it."""
    from ouroboros.consciousness_wake import wake_task_metadata
    from ouroboros.task_results import write_task_result
    from supervisor import queue

    metadata = metadata if metadata is not None else wake_task_metadata(
        "act", "heartbeat", root_cost_ceiling_usd=2.99, root_cost_ceiling_source="allowance")
    pause = pause if pause is not None else {
        "pause_id": "p1", "state": "paused", "reason": "budget", "rail": "graceful_ceiling", "scope": "root",
        "task_attempt": 1, "cost_ceiling": {"state": "active", "ceiling_usd": 2.99, "root_cap_usd": 50.0,
                                            "planning_margin_usd": None, "basis": "producer_allowance"}}
    write_task_result(clock.root, "wake-held", "scheduled", metadata=metadata, budget_pause=pause)
    rows = [{"id": "wake-held", "metadata": metadata, "root_task_id": "wake-held",
             "_budget_pause": {"rail": pause.get("rail"), "reason": pause.get("reason"), "root_task_id": "wake-held"}}]
    for member_id, member_pause in members:
        write_task_result(clock.root, member_id, "scheduled", root_task_id="wake-held", parent_task_id="wake-held",
                          budget_pause=member_pause)
        rows.append({"id": member_id, "root_task_id": "wake-held", "metadata": {},
                     "_budget_pause": {"rail": member_pause["rail"], "reason": "budget", "root_task_id": "wake-held"}})
    queue.PENDING[:] = rows
    clock.clock._own_wake = {"task_id": "wake-held", "wake_cause": "own_clock", "initiator": "consciousness",
                             "finished": False}


def test_a_wake_held_at_the_allowance_it_started_with_is_said_so(clock, monkeypatch):
    from ouroboros.consciousness_view import describe_consciousness_state

    _held_wake(clock, monkeypatch)
    snapshot = clock.clock.status_snapshot()
    assert snapshot["live_wake_held"] is True and snapshot["live_wake_task_id"] == "wake-held"
    assert snapshot["live_wake_hold"] == {"cause": "allowance", "ceiling_usd": 2.99}
    assert snapshot["allowance_status"] == "available", "the current window is its own, separate fact"
    described = describe_consciousness_state(snapshot, True)
    assert described["status"] == "wake_paused"
    # The fact is the headline; what follows from it is said beneath it.
    assert described["detail"] == "Its own wake-up stopped at its allowance ($2.99)."
    assert described["detail_note"] == ("No spending estimate is available for Resume. Raising the limit alone resumes "
                                        "nothing. Stop now ends it and frees the clock for its next check.")


def test_a_wake_held_at_a_per_task_cap_raised_before_its_resume_is_not_the_allowance(clock, monkeypatch):
    """The cap bound it at launch; the owner raised the cap and pressed Resume, and it paused again at the same
    number: the saved cap is now above its ceiling, as an allowance hold's would be (the old inference's trap)."""
    from ouroboros.consciousness_view import describe_consciousness_state
    from ouroboros.consciousness_wake import wake_task_metadata

    pause = {"pause_id": "p2", "state": "paused", "reason": "budget", "rail": "graceful_ceiling", "scope": "root",
             "task_attempt": 1, "cost_ceiling": {"state": "active", "ceiling_usd": 10.0, "root_cap_usd": 80.0,
                                                 "planning_margin_usd": None, "basis": "producer_allowance"}}
    _held_wake(clock, monkeypatch, pause=pause, metadata=wake_task_metadata(
        "act", "heartbeat", root_cost_ceiling_usd=10.0, root_cost_ceiling_source="per_task_cap"))
    snapshot = clock.clock.status_snapshot()
    assert snapshot["live_wake_hold"]["cause"] == "per_task_cap"
    described = describe_consciousness_state(snapshot, True)
    assert described["detail"] == "Its own wake-up is paused at the per-task cost cap it started with ($10.00).", \
        "never the allowance's words"
    assert described["detail_note"].startswith("Changing the setting in Costs does not raise it: raise this work's cap in chat")


@pytest.mark.parametrize("next_attempt", [T0 - 100, T0 + 6000])
def test_start_after_a_long_off_period_never_announces_a_past_wake(clock, monkeypatch, next_attempt):
    clock.clock.stop()
    clock.clock._next_wake_at = next_attempt  # the clock did not advance while disabled
    monkeypatch.setattr(clock_module.time, "time", lambda: T0 + 5000)
    message = clock.clock.start()
    expected = max(next_attempt, T0 + 5000)
    assert clock.clock.enabled and clock.clock.next_wake_at == expected
    assert "next wake at" in message
    assert clock.store[NEXT_WAKE_STATE_KEY] == expected
    assert clock.store[clock_module.APPOINTMENT_STATE_KEY] == expected


def test_start_names_the_day_of_a_far_wake_and_keeps_within_a_longest_wait_given_while_it_was_off(clock, monkeypatch):
    clock.clock.stop()
    monkeypatch.setattr(clock_module.time, "time", lambda: T0 + 5000)
    monkeypatch.setenv("OUROBOROS_BG_WAKEUP_MAX", "")
    monkeypatch.setattr("ouroboros.consciousness_view._DISPLAY_ZONE", datetime.timezone.utc)
    clock.clock._next_wake_at = clock.clock._appointment_at = T0 + WEEK
    clock.store[INTERVAL_STATE_KEY] = WEEK  # the choice that made this sleep
    assert "next wake at Jan 22 " in clock.clock.start(), "a clock alone would name an hour of today"
    clock.clock.stop()
    monkeypatch.setenv("OUROBOROS_BG_WAKEUP_MAX", "3600")
    clock.clock.start()
    assert clock.clock.next_wake_at == clock.store[NEXT_WAKE_STATE_KEY] == T0 + 5000 + 3600


@pytest.mark.parametrize("pause_state", ["paused", "pausing"])
def test_finish_parked_wake_keeps_slot_and_runner_backoff(clock, monkeypatch, pause_state):
    from ouroboros.task_results import write_task_result
    write_task_result(clock.root, "wake0001", "scheduled",
                      budget_pause={"state": pause_state, "reason": "budget"})
    _launched(clock)
    clock.clock._backoff = 8
    clock.clock._wake_finished("wake0001", True, pooled=True)  # the pooled carrier's end as the clock reads it
    snapshot = clock.clock.status_snapshot()
    assert snapshot["last_wake_outcome"] == pause_state
    assert snapshot["tasks_running"] == 1
    assert clock.clock._backoff == 1


def test_finish_unreadable_wake_never_reports_done(clock, monkeypatch):
    import ouroboros.task_results as results
    _launched(clock)
    monkeypatch.setattr(results, "load_task_result", lambda *a, **k: (_ for _ in ()).throw(OSError("read failed")))
    clock.clock._wake_finished("wake0001", True, pooled=True)
    assert clock.clock.status_snapshot()["last_wake_outcome"] == "unknown"
    assert clock.clock._backoff == 1


def test_finish_before_dispatch_budget_pause_is_not_done(clock):
    from ouroboros.task_results import write_task_result
    write_task_result(clock.root, "wake0001", "scheduled", reason_code="budget_exhausted",
                      resource_limit={"replay_safe": True, "physical_calls": 0})
    _launched(clock)
    clock.clock._wake_finished("wake0001", True, pooled=True)
    assert clock.clock.status_snapshot()["last_wake_outcome"] == "paused"
    assert clock.clock._backoff == 1


def test_off_names_the_roots_it_leaves_running_on_my_humans_cited_words(clock, monkeypatch):
    """Owner 06.11 (3A): the switch stops autonomous work, not work started on a verified cite of my human's words,
    and its one Main row says which roots keep running and on which words; without such roots it adds nothing."""
    import supervisor.consciousness_carriers as carriers
    from ouroboros.schedule_contract import keep_corpus_text
    from supervisor import queue as q

    cited = {"source": "place_owner", "content": "Проверь экономику", "basis": "cited", "carried": True}
    pending = [{"id": "cited-root", "metadata": {"work_kind": "owner", "owner_corpus": [cited]}},
               {"id": "owner-door-root", "metadata": {"work_kind": "owner", "owner_corpus": [{"source": "initial_user", "content": "x"}]}},
               {"id": "own-root", "metadata": {"initiator": "consciousness", "work_kind": "consciousness", "owner_corpus": [cited]}}]
    monkeypatch.setattr(q, "PENDING", pending)
    span = {**cited, "content": "Проверь экономику и напиши мне", "cited": "Проверь экономику"}  # the whole message, the span named
    monkeypatch.setattr(q, "RUNNING", {"cited-running": {"task": {"id": "cited-running", "metadata": {
        "work_kind": "owner", "owner_corpus": [{"source": "owner_mailbox", "content": "y"}, span]}}}})
    assert carriers.cited_owner_roots() == [("cited-root", "Проверь экономику"), ("cited-running", "Проверь экономику")]
    schedules = [{"id": "sched-1", "enabled": True, "writer_kind": "owner", "task": {"metadata": {"owner_corpus": [span]}}},
                 {"id": "sched-off", "enabled": False, "writer_kind": "owner", "task": {"metadata": {"owner_corpus": [span]}}},
                 {"id": "sched-own", "enabled": True, "writer_kind": "consciousness", "task": {"metadata": {"owner_corpus": [span]}}}]
    schedules.append({**schedules[0], "id": "edited", "task": {"text": "Prepare a different report.", "metadata": {
        "owner_corpus": [span], "objective_author": {"kind": "schedule_api"}}}})
    schedules[0]["task"]["text"] = "Prepare the requested report."
    keep_corpus_text(schedules[0])
    schedules.append({**schedules[0], "id": "finished-before-the-sweep",
                      "trigger": {"type": "cron", "expr": "*/5 * * * *"}, "until": "2000-01-01T13:00:00Z"})
    monkeypatch.setattr(q, "list_scheduled_tasks", lambda _root=None: {"tasks": schedules})
    assert carriers.cited_owner_schedules(None) == [("sched-1", "Проверь экономику")]
    stopped = []
    monkeypatch.setattr(carriers, "stop_pooled_wake", stopped.append)
    assert clock.clock.stop() == ("Consciousness off: Ouroboros acts only when you write to it. Stopping now: «own-root»."
                                  "\nKept running on your words (task cited-root): «Проверь экономику»"
                                  "\nKept running on your words (task cited-running): «Проверь экономику»"
                                  "\nKept firing on your words (schedule sched-1): «Проверь экономику»")
    assert set(stopped) <= {"own-root"}, "only the autonomous root is stopped; the cited ones keep running"
    monkeypatch.setattr(q, "PENDING", []); monkeypatch.setattr(q, "RUNNING", {}); schedules.clear()
    assert clock.clock.stop() == "Consciousness is already off."


def test_a_wake_whose_child_paused_first_at_the_inherited_ceiling_is_held_by_its_allowance(clock, monkeypatch):
    """Child first: the member holding the wake's number paused at it and latched the tree, so the wake's own next
    send was refused at the root; the member's row proves the cause, read only for that refusal."""
    refused = {"pause_id": "p3", "state": "paused", "reason": "budget", "rail": "dispatch_refused", "scope": "root",
               "task_attempt": 1}
    child = {"pause_id": "c1", "state": "paused", "reason": "budget", "rail": "graceful_ceiling", "scope": "root",
             "task_attempt": 1, "cost_ceiling": {"state": "active", "ceiling_usd": 2.99, "root_cap_usd": 50.0,
                                                 "planning_margin_usd": None, "basis": "root_resolved_ceiling"}}
    _held_wake(clock, monkeypatch, pause=refused, members=[("wake-child", child)])
    assert clock.clock.status_snapshot()["live_wake_hold"] == {"cause": "allowance", "ceiling_usd": 2.99}
    # Without that member the same refusal is the per-task fence, never the allowance.
    _held_wake(clock, monkeypatch, pause=refused)
    assert clock.clock.status_snapshot()["live_wake_hold"]["cause"] == "per_task_fence"
