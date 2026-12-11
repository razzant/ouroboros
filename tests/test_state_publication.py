"""``/api/state`` is one versioned display publication and ``/api/health`` a liveness read (cost laws L6, L12).

Equality laws, not timings: concurrent readers share one production; a cancelled reader starts nothing;
an unchanged revision serves the held publication without reading a task body; a real change produces
again; the health answer takes no executor hop and no store read; the client shape is unchanged.
"""
import asyncio
import json
import pathlib
import threading
import types

import pytest
from starlette.requests import Request

from ouroboros import store, task_store, usage_store
from ouroboros.gateway import state as gateway_state, state_publication as publication
from tests._bindings import save_bindings
from tests._budget_pause_exact_helpers import _install_queue
from tests.test_hot_facts import _task

# The StateResponse fields /api/state answered before the publication (gateway/state.py at 1d88f843b).
STATE_FIELDS = {
    "uptime", "workers_alive", "workers_total", "pending_count", "running_count", "spent_usd", "budget_limit",
    "budget_pct", "branch", "sha", "evolution_enabled", "bg_consciousness_enabled", "state_quality",
    "evolution_cycle", "evolution_state", "bg_consciousness_state", "spent_calls", "supervisor_ready",
    "supervisor_error", "boot", "runtime_mode", "context_mode", "subagents_mode", "subagents_availability",
    "context_mode_auto_low", "effort_range", "safety_mode", "skills_repo_configured", "github_token_configured",
    "computers",
    "accounting", "projects", "project_messages_revision", "project_listable_count", "project_chat_ids",
    "main_visible_revision", "task_bindings", "task_bindings_revision", "task_bindings_unchanged", "active_direct_turns", "active_chat_activities",
    "active_chat_activities_complete", "current_questions", "current_questions_complete", "current_questions_gaps",
    "main_attention", "main_attention_complete", "main_attention_gaps", "works", "rooms", "work_summary",
    "works_complete", "works_gaps", "served_ui",
} | {"main_route", "processing_tiers", "main_chat", "media_recipients", "panic_recovery", "panic_recovery_complete", "panic_recovery_reason"}


@pytest.fixture
def serving(tmp_path, monkeypatch):
    from ouroboros import config, utils
    from supervisor import queue as queue_mod
    from supervisor.active_activity import get_direct_activity_registry

    root = tmp_path / "data"
    (root / "state").mkdir(parents=True)
    (root / "logs").mkdir(parents=True)
    usage_store.migrate_from_journal(root)
    queue, _state, workers = _install_queue(root, monkeypatch)
    monkeypatch.setattr(config, "REPO_DIR", tmp_path / "no-checkout")
    monkeypatch.setattr(queue_mod, "get_evolution_status_snapshot", lambda **_kwargs: {})
    # The files this test writes are seconds old; the racy-stamp guard is about coarse clocks, not APFS.
    monkeypatch.setattr(utils, "_RACY_NS", 0)
    get_direct_activity_registry().clear()
    app = types.SimpleNamespace(state=types.SimpleNamespace(drive_root=root, app_start=0.0))
    yield types.SimpleNamespace(root=root, app=app, queue=queue, workers=workers)
    get_direct_activity_registry().clear()


def _request(app, query=b""):
    return Request({"type": "http", "method": "GET", "path": "/api/state", "headers": [], "query_string": query,
                    "scheme": "http", "server": ("test", 80), "client": ("test", 1), "app": app})


def _get(app, query=b""):
    return asyncio.run(gateway_state.api_state(_request(app, query)))


def _payload(response):
    def no_duplicates(pairs):
        keys = [key for key, _ in pairs]
        assert len(keys) == len(set(keys)), f"duplicate keys: {keys}"
        return dict(pairs)

    assert response.status_code == 200, response.body
    return json.loads(response.body, object_pairs_hook=no_duplicates)


def _counting(monkeypatch, target, name):
    calls, real = [], getattr(target, name)

    def counted(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(target, name, counted)
    return calls


def _gated_production(monkeypatch):
    calls, gate, real = [], threading.Event(), gateway_state._state_snapshot

    def gated(request, direct=None, checkout=None):
        calls.append(1)
        assert gate.wait(30), "the test never released the production"
        return real(request, direct=direct, checkout=checkout)

    monkeypatch.setattr(gateway_state, "_state_snapshot", gated)
    return calls, gate


def test_the_answer_keeps_the_client_shape_and_names_its_generation(serving):
    response = _get(serving.app)
    payload = _payload(response)
    assert set(payload) == STATE_FIELDS
    # Both the current and legacy client fields describe the same effective position.
    position = payload["bg_consciousness_state"]
    assert isinstance(position, dict)
    if "enabled" in position:
        assert payload["bg_consciousness_enabled"] is position["enabled"]
    assert response.headers["cache-control"] == "no-store"
    assert response.headers[publication.GENERATION_HEADER] == "1"
    assert float(response.headers[publication.AGE_HEADER]) >= 0.0
    assert isinstance(payload["task_bindings"], dict) and payload["task_bindings_unchanged"] is False
    assert payload["boot"]["phase"] in {"starting", "serving", "ready", "failed"}


def test_clock_startup_changes_the_publication_even_without_a_panic_queue(tmp_path, monkeypatch):
    for name in ("probe", "_direct_turns_source", "checkout_identities"):
        monkeypatch.setattr(publication, name, lambda *args, **kwargs: ((), None))
    monkeypatch.setattr(publication, "_panic_queue_state", lambda *_: "queue_unowned")
    publisher = publication.Publisher(str(tmp_path))

    def produce(*_):
        return {"fields": {}, "task_bindings": {}}

    starting = publisher.refresh(produce)
    assert publisher.refresh(produce) is starting
    failed = publisher.refresh(produce, supervisor_failed=True)
    ready = publisher.refresh(produce, tasks_ready=True)
    assert (starting.generation, failed.generation, ready.generation) == (1, 2, 3)
    assert publisher.refresh(produce, tasks_ready=True) is ready


@pytest.mark.parametrize("starts_ready", [False, True], ids=["becomes-ready", "readiness-clears"])
def test_panic_recovery_completeness_matches_census_and_response_readiness(serving, monkeypatch, starts_ready):
    ready = threading.Event()
    if starts_ready:
        ready.set()
    serving.app.state.supervisor_ready_event = ready
    snapshot = gateway_state._state_snapshot

    def changes_readiness(request, direct=None, checkout=None):
        payload = snapshot(request, direct=direct, checkout=checkout)
        if starts_ready:
            ready.clear()
        else:
            ready.set()
        return payload

    monkeypatch.setattr(gateway_state, "_state_snapshot", changes_readiness)
    first = _get(serving.app)
    payload = _payload(first)
    assert payload["boot"]["tasks_ready"] is not starts_ready
    assert payload["active_chat_activities_complete"] is True
    assert payload["panic_recovery"] == [] and payload["panic_recovery_complete"] is False
    assert payload["panic_recovery_reason"] == "not_ready", "startup speaks over a held whole or failed census"
    if starts_ready:
        return
    after = _get(serving.app)
    assert after.headers[publication.GENERATION_HEADER] != first.headers[publication.GENERATION_HEADER]
    assert _payload(after)["panic_recovery_complete"] is True
    assert _payload(after)["panic_recovery_reason"] is None
    assert _get(serving.app).headers[publication.GENERATION_HEADER] == after.headers[publication.GENERATION_HEADER]


def _ready_boot(serving, monkeypatch):
    from ouroboros import server_liveness

    boot = server_liveness.BootDocument()
    monkeypatch.setattr(server_liveness, "BOOT", boot)
    boot.serving()
    boot.steps_done()
    ready = threading.Event()
    ready.set()
    serving.app.state.supervisor_ready_event = serving.app.state.supervisor_init_done_event = ready


@pytest.mark.parametrize("unowned", ["not-initialized", "saved-queue"],
                         ids=["providerless-boot", "saved-queue-not-restored"])
def test_ready_boot_does_not_claim_an_unowned_queue_is_empty(serving, monkeypatch, unowned):
    _ready_boot(serving, monkeypatch)
    if unowned == "not-initialized":
        monkeypatch.setattr(serving.queue, "INITIALIZED", False)
    else:
        serving.queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps({
            "pending": [{"id": "saved", "task": {"id": "saved", "chat_id": 1}}], "running": []}), encoding="utf-8")

    payload = _payload(_get(serving.app))
    assert payload["boot"]["phase"] == "ready" and payload["boot"]["tasks_ready"] is True
    assert payload["active_chat_activities_complete"] is True
    assert payload["panic_recovery"] == [] and payload["panic_recovery_complete"] is False
    assert payload["panic_recovery_reason"] == "queue_unowned"


def _subread_fails(monkeypatch):
    real = gateway_state._chat_activities_snapshot_safe

    def gap(*args, availability, **kwargs):
        rows = real(*args, availability=availability, **kwargs)
        availability["complete"] = False
        return rows

    monkeypatch.setattr(gateway_state, "_chat_activities_snapshot_safe", gap)


@pytest.mark.parametrize("failure", ["unreadable-saved-queue", "hold-without-identity", "census-sub-read",
                                     "sub-read-of-an-unowned-queue"])
def test_a_ready_hosts_failed_census_read_is_named_and_never_hidden_behind_custody(serving, monkeypatch, failure):
    """#4378: the reason the list is not whole. A failed read (the saved queue's strict read, a hold without a durable
    identity, a census sub-read) is "read_failed", which the page speaks for; it outranks an unowned queue."""
    _ready_boot(serving, monkeypatch)
    if failure == "unreadable-saved-queue":
        serving.queue.QUEUE_SNAPSHOT_PATH.write_text("{not json", encoding="utf-8")
    elif failure == "hold-without-identity":
        monkeypatch.setattr(gateway_state, "_panic_recovery", lambda *_args: ([], False))
    else:
        _subread_fails(monkeypatch)
        if failure == "sub-read-of-an-unowned-queue":
            monkeypatch.setattr(serving.queue, "INITIALIZED", False)
    payload = _payload(_get(serving.app))
    assert payload["boot"]["tasks_ready"] is True and payload["panic_recovery_complete"] is False
    assert payload["panic_recovery_reason"] == "read_failed", payload["panic_recovery_reason"]


def test_a_whole_census_on_a_ready_host_names_no_reason(serving, monkeypatch):
    _ready_boot(serving, monkeypatch)
    payload = _payload(_get(serving.app))
    assert payload["panic_recovery_complete"] is True and payload["panic_recovery_reason"] is None


def test_a_reason_that_changes_alone_is_a_new_publication(serving, monkeypatch):
    """Unowned and unreadable both publish false: the reason is part of what the publication holds and compares."""
    _ready_boot(serving, monkeypatch)
    snapshot = serving.queue.QUEUE_SNAPSHOT_PATH
    snapshot.write_text(json.dumps({"pending": [{"id": "saved", "task": {"id": "saved", "chat_id": 1}}],
                                    "running": []}), encoding="utf-8")
    first = _get(serving.app)
    assert _payload(first)["panic_recovery_reason"] == "queue_unowned"
    assert _get(serving.app).headers[publication.GENERATION_HEADER] == first.headers[publication.GENERATION_HEADER]
    from supervisor import queue_snapshot

    def unreadable(*, require_readable=False):  # the same file and revisions; only its strict read now fails
        raise ValueError("saved queue unreadable")

    monkeypatch.setattr(queue_snapshot, "saved_queue_unowned", unreadable)
    second = _get(serving.app)
    assert second.headers[publication.GENERATION_HEADER] != first.headers[publication.GENERATION_HEADER]
    assert _payload(second)["panic_recovery_complete"] is False
    assert _payload(second)["panic_recovery_reason"] == "read_failed"


def test_state_keeps_the_sidebar_feed_capped_and_reports_the_full_listable_count(serving, monkeypatch):
    """The feed and its count come from one registry read: a later read here would see one more room, as when another
    writer adds one between two reads, and the count would then claim a room the feed's own read never saw."""
    from ouroboros import projects_registry as registry

    for index in range(60):
        registry.create_project(serving.root, f"project-{index:03d}", name=f"Project {index:03d}", origin="owner_ui")
    reads, real = [], registry.list_sidebar_projects

    def spliced(drive_root, *, require_readable=False):
        rows = real(drive_root, require_readable=require_readable)
        reads.append(len(rows))
        return rows if len(reads) == 1 else [*rows, {**rows[0], "id": "created-between-reads", "chat_id": 99_999}]

    monkeypatch.setattr(registry, "list_sidebar_projects", spliced)
    payload = _payload(_get(serving.app))
    assert reads == [60], "the state production read the registry's listable rows more than once"
    assert len(payload["projects"]) == 50
    assert payload["project_listable_count"] == 60


def test_a_room_that_is_the_owners_turn_always_has_its_row_in_the_feed(serving, monkeypatch):
    """The Projects header's amber stands for a row the owner can reach: a listable Project whose room is the owner's
    turn joins the feed beyond its recent slice, in message order after the pins. Without such a room the feed is the
    capped one, byte for byte, also when the amber room is already in it."""
    from ouroboros import projects_registry as registry
    from ouroboros.gateway import work_projection

    for index in range(60):
        registry.create_project(serving.root, f"project-{index:03d}", name=f"Project {index:03d}", origin="owner_ui")
    capped = gateway_state._state_snapshot(_request(serving.app))["projects"]
    everything = registry.projects_summary(serving.root, limit=None, by_message=True)
    [beyond] = [row for row in everything if row["id"] not in {row["id"] for row in capped}][:1]
    real = work_projection.works_snapshot
    amber = []

    def with_amber(*args, **kwargs):
        works = real(*args, **kwargs)
        return {**works, "rooms": {**works["rooms"], **{str(chat): {"amber": True, "turn": [{}]} for chat in amber}}}

    monkeypatch.setattr(work_projection, "works_snapshot", with_amber)
    amber[:] = [capped[0]["chat_id"]]
    assert gateway_state._state_snapshot(_request(serving.app))["projects"] == capped
    amber[:] = [beyond["chat_id"]]
    fed = gateway_state._state_snapshot(_request(serving.app))["projects"]
    assert len(fed) == len(capped) + 1 and beyond in fed
    assert [row["id"] for row in fed] == [row["id"] for row in everything if row in capped or row == beyond]


def test_concurrent_readers_share_one_production_even_when_nothing_could_be_reused(serving, monkeypatch):
    real_probe = publication.probe
    monkeypatch.setattr(publication, "probe", lambda *a, **k: (*real_probe(*a, **k), object()))  # never equal
    calls, gate = _gated_production(monkeypatch)

    async def scenario():
        readers = [asyncio.ensure_future(gateway_state.api_state(_request(serving.app))) for _ in range(5)]
        await asyncio.sleep(0.2)  # every reader now waits on the one refresh, blocked inside its production
        gate.set()
        return await asyncio.gather(*readers)

    responses = asyncio.run(scenario())
    assert len(calls) == 1, "five concurrent readers ran five productions"
    assert {response.headers[publication.GENERATION_HEADER] for response in responses} == {"1"}
    assert len({json.dumps({k: v for k, v in _payload(r).items() if k != "uptime"}, sort_keys=True)
                for r in responses}) == 1


def test_a_cancelled_reader_starts_nothing_and_its_refresh_serves_the_next(serving, monkeypatch):
    calls, gate = _gated_production(monkeypatch)

    async def scenario():
        first = asyncio.ensure_future(gateway_state.api_state(_request(serving.app)))
        await asyncio.sleep(0.2)  # its refresh is in flight
        first.cancel()
        second = asyncio.ensure_future(gateway_state.api_state(_request(serving.app)))
        await asyncio.sleep(0.2)
        assert len(calls) == 1, "the cancellation or the next reader started a second production"
        gate.set()
        response = await second
        with pytest.raises(asyncio.CancelledError):
            await first
        return response

    response = asyncio.run(scenario())
    assert len(calls) == 1
    assert response.headers[publication.GENERATION_HEADER] == "1"

    async def abandoned():
        lone = asyncio.ensure_future(gateway_state.api_state(_request(serving.app)))
        await asyncio.sleep(0.05)
        lone.cancel()
        held = serving.app.state.state_publication
        while held._flight is not None and not held._flight[1].done():
            await asyncio.sleep(0.02)  # the shared refresh finishes for nobody: no new one starts

    asyncio.run(abandoned())
    assert len(calls) == 1, "an unchanged revision needs no production, even for a reader that left"


@pytest.mark.parametrize("initial_on,reverse", [(False, False), (True, False), (False, True)])
def test_a_settings_save_cannot_be_confirmed_by_an_older_shared_production(serving, monkeypatch, initial_on, reverse):
    """Real POST and GET handlers: a post-save reader may join the old flight but must not receive its old value.
    Concurrent readers share the one replacement; a later deliberate reversal wins, not the first save's value."""
    from ouroboros import config
    from ouroboros.gateway import settings

    path = serving.root / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    path.write_text(json.dumps({"OUROBOROS_MODEL": "claudexor::codex=gpt-6",
        "OUROBOROS_ENGINE_CONNECTIONS": [{"name": "vps", "ssh_host": "example.invalid"}],
        "OUROBOROS_NEW_SESSIONS_COMPUTER": "vps" if initial_on else ""}), encoding="utf-8")
    for name in ("_start_supervisor_if_needed_for_request", "_apply_settings_to_env", "_apply_settings_save_side_effects"):
        monkeypatch.setattr(settings, name, lambda *_a, **_k: None)
    monkeypatch.setattr(settings, "apply_runtime_provider_defaults", lambda document: (document, False, []))
    captured, release = threading.Event(), threading.Event()
    real, calls = gateway_state._state_snapshot, []

    def gated(request, direct=None, checkout=None):
        snapshot = real(request, direct=direct, checkout=checkout)
        calls.append(snapshot["computers"]["new_sessions"] == "vps")
        if len(calls) == 1:
            captured.set()
            assert release.wait(20), "test did not release the older production"
        return snapshot

    monkeypatch.setattr(gateway_state, "_state_snapshot", gated)

    async def save(on):
        body = json.dumps({"OUROBOROS_NEW_SESSIONS_COMPUTER": "vps" if on else ""}).encode()
        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}
        request = Request({"type": "http", "method": "POST", "path": "/api/settings",
                           "headers": [], "query_string": b"", "scheme": "http", "app": serving.app}, receive)
        result = await settings.api_settings_post(request)
        assert result.status_code == 200, result.body
        assert json.loads(result.body)["status"] == "saved"

    async def scenario():
        first = asyncio.create_task(gateway_state.api_state(_request(serving.app)))
        try:
            assert await asyncio.to_thread(captured.wait, 20)
            await save(not initial_on)
            if reverse:
                await save(initial_on)
            readers = [asyncio.create_task(gateway_state.api_state(_request(serving.app))) for _ in range(5)]
            await asyncio.sleep(0)  # all five have joined the blocked producer
        finally:
            release.set()
        return await first, await asyncio.gather(*readers)

    before, after = asyncio.run(scenario())
    expected = initial_on if reverse else not initial_on
    assert (_payload(before)["computers"]["new_sessions"] == "vps") == initial_on
    assert [_payload(response)["computers"]["new_sessions"] == "vps" for response in after] == [expected] * 5
    assert calls == [initial_on, expected], "the intervening saves need one shared new production, not one per reader"
    assert {response.headers[publication.GENERATION_HEADER] for response in after} == {"2"}
    assert _get(serving.app).headers[publication.GENERATION_HEADER] == "2", "unchanged reads reuse that publication"


def test_an_unchanged_revision_serves_the_held_publication_without_reading_a_task_body(serving, monkeypatch):
    with store.open_store(serving.root, write=True) as txn:
        _task(txn, "queued-task", queued_at="2026-11-02T00:00:00Z", chat_id=1)
        _task(txn, "working-task", chat_id=1)
    serving.workers.PENDING[:] = [{"id": "queued-task", "queued_at": "2026-11-02T00:00:00Z", "chat_id": 1}]
    serving.workers.RUNNING["working-task"] = {"task": {"id": "working-task", "chat_id": 1}, "attempt": 1,
                                               "started_at": 1}
    first = _get(serving.app)
    assert {row["activity_id"] for row in _payload(first)["active_chat_activities"]} == {"queued-task",
                                                                                         "working-task"}
    productions = _counting(monkeypatch, gateway_state, "_state_snapshot")
    bodies = _counting(monkeypatch, task_store, "read_document")
    second = _get(serving.app)
    assert productions == [] and bodies == [], "an unchanged revision re-read the census"
    assert second.headers[publication.GENERATION_HEADER] == first.headers[publication.GENERATION_HEADER]
    assert {k: v for k, v in _payload(second).items() if k != "uptime"} == \
        {k: v for k, v in _payload(first).items() if k != "uptime"}
    # Companion: a real change (a store write) is produced again and shows.
    with store.open_store(serving.root, write=True) as txn:
        _task(txn, "working-task", chat_id=1, status="running", focus="moved")
    third = _get(serving.app)
    assert len(productions) == 1 and third.headers[publication.GENERATION_HEADER] == "2"


@pytest.mark.parametrize("subject", ["root", "helper"])
def test_a_confirmed_park_crosses_the_hard_deadline_in_the_published_state(serving, monkeypatch, subject):
    """No Resume attempt, queue write, or supervisor tick is needed to retire the now-dead offer."""
    import time
    from datetime import datetime, timezone

    from ouroboros.task_results import load_task_result, write_task_result
    from tests._budget_pause_exact_helpers import _parked

    now = [time.time()]
    edge = round(now[0]) + 60
    end = datetime.fromtimestamp(edge, timezone.utc).isoformat()
    tree = "park-tree"
    target = tree if subject == "root" else "expired-helper"
    for task_id, deadline in ((target, {"deadline_at": end}), ("unexpired-park", {"execution_timeout_sec": 1})):
        is_helper = task_id == "expired-helper"
        lineage = {"parent_task_id": tree, "delegation_role": "subagent"} if is_helper else {"delegation_role": "root"}
        root_id = tree if is_helper else task_id
        _parked(serving.root, monkeypatch, task_id=task_id, root_task_id=root_id,
                extra={"chat_id": 1, **lineage, **deadline})
        write_task_result(serving.root, task_id, "scheduled", chat_id=1, root_task_id=root_id, **lineage, **deadline)
    if subject == "helper":
        write_task_result(serving.root, tree, "running", chat_id=1, root_task_id=tree, delegation_role="root")
        serving.workers.RUNNING[tree] = {"task": {"id": tree, "chat_id": 1, "root_task_id": tree},
                                         "attempt": 1, "started_at": now[0]}
    monkeypatch.setattr(time, "time", lambda: now[0])

    def read():
        response = _get(serving.app)
        body = _payload(response)
        work = next(row for row in body["works"] if row["work_id"] == tree)
        neighbor = next(row for row in body["works"] if row["work_id"] == "unexpired-park")
        assert {row["action"] for row in neighbor["controls"]} >= {"resume"}
        return (response.headers[publication.GENERATION_HEADER], work["members"]["states"][target],
                [row for row in work["controls"] if row["target"] == target])

    now[0] = edge - 0.001
    before, member, controls = read()
    assert member["activity"] == "paused" and member["release"] == "mind"
    assert "close" not in {row["action"] for row in controls}
    assert read()[0] == before, "quiet state should reuse its publication before the deadline"

    now[0] = edge
    after, member, controls = read()
    assert after != before, "crossing the deadline alone must invalidate the old publication"
    assert member["because"][0]["code"] == "deadline_expired"
    assert "close" in {row["action"] for row in controls}
    assert "resume" not in {row["action"] for row in controls}
    assert load_task_result(serving.root, target)["status"] == "scheduled", "reading is not a Close press"
    now[0] += 5
    assert read()[0] == after, "an elapsed deadline is not a recurring publication trigger"


def test_a_cached_member_tail_expires_without_a_queue_or_custody_write(serving, monkeypatch):
    from ouroboros import delegate_collection, delegate_custody, delegate_feed
    from tests.test_owner_pause import _live_tree

    _live_tree(serving.root, serving.workers)
    for worker in serving.workers.RUNNING.values():
        worker["owner_wait"] = {"state": "waiting", "reason": "sleep", "task_attempt": 1, "sleep": {"mode": "warm"}}
    run = {"task_id": "child-run", "root_task_id": "root-1", "run_id": "r", "invocation_id": "inv"}
    assert delegate_custody.emit(serving.root, delegate_custody.STARTED, run)
    clock = [100.0]
    fact = {**run, "answered": True, "run_state": "running", "at": clock[0]}
    monkeypatch.setattr(delegate_feed, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(delegate_collection, "body_runtime", lambda _root: types.SimpleNamespace(observation=lambda _: fact))

    def read():
        response = _get(serving.app)
        body = _payload(response)
        [work] = body["works"]
        [tail] = work["members"]["states"]["child-run"]["tails"]
        assert work["tails"] == [tail]
        assert work["live"] is (tail["state"] == "live")
        room = body["rooms"]["0"]  # the synthetic tree's chat_id
        assert room["mark"] == {"live": "moving", "unknown": "ring", "open": "still"}[tail["state"]]
        return response.headers[publication.GENERATION_HEADER], tail["state"]

    first, state = read()
    assert state == "live"
    fact["at"] = clock[0] = 101.0
    assert read() == (first, "live")  # an identical heartbeat requires no census rebuild
    clock[0] += delegate_feed._OBSERVATION_CURRENT_SEC + 1
    expired, state = read()
    assert expired != first and state == "unknown"
    fact.update(at=clock[0], run_state="queued")
    assert read()[1] == "open"


def test_publication_reprobes_an_effective_child_root_after_it_changes(serving, monkeypatch):
    """A split-drive effective result is a publication dependency, not only a budget root."""
    child = str(serving.root / "child-drive")
    revision = [1]
    productions = []

    def fake_probe(_root, roots=frozenset(), **_kwargs):
        return (tuple(sorted(roots)), revision[0])

    def produce(_direct, _checkout):
        productions.append(1)
        return {"fields": {}, "task_bindings": {}, "roots": [child], "jobs": {}}

    monkeypatch.setattr(publication, "probe", fake_probe)
    held = publication.Publisher(str(serving.root))
    held.refresh(produce)
    held.refresh(produce)
    # The first refresh learns the split-drive dependency; the following
    # refresh publishes that expanded probe key, then the key is stable.
    held.refresh(produce)
    assert productions == [1, 1]
    revision[0] = 2
    held.refresh(produce)
    assert productions == [1, 1, 1]


def test_bindings_the_client_holds_are_not_sent_again(serving):
    first = _payload(_get(serving.app))
    revision = first["task_bindings_revision"]
    assert revision
    again = _get(serving.app, f"bindings_since={revision}".encode())
    payload = _payload(again)
    assert payload["task_bindings"] is None and payload["task_bindings_unchanged"] is True
    assert again.headers[publication.GENERATION_HEADER] == "1"
    stale = _payload(_get(serving.app, b"bindings_since=other"))
    assert stale["task_bindings"] == first["task_bindings"] and stale["task_bindings_unchanged"] is False


def test_only_project_times_move_the_public_message_revision(serving):
    from ouroboros import dialogue_store as ds, projects_registry as registry, room_messages

    root = serving.root
    room = registry.create_project(root, "messages", name="Messages", origin="owner_ui")["chat_id"]
    ds.ensure(root)
    room_messages.run(root, lambda: False)
    before = _payload(_get(serving.app))["project_messages_revision"]
    assert before
    for index, (chat, direction) in enumerate(((1, "in"), (1, "out"), (12345, "in"))):
        ds.append(root, "chat", {"ts": f"2026-01-01T00:0{index}:00Z", "chat_id": chat,
                                 "direction": direction, "text": "Outside Projects"}, feed=True, appearances=[])
        assert _payload(_get(serving.app))["project_messages_revision"] == before
    ds.append(root, "chat", {"ts": "2026-01-01T01:00:00Z", "chat_id": room,
                             "direction": "in", "text": "Owner request"}, feed=True, appearances=[])
    after = _payload(_get(serving.app))
    assert after["project_messages_revision"] != before
    project = next(row for row in after["projects"] if row["chat_id"] == room)
    assert project["last_message_at"] == "2026-01-01T01:00:00Z" and project["visible_revision"] == 1
    # An older delivery moves arrival/unread, but not the latest original event time.
    ds.append(root, "chat", {"ts": "2026-01-01T00:00:00Z", "chat_id": room,
                             "direction": "out", "text": "Delayed answer"}, feed=True, appearances=[])
    assert _payload(_get(serving.app))["project_messages_revision"] == after["project_messages_revision"]
    ds.append(root, "chat", {"ts": "2026-01-01T02:00:00Z", "chat_id": 1, "direction": "out",
                             "type": "main_notice", "text": "Also shown in the Project"},
              feed=True, appearances=[f"room:{room}"], shown_in=[room])
    assert _payload(_get(serving.app))["project_messages_revision"] != after["project_messages_revision"]


def _key(serving):
    return publication.probe(str(serving.root))


def test_each_source_the_body_reads_moves_the_revision(serving):
    from supervisor import state as supervisor_state
    from supervisor.active_activity import get_direct_activity_registry

    base = _key(serving)
    assert _key(serving) == base, "an unchanged root probes equal"
    with store.open_store(serving.root, write=True) as txn:
        _task(txn, "new-task")
    after_store = _key(serving)
    assert after_store != base
    serving.workers.PENDING.append({"id": "new-task"})
    after_queue = _key(serving)
    assert after_queue != after_store
    serving.workers.RUNNING["new-task"] = {"task": {"id": "new-task"}, "attempt": 1}
    after_running = _key(serving)
    serving.workers.RUNNING["new-task"]["active_llm_call"] = {"model_activity": {"phase": "reasoning"}}
    assert _key(serving) != after_running, "a live model activity the queue documents omit"
    after_activity = _key(serving)
    serving.workers.RUNNING["new-task"]["turn_phase"] = "context_building"
    assert _key(serving) != after_activity, "a start step its frames land (#2862) the queue documents omit"
    after_activity = _key(serving)
    serving.workers.RUNNING["new-task"]["context_attempt"] = {"attempt_id": "a1", "ledger_state": "dispatched"}
    assert _key(serving) != after_activity, "a sent attempt's context the queue documents omit"
    after_activity = _key(serving)
    supervisor_state.STATE_PATH.write_text(json.dumps({"evolution_cycle": 3}), encoding="utf-8")
    after_state = _key(serving)
    assert after_state != after_activity
    get_direct_activity_registry().register("direct-turn", 1)
    after_direct = _key(serving)
    assert after_direct != after_state
    save_bindings(serving.root, {"bindings": {}})  # the bindings rows written (an emptied map is a new revision)
    after_bindings = _key(serving)
    assert after_bindings != after_direct

    def bindings(key):
        return next(part for part in key if part[0] == "bindings")

    assert bindings(after_bindings) != bindings(after_direct) and _key(serving) == after_bindings, \
        "the bindings' own revision moved, and provably (an unchanged root probes equal again)"


def test_a_recorded_stop_and_the_presence_author_census_move_the_revision(serving, monkeypatch):
    """Two body facts no queue or store revision announces: a recorded Stop a live Presence turn has not taken yet
    (its work's ``stop_requested``: the cancel-intent projection) and whether the Presence author census could read
    every held witness (one released makes the census whole again)."""
    from ouroboros import conversation_lease
    from ouroboros.cancel_intents import request_cancel

    def presence(key):
        return next(part for part in key if part[0] == "presence")

    before = presence(_key(serving))
    request_cancel(serving.root, "a-live-turn", source="http_cascade", requested_stop_policy="immediate")
    assert presence(_key(serving)) != before
    monkeypatch.setattr(conversation_lease, "live_presence_roots", lambda root: {"roots": [], "complete": False})
    gap = publication._presence_authors(str(serving.root))
    monkeypatch.setattr(conversation_lease, "live_presence_roots", lambda root: {"roots": [], "complete": True})
    assert publication._presence_authors(str(serving.root)) != gap


def test_an_unprovable_source_is_never_reused(serving, monkeypatch):
    monkeypatch.setattr("ouroboros.projects_registry.bindings_revision", lambda _root: "")
    assert _key(serving) != _key(serving)


def test_health_answers_without_an_executor_hop_or_a_store_read(serving, monkeypatch):
    from ouroboros import maintenance_jobs, server_liveness

    maintenance_jobs.record(serving.root, "evidence_index", state="done", done=3, total=3)
    state_answer = _payload(_get(serving.app))
    assert state_answer["boot"]["jobs"]["evidence_index"] == {"state": "done", "done": 3, "total": 3}

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the health path left the loop or read the store")

    monkeypatch.setattr(asyncio, "to_thread", forbidden)
    monkeypatch.setattr(asyncio.base_events.BaseEventLoop, "run_in_executor", forbidden)
    monkeypatch.setattr(store, "open_store", forbidden)
    monkeypatch.setattr(server_liveness, "job_facts", forbidden)
    response = asyncio.run(gateway_state.api_health(_request(serving.app)))
    payload = json.loads(response.body)
    assert response.status_code == 200 and payload["status"] == "ok"
    assert payload["boot"]["jobs"] == state_answer["boot"]["jobs"], "the jobs the last publication read"


def test_health_before_any_publication_reports_no_jobs(serving):
    payload = json.loads(asyncio.run(gateway_state.api_health(_request(serving.app))).body)
    assert payload["boot"]["jobs"] == {}


SAVED = {"pending": [{"id": "saved", "task": {"id": "saved", "chat_id": 1}}], "running": []}


def test_a_saved_queue_this_process_failed_to_read_at_boot_is_a_failed_read(serving, monkeypatch):
    """The saved pause envelopes could not be read at boot: the saved queue stays undecided until their retry, by a
    known failure. A ready host that owns the live queue says read_failed, never unowned; once the retry has read
    them, the reason follows the queue again."""
    _ready_boot(serving, monkeypatch)
    monkeypatch.setitem(serving.queue.PRIOR_DIRECT_ROOTS, "retry_pausing_envelopes", {"door": "app_stop", "fences": (set(), False, False)})
    payload = _payload(_get(serving.app))
    assert (payload["panic_recovery_complete"], payload["panic_recovery_reason"]) == (False, "read_failed")
    serving.queue.PRIOR_DIRECT_ROOTS.pop("retry_pausing_envelopes")
    payload = _payload(_get(serving.app))
    assert (payload["panic_recovery_complete"], payload["panic_recovery_reason"]) == (True, None)


def test_a_saved_queue_whose_restore_raised_is_a_failed_read(serving, monkeypatch):
    """A restore of a valid saved queue that raised (logged and swallowed at boot) leaves its rows undecided by a
    known failure: read_failed on a ready host that owns the live queue, never unowned; once a restore of it
    succeeds, or its custody is otherwise settled, the reason follows the queue again."""
    from supervisor import queue_snapshot

    _ready_boot(serving, monkeypatch)
    serving.queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps(SAVED), encoding="utf-8")
    key = str(pathlib.Path(serving.queue.QUEUE_SNAPSHOT_PATH).absolute())

    def broken(*_args, **_kwargs):
        raise RuntimeError("restore broke")

    with monkeypatch.context() as patch:
        patch.setattr(queue_snapshot, "normalize_for_restore", broken)
        assert queue_snapshot._restore_pending(key, 3600, None) == 0
    payload = _payload(_get(serving.app))
    assert (payload["panic_recovery_complete"], payload["panic_recovery_reason"]) == (False, "read_failed")
    queue_snapshot._restore_pending(key, 3600, None)  # the same restore, now without the fault: it decides the queue
    payload = _payload(_get(serving.app))
    assert payload["panic_recovery_reason"] != "read_failed" and key not in queue_snapshot._RESTORE_FAILED, payload
    assert (payload["panic_recovery_complete"], payload["panic_recovery_reason"]) == (True, None), "restored: in custody"
