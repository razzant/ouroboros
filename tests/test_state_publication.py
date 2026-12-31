"""``/api/state`` is one versioned display publication and ``/api/health`` a liveness read (cost laws L6, L12).

Equality laws, not timings: concurrent readers share one production; a cancelled reader starts nothing;
an unchanged revision serves the held publication without reading a task body; a real change produces
again; the health answer takes no executor hop and no store read; the client shape is unchanged.
"""
import asyncio
import json
import pathlib
import threading
import time
import types

import pytest
from starlette.requests import Request

from ouroboros import store, task_store, usage_store
from ouroboros.gateway import state as gateway_state, state_publication as publication
from tests._bindings import save_bindings
from tests._budget_pause_exact_helpers import _install_queue
from tests._queue_state import add_panic_hold as _held, gateway as _gateway
from tests.test_hot_facts import _task

gateway = _gateway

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
} | {"main_route", "processing_tiers", "main_chat", "model_routing", "media_recipients", "main_account", "panic_recovery", "panic_recovery_complete", "panic_recovery_reason"}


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

    def gated(request, **observed):
        calls.append(1)
        assert gate.wait(30), "the test never released the production"
        return real(request, **observed)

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


def test_state_get_distinguishes_posix_bytes_from_literal_escapes_in_questions(gateway):
    from ouroboros.owner_quiz import record_asked, record_publication
    from ouroboros.task_results import write_task_result

    questions = {"names": b"Keep file-\xff or file-\\udcff?", "other": "Export résumé?".encode("utf-8")}
    for task_id, raw in questions.items():
        write_task_result(gateway.root, task_id, "running", chat_id=1)
        record_asked(gateway.root, task_id, quiz_id="q", question=raw.decode("utf-8", "surrogateescape"),
                     options=["Yes", "No"], chat_id=1)
        record_publication(gateway.root, task_id, "q", 1)

    response = gateway.client.get("/api/state")
    assert response.status_code == 200, response.text
    wire = response.content.decode("utf-8")
    assert '"question":"Export résumé?"' in wire
    payload = json.loads(wire)
    assert payload["current_questions_complete"] is True and payload["current_questions_gaps"] == []
    assert {row["task_id"]: row["question"].encode("utf-8", "surrogateescape")
            for row in payload["current_questions"]} == questions


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_state_encoding_rejects_nonfinite_numbers(value):
    with pytest.raises(ValueError):
        publication.encode({"spent_usd": value})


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

    def changes_readiness(request, **observed):
        payload = snapshot(request, **observed)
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


def _fails_until_healed(monkeypatch, target, name, when=lambda *args, **kwargs: True, *, error=OSError):
    """Fail matching reads with the given exception until the returned heal is called."""
    real, failing = getattr(target, name), threading.Event()
    failing.set()

    def flaky(*args, **kwargs):
        if failing.is_set() and when(*args, **kwargs):
            raise error("temporary read failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(target, name, flaky)
    return failing.clear


def _strict_read_fails(monkeypatch, task_id, *, error=OSError):
    """``task_id``'s strict result read fails (``_fails_until_healed``)."""
    from ouroboros import task_results

    return _fails_until_healed(monkeypatch, task_results, "load_task_result",
                               lambda _root, tid, *args, **kwargs: kwargs.get("strict") and str(tid) == task_id,
                               error=error)


def _census_world(serving, monkeypatch, failure=None, gap=None):
    """A census with one failed read (``failure``) and/or one gap its revision covers (``gap``): the failure's heal,
    and the activities the failed census hid. Every Presence author here is another process's (``local`` False)."""
    from ouroboros import conversation_lease
    from ouroboros.task_results import write_task_result

    authors, hidden = [], set()
    monkeypatch.setattr(conversation_lease, "live_presence_roots", lambda _root: {
        "roots": [{"task_id": task_id, "local": False} for task_id in authors], "complete": True})
    heal = None
    if failure == "bare-flag":  # #4788's first reproducer: a sub-read says incomplete and names no cause
        real = gateway_state._chat_activities_snapshot_safe
        _subread_fails(monkeypatch)
        heal = lambda: monkeypatch.setattr(gateway_state, "_chat_activities_snapshot_safe", real)  # noqa: E731
    elif failure == "presence-row":  # its second: one strict read of a Presence author's row raises
        write_task_result(serving.root, "presence-probe", "completed", chat_id=1)
        authors.append("presence-probe")
        heal = _strict_read_fails(monkeypatch, "presence-probe")
    elif failure == "lane-waits":  # its third: who keeps a queued row's lane cannot be read, and the queue copy is lost
        from supervisor import dispatch_choice

        with store.open_store(serving.root, write=True) as txn:
            _task(txn, "queued-task", queued_at="2026-11-02T00:00:00Z", chat_id=1)
        serving.workers.PENDING.append({"id": "queued-task", "queued_at": "2026-11-02T00:00:00Z", "chat_id": 1})
        heal, hidden = _fails_until_healed(monkeypatch, dispatch_choice, "lane_waits"), {"queued-task"}
    elif failure == "legacy-chain":  # an interrupted member Resume reads its root's retry chain, outside the snapshot
        from tests._budget_pause_exact_helpers import _parked

        lineage = {"root_task_id": "legacy-root", "parent_task_id": "legacy-root", "delegation_role": "subagent"}
        write_task_result(serving.root, "legacy-root", "running", chat_id=1, root_task_id="legacy-root",
                          delegation_role="root", retry_task_id="legacy-root")
        _parked(serving.root, monkeypatch, task_id="legacy-member", root_task_id="legacy-root",
                extra={"chat_id": 1, **lineage, "_working_recovery": {"from_attempt": 1}})
        write_task_result(serving.root, "legacy-member", "scheduled", chat_id=1, **lineage)
        heal = _strict_read_fails(monkeypatch, "legacy-root")
    if gap == "preparing-presence":  # a turn before its first write: no row yet, which its write will move
        authors.append("presence-preparing")
    elif gap == "invalid-authority":  # a queued row whose stored authority the census read and found invalid
        with store.open_store(serving.root, write=True) as txn:
            _task(txn, "invalid-row", status="")
        serving.workers.PENDING.append({"id": "invalid-row", "chat_id": 1, "queued_at": "2026-11-02T00:00:00Z"})
    return heal, hidden


@pytest.mark.parametrize("failure,gap", [
    ("bare-flag", None), ("presence-row", None), ("lane-waits", None), ("legacy-chain", None),
    (None, "preparing-presence"), (None, "invalid-authority"),
    ("legacy-chain", "preparing-presence"), ("presence-row", "invalid-authority")])
def test_retry_after_a_failed_census_read_reads_what_is_true_now(serving, monkeypatch, failure, gap):
    """#4788: an unchanged revision cannot prove a failed census read would fail again, so the next GET (Retry) reads
    again, and the recovered publication is then reused. A gap the revision covers is reused as before. A failure
    beside such a gap, whichever the census meets first, is read again too, and that gap stays visible."""
    _ready_boot(serving, monkeypatch)
    heal, hidden = _census_world(serving, monkeypatch, failure, gap)
    first = _get(serving.app)
    assert _payload(first)["panic_recovery_reason"] == "read_failed"
    assert not hidden & {row["activity_id"] for row in _payload(first)["active_chat_activities"]}
    tags = {part[0] for part in serving.app.state.state_publication.held.key}
    assert {"queue", "stores", "live", "presence", "panic_recovery_ready", "supervisor_start",
            "consciousness_stop_here"} <= tags
    productions = _counting(monkeypatch, gateway_state, "_state_snapshot")
    if heal:
        heal()
    second = _get(serving.app)
    payload = _payload(second)
    if failure:
        assert len(productions) == 1, "the recovered read was served from the failed publication"
        assert second.headers[publication.GENERATION_HEADER] != first.headers[publication.GENERATION_HEADER]
    else:
        assert productions == [] and second.headers[publication.GENERATION_HEADER] == \
            first.headers[publication.GENERATION_HEADER], "a gap the revision covers needs no new production"
    assert payload["active_chat_activities_complete"] is (gap is None)
    assert hidden <= {row["activity_id"] for row in payload["active_chat_activities"]}, "the recovered read lists it"
    assert (payload["panic_recovery_complete"], payload["panic_recovery_reason"]) == (
        (True, None) if gap is None else (False, "read_failed"))
    third = _get(serving.app)
    assert len(productions) == (1 if failure else 0), "an unchanged readable revision reuses its publication"
    assert third.headers[publication.GENERATION_HEADER] == second.headers[publication.GENERATION_HEADER]


def _failed_work_observation(serving, monkeypatch, failure):
    from ouroboros import budget_pause, project_admission, projects_registry
    from ouroboros.task_results import write_task_result
    from supervisor import tree_census
    from tests._budget_pause_exact_helpers import _parked

    malformed = failure == "malformed-send"
    custody = malformed or failure == "attempt_custody_unreadable"
    affected_chat = 1 if custody else 12
    origin = {}
    if failure == "telegram-collision":
        from ouroboros import dialogue_store, project_dialogue

        project = projects_registry.create_project(serving.root, "colliding-room", name="Colliding Room",
                                                  origin="owner_ui")
        affected_chat = project["chat_id"]
        identity = {"chat_id": affected_chat, "client_message_id": f"tg:{affected_chat}:77",
                    "ts": "2026-12-06T10:00:00Z", "text": "Read the deployment notes"}
        dialogue_store.append(serving.root, "chat", {**identity, "direction": "in", "source": "skill:telegram"},
                              emit_live=False)
        ref = project_dialogue.build_owner_message_ref(**identity)
        # The task carries the opening ref, not the Telegram metadata: after the Project rooms read successfully,
        # resolving this exact row is the only way to tell the DM from the Project with the same id.
        origin = {"origin_message_ref": ref}
        heal_collision = _fails_until_healed(monkeypatch, project_dialogue, "resolve_owner_message_source",
                                            lambda _root, source: source == ref)
    for task_id, chat in (("affected", affected_chat), ("healthy", 1)):
        task = {"chat_id": chat, "title": task_id, "delegation_role": "root"}
        if task_id == "affected":
            task.update(origin)
        _parked(serving.root, monkeypatch, task_id=task_id, extra=task)
        write_task_result(serving.root, task_id, "scheduled", root_task_id=task_id, **task)
        assert budget_pause.budget_pause_row(serving.root, task_id)["state"] == budget_pause.STATE_PAUSED
    if custody:
        with usage_store.hold(serving.root) as txn:
            txn.conn.executemany(
                "INSERT INTO attempts (attempt_id, seq, seq_first, revision, task_id, root_task_id, state, extra) "
                "VALUES (?, ?, ?, 1, ?, ?, 'dispatched', ?)",
                [(attempt, seq, seq, task, task, "[1]" if malformed and attempt == "lost-send" else "{}")
                 for seq, (attempt, task) in enumerate(
                    [("lost-send", "affected"), ("known-send", "affected"), ("healthy-send", "healthy")], 1)],
            )
        if malformed:
            return None
        return _fails_until_healed(monkeypatch, tree_census, "_model_handoff",
                                  lambda attempt, *_: attempt["attempt_id"] == "lost-send")
    if failure == "telegram-collision":
        return heal_collision
    # Conversion and owner actions have different readers but depend on this same strict source.
    return _fails_until_healed(monkeypatch, project_admission, "_registry_snapshot",
                              lambda _root, **kwargs: kwargs.get("require_known_absence"))


def _assert_paused_controls(work, task_id):
    assert work["episode"] == {"task_id": task_id, "live": True} and work["confirmed"] is True
    assert (work["activity"], work["mark"]) == ("paused", "pause")
    assert {c["action"] for c in work["controls"] if c["target"] == task_id} >= {"resume", "stop"}


@pytest.mark.parametrize("failure", ["attempt_custody_unreadable", "conversion_rooms_unavailable", "telegram-collision"])
def test_failed_work_observation_retries_at_the_same_revision(serving, monkeypatch, failure):
    """A good revision probe does not certify a later work read. Keep unaffected works and known controls."""
    custody = failure == "attempt_custody_unreadable"
    heal = _failed_work_observation(serving, monkeypatch, failure)

    keys, probe = [], publication.probe

    def note_key(*args, **kwargs):
        key = probe(*args, **kwargs)
        keys.append(key)
        return key

    monkeypatch.setattr(publication, "probe", note_key)

    def read():
        response = _get(serving.app)
        body = _payload(response)
        works = {work["work_id"]: work for work in body["works"]}
        assert set(works) == {"affected", "healthy"} and body["active_chat_activities_complete"] is True
        assert {row["phase"] for row in body["active_chat_activities"]} == {"budget_paused"}
        for task_id, work in works.items():
            _assert_paused_controls(work, task_id)
            assert "gaps" not in work
        return response.headers[publication.GENERATION_HEADER], body, works

    before, body, works = read()
    gaps = [{"reason": "attempt_custody_unreadable" if custody else "conversion_rooms_unavailable", "task_id": "affected"}]
    if failure == "conversion_rooms_unavailable":  # the same unread registry proves no owner action's room either
        gaps.append({"reason": "owner_action_unconfirmed", "task_id": "healthy"})
    assert body["works_complete"] is False and body["works_gaps"] == gaps
    assert "temporary read failure" not in json.dumps(body)
    if custody:
        assert [t["ids"] for t in works["affected"]["tails"] if t["kind"] == "model"] == [["known-send"]]
        assert [t["ids"] for t in works["healthy"]["tails"] if t["kind"] == "model"] == [["healthy-send"]]
    else:
        assert works["affected"]["convertible_to_project"] is False
        assert works["healthy"]["convertible_to_project"] is True

    repeated, body, _ = read()
    assert repeated != before and body["works_gaps"] == gaps
    heal()  # no task, queue, usage or room revision changes
    fresh, body, works = read()
    assert fresh != repeated and body["works_complete"] is True and body["works_gaps"] == []
    if custody:
        assert [t["ids"] for t in works["affected"]["tails"] if t["kind"] == "model"] == [["known-send", "lost-send"]]
    else:
        assert works["affected"]["convertible_to_project"] is True
    assert read()[0] == fresh and keys == [keys[0]] * 4


@pytest.mark.parametrize("payer", [False, True], ids=["own", "payers"])
@pytest.mark.parametrize("damage", ["undecodable", "another-task", None], ids=lambda damage: damage or "failed-read")
def test_a_parked_roots_unreadable_record_is_a_gap_and_only_a_failed_read_is_repeated(
        serving, monkeypatch, damage, payer):
    """The row and the work say that the record is unknown, whatever made it so; a payer's own copy is read only for the
    work's Resume attempt. A damaged record reads the same until a write, so its publication is reused; a read that
    failed is repeated at the same revision."""
    from ouroboros.task_results import write_task_result
    from tests._budget_pause_exact_helpers import _parked

    _ready_boot(serving, monkeypatch)
    drive, task = serving.root, {"chat_id": 1, "title": "Saved work", "delegation_role": "root"}
    write_task_result(drive, "parked", "scheduled", root_task_id="parked", **task)
    if payer:
        drive = serving.root / "payer"
        (drive / "state").mkdir(parents=True)
        usage_store.migrate_from_journal(drive)
        write_task_result(drive, "parked", "scheduled", root_task_id="parked", **task)
        task["budget_drive_root"] = str(drive)
    _parked(serving.root, monkeypatch, task_id="parked", extra=task)

    def store_body(change):
        with store.open_store(drive, write=True) as txn:
            saved = txn.body_text("parked")
            txn.conn.execute("UPDATE task_bodies SET body=? WHERE task_id='parked'", (change(saved),))
        return saved

    if damage:
        saved = store_body(lambda text: "{broken" if damage == "undecodable" else text.replace('"parked"', '"other"'))
    else:
        heal = _fails_until_healed(monkeypatch, task_store, "read_document",
                                   lambda root, tid, **_: (pathlib.Path(root), tid) == (drive, "parked"))

    def read():
        response = _get(serving.app)
        payload = _payload(response)
        [row] = payload["active_chat_activities"]
        assert row["phase"] == "budget_paused"
        return response.headers[publication.GENERATION_HEADER], row.get("required_question_unavailable", False), (
            {"reason": "resume_attempt_unavailable", "task_id": "parked"} in payload["works_gaps"])

    read()  # the first body names the payer's store, which every later key holds
    first, second = read(), read()
    assert first[1:] == second[1:] == (not payer, True)
    assert (first[0] == second[0]) is bool(damage)
    store_body(lambda _text: saved) if damage else heal()
    readable = read()
    assert readable[1:] == (False, False) and read() == readable


def test_a_json_error_before_document_decode_cannot_hide_a_wait_at_the_same_revision(serving, monkeypatch):
    """A failure while capturing the row says nothing about the JSON stored in it."""
    _ready_boot(serving, monkeypatch)
    with store.open_store(serving.root, write=True) as txn:
        _task(txn, "waiting", chat_id=1, owner_wait={"quiz_id": "format", "state": "waiting"},
              owner_quiz={"format": {"quiz_id": "format", "state": "open", "question": "Which format?"}})
    serving.workers.RUNNING["waiting"] = {"task": {"id": "waiting", "chat_id": 1}, "attempt": 1}
    raw = store.Txn.raw

    def fail_once(txn, task_id):
        if task_id == "waiting":
            monkeypatch.setattr(store.Txn, "raw", raw)
            raise json.JSONDecodeError("temporary metadata error", "{", 1)
        return raw(txn, task_id)

    monkeypatch.setattr(store.Txn, "raw", fail_once)
    first = _get(serving.app)
    [row] = _payload(first)["active_chat_activities"]
    assert row["required_question_unavailable"] and "owner_wait" not in row
    key = serving.app.state.state_publication.held.key
    second = _get(serving.app)
    [row] = _payload(second)["active_chat_activities"]
    assert row["owner_wait"]["quiz_id"] == "format"
    assert serving.app.state.state_publication.held.key == key
    assert _get(serving.app).headers[publication.GENERATION_HEADER] == second.headers[publication.GENERATION_HEADER]


@pytest.mark.parametrize("later", [False, True], ids=["single-episode", "earlier-episode"])
def test_a_failed_conversion_binding_read_is_a_gap_beside_intact_controls(serving, monkeypatch, later):
    """An addressed binding read can fail after the census: retain controls and retry at the same revision."""
    from ouroboros import projects_registry
    from ouroboros.task_results import write_task_result
    from tests._budget_pause_exact_helpers import _parked

    current = "current-episode"
    identity = {"chat_id": 12, "title": "Read the deployment notes"}
    work_id = current
    if later:
        work_id = "earlier-episode"
        write_task_result(serving.root, work_id, "completed", **identity)
        identity["original_task_id"] = work_id
    _parked(serving.root, monkeypatch, task_id=current, extra=identity)
    write_task_result(serving.root, current, "scheduled", root_task_id=current, **identity)
    heal = _fails_until_healed(monkeypatch, projects_registry, "project_binding_for_task",
                              lambda _root, task_id, **kwargs: task_id == current and kwargs.get("strict") is True)

    def read():
        response = _get(serving.app)
        body = _payload(response)
        [work] = body["works"]
        assert work["work_id"] == work_id
        _assert_paused_controls(work, current)
        held = serving.app.state.state_publication.held
        return held.key, response.headers[publication.GENERATION_HEADER], body, work["convertible_to_project"]

    key, before, body, convertible = read()
    assert not body["works_complete"] and convertible is False
    gap = {"reason": "conversion_rooms_unavailable", "task_id": current}
    assert body["works_gaps"] == [gap]
    retry_key, retry, body, convertible = read()
    assert retry_key == key and retry != before and body["works_gaps"] == [gap] and convertible is False
    heal()
    after_key, after, body, convertible = read()
    assert after_key == key and after != retry and body["works_complete"] and body["works_gaps"] == []
    assert convertible is True and read()[:2] == (key, after)


def test_a_proved_malformed_send_discloses_a_gap_and_reuses_until_the_ledger_moves(serving, monkeypatch):
    _ready_boot(serving, monkeypatch)
    _failed_work_observation(serving, monkeypatch, "malformed-send")

    def read():
        response = _get(serving.app)
        body = _payload(response)
        assert set(body) == STATE_FIELDS and "revision_covered" not in json.dumps(body)
        works = {work["work_id"]: work for work in body["works"]}
        for task_id, work in works.items():
            _assert_paused_controls(work, task_id)
        assert [t["ids"] for t in works["healthy"]["tails"] if t["kind"] == "model"] == [["healthy-send"]]
        return response.headers[publication.GENERATION_HEADER], body, works["affected"]

    first, body, affected = read()
    assert not body["works_complete"] and body["works_gaps"] == [
        {"reason": "attempt_custody_unreadable", "task_id": "affected"}]
    assert not affected["tails"] and read()[0] == first
    with usage_store.hold(serving.root) as txn:
        txn.conn.execute("UPDATE attempts SET extra='{}' WHERE attempt_id='lost-send'")
        epoch, revision = txn.marker()
        txn.set_meta("publication_marker", [epoch, revision + 1])
    after, body, affected = read()
    assert after != first and body["works_complete"] and body["works_gaps"] == []
    assert [t["ids"] for t in affected["tails"] if t["kind"] == "model"] == [["known-send", "lost-send"]]


def _sent_to_payer(payer, task_id):
    from ouroboros import usage_accounting as ua

    reservation = ua.reserve_attempt(ua.AttemptRequest(
        model="test", provider="openai", drive_root=payer, task_id=task_id, root_task_id=task_id,
        source="test", reservation_usd=0.01, global_limit_usd=10.0, allow_live_fetch=False))
    ua.mark_dispatched(reservation)
    return reservation


def test_paused_model_send_follows_a_payer_named_only_in_queue_metadata(serving, monkeypatch):
    """A write in the payer's ledger alone invalidates the visible model tail, never the pause controls."""
    from ouroboros import usage_accounting as ua
    from tests._budget_pause_exact_helpers import _parked

    _ready_boot(serving, monkeypatch)
    payer, task_id = serving.root / "payer", "metadata-payer"
    (payer / "state").mkdir(parents=True)
    with store.open_store(payer, write=True) as txn:
        _task(txn, task_id, root_task_id=task_id)  # model receiver census; the pause stays in the serving root
    reservation = _sent_to_payer(payer, task_id)
    _parked(serving.root, monkeypatch, task_id=task_id,
            extra={"chat_id": 1, "metadata": {"budget_drive_root": str(payer)}})

    def read():
        response = _get(serving.app)
        body = _payload(response)
        work, = body["works"]
        assert body["works_complete"] and body["works_gaps"] == []
        assert work["work_id"] == task_id and work["activity"] == "paused"
        _assert_paused_controls(work, task_id)
        tails = [attempt for tail in work["tails"] if tail["kind"] == "model" for attempt in tail["ids"]]
        return response.headers[publication.GENERATION_HEADER], tails, work["controls"]

    assert read()[1] == [reservation.attempt_id]
    before = read()  # warm the key including the newly observed payer
    assert str(payer) in serving.app.state.state_publication.held.roots
    assert read() == before, "an unchanged payer should reuse the publication"
    ua.settle_attempt(reservation, {}, cost_usd=0.01, cost_final=True)
    after = read()
    assert after[0] != before[0] and after[1:] == ([], before[2])


def test_an_owned_payers_store_in_its_import_window_is_refused_passively_and_recovers(serving, monkeypatch):
    """The paused work's payer has its current store imported: the display neither waits for that store nor
    prepares its handoff. The custody of the sent attempt is then a typed gap the next GET reads again; the closed
    window is found at the same store and ledger revisions, and the recovered publication is reused."""
    from tests._budget_pause_exact_helpers import _parked

    payer, task_id = serving.root / "payer", "importing-payer"
    (payer / "state").mkdir(parents=True)
    with store.open_store(payer, write=True) as txn:
        _task(txn, task_id, root_task_id=task_id)
    reservation = _sent_to_payer(payer, task_id)
    _parked(serving.root, monkeypatch, task_id=task_id,
            extra={"chat_id": 1, "metadata": {"budget_drive_root": str(payer)}})
    revisions = publication._store_revision(str(payer)), publication._usage_revision(str(payer))
    handoffs = _counting(monkeypatch, store, "prepare_handoff")

    def read():
        response = _get(serving.app)
        body = _payload(response)
        [work] = body["works"]
        _assert_paused_controls(work, task_id)
        return (response.headers[publication.GENERATION_HEADER], body["works_complete"], body["works_gaps"],
                [tail["ids"] for tail in work["tails"] if tail["kind"] == "model"])

    with store.importing(payer):
        refused = read()
        repeated = read()
    assert refused[1:] == (False, [{"reason": "attempt_custody_unreadable", "task_id": task_id}], [])
    assert repeated[0] != refused[0] and repeated[1:] == refused[1:], "a refused read is read again, never reused"
    assert serving.app.state.state_publication.held.census_reusable is False
    assert ("stores", None) in serving.app.state.state_publication.held.key, "the payer's own revision was refused"
    assert handoffs == [], "a display read prepares no handoff"
    recovered = read()
    assert recovered[1:] == (True, [], [[reservation.attempt_id]])
    assert (publication._store_revision(str(payer)), publication._usage_revision(str(payer))) == revisions
    assert read()[0] == recovered[0], "an unchanged recovered revision reuses its publication"


def _failed_marker_probe(monkeypatch, marker, payer):
    probe_name, transaction, field = (("_usage_revision", usage_store.Txn, "marker") if marker == "usage"
                                      else ("_store_revision", store.Txn, "revision"))
    probe, probing = getattr(publication, probe_name), False

    def probing_marker(root):
        nonlocal probing
        probing = True
        try:
            return probe(root)
        finally:
            probing = False

    monkeypatch.setattr(publication, probe_name, probing_marker)
    payer_identity = payer.resolve()
    return _fails_until_healed(monkeypatch, transaction, field,
                              lambda txn: probing and txn.root.resolve() == payer_identity)


def test_equal_usage_probe_failures_do_not_keep_a_successfully_read_pre_settlement_body(serving, monkeypatch):
    """The first failed marker still produces a valid body; a second failure cannot confirm it."""
    from ouroboros import usage_accounting as ua
    from tests._budget_pause_exact_helpers import _parked

    _ready_boot(serving, monkeypatch)
    payer, task_id = serving.root / "payer", "paused-send"
    with store.open_store(payer, write=True) as txn:
        _task(txn, task_id, root_task_id=task_id)
    reservation = _sent_to_payer(payer, task_id)
    _parked(serving.root, monkeypatch, task_id=task_id,
            extra={"chat_id": 1, "metadata": {"budget_drive_root": str(payer)}})
    _get(serving.app)  # register the auxiliary payer's dependency
    publisher = serving.app.state.state_publication
    heal = _failed_marker_probe(monkeypatch, "usage", payer)

    def read():
        response = _get(serving.app)
        body = _payload(response)
        assert body["works_complete"]
        [work] = body["works"]
        _assert_paused_controls(work, task_id)
        return response.headers[publication.GENERATION_HEADER], work["tails"]

    before, tails = read()
    assert [t["ids"] for t in tails if t["kind"] == "model"] == [[reservation.attempt_id]]
    key = publisher.held.key
    ua.settle_attempt(reservation, {}, cost_usd=0.01, cost_final=True)
    after, tails = read()  # same failed observation, different body
    assert publisher.held.key == key and after != before and not tails
    heal()
    healthy = read()
    assert healthy[0] != after and healthy[1] == [] and read() == healthy


def test_equal_current_probe_failures_do_not_keep_the_old_episode_name(serving, monkeypatch):
    _ready_boot(serving, monkeypatch)
    task_id, heal_result = _paused_direct_episode(serving, monkeypatch)
    heal_result()  # Only the revision read fails; both body reads still succeed.
    _failed_marker_probe(monkeypatch, "current", serving.root)
    old = _get(serving.app)
    publisher = serving.app.state.state_publication
    key = publisher.held.key
    assert _payload(old)["works"][0]["name"] == "Stored work name"
    with store.open_store(serving.root, write=True) as txn:
        _task(txn, task_id, title="Renamed while paused", chat_id=1)
    fresh = _get(serving.app)
    assert publisher.held.key == key
    assert fresh.headers[publication.GENERATION_HEADER] != old.headers[publication.GENERATION_HEADER]
    assert _payload(fresh)["works"][0]["name"] == "Renamed while paused"


def test_paused_payer_aliases_share_reads_without_changing_acquisition_paths(serving, monkeypatch):
    from ouroboros.store_access import bounded_wait, published_usage_reads
    from ouroboros.runtime_limits import USAGE_DISPLAY_LOCK_TIMEOUT_SEC
    from supervisor import continuation_admission
    from tests._budget_pause_exact_helpers import _parked

    payer = serving.root / "payer"
    for drive in (serving.root, payer):
        (drive / "alias").mkdir(parents=True)
    primary_alias, payer_alias = (drive / "alias" / ".." for drive in (serving.root, payer))
    serving.app.state.drive_root = primary_alias
    assigned = [("primary", serving.root), ("aux-first", payer_alias), ("aux-second", payer)]
    for task_id, drive in assigned:
        _parked(serving.root, monkeypatch, task_id=task_id,
                extra={"chat_id": 1, "metadata": {"budget_drive_root": str(drive)}})
    with store.open_store(payer_alias, write=True) as txn:
        _task(txn, "aux-first", root_task_id="aux-first")
    reservation = _sent_to_payer(payer_alias, "aux-first")

    batches = _counting(monkeypatch, continuation_admission, "trees_model_handoffs")
    stores = _counting(monkeypatch, publication, "_store_revision")
    snapshot, usage, probes = gateway_state._state_snapshot, publication._usage_revision, []

    def note_usage(root):
        probes.append((str(root), published_usage_reads(), bounded_wait(10)))
        return usage(root)

    def with_result_dependencies(request, **observed):
        body = snapshot(request, **observed)
        return {**body, "roots": [*body["roots"], str(serving.root), str(payer)]}

    monkeypatch.setattr(publication, "_usage_revision", note_usage)
    monkeypatch.setattr(gateway_state, "_state_snapshot", with_result_dependencies)
    _get(serving.app)
    warmed = _get(serving.app)
    response = _get(serving.app)
    assert response.headers[publication.GENERATION_HEADER] == warmed.headers[publication.GENERATION_HEADER]
    body = _payload(response)
    assert body["works_complete"] and body["works_gaps"] == []
    works = {work["work_id"]: work for work in body["works"]}
    assert [t["ids"] for t in works["aux-first"]["tails"] if t["kind"] == "model"] == [[reservation.attempt_id]]
    assert [(str(drive), roots) for drive, roots in batches] == [
        (str(primary_alias), ["primary"]), (str(payer_alias), ["aux-first", "aux-second"])] * 2
    assert [str(call[0]) for call in stores] == [str(primary_alias), str(primary_alias), str(payer_alias),
                                                str(primary_alias), str(payer_alias)]
    assert [root for root, _, _ in probes] == [str(call[0]) for call in stores]
    assert all(passive and 0 <= wait <= USAGE_DISPLAY_LOCK_TIMEOUT_SEC
               for root, passive, wait in probes if root == str(payer_alias))


@pytest.mark.parametrize("as_payer", [True, False], ids=["paused-payer", "result-dependency"])
def test_auxiliary_reads_never_create_a_missing_usage_store(serving, monkeypatch, as_payer):
    from tests._budget_pause_exact_helpers import _parked

    _ready_boot(serving, monkeypatch)
    child, task_id = serving.root / "child-drive", "held-task"
    with store.open_store(child, write=True) as txn:
        _task(txn, task_id, root_task_id=task_id)
    _parked(serving.root, monkeypatch, task_id=task_id, extra={"chat_id": 1, **(
        {"metadata": {"budget_drive_root": str(child)}} if as_payer else {})})
    snapshot = gateway_state._state_snapshot

    def with_result_dependency(request, **observed):
        body = snapshot(request, **observed)
        return {**body, "roots": [*body["roots"], str(child)]}

    if not as_payer:
        monkeypatch.setattr(gateway_state, "_state_snapshot", with_result_dependency)
    _get(serving.app)
    response = _get(serving.app)
    assert not (child / usage_store.STORE_REL).exists()
    body = _payload(response)
    assert body["works_complete"] is not as_payer
    if as_payer:
        assert body["works_gaps"] == [{"reason": "attempt_custody_unreadable", "task_id": task_id}]
    else:
        assert _get(serving.app).headers[publication.GENERATION_HEADER] == response.headers[publication.GENERATION_HEADER]


def test_failed_dependency_registration_cannot_hide_the_next_change(serving, monkeypatch):
    """A split store was observed but could not be registered. Its next change is invisible to the primary key."""
    from ouroboros import install_identity

    payer = str(serving.root / "payer")
    publisher = publication.Publisher(str(serving.root))
    heal = _fails_until_healed(monkeypatch, install_identity, "check_store_root",
                              lambda root, **_: str(root) == payer)

    def produce(*_):
        return {"fields": {}, "task_bindings": {}, "roots": [payer]}

    first = publisher.refresh(produce)
    assert not first.roots
    heal()
    second = publisher.refresh(produce)
    assert second is not first and second.roots == {payer}


def test_foreign_metadata_payer_is_not_read_registered_or_probed(serving, monkeypatch):
    from dataclasses import replace

    from ouroboros import install_identity
    from supervisor import continuation_admission
    from tests._budget_pause_exact_helpers import _parked

    foreign, task_id = serving.root.parent / "foreign", "copied-payer"
    with install_identity.acting_as(foreign):
        install_identity.initialize_install()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(serving.root))
    _parked(serving.root, monkeypatch, task_id=task_id,
            extra={"chat_id": 1, "metadata": {"budget_drive_root": str(foreign)}})
    batches = _counting(monkeypatch, continuation_admission, "trees_model_handoffs")
    usage_probes = _counting(monkeypatch, publication, "_usage_revision")
    store_probes = _counting(monkeypatch, publication, "_store_revision")
    snapshot = gateway_state._state_snapshot

    def with_dependency(request, **observed):
        body = snapshot(request, **observed)
        # Even if another observation nominates the same pointer, registration must refuse.
        return {**body, "roots": [*body["roots"], str(foreign)]}

    monkeypatch.setattr(gateway_state, "_state_snapshot", with_dependency)

    def read():
        response = _get(serving.app)
        body = _payload(response)
        [work] = body["works"]
        _assert_paused_controls(work, task_id)
        assert not body["works_complete"] and body["works_gaps"] == [
            {"reason": "attempt_custody_unreadable", "task_id": task_id}]
        assert "gaps" not in work and not work["tails"]
        assert str(foreign) not in serving.app.state.state_publication.held.roots
        return response.headers[publication.GENERATION_HEADER]

    first = read()
    assert read() == first, "unchanged foreign ownership is a disclosed gap, not a transient read"
    # Recheck a dependency that was already recorded by an earlier publication.
    publisher = serving.app.state.state_publication
    publisher.held = replace(publisher.held, roots=frozenset({str(foreign)}))
    assert read() != first
    assert all(pathlib.Path(call[0]) != foreign for call in batches + usage_probes + store_probes)


def _paused_direct_episode(serving, monkeypatch, *, error=OSError):
    from ouroboros import task_results

    task_id = "direct-with-payer"
    with store.open_store(serving.root, write=True) as txn:
        _task(txn, task_id, title="Stored work name", chat_id=1)
    # As supplied by the direct registry: the queue overlay adds execution metadata only.
    monkeypatch.setattr(publication, "_direct_turns_source", lambda: ([{
        "activity_id": task_id, "chat_id": 1, "kind": "direct_chat", "phase": "budget_paused"}], True))
    serving.workers.RUNNING[task_id] = {
        "task": {"id": task_id, "metadata": {"budget_drive_root": str(serving.root)}}}
    return task_id, _fails_until_healed(monkeypatch, task_results, "load_task_result",
                                       lambda _root, tid, **kw: tid == task_id and not kw.get("strict"), error=error)


@pytest.mark.parametrize("error", [OSError, AttributeError])
def test_the_running_direct_rows_stored_identity_recovers_without_a_revision_change(serving, monkeypatch, error):
    _ready_boot(serving, monkeypatch)
    task_id, heal = _paused_direct_episode(serving, monkeypatch, error=error)

    def read():
        response = _get(serving.app)
        body = _payload(response)
        [work] = body["works"]
        assert work["episode"] == {"task_id": task_id, "live": True}
        return response.headers[publication.GENERATION_HEADER], body, work

    old, body, work = read()
    assert not body["works_complete"] and not work["confirmed"] and work["gaps"] == [
        {"reason": "episode_record_unavailable", "task_id": task_id}]
    key = serving.app.state.state_publication.held.key
    heal()
    fresh, body, work = read()
    assert body["works_complete"] and work["confirmed"] and work["name"] == "Stored work name"
    assert fresh != old and serving.app.state.state_publication.held.key == key and read()[0] == fresh


def test_a_failed_episode_read_suppresses_conversion_and_an_absent_record_does_not(serving, monkeypatch):
    """The stored identity of a running direct episode could not be read: nothing it failed to show converts, and its
    ``episode_record_unavailable`` gap stays the one gap (no conversion read was asked for). A turn that has simply
    not written its first record yet is not a failed read: it converts as any direct work does."""
    _ready_boot(serving, monkeypatch)
    task_id, heal = _paused_direct_episode(serving, monkeypatch)
    fresh = "direct-before-its-first-write"
    rows = [*publication._direct_turns_source()[0],
            {"activity_id": fresh, "chat_id": 1, "kind": "direct_chat", "phase": "working"}]
    monkeypatch.setattr(publication, "_direct_turns_source", lambda: (rows, True))
    serving.workers.RUNNING[fresh] = {"task": {"id": fresh, "chat_id": 1}}

    def works():
        body = _payload(_get(serving.app))
        return {work["work_id"]: work for work in body["works"]}, body

    failed, body = works()
    assert failed[task_id]["convertible_to_project"] is False
    assert failed[task_id]["gaps"] == [{"reason": "episode_record_unavailable", "task_id": task_id}]
    assert "conversion_rooms_unavailable" not in json.dumps(body)
    assert failed[fresh]["convertible_to_project"] is True and not failed[fresh].get("gaps")
    heal()
    recovered, body = works()
    assert body["works_complete"] and body["works_gaps"] == []
    assert {work["convertible_to_project"] for work in recovered.values()} == {True}
    assert recovered[task_id]["name"] == "Stored work name"


@pytest.mark.parametrize("refusal", ["raised", "handled-by-effective-reader", "capture-rows-refused"])
def test_a_finalizing_episode_whose_effective_read_failed_is_read_again(serving, monkeypatch, refusal):
    """Until copy-back, failing to read either a replica or its selection evidence must let the next poll try again."""
    from ouroboros.install_identity import StoreForeign

    task_id = "finalizing-direct"
    child = serving.root / "state" / "headless_tasks" / task_id / "data"
    rows_refused = refusal == "capture-rows-refused"
    refused_replica = refusal == "handled-by-effective-reader"
    with store.open_store(child, write=True) as txn:
        _task(txn, task_id, chat_id=1, status="completed")
    with store.open_store(serving.root, write=True) as txn:
        _task(txn, task_id, chat_id=1, child_drive_root=str(child))
    monkeypatch.setattr(publication, "_direct_turns_source", lambda: (
        [{"activity_id": task_id, "chat_id": 1, "kind": "direct_chat", "phase": "finalizing"}], True))
    serving.workers.RUNNING[task_id] = {"task": {"id": task_id, "chat_id": 1}}
    failures, manifest_reads = [True], []
    documents = task_store.display_documents
    manifest_rows_at = task_store.manifest_rows_at

    def read_documents(root, ids, *args, **kwargs):
        if pathlib.Path(root) == child and task_id in ids and failures and not rows_refused:
            if refused_replica:  # TaskReads marks the failure; effective_task_result catches the refusal.
                raise StoreForeign(child, serving.root / "other-install")
            raise OSError("replica read failed")
        return documents(root, ids, *args, **kwargs)

    def read_manifest_rows(root, pins, *args, **kwargs):
        if task_id in pins and pathlib.Path(root) == serving.root:
            manifest_reads.append(1)
            if failures and rows_refused:
                raise OSError("manifest rows refused")
        return manifest_rows_at(root, pins, *args, **kwargs)

    monkeypatch.setattr(task_store, "display_documents", read_documents)
    monkeypatch.setattr(task_store, "manifest_rows_at", read_manifest_rows)

    def read():
        response = _get(serving.app)
        [work] = _payload(response)["works"]
        assert work["episode"] == {"task_id": task_id, "live": True}
        assert work["transition"] == "finalizing"
        return serving.app.state.state_publication.held, work.get("outcome")

    first, outcome = read()
    assert outcome is None and not first.census_reusable
    assert len(manifest_reads) == int(rows_refused)
    retry, outcome = read()  # now the probe also includes the replica's already-discovered root
    assert retry.generation != first.generation and outcome is None and not retry.census_reusable
    failures.clear()
    answered, outcome = read()
    assert answered.key == retry.key and answered.generation != retry.generation
    assert outcome == "completed" and answered.census_reusable
    assert len(manifest_reads) == (3 if rows_refused else 1)
    assert read() == (answered, "completed")
    assert len(manifest_reads) == (3 if rows_refused else 1)


def test_finalizing_replica_capture_history_needs_fresh_address_evidence(serving, monkeypatch):
    from ouroboros import workspace_capture_result
    from ouroboros.artifacts import task_artifact_dir_path

    task_id = "finalizing-with-capture-history"
    child = serving.root / "state" / "headless_tasks" / task_id / "data"
    manifest = task_artifact_dir_path(child, task_id) / "workspace_patch.json"
    with store.open_store(child, write=True) as txn:
        _task(txn, task_id, chat_id=1, status="completed", artifacts=[
            {"kind": "workspace_patch_manifest", "path": str(manifest)}])
    with store.open_store(serving.root, write=True) as txn:
        _task(txn, task_id, chat_id=1, child_drive_root=str(child), artifact_status="finalizing", artifacts=[
            {"kind": "workspace_capture_history", "path": str(manifest.with_name("WORKSPACE_PATCH.JSON"))}])
    monkeypatch.setattr(publication, "_direct_turns_source", lambda: (
        [{"activity_id": task_id, "chat_id": 1, "kind": "direct_chat", "phase": "finalizing"}], True))
    serving.workers.RUNNING[task_id] = {"task": {"id": task_id, "chat_id": 1}}
    unavailable, probes = True, []

    def compare_addresses(_root, _scope, old, new):
        assert old == ["WORKSPACE_PATCH.JSON"] and new == ["workspace_patch.json"]
        probes.append(unavailable)
        if unavailable:
            raise OSError("capture address temporarily unreadable")
        return False  # Observed distinct names, independent of the test volume's case behavior.

    monkeypatch.setattr(workspace_capture_result, "_possible_alias", compare_addresses)

    def read():
        [work] = _payload(_get(serving.app))["works"]
        assert work["transition"] == "finalizing"
        return serving.app.state.state_publication.held, work.get("outcome")

    assert read()[1] is None  # Discover the replica dependency for the next probe.
    refused, outcome = read()
    assert outcome is None
    unavailable = False
    fresh, outcome = read()
    assert fresh.key == refused.key and fresh.generation != refused.generation
    assert outcome == "completed" and probes == [True, True, False]
    assert not refused.census_reusable and not fresh.census_reusable


def test_a_presence_turn_between_the_key_and_the_body_never_outlives_itself(serving, monkeypatch):
    """#4788: the key and the body read one observation of the live Presence authors. A turn that starts after it and
    ends before Retry without a write (a bind that unwinds) moves no store, so a body that read the authors apart from
    the key would keep that turn's preparing gap under a key that never named it."""
    from ouroboros import conversation_lease

    _ready_boot(serving, monkeypatch)
    authors = []
    monkeypatch.setattr(conversation_lease, "live_presence_roots", lambda _root: {
        "roots": [{"task_id": task_id, "local": False} for task_id in authors], "complete": True})
    real = gateway_state._state_snapshot

    def a_turn_starts_and_unwinds(request, **observed):
        authors.append("presence-transient")
        try:
            return real(request, **observed)
        finally:
            authors.remove("presence-transient")

    monkeypatch.setattr(gateway_state, "_state_snapshot", a_turn_starts_and_unwinds)
    for _retry in range(2):
        payload = _payload(_get(serving.app))
        assert (payload["active_chat_activities_complete"], payload["panic_recovery_reason"]) == (True, None)


def _review_controller(monkeypatch, root, *, alive):
    """A review the expired root launched before Panic: its pointer stays open and its controller is another process,
    proven ``alive`` by its kernel birth. Otherwise its pid now names a process whose kernel birth this read cannot
    see and whose ``ps`` start is spelled another way (``controller_state``: unknown) until the heal, which reads that
    birth as another process's: the controller is gone. Every other pid reads as it really is."""
    from ouroboros import platform_layer, process_containment, process_identity
    from ouroboros.task_results import write_task_result

    pid, recorded = 2_000_000_001, "darwin-start:1793143271.251840"  # far above any real pid_max
    write_task_result(root, "expired-root", "scheduled", review_operations={"op-1": {
        "state": "dispatched", "surface": "plan_review", "retry_key": "plan_review:op-1", "controller": {
            "pid": pid, "birth": "Wed Oct 28 03:53:55 2026", "kernel_birth": recorded, "session": "earlier-server"}}})
    seen = {"kernel": recorded if alive else None}
    gone, zombie = platform_layer.pid_provably_gone, process_containment.pid_is_zombie
    start, kernel = platform_layer.process_start_time, process_identity.process_kernel_birth
    monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda p: p != pid and gone(p))
    monkeypatch.setattr(process_containment, "pid_is_zombie", lambda p: p != pid and zombie(p))
    monkeypatch.setattr(platform_layer, "process_start_time", lambda p: "Wed Oct 28 14:38:55 2026" if p == pid
                        else start(p))
    monkeypatch.setattr(process_identity, "process_kernel_birth", lambda p: seen["kernel"] if p == pid else kernel(p))
    return lambda: seen.update(kernel="darwin-start:1793143271.251841")


def _unconfirmed_close(monkeypatch, failure, root):
    """One reading of the expired root's Close that cannot be confirmed until its heal: the census's observation of it
    raises, its tree is not read, its ownership reading fails, its review's controller is neither proven alive nor
    gone, or a member's control is unknown (#4788)."""
    from supervisor import expired_park_close as epc
    from supervisor import queue_transitions

    if failure in {"observation-raises", "tree-unread"}:
        return _fails_until_healed(monkeypatch, epc, "observe" if failure == "observation-raises" else "_tails_hold")
    if failure == "observation-value-error":
        return _fails_until_healed(monkeypatch, epc, "observe", error=ValueError)
    if failure == "review-controller-unknown":
        return _review_controller(monkeypatch, root, alive=False)
    unhealed = [True]
    if failure == "owner-unconfirmed":
        owner = queue_transitions._task_ownership_reason
        monkeypatch.setattr(queue_transitions, "_task_ownership_reason", lambda tid, **kwargs: (
            "store_busy" if unhealed and tid == "expired-root" else owner(tid, **kwargs)))
    else:
        control = epc.queue_control
        monkeypatch.setattr(epc, "queue_control", lambda root, row, *args, **kwargs: (
            {"phase": "unknown", "view": {}, "owner_resumed": False} if unhealed and row.get("id") == "member"
            else control(root, row, *args, **kwargs)))
    return unhealed.clear


@pytest.mark.parametrize("gap", [None, "preparing-presence"])
@pytest.mark.parametrize("failure", [
    "observation-raises", "observation-value-error", "tree-unread", "owner-unconfirmed", "review-controller-unknown",
    "member-control-unknown"])
def test_retry_reads_an_expired_panic_holds_unconfirmed_close_again_until_it_shows(serving, monkeypatch, failure, gap):
    """#4788: an expired Panic hold whose Close the census could neither offer nor withhold for a confirmed reason is
    no Resume choice and no proof the list is whole; Main keeps its deadline row and Stop. Alone or beside a gap the
    revision covers (a Presence turn before its first write), Retry reads it again and shows the Close once it reads."""
    _ready_boot(serving, monkeypatch)
    _census_world(serving, monkeypatch, gap=gap)
    world = types.SimpleNamespace(root=serving.root, pending=serving.workers.PENDING)
    _held(world, "expired-root")["deadline_at"] = "2026-01-01T00:00:00Z"
    _held(world, "member", parent="expired-root")
    heal = _unconfirmed_close(monkeypatch, failure, serving.root)
    first = _payload(_get(serving.app))
    assert (first["panic_recovery_complete"], first["panic_recovery_reason"]) == (False, "read_failed")
    assert [row["task_id"] for row in first["panic_recovery"]] == ["member"]
    [row] = [row for row in first["main_attention"] if row["task_id"] == "expired-root"]
    assert (row["attention_reason"], row["can_resume"], row["cancelable"]) == ("deadline_expired", False, True)
    productions = _counting(monkeypatch, gateway_state, "_state_snapshot")
    heal()
    second = _payload(_get(serving.app))  # Retry; nothing else changed
    assert len(productions) == 1, "the healed reading was served from the unconfirmed publication"
    offer = {row["task_id"]: row for row in second["panic_recovery"]}["expired-root"]["close_expired"]
    assert (offer["target"], offer["scope"]) == ("expired-root", "cascade")
    assert (second["panic_recovery_complete"], second["panic_recovery_reason"]) == (
        (True, None) if gap is None else (False, "read_failed"))
    _get(serving.app)
    assert len(productions) == 1, "a confirmed reading is reused"


@pytest.mark.parametrize("blocker", ["unbound-member", "live-owner", "live-review"])
def test_an_expired_panic_holds_confirmed_blocker_is_no_doubt_and_is_reused(serving, monkeypatch, blocker):
    """#4788's other side: work its Close would not take (an unbound member, a live owner, a review whose controller
    is proven alive) is a confirmed reason, so the list is whole without that hold's Resume, Main keeps its deadline
    row, and an unchanged revision is reused without probing that controller again."""
    from ouroboros import review_operation
    from ouroboros.task_results import write_task_result
    from supervisor import queue_transitions

    _ready_boot(serving, monkeypatch)
    world = types.SimpleNamespace(root=serving.root, pending=serving.workers.PENDING)
    _held(world, "expired-root")["deadline_at"] = "2026-01-01T00:00:00Z"
    if blocker == "unbound-member":
        lineage = {"root_task_id": "expired-root", "parent_task_id": "expired-root", "delegation_role": "subagent"}
        write_task_result(serving.root, "queued-kid", "scheduled", chat_id=1, **lineage)
        world.pending.append({"id": "queued-kid", "chat_id": 1, "type": "task", "_attempt": 1, **lineage})
    elif blocker == "live-owner":
        owner = queue_transitions._task_ownership_reason
        monkeypatch.setattr(queue_transitions, "_task_ownership_reason", lambda tid, **kwargs: (
            "task_live" if tid == "expired-root" else owner(tid, **kwargs)))
    else:
        _review_controller(monkeypatch, serving.root, alive=True)
    first = _payload(_get(serving.app))
    assert (first["panic_recovery_complete"], first["panic_recovery_reason"]) == (True, None)
    assert "expired-root" not in {row["task_id"] for row in first["panic_recovery"]}
    [row] = [row for row in first["main_attention"] if row["task_id"] == "expired-root"]
    assert row["attention_reason"] == "deadline_expired" and "close_expired" not in row
    productions = _counting(monkeypatch, gateway_state, "_state_snapshot")
    probes = _counting(monkeypatch, review_operation, "controller_state")
    _get(serving.app)
    assert productions == [] and probes == [], "a confirmed blocker is reused like any whole reading"


@pytest.mark.parametrize("damaged", ["expired-root", "member"])
def test_a_damaged_record_leaves_an_expired_panic_holds_close_unconfirmed_until_a_write(serving, monkeypatch, damaged):
    """A record that is no task document, the hold's own or that of a member its Close takes, confirms no Close: the
    list is not whole and Main keeps the deadline row. Only a write can change that, so its revision is reused."""
    _ready_boot(serving, monkeypatch)
    world = types.SimpleNamespace(root=serving.root, pending=serving.workers.PENDING)
    _held(world, "expired-root")["deadline_at"] = "2026-01-01T00:00:00Z"
    _held(world, "member", parent="expired-root")
    with store.open_store(serving.root, write=True) as txn:
        saved = txn.body_text(damaged)
        txn.conn.execute("UPDATE task_bodies SET body='{broken' WHERE task_id=?", (damaged,))
    first = _payload(_get(serving.app))
    assert (first["panic_recovery_complete"], first["panic_recovery_reason"]) == (False, "read_failed")
    assert "expired-root" not in {row["task_id"] for row in first["panic_recovery"]}
    [row] = [row for row in first["main_attention"] if row["task_id"] == "expired-root"]
    assert row["attention_reason"] == "deadline_expired" and "close_expired" not in row
    productions = _counting(monkeypatch, gateway_state, "_state_snapshot")
    _get(serving.app)
    assert productions == []
    with store.open_store(serving.root, write=True) as txn:
        txn.conn.execute("UPDATE task_bodies SET body=? WHERE task_id=?", (saved, damaged))
    repaired = _payload(_get(serving.app))
    assert repaired["panic_recovery_complete"] is True
    assert {row["task_id"]: row for row in repaired["panic_recovery"]}["expired-root"]["close_expired"]


@pytest.mark.parametrize("damage", ["undecodable", "no-body"])
@pytest.mark.parametrize("state", ["requested", "paused"])
def test_an_answered_roots_damaged_record_is_its_own_gap_and_hides_no_failed_read(serving, monkeypatch, state, damage):
    """Two answered roots under the owner's Pause, the first one's record damaged: the other keeps its row, and an
    unchanged revision is reused. An accepted Pause still shows the damaged root; a requested one cannot be told without
    the reviews its text names and is a census gap. A missing body names none and has no deadline: a read of it that
    failed, for those reviews or for its Close, is repeated. So is a failed read of the fence, whatever the body is."""
    from ouroboros import owner_pause
    from supervisor import expired_park_close

    _ready_boot(serving, monkeypatch)
    with store.open_store(serving.root, write=True) as txn:
        for tid in ("damaged", "healthy"):
            fence = {"fence_id": f"f-{tid}", "root_task_id": tid}
            _task(txn, tid, status="completed", chat_id=1, root_task_id=tid, delegation_role="root",
                  owner_pause={"state": state, **fence})
            serving.queue.BUDGET_ROOT_FENCES[tid] = {"cause": "owner_pause", "status": "paused", **fence}
        txn.conn.execute("DELETE FROM task_bodies WHERE task_id='damaged'" if damage == "no-body" else
                         "UPDATE task_bodies SET body='{broken' WHERE task_id='damaged'")

    def read():
        response = _get(serving.app)
        payload = _payload(response)
        return response.headers[publication.GENERATION_HEADER], payload["active_chat_activities_complete"], {
            row["activity_id"]: row.get("required_question_unavailable", False)
            for row in payload["active_chat_activities"]}

    heal = _fails_until_healed(monkeypatch, owner_pause, "member_fence",
                               lambda source, **_: source.task_id == "damaged")
    failed, complete, shown = read()
    assert (complete, shown) == (False, {"healthy": False})
    heal()  # nothing else changed, here and below
    if damage == "no-body":
        for error in (TypeError, OSError):  # A missing body cannot explain a failure of the strict read itself.
            if state == "requested":
                heal = _strict_read_fails(monkeypatch, "damaged", error=error)
            else:
                heal = _fails_until_healed(monkeypatch, expired_park_close, "load_task_result",
                                           lambda _root, tid, **_: tid == "damaged", error=error)
            repeated, complete, shown = read()
            assert repeated != failed and (complete, "damaged" in shown) == ((state == "paused"),) * 2
            assert shown["healthy"] is False
            failed = repeated
            heal()
    answer = read()
    told = (state, damage) != ("requested", "undecodable")
    assert answer[0] != failed and answer[1:] == (told, {**({"damaged": True} if told else {}), "healthy": False})
    assert read() == answer


@pytest.mark.parametrize("heals", [True, False], ids=["recovered", "persistent"])
@pytest.mark.parametrize("failure", ["census", "saved-queue", "work-conversion", "work-identity", "dialogue", "questions"])
def test_readers_who_meet_an_already_started_failed_read_share_one_later_check(serving, monkeypatch, failure, heals):
    """Retry pressed while another reader's flight is already reading: its failed read (a census read, or the saved
    queue's, which its key holds) may predate the press, so the readers who joined it after its reads began get one
    later check, shared; a cancelled one starts nothing, and a failure that persists is answered, never looped on."""
    _ready_boot(serving, monkeypatch)
    if failure == "saved-queue":
        from supervisor import queue_snapshot

        heal = _fails_until_healed(monkeypatch, queue_snapshot, "saved_queue_unowned",
                                   lambda *args, **kwargs: kwargs.get("require_readable"))
    elif failure == "work-conversion":
        heal = _failed_work_observation(serving, monkeypatch, "conversion_rooms_unavailable")
    elif failure == "work-identity":
        _task_id, heal = _paused_direct_episode(serving, monkeypatch)
    elif failure == "dialogue":
        from ouroboros import dialogue_store as ds

        ds.ensure(serving.root)
        heal = _fails_until_healed(monkeypatch, ds, "_meta", lambda conn, key: key == "created_at")
    elif failure == "questions":
        from ouroboros import obligations

        heal = _fails_until_healed(monkeypatch, obligations, "members_in",
                                   lambda txn, name, **kwargs: name == "owner_questions")
    else:
        heal, _hidden = _census_world(serving, monkeypatch, "presence-row")
    checks = _counting(monkeypatch, publication.Publisher, "refresh")
    real, productions, read, release = gateway_state._state_snapshot, [], threading.Event(), threading.Event()

    def gated(request, **observed):
        productions.append(request)
        snapshot = real(request, **observed)
        if len(productions) == 1:
            read.set()  # the first flight has read, and a read failed
            assert release.wait(30), "the test never released the first production"
        return snapshot

    monkeypatch.setattr(gateway_state, "_state_snapshot", gated)

    async def scenario():
        first = asyncio.ensure_future(gateway_state.api_state(_request(serving.app)))
        assert await asyncio.to_thread(read.wait, 30)
        if heals:
            heal()
        late = [asyncio.ensure_future(gateway_state.api_state(_request(serving.app))) for _ in range(3)]
        gone = asyncio.ensure_future(gateway_state.api_state(_request(serving.app)))
        await asyncio.sleep(0)  # one loop turn: each new reader runs to its await on the started flight
        gone.cancel()
        release.set()
        answered = await first, await asyncio.gather(*late)
        with pytest.raises(asyncio.CancelledError):
            await gone
        return answered

    before, after = asyncio.run(scenario())
    work_only = failure in {"work-conversion", "work-identity"}
    panic_failed = failure in {"census", "saved-queue"}
    assert _payload(before)["panic_recovery_reason"] == ("read_failed" if panic_failed else None)
    assert len(checks) == 2, "the late readers share one later check, never one each or a loop"
    # A failed census read proves nothing of the next; the queue's is in the key, which a persistent one keeps.
    assert len(productions) == (1 if failure == "saved-queue" and not heals else 2)
    assert {_payload(response)["panic_recovery_reason"] for response in after} == {
        "read_failed" if panic_failed and not heals else None}
    if failure == "questions":
        assert _payload(before)["current_questions_complete"] is False
        assert {_payload(response)["current_questions_complete"] for response in after} == {heals}
    if work_only:
        assert _payload(before)["works_complete"] is False
        assert {_payload(response)["works_complete"] for response in after} == {heals}
    assert {response.headers[publication.GENERATION_HEADER] for response in after} == {str(len(productions))}


def test_a_burst_before_the_probe_begins_shares_one_production_even_when_its_read_fails(serving, monkeypatch):
    """Readers who all arrived before the flight's reads began are answered by that one flight, a failed read too."""
    _ready_boot(serving, monkeypatch)
    _census_world(serving, monkeypatch, "presence-row")
    productions = _counting(monkeypatch, gateway_state, "_state_snapshot")
    begin, real_to_thread = threading.Event(), asyncio.to_thread

    async def held_back(func, *args, **kwargs):  # the executor has not begun this flight's job yet
        def job():
            assert begin.wait(30), "the test never let the flight begin"
            return func(*args, **kwargs)
        return await real_to_thread(job)

    monkeypatch.setattr(asyncio, "to_thread", held_back)

    async def scenario():
        readers = [asyncio.ensure_future(gateway_state.api_state(_request(serving.app))) for _ in range(4)]
        await asyncio.sleep(0)  # one loop turn: every reader joins the one flight before its probe
        begin.set()
        return await asyncio.gather(*readers)

    responses = asyncio.run(scenario())
    assert len(productions) == 1
    assert {_payload(response)["panic_recovery_reason"] for response in responses} == {"read_failed"}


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

    def gated(request, **observed):
        snapshot = real(request, **observed)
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


def test_warm_state_tracks_the_live_model_catalog_without_a_settings_write(serving, monkeypatch):
    from ouroboros import extension_registry_state as registry, extension_routing

    routers, extensions, unloading = {}, {}, set()
    monkeypatch.setattr(registry, "_model_routers", routers)
    monkeypatch.setattr(registry, "_extensions", extensions)
    monkeypatch.setattr(registry, "_unloading", unloading)
    reads = _counting(monkeypatch, extension_routing, "model_routing_catalog")
    productions = _counting(monkeypatch, gateway_state, "_state_snapshot")
    skill = "tide"
    router = f"{skill}:choose"
    spec = extension_routing.router_descriptor(skill, "choose", title="Tide", description="Picks a model.")
    tool = registry._ExtensionRegistrations(
        tools=["fixture"], api_instances=[types.SimpleNamespace(_permissions={"ask_model"}, _granted_upper=frozenset())])
    revision = _payload(_get(serving.app))["model_routing"]["revision"]

    def expect(generation, available=None, *, tools=()):
        before = len(reads)
        response = _get(serving.app)
        model_routing = _payload(response)["model_routing"]
        assert response.headers[publication.GENERATION_HEADER] == str(generation)
        assert model_routing["revision"] == revision  # the saved policy has not changed
        assert model_routing["routers"] == ([] if available is None else [{"id": router, "title": "Tide",
            "description": "Picks a model.", "available": available,
            "reason": "" if available else "its extension is unloading"}])
        assert model_routing["tools"] == [{"skill": name, "title": name} for name in tools]
        assert len(productions) == generation and len(reads) == before + 1

    expect(1)
    with registry._lock:
        extensions[skill] = tool  # tools alone must move the publication
    expect(2, tools=(skill,))
    with registry._lock:
        routers[router] = spec
    expect(3, True, tools=(skill,))
    expect(3, True, tools=(skill,))
    with registry._lock:
        unloading.add(skill)

    snapshot = gateway_state._state_snapshot

    def unload_during_production(request, **observed):
        with registry._lock:
            del routers[router], extensions[skill]
            unloading.remove(skill)
        return snapshot(request, **observed)

    with monkeypatch.context() as raced:
        raced.setattr(gateway_state, "_state_snapshot", unload_during_production)
        expect(4, False)  # the key and this body still agree about the recorded unloading observation
    expect(5)
    expect(5)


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


def test_readers_joining_after_a_park_deadline_share_one_later_check(serving, monkeypatch):
    """A successful flight read before the deadline cannot serve its old offer to readers arriving at the edge."""
    import time
    from datetime import datetime, timezone

    from ouroboros.task_results import load_task_result, write_task_result
    from tests._budget_pause_exact_helpers import _parked

    _ready_boot(serving, monkeypatch)
    target = "park-crossing-in-flight"
    edge = round(time.time()) + 60
    fields = {"chat_id": 1, "delegation_role": "root",
              "deadline_at": datetime.fromtimestamp(edge, timezone.utc).isoformat()}
    _parked(serving.root, monkeypatch, task_id=target, extra=fields)
    write_task_result(serving.root, target, "scheduled", root_task_id=target, **fields)
    before_record = load_task_result(serving.root, target)
    now = [edge - 0.001]
    monkeypatch.setattr(time, "time", lambda: now[0])
    checks = _counting(monkeypatch, publication.Publisher, "refresh")
    real, read, release = gateway_state._state_snapshot, threading.Event(), threading.Event()

    def gated(request, **observed):
        snapshot = real(request, **observed)
        if not read.is_set():
            read.set()
            assert release.wait(30), "the test never released the first publication"
        return snapshot

    monkeypatch.setattr(gateway_state, "_state_snapshot", gated)

    async def scenario():
        first = asyncio.create_task(gateway_state.api_state(_request(serving.app)))
        try:
            assert await asyncio.to_thread(read.wait, 30)
            early = asyncio.create_task(gateway_state.api_state(_request(serving.app)))
            await asyncio.sleep(0)  # joins while the publication's clock range still covers this arrival
            now[0] = edge
            late = [asyncio.create_task(gateway_state.api_state(_request(serving.app))) for _ in range(3)]
            await asyncio.sleep(0)  # join the same flight, but its park clock range no longer covers arrival
        finally:
            release.set()
        return await asyncio.gather(first, early), await asyncio.gather(*late)

    def controls(response):
        payload = _payload(response)
        assert payload["panic_recovery_reason"] is None, "the clock alone must require rechecking a successful read"
        [work] = payload["works"]
        return {row["action"] for row in work["controls"] if row["target"] == target}

    early, late = asyncio.run(scenario())
    for response in early:
        assert controls(response) == {"resume", "stop"}
    for response in late:
        assert controls(response) == {"close", "stop"}
    assert len(checks) == 2, "all after-deadline readers share one later check"
    assert {response.headers[publication.GENERATION_HEADER] for response in early} == {"1"}
    assert {response.headers[publication.GENERATION_HEADER] for response in late} == {"2"}
    assert load_task_result(serving.root, target) == before_record, "the GET does not exercise either door"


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

    def produce(_direct, _checkout, _authors, _folder_waits, _model_catalog):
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


@pytest.mark.parametrize("changes_during_production", [False, True], ids=["steady", "aba"])
def test_preparing_folder_wait_refreshes_state_without_a_queue_transition(serving, monkeypatch, changes_during_production):
    from ouroboros.project_placement import _note_folder_wait
    from ouroboros.workspace_admission import WorkspaceRootError
    from supervisor.conversation_lane import LANE_CONVERSATION
    from supervisor.queue_publication import queue_revision

    tid = "preparing"
    meta = {"task": {"id": tid, "type": "task", "root_task_id": tid, "chat_id": 1, "_is_direct_chat": True},
            "lane": LANE_CONVERSATION, "worker_id": None, "attempt": 1}
    serving.queue.RUNNING[tid] = meta

    def read():
        response = _get(serving.app)
        [row] = [row for row in _payload(response)["active_chat_activities"] if row["activity_id"] == tid]
        assert row["phase"] == "preparing"
        return response.headers[publication.GENERATION_HEADER], (row.get("project_admission_hold") or {}).get("reason")

    assert read()[1] is None
    initial = read()
    revision = queue_revision()
    snapshot = gateway_state._state_snapshot

    def without_folder_wait_between_probe_and_body(request, **observed):
        with serving.queue._queue_lock:
            before = meta.get("_placement_folder_wait")
            _note_folder_wait(meta, ValueError("the next check did not reach the folder"))
        try:
            return snapshot(request, **observed)
        finally:
            if before:
                with serving.queue._queue_lock:
                    _note_folder_wait(meta, WorkspaceRootError("folder offline again"))

    with serving.queue._queue_lock:
        _note_folder_wait(meta, WorkspaceRootError("folder offline"))
    with monkeypatch.context() as changed:
        if changes_during_production:
            changed.setattr(gateway_state, "_state_snapshot", without_folder_wait_between_probe_and_body)
        waiting = read()
    assert waiting[0] != initial[0] and waiting[1] == "project_folder_unavailable"
    assert read() == waiting
    with serving.queue._queue_lock:
        _note_folder_wait(meta, ValueError("the next check did not reach the folder"))
    cleared = read()
    assert cleared[0] != waiting[0] and cleared[1] is None
    assert read() == cleared and queue_revision() == revision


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


def test_progress_below_the_latest_activity_refreshes_the_sidebar(serving):
    from ouroboros import dialogue_store as ds, projects_registry as registry, room_messages

    root = serving.root
    chat = registry.create_project(root, "quiet", name="Quiet")["chat_id"]
    ds.mark_room_read(root, chat, 0)
    ds.append(root, "progress", {"chat_id": 1, "ts": "2099-01-01T00:00:00Z", "text": "Latest"})
    room_messages.run(root, lambda: False)
    before = _payload(_get(serving.app))
    assert not before["projects"][0]["has_thread_activity"]
    held = serving.app.state.state_publication.held
    _get(serving.app)
    assert serving.app.state.state_publication.held is held
    for ts in ("", "2098-01-01T00:00:00Z"):
        ds.append(root, "progress", {"chat_id": chat, "ts": ts, "text": "Step"})
        after = _payload(_get(serving.app))
        [project] = after["projects"]
        assert project["has_thread_activity"] and project["visible_revision"] == 0
        assert project["last_active_at"] == (ts or before["projects"][0]["last_active_at"])
        assert after["project_messages_revision"] == before["project_messages_revision"]


def test_passive_state_reuses_empty_dialogue_and_never_migrates_old_files(serving, monkeypatch):
    from ouroboros import dialogue_import, dialogue_store as ds, projects_registry as registry
    from tests._dialogue import seed

    root = serving.root
    registry.create_project(root, "quiet", name="Quiet")
    calls = _counting(monkeypatch, dialogue_import, "cutover")
    assert _payload(_get(serving.app))["main_visible_revision"] == 0
    held = serving.app.state.state_publication.held
    _get(serving.app)
    assert serving.app.state.state_publication.held is held and not ds.present(root)
    seed(root, live={"chat": [{"chat_id": 1, "text": "Before cutover"}]})
    assert publication._dialogue_revision(root) is None
    assert _payload(_get(serving.app))["main_visible_revision"] is None
    assert not serving.app.state.state_publication.held.census_reusable
    assert not calls and not ds.present(root) and (root / "logs/chat.jsonl").is_file()
    ds.ensure(root)
    assert len(calls) == 1 and ds.present(root)


def test_passive_state_reads_a_store_whose_cutover_stopped_as_importing(serving, monkeypatch):
    """A cutover that failed after ``create`` leaves a store file without its plan while the server serves on:
    its rooms are unknown to the display, never empty, until the first stored row finishes the plan."""
    from ouroboros import dialogue_import, dialogue_store as ds, projects_registry as registry, store
    from ouroboros.store_access import published_dialogue_reads
    from tests._dialogue import seed

    root = serving.root
    registry.create_project(root, "quiet", name="Quiet")
    assert publication._dialogue_revision(root) == () and _payload(_get(serving.app))["main_visible_revision"] == 0
    seed(root, live={"chat": [{"chat_id": 1, "ts": "2026-10-01T00:00:00Z", "direction": "in", "text": "Before cutover"}]})

    def append_lock_held(*_args):
        raise ds.StoreBusy("the append lock of logs/chat.jsonl is held", reason="contention")

    with monkeypatch.context() as failing:
        failing.setattr(dialogue_import, "rotate_final", append_lock_held)
        with pytest.raises(ds.StoreBusy):
            ds.ensure(root)
    assert ds.present(root) and ds.meta(root, "cutover") is None
    opened, real = [], store.transaction
    with monkeypatch.context() as watched:
        watched.setattr(store, "transaction", lambda *a, **k: opened.append(k.get("write")) or real(*a, **k))
        with published_dialogue_reads(), pytest.raises(ds.StoreMigrating):
            ds.rooms(root)
    assert opened == [False], "the plan's mark and the rows are one read"
    body = _payload(_get(serving.app))
    assert body["main_visible_revision"] is None and body["project_listable_count"] is None
    publisher = serving.app.state.state_publication
    assert ("dialogue", None) in publisher.held.key and not publisher.held.census_reusable
    assert ds.meta(root, "cutover") is None, "a display read plans nothing"
    ds.append(root, "chat", {"chat_id": 1, "ts": "2026-10-02T00:00:00Z", "direction": "out", "text": "After"}, feed=True)
    body = _payload(_get(serving.app))
    assert body["main_visible_revision"] == ds.room(root, 1)["revision"] > 0 and body["project_listable_count"] == 1
    held = publisher.held
    assert held.census_reusable
    _get(serving.app)
    assert publisher.held is held


def test_passive_state_reports_a_dangling_dialogue_store_as_unavailable(serving):
    from ouroboros import dialogue_store as ds, projects_registry as registry

    registry.create_project(serving.root, "quiet", name="Quiet")
    link = ds.path(serving.root)
    try:
        link.symlink_to(serving.root / "missing")
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("creating symlinks requires a privilege on this Windows host")
        raise
    assert publication._dialogue_revision(serving.root) is None
    body = _payload(_get(serving.app))
    assert body["main_visible_revision"] is None and body["project_listable_count"] is None
    assert not serving.app.state.state_publication.held.census_reusable
    assert link.is_symlink() and not link.exists()


@pytest.mark.parametrize("failed", ["main", "feed", "sidebar", "rooms"])
def test_dialogue_body_read_retries_under_the_same_stamp(serving, monkeypatch, failed):
    from ouroboros import dialogue_store as ds, projects_registry as registry, room_messages

    ds.ensure(serving.root)
    if failed == "main":
        heal = _fails_until_healed(monkeypatch, ds, "room")
    elif failed == "feed":
        heal = _fails_until_healed(monkeypatch, room_messages, "read")
    elif failed == "sidebar":
        heal = _fails_until_healed(monkeypatch, registry, "list_sidebar_projects")
    else:  # readable_rooms catches the read error and returns None
        heal = _fails_until_healed(monkeypatch, registry, "display_registry_snapshot",
                                   lambda *args, **kwargs: kwargs.get("require_known_absence"))
    before = _payload(_get(serving.app))
    assert before["project_chat_ids"] == (None if failed == "rooms" else [])
    assert before["main_visible_revision" if failed == "main" else "project_listable_count"] is None
    publisher = serving.app.state.state_publication
    first = publisher.held
    assert not first.census_reusable
    heal()
    after = _payload(_get(serving.app))
    assert after["main_visible_revision"] == after["project_listable_count"] == 0
    assert after["project_messages_revision"] is None and after["project_chat_ids"] == []
    assert before["task_bindings_revision"] and after["task_bindings_revision"] == before["task_bindings_revision"]
    recovered = publisher.held
    assert recovered.key == first.key and recovered.census_reusable
    _get(serving.app)
    assert publisher.held is recovered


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


DAY = 24 * 3600


@pytest.fixture
def alarm(serving, monkeypatch):
    """The real clock over the real ledger behind the published state line, at the instant ``now``; nothing is written
    unless the test does. ``polls(at)``: the generation, dollars and verdict one poll at ``now + at`` answers with, once
    the read it may have left behind has landed."""
    from ouroboros import consciousness
    from ouroboros.consciousness_view import describe_consciousness_state
    from supervisor import panic_choice
    from tests.fixtures_usage_store import _settle

    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "10")
    clock = consciousness.BackgroundConsciousness(serving.root, serving.root.parent / "repo", lambda: 1)
    now, passed = float(int(time.time())), [0.0]
    monkeypatch.setattr(consciousness, "time", types.SimpleNamespace(time=lambda: now + passed[0], monotonic=time.monotonic))
    monkeypatch.setattr(panic_choice, "bound_clock", lambda: clock)
    serving.app.state.describe_bg_consciousness_state = lambda on: describe_consciousness_state(
        clock.status_snapshot(behind=True), on)

    def spend(usd, at, task="wake-1"):
        with monkeypatch.context() as patch:
            patch.setattr(usage_store, "utc_now_iso", lambda: consciousness._iso(now + at))
            _settle(serving.root, cost=usd, cost_final=True, task_id=task, root_task_id=task, category="consciousness")

    def polls(at):
        passed[0] = at
        response = _get(serving.app)
        for thread in threading.enumerate():
            if thread.name == "consciousness-allowance":
                thread.join(10)
                assert not thread.is_alive()
        line = _payload(response)["bg_consciousness_state"]
        return int(response.headers[publication.GENERATION_HEADER]), line["spent_24h_usd"], line["allowance_status"]

    return types.SimpleNamespace(clock=clock, spend=spend, polls=polls, now=now)


def test_a_quiet_pages_sum_is_read_again_each_minute_and_only_new_numbers_make_a_body(alarm):
    alarm.spend(5.0, 30 - DAY)  # leaves the window in 30 s
    alarm.spend(4.0, -60)
    assert [alarm.polls(at) for at in (0, 59)] == [(1, 9.0, "available")] * 2
    assert alarm.polls(61) == (1, 9.0, "available"), "the last numbers at once, from the held body"
    assert [alarm.polls(at) for at in (62, 63, 130, 131)] == [(2, 4.0, "available")] * 4, \
        "that poll began a read; the read of 130 found the same numbers"


def test_a_wake_that_spent_to_its_limit_reaches_a_quiet_page_without_another_write(alarm, serving):
    from ouroboros.task_results import write_task_result

    alarm.spend(9.0, -60, "earlier")
    assert alarm.polls(0)[1:] == (9.0, "available")
    alarm.clock._read_allowance(alarm.now + 1, admits=True)  # the wake's own check
    alarm.clock._own_wake = {"task_id": "wake-1", "wake_cause": "own_clock", "initiator": "consciousness", "finished": False}
    alarm.spend(1.0, 5)
    write_task_result(serving.root, "wake-1", "cancelled", reason_code="budget_exhausted")
    alarm.clock._wake_finished("wake-1", False, pooled=True)
    assert alarm.clock._last_wake_outcome == "stopped:budget"
    assert alarm.clock._allowance_view(alarm.now + 9, behind=True)["settled_usd"] == 9.0, "the last sum, at once"
    alarm.polls(10)
    first, then = alarm.polls(11), alarm.polls(12)
    assert first == then and first[1:] == (10.0, "exhausted")


def test_a_spent_days_returned_room_and_a_failed_reads_retry_reach_a_quiet_page_in_their_own_answer(alarm, monkeypatch):
    alarm.spend(6.0, 300 - DAY)  # leaves the window in 300 s, and room returns with it
    alarm.spend(5.0, -60)
    assert [alarm.polls(at)[1:] for at in (0, 250, 299)] == [(11.0, "exhausted")] * 3
    assert alarm.polls(301)[1:] == (5.0, "available")
    with monkeypatch.context() as patch:
        patch.setattr("ouroboros.consciousness.allowance_window", lambda *_a, **_k: {
            "status": "allowance_unknown", "limit_usd": 10.0, "settled_usd": None})
        alarm.polls(362)
        assert alarm.polls(363)[1:] == alarm.polls(420)[1:] == (None, "allowance_unknown")
    assert alarm.polls(424)[1:] == (5.0, "available")


def test_a_read_that_lands_while_a_body_is_built_never_stays_under_the_sum_it_was_asked_with(alarm, serving, monkeypatch):
    """The probe names 9.0; the read it left behind fails before the body is built, which says so. A minute later the
    ledger answers 9.0 again: the key is the old one, the body is not."""
    from tests.fixtures_usage_store import _settle

    alarm.spend(9.0, -60)
    assert alarm.polls(0)[1:] == (9.0, "available")
    describe = serving.app.state.describe_bg_consciousness_state

    def after_the_read(on):
        for thread in threading.enumerate():
            if thread.name == "consciousness-allowance":
                thread.join(10)
        return describe(on)

    serving.app.state.describe_bg_consciousness_state = after_the_read
    _settle(serving.root, cost=1.0, cost_final=True, task_id="other", root_task_id="other", category="task")
    with monkeypatch.context() as patch:
        patch.setattr("ouroboros.consciousness.allowance_window", lambda *_a, **_k: {
            "status": "allowance_unknown", "limit_usd": 10.0, "settled_usd": None})
        assert alarm.polls(61)[1:] == (None, "allowance_unknown")
    assert alarm.polls(125)[1:] == (9.0, "available")


def test_a_clock_answers_only_for_its_own_installation(alarm, serving, tmp_path):
    def shown(root):
        return next(part[1] for part in publication.probe(str(root)) if part[0] == "consciousness_allowance")

    alarm.spend(4.0, -60)
    alarm.polls(0)
    assert shown(serving.root)["settled_usd"] == 4.0 and shown(tmp_path / "other") is None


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


@pytest.mark.parametrize("legacy", [True, False], ids=["legacy-family", "unproved-single-episode"])
def test_continue_refused_by_readable_records_does_not_leave_a_conversion_gap(serving, monkeypatch, legacy):
    """A readable refusal is reusable; an exception from the same proof's strict read is not."""
    from ouroboros import task_results
    from ouroboros.owner_continue import binding_sha
    from tests._budget_pause_exact_helpers import _parked

    first, current = "first-episode", "current-episode"
    task_results.write_task_result(serving.root, first, "completed", chat_id=1, title="Read the deployment notes")
    identity = {"chat_id": 1, "title": "Read the deployment notes again", "delegation_role": "root"}
    if legacy:
        identity["metadata"] = {"continuation": {"predecessor_task_id": first}}
    else:
        # With no identity hint the census presents one episode. Its receipt alone, without the predecessor's
        # matching claim, still cannot authorize conversion via the strict card reader.
        binding = {"predecessor_task_id": first, "successor_task_id": current, "action_nonce": "press"}
        identity["continuation_admission"] = {"binding": binding, "binding_sha256": binding_sha(binding)}
    _parked(serving.root, monkeypatch, task_id=current, extra=identity)
    task_results.write_task_result(serving.root, current, "scheduled", root_task_id=current, **identity)

    def read():
        response = _get(serving.app)
        body = _payload(response)
        [work] = body["works"]
        assert work["work_id"] == (first if legacy else current)
        _assert_paused_controls(work, current)
        assert work["convertible_to_project"] is False and "gaps" not in work
        return (serving.app.state.state_publication.held.key, response.headers[publication.GENERATION_HEADER],
                body["works_complete"], body["works_gaps"])

    real = task_results.load_task_result

    def fail_strict_predecessor(root, task_id, **kwargs):
        if task_id == first and kwargs.get("strict"):
            raise ValueError("strict predecessor read temporarily unavailable")
        return real(root, task_id, **kwargs)

    gap = {"reason": "conversion_rooms_unavailable", "task_id": current}
    with monkeypatch.context() as blocked:
        blocked.setattr(task_results, "load_task_result", fail_strict_predecessor)
        key, failed, complete, gaps = read()
        assert complete is False and gaps == [gap]
        retry_key, retried, complete, gaps = read()
        assert retry_key == key and retried != failed and complete is False and gaps == [gap]
    healed_key, healed, complete, gaps = read()
    assert healed_key == key and healed != retried and complete is True and gaps == []
    assert read() == (healed_key, healed, True, [])


def test_continue_queue_publication_pending_is_not_an_invalid_snapshot(serving, monkeypatch):
    from ouroboros.owner_continue import binding_sha
    from ouroboros.task_results import write_task_result
    from tests._budget_pause_exact_helpers import _parked

    first, current = "first-episode", "current-episode"
    binding = {"predecessor_task_id": first, "successor_task_id": current, "action_nonce": "press"}
    admission = {"binding": binding, "binding_sha256": binding_sha(binding)}
    claim = {**admission, "state": "admitted", "successor_task_id": current, "action_nonce": "press"}
    write_task_result(serving.root, first, "completed", chat_id=1, title="Read the notes", continued_by=claim)
    identity = {"chat_id": 1, "title": "Continue: Read the notes", "delegation_role": "root",
                "metadata": {"continuation": {"predecessor_task_id": first}},
                "continuation_admission": admission}
    _parked(serving.root, monkeypatch, task_id=current, extra=identity)
    write_task_result(serving.root, current, "scheduled", root_task_id=current, **identity)

    def read(convertible, complete, gaps):
        response = _get(serving.app)
        body = _payload(response)
        [work] = body["works"]
        assert work["work_id"] == first and work["convertible_to_project"] is convertible
        _assert_paused_controls(work, current)
        assert body["works_complete"] is complete and body["works_gaps"] == gaps
        return serving.app.state.state_publication.held.key, response.headers[publication.GENERATION_HEADER]

    # Change only the published snapshot, after the in-memory queue and task rows have settled.
    snapshot = serving.queue.QUEUE_SNAPSHOT_PATH
    document = {"pending": [{"id": current, "task": {"id": current, "_continuation_prepared": True}}], "running": []}
    snapshot.write_text(json.dumps(document), encoding="utf-8")
    key, pending = read(False, True, [])
    snapshot.write_text("{not json", encoding="utf-8")
    bad_key, invalid = read(False, False, [{"reason": "conversion_rooms_unavailable", "task_id": current}])
    assert bad_key == key and invalid != pending
    document["pending"][0]["task"].pop("_continuation_prepared")
    snapshot.write_text(json.dumps(document), encoding="utf-8")
    good_key, confirmed = read(True, True, [])
    assert good_key == key and confirmed != invalid
    assert read(True, True, []) == (good_key, confirmed)


def test_continue_tapped_read_failure_does_not_use_an_older_revision(serving, monkeypatch):
    from ouroboros.owner_continue import binding_sha
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.task_store import patch_document
    from supervisor import continuation_admission
    from tests._budget_pause_exact_helpers import _parked

    first, current = "first-episode", "current-episode"
    binding = {"predecessor_task_id": first, "successor_task_id": current, "action_nonce": "press"}
    admission = {"binding": binding, "binding_sha256": binding_sha(binding)}
    claim = {**admission, "state": "admitted", "successor_task_id": current, "action_nonce": "press"}
    write_task_result(serving.root, first, "completed", chat_id=1, title="Read the notes", continued_by=claim)
    identity = {"chat_id": 1, "title": "Continue: Read the notes", "delegation_role": "root",
                "metadata": {"continuation": {"predecessor_task_id": first}}}
    _parked(serving.root, monkeypatch, task_id=current, extra=identity)
    write_task_result(serving.root, current, "scheduled", root_task_id=current, continuation_admission=admission,
                      **identity)
    serving.queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps({"pending": [], "running": []}), encoding="utf-8")

    def convertible():
        [work] = _payload(_get(serving.app))["works"]
        assert (work["work_id"], work["episode"]["task_id"]) == (first, current)
        _assert_paused_controls(work, current)
        return work["convertible_to_project"]

    assert convertible() is True  # warm the previous proof and result memo
    # Ordinary result writes preserve the admission. Damage only the stored receipt in the next revision.
    damaged = {**admission, "binding_sha256": "bad"}
    patch_document(serving.root, current, lambda row: {**row, "continuation_admission": damaged})
    assert load_task_result(serving.root, current, strict=True)["continuation_admission"] == damaged
    heal = _fails_until_healed(monkeypatch, continuation_admission, "_stored_result", lambda _root, tid: tid == current)
    assert convertible() is False
    assert not serving.app.state.state_publication.held.census_reusable
    heal()
    assert convertible() is False


@pytest.mark.parametrize("in_project", [False, True], ids=["main", "project"])
def test_continue_retries_a_failed_name_read_without_losing_controls(serving, monkeypatch, in_project):
    """Start cold. Both rooms retry the name at the same revision; only Main needs conversion proof."""
    from ouroboros import task_results
    from ouroboros.owner_continue import binding_sha
    from ouroboros.task_results import write_task_result
    from tests._budget_pause_exact_helpers import _parked

    first, current = "first-episode", "current-episode"
    binding = {"verb": "continue", "predecessor_task_id": first, "successor_task_id": current, "action_nonce": "press"}
    admission = {"binding": binding, "binding_sha256": binding_sha(binding)}
    claim = {**admission, "state": "admitted", "successor_task_id": current, "action_nonce": "press"}
    write_task_result(serving.root, first, "completed", chat_id=1, title="Read the notes", continued_by=claim)
    identity = {"chat_id": 1, "title": "Continue: Read the notes", "delegation_role": "root",
                "continuation_admission": admission,
                "metadata": {"continuation": {"predecessor_task_id": first, "work_id": first, "work_name": "Notes"}}}
    if in_project:
        identity.update(chat_id=32001234, project_id="notes")
    _parked(serving.root, monkeypatch, task_id=current, extra=identity)
    write_task_result(serving.root, current, "scheduled", root_task_id=current, **identity)
    serving.queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps({"pending": [], "running": []}), encoding="utf-8")

    def read(*, unavailable):
        response = _get(serving.app)
        body = _payload(response)
        [work] = body["works"]
        assert (work["work_id"], work["episode"]["task_id"]) == (first, current), work
        _assert_paused_controls(work, current)
        assert not work.get("gaps") and bool(work["project_id"]) is in_project, work
        assert work["name"] == ("Notes" if unavailable else "Read the notes")
        assert work["convertible_to_project"] is (not in_project and not unavailable)
        gap = {"reason": "conversion_rooms_unavailable", "task_id": current}
        expected = [gap] if unavailable and not in_project else []
        assert body["works_complete"] is (not expected) and body["works_gaps"] == expected
        held = serving.app.state.state_publication.held
        assert held.census_reusable is (not unavailable)
        return held.key, response.headers[publication.GENERATION_HEADER]

    heal = _fails_until_healed(monkeypatch, task_results, "load_task_result", lambda _root, tid, **kw: tid == first)
    key, failed = read(unavailable=True)
    retry_key, retry = read(unavailable=True)
    assert retry_key == key and retry != failed
    heal()
    healed_key, fresh = read(unavailable=False)
    assert healed_key == key and fresh != retry and read(unavailable=False) == (key, fresh)


@pytest.mark.parametrize("source", ["api-hint", "legacy-hint", "admission-predecessor", "claim-successor"])
def test_unsupported_continue_address_never_makes_state_poll_retry(serving, monkeypatch, source):
    from ouroboros.owner_continue import binding_sha
    from ouroboros.task_results import write_task_result
    from tests._budget_pause_exact_helpers import _parked

    current, unsupported = "current-episode", "old task"
    convertible = source == "api-hint"
    identity = {"chat_id": 1, "delegation_role": "root"}
    if source.endswith("-hint"):
        # The association is already known; exercise conversion proof, not grouping's predecessor lookup.
        identity["metadata"] = {"continuation": {"work_id": current, "predecessor_task_id": unsupported}}
        if convertible:
            identity["api_admission"] = {"status": "accepted", "token": "api-press"}
    else:
        first, last = (unsupported, current) if source == "admission-predecessor" else (current, unsupported)
        binding = {"predecessor_task_id": first, "successor_task_id": last, "action_nonce": "press"}
        receipt = {"binding": binding, "binding_sha256": binding_sha(binding)}
        if source == "admission-predecessor":
            identity["continuation_admission"] = receipt
        else:
            identity["continued_by"] = {**receipt, "successor_task_id": last, "action_nonce": "press", "state": "bound"}
    _parked(serving.root, monkeypatch, task_id=current, extra=identity)
    write_task_result(serving.root, current, "scheduled", root_task_id=current, **identity)
    productions = _counting(monkeypatch, gateway_state, "_state_snapshot")

    def read():
        response = _get(serving.app)
        body = _payload(response)
        [work] = body["works"]
        assert work["work_id"] == current and work["convertible_to_project"] is convertible
        _assert_paused_controls(work, current)
        assert body["works_complete"] is True and body["works_gaps"] == [] and not work.get("gaps")
        return response.headers[publication.GENERATION_HEADER]

    generation = read()
    assert read() == generation and len(productions) == 1
