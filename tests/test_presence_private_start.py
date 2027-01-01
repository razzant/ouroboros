"""#2780: a new work from a Presence caller, its destination named by the mind (owner's choice A, 4 November 2026).

A live turn that receives the owner's answer to its private question may start the owner's own work: the same
root a private late answer starts, with the Main answer row as its owner origin, the place's read and stop kept and
nothing of the turn's speaker, focus or limits. Omission or a wrong selection refuses before any effect, and only
an outward start touches the conversation's handoff. A schedule names its destination too, and the owner's work is not
scheduled from there: that root schedules for itself (owner's decision, 5 November 2026). The start may name its
repository or folder (``source``, #4801): the supervisor reads the answer, prepares the source off its loop and reads
the answer again before it admits the same owner work in that source's Project, whose own model choice, not the Main
chat's, judges a model the start names (#4780). Real question, HTTP answer, drain, tool dispatch, promote handler,
source preparation, readers, Continue and startup check; the model, the clone, the queue row store and Safety are
doubles (the shared ``contact_runtime``, ``_cloning``). Nothing is sent anywhere.
The connector door, room and scheduler consumers: ``test_presence_private_consumers``.
"""
import json
import queue
from types import SimpleNamespace

import pytest

from ouroboros import obligations
from ouroboros.loop_round_limits import _drain_incoming_messages
from ouroboros.owner_quiz import quiz_states
from ouroboros.presence_owner_contact import flush_owner_events
from ouroboros.tools.registry import ToolContext
from supervisor import queue as task_queue
from supervisor import workers
from tests._owner_relay_shared import continuation_metadata
from tests.test_place_focus import focus as focus  # fixture
from tests.test_presence_owner_contact import _answer, _ask, _exercise_related_root, _pooled_metadata, _run
from tests.test_presence_owner_contact import contact_runtime as contact_runtime  # fixture

PRIVATE_START = {"objective": "Investigate the source", "title": "Source research"}
WORDS = "Read the public context only; do not promise implementation."  # the owner's answer (``_answer``)
SPEAKER_KEYS = {"presence", "presence_binding_authority"}
FOCUS_KEYS = {"initiator", "usage_category", "consciousness_autonomy", "consciousness_cause", "focus", "wake_cause",
              "origin_wake_task_id", "disabled_tools", "runtime_mode_cap", "root_cost_ceiling_usd", "model", "model_role"}


def _private(handle, **args):
    return {**PRIVATE_START, "destination": "owner", "owner_quote": handle, **args}


def _answered(r, ctx, *, comment="", files=()):
    """The real private question, the owner's HTTP answer (with measured ``files``, a Reply's own door) and this live
    turn's own drain: the handle it then holds."""
    import asyncio

    from ouroboros.gateway.task_decision import answer_decision
    from ouroboros.owner_relay import held_owner_messages

    assert _ask(ctx).startswith("OK:")
    qid, = quiz_states(r.root, ctx.task_id)
    flush_owner_events(r.root, ctx.pending_events)
    r.pump()
    if files:
        status, receipt = asyncio.run(answer_decision(r.root, {
            "decision_id": f"quiz:{ctx.task_id}:{qid}", "request_id": "owner-file", "comment": comment}, attachments=files))
        assert status == 200, receipt
    else:
        assert _answer(r, ctx.task_id, qid).status_code == 200
    _drain_incoming_messages([], queue.Queue(), r.root, ctx.task_id, None, set(), owner_ctx=ctx)
    [handle] = held_owner_messages(ctx)
    return handle


def _admitting(r, monkeypatch, ctx):
    """The real promote handler and queue on this runtime's root; the turn's other events go on as before."""
    from ouroboros.utils import atomic_write_json
    from supervisor.events import _handle_promote_chat_to_task

    emitted, turn_events = [], ctx.event_queue
    monkeypatch.setattr(workers, "WORKERS", {0: SimpleNamespace()})
    monkeypatch.setattr(task_queue, "QUEUE_SNAPSHOT_PATH", r.root / "state" / "queue_snapshot.json")
    atomic_write_json(task_queue.QUEUE_SNAPSHOT_PATH, {"worker_total": 1, "pending": [], "running": []})
    # The server's event context names the system repository, which a source's attach checks keep out of reach.
    host = SimpleNamespace(DRIVE_ROOT=r.root, REPO_DIR=workers.REPO_DIR, WORKERS={0: SimpleNamespace()},
        PENDING=task_queue.PENDING, bridge=None, append_jsonl=lambda *_a, **_kw: None,
        persist_queue_snapshot=task_queue.persist_queue_snapshot, enqueue_task=task_queue.enqueue_task,
        load_state=lambda: {"owner_chat_id": 1})

    def put_nowait(event):
        if event.get("type") != "promote_chat_to_task":
            return turn_events.put_nowait(event)
        emitted.append(dict(event))
        return _handle_promote_chat_to_task(event, host)

    ctx.event_queue = SimpleNamespace(put_nowait=put_nowait)
    return host, emitted


def _retire_promoted(root):
    """The simulated worker took the start. Leave no pending copy for the Continue host to restore."""
    task_queue.PENDING.remove(root)
    assert task_queue.persist_queue_snapshot(reason="test_private_start_taken")


SOURCE = "https://example.test/owner/seed-ledger.git"
PROJECT = "seed-ledger"  # the Project id ``SOURCE`` derives


def _source_lane(r, monkeypatch, ctx, host, *, busy=False):
    """The second pass of a start that names ``source``. Its first pass leaves the source to the real preparation in a
    thread of its own, whose last act publishes the continuation through ``workers.get_event_q``. That event is the one
    proof the preparation ended: ``prepared`` waits for this start's own and fails the test without it. The emit hands
    it to the same real handler on ``host`` before it returns, so the outcome is recorded before the tool's wait begins,
    as for a start without a source. A ``busy`` supervisor leaves it queued: the test takes it with the returned
    ``prepared``. Every other event goes on to the turn's bus."""
    from supervisor.events import _handle_promote_chat_to_task

    bus, admit, continued = r.bus, ctx.event_queue.put_nowait, queue.Queue()

    class Lane:
        def __getattr__(self, name):
            return getattr(bus, name)

        def put(self, event, *_args, **_kwargs):
            (continued if event.get("_source_prepared") else bus).put(event)

        put_nowait = put

    def prepared(task_id):
        try:
            continuation = continued.get(timeout=60)
        except queue.Empty:
            continuation = {}
        if continuation.get("task_id") != task_id:  # not an ``Exception``: the tool's emit would absorb one
            pytest.fail(f"the preparation of {task_id} published no continuation: {continuation}")
        return continuation

    def put_nowait(event):
        outcome = admit(event)
        if busy or (outcome or {}).get("status") != "preparing":
            return outcome
        return _handle_promote_chat_to_task(prepared(event["task_id"]), host)

    ctx.event_queue = SimpleNamespace(put_nowait=put_nowait)
    monkeypatch.setattr(workers, "get_event_q", lambda *, create=True: Lane())
    return prepared


def _cloning(monkeypatch, where, *, failure=(), meanwhile=None):
    """Double for ``project_sources.clone_project_repo``: the folder its clone leaves
    (under ``where``, outside the data drive and the system repository), or the typed ``(code, detail)`` failure it
    reports. Its calls are every clone attempted; ``meanwhile`` is what happens while one runs."""
    calls = []

    def clone(git_url, dest_name="", **_roots):
        calls.append((git_url, dest_name))
        if meanwhile:
            meanwhile()
        if failure:
            return ("", *failure)
        folder = where / dest_name
        folder.mkdir()
        (folder / "README.md").write_text("Seed ledger\n", encoding="utf-8")
        return str(folder), "", ""

    monkeypatch.setattr("ouroboros.project_sources.clone_project_repo", clone)
    return calls


def _worker_ctx(r, row, **kw):
    return ToolContext(repo_dir=r.root, drive_root=r.root, budget_drive_root=r.root, task_id=row["id"],
                       current_chat_id=row["chat_id"], task_metadata=_pooled_metadata(row),
                       task_contract=row["task_contract"], is_direct_chat=False, **kw)


@pytest.mark.parametrize("source", ["", SOURCE], ids=["without-source", "with-source"])
def test_a_live_answer_starts_the_owners_private_work_like_a_late_answer_and_leaves_the_turn_as_it_was(
        contact_runtime, monkeypatch, tmp_path_factory, source):
    """The reported incident: a live Presence turn receives the answer and starts work. Real question, answer, drain,
    dispatch and admission; the turn stays the place's, and the root is the same ordinary owner work a late answer
    starts: the same event shape, the same reader results and the whole related-root exerciser. Naming a ``source``
    changes its room and folder, nothing else."""
    from copy import deepcopy

    from ouroboros.consciousness_authority import is_consciousness_origin, task_mode_capped_light, work_kind
    from ouroboros.dialogue_provenance import presence_caller_binding, run_origin
    from ouroboros.owner_relay import held_owner_messages
    from ouroboros.projects_registry import get_project
    from ouroboros.task_results import load_task_result
    from ouroboros.tools.control_routing import _start_task
    from ouroboros.tools.followup import _handle_schedule_followup
    from ouroboros.tools.registry_guards import _disabled_tools

    r, seen = contact_runtime, {}
    binding = r.admission.binding_id
    _cloning(monkeypatch, tmp_path_factory.mktemp("clones"))

    def during(ctx, task, _agent):
        handle = _answered(r, ctx)
        host, emitted = _admitting(r, monkeypatch, ctx)
        _source_lane(r, monkeypatch, ctx, host)
        task["metadata"]["chat_attachment_uploads"] = [{"upload": "the-place-sent-this", "name": "external.txt"}]
        before = deepcopy(task["metadata"])
        out = ctx._consumer_tools.execute("start_task", _private(handle, context_requires_self_body_docs=True, source=source))
        assert out.startswith("Queued to start: separate task") and "owner's private work" in out, out
        assert task["metadata"] == before and ctx.task_metadata is task["metadata"]
        assert not hasattr(ctx, "_swarm_handoff_attempt")
        seen.update(ctx=ctx, host=host, event=emitted[0], root=host.PENDING[0], tid=ctx.task_id)

    assert _run(r, during).outcome == "silent"
    ctx, host, event, root = seen["ctx"], seen["host"], seen["event"], seen["root"]
    words = WORDS

    # The event asks for nothing of the speaker, and for nothing of its focus.
    assert not (SPEAKER_KEYS | FOCUS_KEYS | {"task_contract"}) & set(event), sorted(set(event))
    assert (event["chat_id"], event["work_kind"]) == (1, "owner") and event["attachment_uploads"] == []
    assert event["presence_binding_relation"] == {"binding_id": binding}
    [question] = quiz_states(r.root, seen["tid"])
    assert event["source_text"] == words and event["client_message_id"] == f"quiz_answer:{seen['tid']}:{question}"
    assert event["source_ref"]["client_message_id"] == event["client_message_id"]  # the Main row, never the Presence event's id

    # Late-answer parity: the same start, field by field, from the owner's own late turn.
    block = dict(next(iter(quiz_states(r.root, seen["tid"]).values())), answered_after_terminal=True)
    late = SimpleNamespace(pending_events=[], event_queue=None, current_chat_id=1, drive_root=r.root, budget_drive_root=str(r.root),
        project_id="", task_id="owner-late-turn", is_direct_chat=True,
        task_metadata={"origin_message_ref": {"chat_id": 1, "client_message_id": "late", "ts": "t", "text_sha256": "0" * 64},
                       "origin_message_text": words, "client_message_id": "late",
                       "late_answer": {"task_id": seen["tid"], "quiz_id": block["quiz_id"],
                                       "answer_snapshot": {"task_id": seen["tid"], "quiz": block}}})
    with monkeypatch.context() as scoped:
        def _late_emit(_ctx, evt, *, about_work="", label=""):
            # The late owner turn is replyable: the start names its own task as the reply target
            # (the kwarg the live emit now passes); the event shape itself stays the parity check below.
            assert about_work == evt["task_id"]
            seen.update(late=dict(evt))
            return {"status": "queued"}

        scoped.setattr("ouroboros.tools.control_routing.send_act", _late_emit)
        _start_task(late, PRIVATE_START["objective"], title=PRIVATE_START["title"], context_requires_self_body_docs=True,
                    source=source)
    assert set(event) - {"destination", "owner_quote"} == set(seen["late"])
    same = ("presence_binding_relation", "work_kind", "chat_id", "source_text", "source", "project_id")
    assert {key: seen["late"][key] for key in same} == {key: event[key] for key in same}
    assert (event["source"], event["project_id"]) == (source, "")

    # Admitted as the owner's ordinary work: own contract, the owner's words, no limit of the focus.
    room = get_project(r.root, PROJECT) if source else {"id": "", "chat_id": 1}
    assert root["source"] == "promote_chat_to_task" and root["chat_id"] == room["chat_id"] and not root.get("actor_id")
    assert (root.get("project_id") or "") == room["id"]  # the source's Project or none; never the Presence project's room
    assert root["origin_message_ref"] == event["source_ref"] and root["origin_message_text"] == words
    assert not (SPEAKER_KEYS | FOCUS_KEYS) & set(root["metadata"]), sorted(root["metadata"])
    assert "capability_ceiling" not in root["task_contract"] and not root["task_contract"].get("disabled_tools")
    assert root["metadata"]["work_kind"] == "owner" == work_kind(root["metadata"]) and not is_consciousness_origin(root["metadata"])
    assert words in str(root["metadata"]["owner_corpus"]) and r.event.text not in str(root)
    assert run_origin(root)["owner_ingress"] is True
    stored = load_task_result(r.root, root["id"])
    assert stored["status"] == "scheduled" and stored["metadata"]["presence_binding_relation"] == {"binding_id": binding}
    assert stored.get("source") != "presence_promote"
    billing = root["metadata"]["billing_group"]  # the real queue's binding: this work's own group, as any owner root's
    assert billing["billing_group_id"] == root["id"] and billing["billing_group_limit_source"] == "initial_task_admission"
    worker = _worker_ctx(r, root)
    assert presence_caller_binding(worker) is None and not _disabled_tools(worker)
    assert not task_mode_capped_light(worker.task_metadata)

    # The Main row itself: the worker holds it as a quotable owner source, and its reference resolves.
    held = held_owner_messages(worker)
    assert [row["client_message_id"] for row in held.values()] == [event["client_message_id"]]

    # Two follow-ups keep the relation; then the whole late-answer exerciser (nested start, children, tools, stop).
    for args in ({"notify": True}, {"relation": "independent"}):
        assert _handle_schedule_followup(worker, objective="Revisit it", run_at="2030-01-01T00:00:00Z", **args).startswith("FOLLOWUP_SCHEDULED")
        assert "FOLLOWUP_DESTINATION_NOT_APPLICABLE" in _handle_schedule_followup(
            worker, objective="Revisit it", run_at="2030-01-01T00:00:00Z", destination="owner", **args)
    [followup] = [row for row in task_queue.list_scheduled_tasks(r.root)["tasks"] if row.get("kind") != "notify"]
    fired = task_queue._task_from_schedule(followup)["metadata"]
    assert fired["presence_binding_relation"] == {"binding_id": binding} and fired["work_kind"] == "owner"
    assert not (SPEAKER_KEYS | FOCUS_KEYS) & set(fired)
    _exercise_related_root(r, ctx, root, host, monkeypatch)


def test_a_presence_start_refuses_a_missing_or_unusable_destination_before_any_effect(contact_runtime, monkeypatch):
    """Owner's choice A: no default and no guess. Every refusal happens before a durable intent, an event or the slot."""
    from copy import deepcopy

    from ouroboros.task_results import list_task_results, write_task_result
    from ouroboros.tools.control_routing import _start_task

    r = contact_runtime

    def refused(ctx, emitted, words, *, direct=False, **args):
        known = {row.get("task_id") for row in list_task_results(r.root)}
        out = (_start_task(ctx, **PRIVATE_START, **args) if direct
               else ctx._consumer_tools.execute("start_task", {**PRIVATE_START, **args}))
        assert "TOOL_ARG_ERROR (start_task)" in out and words in out and "Nothing was scheduled" in out, (args, out)
        assert not emitted and {row.get("task_id") for row in list_task_results(r.root)} == known, args
        assert not hasattr(ctx, "_swarm_handoff_attempt"), args

    def during(ctx, task, _agent):
        handle = _answered(r, ctx)
        _host, emitted = _admitting(r, monkeypatch, ctx)
        for args, words in (({}, "destination must be"), ({"destination": "nowhere"}, "destination must be"),
                            ({"destination": "Owner", "owner_quote": handle}, "destination must be"),
                            ({"destination": ["owner"], "owner_quote": handle}, "destination must be"),
                            ({"owner_quote": handle}, "destination must be"),
                            ({"destination": "place", "owner_quote": handle}, "owner_quote belongs"),
                            ({"destination": "place", "owner_quote": []}, "owner_quote belongs"),
                            ({"destination": "place", "owner_quote": False}, "owner_quote belongs"),
                            ({"destination": "owner"}, "owner_quote must be"),  # one held answer is no default either
                            ({"destination": "owner", "owner_quote": "row:1@nowhere#000000000000"}, "owner_quote must be"),
                            ({"destination": "owner", "owner_quote": [handle]}, "owner_quote must be")):
            refused(ctx, emitted, words, **args)
        assert handle in _start_task(ctx, "x", title="X", destination="owner")  # the refusal names what is held

        held = ctx._held_owner_messages
        original = held[handle]

        def holding(row):
            held[handle] = row
        # An ordinary owner row held by relay proves no private question.
        holding({"direction": "in", "chat_id": 1, "text": "Please do it", "ts": "2026-01-01T00:00:00Z"})
        refused(ctx, emitted, "owner_quote must be", destination="owner", owner_quote=handle)
        quiz = original["quiz"]
        # Another place's question, and a question another work asked for this very place.
        holding({**original, "quiz": {**quiz, "presence_contact": {**quiz["presence_contact"], "binding_id": "other"}}})
        refused(ctx, emitted, "another place's question", destination="owner", owner_quote=handle)
        write_task_result(r.root, "other-work", "completed", delegation_role="root")
        holding({**original, "task_id": "other-work", "quiz": {**quiz, "presence_contact": {**quiz["presence_contact"], "task_id": "other-work"}}})
        refused(ctx, emitted, "another work asked", destination="owner", owner_quote=handle)
        # Held words that differ from the saved answer, and a saved row a store cannot read now.
        holding({**original, "quiz": {**quiz, "comment": "Publish everything."}})
        refused(ctx, emitted, "no matching saved row", destination="owner", owner_quote=handle)
        holding(original)
        from ouroboros.store import StoreBusy

        def busy(*_a, **_k):
            raise StoreBusy("record busy", reason="contention")

        with monkeypatch.context() as scoped:
            scoped.setattr("ouroboros.project_dialogue.resolve_owner_message_source", busy)
            refused(ctx, emitted, "cannot be read now", destination="owner", owner_quote=handle)
        with monkeypatch.context() as scoped:
            scoped.setattr("ouroboros.owner_quiz.question_task_owned_by", busy)
            refused(ctx, emitted, "question ownership cannot be read now", destination="owner", owner_quote=handle)
        # A legacy ceiling keeps narrowing, and a delegated caller reports upward (the row stays held, so only these decide).
        saved = deepcopy(ctx.task_contract)
        ctx.task_contract = {**saved, "capability_ceiling": {}}
        refused(ctx, emitted, "legacy capability ceiling", direct=True, destination="owner", owner_quote=handle)
        ctx.task_contract = saved
        ctx.task_metadata = {**task["metadata"], "parent_task_id": "parent", "delegation_role": "subagent"}
        refused(ctx, emitted, "reports to its parent", direct=True, destination="owner", owner_quote=handle)
        ctx.task_metadata = task["metadata"]

    _run(r, during)
    # Work holding no Presence authority has nothing to choose, and cannot name a choice.
    plain = SimpleNamespace(pending_events=[], event_queue=None, current_chat_id=1, drive_root=r.root, budget_drive_root=str(r.root),
                            project_id="", task_id="owner-turn", is_direct_chat=True, task_metadata={}, task_contract={})
    for args in ({"destination": "owner"}, {"destination": "place"}, {"owner_quote": "row:1@x#y"},
                 *({key: value} for key in ("destination", "owner_quote") for value in (0, False, [], {}))):
        out = _start_task(plain, "x", title="X", **args)
        assert "apply only to a start from a Presence" in out and not plain.pending_events, args


@pytest.mark.parametrize("source", [SOURCE, ""], ids=["with-source", "without-source"])
def test_admission_reads_the_private_origin_itself_before_any_project_or_source_effect(
        contact_runtime, monkeypatch, tmp_path_factory, source):
    """A producer's claim is not the answer: a changed reference or a carrier beside it refuses at the supervisor,
    before the source's off-loop work, whether or not the start names a source; the refusal reserves no handoff and
    leaves a durable typed record. The same call with its event unchanged is the control: it starts the work."""
    from ouroboros import promotion_source
    from ouroboros.presence_owner_contact import private_start_refusal
    from ouroboros.task_results import load_task_result

    r, effects = contact_runtime, []
    resolve = promotion_source.resolve_promote_source
    monkeypatch.setattr(promotion_source, "resolve_promote_source", lambda *a, **k: (effects.append(a), resolve(*a, **k))[1])
    clones = _cloning(monkeypatch, tmp_path_factory.mktemp("clones"))

    def during(ctx, task, _agent):
        handle = _answered(r, ctx)
        host, emitted = _admitting(r, monkeypatch, ctx)
        _source_lane(r, monkeypatch, ctx, host)
        admit = ctx.event_queue.put_nowait
        start = {**PRIVATE_START, "source": source, "destination": "owner", "owner_quote": handle}

        for tamper, reason in ((lambda e: e["source_ref"].update(client_message_id="quiz_answer:other:other"), "private_owner_source_invalid"),
                               (lambda e: e.update(presence_binding_relation={"binding_id": "other"}), "private_owner_source_invalid"),
                               (lambda e: e.update(presence={"binding_id": r.admission.binding_id}), "private_owner_source_invalid"),
                               (lambda e: e.update(source_text="Different words."), "private_owner_source_invalid"),
                               (lambda e: e.update(origin_message_snapshot={"placeholder_text": "Different words."}), "private_owner_source_invalid"),
                               (lambda e: e.update(chat_id=77), "private_owner_source_invalid"),
                               (lambda e: e.update(client_message_id="other"), "private_owner_source_invalid"),
                               (lambda e: e.update(attachment_uploads=[{"upload": "foreign"}]), "private_owner_source_invalid"),
                               (lambda e: e.update(work_kind="consciousness"), "private_owner_source_invalid"),
                               (lambda e: e.update(owner_quote="another-answer"), "private_owner_source_invalid"),
                               (lambda e: e.update(task_contract={}), "private_owner_source_invalid"),
                               (lambda e: e.update(destination="place", presence={"binding_id": r.admission.binding_id}),
                                "private_owner_source_invalid")):
            ctx.event_queue = SimpleNamespace(put_nowait=lambda event: (tamper(event), admit(event))[1])
            out = ctx._consumer_tools.execute("start_task", start)
            assert out.startswith("Queued to start: separate task"), out  # its refusal is recorded, and comes back as a letter
            assert not host.PENDING and not effects and not clones and not hasattr(ctx, "_swarm_handoff_attempt")
            assert load_task_result(r.root, emitted[-1]["task_id"])["promotion_admission"]["reason"] == reason
        ctx.event_queue = SimpleNamespace(put_nowait=admit)
        out = ctx._consumer_tools.execute("start_task", start)
        assert out.startswith("Queued to start: separate task") and "owner's private work" in out, out
        assert emitted[-1]["source"] == source and private_start_refusal(r.root, emitted[-1]) == ""
        assert len(host.PENDING) == 1 and len(effects) == len(clones) == (1 if source else 0)
        assert not hasattr(ctx, "_swarm_handoff_attempt")
        assert private_start_refusal(r.root, {"destination": "owner"}) == "private_owner_source_invalid"
        assert private_start_refusal(r.root, {"presence": {}, "source_ref": "anything"}) == ""  # not this reader's
        with monkeypatch.context() as scoped:
            from ouroboros.store import StoreBusy

            def busy(*_a, **_k):
                raise StoreBusy("record busy", reason="contention")

            scoped.setattr("ouroboros.project_dialogue.resolve_owner_message_source", busy)
            assert private_start_refusal(r.root, dict(emitted[-1])) == "private_owner_source_unavailable"

    _run(r, during)


@pytest.mark.parametrize("private_outcome", ["queued", "unsaved", "no_workers"])
@pytest.mark.parametrize("first", ["private", "outward"])
def test_only_the_outward_start_holds_the_first_handoff_in_either_order(contact_runtime, monkeypatch, first, private_outcome):
    """A private start takes no part in the conversation's handoff, whatever its outcome and in either order; the
    outward start keeps exactly what it has without one: the speaker carrier, the held slot, the published work."""
    from ouroboros.presence_continuation import _handoff_ref
    from ouroboros.presence_runner import build_presence_result_event
    from ouroboros.tools.control_routing import _start_task

    r = contact_runtime

    def during(ctx, task, _agent):
        handle = _answered(r, ctx)
        host, emitted = _admitting(r, monkeypatch, ctx)

        def private():
            if private_outcome == "queued":
                return _start_task(ctx, "Owner's research", title="Research", destination="owner", owner_quote=handle)
            with monkeypatch.context() as scoped:
                scoped.setattr("ouroboros.tools.control_routing.send_act", lambda _ctx, _evt, **_kw: {
                    "status": "rejected", "reason": "intent_persist_failed", "detail": "disk full"})
                if private_outcome == "no_workers":
                    scoped.setattr("ouroboros.tools.control_routing._promotion_pool_disabled_from_snapshot", lambda _ctx: "no_workers")
                return _start_task(ctx, "Owner's research", title="Research", destination="owner", owner_quote=handle)

        def outward():
            out = _start_task(ctx, "Answer them", title="Answer", destination="place")
            assert out.startswith("Queued to start: separate task"), out
            return next(row for row in host.PENDING if "presence" in row["metadata"])

        if first == "private":
            private()
            assert not hasattr(ctx, "_swarm_handoff_attempt")
            root = outward()
        else:
            root = outward()
            held = dict(ctx._swarm_handoff_attempt)
            private()
            assert ctx._swarm_handoff_attempt == held
        assert root["source"] == "presence_promote"
        assert root["metadata"]["presence"]["event"] == task["metadata"]["presence"]["event"]
        assert _handoff_ref(ctx) == root["id"]
        frame = build_presence_result_event(task, "On it.", ctx, terminal_origin="model_final")
        assert (frame["outcome"], frame["work_ref"]) == ("deferred", root["id"])
        if private_outcome == "queued":
            [mine] = [row for row in host.PENDING if row["id"] != root["id"]]
            assert "presence" not in mine["metadata"]

    _run(r, during)


def _published(r, tid):
    """What the connector's retry reads back from the turn's record."""
    from ouroboros.presence_runner import presence_result_from_stored
    from ouroboros.task_results import load_task_result

    result = presence_result_from_stored(load_task_result(r.root, tid), tid, r.root)
    return result.outcome, result.work_ref, result.text


@pytest.mark.parametrize("first", ["private", "outward", None], ids=["private-first", "outward-first", "private-only"])
def test_a_quiet_final_defers_only_to_the_outward_start_and_says_nothing(contact_runtime, monkeypatch, first):
    """The mind's silent finish, whichever start came first; private work alone leaves the turn plainly silent."""
    from ouroboros.presence_runner import build_presence_result_event
    from ouroboros.tools.control_routing import _start_task

    r, seen = contact_runtime, {}

    def during(ctx, task, _agent):
        handle = _answered(r, ctx)
        host, _emitted = _admitting(r, monkeypatch, ctx)
        private = {"objective": "Owner's research", "title": "Research", "destination": "owner", "owner_quote": handle}
        outward = {"objective": "Answer them", "title": "Answer", "destination": "place"}
        for args in {"private": (private, outward), "outward": (outward, private), None: (private,)}[first]:
            assert _start_task(ctx, **args).startswith("Queued to start: separate task")
        seen.update(frame=build_presence_result_event(task, "Noted for myself.", ctx, terminal_origin="model_final", silent=True),
                    outward=next((row["id"] for row in host.PENDING if "presence" in row["metadata"]), ""), tid=ctx.task_id)

    _run(r, during)
    frame, outward = seen["frame"], seen["outward"]
    assert (frame["outcome"], frame["work_ref"], frame["text"]) == ("deferred" if first else "silent", outward, "")
    assert frame["finish_note"] == "Noted for myself." and bool(outward) is bool(first)
    assert _published(r, seen["tid"]) == (frame["outcome"], outward, "")


def test_one_private_answer_can_start_two_roots(contact_runtime, monkeypatch):
    """No one-shot rule: the answer stays held and each start is its own ordinary root under the same owner origin."""
    from ouroboros.task_results import load_task_result

    r, seen = contact_runtime, {}

    def during(ctx, _task, _agent):
        handle = _answered(r, ctx)
        host, emitted = _admitting(r, monkeypatch, ctx)
        for title in ("First research", "Second research"):
            out = ctx._consumer_tools.execute("start_task", {"objective": f"{title} of the source", "title": title,
                                                             "destination": "owner", "owner_quote": handle})
            assert out.startswith("Queued to start: separate task"), out
        assert not hasattr(ctx, "_swarm_handoff_attempt")
        seen.update(roots=list(host.PENDING), emitted=emitted)

    _run(r, during)
    first, second = seen["roots"]
    assert first["id"] != second["id"] and first["title"] != second["title"]
    assert first["origin_message_ref"] == second["origin_message_ref"] == seen["emitted"][0]["source_ref"]
    assert first["origin_message_text"] == second["origin_message_text"]
    for root in (first, second):
        assert load_task_result(r.root, root["id"])["status"] == "scheduled"
        assert not (SPEAKER_KEYS | FOCUS_KEYS) & set(root["metadata"])
        assert root["metadata"]["billing_group"]["billing_group_id"] == root["id"]


def test_a_private_start_from_a_project_bound_turn_is_in_main_unless_the_owner_names_a_project(contact_runtime, monkeypatch):
    """The turn's Project is the place's default for outward work and no default for the owner's: this is the omission."""
    from ouroboros.projects_registry import create_project, project_chat_for_task, project_id_for_task
    from ouroboros.tools.control_routing import _inherited_project_scope
    from tests.test_presence_project_activity import _move

    r, seen = contact_runtime, {}
    placed = create_project(r.root, "place-room", name="Place room")
    chosen = create_project(r.root, "owner-research", name="Owner research")

    def during(ctx, _task, _agent):
        handle = _answered(r, ctx)
        host, _emitted = _admitting(r, monkeypatch, ctx)
        _move(r.root, ctx.task_id, placed["id"])
        assert _inherited_project_scope(ctx) == placed["id"]
        for args in ({"destination": "owner", "owner_quote": handle}, {"destination": "place", "workspace": "none"},
                     {"destination": "owner", "owner_quote": handle, "project_id": chosen["id"], "workspace": "none"}):
            out = ctx._consumer_tools.execute("start_task", {**PRIVATE_START, **args})
            assert out.startswith("Queued to start: separate task"), out
        seen.update(roots=list(host.PENDING))

    _run(r, during)
    unnamed, outward, named = seen["roots"]
    assert not unnamed.get("project_id") and unnamed["chat_id"] == 1
    assert project_id_for_task(r.root, unnamed["id"]) == "" and not project_chat_for_task(r.root, unnamed["id"])
    assert unnamed["metadata"]["resource_intent"] == {"kind": "system_repo"}
    assert outward["project_id"] == placed["id"] and project_id_for_task(r.root, outward["id"]) == placed["id"]
    assert named["project_id"] == chosen["id"] and named["chat_id"] == chosen["chat_id"] == project_chat_for_task(r.root, named["id"])


def test_a_private_start_alone_is_no_deferred_work_and_its_room_is_the_owners(contact_runtime, monkeypatch):
    from ouroboros.presence_runner import build_presence_result_event
    from ouroboros.projects_registry import create_project, project_chat_for_task

    r, seen = contact_runtime, {}
    project = create_project(r.root, "owner-research", name="Owner research")

    def during(ctx, task, _agent):
        handle = _answered(r, ctx)
        host, emitted = _admitting(r, monkeypatch, ctx)
        ctx._consumer_tools.execute("start_task", {**PRIVATE_START, "project_id": project["id"], "workspace": "none",
                                                   "destination": "owner", "owner_quote": handle})
        frame = build_presence_result_event(task, "Nothing to add here.", ctx, terminal_origin="model_final")
        assert frame["outcome"] != "deferred" and not frame["work_ref"]
        seen.update(root=host.PENDING[0], event=emitted[0], place_room=task["chat_id"])

    _run(r, during)
    assert seen["root"]["chat_id"] == project["chat_id"] != seen["place_room"]  # a room of the owner's, never the place's
    assert project_chat_for_task(r.root, seen["root"]["id"]) == project["chat_id"]


def test_a_later_arrival_and_the_final_stay_out_of_the_private_root(contact_runtime, monkeypatch):
    """No connector reads it and no place message reaches it; the outward root beside it is the negative control."""
    from ouroboros.conversation_lease import (
        LOCAL_RESULT_INTAKE,
        author_intake_accepting,
        open_root_intake,
        root_conversation_key,
    )
    from ouroboros.dialogue_provenance import is_presence_task, presence_provenance_from_task, presence_related_work
    from ouroboros.place_intake import hand_own_arrival
    from ouroboros.place_reply import final_is_speech, reply_carrier
    from ouroboros.room_reader import conversation_works
    from ouroboros.utils import atomic_write_json

    r, seen = contact_runtime, {}
    binding, key = r.admission.binding_id, r.event.conversation_key

    def during(ctx, task, _agent):
        handle = _answered(r, ctx)
        host, _emitted = _admitting(r, monkeypatch, ctx)
        ctx._consumer_tools.execute("start_task", {**PRIVATE_START, "destination": "owner", "owner_quote": handle})
        ctx._consumer_tools.execute("start_task", {"objective": "Answer them", "title": "Answer", "destination": "place"})
        private, outward = host.PENDING
        atomic_write_json(r.root / "state" / "queue_snapshot.json", {"worker_total": 1, "running": [], "pending": [
            {"id": row["id"], "task": row} for row in (private, outward)]})
        assert hand_own_arrival(r.root, task["metadata"], private["id"], True, ctx.task_id) == "arrival_target_not_listed"
        seen.update(private=private, outward=outward)

    _run(r, during)
    private, outward = seen["private"], seen["outward"]
    assert root_conversation_key(private) == "" and root_conversation_key(outward) == key
    assert open_root_intake(r.root, private)
    assert author_intake_accepting(r.root, private["id"], LOCAL_RESULT_INTAKE)
    assert not author_intake_accepting(r.root, private["id"], key)
    assert [row["task_id"] for row in conversation_works(r.root, key, [binding])] == [outward["id"]]
    assert presence_related_work(binding, private) and not is_presence_task(private)
    assert reply_carrier(private["metadata"]) == {} and reply_carrier(outward["metadata"])
    assert final_is_speech(private["metadata"]) is False and final_is_speech(outward["metadata"]) is True
    assert presence_provenance_from_task(private) == {}


def test_observe_keeps_its_dispatch_refusal_with_every_selector(contact_runtime, monkeypatch):
    """The owner's limit stays at dispatch: no argument brings start_task back at Observe. Act reaches the handler."""
    r = contact_runtime
    monkeypatch.setattr("ouroboros.config.get_consciousness_autonomy", lambda: "observe")

    def during(ctx, task, _agent):
        assert task["metadata"]["consciousness_autonomy"] == "observe" and "start_task" in task["metadata"]["disabled_tools"]
        handle = _answered(r, ctx)
        host, emitted = _admitting(r, monkeypatch, ctx)
        for args in ({"destination": "owner", "owner_quote": handle}, {"destination": "place"}, {}):
            out = ctx._consumer_tools.execute("start_task", {**PRIVATE_START, **args})
            assert "RESOURCE_CONSTRAINT_BLOCKED" in out and "start_task" in out, out
        for args in ({"destination": "owner"}, {"destination": "place"}, {}):
            out = ctx._consumer_tools.execute("schedule_followup", {
                "objective": "Revisit it", "run_at": "2030-01-01T00:00:00Z", "relation": "independent", **args})
            assert "RESOURCE_CONSTRAINT_BLOCKED" in out and "schedule_followup" in out, out
        assert task_queue.list_scheduled_tasks(r.root)["tasks"] == []
        assert not emitted and not host.PENDING and not hasattr(ctx, "_swarm_handoff_attempt")
        assert "disabled_tools" in task["metadata"] and task["metadata"]["consciousness_autonomy"] == "observe"

    _run(r, during)


@pytest.mark.parametrize("source", ["", SOURCE], ids=["without-source", "with-source"])
def test_continue_and_cold_resume_keep_the_private_roots_owner_origin_and_relation(
        contact_runtime, monkeypatch, tmp_path_factory, source):
    """The saved Main answer row is the origin both ways: the startup check accepts it, a fresh worker holds it, a
    Continue keeps the relation, the owner's words and the owner's kind, with the room, folder and resource choice of
    the start, and no carrier appears on either."""
    from ouroboros.agent_startup_checks import validate_task_authority_sources
    from ouroboros.dialogue_provenance import presence_caller_binding, presence_related_work
    from ouroboros.owner_relay import held_owner_messages
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.continuation_admission import admit_continuation
    from tests._budget_pause_exact_helpers import _install_queue
    from tests.test_owner_continue import NONCE

    r, seen = contact_runtime, {}
    binding = r.admission.binding_id
    _cloning(monkeypatch, tmp_path_factory.mktemp("clones"))

    def during(ctx, task, _agent):
        handle = _answered(r, ctx)
        host, _emitted = _admitting(r, monkeypatch, ctx)
        _source_lane(r, monkeypatch, ctx, host)
        ctx._consumer_tools.execute("start_task", _private(handle, source=source))
        seen.update(root=host.PENDING[0])

    _run(r, during)
    root = seen["root"]
    env = SimpleNamespace(drive_root=r.root, budget_drive_root=r.root)
    words = root["origin_message_text"]
    assert bool(root.get("workspace_root")) is bool(root.get("project_id")) is bool(source)

    # Resume: a fresh worker built from the saved row passes the startup source check and holds the answer again.
    resumed = json.loads(json.dumps({key: value for key, value in root.items() if not key.startswith("_")}))
    assert validate_task_authority_sources(env, resumed) == {}, resumed
    worker = _worker_ctx(r, resumed)
    assert presence_caller_binding(worker) is None
    assert [row["type"] for row in held_owner_messages(worker).values()] == ["quiz_answer"]

    # Continue: the same work, admitted from its interrupted record.
    _retire_promoted(root)
    _queue, _state, pool = _install_queue(r.root, monkeypatch)
    write_task_result(r.root, root["id"], "running", chat_id=root["chat_id"], root_task_id=root["id"], delegation_role="root",
                      origin_message_ref=root["origin_message_ref"], origin_message_text=words, metadata=root["metadata"],
                      billing_group={"billing_group_id": root["id"], "billing_group_limit_usd": 20.0,
                                     "billing_group_limit_source": "initial_task_admission",
                                     "billing_group_limit_revision": "admission-1"})
    write_task_result(r.root, root["id"], "cancelled", result="interrupted",
                      cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"})
    ack = admit_continuation(root["id"], action_nonce=NONCE)
    assert ack["ok"], ack
    successor = next(row for row in pool.PENDING if row["id"] == ack["successor_task_id"])
    metadata = successor["metadata"]
    assert metadata["presence_binding_relation"] == {"binding_id": binding} and metadata["work_kind"] == "owner"
    assert metadata["origin_message_ref"] == root["origin_message_ref"] and metadata["origin_message_text"] == words
    assert (metadata["owner_corpus"][0]["source"], metadata["owner_corpus"][0]["content"]) == ("owner_quiz_answer", words)
    for key in ("chat_id", "project_id", "workspace_root"):
        assert (successor.get(key) or "") == (root.get(key) or ""), key
    assert metadata["resource_intent"] == root["metadata"]["resource_intent"]
    assert not (SPEAKER_KEYS | {"initiator", "usage_category", "consciousness_autonomy", "focus"}) & set(metadata)
    assert presence_related_work(binding, successor) and "presence" not in load_task_result(r.root, successor["id"])["metadata"]
    assert validate_task_authority_sources(env, {
        **successor, "origin_message_ref": metadata["origin_message_ref"], "origin_message_text": words}) == {}


def test_the_recorded_successor_holding_the_answer_starts_it_and_a_card_row_is_an_owner_source_only_when_answered(
        contact_runtime, monkeypatch):
    """A Continue of the asking turn holds only the binding: the answer is still its to act on. The row is an owner
    source by the owner's words alone: not its host frame, and never a closed, open or form-outcome card."""
    from ouroboros.owner_relay import held_owner_messages
    from ouroboros.project_dialogue import _entry_source_identities, _text_sha256
    from ouroboros.tools.control_routing import _start_task

    r, seen = contact_runtime, {}

    def during(ctx, _task, _agent):
        seen.update(handle=_answered(r, ctx), held=dict(held_owner_messages(ctx)), asker=ctx.task_id)

    _run(r, during)
    binding, row = r.admission.binding_id, seen["held"][seen["handle"]]
    monkeypatch.setattr("ouroboros.owner_continue.recorded_continuation",
                        lambda _root, asker, task: (asker, task) == (seen["asker"], "successor"))
    metadata = {"presence_binding_authority": {"binding_id": binding}, "root_task_id": "successor",
                "delegation_role": "root",
                **continuation_metadata(seen["asker"], {"held_owner_messages": seen["held"]})}
    events = []
    successor = SimpleNamespace(pending_events=[], event_queue=None, current_chat_id=1, drive_root=r.root, project_id="",
                                budget_drive_root=str(r.root), task_id="successor", is_direct_chat=False,
                                task_metadata=metadata, task_contract={})
    monkeypatch.setattr("ouroboros.tools.control_routing.send_act",
                        lambda _ctx, evt, **_kw: events.append(evt) or {"status": "queued"})
    assert _start_task(successor, "Do it", title="Do it", destination="owner", owner_quote=seen["handle"]).startswith("Queued to start: separate task")
    assert events[0]["presence_binding_relation"] == {"binding_id": binding}
    assert "presence_binding_authority" not in events[0] and events[0]["work_kind"] == "owner"

    words, quiz = events[0]["source_text"], row["quiz"]
    assert _text_sha256(words) in {key[3] for key in _entry_source_identities(row)}
    assert _text_sha256(row["text"]) not in {key[3] for key in _entry_source_identities(row)}
    for changed in ({"state": "closed"}, {"state": "open"}, {"secret_request": {"plugin_name": "x"}}):
        assert _entry_source_identities({**row, "quiz": {**quiz, **changed}}) == set()
    assert _entry_source_identities({**row, "type": "quiz_closed"}) == _entry_source_identities({**row, "source": "other"}) == set()


CARRIERS = {
    "speaker": ({"presence": {"binding_id": "b" * 32}}, {}),
    "work-acting-for-a-place": ({"presence_binding_authority": {"binding_id": "mail-room"}}, {}),
    "retained-legacy-ceiling": ({"presence": {"binding_id": "b" * 32}}, {"capability_ceiling": {"tools": ["schedule_followup"]}}),
    "lost-carrier-under-a-ceiling": ({}, {"capability_ceiling": {"tools": ["schedule_followup"]}}),
}


def _schedule_writes(ctx):
    """Every durable schedule fact of this root: the table's rows and its audit stream."""
    events = ctx.drive_root / "logs" / "events.jsonl"
    audit = [row for row in events.read_text(encoding="utf-8").splitlines() if "schedule_mutation" in row] if events.exists() else []
    return task_queue.list_scheduled_tasks(ctx.drive_root)["tasks"], audit


def _carrying(tmp_path, carrier):
    from tests.test_schedule_followup import _ctx

    ctx = _ctx(tmp_path)
    metadata, contract = CARRIERS[carrier]
    ctx.task_metadata.update(metadata)
    ctx.task_contract.update(contract)
    return ctx


@pytest.mark.parametrize("carrier", CARRIERS)
def test_independent_work_from_a_carrier_names_its_destination_before_any_schedule_or_audit_write(tmp_path, carrier):
    """Owner's choice A at the schedule: no default, and no reading of its objective. The owner's route is named, not taken."""
    from tests.test_schedule_followup import _followup

    ctx = _carrying(tmp_path, carrier)
    for args in ({}, {"destination": None}, {"destination": ""}, {"destination": "nowhere"}, {"destination": "Owner"},
                 {"destination": ["owner"]}, {"destination": 0}):
        out = _followup(ctx, **args)
        assert "FOLLOWUP_DESTINATION_REQUIRED" in out and "Nothing was scheduled" in out, args
        assert _schedule_writes(ctx) == ([], []) and not ctx.pending_events, args
    out = _followup(ctx, destination="owner")
    assert "FOLLOWUP_DESTINATION_OWNER" in out and "start_task(destination='owner', owner_quote=" in out, out
    assert "that new root" in out and "Nothing was scheduled" in out
    assert _schedule_writes(ctx) == ([], []) and not ctx.pending_events

    out = _followup(ctx, destination="place")
    assert out.startswith("FOLLOWUP_SCHEDULED"), out
    [row], audit = _schedule_writes(ctx)
    assert audit and "destination" not in json.dumps(row)  # the choice is this call's, never a field of the promise
    metadata = row["task"]["metadata"]
    assert {key: metadata[key] for key in CARRIERS[carrier][0]} == CARRIERS[carrier][0]
    assert row["followup_relation"]["kind"] == "independent"
    assert row["task"]["task_contract"].get("capability_ceiling") == CARRIERS[carrier][1].get("capability_ceiling")


@pytest.mark.parametrize("destination", ["place", "owner", "nowhere", ["place"], 0])
def test_a_destination_named_where_there_is_no_choice_refuses_rather_than_being_ignored(tmp_path, destination):
    """Ordinary work, a note and related work have nothing to choose; a contradictory choice is never silently dropped."""
    from tests.test_schedule_followup import _ctx, _followup

    ctx = _ctx(tmp_path)
    for args in ({}, {"notify": True}, {"notify": True, "relation": "related"}, {"cron": "0 9 * * 1", "run_at": None}):
        out = _followup(ctx, destination=destination, **args)
        assert "FOLLOWUP_DESTINATION_NOT_APPLICABLE" in out and "Nothing was scheduled" in out, args
    assert _schedule_writes(ctx) == ([], [])
    assert "FOLLOWUP_SUBAGENT_REFUSED" in _followup(_ctx(tmp_path, role="subagent"), destination=destination)
    assert "FOLLOWUP_NOTIFY_REFUSED" in _followup(_carrying(tmp_path, "speaker"), notify=True, destination=destination)
    assert _schedule_writes(ctx) == ([], [])


@pytest.mark.parametrize("empty", [None, ""])
def test_an_ordinary_call_keeps_working_without_a_destination(tmp_path, empty):
    from tests.test_schedule_followup import _ctx, _followup

    ctx = _ctx(tmp_path)
    assert _followup(ctx).startswith("FOLLOWUP_SCHEDULED")
    assert _followup(ctx, notify=True).startswith("FOLLOWUP_SCHEDULED")
    assert _followup(ctx, destination=empty).startswith("FOLLOWUP_SCHEDULED"), "models may send null"


def test_both_schemas_and_the_retry_notice_name_the_destination(tmp_path):
    from ouroboros.promotion_intent import promotion_intent_notice
    from ouroboros.tools.control import get_tools
    from ouroboros.tools.followup import get_tools as schedule_tools

    [tool] = [entry for entry in get_tools() if entry.name == "start_task"]
    properties = tool.schema["parameters"]["properties"]
    assert properties["destination"]["enum"] == ["place", "owner"] and "owner_quote" in properties
    assert set(tool.schema["parameters"]["required"]) == {"objective", "title"}  # ordinary callers keep their call
    # In the lead: on a route without room for every field this one's own text is left out.
    assert "destination is required; elsewhere it is omitted" in tool.schema["description"]
    assert "schedules its own follow-ups" in properties["destination"]["description"]
    [schedule] = [entry for entry in schedule_tools() if entry.name == "schedule_followup"]
    properties = schedule.schema["parameters"]["properties"]
    assert properties["destination"]["enum"] == ["place", "owner"] and "owner_quote" not in properties
    assert set(schedule.schema["parameters"]["required"]) == {"objective", "relation"}
    assert ("From a Presence conversation or work acting for a place, independent work needs destination; "
            "elsewhere omit it.") in schedule.schema["description"]
    assert "start_task(destination='owner', owner_quote=...)" in properties["destination"]["description"]
    notice = promotion_intent_notice("t1", {"promotion_admission": {"status": "not_started"}, "promotion_intent": {
        "objective": "x", "title": "X", "destination": "owner", "owner_quote": "row:1@t#0"}})
    assert '"destination": "owner"' in notice and '"owner_quote": "row:1@t#0"' in notice


def test_a_file_only_private_answer_starts_the_owners_private_work_and_stages_its_file(contact_runtime, monkeypatch):
    """A private Main quiz answer carrying only a measured file (no option, no caption) resolves by its retained
    identity/placeholder hash, stages its file on start_task(destination='owner', owner_quote=...), keeps owner words
    empty everywhere, preserves room/binding constraints, and refuses tampered or no-evidence rows."""
    import asyncio
    import copy
    import pathlib

    from ouroboros.agent_startup_checks import validate_task_authority_sources
    from ouroboros.chat_uploads import claim_refs, store_upload
    from ouroboros.gateway import task_decision as td
    from ouroboros.owner_relay import held_owner_messages
    from ouroboros.owner_words import REPLY_TARGET, task_owner_words
    from ouroboros.presence_owner_contact import (
        ContactRequestInvalid,
        private_answer_row,
        private_start_fields,
        private_start_refusal,
    )
    from ouroboros.project_dialogue import _entry_source_identities, _text_sha256
    from ouroboros.projects_registry import create_project, project_binding_for_task
    from ouroboros.task_results import load_task_result

    r, seen = contact_runtime, {}
    binding = r.admission.binding_id
    payload = b"bed,seeds\nnorth,8\n"
    _path, ref = store_upload(payload, "seed-counts.csv", data_dir=r.root)
    claim_refs([ref], r.root)
    project = create_project(r.root, "owner-file-room", name="Owner file room")

    def during(ctx, task, _agent):
        assert _ask(ctx).startswith("OK:")
        qid, = quiz_states(r.root, ctx.task_id)
        flush_owner_events(r.root, ctx.pending_events)
        r.pump()
        status, receipt = asyncio.run(td.answer_decision(
            r.root, {"decision_id": f"quiz:{ctx.task_id}:{qid}", "request_id": "owner-file-only"}, attachments=[ref]))
        assert status == 200, receipt
        _drain_incoming_messages([], queue.Queue(), r.root, ctx.task_id, None, set(), owner_ctx=ctx)
        [handle] = held_owner_messages(ctx)
        host, emitted = _admitting(r, monkeypatch, ctx)
        task["metadata"]["chat_attachment_uploads"] = [{"upload": "the-place-sent-this", "name": "external.txt"}]
        out = ctx._consumer_tools.execute("start_task", {
            **PRIVATE_START, "destination": "owner", "owner_quote": handle})
        assert out.startswith("Queued to start: separate task") and "seed-counts.csv (pending with its admission)" in out, out
        out_project = ctx._consumer_tools.execute("start_task", {
            **PRIVATE_START, "project_id": project["id"], "workspace": "none",
            "destination": "owner", "owner_quote": handle})
        assert out_project.startswith("Queued to start: separate task") and "seed-counts.csv (pending with its admission)" in out_project, out_project
        seen.update(ctx=ctx, handle=handle, events=list(emitted), roots=list(host.PENDING), tid=ctx.task_id, qid=qid)

    assert _run(r, during).outcome == "silent"
    event, project_event = seen["events"]
    root, project_root = seen["roots"]

    # Exact lookup by retained identity/hash succeeds; host frame is never hashed as owner words.
    stored = private_answer_row(r.root, event["source_ref"])
    assert stored and stored["client_message_id"] == f"quiz_answer:{seen['tid']}:{seen['qid']}"
    assert "row_sha256" in event["source_ref"]
    assert event["source_text"] == "(file attached)"
    assert event["source_ref"]["text_sha256"] == _text_sha256("(file attached)")
    assert _text_sha256(stored["text"]) not in {key[3] for key in _entry_source_identities(stored)}
    snapshot = event["origin_message_snapshot"]
    assert snapshot["placeholder_text"] == "(file attached)" and snapshot["projectable"] is False
    assert snapshot["input"] == {"source": "owner_quiz_answer", "source_task_id": seen["tid"],
                                 "content": "", "quiz_id": seen["qid"],
                                 "answer_accepted_at": stored["quiz"]["answered_at"]}

    # Measured synthetic file is staged; the place's decoy attachment never rides along.
    for started in (root, project_root):
        assert len(started["attachments"]) == 1
        [staged] = started["attachments"]
        assert staged["status"] == "staged" and staged["label"] == "seed-counts.csv"
        assert pathlib.Path(staged["abs_path"]).read_bytes() == payload
        assert "external.txt" not in json.dumps(started)
        assert not (SPEAKER_KEYS | FOCUS_KEYS) & set(started["metadata"])
        assert started["metadata"]["presence_binding_relation"] == {"binding_id": binding}
        assert started["metadata"]["work_kind"] == "owner"

        # Empty owner words stay empty across task record, persisted result, corpus, and words reader.
        assert started["origin_message_text"] == ""
        persisted = load_task_result(r.root, started["id"])
        assert persisted["origin_message_text"] == ""
        for item in started["metadata"]["owner_corpus"]:
            assert item["content"] == "" and "(file attached)" not in item["content"]
            assert "[Owner quiz answer]" not in item["content"] and "unavailable" not in item["content"]
        owner_rows = [row for row in task_owner_words(r.root, started["id"], task=started)[0]
                      if row["source"] != REPLY_TARGET]
        assert owner_rows and all(row["text"] == "" for row in owner_rows)
        assert owner_rows[0]["source"] == "owner_quiz_answer" and owner_rows[0]["attachments"][0]["name"] == "seed-counts.csv"

    # Cross-room Project bind keeps private non-projectability and placeholder flag.
    binding_row = project_binding_for_task(r.root, project_root["id"])
    assert binding_row["source_text_placeholder"] is True and binding_row["source_projectable"] is False
    assert binding_row["source_input"]["source"] == "owner_quiz_answer" and binding_row["source_input"]["content"] == ""

    # Resume startup check passes with empty owner text, and the worker holds the exact quiz_answer row.
    env = SimpleNamespace(drive_root=r.root, budget_drive_root=r.root)
    resumed = json.loads(json.dumps({key: value for key, value in root.items() if not key.startswith("_")}))
    assert "unavailable" not in str(validate_task_authority_sources(env, resumed)), resumed
    assert resumed["origin_message_text"] == ""
    worker = _worker_ctx(r, resumed)
    assert [row["type"] for row in held_owner_messages(worker).values()] == ["quiz_answer"]

    # Admission checks every field of the file-only private start and refuses tampering.
    assert private_start_refusal(r.root, event) == ""
    for tamper in (
        lambda e: e.update(attachment_uploads=[]),
        lambda e: e.update(source_text="fabricated words"),
        lambda e: e["origin_message_snapshot"].pop("placeholder_text"),
        lambda e: e["origin_message_snapshot"]["input"].update(answer_accepted_at="2026-01-01T00:00:00+00:00"),
        lambda e: e.pop("origin_message_snapshot"),
    ):
        changed = copy.deepcopy(event)
        tamper(changed)
        assert private_start_refusal(r.root, changed) == "private_owner_source_invalid"

    # Negative control: a quiz_answer row with no option, no words, and no valid file evidence is never a source.
    empty_row = copy.deepcopy(stored)
    empty_row["quiz"]["attachments"] = [{"name": "display-only.csv"}]
    assert _entry_source_identities(empty_row) == set()
    ctx = seen["ctx"]
    ctx._held_owner_messages[seen["handle"]] = empty_row
    with pytest.raises(ContactRequestInvalid, match="no matching saved row"):
        private_start_fields(ctx, seen["handle"])


@pytest.mark.parametrize("caption", ["Inspect the north-bed seed table.", ""], ids=["with-caption", "without-caption"])
def test_a_private_answer_with_file_opens_first_with_or_without_caption_even_after_an_earlier_private_answer(
        contact_runtime, monkeypatch, caption):
    """A private quiz answer carrying a measured file (with or without a caption) stages only its own file,
    opens first in owner_corpus ahead of an earlier private answer, and keeps provenance across cold resume
    and Continue without inventing owner words for an empty caption."""
    import asyncio
    import copy
    import pathlib

    from ouroboros.agent_startup_checks import validate_task_authority_sources
    from ouroboros.chat_uploads import claim_refs, store_upload
    from ouroboros.gateway import task_decision as td
    from ouroboros.owner_relay import held_owner_messages
    from ouroboros.owner_words import REPLY_TARGET, task_owner_words
    from ouroboros.presence_owner_contact import private_answer_row, private_start_refusal
    from ouroboros.project_dialogue import _text_sha256
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.continuation_admission import admit_continuation
    from tests._budget_pause_exact_helpers import _install_queue
    from tests.test_owner_continue import NONCE

    r, seen = contact_runtime, {}
    binding = r.admission.binding_id
    earlier_payload = b"bed,seeds\nwest,3\n"
    north_payload = b"bed,seeds\nnorth,9\n"
    _p1, earlier_ref = store_upload(earlier_payload, "earlier-bed.csv", data_dir=r.root)
    _p2, north_ref = store_upload(north_payload, "north-bed.csv", data_dir=r.root)
    claim_refs([earlier_ref, north_ref], r.root)

    def during(ctx, task, _agent):
        seen_ids = set()
        assert _ask(ctx, question="First private check?", request_id="earlier-q").startswith("OK:")
        q1, = quiz_states(r.root, ctx.task_id)
        flush_owner_events(r.root, ctx.pending_events)
        r.pump()
        status, receipt = asyncio.run(td.answer_decision(
            r.root, {"decision_id": f"quiz:{ctx.task_id}:{q1}", "request_id": "owner-earlier",
                     "comment": "Earlier private guidance."}, attachments=[earlier_ref]))
        assert status == 200, receipt
        _drain_incoming_messages([], queue.Queue(), r.root, ctx.task_id, None, seen_ids, owner_ctx=ctx)
        [h1] = list(held_owner_messages(ctx))

        assert _ask(ctx, question="Send the north-bed file?", request_id="file-q").startswith("OK:")
        q2, = [qid for qid in quiz_states(r.root, ctx.task_id) if qid != q1]
        flush_owner_events(r.root, ctx.pending_events)
        r.pump()
        body = {"decision_id": f"quiz:{ctx.task_id}:{q2}", "request_id": "owner-selected",
                **({"comment": caption} if caption else {})}
        status, receipt = asyncio.run(td.answer_decision(r.root, body, attachments=[north_ref]))
        assert status == 200, receipt
        _drain_incoming_messages([], queue.Queue(), r.root, ctx.task_id, None, seen_ids, owner_ctx=ctx)
        [h2] = [handle for handle in held_owner_messages(ctx) if handle != h1]

        host, emitted = _admitting(r, monkeypatch, ctx)
        task["metadata"]["chat_attachment_uploads"] = [{"upload": "the-place-sent-this", "name": "place-decoy.txt"}]
        out = ctx._consumer_tools.execute("start_task", {
            **PRIVATE_START, "destination": "owner", "owner_quote": h2})
        assert out.startswith("Queued to start: separate task") and "north-bed.csv (pending with its admission)" in out, out
        assert "earlier-bed.csv" not in out and "place-decoy.txt" not in out
        seen.update(event=emitted[0], root=host.PENDING[0], tid=ctx.task_id, q1=q1, q2=q2)

    assert _run(r, during).outcome == "silent"
    event, root = seen["event"], seen["root"]
    expected_source_text = caption or "(file attached)"

    assert event["source_text"] == expected_source_text
    assert "row_sha256" in event["source_ref"]
    assert event["source_ref"]["text_sha256"] == _text_sha256(expected_source_text)
    stored = private_answer_row(r.root, event["source_ref"])
    assert stored and stored["client_message_id"] == f"quiz_answer:{seen['tid']}:{seen['q2']}"
    snapshot = event["origin_message_snapshot"]
    assert snapshot["projectable"] is False and snapshot["attachments"][0]["name"] == "north-bed.csv"
    assert snapshot["input"] == {"source": "owner_quiz_answer", "source_task_id": seen["tid"],
                                 "content": caption, "quiz_id": seen["q2"],
                                 "answer_accepted_at": stored["quiz"]["answered_at"]}
    if caption:
        assert "placeholder_text" not in snapshot
    else:
        assert snapshot["placeholder_text"] == "(file attached)"

    # Only the selected answer's own file is staged; neither the earlier answer's nor the place's rides along.
    assert len(root["attachments"]) == 1
    [staged] = root["attachments"]
    assert staged["status"] == "staged" and staged["label"] == "north-bed.csv"
    assert pathlib.Path(staged["abs_path"]).read_bytes() == north_payload
    assert "place-decoy.txt" not in json.dumps(root)

    # The selected private answer is first in owner_corpus and task_owner_words, never displaced by Q1.
    first = root["metadata"]["owner_corpus"][0]
    assert (first["source"], first["content"], first["quiz_id"], first["source_task_id"]) == (
        "owner_quiz_answer", caption, seen["q2"], seen["tid"])
    assert first["row_sha256"] == event["source_ref"]["row_sha256"]
    assert first["attachments"][0]["name"] == "north-bed.csv"
    assert root["origin_message_text"] == caption
    assert load_task_result(r.root, root["id"])["origin_message_text"] == caption
    owner_rows = [row for row in task_owner_words(r.root, root["id"], task=root)[0] if row["source"] != REPLY_TARGET]
    assert owner_rows[0]["source"] == "owner_quiz_answer" and owner_rows[0]["text"] == caption
    assert owner_rows[0]["attachments"][0]["name"] == "north-bed.csv"

    assert private_start_refusal(r.root, event) == ""
    for tamper in (
        lambda e: e.update(attachment_uploads=[]),
        lambda e: e.pop("origin_message_snapshot"),
        lambda e: e.update(source_text="different words"),
        lambda e: e["source_ref"].update(row_sha256="0" * 64),
    ):
        changed = copy.deepcopy(event)
        tamper(changed)
        assert private_start_refusal(r.root, changed) == "private_owner_source_invalid"

    # Cold resume and Continue preserve the exact provenance, file, and empty-vs-verbatim caption semantics.
    env = SimpleNamespace(drive_root=r.root, budget_drive_root=r.root)
    resumed = json.loads(json.dumps({key: value for key, value in root.items() if not key.startswith("_")}))
    assert "unavailable" not in str(validate_task_authority_sources(env, resumed)), resumed
    assert resumed["origin_message_text"] == caption

    _retire_promoted(root)
    _queue, _state, pool = _install_queue(r.root, monkeypatch)
    write_task_result(r.root, root["id"], "running", chat_id=1, root_task_id=root["id"], delegation_role="root",
                      origin_message_ref=root["origin_message_ref"], origin_message_text=caption,
                      metadata=root["metadata"],
                      billing_group={"billing_group_id": root["id"], "billing_group_limit_usd": 20.0,
                                     "billing_group_limit_source": "initial_task_admission",
                                     "billing_group_limit_revision": "admission-1"})
    write_task_result(r.root, root["id"], "cancelled", result="interrupted",
                      cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"})
    ack = admit_continuation(root["id"], action_nonce=NONCE)
    assert ack["ok"], ack
    successor = next(row for row in pool.PENDING if row["id"] == ack["successor_task_id"])
    smeta = successor["metadata"]
    assert smeta["presence_binding_relation"] == {"binding_id": binding} and smeta["work_kind"] == "owner"
    assert smeta["origin_message_ref"] == root["origin_message_ref"] and smeta["origin_message_text"] == caption
    assert (smeta["owner_corpus"][0]["source"], smeta["owner_corpus"][0]["content"],
            smeta["owner_corpus"][0]["quiz_id"]) == ("owner_quiz_answer", caption, seen["q2"])
    assert smeta["owner_corpus"][0]["attachments"][0]["name"] == "north-bed.csv"
    if caption:
        assert caption in successor["text"]
    else:
        assert "The owner opened this work with a file and wrote no words." in successor["text"]
        assert "(file attached)" not in smeta["owner_corpus"][0]["content"]


def test_restart_with_retained_approved_private_source_and_earlier_answer_puts_selected_row_first_and_accepts_legacy_source_ref(
        contact_runtime, monkeypatch):
    """After restart with retained held private answers and only an earlier answer in the caller's directives,
    start_task puts the verified selected row first (with and without caption), stages only its own file, and
    recovery accepts a previously retained 4-key source_ref without row_sha256 while still refusing tampering."""
    import asyncio
    import copy

    from ouroboros.agent_startup_checks import validate_task_authority_sources
    from ouroboros.chat_uploads import claim_refs, store_upload
    from ouroboros.gateway import task_decision as td
    from ouroboros.owner_relay import held_owner_messages
    from ouroboros.presence_owner_contact import private_start_refusal
    from ouroboros.tools.control_routing import _start_task

    r, seen = contact_runtime, {}
    binding = r.admission.binding_id
    _p1, earlier_ref = store_upload(b"earlier\n", "earlier.csv", data_dir=r.root)
    _p2, cap_ref = store_upload(b"captioned\n", "selected-cap.csv", data_dir=r.root)
    _p3, file_ref = store_upload(b"fileonly\n", "selected-file.csv", data_dir=r.root)
    claim_refs([earlier_ref, cap_ref, file_ref], r.root)

    def during(ctx, _task, _agent):
        seen_ids = set()
        handles, qids = [], []
        for idx, (req_id, comment, ref) in enumerate((
            ("earlier-q", "Earlier private note.", earlier_ref),
            ("cap-q", "Use the selected CSV.", cap_ref),
            ("file-q", "", file_ref),
        )):
            assert _ask(ctx, question=f"Private question {idx + 1}?", request_id=req_id).startswith("OK:")
            qid, = [q for q in quiz_states(r.root, ctx.task_id) if q not in qids]
            qids.append(qid)
            flush_owner_events(r.root, ctx.pending_events)
            r.pump()
            body = {"decision_id": f"quiz:{ctx.task_id}:{qid}", "request_id": f"ans-{idx}",
                    **({"comment": comment} if comment else {})}
            status, receipt = asyncio.run(td.answer_decision(r.root, body, attachments=[ref]))
            assert status == 200, receipt
            _drain_incoming_messages([], queue.Queue(), r.root, ctx.task_id, None, seen_ids, owner_ctx=ctx)
            new_handle, = [h for h in held_owner_messages(ctx) if h not in handles]
            handles.append(new_handle)
        seen.update(held=copy.deepcopy(dict(held_owner_messages(ctx))),
                    earlier_directive=copy.deepcopy(ctx._owner_directives[0]),
                    asker=ctx.task_id, qids=qids, handles=handles)

    assert _run(r, during).outcome == "silent"
    monkeypatch.setattr("ouroboros.owner_continue.recorded_continuation",
                        lambda _root, asker, task: (asker, task) == (seen["asker"], "restarted-presence"))
    env = SimpleNamespace(drive_root=r.root, budget_drive_root=r.root)

    for handle, qid, expected_caption, expected_file in (
        (seen["handles"][1], seen["qids"][1], "Use the selected CSV.", "selected-cap.csv"),
        (seen["handles"][2], seen["qids"][2], "", "selected-file.csv"),
    ):
        emitted = []
        metadata = {
            "presence_binding_authority": {"binding_id": binding},
            "root_task_id": "restarted-presence",
            "delegation_role": "root",
            "chat_attachment_uploads": [{"upload": "caller-decoy", "name": "caller-decoy.txt"}],
            **continuation_metadata(seen["asker"], {"held_owner_messages": copy.deepcopy(seen["held"])}),
        }
        successor = SimpleNamespace(
            pending_events=[], event_queue=None, current_chat_id=1, drive_root=r.root, project_id="",
            budget_drive_root=str(r.root), task_id="restarted-presence", is_direct_chat=False,
            task_metadata=metadata, task_contract={},
            _owner_directives=[copy.deepcopy(seen["earlier_directive"])],
        )
        with monkeypatch.context() as scoped:
            scoped.setattr("ouroboros.tools.control_routing.send_act",
                           lambda _ctx, evt, **_kw: emitted.append(copy.deepcopy(evt)) or {"status": "queued"})
            out = _start_task(successor, "Inspect selected source", title="Selected source",
                              destination="owner", owner_quote=handle)
            assert out.startswith("Queued to start: separate task"), out
        [evt] = emitted
        assert (evt["owner_corpus"][0]["source"], evt["owner_corpus"][0]["content"],
                evt["owner_corpus"][0]["quiz_id"]) == ("owner_quiz_answer", expected_caption, qid)
        assert evt["owner_corpus"][0]["attachments"][0]["name"] == expected_file
        assert [spec["label"] for spec in evt["attachment_uploads"]] == [expected_file]
        assert private_start_refusal(r.root, evt) == ""

        # Previously retained 4-key source_ref (without row_sha256) still verifies on recovery,
        # while tampering any field or supplying a mismatched row_sha256 is refused.
        legacy = copy.deepcopy(evt)
        legacy["source_ref"].pop("row_sha256")
        assert private_start_refusal(r.root, legacy) == ""
        for tamper in (
            lambda e: e.update(source_text="tampered words"),
            lambda e: e.update(attachment_uploads=[]),
            lambda e: e["source_ref"].update(row_sha256="0" * 64),
        ):
            bad = copy.deepcopy(legacy)
            tamper(bad)
            assert private_start_refusal(r.root, bad) == "private_owner_source_invalid"

        resumed_legacy = {
            "id": f"legacy-{qid}",
            "origin_message_ref": legacy["source_ref"],
            "origin_message_text": expected_caption,
            "metadata": {"origin_message_snapshot": legacy["origin_message_snapshot"]},
        }
        assert "unavailable" not in str(validate_task_authority_sources(env, resumed_legacy)), resumed_legacy
        worker = ToolContext(
            repo_dir=r.root, drive_root=r.root, budget_drive_root=r.root, task_id=f"legacy-{qid}",
            current_chat_id=1, task_metadata={
                "origin_message_ref": legacy["source_ref"],
                "origin_message_text": expected_caption,
                "origin_message_snapshot": legacy["origin_message_snapshot"],
            }, task_contract={}, is_direct_chat=False,
        )
        assert [row["client_message_id"] for row in held_owner_messages(worker).values()] == [
            f"quiz_answer:{seen['asker']}:{qid}"]


def _quiet(task, ctx):
    """The turn's own silent finish: what the place would receive from it."""
    from ouroboros.presence_runner import build_presence_result_event

    frame = build_presence_result_event(task, "Noted for the owner.", ctx, terminal_origin="model_final", silent=True)
    return frame["outcome"], frame["work_ref"], frame["text"]


@pytest.mark.parametrize("turn_room", ["main", "another-project"])
def test_a_private_start_naming_a_repository_starts_the_owners_work_in_its_project(
        contact_runtime, monkeypatch, tmp_path_factory, turn_room):
    """The reported refusal: the owner's work starts. Its Project and folder come from the repository, also when the
    asking turn sits in another Project; the answer's own words and file open it; nothing of the place rides along."""
    import pathlib
    from copy import deepcopy

    from ouroboros.chat_uploads import claim_refs, store_upload
    from ouroboros.conversation_lease import root_conversation_key
    from ouroboros.dialogue_provenance import presence_caller_binding
    from ouroboros.projects_registry import create_project, get_project, project_chat_for_task
    from ouroboros.task_results import load_task_result
    from ouroboros.tools.control_routing import _inherited_project_scope
    from tests.test_presence_project_activity import _move

    r, seen = contact_runtime, {}
    payload, caption = b"bed,seeds\nnorth,9\n", "Use the attached counts; read the repository only."
    _path, ref = store_upload(payload, "seed-counts.csv", data_dir=r.root)
    claim_refs([ref], r.root)
    clones = _cloning(monkeypatch, tmp_path_factory.mktemp("clones"))
    placed = create_project(r.root, "place-room", name="Place room")

    def during(ctx, task, _agent):
        handle = _answered(r, ctx, comment=caption, files=[ref])
        host, emitted = _admitting(r, monkeypatch, ctx)
        _source_lane(r, monkeypatch, ctx, host)
        if turn_room == "another-project":
            _move(r.root, ctx.task_id, placed["id"])
            assert _inherited_project_scope(ctx) == placed["id"]
        task["metadata"]["chat_attachment_uploads"] = [{"upload": "the-place-sent-this", "name": "place-decoy.txt"}]
        before = deepcopy(task["metadata"])
        out = ctx._consumer_tools.execute("start_task", _private(handle, source=SOURCE))
        assert out.startswith("Queued to start: separate task") and "owner's private work" in out, out
        assert "seed-counts.csv (pending with its admission)" in out and "place-decoy.txt" not in out
        assert task["metadata"] == before and not hasattr(ctx, "_swarm_handoff_attempt")
        assert len(host.PENDING) == 1  # one call, one root
        seen.update(event=emitted[0], root=host.PENDING[0], tid=ctx.task_id, quiet=_quiet(task, ctx))

    assert _run(r, during).outcome == "silent"
    event, root, tid = seen["event"], seen["root"], seen["tid"]
    [qid] = quiz_states(r.root, tid)
    project = get_project(r.root, PROJECT)
    folder = project["working_dir"]

    # One clone, into the folder of the Project the URL names; the turn's own room is left as it was.
    assert clones == [(SOURCE, PROJECT)] and (pathlib.Path(folder) / "README.md").is_file()
    assert (project["provenance"], project["clone_url"]) == ("cloned", SOURCE)
    assert not get_project(r.root, placed["id"]).get("working_dir")

    # The owner's ordinary work in that Project, its folder an explicit resource.
    assert root["project_id"] == PROJECT != placed["id"]
    assert root["chat_id"] == project["chat_id"] == project_chat_for_task(r.root, root["id"])
    assert root["workspace_root"] == folder
    assert root["metadata"]["resource_intent"] == {"kind": "explicit_resource", "root": folder}
    assert not (SPEAKER_KEYS | FOCUS_KEYS) & set(root["metadata"]), sorted(root["metadata"])

    # The owner's answer opens it: its exact Main row, its words and its own file, never the place's.
    assert root["origin_message_ref"] == event["source_ref"]
    assert root["origin_message_ref"]["client_message_id"] == f"quiz_answer:{tid}:{qid}"
    assert root["origin_message_text"] == caption and r.event.text not in json.dumps(root)
    first = root["metadata"]["owner_corpus"][0]
    assert (first["source"], first["content"], first["quiz_id"], first["source_task_id"]) == (
        "owner_quiz_answer", caption, qid, tid)
    assert first["row_sha256"] == event["source_ref"]["row_sha256"]
    assert first["attachments"][0]["name"] == "seed-counts.csv"
    [staged] = root["attachments"]
    assert (staged["status"], staged["label"]) == ("staged", "seed-counts.csv")
    assert pathlib.Path(staged["abs_path"]).read_bytes() == payload and "place-decoy.txt" not in json.dumps(root)

    # Durably admitted with its reservation released; no conversation of the place reads it, and the turn said nothing.
    stored = load_task_result(r.root, root["id"])
    assert stored["status"] == "scheduled" and stored["promotion_admission"]["status"] == "scheduled"
    assert (stored["project_id"], stored["workspace_root"]) == (PROJECT, folder)
    assert stored["promotion_admission"]["source_note"].startswith(f"cloned {SOURCE} -> ")
    assert root["id"] not in task_queue.ADMISSION_RESERVATIONS
    assert root_conversation_key(root) == "" and presence_caller_binding(_worker_ctx(r, root)) is None
    assert seen["quiet"] == ("silent", "", "") and _published(r, tid) == ("silent", "", "")


@pytest.mark.parametrize("named", ["project", "local-folder"])
def test_a_private_start_brings_its_source_to_the_project_it_names_or_attaches_a_local_folder(
        contact_runtime, monkeypatch, tmp_path_factory, named):
    """The clone fills the folder of a Project the owner named; a local folder is attached as it is, with no clone,
    through the real attach and workspace checks (outside the data drive and the system repository)."""
    from ouroboros.projects_registry import create_project, get_project

    r, seen = contact_runtime, {}
    clones = _cloning(monkeypatch, tmp_path_factory.mktemp("clones"))
    chosen = create_project(r.root, "owner-research", name="Owner research")
    local = tmp_path_factory.mktemp("north-bed")
    (local / "notes.txt").write_text("north bed\n", encoding="utf-8")
    args = {"project_id": chosen["id"], "source": SOURCE} if named == "project" else {"source": str(local)}

    def during(ctx, _task, _agent):
        handle = _answered(r, ctx)
        host, _emitted = _admitting(r, monkeypatch, ctx)
        _source_lane(r, monkeypatch, ctx, host)
        out = ctx._consumer_tools.execute("start_task", _private(handle, **args))
        assert out.startswith("Queued to start: separate task") and "owner's private work" in out, out
        assert len(host.PENDING) == 1 and not hasattr(ctx, "_swarm_handoff_attempt")
        seen.update(root=host.PENDING[0])

    assert _run(r, during).outcome == "silent"
    root = seen["root"]
    if named == "project":
        project = get_project(r.root, chosen["id"])
        assert clones == [(SOURCE, chosen["id"])] and (project["provenance"], project["clone_url"]) == ("cloned", SOURCE)
        assert get_project(r.root, PROJECT) is None  # the named Project, not the one the URL would derive
    else:
        project = get_project(r.root, local.name)
        assert clones == [] and project["working_dir"] == str(local.resolve()) and project["provenance"] == "attached"
    folder = project["working_dir"]
    assert (root["project_id"], root["chat_id"], root["workspace_root"]) == (project["id"], project["chat_id"], folder)
    assert root["metadata"]["resource_intent"] == {"kind": "explicit_resource", "root": folder}
    assert root["metadata"]["work_kind"] == "owner" and root["origin_message_text"] == WORDS


@pytest.mark.parametrize("kind", ["clone-fails", "folder-in-the-data-drive"])
def test_a_source_that_cannot_be_prepared_starts_nothing_and_keeps_its_cause(
        contact_runtime, monkeypatch, tmp_path_factory, kind):
    """Preparation fails: the durable record keeps the refusal with its cause (its letter says it), and nothing
    starts, stays reserved, registers a Project or reaches the place."""
    from ouroboros.projects_registry import list_projects
    from ouroboros.task_results import load_task_result

    r, seen = contact_runtime, {}
    clones = _cloning(monkeypatch, tmp_path_factory.mktemp("clones"), failure=("clone_failed", "fatal: repository not found"))
    inside = r.root / "owner-files"
    inside.mkdir()
    source, detail = {
        "clone-fails": (SOURCE, "clone_failed: fatal: repository not found"),
        "folder-in-the-data-drive": (str(inside), "attach: path must not overlap the Ouroboros data drive"),
    }[kind]

    def during(ctx, task, _agent):
        handle = _answered(r, ctx)
        host, emitted = _admitting(r, monkeypatch, ctx)
        _source_lane(r, monkeypatch, ctx, host)
        projects = [project["id"] for project in list_projects(r.root)]
        out = ctx._consumer_tools.execute("start_task", _private(handle, source=source))
        [event] = emitted
        tid = event["task_id"]
        assert out.startswith(f"Queued to start: separate task {tid} ") and "nothing it does reaches this conversation" in out, out
        [letter] = [row["letter"] for row in obligations.members(r.root, obligations.SENT_NOTES).values()]
        assert f"did not start: the project folder could not be attached: {detail}. Its whole assignment" in letter, letter
        assert not host.PENDING and not hasattr(ctx, "_swarm_handoff_attempt")
        assert tid not in task_queue.ADMISSION_RESERVATIONS
        assert [project["id"] for project in list_projects(r.root)] == projects
        assert clones == ([(SOURCE, PROJECT)] if kind == "clone-fails" else [])
        admission = load_task_result(r.root, tid)["promotion_admission"]
        assert (admission["status"], admission["reason"], admission["detail"]) == ("rejected", "project_source_error", detail)
        assert admission["routing_token"] == event["routing_token"]
        seen.update(tid=ctx.task_id, quiet=_quiet(task, ctx))

    assert _run(r, during).outcome == "silent"
    assert seen["quiet"] == ("silent", "", "") and _published(r, seen["tid"]) == ("silent", "", "")


@pytest.mark.parametrize("late", ["clone-fails", "answer-unreadable"])
def test_a_late_refusal_reaches_the_turn_that_asked_as_one_letter(
        contact_runtime, monkeypatch, tmp_path_factory, late):
    """The start is only queued before its second pass (a long clone, a busy supervisor) and the turn keeps the act.
    Then the clone proves to have failed, or that pass cannot read the owner's answer (a busy store). The turn that
    asked reads the refusal as one system letter at its next boundary; the work never starts and nothing reaches the
    place. A Project the preparation registered stays, an existing residual of any refused second pass."""
    from ouroboros.projects_registry import get_project
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.routing_wait import append_routing_receipts
    from ouroboros.store import StoreBusy
    from ouroboros.task_results import load_task_result
    from supervisor.events import _handle_promote_chat_to_task

    r, seen, failed = contact_runtime, {}, late == "clone-fails"
    reason = "project_source_error" if failed else "private_owner_source_unavailable"
    clones = _cloning(monkeypatch, tmp_path_factory.mktemp("clones"),
                      failure=("clone_failed", "fatal: repository not found") if failed else ())

    def registered():
        return bool((get_project(r.root, PROJECT) or {}).get("working_dir"))

    def during(ctx, task, _agent):
        from ouroboros import project_dialogue

        handle = _answered(r, ctx)
        host, emitted = _admitting(r, monkeypatch, ctx)
        prepared = _source_lane(r, monkeypatch, ctx, host, busy=True)
        out = ctx._consumer_tools.execute("start_task", _private(handle, source=SOURCE))
        [event] = emitted
        tid, token = event["task_id"], event["routing_token"]
        assert out.startswith(f"Queued to start: separate task {tid} "), out
        assert ctx.unconfirmed_routing_acts == [{"action": "promote_chat_to_task", "client_message_id": event["client_message_id"],
                                                 "routing_token": token, "target": tid, "target_label": PRIVATE_START["title"], "letter": True}]
        host.RUNNING = {ctx.task_id: {"task": {"id": ctx.task_id, "root_task_id": ctx.task_id, "chat_id": 1}, "attempt": 1}}
        # Prepared and waiting: only a finished clone registers its Project, the start is still reserved, nothing started.
        continuation = prepared(tid)
        assert clones == [(SOURCE, PROJECT)]
        assert registered() is not failed and tid in task_queue.ADMISSION_RESERVATIONS and not host.PENDING
        boundary = SimpleNamespace(tools=SimpleNamespace(_ctx=ctx), messages=[], drive_root=r.root)
        assert append_routing_receipts(boundary) is False and not boundary.messages  # no outcome recorded yet

        resolve, busy = project_dialogue.resolve_owner_message_source, []

        def busy_once(*args, **kwargs):
            if not busy:
                busy.append(args)
                raise StoreBusy("record busy", reason="contention")
            return resolve(*args, **kwargs)

        with monkeypatch.context() as scoped:
            if not failed:
                scoped.setattr(project_dialogue, "resolve_owner_message_source", busy_once)
            outcome = _handle_promote_chat_to_task(continuation, host)
        assert (outcome["status"], outcome.get("reason")) == ("needs_manual_target", reason), outcome
        assert len(busy) == (0 if failed else 1)
        assert append_routing_receipts(boundary) is False and not boundary.messages  # its letter tells it, never the row
        [letter] = [row for row in drain_owner_entries(r.root, ctx.task_id) if row.get("work_attention")]
        cause = "the project folder could not be attached: clone_failed: fatal" if failed else "its owner answer could not be read"
        assert letter["provenance"] == "system" and letter["text"].startswith(
            f'Task {tid} "{PRIVATE_START["title"]}", sent by "chat" ({ctx.task_id}), did not start: {cause}'), letter  # its coined name
        assert not host.PENDING and tid not in task_queue.ADMISSION_RESERVATIONS
        assert not hasattr(ctx, "_swarm_handoff_attempt")
        admission = load_task_result(r.root, tid)["promotion_admission"]
        assert (admission["status"], admission["reason"]) == ("rejected", reason)
        assert registered() is not failed
        seen.update(tid=ctx.task_id, quiet=_quiet(task, ctx))

    assert _run(r, during).outcome == "silent"
    assert seen["quiet"] == ("silent", "", "") and _published(r, seen["tid"]) == ("silent", "", "")


def test_a_clone_that_outlasts_the_asking_turn_still_starts_the_owners_work(contact_runtime, monkeypatch, tmp_path_factory):
    """A Presence turn is short, a clone may not be: the tool says the start is queued, naming the Project its source
    will be admitted to, and the turn ends before the second pass, the one preparation's one continuation. That pass reads the answer from its Main row, not from the turn, and the same owner work
    starts under the same task id; the place hears nothing of it."""
    from ouroboros.projects_registry import get_project
    from ouroboros.task_results import load_task_result
    from supervisor import events_project_routing as routing
    from supervisor.events import _handle_promote_chat_to_task

    r, seen, started = contact_runtime, {}, []
    clones = _cloning(monkeypatch, tmp_path_factory.mktemp("clones"))
    prepare = routing._prepare_promote_source_off_loop
    monkeypatch.setattr(routing, "_prepare_promote_source_off_loop",
                        lambda evt, host: (started.append(evt["task_id"]), prepare(evt, host))[1])

    def during(ctx, task, _agent):
        handle = _answered(r, ctx)
        host, emitted = _admitting(r, monkeypatch, ctx)
        prepared = _source_lane(r, monkeypatch, ctx, host, busy=True)
        out = ctx._consumer_tools.execute("start_task", _private(handle, source=SOURCE))
        assert out.startswith(f"Queued to start: separate task {emitted[0]['task_id']} ") and not host.PENDING, out
        assert f"for project '{PROJECT}'; its whole assignment is saved" in out and "the main chat" not in out, out
        seen.update(event=emitted[0], host=host, prepared=prepared, tid=ctx.task_id, quiet=_quiet(task, ctx))

    assert _run(r, during).outcome == "silent" and not seen["host"].PENDING
    event = seen["event"]
    continuation = seen["prepared"](event["task_id"])
    assert (continuation["task_id"], continuation["project_id"], started) == (event["task_id"], PROJECT, [event["task_id"]])
    outcome = _handle_promote_chat_to_task(continuation, seen["host"])
    assert (outcome["status"], outcome["task_id"]) == ("scheduled", event["task_id"]), outcome  # not prepared again
    [root] = seen["host"].PENDING
    assert root["id"] == event["task_id"] and clones == [(SOURCE, PROJECT)] and started == [event["task_id"]]
    admission = load_task_result(r.root, event["task_id"])["promotion_admission"]
    assert (admission["status"], admission["routing_token"]) == ("scheduled", event["routing_token"])
    folder = get_project(r.root, PROJECT)["working_dir"]
    assert (root["project_id"], root["workspace_root"]) == (PROJECT, folder)
    assert root["metadata"]["resource_intent"] == {"kind": "explicit_resource", "root": folder}
    assert root["metadata"]["work_kind"] == "owner" and root["id"] not in task_queue.ADMISSION_RESERVATIONS
    assert (root["origin_message_ref"], root["origin_message_text"]) == (event["source_ref"], WORDS)
    assert seen["quiet"] == ("silent", "", "") and _published(r, seen["tid"]) == ("silent", "", "")


def test_a_project_with_its_folder_refuses_the_same_repository_and_takes_the_next_start_by_its_id(
        contact_runtime, monkeypatch, tmp_path_factory):
    """One answer, three starts. The first clones and starts; the same repository again names a Project that already
    has its folder, an honest conflict with no second clone; a start by that Project's id without source starts in
    the same folder. One queued root per started call, and two from one answer."""
    from ouroboros.projects_registry import get_project
    from ouroboros.task_results import load_task_result

    r, seen = contact_runtime, {}
    clones = _cloning(monkeypatch, tmp_path_factory.mktemp("clones"))

    def during(ctx, _task, _agent):
        handle = _answered(r, ctx)
        host, emitted = _admitting(r, monkeypatch, ctx)
        _source_lane(r, monkeypatch, ctx, host)
        first = ctx._consumer_tools.execute("start_task", _private(handle, source=SOURCE))
        assert first.startswith("Queued to start: separate task") and len(host.PENDING) == 1, first
        folder = get_project(r.root, PROJECT)["working_dir"]
        again = ctx._consumer_tools.execute("start_task", _private(handle, source=SOURCE))
        assert again.startswith(f"Queued to start: separate task {emitted[1]['task_id']} "), again
        refused = load_task_result(r.root, emitted[1]["task_id"])["promotion_admission"]
        assert (refused["reason"], refused["detail"]) == ("project_source_error", (
            f"conflict: project {PROJECT!r} already has folder {folder}; use another project id or omit source")), refused
        assert clones == [(SOURCE, PROJECT)] and len(host.PENDING) == 1
        assert emitted[1]["task_id"] not in task_queue.ADMISSION_RESERVATIONS
        by_id = ctx._consumer_tools.execute("start_task", _private(handle, project_id=PROJECT))
        assert by_id.startswith("Queued to start: separate task") and len(host.PENDING) == 2, by_id
        assert clones == [(SOURCE, PROJECT)] and not hasattr(ctx, "_swarm_handoff_attempt")
        seen.update(roots=list(host.PENDING), folder=folder)

    assert _run(r, during).outcome == "silent"
    cloned, reused = seen["roots"]
    assert cloned["project_id"] == reused["project_id"] == PROJECT
    assert cloned["workspace_root"] == reused["workspace_root"] == seen["folder"]
    assert cloned["metadata"]["resource_intent"] == {"kind": "explicit_resource", "root": seen["folder"]}
    assert reused["metadata"]["resource_intent"] == {"kind": "room_default", "project_id": PROJECT}
    assert cloned["origin_message_ref"] == reused["origin_message_ref"] and cloned["id"] != reused["id"]


def test_a_model_named_with_a_source_meets_my_humans_choice_for_its_project_before_any_preparation(
        contact_runtime, monkeypatch, tmp_path_factory):
    """#4801 with #4780: a Cyber Pro turn names a model without cited words for a source whose Project exists. My
    human's choice for that Project judges it, not the Main chat's: another model refuses in the tool's own answer
    before any event, clone or change of the Project; the Project's own model then starts the owner's work there
    through both of admission's reads of the answer, on that model, and not in the room the asking turn sits in."""
    from ouroboros.composer_cognition import update_project_model_choice
    from ouroboros.gateway.projects import _owner_task_origin
    from ouroboros.presence_owner_contact import private_start_refusal
    from ouroboros.project_placement import move_task_to_project, placement_basis
    from ouroboros.projects_registry import create_project, get_project
    from ouroboros.route_choice import BINDING_REFUSAL
    from ouroboros.tools.control_models import cyber_pro
    from ouroboros.tools.control_routing import _inherited_project_scope

    r, seen, reads = contact_runtime, {}, []
    chosen = {"kind": "model", "model": "vendor/ledger-room", "use_local": False}
    for key, value in (("OUROBOROS_CONSCIOUSNESS_AUTONOMY", "full"), ("OUROBOROS_RUNTIME_MODE", "cyber_pro")):
        monkeypatch.setenv(key, value)  # a Full turn is not capped to Light, and in Cyber Pro it may name a model
    clones = _cloning(monkeypatch, tmp_path_factory.mktemp("clones"))
    create_project(r.root, PROJECT)
    update_project_model_choice(r.root, PROJECT, chosen)
    placed, room = create_project(r.root, "place-room", name="Place room"), get_project(r.root, PROJECT)

    def reading(root, evt):  # admission's own read of the answer, on each pass
        reads.append((evt.get("task_id"), bool(evt.get("_source_prepared")), private_start_refusal(root, evt)))
        return reads[-1][2]

    monkeypatch.setattr("ouroboros.presence_owner_contact.private_start_refusal", reading)

    def during(ctx, _task, _agent):
        handle = _answered(r, ctx)
        host, emitted = _admitting(r, monkeypatch, ctx)
        _source_lane(r, monkeypatch, ctx, host)
        move_task_to_project(r.root, ctx.task_id, placed["id"], name=placed["id"], initiated_by="owner",
                             origin=_owner_task_origin(r.root, ctx.task_id), running=workers.RUNNING,
                             pending=workers.PENDING, basis=placement_basis(r.root, ctx.task_id, placed["id"]))
        assert cyber_pro(ctx) and _inherited_project_scope(ctx) == placed["id"]
        start = _private(handle, source=SOURCE, model_as_typed=True)
        other = ctx._consumer_tools.execute("start_task", {**start, "model": "vendor/other"})
        assert BINDING_REFUSAL.format(where="this room") in other and "Main chat" not in other, other
        assert not (emitted or reads or clones or host.PENDING) and get_project(r.root, PROJECT) == room
        out = ctx._consumer_tools.execute("start_task", {**start, "model": chosen["model"]})
        assert out.startswith("Queued to start: separate task") and "owner's private work" in out, out
        seen.update(event=emitted[0], roots=list(host.PENDING))

    assert _run(r, during).outcome == "silent"
    [root], tid, project = seen["roots"], seen["event"]["task_id"], get_project(r.root, PROJECT)
    assert reads == [(tid, False, ""), (tid, True, "")] and clones == [(SOURCE, PROJECT)]
    assert (root["id"], root["project_id"], root["workspace_root"]) == (tid, PROJECT, project["working_dir"])
    assert root["metadata"]["lead"] == {"source": "room", "model": chosen["model"], "use_local": False}
    assert project["model_choice"] == chosen and "model_choice_copied" not in project
    assert not get_project(r.root, placed["id"]).get("working_dir")


def test_a_project_its_source_registers_starts_on_the_model_new_rooms_get_and_keeps_it_when_main_changes(
        contact_runtime, monkeypatch, tmp_path_factory):
    """#4801 with #4780: a start naming no model leaves the Project its source registers the model new rooms get,
    from the settings read before the clone, so Main changed while the clone runs does not reach it. The owner's work
    starts on it, a model the room began with and never my human's choice there; a later Main leaves it too."""
    from ouroboros import config
    from ouroboros.composer_cognition import new_room_choice
    from ouroboros.projects_registry import get_project

    r, seen = contact_runtime, {}
    settings = r.root / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", settings)

    def main(model):  # Main's model, as Settings saves it
        settings.write_text(json.dumps({"OUROBOROS_MODEL": model}), encoding="utf-8")

    main("vendor/main-before")
    clones = _cloning(monkeypatch, tmp_path_factory.mktemp("clones"), meanwhile=lambda: main("vendor/main-during"))

    def during(ctx, _task, _agent):
        handle = _answered(r, ctx)
        host, emitted = _admitting(r, monkeypatch, ctx)
        _source_lane(r, monkeypatch, ctx, host)
        out = ctx._consumer_tools.execute("start_task", _private(handle, source=SOURCE))
        assert out.startswith("Queued to start: separate task") and "owner's private work" in out, out
        assert "room_choice" not in (emitted[0].get("metadata") or {})  # nothing named for the room
        seen.update(event=emitted[0], roots=list(host.PENDING))

    assert _run(r, during).outcome == "silent"
    [root], first = seen["roots"], {"kind": "model", "model": "vendor/main-before", "use_local": False}
    assert clones == [(SOURCE, PROJECT)] and (root["id"], root["project_id"]) == (seen["event"]["task_id"], PROJECT)
    assert root["metadata"]["lead"] == {"source": "room", "model": first["model"], "use_local": False, "copied": True}
    main("vendor/main-after")
    assert new_room_choice()["model_choice"]["model"] == "vendor/main-after"  # a room made now starts there
    project = get_project(r.root, PROJECT)
    assert (project["model_choice"], project["model_choice_copied"]) == (first, True)
