"""A work Reply's observed recipient survives legitimate host succession."""
import copy
import queue
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_store, owner_held_state, task_store
from ouroboros.install_identity import initialize_install
from ouroboros.loop_round_limits import _drain_incoming_messages
from ouroboros.owner_relay import held_owner_messages, owner_row_address, owner_row_source
from ouroboros.projects_registry import create_project
from ouroboros.store import StoreBusy
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.tools.tool_context import ToolContext
from ouroboros.work_reply import route_work_reply
from supervisor.continuation_admission import admit_continuation
from tests._budget_pause_exact_helpers import _install_queue
from tests._owner_continue_helpers import _running_predecessor


def _context(root, task_id, metadata=None):
    return ToolContext(repo_dir=root, drive_root=root, task_id=task_id, current_chat_id=1,
                       task_metadata={"delegation_role": "root", **(metadata or {})}, task_contract={"objective": "Garden notes"})


@pytest.fixture
def delivered_reply(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    initialize_install()
    _, _, workers = _install_queue(tmp_path, monkeypatch)
    task_id = "pred-1"
    _running_predecessor(tmp_path, task_id, chat_id=1)
    ctx = _context(tmp_path, task_id)
    project = create_project(tmp_path, "garden", name="Garden")
    task = {"id": task_id, "chat_id": 1, "root_task_id": task_id, "delegation_role": "root"}
    reply = {"address": f"task:{task_id}", "work_task_id": task_id}
    row = {"chat_id": project["chat_id"], "direction": "in", "source": "web", "ts": "2026-12-01T10:00:00+00:00",
           "text": "Keep the garden notes in the notebook.", "client_message_id": "garden-reply", "reply_to": reply}
    dialogue_store.append(tmp_path, "chat", row)
    server = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, PENDING=[task])
    accepted = route_work_reply(server, reply, owner_row_source(row)[0], row)
    assert (accepted.outcome, accepted.target, accepted.room) == ("delivered", task_id, 1)
    address = owner_row_address(row)
    assert address not in held_owner_messages(ctx)  # queued mail has not been included in the input
    messages = []
    _drain_incoming_messages(messages, queue.Queue(), tmp_path, task_id, None, set(), owner_ctx=ctx)
    assert any(row["text"] in message.get("content", "") for message in messages if isinstance(message.get("content"), str))
    assert _receipt(held_owner_messages(ctx), address) == {"holder": task_id, "destination": ["1", ""]}
    return workers, task_id, ctx, address


def _receipt(held, address):
    return held[address]["carried"][owner_held_state.REPLY_RECEIPT]


def test_same_id_restore_keeps_the_recorded_reply_recipient(tmp_path, delivered_reply):
    _, task_id, ctx, address = delivered_reply
    parked = owner_held_state.capture_held_rows(ctx)
    unchanged = copy.deepcopy(parked)
    returned = _context(tmp_path, task_id)
    owner_held_state.restore_held_rows(returned, {"task_id": task_id, **parked})
    assert _receipt(held_owner_messages(returned), address) == {"holder": task_id, "destination": ["1", ""]}
    assert parked == unchanged


def test_two_continues_keep_the_same_first_reply_recipient(tmp_path, delivered_reply):
    workers, first, ctx, address = delivered_reply
    frozen = copy.deepcopy(held_owner_messages(ctx))
    write_task_result(tmp_path, first, "failed", reason_code="interrupted_retry_lost", result="interrupted",
                      held_owner_messages=frozen)
    predecessor = first
    for nonce in ("garden-continue-first", "garden-continue-second"):
        accepted = admit_continuation(predecessor, action_nonce=nonce)
        assert accepted["ok"], accepted
        task = workers.PENDING.pop()
        assert task["id"] == accepted["successor_task_id"]
        returned = _context(tmp_path, task["id"], task["metadata"])
        held = held_owner_messages(returned)
        assert _receipt(held, address) == {"holder": task["id"], "first_holder": first, "destination": ["1", ""]}
        write_task_result(tmp_path, task["id"], "running", chat_id=1, metadata=task["metadata"], held_owner_messages=held)
        write_task_result(tmp_path, task["id"], "failed", reason_code="interrupted_retry_lost", result="interrupted")
        predecessor = task["id"]
    assert load_task_result(tmp_path, first)["held_owner_messages"] == frozen


@pytest.mark.parametrize("carrier", ["record", "working_checkpoint"])
def test_reciprocal_retry_keeps_the_recorded_reply_recipient(tmp_path, delivered_reply, carrier):
    _, predecessor, previous, address = delivered_reply
    retry = "garden-retry"
    state = {"task_id": predecessor, "_working_handoff": {"source_task_id": predecessor},
             **owner_held_state.capture_held_rows(previous)}
    before = copy.deepcopy(state)
    recorded = state["held_owner_messages"] if carrier == "record" else {}
    write_task_result(tmp_path, predecessor, "failed", reason_code="idle_timeout", superseded_by=retry, retry_task_id=retry,
                      held_owner_messages=recorded)
    write_task_result(tmp_path, retry, "running", chat_id=1, root_task_id=predecessor, delegation_role="root",
                      supersedes_task_id=predecessor, original_task_id=predecessor, timeout_retry_from=predecessor)
    returned = _context(tmp_path, retry)
    if carrier == "working_checkpoint":
        owner_held_state.restore_held_rows(returned, state)
    observed = {"holder": retry, "first_holder": predecessor, "destination": ["1", ""]}
    assert _receipt(held_owner_messages(returned, defer_persist=True), address) == observed
    owner_held_state.flush_held_state(returned)
    assert _receipt(load_task_result(tmp_path, retry)["held_owner_messages"], address) == observed
    assert state == before


@pytest.mark.parametrize("carrier", ["record", "working_checkpoint", "saved_again", "seed", "absent"])
def test_retry_rechecks_reply_recipient_without_losing_own_rows(tmp_path, delivered_reply, monkeypatch, carrier):
    _, predecessor, previous, address = delivered_reply
    retry = "garden-retry"
    state = {"task_id": predecessor, "_working_handoff": {"source_task_id": predecessor},
             **owner_held_state.capture_held_rows(previous)}
    own = {"chat_id": 1, "direction": "in", "source": "web", "ts": "2026-12-01T10:01:00+00:00",
           "text": "Use the blue pencil.", "client_message_id": "pencil-note"}
    own_address = owner_row_address(own)
    write_task_result(tmp_path, predecessor, "failed", reason_code="idle_timeout", superseded_by=retry, retry_task_id=retry,
                      held_owner_messages=state["held_owner_messages"] if carrier == "record" else {})
    write_task_result(tmp_path, retry, "running", chat_id=1, root_task_id=predecessor, delegation_role="root",
                      supersedes_task_id=predecessor, original_task_id=predecessor, timeout_retry_from=predecessor,
                      held_owner_messages={own_address: own})

    original_read = task_store.read_document
    busy, prior_reads = True, 0

    def read(root, task_id, **kwargs):
        nonlocal prior_reads
        if task_id == predecessor:
            prior_reads += 1
            if busy:
                raise StoreBusy("temporary read contention", reason="contention")
            if carrier == "absent":
                return None
        return original_read(root, task_id, **kwargs)

    monkeypatch.setattr(task_store, "read_document", read)
    returned = _context(tmp_path, retry)
    if carrier == "record":
        held = held_owner_messages(returned, defer_persist=True)
    else:
        owner_held_state.restore_held_rows(returned, state)
        if carrier == "saved_again":
            saved = {"task_id": retry, **owner_held_state.capture_held_rows(returned)}
            returned = _context(tmp_path, retry)
            owner_held_state.restore_held_rows(returned, saved)
        held = returned._held_owner_messages
        assert held[address]["text"] == state["held_owner_messages"][address]["text"]
        assert _receipt(held, address)["holder"] == predecessor
    assert held[own_address] == own
    assert "held_reply_recovery" in owner_held_state.capture_held_rows(returned)
    assert prior_reads == (2 if carrier == "saved_again" else 1)

    later_at = "2026-12-01T10:02:00+00:00"
    if carrier != "record":
        # The same Reply may have acquired a later host fact while the predecessor was unreadable.
        held[address]["carried"]["at"] = later_at
    if carrier == "seed":
        # An owed read for the independent open-return seed may settle receipt recovery first.
        returned._held_state_seed = set()
        returned._open_relays = {}

    busy = False
    if carrier == "seed":
        assert owner_held_state.settle_seed(returned)
    held = held_owner_messages(returned, defer_persist=True)
    assert held[own_address] == own
    assert "held_reply_recovery" not in owner_held_state.capture_held_rows(returned)
    if carrier != "record":
        assert held[address]["carried"]["at"] == later_at
    if carrier == "absent":
        assert _receipt(held, address)["holder"] == predecessor  # no verified receipt for this retry
    else:
        assert _receipt(held, address) == {"holder": retry, "first_holder": predecessor, "destination": ["1", ""]}
        owner_held_state.flush_held_state(returned)
        assert _receipt(load_task_result(tmp_path, retry)["held_owner_messages"], address) == _receipt(held, address)
    settled_reads = prior_reads
    held_owner_messages(returned, defer_persist=True)
    assert prior_reads == settled_reads
