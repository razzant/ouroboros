"""Peer writes reach inline Presence through the existing context-only mailbox."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ouroboros.loop_messages import _initialize_owner_directives, owner_authority_kinds
from ouroboros.loop_round_limits import _drain_incoming_messages
from ouroboros.owner_mailbox import drain_owner_entries, mail_read_state
from ouroboros.peer_roster import independent_message_target, independent_roots
from ouroboros.presence_runner import PresenceTurnGate, run_presence_turn
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.tools.core import _forward_to_worker
from ouroboros.tools.registry import ToolContext
from tests.test_presence_runner import _admission, _event, _terminal



def _inline(root, task_id="inline-turn", **changes):
    fields = {"source": "presence", "_is_direct_chat": True,
              "metadata": {"presence": {"binding_id": "1" * 32}, "presence_event_identity": "event-identity"}}
    fields.update(changes)
    write_task_result(root, task_id, "running", **fields)
    return task_id


def _ctx(root, *, source_drive=None, task_id="peer-root"):
    return ToolContext(repo_dir=root, drive_root=source_drive or root, budget_drive_root=root,
                       task_id=task_id, task_metadata={})


_PEER_PROCESS = r'''
import json, os, sys
from pathlib import Path
root, repo, tid, sender = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
os.environ['OUROBOROS_IN_WORKER'] = '1'
from supervisor import queue, state
queue.DRIVE_ROOT = root
state.init(root)
from ouroboros.task_status import load_effective_task_result, wait_for_effective_tasks
from ouroboros.tools.core import _forward_to_worker
from ouroboros.tools.control_task_results import _get_task_result, _compact_child_projection
from ouroboros.tools.recent_tasks import _handle_recent_tasks
from ouroboros.tools.registry import ToolContext
ctx = ToolContext(repo_dir=repo, drive_root=sender, budget_drive_root=root,
                  task_id='peer-root', task_metadata={})
effective = load_effective_task_result(root, tid)
print(json.dumps({'forward': _forward_to_worker(ctx, tid, 'A peer found the missing context.'),
                  'get': _get_task_result(ctx, tid),
                  'recent': json.loads(_handle_recent_tasks(ctx)),
                  'wait': wait_for_effective_tasks(root, [tid], timeout_sec=0),
                  'compact': _compact_child_projection(tid, effective, None)}))
'''


def test_cross_process_peer_reaches_real_presence_drain_without_owner_authority(tmp_path, monkeypatch):
    """A real producer is live while a fresh interpreter writes/reads its result."""
    repo, data, sender = (tmp_path / name for name in ("repo", "data", "sender-private"))
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))  # Parent and child share one install.
    for path in (repo, data, sender):
        path.mkdir()
    seen = {}

    class Agent:
        def handle_task(self, task):
            from ouroboros.agent import OuroborosAgent

            tid = task["id"]
            native = object.__new__(OuroborosAgent)
            native.env = SimpleNamespace(drive_root=data)
            native._persist_running_record(task)
            assert load_task_result(data, tid)["source"] == "presence"
            env = {**os.environ, "OUROBOROS_DATA_DIR": str(data), "OUROBOROS_APP_ROOT": str(tmp_path),
                   "OUROBOROS_REPO_DIR": str(repo), "PYTHONDONTWRITEBYTECODE": "1"}
            child = subprocess.run([sys.executable, "-c", _PEER_PROCESS, str(data), str(repo), tid, str(sender)],
                                   env=env, text=True, capture_output=True, timeout=45)
            assert child.returncode == 0, child.stdout + child.stderr
            seen.update(json.loads(child.stdout))
            assert "written to its mailbox" in seen["forward"]
            assert "unknown" in seen["forward"] and "not that its model read it" in seen["forward"]
            pending = drain_owner_entries(data, tid)
            assert len(pending) == 1
            entry = pending[0]
            assert entry["provenance"] == "independent_task"
            assert entry["source_task_id"] == "peer-root"
            assert owner_authority_kinds(pending) == []
            assert mail_read_state(data, tid, entry["msg_id"]) is False
            assert not (sender / "memory" / "owner_mailbox").exists()
            ctx = SimpleNamespace(task_id=tid, task_attempt=1, task_metadata=task["metadata"], _owner_directives=[])
            messages, events = [], queue.Queue()
            _initialize_owner_directives(ctx, messages)
            _drain_incoming_messages(messages, queue.Queue(), data, tid, events, set(), owner_ctx=ctx)
            assert ctx._owner_directives == []
            assert "A peer found the missing context." in str(messages)
            assert "[Note from another work of mine: work peer-root" in str(messages)
            assert mail_read_state(data, tid, entry["msg_id"]) is True
            injected = [events.get_nowait() for _ in range(events.qsize())]
            assert any(row.get("provenance") == "independent_task" for row in injected)
            assert tid not in [row["task_id"] for row in independent_roots(data)["roots"]]
            for row in (seen["compact"], seen["wait"]["tasks"][tid], seen["recent"]["tasks"][0]):
                assert row["status"] == "running"
                assert row["execution_observation"]["kind"] == "presence"
                assert row["execution_observation"]["state"] == "unknown"
            assert '"execution_observation"' in seen["get"] and '"state": "unknown"' in seen["get"]
            assert seen["wait"]["all_terminal"] is False
            _terminal(data, task, "Context received")
            return [{"type": "presence_result", "outcome": "message", "text": "Context received"}]

    result = run_presence_turn(admission=_admission(), event=_event(), repo_dir=repo, drive_root=data,
                               agent_factory=lambda **_kwargs: Agent(), gate=PresenceTurnGate(2))
    assert result.text == "Context received"
    assert seen


def test_completion_between_admission_and_write_reports_retained_unread(tmp_path, monkeypatch):
    import ouroboros.owner_mailbox as mailbox

    tid = _inline(tmp_path)
    original = mailbox.write_task_message

    def settle_then_write(*args, **kwargs):
        write_task_result(tmp_path, tid, "completed", result="Finished before the write")
        return original(*args, **kwargs)

    monkeypatch.setattr(mailbox, "write_task_message", settle_then_write)
    out = _forward_to_worker(_ctx(tmp_path), tid, "late peer context")
    assert "retained_unread" in out and "no checkpoint will read it" in out
    assert "reads it at its next checkpoint" not in out
    assert load_task_result(tmp_path, tid)["status"] == "completed"


@pytest.mark.parametrize("changes", [
    {"source": "task"},
    {"_is_direct_chat": False},
    {"metadata": {"presence": {}, "presence_event_identity": "event-identity"}},
])
def test_presence_metadata_alone_does_not_create_a_mailbox_target(tmp_path, changes):
    from ouroboros.task_status import load_effective_task_result

    tid = _inline(tmp_path, **changes)
    assert independent_message_target(tmp_path, tid, load_effective_task_result(tmp_path, tid)) is None
    assert "TASK_FORBIDDEN" in _forward_to_worker(_ctx(tmp_path), tid, "no")
    assert drain_owner_entries(tmp_path, tid) == []


def test_unknown_observation_is_disclosed_and_relay_is_still_ancestor_only(tmp_path):
    tid = _inline(tmp_path)
    refused = _forward_to_worker(_ctx(tmp_path), tid, "relayed", "unrelated-source")
    assert "relayed message reaches only your own descendants" in refused
    assert drain_owner_entries(tmp_path, tid) == []
    accepted = _forward_to_worker(_ctx(tmp_path), tid, "ordinary peer context")
    assert "unknown" in accepted and "independent_task, never owner text" in accepted
    assert "delivered" not in accepted and "it reads it" not in accepted
    assert len(drain_owner_entries(tmp_path, tid)) == 1


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
def test_settled_presence_is_not_a_new_mailbox_target(tmp_path, status):
    """Both directions: the refusal says nothing was delivered and names the read where the caller may make it;
    a contract that withholds get_task_result keeps the bare fact, never a call dispatch would refuse."""
    tid = _inline(tmp_path)
    write_task_result(tmp_path, tid, status, result="settled")
    lead = (f"⚠️ TASK_NOT_ACTIVE: task {tid} is already {status}; the message was not delivered. Recorded about it: "
            "no continuation is recorded (no Continue or retry).")
    assert _forward_to_worker(_ctx(tmp_path), tid, "no") == f"{lead} get_task_result(task_id={tid!r}) reads its result."
    withheld = _ctx(tmp_path)
    withheld.task_metadata = {"disabled_tools": ["get_task_result"]}
    assert _forward_to_worker(withheld, tid, "no") == lead
    assert drain_owner_entries(tmp_path, tid) == []


def test_a_letter_to_ended_work_names_its_room_and_what_continues_it(tmp_path):
    """Both directions: the refusal names the ended work's room (by the room rule, else its recorded chat; none for
    the hidden chat, and never a Project from a bare scope id) and each recorded continuation with the successor's own
    status under the id that record lives under (a successor retried elsewhere), whatever the predecessor's lagging mark
    says, or that it has no record yet (a Continue, a Presence retry,
    a retry under another id, also when that retry still runs and the sender cannot write to it); a same-id retry is
    no successor; a confirmed place hears it like any root, while a place nothing confirms and a helper outside its own
    tree, which hold no cross-focus catalogue, keep the bare refusal."""
    from ouroboros.owner_continue import binding_sha
    from ouroboros.projects_registry import create_project

    def claim(predecessor, successor, state="admitted"):
        binding = {"predecessor_task_id": predecessor, "successor_task_id": successor, "action_nonce": "press-0001-abc"}
        return {"by": {}, "successor_task_id": successor, "action_nonce": "press-0001-abc", "binding": binding,
                "binding_sha256": binding_sha(binding), "state": state}

    chat = int(create_project(tmp_path, "cursor-room", name="Cursor room")["chat_id"])
    write_task_result(tmp_path, "lead", "completed", chat_id=chat, title="Pick up Cursor tasks",
                      retry_task_id="lead", continued_by=claim("lead", "lead-next", "bound"))  # the mark lags
    write_task_result(tmp_path, "lead-next", "running", chat_id=chat)
    lead = "⚠️ TASK_NOT_ACTIVE: task lead is already completed; the message was not delivered."
    named = ' Recorded about it: "Pick up Cursor tasks" in Project "Cursor room"; '
    read = " get_task_result(task_id='lead') reads its result."
    assert _forward_to_worker(_ctx(tmp_path), "lead", "no") == (
        f"{lead}{named}Continue: task lead-next (running).{read}")
    write_task_result(tmp_path, "lead-next", "completed", chat_id=chat, continued_by=claim("lead-next", "lead-3"))
    chain = f"{named}Continue: task lead-next (completed); Continue: task lead-3 (no record of it yet)."
    assert _forward_to_worker(_ctx(tmp_path), "lead", "no") == f"{lead}{chain}{read}"
    for binding, facts in (("1" * 32, chain), ("", "")):
        place = _ctx(tmp_path)
        place.task_metadata = {"presence": {"binding_id": binding}}
        assert _forward_to_worker(place, "lead", "no") == f"{lead}{facts}{read}"
    for tree, facts in (("lead", chain), ("other", "")):
        helper = _ctx(tmp_path, task_id="helper")  # a helper hears it of its own tree only
        helper.task_metadata = {"parent_task_id": tree, "root_task_id": tree, "delegation_role": "subagent"}
        assert _forward_to_worker(helper, "lead", "no") == f"{lead}{facts}{read}"
    write_task_result(tmp_path, "p2", "completed", chat_id=1, continued_by=claim("p2", "nx"))
    write_task_result(tmp_path, "nx", "failed", chat_id=1, superseded_by="nx-r", retry_task_id="nx-r")
    write_task_result(tmp_path, "nx-r", "running", chat_id=1, supersedes_task_id="nx", original_task_id="nx",
                      timeout_retry_from="nx")
    assert "Recorded about it: in Main; Continue: task nx, retried as task nx-r (running). get_task_result(" in (
        _forward_to_worker(_ctx(tmp_path), "p2", "no"))
    write_task_result(tmp_path, "api", "completed", chat_id=0, project_id="proj_0a1b2c", title="Headless run")
    assert _forward_to_worker(_ctx(tmp_path), "api", "no").startswith(
        "⚠️ TASK_NOT_ACTIVE: task api is already completed; the message was not delivered. Recorded about it: "
        '"Headless run"; no continuation is recorded (no Continue or retry). get_task_result(')
    write_task_result(tmp_path, "turn", "failed", chat_id=1, presence_retry_next="turn-r")
    write_task_result(tmp_path, "turn-r", "completed", chat_id=1)
    assert "Recorded about it: in Main; retry: task turn-r (completed). get_task_result(" in _forward_to_worker(
        _ctx(tmp_path), "turn", "no")
    write_task_result(tmp_path, "old", "failed", chat_id=1, superseded_by="old-r", retry_task_id="old-r")
    write_task_result(tmp_path, "old-r", "running", chat_id=1, supersedes_task_id="old", original_task_id="old",
                      timeout_retry_from="old")
    refused = _forward_to_worker(_ctx(tmp_path), "old", "no")
    assert refused.startswith("⚠️ TASK_FORBIDDEN: task old is neither") and refused.endswith(
        "inline Presence mailbox. Recorded about it: in Main; retried as task old-r (running).")
    write_task_result(tmp_path, "old-r", "completed", chat_id=1, supersedes_task_id="old", original_task_id="old",
                      timeout_retry_from="old")
    assert "Recorded about it: in Main; retried as task old-r (completed). get_task_result(" in _forward_to_worker(
        _ctx(tmp_path), "old", "no")
    assert drain_owner_entries(tmp_path, "lead") == drain_owner_entries(tmp_path, "old") == []


def test_cancellation_and_missing_sender_context_still_refuse(tmp_path, monkeypatch):
    import ouroboros.cancel_intents as cancel

    tid = _inline(tmp_path)
    assert "requires an active task context" in _forward_to_worker(_ctx(tmp_path, task_id=""), tid, "no")
    monkeypatch.setattr(cancel, "cancel_pending", lambda *args, **kwargs: True)
    assert "TASK_CANCEL_PENDING" in _forward_to_worker(_ctx(tmp_path), tid, "no")
    assert drain_owner_entries(tmp_path, tid) == []


@pytest.mark.parametrize("foreign", [True, False])
def test_presence_sender_ceiling_and_binding_are_not_widened(tmp_path, foreign):
    from tests.test_presence_own_work import BINDING, OTHER, _ceiling, _registry
    from tests.frozen_presence_capabilities import PresenceToolTarget

    tid = _inline(tmp_path, metadata={"presence": {"binding_id": OTHER if foreign else BINDING},
                                     "presence_event_identity": "event-identity"})
    selected = _ceiling(PresenceToolTarget("builtin", "forward_to_worker"))
    registry, _ = _registry(tmp_path, selected)
    # own_binding means this binding's promoted/follow-up work or own tree;
    # it never gave a Presence sender arbitrary access to inline turns.
    assert "PRESENCE" in registry.execute("forward_to_worker", {"task_id": tid, "message": "no"})
    assert drain_owner_entries(tmp_path, tid) == []
    registry, _ = _registry(tmp_path)
    assert "PRESENCE" in registry.execute("forward_to_worker", {"task_id": tid, "message": "no"})
    assert drain_owner_entries(tmp_path, tid) == []


def test_presence_origin_does_not_admit_a_now_pooled_or_redirected_target(tmp_path):
    from ouroboros.task_status import execution_owner_record, load_effective_task_result

    tid = "resumed-inline"
    _inline(tmp_path, tid, execution_owner=execution_owner_record(tmp_path, {"id": tid}, "pooled"))
    assert "TASK_FORBIDDEN" in _forward_to_worker(_ctx(tmp_path), tid, "no unlisted pooled target")
    assert drain_owner_entries(tmp_path, tid) == []
    tid = _inline(tmp_path, "exact-inline")
    effective = load_effective_task_result(tmp_path, tid)
    assert independent_message_target(tmp_path, tid, effective) is not None
    assert independent_message_target(tmp_path, tid, {**effective, "task_id": "different-turn"}) is None
    assert independent_message_target(tmp_path, tid, {**effective, "execution_observation": {}}) is None
