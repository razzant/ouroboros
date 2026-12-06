"""The routing rail tells the truth about what it did (14.09 incident).

A Project root steered the Main root; the supervisor wrote a refusal receipt and
the model was told `STEER_UNCONFIRMED`. Four separate lies produced that one
sentence, and each is pinned here against the PRODUCER's own output:

* the tool waited on an EMPTY receipt id, so a task-authored steer could never be
  confirmed — refused or delivered;
* the wait's accept-set had no `rejected`, so a refusal the host had already
  written durably was polled to the deadline and reported as a timeout;
* the promote/route refusal sentences were not in the identifier register (and
  the promotion ones carried no marker at all), so a routing act that scheduled
  nothing counted as a SUCCESSFUL tool call in the outcome classifier;
* an admitted promote named the project it ASKED for rather than the one
  admission put the task in.

Plus the sibling projection (#902): after an ADOPTING conversion the message's
other live cards still offered a second "turn into project".
"""

from __future__ import annotations

import types

import pytest


def _tool_ctx(tmp_path, metadata=None, **kwargs):
    """A routing turn with no supervisor: events land in ``pending_events``."""
    return types.SimpleNamespace(
        pending_events=[],
        event_queue=None,
        current_chat_id=1,
        drive_root=tmp_path,
        task_id="turn-1",
        task_metadata=dict(metadata or {}),
        last_owner_delivery=None,
        **kwargs,
    )


# --- (b) a task-authored steer has a receipt of its own -----------------------


def test_a_resumed_turn_keeps_its_own_unconfirmed_acts(tmp_path):
    """A cold continuation (an owner wait across a restart) restores the exact ids, so the
    resumed turn still reports a late outcome; a state saved before the key restores none."""
    import json

    from ouroboros.owner_wait import continuation_state, restore_continuation_state

    act = {"action": "steer_task", "client_message_id": "agent-steer:tok", "routing_token": "tok", "target": "t-1"}
    state = json.loads(json.dumps(continuation_state(
        types.SimpleNamespace(task_id="turn-1", unconfirmed_routing_acts=[act]), [], {}, {}, 1, [], set())))
    restored = types.SimpleNamespace(task_id="turn-1", unconfirmed_routing_acts=[])  # the resumed turn's own context
    restore_continuation_state(types.SimpleNamespace(_ctx=restored), state, [], {}, {}, set())
    assert restored.unconfirmed_routing_acts == [act]
    state.pop("unconfirmed_routing_acts")
    restore_continuation_state(types.SimpleNamespace(_ctx=restored), state, [], {}, {}, set())
    assert restored.unconfirmed_routing_acts == []


def test_a_resumed_turn_keeps_its_confirmed_reply_works_only_for_the_same_task(tmp_path):
    """A cold continuation restores the exact confirmed reply set: a start/tell confirmed at call
    time never enters unconfirmed_routing_acts, so the set must ride the continuation itself. A
    successor of another task id borrows no reply authority, and a legacy/empty state leaves the
    attribute absent exactly as a fresh turn that confirmed nothing (never guessed from a fresher id)."""
    import json

    from ouroboros.owner_wait import continuation_state, restore_continuation_state

    ctx = types.SimpleNamespace(task_id="turn-1", unconfirmed_routing_acts=[],
                                _confirmed_reply_works={"work-a", "work-b"})
    state = json.loads(json.dumps(continuation_state(ctx, [], {}, {}, 1, [], set())))
    assert state["confirmed_reply_works"] == ["work-a", "work-b"]

    restored = types.SimpleNamespace(task_id="turn-1", unconfirmed_routing_acts=[])
    restore_continuation_state(types.SimpleNamespace(_ctx=restored), state, [], {}, {}, set())
    assert restored._confirmed_reply_works == {"work-a", "work-b"}

    # A successor (a different task id, e.g. an idle retry) borrows no reply authority.
    successor = types.SimpleNamespace(task_id="turn-2", unconfirmed_routing_acts=[])
    restore_continuation_state(types.SimpleNamespace(_ctx=successor), state, [], {}, {}, set())
    assert not hasattr(successor, "_confirmed_reply_works")

    # A legacy state without the key restores none, leaving the attribute absent.
    legacy = {key: value for key, value in state.items() if key != "confirmed_reply_works"}
    fresh = types.SimpleNamespace(task_id="turn-1", unconfirmed_routing_acts=[])
    restore_continuation_state(types.SimpleNamespace(_ctx=fresh), legacy, [], {}, {}, set())
    assert not hasattr(fresh, "_confirmed_reply_works")


# --- (d) an admitted promote names where the task actually landed -------------


@pytest.mark.parametrize("arguments,asked", [
    ({"project_name": "Dinosaurs"}, "new project 'Dinosaurs'"), ({"source": "orchard-notes"}, "project 'orchard-notes'"),
    ({"source": "orchard-notes", "destination": "owner", "owner_quote": "held"}, "project 'orchard-notes'"),
    ({}, "the main chat")], ids=["name", "source", "private source", "nothing"])
def test_an_unconfirmed_promote_names_what_was_requested_as_a_request(tmp_path, monkeypatch, arguments, asked):
    """No receipt means no known destination, so the sentence says what was ASKED
    for and that the outcome is unknown — never a room the task may not be in. A source names
    its room when nothing else does, also for my human's private start, which inherits none.
    The start is sent once: an unknown outcome is read, never repeated."""
    from ouroboros import presence_owner_contact
    from ouroboros.tools import control_events
    from ouroboros.tools.control import _start_task

    monkeypatch.setattr(
        control_events, "_wait_for_promotion_admission",
        lambda *_a, **_k: {"status": "unconfirmed", "reason": "confirmation_timeout"},
    )
    monkeypatch.setattr(presence_owner_contact, "private_start_source",
                        lambda _ctx, handle: ({"chat_id": 1, "work_kind": "owner", "owner_quote": handle}, {}))
    if "source" in arguments:
        arguments = {**arguments, "source": str(tmp_path / arguments["source"])}
    ctx = _tool_ctx(tmp_path, {"presence": {"binding_id": "place-1"}} if "destination" in arguments else None)

    out = _start_task(ctx, "Audit the issue", title="Issue audit", **arguments)

    assert out.startswith("Not confirmed yet:")
    assert f"admission to {asked} is pending" in out
    assert [event["type"] for event in ctx.pending_events] == ["promote_chat_to_task"]


# --- (e) a relayed owner steer refused by a pending cancel: receipt, no bubble ---
