"""A resumed clock wake keeps the observation its first attempt bound (#6951).

The clock admits a wake once and stamps its admission facts (``_wake_prepare``) onto the seed. The
carrier's first step (``prepare_wake``) observes the window, renders the opening and binds that exact
source to the task. A pause, a Restart or a retry replays that first step on the SAVED seed -- which
never carried the binding (it lived on the attempt's own copy and reached the durable row from
there). Re-observing there would bind a second overview the saved conversation's opening does not
match: the check stops before it can ask the Safety model, and settling the second overview advances
the read position past whatever the pause hid, so a message sent during the pause never resurfaces.
These tests pin the repaired behaviour: the resumed attempt and its Safety check use the ORIGINAL
overview, and the next wake still picks up the pause-period message. A fresh wake keeps preparing its
own first observation, and evidence from another wake or changed after capture is still rejected.
"""

from ouroboros import dialogue_store
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.consciousness_wake import WAKE_OBSERVATION_KEY, observe_wake, prepare_wake, wake_task_metadata
from ouroboros.presence_bindings import conversation_key
from ouroboros.task_results import load_task_result
from tests._safety_fixtures import supervisor as _supervisor
from tests._safety_wake_shared import REPO, T0
from tests._safety_wake_shared import wake as wake
from tests._store_shared import seed_result

supervisor = _supervisor  # noqa: F811 -- the fixture the ``wake`` fixture depends on

GARDEN = "The meeting is in the garden now."
LIBRARY = "The group moved to the library to read."
GARDEN_TS = "2030-03-17T17:45:00+00:00"  # inside the bootstrap window [T0-3600, T0]
LIBRARY_TS = "2030-03-17T17:46:00+00:00"  # sent after the first attempt bound the garden, during its pause
ADMITTED_TEXT = "[Wake-up · heartbeat]"  # the seed's placeholder: the resumed conversation comes from the checkpoint


def _add(root, text, ts, *, room=111, provider="slack", account="A", conversation="C", message="m"):
    transport = {"provider": provider, "account_id": account, "conversation_id": conversation, "thread_id": "",
                 "conversation_key": conversation_key(provider, account, conversation, ""),
                 "actor": {"kind": "user", "platform_actor_id": "reader"}, "message": {"message_id": message}}
    return dialogue_store.append(root, "chat", {"ts": ts, "direction": "in", "chat_id": room, "user_id": 42,
        "source": f"presence:{provider}", "sender_label": "Reader", "text": text, "transport": transport})


def _parked_seed():
    """The supervisor-side seed ``install_exact_budget_pause`` parks: the admitted wake with its admission
    facts intact, placeholder text and a fresh metadata -- the bound observation is NOT on this record."""
    return {"id": "work", "text": ADMITTED_TEXT, "metadata": wake_task_metadata("full", "heartbeat"),
            "_is_direct_chat": True, "chat_id": 1,
            "_wake_prepare": {"now": T0, "since": T0 - 3600, "repo_dir": str(REPO), "level": "full"},
            "_conversation_prepare": {"staged": True}}


def _first_attempt(wake):
    """Bind the garden wake, persist its running record (as the agent does at turn start), then send the
    pause-period library message. Returns ``(binding, opening)``."""
    h = wake
    _add(h.root, GARDEN, GARDEN_TS)
    binding = h.prepare()  # prepare_wake: observes the garden, binds it, renders the opening
    assert GARDEN in h.ctx.messages[1]["content"], "the first attempt must open on the garden observation"
    assert isinstance(binding.get("source"), dict), "the first attempt must retain its observation source"
    # The agent's ``_persist_running_record`` writes the task metadata (the binding) to the durable row.
    seed_result(h.root, "work", {"status": "running", "metadata": h.ctx.task_metadata})
    _add(h.root, LIBRARY, LIBRARY_TS)  # the owner moves the group during the pause
    return binding, h.ctx.messages[1]["content"]


def test_resumed_wake_keeps_its_first_observation(wake):
    h = wake
    binding, opening = _first_attempt(h)

    # The pause replays the carrier's first step on the saved seed. It must keep the bound observation.
    parked = _parked_seed()
    prepare_wake(parked, h.root)
    kept = parked["metadata"][WAKE_OBSERVATION_KEY]
    assert kept["source"]["sha256"] == binding["source"]["sha256"], "the resumed attempt must keep the first source"
    assert kept["captured_at"] == binding["captured_at"], "the resumed attempt must keep the first capture"
    retained = read_actor_source_bytes(h.root, "work", kept["source"]).decode()
    assert GARDEN in retained and LIBRARY not in retained, "the kept observation must not absorb the pause-period move"

    # Safety reads the ORIGINAL garden overview: the check runs instead of stopping before the model.
    h.ctx.task_metadata = parked["metadata"]
    ok, _message = h.check()
    assert ok and len(h.calls) == 1, "the resumed turn must reach the Safety model on the original evidence"

    # Settling the kept binding advances the read position only past the garden: the next wake sees the library.
    seed_result(h.root, "work", {"status": "running", "metadata": parked["metadata"]})
    accepted = load_task_result(h.root, "work")["metadata"][WAKE_OBSERVATION_KEY]["accepted_boundary"]
    assert accepted["task_id"] == "work"
    nxt = observe_wake(h.root, boundary=accepted, since=T0 - 3600, now=T0 + 3600)
    assert LIBRARY in nxt.full_text(), "the pause-period message must resurface in the next wake"
    assert GARDEN not in nxt.full_text(), "the read position must not re-read the already-accepted garden"


def test_a_fresh_wake_binds_its_own_observation(wake):
    h = wake  # the surviving positive path: no durable row, so the wake prepares its own first observation
    _add(h.root, GARDEN, GARDEN_TS)
    binding = h.prepare()
    assert isinstance(binding.get("source"), dict) and binding["source"]["sha256"]
    assert GARDEN in read_actor_source_bytes(h.root, "work", binding["source"]).decode()
    ok, _message = h.check()
    assert ok and len(h.calls) == 1


def test_a_parked_wake_rides_its_admission_facts_across_restart(wake):
    h = wake
    binding, _opening = _first_attempt(h)

    # A Restart projects the parked row through the snapshot's pending fields and restores it.
    from supervisor.queue_snapshot import _PENDING_FIELDS

    parked = _parked_seed()
    restored = {key: parked[key] for key in _PENDING_FIELDS if key in parked}
    assert "_wake_prepare" in restored, "a paused wake must carry its admission facts across Restart"
    prepare_wake(restored, h.root)
    kept = restored["metadata"][WAKE_OBSERVATION_KEY]
    assert kept["source"]["sha256"] == binding["source"]["sha256"], "the restored wake must keep the first source"
