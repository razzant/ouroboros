"""A fresh clock wake binds its own observation for Safety (#6951).

``test_safety_wake_return.py`` covers Pause, Restart and retries with and without a saved turn.
"""

from ouroboros import dialogue_store
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.presence_bindings import conversation_key
from tests._safety_fixtures import supervisor as supervisor
from tests._safety_wake_shared import wake as wake

GARDEN = "The meeting is in the garden now."
GARDEN_TS = "2030-03-17T17:45:00+00:00"  # inside the bootstrap window [T0-3600, T0]


def _add(root, text, ts, *, room=111, provider="slack", account="A", conversation="C", message="m"):
    transport = {"provider": provider, "account_id": account, "conversation_id": conversation, "thread_id": "",
                 "conversation_key": conversation_key(provider, account, conversation, ""),
                 "actor": {"kind": "user", "platform_actor_id": "reader"}, "message": {"message_id": message}}
    return dialogue_store.append(root, "chat", {"ts": ts, "direction": "in", "chat_id": room, "user_id": 42,
        "source": f"presence:{provider}", "sender_label": "Reader", "text": text, "transport": transport})


def test_a_fresh_wake_binds_its_own_observation(wake):
    h = wake  # the surviving positive path: no durable row, so the wake prepares its own first observation
    _add(h.root, GARDEN, GARDEN_TS)
    binding = h.prepare()
    assert isinstance(binding.get("source"), dict) and binding["source"]["sha256"]
    assert GARDEN in read_actor_source_bytes(h.root, "work", binding["source"]).decode()
    ok, _message = h.check()
    assert ok and len(h.calls) == 1
