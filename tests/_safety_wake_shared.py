"""A captured own-clock wake, the inert transport fixture and readers for its exact Safety input."""
import json
from pathlib import Path

import pytest

from ouroboros import extension_registry_state, place_guard, places, tool_effects
from ouroboros.consciousness_wake import prepare_wake, wake_task_metadata
from ouroboros.extension_surface_names import extension_surface_name
from ouroboros.loop_messages import _initialize_owner_directives, _record_owner_directive

REAL_EFFECT, REAL_FACTS = tool_effects.effect_of, place_guard.call_place_facts
SECRET = "fixture-multiline-secret-first\nfixture-multiline-secret-second"
OWNER = "Work-only correction, by the owner."
REPO = Path(__file__).resolve().parents[1]
T0 = 1_900_000_000


def _tool(kind="message", *, forward=False):
    spec = {"name": "deliver", "effect": kind, "target": ["account_id", "channel"], "conversation": "channel",
            "thread": "thread", **({"message": "message"} if kind == "gesture" else {}),
            **({"touches": [{"conversation": "source_channel", "account": "source_account", "effect": "read"}]}
               if forward else {})}
    return _declared("fixture", **spec)


def _declared(skill, **spec):
    return extension_surface_name(skill, spec["name"]), {"skill": skill, "extension_generation": "fixture-a",
        extension_registry_state.REVIEWED_DECLARATION: {"tool": spec, "extension_generation": "fixture-a",
                                                         "provides_place": True, "plugin_api": "2.5"}}


@pytest.fixture
def wake(supervisor, monkeypatch, tmp_path):
    h = supervisor
    monkeypatch.setattr(tool_effects, "effect_of", REAL_EFFECT)
    monkeypatch.setattr(place_guard, "call_place_facts", REAL_FACTS)
    monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: (SECRET,))
    monkeypatch.setattr(h.module, "utc_now_iso", lambda *a: "2030-03-17T17:45:12Z")

    def connect(account, note=""):
        return places.connect_place(tmp_path, connector="fixture", provider="slack", account_id=account,
                                    scope="account", first={"note": note} if note else None)

    connect("A", "Use the approved destination.\n" + SECRET + "\nFurther note.")
    h.ctx.active_context_mode, h.ctx.is_direct_chat = "max", True
    h.root, h.connect = tmp_path, connect

    def prepare(task_id="work", *, carrier=False, form=None):
        task = {"id": task_id, "text": "admitted placeholder", "metadata": wake_task_metadata("full", "heartbeat"),
                "_is_direct_chat": True, "chat_id": 1,
                "_wake_prepare": {"now": T0, "since": T0 - 3600, "repo_dir": str(REPO), "level": "full"}}
        if carrier:
            from supervisor.worker_chat_lane import prepare_conversation_task

            prepare_conversation_task(None, task, tmp_path)
        else:
            prepare_wake(task, tmp_path)
        h.ctx.task_id, h.ctx.task_metadata = task_id, task["metadata"]
        observation = task["metadata"]["wake_observation"]
        h.ctx.messages = [{"role": "system", "content": "Fixture core"},
                          {"role": "user", "content": observation[form] if form else task["text"]}]
        h.ctx._owner_directives = []
        _initialize_owner_directives(h.ctx, h.ctx.messages)
        _record_owner_directive(h.ctx, source="owner_mailbox", msg_id="work-correction", content=OWNER,
                                origin={"mail_kind": "owner_text"})
        return observation

    def check(args=None, *, kind="message", forward=False, tool=None, declaration=None):
        name, descriptor = declaration or _tool(kind, forward=forward)
        if tool:
            name, descriptor = tool, None
        return h.module.check_safety(name, args if args is not None else {"channel": "C", "text": "A proposed answer."},
                                     ctx=h.ctx, messages=h.ctx.messages, ext_tool=descriptor)

    h.prepare, h.check = prepare, check
    return h


def _bundle(prompt):
    return json.loads(prompt.split("Host evidence (provenance is not consent):\n", 1)[1].split("\nProposed tool call:", 1)[0])


def _view(prompt):
    return _bundle(prompt)["occasion"]["wake_observation"]
