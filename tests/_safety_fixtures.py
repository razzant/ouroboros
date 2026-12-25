"""Hermetic Supervisor harness: real check path, fake physical model and place seams."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def legacy_living_form(value, *, asker="elm-desk", card_id="card_0123456789abcdef"):
    # Pre-#3769 living_card_input kept values beside their flattened text, with no typed-fields record.
    return {"source": "owner_mailbox", "content": str(value), "source_task_id": asker,
            "reply_to": {"address": f"card {card_id} of task {asker}", "author": f"Ouroboros, task {asker}",
                         "card_id": card_id, "text": "Choose a plot\nSave", "pressed_label": "Save",
                         "submitted_values": {"plot": value}}}


def reset_safety_stores():
    """Forget every work's returned, held and judged calls, in place."""
    from ouroboros import safety_records
    with safety_records._PRIOR_LOCK:
        for store in (
            safety_records._PRIOR_VERDICTS,
            safety_records._RETURNED,
            safety_records._JUDGED,
        ):
            store.clear()


@pytest.fixture
def supervisor(monkeypatch, tmp_path):
    from ouroboros import safety
    from ouroboros import tool_effects, place_guard

    values = {"OUROBOROS_MODEL_SAFETY": "", "OUROBOROS_SUBAGENTS": ""}
    modes = {"owner": "full", "consciousness": "full"}
    calls, events, replies = [], [], []
    ctx = SimpleNamespace(task_id="work", task_metadata={"work_kind": "owner"}, drive_root=tmp_path,
                          task_contract={"unbounded": "MUST NOT BE INCLUDED"},
                          _current_llm_call_meta={"llm_call_id": "llm-round-1"})
    rounds = [1]

    def later():
        """The mind's next model call: the loop's authoring-call fact a re-issue's decision is read from."""
        rounds[0] += 1
        ctx._current_llm_call_meta = {"llm_call_id": f"llm-round-{rounds[0]}"}
    reset_safety_stores()
    monkeypatch.setattr(safety, "_SAFETY_STORM_UNTIL", 0)
    monkeypatch.setattr(safety, "_PRIMARY_STORMS", {})
    monkeypatch.setattr(safety, "_CHAIN_STORMS", {})
    monkeypatch.setattr(safety, "runtime_setting", lambda key, default=None: values.get(key, default))
    # The catalog's own reader (task snapshot or document; the real one: tests/test_task_settings_snapshot.py).
    monkeypatch.setattr(safety, "runtime_catalog_settings", lambda: values)
    monkeypatch.setattr(safety, "get_safety_mode", lambda kind="owner": modes[kind])
    monkeypatch.setattr(safety, "get_runtime_mode", lambda: "advanced")
    monkeypatch.setattr(safety, "safety_route", lambda: (values.get("OUROBOROS_MODEL_SAFETY") or "test/checker", False))
    monkeypatch.setattr(safety, "_resolve_safety_routing", lambda _selection=None: (False, False, None))
    monkeypatch.setattr(safety, "_emit_durable_safety_event", lambda ctx, event: events.append(event))
    monkeypatch.setattr(safety, "_emit_safety_mode_skip", lambda *a: events.append({"type": "skip"}))
    monkeypatch.setattr(place_guard, "call_place_facts", lambda *a, **kw: {})
    monkeypatch.setattr(tool_effects, "effect_of", lambda name, **kw: tool_effects.BUILTIN)
    def call(**kwargs):
        calls.append(kwargs)
        reply = replies.pop(0) if replies else {"status": "SAFE", "reason": "fine"}
        if isinstance(reply, Exception):
            raise reply
        return {"content": reply if isinstance(reply, str) else json.dumps(reply)}, {}
    monkeypatch.setattr(safety, "_safety_model_call", call)
    yield SimpleNamespace(module=safety, ctx=ctx, calls=calls, events=events, replies=replies, values=values, modes=modes,
                          later=later)
    reset_safety_stores()


@pytest.fixture(name="safety_model_reply")
def offline_safety_model_reply(monkeypatch):
    """Exercise Full coverage for skill writes with an offline model transport."""
    from ouroboros import safety

    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "full")
    # Present a synthetic route even when the test installation has no model key.
    monkeypatch.setattr(safety, "safety_route", lambda: ("fixture/checker", False))
    monkeypatch.setattr(safety, "_resolve_safety_routing", lambda _selection=None: (False, False, None))
    send = Mock(return_value=({"content": json.dumps({"status": "SAFE", "reason": "fixture verdict"})}, {}))
    monkeypatch.setattr(safety, "_safety_model_call", send)
    reset_safety_stores()
    try:
        yield send
    finally:
        reset_safety_stores()


def disable_safety(monkeypatch):
    """Keep unrelated dispatch tests independent of both assessment levels."""
    for key in ("OUROBOROS_SAFETY_MODE", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"):
        monkeypatch.setenv(key, "off")


def pin_safety_model():
    """Let defaults tests change provider access without changing their checker."""
    from ouroboros.gateway.owner_settings import _owner_update_settings, fields_on_saved_document
    _owner_update_settings(fields_on_saved_document({"OUROBOROS_MODEL_SAFETY": "fixture/checker"}),
                           allow_safety_lowering=True)


def owner_registry(tmp_path):
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx.task_metadata = {"work_kind": "owner"}
    return registry


def clear_safety_provider_env(monkeypatch) -> None:
    """Keep post-check tests from depending on live safety LLM credentials."""
    for key in (
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_COMPATIBLE_API_KEY",
        "CLOUDRU_FOUNDATION_MODELS_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def settings_install(tmp_path, monkeypatch):
    """An isolated data root; no provider key, model slot or legacy alias leaks in from the shell."""
    from ouroboros import config as cfg, review_pool_migration as m

    data = tmp_path / "data"
    data.mkdir()
    path = data / "settings.json"
    monkeypatch.setattr(cfg, "DATA_DIR", data)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", path)
    for key in (*cfg.SETTINGS_DEFAULTS, "OUROBOROS_MODEL_FALLBACK"):
        monkeypatch.delenv(key, raising=False)
    m._MIGRATIONS_SEEN.clear()
    yield path
    m._MIGRATIONS_SEEN.clear()


# --- Supervisor return and re-issue helpers shared by the safety suites ---

UNMADE = "A new reading after your human's later message or card answer could not be made ("
OUTAGES = (  # a new reading that cannot be made: its routing, the checker's failure, the cause it is named by
    ((False, False, "no Safety model is set"), "", "no Safety model is set"),
    ((True, True, None), "connection refused", "the local Safety runtime is unreachable: RuntimeError"),
    ((False, False, None), "provider_failed: down", "its check failed: RuntimeError: provider_failed: down"))


def owner_rows(monkeypatch):
    """The terminal outbox as the Supervisor's row reaches it, and Main as the owner's route."""
    from supervisor import schedule_notes, terminal_delivery
    rows = []
    monkeypatch.setattr(terminal_delivery, "enqueue_terminal_delivery_outcome",
                        lambda root, event, **kw: rows.append(event) or "queued")
    monkeypatch.setattr(schedule_notes, "owner_chat_id", lambda root: 7)
    return rows


def flag_then_reissue(h, name, args, *replies):
    h.replies.extend(replies)
    assert h.module.check_safety(name, args, ctx=h.ctx)[0] is False
    h.later()
    return h.module.check_safety(name, args, ctx=h.ctx)


def landing(label, provider, account, conversation, thread="", *, place_id="p"):
    """One place a call's words land in, ``(row, line)``: ``row(routes)`` is ``place_guard.call_place_facts``'s row
    for it (the route encoded as its conversation key, typed when asked; an account-level place, ``conversation``
    blank, encodes none) and ``line`` the one my human's card names it by (``safety_records.card_audiences``: its typed
    route and place as canonical JSON, no label), spelled here apart from the code that composes it."""
    from ouroboros.presence_bindings import conversation_key

    keys = [conversation_key(provider, account, conversation, thread)] if conversation else []
    route = {"provider": provider, "account_id": account, "conversation_id": conversation, "thread_id": thread}

    def row(routes=False):
        return {"place_id": place_id, "place_label": label, "account_id": account, "conversation_key": "".join(keys),
                "conversation_keys": list(keys), **({"conversation_id": conversation} if conversation else {}),
                **({"routes": [route]} if routes else {})}
    return row, ('Audience: {"account_id": "%s", "conversation_id": "%s", "place_id": "%s", "provider": "%s", '
                 '"thread_id": "%s"}' % (account, conversation, place_id, provider, thread))


def group_line(effect, conversation, account="", thread="", connector="connector"):
    """The card line for one group address (``safety_records.card_group``: its effect, then its conversation, account,
    thread and connector as canonical JSON; ``connector`` is the fixtures' published tool's), spelled here apart from
    the code that composes it, for plain ASCII values."""
    parts = (("account_id", account), ("connector", connector), ("conversation_id", conversation),
             ("thread_id", thread))
    return f"{effect}: {{" + ", ".join(f'"{key}": "{value}"' for key, value in parts if value) + "}"


WHOLE_LINE = " (each whole, on a line of its own outside the words, and no other addressee)"  # a hold's card destinations


def catalog(**overrides):
    return {"enabled": True, "items": [{"subagent_id": "second", "recommended_use": "Check flags",
            "route": {"kind": "api_model", "target_id": "claudexor::source=model", "credential_profile_id": "account"},
            "effort": "high", "delivery": "packet", "rechecks_flags": True, **overrides}]}


NOTE = "row:4@2031-03-04T09:15:00.250000+00:00#5a7c9e1b3d2f"  # the calendar note my human answered
AUTHOR = "Ouroboros (task 9c4b2a10)"
APPROVED = ("Календарь музея: лекция «Северные гравюры» переносится на четверг, 12 марта, 18:30, "
            "восточный зал; вход по билетам дня.")


def approved_note(h, text=APPROVED, *, later=()):
    """My human's answer to a drafted calendar note as the host keeps it: their words and the note they answered."""
    h.ctx._owner_directives = [{"source": "owner_mailbox", "mail_kind": "owner_text", "content": "да, публикуй",
                                "msg_id": "msg-7", "reply_to": {"address": NOTE, "author": AUTHOR, "text": text}}, *later]
