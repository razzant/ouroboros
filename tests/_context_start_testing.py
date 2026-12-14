"""Fixtures for start bounds, retry estimates and their real notice consumers."""
import datetime
import json
from dataclasses import asdict, replace
from types import SimpleNamespace

from ouroboros import capability_evidence as ce, context, context_fit as fit
from ouroboros.contracts.realtime import RouteFacts
from ouroboros.memory_view_job import canonical_view
from tests import _memory_scale_fixture as scale, _memory_view_synthetic as syn


def build(drive, route_resolver, *, text="Continue in this room.", mode="nano", ctx=None, task=None, tool_registry=None):
    env, memory = scale.env_on(drive)
    task = task or {"id": "start", "type": "task", "chat_id": 1, "text": text, "_is_direct_chat": True}
    return context.build_context_fit_plan(env, memory, task, preferred_mode=mode, ctx=ctx, tool_schemas=scale.tools(),
                                          route_resolver=route_resolver, tool_registry=tool_registry)


def distinct_routes():
    """The shipped call routes, without rows that repeat one case, plus a hard text route."""
    rows, seen = [], set()
    for skill, model, facts in scale.call_routes():
        key = (skill, facts.basis, facts.working_reserve_tokens)
        if key not in seen:
            seen.add(key)
            rows.append((f"{skill}:{model}", skill, facts))
    return rows + [("text:85k", "synthetic", None)]


def route_at(provider, facts, window):
    """The route of one row, answering ``window``: its provider, unit basis and working reserve from its facts."""
    if facts is None:
        return scale.route_resolver(window, "provider", None)
    return scale.route_resolver(window, facts.basis, facts.working_reserve_tokens, provider=provider,
                                facts=replace(facts, conversation_window_tokens=window, accepted_input_tokens=None))


def witness(density, chars, *, hours, fp="synthetic-route", view="owner_turn"):
    observed = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=hours)
    return {"prompt_chars": chars, "prompt_tokens": int(density * chars / 4), "observed_at": observed.isoformat(),
            "basis": ce.MAIN_DENSITY_BASIS, "route_fp": fp, "view_kind": view}


FACTS = RouteFacts(conversation_window_tokens=92_000, working_reserve_tokens=10_000,
                   source="synthetic retention measurement")


def build_minimum_view(root, monkeypatch, shape, *, ratio=1.0, task=None, held=(), window_source=None):
    """Real common fit over synthetic protected words; no provider or owner data. ``held``: held-note heads.
    ``window_source``: ``(source, ts)`` the route's window evidence names instead of the catalogue's."""
    words = {**syn.spoken(1, "human", 340_000 if shape == "memory" else 100), "owner_side": True, "immune": True}
    snapshot = syn.snapshot(room_facts=syn.room("1", lane1=[words]))
    core = fit.ContextCore(base_prompt="SYSTEM", bible_md="BIBLE", body_map="# Architecture",
        development_md="# Development",
        semi_stable_text="IDENTITY " + "x" * {"fixed": 400_000, "work_room": 300_000}.get(shape, 0),
        dynamic_text="", user_content_json=json.dumps("Open the call."), dynamic_sections=tuple(held),
        memory_view=canonical_view(snapshot), section_root=str(root))
    monkeypatch.setattr(fit, "main_output_reserve_tokens", lambda **_kw: 16_384)
    monkeypatch.setattr(fit, "_route_calibration_ratio", lambda *_a, **_kw: ratio)
    source, ts = window_source or (FACTS.source, "")
    evidence = ce.CapabilityEvidence(92_000, "confirmed", source, "synthetic-account", ts=ts, route_facts=asdict(FACTS))
    return fit.build_context_fit_plan(SimpleNamespace(drive_root=root), core,
        task or {"id": "minimum-view", "_is_direct_chat": True}, preferred_mode="nano", tool_schemas=[],
        route_resolver=lambda *_a, **_kw: ({"provider": "synthetic", "model": "synthetic"}, evidence))


def refused_call_window_line(unfit, facts):
    """The call's own Window line when its preparation was refused."""
    from ouroboros.realtime_setup import preparation_refusal_notice

    turn = SimpleNamespace(engine="Voice", native_model="voice-1", spec=SimpleNamespace(model="voice-1"),
                           catalog_model=SimpleNamespace(facts=facts))
    details = preparation_refusal_notice(turn, unfit)["notice"]["details"]
    return next(line for line in details.splitlines() if line.startswith("Window"))
