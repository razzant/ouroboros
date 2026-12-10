"""A ``family/<key>`` model reaches only an engine that declares Claudexor's model families (owner decision
2026-12-03, Antigravity and Cursor). An older engine would take the selector for a native model id, so the shared
route admission (``route_health``) refuses it typed before anything is sent, an unread catalog too; where admitted
the selector is sent verbatim, never a member the host derived. A native model asks nothing and is never restricted.
The engines are in-process stand-ins for the serving /v2 surface (``_delegated_transport_shared``); nothing reaches an engine, account or provider."""
from __future__ import annotations

import pytest

from tests._delegated_transport_shared import (  # noqa: F401 - the autouse transport fixture re-applies here
    NEWER,
    OLDER,
    UNREAD,
    FamilyEngine as _Engine,
    _owned_gateway_uses_each_test_transport,
    _start_family as _start,
)


@pytest.mark.parametrize("route,model,effort", [
    ("agy=family/gemini-4-neon:low", "family/gemini-4-neon", "low"),
    ("cursor=family/grok-4.7:high", "family/grok-4.7", "high"),
])
def test_an_admitted_family_is_sent_verbatim_with_the_rows_own_effort(tmp_path, monkeypatch, route, model, effort):
    engine = _Engine(NEWER, route_id=route.split("=")[0])
    payload = _start(tmp_path, monkeypatch, route, engine)
    assert payload["status"] == "started", payload
    [sent] = engine.starts
    assert (sent["model"], sent["effort"]) == (model, effort), "the selector itself: the engine picks the member"
    assert engine.reads == 1


@pytest.mark.parametrize("catalog,reason", [(OLDER, "model_family_unsupported"),
                                            (UNREAD, "model_family_capability_unread")])
@pytest.mark.parametrize("model", ["family/gemini-4-neon", "\ufefffamily/gemini-4-neon"])
def test_an_older_or_unread_engine_is_never_sent_a_family(tmp_path, monkeypatch, catalog, reason, model):
    """U+FEFF is whitespace to the engine (``trimStart``) but not to Python: it must not slip past as native."""
    engine = _Engine(catalog)
    payload = _start(tmp_path, monkeypatch, f"agy={model}", engine)
    outcome = (payload["status"], payload.get("reason"), payload.get("definitely_unrun"), engine.starts)
    assert outcome == ("refused", reason, True, []), "refused before anything was sent"


def test_a_native_pin_on_an_older_engine_is_sent_exactly_and_asks_nothing(tmp_path, monkeypatch):
    engine = _Engine(OLDER)
    payload = _start(tmp_path, monkeypatch, "agy=gemini-4-neon-high", engine)
    assert payload["status"] == "started", payload
    [sent] = engine.starts
    assert (sent["model"], sent["effort"]) == ("gemini-4-neon-high", "high"), "an old exact pin is unchanged"
    assert engine.reads == 0, "a native model never reads the family capability"


def test_the_engine_this_start_selects_answers_for_the_family(tmp_path, monkeypatch):
    """A remote (or continued) start runs where ``start_engine`` points; that engine's catalog decides."""
    owned, remote = _Engine(NEWER), _Engine(OLDER)
    payload = _start(tmp_path, monkeypatch, "agy=family/gemini-4-neon:low", owned, selected=remote)
    assert payload["reason"] == "model_family_unsupported"
    assert (owned.starts, remote.starts, owned.reads, remote.reads) == ([], [], 0, 1)


def test_dispatch_and_seat_admission_share_the_one_reader():
    from ouroboros.subagents import delegated_run_shape, route_health

    shape = delegated_run_shape(False, "readonly")
    assert route_health(_Engine(OLDER), "agy", shape, route_model="family/gemini-4-neon") == (
        "model_family_unsupported", "")
    assert route_health(_Engine(NEWER), "agy", shape, route_model="family/gemini-4-neon") == ("", "")
    missing = _Engine(OLDER, route_id="cursor")
    assert route_health(missing, "agy", shape, route_model="family/x")[0] == "route_not_in_capability_catalog"
    assert missing.reads == 0, "a route the engine does not carry is refused first"
