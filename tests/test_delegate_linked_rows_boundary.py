"""Where a delegated session's request carries another conversation's words, and what decides their size.

The rows of the conversations my held notes link to a room (``held_note_relay.session_rows``) are data of a request:
a fresh START prints them in its prompt after its caller's text, a Continue in its prompt; host instructions never
hold one. A retry replays the recorded bytes. Only the engine's declared budget for an ordinary ASK attempt prices a
request; what such a limit cannot carry is refused whole and named to the caller, never cut for a session that has no
reader of its own. The emitter is a stub of its contract here, every engine call goes to a stub transport, and every
word is invented; ``tests/test_delegate_continuation.py`` runs the real emitter through a START and both carriers of
a Continue.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import NamedTuple, Tuple

import pytest

from ouroboros import delegate_custody as custody
from ouroboros import held_note_sources
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from tests._delegate_start_shared import _settle, _start
from tests._delegated_transport_shared import (  # noqa: F401 -- autouse transport fixture
    _owned_gateway_uses_each_test_transport,
    _select_transport_access,
)

BRIEF = "Summarize what the team decided."
ROWS = "[rows of a linked conversation]\n    [Person; row 7] FICTIONAL_ROW: the cover stays blue."
LATER = ROWS + "\n    [Person; row 8] FICTIONAL_ROW: and the index goes last."
ROUTE = "some-route"


class SessionRows(NamedTuple):
    text: str
    complete: bool
    omitted: Tuple[Tuple[int, str, str, int], ...]


class _Emitter:
    """The emitter exposes the ranges of the same pieces it rendered."""

    def __init__(self, monkeypatch, text=ROWS):
        self.text, self.asked = text, []
        monkeypatch.setattr(held_note_sources, "session_rows", self)

    def __call__(self, ctx, *, selection, ranges=None, bindings=None):
        self.asked.append(ranges)
        if ranges is not None and self.text:
            ranges.append((41, "row:41@7", "row:41@8", 2))
        return SessionRows(self.text, True, ())


def test_a_fresh_start_prints_linked_rows_after_its_callers_text_and_a_retry_replays_those_bytes(tmp_path, monkeypatch):
    """The START's prompt is its caller's text, then the rows; its host instructions hold none. The recorded brief is
    the caller's text alone, so a retry may name that text (or nothing) and replays the request as it was recorded,
    whatever the linked conversation says by then; other text is not that invocation."""
    emitter = _Emitter(monkeypatch)
    lost = ClaudexorUnavailable("daemon_unreachable", "connection reset", status_code=503)
    _select_transport_access(monkeypatch, "readonly")
    original, unknown, _ctx, _calls = _start(tmp_path, monkeypatch, acting=False, run_id="run-first", prompt=BRIEF,
                                             start_error=lost)
    assert original["prompt"] == f"{BRIEF}\n\n{ROWS}" and "FICTIONAL_ROW" not in original["instructions"]
    asked, = emitter.asked  # a read-only start is an ASK start: it preserves the same pieces' ranges
    assert asked == [(41, "row:41@7", "row:41@8", 2)]
    token = unknown["pending_invocation_id"]
    emitter.text = LATER  # the conversation went on: a retry is the recorded request, not a new rendering
    _request, other, _ctx, calls = _start(tmp_path, monkeypatch, acting=False, run_id="run-x", prompt="Something else.",
                                          start_kwargs={"retry_of": token})
    assert other["reason"] == "retry_prompt_mismatch" and calls == []
    request, payload, _ctx, calls = _start(tmp_path, monkeypatch, acting=False, run_id="run-first", prompt=BRIEF,
                                           start_kwargs={"retry_of": token})
    assert payload["status"] == "started" and payload["invocation_id"] == token and calls == [original]
    assert len(emitter.asked) == 1 and custody.pending_invocations(tmp_path) == []
    _settle(tmp_path, "run-first", "t-nanny-read")
    again, unknown, _ctx, _calls = _start(tmp_path, monkeypatch, acting=False, run_id="run-second", prompt=BRIEF,
                                          start_error=lost)
    assert again["prompt"] == f"{BRIEF}\n\n{LATER}"  # a new START carries every row again: no earlier one proves it held
    request, payload, _ctx, calls = _start(tmp_path, monkeypatch, acting=False, run_id="run-second", prompt="",
                                           start_kwargs={"retry_of": unknown["pending_invocation_id"]})
    assert payload["status"] == "started" and calls == [again]


def test_a_start_with_no_linked_row_keeps_its_callers_text_as_its_prompt(tmp_path, monkeypatch):
    _Emitter(monkeypatch, text="")
    _select_transport_access(monkeypatch, "readonly")
    request, payload, _ctx, _calls = _start(tmp_path, monkeypatch, acting=False, run_id="run-plain", prompt=BRIEF)
    assert payload["status"] == "started" and request["prompt"] == BRIEF


def _gateway(limits=None, error=None):
    def ask_input_limits():
        if error is not None:
            raise error
        return limits or {}

    return SimpleNamespace(ask_input_limits=ask_input_limits)


def _request(instructions="", mode="ask"):
    return {"mode": mode, "primaryHarness": ROUTE, "prompt": BRIEF, "instructions": instructions}


def _prepared(gateway, instructions="", mode="ask"):
    from ouroboros.subagent_work_order import prepare_start_prompt

    request = _request(instructions, mode)
    prepare_start_prompt(None, request, gateway, selection=None)
    return request


def test_only_a_limit_the_engine_declares_for_this_ask_route_prices_the_whole_request(monkeypatch):
    """The declared budget counts the prompt and the host instructions together, as a review session's does. At the
    budget the rows ride whole; one character over, nothing is cut: the start refuses and names what does not fit."""
    emitter, instructions = _Emitter(monkeypatch), "HOST " * 40
    whole = f"{BRIEF}\n\n{ROWS}"
    exact = len(whole) + len(instructions)
    fits = _gateway({ROUTE: {"prompt_budget": exact}})
    assert _prepared(fits, instructions) == {**_request(instructions), "prompt": whole}
    with pytest.raises(ClaudexorUnavailable) as refused:
        _prepared(_gateway({ROUTE: {"prompt_budget": exact - 1}}), instructions)
    assert refused.value.code == "linked_rows_exceed_input_limit"
    assert f"a text limit of {exact - 1} characters" in str(refused.value)
    assert "room 41: 2 row(s), row:41@7 to row:41@8" in str(refused.value) and "FICTIONAL_ROW" not in str(refused.value)
    assert len(emitter.asked) == 2 and emitter.asked[0] == emitter.asked[1]


@pytest.mark.parametrize("gateway", [
    pytest.param(_gateway({"another-route": {"prompt_budget": 1}}), id="no limit declared for this route"),
    pytest.param(_gateway({ROUTE: {"limit": 5}}), id="a limit without the engine's framing"),
    pytest.param(_gateway({ROUTE: {"prompt_budget": "5"}}), id="a budget that is no number"),
    pytest.param(_gateway(error=OSError("the catalog could not be read")), id="the catalog unread"),
    pytest.param(None, id="no gateway"),
])
def test_a_limit_not_declared_or_not_read_bounds_nothing(monkeypatch, gateway):
    """Unknown is not a cap: the rows go whole and the transport may refuse. The price never raises into the emitter,
    whose own failure would read as nothing owed."""
    _Emitter(monkeypatch)
    assert _prepared(gateway) == {**_request(), "prompt": f"{BRIEF}\n\n{ROWS}"}


@pytest.mark.parametrize("mode", ["agent", "plan"])
def test_a_start_that_is_no_ask_start_offers_the_emitter_no_price(monkeypatch, mode):
    """No bound is inferred for an Agent or plan start; early continuation owner evidence reads no linked rows."""
    from ouroboros.delegate_continuation import continuation_words
    emitter = _Emitter(monkeypatch)
    tight = SimpleNamespace(ask_input_limits=lambda: pytest.fail("not the ordinary ASK route"))
    assert _prepared(tight, mode=mode) == {**_request(mode=mode), "prompt": f"{BRIEF}\n\n{ROWS}"}
    assert continuation_words(None) == ""
    assert emitter.asked == [None]


@pytest.mark.parametrize("declared_workspace", [False, True])
def test_remote_ask_prices_the_real_final_transport_before_touching_the_staged_copy(
    tmp_path, monkeypatch, declared_workspace, record_property,
):
    from ouroboros import remote_engines, remote_workspace

    _Emitter(monkeypatch, text=ROWS + " 🎨")  # one Unicode scalar, four UTF-8 bytes
    folder = "/remote/project"
    calls = []
    monkeypatch.setattr(remote_engines, "engine_connection", lambda *a, **k: {"workspaces": [folder]})
    monkeypatch.setattr(remote_workspace, "declared_workspace", lambda choices, chosen: chosen in choices)
    identity = "b" * 64
    monkeypatch.setattr(remote_workspace, "_identity", lambda *a: identity)
    monkeypatch.setattr(remote_workspace, "_read_marker", lambda *a: calls.append("read") or
                        ((b"" if declared_workspace else b"a" * 40 + b"\n") + identity.encode()))
    monkeypatch.setattr(remote_workspace, "_send", lambda *a: pytest.fail("remote effect must be mocked"))
    workspace = tmp_path / "mock-project"
    workspace.mkdir()
    fixture = tmp_path / "mock-input.txt"
    fixture.write_text("fictional input", encoding="utf-8")
    gateway = SimpleNamespace(
        tunnel={"connection": "mock", "remote_root": "/remote/scratch", "transport_uid": 501, "engine_owner_uid": 501},
        engine_ref={"workspace": folder} if declared_workspace else {}, engine_version="99.0.0", stages_workspace=True,
    )
    result = []

    def dispatch(budget):
        gateway.ask_input_limits = lambda: {ROUTE: {"prompt_budget": budget}} if budget is not None else {}
        request = {**_prepared(gateway, "HOST fictional instructions"), "access": "readonly",
                   "scope": {"root": str(workspace), "kind": "project"},
                   "_host_inputs": [{"path": str(fixture), "kind": "input", "type": "file"}]}
        staged = remote_workspace.staged_request(gateway, request, idempotency_key="mock-invocation")
        assert "_ordinary_ask_input" not in staged  # not part of the POST
        result.append({key: value for key, value in staged.items() if not key.startswith("_")})

    dispatch(None)
    wire, = result
    assert wire["prompt"] == f"{BRIEF}\n\n{ROWS} 🎨"
    assert "FICTIONAL_ROW" not in wire["instructions"]
    assert "REMOTE ENGINE" in wire["instructions"] and str(fixture) in wire["instructions"]
    exact = len(wire["prompt"]) + len(wire["instructions"])
    record_property("final_unicode_scalars", exact)
    record_property("prompt_unicode_scalars", len(wire["prompt"]))
    assert len(wire["prompt"]) + len("HOST fictional instructions") <= exact - 1
    dispatch(exact)
    assert result == [wire, wire] and calls == ["read", "read"]
    with pytest.raises(ClaudexorUnavailable) as refused:
        dispatch(exact - 1)  # pre-render text still fits; the actual mapped paths are what put the request over
    assert refused.value.code == "linked_rows_exceed_input_limit"
    assert f"the final request has {exact}" in str(refused.value)
    assert "room 41: 2 row(s), row:41@7 to row:41@8" in str(refused.value)
    assert "FICTIONAL_ROW" not in str(refused.value) and calls == ["read", "read"] and len(result) == 2


def test_an_ask_start_over_its_declared_limit_is_refused_before_anything_is_claimed_or_sent(tmp_path, monkeypatch):
    """Through the whole start: the refusal is typed and definitely unrun, no request reaches the engine and no
    invocation is left pending; with the limit lifted the same call starts and carries every row."""
    import ouroboros.tools.delegate as delegate

    _Emitter(monkeypatch)
    budget = {"value": 1}
    real = delegate.prepare_start_prompt

    def priced(ctx, request, gateway, *, selection, bindings):
        assert request["primaryHarness"] == ROUTE
        return real(ctx, request, _gateway({ROUTE: {"prompt_budget": budget["value"]}}),
                    selection=selection, bindings=bindings)

    monkeypatch.setattr(delegate, "prepare_start_prompt", priced)
    _select_transport_access(monkeypatch, "readonly")
    request, payload, _ctx, calls = _start(tmp_path, monkeypatch, acting=False, run_id="run-ask", prompt=BRIEF,
                                           start_kwargs={"mode": "ask"})
    assert request is None and calls == []
    assert payload["reason"] == "linked_rows_exceed_input_limit" and payload["definitely_unrun"] is True
    assert "room 41: 2 row(s)" in payload["detail"] and custody.pending_invocations(tmp_path) == []
    budget["value"] = 10 ** 6
    request, payload, _ctx, _calls = _start(tmp_path, monkeypatch, acting=False, run_id="run-ask", prompt=BRIEF,
                                            start_kwargs={"mode": "ask"})
    assert payload["status"] == "started" and request["prompt"] == f"{BRIEF}\n\n{ROWS}"


@pytest.mark.parametrize('carrier', ['auto', 'packet'])
def test_one_shot_ask_continue_does_not_borrow_the_ordinary_ask_budget_or_assume_retention(tmp_path, monkeypatch, carrier):
    import ouroboros.tools.delegate as delegate

    emitter, real = _Emitter(monkeypatch), delegate.prepare_start_prompt
    budget = {"value": 10 ** 6}

    def priced(ctx, request, gateway, *, selection, bindings):
        return real(ctx, request, _gateway({ROUTE: {"prompt_budget": budget['value']}}),
                    selection=selection, bindings=bindings)

    monkeypatch.setattr(delegate, 'prepare_start_prompt', priced)
    _select_transport_access(monkeypatch, 'readonly')
    predecessor, start, _ctx, _calls = _start(tmp_path, monkeypatch, acting=False, run_id='run-short', prompt=BRIEF,
                                              start_kwargs={'mode': 'ask'})
    assert start['status'] == 'started' and predecessor['prompt'].endswith(ROWS)
    _settle(tmp_path, 'run-short', 't-nanny-read')
    emitter.text, budget['value'] = LATER, 1
    resumed, result, _ctx, calls = _start(tmp_path, monkeypatch, acting=False, run_id='run-long', prompt='Go on.',
                                         start_kwargs={'mode': 'ask', 'continue_from': 'run-short',
                                                       'continue_carrier': carrier})
    assert result['status'] == 'started' and calls == [resumed]
    assert resumed['continueFrom'] == 'run-short' and resumed['continueCarrier'] == carrier
    assert LATER in resumed['prompt'] and 'FICTIONAL_ROW' not in resumed['instructions']
    assert emitter.asked[0] and emitter.asked[1] is None


def test_a_continuations_heads_join_its_prompt_beside_named_notes_on_an_ordinary_and_a_plan_turn():
    """``ContinuationStart.heads`` is what the instructions builder handed back: the prompt prints it once, before
    a named selection, and the working-notes line closes both; a turn holding neither is as it was."""
    from ouroboros import delegate_continuation as continuation
    from ouroboros.delegate_start_instructions import access_instruction, no_copy_binding_instruction
    from ouroboros.held_notes import HELPER_NOTE

    readonly = SimpleNamespace(access="readonly", investigation=False)
    access, heads, named = access_instruction("readonly"), "## Held knowledge notes\n\nFICTIONAL_HEAD", "## Named\n\nN"
    plan = continuation.ContinuationStart(facts={"thread_id": "t", "continuation_of": "r"}, prompt="answers", heads=[])
    assert continuation.with_run_binding(plan, readonly, "x", "/r") is plan
    turn = continuation.with_run_binding(plan._replace(heads=[heads]), readonly, "x", "/r", named_notes=named)
    assert turn.prompt == f"answers\n\n{access.strip()}\n\n{heads}\n\n{named}\n\n{HELPER_NOTE}"
    ordinary = continuation.ContinuationStart(facts={"continuation_of": "r", "workspace": "fresh"}, note="go on")
    bare = continuation.with_run_binding(ordinary, readonly, "", "/r").prompt
    assert bare.endswith("go on") and access + no_copy_binding_instruction("/r") in bare and HELPER_NOTE not in bare
    assert continuation.with_run_binding(ordinary._replace(heads=[heads]), readonly, "", "/r").prompt \
        == f"{bare}\n\n{heads}\n\n{HELPER_NOTE}"
    fresh = continuation.NO_CONTINUATION
    assert fresh.heads is None and continuation.with_run_binding(fresh, readonly, "x", "/r") is fresh
