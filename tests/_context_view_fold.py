"""One fold the way Main applies it and the views it folds, shared by the compact_context suites.

A suite that folds a view imports these from here, never from another test module
(docs/development/02-naming-and-boundaries.md); they came verbatim from ``tests/test_context_view_tool.py``.
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

from ouroboros.loop_round_limits import _CompactionRoundContext, _run_round_compaction
from ouroboros.tools.compact_context import _compact_context, record_context_view


def _source():
    return [{"role": "system", "content": "Full unchanged identity/books"},
            {"role": "user", "content": "Owner task"},
            {"role": "assistant", "tool_calls": [{"id": "read", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "read", "content": "Long exact evidence " * 200}]


def _context(tmp_path, ctx, schemas, monkeypatch, fit=lambda m,t: {"accepted": True}):
    from ouroboros import loop
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda *a, **k: None)
    registry = SimpleNamespace(_ctx=ctx, schemas=lambda: schemas)
    return _CompactionRoundContext(registry, tmp_path, tmp_path / "logs", "view-task", 1,
                                   None, lambda text: None, schemas, fit)


def _receipt(rows):
    """The view's receipt row and the view it closes; host producers may append rows after it."""
    index = next(i for i, row in enumerate(rows) if str(row.get("content")).startswith("[Context view receipt]"))
    return json.loads(rows[index]["content"].split("\n", 1)[1]), rows[:index]


def _own_call(call_id, arguments):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function",
            "function": {"name": "compact_context", "arguments": json.dumps(arguments)}}]}


def _fold(tmp_path, monkeypatch, ctx, view, call_id, *, arrivals=(), own=None, root=None, **selector):
    """One fold the way Main applies it: the mind's call on the view it saw, its result, the boundary. The view's
    newer rows stand for rounds between two calls, so a roster note an earlier fold held back is no longer held."""
    ctx._roster_held = False
    record_context_view(ctx, view, [])
    arguments = {"working_note": f"Note written by {call_id}.", **selector}
    response = _compact_context(ctx, **arguments)
    assert "requested" in response, response
    current = [*copy.deepcopy(view), own or _own_call(call_id, arguments),
               {"role": "tool", "tool_call_id": call_id, "content": response}, *arrivals]
    folded = _run_round_compaction(current, _context(root or tmp_path / call_id, ctx, [], monkeypatch))
    assert ctx._context_view_receipt["status"] == "applied", ctx._context_view_receipt
    return folded


def _calls(rows):
    return {call.get("id") for row in rows for call in row.get("tool_calls") or ()}


def _turn(call_id, *names):
    """One model turn calling ``names``, with every result; ``call_tool:<tool>`` reaches ``<tool>`` through the gateway."""
    calls = []
    for n, name in enumerate(names):
        outer, _, inner = name.partition(":")
        arguments = {"name": inner, "arguments": {"room_id": "1"}} if inner else {"path": f"{call_id}-{n}.py"}
        calls.append({"id": f"{call_id}-{n}", "type": "function",
                      "function": {"name": outer, "arguments": json.dumps(arguments)}})
    return [{"role": "assistant", "content": "", "tool_calls": calls},
            *({"role": "tool", "tool_call_id": call["id"], "content": f"result of {call['id']} " * 40} for call in calls)]


def _tool_units(view):
    from ouroboros.context_compaction import context_units, unit_kind

    return [unit for unit in context_units(view, scope="dialogue") if unit_kind(view, unit) == "tool"]
