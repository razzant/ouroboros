"""My human's Max, asked back by my own call from a Low the window took (#3343).

The first lowering stays as it was. Once I can act, ``compact_context`` ``view_address`` ``mode:max`` leaves one compact
wish for the recipient of the send whose view I saw: at once when asked alone, beside a fold only if the boundary applies
that fold. The next request decides it once (a start's own frame of Max on that very request, with the memory forms I
chose, must leave the work's room beside the whole reply reserve) and each attempt's send seam lets that Max go only while
its request is still bound for that recipient, as the request itself resolved it, and still leaves that room; else the
Low goes. What counts is what each request carried: the provider's payload, the mode its own attempt reports, the account
its target named, and how many requests reached the provider at all.
"""
from __future__ import annotations

from ouroboros.memory_view_job import canonical_view
import json
import math
import queue
import re
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import context, context_budget as cb, loop, usage_accounting as ua
from ouroboros.capability_evidence import utc_now_iso
from ouroboros.tools.compact_context import MAX_RETURN
from ouroboros.tools.registry import ToolRegistry
from tests import _native_model_testing as native
from tests._context_fit_fixtures import _built_with_map_parts

WINDOWS = {"primary": 1_000_000, "small": 300_000, "other": 400_000}
native_setup = native.setup  # the synthetic engine behind the real adapter and ledger, requested by parameter name


class _Quiet(str):
    """A giant fixture string whose repr stays short in a failure line (short controlled print on the receiver)."""

    def __repr__(self) -> str:
        return f"<{len(self)} chars>"


SHORT = _Quiet("A line of the shorter reading. " * 3_900)  # about 30,000 tokens, read first
LONG = _Quiet("One ordinary line of the long reading, used already. " * 6_000)  # about 80,000, read last
WEEK = "A settled week of the story. "
PAGE = _Quiet((WEEK * 600).strip())
NOTE = "Both readings are used; only their conclusion matters for the next independent step."
LATE = "The readings stand folded; this later note was written on an older view."
GROWTH = _Quiet("A host row a send adds after its request was prepared. " * 8_000)  # about 110,000 tokens
DONE = {"role": "assistant", "content": "Done."}
TASK = "authored-main"
TOLD = "[Context mode] My human's Max, which I asked back"
ELSEWHERE = "it was not bound for the connection and account I asked on"
UNPROVEN = "nothing proved it would reach the connection and account I asked on"
KEPT = ("[Context view] The memory forms I chose stand on this capture of my memory too, except these, which this "
        "capture does not take: ")
WORK = 75_000  # the work's room a start on small keeps, in the send seam's own cases (window tokens)
ROOM = WINDOWS["small"] - cb.MAIN_REPLY_RESERVE_TOKENS - WORK  # the largest request such a Max goes out at
# A saved connection, all of it fictitious: its synthetic credential binds the target (``bound_target_scope``).
SAVED = {"provider": "openai", "base_url": "https://small.example.invalid/v1", "api_key": "synthetic-key-a",
         "connection_document": "document:1:7"}


def call(name, arguments, identifier):
    """One assistant turn calling ``name`` with ``arguments``, as a provider returns it."""
    return {"role": "assistant", "content": "", "tool_calls": [{"id": identifier, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def _move(model, identifier="move"):
    return call("switch_model", {"model": model}, identifier)


def _view(identifier="view", **arguments):
    return call("compact_context", arguments, identifier)


def _fold(identifier="fold", *ask):  # keep_unit_ids=[] folds both readings
    return _view(identifier, working_note=NOTE, keep_unit_ids=[], **({"view_address": list(ask)} if ask else {}))


def _result(rows, identifier):
    return next(row["content"] for row in rows if row.get("tool_call_id") == identifier)


def _page(units):
    return next(unit["view_address"] for unit in units if str(unit.get("view_address", "")).startswith("F5:"))


def _pointer(address):
    return f"page; memory_read(node_id='{address.partition(':')[2]}')"


def _page_filling(window):
    """A page as long as all the input a start of ``window`` may hold (less the whole reply reserve and a root's work
    room, at the estimator's four characters a token): no Max or Low of such a start keeps it whole."""
    work = math.ceil(window / cb.RECLAIM_LOW_WATER_DIVISOR) * cb.start_room_levels("integrator")
    return _Quiet((WEEK * math.ceil((window - cb.MAIN_REPLY_RESERVE_TOKENS - work) * 4 / len(WEEK))).strip())


@pytest.fixture
def work(tmp_path, monkeypatch, request):
    """The real Main loop, tool boundary and source materializer, with no review, Safety or MCP, on a task whose Max (a
    Body Map of about 58,000 tokens) starts on a wide primary; ``small`` cannot hold it beside both readings. The
    provider resolves each request's target as a send does and gives every candidate to the call's own physical
    predicate first, as the ledger does before a dispatch, then announces the dispatch. Each target has a synthetic
    keyless binding (no credential, no endpoint), so its recipient's opaque scope names its model alone; ``dispatch``
    names the account a model's target carries, none by default; ``rotate`` an account its adapter checks first and,
    refused there, leaves for that one (an internal refusal it handles: ``handled``). ``sent`` holds what reached the
    provider with the mode its own attempt reports, ``refused`` the candidates refused before their bytes; ``page`` is
    the story's one sealed page (``PAGE``, or the test's own)."""
    from tests import _memory_view_context as source

    for key, value in (("OUROBOROS_CONTEXT_MODE", "max"), ("OUROBOROS_TASK_REVIEW_MODE", "off"),
                       ("OUROBOROS_SAFETY_MODE", "off"), ("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "off"),
                       ("OUROBOROS_MAX_ROUNDS", "12"), ("MCP_ENABLED", "false")):
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(loop, "_maybe_inject_finalization_nudges", lambda *_args: False)
    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    registry._ctx.repo_dir.mkdir()
    f = SimpleNamespace(registry=registry, ctx=registry._ctx, incoming=queue.Queue(), events=queue.Queue())
    f.page = getattr(request, "param", PAGE)
    monkeypatch.setenv("OUROBOROS_MODEL", "primary")
    monkeypatch.setattr(loop.LLMClient, "available_models", lambda *_: list(WINDOWS))
    monkeypatch.setattr(context, "_context_fit_route", lambda task, **_kw: (
        {"model": task["model"], "provider": "openrouter", "base_url": "", "use_local": False},
        SimpleNamespace(status="confirmed", stale=False, window_tokens=WINDOWS[task["model"]], ts=utc_now_iso(),
                        route_fp=f"{task['model']}-route", source="local_health")))
    world = source.world

    def storied(root):  # one sealed page of the story: a form of my memory I can choose
        from ouroboros.chronicle_store import ChronicleStore
        from tests._chronicle_pages import _page as page

        env, memory, rooms = world(root)
        ChronicleStore(memory.drive_root).ensure_activated()
        page(memory.drive_root, "1", 10, 11, text=f.page)
        return env, memory, rooms

    monkeypatch.setattr(source, "world", storied)
    _core, build = _built_with_map_parts(tmp_path / "source", monkeypatch, headings=230,
                                         body="Its facts in detail. " * 48, ratio=1)
    f.ctx.task_id, f.ctx.task_attempt, f.ctx.budget_drive_root = TASK, 1, f.ctx.drive_root
    f.schemas, f.sent, f.refused, f.dispatch, f.rotate, f.handled = [], [], [], {}, {}, []
    f.tokens = lambda _kwargs: 100  # the input an answer reports: by default no count of these bytes, so no anchor

    def plan_on(model, preferred="max"):  # a new capture: its start fit has seen no choice of mine
        return replace(build(WINDOWS[model], preferred=preferred, tool_schemas=[]), model=model, provider="openrouter",
                       start_reasoning_effort="medium")

    def start(preferred="max"):
        monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", preferred)
        f.plan = f.ctx.context_fit_plan = plan_on("primary", preferred)
        f.messages = [*f.plan.messages_for(f.plan.initial_mode),
                      call("read_file", {"path": "short.txt"}, "short"),
                      {"role": "tool", "tool_call_id": "short", "content": SHORT},
                      call("read_file", {"path": "long.txt"}, "long"),
                      {"role": "tool", "tool_call_id": "long", "content": LONG},
                      {"role": "assistant", "content": "I have read and used both."},
                      {"role": "user", "content": "Continue on the next independent step."}]
        if preferred == "max":
            from ouroboros.context_measurement import estimate_context_prompt_tokens
            from ouroboros.tool_policy import initial_tool_schemas

            # The unfolded Max must exceed the small route's input room, regardless of which tools stand at start.
            # Pad only the reading the agent folds; the Low map still fits, and the folded Max's cost is unchanged.
            raw = estimate_context_prompt_tokens(f.messages, initial_tool_schemas(registry, context_mode="max"),
                                                 provider="openrouter", reasoning_effort="medium")
            pad = WINDOWS["small"] - cb.MAIN_REPLY_RESERVE_TOKENS + 8_000 - raw
            if pad > 0:
                reading = next(row for row in f.messages if row.get("tool_call_id") == "long")
                reading["content"] = _Quiet(LONG + "abcd" * pad)
        return f

    def run_on(registry, messages, replies):
        from ouroboros.llm_attempt import _attempt_request, _physical_candidate
        from ouroboros.model_send_seal import persist_physical_candidate
        from ouroboros.physical_attempt_context import dispatched

        replies, first = iter(replies), len(f.sent)

        class Provider:
            def default_model(self):  # Main as Settings name it, whatever model acts
                return "primary"

            def chat(self, **kwargs):
                ua.adopt_physical_attempt_capture(None)
                candidate = _physical_candidate({key: kwargs[key] for key in ("messages", "tools", "model")})
                target = {"provider": "openai", "usage_model": kwargs["model"], "keyless": True,  # the synthetic binding
                          **({"dispatch_account": f.dispatch[kwargs["model"]]} if kwargs["model"] in f.dispatch else {})}
                request = _attempt_request(target, candidate)  # the recipient as this very request resolved it
                attempt = f"authored-send-{len(f.sent) + len(f.refused) + 1}"
                predicate = ua.current_physical_attempt_predicate()
                rotated = f.rotate.pop(kwargs["model"], None)
                if rotated and predicate is not None and predicate(_attempt_request(
                        {**target, "dispatch_account": rotated}, candidate)) is False:
                    f.handled.append(rotated)  # refused before its bytes and handled by the adapter: the call goes on
                if predicate is not None and predicate(request) is False:  # before its bytes, as the ledger refuses
                    f.refused.append(request.physical_context)
                    raise ua.PhysicalAttemptPreconditionFailed("physical candidate precondition rejected dispatch",
                                                               attempt_id=attempt)
                persisted = persist_physical_candidate(registry._ctx.drive_root, task_id=TASK, attempt_id=attempt,
                                                       candidate=candidate, candidate_facts={})
                facts = dict(candidate_manifest_ref=persisted["manifest_ref"], physical_context=request.physical_context,
                             candidate_raw_sha256=request.candidate_raw_sha256,
                             candidate_raw_size_bytes=request.candidate_raw_size_bytes,
                             candidate_context_sha256=request.candidate_context_sha256,
                             candidate_context_size_bytes=request.candidate_context_size_bytes)
                dispatched(ua.PhysicalAttemptCapture(attempt, request.model, request.provider, "dispatched",
                                                     "canonical_json_v1", **facts))
                rows, fit = deepcopy(kwargs["messages"]), request.physical_context
                told = next(
                    match.group(1)
                    for row in reversed(rows)
                    if str(row.get("content")).startswith("[CONTEXT_FACTS]")
                    and (match := re.search(r"\| mode ([^|]+?) \|", str(row["content"])))
                )
                f.sent.append(SimpleNamespace(model=kwargs["model"], route=fit.route_fp, mode=fit.rendered_mode,
                                              profile=fit.profile, account=getattr(fit, "dispatch_account", ""),
                                              rows=rows, system=rows[0], text=json.dumps(rows[1:], ensure_ascii=False),
                                              told=told))
                reply, state = next(replies), "settled"
                try:
                    message = reply(kwargs) if callable(reply) else deepcopy(reply)
                except Exception as error:  # a request that never left, or whose answer was lost, says so itself
                    state = getattr(error, "attempt_state", state)
                    error.physical_attempt_capture = ua.PhysicalAttemptCapture(
                        attempt, request.model, request.provider, state, "canonical_json_v1", **facts)
                    raise
                finally:  # an answer and a refusal both settle their attempt, as the ledger does
                    ua.adopt_physical_attempt_capture(ua.PhysicalAttemptCapture(
                        attempt, request.model, request.provider, state, "canonical_json_v1", **facts))
                return message, {"prompt_tokens": f.tokens(kwargs), "completion_tokens": 10, "cost": 0.0, "provider": "openai"}

        loop.run_llm_loop(messages=messages, tools=registry, llm=Provider(), initial_effort="medium",
                          drive_logs=registry._ctx.drive_root / "logs", drive_root=registry._ctx.drive_root,
                          emit_progress=lambda *_a, **_kw: None, incoming_messages=f.incoming, task_id=TASK,
                          event_queue=f.events)
        return f.sent[first:]

    f.start, f.plan_on, f.run_on = start, plan_on, run_on
    f.sends = lambda *replies: run_on(f.registry, f.messages, replies)
    yield f
    ua.adopt_physical_attempt_capture(None)


@pytest.mark.parametrize("asked", [True, False])
def test_my_ask_decides_the_next_request_and_without_it_the_low_and_its_room_stay(work, asked):
    """The first lowering is the window's, as it was: the move to small sends Low with both readings. Then one fold;
    asked beside it, the very next request is my human's Max, the system row the start sent byte for byte and the mode
    its attempt reports; unasked, the next request is the Low already sent, folded, its room left free. That route's
    target names Auto, no profile: the ask is held to that witness and nothing establishes an account behind it. One
    provider call per request; nothing is refused or sent twice."""
    work.dispatch["small"] = "auto"
    start, moved, folded = work.start().sends(_move("small"), _fold("fold", *([MAX_RETURN] if asked else [])), DONE)
    assert (start.model, start.mode, start.told) == ("primary", "max", "max") and LONG in start.text and SHORT in start.text
    assert (moved.model, moved.route, moved.mode, moved.profile, moved.account) == (
        "small", "small-route", "low", "task_local_low", "auto")
    assert moved.told.startswith("low for this window") and moved.system != start.system
    assert LONG in moved.text and SHORT in moved.text and TOLD not in moved.text
    assert (folded.model, folded.account) == ("small", "auto") and NOTE in folded.text and LONG not in folded.text
    assert TOLD not in folded.text and work.refused == [] and len(work.sent) == 3
    if asked:
        assert (folded.mode, folded.profile, folded.told, folded.system) == ("max", "owner_max", "max", start.system)
        assert work.ctx.active_context_mode == "max" and work.ctx.context_fit_plan.initial_mode == "max"
        assert "Max asked back with it, only if it applies" in _result(folded.rows, "fold")
    else:
        assert (folded.mode, folded.profile, folded.told, folded.system) == ("low", "task_local_low", moved.told, moved.system)
        assert work.ctx.active_context_mode == "low"
    assert getattr(work.ctx, "_max_wish", None) is None


def test_unbound_claudexor_auto_sends_the_folded_low_when_max_is_asked(work, monkeypatch):
    """An optional Max cannot discard a valid fold when Auto has no confirmed recipient."""
    from ouroboros import llm_attempt
    from ouroboros.context_compaction import _capsule_metadata

    attempt_request = llm_attempt._attempt_request

    def request(target, payload, **kwargs):
        if target.get("dispatch_account") == "auto":
            # The fake provider otherwise labels all captures as keyless OpenAI.
            target = {**target, "provider": "claudexor", "keyless": False}
        return attempt_request(target, payload, **kwargs)

    monkeypatch.setattr(llm_attempt, "_attempt_request", request)
    work.dispatch["small"] = "auto"
    wide, moved, folded = work.start().sends(_move("small"), _fold("fold", MAX_RETURN), DONE)

    assert (wide.mode, wide.profile) == ("max", "owner_max")
    assert (moved.model, moved.mode, moved.profile, moved.account) == ("small", "low", "task_local_low", "auto")
    assert LONG in moved.text and SHORT in moved.text
    assert (folded.model, folded.mode, folded.profile, folded.account) == ("small", "low", "task_local_low", "auto")
    assert folded.told.startswith("low for this window")
    assert any((meta := _capsule_metadata(row)[1]) and meta.get("authorship") == "actor"
               and NOTE in row["content"][0]["text"] for row in folded.rows)
    assert LONG not in folded.text and SHORT not in folded.text
    assert len(work.sent) == 3 and work.refused == []


def test_an_ask_max_cannot_hold_leaves_the_low_says_why_and_is_spent(work):
    """Alone, beside both readings, Max does not hold with the work's room and the whole reply reserve: that request
    stays the Low already sent and a host line says why with the host's numbers. The ask is answered there: a later
    fold leaves its room free, still in Low, until I ask again."""
    _start, moved, alone, later = work.start().sends(_move("small"), _view("alone", view_address=[MAX_RETURN]),
                                                    _fold("later"), DONE)
    assert _result(alone.rows, "alone").startswith("Max asked back: my next request on my own route decides it once")
    assert "Going to another recipient than this view's spends the ask" in _result(alone.rows, "alone")
    assert (alone.mode, alone.profile, alone.system) == ("low", "task_local_low", moved.system)
    assert TOLD in alone.text and "is not taken on this request" in alone.text and "the window holds 300,000" in alone.text
    assert LONG in alone.text and SHORT in alone.text  # nothing of mine was folded to make it fit
    assert (later.mode, later.system) == ("low", moved.system) and NOTE in later.text and LONG not in later.text
    assert getattr(work.ctx, "_max_wish", None) is None and work.refused == []


def test_the_send_seam_sends_the_low_fold_when_the_final_request_no_longer_leaves_the_room(work, monkeypatch):
    """Max held on the request the round prepared. A row the send then added (here a long capability notice, as the
    dispatch adds one) leaves the final request without the work's room beside the whole reply reserve: that candidate
    is refused before its bytes and the Low fold goes once in its place, carrying the same rows and a host line that
    says why. One request reaches the provider; nothing replays the refused one."""
    from ouroboros import capability_breakage

    added, original = [], capability_breakage.append_change_row

    def growing(ctx, *args, **kwargs):  # once, and only beside the Max this round prepared (``unsent_max``)
        if getattr(ctx, "unsent_max", None) is not None and not added:
            added.append(ctx.messages.append({"role": "user", "content": GROWTH}))
            return True
        return original(ctx, *args, **kwargs)

    monkeypatch.setattr(capability_breakage, "append_change_row", growing)
    _start, moved, sent = work.start().sends(_move("small"), _fold("fold", MAX_RETURN), DONE)
    assert [physical.rendered_mode for physical in work.refused] == ["max"] and len(added) == 1
    assert (sent.model, sent.route, sent.mode, sent.profile) == ("small", "small-route", "low", "task_local_low")
    assert sent.told.startswith("low for this window") and sent.system == moved.system
    assert GROWTH.strip() in sent.text and NOTE in sent.text and LONG not in sent.text
    assert TOLD in sent.text and "did not go on this attempt: as it went out it needed" in sent.text
    assert getattr(work.ctx, "_max_wish", None) is None and work.ctx.active_context_mode == "low"


@pytest.mark.parametrize("change", ["account", "route"])
def test_an_ask_goes_only_to_the_recipient_of_the_view_i_saw(work, change):
    """I ask beside a fold on small, its target naming a saved connection's revision. The next request resolves another
    recipient: the same model whose connection was saved again (another revision), or another route my same call moved
    the work to. The Max that request prepared is refused at its send seam before its bytes, as the request itself
    resolved its target, and the Low fold goes once in its place, told why; that recipient may ask itself."""
    work.dispatch["small"] = "api:small#rev-1"

    def resaved(_kwargs):  # the owner saves the connection again while I answer: a new revision, the same model
        work.dispatch["small"] = "api:small#rev-2"
        return _fold("fold", MAX_RETURN)

    both = {"role": "assistant", "content": "", "tool_calls": [
        _fold("fold", MAX_RETURN)["tool_calls"][0], _move("other")["tool_calls"][0]]}
    _start, moved, sent = work.start().sends(_move("small"), resaved if change == "account" else both, DONE)
    assert moved.account == "api:small#rev-1"
    assert (sent.model, sent.account) == (("small", "api:small#rev-2") if change == "account" else ("other", ""))
    assert [physical.rendered_mode for physical in work.refused] == ["max"]
    assert (sent.mode, sent.profile) == ("low", "task_local_low") and sent.told.startswith("low for this window")
    assert NOTE in sent.text and LONG not in sent.text
    assert TOLD in sent.text and "did not go on this attempt: it was not bound for the connection and account I asked on" in sent.text
    assert getattr(work.ctx, "_max_wish", None) is None and work.ctx.active_context_mode == "low"


def test_a_fold_the_boundary_rejects_asks_for_nothing(work):
    """A fold written on an older inspected view after another fold already rewrote it is rejected at the boundary
    (``binding_mismatch``). The Max I asked beside it is not asked separately: the next request stays in that Low, its
    room free, and a host line says the fold it came with was not applied."""
    seen = {}

    def fold_once(kwargs):  # the inspected revision I keep, and a fold on the newer view
        seen["revision"] = json.loads(_result(kwargs["messages"], "look"))["view_revision"]
        return _fold("first")

    def on_the_older_view(_kwargs):
        return _view("stale", working_note=LATE, keep_unit_ids=[], expected_view_revision=seen["revision"],
                     view_address=[MAX_RETURN])

    *_sent, once, after = work.start().sends(_move("small"), _view("look", inspect=True), fold_once,
                                             on_the_older_view, DONE)
    assert (once.mode, after.mode, after.profile) == ("low", "low", "task_local_low")
    assert work.ctx._context_view_receipt["status"] == "binding_mismatch"
    assert NOTE in after.text and after.text.count(LATE) == 1  # only in the call I wrote: no note of it stands
    assert TOLD in after.text and "is not asked: the fold it came with was not applied (binding_mismatch)" in after.text
    assert getattr(work.ctx, "_max_wish", None) is None and work.refused == []


def test_a_fold_i_queue_after_my_ask_alone_carries_that_ask(work):
    """I ask Max back alone, then fold in the same turn: the ask rides that fold, as one beside it does, so the two are
    decided together. Here the fold, written on an older inspected view, is rejected at the boundary: the ask is not
    asked either, nothing decides Max on the unfolded view, and the next request stays in that Low, a host line saying
    why."""
    seen = {}

    def fold_once(kwargs):  # the inspected revision I keep, and a fold on the newer view
        seen["revision"] = json.loads(_result(kwargs["messages"], "look"))["view_revision"]
        return _fold("first")

    def ask_then_fold_on_the_older_view(_kwargs):
        stale = _view("stale", working_note=LATE, keep_unit_ids=[], expected_view_revision=seen["revision"])
        return {"role": "assistant", "content": "", "tool_calls": [
            _view("alone", view_address=[MAX_RETURN])["tool_calls"][0], stale["tool_calls"][0]]}

    *_sent, once, after = work.start().sends(_move("small"), _view("look", inspect=True), fold_once,
                                             ask_then_fold_on_the_older_view, DONE)
    assert _result(after.rows, "alone").startswith("Max asked back") and "only if it applies" in _result(after.rows, "stale")
    assert (once.mode, after.mode, after.profile) == ("low", "low", "task_local_low")
    assert work.ctx._context_view_receipt["status"] == "binding_mismatch"
    assert TOLD in after.text and "is not asked: the fold it came with was not applied (binding_mismatch)" in after.text
    assert "is not taken on this request" not in after.text
    assert getattr(work.ctx, "_max_wish", None) is None and work.refused == []


@pytest.mark.parametrize("order", ["plain_replacement", "ask_with_replacement", "ask_after_replacement"])
def test_a_replaced_fold_does_not_lend_its_max_ask(work, order):
    """Two valid folds in one tool batch, only the replacement applies. Its own ask (or a new one after it)
    can take Max; the ask attached to the overwritten fold cannot."""
    from ouroboros.context_compaction import context_units, unit_kind

    first = _view("first", working_note=LATE, keep_unit_ids=[], view_address=[MAX_RETURN])
    final = _fold("replacement", *([MAX_RETURN] if order == "ask_with_replacement" else []))
    tools = first["tool_calls"] + final["tool_calls"]
    if order == "ask_after_replacement":
        tools += _view("separate", view_address=[MAX_RETURN])["tool_calls"]
    _start, moved, after = work.start().sends(
        _move("small"), {"role": "assistant", "content": "", "tool_calls": tools}, DONE)
    assert moved.mode == "low" and work.ctx._context_view_receipt["status"] == "applied"
    capsules = [after.rows[unit.start]["content"][0]["text"] for unit in context_units(after.rows, scope="dialogue")
                if unit_kind(after.rows, unit) == "capsule"]
    assert any(NOTE in text for text in capsules) and all(LATE not in text for text in capsules)
    assert SHORT not in after.text and LONG not in after.text
    assert work.refused == [] and getattr(work.ctx, "_max_wish", None) is None
    if order == "plain_replacement":
        assert after.mode == "low" and TOLD not in after.text
        assert "without its Max ask" in _result(after.rows, "replacement")
    else:
        assert after.mode == "max"


def test_my_humans_own_low_has_no_max_to_ask_back(work):
    _start, moved, asked, alone = work.start("low").sends(
        _move("small"), _fold("ask", MAX_RETURN), _view("alone", view_address=[MAX_RETURN]), DONE)
    for send in (moved, asked, alone):
        assert (send.model, send.mode, send.profile, send.told) == ("small", "low", "owner_low", "low")
        assert LONG in send.text and TOLD not in send.text
    for rows, identifier in ((asked.rows, "ask"), (alone.rows, "alone")):
        assert "my human's mode is Low. Current context is unchanged." in _result(rows, identifier)
    assert getattr(work.ctx, "_max_wish", None) is None


@pytest.mark.parametrize("asked", [True, False], ids=["asked", "unasked"])
def test_a_cold_restore_brings_my_forms_and_my_ask_to_the_new_context(work, tmp_path, monkeypatch, asked):
    """A planned restart parks the work at its owner wait (``wait_after_tools`` writes the continuation; this process
    then ends) right after I asked Max back alone, or after a look that asks nothing. The restored process builds a new
    task context and a new capture, whose start fit never saw my choices, and resumes through the ordinary handoff
    (``load_owner_wait`` -> ``resume_native_loop`` -> ``rebind_restored_route``), which first replays the forms I chose
    on that capture (``restored_selection``): one it does not take is named once and leaves my list. The route's fit
    then walks that capture pricing each cut with those forms (``FormReplay``), as a start of mine would. Its first
    request then decides the ask on that plan: Max, with the page I chose still at its address; unasked, the Low the
    window took, with that same form. The readings I folded stay at their checkpoint, and restoring one from it brings
    its exact text back. One provider call per request."""
    from ouroboros.context_fit import ContextFitPlan
    from ouroboros.owner_wait import set_owner_wait
    from ouroboros.task_results import write_task_result

    walks, reproject = [], ContextFitPlan.reproject_for_route

    def walked(plan, *args, **kwargs):  # each route fit's walk and the forms it prices with, run as it is
        walks.append(getattr(kwargs.get("choose_level"), "forms", None))
        return reproject(plan, *args, **kwargs)

    monkeypatch.setattr(ContextFitPlan, "reproject_for_route", walked)
    w, pages, refs, parked, retired = work.start(), [], {}, {}, "F5:retired-page"
    mode, profile = ("max", "owner_max") if asked else ("low", "task_local_low")

    class Restart(Exception):
        """The planned restart ends this process while it waits."""

    def park(ctx, checkpoint):  # the worker keeps the wait it parks at, then this process ends
        set_owner_wait(ctx.drive_root, TASK, {**checkpoint, "state": "waiting"})
        parked.update(checkpoint)
        raise Restart

    def look_then_fold(kwargs):  # the page form I choose and the exact source of the shorter reading
        inspected = json.loads(_result(kwargs["messages"], "look"))
        pages.append(_page(inspected["units"]))
        unit = next(unit for unit in inspected["units"] if unit.get("kind") == "tool")
        refs.update(checkpoint_ref=inspected["restore_checkpoint"], unit_id=unit["unit_id"], raw_sha256=unit["raw_sha256"])
        return _fold("fold", pages[-1])

    def then_wait(_kwargs):  # my ask alone or a look, and a question to my human that waits for the answer
        w.ctx._owner_wait_requested = "q-restart"
        w.ctx._view_forms = [*w.ctx._view_forms, retired]  # a form an older capture showed: no page of the new one
        return _view("ask", view_address=[MAX_RETURN]) if asked else _view("again", inspect=True)

    write_task_result(w.ctx.drive_root, TASK, "running")
    w.ctx.owner_wait_callback = park
    with pytest.raises(Restart):
        w.sends(_move("small"), _view("look", inspect=True), look_then_fold, then_wait)
    folded = w.sent[-1]
    assert (folded.mode, folded.profile) == ("low", "task_local_low") and parked.get("wait_id")
    assert _pointer(pages[0]) in json.dumps(folded.system) and PAGE not in json.dumps(folded.system)
    assert SHORT not in folded.text and LONG not in folded.text

    registry = ToolRegistry(repo_dir=tmp_path / "restored", drive_root=w.ctx.drive_root)
    registry._ctx.repo_dir.mkdir()
    restored = registry._ctx
    restored.task_id, restored.task_attempt, restored.budget_drive_root = TASK, 1, w.ctx.drive_root
    restored.task_model_override = "small"
    restored.context_fit_plan = w.plan_on("small")
    assert PAGE in json.dumps(restored.context_fit_plan.projection("max").system_message())  # the capture lost my form
    restored.owner_wait_resume = {**parked, "restart_transaction_id": "confirmed"}
    restored.owner_wait_callback = lambda *_: "answer"
    before = len(walks)
    first, second = w.run_on(registry, [], [
        lambda _kwargs: call("compact_context", {"restore_unit_refs": [refs]}, "restore"), DONE])
    assert tuple(pages) in walks[before:]  # the restore's own fit walked with the forms it kept
    assert (first.model, first.route, first.mode, first.profile) == ("small", "small-route", mode, profile)
    assert first.told == "max" if asked else first.told.startswith("low for this window")
    assert _pointer(pages[0]) in json.dumps(first.system) and PAGE not in json.dumps(first.system)
    assert "continued from its saved owner wait" in first.text and NOTE in first.text
    assert f"{KEPT}{retired}." in first.text and first.text.count(KEPT) == 1 and TOLD not in first.text
    assert SHORT not in first.text and LONG not in first.text
    assert (second.mode, second.profile) == (mode, profile) and "A line of the shorter reading." in second.text
    assert LONG not in second.text and second.text.count(KEPT) == 1 and w.refused == []
    assert getattr(restored, "_max_wish", None) is None and restored.active_context_mode == mode
    assert restored._view_forms == pages


def test_bound_for_names_the_opaque_binding_of_the_target_its_own_request_resolved():
    """The recipient a request names is the opaque binding of the physical target it resolved (``recipient_scope``:
    ``context_window.bound_target_scope``, as its window observations are scoped) beside the account it names: another
    credential, endpoint or named account is another recipient; a window measurement's earlier key
    (``window_observation_fp``) takes no part, nor a document saved again with the same key and endpoint. No key or URL
    is in it. The local runtime binds keyless. On Claudexor the target names none, pinned or Auto: a pinned profile may be
    signed in to another account under the same name, and Auto picks the account only as the send goes (an answer's own
    row names one, below). A target nothing binds names none (``[]``), which matches no ask: ``max_recipient`` refuses an
    ask on a view whose send named none and holds any other to that recipient. Fictitious targets only: equality and
    refusal, nothing sent."""
    from ouroboros.tools.compact_context import bound_for, max_recipient

    asked = bound_for(_request(1, window_observation_fp="scope-a"))
    assert asked and asked == bound_for(_request(1, window_observation_fp="scope-b"))
    assert asked == bound_for(_request(1, target={**SAVED, "connection_document": "document:1:8"}))
    for moved in ({"api_key": "synthetic-key-b"}, {"base_url": "https://other.example.invalid/v1"},
                  {"dispatch_account": "api:small#rev-1"}):
        assert bound_for(_request(1, target={**SAVED, **moved})) != asked
    assert not any(SAVED["api_key"] in part or "example.invalid" in part for part in asked)
    assert bound_for(_request(1, target={"provider": "openai", "base_url": SAVED["base_url"]})) == []
    local = {"provider": "local", "resolved_model": "local-model"}
    assert bound_for(_request(1, target=local)) == bound_for(_request(1, target=dict(local))) != []
    engine = {"provider": "claudexor", "usage_model": "claudexor::fictitious=model"}
    for policy in ("pin:p1", "auto", ""):
        assert bound_for(_request(1, target={**engine, "dispatch_account": policy}, window_observation_fp="scope-a",
                                  window_witness_bound=True)) == []
    plan = SimpleNamespace(core=SimpleNamespace(memory_view=object()), core_sha256="capture", window_basis="",
                           preferred_mode="max")
    seen = {"memory_core_sha256": "capture", "memory_mode": "low"}
    assert max_recipient({**seen, "recipient": asked}, plan, "low") == ({"sent": asked}, "")
    wish, why = max_recipient({**seen, "recipient": []}, plan, "low")
    assert wish is None and "on Claudexor only an answer to it names one" in why


def test_a_gigachat_recipient_is_bound_by_the_token_its_client_is_built_with(monkeypatch):
    """GigaChat's client is built with its effective access token beside its key, user and password (``llm_gigachat``,
    ``credential_refusal.gigachat_effective_access_token``): the built-in connection's comes from the environment, a
    target's own field outranks that even where empty, and it never reaches a named connection. The same token is part of
    the recipient: another one is another recipient, a connection authorized by the token alone names one, and where the
    client is built with none a changed environment changes nothing. Digested like every credential, none stands in clear."""
    from ouroboros.tools.compact_context import bound_for

    bare = {"provider": "gigachat", "base_url": "https://giga.example.invalid/api/v1"}
    keyed, seen = {**bare, "api_key": "synthetic-key-a"}, []
    for token in ("synthetic-token-a", "synthetic-token-b"):
        monkeypatch.setenv("GIGACHAT_ACCESS_TOKEN", token)
        seen.append([bound_for(_request(1, target=target)) for target in (
            bare, keyed, {**keyed, "access_token": ""}, {**keyed, "connection": "named"})])
        assert all(seen[-1]) and token not in json.dumps(seen[-1])
    (*built_with_a, without_a, named_a), (*built_with_b, without_b, named_b) = seen
    assert all(one != other for one, other in zip(built_with_a, built_with_b))
    assert without_a == without_b == named_a == named_b


@pytest.mark.parametrize("work", [_page_filling(WINDOWS["small"])], indirect=True, ids=["a_page_no_start_there_holds"])
def test_a_stepped_down_start_never_sends_a_max_labeled_low(work):
    """Where the start's own Max frame already lowered for the window, the ask stays Low: the request carries the Low
    frame it already sent, not that start's Low story under a Max label. With the ordinary page this very ask takes Max
    (the first test). Here my story's page fills all a start on small may hold: that frame still lowers with both readings
    folded, and its Low shows the page by its opening alone. The whole Map beside a story so cut would leave the work's
    room and the whole reply reserve, so by that room alone it would go as a Max the window took my telling from."""
    start, moved, decided = work.start().sends(_move("small"), _fold("fold", MAX_RETURN), DONE)
    whole, low, detail = json.dumps(start.system), json.dumps(moved.system), "Its facts in detail."  # the Map's own text
    assert (start.model, start.mode) == ("primary", "max") and work.page in whole and detail in whole
    assert (moved.model, moved.mode, moved.profile) == ("small", "low", "task_local_low")
    assert LONG in moved.text and SHORT in moved.text and work.page not in low and detail not in low
    assert NOTE in decided.text and LONG not in decided.text and SHORT not in decided.text  # the ask's own fold applied
    assert (decided.model, decided.mode, decided.profile) == ("small", "low", "task_local_low")
    assert decided.system == moved.system and decided.told.startswith("low for this window")
    assert TOLD in decided.text and "is not taken on this request" in decided.text
    # The start's own reason: all but my memory fits there, the Map whole; with my shortest telling beside it, it does not.
    assert f"(cause: memory), and the window holds {WINDOWS['small']:,}" in decided.text
    assert not getattr(work.ctx, "_view_forms", None) and work.refused == [] and len(work.sent) == 3
    assert getattr(work.ctx, "_max_wish", None) is None and work.ctx.active_context_mode == "low"


def test_an_existing_form_is_never_dropped_for_its_price(work, monkeypatch):
    """A form this capture shows is applied to the trial Max and fitted together with the rest, never refused for its
    own price. Here the estimator is told the folded candidate is enormous (a synthetic control of the pricing seam
    only; the boundary accepts an authored selection advisory and the send measures the real bytes): the base Max still
    fits, so a per-form price refusal would send the base without my form and strike it from my selection. The ask must
    instead carry the form I chose, named nowhere as absent."""
    from ouroboros import context_fit as cf

    pages, real = [], cf._request_tokens

    def look_then_fold(kwargs):
        inspected = json.loads(_result(kwargs["messages"], "look"))
        pages.append(_page(inspected["units"]))
        return _fold("fold", pages[-1], MAX_RETURN)

    def priced(system, *args, **kwargs):
        text = system if isinstance(system, str) else json.dumps(system, ensure_ascii=False)
        return 10**9 if pages and _pointer(pages[0]) in text else real(system, *args, **kwargs)

    monkeypatch.setattr(cf, "_request_tokens", priced)
    _start, _moved, _looked, decided = work.start().sends(
        _move("small"), _view("look", inspect=True), look_then_fold, DONE)
    assert (decided.mode, decided.profile) == ("max", "owner_max")
    assert _pointer(pages[0]) in json.dumps(decided.system) and PAGE not in json.dumps(decided.system)
    assert work.ctx._view_forms == pages  # my choice stands; nothing was struck for its price
    assert "which this capture does not take" not in decided.text and work.refused == []


@pytest.mark.parametrize("work", [_page_filling(WINDOWS["small"])], indirect=True, ids=["a_page_only_my_chosen_form_holds"])
def test_my_chosen_page_form_lets_the_ask_take_max(work):
    """The same page that alone fills all a start on small may hold (the negative control above stays Low without a
    chosen form). Here I inspect, choose that page's form beside the fold and ask Max back: the accepted fold plus the
    ask must price the form I already chose in the start's own Max frame, so the very next request really carries the
    detailed Map, my pointer instead of the page, the note and everything mandatory — not a Low story under a Max label.
    One provider call per request; nothing refused."""
    pages = []

    def look_then_fold(kwargs):
        inspected = json.loads(_result(kwargs["messages"], "look"))
        pages.append(_page(inspected["units"]))
        return _fold("fold", pages[-1], MAX_RETURN)

    start, moved, _looked, decided = work.start().sends(
        _move("small"), _view("look", inspect=True), look_then_fold, DONE)
    assert (start.model, start.mode) == ("primary", "max") and work.page in json.dumps(start.system)
    assert (moved.model, moved.mode, moved.profile) == ("small", "low", "task_local_low")
    assert (decided.model, decided.mode, decided.profile, decided.told) == ("small", "max", "owner_max", "max")
    system = json.dumps(decided.system)
    assert _pointer(pages[0]) in system and work.page not in system and "Its facts in detail." in system
    assert decided.system != moved.system and NOTE in decided.text
    assert LONG not in decided.text and SHORT not in decided.text
    assert f"{TOLD} with compact_context mode:max, is not taken on this request:" not in decided.text
    assert f"{TOLD} with compact_context mode:max, did not go on this attempt:" not in decided.text
    assert work.ctx._view_forms == pages and work.refused == [] and len(work.sent) == 4
    assert getattr(work.ctx, "_max_wish", None) is None and work.ctx.active_context_mode == "max"


# The seams below, each on its own: a candidate as the send builds it (fictitious connection and account, no profile
# and no network), the ledger's facts as captures, and a call's prepared Max with the view seams it reaches recorded.


def _physical(**fields):
    """A Max candidate's measured context on small (a fictitious route and round, no window record)."""
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    return PhysicalAttemptContext(**{
        "profile": "owner_max", "rendered_mode": "max", "measurement_basis": "cold_estimate", "route_fp": "small-route",
        "round_id": "r1", "target_total_tokens": None, "capacity_total_tokens": WINDOWS["small"],
        "context_target_miss": False, "automatic_pass_used": False, "measurement_density": 1.0,
        "response_reserve_tokens": cb.MAIN_REPLY_RESERVE_TOKENS, **fields})


def _request(size, sha="max-1", *, mode="max", target=None, row="", **fields):
    """One final candidate of ``size`` estimator tokens, bound as ``llm_attempt._attempt_request`` binds it: the account
    its target names and the opaque binding of that target (``SAVED`` unless given), on Claudexor the ``row`` a Max seeks
    where its final messages carry it (``llm_claudexor._accounted_request``)."""
    from ouroboros.llm_attempt import recipient_scope
    from ouroboros.physical_attempt_context import with_dispatch_account
    from ouroboros.usage_accounting import AttemptRequest

    target = SAVED if target is None else target
    physical = _physical(rendered_mode=mode, profile="owner_max" if mode == "max" else "task_local_low", **fields)
    return AttemptRequest(model="small", provider=target["provider"], prompt_tokens_bounded_estimate=size,
                          candidate_raw_sha256=sha, physical_context=with_dispatch_account(
                              physical, str(target.get("dispatch_account") or ""), row or recipient_scope(target)))


def _capture(state, attempt, sha="max-1"):
    """The ledger's fact of one attempt, as ``physical_attempt_context.dispatched`` gives it to the call."""
    return ua.PhysicalAttemptCapture(attempt, "small", "openai", state, "canonical_json_v1", candidate_raw_sha256=sha)


def _prepared_max(monkeypatch, asked_on):
    """A call right after ``take_max`` prepared my human's Max for the recipient ``asked_on`` resolved: the Max view
    with the trial's notice naming a form this capture does not take (its own row, ``UnsentMax.rows``), its Low fold
    beside it, my forms, my ask and the slot's stamps, the trial's on top of those before it (a fold's). The view seams
    it reaches (``_adopt_view_facts``, ``rewrite_view``) are recorded, never run."""
    from ouroboros import loop_model_call, transcript_prefix
    from ouroboros.loop_routes import UnsentMax
    from ouroboros.tools.compact_context import bound_for

    adopted, rewritten, sent = [], [], bound_for(asked_on)
    monkeypatch.setattr(loop_model_call, "_adopt_view_facts", lambda _slot, plan, mode: adopted.append((plan.name, mode)))
    monkeypatch.setattr(transcript_prefix, "rewrite_view", lambda _slot, _task, by, **_kw: rewritten.append(by))
    notice = {"role": "user", "content": f"{TOLD} with compact_context mode:max, carries the memory forms I chose except "
                                         "these, which this capture does not take: F5:gone."}
    low = SimpleNamespace(name="low", reproject_transcript=lambda rows, _mode: list(rows))
    tool_ctx = SimpleNamespace(task_id=TASK, _view_forms=["F5:page", "F5:gone"], _max_wish={"sent": sent},
                               context_fit_plan=low, active_context_mode="low", messages=None,
                               **{transcript_prefix.SCOPED_SANCTION_ATTR: {"system": "max_return"},
                                  transcript_prefix.ORIGINS_ATTR: ["compaction", "max_return"]})
    high = SimpleNamespace(name="max", reproject_transcript=lambda rows, _mode: list(rows))
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=tool_ctx), context_fit_plan=high,
                          active_context_mode="max", messages=[DONE, notice], accumulated_usage={},
                          unsent_max=UnsentMax(low, "low", sent, WORK, refused_forms=("F5:gone",), rows=[notice],
                                               stamps=(None, ["compaction"])))
    return ctx, adopted, rewritten


def _stamps(tool_ctx):
    """The slot's scoped rewrite stamps and seams (``transcript_prefix``): what a candidate's ledger row names."""
    from ouroboros import transcript_prefix

    return tuple(getattr(tool_ctx, name) for name in (transcript_prefix.SCOPED_SANCTION_ATTR, transcript_prefix.ORIGINS_ATTR))


# Claudexor on the engine build this host ships (6.6.5), a profile pinned or Auto: an answer's own continuation binds the
# next request to the account and model that produced it, and the engine refuses a dispatch elsewhere before it starts
# (``invalid_continuation``). Fictitious accounts: A answered (the wider window), B is the one the engine may choose
# instead (a smaller one).
ACCOUNT_A = {"source": "codex", "model": "fictitious", "credentialProfileId": "account-a",
             "accountFingerprint": "fingerprint-a"}
ACCOUNT_B = {**ACCOUNT_A, "credentialProfileId": "account-b", "accountFingerprint": "fingerprint-b"}
AUTO_MODEL = "claudexor::codex=fictitious"


def _answer(route, *, form="codex.responses.v1", payload="opaque-a1", role="assistant"):
    """A usable answer as the transcript keeps it: its own continuation in ``form``, its route naming ``route``'s
    account and model beside the host's record of the engine that issued it (an opaque, fictitious payload)."""
    from ouroboros.llm_claudexor import CONTINUATION_ENGINE_KEY

    return {"role": role, "content": "Done.", "nativeContinuation": {
        "route": {**route, CONTINUATION_ENGINE_KEY: ["remote-engine", "engine-identity"]}, "format": form,
        "payload": [{"type": "reasoning", "encrypted_content": payload}]}}


def _unformed(route):
    """``_answer`` whose continuation names no form at all."""
    answer = _answer(route)
    del answer["nativeContinuation"]["format"]
    return answer


def _send_copy(rows):
    """``rows`` as a send copies them (``llm_claudexor._request``): the host's engine record leaves each route."""
    from ouroboros.llm_claudexor import CONTINUATION_ENGINE_KEY

    copied = deepcopy(rows)
    for row in copied:
        route = (row.get("nativeContinuation") or {}).get("route")
        if isinstance(route, dict):
            route.pop(CONTINUATION_ENGINE_KEY, None)
    return copied


def _auto_target(account="auto"):
    """A target of the engine whose send asks for ``account`` as ``llm_claudexor._accounted_request`` names it."""
    return {"provider": "claudexor", "usage_model": AUTO_MODEL, "dispatch_account": account}


def _account_frame(route, *, model=AUTO_MODEL, declared=WINDOWS["small"], actual=WINDOWS["small"], observed=None):
    from ouroboros.capability_evidence import route_fingerprint
    from ouroboros.context_window import WindowLimit, WindowRecord

    scope = route_fingerprint(provider="claudexor", model=model, options={"source_id": route["source"],
        "credential_profile_id": route["credentialProfileId"], "account_fingerprint": route["accountFingerprint"]})
    return WindowRecord(scope, total=WindowLimit(declared, "total", "user_setting"), reserve=cb.MAIN_REPLY_RESERVE_TOKENS,
                        account_window=(scope, actual, "total", observed or utc_now_iso()) if actual else None)


def _account_frame_fields(record):
    return {"window_observation_fp": record.route_fp, "window_witness_bound": True, "window_record": record}


def _auto_plan(route, **changes):
    """A Low plan of the Auto route bound to ``route``'s account (``llm_substitution.plan_account``), its window
    confirmed and fresh."""
    record = changes.get("window_record") or _account_frame(route, model=changes.get("model", AUTO_MODEL))
    return SimpleNamespace(**{"model": AUTO_MODEL, "provider": "claudexor", "account_pin": "", "model_role": "main",
                              "window_witness_bound": True, "stale": False, "status": "confirmed",
                              "model_route": dict(route), "window_record": record, "window_tokens": record.total_equivalent,
                              "route_fp": "plan-route", **changes})


def test_only_the_answering_operations_own_continuation_names_an_auto_recipient():
    """An answer names a recipient only where its own continuation binds the next request to the very operation that
    produced it: the route that operation names whole (source, model, profile and fingerprint) is the route its row
    names, in the form the shipped engine binds for that source (``codex.responses.v1``). A row of another account or
    model, of another form or source, a route without its model (a failure's may say ``null``) or its fingerprint, and
    a row that is no answer name none. A source with no form known bound names none whatever its row says of its form,
    or leaves unsaid: two unknowns are not one fact. Its witness names the account and the whole row, payload and model
    too; the host's engine record, which no send copy carries, is no part of it."""
    from ouroboros.llm_substitution import answered_continuation, continuation_witness, route_account

    witness = answered_continuation(_answer(ACCOUNT_A), ACCOUNT_A)
    account, row = witness.split(":")
    assert account == route_account(ACCOUNT_A) != route_account(ACCOUNT_B) and row
    assert continuation_witness(_send_copy([_answer(ACCOUNT_A)])[0]) == witness
    for other in (_answer(ACCOUNT_A, payload="opaque-a2"), _answer({**ACCOUNT_A, "model": "other"})):
        assert continuation_witness(other).startswith(f"{account}:") and continuation_witness(other) != witness
    unfingerprinted = {key: value for key, value in ACCOUNT_A.items() if key != "accountFingerprint"}
    elsewhere = {**ACCOUNT_A, "source": "claude"}
    for message, route in ((_answer(ACCOUNT_A), ACCOUNT_B), (_answer(ACCOUNT_A), {**ACCOUNT_A, "model": "other"}),
                           (_answer(ACCOUNT_A), {**ACCOUNT_A, "model": None}), (_answer(ACCOUNT_A), unfingerprinted),
                           (_answer(ACCOUNT_B), ACCOUNT_A), (_answer({**ACCOUNT_A, "model": "other"}), ACCOUNT_A),
                           (_answer(ACCOUNT_A, form="codex.turn.v1"), ACCOUNT_A), (_answer(elsewhere), elsewhere),
                           (_answer(elsewhere, form=None), elsewhere), (_unformed(elsewhere), elsewhere),
                           (_answer(ACCOUNT_A, form=None), ACCOUNT_A), (_unformed(ACCOUNT_A), ACCOUNT_A),
                           (_answer(ACCOUNT_A, role="user"), ACCOUNT_A), (DONE, ACCOUNT_A), (None, ACCOUNT_A)):
        assert answered_continuation(message, route) == ""


def test_an_auto_send_reads_only_the_row_its_call_seeks(monkeypatch):
    """A send is bound to an account only where its call seeks the row an answer left (``seeking_continuation``, around a
    call carrying a Max asked on that answer) and its final messages carry that row: that row's witness, else nothing. A
    send that seeks none reads no continuation; one that seeks reads newest first and only rows of that account whole
    (one whole continuation here). A row of another account, payload or model is not the one sought, and once the
    engine's reset for another account (``reset_native_messages``) removed it, nothing carries it."""
    from ouroboros import llm_substitution as subst
    from ouroboros.llm_messages import reset_native_messages

    witness = subst.answered_continuation(_answer(ACCOUNT_A), ACCOUNT_A)
    rows = _send_copy([_answer(ACCOUNT_A, payload="opaque-a0"), _answer(ACCOUNT_A), _answer(ACCOUNT_B, payload="b1"),
                       DONE])
    digested, digest = [], subst._digest
    monkeypatch.setattr(subst, "_digest", lambda value: digested.append(value) or digest(value))
    assert subst.sought_continuation(rows) == "" and digested == []  # nothing sought: nothing read
    with subst.seeking_continuation(lambda: witness):
        assert subst.sought_continuation(rows) == witness
        assert [type(value) for value in digested] == [list, list, dict]  # B's account, A's, then A's newest row whole
        for other in (_answer(ACCOUNT_B), _answer(ACCOUNT_A, payload="opaque-a2"), _answer({**ACCOUNT_A, "model": "other"})):
            assert subst.sought_continuation(_send_copy([DONE, other])) == ""
        reset, changed = reset_native_messages(rows, ACCOUNT_B, source="codex", model="fictitious")
        assert changed and subst.sought_continuation(reset) == ""
    with subst.seeking_continuation(lambda: ""):
        assert subst.sought_continuation(rows) == ""
    assert subst.sought_continuation(rows) == ""  # the call that sought it has ended


def test_an_auto_max_goes_only_with_the_row_of_the_answer_i_saw_in_that_accounts_window(monkeypatch):
    """The recipient of an engine's view I saw is its usable answer's (``answered_recipient``), even where the Low it
    answered went without any continuation: the account and model its operation and its own row name alike, that row and
    the window this plan holds for exactly that account (confirmed and fresh). A request names the same recipient only
    where its final messages carry that row and it was measured in that account's window; the engine then sends it to
    that account or to none, whether the send pins that account's profile or leaves the choice to Auto. Any of the three
    missing or disagreeing names none, as does an answer of a source with no form known bound, and the send seam refuses
    a Max whose request carries no such row (nothing proves whom it would reach), carries another, or was measured in
    another or an unbound window (it is bound elsewhere). Fictitious accounts; nothing is sent."""
    from ouroboros.llm_substitution import answered_continuation
    from ouroboros.loop_routes import max_unfit
    from ouroboros.tools.compact_context import answered_recipient, bound_for

    answer, plan, elsewhere = _answer(ACCOUNT_A), _auto_plan(ACCOUNT_A), {**ACCOUNT_A, "source": "claude"}
    row, window = answered_continuation(answer, ACCOUNT_A), _account_frame_fields(plan.window_record)
    answered = _request(ROOM - 1_000, "low-1", mode="low", target=_auto_target())
    carrying = [_request(ROOM - 1_000, target=_auto_target(policy), row=row, **window) for policy in ("auto", "pin:account-a")]
    for on, request in zip((plan, _auto_plan(ACCOUNT_A, account_pin="account-a")), carrying):
        assert answered_recipient(answered, (answer, ACCOUNT_A), on) == bound_for(request) == [
            "claudexor", "small", "", row, plan.window_record.route_fp]
    for got, on in (((answer, ACCOUNT_B), plan), ((answer, {**ACCOUNT_A, "model": None}), plan),
                    ((answer, ACCOUNT_A), _auto_plan(ACCOUNT_B)), ((answer, ACCOUNT_A), _auto_plan(ACCOUNT_A, stale=True)),
                    ((answer, ACCOUNT_A), _auto_plan(ACCOUNT_A, status="estimated")),
                    ((answer, ACCOUNT_A), _auto_plan(ACCOUNT_A, window_tokens=0)),
                    ((answer, ACCOUNT_A), _auto_plan({**ACCOUNT_A, "accountFingerprint": "anew"}, account_pin="account-a")),
                    ((answer, ACCOUNT_A), _auto_plan(ACCOUNT_A, model="openai::small")),
                    ((_unformed(elsewhere), elsewhere), _auto_plan(elsewhere, model="claudexor::claude=fictitious")),
                    ((DONE, ACCOUNT_A), plan), (None, plan)):
        assert answered_recipient(answered, got, on) == []
    ctx, _adopted, _rewritten = _prepared_max(monkeypatch, carrying[0])
    for request in carrying:
        assert max_unfit(ctx, request) is False and ctx.unsent_max.admitted == "max-1"
        for carried, measured, why in (("", window, UNPROVEN), (row[:-1] + "?", window, ELSEWHERE),
                                       (row, {**window, "window_observation_fp": "window-b"}, "asking account's window"),
                                       (row, {**window, "window_witness_bound": False}, "asking account's window")):
            attempt = _request(ROOM - 1_000, "max-2", target=_auto_target(request.physical_context.dispatch_account),
                               row=carried, **measured)
            assert max_unfit(ctx, attempt) is True and not ctx.unsent_max.admitted
            assert why in ctx.unsent_max.why


@pytest.mark.parametrize("role_window, request_total, reason", [
    pytest.param(128_000, 128_000, "", id="fits-both"),
    pytest.param(184_000, 184_000, "", id="equal-fits"),
    pytest.param(128_000, 128_001, "the window", id="exceeds-role"),
    pytest.param(200_000, 184_001, "the account's confirmed window", id="exceeds-account"),
])
def test_voluntary_max_preserves_both_limits_with_the_same_recipient(monkeypatch, role_window, request_total, reason):
    from ouroboros.llm_substitution import answered_continuation
    from ouroboros.loop_routes import _room_short, max_unfit
    from ouroboros.tools.compact_context import answered_recipient, bound_for

    record = _account_frame(ACCOUNT_A, declared=role_window, actual=184_000)
    # Use a small synthetic work reserve; this checks the exact boundary in provider units, not tokenizer behaviour.
    work, reserve = 10_000, record.reserve
    size = request_total - reserve - work
    answer = _answer(ACCOUNT_A)
    request = _request(size, target=_auto_target(), row=answered_continuation(answer, ACCOUNT_A),
                       **_account_frame_fields(record))
    low = _request(2_000, mode="low", target=_auto_target())
    plan = _auto_plan(ACCOUNT_A, status="asserted", window_record=record)
    assert answered_recipient(low, (answer, ACCOUNT_A), plan) == bound_for(request)  # even with a role assertion
    measured = SimpleNamespace(measurement=SimpleNamespace(window_record=record, window_observation_fp=record.route_fp,
        response_reserve_tokens=reserve, raised_reply_tokens=0, estimated_input_tokens=size))
    ctx, _, _ = _prepared_max(monkeypatch, request)
    ctx.unsent_max.work = work
    assert bool(_room_short(measured, work, provider="claudexor")) == bool(reason)
    assert max_unfit(ctx, request) == bool(reason)
    if reason:
        assert f"1 tokens more than {reason}" in ctx.unsent_max.why
    assert record.total.tokens == role_window  # no mutation of the ordinary sizing frame
    assert not max_unfit(ctx, low)


# The engine build whose contract a ``codex.responses.v1`` row's binding was read at (``llm_substitution._BOUND_FORMS``).
BOUND_ENGINE = ("6.13.0", "03dcceacc09152d4789db9e8a565f3235a2409a3")


def test_a_row_binds_on_the_shipped_build_its_contract_was_read_at_and_on_no_other(monkeypatch):
    """No engine declares since or until which version its rows bind a dispatch to their account, so that guarantee is
    known of one exact build, version and commit, and only as the build this host ships pinned: another version, another
    or a partial commit, an engine not proven, and a pin not published or not readable prove nothing."""
    from ouroboros import claudexor_runtime
    from ouroboros.llm_substitution import binds_continuations

    pin = claudexor_runtime.load_runtime_pin()
    assert (pin.version, pin.build_sha) == BOUND_ENGINE, (
        "Advancing claudexor_runtime_pin.json: read at the new build that the account of every codex.responses.v1 row is "
        "still compared before any dispatch (the engine's docs/MODEL_CAPABILITY_ROUTING.md; harness-codex responses.ts "
        "``replay`` and model.ts), then move BOUND_ENGINE; an Auto Max rests on it (llm_substitution._BOUND_FORMS).")
    version, sha = BOUND_ENGINE
    assert binds_continuations(BOUND_ENGINE) is True
    for engine in (("6.6.6", sha), ("6.6.4", sha), (version, "b" * 40), (version, sha[:12]), (version, ""), ("", sha),
                   ("", ""), None):
        assert binds_continuations(engine) is False

    def unreadable():
        raise claudexor_runtime.ClaudexorRuntimeError("runtime_pin_invalid", "a synthetic unreadable pin")

    for read in (lambda: None, unreadable):
        monkeypatch.setattr(claudexor_runtime, "load_runtime_pin", read)
        assert binds_continuations(BOUND_ENGINE) is False


def _handshaken(gateway, descriptor, engine=BOUND_ENGINE, *, serving="normal"):
    """``gateway`` as a client of the daemon ``descriptor`` names now, after a ``serving`` handshake with its ``engine``
    ("" for none): that client's own version and build are filled in whatever the handshake proved, as
    ``ClaudexorGateway.handshake`` fills them."""
    from ouroboros.gateways import claudexor_metadata as metadata
    from ouroboros.gateways.claudexor import DaemonEndpoint

    gateway._endpoint = DaemonEndpoint("127.0.0.1", 1, "synthetic-token", str(descriptor),
                                       metadata.descriptor_stamp(descriptor))
    gateway.engine_version, gateway.engine_build_sha = engine
    if serving:
        metadata.remember_handshake(gateway, {"engine": {"version": engine[0], "sha": engine[1]}, "servingMode": serving})
    return gateway


@pytest.fixture
def auto_max(native_setup, monkeypatch, tmp_path):
    """The real Claudexor adapter, send seam and ledger over a synthetic engine (``_native_model_testing.Gateway``: no
    socket, no model), under a call's Max prepared for an answer of account A whose row its messages carry
    (``_prepared_max``), on Auto unless the send pins a profile. ``attempt(hint)`` is one physical attempt of that call,
    ``send()`` the whole call with one; ``checked`` holds what each send seam check saw: the row its request rested on,
    how many engines were opened and bytes uploaded by then, and its refusal. ``descriptor`` is the daemon's descriptor
    file (``_handshaken``)."""
    from ouroboros import loop_routes
    from ouroboros.gateways import claudexor_metadata as metadata
    from ouroboros.llm_substitution import answered_continuation
    from ouroboros.physical_attempt_context import with_dispatch_account
    from tests._usage_store_testing import ledger_rows

    root, gateway, client = native_setup
    monkeypatch.setattr(metadata, "_generations", {})
    witness = answered_continuation(_answer(native.ROUTE), native.ROUTE)
    window = _account_frame_fields(_account_frame(native.ROUTE, model=native.MODEL))
    ctx, _adopted, _rewritten = _prepared_max(monkeypatch, SimpleNamespace(
        provider="claudexor", model=native.MODEL, physical_context=with_dispatch_account(_physical(**window), "auto", witness)))
    ctx.messages[0:1] = [{"role": "user", "content": "Read both."}, _answer(native.ROUTE),
                         {"role": "user", "content": "Go on."}]
    f = SimpleNamespace(gateway=gateway, ctx=ctx, tool_ctx=ctx.tools._ctx, checked=[], witness=witness, window=window,
                        descriptor=tmp_path / "control-api.json",
                        states=lambda: [entry["state"] for entry in ledger_rows(root)])
    f.descriptor.write_text("generation 1", encoding="utf-8")
    judge = loop_routes.max_unfit

    def check(view, request):
        refused = judge(view, request)
        f.checked.append((request.physical_context.recipient, gateway.catalog_reads, len(gateway.uploads), refused))
        return refused

    def attempt(hint, **options):
        low = {} if ctx.active_context_mode == "max" else {"rendered_mode": "low", "profile": "task_local_low"}
        with ua.bind_physical_attempt_context(_physical(**window, **low), hint(lambda _request: True)):
            return client.chat(deepcopy(ctx.messages), native.MODEL, model_role="main", **options)[0]

    def send(**options):
        answer = None  # a refusal its seam swallows returns nothing
        with loop_routes.first_contact_guard(ctx) as hint:
            answer = attempt(hint, **options)
        return hint, answer

    monkeypatch.setattr(loop_routes, "max_unfit", check)
    f.attempt, f.send = attempt, send
    return f


@pytest.mark.parametrize(("early", "end"), [
    pytest.param(False, "paused", id="low-paused"),
    pytest.param(False, "released", id="low-released"),
    pytest.param(False, "not-started", id="low-not-started"),
    pytest.param(False, "settled", id="low-settled"),
    pytest.param(False, "tier-refused", id="low-tier-refused-no-third-operation"),
    pytest.param(False, "unknown", id="low-unknown-after-create"),
    pytest.param(True, "paused", id="early-low-paused"),
    pytest.param(True, "released", id="early-low-released"),
    pytest.param(True, "not-started", id="early-low-not-started"),
    pytest.param(True, "settled", id="early-low-settled"),
    pytest.param(True, "tier-refused", id="early-low-tier-refused"),
    pytest.param(True, "unknown", id="early-low-unknown-after-create"),
])
def test_a_reprepared_max_rebound_keeps_only_the_last_dispatched_view(auto_max, native_setup, monkeypatch, caplog,
                                                                     early, end):
    """Same account, no live model: Economy Max is received, and Standard either chooses Low during preparation or
    takes Max and fails the final sizing check. Both replacement paths only adopt Low when its own attempt goes.
    The Low's request states the signed reasoning it no longer carries; that retirement is logged, counted, written
    to Logs and shown on the task row once, only where that attempt went (received, refused or not), never where a
    pause, a local refusal or the operation's own proof that it never started brings the Max back. Only the engine's
    answer on that Standard Low (``response_received``, a refusal too) marks the work attempt "Retried on Standard":
    once, in its queue, its usage and its ended card; never the refused Economy, the unsent Standard Max or a Low
    whose created operation ends unknown."""
    from contextlib import nullcontext

    from ouroboros import llm_claudexor, loop_llm_call, loop_messages, loop_model_call, loop_routes, model_slots, model_wait
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY, bound_host_row
    from ouroboros.context_view_facts import CONTEXT_FACTS_NAME, FRESH_FACTS_KEY
    from ouroboros.task_results import write_task_result
    from ouroboros.transcript_prefix import reasoning_retirement_fact

    f, answered = auto_max, end in {"settled", "tier-refused"}  # the engine's answer on the Standard Low
    low_sent = answered or end == "unknown"  # it went: created, and no proof it never started
    low_admitted = low_sent or end == "not-started"  # the Low's candidate passed its checks and its operation began
    caplog.set_level("WARNING", logger="ouroboros.transcript_prefix")
    root, gateway, client = native_setup
    write_task_result(root, "task-one", "running", root_task_id="task-one", chat_id=0)
    _handshaken(gateway, f.descriptor)
    refused = native.result(outcome="failed", route={**native.ROUTE, "model": None}, problem={
        "code": "processing_unavailable", "message": "Engine refused processing",
        "context": {"httpStatus": 429, "vendorCode": "resource_unavailable", "parameter": "service_tier",
                    "generationStarted": False, "processingFallback": "standard", "processingRefusal": "capacity"},
    })
    refused["cost"].update(valuationUsd=None, valuationKnowledge="unknown")
    refused.update(message=None, usage=dict.fromkeys(refused["usage"]), appliedOptions={},
                   processing={"submitted": "economy", "observed": "unknown", "observedNative": []})
    gateway.results = [refused, native.result()]
    if end in {"tier-refused", "not-started"}:
        # The engine need not echo a submitted tier. Re-offering Economy here would buy a third operation.
        gateway.results.insert(1, {**refused, "processing": {**refused["processing"], "submitted": None}})
    gateway.dispatch = ["response_received"] * len(gateway.results)
    if end == "not-started":  # the same refusal, but its operation proves the Low never started: a release, not a send
        gateway.dispatch[1] = "not_started"
    if end == "unknown":  # the Low's operation was created, then the engine cannot say whether its provider answered
        gateway.results[1], gateway.dispatch[1] = native.result(outcome="unknown"), "unknown"
    first, high = f.ctx.unsent_max, f.ctx.context_fit_plan
    low, slot = first.low, f.tool_ctx
    high.model = low.model = native.MODEL  # a plan always names it: a size refusal of this round is kept by model
    high.model_route = low.model_route = native.ROUTE
    low.core, low.preferred_mode = SimpleNamespace(memory_view=object()), "max"
    second = SimpleNamespace(**{**vars(high), "name": "standard-max"})
    # A cold continuation's last request: a different system row, so the early Low's own one unbinds later signatures.
    slot._last_context_observation = {"messages": [{"role": "system", "content": "An earlier system row."}],
                                      "tool_schemas": []}
    progress, told, bus = [], [], queue.Queue()
    f.ctx.accumulated_usage["_task_attempt"] = 2  # the work attempt its own Standard retry would mark
    ctx = loop_model_call._RoundModelCallContext(
        client, f.ctx.messages, f.ctx.tools, high, native.MODEL, [], "medium", 1, root / "logs",
        "task-one", 1, bus, f.ctx.accumulated_usage, "task", False, "max", root, model_role="main", unsent_max=first,
        emit_progress=lambda text, *_args, **row: progress.append((text, row)))
    notes = [bound_host_row(CONTEXT_FACTS_NAME, text) for text in (
        "[CONTEXT_FACTS] round 1 | mode max | Economy", "[CONTEXT_FACTS] round 1 | mode max | Standard",
        "[CONTEXT_FACTS] round 1 | mode low | replacement")]
    arrival = {"role": "user", "content": "Words received while the replacement was being prepared."}
    signed = {"role": "assistant", "content": "A retained finding.", "reasoning_details": [
        {"type": "reasoning.text", "format": "anthropic-test", "text": "private", "signature": "fixture-signature"}]}
    before_retirement = {"round": 1, "index": 0, "cause": "system", "turns": 1, "blocks": 1}
    ctx.accumulated_usage["_reasoning_retired_round"] = before_retirement
    early_notice = []

    def append_facts(view):
        row = notes[0 if view.unsent_max is first else 1 if view.unsent_max is not None else 2]
        view.messages.append(row)
        if view.unsent_max is not None:
            view.unsent_max.rows.append(row)
        view.accumulated_usage.update({FRESH_FACTS_KEY: row[HOST_TEXT_SHA_KEY], "_context_facts_round": 1,
                                       "_context_facts_line": row["content"]})
        return True

    def take_again(view, measure):
        assert view.context_fit_plan is low and view.unsent_max is None
        assert first.dispatched and first.kept[0] is high
        decided = loop_routes.take_max(view, measure)
        if early:
            assert view.active_context_mode == "low" and view.unsent_max is None
            early_notice.append(view.messages[-1])
        else:
            assert view.active_context_mode == "max" and view.unsent_max.retired is not None
            assert "reasoning_details" in signed  # the second Max's copy is retired; the Low original is not
        return decided

    def retain_independent_rows(view):
        if view.active_context_mode == "low":
            view.messages.extend((signed, arrival))
        return False

    def prepare(messages, **_kwargs):
        if ctx.active_context_mode == "low":  # what this request's facts row states (``append_context_facts``)
            told.append(reasoning_retirement_fact(ctx.accumulated_usage, 1))
        if end == "paused" and ctx.active_context_mode == "low":
            assert messages[-1] is notes[2]
            assert (early_notice[0] in messages if early else "did not go on this attempt" in json.dumps(messages))
            raise model_wait.ModelWaitInterrupted("owner_pause", role="main")
        return deepcopy(messages)

    measured = SimpleNamespace(measurement=SimpleNamespace(capacity_total_tokens=WINDOWS["small"], raised_reply_tokens=0))
    request = llm_claudexor._attempt_request

    def late_size(target, payload, **kwargs):
        built = request(target, payload, **kwargs)
        mode = built.physical_context.rendered_mode
        too_big = (payload["options"].get("processingPreference") == "standard" if mode == "max" else not low_admitted)
        return replace(built, prompt_tokens_bounded_estimate=WINDOWS["small"] + 1 if too_big else 1)

    monkeypatch.setattr(llm_claudexor, "_attempt_request", late_size)
    monkeypatch.setattr(llm_claudexor, "model_sources", lambda **_kw: {
        "sources": [{"id": "codex", "processingPreferences": ["standard", "economy"]}]})
    monkeypatch.setenv(model_slots.MODEL_PROCESSING_PREFERENCES_KEY, '{"main":"economy"}')
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda plan, *_a, **kw: (plan, kw["start_mode"]))
    monkeypatch.setattr(loop, "_measure_round_main_fit", lambda *_a, **_kw: measured)
    monkeypatch.setattr(loop, "_task_deadline_epoch", lambda *_a: None)
    monkeypatch.setattr(loop, "_server_web_allowed_by_task", lambda *_a: False)
    monkeypatch.setattr(loop_model_call, "_fit_route_tool_ceiling", lambda *_a: None)
    monkeypatch.setattr(loop_model_call, "_project_wake_input", retain_independent_rows)
    monkeypatch.setattr(loop_model_call, "_physical_context_for_fit", lambda _m, plan: _physical(
        **f.window, **({"rendered_mode": "low", "profile": "task_local_low"} if plan is low else {})))
    monkeypatch.setattr(loop_llm_call, "_prepare_main_messages", prepare)
    monkeypatch.setattr(loop_routes, "_max_frame", lambda *_a: (None, "this fixture has a tighter account window")
                        if early else ((second, first.work, (), ()), ""))
    monkeypatch.setattr(loop_routes, "_room_short", lambda *_a, **_kw: "")  # only the final wire check refuses the second Max
    monkeypatch.setattr(loop_model_call, "take_max", take_again)
    monkeypatch.setattr(loop_messages, "append_context_facts", append_facts)

    pause = pytest.raises(model_wait.ModelWaitInterrupted, match="owner_pause") if end == "paused" else nullcontext()
    answer = None
    with model_wait.task_model_wait_scope(task={"id": "task-one"}, drive_root=root,
                                          event_queue=None, worker_slot_held=False), pause:
        answer, _ = loop_model_call._dispatch_round_model(ctx, measured, attempt_cap=1, tell_changes=False)

    checked = [(f.witness, False)]
    if not early:
        checked.append((f.witness, True))
    if end != "paused":
        checked.append(("", False))
    assert [(recipient, refused) for recipient, _, _, refused in f.checked] == checked
    assert len(gateway.creates) == len(gateway.uploads) == 1 + low_admitted
    assert f.states() == ["settled"] + ([] if early else ["released"]) + (
        [] if end == "paused" else ["unresolved" if end == "unknown" else "settled" if low_sent else "released"])
    assert gateway.uploads[0][0]["options"]["processingPreference"] == "economy"
    assert len(set(gateway.creates)) == len(gateway.creates)
    assert notes[0] in ctx.messages and notes[1] not in ctx.messages
    assert slot._max_wish is None and ctx.unsent_max is None
    if low_sent:
        assert (answer is not None) is (end == "settled")
        assert ctx.active_context_mode == "low" and ctx.context_fit_plan is low
        assert notes[2]["content"] in json.dumps(gateway.uploads[1][0]) and notes[2] in ctx.messages
        assert gateway.uploads[1][0]["options"]["processingPreference"] == "standard"
    else:
        assert answer is None and ctx.active_context_mode == slot.active_context_mode == "max"
        assert ctx.context_fit_plan is slot.context_fit_plan is high and notes[2] not in ctx.messages
        assert "did not go on this attempt" not in json.dumps(ctx.messages)
    if early:
        assert len(early_notice) == 1 and "tighter account window" in early_notice[0]["content"]
        assert (early_notice[0] in ctx.messages) is low_sent
        if low_sent:
            assert early_notice[0]["content"] in json.dumps(gateway.uploads[1][0])
    assert ctx.messages.index(notes[0]) < ctx.messages.index(arrival)
    finding = next(row for row in ctx.messages if row.get("content") == signed["content"])
    if low_sent:
        assert "reasoning_details" not in finding
        assert "fixture-signature" not in json.dumps(gateway.uploads[1][0])
    else:
        assert finding is signed
        assert finding["reasoning_details"][0]["signature"] == "fixture-signature"
        assert ctx.accumulated_usage["_reasoning_retired_round"] == before_retirement
        assert ctx.accumulated_usage.get("_context_facts_line") != notes[2]["content"]
    # The request as prepared states its own retirement beside the round's earlier one, whether or not it went.
    assert told and "signed reasoning from 2 later turns was removed before this request" in told[-1]
    events = root / "logs" / "events.jsonl"
    logged = [json.loads(line) for line in events.read_text().splitlines()] if events.exists() else []
    usage = ctx.accumulated_usage
    reported = (usage.get("reasoning_retired", 0), usage.get("prompt_prefix_breaks", 0),
                sum("reasoning_retired" in row for row in logged),
                sum(row.get("card_row_id") == "task-one:reasoning_retired" for _, row in progress),
                sum("Earlier reasoning not replayed" in record.getMessage() for record in caplog.records))
    assert reported == (int(low_sent),) * 5  # counters, Logs event, task row and log line: once, if it went
    # "Retried on Standard": the engine answered the Standard Low (a refusal too), and nothing else marks attempt 2.
    from ouroboros.lead_fact import STANDARD_RETRY_KEY
    from ouroboros.observability import call_manifest_path
    from ouroboros.task_finalization import model_execution_projection

    frames = [frame for frame in list(bus.queue) if frame.get("type") == "processing_standard_retry"]
    assert frames == [{"type": "processing_standard_retry", "task_id": "task-one", "task_attempt": 2}] * answered
    assert usage.get(STANDARD_RETRY_KEY) == (2 if answered else None)
    records = [json.loads(call_manifest_path(root, "task-one", f"{key}_model_request").read_text(encoding="utf-8"))
               for _payload, key in gateway.uploads]
    assert [record.get("standard_retry") for record in records] == [None] + [2] * low_admitted
    assert (model_execution_projection(usage) or {}).get("standard_retry") is (True if answered else None)


@pytest.mark.parametrize("case", ["bound_build", "another_version", "another_build", "recovery_only",
                                  "replaced_descriptor", "never_handshaken"])
def test_an_auto_max_goes_only_to_an_engine_proven_to_bind_its_row(auto_max, monkeypatch, case):
    """An Auto Max carrying the answer's row goes once to the engine whose normal handshake of its current descriptor
    generation proves the bound build: that engine is open before the send is checked, and nothing is uploaded before
    the check. Another version or build, a recovery-only handshake, one of a descriptor replaced since and none at all
    prove nothing, whatever that client's own properties say: the same bytes are checked once as the plain Auto request
    they are, no engine receives any, and the Low with the host's line goes next as any Auto send of mine, on that same
    engine. The route's label and the remembered answer are the same in every case; only the engine differs."""
    from ouroboros import loop_routes

    f, (version, sha) = auto_max, BOUND_ENGINE
    engine = {"another_version": ("6.6.6", sha), "another_build": (version, "b" * 40)}.get(case, BOUND_ENGINE)
    _handshaken(f.gateway, f.descriptor, engine,
                serving={"recovery_only": "recovery_only", "never_handshaken": ""}.get(case, "normal"))
    opens = 1
    if case == "replaced_descriptor":
        f.descriptor.write_text("generation 2, of another daemon", encoding="utf-8")
        opens = 2  # the stale gateway is discarded before any upload, even for Low

        def rediscover(**_bounds):
            if f.gateway.closed:
                return _handshaken(f.gateway, f.descriptor, serving="")  # no build proven for this generation
            return f.gateway

        monkeypatch.setattr(native.transport, "ensure_owned_gateway", rediscover)
    hint, answer = f.send()
    if case == "bound_build":
        assert f.checked == [(f.witness, 1, 0, False)] and not hint.rebound
        assert answer["content"] == native.result()["message"]["content"]
        ((sent, _key),) = f.gateway.uploads
        assert sent["messages"][1]["nativeContinuation"]["route"] == native.ROUTE
        assert sent["account"] == {"mode": "auto", "preferredProfileId": "account-a"}
        assert len(f.gateway.creates) == 1 and f.states() == ["settled"] and f.gateway.closed == 1
        assert (f.tool_ctx.active_context_mode, f.tool_ctx._max_wish, f.ctx.unsent_max) == ("max", None, None)
        return
    assert f.checked == [("", opens, 0, True)] and hint.rebound and answer is None
    assert f.ctx.unsent_max.why == UNPROVEN  # that engine is unproven; nothing says the account changed
    assert f.gateway.uploads == f.gateway.creates == [] and f.states() == ["released"] and f.gateway.closed == opens
    loop_routes.leave_max(f.ctx, rebound=True)
    hint, answer = f.send()
    assert f.checked[1:] == [("", opens, 0, False)] and not hint.rebound  # checked before its engine is opened
    assert answer["content"] == native.result()["message"]["content"]
    ((sent, _key),) = f.gateway.uploads
    assert f"{TOLD} with compact_context mode:max, did not go on this attempt: {UNPROVEN}." in json.dumps(sent["messages"])
    assert len(f.gateway.creates) == 1 and f.states() == ["released", "settled"]
    assert (f.ctx.active_context_mode, f.tool_ctx._max_wish, f.ctx.unsent_max) == ("low", None, None)


@pytest.mark.parametrize("case", ["no_max", "row_absent"])
def test_a_send_that_rests_on_no_row_is_checked_before_its_engine_is_opened_and_asks_it_nothing(auto_max, monkeypatch,
                                                                                                case):
    """Control: a Low with its continuations and a Max whose request lost the row rest on no engine's binding of a row.
    Each is checked before its engine is opened, and no engine build is asked for at any point; the Max without its row is
    refused there and reaches no engine at all."""
    from ouroboros import loop_routes
    from ouroboros.gateways import claudexor_metadata as metadata

    f = auto_max
    _handshaken(f.gateway, f.descriptor)
    # Every operation checks the descriptor. Only a send relying on a row asks which build serves it.
    for module in (metadata, native.transport):
        monkeypatch.setattr(module, "remembered_engine", lambda _gateway: pytest.fail("no engine build is asked for"))
    if case == "no_max":
        loop_routes.leave_max(f.ctx)
    else:
        del f.ctx.messages[1]
    hint, _answered = f.send()
    assert f.checked == [("", 0, 0, case == "row_absent")]
    if case == "row_absent":
        assert hint.rebound and f.gateway.catalog_reads == 0 and f.gateway.uploads == []
        assert f.states() == ["released"]
        return
    assert not hint.rebound and f.gateway.catalog_reads == len(f.gateway.creates) == 1 and f.states() == ["settled"]
    assert f.tool_ctx.active_context_mode == "low"


@pytest.mark.parametrize("carried", [True, False], ids=["its_row_stands", "signed_in_anew"])
def test_a_pinned_max_goes_by_the_row_of_the_answer_i_saw_never_by_its_profiles_name(auto_max, carried):
    """A pinned profile keeps its name when it is signed in to another account, so its name proves no recipient: the one
    of a pinned Low I saw is its answer's, as on Auto. While my request carries that answer's row, the pinned Max goes
    once, to the engine known to send it to that account or to none. Once its final messages do not (the profile was
    signed in anew and the rows of its former account were dropped), the account it would reach and that account's window
    are unknown: it is refused before any engine is opened, and nothing of it is sent."""
    from ouroboros.physical_attempt_context import with_dispatch_account
    from ouroboros.tools.compact_context import record_context_view

    f = auto_max
    pinned = _auto_plan(native.ROUTE, model=native.MODEL, account_pin="account-a", core_sha256="capture", window_basis="",
                        preferred_mode="max", core=SimpleNamespace(memory_view=object()),
                        projection=lambda _mode: SimpleNamespace(memory_facts={}))
    seen = SimpleNamespace(context_fit_plan=pinned, active_context_mode="low")
    record_context_view(seen, [DONE], [], answer=(_answer(native.ROUTE), native.ROUTE), physical_capture=SimpleNamespace(
        provider="claudexor", model=native.MODEL, candidate_manifest_ref=None, physical_context=with_dispatch_account(
            _physical(rendered_mode="low", profile="task_local_low", **f.window), "pin:account-a")))
    f.ctx.unsent_max.sent = seen._last_context_observation["recipient"]  # whom the view I asked on went to
    if not carried:
        del f.ctx.messages[1]
    _handshaken(f.gateway, f.descriptor)
    hint, answer = f.send(model_account_override="account-a")
    assert [refused for *_at, refused in f.checked] == [not carried]
    if carried:
        ((sent, _key),) = f.gateway.uploads
        assert sent["account"] == {"mode": "pin", "profileId": "account-a"} and len(f.gateway.creates) == 1
        assert answer["content"] == native.result()["message"]["content"] and f.states() == ["settled"]
        assert (f.tool_ctx.active_context_mode, f.tool_ctx._max_wish, f.ctx.unsent_max) == ("max", None, None)
        return
    assert hint.rebound and answer is None and f.ctx.unsent_max.why == UNPROVEN
    assert f.gateway.catalog_reads == 0 and f.gateway.uploads == f.gateway.creates == [] and f.states() == ["released"]


@pytest.mark.parametrize("again", [True, False], ids=["next_attempt", "call_ends"])
def test_a_max_whose_engine_is_replaced_before_its_create_was_not_sent(auto_max, monkeypatch, again):
    """The engine an Auto Max was checked on is replaced after its upload and before its create. Nothing was handed to
    a gateway, so this attempt did not start: it is released as any daemon gone before a create, no operation is made
    and no dispatch stands. The call's next attempt opens and proves the engine anew, is checked again and goes once;
    a call that ends there leaves the Max silently, its Low back and my ask waiting."""
    from ouroboros import loop_routes

    f, upload = auto_max, auto_max.gateway.upload_model_request
    wish, replaced = f.tool_ctx._max_wish, []

    def replacing(*args, **kwargs):
        receipt = upload(*args, **kwargs)
        if not replaced:
            replaced.append(f.descriptor.write_text("generation 2, the daemon restarted", encoding="utf-8"))
        return receipt

    monkeypatch.setattr(f.gateway, "upload_model_request", replacing)
    _handshaken(f.gateway, f.descriptor)

    def refused(caught):
        error = caught.value
        assert error.code == "daemon_descriptor_changed" and error.code in native.transport.DAEMON_UNANSWERED_CODES
        assert error.operation_id == "" and error.physical_attempt_capture.state == "released"
        assert f.gateway.creates == [] and len(f.gateway.uploads) == 1 and f.states() == ["released"]

    if not again:
        with pytest.raises(native.transport.ClaudexorModelNotDispatched) as caught:
            f.send()
        refused(caught)
        assert f.ctx.unsent_max is None and f.ctx.active_context_mode == "low" and f.tool_ctx._max_wish is wish
        assert TOLD not in json.dumps(f.ctx.messages)
        return
    with loop_routes.first_contact_guard(f.ctx) as hint:
        with pytest.raises(native.transport.ClaudexorModelNotDispatched) as caught:
            f.attempt(hint)
        refused(caught)
        assert f.ctx.unsent_max.dispatched == set()
        _handshaken(f.gateway, f.descriptor)
        answer = f.attempt(hint)
    assert answer["content"] == native.result()["message"]["content"]
    assert f.checked == [(f.witness, 1, 0, False), (f.witness, 2, 1, False)]
    assert len(f.gateway.creates) == 1 and f.states() == ["released", "settled"]
    assert (f.tool_ctx.active_context_mode, f.tool_ctx._max_wish, f.ctx.unsent_max) == ("max", None, None)


@pytest.mark.parametrize("case", ["same_build", "another_build", "known_operation"])
def test_a_max_whose_create_may_stand_is_rejoined_only_on_the_build_it_was_checked_on(auto_max, native_setup, monkeypatch, case):
    """After Auto Max loses a create reply, look up its key only on a normal handshake proving the same build.
    A recovering engine waits. A different build leaves the outcome unknown, preserving Max and forbidding another
    generation. Once the id is known, control reads on the same store can follow a change of build."""
    from ouroboros import loop_llm_call, loop_transport
    from ouroboros.task_results import write_task_result
    from tests._task_controls import running

    f, transport, reopened = auto_max, native.transport, []
    root, _, _ = native_setup
    write_task_result(root, "task-one", "running")
    owner = running(SimpleNamespace(task_id="task-one", is_direct_chat=False), root, "task-one")
    monkeypatch.setattr(transport.config, "NETWORK_WAIT_BACKOFF_START_SEC", 0.001)
    monkeypatch.setattr(transport.config, "NETWORK_WAIT_BACKOFF_MAX_SEC", 0.001)
    _handshaken(f.gateway, f.descriptor)
    f.gateway.store_identity = "original"
    f.gateway.lose_create = case != "known_operation"
    f.gateway.pending = f.gateway.read_error = case == "known_operation"

    def reopen(**_bounds):
        replacement = native.Gateway()
        replacement.store_identity = f.gateway.store_identity
        replacement.accepted_operations = f.gateway.accepted_operations  # one store: a repeated key is one operation
        f.descriptor.write_text(f"generation {'2' * (len(reopened) + 2)}", encoding="utf-8")
        reopened.append(_handshaken(replacement, f.descriptor, BOUND_ENGINE if case == "same_build" else (
            "6.6.6", "b" * 40), serving="recovery_only" if case == "same_build" and not reopened else "normal"))
        return replacement

    monkeypatch.setattr(transport, "read_owned_gateway", reopen)
    if case == "another_build":
        with owner, native.round_attempts(root), pytest.raises(transport.ClaudexorModelError) as caught:
            f.send()
        error = caught.value
        assert (error.code, error.problem["code"]) == ("model_outcome_unknown", "model_engine_replaced")
        assert error.same_operation_recoverable is True and error.operation_id == ""
        assert loop_llm_call.classify_llm_exception(error).kind == "provider_outcome_unknown"
        assert not loop_transport.new_generation_after_unknown(SimpleNamespace(task_id="task-one"), {
            "_pending_transport_outcome": {"same_operation_recoverable": error.same_operation_recoverable}})
        assert len(reopened) == 1 and reopened[0].creates == reopened[0].reads == [] and f.states() == ["unresolved"]
    else:
        with owner, native.round_attempts(root):
            hint, answer = f.send()
        assert answer["content"] == native.result()["message"]["content"] and not hint.rebound
        assert reopened[0].creates == [] and f.states() == ["settled"]
        if case == "same_build":
            assert len(reopened) == 2 and reopened[0].reads == [] and reopened[1].creates == []
            assert reopened[1].lookups == f.gateway.creates
        else:
            assert len(reopened) == 1 and f.gateway.reads == reopened[0].reads == ["op-0"]
    assert len(f.gateway.creates) == len(f.gateway.accepted_operations) == len(f.gateway.uploads) == 1
    assert f.checked == [(f.witness, 1, 0, False)]
    assert (f.tool_ctx.active_context_mode, f.tool_ctx._max_wish, f.ctx.unsent_max) == ("max", None, None)


def test_preparation_counts_the_request_as_this_conversation_sends_it():
    """``take_max`` decides on the request as this round counts it (``estimated_input_tokens``: the anchor carries what
    this conversation's last send added to the transcript it was prepared from), not on the estimator's raw count of the
    transcript: a Max whose raw count would leave the room, while the request as it goes out does not, is not taken, and
    the host's numbers say by how much."""
    from ouroboros.loop_routes import _room_short

    def measured(estimated, raw, record=SimpleNamespace(input_room=lambda reply: WINDOWS["small"] - reply)):
        return SimpleNamespace(measurement=SimpleNamespace(
            window_record=record, response_reserve_tokens=cb.MAIN_REPLY_RESERVE_TOKENS, raised_reply_tokens=0,
            estimated_input_tokens=estimated, raw_input_tokens=raw, measurement_density=1.0))

    assert _room_short(measured(ROOM - 1_000, ROOM - 1_000), WORK) == ""
    reason = _room_short(measured(ROOM + 7_000, ROOM - 60_000), WORK)
    assert "7,000 tokens" in reason and "memory forms" in reason and "reply" in reason and "work" in reason
    assert "known window" in _room_short(measured(1, 1, None), WORK)



@pytest.mark.parametrize(("estimated", "raised", "short"), [
    (600_000, 262_144, False),  # the owner's larger reply is held where the send holds it: Max keeps its work's room
    (600_000, 131_072, False),  # the ceiling's own reply, as before
    (800_000, 262_144, True),  # what even the ceiling's reply does not leave stays short
])
def test_an_owners_larger_reply_never_costs_a_max_its_works_room(estimated, raised, short):
    """#4392: a 1,048,576 total, 600,000 of input and the work's 262,144 leave a raised 262,144 too little room, so the
    reply of a Max I ask back is held where that room ends (``context_budget.max_return_reply``) and Max is taken."""
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.loop_routes import _room_short

    total = WindowLimit(1_048_576, "total", "provider_metadata", "2026-12-15T00:00:00+00:00")
    record = WindowRecord("route-a", total=total, reserve=cb.MAIN_REPLY_RESERVE_TOKENS)
    measured = SimpleNamespace(measurement=SimpleNamespace(
        window_record=record, response_reserve_tokens=cb.MAIN_REPLY_RESERVE_TOKENS, raised_reply_tokens=raised,
        estimated_input_tokens=estimated))
    assert bool(_room_short(measured, 262_144)) is short

def test_the_send_seam_counts_the_request_as_it_goes_and_no_size_refused_before_bounds_it(monkeypatch):
    """The send seam of a Max this call prepared admits its final candidate by that candidate alone, with the work's
    room beside the whole reply reserve (``llm_attempt.main_context_fit_refusal`` at the start line). A size this route
    refused earlier (here far smaller) bounds nothing: its cause may have been one row this request no longer carries.
    A candidate that leaves too little is refused before its bytes, the host's numbers kept for the Low fold's line; a
    candidate that is not this Max (the Low fold going instead) is never this seam's."""
    from ouroboros import context_anchor
    from ouroboros.loop_routes import max_unfit

    monkeypatch.setattr(context_anchor, "refused_input", lambda *_a, **_k: 1_000)  # an earlier refusal on this route
    fits = _request(ROOM - 1_000)
    ctx, _adopted, _rewritten = _prepared_max(monkeypatch, fits)
    assert max_unfit(ctx, fits) is False and (ctx.unsent_max.why, ctx.unsent_max.admitted) == ("", "max-1")
    assert max_unfit(ctx, _request(ROOM + 7_000, "max-2")) is True and ctx.unsent_max.admitted == ""
    reason = ctx.unsent_max.why
    assert "7,000 tokens" in reason and "went out" in reason and "reply" in reason and "work" in reason
    assert max_unfit(ctx, _request(ROOM + 7_000, "low-1", mode="low")) is False and ctx.unsent_max.why == reason


def test_a_released_max_was_not_sent_and_the_next_attempt_is_checked_anew(monkeypatch):
    """The ledger's dispatch of the candidate the seam admitted is the host's commitment, not yet a send the work keeps;
    an identity-bound release of that same attempt proves it unsent. Nothing counts it as sent: the call's next attempt
    is checked anew (one that leaves too little is refused, one that fits is admitted), a dispatch of another candidate
    is no dispatch of this Max, and a call that ends unsent leaves it: its Low fold back without the notice, my forms
    untouched, my ask waiting for the work's next request, and the slot's stamps as they were before the trial (the
    Low's ledger rows name their own seams, never the rebuild that did not go)."""
    from ouroboros.loop_routes import leave_max, max_heard, max_unfit

    first = _request(ROOM - 1_000)
    ctx, adopted, rewritten = _prepared_max(monkeypatch, first)
    tool_ctx, low, notice = ctx.tools._ctx, ctx.unsent_max.low, ctx.unsent_max.rows[0]
    wish = tool_ctx._max_wish
    assert max_unfit(ctx, first) is False and max_heard(ctx, _capture("dispatched", "a1"))
    assert ctx.unsent_max.dispatched == {"a1"} and not max_heard(ctx, _capture("released", "a9"))
    assert max_heard(ctx, _capture("released", "a1")) and ctx.unsent_max.dispatched == set()
    assert max_unfit(ctx, _request(ROOM + 7_000, "max-2")) is True  # checked anew, not carried by the released one
    assert max_unfit(ctx, _request(ROOM - 2_000, "max-3")) is False and ctx.unsent_max.admitted == "max-3"
    assert not max_heard(ctx, _capture("dispatched", "a2", sha="max-2"))  # the refused candidate never went
    assert max_heard(ctx, _capture("dispatched", "a3", sha="max-3")) and max_heard(ctx, _capture("released", "a3"))
    assert leave_max(ctx, ended=True) is True and ctx.unsent_max is None
    assert ctx.context_fit_plan is low and ctx.active_context_mode == "low" and notice not in ctx.messages
    assert tool_ctx._max_wish is wish and tool_ctx._view_forms == ["F5:page", "F5:gone"]
    assert (rewritten, adopted) == ([], []) and TOLD not in json.dumps(ctx.messages)
    assert _stamps(tool_ctx) == (None, ["compaction"])


def test_a_dispatched_max_stays_only_once_its_call_has_ended(monkeypatch):
    """A dispatch of the admitted candidate that no release disproved may have gone, whatever that request's outcome:
    once the call has ended (here with its outcome unknown) the Max is the work's view, my ask is answered, and only now
    are the forms its notice named retired. Nothing decides it again; the work's next requests go as ordinary ones."""
    from ouroboros.loop_routes import leave_max, max_heard, max_unfit

    first = _request(ROOM - 1_000)
    ctx, adopted, rewritten = _prepared_max(monkeypatch, first)
    high, tool_ctx, notice = ctx.context_fit_plan, ctx.tools._ctx, ctx.unsent_max.rows[0]
    assert max_unfit(ctx, first) is False and max_heard(ctx, _capture("dispatched", "a1"))
    assert not max_heard(ctx, _capture("dispatched", "a2", sha="low-1"))  # another candidate's dispatch is not this Max's
    assert leave_max(ctx, ended=True) is False and ctx.unsent_max is None
    assert ctx.context_fit_plan is high and notice in ctx.messages and not max_heard(ctx, _capture("released", "a1"))
    assert (tool_ctx.context_fit_plan, tool_ctx.active_context_mode, tool_ctx._max_wish) == (high, "max", None)
    assert tool_ctx._view_forms == ["F5:page"] and tool_ctx.messages is ctx.messages
    assert (adopted, rewritten) == ([("max", "max")], [])
    assert _stamps(tool_ctx) == ({"system": "max_return"}, ["compaction", "max_return"])  # its rebuild names its send


@pytest.mark.parametrize("dispatched", [True, False], ids=["dispatched", "never_dispatched"])
def test_a_call_ending_after_a_refused_check_keeps_what_its_dispatch_left(monkeypatch, dispatched):
    """A later attempt's check refused this Max (here it would leave too little), and the call then ended without
    reporting that refusal itself: a layer below handled it, or the call failed. A dispatch of the admitted candidate
    that no release disproved may have gone, so the Max stays the work's view and my ask is answered, whatever that
    later check said. Without one nothing of it went: it leaves unsaid, its Low fold back and my ask waiting."""
    from ouroboros.loop_routes import leave_max, max_heard, max_unfit

    first = _request(ROOM - 1_000)
    ctx, _adopted, _rewritten = _prepared_max(monkeypatch, first)
    tool_ctx, low, notice, wish = ctx.tools._ctx, ctx.unsent_max.low, ctx.unsent_max.rows[0], ctx.tools._ctx._max_wish
    assert max_unfit(ctx, first) is False
    if dispatched:
        assert max_heard(ctx, _capture("dispatched", "a1"))
    assert max_unfit(ctx, _request(ROOM + 7_000, "max-2")) is True and ctx.unsent_max.why.startswith("as it went out")
    assert leave_max(ctx, ended=True) is (not dispatched) and ctx.unsent_max is None
    if dispatched:
        assert (ctx.active_context_mode, tool_ctx.active_context_mode, tool_ctx._max_wish) == ("max", "max", None)
        assert notice in ctx.messages and tool_ctx._view_forms == ["F5:page"]
    else:
        assert ctx.context_fit_plan is low and notice not in ctx.messages and tool_ctx._max_wish is wish
        assert tool_ctx._view_forms == ["F5:page", "F5:gone"] and TOLD not in json.dumps(ctx.messages)


@pytest.mark.parametrize("end", ["paused", "released", "nothing_prepared", "not_started", "replaced"])
def test_a_max_that_went_stays_unless_a_replacement_goes(monkeypatch, end):
    """A tier refusal settled after its bytes went prepares Standard anew in the same call (``_reprepare_waiting_main``):
    that request leaves the Max for its Low fold and decides my ask again, here a Max that still fits the same recipient.
    The last send proves the view, not a preparation: where the call ends with nothing of its own dispatched after the
    Max (the replacement stopped by a Pause, released before its bytes, or never prepared), the Max that went is the
    work's view again: its plan, notice, stamps and round record as it went, the row the wait added kept, the replacement's
    own rows gone, my ask answered and its retirement counted once. Controls: a first attempt proven unsent leaves the
    Low and my ask waiting, its rows gone; a replacement that went keeps the Low it carried."""
    from ouroboros.loop_routes import UnsentMax, asked_max, first_contact_guard, leave_max
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.transcript_prefix import reasoning_retirement

    request, fact = _request(ROOM - 1_000), {"index": 0, "cause": "system", "turns": 2, "blocks": 3}
    ctx, adopted, _rewritten = _prepared_max(monkeypatch, request)
    tool_ctx, usage, high, low = ctx.tools._ctx, ctx.accumulated_usage, ctx.context_fit_plan, ctx.unsent_max.low
    trial = ctx.unsent_max
    trial.retired = (fact, *reasoning_retirement(tool_ctx, fact, ctx.messages, round_idx=3, usage=usage), None)
    usage["_reasoning_retired_round"] = trial.retired[1]
    wish, notice, late = tool_ctx._max_wish, trial.rows[0], {"role": "user", "content": "Words the wait met."}
    again = {"role": "user", "content": f"{TOLD} with compact_context mode:max, carries the memory forms I chose."}
    try:
        with first_contact_guard(ctx) as hint:
            assert hint(lambda _request: True)(request)
            hint.heard(_capture("dispatched", "a1"))  # its tier refusal settles it: the bytes went
            if end == "not_started":
                hint.heard(_capture("released", "a1"))
            assert leave_max(ctx) and asked_max(ctx) is wish  # the reprepare: its request decides my ask anew
            assert (ctx.context_fit_plan, ctx.active_context_mode, _stamps(tool_ctx)) == (low, "low", (None, ["compaction"]))
            ctx.messages.append(late)
            if end in ("paused", "released"):  # Standard still fits the recipient I asked on: a Max taken anew
                ctx.messages.append(again)
                ctx.unsent_max = UnsentMax(low, "low", list(wish["sent"]), WORK, rows=[again], stamps=_stamps(tool_ctx))
                ctx.context_fit_plan = SimpleNamespace(name="max-2", reproject_transcript=lambda rows, _mode: list(rows))
                ctx.active_context_mode = "max"
                assert hint(lambda _request: True)(_request(ROOM - 1_000, "max-2"))  # admitted, never dispatched
                if end == "paused":
                    raise ModelWaitInterrupted("owner_pause", role="main")
                hint.heard(_capture("released", "a2", sha="max-2"))  # released before its bytes
            elif end == "replaced":  # the request it prepared went
                assert hint(lambda _request: True)(_request(ROOM - 1_000, "low-1", mode="low"))
                hint.heard(_capture("dispatched", "a2", sha="low-1"))
    except ModelWaitInterrupted:
        assert end == "paused"
    assert late in ctx.messages and again not in ctx.messages and ctx.unsent_max is None
    if end in ("not_started", "replaced"):
        assert (ctx.context_fit_plan, ctx.active_context_mode, hint.left) == (low, "low", False)
        assert (notice in ctx.messages) is (end == "replaced") and _stamps(tool_ctx) == (None, ["compaction"])
        assert asked_max(ctx) is (wish if end == "not_started" else None) and adopted == []
        assert "_reasoning_retired_round" not in usage
        assert usage.get("reasoning_retired") == (None if end == "not_started" else 1)
        return
    assert (ctx.context_fit_plan, ctx.active_context_mode, hint.left) == (high, "max", False)
    assert notice in ctx.messages and ctx.messages.index(notice) < ctx.messages.index(late)
    assert (tool_ctx.context_fit_plan, tool_ctx.active_context_mode, tool_ctx._max_wish) == (high, "max", None)
    assert tool_ctx.messages is ctx.messages and adopted == [("max", "max")] and tool_ctx._view_forms == ["F5:page"]
    assert _stamps(tool_ctx) == ({"system": "max_return"}, ["compaction", "max_return"])  # its rebuild names its send
    assert usage["_reasoning_retired_round"] == trial.retired[1]  # the round's record as that request stated it
    assert (usage["reasoning_retired"], usage["prompt_prefix_breaks"]) == (1, 1)  # counted once, when it left


@pytest.mark.parametrize("later", ["elsewhere", "short", "same"])
def test_an_unproven_dispatch_exempts_no_later_attempt_of_its_call(monkeypatch, later):
    """While its call goes on, a dispatch no release has disproved gives the Max no exemption: the next physical attempt
    carrying it is checked as the first was, refused before its bytes where it is bound for another recipient or leaves
    too little, admitted where it matches and fits. A refused one this call reports (``rebound``) goes to the Low fold in
    its place, whose line says only that it did not go on this attempt; a wait that prepares the request anew leaves it
    to be decided again, my ask kept. Either way the request that went stays told, its notice in my rows and the forms
    it named retired, while the view and the slot's stamps are the Low's again."""
    from ouroboros.loop_routes import leave_max, max_heard, max_unfit

    first = _request(ROOM - 1_000)
    ctx, _adopted, _rewritten = _prepared_max(monkeypatch, first)
    tool_ctx, low, notice, wish = ctx.tools._ctx, ctx.unsent_max.low, ctx.unsent_max.rows[0], ctx.tools._ctx._max_wish
    assert max_unfit(ctx, first) is False and max_heard(ctx, _capture("dispatched", "a1"))
    attempt = {"elsewhere": _request(ROOM - 1_000, "max-2", target={**SAVED, "api_key": "synthetic-key-b"}),
               "short": _request(ROOM + 7_000, "max-2"), "same": _request(ROOM - 1_000, "max-2")}[later]
    assert max_unfit(ctx, attempt) is (later != "same")
    assert ctx.unsent_max.admitted == ("max-2" if later == "same" else "")
    assert leave_max(ctx, rebound=later != "same") is True and ctx.unsent_max is None and ctx.context_fit_plan is low
    assert notice in ctx.messages and tool_ctx._view_forms == ["F5:page"] and _stamps(tool_ctx) == (None, ["compaction"])
    said = f"{TOLD} with compact_context mode:max, did not go on this attempt: " in json.dumps(ctx.messages)
    assert (tool_ctx._max_wish, said) == ((wish, False) if later == "same" else (None, True))


@pytest.mark.parametrize("case", ["refused", "released", "went", "before_it"])
def test_a_max_that_leaves_takes_back_only_the_facts_row_written_for_it(monkeypatch, case):
    """The facts row a round writes while a Max stands states that Max and is the trial's own
    (``append_context_facts``), not only while it is fresh: the call's admission clears that mark
    (``_presend_context_fit``) before the ledger's release may still prove the admitted candidate unsent. A Max none of
    whose attempts went takes its row back, refused before its bytes or released, so no later request states a Max that
    never left; one that may have gone leaves it as that request's history. A facts row the round wrote before the trial
    began stays, its mark too: its own request may carry it."""
    from ouroboros import loop_messages
    from ouroboros.context_view_facts import FRESH_FACTS_KEY
    from ouroboros.loop_model_call import _presend_context_fit
    from ouroboros.loop_routes import leave_max, max_heard, max_unfit

    fits = _request(ROOM - 1_000)
    ctx, _adopted, _rewritten = _prepared_max(monkeypatch, fits)
    vars(ctx).update(round_idx=3, active_model="small", active_effort="high", tool_schemas=[])
    monkeypatch.setattr(loop, "_measure_round_main_fit", lambda *_a, **_k: None)
    monkeypatch.setattr(loop_messages, "context_facts_line",
                        lambda call, **_k: f"[CONTEXT_FACTS] round 3 | mode {call.active_context_mode} |")
    trial = ctx.unsent_max
    if case == "before_it":
        ctx.unsent_max, ctx.active_context_mode = None, "low"
    assert loop_messages.append_context_facts(ctx, money={}) and FRESH_FACTS_KEY in ctx.accumulated_usage
    row, ctx.unsent_max, ctx.active_context_mode = ctx.messages[-1], trial, "max"
    if case in ("released", "went"):
        with _presend_context_fit(ctx) as admit:
            assert admit(fits) and not max_unfit(ctx, fits) and max_heard(ctx, _capture("dispatched", "a1"))
            assert case == "went" or max_heard(ctx, _capture("released", "a1"))
        assert FRESH_FACTS_KEY not in ctx.accumulated_usage
    assert leave_max(ctx, rebound=case in ("refused", "before_it")) is True and ctx.unsent_max is None
    assert (row in ctx.messages) is (case in ("went", "before_it")) and DONE in ctx.messages
    assert (FRESH_FACTS_KEY in ctx.accumulated_usage) is (case == "before_it")


def test_a_max_that_went_counts_the_reasoning_it_retired_once(monkeypatch):
    """The signed reasoning a Max's rebuilt system row unbinds is missing only from the requests that carried that Max
    (``take_max``). One whose every attempt was released counts no retirement; one that went counts it as a send's is,
    also where it then leaves to its Low, and once however often its call prepared it. The round's record, which the
    next facts tell, is the Low's again wherever the Max leaves."""
    from ouroboros.loop_routes import leave_max, max_heard, max_unfit
    from ouroboros.transcript_prefix import reasoning_retirement

    fits, fact = _request(ROOM - 1_000), {"index": 0, "cause": "system", "turns": 2, "blocks": 3}
    ctx, _adopted, _rewritten = _prepared_max(monkeypatch, fits)
    usage, high = ctx.accumulated_usage, ctx.context_fit_plan
    trial = replace(ctx.unsent_max, refused_forms=(), retired=(
        fact, *reasoning_retirement(ctx.tools._ctx, fact, ctx.messages, round_idx=3, usage=usage), None))
    for attempt, states, ended, counted in (("a1", ("dispatched", "released"), False, None),
                                            ("a2", ("dispatched",), False, 1), ("a3", ("dispatched",), True, 1)):
        ctx.context_fit_plan, ctx.active_context_mode, ctx.unsent_max = high, "max", replace(trial, dispatched=set())
        usage["_reasoning_retired_round"] = trial.retired[1]
        assert not max_unfit(ctx, fits) and all(max_heard(ctx, _capture(state, attempt)) for state in states)
        assert leave_max(ctx, ended=ended) is (not ended) and ("_reasoning_retired_round" in usage) is ended
        assert (usage.get("reasoning_retired"), usage.get("prompt_prefix_breaks")) == (counted, counted)


def _table():
    """A fictitious element table standing for a capture: a page's link and lead, the story's list, a note and the list
    of notes."""
    return SimpleNamespace(
        eligible={"F5:p1": ("F5", "p1"), "F5l:p1": ("F5l", "p1"), "F5a:story": ("F5a", "story"),
                  "F8:n1": ("F8", "n1"), "F8a:notes": ("F8a", "notes")},
        ids={"F8a": ("notes",)}, level=lambda pairs, _budget: frozenset(pairs))


def _replay(kept, forms, refused=None):
    from ouroboros import memory_floor as floor

    return floor.level_with(SimpleNamespace(room={}), kept, forms, owner_note=True, refused=refused)


def test_a_replay_of_my_forms_does_what_they_did_in_their_order(monkeypatch):
    """``memory_floor.level_with`` takes the forms I chose in my order (a fictitious element table stands for a
    capture): a page's link, its lead, then its link again ends at the link. In a replay (``refused``) a list stands at
    its end beside its parts, wherever in my order they came, unless a later note label unfolded it; a list whose parts
    are gone stands nowhere, and only an address the capture lacks is named. A manual selection keeps its rule."""
    from ouroboros import memory_floor as floor, memory_view as mv

    monkeypatch.setattr(floor, "_elements", lambda _snapshot: _table())
    full, absent = mv.FloorLevel(), []
    assert _replay(full, ["F5:p1", "F5l:p1", "F5:p1"]) == {("F5", "p1")}
    assert _replay(full, ["F5a:story", "F5:gone", "F5:p1"], absent) == {("F5", "p1"), ("F5a", "story")}
    assert _replay(full, ["F5a:story"], absent) == frozenset() and absent == ["F5:gone"]  # it waits, unnamed
    assert _replay(full, ["F5:p1", "F5a:story", "F5l:p1"], []) == {("F5l", "p1")}  # its part went
    assert _replay(full, ["F8a:notes", "F8:n1"], []) == {("F8", "n1")}  # a later label unfolds it
    assert _replay(full, ["F8:n1", "F8a:notes"], []) == {("F8", "n1"), ("F8a", "notes")}
    assert _replay(full, ["F8:n1", "F8a:notes", "F8:n1:whole"], []) == frozenset()
    assert _replay(full, ["F8:n1", "F8a:notes", "F8:n1:whole"]) == frozenset()
    for forms, words in ((["F5a:story"], "Aggregate forms require"), (["F5:gone"], "Unknown or protected")):
        with pytest.raises(ValueError, match=words):
            _replay(full, forms)


def test_a_list_chosen_beside_the_windows_page_stands_with_my_link_to_that_page(work):
    """The real capture's one page. On the Low the window had put the page at its address when I chose the story's
    list, which the manual rule takes there beside it; then I chose that page's own link. On the frame where the window
    cut nothing (the Max I ask back) the replay keeps both, the list beside the page my link brings; where I chose the
    page's lead after the link, the list has no part left there and does not stand."""
    from ouroboros import memory_floor as floor, memory_view as mv

    snapshot = work.start().plan.core.memory_view
    eligible = floor._elements(snapshot).eligible
    page = next(address for address in eligible if address.startswith("F5:") and f"F5l:{address[3:]}" in eligible)
    ident = page.partition(":")[2]
    with pytest.raises(ValueError, match="Aggregate forms require"):
        floor.level_with(snapshot, mv.FULL_VIEW, ["F5a:story"])
    lowered = floor.level_with(snapshot, mv.FULL_VIEW, [page])  # the window's own cut on that Low
    assert dict(floor.level_with(snapshot, lowered, ["F5a:story"]).addressed)["F5a"] == ("story",)
    absent = []
    kept = floor.level_with(snapshot, mv.FULL_VIEW, ["F5a:story", page], owner_note=True, refused=absent)
    assert dict(kept.addressed) == {"F5": (ident,), "F5a": ("story",)} and absent == []
    led = floor.level_with(snapshot, mv.FULL_VIEW, ["F5a:story", page, f"F5l:{ident}"], owner_note=True, refused=absent)
    assert dict(led.addressed) == {"F5l": (ident,)} and absent == []


def test_my_forms_keep_each_choice_once_at_its_latest_place(monkeypatch):
    """``hold_selection`` keeps each address of my applied selections once, at the latest place I chose it, so the list
    never outgrows the forms there are, and its replay does what the whole sequence did, on a level the window cut nothing
    from and on one where it had put a note at its label beside the list of notes. Where a held primary view cannot take
    a form, that hold is released rather than my choice lost."""
    from ouroboros import memory_floor as floor, memory_view as mv
    from ouroboros.primary_route_observation import hold_selection

    history = (["F5:p1"], ["F5a:story"], ["F5l:p1"], ["F5:p1"], ["F8:n1", "F8a:notes"], ["F8:n1:whole"], ["F8:n1"], [])
    owner = SimpleNamespace(_view_forms=None, _primary_view=None)
    for addresses in history:
        hold_selection(owner, addresses, owner_note=True)
    assert owner._view_forms == ["F5a:story", "F5l:p1", "F5:p1", "F8a:notes", "F8:n1:whole", "F8:n1"]
    monkeypatch.setattr(floor, "_elements", lambda _snapshot: _table())
    whole = [address for addresses in history for address in addresses]
    for kept in (mv.FULL_VIEW, mv.FloorLevel((("F8", ("n2",)), ("F8a", ("notes",))))):
        assert _replay(kept, whole, []) == _replay(kept, owner._view_forms, [])

    def untaken(*_args, **_kwargs):
        raise ValueError("Unknown or protected view_address: F5:p2")

    monkeypatch.setattr(floor, "select_view", untaken)
    owner._primary_view = (("primary", False), SimpleNamespace(initial_mode="max"))
    hold_selection(owner, ["F5:p2"], owner_note=True)
    assert owner._primary_view is None and owner._view_forms[-1] == "F5:p2"


@pytest.mark.parametrize("case", ["readable", "journal_unreadable", "my_humans_low"])
def test_a_cold_restore_replays_my_forms_on_each_view_of_its_new_capture(monkeypatch, case):
    """``restored_selection`` replays the forms I chose, in my order and with my note's authority, on each view the new
    capture has (stand-ins record them), whether or not a Max I asked back waits: an address the capture lacks leaves
    my list and one host row names it; a replay that fails leaves the capture, my list and the transcript as they were.
    A capture that cannot read my memory now (``journal_unreadable``) proves no form gone: nothing is replayed, retired
    or said, and my list waits whole for a capture that reads it. Where my human runs the work in Low, the view is
    theirs: nothing of mine is replayed there either."""
    from ouroboros import memory_floor, memory_view as mv
    from ouroboros.primary_route_observation import restored_selection

    readable, replays = case != "journal_unreadable", []

    def level_with(_snapshot, level, addresses, *, owner_note=False, refused=None):
        refused.extend(address for address in addresses if address == "F5:gone")
        return level

    def select_view(plan, mode, addresses, *, owner_note=False, refused=None, **_kw):
        replays.append((mode, list(addresses), owner_note))
        return SimpleNamespace(**{**vars(plan), "chosen": [*plan.chosen, mode]})

    store = {"state": "active"} if readable else {"state": "journal_unreadable", "reason": "OSError: busy"}
    monkeypatch.setattr(memory_floor, "kept_level", lambda _snapshot, _facts: mv.FULL_VIEW)
    monkeypatch.setattr(memory_floor, "level_with", level_with)
    monkeypatch.setattr(memory_floor, "select_view", select_view)
    shown = SimpleNamespace(memory_facts={})
    capture = SimpleNamespace(core=SimpleNamespace(memory_view=SimpleNamespace(active=readable, store_status=store, room={})), chosen=[], max_projection=shown,
                              low_projection=shown, nano_projection=None, projection=lambda _mode: shown,
                              preferred_mode="low" if case == "my_humans_low" else "max")
    owner, messages = SimpleNamespace(_view_forms=["F5:p1", "F5:gone", "F5l:p1"]), [DONE]
    restored = restored_selection(owner, capture, messages)
    if case != "readable":
        assert restored is capture and replays == [] and messages == [DONE]
        assert owner._view_forms == ["F5:p1", "F5:gone", "F5l:p1"]
        return
    assert restored.chosen == ["max", "low"]
    assert replays == [(mode, ["F5:p1", "F5:gone", "F5l:p1"], True) for mode in ("max", "low")]
    assert owner._view_forms == ["F5:p1", "F5l:p1"] and len(messages) == 2
    assert messages[-1] == {"role": "user", "content": f"{KEPT}F5:gone."}

    def failing(*_args, **_kwargs):
        raise ValueError("This actor has no captured memory view")

    monkeypatch.setattr(memory_floor, "select_view", failing)
    assert restored_selection(owner, capture, messages) is capture
    assert owner._view_forms == ["F5:p1", "F5l:p1"] and len(messages) == 2


@pytest.mark.parametrize("asked", [True, False], ids=["asked", "unasked"])
def test_a_reprepared_request_decides_my_ask_before_its_reasoning_and_facts(monkeypatch, tmp_path, asked):
    """A request a wait prepares anew (``_reprepare_waiting_main``) starts from the Low fold of any Max its call never
    sent, rebinds its route, then decides my ask on itself first, as a round's own call does: the reasoning it retires
    and the facts row it writes are those of the view it carries (here the Max it took), and its measure is taken after
    both. Without an ask nothing is decided and the request is measured once. Its message preparation (a sentinel here)
    follows; nothing is sent."""
    from ouroboros import lead_fact, loop_llm_call, loop_messages, loop_model_call

    steps, low, high = [], SimpleNamespace(name="low"), SimpleNamespace(name="max")
    measured = SimpleNamespace(measurement=SimpleNamespace(capacity_total_tokens=1000, raised_reply_tokens=0))

    def step(name, result=None):
        def record(*_args, **_kwargs):
            steps.append((name, ctx.active_context_mode))
            return result
        return record

    def took(call_ctx, disposition):
        steps.append(("take_max", call_ctx.active_context_mode))
        call_ctx.context_fit_plan, call_ctx.active_context_mode = high, "max"
        return disposition

    class Prepared(Exception):
        """The request reached its message preparation: what follows is the send's own."""

    def rebind(_plan, *_args, **_kwargs):
        steps.append(("rebind", ctx.active_context_mode))
        return low, "low"

    def prepare(*_args, **_kwargs):
        raise Prepared

    for module, name, value in ((loop_model_call, "leave_max", step("leave")), (loop_model_call, "take_max", took),
                                (loop_model_call, "carry_contributions", lambda *_a, **_k: None),
                                (loop_model_call, "_fit_route_tool_ceiling", lambda *_a, **_k: None),
                                (loop_model_call, "_project_wake_input", lambda *_a, **_k: False),
                                (loop, "_rebind_context_fit_plan", rebind),
                                (loop, "_measure_round_main_fit", step("measure", measured)),
                                (loop, "_retire_main_reasoning", step("retire")),
                                (loop, "_task_deadline_epoch", lambda *_a, **_k: None),
                                (loop_messages, "append_context_facts", step("facts")),
                                (lead_fact, "wait_card_switched", lambda *_a, **_k: False),
                                (loop_llm_call, "_prepare_main_messages", prepare)):
        monkeypatch.setattr(module, name, value)
    tool_ctx = SimpleNamespace(task_id=TASK, _max_wish={"sent": ["openai", "small", "", "scope"]} if asked else None)
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=tool_ctx), messages=[DONE], active_model="small",
                          active_use_local=False, active_context_mode="low", context_fit_plan=low, tool_schemas=[],
                          fallback_source=None, llm=None, accumulated_usage={}, drive_root=tmp_path, task_id=TASK,
                          event_queue=None, round_idx=1)
    with pytest.raises(Prepared):
        loop_model_call._reprepare_waiting_main(ctx, {"model": "small", "model_role": "main"})
    assert steps == ([("leave", "low"), ("rebind", "low"), ("measure", "low"), ("take_max", "low"),
                      ("retire", "max"), ("facts", "max"), ("measure", "max")] if asked else
                     [("leave", "low"), ("rebind", "low"), ("retire", "low"), ("facts", "low"), ("measure", "low")])


# The round limit's last request (``loop_forced_finalization._call_forced_model_once``, ``loop_routes.final_send``).


def _facts(rows):
    """The facts rows a request carried, oldest first, as its recipient got them."""
    return [row["content"] for row in rows if str(row.get("content")).startswith("[CONTEXT_FACTS]")]


def _final_rails(monkeypatch):
    """Each forced rail's reason (``_forced_final_answer``) and the system row each reasoning retirement judged
    (``transcript_prefix.retire_unbound_reasoning``: a send's own, or the trial of a Max I asked back), heard at their
    seams, both run as they are."""
    from ouroboros import transcript_prefix

    rails, retired = [], []
    forced, retire = loop._forced_final_answer, transcript_prefix.retire_unbound_reasoning
    monkeypatch.setattr(loop, "_forced_final_answer", lambda ctx, **kw: rails.append(kw["reason_code"]) or forced(ctx, **kw))
    monkeypatch.setattr(transcript_prefix, "retire_unbound_reasoning",
                        lambda slot, messages, tools: retired.append(deepcopy(messages[0])) or retire(slot, messages, tools))
    return rails, retired


def test_the_round_limits_last_request_carries_the_max_i_asked_back_in_one_send(work, monkeypatch):
    """The fold freed the room; then I ask alone, and the round limit falls on the very next request. That forced
    request decides my ask as any request of mine does, its forced instruction among the rows measured: my human's Max,
    the start's system row byte for byte and the mode its attempt reports, in one send. Its rows as the recipient got
    them say so: the last facts row is this request's, Max, after every earlier facts row exactly as the previous request
    carried it; and its last reasoning retirement judged the very system row it sends, not the Low one before it. The
    rail stays the round limit's; nothing refused or sent twice, the Max then the work's view and my ask answered."""
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "3")
    rails, retired = _final_rails(monkeypatch)
    alone = _view("alone", view_address=[MAX_RETURN])
    start, moved, folded, final = work.start().sends(_move("small"), _fold("fold"), alone, DONE)
    assert (moved.mode, folded.mode) == ("low", "low") and NOTE in folded.text and LONG not in folded.text
    assert "[ROUND_LIMIT]" in final.text and "[ROUND_LIMIT]" not in folded.text
    assert (final.model, final.mode, final.profile, final.system) == ("small", "max", "owner_max", start.system)
    rows, earlier = _facts(final.rows), _facts(folded.rows)
    assert rows[:-1] == earlier and folded.told.startswith("low for this window")
    assert earlier[-1].startswith(f"[CONTEXT_FACTS] round 3 of 3 max | mode {folded.told} |")
    assert rows[-1].startswith("[CONTEXT_FACTS] round 4 | mode max |") and final.told == "max"
    assert retired[-1] == work.ctx.messages[0] != retired[-2] and rails == ["round_limit"]
    assert TOLD not in final.text and work.refused == [] and len(work.sent) == 4
    assert getattr(work.ctx, "_max_wish", None) is None and work.ctx.active_context_mode == "max"


def test_the_round_limits_last_request_keeps_the_low_and_says_why_where_max_cannot_hold(work, monkeypatch):
    """Asked alone beside both readings, the round limit's request cannot hold Max with the work's room and the whole
    reply reserve: it goes once in the Low already sent, a host line saying why with the host's numbers; the ask is
    answered there. Its last facts row is still the Low one the previous request carried, and its reasoning was judged
    on that Low alone. The last round alone is no reason: the window is."""
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "2")
    rails, retired = _final_rails(monkeypatch)
    _start, moved, final = work.start().sends(_move("small"), _view("alone", view_address=[MAX_RETURN]), DONE)
    assert "[ROUND_LIMIT]" in final.text and (final.mode, final.system) == ("low", moved.system)
    assert TOLD in final.text and "is not taken on this request" in final.text and "the window holds 300,000" in final.text
    assert "the last request the round limit allows" not in final.text and LONG in final.text and SHORT in final.text
    assert _facts(final.rows) == _facts(moved.rows) and final.told == moved.told and rails == ["round_limit"]
    assert retired[-2] == retired[-1] == work.ctx.messages[0]
    assert work.refused == [] and len(work.sent) == 3 and getattr(work.ctx, "_max_wish", None) is None


def test_the_round_limits_last_max_refused_at_its_seam_goes_low_in_that_place(work, monkeypatch):
    """The connection is saved again while I ask: the round limit's request resolves another recipient than the view I
    saw. Its Max is refused at the send seam before its bytes and its Low goes once in that attempt's place, told why,
    without the Max's facts row: its last facts row is again the Low one the previous request carried. One request
    reaches the provider."""
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "3")
    rails, _retired = _final_rails(monkeypatch)
    work.dispatch["small"] = "api:small#rev-1"

    def resaved(_kwargs):
        work.dispatch["small"] = "api:small#rev-2"
        return _view("alone", view_address=[MAX_RETURN])

    _start, _moved, folded, final = work.start().sends(_move("small"), _fold("fold"), resaved, DONE)
    assert [physical.rendered_mode for physical in work.refused] == ["max"] and len(work.sent) == 4
    assert "[ROUND_LIMIT]" in final.text and (final.mode, final.account, final.system) == (
        "low", "api:small#rev-2", folded.system)
    assert TOLD in final.text and "did not go on this attempt: it was not bound for the connection and account I asked on" in final.text
    assert _facts(final.rows) == _facts(folded.rows) and final.told == folded.told and rails == ["round_limit"]
    assert getattr(work.ctx, "_max_wish", None) is None and work.ctx.active_context_mode == "low"


def test_my_ask_beside_a_fold_in_my_last_tool_turn_is_answered_on_the_one_last_request(work, monkeypatch):
    """I fold and ask Max back beside that fold in the last tool turn the round limit allows. A fold applies only at
    the tool boundary before a round's own request (``_run_round_compaction``, after the limit's check); the round
    limit's request has none, so under these rules the fold cannot apply there and my ask cannot stand on it. That one
    last request says so in a host line, goes in the Low with both readings, its facts as they were, and the rail stays
    the round limit's; the ask is answered and leaves the queued fold."""
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "2")
    rails, _retired = _final_rails(monkeypatch)
    _start, moved, final = work.start().sends(_move("small"), _fold("fold", MAX_RETURN), DONE)
    assert "Max asked back with it, only if it applies" in _result(final.rows, "fold")
    assert "[ROUND_LIMIT]" in final.text and (final.mode, final.system) == ("low", moved.system)
    assert LONG in final.text and SHORT in final.text  # the fold did not apply
    assert (f"{TOLD} with compact_context mode:max, is not taken: the round limit ends the work before the tool boundary "
            "that would apply the fold it came with. It stays Low for this window.") in final.text
    assert _facts(final.rows) == _facts(moved.rows) and final.told == moved.told and rails == ["round_limit"]
    assert work.refused == [] and len(work.sent) == 3 and getattr(work.ctx, "_max_wish", None) is None
    assert "max_return" not in (getattr(work.ctx, "_pending_compaction", None) or {})


@pytest.mark.parametrize("reason", ["", "budget_exhausted", "owner_requested_finalization", "finalization_grace"])
def test_only_the_round_limits_own_request_decides_my_ask(reason):
    """A forced send outside the round limit's own request (a budget wrap-up or its unpredicated resend, Stop's paid
    wrap-up, the finalization grace) goes as it was prepared: no decision, no row, my ask and its queued fold untouched
    for that rail and after it (``final_request`` resets)."""
    from ouroboros.loop_routes import final_request, final_send

    wish, queued = {"sent": ["openai", "small", "", "scope"]}, {"max_return": {"sent": ["openai", "small", "", "scope"]}}
    tool_ctx = SimpleNamespace(_max_wish=wish, _pending_compaction=queued)
    ctx, sent = SimpleNamespace(tools=SimpleNamespace(_ctx=tool_ctx), messages=[DONE]), []
    with final_request(reason):
        assert final_send(ctx, "prepared", lambda physical, **seam: sent.append((physical, seam)) or ("reply", 0.0)) == (
            "reply", 0.0)
    assert final_send(ctx, "prepared", lambda physical, **seam: sent.append((physical, seam)) or ("reply", 0.0))
    assert sent == [("prepared", {})] * 2 and ctx.messages == [DONE] and tool_ctx._max_wish is wish and "max_return" in queued


@pytest.mark.parametrize("window,reply,other,short", [
    (WINDOWS["small"], cb.MAIN_REPLY_RESERVE_TOKENS, 112_500, "37,500"),  # the round's raised reply, which it never asks
    (65_536, 16_384, cb.MAIN_REPLY_RESERVE_TOKENS, "49,152")], ids=["its_calls_ceiling", "its_routes_smaller_cap"])
def test_the_round_limits_max_is_priced_with_the_reply_its_own_sender_asks(monkeypatch, window, reply, other, short):
    """The round limit's forced send never asks the round's raised reply: its wire carries its call's own ceiling
    (``MAIN_LOOP_MAX_TOKENS``), lowered to the cap its route's plan holds (``output_reserve_tokens``: a local server's
    share of its window, a model's own maximum). ``final_send`` prices my Max with that reply, as its send seam counts
    it: where the raised reply, or that ceiling on a window it would fill, leaves the work no room, the reply this send
    really asks does. Fictitious measures and seams; nothing is sent."""
    from ouroboros import loop_routes

    raised = SimpleNamespace(measurement=SimpleNamespace(
        window_record=SimpleNamespace(input_room=lambda asked: window - asked), response_reserve_tokens=reply,
        raised_reply_tokens=other, estimated_input_tokens=window // 2, raw_input_tokens=window // 2,
        measurement_density=1.0))
    assert loop_routes._room_short(raised, window // 4).startswith(
        f"with the memory forms I chose it needs {short} tokens more")
    assert loop_routes._room_short(raised, window // 4, reply=reply) == ""
    asked, sent = [], []
    monkeypatch.setattr(loop_routes, "take_max", lambda _view, measured, *, reply=None: asked.append(reply) or measured)
    monkeypatch.setattr(loop_routes, "_physical_of", lambda _ctx, _view, measured: ("physical", measured))
    monkeypatch.setattr(loop, "_measure_round_main_fit", lambda *_a, **_k: raised)
    tool_ctx = SimpleNamespace(_max_wish={"sent": ["openai", "small", "", "scope"]}, _pending_compaction=None,
                               context_fit_plan=SimpleNamespace(name="low", output_reserve_tokens=reply),
                               active_context_mode="low")
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=tool_ctx), messages=[DONE], active_model="small",
                          active_use_local=False, active_effort="high", round_idx=7, accumulated_usage={})
    with loop_routes.final_request("round_limit"):
        assert loop_routes.final_send(ctx, "prepared", lambda physical, **_seam: sent.append(physical) or ("reply", 0.0)) == (
            "reply", 0.0)
    assert asked == [reply] and sent == [("physical", raised)]


@pytest.mark.parametrize("case", ["same_account", "another_account", "third_account", "unnamed_account", "low_refused",
                                  "timeout_repeat", "pinned", "unproven", "another_candidate"])
def test_the_round_limits_auto_max_goes_where_its_row_binds_or_its_low_is_the_rails_ordinary_last_request(
        monkeypatch, case):
    """The round limit's last request carries the Max I asked on an answer of account A, the wider window: its final
    messages carry that answer's row and its seam admits it for A. Where the engine chooses A, that Max goes once and
    stays. Where it chooses another account, it refuses that operation before any dispatch
    (``invalid_continuation``: the adapter's receipt that this very operation did not start, the attempt released) and
    asks the live wait to prepare it anew; it refuses A's own operation the same way for an older row of B (``pinned``,
    asked and sent on that profile), so the host's line names no other account. That Max goes nowhere and my ask is
    answered; its Low goes once in the refused attempt's place as this rail's ordinary last request. It is measured once,
    on the plan it had, when nothing more changes its rows: the host's line why, a row the refused send added late and my
    signed reasoning are counted with the tools it carries, and the rail's own sender gets that measure and the attempt's
    place, no reply ceiling or admission besides. It carries no continuation of that source, the older one of B included,
    so whichever account its own operation is given takes it, B, C or one the receipt did not name: nothing pins B, and
    neither B's window nor C's is a fact of that measure. A refusal of that Low is the rail's own; under a timeout's
    repeat nothing more goes. Controls keep the old behaviour, the reprepare reaching the caller, my ask waiting and the
    rows as they were: a receipt that does not prove that operation unstarted, and a refusal of another candidate than
    the one the seam admitted. The engine here judges a request by its rows alone. Fictitious accounts and seams; nothing
    is sent."""
    from ouroboros import loop_model_call, loop_routes, model_wait, task_pacing
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched
    from ouroboros.llm_substitution import answered_continuation, route_account, sought_continuation
    from ouroboros.loop_llm_call import TIMEOUT_REPEAT_KEY
    from ouroboros.loop_routes import UnsentMax, final_request, final_send
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.physical_attempt_context import dispatched
    from ouroboros.tools.compact_context import answered_recipient

    account_c = {**ACCOUNT_A, "credentialProfileId": "account-c", "accountFingerprint": "fingerprint-c"}
    chosen = {"same_account": [ACCOUNT_A], "pinned": [ACCOUNT_A] * 2, "third_account": [ACCOUNT_B, account_c],
              "unnamed_account": [ACCOUNT_B, account_c], "low_refused": [ACCOUNT_B, account_c]}.get(case, [ACCOUNT_B] * 2)
    refused = case not in ("same_account", "unproven", "another_candidate")
    answer, pin = _answer(ACCOUNT_A), "account-a" if case == "pinned" else ""
    target = _auto_target(f"pin:{pin}" if pin else "auto")
    sent = answered_recipient(_request(ROOM - 1_000, "low-1", mode="low", target=target), (answer, ACCOUNT_A),
                              _auto_plan(ACCOUNT_A, account_pin=pin))
    observed = {"source": "codex", "model": "fictitious"} if case == "unnamed_account" else dict(chosen[0])
    low_a, max_a = (SimpleNamespace(name=name, output_reserve_tokens=cb.MAIN_REPLY_RESERVE_TOKENS,
                                    reproject_transcript=lambda rows, _mode: list(rows)) for name in ("low-a", "max-a"))
    signed = {"role": "assistant", "content": "Thought.", "reasoning_details": [
        {"type": "reasoning.text", "text": "private", "signature": "sig-1"}]}
    older = [] if case == "same_account" else [_answer(ACCOUNT_B, payload="opaque-b1")]
    late, carried = "A host row this send added.", [{"type": "function", "function": {"name": "read_file"}}]
    messages = [{"role": "user", "content": "Finish the work."}, *older, signed, answer,
                {"role": "user", "content": "[ROUND_LIMIT] Answer now."}]
    tool_ctx = SimpleNamespace(_max_wish={"sent": sent}, _pending_compaction=None, context_fit_plan=low_a,
                               active_context_mode="low")
    wish = tool_ctx._max_wish
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=tool_ctx), messages=messages, tool_schemas=deepcopy(carried),
                          active_model=AUTO_MODEL, active_use_local=False, active_effort="high", round_idx=7,
                          accumulated_usage={})
    measured, rebinds, retired, sends = [], [], [], []

    class Waiter:  # the live wait's own reprepare seams (``TaskModelWait``), with no task behind them
        register_reprepare = model_wait.TaskModelWait.register_reprepare
        reprepare = model_wait.TaskModelWait.reprepare

    def take(view, measure, *, reply=None):  # the trial as ``take_max`` leaves it where Max holds
        own = {key: value for key, value in signed.items() if key != "reasoning_details"}
        view.messages[view.messages.index(signed)] = own
        view.unsent_max = UnsentMax(low_a, "low", list(view.tools._ctx._max_wish["sent"]), WORK, copies=[(own, signed)])
        view.context_fit_plan, view.active_context_mode = max_a, "max"
        return measure

    def measure(view, **kwargs):
        measured.append(SimpleNamespace(plan=view.context_fit_plan.name, kwargs=kwargs, rows=deepcopy(view.messages),
                                        schemas=deepcopy(view.tool_schemas)))
        return measured[-1]

    def send(physical, **seam):
        if not sends:  # a row the first attempt adds after its request was measured: it stays in the work's rows
            messages.append({"role": "user", "content": late})
        at, rows = len(sends), _send_copy(messages)
        witness = sought_continuation(rows)  # as ``llm_claudexor._accounted_request`` names it
        sends.append(SimpleNamespace(plan=physical.plan, mode=physical.mode, measured=physical.measured, rows=rows,
                                     schemas=deepcopy(ctx.tool_schemas), seam=seam, witness=witness))
        trial = _request(ROOM - 1_000, f"candidate-{at}", mode=physical.mode, target=target, row=witness,
                         **_account_frame_fields(_account_frame(ACCOUNT_A)))
        if "physical_fit_predicate" in seam:  # its seam admits it for the account and window asked on
            assert witness == answered_continuation(answer, ACCOUNT_A) and seam["physical_fit_predicate"](trial) is True
        dispatched(_capture("dispatched", f"a{at}", f"candidate-{at}"))  # the ledger's commitment to send it
        if all(route_account(message["nativeContinuation"]["route"]) == route_account(chosen[at])
               for message in rows if "nativeContinuation" in message):  # the engine's comparison before any dispatch
            return (None if case == "low_refused" and at else f"answered in {physical.mode}"), 0.0
        dispatched(_capture("released", f"a{at}", f"candidate-{at}"))  # the release the refusal proves: nothing went
        refusal = ClaudexorModelNotDispatched({"code": "invalid_continuation", "message": "bound to another account"},
                                              model_role="main", operation_id="op-1", route={**observed, "model": None})
        refusal.no_start_operation = "" if case == "unproven" else "op-1"
        refusal.physical_attempt_capture = _capture("released", f"a{at}", "other" if case == "another_candidate" else
                                                    f"candidate-{at}")
        if case == "timeout_repeat":
            ctx.accumulated_usage[TIMEOUT_REPEAT_KEY] = {"state": "granted"}
        try:
            with ua.bind_physical_attempt_context(trial.physical_context):
                try:
                    raise refusal
                except ClaudexorModelNotDispatched:  # the adapter's no-start repair asks the live wait to prepare anew
                    model_wait.current_model_wait().reprepare(
                        "main", {"_model_observed_route": {**observed, "_native_reset": True}})
        except ModelWaitInterrupted as error:
            error.attempt_position = 1  # ``loop_llm_call`` names that attempt's place in its call
            raise
        raise AssertionError("a reprepare inside a physical attempt never returns")

    waiter = Waiter()
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: waiter)
    monkeypatch.setattr(task_pacing, "wrapup_model_options", lambda _ctx: {"model_role": "main",
                                                                           "model_account_override": None})
    monkeypatch.setattr(loop_model_call, "_adopt_view_facts", lambda *_args: None)
    monkeypatch.setattr(loop_routes, "take_max", take)
    monkeypatch.setattr(loop_routes, "_physical_of", lambda _ctx, view, fit: SimpleNamespace(
        plan=view.context_fit_plan.name, mode=view.active_context_mode, measured=fit))
    monkeypatch.setattr(loop, "_measure_round_main_fit", measure)
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda plan, *_args, **kwargs: (
        rebinds.append(kwargs) or (plan, kwargs["start_mode"])))
    monkeypatch.setattr(loop, "_retire_main_reasoning", lambda view: retired.append(view.context_fit_plan.name))
    with final_request("round_limit"):
        if case == "same_account" or refused:
            result = final_send(ctx, "prepared", send)
        else:
            with pytest.raises(ModelWaitInterrupted):
                final_send(ctx, "prepared", send)
    told, facts = json.dumps(ctx.messages), "my human's Max I asked back goes in this request"
    assert rebinds == retired == [] and all(fit.kwargs == {"automatic_pass_used": False} for fit in measured)
    first, *later = sends
    assert (first.plan, first.mode, list(first.seam)) == ("max-a", "max", ["physical_fit_predicate"])
    if case == "same_account":
        assert result == ("answered in max", 0.0) and later == [] and [fit.plan for fit in measured] == ["low-a", "max-a"]
        assert (tool_ctx._max_wish, tool_ctx.context_fit_plan, tool_ctx.active_context_mode) == (None, max_a, "max")
        assert any(message is answer for message in ctx.messages) and "nativeContinuation" in answer
        assert facts in told and TOLD not in told
        return
    assert facts not in told  # the Max's facts row left with it
    if not refused:
        assert later == [] and [fit.plan for fit in measured] == ["low-a", "max-a"]
        assert tool_ctx._max_wish is wish and TOLD not in told and "nativeContinuation" in answer
        assert all(any(message is kept for message in ctx.messages) for kept in (answer, signed))
        return
    line = (f"{TOLD} with compact_context mode:max, did not go on this attempt: the engine refused it before any "
            "dispatch: it did not accept a continuation it carried. It stays Low for this window.")
    assert line in told and told.count(TOLD) == 1 and tool_ctx._max_wish is None
    if case == "timeout_repeat":
        assert result == (None, None) and later == []
        return
    (low,) = later
    assert result == (None if case == "low_refused" else "answered in low", 0.0)
    assert (low.plan, low.mode, low.seam, low.witness) == ("low-a", "low", {"first_attempt": 1}, "")
    assert [fit.plan for fit in measured] == ["low-a", "max-a", "low-a"] and low.measured is measured[-1]
    assert low.measured.rows == low.rows and low.measured.schemas == low.schemas == carried  # counted as it goes
    counted = json.dumps(low.measured.rows)
    assert line in counted and late in counted and signed in low.measured.rows
    assert not any("nativeContinuation" in message for message in low.measured.rows)


@pytest.mark.parametrize("case", ["refused", "later_place", "refused_again", "unproven", "unreleased", "pinned_now",
                                  "control", "timeout_repeat", "named_recipient", "unfolded", "my_humans_low",
                                  "my_humans_max"])
def test_a_folded_low_i_could_ask_no_max_from_goes_once_more_where_the_round_limits_engine_refused_it(
        work, monkeypatch, case):
    """The window took Low on plain Auto, whose answers here name no recipient: my fold stands, Max asked alone is
    declined, so no ask of mine reaches the round limit's last request. The engine refuses that Low before any dispatch
    for a continuation it carries (``invalid_continuation``: the receipt that its very operation did not start, its
    attempt released) and its adapter asks the live wait to prepare it anew, which this rail alone has nobody for. That
    Low goes once more in the refused attempt's place in its call, as this rail's ordinary send: the same rows, my fold
    and the forced instruction among them, without that source's continuations. Its own refusal is the rail's, with
    nothing bound around it. What is not that very refusal ends as before: an operation not proven unstarted, an attempt
    not released, a request naming an account, another interruption of the live wait, a timeout's repeat. What is not
    that Low is never bound: one whose view names its recipient, one where no fold of mine stands, my human's own Low,
    and Max. The loop, the fold and the wait are real, the engine synthetic."""
    from ouroboros import llm_attempt, loop_llm_call, loop_routes, model_wait
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched
    from ouroboros.physical_attempt_context import dispatched, observe_dispatch

    class Unavailable(Exception):  # a completed 503, shaped like the SDK's status errors
        status_code, body = 503, {"error": {"message": "upstream overloaded", "code": "server_error"}}

    heard, calls, entered = [], [], []
    attempt_request, forced, model_call, held = (llm_attempt._attempt_request, loop._call_forced_model_once,
                                                 loop.call_llm_with_retry, loop_routes._held_continuation)

    def request(target, payload, **kwargs):  # the fake provider otherwise labels all captures as keyless OpenAI
        if str(target.get("dispatch_account") or "").startswith(("auto", "pin:")):
            target = {**target, "provider": "claudexor", "keyless": False}
        return attempt_request(target, payload, **kwargs)

    def waited(ctx, **kwargs):  # the live wait an assigned task runs under, around the forced call
        with model_wait.task_model_wait_scope(task={"id": TASK}, drive_root=work.ctx.drive_root, event_queue=None,
                                              worker_slot_held=False):
            return forced(ctx, **kwargs)

    def last_turn(_kwargs):  # my last tool turn: its answer carries account A's continuation
        if case == "pinned_now":  # the last request names an account its view did not
            work.dispatch["small"] = "pin:account-a"
        turn = _view("look", inspect=True) if case == "named_recipient" else _view("alone", view_address=[MAX_RETURN])
        return {**turn, "nativeContinuation": _answer(ACCOUNT_A)["nativeContinuation"]}

    def unavailable(_kwargs):
        raise Unavailable("Error code: 503 - upstream overloaded")

    def refuse(kwargs):  # the engine's refusal and the adapter's no-start repair of it
        if case == "control":
            raise model_wait.ModelWaitInterrupted("another_control", role="main")
        if case == "timeout_repeat":
            work.ctx._accumulated_usage[loop_llm_call.TIMEOUT_REPEAT_KEY] = {"state": "granted"}
        if case != "unreleased":
            dispatched(replace(heard[-1], state="released"))
        refusal = ClaudexorModelNotDispatched({"code": "invalid_continuation", "message": "bound to another account"},
                                              model_role="main", operation_id="op-1",
                                              route={"source": "codex", "model": None})
        refusal.no_start_operation = "" if case == "unproven" else "op-1"
        refusal.physical_attempt_capture = heard[-1]
        try:
            raise refusal
        except ClaudexorModelNotDispatched:
            if case == "later_place":  # At the real adapter boundary a missing fit is not an attested replacement.
                from ouroboros.llm_claudexor import _retry_preparation

                target = {"usage_model": "fictitious", "source": "codex", "resolved_model": "fictitious"}
                payload = {"messages": kwargs["messages"], "tools": kwargs.get("tools")}
                if _retry_preparation(target, payload, {"model_role": kwargs["model_role"] or "main"}, refusal) is None:
                    raise  # the adapter preserves its original refusal when repair is unavailable
            else:
                model_wait.current_model_wait().reprepare(kwargs["model_role"] or "main", {
                    "_model_observed_route": {"source": "codex", "model": "fictitious", "_native_reset": True}})
        raise AssertionError("a reprepare inside a physical attempt never returns")

    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "3")
    monkeypatch.setattr(llm_attempt, "_attempt_request", request)
    monkeypatch.setattr(loop, "_call_forced_model_once", waited)
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *args, **kw: calls.append(kw) or model_call(*args, **kw))
    monkeypatch.setattr(loop_routes, "_held_continuation", lambda *args: entered.append(1) or held(*args))
    monkeypatch.setattr(loop_llm_call, "transient_retry_max", lambda _default: 2)
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_k: True)
    rails, _retired = _final_rails(monkeypatch)
    work.dispatch["primary" if case == "my_humans_max" else "small"] = (
        "api:small#rev-1" if case == "named_recipient" else "auto")
    turns = {"unfolded": [_move("small"), _view("look", inspect=True)],
             "my_humans_max": [_fold("fold"), _view("look", inspect=True)]}.get(case, [_move("small"), _fold("fold")])
    ends = {"later_place": [unavailable, refuse], "refused_again": [refuse, refuse]}.get(case, [refuse])
    work.start("low" if case == "my_humans_low" else "max")
    with observe_dispatch(heard.append):
        if case in ("refused", "later_place"):
            work.sends(*turns, last_turn, *ends, DONE)
        else:
            with pytest.raises(model_wait.ModelWaitInterrupted, match=(
                    "another_control" if case == "control" else "model_wait_reprepare_required")):
                work.sends(*turns, last_turn, *ends, DONE)
    finals = work.sent[3:]  # what each carried, then what the work's own rows keep
    carried = [any("nativeContinuation" in row for row in rows)
               for rows in (*(send.rows for send in finals), work.ctx.messages)]
    assert rails == ["round_limit"] and all("[ROUND_LIMIT]" in send.text and TOLD not in send.text for send in finals)
    assert {send.profile for send in finals} == {
        {"my_humans_low": "owner_low", "my_humans_max": "owner_max"}.get(case, "task_local_low")}
    assert work.refused == [] and getattr(work.ctx, "_max_wish", None) is None
    assert entered == ([] if case in ("named_recipient", "unfolded", "my_humans_low", "my_humans_max") else [1])
    if case not in ("refused", "later_place"):
        assert carried == ([True, False, False] if case == "refused_again" else [True, True])
        return
    *_before, went, low = finals
    assert carried == [True] * len(ends) + [False, False]
    assert low.rows == [{key: value for key, value in row.items() if key != "nativeContinuation"} for row in went.rows]
    assert (low.model, low.mode, low.account) == ("small", "low", "auto") and NOTE in low.text and LONG not in low.text
    assert "recorded the recipient it went to" in _result(low.rows, "alone")
    first, again = calls[-2:]
    assert "first_attempt" not in first and again["first_attempt"] == len(ends) - 1
    assert again["physical_context"] is not first["physical_context"] and "physical_fit_predicate" not in again


@pytest.mark.parametrize("grant", ["my_max_restored", "my_max_in_process", "ordinary_restored"])
def test_a_restored_timeout_grant_over_my_max_ask_hands_over_unsent(monkeypatch, tmp_path, grant):
    """#1886's one repeat resends the request that timed out. Where that attempt carried the candidate its send seam
    admitted for my Max ask (``max_heard``), the grant names that candidate (``max_ask``), saved before its backoff. A
    checkpoint restore prepares that ask anew and keeps no exact bytes to resend, so such a restored grant goes unsent:
    the round measures, takes and sends nothing, and the record stays as restored. The call that timed out still repeats,
    and so does a restored grant over any other attempt, here one that went while my Max trial and ask both stood."""
    from ouroboros import loop_llm_call, working_checkpoint
    from ouroboros.loop_forced_finalization import _timeout_repeat_notice
    from ouroboros.loop_llm_call import MAX_ASK_ATTEMPTS_KEY, TIMEOUT_REPEAT_KEY, timeout_repeat_blocked
    from ouroboros.loop_model_call import _call_round_model_once
    from ouroboros.loop_routes import first_contact_guard

    request = _request(ROOM - 1_000)
    ctx, _adopted, _rewritten = _prepared_max(monkeypatch, request)
    usage, saved = ctx.accumulated_usage, []
    monkeypatch.setattr(working_checkpoint, "save_model_call", lambda **_k: saved.append(deepcopy(usage[TIMEOUT_REPEAT_KEY])))
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_k: True)
    timed_out = "other-1" if grant == "ordinary_restored" else "a1"
    with first_contact_guard(ctx) as hint:
        assert hint(lambda _request: True)(request)
        hint.heard(_capture("dispatched", "a1"))  # the candidate the seam admitted for my Max ask went
        hint.heard(_capture("dispatched", "helper-1", sha="helper"))  # another candidate carries no ask
        assert usage[MAX_ASK_ATTEMPTS_KEY] == {"a1": "max-1"}
        usage.update(_last_llm_error_kind="provider_transient", _last_llm_failure={
            "llm_call_id": "llm-first", "physical_attempt_id": timed_out, "failure_code": "provider_transient",
            "error": "Stream timed out after output.", "explicit_timeout": True, "model_output_received": True})
        assert loop_llm_call._stop_after_llm_error(loop_llm_call._LlmErrorContext(
            task_id="child-1", task_type="task", execution_id="execution-1", round_id="execution-1:round:3",
            llm_call_id="llm-first", round_idx=3, attempt=0, model="vendor/fixture", request_ref=None,
            drive_logs=tmp_path / "logs", event_queue=None, accumulated_usage=usage, transient_budget=2,
            configured_api_child=True)) is False  # the call goes on to its one repeat
    record = usage[TIMEOUT_REPEAT_KEY]
    assert saved == [record] and record["state"] == "granted"  # written ahead of the backoff
    assert record.get("max_ask") == (None if grant == "ordinary_restored" else "max-1")
    if grant == "my_max_in_process":
        assert timeout_repeat_blocked(usage) is False  # that very call's prepared request goes again
        return
    restored = {TIMEOUT_REPEAT_KEY: {**record, "recovered": True}}  # as ``resume_from_working`` marks it
    if grant == "ordinary_restored":  # its round goes on to send that repeat, as before
        assert timeout_repeat_blocked(restored) is False and restored == {TIMEOUT_REPEAT_KEY: {**record, "recovered": True}}
        return
    assert _call_round_model_once(SimpleNamespace(accumulated_usage=restored, active_context_mode="low")) == (
        None, None, "low")  # it returned before reading anything else of the round
    assert restored[TIMEOUT_REPEAT_KEY] == {**record, "recovered": True}  # no dispatch claim, no UNKNOWN row
    assert restored["execution_status"] == "infra_failed" and restored["_last_llm_failure"] == record["first"]
    assert ("was not sent (it continued from its working checkpoint, where the Max it had asked for is prepared anew, "
            "so the request that timed out cannot be resent)") in _timeout_repeat_notice(restored, "child-1")
    restored["reason_code"] = "deadline_local"  # a deadline rail that ran before the round keeps its own cause
    assert "was not sent (the task deadline left no room)" in _timeout_repeat_notice(restored, "child-1")


@pytest.mark.parametrize("case", ["unavailable", "not_delivered", "handled"])
def test_a_max_and_its_low_share_the_two_attempts_of_their_call(work, monkeypatch, case):
    """Sol's control on the ordinary round path, with the minimal test transport above (no model) and the call loop's
    limit of two attempts. Unavailable: the Max my ask took goes to the account I asked on and is answered with an
    explicit 503; the connection is saved again meanwhile, so the next attempt's Max form is refused before its bytes,
    and its Low goes in that place within the one attempt left, answered 503 too: two sends, no third, the post-failure
    rails (stand-ins here) sending nothing. Not delivered: the same, the first attempt ending in the engine's receipt
    that nothing of it was delivered, so its dispatch is released; that Max never went, and the Low that follows does not
    carry its facts row, as it does the answered one's. Handled: the adapter first checks the Max for another account;
    refused there, it handles that itself and the call goes on: the Max goes once, to the account I asked on, and no Low
    follows."""
    from ouroboros import context_renewal, loop_llm_call
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched
    from ouroboros.physical_attempt_context import dispatched, observe_dispatch

    class Unavailable(Exception):  # a completed 503, shaped like the SDK's status errors
        status_code, body = 503, {"error": {"message": "upstream overloaded", "code": "server_error"}}

    def unavailable(resaved=""):
        def reply(_kwargs):
            work.dispatch["small"] = resaved or work.dispatch["small"]
            raise Unavailable("Error code: 503 - upstream overloaded")
        return reply

    def not_delivered(_kwargs):
        work.dispatch["small"] = "api:small#rev-2"
        receipt = ClaudexorModelNotDispatched({"code": "transport_not_delivered", "message": "synthetic receipt",
                                               "retryable": True}, model_role="main", operation_id="op-1")
        receipt.physical_attempt_capture = replace(heard[-1], state="released")
        dispatched(receipt.physical_attempt_capture)
        raise receipt

    def fold_then_rotate(_kwargs):  # the next request's adapter checks another account first
        work.rotate["small"] = "api:small#other"
        return _fold("fold", MAX_RETURN)

    heard, ended, recover = [], [], loop._recover_failed_round

    def no_other_route(limit, tools, msg, wait, **kw):  # a failed round's other routes and waits: none here
        if msg is not None:
            return recover(limit, tools, msg, wait, **kw)
        return msg, limit.active_model, limit.active_use_local, kw["context_fit_plan"], kw["active_context_mode"], None

    monkeypatch.setattr(loop_llm_call, "transient_retry_max", lambda _default: 2)
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_k: True)
    monkeypatch.setattr(loop, "_recover_failed_round", no_other_route)
    monkeypatch.setattr(context_renewal, "renew_after_refusal", lambda *_a, **_kw: False)
    monkeypatch.setattr(loop, "_handle_provider_unavailable",
                        lambda limit, **_kw: ended.append(1) or ("unavailable", limit.accumulated_usage, {}))
    work.dispatch["small"] = "api:small#rev-1"
    if case != "handled":
        first = unavailable("api:small#rev-2") if case == "unavailable" else not_delivered
        with observe_dispatch(heard.append):
            *_sent, went, low = work.start().sends(_move("small"), _fold("fold", MAX_RETURN), first, unavailable())
        assert (went.mode, went.account, low.mode, low.account) == ("max", "api:small#rev-1", "low", "api:small#rev-2")
        assert [physical.rendered_mode for physical in work.refused] == ["max"] and len(work.sent) == 4 and ended == [1]
        assert TOLD in low.text and "did not go on this attempt: it was not bound for the connection and account I asked on" in low.text
        assert low.told.startswith("low for this window") and work.handled == []
        assert went.told == "max" and (_facts(went.rows)[-1] in _facts(low.rows)) is (case == "unavailable")
    else:
        *_sent, went = work.start().sends(_move("small"), fold_then_rotate, DONE)
        assert (went.mode, went.account, went.told) == ("max", "api:small#rev-1", "max") and len(work.sent) == 3
        assert work.handled == ["api:small#other"] and work.refused == [] and ended == [] and TOLD not in went.text
        assert work.ctx.active_context_mode == "max"
    assert getattr(work.ctx, "_max_wish", None) is None


def test_a_low_in_a_refused_maxs_place_keeps_that_place_in_its_call(work, monkeypatch):
    """The same transport, the call given four places (``transient_retry_max``). The Max my ask took goes on the first,
    to the account I asked on, and is answered 503 while the connection is saved again; on the second its Max form is
    refused before its bytes and its Low goes in that place. A plain engine fault there is no transient class, so the
    Low repeats only up to the third place, as the call's own request would (``max_retries`` 3), never from the call's
    first place again: two Low sends, then the post-failure rail (a stand-in) sends nothing."""
    from ouroboros import context_renewal, loop_llm_call

    class Unavailable(Exception):  # a completed 503, shaped like the SDK's status errors
        status_code, body = 503, {"error": {"message": "upstream overloaded", "code": "server_error"}}

    def resaved_and_unavailable(_kwargs):
        work.dispatch["small"] = "api:small#rev-2"
        raise Unavailable("Error code: 503 - upstream overloaded")

    def fault(_kwargs):
        raise RuntimeError("synthetic engine fault")

    ended, recover = [], loop._recover_failed_round

    def no_other_route(limit, tools, msg, wait, **kw):  # a failed round's other routes and waits: none here
        if msg is not None:
            return recover(limit, tools, msg, wait, **kw)
        return msg, limit.active_model, limit.active_use_local, kw["context_fit_plan"], kw["active_context_mode"], None

    monkeypatch.setattr(loop_llm_call, "transient_retry_max", lambda _default: 4)
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_k: True)
    monkeypatch.setattr(loop, "_recover_failed_round", no_other_route)
    monkeypatch.setattr(context_renewal, "renew_after_refusal", lambda *_a, **_kw: False)
    monkeypatch.setattr(loop, "_handle_provider_unavailable",
                        lambda limit, **_kw: ended.append(1) or ("unavailable", limit.accumulated_usage, {}))
    work.dispatch["small"] = "api:small#rev-1"
    _start, _moved, went, *lows = work.start().sends(_move("small"), _fold("fold", MAX_RETURN), resaved_and_unavailable,
                                                     fault, fault, fault)
    assert (went.mode, went.account) == ("max", "api:small#rev-1") and ended == [1]
    assert [physical.rendered_mode for physical in work.refused] == ["max"]
    assert [(low.mode, low.account) for low in lows] == [("low", "api:small#rev-2")] * 2
    assert TOLD in lows[0].text and "did not go on this attempt: it was not bound for the connection" in lows[0].text


def _capture_at(snap, level):
    """A new capture of a synthetic ``snap`` (``tests/_memory_view_synthetic``) whose views stand at ``level``, as a cold
    restore's start fit leaves them: the plan ``tests/test_memory_view_lever.plan`` builds, its facts naming that level."""
    from ouroboros import memory_floor as floor, memory_view as mv
    from ouroboros.context_fit import ContextCore, ContextFitPlan, ContextFitProjection, _governance_blocks, _system_blocks

    core = ContextCore("Core", "BIBLE", "", "", "Identity", "Facts", '"Assignment"', memory_view=canonical_view(snap))
    facts = floor.view_facts(snap, level, window_tokens=200000, mode="max", allowances={})
    content = _system_blocks(core, _governance_blocks(None, core, mode="max"), mv.render_story(snap), mv.render_room(snap),
                             mode="max")
    shown = ContextFitProjection("max", json.dumps(content), 10000, 10000, 1.0, memory_facts=facts)
    return ContextFitPlan("capture", "max", "max", "test", "test", "route", "confirmed", False, 200000, 65536,
                          '"Assignment"', shown, replace(shown, mode="low"), core=core)


def test_a_cold_start_brings_my_forms_back_and_my_range_waits_beside_my_humans_newer_words():
    """Real forms on a synthetic capture, no stand-ins (``restored_selection``, ``memory_floor.level_with``): the cold
    restore's new capture stands where the window cut it, my human's newer row at its own address. The forms I chose
    come back on its views in my order: my note's form stands, while my range of rows, which would fold those newer
    words in, waits (named once, kept in my list) and the words keep their address. Where I chose that row myself, the
    range stands there too and nothing is said."""
    from ouroboros import memory_floor as floor, memory_view as mv
    from ouroboros.primary_route_observation import WAITS, restored_selection
    from tests._memory_view_synthetic import room, snapshot, spoken

    words = [spoken(0, "ouroboros", 2000), spoken(1, "human", 2000), spoken(2, "ouroboros", 2000)]
    snap = snapshot(room_facts=room(lane1=words, notes=1))
    newer, note = words[1]["address"], f"F8:{snap.room['notes'][0]['id']}"
    capture = _capture_at(snap, floor.level_with(snap, mv.FULL_VIEW, [f"F7:{newer}"], owner_note=True))
    for mine, waits in ((["F7a:1", note], True), ([f"F7:{newer}", "F7a:1", note], False)):
        owner, messages = SimpleNamespace(_view_forms=list(mine)), [DONE]
        restored = restored_selection(owner, capture, messages)
        for mode in ("max", "low"):
            shown = dict(floor.kept_level(snap, restored.projection(mode).memory_facts).addressed)
            assert shown["F8"] == (note[3:],) and newer in shown["F7"] and ("F7a" in shown) is not waits
        assert owner._view_forms == mine  # nothing of mine is retired: a range that waits stays in my list
        assert messages == ([DONE, {"role": "user", "content": f"{KEPT}F7a:1{WAITS}."}] if waits else [DONE])


def test_the_rows_my_note_took_in_beside_my_range_are_rows_i_named():
    """Real forms on a synthetic capture, no stand-ins: the window had put my human's row at its address when I chose
    a range of rows with my note. That note took the row in (``memory_floor.capsule_rows``), so my forms keep it as a
    row I named, before the range (``hold_selection``): a cold restore's new capture keeps my range on its views, and
    nothing waits or is said. Without that name the range would wait beside those words (the test above)."""
    from ouroboros import memory_floor as floor, memory_view as mv
    from ouroboros.primary_route_observation import hold_selection, restored_selection
    from tests._memory_view_synthetic import room, snapshot, spoken

    words = [spoken(0, "ouroboros", 2000), spoken(1, "human", 2000), spoken(2, "ouroboros", 2000)]
    snap = snapshot(room_facts=room(lane1=words, notes=1))
    newer = words[1]["address"]
    capture = _capture_at(snap, floor.level_with(snap, mv.FULL_VIEW, [f"F7:{newer}"], owner_note=True))
    owner = SimpleNamespace(_view_forms=None, _primary_view=None, context_fit_plan=capture, active_context_mode="max")
    hold_selection(owner, ["F7a:1"], owner_note=True)
    assert owner._view_forms == [f"F7:{newer}", "F7a:1"]
    restoring, messages = SimpleNamespace(_view_forms=list(owner._view_forms)), [DONE]
    restored = restored_selection(restoring, capture, messages)
    for mode in ("max", "low"):
        assert "F7a" in dict(floor.kept_level(snap, restored.projection(mode).memory_facts).addressed)
    assert messages == [DONE] and restoring._view_forms == owner._view_forms


def test_my_whole_note_moves_the_max_frames_cut_to_my_other_note(monkeypatch):
    """Real memory forms, no stand-ins for them: a Max start's own frame (``render_view_for_mode``, its walk floored at
    my tellings) of a capture with two notes, priced with the forms I chose (``FormReplay``) on every cut it weighs. Only
    its bound is given here (``floor_allowances``: between the view with one note shortened and both whole). Alone, the
    walk shortens the first note and holds. With the first note chosen whole, shortening it saves nothing as priced, so
    the walk shortens the second instead and still holds: my whole note stands and Max is not lost for it."""
    from ouroboros import memory_floor as floor, memory_view as mv
    from ouroboros.primary_route_observation import FormReplay
    from tests._memory_view_synthetic import room, snapshot

    facts = room(notes=2)
    for n, entry in enumerate(facts["notes"]):  # a note with its lead keeps my telling when shortened
        entry.update(text=f"Label {n}.\n" + "Authored detail. " * 240, lead_rule=1)
    snap = snapshot(room_facts=facts)
    first, second = (entry["id"] for entry in facts["notes"])
    bound = {"margin": 10**9}
    monkeypatch.setattr(floor, "floor_allowances", lambda **_kw: {"window": None, "margin": bound["margin"],
                                                                   "budget": None, "physical": None})

    def frame(**kwargs):
        return floor.render_view_for_mode(snap, mode="max", owner_mode="max", window_tokens=None, known_window=False,
                                          output_reserve=cb.MAIN_REPLY_RESERVE_TOKENS, ratio=1.0,
                                          non_memory_tokens=0, start_work=True, **kwargs)

    def size(fit):  # the two memory texts the frame prices, its receipt included
        return floor.tokens_of(mv.story_chars(snap, fit.level)) + floor.tokens_of(
            mv.room_chars(snap, fit.level, floor_note=fit.note))

    whole = size(frame(level=mv.FULL_VIEW))
    one_short = max(size(frame(level=floor.level_with(snap, mv.FULL_VIEW, [f"F8:{ident}"])))
                    for ident in (first, second))
    assert one_short < whole
    bound["margin"] = (one_short + whole) // 2
    alone, mine = frame(), frame(choose_level=FormReplay([f"F8:{first}:whole"]))
    assert dict(alone.level.addressed)["F8"] == (first,) and size(alone) <= bound["margin"] < whole
    assert dict(mine.level.addressed)["F8"] == (second,) and size(mine) <= bound["margin"]


def test_a_local_recipient_is_its_endpoint_and_confirmed_instance_never_its_process():
    """The local runtime is keyless, as its route is: the recipient a Max I ask back names is the endpoint the send
    dispatches to and the server instance its window evidence confirmed, read without the network. The process the
    send counted with (``local-instance:<pid>``, only where its input was measured) is no part of it."""
    from ouroboros.llm_attempt import recipient_scope
    from ouroboros.physical_attempt_context import with_dispatch_account
    from ouroboros.tools.compact_context import bound_for

    target = {"provider": "local", "usage_model": "qwen", "base_url": "http://127.0.0.1:8080/v1",
              "local_dispatch_base_url": "http://127.0.0.1:8080/v1", "window_instance_id": "instance-1",
              "context_window_confirmed": True}

    def sent(account="", **changes):
        scoped = {**target, **changes}
        return SimpleNamespace(provider="local", model="qwen", physical_context=with_dispatch_account(
            _physical(), account, recipient_scope(scoped)))

    assert bound_for(sent()) == bound_for(sent("local-instance:4242")) != []
    assert bound_for(sent(window_instance_id="instance-2")) != bound_for(sent())
    assert bound_for(sent(local_dispatch_base_url="http://127.0.0.1:9090/v1")) != bound_for(sent())
    unconfirmed = {"context_window_confirmed": False}
    assert bound_for(sent(**unconfirmed)) == bound_for(sent(window_instance_id="instance-2", **unconfirmed))


@pytest.mark.parametrize("ordinary", [False, True], ids=["signed-padding", "visible-padding"])
def test_max_start_frame_does_not_charge_reasoning_its_changed_prefix_retires(work, ordinary):
    """The reply to the folded Low asks for Max. The same padding fits only when it is a signed block the
    new Max system prefix would retire; if it is visible text, Low keeps the text and its valid signature."""
    padding = _Quiet("A" * (4 * 120_000))
    spoken, signature = "VISIBLE-ASK", "fixture-signature"

    def ask(_kwargs):
        return {**_view("signed-ask", view_address=[MAX_RETURN]),
                "content": spoken + padding if ordinary else spoken,
                "reasoning_details": [{"type": "reasoning.encrypted", "format": "anthropic-claude-v1",
                                       "index": 0, "data": "AAAA" if ordinary else padding,
                                       "signature": signature}]}

    wide, moved, low, decided = work.start().sends(_move("small"), _fold("fold"), ask, DONE)
    assert (wide.mode, moved.mode, low.mode, low.model) == ("max", "low", "low", "small")
    assert NOTE in low.text and LONG not in low.text and TOLD not in low.text
    assert _result(decided.rows, "signed-ask").startswith("Max asked back:")
    row = next(r for r in decided.rows if any(c["id"] == "signed-ask" for c in r.get("tool_calls") or []))
    assert NOTE in decided.text and LONG not in decided.text and decided.model == "small" and work.refused == []
    if ordinary:
        assert (decided.mode, decided.system) == ("low", low.system)
        assert "is not taken on this request" in decided.text
        assert row["content"] == spoken + padding and row["reasoning_details"][0]["signature"] == signature
    else:
        assert (decided.mode, decided.told, decided.system) == ("max", "max", wide.system)
        assert row["content"] == spoken and "reasoning_details" not in row


@pytest.mark.parametrize("fallback", [False, True])
def test_max_frame_prices_the_catalogue_its_ollama_send_can_carry(monkeypatch, fallback):
    """The same tag that asked for Max can lose tool support before this frame. A possible fallback still needs the catalogue."""
    from ouroboros import llm_ollama_policy, loop_model_call, memory_view as mv
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.loop_routes import _max_frame
    from tests._memory_view_synthetic import room, snapshot

    plan = replace(_capture_at(snapshot(room_facts=room()), mv.FULL_VIEW), provider="openai-compatible")
    record = WindowRecord("route", input=WindowLimit(110_000, "input", "server_metadata"),
                          reserve=cb.MAIN_REPLY_RESERVE_TOKENS)
    measured = SimpleNamespace(measurement=SimpleNamespace(window_record=record, measurement_density=1.0,
                                                           reprojection_input_tokens=None))
    rows = [{"role": "system", "content": "Prior Low."}, {"role": "user", "content": "Continue."}]
    schemas = [{"type": "function", "function": {"name": "memory_read", "description": _Quiet("A" * 600_000),
                                                 "parameters": {"type": "object", "properties": {}}}}]
    ctx = SimpleNamespace(context_fit_plan=plan, messages=rows, tools=SimpleNamespace(_ctx=SimpleNamespace()),
                          tool_schemas=schemas, active_effort="medium", active_model=plan.model,
                          llm=SimpleNamespace(_resolve_remote_target=lambda _model: {}))
    monkeypatch.setattr(llm_ollama_policy, "held_without_tools", lambda _target: True)
    monkeypatch.setattr(loop_model_call, "_fallback_route_follows", lambda *_a, **_kw: fallback)
    frame, _why = _max_frame(ctx, measured)
    assert (frame is not None) is (not fallback)
    assert ctx.tool_schemas is schemas


def test_an_uncharged_signature_restores_the_report_even_when_the_charged_frame_keeps_max():
    """Both walks can take Max. Only the one priced as it will go can keep the whole report. When that
    same candidate already matches the recorded prefix, its valid signature cannot be credited away."""
    from ouroboros import memory_view as mv
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.loop_routes import _max_frame
    from tests._memory_view_synthetic import pages, room, snapshot

    report = "Physical evidence from the complete report."
    page = {**pages(1, 0)[0], "text": "A report of the work.\n" + (report + " ") * 4_500, "lead_rule": 1}
    plan = replace(_capture_at(snapshot(room_facts=room(), story=[page]), mv.FULL_VIEW), provider="openrouter")
    record = WindowRecord("route", input=WindowLimit(110_000, "input", "server_metadata"),
                          reserve=cb.MAIN_REPLY_RESERVE_TOKENS)
    priced = SimpleNamespace(measurement=SimpleNamespace(window_record=record, measurement_density=1.0,
                                                          reprojection_input_tokens=None))
    answer = {"role": "assistant", "content": "A visible answer."}
    signed = {**answer, "reasoning_details": [{"type": "reasoning.encrypted", "format": "anthropic-claude-v1",
                                             "data": _Quiet("A" * 280_000), "signature": "signed"}]}
    rows = [{"role": "system", "content": "The prior Low."}, {"role": "user", "content": "Continue."}, signed]
    slot = SimpleNamespace(_last_context_observation={"messages": rows, "tool_schemas": []})
    ctx = SimpleNamespace(context_fit_plan=plan, messages=rows, tools=SimpleNamespace(_ctx=slot), tool_schemas=[],
                          active_effort="medium")

    charged, why = _max_frame(ctx, priced, priced_rows=rows)
    assert not why and report not in charged[0].max_projection.system_content_json
    actual, why = _max_frame(ctx, priced)
    assert not why and report in actual[0].max_projection.system_content_json
    assert len(signed["reasoning_details"][0]["data"]) == 280_000 and ctx.messages[-1] is signed

    slot._last_context_observation["messages"] = actual[0].reproject_transcript(rows, "max")
    matching, why = _max_frame(ctx, priced)
    assert not why and report not in matching[0].max_projection.system_content_json


def test_a_signed_ask_whose_max_is_refused_as_it_goes_keeps_its_reasoning_in_the_low(work, monkeypatch):
    """The reply asking for Max carries signed reasoning, which the trial Max retires on its own copy (its new system
    row unbinds that signature). The send then adds a row that leaves the final request without the work's room: the
    Max is refused before its bytes and its Low goes in that place. Nothing of the trial stays: the Low carries the
    ask's row as it was, its signature included; no request says reasoning was retired, and no retirement is counted,
    since a Max that never went changed no history."""
    from ouroboros import capability_breakage, transcript_prefix

    spoken, signature, padding = "VISIBLE-ASK", "fixture-signature", _Quiet("A" * (4 * 20_000))
    added, trials, counted = [], [], []
    original = capability_breakage.append_change_row
    retire, count = transcript_prefix.retire_unbound_reasoning, transcript_prefix.count_reasoning_retirement

    def growing(ctx, *args, **kwargs):  # once, and only beside the Max this round prepared (``unsent_max``)
        if getattr(ctx, "unsent_max", None) is not None and not added:
            added.append(ctx.messages.append({"role": "user", "content": GROWTH}))
            return True
        return original(ctx, *args, **kwargs)

    def ask(_kwargs):
        return {**_view("signed-ask", view_address=[MAX_RETURN]), "content": spoken,
                "reasoning_details": [{"type": "reasoning.encrypted", "format": "anthropic-claude-v1", "index": 0,
                                       "data": padding, "signature": signature}]}

    monkeypatch.setattr(capability_breakage, "append_change_row", growing)
    monkeypatch.setattr(transcript_prefix, "retire_unbound_reasoning", lambda *args: trials.append(retire(*args)) or trials[-1])
    monkeypatch.setattr(transcript_prefix, "count_reasoning_retirement",
                        lambda *args, **kwargs: counted.append(args) or count(*args, **kwargs))
    _start, _moved, low, sent = work.start().sends(_move("small"), _fold("fold"), ask, DONE)
    assert [physical.rendered_mode for physical in work.refused] == ["max"] and len(added) == 1
    assert any(fact and fact["blocks"] for fact in trials)  # the trial retired it, on its own copy
    assert (sent.mode, sent.system) == ("low", low.system) and GROWTH.strip() in sent.text
    assert TOLD in sent.text and "did not go on this attempt: as it went out it needed" in sent.text
    row = next(r for r in sent.rows if any(c["id"] == "signed-ask" for c in r.get("tool_calls") or []))
    assert row["content"] == spoken and [detail["signature"] for detail in row["reasoning_details"]] == [signature]
    assert "Earlier reasoning not replayed" not in sent.text and counted == []
    assert getattr(work.ctx, "_max_wish", None) is None and work.ctx.active_context_mode == "low"
