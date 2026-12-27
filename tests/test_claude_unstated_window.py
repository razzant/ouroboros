"""A Main start on Claude Code while nothing states its window, and what its first reply teaches (#6092's follow-up).

Claude Code names a model's window only in its first reply. A new work or a cold return used to send my whole memory
there, about 14 million tokens, and nothing any reply counted was kept: the source names no account fingerprint and
answers an alias with a full model name. Now such a start is prepared within the line's documented maximum, which is
named apart from a window, refuses nothing and gives way to any fact.
"""
from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import pytest

from ouroboros import capability_evidence as ce, context_fit as cf
from ouroboros.context_budget import READ_PASSES, REFUSAL_PASSES
from ouroboros.response_limits import CLAUDE_CODE_MAXIMUM
from tests import _memory_view_synthetic as syn
from tests._context_source_fixtures import _observation, _tool
from tests._native_model_testing import (  # noqa: F401 - the simulated engine and its Main loop
    ANSWERED, CLAUDE, MODEL, ROUTE, SOURCES, _answered, _bounded_creates, _loop_tools, _pool_quota, _reply, _turn_engine,
    claude, live_wait, main_call, run_simulated_model_loop, setup, transport)
from tests._usage_store_testing import ledger_rows

ALIAS = "claudexor::claude=opus"
KIMI = "claudexor::kimi=k3"  # another source of the same engine that may state no window


def _catalog(source="claude", **limits):
    """A login's own catalog row; Claude Code's names no fingerprint and, before its first reply, no limits."""
    from ouroboros.provider_models import parse_claudexor_model

    names = {parse_claudexor_model(name)[1] for name in (CLAUDE, ALIAS, KIMI)}
    return {"source": source, "credentialProfileId": f"{source}-login", "accountFingerprint": None,
            "observedAt": ce.utc_now_iso(), "provenance": f"{source}_cli_initialize",
            "models": [{"id": name, "contextWindow": None, "maxOutputTokens": None, **limits} for name in sorted(names)]}


@pytest.fixture
def settings(monkeypatch, tmp_path):
    """The owner's settings and the engine's catalog a start reads: Main on Claude Code with no Context window."""
    from ouroboros import config, server_runtime
    from ouroboros.llm import LLMClient

    own = SimpleNamespace(model=CLAUDE, windows={}, accounts={}, catalog=_catalog(), asked=[])
    base, root = config.runtime_settings, tmp_path / "data"

    def read(_source, profile=None, **_kw):
        own.asked.append(profile)
        return own.catalog(profile) if callable(own.catalog) else own.catalog

    own.read = read
    monkeypatch.setenv("OUROBOROS_MODEL", CLAUDE)
    monkeypatch.setattr(config, "runtime_settings", lambda: {
        **base(), "OUROBOROS_MODEL": own.model, "OUROBOROS_MODEL_CONTEXT_WINDOWS": dict(own.windows),
        "OUROBOROS_MODEL_ACCOUNTS": dict(own.accounts)})
    monkeypatch.setattr(config, "DATA_DIR", root)  # the simulated engine's own tree too
    monkeypatch.setattr(server_runtime, "apply_runtime_provider_defaults", lambda s: (s, False, []))
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: root)
    monkeypatch.setattr(LLMClient, "claudexor_model_catalog", staticmethod(read), raising=False)
    return own


def _core(pages, conversations=120, assignment="Assignment"):
    """My core beside a memory in live shape: every page and conversation has a telling of its own."""
    from ouroboros.memory_view_job import canonical_view

    memory = syn.snapshot(story=syn.placed_pages(pages, 2_500), conversations=[
        syn.conversation(i, words=6, word_chars=800) for i in range(conversations)], room_facts=syn.room(
            "1", lane2=12, lane1=[syn.spoken(i, "human", 2_000) for i in range(4)]))
    return cf.ContextCore("Core governance. " * 1_500, "BIBLE text. " * 300, "ARCH text. " * 800, "DEV text. " * 300,
                          "Semi stable.", "Dynamic.", json.dumps(assignment), memory_view=canonical_view(memory))


SAVED = {"route": {"active_model": CLAUDE, "active_use_local": False, "active_effort": "none"},
         "messages": [{"role": "assistant", "content": "Continue."}], "context_model_role": "main"}


def _start(core, model=CLAUDE, *, resumed=None, mode="max", lead=False):
    """A task's own start, or its cold return in a new process by the route and role its state saved."""
    from ouroboros import held_notes, owner_wait

    task = {"id": "tstart", "chat_id": 1, "model": model, "model_role": "main", "task_metadata": {"model_role": "main"}}
    if lead:
        task = {"id": "tstart", "chat_id": 1, "task_metadata": {
            "lead": {"source": "room", "model": model, "use_local": False}}}
    ask = cf.RouteQuestion(task, cf.resolve_context_fit_route) if lead else cf.resolve_context_fit_route
    if resumed:
        core = dataclasses.replace(core, held_note_resume=held_notes.restored_capture(resumed))
        ask, _effort = owner_wait.context_start_route(SimpleNamespace(task_metadata={}), task, resumed, "high")
    return cf.build_context_fit_plan(None, core, task, preferred_mode=mode, route_resolver=ask)


def _sent(plan, mode=None):
    """The start as its first send holds it: its system text, and its tokens beside the whole reply reserve."""
    shown = plan.projection(mode or plan.initial_mode)
    return shown, json.dumps(shown.system_message(), ensure_ascii=False), shown.calibrated_tokens + plan.output_reserve_tokens


@pytest.mark.parametrize("resumed", [None, SAVED], ids=["first-dispatch", "cold-return"])
def test_a_start_nothing_states_a_window_for_is_finite_whole_in_its_core_and_says_what_bounded_it(settings, resumed):
    core = _core(2_400)  # about 1.9M estimated tokens of memory: more than any window of the line
    plan = _start(core, resumed=resumed)
    shown, text, tokens = _sent(plan)
    assert plan.model == CLAUDE and tokens <= CLAUDE_CODE_MAXIMUM
    assert (plan.initial_mode, plan.window_tokens, plan.window_record.usable) == ("max", 0, None)  # still no window
    assert core.base_prompt in shown.system_message()["content"][0]["text"] and "BIBLE text. " * 300 in text  # whole
    floor = shown.memory_facts["floor"]
    assert (floor["window_tokens"], floor["preparation_limit_tokens"]) == (None, CLAUDE_CODE_MAXIMUM)
    assert "the preparation limit (this route states no window) of 1000000 tokens" in text
    assert "the window (1000000" not in text and "window 1,000,000" not in text  # never told as a window


@pytest.mark.parametrize("resume", [False, True], ids=["room-pick", "restored-pick"])
def test_an_explicit_opus_lead_with_no_manual_window_bounds_its_very_first_upload(work, settings, resume):
    """Reproduce a room's own choice, not the configured Main, even on return to a saved transcript."""
    settings.model = KIMI
    slot = work.tools._ctx
    slot.task_model_override = work.ctx.active_model = ALIAS
    slot.task_metadata = {"model_role": "lead", "lead": {"source": "room", "model": ALIAS, "use_local": False}}
    saved = None
    if resume:
        shown = [{"role": "system", "content": "Saved."}, {"role": "user", "content": "Keep this question."}]
        saved = work.resume(shown, shown)
        saved["route"].update(active_model=ALIAS, active_use_local=False,
                              route_choice={"kind": "explicit", "source": "switch_model"})
        saved["context_model_role"] = "lead"
    plan = _start(_core(2400), model=ALIAS, resumed=saved, lead=True)
    assert (plan.model, plan.model_role, plan.window_tokens, plan.account_pin) == (ALIAS, "lead", 0, "")
    text, (sent,), usage = work.run(plan, _answered("Done."))
    assert text == "Done." and (sent["source"], sent["model"], sent["account"]) == ("claude", "opus", {"mode": "auto"})
    assert len(json.dumps(sent, ensure_ascii=False)) < 3_000_000 and len(work.rows()) == 1
    assert usage["_context_prompt_estimate"] + usage["_context_response_reserve_tokens"] <= CLAUDE_CODE_MAXIMUM
    assert "BIBLE text. " * 300 in str(sent["messages"]) and (not resume or "Keep this question." in str(sent["messages"]))


def test_the_limit_cuts_only_what_exceeds_it_and_no_other_source_that_states_no_window(settings, monkeypatch):
    from ouroboros import response_limits

    core = _core(300, conversations=20)  # about 230K estimated tokens of memory
    fits = _start(core)
    monkeypatch.setattr(response_limits, "CLAUDE_CODE_MAXIMUM", 200_000)  # below them
    cut, other = _start(core), _start(core, model=KIMI)
    floors = [plan.projection("max").memory_facts["floor"] for plan in (fits, cut, other)]
    assert [any(floor["steps"].values()) for floor in floors] == [False, True, False]
    assert (other.window_tokens, "preparation_limit_tokens" in floors[2]) == (0, False)  # Max stays unmeasured there
    assert _sent(other)[2] > 200_000 >= _sent(cut)[2]


def test_what_stays_whole_goes_out_past_the_limit_and_no_estimate_refuses_it(settings, monkeypatch):
    from ouroboros import response_limits

    monkeypatch.setattr(response_limits, "CLAUDE_CODE_MAXIMUM", 100_000)
    core = _core(40, conversations=10, assignment="Мои слова. " * 30_000)  # they alone take more than that
    plan = _start(core)
    _shown, text, tokens = _sent(plan)
    assert tokens > 200_000 and plan.user_content_json == core.user_content_json
    assert core.base_prompt in text and "BIBLE text. " * 300 in text


@pytest.fixture
def work(main_call, settings, monkeypatch):  # noqa: F811
    """A Main work on the simulated engine. ``run(plan, *results)`` answers it, and one operation more or fewer fails;
    ``saved`` is the state a new process loads first (``resume``)."""
    from ouroboros import context, loop, owner_wait
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
    from tests._usage_store_testing import attempt_rows_in_start_order

    ctx, gateway, owner, events, decide, _observations = main_call
    for key, value in {"OUROBOROS_CONTEXT_MODE": "max", "OUROBOROS_TASK_REVIEW_MODE": "off", "OUROBOROS_SAFETY_MODE": "off",
                       "OUROBOROS_MAX_ROUNDS": "4", "MCP_ENABLED": "false", "OUROBOROS_MODEL_FALLBACKS": ""}.items():
        monkeypatch.setenv(key, value)
    for key in ("USE_LOCAL_MAIN", "USE_LOCAL_FALLBACK", MODEL_ACCOUNTS_KEY):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(ctx.llm, "claudexor_model_sources", lambda: SOURCES)
    monkeypatch.setattr(ctx.llm, "claudexor_model_catalog", settings.read)
    monkeypatch.setattr(transport, "model_sources", lambda **_kw: SOURCES)
    monkeypatch.setattr(transport, "owned_engine_version", _turn_engine)
    monkeypatch.setattr(context, "_context_fit_route", cf.resolve_context_fit_route)  # the production route builder
    gateway.results, gateway.dispatch = [], []
    tools = _loop_tools(ctx, owner)
    tools._ctx.task_model_override, tools._ctx.task_metadata = CLAUDE, {"model_role": "main"}
    tools._ctx.model_wait_context = owner

    def resume(rows, shown):
        """The state a sleeping work left: its transcript and what of it a reply was already shown."""
        slot, slot.active_model, slot.active_use_local = tools._ctx, tools._ctx.task_model_override, False
        slot._last_context_observation = {**_observation(shown), "revision": "saved"}
        state = json.loads(json.dumps({
            **owner_wait.continuation_state(slot, rows, {"reasoning_notes": [], "tool_calls": []}, {}, 3, [], set()),
            "wait_id": "w-door", "quiz_id": "", "reason": "owner"}))
        slot._last_context_observation = None
        slot.owner_wait_resume = {"wait_id": "w-door", "quiz_id": "", "reason": "owner"}
        slot.owner_wait_callback = lambda _ctx, _checkpoint: "answered"
        loaded = [state]
        monkeypatch.setattr(loop, "load_owner_wait", lambda _ctx, *_a, **_kw: loaded.pop() if loaded else {})
        return state

    def run(plan, *results, dispatch=()):
        before = len(gateway.uploads)
        gateway.results += results
        gateway.dispatch += dispatch or ["response_received"] * len(results)
        ctx.messages[:] = plan.messages_for(plan.initial_mode)
        with monkeypatch.context() as bounded:
            _bounded_creates(bounded, gateway, before + len(results))
            text, usage, _trace = run_simulated_model_loop(ctx, tools, events, plan)
        sent = [payload for payload, _key in gateway.uploads[before:]]
        assert len(sent) == len(results), text
        return text, sent, usage

    return SimpleNamespace(ctx=ctx, tools=tools, gateway=gateway, run=run, resume=resume, events=events, decide=decide,
                           rows=lambda: attempt_rows_in_start_order(ctx.drive_root))


def _exchange(name, chars, **arguments):
    """A recorded tool result of ``chars``; with ``arguments``, a page of a file the work chose to read."""
    call, answer = _tool(f"call-{name}", invocation=name, text=f"{name}: " + "слово " * (chars // 6))
    if arguments:
        call["tool_calls"][0]["function"].update(name="read_file", arguments=json.dumps(arguments))
    return call, answer


@pytest.mark.parametrize("own_chars", [20_000, 700_000], ids=["old-results-pay", "my-humans-words-alone-exceed-it"])
def test_a_returning_work_folds_its_long_history_to_the_limit_before_its_first_send(work, monkeypatch, own_chars):
    """What a reply was already shown goes to its exact address, oldest first and no more than the excess. My human's
    words, a page the work chose and a result no reply was shown stay whole, also where they alone exceed the limit:
    the request then goes out as it is, once, and only its provider can refuse it."""
    from ouroboros import response_limits
    from ouroboros.context_budget import OWNER_WORDS_KIND, bound_host_row

    limit = 320_000  # the same rule at a size that runs quickly
    monkeypatch.setattr(response_limits, "CLAUDE_CODE_MAXIMUM", limit)
    said = bound_host_row(OWNER_WORDS_KIND, "Мои слова. " * (own_chars // 11))
    chosen, unseen = _exchange("chosen", 24_000, path="book.md", start_line=1), _exchange("unseen", 24_000)
    old = [row for at in range(16) for row in _exchange(f"old-{at}", 30_000)]
    shown = [{"role": "system", "content": "Saved."}, said, *chosen, *old, {"role": "assistant", "content": "Next."}]
    plan = _start(_core(40, conversations=10), resumed=work.resume([*shown, *unseen], shown))
    text, (first,), usage = work.run(plan, _answered("Done."))
    words = [row["content"] for row in first["messages"]]
    whole = {at for at in range(16) if any(old[2 * at + 1]["content"] in str(word) for word in words)}
    assert text == "Done." and all(any(row["content"] in str(word) for word in words) for row in (said, chosen[1], unseen[1]))
    sent = json.dumps(first, ensure_ascii=False)
    assert "tool bodies previously exposed" in sent and f"window not known: planning target {limit:,} tokens" in sent
    assert usage["_context_capacity_total_tokens"] is None and len(work.rows()) == 1
    size = usage["_context_prompt_estimate"] + usage["_context_response_reserve_tokens"]
    if own_chars < 100_000:
        assert whole and whole == set(range(min(whole), 16)) and min(whole) > 0 and size <= limit
    else:
        assert not whole and size > limit


def _decides(work, monkeypatch, *decisions):
    """Each pause of a wait takes the next step: a call, or the person's choice on the wait card they see then."""
    from ouroboros import model_wait

    left, seen = list(decisions), []

    def pause(_seconds):
        if not left:
            pytest.fail("the wait goes on after the last decision")
        card = next(row for row in reversed(list(work.events.queue)) if row.get("type") == "task_model_wait")
        seen.append(card["reason"])
        step = left.pop(0)
        answer = work.decide({"request_id": f"choice-{len(seen)}", "decision_id": f"model_wait:task-one:{card['wait_id']}",
                              "revision": card["revision"], "credential_profile_id": "", "use_local": False,
                              "persist_role": False, **step})
        assert answer.status_code == 202, answer.body

    monkeypatch.setattr(model_wait.time, "sleep", pause)
    return seen


@pytest.mark.parametrize("after_max", [False, True], ids=["its-own-view", "a-low-in-place-of-a-sent-max"])
def test_a_switch_on_a_wait_card_folds_a_long_history_to_the_limit_before_it_is_sent(work, settings, monkeypatch, after_max):
    """A route of a known, larger window waits for its quota, and the person moves the work to Claude Code. The request
    prepared anew for it is folded as a round's own is, before its facts are written, and cuts no page the work chose.
    So is the Low prepared in place of a Max this call already sent: the copies it retires are those of the folded rows.
    The round keeps the pass that fold took."""
    from ouroboros import loop_model_call, loop_routes, response_limits

    prepare, retired = loop_model_call._reprepare_waiting_main, []

    def after_a_sent_max(ctx, kwargs, *args, hint=None, **kw):
        sent = loop_routes.UnsentMax(ctx.context_fit_plan, "low", [], 0, kept=(ctx.context_fit_plan, (None, None), None))
        sent.reprepared_low_rows.append({"role": "user", "content": "The notice of an earlier replacement."})
        sent.copy_low_reasoning = lambda ctx: (retired.append(len(json.dumps(ctx.messages))),
                                               loop_routes.UnsentMax.copy_low_reasoning(sent, ctx))
        hint.went["the-max-that-went"], ctx.active_context_mode = sent, "low"  # as its fold left the call
        return prepare(ctx, kwargs, *args, hint=hint, **kw)

    if after_max:
        monkeypatch.setattr(loop_model_call, "_reprepare_waiting_main", after_a_sent_max)

    limit = 320_000
    monkeypatch.setattr(response_limits, "CLAUDE_CODE_MAXIMUM", limit)
    settings.model, settings.windows = MODEL, {"main": 900_000}
    work.tools._ctx.task_model_override = work.ctx.active_model = MODEL
    chosen, unseen = _exchange("chosen", 24_000, path="book.md", start_line=1), _exchange("unseen", 24_000)
    old = [row for at in range(16) for row in _exchange(f"old-{at}", 30_000)]
    shown = [{"role": "system", "content": "Saved."}, *chosen, *old, {"role": "assistant", "content": "Next."}]
    plan = _start(_core(40, conversations=10), model=MODEL, resumed=work.resume([*shown, *unseen], shown))
    seen = _decides(work, monkeypatch, {"action": "switch", "model": CLAUDE})
    text, (waited, sent), usage = work.run(plan, _pool_quota(), _answered("Done."),
                                           dispatch=["not_started", "response_received"])
    whole = {at for at in range(16) if any(old[2 * at + 1]["content"] in str(row["content"]) for row in sent["messages"])}
    assert text == "Done." and seen and (waited["source"], sent["source"]) == ("codex", "claude")
    assert whole and whole == set(range(min(whole), 16)) and min(whole) > 0
    assert all(any(row["content"] in str(word["content"]) for word in sent["messages"]) for row in (chosen[1], unseen[1]))
    assert usage["_context_prompt_estimate"] + usage["_context_response_reserve_tokens"] <= limit
    assert usage["_context_automatic_pass_used"] is True and len(retired) == after_max


def test_an_answer_is_handled_though_an_account_pinned_meanwhile_belongs_to_another_source(work, settings, monkeypatch):
    """Main is Codex, Light is Claude Code, and the work moved itself to Light. While Claude answers, an account of Codex
    is pinned under Main. The answer's tool still runs. The next send meets that account as any send does: nothing goes to
    Claude, and the work goes on with its primary on the account now pinned."""
    from tests._shared import saved_settings

    settings.model = work.tools._ctx.task_model_override = work.ctx.active_model = MODEL
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "8")
    saved_settings(monkeypatch, work.ctx.drive_root, OUROBOROS_MODEL=MODEL, OUROBOROS_MODEL_LIGHT=CLAUDE,
                   OUROBOROS_MODEL_FALLBACKS="")
    (work.ctx.drive_root / "one.md").write_text("The file it asked for.\n", encoding="utf-8")
    create = work.gateway.create_model_operation

    def pinned_meanwhile(*args, **kwargs):
        if work.gateway.uploads[-1][0]["source"] == "claude":
            settings.accounts = {"main": "account-a"}
            saved_settings(monkeypatch, None, OUROBOROS_MODEL_ACCOUNTS=settings.accounts)
        return create(*args, **kwargs)

    def calls(name, **arguments):
        return _reply(ROUTE, {"role": "assistant", "content": "Next.", "tool_calls": [{
            "id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]})

    monkeypatch.setattr(work.gateway, "create_model_operation", pinned_meanwhile)
    text, sent, _usage = work.run(
        _start(_core(4, conversations=2), model=MODEL), calls("switch_model", model=CLAUDE),
        _answered("Reading.", [("read_file", {"path": "one.md"})]),
        _reply(ROUTE, {"role": "assistant", "content": "Done."}),  # held once by the walk's own handover
        calls("finish_task", action="finish", answer="Done."))
    assert text == "Done." and "The file it asked for." in str(sent[2]["messages"])
    pinned = ("codex", {"mode": "pin", "profileId": "account-a"})
    assert [(row["source"], row["account"]) for row in sent] == [
        ("codex", {"mode": "auto"}), ("claude", {"mode": "auto"}), pinned, pinned]


def _pinned_during(work, settings, monkeypatch, request, **more):
    """While request number ``request`` is out, my human moves Main to Codex and pins an account of Codex there."""
    from tests._shared import saved_settings

    create = work.gateway.create_model_operation

    def create_after_the_save(*args, **kwargs):
        if len(work.gateway.uploads) == request:
            settings.model, settings.accounts = MODEL, {"main": "account-a"}
            saved_settings(monkeypatch, None, OUROBOROS_MODEL=MODEL, OUROBOROS_MODEL_ACCOUNTS=settings.accounts)
        return create(*args, **kwargs)

    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "8")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", more["OUROBOROS_MODEL_FALLBACKS"])
    saved_settings(monkeypatch, work.ctx.drive_root, **more)
    (work.ctx.drive_root / "one.md").write_text("The file it asked for.\n", encoding="utf-8")
    monkeypatch.setattr(work.gateway, "create_model_operation", create_after_the_save)


def _called(name, **arguments):
    return _reply(ROUTE, {"role": "assistant", "content": "Next.", "tool_calls": [{
        "id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]})


def _refused(source):
    refusal = _pool_quota()
    refusal["problem"]["context"]["source"] = source
    return refusal


PINNED, AUTO = {"mode": "pin", "profileId": "account-a"}, {"mode": "auto"}


def test_a_fallbacks_answer_is_handled_though_main_is_pinned_to_another_source_meanwhile(work, settings, monkeypatch):
    """Main is Claude Code and its pool is spent, so Codex answers with a tool call. While that answer is out, my human
    moves Main to Codex and pins an account there. The tool runs once and its result is in the next request, whose facts
    name the primary that refused by its model alone: the account now saved is none of its own."""
    _pinned_during(work, settings, monkeypatch, 2, OUROBOROS_MODEL=CLAUDE, OUROBOROS_MODEL_FALLBACKS=MODEL)
    text, (refused, answered, after), usage = work.run(
        _start(_core(4, conversations=2)), _refused("claude"), _called("read_file", path="one.md"),
        _called("finish_task", action="finish", answer="Done."),
        dispatch=["not_started", "response_received", "response_received"])
    assert text == "Done." and [row["source"] for row in (refused, answered, after)] == ["claude", "codex", "codex"]
    results = [row for row in after["messages"] if row.get("role") == "tool" and "The file it asked for." in str(row)]
    assert len(results) == 1 and f"{CLAUDE} (role main) via" in str(after["messages"])
    assert [tuple(row["to_binding"]) for row in usage["accepted_routes"]] == [(MODEL, False, "")]  # as its request asked


def test_a_route_its_pin_refused_is_no_route_on_auto_and_the_same_model_on_auto_is_still_tried(work, settings, monkeypatch):
    """The work moved itself from Codex to Claude Code, and an account of Codex is pinned for Main while Claude answers.
    Claude's next request is refused by that pin and Codex by its quota. Claude on Auto among the fallbacks is another
    route than the one refused: it is asked, and no request ever carries an account of the other source."""
    settings.model = work.tools._ctx.task_model_override = work.ctx.active_model = MODEL
    _pinned_during(work, settings, monkeypatch, 2, OUROBOROS_MODEL=MODEL, OUROBOROS_MODEL_LIGHT=CLAUDE,
                   OUROBOROS_MODEL_FALLBACKS=CLAUDE)
    _decides(work, monkeypatch)  # a wait instead of that route is a failure here
    text, sent, usage = work.run(
        _start(_core(4, conversations=2), model=MODEL), _called("switch_model", model=CLAUDE),
        _answered("Reading.", [("read_file", {"path": "one.md"})]), _refused("codex"),
        _answered("Done.", [("finish_task", {"action": "finish", "answer": "Done."})]),
        dispatch=["response_received", "response_received", "not_started", "response_received"])
    assert text == "Done." and "The file it asked for." in str(sent[3]["messages"])
    assert [(row["source"], row["account"]) for row in sent] == [
        ("codex", AUTO), ("claude", AUTO), ("codex", PINNED), ("claude", AUTO)]
    assert [tuple(row["to_binding"]) for row in usage["accepted_routes"]] == [(MODEL, False, ""), (CLAUDE, False, "")]


def test_a_quota_refusal_keeps_its_wait_card_though_main_is_pinned_to_another_source_meanwhile(work, settings, monkeypatch):
    """Without another route the refused request waits for its quota, and the card says so: the account saved while it
    was out is no reason of that refusal. My human moves the work to Codex there and it goes on, on the account pinned."""
    _pinned_during(work, settings, monkeypatch, 1, OUROBOROS_MODEL=CLAUDE, OUROBOROS_MODEL_FALLBACKS="")
    seen = _decides(work, monkeypatch, {"action": "switch", "model": MODEL, "credential_profile_id": "account-a"})
    text, sent, _usage = work.run(_start(_core(4, conversations=2)), _refused("claude"),
                                  _called("finish_task", action="finish", answer="Done."),
                                  dispatch=["not_started", "response_received"])
    assert text == "Done." and seen == ["quota"]
    assert [(row["source"], row["account"]) for row in sent] == [("claude", AUTO), ("codex", PINNED)]


def test_a_paused_work_goes_on_in_a_new_process_though_main_was_pinned_to_another_source(work, settings, monkeypatch):
    """The work moved itself from Codex to Claude Code and paused. An account of Codex is pinned for Main before a new
    process takes the work up: its context is built as on Auto, only its send meets the pin, and it goes on with its
    primary on that account, its last tool result still there."""
    from tests._shared import saved_settings

    settings.model, settings.accounts = MODEL, {"main": "account-a"}
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "8")
    saved_settings(monkeypatch, work.ctx.drive_root, OUROBOROS_MODEL=MODEL, OUROBOROS_MODEL_FALLBACKS="",
                   OUROBOROS_MODEL_ACCOUNTS=settings.accounts)
    work.tools._ctx.route_choice = {"kind": "explicit", "source": "switch_model"}
    work.tools._ctx.primary_route = {"model": MODEL, "use_local": False, "role": "main"}
    shown, last = [{"role": "system", "content": "Saved."}, {"role": "user", "content": "Keep this."}], _exchange("last", 600)
    plan = _start(_core(4, conversations=2), resumed=work.resume([*shown, *last], shown))
    text, (sent,), _usage = work.run(plan, _called("finish_task", action="finish", answer="Done."))
    assert text == "Done." and (plan.model, sent["source"], sent["account"]) == (CLAUDE, "codex", PINNED)
    assert last[1]["content"] in str(sent["messages"])


# --- What a reply teaches: its first response's own count, under the exact selector that was asked ---------------------

TOTAL = 40_000  # what its launch used in all: three provider requests, say


def _counted(named="claude-opus-5-6", first=9_000, calls=(), **facts):
    """A reply with what its CLI states of the answering model, whose usage is its launch's total."""
    limits = {"model": named, "contextWindow": 1_000_000, "maxOutputTokens": 128_000, "firstInputTokens": first}
    usage = {"input_tokens": TOTAL, "output_tokens": 7, "cached_input_tokens": 30_000, "cache_write_tokens": 3, "reasoning_tokens": None}
    return _answered("Counted.", calls, usage=usage, modelLimits={key: value for key, value in limits.items() if value is not None}, **facts)


def _witnesses(root):
    """Every kept density count, by its tokenizer scope."""
    store = ce._read(root).get("token_density") or {}
    return {scope: [row["prompt_tokens"] for row in entry["pairs"]] for scope, entry in store.items()}


def _asks(claude, model, reply):  # noqa: F811
    root, gateway, client = claude
    gateway.results = [reply]
    _message, usage = client.chat([{"role": "user", "content": "слово " * 4_000}], model)
    (row,) = ledger_rows(root)
    assert (usage["prompt_tokens"], row["prompt_tokens"]) == (TOTAL, TOTAL)  # money and statistics keep the launch's total
    return _witnesses(root)


@pytest.mark.parametrize("asked,answered,named", [
    ("opus", "claude-opus-5-6", "claude-opus-5-6"),
    ("opus[1m]", "claude-opus-5-6", "claude-opus-5-6"),
    ("claude-opus-5-6[1m]", "claude-opus-5-6", "claude-opus-5-6"),
    ("claude-sonnet-4-6[1m]", "claude-sonnet-4-6", "claude-sonnet-4-6[1m]"),  # a reply may keep the suffix too
    ("claude-opus-5-6", "claude-opus-5-6", "claude-opus-5-6"),
])
def test_a_reply_counts_its_request_by_its_first_response_under_the_selector_asked(claude, asked, answered, named):  # noqa: F811
    from ouroboros.density_identity import target_scope

    kept = _asks(claude, f"claudexor::claude={asked}", _counted(named, route={**ANSWERED, "model": answered}))
    assert kept == {target_scope({"provider": "claudexor", "source": "claude", "resolved_model": asked}): [9_000]}


@pytest.mark.parametrize("model,reply", [
    pytest.param(ALIAS, _counted(first=None), id="no-first-count"),
    pytest.param(ALIAS, _counted(first=True), id="a-count-that-is-no-number"),
    pytest.param(ALIAS, _answered("Bare.", usage=_counted()["usage"]), id="no-limits-at-all"),
    pytest.param(CLAUDE.replace("[1m]", ""), _answered("Bare.", usage=_counted()["usage"]), id="the-exact-name-without-one"),
    pytest.param(ALIAS, {key: value for key, value in _counted().items() if key != "modelMismatch"}, id="a-model-nobody-confirmed"),
    pytest.param(ALIAS, _counted(route={**ANSWERED, "source": "codex"}), id="another-source"),
    pytest.param(ALIAS, _counted("claude-haiku-5-5"), id="a-count-stated-of-another-model"),
])
def test_a_reply_without_its_own_first_count_or_a_confirmed_model_teaches_no_density(claude, model, reply):  # noqa: F811
    assert _asks(claude, model, reply) == {}


def test_a_reply_of_another_engine_than_its_starts_confirms_no_count():
    """A connection pointed at another computer since the start: what that engine counted is not this start's."""
    from ouroboros.density_identity import engine_reply_facts, remote_engine_scope

    ref = dict(kind="remote", connection="lab", ssh_host="lab", engine_home="/srv/engine", principal="me", store="first")
    target = {"source": "claude", "resolved_model": "opus", "connection": "lab", "_density_engine": remote_engine_scope(ref)}
    facts = [engine_reply_facts(_counted(), target, {**ref, "store": store}) for store in ("first", "second")]
    assert [fact["_density_route_confirmed"] for fact in facts] == [True, False]
    assert [fact["_density_input_tokens"] for fact in facts] == [9000, None]


# --- What the catalog repeats of that reply: a size for that row and sign-in, never an account ------------------------

def _stated(window, *, age=0, **row):
    """The exact row after its sign-in answered: the engine repeats that reply's limits and dates them."""
    from datetime import datetime, timedelta, timezone

    return dict(contextWindow=window, maxOutputTokens=128_000, limitsObservation={
        "model": "claude-opus-5-6", "observedAt": (datetime.now(timezone.utc) - timedelta(hours=age)).isoformat()}, **row)


@pytest.mark.parametrize("row,window", [
    pytest.param(_stated(1_000_000), 1_000_000, id="stated"),
    pytest.param(_stated(1_500_000), 1_500_000, id="more-than-the-preparation-limit"),
    pytest.param(_stated(200_000), 200_000, id="a-smaller-one"),
    pytest.param(_stated(1_000_000, age=30), 0, id="a-day-old"),
    pytest.param({"contextWindow": 1_000_000, "maxOutputTokens": 128_000}, 0, id="numbers-no-reply-dated"),
])
def test_a_start_is_sized_by_what_this_sign_ins_last_reply_stated_of_the_exact_row(settings, row, window):
    settings.catalog = _catalog(**row)
    plan = _start(_core(4, conversations=2), model=ALIAS)
    assert plan.window_tokens == window and (plan.window_record.usable is not None) is bool(window)
    assert (plan.model_route["credentialProfileId"], plan.model_route["accountFingerprint"]) == ("claude-login", "")
    assert plan.window_witness_bound is False  # a sign-in's name is no account: no window witness, no pin
    settings.catalog["models"] = [{**item, "id": item["id"] + "-other"} for item in settings.catalog["models"]]
    assert _start(_core(4, conversations=2), model=ALIAS).window_tokens == 0  # another row's numbers are not its own


@pytest.mark.parametrize("role,manual,stated,window", [
    pytest.param("main", 820_000, 1_000_000, 820_000, id="my-humans-smaller-number-stays"),
    pytest.param("lead", 820_000, 1_000_000, 820_000, id="and-its-lead-shares-it"),
    pytest.param("lead", 820_000, 200_000, 200_000, id="a-smaller-stated-one-bounds-that-lead"),
    pytest.param("main", None, 1_000_000, 1_000_000, id="none-set"),
])
def test_an_optional_manual_window_stands_beside_a_stated_one_which_keeps_its_own_date(settings, role, manual, stated, window):
    settings.model, settings.windows, row = ALIAS, {"main": manual} if manual else {}, _stated(stated, age=2)
    settings.catalog = _catalog(**row)  # read now; the reply it repeats is two hours old
    asked = {"model": ALIAS, "use_local_model": False, "model_role": role}
    _route, evidence = cf.resolve_context_fit_route(asked, allow_fetch=True)
    assert (evidence.window_tokens, evidence.ts) == (window, "" if window == manual else row["limitsObservation"]["observedAt"])


def test_a_stated_size_stays_with_the_sign_in_and_the_source_that_stated_it(settings):
    core, settings.model = _core(4, conversations=2), ALIAS
    settings.catalog = lambda profile: {**_catalog(**({} if profile == "second" else _stated(900_000))),
                                        "credentialProfileId": profile or "claude-login"}
    assert _start(core, model=ALIAS).window_tokens == 900_000
    settings.accounts = {"main": "second"}  # my human's pin: a sign-in that has not answered yet
    pinned = _start(core, model=ALIAS)
    assert (pinned.model_route["credentialProfileId"], pinned.window_tokens) == ("second", 0)
    settings.accounts, settings.model, settings.catalog = {}, KIMI, _catalog("kimi", **_stated(900_000))
    assert _start(core, model=KIMI).window_tokens == 0  # a source that names accounts proves a size by its account


@pytest.mark.parametrize("row,window", [
    pytest.param(_stated(1_000_000, age=2), 1_000_000, id="stated"),
    pytest.param(_stated(1_000_000, age=30), None, id="a-day-old"),
    pytest.param({"contextWindow": 1_000_000, "maxOutputTokens": 128_000}, None, id="numbers-no-reply-dated"),
])
def test_settings_shows_the_window_the_last_reply_stated_and_leaves_the_route_as_asked(settings, row, window):
    from ouroboros import config
    from ouroboros.gateway.settings import _active_main_route
    from ouroboros.response_limits import response_limit_preview

    root = ce.canonical_evidence_root()

    def preview(**draft):
        route = _active_main_route({"OUROBOROS_MODEL": ALIAS}, model_override=ALIAS, use_local_override=False)
        return response_limit_preview(root, route, settings=config.runtime_settings(), **draft)

    settings.model = ALIAS
    unstated = preview()
    assert unstated["window"]["tokens"] is None and "from_reply" not in unstated["window"]
    settings.catalog = _catalog(**row)
    shown = preview()
    assert (shown["window"]["tokens"], shown["window"].get("from_reply", False)) == (window, bool(window))
    if window:
        assert (shown["window"]["source"], shown["window"]["observed_at"]) == (
            "provider_metadata", row["limitsObservation"]["observedAt"])
    # The reply sizes the reading only: saved numbers keep the key of the route as it was asked, and nothing is written.
    assert [shown[key] for key in ("route", "window_route", "response_limit", "response_ceiling", "window_ack")] == [
        unstated[key] for key in ("route", "window_route", "response_limit", "response_ceiling", "window_ack")]
    assert not ce._store_path(root).exists()
    typed = preview(window=700_000)["window"]
    assert (typed["tokens"], typed["source"], "from_reply" in typed) == (700_000, "user_setting", False)
    assert (typed["contradiction"] or {}).get("tokens") == window
    settings.catalog["models"] = [{**item, "id": item["id"] + "-other"} for item in settings.catalog["models"]]
    assert preview()["window"]["tokens"] is None  # another model's numbers are never shown for this one


@pytest.mark.parametrize("maximum", [64_000, 128_000])
def test_settings_names_the_input_main_really_leaves_beside_a_stated_reply_limit(settings, maximum):
    from ouroboros import config
    from ouroboros.gateway.settings import _active_main_route
    from ouroboros.response_limits import response_limit_preview

    settings.model, settings.catalog = ALIAS, _catalog(**{**_stated(1_000_000), "maxOutputTokens": maximum})
    main = _start(_core(4, conversations=2), model=ALIAS).window_record
    route = _active_main_route({"OUROBOROS_MODEL": ALIAS}, model_override=ALIAS, use_local_override=False)
    shown = response_limit_preview(ce.canonical_evidence_root(), route, settings=config.runtime_settings())
    assert main.usable and (shown["window"]["usable"], shown["window"]["reserve"]) == (main.usable, main.reserve)
    assert not shown["response_limit"]["max_output_tokens"]  # the reply's limit is not said of the route as asked


def test_a_lead_shares_no_size_with_a_main_that_names_no_model():
    """Such a Main runs on the built-in default model, another route than the lead's."""
    from ouroboros.model_slots import MODEL_CONTEXT_WINDOWS_KEY
    from ouroboros.response_limits import role_window_declaration

    declared = {main: role_window_declaration(CLAUDE, "lead", use_local=False, settings={
        "OUROBOROS_MODEL": main, MODEL_CONTEXT_WINDOWS_KEY: {"main": 820_000}}) for main in ("", CLAUDE)}
    assert declared == {"": (0, "lead", ""), CLAUDE: (820_000, "main", "")}


REFUSED = {**_answered(message=None, outcome="failed", route={**ANSWERED, "model": None}, problem={
    "code": "context_overflow", "message": "The step ended.", "retryable": False, "context": {  # its words name no size
        "terminalReason": "blocking_limit",
        "failure": {"cause": "context_overflow", "scope": "request", "generation": "not_started"}}}),
    "usage": dict.fromkeys(_answered()["usage"])}


def test_a_refused_start_goes_on_smaller_and_its_first_reply_sizes_this_work_and_the_next_start(work, settings, monkeypatch):
    """The typed refusal alone makes the request smaller. The first reply then states the window through its sign-in's
    catalog row and counts the request it answered: the next request and the next work's start stand on both. An engine
    that restarted has forgotten the window: the limit stands again, beside the density already measured."""
    from ouroboros import response_limits

    limit = 200_000  # the same rule at a size that runs quickly
    monkeypatch.setattr(response_limits, "CLAUDE_CODE_MAXIMUM", limit)
    core, root = _core(100, conversations=10), ce.canonical_evidence_root()
    plan = _start(core)
    answered = lambda: len(work.gateway.uploads) > 1  # noqa: E731 - the sign-in's row repeats only what a reply stated
    settings.catalog = lambda _profile: _catalog(**(_stated(900_000) if answered() else {}))
    settings.asked.clear()
    first = 111_000  # what the provider counted for the request that was answered; the launch used TOTAL
    text, sent, usage = work.run(plan, REFUSED, _counted(first=first, calls=[("read_file", {"path": "note.md"})]), _answered("Done."))
    whole, smaller, sized = (json.dumps(payload["messages"], ensure_ascii=False) for payload in sent)
    assert text == "Done." and len(smaller) < len(whole) and "BIBLE text. " * 300 in smaller
    assert f"planning target {limit:,} tokens" in smaller and "window 900,000 total" in sized
    assert settings.asked and set(settings.asked) == {"claude-login"}  # the sign-in that answered, and no other
    assert usage["_context_anchor_input_tokens"] == first <= usage["_context_prompt_estimate"] < first + 3_000
    kept, density = _witnesses(root), usage["_context_measurement_density"]
    assert set(kept) == {plan.density_scope} and set(kept[plan.density_scope]) == {first}  # the last reply counted nothing
    bound = work.tools._ctx.context_fit_plan
    assert (bound.window_tokens, bound.model_route["accountFingerprint"], bound.window_witness_bound) == (900_000, "", False)
    assert not ce._read(root).get("main_windows")  # neither a refusal nor a reply here is an account's own window
    settings.catalog = _catalog(**_stated(900_000))
    known = _start(core)
    settings.catalog = _catalog()
    forgotten = _start(core)
    assert (known.window_tokens, forgotten.window_tokens) == (900_000, 0)
    assert {start.projection("max").calibration_ratio for start in (known, forgotten)} == {density}


def _begun(window, counted, reply):
    """A refusal after Claude Code had begun the reply: it states its window, the input it counted and what it wrote."""
    row = {**_counted(first=counted), "message": None, "outcome": "incomplete", "problem": {
        **REFUSED["problem"], "context": {"terminalReason": "blocking_limit", "failure": {
            "cause": "context_overflow", "scope": "request", "generation": "started"}}}}
    row["usage"] = {**row["usage"], "input_tokens": counted, "output_tokens": reply}
    row["modelLimits"]["contextWindow"] = window
    return row


@pytest.mark.parametrize("reply,asked,documented,pages", [
    (3_400, 2, 400_000, 40), (54_000, 1, 400_000, 40), (90_000, 1, 400_000, 4), (10_000, 1, 1_000_000, 4)],
    ids=["a-whole-reply-lost-twice", "a-reply-that-ran-out", "a-reply-longer-than-the-reserve", "of-a-smaller-window-stated-only-here"])
def test_a_refusal_that_counted_its_input_and_the_reply_it_began_leaves_the_retry_room_for_that_reply(
        work, settings, monkeypatch, reply, asked, documented, pages):
    """The input fitted, and the reply it began ran out of room, or was lost whole (then the request is first asked again as it
    was). Both counts are the refusal's own: the retry leaves the whole of that reply and one ordinary round beside its
    input, at the density the refused request was counted at, and takes no more old results than that asks for. Unmeasured,
    every one of them went. The window is the one stated beside the counts, also where nothing stated it before. The input
    was taken, so nothing of this work says later that it was refused."""
    from ouroboros import response_limits
    from ouroboros.context_anchor import REFUSED_INPUTS_KEY
    from ouroboros.context_budget import REFUSED_RETRY_ROOM_TOKENS
    from ouroboros.context_measurement import estimate_context_prompt_tokens as estimate

    limit, counted = 400_000, 390_000  # the same rule at a size that runs quickly
    monkeypatch.setattr(response_limits, "CLAUDE_CODE_MAXIMUM", documented)
    old = [row for at in range(10) for row in _exchange(f"old-{at}", 30_000)]
    shown = [{"role": "system", "content": "Saved."}, *old, {"role": "assistant", "content": "Next."}]
    plan = _start(_core(pages, conversations=pages // 4), resumed=work.resume(shown, shown))
    text, sent, usage = work.run(plan, *[_begun(limit, counted, reply)] * asked, _answered("Done."))
    sent = sent[asked - 1:]
    whole, smaller = (estimate(row["messages"], row["tools"], provider="claudexor", reasoning_effort="high") for row in sent)
    kept = [{at for at in range(10) if any(old[2 * at + 1]["content"] in str(row["content"]) for row in request["messages"])}
            for request in sent]
    retried, room = counted * smaller / whole, reply + REFUSED_RETRY_ROOM_TOKENS
    assert text == "Done." and retried <= limit - room and len(kept[0]) == 10, (whole, smaller, kept)
    assert kept[1] and kept[1] == set(range(min(kept[1]), 10)), (whole, smaller, kept)  # the oldest went, the rest stand
    assert REFUSED_INPUTS_KEY not in usage and "refused at ~" not in str(sent[-1]["messages"])


HTTP_400 = {**REFUSED, "problem": {**REFUSED["problem"], "context": {
    **REFUSED["problem"]["context"], "terminalReason": "prompt_too_long", "httpStatus": 400}}}


def _passes(monkeypatch):
    """The passes that recover this work's requests, in order, as they are tried."""
    from ouroboros import loop_model_call

    tried, run = [], loop_model_call._apply_refusal_pass
    monkeypatch.setattr(loop_model_call, "_apply_refusal_pass",
                        lambda ctx, steps, *args, **kwargs: tried.append(steps) or run(ctx, steps, *args, **kwargs))
    return tried


def _cut_or_refused(work, monkeypatch, refusal, old, unseen=(), facts="", fresh="Newer facts."):
    """One request of 390,000 tokens beside a limit of 400,000: it holds ``old`` results, shown, and ``unseen`` ones. It is
    refused as ``refusal`` says, or its reply of 54,000 is cut off (None), and the retry is answered. ``(both requests,
    the room the retry leaves beside the limit at the first one's density, the results it still holds whole)``."""
    from ouroboros import context_sections, response_limits
    from ouroboros.context_measurement import estimate_context_prompt_tokens as estimate

    limit, counted = 400_000, 390_000  # the same rule at a size that runs quickly
    monkeypatch.setattr(response_limits, "CLAUDE_CODE_MAXIMUM", limit)
    monkeypatch.setattr(context_sections, "refresh_runtime_for_overflow", lambda ctx: any(
        row.update(content=fresh) is None for row in ctx.messages if facts and row["content"] == facts))
    before = [{"role": "user", "content": facts}] if facts else []
    shown = [{"role": "system", "content": "Saved."}, *before, *old, {"role": "assistant", "content": "Next."}]
    plan = _start(_core(4, conversations=2), resumed=work.resume([*shown, *unseen], shown))
    text, sent, _usage = work.run(plan, refusal or _begun(limit, counted, 54_000), _answered("Done."))
    whole, smaller = (estimate(row["messages"], row["tools"], provider="claudexor", reasoning_effort="high") for row in sent)
    held = [row["content"].partition(":")[0] for row in (*old, *unseen) if row["role"] == "tool" and any(
        row["content"] in str(kept["content"]) for kept in sent[1]["messages"])]
    assert text == "Done."
    return sent, limit - counted * smaller / whole, held


@pytest.mark.parametrize("refusal", [None, REFUSED, HTTP_400], ids=["a-reply-that-ran-out", "an-ordinary-refusal", "one-with-http-400"])
def test_a_retry_after_a_cut_reply_goes_out_only_with_room_for_it_or_with_nothing_left_to_free(work, settings, monkeypatch, refusal):
    """The first pass has one small old result to give, the rest stands in a result no reply was shown. A cut reply was
    asked again in the room that pass freed and cut again. The next pass joins the same request, and new runtime facts
    alone are no reason for one. An ordinary refusal, by either of its two typed reasons, still asks after each step."""
    facts = "Older runtime facts. " * 50
    sent, room, held = _cut_or_refused(work, monkeypatch, refusal, _exchange("small", 6_000), _exchange("unseen", 200_000), facts)
    assert (room >= 54_000, held) == ((False, ["small", "unseen"]) if refusal else (True, [])), room
    assert "Newer facts." in str(sent[1]["messages"])


@pytest.mark.parametrize("chosen", [{}, {"path": "unseen.md", "start_line": 1}], ids=["an-unread-result", "an-unread-page-it-chose"])
def test_what_no_reply_was_shown_pays_for_a_cut_reply_and_never_for_the_estimate_beside_it(work, settings, monkeypatch, chosen):
    """Old results alone leave the reply its room and an ordinary round. The eighth the passes take beside that is an
    estimate: no further pass opens for it, so the result nobody has read yet goes out whole."""
    old, passes = [row for at in range(10) for row in _exchange(f"old-{at}", 60_000)], _passes(monkeypatch)
    _sent, room, held = _cut_or_refused(work, monkeypatch, None, old, _exchange("unseen", 60_000, **chosen))
    assert room >= 54_000 + 32_768 and "unseen" in held, (room, held)
    assert passes[-1] == REFUSAL_PASSES[0]


@pytest.mark.parametrize("chosen", [False, True], ids=["unread-results", "unread-pages-it-chose"])
def test_of_what_nobody_has_read_only_that_goes_which_the_cut_reply_itself_needs(work, settings, monkeypatch, chosen):
    """Four large results no reply was shown are all there is. One of them makes the reply's room and an ordinary round's.
    With the eighth beside that a second would go: it stays."""
    unseen = [row for at in range(4) for row in _exchange(
        f"new-{at}", 240_000, **({"path": f"new-{at}.md", "start_line": 1} if chosen else {}))]
    _sent, room, held = _cut_or_refused(work, monkeypatch, None, (), unseen)
    assert room >= 54_000 and len(held) == 3, (room, held)


def _held_through(work, monkeypatch, refusals, old, unseen, core=None):
    """The requests of one round, each but the last refused by ``refusals``, and the results each of them holds whole: of
    ``old`` ones a reply was shown and ``unseen`` ones."""
    from ouroboros import response_limits

    monkeypatch.setattr(response_limits, "CLAUDE_CODE_MAXIMUM", 400_000)  # the same rule at a size that runs quickly
    shown = [{"role": "system", "content": "Saved."}, *old, {"role": "assistant", "content": "Next."}]
    plan = _start(core or _core(4, conversations=2), resumed=work.resume([*shown, *unseen], shown))
    text, sent, _usage = work.run(plan, *refusals, _answered("Done."))
    assert text == "Done."
    return sent, [[row["content"].partition(":")[0] for row in (*old, *unseen) if row["role"] == "tool" and any(
        row["content"] in str(kept["content"]) for kept in request["messages"])] for request in sent]


CUT_TWICE = (_begun(400_000, 395_000, 6_000), _begun(400_000, 320_000, 85_000))  # and the second time the model wrote more


def test_a_reply_cut_off_again_is_given_its_longer_room_by_shown_results_and_not_by_pages_nobody_has_read(work, settings, monkeypatch):
    """Old results are left after the first retry and pay for the longer reply too. The two pages the work had just asked for
    go out whole every time."""
    old = [row for at in range(6) for row in _exchange(f"old-{at}", 60_000)]
    pages = [row for at in range(2) for row in _exchange(f"page-{at}", 64_000, path=f"page-{at}.md", start_line=1)]
    _sent, held = _held_through(work, monkeypatch, CUT_TWICE, old, pages)
    assert 8 == len(held[0]) > len(held[1]) > len(held[2]) > 2, held
    assert all(whole[-2:] == ["page-0", "page-1"] for whole in held), held


def test_a_reply_cut_off_again_takes_only_some_of_the_results_nobody_has_read(work, settings, monkeypatch):
    """Nothing old was there, so the first retry took of the unread results what its reply needed. The longer reply takes a
    few more. The pass that takes them runs once in a round, and without another turn all of them left with a renewed view."""
    _sent, held = _held_through(work, monkeypatch, CUT_TWICE, (), [row for at in range(8) for row in _exchange(f"new-{at}", 60_000)])
    assert 8 == len(held[0]) > len(held[1]) > len(held[2]) > 2, held


def test_a_reply_cut_off_again_keeps_the_whole_map_while_old_results_stand(work, settings, monkeypatch, tmp_path):
    """In Max the pass after a further refusal gives up the Map first. With old results left, they pay and Max stays."""
    core = dataclasses.replace(_core(4, conversations=2), body_map="## Body map\n\n" + "Whole map material. " * 1_000,
                               body_map_parts="## Body map (parts and addresses)\n\n- Core: `docs/core.md`",
                               section_root=str(tmp_path / "sections"), section_task_id="tstart")
    old = [row for at in range(6) for row in _exchange(f"old-{at}", 60_000)]
    sent, held = _held_through(work, monkeypatch, CUT_TWICE, old, (), core=core)
    assert 6 == len(held[0]) > len(held[1]) > len(held[2]) > 0, held
    assert all("Whole map material. " * 1_000 in str(request["messages"][:8]) for request in sent)


@pytest.mark.parametrize("refusal", [CUT_TWICE[0], REFUSED], ids=["its-reply-cut", "without-a-number"])
def test_a_refusal_after_this_hosts_own_forecast_takes_ordinary_results_before_a_page_the_work_chose(work, settings, monkeypatch, refusal):
    """This host's count refuses the request first and spends both passes on what it measures. The provider then refuses too.
    What is left of the ordinary results pays, although nobody has read them, and the chosen page stays."""
    settings.catalog = _catalog(**_stated(400_000))
    unread = [row for at in range(12) for row in _exchange(f"new-{at}", 60_000)]
    page = _exchange("page", 60_000, path="page.md", start_line=1)
    _sent, held = _held_through(work, monkeypatch, (refusal,), (), [*unread, *page])
    assert 13 > len(held[0]) > len(held[1]) and all("page" in whole for whole in held), held


def test_a_model_never_counted_here_gets_the_retry_its_refusal_measured_whatever_this_host_estimates(work, settings, monkeypatch):
    """The model has never been counted on this installation, and this host's estimate of the text is half as much again. Its
    refusal counts the request, cuts the reply and first states the window. One page makes the room; beside the window now
    known the estimate of the retry is still too large. It goes out all the same, and the other three pages with it."""
    settings.catalog = lambda _profile: _catalog(**(_stated(400_000) if work.gateway.uploads else {}))
    said = {"role": "user", "content": "word " * 184_000}
    pages = [row for at in range(4) for row in _exchange(f"page-{at}", 144_000, path=f"page-{at}.md", start_line=1)]
    sent, held = _held_through(work, monkeypatch, (_begun(400_000, 396_000, 4_400),), [said], pages)
    assert [len(whole) for whole in held] == [4, 3] and said["content"] in str(sent[1]["messages"]), held


def test_a_provider_that_refuses_what_only_this_host_doubted_is_heard_to_the_last_chosen_page(work, settings, monkeypatch):
    """The passes are spent on this host's own count and two chosen pages are left, one shown and one nobody has read. The
    provider is asked, and refuses without a number. The shown page goes, and after its next refusal the other one too."""
    settings.catalog = _catalog(**_stated(400_000))
    said = {"role": "user", "content": "word " * 100_000}
    small, large = _exchange("small", 6_000, path="small.md", start_line=1), _exchange("large", 240_000, path="large.md", start_line=1)
    sent, held = _held_through(work, monkeypatch, (REFUSED, REFUSED), [said, *small], large)
    assert held == [["small", "large"], ["large"], []] and all(said["content"] in str(request["messages"]) for request in sent)


def test_refusal_after_refusal_only_ever_takes_away(work, settings, monkeypatch):
    """Three refusals nothing measures, then an answer. Nothing a pass gave up comes back, neither a result nor memory. Each
    pass took all it could, so none runs again for the few rows of the host that a retry leaves behind."""
    old, passes = [row for at in range(4) for row in _exchange(f"old-{at}", 60_000)], _passes(monkeypatch)
    sent, held = _held_through(work, monkeypatch, (REFUSED,) * 3, old, _exchange("unread", 60_000), core=_core(40, conversations=10))
    sizes = [len(json.dumps(request["messages"], ensure_ascii=False)) for request in sent]
    pages = [sum(f"page-{at:03d}" in str(request["messages"]) for at in range(40)) for request in sent]
    assert sizes == sorted(set(sizes), reverse=True) and pages == sorted(pages, reverse=True), (sizes, pages)
    assert passes == [*REFUSAL_PASSES]
    assert all(set(after) <= set(before) for before, after in zip(held, held[1:])), held


def test_counts_that_fit_the_window_take_an_eighth_from_shown_results_and_nothing_nobody_has_read(work, settings, monkeypatch):
    """A reply as long as the model writes at most: the request to go on was refused, and the counts leave room to spare. They
    say nothing of what is too long. Old results give an eighth of the window, and the unread one stays whole."""
    capped = _begun(400_000, 300_000, 64_000)
    capped["modelLimits"]["maxOutputTokens"] = 64_000
    old = [row for at in range(6) for row in _exchange(f"old-{at}", 60_000)]
    _sent, held = _held_through(work, monkeypatch, (capped,), old, _exchange("unread", 60_000))
    assert 7 == len(held[0]) > len(held[1]) > 2 and held[1][-1] == "unread", held


@pytest.mark.parametrize("words", [21_000, 800], ids=["with-room-for-the-reply", "with-nothing-else-to-free"])
def test_the_room_new_runtime_facts_leave_counts_for_a_cut_reply_and_is_sent_whatever_the_passes_add(work, settings, monkeypatch, words):
    """Only the host's runtime facts became shorter. Where that is room enough for the reply, no result pays. Where it is not
    and nothing else can yield, the request still goes out with what they freed."""
    facts = "Older runtime facts. " * words
    old = _exchange("small", 6_000) if words > 1_000 else ()
    sent, room, held = _cut_or_refused(work, monkeypatch, None, old, facts=facts)
    assert facts in str(sent[0]["messages"]) and facts not in str(sent[1]["messages"]) and "Newer facts." in str(sent[1]["messages"])
    assert held == (["small"] if old else []) and (room >= 54_000 + 32_768 or not old), room


def test_a_cut_reply_to_a_request_only_this_host_had_forecast_too_long_joins_its_reads_in_one(work, settings, monkeypatch):
    """The sign-in states 400,000, this host counts more than that leaves beside a reply, and only two pages the work chose
    could still yield. The provider is asked first and cuts its reply. The small page, which it was shown, does not make
    room for that reply, so the large one nobody has read joins the same request."""
    settings.catalog = _catalog(**_stated(400_000))
    small, large = _exchange("small", 6_000, path="small.md", start_line=1), _exchange("large", 240_000, path="large.md", start_line=1)
    said, passes = {"role": "user", "content": "word " * 100_000}, _passes(monkeypatch)
    sent, room, held = _cut_or_refused(work, monkeypatch, None, [said, *small], large)
    assert all(row["content"] in str(sent[0]["messages"]) for row in (small[1], large[1]))
    assert held == [] and room >= 54_000 and said["content"] in str(sent[1]["messages"]), room
    assert passes == [*REFUSAL_PASSES, *REFUSAL_PASSES]  # the order started over at the cut, and its last step took the unread page


def test_a_reply_cut_in_a_recovery_this_host_had_forecast_gets_its_room_from_a_chosen_read_at_once(work, settings, monkeypatch):
    """This host's own count opens the recovery: an old result goes, and the page my work chose stays, since no provider has
    refused. The first request the provider sees has its reply cut off. What else could yield is a small unread result, so the
    large page joins that same request. Without it the reply was asked for once more in too little room."""
    settings.catalog = _catalog(**_stated(400_000))
    said, passes = {"role": "user", "content": "word " * 75_000}, _passes(monkeypatch)
    old, unread = _exchange("old", 200_000), _exchange("unread", 3_000)
    page = _exchange("page", 240_000, path="page.md", start_line=1)
    sent, room, held = _cut_or_refused(work, monkeypatch, None, [said, *old], [*unread, *page])
    assert passes == [REFUSAL_PASSES[0], *REFUSAL_PASSES, *READ_PASSES]
    assert old[1]["content"] not in str(sent[0]["messages"]) and page[1]["content"] in str(sent[0]["messages"])
    assert held == [] and room >= 54_000 and said["content"] in str(sent[1]["messages"]), room
