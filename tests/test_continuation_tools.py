"""A cold resume selects its tool list from today's catalog: an unchanged one repeats, a difference is adopted."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from ouroboros import loop, owner_wait, transcript_prefix as prefix
from ouroboros.tool_policy import initial_tool_schemas
from tests.test_reasoning_binding import signed
from tests.test_route_tool_schema_limit import _catalog, _names, _schema


class Registry:
    def __init__(self, root, schemas, mode):
        self.current = schemas
        self.handlers = {}
        self.omissions = []
        self._ctx = SimpleNamespace(
            task_id="resume", task_attempt=1, task_metadata={}, context_fit_plan=None,
            active_model="anthropic::fixture", active_use_local=False, active_effort="high",
            active_context_mode=mode, drive_root=root, budget_drive_root=root,
            drive_logs=lambda: root / "logs", event_queue=None, owner_wait_resume={},
            owner_wait_callback=lambda *_: "owner_input", model_wait_context=None,
        )

    def schemas(self):
        return deepcopy(self.current)

    def get_schema_by_name(self, name):
        return next((deepcopy(row) for row in self.current if row["function"]["name"] == name), None)

    def capability_omissions(self):
        return self.omissions

    def callable_rows(self, namespace=""):
        return [{"name": row["function"]["name"]} for row in self.current]

    def override_handler(self, name, handler):
        self.handlers[name] = handler

    def execute_result(self, name, args, *, check_types=False):
        pytest.fail(f"unexpected tool dispatch: {name}")  # bound by discovery, never called here

    def policy_hidden_reason(self, name):
        return "not permitted"

    def is_builtin(self, name):
        return False


class OnDemand(Registry):
    """Its extras stand for an unpinned MCP server: no task starts with their schemas."""

    def on_demand_schema_names(self):
        return frozenset(name for name in _names(self.current) if name.startswith("extra_"))


def prepare(tmp_path, monkeypatch, *, frozen=None, current=None, mode="max", system_changed=True,
            baseline=True, loaded=(), legacy=False, history=None, registry_type=None, route_omissions=(), saved=None):
    frozen = deepcopy(frozen if frozen is not None else [_schema("old")])
    current = deepcopy(current if current is not None else [_schema("new")])
    registry = (registry_type or Registry)(tmp_path, current, mode)  # a test may patch this module's Registry
    ctx = registry._ctx
    saved_messages = [{"role": "system", "content": "saved system"},
                      {"role": "user", "content": "continue"},
                      {"role": "assistant", "content": "working", "reasoning_details": [signed()]}]
    saved_messages.extend(history or [])
    if baseline:
        ctx._last_context_observation = {"messages": deepcopy(saved_messages), "tool_schemas": deepcopy(frozen)}
    ctx._actor_loaded_tool_names = set(loaded)
    if route_omissions:
        ctx._route_left_out_tool_names = set(route_omissions)
    state = json.loads(json.dumps(owner_wait.continuation_state(ctx, saved_messages, {}, {}, 2, frozen, set())
                                  if saved is None else saved))
    if legacy:
        state.pop("actor_loaded_tool_names")
    # A cold process has no send observer, but discovery already closes over the saved list.
    registry = (registry_type or Registry)(tmp_path, current, mode)
    ctx = registry._ctx
    resident = state["tool_schemas"]
    messages, trace = [], {}
    _, enabled = loop._setup_dynamic_tools(registry, resident, messages, context_mode=mode)
    ctx._execution_trace = trace
    projections = []

    def rebind(plan, tools, messages, **kwargs):
        projections.append(deepcopy(kwargs["tool_schemas"]))
        # A candidate-induced system change is possible only on a second fit.
        messages[0] = {"role": "system", "content": "new system" if system_changed else "saved system"}
        return plan, mode

    monkeypatch.setattr(loop, "_rebind_context_fit_plan", rebind)
    monkeypatch.setattr(loop, "get_context_mode", lambda: mode)
    return registry, state, messages, trace, enabled, projections


def restore(prepared):
    tools, state, messages, trace, _enabled, _projections = prepared
    owner_wait.restore_continuation_state(tools, state, messages, trace, {}, set())
    owner_wait.rebind_restored_route(tools, state, messages)
    return state["tool_schemas"]


def resume_on(monkeypatch, state, model):
    """The resumed send's route: a legacy checkpoint follows Main, and restore prices the schema ceiling of the route
    the next send takes (``owner_wait._continuation_fit_route``), so Main is this saved route too."""
    state["route"]["active_model"] = model
    monkeypatch.setenv("OUROBOROS_MODEL", model)


@pytest.mark.parametrize("mode", ["max", "nano"])
def test_a_list_saved_before_the_mcp_gateway_adopts_it_once_where_a_fresh_start_carries_it(tmp_path, monkeypatch, mode):
    """An intact prefix whose saved list predates call_tool is adopted once on resume in both Max and Nano
    when a fresh start carries call_tool, without dragging legacy uncalled schemas."""
    prepared = prepare(tmp_path, monkeypatch, frozen=[_schema("old")], current=[_schema("old"), _schema("call_tool")],
                       mode=mode, system_changed=False)
    assert "call_tool" in _names(restore(prepared))


@pytest.mark.parametrize("system_changed", [False, True])
def test_an_unchanged_catalogue_repeats_the_list_last_sent_beside_any_system_row(tmp_path, monkeypatch, system_changed):
    """The provider reads the tool list first: one that changes nothing a model may call goes out as it went before,
    and only a changed system row (never the list) unbinds the reasoning after it."""
    catalogue = [_schema(name) for name in ("zulu", "alpha", "mike")]
    prepared = prepare(tmp_path, monkeypatch, frozen=catalogue, current=catalogue, system_changed=system_changed)
    tools, state, messages, trace, _, projections = prepared
    sent = state["tool_schemas"]
    assert restore(prepared) is sent and json.dumps(sent) == json.dumps(catalogue) and len(projections) == 1
    assert trace == {} and len(messages) == 3 and messages[2]["reasoning_details"]
    retired = prefix.retire_unbound_reasoning(tools._ctx, messages, state["tool_schemas"])
    assert (retired or {}).get("cause") == ("system" if system_changed else None)


@pytest.mark.parametrize("system_changed", [False, True])
def test_the_same_definitions_in_another_order_go_out_in_todays_order(tmp_path, monkeypatch, system_changed):
    """An Update may reorder a catalogue without changing a contract. The list of the body that answers now is the one
    sent, as a fresh start sends it; nothing changed that the work could be told."""
    names = ("zulu", "alpha", "mike")
    current = [_schema(name) for name in sorted(names)]
    prepared = prepare(tmp_path, monkeypatch, frozen=[_schema(name) for name in names], current=current,
                       system_changed=system_changed)
    tools, _state, messages, trace, _, projections = prepared
    assert json.dumps(restore(prepared)) == json.dumps(current) == json.dumps(initial_tool_schemas(tools))
    assert projections == [current] and trace == {} and len(messages) == 3


def test_one_body_selects_the_same_tool_list_in_every_process(tmp_path):
    """What lets a return repeat a cached start without keeping its bytes: the list, its order and its definitions come
    from the body alone, and the saved copy of a checkpoint equals them after its JSON round trip."""
    from pathlib import Path

    from ouroboros.tools.registry import ToolRegistry

    repo = Path(__file__).resolve().parents[1]
    first, second = (ToolRegistry(repo_dir=repo, drive_root=tmp_path / name) for name in ("first", "second"))
    for mode in ("max", "low", "nano"):
        sent = initial_tool_schemas(first, mode)
        saved = json.loads(json.dumps(sent))
        again = initial_tool_schemas(second, mode, schema_names=[])
        assert len(sent) > 10 and again == saved and json.dumps(again) == json.dumps(saved)


class Servers(Registry):
    """No MCP server is pinned in its own settings."""

    def on_demand_schema_names(self):
        return frozenset(name for name in _names(self.current) if name.startswith("mcp_"))


@pytest.mark.parametrize("why", ["", "pinned", "loaded", "called"])
def test_a_tool_the_last_request_merely_carried_is_not_a_choice(tmp_path, monkeypatch, why):
    """My human unpins a server while the work is away. Its tool stays reachable through ``call_tool`` and leaves the
    list, as on a fresh start; only a pin of now, a load of this work or its own call keeps the definition there."""
    name = "mcp_notes__search"
    catalogue = [_schema(each) for each in ("call_tool", "finish_task", name)]
    monkeypatch.setenv("OUROBOROS_STANDING_TOOLS", name if why == "pinned" else "")
    prepared = prepare(tmp_path, monkeypatch, frozen=catalogue, current=catalogue, registry_type=Servers,
                       loaded=[name] if why == "loaded" else (),
                       history=[{"role": "assistant", "tool_calls": [{"function": {"name": name}}]}] if why == "called" else None)
    tools, messages = prepared[0], prepared[2]
    listed = restore(prepared)
    notices = [row["content"] for row in messages if "tool set changed" in str(row.get("content"))]
    if why:
        assert listed == catalogue and not notices
    else:
        assert listed == catalogue[:2] == initial_tool_schemas(tools)
        assert len(notices) == 1 and f"−removed {name}" in notices[0]


@pytest.mark.parametrize("system_changed", [False, True])
@pytest.mark.parametrize(("change", "words"), [
    ("withdrawn", "−removed extra_used"), ("redefined", "~changed extra_used"), ("enabled", "+added extra_asked_for")])
def test_a_real_difference_is_adopted_at_once_beside_any_system_row(tmp_path, monkeypatch, change, words, system_changed):
    """A tool withdrawn while the work was away, a new contract under its name or a name the mind had asked for is in the
    first request after the return, also where the system row stayed byte for byte and the old list could be resent."""
    frozen, used = [_schema("common"), _schema("extra_used")], _schema("extra_used")
    if change == "redefined":
        used["function"]["parameters"]["properties"] = {"path": {"type": "string"}}
    current = [_schema("common"), *([] if change == "withdrawn" else [used])]
    asked = [_schema("extra_asked_for")] if change == "enabled" else []
    prepared = prepare(tmp_path, monkeypatch, frozen=frozen, current=[*current, *asked, _schema("extra_not_asked_for")],
                       registry_type=OnDemand, loaded=["extra_used", "extra_asked_for"], system_changed=system_changed)
    _tools, _state, messages, trace, _, projections = prepared
    assert restore(prepared) == [*current, *asked] and projections == [[*current, *asked]]
    notice, = [row["content"] for row in messages if "tool set changed" in str(row.get("content"))]
    assert words in notice and len(trace["continuation_tools"]) == 1


def test_a_frozen_schema_preview_cannot_pin_cuts_after_current_tools_fit(tmp_path, monkeypatch):
    from ouroboros import capability_evidence as ce, context, context_fit as cf

    real_rebind = loop._rebind_context_fit_plan
    large = _schema("withdrawn")
    large["function"]["description"] = "Schema no longer published. " * 10_000
    fresh = [_schema("read_file")]
    prepared = prepare(tmp_path, monkeypatch, frozen=[large], current=fresh)
    tools, _state, messages, _trace, _enabled, _ = prepared
    model = tools._ctx.active_model

    def route(_task, **_kw):
        return {"model": model, "provider": "anthropic"}, ce.CapabilityEvidence(
            35_000, "confirmed", "metadata", "restore", window_kind="input")

    monkeypatch.setattr(context, "_context_fit_route", route)
    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    core = cf.ContextCore("System", "BIBLE", "Architecture", "", "Identity", "Fact", '"Assignment"')
    tools._ctx.context_fit_plan = cf.build_context_fit_plan(None, core, {}, preferred_mode="max", route_resolver=route)
    original = tools._ctx.context_fit_plan.projection("max").system_message()
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", real_rebind)
    events = []
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda *a, **kw: events.append(a[-1]))
    assert restore(prepared) == fresh and tools._ctx.active_context_mode == "max"
    assert messages[0] == original
    assert [e["effective_mode"] for e in events if e.get("checkpoint_kind") == "context_fit_route_rebound"] == ["max"]


@pytest.mark.parametrize("mode", ["max", "low", "nano"])
def test_changed_system_converges_with_fresh_profile_and_retires_once(tmp_path, monkeypatch, mode):
    prepared = prepare(tmp_path, monkeypatch, mode=mode, current=[_schema("enable_tools"), _schema("new")])
    tools, state, messages, trace, _, projections = prepared
    identity = state["tool_schemas"]
    assert restore(prepared) is identity
    assert prefix.tools_digest(identity) == prefix.tools_digest(initial_tool_schemas(tools, mode))
    assert projections == [identity]  # one fit, over the list that goes out
    # Adoption leaves reasoning to its existing send owner.
    assert messages[2]["reasoning_details"]
    usage = {}
    assert prefix.prepare_reasoning_for_send(tools._ctx, messages, identity, round_idx=3, usage=usage)
    assert prefix.prepare_reasoning_for_send(tools._ctx, messages, identity, round_idx=3, usage=usage) is None
    assert usage["reasoning_retired"] == 1
    fact = trace["continuation_tools"][0]
    assert fact["from_tools_digest"] == prefix.tools_digest([_schema("old")])
    assert fact["to_tools_digest"] == prefix.tools_digest(identity)
    events = [json.loads(line) for line in (tmp_path / "logs/events.jsonl").read_text().splitlines()]
    assert sum(event.get("checkpoint_kind") == "continuation_tools_changed" for event in events) == 1
    saved = owner_wait.continuation_state(tools._ctx, messages, trace, usage, 3, identity, set())
    assert saved["tool_schemas"] == identity


@pytest.mark.parametrize('new_tool', [False, True])
def test_restore_prices_and_publishes_only_the_final_nano_catalog(tmp_path, monkeypatch, new_tool):
    from ouroboros import capability_evidence as ce, context, context_fit as cf

    rebind = loop._rebind_context_fit_plan
    essential = [_schema('read_file'), _schema('loaded_explicitly')]
    full = [*essential, _schema('large_full_tool')]
    full[-1]['function']['description'] = 'Use this full-mode capability. ' * 6000
    fresh = [*full, *([_schema('new_full_tool')] if new_tool else [])]
    prepared = prepare(tmp_path, monkeypatch, frozen=full, current=fresh, mode='low', loaded=['loaded_explicitly'])
    tools, _, messages, trace, _, _ = prepared
    model = tools._ctx.active_model
    def route(*_args, **_kwargs):
        return {'model': model, 'provider': 'anthropic'}, ce.CapabilityEvidence(
            35_000, 'confirmed', 'metadata', 'narrow-restored', window_kind='input')

    monkeypatch.setattr(context, '_context_fit_route', route)
    monkeypatch.setattr(cf, '_route_calibration_ratio', lambda *_a, **_kw: 1.0)
    core = cf.ContextCore('System', 'BIBLE', 'Architecture', '', 'Identity', 'Fact', '"Assignment"')
    tools._ctx.context_fit_plan = cf.build_context_fit_plan(None, core, {}, preferred_mode='low', route_resolver=route)
    monkeypatch.setattr(loop, '_rebind_context_fit_plan', rebind)
    resident = restore(prepared)
    assert tools._ctx.active_context_mode == 'nano' and resident == essential
    facts, = trace['continuation_tools']
    assert facts['from_tools_digest'] == prefix.tools_digest(full)
    assert facts['to_tools_digest'] == prefix.tools_digest(resident) and facts['removed'] == ['large_full_tool']
    notice, = [r['content'] for r in messages if 'tool set changed' in str(r.get('content'))]
    assert '+added none' in notice and '−removed large_full_tool' in notice and 'new_full_tool' not in notice


@pytest.mark.parametrize("trigger", ["no_baseline", "tools_changed", "observer_baseline"])
def test_other_adoption_triggers_use_the_shared_baseline(tmp_path, monkeypatch, trigger):
    prepared = prepare(tmp_path, monkeypatch, system_changed=False, baseline=trigger != "no_baseline")
    tools, state, messages, _, _, _ = prepared
    if trigger == "tools_changed":
        state["tool_schemas"].append(_schema("enabled_since_send"))
    if trigger == "observer_baseline":
        # Neighbour cache-honesty work restores these digests: they win over the observation.
        setattr(tools._ctx, prefix.DIGEST_ATTR, [prefix.message_digest({"role": "system", "content": "older"})])
        setattr(tools._ctx, prefix.TOOLS_DIGEST_ATTR, prefix.tools_digest(state["tool_schemas"]))
    assert restore(prepared) == [_schema("new")]
    assert "tool set changed" in messages[-1]["content"]


@pytest.mark.parametrize("carrier", ["canonical", "native"])
@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("carried", [False, True])
def test_a_called_tool_offered_no_more_leaves_only_its_own_definition(tmp_path, monkeypatch, carrier, available, carried):
    """A route may need the definition of a call in the history. That one is all the saved list lends to the new one:
    another tool whose contract changed meanwhile goes out under its contract of now, and the work is told both."""
    row = ({"role": "assistant", "tool_calls": [{"function": {"name": "history_tool"}}]}
           if carrier == "canonical" else
           {"role": "assistant", "content": [{"type": "tool_use", "name": "history_tool", "id": "t", "input": {}}]})
    redefined = _schema("still_offered")
    redefined["function"]["parameters"]["properties"] = {"path": {"type": "string"}}
    current = [redefined] + ([_schema("history_tool")] if available else [])
    frozen = [_schema("old"), *([_schema("history_tool")] if carried else []), _schema("still_offered")]
    prepared = prepare(tmp_path, monkeypatch, frozen=frozen, current=current, history=[row])
    _tools, _state, messages, trace, enabled, projections = prepared
    ended = carried and not available
    expected = [*current, *([_schema("history_tool")] if ended else [])]
    assert restore(prepared) == expected and projections == [expected]  # the notice is priced beside that list
    notice, = [row["content"] for row in messages if "tool set changed" in str(row.get("content"))]
    assert "−removed old;" in notice and "~changed still_offered." in notice and enabled == set()
    assert ("not offered now: history_tool." in notice) is ended
    assert trace["continuation_tools"][0]["changed"] == ["still_offered"]


@pytest.mark.parametrize("answers", ["gone", "refused", "hidden_spelling"])
def test_only_a_tool_that_no_longer_answers_is_called_ended(tmp_path, monkeypatch, answers):
    """A catalogue hides an old spelling that still runs: its definition stays for the history, and the return may go out
    as a warm one does. A name withdrawn from this work is said once, when it is withdrawn; the list itself did not
    change, so the start may be sent again (``same``)."""
    class Hidden(Registry):
        def is_builtin(self, name):
            return answers != "gone"

        def policy_hidden_reason(self, name):
            return "disabled by this task's contract" if answers == "refused" else None

    catalogue = [_schema("stays"), _schema("called")]
    prepared = prepare(tmp_path, monkeypatch, frozen=catalogue, current=catalogue[:1], registry_type=Hidden,
                       history=[{"role": "assistant", "tool_calls": [{"function": {"name": "called"}}]}])
    tools, state, messages, trace, _, _ = prepared
    from ouroboros.continuation_tools import reconcile_restored_tools

    sent = restore(prepared)
    again = reconcile_restored_tools(tools, state, messages, "max", saved_mode="max", model="anthropic::fixture", limit=None)
    said = [row["content"] for row in messages if "not offered now" in str(row.get("content"))]
    assert sent == catalogue and trace == {} and again.same
    assert len(said) == (0 if answers == "hidden_spelling" else 1)


def _wake(tmp_path, monkeypatch, state, current, history):
    """One more cold return from ``state``, the checkpoint the previous return's work saved, on today's ``current``:
    ``(what this return told the work, whether its list may go out as the start did, the checkpoint it saves)``."""
    from ouroboros.continuation_tools import reconcile_restored_tools

    prepared = prepare(tmp_path, monkeypatch, frozen=state["tool_schemas"], current=current, history=history,
                       saved=state, system_changed=False)
    tools, restored, messages, _trace, _, _ = prepared
    same = reconcile_restored_tools(tools, deepcopy(restored), deepcopy(restored["messages"]), "max", saved_mode="max",
                                    model="anthropic::fixture", limit=None).same
    before = len(restored["messages"])
    restore(prepared)
    said = [row["content"] for row in messages[before:] if row.get("role") == "user"]
    after = json.loads(json.dumps(owner_wait.continuation_state(tools._ctx, messages, {}, {}, 3, restored["tool_schemas"],
                                                                set())))
    return said, same, after


def test_a_withdrawn_called_tool_is_said_once_and_its_return_is_said_too(tmp_path, monkeypatch):
    """The work is told when a tool its history called is withdrawn, once: the next return, with nothing changed, says
    nothing and keeps its start (``same``). When the catalogue offers it again under the same definition the list does
    not change, so that earlier warning is corrected in words (review r2: it used to stand, and every return while it
    was withdrawn captured the start again)."""
    history = [{"role": "assistant", "tool_calls": [{"function": {"name": "called"}}]}]
    catalogue = [_schema("stays"), _schema("called")]
    first = prepare(tmp_path, monkeypatch, frozen=catalogue, current=catalogue, history=history, system_changed=False)
    state = first[1]
    withdrawn, same, state = _wake(tmp_path, monkeypatch, state, catalogue[:1], history)
    assert [text for text in withdrawn if "not offered now: called." in text] and same
    steady, same, state = _wake(tmp_path, monkeypatch, state, catalogue[:1], history)
    assert not [text for text in steady if "called" in text] and same, steady
    back, same, state = _wake(tmp_path, monkeypatch, state, catalogue, history)
    assert [text for text in back if "Offered again: called." in text] and same, back
    quiet, same, _ = _wake(tmp_path, monkeypatch, state, catalogue, history)
    assert not [text for text in quiet if "called" in text] and same, quiet


def test_a_checkpoints_key_sorted_copy_goes_out_as_the_catalogue_sends_it(tmp_path, monkeypatch):
    """A working checkpoint keeps each schema as plain sorted JSON, while a sender is given a schema's own key order. The
    restored list goes out as the catalogue has it, as it was answered before, and no rewrite is named for it."""
    catalogue = [_schema(name) for name in ("zulu", "alpha", "mike")]
    first = prepare(tmp_path, monkeypatch, frozen=catalogue, current=catalogue, system_changed=False)
    prefix.observe_send(first[0]._ctx, first[1]["messages"], round_idx=2, tools=restore(first))
    state = json.loads(json.dumps(owner_wait.continuation_state(
        first[0]._ctx, first[1]["messages"], {}, {}, 3, json.loads(json.dumps(catalogue, sort_keys=True)), set())))
    assert state["tool_schemas"] == catalogue and json.dumps(state["tool_schemas"]) != json.dumps(catalogue)
    prepared = prepare(tmp_path, monkeypatch, frozen=catalogue, current=catalogue, saved=state, system_changed=False)
    tools, state, messages, trace, _, _ = prepared
    sent = restore(prepared)
    assert sent is state["tool_schemas"] and json.dumps(sent) == json.dumps(catalogue)
    assert trace == {} and "tools" not in prefix._stamps(tools._ctx)


def test_an_unchanged_set_in_another_order_keeps_the_start(tmp_path, monkeypatch):
    """Every sender puts a list in name order (``openai_chat_dispatch.sanitize_function_tools``, Claudexor's
    ``_wire_ordered_tools``), so a pinned server that returns the same tools in another order changes no byte that goes
    out, and the start may be sent again (review r2)."""
    from ouroboros.continuation_tools import reconcile_restored_tools

    names = ("mcp_zulu", "mcp_alpha", "mcp_mike")
    prepared = prepare(tmp_path, monkeypatch, frozen=[_schema(name) for name in names],
                       current=[_schema(name) for name in reversed(names)], system_changed=False)
    tools, state, messages, _trace, _, _ = prepared
    assert reconcile_restored_tools(tools, state, messages, "max", saved_mode="max", model="anthropic::fixture",
                                    limit=None).same


@pytest.mark.parametrize("enabled", [False, True])
def test_history_check_is_after_the_route_ceiling(tmp_path, monkeypatch, enabled):
    catalog = _catalog(129)
    tail = [name for name in _names(catalog) if name.startswith("extra_")][-1]
    frozen = [_schema("old"), _schema(tail)]
    prepared = prepare(tmp_path, monkeypatch, frozen=frozen, current=catalog, loaded=[tail] if enabled else (), history=[
        {"role": "assistant", "content": [{"type": "tool_use", "name": tail}]}])
    tools, _, messages, _, _, _ = prepared
    tools._ctx.active_model = "openai::unseen-model"
    resume_on(monkeypatch, prepared[1], tools._ctx.active_model)  # restore resumes on this route too
    resident = restore(prepared)
    # A name this task's history already called is kept first within the ceiling (#2332), enabled or not:
    # the fitted set represents its history, so the current set is adopted.
    assert len(resident) == 128 and tail in _names(resident)
    assert not any("not offered now" in str(row.get("content")) for row in messages)


@pytest.mark.parametrize("multipart", [False, True])
def test_a_cold_rebuild_names_one_cut_once_in_the_history(tmp_path, monkeypatch, multipart):
    catalog = _catalog(130)
    first = prepare(tmp_path, monkeypatch, frozen=[_schema("old")], current=catalog)
    resume_on(monkeypatch, first[1], "openai::unseen-model")
    resident = restore(first)
    notice, = [row["content"] for row in first[2] if "accepts at most 128" in str(row.get("content"))]
    assert "Not loaded for now:" in notice
    saved = json.loads(json.dumps(owner_wait.continuation_state(
        first[0]._ctx, first[2], {}, {}, 3, resident, set())))
    carried = [{"type": "text", "text": "Earlier."}, {"type": "text", "text": notice}] if multipart else notice
    saved["messages"] = [{**row, "content": carried} if row.get("content") == notice else row
                         for row in saved["messages"]]
    second = prepare(tmp_path, monkeypatch, current=catalog, saved=saved)
    resume_on(monkeypatch, second[1], "openai::unseen-model")
    assert restore(second) == resident
    assert [r["content"] for r in second[2] if "accepts at most 128" in str(r.get("content"))] == [carried]


def _checkpoint_after_send(prepared, resident):
    ctx, messages = prepared[0]._ctx, prepared[2]
    ctx._last_context_observation = {"messages": deepcopy(messages), "tool_schemas": deepcopy(resident)}
    return json.loads(json.dumps(owner_wait.continuation_state(ctx, messages, {}, {}, 3, resident, set())))


@pytest.mark.parametrize("scenario", ["unchanged", "changed", "legacy", "revoked", "called_and_ended"])
def test_cold_resume_refreshes_only_visible_stale_omission_guidance(tmp_path, monkeypatch, scenario):
    catalog = _catalog(129)
    tail = [row["function"] for row in catalog if row["function"]["name"].startswith("extra_")][-1]
    name = tail["name"]
    tail["description"] = "Read a summary."
    first = prepare(tmp_path, monkeypatch, current=catalog, system_changed=False, baseline=False)
    resume_on(monkeypatch, first[1], "openai::unseen-model")
    resident = restore(first)
    assert len(resident) == 128 and name not in _names(resident)
    assert f"- {name}: Read a summary." in first[2][-1]["content"]
    saved = _checkpoint_after_send(first, resident)
    if scenario == "legacy":
        saved.pop("route_left_out_tool_purposes", None)
    if scenario in ("changed", "called_and_ended", "revoked"):
        tail["description"] = "Export a report. Its author's second sentence travels with it (#4833)."
    if scenario == "revoked":
        catalog = [row for row in catalog if row["function"]["name"] != name]
    if scenario == "called_and_ended":  # its definition takes a place of the ceiling before the names left out
        gone = next(n for n in _names(resident) if n.startswith("extra_"))
        saved["messages"].append({"role": "assistant", "content": [{"type": "tool_use", "name": gone}]})
        catalog = [row for row in catalog if row["function"]["name"] != gone]
        resident = [row for row in resident if row["function"]["name"] != gone] + [_schema(gone)]
    second = prepare(tmp_path, monkeypatch, current=catalog, saved=saved, system_changed=False)
    priced, rebind = [], loop._rebind_context_fit_plan

    def observe(plan, tools, messages, **kwargs):
        priced.append(deepcopy(kwargs["schema_trials"]("max").price()[1]))
        return rebind(plan, tools, messages, **kwargs)

    monkeypatch.setattr(loop, "_rebind_context_fit_plan", observe)
    assert restore(second) == resident and name not in second[4]
    added = second[2][len(saved["messages"]):]
    assert added == priced[-1]
    if scenario in ("unchanged", "revoked"):
        assert not added
    else:
        purpose = ("Read a summary." if scenario == "legacy"
                   else "Export a report. Its author's second sentence travels with it (#4833).")
        # A names-only checkpoint gets one fresh notice; the row it would repeat still stands in the transcript.
        row = f"Still left out, as described above: {name}." if scenario == "legacy" else f"- {name}: {purpose}"
        assert row in added[-1]["content"].splitlines()
        assert len(added) == 1 + (scenario == "called_and_ended")
        if scenario == "called_and_ended":
            assert f"not offered now: {gone}." in added[0]["content"]
        assert _checkpoint_after_send(second, resident)["route_left_out_tool_purposes"] == {name: purpose}
    if scenario in ("changed", "legacy"):
        saved = _checkpoint_after_send(second, resident)
        third = prepare(tmp_path, monkeypatch, current=catalog, saved=saved, system_changed=False)
        assert restore(third) == resident and third[2][1:] == saved["messages"][1:]


@pytest.mark.parametrize("mode", ["nano", "max"])
def test_intact_parent_checkpoint_recovers_selected_names_only_from_current_registry(tmp_path, monkeypatch, mode):
    frozen = _catalog(128)
    kept, revoked, other = "extra_selected", "extra_revoked", "extra_unselected"
    prepared = prepare(tmp_path, monkeypatch, frozen=frozen, current=[*frozen, _schema(kept), _schema(other)],
                       registry_type=OnDemand, system_changed=False, mode=mode, loaded=[kept, revoked])
    tools, state, _, _, enabled, _ = prepared
    assert "route_left_out_tool_names" not in state and state["actor_loaded_tool_names"]
    resume_on(monkeypatch, state, "anthropic::fixture")
    assert set(_names(restore(prepared))) == {*_names(initial_tool_schemas(tools, mode)), kept}
    assert enabled == {kept} and enabled is tools._ctx._actor_loaded_tool_names


def test_entering_nano_never_promotes_displaced_full_mode_extras(tmp_path, monkeypatch):
    from ouroboros.window_learning import route_schema_trials

    prepared = prepare(tmp_path, monkeypatch, frozen=[_schema("finish_task")],
                       current=[_schema("finish_task"), _schema("extra_unselected"), _schema("extra_selected")],
                       loaded=["extra_selected"], route_omissions=["extra_unselected"], registry_type=OnDemand)
    tools, state, messages, trace, _, _ = prepared
    owner_wait.restore_continuation_state(tools, state, messages, trace, {}, set())
    resident = state["tool_schemas"]
    for source_mode in ("max", "nano"):
        trial = route_schema_trials(tools, messages, resident, source_mode, "anthropic::test", False,
                                    reselect=True)("nano")
        trial.adopt(tools._ctx, resident, messages, by="route_rebind")
        assert _names(resident) == ["finish_task", "extra_selected"]


@pytest.mark.parametrize(("model", "count", "legacy"), [
    ("openai::unseen-model", 128, False),
    ("anthropic::unseen", 129, True),
    ("openai/unseen-router", 129, False),
])
def test_ceiling_keeps_enabled_or_legacy_resident_without_inventing_intent(tmp_path, monkeypatch, legacy, model, count):
    catalog = _catalog(129)
    tail = [name for name in _names(catalog) if name.startswith("extra_")][-1]
    frozen = [schema for schema in catalog if schema["function"]["name"] != "extra_00"]
    assert len(frozen) == 128
    prepared = prepare(tmp_path, monkeypatch, frozen=frozen, current=catalog, loaded=[tail], legacy=legacy,
                       history=[{"role": "assistant", "tool_calls": [{"function": {"name": "enable_tools"}}]}])
    tools, state, _, _, enabled, _ = prepared
    resume_on(monkeypatch, state, model)
    resident = restore(prepared)
    assert len(resident) == count and tail in _names(resident)
    assert tools._ctx._actor_loaded_tool_names is enabled
    assert enabled == (set() if legacy else {tail})
    # The handler's original set must see restoration and continue to receive new intent.
    tools.current.append(_schema("registered_later"))
    tools.handlers["enable_tools"](ctx=tools._ctx, tools="registered_later")
    assert "registered_later" in enabled and "registered_later" in _names(resident)


def test_a_ceiling_never_forgets_a_selection_across_cold_resumes(tmp_path, monkeypatch):
    catalog = _catalog(131)
    extras = [name for name in _names(catalog) if name.startswith("extra_")]
    revoked, chosen = extras[0], extras[-1]
    current = [schema for schema in catalog if schema["function"]["name"] != revoked]
    # Loaded on a roomy route; resumed on a route that carries 128 schemas at most.
    first = prepare(tmp_path, monkeypatch, frozen=catalog, current=current, loaded=extras, registry_type=OnDemand)
    tools, state, messages, _, enabled, _ = first
    resume_on(monkeypatch, state, "openai::unseen-model")
    resident = restore(first)
    assert len(resident) == 128 and chosen not in _names(resident)
    assert chosen in enabled and revoked not in enabled  # a ceiling keeps the choice; current policy drops a revoked tool
    saved = owner_wait.continuation_state(tools._ctx, messages, {}, {}, 3, resident, set())
    # The next process resumes on a roomy route and gets the choice back.
    (tmp_path / "second").mkdir()
    second = prepare(tmp_path / "second", monkeypatch, frozen=resident, current=current,
                     loaded=saved["actor_loaded_tool_names"], registry_type=OnDemand)
    resume_on(monkeypatch, second[1], "anthropic::unseen")
    names = _names(restore(second))
    assert chosen in names and revoked not in names


def test_roomier_cold_route_restores_only_permitted_ceiling_omissions(tmp_path, monkeypatch):
    frozen = _catalog(128)
    kept, revoked, not_loaded = "extra_kept", "extra_revoked", "extra_not_loaded"
    fresh = [*frozen, _schema(kept), _schema(not_loaded)]
    loaded = [name for name in _names(frozen) if name.startswith("extra_")]
    prepared = prepare(tmp_path, monkeypatch, frozen=frozen, current=fresh, registry_type=OnDemand,
                       loaded=[*loaded, kept, revoked], system_changed=False, route_omissions=(kept, revoked))
    tools, state, messages, trace, _, projections = prepared
    resume_on(monkeypatch, state, "anthropic::fixture")

    assert len(restore(prepared)) == 129, messages[-1]
    assert state["tool_schemas"] == [*frozen, _schema(kept)]
    assert projections == [state["tool_schemas"]]  # even with an intact system prefix
    assert trace["continuation_tools"][0]["added"] == [kept]
    notice, = [row["content"] for row in messages if "Back in this request" in str(row.get("content"))]
    assert kept in notice and revoked not in notice and not_loaded not in notice
    assert not getattr(tools._ctx, "_route_left_out_tool_names", None)


def test_nano_extras_use_current_definitions_and_current_policy(tmp_path, monkeypatch):
    extra = _schema("chosen")
    extra["function"]["description"] = "current contract"
    prepared = prepare(tmp_path, monkeypatch, mode="nano", frozen=[_schema("chosen"), _schema("forbidden")],
                       current=[_schema("enable_tools"), extra, _schema("not_selected")], loaded=["chosen", "forbidden"])
    tools, _, messages, trace, enabled, _ = prepared
    resident = restore(prepared)
    assert resident == [_schema("enable_tools"), extra]
    assert enabled == {"chosen"}
    assert "~changed chosen" in messages[-1]["content"]
    assert trace["continuation_tools"][0]["removed"] == ["forbidden"]
    assert tools.handlers["enable_tools"](ctx=tools._ctx, tools="chosen") == "Already loaded: chosen"


@pytest.mark.parametrize("omissions", [False, True])
def test_equal_candidate_is_quiet_but_current_capability_notes_survive_restore(tmp_path, monkeypatch, omissions):
    prepared = prepare(tmp_path, monkeypatch, frozen=[_schema("same")], current=[_schema("same")])
    tools, _, messages, trace, _, projections = prepared
    if omissions:
        tools.omissions = [{"surface": "mcp", "reason": "not_listed_yet", "resource": "current server"}]
    restore(prepared)
    assert not trace and len(projections) == 1
    assert len(messages) == (4 if omissions else 3)
    if omissions:
        assert "current server" in messages[-1]["content"]
    assert not any("tool set changed" in str(row.get("content")) for row in messages)


@pytest.mark.parametrize(("system_changed", "rail"), [(False, "owner"), (False, "working"), (True, "budget")])
def test_every_cold_resume_rail_reaches_the_same_decision(tmp_path, monkeypatch, rail, system_changed):
    from ouroboros import budget_pause, working_checkpoint

    prepared = prepare(tmp_path, monkeypatch, system_changed=system_changed)
    tools, state, messages, trace, _, _ = prepared
    if rail == "owner":
        owner_wait.resume_native_loop(tools, state, messages, trace, {}, set())
    elif rail == "working":
        working_checkpoint.resume_from_working(tools, state, messages, trace, {}, set())
    else:
        # Exercise the resume owner while leaving grant CAS/custody to their own suites.
        monkeypatch.setattr(working_checkpoint, "save_resumed", lambda *a, **kw: None)
        monkeypatch.setattr(budget_pause, "set_budget_pause", lambda *a, **kw: None)
        monkeypatch.setattr(budget_pause, "_resume_disclosure", lambda *a, **kw: None)
        budget_pause.resume_paused_loop(tools, state, messages, trace, {}, set(), budget_remaining_usd=None)
    assert state["tool_schemas"] == [_schema("new")] and trace["continuation_tools"]


def test_real_loop_measures_sends_and_checkpoints_adoption_without_editing_recovered_bytes(tmp_path, monkeypatch):
    from ouroboros import working_checkpoint as wc
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.task_results import write_task_result
    from tests.test_loop_transport_wait import _loop_kwargs
    from tests.test_working_checkpoint import _registry

    monkeypatch.setattr("ouroboros.llm.LLMClient.chat", lambda *a, **k: pytest.fail("no provider call"))
    registry = _registry(tmp_path, monkeypatch, "t-wait", 1)
    ctx = registry._ctx
    messages = [{"role": "system", "content": "old release system"}, {"role": "user", "content": "continue"},
                {"role": "assistant", "content": "working", "reasoning_details": [signed()]}]
    frozen = [_schema("read_file")]
    ctx._last_context_observation = {"messages": deepcopy(messages), "tool_schemas": deepcopy(frozen)}
    ctx._actor_loaded_tool_names = {"read_file"}
    write_task_result(tmp_path, ctx.task_id, "running")
    saved = SimpleNamespace(tools=registry, messages=messages, llm_trace={}, accumulated_usage={},
                            round_idx=2, tool_schemas=frozen, owner_msg_seen=set())
    wc.save_round(saved, "post_batch")
    exact = wc.checkpoint_path(tmp_path, ctx.task_id, 1).read_bytes()
    task = {"id": ctx.task_id}
    assert wc.attach_recovery(tmp_path, task, source_task_id=ctx.task_id, from_attempt=1, cause="worker_crash")
    handoff = task["_working_recovery"]
    resumed = _registry(tmp_path, monkeypatch, ctx.task_id, 2)
    resumed._ctx.working_recovery = handoff
    expected = prefix.tools_digest(initial_tool_schemas(resumed))
    measured, sent = [], []
    real_measure = loop._measure_round_main_fit

    def measure(call, **kwargs):
        measured.append(prefix.tools_digest(call.tool_schemas))
        return real_measure(call, **kwargs)

    def dispatch(call, disposition, **kwargs):
        sent.append(prefix.tools_digest(call.tool_schemas))
        checkpoint = wc.read_working(tmp_path, ctx.task_id, 2)[1]
        assert checkpoint["tool_schemas"] == list(call.tool_schemas)
        assert checkpoint["actor_loaded_tool_names"] == ["read_file"]
        assert read_actor_source_bytes(tmp_path, ctx.task_id, handoff["source_ref"]) == exact
        return {"role": "assistant", "content": "Continued work", "tool_calls": []}, 0.0

    monkeypatch.setattr(loop, "_measure_round_main_fit", measure)
    monkeypatch.setattr(loop, "_dispatch_round_model", dispatch)
    result, _, _ = loop.run_llm_loop(**_loop_kwargs(tmp_path, resumed, []))
    assert result == "Continued work" and measured == sent == [expected]
    assert read_actor_source_bytes(tmp_path, ctx.task_id, handoff["source_ref"]) == exact
