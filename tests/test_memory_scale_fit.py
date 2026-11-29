"""A large room must fit through the ordinary ladder, with measured margins."""
import pytest
from ouroboros import context_fit as cf, memory_floor as mf, memory_view as mv
from ouroboros.tool_policy import select_tool_schemas
from tests import _memory_scale_fixture as scale


def test_owner_max_remaining_work_room_deficit_is_not_hidden(tmp_path, monkeypatch):
    from ouroboros.context_budget import context_mode_limits
    plan = scale.build(tmp_path, monkeypatch, reply_limit=16384)
    shown = plan.projection(plan.initial_mode)
    tokens = shown.calibrated_tokens + cf.tool_schema_tokens(list(select_tool_schemas(
        scale.tools(), context_mode=plan.initial_mode).schemas))
    reserve = context_mode_limits(plan.initial_mode, plan.preferred_mode, plan.output_reserve_tokens,
                                  working_reserve_tokens=plan.working_reserve_tokens)[1]
    margin = 92000 - reserve - tokens
    assert 0 <= margin < 11500, f'input={tokens}, reserve={reserve}, window=92000, margin={margin}'
    assert 'Start room is smaller than requested' in shown.system_content_json


@pytest.mark.parametrize('mode', ['max', 'nano'])
def test_owner_shape_admits_92000_without_shortening_protected_text(tmp_path, monkeypatch, mode):
    plan = scale.build(tmp_path, monkeypatch, mode=mode)
    shown = plan.projection(plan.initial_mode)
    input_tokens = shown.calibrated_tokens + cf.tool_schema_tokens(list(select_tool_schemas(
        scale.tools(), context_mode=plan.initial_mode).schemas))
    margin = 92000 - 10000 - input_tokens
    assert margin >= 0, f'input={input_tokens}, reserve=10000, window=92000, margin={margin}'
    assert plan.preferred_mode == mode and plan.initial_mode == 'nano'
    assert 'F7a' in shown.memory_facts['floor']['steps']
    # Notes obey shortage; this selected view must preserve every exact source address.
    content = shown.system_content_json
    for block, size in scale.PROTECTED.items():
        label = {'system': 'SYSTEM', 'bible': 'BIBLE', 'identity': 'Identity',
                 'shared_understanding': 'Overview'}.get(block, block)
        assert scale.text(label, size) in content, block
    assert all(note['id'] in content for note in scale.snapshot().room['notes'])


def test_same_ordinary_plan_holds_five_resident_tools(tmp_path, monkeypatch):
    plan = scale.build(tmp_path, monkeypatch)
    plan = plan.reproject_for_route(window_tokens=92000, known_window=True, ratio=1.0,
        output_reserve=plan.output_reserve_tokens, tool_schemas=scale.tools(), start_mode=plan.initial_mode)
    # Price messages and all resident schemas through the same estimator as the fitter.
    tokens = cf.estimate_context_prompt_tokens(plan.messages_for('nano'), scale.tools(), provider=plan.provider)
    margin = 92000 - 10000 - tokens
    assert margin >= 0, f'5 tools: input={tokens}, reserve=10000, window=92000, margin={margin}'
    # Once the receipt fits, an identical route must preserve its bytes, including its floor note.
    again = plan.reproject_for_route(window_tokens=92000, known_window=True, ratio=1.0,
        output_reserve=plan.output_reserve_tokens, tool_schemas=scale.tools(), start_mode=plan.initial_mode)
    assert again.messages_for('nano') == plan.messages_for('nano')
    print(f'FIVE_TOOLS input={tokens}, reserve=10000, window=92000, margin={margin}')


def test_same_room_admits_128000_text_route(tmp_path, monkeypatch):
    plan = scale.build(tmp_path, monkeypatch, window=128000, reserve=None)
    shown = plan.projection(plan.initial_mode)
    from ouroboros.context_budget import context_mode_limits
    tokens = shown.calibrated_tokens + cf.tool_schema_tokens(list(select_tool_schemas(
        scale.tools(), context_mode=plan.initial_mode).schemas))
    reserve = context_mode_limits(plan.initial_mode, 'max', plan.output_reserve_tokens)[1]
    assert tokens + reserve <= 128000, f'input={tokens}, reserve={reserve}, window=128000'
    print(f'TEXT_ROUTE mode={plan.initial_mode}, input={tokens}, reserve={reserve}, margin={128000 - tokens - reserve}')


def test_floor_size_depends_on_protected_items_not_history_count():
    sizes = []
    for rows, pages in ((150, 100), (1500, 1000)):
        snap = scale.snapshot(rows, pages)
        level = mf.fit_memory_view(snap, {'margin': 0, 'physical': 0, 'budget': None})
        rendered = mv.render_story(snap, level) + mv.render_room(snap, level)
        sizes.append(len(rendered.encode()))
        assert dict(level.steps)['F8'] == 6 and dict(level.steps)['F8a'] == 1
        assert mv._notes_line(snap.room['notes']) in rendered
        assert all(row['line'] in rendered for row in snap.room['lane1'] if row.get('immune'))
    assert abs(sizes[1] / sizes[0] - 1) <= .05, f'floor bytes at 150/100 and 1500/1000: {sizes}'
    print(f'FLOOR_BYTES rows/pages=150/100:{sizes[0]}, 1500/1000:{sizes[1]}')


@pytest.mark.parametrize('route', [pytest.param(route, id=f'{route[0]}:{route[1]}') for route in scale.call_routes()
                                   if route[0] not in ('openai_realtime', 'gemini_live')]
                         + [pytest.param(('text', '85k', None), id='text:85k')])
def test_the_mature_fixture_is_refused_typed_before_any_socket_on_every_route(tmp_path, monkeypatch, route):
    """A mature install's call start (and a hard 85k text start) ends in a typed ``MinimumViewUnfit`` today, with no
    model call; on the estimator-basis route (Grok) the frame alone already exceeds the window, so the memory capture
    is never reached. Expected to turn into starts by later changes: Grok when host forms (the connections text's and
    lossless memory forms) shrink the always-whole frame below its window; the 85k text route when the owner-chosen
    narrowings (the accounts' temporary view; the owner's words of other rooms stay one line per message) land. This
    prices the ordinary builder with the fixture's synthetic schemas, a lower bound (the mature drive holds no MCP
    servers, running works, nested account changes or gist-bearing finished works, ``install``). OpenAI (290,666) and
    Gemini (118,000) are asserted on their real call path instead, through each adapter's own session candidate with
    the call's tools (``tests/test_live_call_start_fit.py``): there OpenAI admits the mature and the rich install and
    Gemini refuses both, while this lower bound fits Gemini's window."""
    from ouroboros import context, llm

    skill, _model, facts = route
    resolve = (scale.route_resolver(85_000, 'provider', None) if facts is None else scale.route_resolver(
        facts.conversation_window_tokens, facts.basis, facts.working_reserve_tokens, provider=skill, facts=facts))
    monkeypatch.setattr(cf, 'main_output_reserve_tokens', lambda **_kw: 16_384)
    monkeypatch.setattr(llm.LLMClient, 'chat', lambda *_a, **_kw: pytest.fail('no model call'))
    captured = []
    real = context._capture_memory_view
    monkeypatch.setattr(context, '_capture_memory_view', lambda *a, **kw: captured.append(1) or real(*a, **kw))
    env, memory = scale.env_on(scale.installed(tmp_path, 'mature'))
    with pytest.raises(cf.MinimumViewUnfit) as raised:
        context.build_context_fit_plan(env, memory, {'id': 'mature-start', 'type': 'task', 'chat_id': 1, 'text': 'hi',
                                                     '_is_direct_chat': True}, preferred_mode='nano',
                                       tool_schemas=scale.tools(), route_resolver=resolve,
                                       nano_base=None if facts is None else ('list_available_tools', 'enable_tools'))
    if facts is not None and facts.basis == 'estimator':
        assert not captured and raised.value.memory_measured is False



@pytest.mark.parametrize('route', [pytest.param(route, id=f'{route[0]}:{route[1]}') for route in scale.call_routes()
                                   if route[0] in ('openai_realtime', 'gemini_live')])
def test_the_mature_fixture_starts_at_the_ordinary_builder_where_the_window_holds_it(tmp_path, monkeypatch, route):
    """The positive side of the lower bound above: OpenAI's and Gemini's measured windows (290,666; 118,000) hold the
    mature install's synthetic-schema lower bound at the ordinary builder; Gemini's real call path is priced in
    ``tests/test_live_call_start_fit.py``. OpenAI's measured window holds the mature install's start at the
    ordinary builder in the owner's Nano (whose own 85k memory target may still fold memory and say so: a later change)."""
    from ouroboros import capability_evidence as ce, config, context, llm

    skill, _model, facts = route
    monkeypatch.setattr(cf, 'main_output_reserve_tokens', lambda **_kw: 16_384)
    monkeypatch.setattr(llm.LLMClient, 'chat', lambda *_a, **_kw: pytest.fail('no model call'))
    drive = scale.installed(tmp_path, 'mature')
    # The start's runtime section reads its install's data root (reviewer and delegation records, queue, budget): an
    # install's root is its drive. Left on the test session's root, records an earlier test in the same worker wrote
    # (53 reviewer slots: about 200 tokens) moved Gemini's margin of about 110 tokens below zero on a first try.
    monkeypatch.setattr(config, 'DATA_DIR', drive)
    monkeypatch.setattr(ce, 'canonical_evidence_root', lambda: drive)
    # The drive path is printed in the start several times (about one estimator token per character): the margin is
    # 109 tokens at a 64-character path and 70 at 103 (measured 2026-11-29); a temp root this long would eat it.
    assert skill != 'gemini_live' or len(str(drive)) <= 150, ('temp root too long for the Gemini margin', str(drive))
    env, memory = scale.env_on(drive)
    plan = context.build_context_fit_plan(env, memory, {'id': 'mature-start', 'type': 'task', 'chat_id': 1, 'text': 'hi',
                                                        '_is_direct_chat': True}, preferred_mode='nano',
                                          tool_schemas=scale.tools(), nano_base=('list_available_tools', 'enable_tools'),
                                          route_resolver=scale.route_resolver(
                                              facts.conversation_window_tokens, facts.basis,
                                              facts.working_reserve_tokens, provider=skill, facts=facts))
    assert plan.preferred_mode == 'nano' and plan.initial_mode == 'nano'
    assert plan.window_tokens == facts.conversation_window_tokens

def test_the_rich_mature_fixture_brings_its_running_works_and_servers_to_a_nano_start(tmp_path, monkeypatch):
    """``install(shape='rich')`` with ``mcp_registry`` is the mature install with what a real one also holds: 39
    running works through the roster producers and twelve MCP servers with long instructions. Through the ordinary
    build every work and every server reaches a Nano request on a window that holds them; ``mature`` keeps neither."""
    import json

    from ouroboros import context
    from tests import _live_works_fixture as works

    monkeypatch.setattr(cf, 'main_output_reserve_tokens', lambda **_kw: 16_384)
    registry, guides = scale.mcp_registry(tmp_path / 'mcp', monkeypatch)
    ids = [f'w{n:02d}{kind[:3]}' for n, kind in enumerate(works.KINDS)]
    for shape, carried in (('rich', True), ('mature', False)):
        env, memory = scale.env_on(scale.install(tmp_path / shape, shape))
        plan = context.build_context_fit_plan(env, memory, {'id': 'rich-start', 'type': 'task', 'chat_id': 1,
                                                            'text': 'hi', '_is_direct_chat': True},
                                              preferred_mode='nano', tool_schemas=scale.tools(),
                                              route_resolver=scale.route_resolver(2_000_000, 'provider', None),
                                              tool_registry=registry)
        flat = json.dumps(plan.messages_for('nano'), ensure_ascii=False)
        assert [task_id for task_id in ids if task_id in flat] == (ids if carried else [])
        assert all(f'mcp_{server}' in flat for server in guides)
