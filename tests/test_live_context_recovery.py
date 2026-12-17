"""One measured source view for text and every fresh call candidate; no providers."""
import asyncio
import copy
import json
from dataclasses import replace

import pytest

from ouroboros.contracts.live_conversation import LiveOptions
from tests._live_world import host_world as host_world
from tests.test_live_conversation import packages as packages


def test_wire_projection_is_recursive_and_leaves_strings_and_canonical_sources_exact():
    from ouroboros.llm_messages import project_wire_messages
    rows = [{'role': 'user', '_host_context_kind': 'owner_words', 'content': [
        {'type': 'text', 'text': '{"_tool_result_record":"owner literal"}', '_context_capsule': {'exact': 'source'},
         'cache_control': {'type': 'ephemeral'}, '_review_image_id': 'host-image',
         'acceptance_observation': {'status': 'seen'}, '_original_image_url': 'host-original'},
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,YQ=='}, '_source_path': '/exact.png'}]}]
    before = copy.deepcopy(rows)
    assert project_wire_messages(rows) == [{'role': 'user', 'content': [
        {'type': 'text', 'text': '{"_tool_result_record":"owner literal"}'},
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,YQ=='}}]}]
    assert rows == before


@pytest.mark.parametrize('engine', ['gemini', 'grok', 'openai'])
def test_real_layouts_never_serialize_host_records(host_world, packages, engine):
    from ouroboros.realtime_setup import measure_session_wire, loaded_provider
    from tests.test_context_source_view import _tool
    host = host_world.host
    rows = [*host.messages, *_tool('a', invocation='invocation-a')]
    name = {'gemini': 'gemini_live', 'grok': 'grok_realtime', 'openai': 'openai_realtime'}[engine]
    factory = loaded_provider(name + ':' + engine)['session']
    session, _, _, _ = measure_session_wire(host, host.plan, rows, [], factory, LiveOptions())
    wire = json.dumps(session.wire)
    for key in ('_tool_result_record', '_host_context_kind', '_host_text_sha256', '_stable_prefix_blocks', 'cache_control'):
        assert key not in wire
    assert 'invocation-a' not in wire
    assert '_tool_result_record' in rows[-1]


def test_wire_measurement_recomputes_all_deficits_together(host_world):
    from ouroboros.realtime_setup import measure_session_wire
    from ouroboros.context_measurement import reclaim_low_water_margin
    host = host_world.host
    from ouroboros.context_window import WindowRecord

    limit = replace(host.plan.window_record.total, tokens=100_000)
    host.plan = replace(host.plan, window_tokens=100_000, output_reserve_tokens=10_000,
                        window_record=WindowRecord(host.plan.route_fp, total=limit, reserve=10_000,
                                                   declared=(limit,)))
    rows = [*host.messages, {'role': 'assistant', 'content': 'word ' * 70000}]
    _, _, evidence, _ = measure_session_wire(host, host.plan, rows, host.schemas,
                                            host_world.provider['session'], LiveOptions())
    fit = evidence['fit']; m = fit['measurement']
    assert host.plan.window_record.total.tokens == 100_000
    assert m['capacity_total_tokens'] == 100_000
    total = m['estimated_input_tokens'] + m['response_reserve_tokens']
    target = max(0, total - m['target_total_tokens'])
    capacity = max(0, total - m['capacity_total_tokens'])
    margin = reclaim_low_water_margin(m['target_total_tokens'], m['capacity_total_tokens']) if max(target, capacity) else 0
    assert (m['target_deficit_tokens'], m['capacity_deficit_tokens'], m['low_water_margin_tokens'],
            m['reclaim_goal_tokens'], fit['action']) == (
                target, capacity, margin, max(target, capacity) + margin, 'send_target_miss' if target else 'send')


def test_caption_types_protect_words_but_not_heard_observations(host_world):
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    from ouroboros.context_compaction import context_units, owner_protected_unit_ids
    from ouroboros.context_renewal import renewal_seed
    host = host_world.host
    async def run():
        await host.caption(speaker='owner', text='Exact owner words.', item_id='owner')
        await host.caption(speaker='ouroboros', text='Exact spoken reply.', item_id='voice', completed=True)
        await host.caption(speaker='owner', text='Participant observation.', item_id='meeting', heard=True)
        await host.caption(speaker='ouroboros', text='Unconfirmed speech.', item_id='unheard')
    asyncio.run(run())
    rows = host.messages[-4:]
    assert [r.get(HOST_CONTEXT_KIND_KEY) for r in rows] == ['owner_words', 'owner_dialogue', None, None]
    units = context_units(host.messages, scope='dialogue')
    protected = owner_protected_unit_ids(host.messages, units)
    assert all(u.unit_id in protected for u in units if host.messages[u.start] in rows[:2])
    seed, _ = renewal_seed(host.messages)
    assert all(r in seed for r in rows[:2])
    from ouroboros import context_compaction as cc
    from tests.test_context_reclaim_materializer import _request
    request = replace(_request(host.messages, 0), working_note='The observed conversation remains exact.',
        expected_view_revision=cc.context_reclaim_transcript_sha256(host.messages), keep_unit_ids=())
    folded, receipt = cc.compact_tool_history_llm(host.messages, request=request,
        observed_messages=host.messages, tool_schemas=[], drive_root=host.ctx.drive_root,
        task_id=host.ctx.task_id, fit_candidate=lambda *_: {'accepted': True})
    assert receipt.status == 'applied'
    assert all(row in folded for row in rows[:2])


def test_address_facts_keep_invocation_and_reader_but_not_trace_blob():
    from ouroboros.context_compaction import context_units
    from ouroboros.context_source_view import _unit_facts
    from tests.test_context_source_view import _tool
    rows = _tool('a', invocation='invocation-a')
    facts = _unit_facts(rows, context_units(rows, scope='tool')[0])
    assert 'invocation invocation-a' in facts and 'source/invocation-a.txt' in facts
    assert 'trace/invocation-a.json' not in facts
    assert 'trace_ref' in rows[-1]['_tool_result_record']


@pytest.mark.parametrize('engine', ['gemini', 'openai', 'grok'])
def test_fresh_candidates_outgrow_window_then_continue_by_exact_physical_cut(host_world, packages, engine, monkeypatch):
    """The call's cut also gets ``fine``, its own measure unrounded (RQ1F, RQ1G): the sealed request's characters over
    four at the density admission takes for that candidate's own size, so its ceiling is the admitted estimate within a
    token (a density above one can carry the token the characters round up by)."""
    import math
    from ouroboros import context_renewal
    from ouroboros.realtime_setup import loaded_provider, session_candidate
    from ouroboros.context_budget import bound_host_row
    from ouroboros.artifacts import read_actor_source_bytes
    sizes, cut = [], context_renewal.physical_window_cut

    def spy(rows, **kw):
        sizes.append((kw['measure'](rows), math.ceil(kw['fine'](rows))))
        return cut(rows, **kw)
    monkeypatch.setattr(context_renewal, 'physical_window_cut', spy)
    host = host_world.host
    name = {'gemini': 'gemini_live', 'openai': 'openai_realtime', 'grok': 'grok_realtime'}[engine]
    provider = loaded_provider(name + ':' + engine)
    host.model = provider['catalog'].models[0]
    window = host.model.facts.conversation_window_tokens  # the shipped catalogue's own window
    host.turn.native_model = host.model.id
    host._session_opened = True
    original = [bound_host_row(kind, f'{i} exact delivered words. ' * 4000) for i in range(8)
                for kind in ('owner_words', 'owner_dialogue')]
    newest = bound_host_row('owner_words', 'Newest turn stays verbatim.')
    host.messages.extend([*original, newest, {'role': 'assistant', 'content': 'Current tail.'}])
    _, request, evidence = session_candidate(host, provider['session'], LiveOptions())
    assert request.prompt_tokens_estimate + request.working_reserve_tokens <= window, evidence
    assert any(r['rung'] == 'physical_cut' for r in evidence['recovery'])
    assert sizes and all(0 <= measured - rounded <= 1 for measured, rounded in sizes), sizes
    record = next(row for row in host.messages if row.get('_host_context_kind') == 'context_physical_cut')
    source = json.loads(record['content'].split('checkpoint JSON array: ')[1].rstrip('.'))
    checkpoint = json.loads(read_actor_source_bytes(host.ctx.drive_root, host.ctx.task_id, source))
    assert all(row in checkpoint for row in original)
    assert newest in host.messages
    tail = [row for row in host.messages if row.get('_host_context_kind') not in {'tool_manifest', 'ouroboros_context_facts'}]
    assert tail[-1]['content'] == 'Current tail.'
    assert sum(row.get('_host_context_kind') == 'tool_manifest' for row in host.messages) == 1  # passive fact follows
    # The untouched newer suffix remains exactly the delivered bytes, not a host retelling.
    remaining = [row for row in host.messages if row in original]
    assert remaining == original[len(original)-len(remaining):]


def test_a_call_lists_the_review_that_fits_at_the_density_its_own_size_is_priced_at(host_world, packages, monkeypatch):
    """Astra RQ1G G1, at the session entry point (the offline native OpenAI Realtime factory, no socket): two concluded
    reviews with one in work between them, and a recent usage observation, recorded through the product API, that
    prices a request the size of both lists listed at a higher density. Both lists listed is the smallest in
    characters but costs more measured tokens than the second list alone, which fits. The call's walk weighs each set
    at the density admission takes for its own size, so it keeps the second list: the admitted session lists it and
    the owner's earlier instruction stays (weighed on characters alone, both stayed, did not fit, and it left)."""
    from ouroboros import capability_evidence as evidence_store, context_renewal, review_history_view as view
    from ouroboros import review_ledger as ledger
    from ouroboros.context_budget import bound_host_row
    from ouroboros.density_identity import realtime_scope
    from ouroboros.realtime_setup import loaded_provider, session_candidate
    from ouroboros.review_resident_rows import _review_index_identity, concluded_parts
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_change import _handle_review_change
    from ouroboros.tools.review_collection import reference_for
    from tests.test_context_physical_cut import _priced_cut
    from tests.test_review_ledger import CHANGE, _answer, _facts, _raw

    host, real = host_world.host, context_renewal.physical_window_cut
    provider = loaded_provider('openai_realtime:openai')
    factory, model = provider['session'], provider['catalog'].models[0]
    host.turn.native_model, host._session_opened = model.id, True
    root = host.ctx.drive_root
    ctx = ToolContext(repo_dir=host.ctx.repo_dir, drive_root=root, budget_drive_root=root, task_id=host.ctx.task_id)
    records = []
    for i, length in enumerate((3300, 350, 6000)):  # the first and the last concluded by their author, the middle not
        finding = {'item': 'code_quality', 'verdict': 'FAIL', 'severity': 'critical',
                   'reason': ('The reviewer checked the callers. ' * 200)[:length]}
        answer = {'change': _answer('change', 'FAIL', [finding])}
        record = ledger.write_record(root, ledger.build_commit_gate_record(_facts(
            [_raw('reviewer', 'model', parts=CHANGE, answers=answer, raw_text=json.dumps(answer))], task_id=ctx.task_id,
            repo_dir=str(ctx.repo_dir), review_wave_id=f'wave-{i}'), drive_root=root))
        records.append(record['record_id'])
        if i != 1:
            _handle_review_change(ctx, review_reference=reference_for(record), author_conclusion={
                'state': 'abandoned', 'rationale': 'I am ending this reviewed variant.'})
    parts = {_review_index_identity(row)[1]: row for row in view.review_context_updates(
        ctx, families={'commit': ''}, messages=[]) if _review_index_identity(row)}
    earlier = bound_host_row('owner_words', 'My earlier recorded instruction. ' * 1800)
    inputs = [*host.messages, earlier, *(parts['record:' + rid] for rid in records), parts['accounts'],
              bound_host_row('owner_words', 'Newest owner instruction.'),
              {'role': 'assistant', 'content': 'Current tail.'}]
    seen = {}

    class Priced(Exception):
        pass

    def spy(rows, **kw):  # the measured price of each list set beside the units before the lists, as the cut builds it
        first, second = sorted(concluded_parts(rows))
        groups = context_renewal._cut_units(rows, usable_input=kw['usable'], density=kw['density'])[0]
        head = [i for group in groups[:groups.index((first,))] for i in group]
        seen.update(usable=kw['usable'], first=first, second=second, prices={
            listed: kw['measure'](_priced_cut(rows, head, listed))
            for listed in ((first,), (second,), (first, second))})
        if 'cut' not in seen:
            raise Priced
        seen['cut'] = real(rows, **kw)
        return seen['cut']
    monkeypatch.setattr(context_renewal, 'physical_window_cut', spy)

    def session(window):
        host.messages[:] = inputs
        host.model = replace(model, facts=replace(model.facts, conversation_window_tokens=window, basis='provider'))
        return session_candidate(host, factory, LiveOptions())
    with pytest.raises(Priced):  # cold: no usage observed yet, every set at density one
        session(12000)
    first, second, cold, reserve = seen['first'], seen['second'], seen['prices'], 12000 - seen['usable']
    pair, alone = cold[(first, second)], cold[(second,)]
    assert pair < alone < cold[(first,)], 'the fixture: both lists listed is smallest, then the second list alone'
    witness = (pair + alone) // 4  # comparable (within 2x) to the pair's size, not to the second list's alone
    tokenizer = realtime_scope(host.turn.route, host.turn.native_model)
    assert tokenizer and tokenizer != host.plan.density_scope  # the cold probe did not adopt its plan
    evidence_store.record_token_density(root, host.plan.model, prompt_chars=4 * witness,
                                        prompt_tokens=round(witness * 1.45),
                                        route_fp=host.turn.observation_fingerprint(),
                                        basis=evidence_store.MAIN_DENSITY_BASIS, view_kind=host.plan.view_kind,
                                        tokenizer=tokenizer)
    seen['cut'] = None
    window = alone + reserve + 80
    _, request, evidence = session(window)
    priced, (kept, receipt) = seen['prices'], seen['cut']
    assert priced[(second,)] <= seen['usable'] < min(priced[(first,)], priced[(first, second)]), (
        'the fixture: only the second list alone fits once both lists are priced at the observed density', priced)
    assert receipt and receipt.get('listed_positions') == [second] and earlier in kept, receipt
    assert earlier in host.messages and request.prompt_tokens_estimate + request.working_reserve_tokens <= window


@pytest.mark.parametrize('shape,ratio,stays', [('plain', 0.75, True), ('interleaved', 1.6, False)])
def test_a_fresh_call_prices_a_chosen_read_in_the_windows_measured_tokens(host_world, shape, ratio, stays):
    """A call's seed and physical cut judge whether a chosen read's exchange fits alone in the route's measured tokens,
    the window's own unit: below a density of one a range whose raw estimate exceeds the window but whose measured
    price fits stays (the capacity limit is named, the range not dropped); above one an image batch whose raw estimate
    fits but whose measured price does not leaves the seed whole and the call starts."""
    from ouroboros import context_compaction as cc
    from ouroboros.capability_evidence import MAIN_DENSITY_BASIS, record_token_density
    from ouroboros.context_budget import bound_host_row
    from ouroboros.realtime_setup import RealtimeSetupError, measure_session_wire, session_candidate
    from tests._context_source_fixtures import _tool
    host, factory, options = host_world.host, host_world.provider['session'], LiveOptions()
    host._session_opened = True
    call, result = _tool('r', invocation='read-range', text='Requested range. ' * 5200)
    call['tool_calls'][0]['function'] = {'name': 'read_file', 'arguments': json.dumps(
        {'path': 'evidence.txt', 'start_line': 1, 'max_chars': 92000})}
    rows = [bound_host_row('owner_words', 'Read this range.'), call, result]
    if shape == 'interleaved':  # the viewing call's image arrives before the results
        call['tool_calls'].append({'id': 'v', 'type': 'function', 'function': {'name': 'view_image',
                                                                              'arguments': '{"path": "x.png"}'}})
        rows[2:2] = [{'role': 'user', 'content': [{'type': 'text', 'text': '[image: x.png]'}, {
            'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,iVBORw0KGgo='},
            '_source_path': '/synthetic/x.png', '_caption': '[image: x.png]'}]}]
        rows.append({'role': 'tool', 'tool_call_id': 'v', 'content': 'Image attached.'})
    host.messages.extend([*rows, {'role': 'assistant', 'content': 'Continue the work.'}])

    def measured():
        return measure_session_wire(host, host.plan, host.messages, host.schemas, factory, options)[2]['fit'][
            'measurement']
    raw = measured()['raw_input_tokens']
    record_token_density(host.ctx.drive_root, host.plan.model, prompt_chars=4 * raw, prompt_tokens=round(raw * ratio),
                         route_fp=host.plan.route_fp, view_kind=host.plan.view_kind, basis=MAIN_DENSITY_BASIS,
                         tokenizer=host.plan.density_scope)
    body = cc._context_tokens_for_messages([result], 1.0) - cc._context_tokens_for_messages(
        [{**result, 'content': ''}], 1.0)
    # The usable input lies between the raw body and its measured price.
    window = round(body * (0.86 if ratio < 1 else 1.28)) + host.model.facts.working_reserve_tokens
    host.model = replace(host.model, facts=replace(host.model.facts, conversation_window_tokens=window))
    assert abs(measured()['measurement_density'] - ratio) < 0.01
    try:
        session_candidate(host, factory, options)
    except RealtimeSetupError as error:
        assert stays and error.code == 'context_capacity', error
    else:
        assert not stays, 'the measured window holds this range alone: it is not dropped'
    assert (result in host.messages) is stays


def test_speculative_capacity_failure_is_not_ready_and_retries_only_changed_view(host_world):
    from skills.live_conversation.driver import _Call
    from ouroboros.contracts.realtime import RealtimeSetupError
    host = host_world.host
    async def run():
        call = _Call(host)
        call.session = type('Serving', (), {'silent_context_updates': True, 'renewal_ready': True})()
        attempts = []
        async def fail(options):
            attempts.append(options)
            raise RealtimeSetupError('context_capacity', 'irreducible')
        host.prepare_session = fail
        call.request_renewal()
        call.tool_refit.set()
        call.input_open = True
        await asyncio.sleep(0)
        assert not call.preparation_ready()
        peers = asyncio.create_task(call.peers())  # its pass settles the failed fit before judging the boundary
        await asyncio.sleep(0)
        assert call.preparing is None and not call.tool_refit.is_set()
        call.input_open = False
        await asyncio.sleep(.02)
        assert not peers.done(), 'a cleared failed refit must not end the serving consumer'
        peers.cancel()
        await asyncio.gather(peers, return_exceptions=True)
        assert not call.renewing and call.session is not None
        call.request_renewal()
        assert len(attempts) == 1 and call.preparing is None
        host._context_changed()  # a row that only grew the history: nothing a successor could shed
        call.request_renewal()
        await asyncio.sleep(0)
        assert len(attempts) == 1
        host.messages.append({'role': 'assistant', 'content': 'A completed answer makes an older exchange cuttable.'})
        host._context_changed()
        call.request_renewal()
        await asyncio.sleep(0)
        assert len(attempts) == 2
        await call.check_preparation()
    asyncio.run(run())


@pytest.mark.parametrize('exposed,rung', [(True, 'bodies'), (False, 'unseen_bodies')])
def test_transcript_remedies_precede_memory_when_exposed_and_follow_it_when_unseen(host_world, exposed, rung):
    from ouroboros.realtime_setup import session_candidate
    from tests.test_context_source_view import _tool, _observation
    host = host_world.host
    host._session_opened = True
    host.model = replace(host.model, facts=replace(host.model.facts, conversation_window_tokens=40000))
    host.messages.extend(_tool('large', invocation='exact-large', text='body ' * 40000))
    before = copy.deepcopy(host.plan.projection('nano').memory_facts)
    if exposed:
        host.ctx._last_context_observation = _observation(host.messages)
    _, _, evidence = session_candidate(host, host_world.provider['session'], LiveOptions())
    assert rung in [r['rung'] for r in evidence['recovery']], evidence
    assert not any(r.get('role') == 'tool' for r in host.messages)
    if exposed:
        assert host.plan.projection('nano').memory_facts == before
        assert [r['rung'] for r in evidence['recovery']] == ['bodies']


@pytest.mark.parametrize('distinct', [True, False], ids=['distinct', 'twins'])
def test_exposure_records_only_delivered_rows_on_a_usable_adopted_connection(host_world, distinct):
    from types import SimpleNamespace
    from ouroboros.live_context_view import record_live_exposure
    from ouroboros.context_source_view import _exposed_units
    from ouroboros.context_compaction import context_units
    from ouroboros.realtime_setup import rows_for_engine
    from tests._context_source_fixtures import _tool
    host = host_world.host
    held = _tool('held', invocation='held-effect', text='First synthetic result.')
    queued = _tool('queued', invocation='queued-effect',
                   text='Second synthetic result.' if distinct else held[-1]['content'])
    host.messages.extend([*held, *queued])
    view = copy.copy(host)
    view._connection_owner = host
    view._context_session = SimpleNamespace(response_context_rows={'usable': rows_for_engine(held, vision=True)})
    host._connection_view = None
    record_live_exposure(view, 'usable')
    assert not getattr(host.ctx, '_last_context_observation', None), 'speculation is not exposure'
    host._connection_view = view
    record_live_exposure(view, 'usable')
    units = context_units(host.messages, scope='tool')
    held_unit, queued_unit = units
    observed = host.ctx._last_context_observation
    assert observed['exposure_basis'] == 'live_delivered_rows'
    # Live has multiplicity but no ordered/ID proof. One copy of indistinguishable exchanges proves neither.
    assert _exposed_units(host.messages, units, observed) == ({held_unit.unit_id} if distinct else set())
    view._context_session.response_context_rows['next'] = rows_for_engine([*held, *queued], vision=True)
    record_live_exposure(view, 'next')
    observed = host.ctx._last_context_observation
    assert _exposed_units(host.messages, units, observed) == {held_unit.unit_id, queued_unit.unit_id}
    view._context_session.response_context_rows['late'] = rows_for_engine(held, vision=True)
    host._connection_view = None
    record_live_exposure(view, 'late')
    assert host.ctx._last_context_observation is observed, 'a retired connection cannot replace the proof'


def test_seed_is_shared_when_individual_addresses_cannot_save_space(host_world, tmp_path):
    from ouroboros.context_renewal import _is_note
    from ouroboros.realtime_setup import session_candidate, measure_session_wire
    from tests.test_context_renewal import _noted
    from tests.test_context_attention_mind import _tool, _owner
    host = host_world.host
    note = next(row for row in _noted(tmp_path) if _is_note(row))
    end = [note, _owner('Newest turn.')]
    _, request, _, _ = measure_session_wire(host, host.plan, [*host.messages, *end], host.schemas,
                                           host_world.provider['session'], LiveOptions())
    host.model = replace(host.model, facts=replace(host.model.facts,
        conversation_window_tokens=request.prompt_tokens_estimate + 11000))
    host._session_opened = True
    for i in range(100):
        host.messages.extend(_tool(str(i), 'ok'))
    host.messages.extend(end)
    _, _, evidence = session_candidate(host, host_world.provider['session'], LiveOptions())
    assert 'seed' in [r['rung'] for r in evidence['recovery']], evidence
    assert note in host.messages and end[-1] in host.messages
    assert not any(row.get('role') == 'tool' for row in host.messages)


def test_passive_room_fact_is_sent_once_and_counts_its_own_bytes(host_world):
    from ouroboros.realtime_setup import session_candidate, measure_session_wire
    host = host_world.host
    host._session_opened = True
    before = sum(row.get('_host_context_kind') == 'ouroboros_context_facts' for row in host.messages)
    session, request, evidence = session_candidate(host, host_world.provider['session'], LiveOptions())
    assert sum(row.get('_host_context_kind') == 'ouroboros_context_facts' for row in host.messages) == before + 1
    assert 'Fresh view before this facts row:' in host.messages[-1]['content']
    assert 'Largest residents:' in host.messages[-1]['content']
    _, measured, _, _ = measure_session_wire(host, host.plan, host.messages, host.schemas,
        host_world.provider['session'], LiveOptions(), _room_fact=False)
    assert measured.prompt_tokens_estimate == request.prompt_tokens_estimate
    assert json.loads(session.selected.messages_json)[-1]['content'] == host.messages[-1]['content']
    assert not evidence['recovery']


def test_the_passive_room_fact_names_the_largest_unit_by_id(host_world):
    """The native driver's fresh room fact names the view's kinds and its largest single unit by id, the one clause the
    main facts row and the size terminal say (Astra rev1 C1, 27.11: it had named the kind alone, so the unit a native
    mind could fold by id went unnamed)."""
    from ouroboros import context_compaction as cc
    from ouroboros.realtime_setup import session_candidate
    from tests.test_context_attention_mind import _tool
    host = host_world.host
    host._session_opened = True
    host.messages.extend(_tool('large', 'exact evidence ' * 8000))
    session_candidate(host, host_world.provider['session'], LiveOptions())
    fact = host.messages[-1]['content']
    unit = next(u for u in cc.context_units(host.messages[:-1], scope='dialogue')
                if (host.messages[u.start].get('tool_calls') or [{}])[0].get('id') == 'large')
    assert 'Fresh view before this facts row:' in fact and 'Largest residents: ' in fact
    assert unit.unit_id in fact and 'tool calls and results ×' in fact, fact


def test_the_passive_room_fact_prices_the_schemas_in_its_routes_effort_shape(host_world, monkeypatch):
    """The native room fact sizes the tool schemas in the shape its own measurement priced: the plan's route and the
    host's effort (Astra rev3 C6, 27.11: the wrapper dropped the effort, so an OpenAI reasoning route's longer catalog
    read as the plain one and could rank below a smaller part)."""
    from ouroboros import context_view_facts
    from ouroboros.context_measurement import tool_schema_tokens
    from ouroboros.realtime_setup import measure_session_wire
    host = host_world.host
    host._session_opened = True
    host.plan, host.effort = replace(host.plan, provider='openai'), 'high'  # a route whose effort lengthens the catalog
    schemas = [{'type': 'function', 'function': {'name': f'tool_{i}', 'description': 'Read a fixture path.',
        'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path']}}} for i in range(60)]
    shape = tool_schema_tokens(schemas, provider='openai', reasoning_effort='high')
    assert shape > tool_schema_tokens(schemas, provider='openai')
    views, real = [], context_view_facts.largest_parts
    monkeypatch.setattr(context_view_facts, 'largest_parts', lambda view, **kw: views.append(view) or real(view, **kw))
    rows = []
    measure_session_wire(host, host.plan, host.messages, schemas, host_world.provider['session'], LiveOptions(),
                         canonical_rows=rows)
    density = views[0].accumulated_usage['_context_measurement_density']
    assert f"tool schemas ~{int(shape * density):,}" in rows[-1]['content'], rows[-1]['content']


def test_next_fresh_fit_retires_the_old_room_fact_before_memory(host_world):
    from ouroboros.context_budget import bound_host_row
    from ouroboros.realtime_setup import session_candidate
    host = host_world.host
    host._session_opened = True
    host.model = replace(host.model, facts=replace(host.model.facts, conversation_window_tokens=40000))
    old = bound_host_row('ouroboros_context_facts', 'Superseded exact room facts. ' * 10000)
    host.messages.append(old)
    _, _, evidence = session_candidate(host, host_world.provider['session'], LiveOptions())
    assert not evidence['recovery']  # a fresh prefix replaces the passive snapshot before pressure passes
    import re
    from tests._source_store_helpers import read_retained_source_bytes

    path = json.loads(re.search(r"read_file\(root='artifact_store', path=(.+)\)", host.messages[-1]['content'])[1])
    assert old in json.loads(read_retained_source_bytes(host.ctx.drive_root, host.ctx.task_id, path).decode("utf-8"))
    assert old not in host.messages
    assert sum(row.get('_host_context_kind') == 'ouroboros_context_facts' for row in host.messages) == 1


def test_passive_fact_needs_no_new_attribute_on_an_external_provider_session(host_world):
    from ouroboros.realtime_setup import session_candidate
    class SlottedSession:
        __slots__ = ('native',)
        def __init__(self, native):
            self.native = native
        def __getattr__(self, name):
            return getattr(self.native, name)
    def factory(*args, **kwargs):
        return SlottedSession(host_world.provider['session'](*args, **kwargs))
    host = host_world.host
    host._session_opened = True
    session, request, _ = session_candidate(host, factory, LiveOptions())
    assert json.loads(session.selected.messages_json)[-1]['content'] == host.messages[-1]['content']
    assert request.prompt_tokens_estimate > 0


@pytest.mark.parametrize('refused', [False, True])
def test_published_candidate_room_reader_always_resolves(host_world, refused):
    import re
    from ouroboros.evidence_packs import handle_bytes
    from ouroboros.observability import read_call_payload
    from ouroboros.realtime_setup import session_candidate
    from ouroboros.contracts.realtime import RealtimeSetupError
    host = host_world.host
    if refused:
        host.model = replace(host.model, facts=replace(host.model.facts, conversation_window_tokens=10001))
        with pytest.raises(RealtimeSetupError, match='context_capacity'):
            session_candidate(host, host_world.provider['session'], LiveOptions())
        event = host.trace['fit_refusal']
        _, wire, _ = read_call_payload(host.ctx.drive_root, task_id=host.ctx.task_id,
                                      call_id=event['manifest_ref']['call_id'])
    else:
        session, _, _ = session_candidate(host, host_world.provider['session'], LiveOptions())
        wire = session.wire
    text = json.dumps(wire)
    # Decode the actual content string, not JSON's quote escapes.
    def strings(value):
        if isinstance(value, str): yield value
        elif isinstance(value, dict):
            for item in value.values(): yield from strings(item)
        elif isinstance(value, list):
            for item in value: yield from strings(item)
    paths = [path for value in strings(wire) for path in re.findall(r"path=(\"[^\"]*room-[^\"]+\")", value)]
    if refused:
        from ouroboros.artifacts import task_artifact_dir_path
        assert not paths and not list(task_artifact_dir_path(host.ctx.drive_root, host.ctx.task_id).rglob('room-*.json'))
        return
    assert paths, text[:100]
    for path in paths:
        assert json.loads(handle_bytes(host.ctx.drive_root, host.ctx.task_id, json.loads(path)))


@pytest.mark.parametrize('all_loaded', [False, True])
def test_fresh_fit_restates_manifest_after_exact_old_row_cut(host_world, monkeypatch, all_loaded):
    from ouroboros.context_budget import bound_host_row
    from ouroboros.context_renewal import physical_window_cut
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.context_fit import estimate_context_prompt_tokens
    from ouroboros.realtime_setup import measure_session_wire
    host = host_world.host
    old = bound_host_row('tool_manifest', 'Old exact manifest. ' * 2000)
    rows = [*host.messages[:2], old, bound_host_row('owner_words', 'Latest question')]
    kept, receipt = physical_window_cut(rows, drive_root=host.ctx.drive_root, task_id=host.ctx.task_id,
        measure=estimate_context_prompt_tokens, usable=estimate_context_prompt_tokens(rows)-1000)
    assert receipt and old not in kept
    assert old in json.loads(read_actor_source_bytes(host.ctx.drive_root, host.ctx.task_id, receipt['source']))
    schemas = host.tools.schemas() if all_loaded else host.schemas
    captured = []
    measure_session_wire(host, host.plan, kept, schemas, host_world.provider['session'], LiveOptions(), canonical_rows=captured)
    notices = [row for row in captured if row.get('_host_context_kind')=='tool_manifest']
    assert bool(notices) is not all_loaded


def test_a_call_hands_old_review_rows_over_before_it_cuts_an_owner_turn(host_world, monkeypatch):
    """Astra RA2 (blocker): a call's recovery hands the whole-checkout review rows from before parts over to their
    parts at its host_copies rung, as the text loop does (``emergency_address_view(hand_over=...)``), so the saving
    the parts' display makes comes before any physical cut and an earlier delivered owner turn stays."""
    from ouroboros import review_history, review_history_view as view
    from ouroboros.context_budget import bound_host_row
    from ouroboros.realtime_setup import measure_session_wire, session_candidate
    from tests.test_review_index_row import _old_row, _parts, commit_history, full_copy

    host, session = host_world.host, host_world.provider['session']
    base = commit_history()  # long findings, each also the decision's remark: the display writes them once
    for row in base["decision_rows"]:
        if row["decision_kind"] == "review_part":
            row["reason"] = {**row["reason"], "findings": [{**row["reason"]["findings"][0], "reason": "LONG " * 1500}]}
            row["remark"] = row["reason"]["findings"]
    history = view.canonical_decision_projection({**base, "decision_rows": [
        {k: v for k, v in row.items() if k != "decision_ref"} for row in base["decision_rows"]]})
    monkeypatch.setattr(review_history, "review_dispute_history", lambda *a, **k: copy.deepcopy(history))
    old = full_copy(_old_row(history))  # the full shape C11's 18 rows carry
    earlier = bound_host_row('owner_words', 'Earlier owner direction. ' * 400)
    newest = bound_host_row('owner_words', 'Newest owner direction.')
    def rows(review):
        return [earlier, {'role': 'assistant', 'content': 'Heard.'}, *review, newest,
                {'role': 'assistant', 'content': 'Heard again.'}]
    def fit(review):
        _, request, _, _ = measure_session_wire(host, host.plan, [*host.messages, *rows(review)], host.schemas, session,
                                                LiveOptions())
        return request.prompt_tokens_estimate + request.working_reserve_tokens
    window = fit(_parts(history)) + 200
    assert fit([old]) > window  # the parts fit where the old row does not
    host.model = replace(host.model, facts=replace(host.model.facts, conversation_window_tokens=window))
    host._session_opened = True
    host.messages.extend(rows([old]))
    _, request, evidence = session_candidate(host, session, LiveOptions())
    assert request.prompt_tokens_estimate + request.working_reserve_tokens <= window, evidence
    assert earlier in host.messages and newest in host.messages and old not in host.messages, evidence['recovery']
    assert ("commit", "accounts") in [view._review_index_identity(r) for r in host.messages]
    assert 'physical_cut' not in [r['rung'] for r in evidence['recovery']]
