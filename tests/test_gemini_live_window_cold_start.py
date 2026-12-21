"""A Gemini route's first (cold) start and what its receipts do. Before a comparable usable receipt the host does not
know this engine's tokens per estimated token, so a first start is admitted like on any other engine: by the ordinary
estimate at density 1.0 against the declared window (owner 29.11.2026: no pre-emptive cold pricing). Three separate
effects of a receipt are tested: it becomes held input when it is one plausible prompt (up to the engine's documented
input, with or without a modality split); it calibrates the route's density only from an explicit text split paired
with the start's estimate; and it asks for a fresh fit only when held input plus growth and reserve crosses the
window. The adapter's numbers are pinned."""
import math

import pytest

from ouroboros.contracts.live_conversation import LiveOptions
from tests._live_world import host_world as host_world
from tests.test_live_conversation import packages as packages


def gemini_host(host_world):
    from ouroboros.realtime_setup import loaded_provider
    host = host_world.host
    provider = loaded_provider('gemini_live:gemini')
    host.model = provider['catalog'].models[0]
    host.turn.native_model = host.model.id
    assert not host._session_opened  # a true first send: the start's own fit, notices and refusal words
    return host, provider


def test_a_real_first_receipt_between_the_window_and_the_accepted_input_asks_for_a_quiet_fresh_fit(host_world, packages,
                                                                                                   monkeypatch):
    """e01 (27.11.2026): admitted cold at 96,550 estimator units, the engine reported 118,821 prompt tokens. That is
    one prompt (under the documented input) and must become held input and teach the route's density from its real
    text split (about 1.22), so the host asks for a fresh fit at it; acceptance stays unrecorded above the window, and
    a thinking selection's aggregated record (about 320,000) teaches neither (review seats astra and neon M4b)."""
    from dataclasses import replace
    from types import SimpleNamespace
    from ouroboros import capability_evidence as ce, live_context_view
    host, _ = gemini_host(host_world)
    monkeypatch.setattr(ce, 'canonical_evidence_root', lambda: host.ctx.drive_root)
    host.plan = replace(host.plan, route_fp='gemini-e01-scope', window_witness_bound=True)
    host._connection_accounting = True
    host._selected_raw_estimate = host._density_input = 96_550
    host._held_input = host._growth = 0
    host._physical_context = SimpleNamespace(measurement_density=1.0, response_reserve_tokens=10_000)
    host._history_at_receipt = host._history_estimate()

    def learned():
        from ouroboros.context_window import resolve_window
        return resolve_window(host.plan, 10_000, root=host.ctx.drive_root).accepted, ce.resolve_main_token_density(
            host.ctx.drive_root, 'gemini-e01-scope', host.turn.model, estimate_tokens=96_550, view_kind=host.plan.view_kind,
            tokenizer=host.plan.density_scope)

    assert not host.renewal_due() and learned()[1][1] == 'cold_estimate'

    def receipt(text, audio):
        live_context_view.record_response_context(host, f'r{text}', {'text_input_tokens': text, 'audio_input_tokens': audio},
            {'promptTokenCount': text + audio, 'promptTokensDetails': [
                {'modality': 'TEXT', 'tokenCount': text}, {'modality': 'AUDIO', 'tokenCount': audio}]}, 'completed')

    receipt(118_821 - 479, 479)
    observations, (density, basis) = learned()
    assert host._held_input == 118_821 and host.renewal_due() and not observations
    assert basis == 'fresh_route_usage' and 1.2 < density < 1.25, (density, basis)
    host._held_input, host._density_input = 0, 96_550  # the aggregate gets the same chance to teach
    receipt(320_899, 0)
    assert host._held_input == 0 and learned() == (observations, (density, basis))
    receipt(106_500, 500)  # inside the window, acceptance is evidence
    assert learned()[0] == 107_000


def test_a_fresh_fit_at_the_admission_edge_keeps_its_reserve_and_is_not_renewed_again_until_it_grows(host_world, packages):
    """A fit at exactly window - reserve (108,000 of 118,000) has its whole working reserve: renewing it gains nothing,
    so it is not due until something grows (review seat astra: four successive fits at 108,000, each due at once)."""
    from types import SimpleNamespace
    host, _ = gemini_host(host_world)
    host._physical_context = SimpleNamespace(measurement_density=1.0)
    host._selected_raw_estimate, host._held_input, host._growth = 108_000, 0, 0
    host._history_at_receipt = host._history_estimate()
    assert not host.renewal_due()
    host._growth = 1
    assert host.renewal_due()


@pytest.mark.parametrize('prompt,held', [(129_500, True), (131_073, False), (320_899, False)])
def test_a_single_pass_prompt_up_to_the_documented_input_is_held(host_world, packages, monkeypatch, prompt, held):
    """GWREV1 Neon DIAG_129500: a genuine prompt above the accepted 129,060 but within the engine's documented input
    (131,072, carried by the adapter) is held and asks for a fresh fit; beyond it, or an aggregate, teaches nothing.
    Acceptance evidence is still recorded only inside the window."""
    from types import SimpleNamespace
    from ouroboros import live_context_view, realtime_setup
    from ouroboros.contracts.live_conversation import LiveOptions
    host, provider = gemini_host(host_world)
    realtime_setup.session_candidate(host, provider['session'], LiveOptions())  # the host carries what the adapter states
    accepted = []
    monkeypatch.setattr(realtime_setup, 'observe_live_input', lambda *a: accepted.append(a))
    host._physical_context = SimpleNamespace(measurement_density=1.0)
    host._held_input = host._growth = 0
    live_context_view.record_response_context(host, 'heavy', {'text_input_tokens': prompt - 479, 'audio_input_tokens': 479},
                                              {'promptTokenCount': prompt}, 'completed')
    assert (host._held_input == prompt) is held and host.renewal_due() is held
    assert not accepted


def padded(host, provider, raw_target):
    """Options whose call instructions (no rung can cut them) bring the sealed estimate to exactly ``raw_target``."""
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.realtime_setup import measure_session_wire
    options = LiveOptions(instructions='Speak plainly.')
    for _ in range(12):
        evidence = measure_session_wire(host, host.plan, host.messages, host.schemas, provider['session'], options,
                                        _room_fact=False)[2]
        delta = raw_target - evidence['fit']['measurement']['raw_input_tokens']
        if not delta:
            return options
        text = options.instructions
        options = LiveOptions(instructions=text + ' x' * (delta * 2) if delta > 0 else text[:delta * 4])
    raise AssertionError(('estimate not reached', raw_target, delta))


def first_send(host, provider, size):
    """A true first send whose sealed estimate is exactly ``size``: the first send adopts its own plan and rows, so
    the size is calibrated against that adopted view and the start is fitted again (still unopened)."""
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.realtime_setup import session_candidate
    session_candidate(host, provider['session'], LiveOptions())
    return session_candidate(host, provider['session'], padded(host, provider, size))


@pytest.mark.parametrize('prompt,text,audio,held', [(107_753, 105_995, 222, 107_753), (320_899, 105_995, 222, 0)])
def test_held_input_is_the_engines_prompt_count_when_the_split_is_smaller(host_world, packages, monkeypatch,
                                                                          prompt, text, audio, held):
    """GWREV1B Carbon F3 / Opus F4: on every G13/G14 turn the modality split is 1,536-1,666 under promptTokenCount
    (G14's first receipt: 107,753 against 105,995 + 222), so the held input is the larger; density still learns from
    the text split; an aggregate above the plausibility ceiling still counts for nothing."""
    from types import SimpleNamespace
    from ouroboros import capability_evidence as ce, live_context_view
    host, _ = gemini_host(host_world)
    host._engine_input_tokens = 131_072
    learned = []
    monkeypatch.setattr(ce, 'record_token_density', lambda *a, **kw: learned.append(kw['prompt_tokens']))
    host._physical_context = SimpleNamespace(measurement_density=1.0)
    host._held_input = host._growth = 0
    host._selected_raw_estimate = host._density_input = 90_868
    live_context_view.record_response_context(host, 'g14', {'text_input_tokens': text, 'audio_input_tokens': audio},
        {'promptTokenCount': prompt, 'promptTokensDetails': [
            {'modality': 'TEXT', 'tokenCount': text}, {'modality': 'AUDIO', 'tokenCount': audio}]}, 'completed')
    assert host._held_input == held and learned == ([text] if held else [])


def test_the_adapter_states_its_window_and_wire_numbers(host_world, packages):
    """The keyless gate's pin of the Gemini numbers (27.11.2026 probes; documented input read 2026-10-21): eviction
    trigger and sliding target on the wire, the declared window, reserve and accepted input of both selections and the
    engine's documented input."""
    from ouroboros.realtime_setup import loaded_provider
    provider = loaded_provider('gemini_live:gemini')
    module = __import__(provider['session'].__module__, fromlist=['_'])
    assert (module.COMPRESSION_TRIGGER_TOKENS, module.COMPRESSION_TARGET_TOKENS) == (128_000, 118_000)
    for model in provider['catalog'].models:
        facts = model.facts
        assert (facts.conversation_window_tokens, facts.working_reserve_tokens, facts.accepted_input_tokens,
                facts.basis, facts.acceptance_can_raise) == (118_000, 10_000, 129_060, 'provider', False), model.id
    session = module.GeminiSession
    assert session.engine_input_tokens == 131_072 and not hasattr(session, 'cold_token_density')


def _memory_shaped_start(tmp_path, monkeypatch, host_world, size, density=None, offset=0):
    """A new install's real call start (its memory can fold) with the call instructions padded to ``size`` units,
    through the adapter's own session candidate; returns the evidence and what the floor rung was asked."""
    from dataclasses import replace
    from ouroboros import context_fit, realtime_setup
    from tests._live_call_start import adapter_start
    asked, real_view, real_candidate = [], context_fit._view_projections, realtime_setup.session_candidate

    def view(*args, **kwargs):
        asked.append((kwargs.get('saving'), kwargs.get('slack'), kwargs.get('ratio')))
        return real_view(*args, **kwargs)

    def candidate(host, factory, options, **kwargs):
        options = replace(options, instructions=(options.instructions or '') + 'y' * offset)
        real_candidate(host, factory, options, **kwargs)  # the first send's own view, then the padded start
        if density:  # calibrate against the wire the candidate will send: its density and its regenerated room fact
            monkeypatch.setattr(realtime_setup, '_session_density', lambda *a: (density, 'fresh_route_usage'))
        for _ in range(12):
            delta = size - realtime_setup.measure_session_wire(host, host.plan, host.messages, host.schemas, factory,
                options, _room_fact=True)[2]['fit']['measurement']['raw_input_tokens']
            if not delta:
                break
            text = options.instructions or ''
            options = replace(options, instructions=text + ' x' * (delta * 2) if delta > 0 else text[:delta * 4])
        asked.clear()
        return real_candidate(host, factory, options, **kwargs)
    monkeypatch.setattr(context_fit, '_view_projections', view)
    monkeypatch.setattr(realtime_setup, 'session_candidate', candidate)
    (_session, _request, evidence), attempts = adapter_start(tmp_path, monkeypatch, host_world, 'gemini_live',
                                                              'gemini-3.8-live')
    assert not attempts
    return evidence, [row for row in asked if row[0]]


@pytest.mark.parametrize('offset', [0, 1, 2, 3])
def test_a_measured_refusal_keeps_its_slack(tmp_path, monkeypatch, host_world, offset):
    """The owner's rule (L33): after a refusal at a measured density the floor is asked for the excess plus the slack
    (one eighth of the window, 14,750), both at that density."""
    evidence, asked = _memory_shaped_start(tmp_path, monkeypatch, host_world, 95_000, density=1.17, offset=offset)
    assert evidence['recovery'][0]['before_tokens'] == math.ceil(95_000 * 1.17), evidence['recovery']  # exactly 95,000
    saving, slack, ratio = asked[0]
    print('L33_ASKED', asked, evidence.get('recovery'), flush=True)
    assert ratio == 1.17 and abs(slack * 1.17 - 14_750) <= 1.17, asked
    assert abs(saving['nano'] - slack - (math.ceil(95_000 * 1.17) - 108_000) / 1.17) <= 2, asked


def test_the_documented_input_reaches_the_host_when_a_connection_publishes(host_world, packages):
    """GWREV2 Neon F1: every connection fits on its own view, so receipts during a call see the engine's documented
    input; but publishing the view left the host without it, and a receipt recorded on the host afterwards fell back to
    the accepted 129,060 and held nothing at 129,500."""
    import copy
    from types import SimpleNamespace
    from ouroboros import live_context_view
    from ouroboros.live_connections import publish
    from ouroboros.realtime_setup import session_candidate
    host, provider = gemini_host(host_world)
    assert host._engine_input_tokens is None  # declared before any adoption
    view = copy.copy(host)
    view.ctx = copy.copy(host.ctx)
    session_candidate(view, provider['session'], LiveOptions())
    publish(host, view)
    assert host._engine_input_tokens == 131_072
    host._physical_context, host._held_input, host._growth = SimpleNamespace(measurement_density=1.0), 0, 0
    live_context_view.record_response_context(host, 'late', {'text_input_tokens': 129_021, 'audio_input_tokens': 479},
                                              {'promptTokenCount': 129_500}, 'completed')
    assert host._held_input == 129_500



@pytest.mark.parametrize('size', [87_000, 95_000, 100_000, 107_900])
def test_a_first_start_within_the_window_starts_at_the_ordinary_estimate(host_world, packages, size):
    """Owner 29.11.2026 («Да, убрать защиту»): a route's first start is not priced at an assumed density. Installs of
    about 87,000 to 107,900 estimator units start on a true first send at cold_estimate, density 1.0, with no recovery
    rung: whole where the start room holds (87,000), and from about 93,250 after only the ordinary start-room fold
    that asks every route for an eighth of the window (here the fixture's whole foldable memory, about 960 units)."""
    host, provider = gemini_host(host_world)
    _, request, evidence = first_send(host, provider, size)
    measurement = evidence['fit']['measurement']
    raw = measurement['raw_input_tokens']
    assert measurement['measurement_basis'] == 'cold_estimate' and measurement['measurement_density'] == 1.0
    assert raw == measurement['estimated_input_tokens'] == request.prompt_tokens_estimate, raw
    assert not evidence.get('recovery'), evidence.get('recovery')
    assert abs(raw - size) <= 2 if size + 10_000 + 14_750 <= 118_000 else 0 <= size - raw <= 1_000, raw


@pytest.mark.parametrize('size', [95_000, 108_001, 112_000])
def test_a_first_start_meets_what_a_route_at_density_one_meets(host_world, packages, monkeypatch, size):
    """A first start meets exactly what a calibrated route at density 1.0 meets: the same start-room fold, the same
    ordinary ladder and landing over window - reserve, or the same refusal with the same words."""
    import copy
    from ouroboros import realtime_setup
    from ouroboros.contracts.realtime import RealtimeSetupError
    host, provider = gemini_host(host_world)
    realtime_setup.session_candidate(host, provider['session'], LiveOptions())
    options = padded(host, provider, size)

    def outcome(calibrated):
        view = copy.copy(host)
        view.ctx, view.trace = copy.copy(host.ctx), {}
        view.messages, view.schemas = copy.deepcopy(host.messages), copy.deepcopy(host.schemas)
        with monkeypatch.context() as patch:
            if calibrated:
                patch.setattr(realtime_setup, '_session_density', lambda *a: (1.0, 'fresh_route_usage'))
            try:
                _, _, evidence = realtime_setup.session_candidate(view, provider['session'], options)
            except RealtimeSetupError as exc:
                notice = realtime_setup.session_refusal_notice(view)
                return ('refused', exc.code, view.trace['fit_refusal']['fit']['measurement']['estimated_input_tokens'],
                        notice['text'], notice['notice']['details'])
        m = evidence['fit']['measurement']
        return ('admitted', m['raw_input_tokens'], m['estimated_input_tokens'],
                [(r['rung'], r['before_tokens'], r['after_tokens']) for r in evidence.get('recovery') or []])
    cold, warm = outcome(False), outcome(True)
    print('FIRST_START', size, cold[:3], cold[3] if cold[0] == 'admitted' else '', flush=True)
    assert cold == warm, (cold, warm)
    if cold[0] == 'admitted':
        assert cold[1] + 10_000 <= 118_000 and bool(cold[3]) is (size + 10_000 > 118_000), cold  # the ordinary ladder
    else:
        assert 'measured whole' in cold[4], cold


@pytest.mark.parametrize('prompt,held', [(129_500, 129_500), (131_073, 0)])
def test_a_native_prompt_total_without_a_modality_split_is_held(host_world, packages, monkeypatch, prompt, held):
    """GWREV3 Astra 3: the adapter accepts a native receipt that carries promptTokenCount without promptTokensDetails;
    a plausible total (within the engine's documented input) is held input and asks for a fresh fit, while the
    over-ceiling sibling counts for nothing and no density is learned without explicit text evidence."""
    import asyncio
    from ouroboros import capability_evidence as ce, live_context_view
    host, provider = gemini_host(host_world)
    session, request, _ = first_send(host, provider, 99_900)
    host._physical_context = request.physical_context
    host._history_at_receipt = host._history_estimate()
    host._session_opened = True
    learned = []
    monkeypatch.setattr(ce, 'record_token_density', lambda *a, **kw: learned.append(kw))
    events = asyncio.run(session.convert({'usageMetadata': {'promptTokenCount': prompt, 'responseTokenCount': 16},
                                          'serverContent': {'turnComplete': True}}))
    done = next(event.data for event in events if event.kind == 'response_done')
    live_context_view.record_response_context(host, done['response_id'], done['usage'], done['raw_usage'], done['status'])
    assert not any(value for key, value in done['usage'].items() if key.endswith('_input_tokens')), done['usage']
    assert host._held_input == held and host.renewal_due() is bool(held) and not learned, (host._held_input, learned)



def test_a_refusal_on_a_previously_answered_sparse_route_does_not_say_it_never_answered(host_world, packages, monkeypatch):
    """GWREV5 Astra 3.3: an answered 129,500-token prompt without a modality split is held and billed but teaches no
    density, so the route is still at the cold estimate. A later refusal's Details must say the host has no comparable
    measurement for a start of this size, never that the route has not answered a call."""
    import asyncio
    from ouroboros import capability_evidence as ce, live_usage, realtime_setup
    host, provider = gemini_host(host_world)
    host.turn.route = provider['route']
    host.turn.model = host.turn.route.model_prefix + host.model.id
    monkeypatch.setattr(ce, 'canonical_evidence_root', lambda: host.ctx.drive_root)
    billed = []
    monkeypatch.setattr(live_usage, 'reserve_live_response', lambda **kw: object())
    monkeypatch.setattr(live_usage, 'settle_live_response', lambda r, **kw: billed.append(kw['raw_usage']['promptTokenCount']))
    session, request, evidence = first_send(host, provider, 101_000)
    host._physical_context = request.physical_context
    host._history_at_receipt = host._history_estimate()
    host._session_opened = True
    for event in asyncio.run(session.convert({'usageMetadata': {'promptTokenCount': 129_500, 'responseTokenCount': 16},
                                              'serverContent': {'turnComplete': True}})):
        if event.kind == 'response_started':
            host.response_started(event.data['response_id'])
        if event.kind == 'response_done':
            data = event.data
            host.response_done(data['response_id'], usage=data['usage'], raw_usage=data['raw_usage'], status=data['status'])
    assert len(host.completed) == 1 and billed == [129_500] and host._held_input == 129_500
    raw = evidence['fit']['measurement']['raw_input_tokens']
    assert realtime_setup._session_density(host, host.plan, raw)[1] == 'cold_estimate'
    details = realtime_setup.ending_notice(host, 'input_refused', '1007 Request contains an invalid argument.')['notice']['details']
    assert 'has not answered' not in details and 'no comparable measurement' in details, details
