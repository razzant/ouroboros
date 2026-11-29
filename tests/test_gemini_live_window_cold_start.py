"""The Gemini cold start: before any receipt a route's density is unknown and the host prices at 1.0, while 1.166-1.29
provider tokens per estimator unit were measured (27-28.11.2026). A start whose estimate at 1.29 passes the declared
118,000 window steps down at 1.0 to 91,472 units; one that cannot shed that far starts at 1.0 when its estimate at
1.29 is within the accepted 129,060 and is refused above it. Owner-depth starts (87,000; 90,868) start whole. Also
the receipts a cold start holds, the density it learns and the adapter's numbers."""
import math

import pytest

from ouroboros.context_budget import bound_host_row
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


@pytest.mark.parametrize('replies,engine_would_refuse', [(330, True), (150, False)])
def test_a_cold_start_is_never_admitted_above_the_declared_window_at_the_cold_density(host_world, packages, replies, engine_would_refuse):
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.realtime_setup import session_candidate
    host, provider = gemini_host(host_world)
    host.messages.extend(bound_host_row('owner_dialogue', f'Reply {i}: ' + 'Exact whole line, never rewritten. ' * 50)
                         for i in range(replies))
    host.messages.append(bound_host_row('owner_words', 'Newest question'))
    _, request, evidence = session_candidate(host, provider['session'], LiveOptions())
    facts, density = host.model.facts, 1.29  # the adapter's cold_token_density
    raw = request.prompt_tokens_bounded_estimate
    # GWREV1B Carbon F1 / Neon: a cut cold start must not begin above the eviction trigger (raw 99,801 x 1.29 did).
    assert raw * density <= facts.conversation_window_tokens, (raw, evidence['fit']['measurement']['raw_input_tokens'])
    assert request.prompt_tokens_estimate + request.working_reserve_tokens <= facts.conversation_window_tokens
    stepped = any(row.get('rung') == 'physical_cut' for row in evidence.get('recovery', ()))
    assert stepped is engine_would_refuse, evidence.get('recovery')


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
            host.ctx.drive_root, 'gemini-e01-scope', host.turn.model, estimate_tokens=96_550, view_kind=host.plan.view_kind)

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


@pytest.mark.parametrize('basis', ['assumed', 'fresh_route_usage'])
def test_a_refused_start_says_what_density_it_assumed(host_world, packages, monkeypatch, basis):
    """GWREV1 (G10 -> G11): a smaller room read as needing more, because before any receipt it is priced at the
    engine's highest measured density. The Details say so, with the estimate and its size at 1.0, and that the engine
    was not contacted; a measured density keeps the ordinary line."""
    from ouroboros import realtime_setup
    from ouroboros.contracts.realtime import RealtimeSetupError
    host, provider = gemini_host(host_world)
    if basis != 'assumed':
        monkeypatch.setattr(realtime_setup, '_session_density', lambda *a: (1.22, basis))
    options = padded(host, provider, 103_000 if basis == 'assumed' else 98_000)
    with pytest.raises(RealtimeSetupError):
        realtime_setup.session_candidate(host, provider['session'], options)
    measurement = host.trace['fit_refusal']['fit']['measurement']
    assert measurement['measurement_basis'] == ('cold_estimate' if basis == 'assumed' else basis)
    assert host.trace['fit_refusal'].get('assumed_density') == (1.29 if basis == 'assumed' else None)
    details = realtime_setup.session_refusal_notice(host)['notice']['details']
    raw = measurement['raw_input_tokens']
    assumed = (f"priced at 1.29 provider tokens per estimated token, the highest density measured on this engine, "
               f"because this route has no usage receipt yet: its estimate is {raw:,} tokens (characters / 4), above "
               "the 129,060 this engine was shown to accept at that density; the route learns its own density only "
               "from a call it answers. The engine was not contacted.")
    assert basis != 'assumed' or details.count(f'{raw:,}') == 1, details  # GWREV2 Opus N6: the estimate once
    assert (assumed in details) is (basis == 'assumed'), details
    assert ('measured whole' in details) is (basis != 'assumed'), details


def first_send(host, provider, size):
    """A true first send whose sealed estimate is exactly ``size``: the first send adopts its own plan and rows, so
    the size is calibrated against that adopted view and the start is fitted again (still unopened)."""
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.realtime_setup import session_candidate
    session_candidate(host, provider['session'], LiveOptions())
    return session_candidate(host, provider['session'], padded(host, provider, size))


@pytest.mark.parametrize('size', [87_000, 90_868, 91_472])
def test_an_owner_depth_first_send_is_admitted_whole_at_the_cold_estimate(host_world, packages, size):
    """The owner's band (about 87,000 units; G13/G14 90,868) and the boundary 91,472 (x 1.29 = 117,999 inside the
    118,000 window) start whole at 1.0, no recovery (GWREV1 Opus M5: a rule against window - reserve refuses from
    83,720)."""
    host, provider = gemini_host(host_world)
    _, request, evidence = first_send(host, provider, size)
    measurement = evidence['fit']['measurement']
    raw = measurement['raw_input_tokens']
    assert raw == measurement['estimated_input_tokens'] == request.prompt_tokens_estimate
    assert raw == size if size == 91_472 else abs(raw - size) <= 2, raw  # the boundary exactly, the band to a unit
    assert measurement['measurement_basis'] == 'cold_estimate' and 'assumed_density' not in evidence
    assert not evidence.get('recovery'), evidence.get('recovery')


def test_one_unit_past_the_boundary_is_priced_at_the_cold_density_and_lands_inside_the_window(host_world, packages):
    """91,473 x 1.29 = 118,001 passes the declared window: priced at 1.29 first, then stepped down to a start whose
    size at 1.29 is inside the window (Neon M2: without a cold density it would start whole at 1.0)."""
    host, provider = gemini_host(host_world)
    _, request, evidence = first_send(host, provider, 91_473)
    recovery = evidence.get('recovery') or []
    assert recovery and recovery[0]['before_tokens'] == math.ceil(91_473 * 1.29), recovery
    assert recovery[0].get('before_assumed_density') == 1.29, recovery  # GWREV2 Opus N4: which pricing 'before' is
    assert request.prompt_tokens_bounded_estimate * 1.29 <= host.model.facts.conversation_window_tokens



def test_a_start_priced_at_the_cold_density_writes_a_valid_usage_row(host_world, packages):
    """GWREV1B Carbon F1: the request a cold-priced candidate carries, and the request of the start the cold rule
    cut and admitted, settle as valid usage rows (the ledger accepts only its own measurement bases)."""
    from dataclasses import asdict
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.realtime_setup import measure_session_wire, session_candidate
    from ouroboros.usage_ledger import _validate_candidate_facts
    host, provider = gemini_host(host_world)
    session, priced, evidence, _ = measure_session_wire(host, host.plan, host.messages, host.schemas, provider['session'],
                                                        padded(host, provider, 105_000), _room_fact=False)
    assert evidence['fit']['measurement']['estimated_input_tokens'] == math.ceil(105_000 * 1.29)
    host.messages.extend(bound_host_row('owner_dialogue', f'Reply {i}: ' + 'Exact whole line, never rewritten. ' * 50)
                         for i in range(330))
    _, admitted, evidence = session_candidate(host, provider['session'], LiveOptions())
    assert evidence.get('recovery')
    for request in (priced, admitted):
        _validate_candidate_facts({'candidate_measurement_kind': request.candidate_measurement_kind,
            'candidate_raw_sha256': request.candidate_raw_sha256, 'candidate_raw_size_bytes': request.candidate_raw_size_bytes,
            'candidate_context_sha256': request.candidate_context_sha256,
            'candidate_context_size_bytes': request.candidate_context_size_bytes,
            'physical_context': asdict(request.physical_context)}, 1)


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
    trigger and sliding target on the wire, the declared window, reserve and accepted input of both selections, the
    cold density and the engine's documented input."""
    from ouroboros.realtime_setup import loaded_provider
    provider = loaded_provider('gemini_live:gemini')
    module = __import__(provider['session'].__module__, fromlist=['_'])
    assert (module.COMPRESSION_TRIGGER_TOKENS, module.COMPRESSION_TARGET_TOKENS) == (128_000, 118_000)
    for model in provider['catalog'].models:
        facts = model.facts
        assert (facts.conversation_window_tokens, facts.working_reserve_tokens, facts.accepted_input_tokens,
                facts.basis, facts.acceptance_can_raise) == (118_000, 10_000, 129_060, 'provider', False), model.id
    session = module.GeminiSession
    assert (session.cold_token_density, session.engine_input_tokens) == (1.29, 131_072)


@pytest.mark.parametrize('floor', [91_550, 95_000, 100_046, 100_047, 104_000])
def test_a_floor_the_engine_was_shown_to_accept_starts_cold_at_one(host_world, packages, floor):
    """GWREV2 Opus N3: a start that cannot be shed (its call instructions: no rung can cut them) at about 91.5k units
    was refused cold on every press, so its route never got the receipt that would make it warm. Nothing left to shed,
    the cold rule's line is what the engine was shown to accept (129,060): 100,046 x 1.29 = 129,060 starts at 1.0
    (its first receipt refits it); 100,047 and above are refused, saying the density they assumed."""
    from ouroboros import realtime_setup
    from ouroboros.contracts.realtime import RealtimeSetupError
    host, provider = gemini_host(host_world)
    realtime_setup.session_candidate(host, provider['session'], padded(host, provider, 99_000))  # sheds what it can
    options = padded(host, provider, floor)
    if floor * 1.29 <= host.model.facts.accepted_input_tokens:
        _, request, evidence = realtime_setup.session_candidate(host, provider['session'], options)
        measurement = evidence['fit']['measurement']
        assert measurement['measurement_basis'] == 'cold_estimate' and 'assumed_density' not in evidence
        assert measurement['raw_input_tokens'] == measurement['estimated_input_tokens'] == request.prompt_tokens_estimate
        raw = measurement['raw_input_tokens']
        # Whole at its floor: the boundary exactly; elsewhere the step toward the line may first fold the one small
        # form this fixture's memory still has (24 units at 91,550) before nothing is left to shed.
        assert raw == floor if floor == 100_046 else 0 <= floor - raw <= 32, (raw, evidence.get('recovery'))
    else:
        with pytest.raises(RealtimeSetupError):
            realtime_setup.session_candidate(host, provider['session'], options)
        assert host.trace['fit_refusal'].get('assumed_density') == 1.29
        assert 'priced at 1.29' in realtime_setup.session_refusal_notice(host)['notice']['details']


def _memory_shaped_start(tmp_path, monkeypatch, host_world, size, density=None):
    """A new install's real call start (its memory can fold) with the call instructions padded to ``size`` units,
    through the adapter's own session candidate; returns the evidence and what the floor rung was asked."""
    from dataclasses import replace
    from ouroboros import context_fit, realtime_setup
    from tests.test_live_call_start_fit import _adapter_start
    asked, real_view, real_candidate = [], context_fit._view_projections, realtime_setup.session_candidate

    def view(*args, **kwargs):
        asked.append((kwargs.get('saving'), kwargs.get('slack'), kwargs.get('ratio')))
        return real_view(*args, **kwargs)

    def candidate(host, factory, options, **kwargs):
        real_candidate(host, factory, options, **kwargs)  # the first send's own view, then the padded start
        for _ in range(12):
            delta = size - realtime_setup.measure_session_wire(host, host.plan, host.messages, host.schemas, factory,
                options, _room_fact=False)[2]['fit']['measurement']['raw_input_tokens']
            if not delta:
                break
            text = options.instructions or ''
            options = replace(options, instructions=text + ' x' * (delta * 2) if delta > 0 else text[:delta * 4])
        if density:
            monkeypatch.setattr(realtime_setup, '_session_density', lambda *a: (density, 'fresh_route_usage'))
        asked.clear()
        return real_candidate(host, factory, options, **kwargs)
    monkeypatch.setattr(context_fit, '_view_projections', view)
    monkeypatch.setattr(realtime_setup, 'session_candidate', candidate)
    (_session, _request, evidence), attempts = _adapter_start(tmp_path, monkeypatch, host_world, 'gemini_live',
                                                              'gemini-3.8-live')
    assert not attempts
    return evidence, [row for row in asked if row[0]]


@pytest.mark.parametrize('size', [91_473, 95_000])
def test_a_memory_shaped_cold_start_steps_down_only_to_the_rules_own_line(tmp_path, monkeypatch, host_world, size):
    """GWREV2 Opus N1: one unit over the cold line, a start whose memory can fold was asked to fold 19,187 units (22,715
    at 95,000): the excess priced at 1.29 against window - reserve plus the slack priced at 1.29, landing about 10k under
    the line. Refused only by the assumed density, it steps down to floor(118,000 / 1.29) = 91,472 at 1.0, no slack."""
    evidence, asked = _memory_shaped_start(tmp_path, monkeypatch, host_world, size)
    raw = evidence['fit']['measurement']['raw_input_tokens']
    assert evidence['fit']['measurement']['measurement_basis'] == 'cold_estimate' and 'assumed_density' not in evidence
    # The memory walk folds whole forms: asked 3,528 at 95,000 it folds about 6.1k (lands 88,855), not the 22,715 it
    # was asked before (81,020).
    assert 91_472 - 3_000 <= raw <= 91_472, (raw, asked, evidence.get('recovery'))
    assert asked and all(slack == 0 and ratio == 1.0 for _saving, slack, ratio in asked), asked


def test_a_measured_refusal_keeps_its_slack(tmp_path, monkeypatch, host_world):
    """The owner's rule (L33): after a refusal at a measured density the floor is asked for the excess plus the slack
    (one eighth of the window, 14,750), both at that density; the assumed-density step-down above does not move it."""
    evidence, asked = _memory_shaped_start(tmp_path, monkeypatch, host_world, 95_000, density=1.17)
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
