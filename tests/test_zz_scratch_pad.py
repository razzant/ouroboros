from tests._live_world import host_world as host_world
from tests.test_live_conversation import packages as packages
from tests.test_gemini_live_cold_start import gemini_host, padded

def test_dbg(host_world, packages):
    from ouroboros import realtime_setup
    from ouroboros.contracts.live_conversation import LiveOptions
    host, provider = gemini_host(host_world)
    print('ROLES', [(m.get('role'), len(str(m.get('content')))) for m in host.messages][:6])
    o = padded(host, provider, 101_000)
    try:
        _, request, ev = realtime_setup.session_candidate(host, provider['session'], o)
    except Exception as e:
        print('REFUSED', e, host.trace['fit_refusal']['fit']['measurement']['measurement_basis'], host.trace['fit_refusal']['fit']['measurement']['raw_input_tokens']); return
    m = ev['fit']['measurement']
    print('ADMITTED', m['raw_input_tokens'], m['measurement_basis'], m['estimated_input_tokens'], ev.get('recovery'), host.plan.initial_mode)
    print('ROLES2', [(m.get('role'), len(str(m.get('content')))) for m in host.messages][:6])
