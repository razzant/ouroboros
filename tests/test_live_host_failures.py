"""Call failures keep diagnostic evidence separate from the owner's sentence."""
import json

import pytest

from ouroboros.contracts.realtime import RealtimeSetupError
from tests._live_world import host_world as host_world


@pytest.mark.parametrize('unexpected', [False, True])
def test_call_failure_preserves_sanitized_origin_and_stack(host_world, monkeypatch, unexpected):
    from ouroboros import call_peers
    host = host_world.host
    endings = []
    monkeypatch.setattr(call_peers, 'get_hub', lambda _: host.hub)
    monkeypatch.setattr(call_peers, 'close_hub', lambda *a, **kw: endings.append((a, kw)))
    async def failing_tool(port):
        if unexpected:
            raise RuntimeError('language tool failed: password="test-credential"')
        raise RealtimeSetupError('fixture_refusal', 'The fixture refused this call.')
    monkeypatch.setitem(host.turn.feature, 'handler', failing_tool)
    sentence, metadata, trace = host.turn.run(host.ctx, host.messages, host.tools,
                                             task=host.task, initial_effort='')
    events = [json.loads(json.loads(line)['raw']) for line in host.wire_path.read_text(encoding="utf-8").splitlines()]
    ended = next(event for event in events if event.get('type') == 'call.ended')
    if unexpected:
        assert metadata['reason_code'] == 'call_failed'
        failure = ended['failure']
        assert trace['failure'] == metadata['failure'] == failure
        assert failure['class'] == 'RuntimeError'
        assert 'failing_tool' in failure['origin']
        assert any(frame['function'] == 'failing_tool' for frame in failure['stack'])
        assert 'language tool failed' in failure['message']
        assert 'test-credential' not in json.dumps(failure)
        assert 'RuntimeError' not in sentence + endings[0][1]['detail']
        assert 'test-credential' not in sentence + endings[0][1]['detail']
    else:
        assert metadata['reason_code'] == 'fixture_refusal'
        assert 'failure' not in ended and 'failure' not in trace
        assert endings[0][1]['detail'] == 'The fixture refused this call.'


def test_an_engine_that_closes_its_socket_hands_its_own_words_to_the_owner(host_world, monkeypatch):
    """Gemini closed the stand's call with 1011 'Your prepayment credits are depleted' (27.10); the owner
    saw only a bare code. The close code and the engine's sentence are the ending's words."""
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close
    from ouroboros import call_peers
    host = host_world.host
    endings = []
    monkeypatch.setattr(call_peers, 'get_hub', lambda _: host.hub)
    monkeypatch.setattr(call_peers, 'close_hub', lambda *a, **kw: endings.append((a, kw)))
    async def closing_engine(port):
        raise ConnectionClosedError(Close(1011, 'Your prepayment credits are depleted. Please go to AI Studio.'), None)
    monkeypatch.setitem(host.turn.feature, 'handler', closing_engine)
    sentence, metadata, trace = host.turn.run(host.ctx, host.messages, host.tools, task=host.task, initial_effort='')
    assert metadata['reason_code'] == 'provider_closed' and metadata['execution_status'] == 'infra_failed'
    assert endings[0][1]['detail'] == '1011 Your prepayment credits are depleted. Please go to AI Studio.'
    assert sentence == 'Call ended: 1011 Your prepayment credits are depleted. Please go to AI Studio. Its transcript is in this room.'
    notice = metadata['host_notice_row']
    assert notice == {'text': sentence, 'record': sentence, 'notice': {
        'code': 'call_ended_detail', 'template': 'Call ended: {detail}. Its transcript is in this room.',
        'values': {'detail': '1011 Your prepayment credits are depleted. Please go to AI Studio'},
    }}
    from ouroboros.task_finalization import prepare_terminal_send_event
    from supervisor.terminal_delivery import delivery_id_for

    frame = prepare_terminal_send_event(host.ctx.drive_root, host.task, sentence, metadata, {'text': sentence},
                                        presence=False, custody_audit={})
    assert frame['role'] == 'system' and frame['text'] == frame['terminal_record'] == sentence
    assert frame['delivery_id'] == delivery_id_for(host.task['id'], sentence)
    assert frame['progress_meta']['notice'] == notice['notice']
    assert 'failure' not in metadata and 'failure' not in trace


def test_a_call_nobody_joined_is_cancelled_as_one_notice(host_world, monkeypatch):
    """A call whose client never attached (27.10: an admission 500) ended `peers_left` as a failure and left a
    Failed card, an empty call card and a transcript notice; nobody joining is one short notice, not a failure."""
    from ouroboros import call_peers
    host = host_world.host
    endings = []
    monkeypatch.setattr(call_peers, 'get_hub', lambda _: host.hub)
    monkeypatch.setattr(call_peers, 'close_hub', lambda *a, **kw: endings.append((a, kw)))
    async def nobody(port):
        raise RealtimeSetupError.closed('not_connected', 'no one joined the call')
    monkeypatch.setitem(host.turn.feature, 'handler', nobody)
    sentence, metadata, trace = host.turn.run(host.ctx, host.messages, host.tools, task=host.task, initial_effort='')
    assert sentence == 'The call did not start: no one joined the call.'
    assert (metadata['reason_code'], metadata['execution_status']) == ('not_connected', 'cancelled')
    assert metadata['host_notice_row'] == {'text': sentence, 'record': sentence, 'notice': {
        'code': 'call_not_connected', 'parts': [
            {'template': 'The call did not start:', 'values': {}},
            {'template': 'no one joined the call.', 'values': {}},
        ],
    }}
    assert 'failure' not in metadata and endings[0][0][1] == 'not_connected'


@pytest.mark.parametrize('opened', [False, True])
@pytest.mark.parametrize('detail', ['', '  Literal {words}\nfrom the call.'])
@pytest.mark.parametrize('reason, status', [
    ('finished', 'ok'), ('cancelled', 'cancelled'), ('owner_stop', 'cancelled'),
    ('finalize_requested', 'cancelled'), ('not_connected', 'cancelled'),
])
def test_ordinary_call_ending_keeps_its_existing_words_and_status(opened, detail, reason, status):
    from ouroboros.realtime_setup import call_ending

    if reason == 'not_connected':
        code, template = 'call_not_connected', 'The call did not start: {detail}.'
        values = {'detail': detail.removesuffix('.')}
    elif reason == 'finished' and not opened:
        code, template, values = 'call_ended', 'Call ended before it started.', {}
    else:
        # A pre-open Stop historically uses the same words as a Stop after opening.
        code, template, values = 'call_ended', 'Call ended. Its transcript is in this room.', {}
    words, metadata = call_ending(reason, status, detail, opened=opened)
    assert words == template.format_map(values)
    assert metadata == {'terminal_origin': 'host_notice', 'execution_status': status, 'reason_code': reason,
                        'host_notice_row': {'text': words, 'record': words, 'notice': {
                            'code': code, 'template': template, 'values': values,
                        }}}


def test_a_braced_model_uses_the_original_terminal_key_and_stays_literal():
    from ouroboros.realtime_setup import call_ending

    detail = "'odd{model}' is not in this engine's catalog"
    refusal = RealtimeSetupError('model_unavailable', detail, model_id='odd{model}').notice
    words, metadata = call_ending('model_unavailable', 'infra_failed', detail, refusal=refusal)
    assert words == f'Call ended: {detail}. Its transcript is in this room.'
    assert metadata['host_notice_row']['notice']['parts'][1] == {
        'template': "{model} is not in this engine's catalog.", 'values': {'model': "'odd{model}'"}}


@pytest.mark.parametrize('template', ['Unlisted {name}', 'Different {name}.', None])
def test_call_ending_keeps_foreign_words_literal_without_a_matching_sentence(template):
    from ouroboros.realtime_setup import call_ending

    detail = 'Unlisted {sample}'
    refusal = {'code': 'provider_refused', 'template': template, 'values': {'name': '{sample}'}}
    words, metadata = call_ending('provider_refused', 'infra_failed', detail, refusal=refusal)
    assert words == 'Call ended: Unlisted {sample}. Its transcript is in this room.'
    assert metadata['host_notice_row']['notice'] == {
        'code': 'call_ended_detail', 'template': 'Call ended: {detail}. Its transcript is in this room.',
        'values': {'detail': detail}}
