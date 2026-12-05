"""#3725: media source and a reported name accompany the same final caption.

All inputs are inert: fake host and provider ports, placeholder frames, neutral text. A recording takes a name
only when every possible frame supports it.
"""
import asyncio

import pytest

from ouroboros import call_protocol as cp
from ouroboros.contracts.live_conversation import LiveEvent
from tests._live_conversation_host import Host, started, until


OWNER = cp.PeerAudio('mic', cp.PEER_OWNER, b'\0\0')
MEETING = cp.PeerAudio('meeting', cp.PEER_MEETING, b'\0\0')
MIXED = cp.PeerAudio('mixed', cp.PEER_MEETING, b'\0\0')


def report(label, speaking=True):
    return cp.PeerControl('meeting', cp.PEER_MEETING, dict(type='participant', label=label, speaking=speaking))


def caption(item, text, *, final=True, **rest):
    return LiveEvent('caption', dict(speaker='owner', item_id=item, text=text, final=final, **rest))


def row(item, text, *, heard, label=''):
    result = dict(speaker='owner', item_id=item, text=text, heard=heard)
    if label:
        result['speaker_label'] = label
    return result


def exercise(monkeypatch, scenario):
    from skills.live_conversation import driver

    calls = []

    class Observed(driver._Call):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            calls.append(self)

    monkeypatch.setattr(driver, '_Call', Observed)

    async def run():
        host = Host()
        task, session = await started(host)
        try:
            session.emit('ready', input_rate=24000, output_rate=24000)
            await until(lambda: calls[0].connected.is_set())
            await scenario(host, session, calls[0])
        finally:
            host.hub.ended_by_owner = True
            await asyncio.wait_for(task, 2)

    asyncio.run(run())


async def media(host, *events):
    host.hub.events.extend(events)
    await until(lambda: not host.hub.events)


async def begin(session, call, item='', *, late_text=True, **at):
    number = call.words_begun + 1
    session.input_pending = late_text
    session.emit('input_started', **({'item_id': item} if item else {}), **at)
    await until(lambda: call.words_begun == number and call.inputs.recording is not None)


async def done(session, call, **at):
    session.emit('input_done', **at)
    await until(lambda: call.inputs.recording is None)


def here(call):
    """Where the audio sent on this connection ends: an engine reporting a bound there places it exactly."""
    return call.inputs.sent_ms


async def captions(host, session, *events):
    expected = len(host.captions) + sum(e.data['final'] and bool(e.data['text']) for e in events)
    session.events.put_nowait(list(events))
    await until(lambda: len(host.captions) == expected)


@pytest.mark.parametrize('opening,label', [(False, 'Alice'), (True, '')], ids=['her-frames-only', 'unreported-opening'])
def test_a_participants_name_stays_with_the_words_she_said(monkeypatch, opening, label):
    """The reports can stop before the VAD start: the delivered frame still belongs to this turn. Her report never
    reaches back over the unreported frame before it: a recording that holds that frame names nobody."""
    async def scenario(host, session, call):
        await media(host, MEETING)
        hers = here(call)
        await media(host, report('Alice'), MEETING, report('Alice', False))
        await begin(session, call, 'a', audio_ms=0 if opening else hers)  # the engine reports both bounds
        await done(session, call, audio_ms=here(call))
        await captions(host, session, caption('a', 'The first sentence.'))
        assert host.captions == [row('a', 'The first sentence.', heard=True, label=label)]

    exercise(monkeypatch, scenario)


def test_a_failed_recognition_closes_only_its_own_source(monkeypatch):
    async def scenario(host, session, call):
        await begin(session, call, 'a', audio_ms=0)
        await media(host, report('Alice'), MEETING)
        await done(session, call, audio_ms=here(call))
        session.events.put_nowait([caption('a', '')])
        await until(lambda: call.words_closed == 1)
        # The meeting peer still reports Alice speaking. A new recording cannot reuse that report.
        await begin(session, call, 'b', audio_ms=here(call))
        await media(host, MEETING)
        await done(session, call, audio_ms=here(call))
        await captions(host, session, caption('b', 'The next sentence.'))
        assert host.captions == [row('b', 'The next sentence.', heard=True)]

    exercise(monkeypatch, scenario)


@pytest.mark.parametrize('late_order', ['before_start', 'after_newer_final', 'after_batch_close'])
def test_a_late_owner_transcript_does_not_take_a_newer_meeting_source(monkeypatch, late_order):
    async def scenario(host, session, call):
        await begin(session, call, 'one', audio_ms=0, late_text=late_order != 'after_batch_close')
        await media(host, OWNER)
        await done(session, call, audio_ms=(older_end := here(call)))
        if late_order == 'after_batch_close':
            assert call.words_closed == 1
        # Older recognition is pending, but older recording has ended. New media goes to the next VAD start.
        await media(host, report('Alice'), MEETING)
        early, late = caption('one', 'The older sentence.'), caption('two', 'The newer sentence.')
        if late_order == 'before_start':
            await captions(host, session, early)
        await begin(session, call, 'two', audio_ms=older_end)  # the newer recording starts where the older ended
        await media(host, MEETING, report('Alice', False))
        await done(session, call, audio_ms=here(call))
        await captions(host, session, late)
        if late_order != 'before_start':
            await captions(host, session, early)
        expected = [row('one', 'The older sentence.', heard=False),
                    row('two', 'The newer sentence.', heard=True, label='Alice')]
        assert host.captions == (expected if late_order == 'before_start' else expected[::-1])

    exercise(monkeypatch, scenario)


def test_a_report_after_an_empty_recording_can_only_name_the_following_words(monkeypatch):
    async def scenario(host, session, call):
        await begin(session, call, 'a')
        await done(session, call)
        await media(host, report('Alice'), MEETING, report('Alice', False))
        await captions(host, session, caption('a', 'The previous sentence.'))
        await begin(session, call, 'b')
        await done(session, call)
        await captions(host, session, caption('b', 'The next sentence.'))
        assert host.captions == [row('a', 'The previous sentence.', heard=True),
                                 row('b', 'The next sentence.', heard=True, label='Alice')]

    exercise(monkeypatch, scenario)


def test_unnamed_boundaries_keep_partial_and_final_with_the_same_meeting_participant(monkeypatch):
    async def scenario(host, session, call):
        await begin(session, call, audio_ms=0)
        await media(host, report('Alice'), MEETING, report('Alice', False))
        await done(session, call, audio_ms=(first_end := here(call)))
        session.events.put_nowait([caption('a', 'The opening', final=False)])
        await until(lambda: call.input_open)
        assert host.captions == []
        await media(host, report('Boris'), MEETING)
        await begin(session, call, audio_ms=first_end)
        await media(host, MEETING, report('Boris', False))
        await done(session, call, audio_ms=here(call))
        await captions(host, session, caption('a', 'The opening sentence.'), caption('b', 'The closing sentence.'))
        assert host.captions == [row('a', 'The opening sentence.', heard=True, label='Alice'),
                                 row('b', 'The closing sentence.', heard=True, label='Boris')]

    exercise(monkeypatch, scenario)


def test_two_unnamed_recordings_leave_both_unmatched_captions_unlabelled(monkeypatch):
    async def scenario(host, session, call):
        await begin(session, call, audio_ms=0)
        await media(host, OWNER_20MS)
        await done(session, call, audio_ms=20)
        await begin(session, call, audio_ms=20)
        await media(host, report('Mira'), MEETING_20MS)
        await done(session, call, audio_ms=40)
        await captions(host, session, caption('second', 'Rain.'), caption('first', 'Sun.'))
        assert host.captions == [row('second', 'Rain.', heard=True), row('first', 'Sun.', heard=True)]
        assert call.words_closed == 2

    exercise(monkeypatch, scenario)


@pytest.mark.parametrize('frames', [
    pytest.param((MIXED,), id='mixed-frame'),
    pytest.param((MEETING, OWNER), id='two-input-roles'),
    pytest.param((MEETING, report('Alice', False), report('Boris'), MEETING), id='two-labels-one-peer'),
    pytest.param((MEETING, report('Alice', False), MEETING), id='report-ends-during-recording'),
    pytest.param((report('Alice', False), MEETING), id='no-speaker-reported'),
])
def test_ambiguous_recordings_are_saved_as_unlabelled_meeting_audio(monkeypatch, frames):
    async def scenario(host, session, call):
        await begin(session, call, 'a', audio_ms=0)
        await media(host, report('Alice'), *frames)
        await done(session, call, audio_ms=here(call))
        await captions(host, session, caption('a', 'The recorded sentence.'))
        assert host.captions == [row('a', 'The recorded sentence.', heard=True)]

    exercise(monkeypatch, scenario)


def test_legacy_caption_without_boundaries_consumes_only_its_pending_source(monkeypatch):
    """The first caption has only Alice's media to choose from. Its arrival is no positioned cut: later text can
    still include meeting audio until the engine places a new recording."""
    async def scenario(host, session, call):
        await media(host, report('Alice'), MEETING, report('Alice', False))
        await captions(host, session, caption('a', 'The meeting sentence.'))
        await media(host, OWNER)
        await captions(host, session, caption('b', 'The next sentence.'))
        await begin(session, call, 'c', audio_ms=here(call))
        await media(host, OWNER)
        await done(session, call, audio_ms=here(call))
        await captions(host, session, caption('c', 'An individual recording.'))
        assert host.captions == [row('a', 'The meeting sentence.', heard=True, label='Alice'),
                                 row('b', 'The next sentence.', heard=True),
                                 row('c', 'An individual recording.', heard=False)]

    exercise(monkeypatch, scenario)


@pytest.mark.parametrize('stale_resume', [False, True], ids=['fresh', 'resume-fell-back-to-fresh'])
def test_fresh_connection_saves_its_partial_caption_without_lending_its_label_forward(monkeypatch, stale_resume):
    """The lost connection never reported the recording's end, so its partial caption names nobody; the next
    connection's recording cannot borrow the report it carried."""
    async def scenario(host, first, call):
        from ouroboros.contracts.realtime import RealtimeSetupError

        await begin(first, call, 'a', audio_ms=0)
        await media(host, report('Alice'), MEETING)
        first.final_captions = lambda: [caption('a', 'The first part.', incomplete=True)]
        partial = row('a', '[Partial transcript] The first part.', heard=True)
        attempts = []
        open_session = host.session

        async def reopen(consume, options):
            attempts.append(options.resume_handle)
            if options.resume_handle:
                raise RealtimeSetupError('prepared_stale', 'fixture: history changed')
            assert host.captions == [partial]  # already available to the fresh fit
            assert call.inputs.recording is None and not call.inputs.sources
            return await open_session(consume, options)

        host.session = reopen
        if stale_resume:
            first.emit('resumable', handle='previous')
        first.emit('closed', reason='test connection lost', transport_loss=True, resumable=stale_resume)
        await until(lambda: len(host.sessions) == 2)
        assert attempts == (['previous', ''] if stale_resume else [''])
        second = host.sessions[1]
        second.emit('ready', input_rate=24000, output_rate=24000)
        await until(lambda: call.connected.is_set())
        await begin(second, call, 'b', audio_ms=0)
        await media(host, MEETING)
        await done(second, call, audio_ms=here(call))
        await captions(host, second, caption('b', 'The next sentence.'))
        assert host.captions == [partial, row('b', 'The next sentence.', heard=True)]

    exercise(monkeypatch, scenario)


@pytest.mark.parametrize('recording_finished', [True, False], ids=['awaiting-text', 'still-recording'])
def test_native_resume_keeps_source_but_carries_only_a_finished_recordings_label(monkeypatch, recording_finished):
    async def scenario(host, first, call):
        await begin(first, call, 'a', audio_ms=0)
        await media(host, report('Alice'), MEETING)
        if recording_finished:
            await done(first, call, audio_ms=here(call))
        first.emit('resumable', handle='resume-caption')
        first.emit('closed', reason='test connection lost', resumable=True)
        await until(lambda: len(host.sessions) == 2)
        assert host.options[1].resume_handle == 'resume-caption'
        second = host.sessions[1]
        second.input_pending = True
        second.emit('ready', input_rate=24000, output_rate=24000)
        await until(lambda: call.connected.is_set())
        await begin(second, call, 'b')
        await media(host, OWNER)
        await done(second, call)
        await captions(host, second, caption('b', 'The next sentence.'), caption('a', 'The delayed sentence.'))
        # Without a positioned cut, the newer words can include meeting frames already sent on the old clock.
        assert host.captions == [row('b', 'The next sentence.', heard=not recording_finished),
                                 row('a', 'The delayed sentence.', heard=True,
                                     label='Alice' if recording_finished else '')]

    exercise(monkeypatch, scenario)


OWNER_20MS = cp.PeerAudio('mic', cp.PEER_OWNER, b'\0\0' * 480)
MEETING_20MS = cp.PeerAudio('meeting', cp.PEER_MEETING, b'\0\0' * 480)


@pytest.mark.parametrize('end_ms,inherits', [(None, True), (20, True), (40, False)],
                         ids=['no-end-position', 'meeting-after-the-end', 'meeting-inside-the-recording'])
def test_a_late_stop_never_turns_a_participants_words_into_the_owners(monkeypatch, end_ms, inherits):
    """The engine reports its stop after the audio it cut. A participant who spoke and left before it arrived leaves
    only the owner's silent frames in the next recording; that recording keeps the meeting's provenance unless the
    engine's reported end shows the meeting audio inside the recording that ended. An end reported before her audio
    leaves the recording that ended with the owner's frames alone: those words stay the owner's."""
    async def scenario(host, session, call):
        await begin(session, call, 'a')
        await media(host, OWNER_20MS, MEETING_20MS)  # 0-20 ms the owner, 20-40 ms the participant
        session.emit('input_done', **({} if end_ms is None else {'audio_ms': end_ms}))
        await until(lambda: call.inputs.recording is None)
        await begin(session, call, 'b')
        await media(host, OWNER_20MS)  # the participant has left: only the owner's silent microphone
        await done(session, call)
        await captions(host, session, caption('a', 'The first sentence.'), caption('b', 'The next sentence.'))
        assert host.captions == [row('a', 'The first sentence.', heard=end_ms != 20),
                                 row('b', 'The next sentence.', heard=inherits)]

    exercise(monkeypatch, scenario)


def test_a_participants_audio_across_several_late_stops_keeps_every_recording_it_reached(monkeypatch):
    """The participant spoke from 20 to 80 ms and left before the engine's first stop arrived; every later stop it
    reports also lies inside her audio. Each recording placed before her audio ended keeps the meeting's provenance,
    though only the owner's silent frames were sent during it; the first recording past it is the owner's again, as is
    the first one, which the engine ended at 20 ms, where her audio began."""
    async def scenario(host, session, call):
        await begin(session, call, 'a')
        await media(host, OWNER_20MS, MEETING_20MS, MEETING_20MS, MEETING_20MS)  # 0-20 ms the owner, then her
        for item, end_ms in (('a', 20), ('b', 40), ('c', 60), ('d', 140)):
            if item != 'a':
                await begin(session, call, item)
                await media(host, OWNER_20MS)  # she has left: only the owner's silent microphone
            session.emit('input_done', audio_ms=end_ms)
            await until(lambda: call.inputs.recording is None)
        await begin(session, call, 'e')
        await media(host, OWNER_20MS)
        await done(session, call)
        await captions(host, session, *(caption(item, f'Sentence {item}.') for item in 'abcde'))
        assert host.captions == [row(item, f'Sentence {item}.', heard=item not in 'ae') for item in 'abcde']

    exercise(monkeypatch, scenario)


@pytest.mark.parametrize('bob_speaks,rate,label', [(False, 24000, 'Alice'), (True, 24000, ''), (False, 16000, 'Alice')],
                         ids=['report-overtakes-queued-audio', 'one-chunk-spans-the-change', 'engine-rate-changed'])
def test_queued_meeting_audio_keeps_the_report_it_arrived_under(bob_speaks, rate, label):
    """The real hub hands over queued reports before queued audio: Alice's buffered audio reaches the call after the
    platform already reports Bob. Her audio keeps her report, even resampled for a new engine rate; a chunk holding
    both speakers names neither."""
    from ouroboros import call_peers
    from skills.live_conversation.input_source import InputSources

    hub = call_peers.LiveCallHub(cp.CallSpec('labels', 1, 'fixture', 'voice'))
    hub.join(cp.PeerInfo('meeting', cp.PEER_MEETING, True, False), 24000)
    sequence = iter(range(1, 10))

    def say(samples):
        assert hub.receive_audio('meeting', cp.AudioFrame(
            cp.FRAME_AUDIO_IN, hub.epoch, next(sequence), 24000, 0, b'\x01\x00' * samples))

    def reported(name, speaking):
        hub.receive_control('meeting', {'type': 'participant', 'label': name, 'speaking': speaking})

    inputs = InputSources(hub)
    inputs.start(1, 0)  # the engine reports both bounds of the recording
    reported('Alice', True)
    say(240 if bob_speaks else 960)  # Alice's audio waits for the mixer's next tick
    if rate != 24000:
        hub.set_engine_rates(rate, rate)  # a renewed engine converts the queued audio to its own rate
    reported('Alice', False)
    reported('Bob', True)
    if bob_speaks:
        say(240)  # Bob's first audio completes the same 20 ms chunk
    events = []
    while (event := hub.next_event(.05)) is not None:
        events.append(event)
    assert [type(event).__name__ for event in events[:5]] == ['PeerJoined', *['PeerControl'] * 3, 'PeerAudio']
    for event in events:
        if isinstance(event, cp.PeerControl):
            inputs.report(event.peer_id, event.message)
        elif isinstance(event, cp.PeerAudio):
            inputs.audio(event, rate)
    inputs.end(inputs.sent_ms)
    assert inputs.caption_source(1, untracked=False, begun=1) == (True, label)


def test_a_rate_change_keeps_each_queued_sample_with_its_own_report():
    """Queued audio the hub resamples for a new engine rate still meets its own report, and later audio its own."""
    from ouroboros import call_peers

    hub = call_peers.LiveCallHub(cp.CallSpec('labels', 1, 'fixture', 'voice'))
    hub.join(cp.PeerInfo('meeting', cp.PEER_MEETING, True, False), 24000)
    sequence = iter(range(1, 10))

    def say(samples):
        assert hub.receive_audio('meeting', cp.AudioFrame(
            cp.FRAME_AUDIO_IN, hub.epoch, next(sequence), 24000, 0, b'\x01\x00' * samples))

    hub.receive_control('meeting', {'type': 'participant', 'label': 'Alice', 'speaking': True})
    say(960)  # 40 ms at 24 kHz, 640 samples once resampled to 16 kHz
    hub.set_engine_rates(16000, 16000)
    hub.receive_control('meeting', {'type': 'participant', 'label': 'Alice', 'speaking': False})
    hub.receive_control('meeting', {'type': 'participant', 'label': 'Bob', 'speaking': True})
    say(960)
    stamps = []
    while (event := hub.next_event(.05)) is not None:
        if isinstance(event, cp.PeerAudio):
            stamps.append(sorted(label for label, _number in event.speaking))
    assert stamps == [['Alice'], ['Alice'], ['Bob'], ['Bob']]


@pytest.mark.parametrize('start_ms,heard', [(20, False), (10, True)], ids=['start-after-it', 'start-inside-it'])
def test_meeting_audio_before_a_reported_start_stays_outside_the_owners_words(monkeypatch, start_ms, heard):
    """A participant's audio waited between recordings; the engine's reported start lies after it, so the owner's next
    words stay the owner's. A start reported inside that audio keeps the meeting's provenance."""
    async def scenario(host, session, call):
        await media(host, MEETING_20MS, OWNER_20MS)  # 0-20 ms a participant, 20-40 ms the owner's silent microphone
        await begin(session, call, 'a', audio_ms=start_ms)
        await media(host, OWNER_20MS)
        await done(session, call, audio_ms=60)
        await captions(host, session, caption('a', 'The owner sentence.'))
        assert host.captions == [row('a', 'The owner sentence.', heard=heard)]

    exercise(monkeypatch, scenario)


@pytest.mark.parametrize('stop_ms,label', [(20, 'Alice'), (30, '')],
                         ids=['stop-where-she-began', 'stop-inside-her-frame'])
def test_a_late_reported_end_gives_the_participants_name_to_the_recording_that_holds_her_words(monkeypatch, stop_ms,
                                                                                               label):
    """An unnamed participant speaks; Alice is reported and speaks before the engine's stop of that recording arrives.
    A stop where her audio began leaves the first recording unnamed and the next names her; a stop inside her first
    frame makes her report the first recording's too, so neither names her."""
    async def scenario(host, session, call):
        await begin(session, call, 'a', audio_ms=0)
        await media(host, MEETING_20MS, report('Alice'), MEETING_20MS)  # 0-20 ms unnamed, 20-40 ms Alice
        await done(session, call, audio_ms=stop_ms)
        await begin(session, call, 'b', audio_ms=stop_ms)
        await media(host, MEETING_20MS, report('Alice', False))
        await done(session, call, audio_ms=60)
        await captions(host, session, caption('a', 'The unnamed sentence.'), caption('b', 'Her sentence.'))
        assert host.captions == [row('a', 'The unnamed sentence.', heard=True),
                                 row('b', 'Her sentence.', heard=True, label=label)]

    exercise(monkeypatch, scenario)


def test_a_report_from_an_earlier_recording_is_no_unnamed_opening_for_another_name(monkeypatch):
    """Alice's report covered the previous recording and is still in force when the next one begins; it ends and Boris
    is reported. The recording holds her words before his, so it names neither."""
    async def scenario(host, session, call):
        await begin(session, call, 'a', audio_ms=0)
        await media(host, report('Alice'), MEETING)
        await done(session, call, audio_ms=(first_end := here(call)))
        await begin(session, call, 'b', audio_ms=first_end)
        await media(host, MEETING, report('Alice', False), MEETING, report('Boris'), MEETING, report('Boris', False))
        await done(session, call, audio_ms=here(call))
        await captions(host, session, caption('a', 'Her sentence.'), caption('b', 'Two voices.'))
        assert host.captions == [row('a', 'Her sentence.', heard=True, label='Alice'),
                                 row('b', 'Two voices.', heard=True)]

    exercise(monkeypatch, scenario)


def _meeting_hub():
    from ouroboros import call_peers

    hub = call_peers.LiveCallHub(cp.CallSpec('labels', 1, 'fixture', 'voice'))
    hub.join(cp.PeerInfo('meeting', cp.PEER_MEETING, True, False), 24000)
    sequence = iter(range(1, 100))

    def say(samples):
        assert hub.receive_audio('meeting', cp.AudioFrame(
            cp.FRAME_AUDIO_IN, hub.epoch, next(sequence), 24000, 0, b'\x01\x00' * samples))

    def reported(name, speaking):
        hub.receive_control('meeting', {'type': 'participant', 'label': name, 'speaking': speaking})

    return hub, say, reported


def test_a_rate_change_keeps_unnamed_queued_audio_apart_from_a_later_report():
    """Audio queued before Alice was reported and her audio after it are converted for a new engine rate run by run:
    her report never reaches the samples that arrived before it, which stay unnamed."""
    hub, say, reported = _meeting_hub()
    say(480)  # 20 ms nobody was reported for
    reported('Alice', True)
    say(480)
    hub.set_engine_rates(16000, 16000)
    stamps = []
    while (event := hub.next_event(.05)) is not None:
        if isinstance(event, cp.PeerAudio):
            stamps.append((sorted(label for label, _number in event.speaking), event.unnamed))
    assert stamps == [([], True), (['Alice'], False)]


def test_two_reports_of_one_name_in_a_chunk_name_her_once_and_neither_names_a_later_recording():
    """The platform reports Alice stopping and speaking again within one 20 ms chunk: that chunk names her, and both of
    its reports covered that recording, so the next recording holding her later audio names nobody."""
    from skills.live_conversation.input_source import InputSources

    hub, say, reported = _meeting_hub()
    inputs = InputSources(hub)

    def recording(number):
        inputs.start(number, inputs.sent_ms)  # the engine reports both bounds of the recording
        while (event := hub.next_event(.05)) is not None:
            if isinstance(event, cp.PeerControl):
                inputs.report(event.peer_id, event.message)
            elif isinstance(event, cp.PeerAudio):
                inputs.audio(event, 24000)
        inputs.end(inputs.sent_ms)
        return inputs.caption_source(number, untracked=False, begun=number)

    reported('Alice', True)
    say(160)
    reported('Alice', False)
    reported('Alice', True)
    say(160)
    assert recording(1) == (True, 'Alice')
    say(160)
    assert recording(2) == (True, '')


def test_evidence_lives_only_as_long_as_its_frames_and_recordings():
    """Hundreds of named recordings leave nothing growing behind: frames from the last boundary on, a verdict per
    uncaptioned recording, and one range of consecutive spent IDs. Older frames compact their IDs and drop their names.
    A recording over that aggregate names nobody, and no report it held names a later recording."""
    from types import SimpleNamespace
    from skills.live_conversation import input_source

    inputs = input_source.InputSources(SimpleNamespace(peers=lambda: ()))
    for number in range(1, 301):
        inputs.report('meeting', {'label': f'P{number}', 'speaking': True})
        inputs.start(number, inputs.sent_ms)
        inputs.audio(MEETING_20MS, 24000)
        inputs.end(inputs.sent_ms)
        inputs.report('meeting', {'label': f'P{number}', 'speaking': False})
        assert inputs.caption_source(number, untracked=False, begun=number) == (True, f'P{number}')
    assert len(inputs.segments) == 1 and not inputs.sources and not inputs.participants
    assert list(inputs.used.values()) == [[(1, 300)]]

    def stamped(label, number):
        return cp.PeerAudio('meeting', cp.PEER_MEETING, b'\0\0', frozenset({(label, number)}))

    def recording(number, *frames):
        inputs.start(number, inputs.sent_ms)
        for frame in frames:
            inputs.audio(frame, 24000)
        inputs.end(inputs.sent_ms)
        return inputs.caption_source(number, untracked=False, begun=number)

    changes = input_source.SEGMENT_LIMIT * 2
    inputs.start(301, inputs.sent_ms)
    for index in range(changes):  # a new report every frame, the highest numbers first
        inputs.audio(stamped(f'G{index}', changes - index), 24000)
    oldest = inputs.segments[0]
    assert len(inputs.segments) <= input_source.SEGMENT_LIMIT
    assert not oldest.reports and not oldest.names
    assert list(oldest.report_ranges.values()) == [[(input_source.SEGMENT_LIMIT, changes)]]
    inputs.end(inputs.sent_ms)
    assert inputs.caption_source(301, untracked=False, begun=301) == (True, '')
    assert recording(302, stamped('Older', changes)) == (True, ''), 'the aggregate forgot no report it held'
    assert recording(303, stamped('Newer', changes + 1)) == (True, 'Newer')


@pytest.mark.parametrize('stamped', [True, False], ids=['hub-reports', 'driver-reports'])
def test_independent_participants_keep_their_first_unused_report(stamped):
    from skills.live_conversation.input_source import InputSources

    inputs = InputSources(Host().hub)
    for peer, name in [('east', 'Mira'), ('west', 'Leo')]:
        inputs.report(peer, {'label': name, 'speaking': True})
    labels = []
    for item, (peer, name, number) in enumerate([('west', 'Leo', 2), ('east', 'Mira', 1), ('east', 'Mira', 1)], 1):
        inputs.start(item, inputs.sent_ms)
        reports = frozenset({(name, number)}) if stamped else None
        inputs.audio(cp.PeerAudio(peer, cp.PEER_MEETING, MEETING_20MS.pcm, reports), 24000)
        inputs.end(inputs.sent_ms)
        labels.append(inputs.caption_source(item, untracked=False, begun=item))
    assert labels == [(True, 'Leo'), (True, 'Mira'), (True, '')]


@pytest.mark.parametrize('start_ms,end_ms,label', [
    (0, 20, 'Alice'), (0, None, 'Alice'), (None, 20, 'Alice'), (None, None, 'Alice'), (0, 21.5, '')],
    ids=['both-reported', 'start-only', 'end-only', 'none-reported', 'end-past-the-audio-sent'])
def test_a_recording_with_only_one_possible_source_takes_its_name(start_ms, end_ms, label):
    """All audio from the beginning of this stream to the end event is Alice's. An explicit end beyond that
    stream is inconsistent with the available evidence."""
    from types import SimpleNamespace
    from skills.live_conversation.input_source import InputSources

    inputs = InputSources(SimpleNamespace(peers=lambda: ()))
    inputs.report('meeting', {'label': 'Alice', 'speaking': True})
    inputs.start(1, start_ms)
    inputs.audio(MEETING_20MS, 24000)
    inputs.end(end_ms)
    assert inputs.caption_source(1, untracked=False, begun=1) == (True, label)


def test_an_empty_window_preserves_provenance_and_leaves_the_report_available():
    from types import SimpleNamespace
    from skills.live_conversation.input_source import InputSources

    inputs = InputSources(SimpleNamespace(peers=lambda: ()))
    inputs.audio(cp.PeerAudio('meeting', cp.PEER_MEETING, MEETING_20MS.pcm, frozenset({('Alice', 1)})), 24000)
    inputs.joined(SimpleNamespace(mic=True))
    inputs.start(1, 10)
    inputs.end(10)
    empty = inputs.sources[1]
    assert empty.heard and not empty.bound and not empty.label and not inputs.used
    inputs.start(2, 10)
    inputs.end(20)
    assert inputs.caption_source(2, untracked=False, begun=2) == (True, 'Alice')
    assert inputs.caption_source(1, untracked=False, begun=2) == (True, '')


@pytest.mark.parametrize('first,second,heard', [(MEETING_20MS, OWNER_20MS, True),
                                                (OWNER_20MS, MEETING_20MS, True),
                                                (OWNER_20MS, OWNER_20MS, False)])
def test_native_resume_keeps_open_words_on_each_audio_clock(first, second, heard):
    from types import SimpleNamespace
    from skills.live_conversation.input_source import InputSources

    inputs = InputSources(SimpleNamespace(peers=lambda: ()))
    inputs.start(1, 0)
    inputs.audio(first, 24000)
    inputs.retire(resumed=True)
    assert inputs.recording_item == 1 and not inputs.sources
    inputs.audio(second, 24000)
    inputs.retire(resumed=True)
    inputs.start(2, 0)  # the replacement is the first positioned boundary on the third clock
    assert inputs.recording_item == 2 and inputs.sources[1].bound
    inputs.audio(OWNER_20MS, 24000)
    inputs.end(20)
    assert inputs.caption_source(2, untracked=False, begun=2) == (False, '')
    assert inputs.caption_source(1, untracked=False, begun=2) == (heard, '')


@pytest.mark.parametrize('chunks,label', [
    pytest.param(((('Alice',), True),), '', id='only-a-chunk-mixing-unnamed-and-her'),
    pytest.param(((('Alice',), True), (('Alice',), False)), '', id='mixed-opening-then-her-alone'),
    pytest.param(((('Alice',), False), (('Alice',), True)), '', id='unnamed-share-after-her-name'),
])
def test_a_chunk_with_an_unnamed_share_confirms_no_name_and_ends_one(chunks, label):
    """A chunk whose samples partly arrived under no report leaves the recording unnamed wherever it lies: her report
    never reaches back over it, nor does a name carry on over it."""
    from types import SimpleNamespace
    from skills.live_conversation.input_source import InputSources

    inputs = InputSources(SimpleNamespace(peers=lambda: ()))
    inputs.start(1, 0)
    for names, unnamed in chunks:
        inputs.audio(cp.PeerAudio('meeting', cp.PEER_MEETING, b'\0\0' * 480,
                                  frozenset((name, 1) for name in names), unnamed), 24000)
    inputs.end(inputs.sent_ms)
    assert inputs.caption_source(1, untracked=False, begun=1) == (True, label)


@pytest.mark.parametrize('rate,pure,blended', [(16000, 14, 1), (8000, 28, 2)], ids=['factor-1.5', 'factor-3'])
def test_both_conversions_keep_the_unnamed_share_of_a_sample_blending_two_runs(rate, pure, blended):
    """Every converted sample interpolating the last unnamed sample and Alice's first (two at a factor of 3) carries her
    report and the unnamed share, whether a frame's own conversion made it or a rate change converted the queue; taking
    them says so too."""
    from array import array
    from collections import deque
    from ouroboros.call_peers import LinearResampler, _Track

    alice = frozenset({('Alice', 1)})
    arriving = _Track(LinearResampler(rate, 24000))
    arriving.arrived(b'\x01\x00' * 10, frozenset())
    arriving.arrived(b'', frozenset({('Boris', 2)}))  # the interpolator still holds the unnamed sample
    arriving.arrived(b'\x01\x00' * 10, alice)
    queued = _Track(LinearResampler(rate, rate), array('h', [1] * 20),
                    deque([[10, frozenset(), True], [10, alice, False]]))
    queued.resample(rate, 24000)
    for track in (arriving, queued):
        expected = [[pure, frozenset(), True], [blended, alice, True], [pure, alice, False]]
        assert [list(run) for run in track.reported] == expected
        assert track.take(pure + blended) == (set(alice), True) and track.take(pure) == (set(alice), False)


def test_a_chunk_holding_unnamed_and_named_samples_keeps_the_unnamed_share():
    """One mixer chunk takes samples that arrived before Alice was reported and samples of hers: it carries her report
    and says some of its samples carried none."""
    hub, say, reported = _meeting_hub()
    say(160)
    reported('Alice', True)
    say(160)
    chunks = [(sorted(label for label, _number in event.speaking), event.unnamed)
              for event in iter(lambda: hub.next_event(.05), None) if isinstance(event, cp.PeerAudio)]
    assert chunks == [(['Alice'], True)]
