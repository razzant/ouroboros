"""Late native caption corrections and later playback proof reach durable history as later versions: the words
written stay at their address, each version is a row of its own naming the first (``version_of``), and my
context and the call's bubble hold the latest words once."""
import asyncio
from dataclasses import replace

import pytest

from ouroboros import call_protocol as cp
from skills.live_conversation.driver import _Call
from tests.test_gemini_live_boundaries import deny_network as deny_network, gemini as gemini, make_session, receive
from tests.test_gemini_live_captions import THINKING, GREETING, replay_greeting, finals
from tests._live_world import host_world as host_world


def answer_ended(call, item, receipt):
    """What ``provider()`` keeps when an answer's last ``response_done`` (no ``continues``) comes: the answer that said
    ``item`` and how it ended. Words count as played whole only after it (``confirmed_by``)."""
    call.item_answer[item] = receipt['response_id']
    call.ended_answers[receipt['response_id']] = receipt['status']


def page_played(call, item, ms):
    """The owner page's report that ``ms`` of ``item`` played, as ``peers()`` keeps it: that page's own progress
    (``played_by``) and the most any peer reported (``played``). Every ms of the item's PCM from one client is the proof;
    ``played`` alone only schedules the call (``heard``)."""
    call.played_by.setdefault(item, {})[(cp.PEER_OWNER, 'owner-page')] = ms
    call.played[item] = max(call.played.get(item, 0), ms)


@pytest.mark.parametrize('already_persisted', [False, True])
def test_thinking_caption_tail_reaches_durable_history(host_world, gemini, monkeypatch, already_persisted):
    """Port of Astra R4-1, with identity, no-op replay and distinct-item guards. A tail after its words were written
    is their later version; one before keeps a single row. Words count as played whole only on a client's proof: the
    owner page's report of all the audio, once the answer's terminal receipt says it completed."""
    from ouroboros import chat_chain, dialogue_store as ds
    from supervisor import message_bus
    host = host_world.host
    peer_captions, projections = [], []
    original_send = host.hub.send_caption
    def send_caption(*args, **kwargs):
        peer_captions.append((args, kwargs))
        return original_send(*args, **kwargs)
    monkeypatch.setattr(host.hub, 'send_caption', send_caption)
    monkeypatch.setattr(message_bus.get_bridge(), '_broadcast_fn', projections.append)
    def saved(item):
        return [entry for entry in ds.iter_rows(host.ctx.drive_root, 'chat')
                if entry.row.get('spoken', {}).get('item_id') == item]
    async def run():
        session, wire = make_session(gemini, model=THINKING)
        call = _Call(host)
        writer = asyncio.create_task(call.save_rows())
        try:
            await session.open()
            await session.receive()
            events = await replay_greeting(session, wire)
            original, = finals(events)
            item = original['item_id']
            receipt, = (event.data for event in events if event.kind == 'response_done' and not event.data['continues'])
            call.audio_ms[item] = 1000
            answer_ended(call, item, receipt)  # the IDLE turn ended its answer; its playback is the page's own report
            if already_persisted:
                page_played(call, item, 1000)
            before = len(host.messages)
            await call.caption(original)
            await asyncio.wait_for(call.rows.join(), 10)
            first = saved(item)
            message = host.messages[before] if already_persisted else None
            if already_persisted:
                assert first[0].row['text'] == GREETING, 'IDLE must finalize before any tail arrives'
                # A re-fit replaces the system view, preserving this transcript row.
                host.messages[:] = host.plan.reproject_transcript(host.messages, host.plan.initial_mode)
            tokens, version = host._history_estimate(), host._history_version
            revised, = finals(await receive(session, wire, {'serverContent': {'outputTranscription': {
                'text': ' До связи.', 'finished': True, 'startOffset': '8s', 'endOffset': '9s'}}}))
            assert revised['item_id'] == item and revised['replace'] is True
            assert revised['text'] == GREETING + ' До связи.'
            await call.caption(revised)
            if not already_persisted:
                page_played(call, item, 1000)
                await call.finish_spoken(item, completed=True)
            await asyncio.wait_for(call.rows.join(), 10)
            *kept, row = saved(item)
            assert len(host.messages[before:]) == 1
            assert peer_captions[-1][0][1] == revised['text']
            assert peer_captions[-1][1]['replace'] is True
            assert (row.row['text'], host.messages[before]['content']) == (revised['text'], revised['text'])
            assert host._history_version == version + 1 and host._history_estimate() > tokens
            if already_persisted:
                assert host.messages[before] is message
                assert kept == first and ds.row_at(host.ctx.drive_root, 'chat', first[0].seq).row == first[0].row
                assert row.seq > first[0].seq and row.row['spoken'] == first[0].row['spoken']
                assert row.row['version_of'] == {
                    'address': chat_chain.format_address(chat_chain.row_address(first[0].row)), 'version': 2}
                assert projections[-1]['version_of'] == row.row['version_of']
            else:
                assert kept == [] and 'version_of' not in row.row
            assert projections[-1]['content'] == revised['text']
            assert projections[-1]['spoken'] == row.row['spoken']
            snapshot = (ds.room(host.ctx.drive_root, host.turn.spec.chat_id),
                        host._history_version, len(projections))
            with monkeypatch.context() as guarded:
                def no_store(*args, **kwargs):
                    raise AssertionError('an identical replay must not touch the store')
                guarded.setattr(ds, 'transaction', no_store)
                await call.caption(revised)
                await asyncio.wait_for(call.rows.join(), 10)
                assert not writer.done(), 'replay attempted storage'
            assert (ds.room(host.ctx.drive_root, host.turn.spec.chat_id),
                    host._history_version, len(projections)) == snapshot
            assert saved(item) == [*kept, row]
            await call.caption({**original, 'item_id': 'next-item', 'text': 'A separate response.'})
            call.audio_ms['next-item'] = 500
            answer_ended(call, 'next-item', {**receipt, 'response_id': 'next-answer'})
            page_played(call, 'next-item', 500)
            await call.finish_spoken('next-item', completed=True)
            await asyncio.wait_for(call.rows.join(), 10)
            assert (len(saved(item)), len(saved('next-item'))) == (1 + already_persisted, 1)
            assert saved('next-item')[0].seq != row.seq
            assert [m['content'] for m in host.messages[before:]] == [revised['text'], 'A separate response.']
        finally:
            writer.cancel()
            await asyncio.gather(writer, return_exceptions=True)
            await session.close()
    asyncio.run(run())


@pytest.mark.parametrize('status', ['played', 'interrupted', 'generated'])
def test_replacement_preserves_playback_and_default_replays_do_not_write(host_world, monkeypatch, status):
    from ouroboros import chat_chain, dialogue_store as ds
    host = host_world.host
    async def run():
        await host.caption('ouroboros', 'First words.', 'item', played_ms=123,
                           completed=status == 'played', interrupted=status == 'interrupted')
        first = list(ds.iter_rows(host.ctx.drive_root, 'chat'))[-1]
        message = host.messages[-1]
        prefix = message['content'].removesuffix('First words.')
        with monkeypatch.context() as guarded:
            guarded.setattr(ds, 'transaction', lambda *a, **kw: pytest.fail('default replay touched store'))
            await host.caption('ouroboros', 'First words.', 'item')
            await host.caption('ouroboros', 'Changed without replacement intent.', 'item')
        await host.caption('ouroboros', 'Full corrected words.', 'item', replace=True, played_ms=9999,
                           completed=status != 'played', interrupted=status != 'interrupted')
        version = list(ds.iter_rows(host.ctx.drive_root, 'chat'))[-1]
        assert ds.row_at(host.ctx.drive_root, 'chat', first.seq).row == first.row  # written words stay written
        assert version.seq > first.seq and version.row['text'] == 'Full corrected words.'
        assert version.row['spoken'] == first.row['spoken'] and version.row['spoken']['status'] == status
        assert version.row['version_of'] == {
            'address': chat_chain.format_address(chat_chain.row_address(first.row)), 'version': 2}
        assert message is host.messages[-1] and message['content'] == prefix + 'Full corrected words.'
        with monkeypatch.context() as guarded:  # the same correction again, or other words without its intent
            guarded.setattr(ds, 'transaction', lambda *a, **kw: pytest.fail('a repeated correction touched store'))
            await host.caption('ouroboros', 'Full corrected words.', 'item', replace=True, completed=True)
            await host.caption('ouroboros', 'Other words.', 'item', completed=True)
    asyncio.run(run())


def test_later_whole_playback_of_written_words_is_their_version_once(host_world, monkeypatch):
    """Words written before their playback was proven gain that proof as one later version with the same words, and
    my context stops calling them unconfirmed; the same proof again, or any after an interruption, writes nothing."""
    from ouroboros import chat_chain, dialogue_store as ds
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    host = host_world.host
    async def run():
        await host.caption('ouroboros', 'Unconfirmed words.', 'item', played_ms=400)
        first = list(ds.iter_rows(host.ctx.drive_root, 'chat'))[-1]
        message = host.messages[-1]
        assert first.row['spoken']['status'] == 'generated' and message['content'] != 'Unconfirmed words.'
        await host.caption('ouroboros', 'Unconfirmed words.', 'item', played_ms=1000, completed=True)
        proven = list(ds.iter_rows(host.ctx.drive_root, 'chat'))[-1]
        assert proven.seq > first.seq and ds.row_at(host.ctx.drive_root, 'chat', first.seq).row == first.row
        assert proven.row['text'] == first.row['text']
        assert proven.row['spoken'] == {**first.row['spoken'], 'played_ms': 1000, 'status': 'played'}
        assert proven.row['version_of'] == {
            'address': chat_chain.format_address(chat_chain.row_address(first.row)), 'version': 2}
        assert message is host.messages[-1] and message['content'] == 'Unconfirmed words.'
        assert message[HOST_CONTEXT_KIND_KEY] == 'owner_dialogue'
        await host.caption('ouroboros', 'Cut words.', 'cut', played_ms=200, interrupted=True)
        with monkeypatch.context() as guarded:
            guarded.setattr(ds, 'transaction', lambda *a, **kw: pytest.fail('a proof already written touched store'))
            await host.caption('ouroboros', 'Unconfirmed words.', 'item', played_ms=1000, completed=True)
            await host.caption('ouroboros', 'Cut words.', 'cut', played_ms=900, completed=True)
    asyncio.run(run())


def meeting_call(host):
    host.turn.spec = replace(host.turn.spec, presence_binding_id='meeting-binding')
    host.task['metadata']['presence'] = {'binding_id': 'meeting-binding', 'transport_skill': 'test-peer',
        'event': {'source_event_id': 'meeting-1', 'provider': 'test-meeting', 'account_id': 'account-1',
                  'conversation_id': 'room-1', 'thread_id': '', 'conversation_key': 'test-meeting:account-1:room-1',
                  'actor': {'display_name': 'Participant', 'platform_actor_id': 'participant-1'}}}


def same_but(row, *keys):
    return {key: value for key, value in row.items() if key not in ('ts', 'text', 'client_message_id', *keys)}


def test_presence_spoken_replacement_keeps_transport_provenance(host_world):
    from ouroboros import chat_chain, dialogue_store as ds
    host = host_world.host
    meeting_call(host)
    async def run():
        await host.caption('ouroboros', 'First words.', 'item', completed=True)
        first = list(ds.iter_rows(host.ctx.drive_root, 'chat'))[-1]
        await host.caption('ouroboros', 'Corrected words.', 'item', replace=True)
        version = list(ds.iter_rows(host.ctx.drive_root, 'chat'))[-1]
        assert ds.row_at(host.ctx.drive_root, 'chat', first.seq).row == first.row
        assert version.seq > first.seq and version.row['text'] == 'Corrected words.'
        assert version.row['client_message_id'] == first.row['client_message_id'] + ':v2'
        assert same_but(version.row, 'version_of') == same_but(first.row)  # its transport, receipt and provenance
        assert version.row['presence_provenance']['binding_id'] == 'meeting-binding'
        assert version.row['version_of'] == {
            'address': chat_chain.format_address(chat_chain.row_address(first.row)), 'version': 2}
        assert host.messages[-1]['content'] == 'Corrected words.'
    asyncio.run(run())


def test_presence_meeting_playback_after_its_words_delivers_their_version(host_world):
    """Words a meeting confirmed after they were written (the owner's page proved them first) stay ``authored`` at
    their address; the meeting's whole playback is their next version, ``delivered`` by it, said for every reader; the
    same proof again writes nothing; a later correction keeps that receipt."""
    from ouroboros import chat_chain, dialogue_store as ds
    from ouroboros.dialogue_provenance import memory_row_header, row_author
    from ouroboros.held_note_sources import said
    host = host_world.host
    meeting_call(host)
    def last():
        return list(ds.iter_rows(host.ctx.drive_root, 'chat'))[-1]
    async def run():
        await host.caption('ouroboros', 'Words.', 'item', completed=True, played_ms=990, played_by='owner')
        first = last()
        address = chat_chain.format_address(chat_chain.row_address(first.row))
        assert first.row['transport']['delivery'] == {'state': 'authored'} and not said(first.row, row_author(first.row))
        await host.caption('ouroboros', 'Words.', 'item', completed=True, played_ms=1000, played_by='meeting',
                           played_peer='peer-a')
        proven = last()
        assert proven.row['transport']['delivery'] == {
            'state': 'delivered', 'evidence': 'meeting_playback', 'played_ms': 1000, 'peer_id': 'peer-a'}
        assert proven.row['client_message_id'] == first.row['client_message_id'] + ':v2'
        assert proven.row['version_of'] == {'address': address, 'version': 2} and proven.row['text'] == 'Words.'
        assert said(proven.row, row_author(proven.row))
        header = memory_row_header(chat_chain.row_address(proven.row), proven.row, author=row_author(proven.row))
        assert header.endswith(f'; later version of {address}]')
        await host.caption('ouroboros', 'Words.', 'item', completed=True, played_ms=1000, played_by='meeting',
                           played_peer='peer-a')
        assert last() == proven
        await host.caption('ouroboros', 'Corrected words.', 'item', replace=True)
        corrected = last()
        assert corrected.row['transport']['delivery'] == proven.row['transport']['delivery']
        assert corrected.row['version_of'] == {'address': address, 'version': 3}
        assert [ds.row_at(host.ctx.drive_root, 'chat', entry.seq).row for entry in (first, proven)] == [
            first.row, proven.row]
        assert host.messages[-1]['content'] == 'Corrected words.'
    asyncio.run(run())


@pytest.mark.parametrize('participant', [False, True], ids=['owner', 'meeting-participant'])
def test_later_input_transcription_retains_its_provenance_without_new_authority(host_world, monkeypatch, participant):
    from ouroboros import chat_chain, dialogue_store as ds, loop
    from ouroboros.dialogue_provenance import row_author
    from ouroboros.owner_relay import source_words
    from ouroboros.owner_words import owner_row

    host, redirections = host_world.host, []
    if participant:
        meeting_call(host)
    record_owner_directive = loop._record_owner_directive

    def observed_record(ctx, **words):
        """Note each call, then let the real recorder keep the owner row: the host's corpus is the product's."""
        redirections.append(words)
        record_owner_directive(ctx, **words)

    monkeypatch.setattr(loop, '_record_owner_directive', observed_record)

    async def run():
        await host.caption('owner', 'Original words.', 'input', heard=participant, speaker_label='Participant One')
        first = list(ds.iter_rows(host.ctx.drive_root, 'chat'))[-1]
        address = chat_chain.format_address(chat_chain.row_address(first.row))
        await host.caption('owner', 'Revised recognition.', 'input', replace=True, speaker_label='Different, late label')
        later = list(ds.iter_rows(host.ctx.drive_root, 'chat'))[-1]
        assert later.seq > first.seq and later.row['version_of'] == {'address': address, 'version': 2}
        assert chat_chain.resolve_row(host.ctx.drive_root, address)[0]['text'] == first.row['text'] == 'Original words.'
        assert later.row['text'] == 'Revised recognition.' and later.dispatch == 'none'
        assert not owner_row(later.row, host.ctx.drive_root)
        if participant:
            assert not redirections and later.row['transport']['actor'] == first.row['transport']['actor']
            assert 'not owner instruction' in host.messages[-1]['content']
        else:
            assert len(redirections) == 1 and redirections[0]['content'] == 'Original words.'
            assert source_words(later.row) is None and row_author(later.row)['kind'] == 'host'
            assert host.messages[-2]['content'] == 'Original words.'
            assert 'not a new owner message' in host.messages[-1]['content']
            # The first words stay the one directive; the later recognition is noted on it, not recorded anew.
            directive, = host.ctx._owner_directives
            assert directive['source'] == 'live_call' and directive['content'] == 'Original words.'
            revision = directive['recognition_revision']
            assert (revision['source'], revision['msg_id'], revision['content']) == (
                'call_transcript_revision', 'input', 'Revised recognition.')
            assert revision['author'] == 'later recognition of the same live_call item, not a new owner message'

    asyncio.run(run())


def test_revised_spoken_caption_keeps_its_live_identity_on_history_replay(host_world, monkeypatch):
    """A page read before a correction and the corrected live frame name one spoken reply alike.

    The correction is a row of its own: the page keeps the first at its address and adds the version, which names
    that address (``version_of``) and carries the caption identity the web keys on (``spoken.call_id`` /
    ``spoken.item_id``, ``captionRevisionKey``), so both join one bubble. Both sides come from the real writer
    (``ConversationHost.caption``) and the real history door, never from a fixture's own fields.
    """
    import json
    from types import SimpleNamespace

    from ouroboros import dialogue_store as ds
    from ouroboros.gateway import history
    from supervisor import message_bus
    host = host_world.host
    frames = []
    monkeypatch.setattr(message_bus.get_bridge(), '_broadcast_fn', frames.append)
    def page():
        request = SimpleNamespace(query_params={'chat_id': str(host.turn.spec.chat_id)},
                                  app=SimpleNamespace(state=SimpleNamespace()))
        response = asyncio.run(history.make_chat_history_endpoint(host.ctx.drive_root)(request))
        assert response.status_code == 200, response.body
        return [row for row in json.loads(response.body)['messages'] if row.get('source') == 'live_call']
    asyncio.run(host.caption('ouroboros', 'Встречаемся в десять.', 'item-1', played_ms=800, completed=True))
    before, = page()
    asyncio.run(host.caption('ouroboros', 'Встречаемся в пятницу в десять.', 'item-1', replace=True))
    live, (kept, after) = frames[-1], page()
    stored = list(ds.iter_rows(host.ctx.drive_root, 'chat'))[-1].row
    assert (before['text'], live['content'], after['text']) == (
        'Встречаемся в десять.', 'Встречаемся в пятницу в десять.', 'Встречаемся в пятницу в десять.')
    assert kept == before  # the first words keep their row and address
    assert before['row_address'] != live['row_address'] == after['row_address']
    assert after['version_of'] == live['version_of'] == stored['version_of'] == {
        'address': before['row_address'], 'version': 2}
    assert after['spoken'] == live['spoken'] == stored['spoken'] == before['spoken']
    identity = (host.turn.spec.call_id, 'item-1')
    assert (before['spoken']['call_id'], before['spoken']['item_id']) == identity
    assert (live['spoken']['call_id'], live['spoken']['item_id']) == identity
