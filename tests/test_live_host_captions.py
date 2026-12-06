"""Call captions stay in their room; ordinary replies still reach transports."""
import asyncio

from tests._live_world import host_world as host_world


def test_live_caption_source_stays_in_room_while_ordinary_reply_mirrors(host_world, monkeypatch):
    from ouroboros.dialogue_store import iter_rows
    from ouroboros.event_bus import CHAT_OUTBOUND
    from skills.telegram.plugin import _target_chat
    from supervisor import message_bus

    host = host_world.host
    frames, mirrored = [], []
    bridge = message_bus.get_bridge()
    monkeypatch.setattr(bridge, '_broadcast_fn', frames.append)
    def outbound(topic, event):
        if topic == CHAT_OUTBOUND:
            assert _target_chat({'TELEGRAM_MIRROR_MODE': 'all', 'TELEGRAM_CHAT_ID': '12345'}, event) == 12345
            mirrored.append(event)
    monkeypatch.setattr(message_bus, 'publish_event', outbound)
    async def run():
        await host.caption('owner', 'Owner call words', 'owner-caption')
        await host.caption('owner', 'Participant call words', 'heard-caption', heard=True)
        await host.caption('ouroboros', 'A spoken answer', 'spoken-caption', completed=True)
    asyncio.run(run())
    assert mirrored == [], 'live_call caption escaped onto the external transport bus'
    assert len(frames) == 3 and all(row['source'] == 'live_call' for row in frames)
    assert [row['role'] for row in frames] == ['user', 'system', 'assistant']
    assert frames[-1]['spoken']['status'] == 'played' and frames[-1]['narration'] is True
    assert frames[1]['system_type'] == 'call_heard'
    saved = [entry.row for entry in iter_rows(host.ctx.drive_root, 'chat')
             if entry.row.get('source') == 'live_call']
    assert len(saved) == 3 and saved[-1]['spoken']['item_id'] == 'spoken-caption'
    # Same words, ordinary typed source: forwarding is still enabled.
    assert bridge.send_message(host.turn.spec.chat_id, 'A spoken answer',
        role='assistant', task_id=host.ctx.task_id, progress_meta={'source': 'chat'})[0]
    assert len(mirrored) == 1 and mirrored[0]['text'] == 'A spoken answer'
    assert mirrored[0]['source'] == 'chat' and mirrored[0]['is_progress'] is False


def test_mail_is_acked_by_its_own_checkpoint_and_close_still_saves_captions(host_world, monkeypatch):
    import queue
    import threading

    from ouroboros import live_context_view, working_checkpoint
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.owner_mailbox import mail_read_state, write_owner_message

    host = host_world.host
    root, task = host.ctx.drive_root, host.ctx.task_id
    mail_id, words = 'fixture-mail', 'New fictional owner words after the previous caption.'
    final = 'A separate final caption saved when the connection closes.'
    staged, incorporate = threading.Event(), threading.Event()
    take = live_context_view.take_room_mail

    def before_incorporation(owner, rows):
        assert owner.ctx._pending_content_acks and mail_id in owner.owner_seen
        staged.set()
        assert incorporate.wait(10)
        return take(owner, rows)

    monkeypatch.setattr(live_context_view, 'take_room_mail', before_incorporation)
    host.incoming = queue.Queue()
    assert write_owner_message(root, words, task, msg_id=mail_id)

    def snapshot():
        return working_checkpoint.read_working(root, task, 1)[1]

    async def consume(_session):
        await host.caption('ouroboros', 'Previous caption ready to save.', 'previous')
        host.checkpoint('ready')
        older_seq = snapshot()['working']['seq']
        host.response_started('receipt')
        mailbox = asyncio.create_task(host.mailbox())
        try:
            assert await asyncio.to_thread(staged.wait, 8)
            assert mail_read_state(root, task, mail_id) is False
            host.response_done('receipt', usage={}, raw_usage={}, status='completed')
            assert mail_read_state(root, task, mail_id) is False, 'the pre-mail snapshot cannot acknowledge this message'
            assert snapshot()['working']['seq'] == older_seq, 'seen ids cannot get ahead of the saved text'
        finally:
            incorporate.set()
            rows = await asyncio.wait_for(mailbox, timeout=8)
        assert any(words in str(row.get('content')) for row in rows)
        saved = snapshot()
        assert saved['working']['seq'] > older_seq and words in str(saved['messages'])
        assert mail_read_state(root, task, mail_id) is True
        await host.caption('ouroboros', final, 'ordinary-final', completed=True)
        assert final not in str(snapshot()['messages'])  # without another provider receipt, close saves this

    async def scenario():
        await host.session(consume, LiveOptions())
        assert final in str(snapshot()['messages']) and words in str(snapshot()['messages'])

    asyncio.run(scenario())
