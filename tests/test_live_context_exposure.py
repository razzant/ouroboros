"""Snapshot exposure off the media loop; fitted pixels and canonical sources differ."""
import asyncio
import base64
import copy
import json
import threading
from types import SimpleNamespace

import pytest

from ouroboros.contracts.live_conversation import LiveOptions, Video
from tests._live_world import host_world as host_world


def test_exposure_hashing_is_off_loop_and_snapshot_owned(host_world, monkeypatch):
    from ouroboros.live_context_view import record_live_exposure, drain_exposure
    from ouroboros.context_compaction import exposed_context_units
    from tests.test_context_source_view import _tool
    host = host_world.host
    view = copy.copy(host)
    view._connection_owner = host
    host._connection_view = view
    held = _tool('held', invocation='held-effect')
    host.messages.extend(held)
    view._context_session = SimpleNamespace(response_context_rows={'answer': copy.deepcopy(host.messages)})
    seen = []
    def hashing(rows, sent):
        seen.append(threading.get_ident())
        return exposed_context_units(rows, sent)
    monkeypatch.setattr('ouroboros.context_compaction.exposed_context_units', hashing)
    async def run():
        loop_thread = threading.get_ident()
        record_live_exposure(view, 'answer')
        host.messages.append({'role':'user','content':'Arrived after receipt'})
        await drain_exposure(host)
        assert seen and all(thread != loop_thread for thread in seen)
        assert host.ctx._last_context_observation['messages'] == host.messages[:-1]
        assert host.ctx._last_context_observation['exposed_units']
    asyncio.run(run())


def test_restored_live_delivery_keeps_the_rows_exposed_after_connection_open(host_world):
    from ouroboros.context_compaction import context_units, unit_kind
    from ouroboros.live_context_view import drain_exposure, record_live_exposure
    from ouroboros.model_send_seal import persist_physical_candidate
    from ouroboros.owner_wait import continuation_state, restore_continuation_state
    from ouroboros.tools.compact_context import record_context_view
    from ouroboros.tools.tool_context import ToolContext
    from tests._context_source_fixtures import _tool

    host = host_world.host
    root, task_id = host.ctx.drive_root, host.ctx.task_id
    opened = persist_physical_candidate(root, task_id=task_id, attempt_id="opened-setup",
        candidate={"messages": host.messages}, candidate_facts={})
    # Setup records the inspected view and can carry physical custody, but the
    # ordinary response producer is what will prove a tool result delivered later.
    record_context_view(host.ctx, host.messages, host.schemas)
    host.ctx._last_context_observation["physical_source_ref"] = opened["manifest_ref"]
    view = copy.copy(host)
    view._connection_owner = host
    host._connection_view = view
    host.messages.extend(_tool("held", invocation="later-live-result"))
    view._context_session = SimpleNamespace(response_context_rows={"later": copy.deepcopy(host.messages)})

    async def delivered():
        record_live_exposure(view, "later")
        await drain_exposure(host)
    asyncio.run(delivered())

    observed = host.ctx._last_context_observation
    assert observed["exposure_basis"] == "live_delivered_rows"
    later = next(unit for unit in reversed(context_units(host.messages)) if unit_kind(host.messages, unit) == "tool")
    assert {"unit_id": later.unit_id, "raw_sha256": later.raw_sha256} in observed["exposed_units"]
    state = json.loads(json.dumps(continuation_state(host.ctx, host.messages, {}, {}, 3, host.schemas, set())))
    restored = ToolContext(repo_dir=host.ctx.repo_dir, drive_root=root, task_id=task_id,
                           current_chat_id=host.ctx.current_chat_id)
    restore_continuation_state(SimpleNamespace(_ctx=restored), state, [], {}, {}, set())
    restored_view = restored._last_context_observation
    assert restored_view["exposure_basis"] == "live_delivered_rows"
    assert restored_view["exposed_units"] == observed["exposed_units"]
    assert restored_view["physical_source_ref"] == opened["manifest_ref"]


@pytest.mark.parametrize('carried', [True, False])
def test_fresh_connection_marks_only_fitted_pixels_seen(host_world, carried):
    from skills.live_conversation.driver import _Call
    from hashlib import sha256
    from ouroboros.context_images import fresh_call_images
    host = host_world.host
    payload = b'exact frame'
    row = {'role':'user', '_call_frame_source':'owner', '_call_frame_digest':sha256(payload).hexdigest(), 'content':[
        {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(payload).decode()},
         '_capture_source':'attend:owner','_source_path':'/original.jpeg'}]}
    host.messages.append(row)
    if not carried:
        newer = copy.deepcopy(row)
        newer['_call_frame_digest'] = 'newer'
        host.messages.append(newer)
    host._fitted_frame_rows = fresh_call_images(host.messages)
    async def run():
        call = _Call(host)
        call.attention.frames['owner'] = Video(payload, 'image/jpeg', 'owner')
        async def complete(): return None
        async def wait(): await asyncio.Future()
        call.peers, call.provider, call.mailbox = complete, wait, wait
        call.finalize = complete
        await call.consume(SimpleNamespace(renewal_ready=True))
        sent = []
        async def send(frame): sent.append(frame)
        await call.attention.deliver(SimpleNamespace(send=send))
        assert bool(sent) is not carried
    asyncio.run(run())


def test_prepared_fit_keeps_canonical_pixels_when_next_image_arrives(host_world):
    from tests.test_context_image_floors import images
    from dataclasses import replace
    host = host_world.host
    host.plan = replace(host.plan, preferred_mode='nano')
    async def run():
        for row in images(4, source=''):
            await host.observe_context(row)
        source = copy.deepcopy(host.messages)
        lease = await host.prepare_session(LiveOptions())
        async def send(command):
            assert command.respond is False
        lease.session.send = send
        try:
            await host.observe_context(images(1, source='camera')[0])
            assert host.messages[:len(source)] == source
            async def consume(session):
                assert lease.caught_up
                assert host.fitted_frame_rows()[-1] == host.messages[-1]
            await lease.run(consume)
        finally:
            await lease.close()
    asyncio.run(run())


@pytest.mark.parametrize('fresh', [True, False])
def test_requested_look_offer_is_not_repeated_when_fresh_fit_holds_it(host_world, fresh):
    import json
    from skills.live_conversation.driver import _Call
    from ouroboros.contracts.live_conversation import ToolBatch
    host = host_world.host
    image = {'role':'user', '_call_frame_source':'owner', '_call_frame_digest':'digest', 'content':[
        {'type':'image_url','image_url':{'url':'data:image/png;base64,YQ=='}, '_source_path':'/original.png'}]}
    async def batch(calls):
        return ToolBatch([{'role':'tool','tool_call_id':'look','content':json.dumps({'frames':[]})}], silent=('look',))
    host.tool_batch = batch
    host.renewal_due = lambda: True
    async def run():
        call = _Call(host)
        call.connected.set()
        call.session = SimpleNamespace()
        call.request_renewal = lambda: setattr(call, 'renewing', True)
        call.attention.looks['look'] = [image]
        await call.tool_queue.put({'id':'look','type':'function','function':{'name':'attend','arguments':'{}'}})
        worker = asyncio.create_task(call.tools())
        try:
            await call.tool_queue.join()
            assert call.deferred_tool_outputs and any(row.get('_call_frame_source') for row in call.pending_offers)
            if fresh:
                call.refit_offers()
            assert any(row.get('_call_frame_source') for row in call.pending_offers) is not fresh
            assert any(row.get('_call_frame_source') == 'owner' for row in host.messages)
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
    asyncio.run(run())


@pytest.mark.parametrize('waiting', [True, False])
def test_tool_boundary_joins_exposure_without_blocking_the_media_loop(host_world, waiting):
    host = host_world.host
    async def run():
        gate = asyncio.Event()
        if not waiting:
            gate.set()
        host._exposure_job = asyncio.create_task(gate.wait())
        tool = asyncio.create_task(host.tool_batch([]))
        try:
            await asyncio.sleep(0)  # the media/event loop still advances
            if waiting:
                assert not tool.done(), 'tools can otherwise inspect a stale observed view'
        finally:
            gate.set()
            assert await tool == []
            await host._exposure_job
    asyncio.run(run())


# --- what a call may take when it closes its own conversation ----------------------------------------------------

def _call(ident, name, **arguments):
    return {'id': ident, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(arguments)}}


def _result(host, ident):
    [row] = [row for row in host.messages if row.get('role') == 'tool' and row.get('tool_call_id') == ident]
    return str(row['content'])


def test_a_call_closes_its_own_conversation_over_what_its_adopted_connection_was_delivered_whole(host_world):
    """What a live call may take when it writes a telling or a page over its own conversation.

    With nothing read it takes its own spoken reply and leaves the human's words, those spoken in this call
    included (a person's words are never a work's own output), named with their reader. That reader is
    ``memory_read``: its result is staged, and the call's reading record credits it when a usable answer of the
    ADOPTED connection carried the result whole (``live_context_view.record_live_exposure``, the call's one proof of
    delivery, as an accepted request is the text loop's). A result still queued, one cut short, and one a superseded
    connection delivered earn nothing."""
    import queue

    from ouroboros import chat_chain, memory_reading
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.live_context_view import drain_exposure, record_live_exposure
    from ouroboros.realtime_setup import rows_for_engine
    from tests._memory_inventory_shared import MIND

    host = host_world.host
    host.incoming = queue.Queue()
    root, room = host.ctx.drive_root, str(host.turn.spec.chat_id)
    store = ChronicleStore(root)

    def open_rows():
        sealed = store.sealed_row_refs(room)
        return [(chat_chain.format_address(address), address["row_sha256"], row, pos)
                for address, row, pos in chat_chain.iter_room_rows(root, room) if address["row_sha256"] not in sealed]

    def record():
        return memory_reading.record_of(host.ctx)

    async def write(ident, **arguments):
        await host.tool_batch([_call(ident, 'chronicle_write', **arguments)])
        return json.loads(_result(host, ident))

    async def answered(view, key, rows):
        """A usable answer ``key`` of ``view``'s connection, which held ``rows`` when it ended."""
        view._context_session = SimpleNamespace(response_context_rows={key: rows})
        record_live_exposure(view, key)
        await drain_exposure(host)

    def delivered(change=lambda row: row):
        rows = rows_for_engine(copy.deepcopy(host.messages), vision=host.model.vision, schemas=host.schemas)
        return [kept for row in rows if (kept := change(row)) is not None]

    def withdrawn(written):
        assert store.decide(written["node_id"], False, MIND, "to try the next delivery").ok

    async def run():
        await host.caption('owner', 'The crates count is twelve, please write that down.', 'item-1')
        await host.caption('ouroboros', 'Noted: twelve crates.', 'item-2', completed=True, played_ms=900)
        before, said, mine = open_rows()[-3:]
        assert (before[2]["direction"], said[2]["direction"], said[2]["task_id"], mine[2]["task_id"]) == (
            "in", "in", host.ctx.task_id, host.ctx.task_id)  # an earlier human row; my human in this call; my reply
        over = [{'to': mine[0]}]

        def left(written):
            kept = store.get(written["node_id"])["over"].get("left") or {}
            return [(item["count"], item["from"], item["to"]) for item in kept.get("unread", ())]

        def only_its_own_reply(written):
            assert written["ok"] and written["rows"] == 1, written
            assert store.get(written["node_id"])["over"]["rooms"] == {room: [mine[1]]}
            assert left(written) == [(2, before[0], said[0])]
            assert f"memory_read(room_id='{room}', rows=true, from='{before[0]}', to='{said[0]}')" in written["effect"]
            withdrawn(written)

        # Nothing read: its own reply is its own; the human's words stay open and named, this call's among them.
        only_its_own_reply(await write('tell-0', kind='telling', text='The call, before any read.', over=over))
        refused = await write('page-0', kind='page', text='The call, as a page.', covers={'from': before[0], 'to': said[0]})
        assert (refused["ok"], refused["reason"]) == (False, "not_read") and refused["left_open"]
        # The reader the receipt named. Its result is staged, and earns nothing until an answer carries it.
        await host.tool_batch([_call('read-1', 'memory_read', room_id=room, rows=True, **{'from': before[0], 'to': mine[0]})])
        assert said[2]["text"] in _result(host, 'read-1') and len(record()["pending"]) == 1
        view, other = copy.copy(host), copy.copy(host)
        view._connection_owner = other._connection_owner = host
        host._connection_view = view
        def cut(row):
            """The read's result up to the middle of its first row: no row of it whole."""
            if row.get('tool_call_id') != 'read-1':
                return row
            head, first = row['content'].split('\n')[:2], row['content'].split('\n')[2]
            return {**row, 'content': '\n'.join([*head, first[:len(first) // 2]])}

        # Queued: the adopted connection's answer ended before the result was written to it.
        await answered(view, 'queued', delivered(lambda row: None if row.get('tool_call_id') == 'read-1' else row))
        # Superseded: a connection that is no longer the call's adopted one held it whole.
        host._connection_view = other
        await answered(view, 'superseded', delivered())
        host._connection_view = view
        assert len(record()["pending"]) == 1 and not record()["rooms"].get(room, {}).get("read")
        # Cut short: the adopted connection took a part of the result that holds no row whole.
        await answered(view, 'cut', delivered(cut))
        assert not record()["rooms"].get(room, {}).get("read")
        only_its_own_reply(await write('tell-1', kind='telling', text='The call, read but not delivered.', over=over))
        await host.tool_batch([_call('read-2', 'memory_read', room_id=room, rows=True, **{'from': before[0], 'to': mine[0]})])
        # Delivered whole by the adopted connection: read, and the call closes its conversation over all of it.
        await answered(view, 'whole', delivered())
        assert not record()["pending"]
        assert all(memory_reading.inside(record()["rooms"][room]["read"], row[3]) for row in (before, said, mine))
        named = [before[0], said[0]]  # my human's two messages, told by this text
        told = await write('tell-2', kind='telling', text='The call: my human counted twelve crates.', over=over, told=named)
        assert told["ok"] and told["rows"] == 3, told
        kept = store.get(told["node_id"])["over"]
        assert kept["rooms"] == {room: [before[1], said[1], mine[1]]} and "left" not in kept
        withdrawn(told)
        page = await write('page-1', kind='page', text='The call: my human counted twelve crates.', covers={'to': mine[0]}, told=named)
        assert page["ok"] and store.get(page["node_id"])["covers"]["rows"] == [before[1], said[1], mine[1]], page
    asyncio.run(run())
