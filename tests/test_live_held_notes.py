"""A call hears its held notes at the boundaries that already carry rows to its engine.

A Live conversation runs no round tail, so the ordinary relay (``held_note_relay.append_held_changes``) never fired for
it. It uses an ordinary sequential opening, silent adoption, room mail or an already due offer;
a usable answer's delivered rows then credit it. Nothing here
asks for a response of its own. The relay is its owner's: these checks hold its contract at the Live seam with a typed
stand-in, then once with the relay itself. Every row is fictional and harmless; where it lands is read by structure.
"""
import asyncio
import copy
import json
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import held_note_relay
from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, HOST_TEXT_SHA_KEY, bound_host_row
from ouroboros.contracts.live_conversation import ContextUpdate, LiveOptions, ToolOutputs
from ouroboros.contracts.realtime import RealtimeSetupError
from ouroboros.held_note_relay import HEAD_CHANGES_KIND, SOURCE_ROWS_KIND
from ouroboros.realtime_setup import loaded_provider, rows_for_engine
from tests._live_world import FakeSession
from tests._live_world import host_world as host_world
from tests.test_gemini_live_boundaries import gemini as gemini
from tests.test_held_note_relay import world as world
from tests.test_live_conversation import ENGINES, VoiceWire
from tests.test_live_conversation import packages as packages
from tests.test_live_provider_boundaries import selected

FICTIONAL = "A fictional neighbour said the kettle is blue."
LATER = "A fictional neighbour said the kettle is green now."
MAIL = {"role": "user", "content": "A fictional owner asks about the kettle."}
FIT_FIELDS = ("capacity_total_tokens", "response_reserve_tokens", "estimated_input_tokens")


class Retained(FakeSession):
    """The fixture engine as an adapter from before ``checks_rows_at_write``: writable, with an adapter's delivery
    record (a successful write holds its rows), and no declaration that it asks the host again at its own writes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sent, self.response_context_rows = [], {}
        self.held_context_rows = json.loads(self.selected.messages_json)

    async def send(self, command):
        self.sent.append(command)
        self.held_context_rows.extend(copy.deepcopy(list(command.messages)))


class Receiver(Retained):
    """The fixture engine as the bundled adapters are: it declares ``checks_rows_at_write``, so a write that carries a
    marked row asks the host's bound read as its last await and carries and holds only the rows that read leaves."""
    checks_rows_at_write, _before_context_write = True, None

    async def send(self, command):
        rows, check = tuple(command.messages), self._before_context_write
        if check is not None and any(isinstance(row.get(HOST_TEXT_SHA_KEY), str) for row in rows):
            command = replace(command, messages=tuple(await check(rows)))
        await super().send(command)


def _receivers(world, monkeypatch, kind=Receiver):
    made = []

    def factory(*args, **kwargs):
        made.append(kind(*args, **kwargs))
        return made[-1]
    monkeypatch.setitem(world.provider, "session", factory)
    return made


def _relay(monkeypatch, host, owed, *, measured=True):
    """The relay's contract as a consumer meets it: typed host rows appended to the history it is handed, none twice
    while one stands, a record of its own kept on the context it is given."""
    calls = []

    def append_held_changes(ctx, messages, *, measure=None, mandatory=False):
        texts = [text for text in owed if all(text not in str(row.get("content")) for row in messages)]
        rows = [bound_host_row(SOURCE_ROWS_KIND, text) for text in texts]
        calls.append(SimpleNamespace(
            ctx=ctx, messages=messages, measure=measure, mandatory=mandatory, thread=threading.get_ident(), rows=rows,
            published=getattr(host.ctx, "context_fit_plan", None), locked=host._tools_lock.locked(),
            fits=[measure(messages), measure([*messages, *rows])] if measured and measure is not None else None))
        ctx._fictional_relay_record = getattr(ctx, "_fictional_relay_record", None) or {"stated": []}
        ctx._fictional_relay_record["stated"] += texts
        messages.extend(rows)
        return bool(rows)
    monkeypatch.setattr(held_note_relay, "append_held_changes", append_held_changes)
    return calls


def _credits(monkeypatch):
    seen = []
    def credit_sent(ctx, messages=None, *, observation, delivered_rows):
        ctx._fictional_relay_credit = [*getattr(ctx, "_fictional_relay_credit", ()), len(seen)]
        seen.append(SimpleNamespace(ctx=ctx, observation=observation, delivered_rows=delivered_rows,
                                    thread=threading.get_ident()))
    monkeypatch.setattr(held_note_relay, "credit_sent", credit_sent)
    return seen


def _opened(made):
    """A measurement seals a candidate of its own without opening it: only an opened one is a connection."""
    return [session for session in made if session.opened]


def _stated(host, kind=SOURCE_ROWS_KIND):
    return [row["content"] for row in host.messages if row.get(HOST_CONTEXT_KIND_KEY) == kind]


def _told(command):
    return [row["content"] for row in command.messages]


# --- a connection's adoption ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("silent", [True, False])
def test_a_new_call_takes_what_its_held_notes_owe_in_its_first_opening(host_world, monkeypatch, silent):
    """No connection serves while a call's first one is fitted, so what its held notes owe joins that candidate before
    its start room, admission and recovery see it (``fit_opening_held_notes``), whatever the engine's update lane: in the
    relay's least form past the window, then fitted or refused whole, with no update of its own."""
    class Adapter(Receiver):
        silent_context_updates = silent

    host = host_world.host
    calls, made = _relay(monkeypatch, host, [FICTIONAL]), _receivers(host_world, monkeypatch, Adapter)
    loop_thread = []

    async def consume(session):
        loop_thread.append(threading.get_ident())
        assert session.sent == [], "the opening takes them: no separate responding or silent update"
        assert session.selected.messages_json.count(FICTIONAL) == 1
        assert _stated(host) == [FICTIONAL]
        rows = host.ctx._last_context_observation["messages"]
        assert sum(row.get("content") == FICTIONAL for row in rows) == 1, "the opened view records it"

    asyncio.run(host.session(consume, LiveOptions()))
    assert len(_opened(made)) == 1 and len(calls) == 1
    call = calls[0]
    # A private trial of the fit, off the media loop and outside the tool lock; it never touched the call's history.
    assert call.mandatory is True and call.thread != loop_thread[0] and not call.locked
    assert call.ctx is not host.ctx and call.messages is not host.messages
    # It was handed the candidate's own measurement, with and without its rows.
    before, after = call.fits
    assert all(type(before[key]) is int for key in FIT_FIELDS)
    assert after["estimated_input_tokens"] > before["estimated_input_tokens"]
    assert after["capacity_total_tokens"] == before["capacity_total_tokens"]


def test_a_call_whose_held_notes_owe_nothing_opens_exactly_as_before(host_world, monkeypatch):
    host = host_world.host
    calls, made = _relay(monkeypatch, host, []), _receivers(host_world, monkeypatch)

    async def consume(session):
        assert session.sent == [] and not _stated(host) and not _stated(host, HEAD_CHANGES_KIND)

    asyncio.run(host.session(consume, LiveOptions()))
    assert len(calls) == 1 and len(_opened(made)) == 1


def test_the_next_fresh_connection_holds_what_was_stated_and_takes_only_what_is_new_in_its_opening(host_world, monkeypatch):
    host, owed = host_world.host, [FICTIONAL]
    calls = _relay(monkeypatch, host, owed)
    monkeypatch.setattr(held_note_relay, "STATE_ATTR", "_fictional_relay_record")  # the stand-in's record is the relay's
    _receivers(host_world, monkeypatch)

    async def first(session):
        assert FICTIONAL in session.selected.messages_json and not session.sent

    async def second(session):
        assert session.selected.messages_json.count(FICTIONAL) == 1, "what was stated stays, once"
        assert LATER in session.selected.messages_json and not session.sent, "a fresh opening takes what is new"

    async def run():
        await host.session(first, LiveOptions())
        owed.append(LATER)
        await host.session(second, LiveOptions())
    asyncio.run(run())
    assert len(calls) == 2 and _stated(host) == [FICTIONAL, LATER]
    assert host.ctx._fictional_relay_record == {"stated": [FICTIONAL, LATER]}, "one record across both connections"


def test_a_prepared_successor_states_nothing_until_it_is_adopted(host_world, monkeypatch):
    host = host_world.host
    calls, made = _relay(monkeypatch, host, [FICTIONAL]), _receivers(host_world, monkeypatch)

    async def consume(session):
        assert [(command.respond, _told(command)) for command in session.sent] == [(False, [FICTIONAL])]

    async def run():
        lease = await host.prepare_session(LiveOptions())
        try:
            assert calls == [] and _opened(made)[0].sent == [] and not _stated(host), "a candidate is not the call yet"
            await lease.run(consume)
        finally:
            await lease.close()
    asyncio.run(run())
    assert len(calls) == 1 and _stated(host) == [FICTIONAL]


def test_an_adoption_that_is_refused_states_nothing(host_world, monkeypatch):
    host = host_world.host
    calls, made = _relay(monkeypatch, host, [FICTIONAL]), _receivers(host_world, monkeypatch)

    async def run():
        lease = await host.prepare_session(LiveOptions())
        host.messages[0]["content"] += "\nA fictional edit of the fitted prefix."
        with pytest.raises(RealtimeSetupError, match="prepared_stale"):
            await lease.run(lambda session: asyncio.sleep(0))
        await lease.close()
    asyncio.run(run())
    assert calls == [] and _opened(made)[0].sent == [] and not _stated(host)


@pytest.mark.parametrize("kind", ["screen", "meeting", "look"])
def test_an_existing_offer_reads_its_held_notes_before_its_only_answer(host_world, monkeypatch, kind):
    from ouroboros import call_protocol as cp
    from skills.live_conversation.driver import _Call

    host, owed = host_world.host, []
    calls, _made = _relay(monkeypatch, host, owed), _receivers(host_world, monkeypatch)

    async def consume(session):
        call = _Call(host)
        call.session = session
        call.connected.set()
        owed.append(FICTIONAL)
        await call.offer_pending()
        assert len(calls) == 1 and session.sent == [], "fresh rows alone do not create an offer"
        if kind == "screen":
            shared = cp.PeerControl('owner', cp.PEER_OWNER, {'sharing': True, 'kind': 'screen'})
            await call.offer_fact(call.attention.shared(shared))
        else:
            await call.offer_fact('Fictional meeting arrival.' if kind == 'meeting' else 'This is the look you asked for.',
                                  requested_look=kind == 'look')
        # An input that opens while the worker reads leaves the real offer pending and publishes no held row yet.
        if kind == "look":
            real = held_note_relay.append_held_changes

            def entered(*args, **kwargs):
                call.input_open = True
                return real(*args, **kwargs)

            with monkeypatch.context() as during:
                during.setattr(held_note_relay, 'append_held_changes', entered)
                await call.offer_pending()
            assert not session.sent and call.pending_offers and not _stated(host)
            call.input_open = False
        (offer,) = call.pending_offers
        await call.offer_pending()
        await call.offer_pending()
        (command,) = session.sent
        assert isinstance(command, ContextUpdate) and command.respond is True
        assert list(command.messages) == [*rows_for_engine([bound_host_row(SOURCE_ROWS_KIND, FICTIONAL)],
                                                          vision=True, schemas=[]), offer]
        assert _stated(host) == [FICTIONAL] and not call.pending_offers and call.response_open
        assert calls[-1].locked and calls[-1].thread != threading.get_ident()
        assert calls[-1].fits[1]["estimated_input_tokens"] > calls[-1].fits[0]["estimated_input_tokens"]

    asyncio.run(host.session(consume, LiveOptions()))


def test_a_route_that_serves_past_its_window_is_given_no_size_line(host_world, monkeypatch):
    """Under the bundled serving policy a session that serves past its window has no host size line at a serving
    boundary: the relay gets no measurement and states its least form, and only the engine's refusal of that write
    is a capacity refusal."""
    class Past(Receiver):
        serves_past_window = True

    host, owed, box = host_world.host, [], []
    host.state["serving_policy"] = True
    calls, _made = _relay(monkeypatch, host, owed), _receivers(host_world, monkeypatch, Past)
    _mail(monkeypatch, host, box)

    async def consume(session):
        owed.append(FICTIONAL)
        box.append([dict(MAIL)])
        assert [row["content"] for row in await host.mailbox()] == [FICTIONAL, MAIL["content"]]

    asyncio.run(host.session(consume, LiveOptions()))
    assert calls[-1].fits == [{}, {}] and calls[-1].mandatory is True


# --- room mail --------------------------------------------------------------------------------------------------------

def _mail(monkeypatch, host, box):
    from ouroboros import loop_round_limits

    def drain(rows, *_args, **_kwargs):
        rows.extend(box.pop(0) if box else [])
        return {}
    monkeypatch.setattr(loop_round_limits, "_drain_incoming_messages", drain)
    host.incoming = object()


def test_room_mail_brings_what_the_held_notes_owe_ahead_of_its_words_for_its_one_answer(host_world, monkeypatch):
    host, owed, box = host_world.host, [], []
    calls, _made = _relay(monkeypatch, host, owed), _receivers(host_world, monkeypatch)
    _mail(monkeypatch, host, box)
    seen = {}

    async def consume(session):
        assert session.sent == [] and await host.mailbox() == [] and len(calls) == 1, "a quiet poll reads nothing"
        owed.append(FICTIONAL)
        assert await host.mailbox() == [] and len(calls) == 1 and not _stated(host), "nor does a change with no mail"
        box.append([dict(MAIL)])
        seen["mail"] = await host.mailbox()
        assert host.take_mail_answer() is True and host.take_mail_answer() is False
        box.append([{"role": "user", "content": "A second fictional question."}])
        seen["again"] = await host.mailbox()

    asyncio.run(host.session(consume, LiveOptions()))
    assert seen["mail"] == rows_for_engine([bound_host_row(SOURCE_ROWS_KIND, FICTIONAL), MAIL], vision=True, schemas=[])
    assert [row["content"] for row in seen["again"]] == ["A second fictional question."], "what stands is not said twice"
    assert [row["content"] for row in host.messages[-3:]] == [FICTIONAL, MAIL["content"], "A second fictional question."]
    mail = calls[1]
    assert mail.ctx.context_fit_plan is host.ctx.context_fit_plan and mail.messages is host.messages and mail.locked
    assert host.ctx._fictional_relay_record == {"stated": [FICTIONAL]}
    before, after = mail.fits  # priced as one delivery on the serving connection, the mail's words included
    assert all(type(before[key]) is int for key in FIT_FIELDS)
    assert after["estimated_input_tokens"] > before["estimated_input_tokens"]


def test_what_a_calls_own_act_became_rides_ahead_of_mail_and_never_asks_for_speech_alone(host_world, monkeypatch):
    from ouroboros import routing_wait

    host, box = host_world.host, []
    _relay(monkeypatch, host, []), _receivers(host_world, monkeypatch)
    _mail(monkeypatch, host, box)
    host.ctx.unconfirmed_routing_acts = [{"action": "promote_chat_to_task", "target": "east-case", "routing_token": "start",
                                          "client_message_id": "", "letter": True}]
    monkeypatch.setattr(routing_wait, "_settled_act", lambda *_a: {"status": "scheduled", "confirmed_at": "2031-05-04T10:00:00Z"})

    async def consume(session):
        assert await host.mailbox() == [] and host.take_mail_answer() is False, "a landing alone is no request"
        box.extend([[dict(MAIL)], [dict(MAIL)]])
        landed, words = (row["content"] for row in await host.mailbox())
        assert landed.startswith(routing_wait.SENT_ACTS_HEADER) and "→ east-case: scheduled" in landed
        assert words == MAIL["content"] and [row["content"] for row in await host.mailbox()] == [words], "told once"

    asyncio.run(host.session(consume, LiveOptions()))


def test_words_drained_around_a_cancelled_worker_keep_the_rows_stated_with_them(monkeypatch, tmp_path):
    from ouroboros.live_conversation import ConversationHost
    from tests.test_live_host_joined import mailbox_host

    async def run():
        host, entered, release, _checkpoints, row = mailbox_host(monkeypatch, tmp_path)
        _relay(monkeypatch, host, [FICTIONAL], measured=False)  # this bare port has no serving frame to price
        task = asyncio.create_task(host.mailbox())
        assert await asyncio.to_thread(entered.wait, 30)
        task.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        kept = ConversationHost.take_mail_rows(host)
        assert [item["content"] for item in kept] == [FICTIONAL, row["content"]]
        assert [item["content"] for item in host.messages] == [FICTIONAL, row["content"]]
    asyncio.run(run())


# --- what a fresh opening and a delayed delivery may still carry -------------------------------------------------------

def _hearing(monkeypatch, unheard):
    """The relay's restore as its owner declares it: rows whose binding is in ``retained_digests`` (a provider holds
    them) stand untouched, an undelivered source row whose words are in ``unheard`` is withdrawn. Records each
    call's retained bindings."""
    seen = []

    def revalidate_restored(ctx, messages, *, retained_digests=()):
        seen.append(frozenset(retained_digests))
        messages[:] = [row for row in messages if not (
            row.get(HOST_CONTEXT_KIND_KEY) == SOURCE_ROWS_KIND and row[HOST_TEXT_SHA_KEY] not in retained_digests
            and row["content"] in unheard)]
    monkeypatch.setattr(held_note_relay, "revalidate_restored", revalidate_restored)
    return seen


class Sequential(Receiver):
    silent_context_updates = False


@pytest.mark.parametrize("delivered", [False, True])
def test_mail_a_driver_holds_writes_its_source_row_late_only_while_heard_or_taken(host_world, monkeypatch, delivered):
    """What ``host.mailbox()`` returns is what the driver queues; its source row keeps its exact binding as a Live
    delivery mark (no provider mapping carries it), and the host's read before the late write
    (``standing_context_rows``) matches by that binding: a row no engine took whose link went unheard is not written,
    words an engine took stay (the adapter read their link once more at its own write, and none is read after)."""
    from ouroboros.llm_messages import project_wire_messages

    host, owed, box, unheard = host_world.host, [], [], set()
    _relay(monkeypatch, host, owed)
    _receivers(host_world, monkeypatch)
    _mail(monkeypatch, host, box)
    seen = _hearing(monkeypatch, unheard)

    async def consume(session):
        owed.append(FICTIONAL)
        box.append([dict(MAIL)])
        mail = await host.mailbox()
        owed.clear()
        [held] = [row for row in mail if row["content"] == FICTIONAL]
        [canonical] = [row for row in host.messages if row["content"] == FICTIONAL]
        assert held[HOST_TEXT_SHA_KEY] == canonical[HOST_TEXT_SHA_KEY]
        assert HOST_TEXT_SHA_KEY not in project_wire_messages([held])[0]
        assert await host.standing_context_rows(mail) == mail and seen == [frozenset()], "heard: it stands"
        if delivered:
            await session.send(ContextUpdate(tuple(mail), respond=False))
        unheard.add(FICTIONAL)
        late = await host.standing_context_rows(mail)
        assert late == (mail if delivered else [row for row in mail if row is not held])
        assert (FICTIONAL in _stated(host)) is delivered and len(seen) == 2

    asyncio.run(host.session(consume, LiveOptions()))


def test_a_fresh_opening_seals_only_source_rows_still_heard_or_delivered(host_world, monkeypatch):
    host, owed, box, unheard = host_world.host, [FICTIONAL], [], set()
    _relay(monkeypatch, host, owed)
    _receivers(host_world, monkeypatch, Sequential)
    _mail(monkeypatch, host, box)
    seen = _hearing(monkeypatch, unheard)
    bound = {}

    async def first(session):
        assert session.selected.messages_json.count(FICTIONAL) == 1
        owed[:] = [LATER]
        box.append([dict(MAIL)])
        await host.mailbox()  # stated in history, never written to an engine
        owed.clear()
        unheard.update((FICTIONAL, LATER))
        bound.update((row["content"], row[HOST_TEXT_SHA_KEY]) for row in host.messages
                     if row.get(HOST_CONTEXT_KIND_KEY) == SOURCE_ROWS_KIND)

    async def second(session):
        assert FICTIONAL in session.selected.messages_json, "words an opening delivered are history"
        assert LATER not in session.selected.messages_json and LATER not in _stated(host)

    async def run():
        await host.session(first, LiveOptions())
        await host.session(second, LiveOptions())
    asyncio.run(run())
    # The second opening's reads retain what the first one's opening delivered, never the row no engine took.
    assert set(bound) == {FICTIONAL, LATER} and seen[-1] == frozenset({bound[FICTIONAL]})


def test_a_row_unheard_while_its_opening_was_fitted_is_fitted_again_never_sent(host_world, monkeypatch):
    """The fit and the account check await before the opening reaches the wire; a source row it sealed whose link went
    unheard meanwhile makes it stale, and the next fit carries only what stands."""
    host, owed, unheard = host_world.host, [FICTIONAL], set()
    _relay(monkeypatch, host, owed)
    made = _receivers(host_world, monkeypatch, Sequential)
    _hearing(monkeypatch, unheard)
    check = host.check

    async def checked():
        if made and not unheard:  # the first fit is done: its link goes unheard before the wire
            unheard.add(FICTIONAL)
            owed.clear()
        await check()
    host.check = checked

    async def consume(session):
        assert FICTIONAL not in session.selected.messages_json and not _stated(host)

    asyncio.run(host.session(consume, LiveOptions()))
    assert any(FICTIONAL in session.selected.messages_json for session in made), "the first candidate sealed it"
    assert [FICTIONAL in session.selected.messages_json for session in _opened(made)] == [False]


def test_a_native_resume_seals_only_source_rows_still_heard_or_delivered(host_world, monkeypatch):
    """A native resume's setup restates the whole fitted history too (Gemini's archive), so a reconnection that resumes
    is revalidated as a fresh one is: a row no provider of the call took whose link went unheard is withdrawn before
    its fit, words the predecessor delivered stay, and the delivery record stays the predecessor's."""
    host, owed, box, unheard = host_world.host, [FICTIONAL], [], set()
    _relay(monkeypatch, host, owed)
    made = _receivers(host_world, monkeypatch, Sequential)
    _mail(monkeypatch, host, box)
    seen = _hearing(monkeypatch, unheard)
    bound = {}

    async def first(session):
        assert session.selected.messages_json.count(FICTIONAL) == 1
        owed[:] = [LATER]
        box.append([dict(MAIL)])
        await host.mailbox()  # stated in history, never written to an engine
        owed.clear()
        unheard.update((FICTIONAL, LATER))
        bound.update((row["content"], row[HOST_TEXT_SHA_KEY]) for row in host.messages
                     if row.get(HOST_CONTEXT_KIND_KEY) == SOURCE_ROWS_KIND)

    async def resumed(session):
        assert session.options.resume_handle == "fictional-handle"
        assert FICTIONAL in session.selected.messages_json, "words the predecessor's opening delivered are history"
        assert LATER not in session.selected.messages_json and LATER not in _stated(host)
        assert host._connection_view._opening_held == frozenset({bound[FICTIONAL]}), "still only what was delivered"

    async def run():
        await host.session(first, LiveOptions())
        try:
            await host.session(resumed, LiveOptions(resume_handle="fictional-handle"))
        finally:  # whatever became of it, no connection opened with the unheard row sealed in its setup
            assert [LATER in session.selected.messages_json for session in _opened(made)] == [False, False]
    asyncio.run(run())
    assert [session.options.resume_handle for session in _opened(made)] == ["", "fictional-handle"]
    assert set(bound) == {FICTIONAL, LATER} and seen[-1] == frozenset({bound[FICTIONAL]})


@pytest.mark.parametrize("how", ["offer_failed", "offer_failed_link_gone", "offer_failed_after_hold",
                                 "queue_dropped_place_returned", "queue_dropped_link_rewritten", "queue_dropped_link_gone"])
def test_a_held_row_a_delivery_took_down_unwritten_is_owed_again_never_replayed(host_world, monkeypatch, how):
    """A source row of mine that a delivery took down unwritten (the write of a due offer raised and the driver handed
    it back: ``unsent_context_rows``; or an adapter's queue check dropped it while its link was not heard) is not
    delivered, and it stops covering its positions: the next boundary under the tool lock withdraws it from the call's
    history and the relay's record. The relay then owes those words again under the link that stands then: with its
    place connected again they are stated anew; a link written again starts at its own position, so words said before
    it are owed to nothing and come back in no form; while no link stands nothing is stated. Words a provider of the
    call already holds stay, a row the adapter's own record took before a later write raised among them."""
    from ouroboros.live_context_view import queued_context_rows
    from ouroboros.memory_inventory import membership_facts
    from ouroboros.memory_view import view_room_id
    from tests.test_held_note_relay import SOURCE, _connect, _disconnect, _note, _said

    host, world, root = host_world.host, (host_world.env, None), host_world.env.drive_root
    name = "room:" + view_room_id(host_world.task, host.ctx, root,
                                  project_chat_ids=membership_facts(root).project_chat_ids)
    head, link = "The fictional kettle page.\n", [{"source": SOURCE, "to": name}]
    _connect(world)
    _note(world, "fictional-kettle", head, claims=(name,), sources=link)
    _said(world, FICTIONAL)
    _receivers(host_world, monkeypatch, Receiver)
    offer = ({"role": "user", "content": "A fictional screen description."},)

    def later(rows):
        return [row for row in rows if LATER in str(row.get("content"))]

    async def consume(session):
        assert session.selected.messages_json.count(FICTIONAL) == 1, "the opening delivered it"
        _said(world, LATER)
        held = await host.offer_context_rows(session, offer, lambda: True)
        [stated] = later(held)
        if how.startswith("offer_failed"):
            if how == "offer_failed_after_hold":  # its items were written and recorded, then its answer's write raised
                session.held_context_rows.extend(copy.deepcopy(held))
            elif how == "offer_failed_link_gone":
                _note(world, "fictional-kettle", head, claims=(name,), sources=[])
            host.unsent_context_rows(held)  # its write raised: what the driver hands back
        else:
            if how == "queue_dropped_place_returned":
                _disconnect(world)  # not heard while the batch waits in the adapter's queue
            else:
                _note(world, "fictional-kettle", head, claims=(name,), sources=[])
            assert await queued_context_rows(host._connection_view, (*held, *offer)) == offer, "dropped, unwritten"
            if how == "queue_dropped_place_returned":
                _connect(world)
            elif how == "queue_dropped_link_rewritten":
                _note(world, "fictional-kettle", head, claims=(name,), sources=link)
        again = await host.offer_context_rows(session, offer, lambda: True)  # the next boundary
        assert sum(FICTIONAL in str(row.get("content")) for row in host.messages) == 1, "delivered words stay"
        if how == "offer_failed_after_hold":
            assert not later(again) and later(session.held_context_rows) == [stated]
            assert [row["content"] for row in later(host.messages)] == [stated["content"]], "a positive record stands"
            return
        assert not session.sent and not later(session.held_context_rows), "nothing here wrote it to the engine"
        if how.endswith("link_gone") or how == "queue_dropped_link_rewritten":
            assert not later(again) and not later(host.messages), "owed to no link that stands: never said again"
            return
        assert len(later(again)) == 1, "owed again under the link that stands: stated anew, once"
        [restated] = later(again)
        assert [row["content"] for row in later(host.messages)] == [restated["content"]], "withdrawn, then stated anew"
        assert restated["content"] == stated["content"], "the same words under the same link, owed again"

    asyncio.run(host.session(consume, LiveOptions()))


# --- what a usable answer proves --------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", [SOURCE_ROWS_KIND, HEAD_CHANGES_KIND])
def test_a_usable_answers_delivered_rows_credit_what_the_relay_stated(host_world, monkeypatch, kind):
    from ouroboros.context_compaction import _unit_from_slice
    from ouroboros.live_context_view import drain_exposure, record_live_exposure

    host = host_world.host

    def append_fictional_row(ctx, messages, *, measure=None, mandatory=False):
        messages.append(bound_host_row(kind, FICTIONAL))
        return True

    monkeypatch.setattr(held_note_relay, "append_held_changes", append_fictional_row)
    credits, _made = _credits(monkeypatch), _receivers(host_world, monkeypatch)

    async def consume(session):
        loop_thread = threading.get_ident()
        assert credits == [], "an opened connection is not an exposure"
        session.response_context_rows["answer"] = list(session.held_context_rows)
        record_live_exposure(host._connection_view, "answer")
        await drain_exposure(host)
        assert len(credits) == 1 and credits[0].thread != loop_thread and not host._tools_lock.locked()
        observation = credits[0].observation
        assert observation is host.ctx._last_context_observation and credits[0].ctx is host.ctx
        assert host.ctx._fictional_relay_credit == [0], "what the relay records at a credit stays with the call"
        assert observation["exposure_basis"] == "live_delivered_rows"
        assert credits[0].delivered_rows == session.held_context_rows
        rows = observation["messages"]
        index = next(i for i, row in enumerate(rows) if row.get(HOST_CONTEXT_KIND_KEY) == kind)
        unit = _unit_from_slice(rows, index, index, trace_refs_by_tool_call_id={})
        assert (unit.unit_id, unit.raw_sha256) in {
            (ref["unit_id"], ref["raw_sha256"]) for ref in observation["exposed_units"]}

    asyncio.run(host.session(consume, LiveOptions()))


def test_an_answer_with_no_row_of_the_relay_credits_nothing(host_world, monkeypatch):
    from ouroboros.live_context_view import drain_exposure, record_live_exposure

    host = host_world.host
    _relay(monkeypatch, host, [])
    credits, _made = _credits(monkeypatch), _receivers(host_world, monkeypatch)

    async def consume(session):
        session.response_context_rows["answer"] = list(session.held_context_rows)
        record_live_exposure(host._connection_view, "answer")
        await drain_exposure(host)
        assert host.ctx._last_context_observation["exposure_basis"] == "live_delivered_rows" and credits == []

    asyncio.run(host.session(consume, LiveOptions()))


def _record_synthetic_live_answer(ctx, messages, wire):
    from ouroboros.live_context_view import record_live_exposure

    canonical = [*ctx.context_fit_plan.messages_for(ctx.active_context_mode), *messages]
    delivered = rows_for_engine(wire(canonical), vision=True, schemas=[])
    session = SimpleNamespace(response_context_rows={"answer": delivered})
    view = SimpleNamespace(ctx=ctx, messages=canonical, schemas=[], _context_session=session)
    record_live_exposure(view, "answer")
    observation = ctx._last_context_observation
    assert observation["messages"] == canonical and observation["messages"] is not canonical
    assert not session.response_context_rows and observation["exposure_basis"] == "live_delivered_rows"


@pytest.mark.parametrize("base_delivered", [True, False])
def test_live_head_delta_requires_capture_on_the_adapter_not_just_in_the_host(world, base_delivered):
    from tests.test_held_note_relay import _ctx, _note, _rows, _without

    _note(world, "team-page", FICTIONAL + "\nOld label.\n")
    ctx, messages = _ctx(world), []
    updated = _note(world, "team-page", FICTIONAL + "\nNew label.\n")
    assert held_note_relay.append_held_changes(ctx, messages)
    assert "head changed since" in _rows(messages, HEAD_CHANGES_KIND)[-1]
    _record_synthetic_live_answer(ctx, messages, (lambda rows: rows) if base_delivered else _without(FICTIONAL))
    assert held_note_relay.append_held_changes(ctx, messages) is (not base_delivered)
    if not base_delivered:
        assert f"at {updated.revision}: whole head" in _rows(messages, HEAD_CHANGES_KIND)[-1]


@pytest.mark.parametrize("above_delivered", [True, False])
def test_live_source_named_shown_above_requires_its_words_in_the_adapter(world, above_delivered):
    from tests.test_held_note_relay import LINK, _connect, _covers, _ctx, _note, _rows, _said, _told, _without

    _connect(world)
    _note(world, "team-page", "The fictional kettle page.\n", sources=[LINK])
    first = _said(world, FICTIONAL)
    ctx, messages = _ctx(world), []
    second = _said(world, LATER)
    assert held_note_relay.append_held_changes(ctx, messages)
    [row] = _rows(messages)
    assert "shown whole above" in row and FICTIONAL not in row and LATER in row
    _record_synthetic_live_answer(ctx, messages, (lambda rows: rows) if above_delivered else _without(FICTIONAL))
    told = _told(ctx)
    assert _covers(told, second) and _covers(told, first) is above_delivered
    assert held_note_relay.append_held_changes(ctx, messages) is (not above_delivered)


# --- the relay itself -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('reader', [True, False], ids=['exact-reader', 'no-reader'])
def test_sequential_opening_physically_fits_or_refuses_the_owed_head(host_world, monkeypatch, reader):
    from dataclasses import replace

    from ouroboros.memory_inventory import membership_facts
    from ouroboros.memory_view import view_room_id
    from tests.test_held_note_relay import _note

    class Sequential(Receiver):
        silent_context_updates = False

    host, root = host_world.host, host_world.env.drive_root
    cap = 35_000
    host.model = replace(host.model, facts=replace(host.model.facts, conversation_window_tokens=cap))
    if not reader:
        host.ctx.task_metadata['disabled_tools'] = ['knowledge_read']
    room = view_room_id(host_world.task, host.ctx, root, project_chat_ids=membership_facts(root).project_chat_ids)
    marker = 'GOLDEN-FICTIONAL-ARCHIVE-INDEX'
    body = marker + '\n' + 'This fictional archive entry is deliberately long.\n' * 2_800
    note = _note((host_world.env, None), 'late-archive', body, claims=(f'room:{room}',))
    made = _receivers(host_world, monkeypatch, Sequential)
    saved = copy.deepcopy(host.messages)
    state = copy.deepcopy(getattr(host.ctx, held_note_relay.STATE_ATTR, None))

    async def consume(session):
        assert reader, 'an irreducible opening must never reach its consumer'
        [head] = _stated(host, HEAD_CHANGES_KIND)
        assert marker not in head and 'head not shown (physical window;' in head
        assert f"knowledge_read(topic='late-archive', scope='global', version={note.revision!r})" in head
        assert json.dumps(session.wire).count(note.revision) == 2  # heading and exact reader of the one relay row
        assert marker not in session.selected.messages_json and session.sent == []
        fit = host.ctx._last_context_observation['fit_measurement']
        assert fit['estimated_input_tokens'] + fit['response_reserve_tokens'] <= cap

    if reader:
        asyncio.run(host.session(consume, LiveOptions()))
        assert len(_opened(made)) == 1
    else:
        with pytest.raises(RealtimeSetupError) as error:
            asyncio.run(host.session(consume, LiveOptions()))
        assert error.value.code == 'context_capacity' and not _opened(made)
        assert host.messages == saved and getattr(host.ctx, held_note_relay.STATE_ATTR, None) == state
        refused = host.trace['fit_refusal']
        assert refused['type'] == 'call.fit_refused' and refused['refusal']['free_tokens'] < 0
        assert refused['fit']['measurement']['capacity_total_tokens'] == cap
        assert marker in made[-1].selected.messages_json and not made[-1].sent


@pytest.mark.parametrize('silent', [True, False])
def test_the_relay_itself_reaches_a_call_at_its_first_connection_and_with_its_room_mail(host_world, monkeypatch, silent):
    """The whole seam once on the relay itself, over a fictional place, note and words: a link written after the call's
    view was captured reaches its first connection in its opening; words said there later come with room mail,
    ahead of it, and nothing that stands in the call is said twice."""
    from ouroboros.memory_inventory import membership_facts
    from ouroboros.memory_view import view_room_id
    from tests.test_held_note_relay import SOURCE, _connect, _note, _said

    host, world, box, root = host_world.host, (host_world.env, None), [], host_world.env.drive_root
    name = "room:" + view_room_id(host_world.task, host.ctx, root,
                                  project_chat_ids=membership_facts(root).project_chat_ids)
    _connect(world)
    _note(world, "fictional-kettle", "The fictional kettle page.\n", claims=(name,),
          sources=[{"source": SOURCE, "to": name}])
    _said(world, FICTIONAL)
    class Adapter(Receiver):
        silent_context_updates = silent

    _receivers(host_world, monkeypatch, Adapter)
    _mail(monkeypatch, host, box)

    async def consume(session):
        assert not session.sent and session.selected.messages_json.count(FICTIONAL) == 1
        assert sum(FICTIONAL in text for text in _stated(host)) == 1
        _said(world, LATER)
        assert await host.mailbox() == [] and not session.sent, "a change with no mail waits for a boundary"
        box.append([dict(MAIL)])
        mail = await host.mailbox()
        assert mail[-1] == MAIL and sum(LATER in row["content"] for row in mail[:-1]) == 1
        assert not any(FICTIONAL in row["content"] for row in mail), "what stands in the call is not said twice"

    asyncio.run(host.session(consume, LiveOptions()))


# --- each engine's own wire -------------------------------------------------------------------------------------------

def _asks(engine, frames):
    """How many of ``frames`` ask this engine for an answer."""
    if engine == "gemini":
        return sum(bool(frame.get("clientContent", {}).get("turnComplete")) for frame in frames)
    return sum(frame.get("type") == "response.create" for frame in frames)


def test_an_adopted_connection_reads_fresh_rows_at_its_ordinary_answer_boundary(host_world, monkeypatch):
    host = host_world.host
    owed = []
    calls = _relay(monkeypatch, host, owed)

    class BoundaryReceiver(Receiver):
        before_answer_context = None

    _receivers(host_world, monkeypatch, BoundaryReceiver)

    async def consume(session):
        assert session.sent == []  # there was no catch-up to write at adoption
        owed.append(LATER)
        assert _stated(host) == []
        assert await session.before_answer_context() == rows_for_engine(
            [bound_host_row(SOURCE_ROWS_KIND, LATER)], vision=host.model.vision, schemas=host.schemas)
        assert _stated(host) == [LATER] and session.sent == []  # returned to the existing answer lane, never sent alone
        assert calls[-1].locked and calls[-1].measure is not None and calls[-1].thread != threading.get_ident()
        assert await session.before_answer_context() == []  # no extra history on an unchanged second boundary

    asyncio.run(host.session(consume, LiveOptions()))


@pytest.mark.parametrize("engine,boundary", [("openai", "speech"), ("openai", "tool"), ("grok", "tool"),
                                               ("openai", "silent"), ("grok", "silent"), ("grok", "speech"),
                                               ("gemini", "speech"), ("gemini", "tool")])
def test_native_answer_carries_a_fresh_item_only_on_supported_host_owned_boundaries(packages, engine, boundary,
                                                                                   record_property):
    name = next(name for name, dialect in ENGINES if dialect == engine)
    stated = rows_for_engine([bound_host_row(SOURCE_ROWS_KIND, LATER)], vision=True, schemas=[])

    class AckWire(VoiceWire):
        async def send(self, raw):
            event = json.loads(raw)
            if event.get("type") == "response.create":
                fresh = [item for item in self.received if item.get("type") == "conversation.item.done"
                         and LATER in json.dumps(item)]
                assert len(fresh) == 1, "the transport acknowledged the fresh item before the original answer"
            await super().send(raw)

    async def run():
        wire = AckWire(engine, None)
        session = loaded_provider(name + ":" + engine)["session"](
            selected(), LiveOptions(), connect=wire.connect, observe=lambda *_: None)
        calls = []

        async def before():
            calls.append(True)
            return stated

        session.before_answer_context = before
        try:
            await session.open()
            await session.receive()
            opened = len(wire.sent)
            if boundary == "speech":
                if engine == "openai":
                    wire.put({"type": "input_audio_buffer.committed", "item_id": "speech"})
                elif engine == "grok":
                    wire.put({"type": "input_audio_buffer.speech_stopped", "item_id": "speech"})
                    wire.answer()  # auto-VAD opened its own answer; the host did not request it
                else:
                    wire.answer()
            else:
                call_id = "call-1"
                if engine == "gemini":  # Gemini only emits a response for a call it actually received.
                    call_id = "read-1"
                    wire.start_tool()
                    while call_id not in session.calls:
                        await asyncio.wait_for(session.receive(), .1)
                row = {"role": "tool", "tool_call_id": call_id, "content": "Synthetic function result."}
                await session.send(ToolOutputs((row,), (), (call_id,) if boundary == "silent" else ()))
            while True:
                try:
                    await asyncio.wait_for(session.receive(), .1)
                except asyncio.TimeoutError:
                    break
            frames = wire.sent[opened:]
            observed = ((boundary == "tool" and engine != "gemini")
                        or (engine == "openai" and boundary == "speech"))
            assert len(calls) == _asks(engine, frames) == int(observed)
            if (engine, boundary) == ("gemini", "tool"):
                assert any("toolResponse" in frame for frame in frames)
            assert (LATER in json.dumps(frames)) == observed
            assert (stated[0] in session.held_context_rows) == observed
            assert HOST_CONTEXT_KIND_KEY not in json.dumps(frames)
            record_property("wire_sent", json.dumps(frames))
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize("name,engine", ENGINES)
def test_each_engine_takes_the_catch_up_without_an_answer_and_the_mail_with_exactly_its_own(packages, name, engine):
    stated = rows_for_engine([bound_host_row(SOURCE_ROWS_KIND, FICTIONAL)], vision=True, schemas=[])

    async def frames_of(*commands):
        wire = VoiceWire(engine, None)
        session = loaded_provider(name + ":" + engine)["session"](
            selected(), LiveOptions(), connect=wire.connect, observe=lambda *_: None)
        try:
            await session.open()
            await session.receive()
            opened = len(wire.sent)
            for command in commands:
                await session.send(command)
            while True:  # every acknowledgement is read, so an answer the engine was asked for is on the wire by now
                try:
                    await asyncio.wait_for(session.receive(), .3)
                except asyncio.TimeoutError:
                    break
            return wire.sent[opened:], list(session.held_context_rows)
        finally:
            await session.close()

    async def run():
        catch_up, held = await frames_of(ContextUpdate(tuple(stated), respond=False))
        assert FICTIONAL in json.dumps(catch_up) and _asks(engine, catch_up) == 0
        assert stated[0] in held, "held at the write: the next usable answer exposes it"
        assert HOST_CONTEXT_KIND_KEY not in json.dumps(catch_up)
        alone, _ = await frames_of(ContextUpdate((MAIL,)))
        together, held = await frames_of(ContextUpdate((*stated, MAIL)))
        assert _asks(engine, alone) == _asks(engine, together) == 1
        assert FICTIONAL in json.dumps(together) and held[-2:] == [*stated, MAIL]
        text = json.dumps(together)
        assert text.index(FICTIONAL) < text.index(MAIL["content"]), "the owner's words stay last"
    asyncio.run(run())


@pytest.mark.parametrize("name,engine", ENGINES)
@pytest.mark.parametrize("mixed", [True, False])
def test_native_queue_rechecks_a_link_before_its_first_write(packages, world, name, engine, mixed):
    from functools import partial

    from ouroboros.live_context_view import queued_context_rows
    from tests.test_held_note_relay import LINK, _connect, _ctx, _note, _said

    _connect(world)
    head = "The fictional kettle page.\n"
    _note(world, "team-page", head, sources=[LINK])
    ctx, canonical = _ctx(world), []
    _said(world, FICTIONAL)
    assert held_note_relay.append_held_changes(ctx, canonical)
    [prior] = rows_for_engine([row for row in canonical if row.get(HOST_CONTEXT_KIND_KEY) == SOURCE_ROWS_KIND],
                              vision=True)

    async def run():
        wire = VoiceWire(engine, None)
        session = loaded_provider(name + ":" + engine)["session"](
            selected(), LiveOptions(), connect=wire.connect, observe=lambda *_: None)
        host = SimpleNamespace(ctx=ctx, messages=canonical, _tools_lock=asyncio.Lock())
        view = host._connection_view = SimpleNamespace(_connection_owner=host, _opening_held=frozenset(),
                                                       _context_session=session)
        checks = []
        check = partial(queued_context_rows, view)

        async def before(rows):
            checks.append(rows)
            return await check(rows)

        async def drain():
            while True:
                try:
                    await asyncio.wait_for(session.receive(), .1)
                except asyncio.TimeoutError:
                    return

        session._before_context_write = before
        try:
            await session.open()
            await session.receive()
            async with host._tools_lock:  # the same lock adoption holds while handing a command to the adapter
                await asyncio.wait_for(session.send(ContextUpdate((prior,), respond=False)), 2)
            await drain()
            assert len(checks) == 1 and prior in session.held_context_rows
            saved = len(wire.sent)
            if engine == "gemini":
                wire.answer()
            else:
                wire.put({"type": "response.created", "response": {"id": "already-in-flight"}})
                wire.put({"type": "response.done", "response": {
                    "id": "already-in-flight", "status": "completed", "output": []}})
            await session.receive()  # native response is already active
            _said(world, LATER)
            assert held_note_relay.append_held_changes(ctx, canonical)
            [pending] = rows_for_engine([row for row in canonical if LATER in row.get("content", "")], vision=True)
            command = ContextUpdate((pending, MAIL) if mixed else (pending,))
            await session.send(command)
            assert len(checks) == 1 and len(wire.sent) == saved and pending not in session.held_context_rows
            _note(world, "team-page", head, sources=[])
            await drain()
            dispatch = wire.sent[saved:]
            # One read at the one write that carries the marked row: Gemini's turn holds the whole update, OpenAI and
            # Grok write a row at a time and ask for that row alone. The owner's unmarked words ask nothing.
            assert len(checks) == 2 and tuple(checks[-1]) == (command.messages if engine == "gemini" else (pending,))
            assert _asks(engine, dispatch) == int(mixed)
            payload = json.dumps(dispatch)
            assert payload.count(MAIL["content"]) == int(mixed)
            assert all(word not in payload for word in (LATER, FICTIONAL, HOST_TEXT_SHA_KEY, HOST_CONTEXT_KIND_KEY))
            assert prior in session.held_context_rows and pending not in session.held_context_rows
            assert (MAIL in session.held_context_rows) is mixed
            if engine == "gemini" and mixed:
                wire.put({"serverContent": {"turnComplete": True}})
                await drain()
            await session.send(ContextUpdate(({"role": "user", "content": "Independent ordinary input."},), respond=False))
            assert "Independent ordinary input." in json.dumps(wire.sent[saved:])
            assert len(checks) == 2 and _asks(engine, wire.sent[saved:]) == int(mixed)
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize("resumed", [False, True], ids=["fresh", "resumed"])
@pytest.mark.parametrize("case", ["unlinked", "standing", "delivered"])
def test_gemini_rechecks_its_sealed_rows_once_its_socket_is_up_before_the_setup(gemini, world, resumed, case):
    """Gemini's real serializer: its setup restates the whole fitted history (a native resume's too), and its socket
    can take seconds to come up after the opening was sealed. A connect that removes the note's link before it yields
    the socket stands for that: the host's check (``guard_opening_writes``) reads the links once the socket is up, just
    before the setup that carries the row, so a stale opening writes nothing, its resumption handle stays unclaimed
    (an unstarted wire, fitted again) and the socket is still closed. A row still heard, or one a provider of the call
    already holds (``_opening_held``: no check runs), is written; the binding never reaches the wire."""
    import time
    from contextlib import asynccontextmanager

    from ouroboros.live_context_view import guard_opening_writes
    from ouroboros.llm_messages import project_wire_messages
    from tests._live_wire import Wire
    from tests._live_wire import selected as sealed_input
    from tests.test_held_note_relay import LINK, _connect, _ctx, _note, _said

    _connect(world)
    head = "The fictional kettle page.\n"
    _note(world, "team-page", head, sources=[LINK])
    ctx, canonical = _ctx(world), [{"role": "system", "content": "Synthetic host rules."}]
    _said(world, FICTIONAL)
    assert held_note_relay.append_held_changes(ctx, canonical)
    [row] = [row for row in canonical if row.get(HOST_CONTEXT_KIND_KEY) == SOURCE_ROWS_KIND]
    host = SimpleNamespace(ctx=ctx, messages=canonical, _tools_lock=asyncio.Lock())
    host._connection_view = SimpleNamespace(  # what a provider of this call already holds
        _opening_held=frozenset({row[HOST_TEXT_SHA_KEY]} if case == "delivered" else ()), _context_session=None)
    view = SimpleNamespace(_connection_owner=host, messages=list(canonical), ctx=ctx)  # the opening it sealed
    handle, key, wire, events = "fictional-handle", None, Wire(), []

    @asynccontextmanager
    async def connect(model):
        if case != "standing":
            _note(world, "team-page", head, sources=[])
        events.append("socket")
        async with wire.connect(model) as socket:
            yield socket

    async def run():
        session = gemini.GeminiSession(sealed_input(messages=project_wire_messages(canonical)),
                                       LiveOptions(resume_handle=handle if resumed else ""),
                                       connect=connect, observe=lambda *_: None)
        nonlocal key
        key = (session.selected.model, handle)
        if resumed:
            gemini.RESUMPTIONS[key] = (time.monotonic() + 60, {"resume_revision": 7})
        guard_opening_writes(view, session)
        assert session._opening_unproved == ({canonical.index(row)} if case != "delivered" else frozenset())
        assert FICTIONAL in json.dumps(session.events[0]), "the setup sealed the row before the socket came up"
        try:
            await session.open()
        except RealtimeSetupError as exc:
            events.append(exc.code)
        finally:
            await session.close()
        return session

    try:
        session = asyncio.run(run())
        assert events[0] == "socket" and wire.closed
        if case == "unlinked":
            assert events[1:] == ["prepared_stale"] and wire.sent == [], "nothing of the stale opening was written"
            assert (key in gemini.RESUMPTIONS) is resumed and session.resume_revision == 0, "its handle stays unclaimed"
        else:
            assert events[1:] == [] and len(wire.sent) == 1 and FICTIONAL in json.dumps(wire.sent[0]["setup"])
            assert wire.sent[0]["setup"]["sessionResumption"] == ({"handle": handle} if resumed else {})
            assert key not in gemini.RESUMPTIONS and session.resume_revision == (7 if resumed else 0)
            assert HOST_TEXT_SHA_KEY not in json.dumps(wire.sent) and row[HOST_TEXT_SHA_KEY] not in json.dumps(wire.sent)
    finally:
        gemini.RESUMPTIONS.pop(key, None)


@pytest.mark.parametrize("name,engine,archive", [
    ("openai_realtime", "openai", False), ("grok_realtime", "grok", False), ("grok_realtime", "grok", True),
], ids=["openai", "grok", "grok_archive"])
@pytest.mark.parametrize("case", ["unlinked", "standing", "delivered"])
def test_an_opening_rechecks_a_held_row_just_before_the_write_that_carries_it(packages, world, name, engine, archive,
                                                                                case):
    """OpenAI and Grok write their opening one message at a time, each after the engine answered the one before, so a
    link can go unheard after the fit while an earlier write waits. Their real serializers name the selected rows each
    write carries, and the host's check (``guard_opening_writes``) runs once, just before the write that carries my held
    source row: the item that is it, or Grok's setup when its instructions restate the history (a system row amid it).
    Here the wire removes the note's link while the write before that one awaits its answer (the archive: as the socket
    comes up). Unheard, that write and every later one never leave and the opening is fitted again; a link that stands,
    or a row a provider of the call already holds (no check at all), is written. No host marker reaches the wire."""
    from contextlib import asynccontextmanager

    from ouroboros.contracts.realtime import RealtimeInput, canonical_json
    from ouroboros.live_context_view import guard_opening_writes
    from ouroboros.llm_messages import project_wire_messages
    from tests.test_held_note_relay import LINK, _connect, _ctx, _note, _said

    _connect(world)
    head = "The fictional kettle page.\n"
    _note(world, "team-page", head, sources=[LINK])
    ctx = _ctx(world)
    canonical = [{"role": "system", "content": "Synthetic host rules."},
                 {"role": "user", "content": "A fictional ordinary row."},
                 *([{"role": "system", "content": "A fictional system row amid the history."}] if archive else [])]
    _said(world, FICTIONAL)
    assert held_note_relay.append_held_changes(ctx, canonical)
    [row] = [row for row in canonical if row.get(HOST_CONTEXT_KIND_KEY) == SOURCE_ROWS_KIND]
    host = SimpleNamespace(ctx=ctx, messages=canonical, _tools_lock=asyncio.Lock())
    host._connection_view = SimpleNamespace(  # what a provider of this call already holds
        _opening_held=frozenset({row[HOST_TEXT_SHA_KEY]} if case == "delivered" else ()), _context_session=None)
    view = SimpleNamespace(_connection_owner=host, messages=list(canonical), ctx=ctx)  # the opening it sealed
    wire_rows = canonical_json(project_wire_messages(canonical))  # as ``input_from_context_plan`` seals it
    sealed = RealtimeInput("synthetic", wire_rows, "[]", 256, "nano", "core", "view")
    due, checks = None, []

    def unlink():
        if case != "standing":
            _note(world, "team-page", head, sources=[])

    class Wire(VoiceWire):
        async def send(self, raw):
            await super().send(raw)
            if len(self.sent) == due:  # the write before the row's goes out and awaits its answer
                unlink()

        @asynccontextmanager
        async def connect(self, model):
            if due == 0:  # the setup itself carries the row
                unlink()
            async with super().connect(model) as socket:
                yield socket

    async def run():
        nonlocal due
        wire = Wire(engine, None)
        session = loaded_provider(name + ":" + engine)["session"](sealed, LiveOptions(), connect=wire.connect,
                                                                  observe=lambda *_: None)
        [due] = [index for index, event in enumerate(session.events) if FICTIONAL in json.dumps(event)]
        assert (due == 0) is archive
        guard_opening_writes(view, session)
        assert session._opening_unproved == ({canonical.index(row)} if case != "delivered" else frozenset())
        check = session._before_opening_write

        async def counted():
            checks.append(len(wire.sent))
            await check()
        session._before_opening_write = counted
        try:
            await session.open()
        except RealtimeSetupError as exc:
            return exc.code, wire, session
        finally:
            await session.close()
        return None, wire, session

    code, wire, session = asyncio.run(run())
    assert wire.closed and checks == ([] if case == "delivered" else [due]), "one check, just before the row's write"
    payload = json.dumps(wire.sent)
    assert all(word not in payload for word in (HOST_TEXT_SHA_KEY, HOST_CONTEXT_KIND_KEY, row[HOST_TEXT_SHA_KEY]))
    if case == "unlinked":
        assert code == "prepared_stale" and wire.sent == session.events[:due], "only the writes before the row's"
        assert FICTIONAL not in payload
    else:
        assert code is None and wire.sent[:len(session.events)] == session.events and FICTIONAL in payload


@pytest.mark.parametrize("heard", [False, True], ids=["unheard", "standing"])
def test_the_host_binds_its_opening_check_to_an_adapter_that_declares_it(host_world, monkeypatch, heard):
    """The host binds its check to an adapter that declares ``checks_rows_at_write`` (``guard_opening_writes``): a link
    that goes unheard after the socket came up, before the write restating my source row, makes that opening stale
    before the write, and the next fit carries only what stands. A link that stands lets the first opening write it."""
    host, owed, unheard, writes = host_world.host, [FICTIONAL], set(), []
    _relay(monkeypatch, host, owed)
    _hearing(monkeypatch, unheard)

    class Restating(Receiver):  # its opening restates the whole selected history in one write, as Gemini's setup
        _before_opening_write, _opening_unproved = None, frozenset()

        async def open(self):
            if not heard and not unheard:  # its socket is up; the link goes unheard before the write
                unheard.add(FICTIONAL)
                owed.clear()
            if self._opening_unproved:  # what it declares: the host's check is its last await before that write
                await self._before_opening_write()
            writes.append(self.selected.messages_json)
            self.opened = True
    made = _receivers(host_world, monkeypatch, Restating)

    async def consume(session):
        assert (FICTIONAL in session.selected.messages_json) is heard

    asyncio.run(host.session(consume, LiveOptions()))
    assert [FICTIONAL in written for written in writes] == [heard], "only the opening still heard wrote anything"
    assert sum(FICTIONAL in session.selected.messages_json for session in made) >= 1, "an opening sealed it"


# --- an adapter that does not ask again at its own writes -----------------------------------------------------------

@pytest.mark.parametrize("shape", ["undeclared", "declared_false", "session_attributes"])
def test_an_adapter_that_declares_no_check_at_its_writes_is_handed_no_fresh_source_row(host_world, monkeypatch, shape):
    """An adapter that does not declare ``checks_rows_at_write`` (one from before it: writable, with every attribute
    today's ``JsonSession`` would give it) could write a buffered source row of mine after its link went unheard. The
    host hands it none that no provider holds and no accepted request carried: its first opening sealed one before the
    adapter was known and is fitted again without it, and room mail, a due offer and an answer's context bring none.
    Those positions stay owed; the note's head, the mail and every other row travel, and no check is bound to it."""
    from ouroboros.live_context_view import copy_held_note_state
    from ouroboros.memory_inventory import membership_facts
    from ouroboros.memory_view import view_room_id
    from ouroboros.realtime_session import JsonSession
    from tests.test_held_note_relay import SOURCE, _connect, _note, _said

    host, world, box, root = host_world.host, (host_world.env, None), [], host_world.env.drive_root
    name = "room:" + view_room_id(host_world.task, host.ctx, root,
                                  project_chat_ids=membership_facts(root).project_chat_ids)
    _connect(world)
    _note(world, "fictional-kettle", "The fictional kettle page.\n", claims=(name,),
          sources=[{"source": SOURCE, "to": name}])
    _said(world, FICTIONAL)

    class Adapter(Retained):
        before_answer_context = None
        if shape == "declared_false":
            checks_rows_at_write = False
        elif shape == "session_attributes":  # inherited, never used by its own writes: no opt-in
            _before_context_write, _before_opening_write = JsonSession._before_context_write, JsonSession._before_opening_write
            _opening_unproved, write_rows, write_opening_rows = (
                JsonSession._opening_unproved, JsonSession.write_rows, JsonSession.write_opening_rows)

    made = _receivers(host_world, monkeypatch, Adapter)
    _mail(monkeypatch, host, box)
    offer = ({"role": "user", "content": "A fictional screen description."},)

    def said(rows, text):
        return [row for row in rows if text in str(row.get("content"))]

    async def consume(session):
        assert FICTIONAL not in session.selected.messages_json and not _stated(host) and not session.sent
        assert "fictional-kettle" in session.selected.messages_json, "the note's head travels in the opening"
        _said(world, LATER)
        box.append([dict(MAIL)])
        assert await host.mailbox() == [MAIL], "the mail travels, with no source row ahead of it"
        assert await host.offer_context_rows(session, offer, lambda: True) == []
        assert await session.before_answer_context() == []
        assert not _stated(host) and not session.sent
        assert getattr(session, "_before_context_write", None) is None
        assert getattr(session, "_before_opening_write", None) is None and not getattr(session, "_opening_unproved", ())
        # Owed still: a request that can carry them is told both.
        trial, rows = copy_held_note_state(host.ctx), list(host.messages)
        assert held_note_relay.append_held_changes(trial, rows) and said(rows, FICTIONAL) and said(rows, LATER)

    asyncio.run(host.session(consume, LiveOptions()))
    assert len(_opened(made)) == 1, "the opening that sealed a source row never opened"
    assert any(FICTIONAL in session.selected.messages_json for session in made), "the first fit sealed it"


def test_an_adoption_hands_an_adapter_that_declares_no_check_no_source_row(host_world, monkeypatch):
    """A prepared successor states nothing until it is adopted, and its adoption's catch-up is a write such an adapter
    may buffer like any other: it brings the note's head and no source row of mine, whose positions stay owed."""
    from ouroboros.live_context_view import copy_held_note_state
    from ouroboros.memory_inventory import membership_facts
    from ouroboros.memory_view import view_room_id
    from tests.test_held_note_relay import SOURCE, _connect, _note, _said

    host, world, root = host_world.host, (host_world.env, None), host_world.env.drive_root
    name = "room:" + view_room_id(host_world.task, host.ctx, root,
                                  project_chat_ids=membership_facts(root).project_chat_ids)
    _connect(world)
    _note(world, "fictional-kettle", "The fictional kettle page.\n", claims=(name,),
          sources=[{"source": SOURCE, "to": name}])
    _said(world, FICTIONAL)
    made = _receivers(host_world, monkeypatch, Retained)

    async def consume(session):
        told = [text for command in session.sent for text in _told(command)]
        assert told and all(not command.respond for command in session.sent), "the catch-up asks for no answer"
        assert any("fictional-kettle" in text for text in told), "the note's head travels in the catch-up"
        assert all(FICTIONAL not in text for text in told) and not _stated(host)
        assert FICTIONAL not in session.selected.messages_json and getattr(session, "_before_context_write", None) is None
        trial, rows = copy_held_note_state(host.ctx), list(host.messages)
        assert held_note_relay.append_held_changes(trial, rows), "owed still: a request that can carry it is told"
        assert any(FICTIONAL in str(row.get("content")) for row in rows)

    async def run():
        lease = await host.prepare_session(LiveOptions())
        try:
            assert not _opened(made)[0].sent and not _stated(host), "a candidate is not the call yet"
            await lease.run(consume)
        finally:
            await lease.close()
    asyncio.run(run())


def test_a_retained_adapter_keeps_the_source_rows_an_answer_or_a_provider_already_took(world):
    """What such an adapter's call already holds is history: a source row a usable answer credited and one its
    provider's delivery record holds stay through the host's boundary read (``_withdrawn``); only the row no request
    carried and no provider holds leaves, its positions owed again. An adapter that declares the check keeps all three
    while their link stands."""
    from ouroboros.live_context_view import _withdrawn
    from tests.test_held_note_relay import LINK, _connect, _ctx, _note, _said

    third = "A fictional neighbour said the kettle is red after all."
    _connect(world)
    _note(world, "team-page", "The fictional kettle page.\n", sources=[LINK])
    ctx, canonical = _ctx(world), []

    def stated(text):
        _said(world, text)
        assert held_note_relay.append_held_changes(ctx, canonical)
        return canonical[-1]

    credited = stated(FICTIONAL)
    _record_synthetic_live_answer(ctx, canonical, lambda rows: rows)
    fresh, taken = stated(LATER), stated(third)
    assert {row[HOST_CONTEXT_KIND_KEY] for row in (credited, fresh, taken)} == {SOURCE_ROWS_KIND}
    session = SimpleNamespace(held_context_rows=rows_for_engine([taken], vision=True, schemas=[]))
    host = SimpleNamespace(ctx=ctx, messages=canonical, _rows_checked_at_write=True,
                           _connection_view=SimpleNamespace(_opening_held=frozenset(), _context_session=session))
    assert _withdrawn(host, canonical) == canonical, "declared: every row whose link stands stays"
    host._rows_checked_at_write = False
    assert _withdrawn(host, canonical) == [row for row in canonical if row is not fresh]
