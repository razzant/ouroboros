"""An item transcription failure does not end the native spoken conversation."""
import asyncio
import copy
from dataclasses import replace

import pytest

from tests._grok_openai_wire import providers as providers, deny_network as deny_network, make
from tests._live_world import host_world as host_world


@pytest.mark.parametrize("outcome", ["failed", "completed"])
def test_input_transcription_finishes_only_its_item_and_speech_continues(providers, outcome):
    async def run():
        adapter, wire = make(providers, "openai")
        try:
            await adapter.open()
            await adapter.receive()
            for item in ("owner", "other"):
                adapter.convert({"type": "input_audio_buffer.speech_started", "item_id": item})
                adapter.convert({"type": "input_audio_buffer.speech_stopped", "item_id": item})
            assert not adapter.renewal_ready
            wire.put({"type": "conversation.item.input_audio_transcription." + outcome,
                      "item_id": "owner", "transcript": "Owner words."})
            events = await adapter.receive()
            assert not any(event.kind == "closed" for event in events)
            assert adapter.input_transcripts == {"other"}
            assert not adapter.renewal_ready and not wire.closed
            if outcome == "completed":
                assert len(events) == 1 and events[0].kind == "caption"
                assert events[0].data["text"] == "Owner words." and events[0].data["final"]
            else:  # no recognized words: an empty final closes the item and invents none
                assert [(event.kind, event.data) for event in events] == [
                    ("caption", {"speaker": "owner", "item_id": "owner", "text": "", "final": True})]

            wire.put({"type": "conversation.item.input_audio_transcription.completed",
                      "item_id": "other", "transcript": "Next words."})
            assert (await adapter.receive())[0].data["text"] == "Next words."
            wire.put({"type": "response.created", "response": {"id": "answer"}})
            assert (await adapter.receive())[0].kind == "response_started"
            wire.put({"type": "response.output_audio.delta", "response_id": "answer",
                      "item_id": "spoken", "delta": "AAA="})
            assert (await adapter.receive())[0].kind == "audio"
            wire.put({"type": "response.output_audio_transcript.done", "item_id": "spoken", "transcript": "Answer."})
            assert (await adapter.receive())[0].kind == "caption"
            wire.put({"type": "response.done", "response": {"id": "answer", "status": "completed"}})
            assert [event.kind for event in await adapter.receive()] == ["response_done"]
            assert adapter.renewal_ready and not wire.closed
        finally:
            await adapter.close()
    asyncio.run(run())


@pytest.mark.parametrize('missing', [None, 'audio_split', 'duration'])
def test_transcription_usage_reaches_shared_ledger_with_its_own_model(providers, host_world, monkeypatch, missing):
    from ouroboros import live_usage, pricing_catalog, usage_accounting as ua

    host = host_world.host
    host.turn.route = replace(host.turn.route, accounting_provider='openai_realtime')
    host._connection_accounting = True
    host.connection_number = 1
    tariff = {'catalog_id': 'gpt-4o-transcribe', 'fetched_at': 'fixture', 'sha256': 'fixture', 'entry': {
        'input_cost_per_token': .002, 'input_cost_per_audio_token': .006, 'output_cost_per_token': .01}}
    def cached_quote(model, *, provider, drive_root, allow_live_fetch):
        assert (model, provider, drive_root, allow_live_fetch) == (
            'gpt-4o-transcribe', 'openai_realtime', host.ctx.drive_root, False)
        return None if missing == 'tariff' else tariff
    monkeypatch.setattr(pricing_catalog, 'get_catalog_quote', cached_quote)
    # live_usage imports the same catalog lookup, so exercise its existing pricing boundary.
    monkeypatch.setattr(live_usage, 'get_catalog_quote', cached_quote)
    monkeypatch.setenv('TOTAL_BUDGET', '0.1')
    raw = {'type': 'tokens', 'input_tokens': 13, 'output_tokens': 9, 'total_tokens': 22,
           'input_token_details': {'text_tokens': 0, 'audio_tokens': 13}}
    if missing == 'audio_split':
        raw['input_token_details'].pop('audio_tokens')
    elif missing == 'duration':
        raw = {'type': 'duration', 'seconds': 3}
    event = {'type': 'conversation.item.input_audio_transcription.completed', 'event_id': 'asr-1',
             'item_id': 'owner-1', 'content_index': 0, 'transcript': 'Owner words.'}
    if missing != 'usage':
        event['usage'] = raw
    adapter, _ = make(providers, 'openai', observe=host.observe)
    with ua.usage_scope(ua.UsageScope(drive_root=host.ctx.drive_root, task_id=host.ctx.task_id,
                                    root_task_id=host.ctx.task_id)):
        caption, = adapter.convert(event)
        assert caption.kind == 'caption' and caption.data['text'] == 'Owner words.'
        # Replay of the item, even with another event id, cannot charge twice.
        adapter.convert({**event, 'event_id': 'duplicate'})
        records = ua.read_usage_records(host.ctx.drive_root)
        assert len(records) == 1
        row = records[0]
        assert row['model'] == 'gpt-4o-transcribe' and row['provider'] == 'openai_realtime'
        assert row['source'] == 'live_transcription_usage' and row['state'] == 'settled'
        assert row['task_id'] == host.ctx.task_id and row['root_task_id'] == host.ctx.task_id
        evidence = row['cost_evidence']
        assert evidence['call_id'] == host.turn.spec.call_id and evidence['connection_key'] == '1'
        assert evidence['item_id'] == 'owner-1' and evidence['content_index'] == 0
        assert evidence['raw_usage'] == ({} if missing == 'usage' else raw)
        assert 'response_key' not in evidence and not host.responses and not host.completed
        if missing is None:
            assert row['cost_usd'] == pytest.approx(.168)
            assert row['cost_coverage'] == 'complete' and not row['cost_final']
            with pytest.raises(ua.BudgetExceeded):
                live_usage.check_live_budget(engine='openai_realtime', model=host.turn.model,
                                             task_id=host.ctx.task_id, drive_root=host.ctx.drive_root)
        else:
            assert row['cost_usd'] is None and row['cost_coverage'] == 'partial'
            assert evidence['unpriced'], 'unknown usage or tariff is never a free transcription'
        # Already-incurred spend is retained even after the limit is exhausted.
        adapter.convert({**event, 'event_id': 'asr-2', 'item_id': 'owner-2'})
        assert len(ua.read_usage_records(host.ctx.drive_root)) == 2
        adapter.convert({**event, 'type': 'response.output_audio_transcript.done', 'item_id': 'spoken'})
        assert len(ua.read_usage_records(host.ctx.drive_root)) == 2, 'output captions have no separate ASR charge'


def test_a_component_sample_without_its_model_still_lands_priced_unknown(host_world):
    """R18 M2: the contract requires the model; a sample without one never ends the call."""
    import json
    from ouroboros import usage_accounting as ua

    host = host_world.host
    host._connection_accounting = True
    host.connection_number = 1
    with ua.usage_scope(ua.UsageScope(drive_root=host.ctx.drive_root, task_id=host.ctx.task_id,
                                    root_task_id=host.ctx.task_id)):
        host.observe('usage', json.dumps({'component': 'input_transcription', 'item_id': 'owner-1',
                                          'usage': {'audio_input_tokens': 3}, 'raw_usage': {}}))
        [row] = ua.read_usage_records(host.ctx.drive_root)
    assert row['source'] == 'live_transcription_usage' and row['model'] == ''
    assert row['cost_usd'] is None and row['cost_evidence']['unpriced'], 'unknown, never free'


# Recorded on 28.11.2026 (probes/languages, gpt-realtime-2.1): the transcription echo carries the whole object with
# "prompt": null added, an omitted language reads back null, and a refusal leaves the session open.
REFUSED_CODE = {"type": "error", "error": {"type": "invalid_request_error", "code": "invalid_value",
    "message": "Invalid value: 'zz'.", "param": "session.audio.input.transcription.language", "event_id": None}}
REFUSED_FIELD = {"type": "error", "error": {"type": "invalid_request_error", "code": "invalid_parameter",
    "message": "The 'languages' parameter is not supported for this model.",
    "param": "session.audio.input.transcription.languages", "event_id": None}}


def language_wire(answer=None, echoed=None):
    from tests._grok_openai_wire import Wire

    class Recorded(Wire):
        def put(self, event):
            if event.get("type") == "session.updated":
                transcription = event["session"].get("audio", {}).get("input", {}).get("transcription")
                if transcription is not None:
                    shaped = {"model": transcription.get("model"), "language": transcription.get("language"), "prompt": None}
                    event = {**event, "session": {**event["session"], "audio": {**event["session"]["audio"], "input": {
                        **event["session"]["audio"]["input"], "transcription": {**shaped, **(echoed or {})}}}}}
            super().put(event)

        async def send(self, raw):
            import json
            event = json.loads(raw)
            if answer is not None and str(event.get("event_id", "")).startswith("languages_"):
                self.sent.append(event)
                refusal = copy.deepcopy(answer)
                if refusal["error"]["code"] == "invalid_value":
                    refusal["error"]["event_id"] = event["event_id"]
                self.put(refusal)
                return
            await super().send(raw)
    return Recorded()


async def opened(providers, wire, languages=()):
    from ouroboros.contracts.live_conversation import LiveOptions
    adapter, wire = make(providers, "openai", LiveOptions(languages=languages), wire=wire)
    await adapter.open()
    assert (await adapter.receive())[0].kind == "ready"
    return adapter


@pytest.mark.parametrize("languages,sent,taken", [
    (("ru-RU",), {"model": "gpt-4o-transcribe", "language": "ru"}, ("ru",)),  # the code sent and echoed
    (("ru-RU", "en-US"), {"model": "gpt-4o-transcribe"}, ()),  # several: the engine detects each utterance
    ((), {"model": "gpt-4o-transcribe"}, ()),
])
def test_languages_change_in_place_alone_on_the_wire_until_echoed(providers, languages, sent, taken):
    from ouroboros.contracts.live_conversation import ContextUpdate

    async def run():
        wire = language_wire()
        adapter = await opened(providers, wire, ("de-DE",))
        try:
            setup = [event for event in wire.sent if event["type"] == "session.update"]
            update = asyncio.create_task(adapter.update_languages(languages))
            await asyncio.sleep(0.01)
            change = wire.sent[-1]
            assert change == {"type": "session.update", "event_id": "languages_1",
                              "session": {"type": "realtime", "audio": {"input": {"transcription": sent}}}}
            assert not adapter.renewal_ready and not update.done()
            await adapter.send(ContextUpdate(({"role": "user", "content": "Room words."},)))
            assert wire.sent[-1] is change, "nothing crosses the update before its echo"
            await adapter.receive()  # the echo
            assert await update == taken
            await adapter.receive()  # the held item's acknowledgement
            assert [event["type"] for event in wire.sent[-2:]] == ["conversation.item.create", "response.create"]
            # Instructions, tools and history are not rewritten: the cached prefix stays as it was set up.
            assert [event for event in wire.sent if event["type"] == "session.update"] == [*setup, change]
            assert not any(event.get("item", {}).get("role") == "system" for event in wire.sent[len(setup) + 2:])
        finally:
            await adapter.close()
    asyncio.run(run())


# A code the transcriber refuses is no longer "nothing applied" (#4446): detection is asked for in place, so
# REFUSED_CODE has its own test below; these two answers still change nothing and go the renewal way.
@pytest.mark.parametrize("answer", [REFUSED_FIELD, "other language echoed"])
def test_a_refused_or_disagreeing_language_update_changes_nothing_and_keeps_the_call(providers, answer):
    async def run():
        wire = language_wire(None if isinstance(answer, str) else answer,
                             echoed={"language": "en"} if isinstance(answer, str) else None)
        adapter = await opened(providers, wire)
        try:
            update = asyncio.create_task(adapter.update_languages(("ru-RU",)))
            await asyncio.sleep(0.01)
            events = await adapter.receive()
            assert not any(event.kind == "closed" for event in events) and not wire.closed
            assert await update is None
            assert adapter.renewal_ready, "the list now goes the renewal way"
        finally:
            await adapter.close()
    asyncio.run(run())


def test_an_error_that_is_not_the_language_updates_stays_fatal(providers):
    from ouroboros.contracts.realtime import RealtimeSetupError

    async def run():
        wire = language_wire({"type": "error", "error": {"type": "server_error", "code": "server_error",
                                                         "param": None, "event_id": None}})
        adapter = await opened(providers, wire)
        try:
            update = asyncio.create_task(adapter.update_languages(("ru-RU",)))
            await asyncio.sleep(0.01)
            with pytest.raises(RealtimeSetupError):
                await adapter.receive()
            update.cancel()
        finally:
            await adapter.close()
    asyncio.run(run())


def test_a_session_not_ready_takes_no_languages(providers):
    async def run():
        adapter, wire = make(providers, "openai")
        assert await adapter.update_languages(("ru-RU",)) is None and not wire.sent
    asyncio.run(run())


@pytest.mark.parametrize("engine", ["openai", "grok"])
def test_a_language_request_cancelled_before_its_write_is_never_sent(providers, engine):
    """The request waits for the context lock; cancelled there, it is withdrawn and nothing is written later."""
    async def run():
        if engine == "openai":
            wire = language_wire()
            adapter = await opened(providers, wire)
        else:
            from tests.test_grok_realtime_events import grok_opened, hint_wire
            wire = hint_wire()
            adapter = await grok_opened(providers, wire)
        try:
            async with adapter.context_lock:
                change = asyncio.create_task(adapter.update_languages(("de-DE",)))
                await asyncio.sleep(.015)
                assert adapter.language_request is not None and not adapter.renewal_ready
                change.cancel()
                await asyncio.gather(change, return_exceptions=True)
            before = len(wire.sent)
            await adapter.advance_context()
            assert wire.sent[before:] == [] and adapter.language_request is None
            assert not adapter.language_update_unanswered and adapter.renewal_ready
            # A second request while one is pending is refused at once; afterwards a new one goes through.
            pending = asyncio.create_task(adapter.update_languages(("ru-RU",)))
            await asyncio.sleep(.01)
            assert adapter.language_update_unanswered
            assert await asyncio.wait_for(adapter.update_languages(("en-US",)), 1) is None
            await adapter.receive()
            assert await asyncio.wait_for(pending, 1) == (("ru",) if engine == "openai" else ("ru-RU",))
        finally:
            await adapter.close()
    asyncio.run(run())


ODD_SHAPES = [{"audio": None}, {"audio": "x"}, {"audio": {"input": None}}, {"audio": {"input": 3}},
              {"audio": {"input": {"transcription": None}}}, {"audio": {"input": {"transcription": []}}}]


@pytest.mark.parametrize("odd", ODD_SHAPES + [None, "x"])
def test_echoes_of_an_unexpected_shape_are_not_confirmed_on_either_adapter(providers, odd):
    """A null or non-object at each step of audio -> input -> transcription reads as "not confirmed" (the renewal
    way), never as a failure of the reader."""
    import importlib
    live = importlib.import_module(providers["openai"].module.__name__ + ".live")
    hint_echoed = providers["grok"].module.hint_echoed
    session = odd if odd is None or isinstance(odd, str) else {"voice": "eve", **odd}
    assert live.echoed_transcription(session) is None or not isinstance(live.echoed_transcription(session), dict)
    for requested in ({"model": "gpt-4o-transcribe", "language": "ru"}, {"model": "gpt-4o-transcribe"}):
        assert live.transcription_echoed(requested, live.echoed_transcription(session)) is False
    assert hint_echoed("ru-RU", session) is False and hint_echoed(None, session) is False


@pytest.mark.parametrize("odd", [None, [], "x"])
def test_an_openai_echo_whose_transcription_is_not_an_object_keeps_the_call(providers, odd):
    """Through the adapter: the language update reads as not applied and the call goes on."""
    async def run():
        wire = language_wire()
        adapter = await opened(providers, wire)
        downstream = wire.events.put_nowait  # after the recorded shaping: only the echo's transcription changes
        def reshape(event):
            if event.get("type") == "session.updated" and adapter.language_update is not None:
                event = copy.deepcopy(event)
                event["session"]["audio"]["input"]["transcription"] = odd
            downstream(event)
        wire.events.put_nowait = reshape
        try:
            update = asyncio.create_task(adapter.update_languages(("ru-RU",)))
            await asyncio.sleep(0.01)
            events = await asyncio.wait_for(adapter.receive(), 2)
            assert not any(event.kind == "closed" for event in events) and not wire.closed
            assert await asyncio.wait_for(update, 1) is None and adapter.renewal_ready
        finally:
            await adapter.close()
    asyncio.run(run())


# --- #4446: a refused code is answered once with detection, never with a broken call (29.11.2026) ---
# Recorded on the wire: invalid_value naming session.audio.input.transcription.language and our event id, the
# session left as it was. At a working call's language change only the transcription setting is asked again;
# at the opening setup the whole setup is sent once more with no code. Everything else keeps the previous
# diagnostics: a refusal of the detection answer, a foreign error, or the same refusal arriving late.


def test_a_refused_code_is_answered_with_detection_in_place_once(providers):
    """#4446, a working call: the transcriber's refusal of the one code an update pinned is asked once more with
    none, alone on the wire, for the same answer. The ordinary path holds: read() hands the benign refusal to the
    session and convert() surfaces nothing to the call, the answer lands only with the echo of the update the
    wire actually applied, and an ordinary supported language applies afterwards."""
    import json
    from ouroboros.contracts.live_conversation import LiveOptions
    from tests._grok_openai_wire import Wire

    class OnceRefused(Wire):
        def __init__(self):
            super().__init__("openai")
            self.refusals = 1

        async def send(self, raw):
            event = json.loads(raw)
            if str(event.get("event_id", "")).startswith("languages_") and self.refusals:
                self.refusals -= 1
                self.sent.append(event)
                refusal = copy.deepcopy(REFUSED_CODE)
                refusal["error"]["event_id"] = event["event_id"]
                self.put(refusal)
                return
            await super().send(raw)

    async def run():
        adapter, wire = make(providers, "openai", LiveOptions(languages=("de-DE",)), wire=OnceRefused())
        await adapter.open()
        assert (await adapter.receive())[0].kind == "ready"
        try:
            refused = asyncio.create_task(adapter.update_languages(("zz-ZZ",)))
            await asyncio.sleep(0.01)
            assert await adapter.receive() == [], "the benign refusal never surfaces to the call"
            assert not refused.done() and not wire.closed, "the answer waits for the retry's echo"
            assert await adapter.receive() == [], "the echo lands as no LiveEvent either"
            assert await refused == () and adapter.renewal_ready, "detection, in place: no renewal"
            changes = [event for event in wire.sent if event["type"] == "session.update"
                       and str(event.get("event_id", "")).startswith("languages_")]
            assert [change["event_id"] for change in changes] == ["languages_1", "languages_2"]
            assert changes[0]["session"]["audio"]["input"]["transcription"] == {
                "model": "gpt-4o-transcribe", "language": "zz"}
            assert changes[1]["session"]["audio"]["input"]["transcription"] == {"model": "gpt-4o-transcribe"}
            assert wire.refusals == 0, "exactly one correction, and only the refused code earned it"
            supported = asyncio.create_task(adapter.update_languages(("en-US",)))
            await asyncio.sleep(0.01)
            await adapter.receive()  # the echo
            assert await supported == ("en",)
            assert [event for event in wire.sent if event["type"] == "session.update"
                    and str(event.get("event_id", "")).startswith("languages_")][-1][
                        "session"]["audio"]["input"]["transcription"] == {
                "model": "gpt-4o-transcribe", "language": "en"}
        finally:
            await adapter.close()
    asyncio.run(run())


def test_a_refusal_of_the_detection_retry_keeps_the_previous_renewal_way(providers):
    """#4446: the retry asks with no code, so a refusal of it is not a code refusal; the answer stays the
    previous one -- nothing applied, the list renews at the next quiet moment."""
    import json
    from ouroboros.contracts.live_conversation import LiveOptions
    from tests._grok_openai_wire import Wire

    class AlwaysRefused(Wire):
        async def send(self, raw):
            event = json.loads(raw)
            if str(event.get("event_id", "")).startswith("languages_"):
                self.sent.append(event)
                refusal = copy.deepcopy(REFUSED_CODE)
                refusal["error"]["event_id"] = event["event_id"]
                self.put(refusal)
                return
            await super().send(raw)

    async def run():
        adapter, wire = make(providers, "openai", LiveOptions(languages=("de-DE",)), wire=AlwaysRefused())
        await adapter.open()
        assert (await adapter.receive())[0].kind == "ready"
        try:
            update = asyncio.create_task(adapter.update_languages(("ru-RU",)))
            await asyncio.sleep(0.01)
            assert await adapter.receive() == []  # the code refusal: detection is asked for
            assert await adapter.receive() == []  # the retry is refused too: nothing applied
            assert await update is None and adapter.renewal_ready, "the list goes the renewal way, as before"
            assert [event["event_id"] for event in wire.sent if event["type"] == "session.update"
                    and str(event.get("event_id", "")).startswith("languages_")] == ["languages_1", "languages_2"]
        finally:
            await adapter.close()
    asyncio.run(run())


def test_the_setup_refusal_of_the_only_recorded_code_opens_the_call_detecting(providers):
    """#4446, start of the call: the transcriber's refusal of the setup's one code, while its answer is still
    pending, is asked once more with no code; the echo confirms detection, the call opens ready, and the saved
    list stays untouched for the next call. Before, this refusal ended the call before it ever opened."""
    import json
    from ouroboros.contracts.live_conversation import LiveOptions
    from tests._grok_openai_wire import Wire

    class RefusedAtSetup(Wire):
        async def send(self, raw):
            event = json.loads(raw)
            if event.get("event_id") == "setup_session" and event.get("type") == "session.update":
                self.sent.append(event)
                refusal = copy.deepcopy(REFUSED_CODE)
                refusal["error"]["event_id"] = event["event_id"]
                self.put(refusal)
                return
            await super().send(raw)

    async def run():
        adapter, wire = make(providers, "openai", LiveOptions(languages=("ru-RU",)), wire=RefusedAtSetup())
        try:
            await adapter.open()
            assert adapter.ready and (await adapter.receive())[0].kind == "ready"
            updates = [event for event in wire.sent if event["type"] == "session.update"]
            assert [update.get("event_id") for update in updates] == [
                "setup_session", "setup_session_unpinned", None], "one corrective setup, then the ordinary VAD update"
            assert updates[1]["session"]["audio"]["input"]["transcription"] == {"model": "gpt-4o-transcribe"}
            assert adapter.recognition_held == (), "the echo confirmed detection, so recognition holds it"
            assert tuple(adapter.options.languages) == ("ru-RU",), "the saved choice stays for the next call"
            assert len([event for event in wire.sent if event["type"] == "conversation.item.create"]) == 1, \
                "the setup's selected items still open after the correction"
        finally:
            await adapter.close()
        assert wire.closed
    asyncio.run(run())


def test_a_setup_refusal_arriving_late_is_fatal_and_never_retried(providers):
    """#4446: only the pending setup's own refusal earns the one retry. The same error shape arriving after the
    setup echo was accepted keeps the previous fatal diagnostics, and the accepted setup is never sent again."""
    import json
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.contracts.realtime import RealtimeSetupError
    from tests._grok_openai_wire import Wire

    class LateRefusal(Wire):
        async def send(self, raw):
            event = json.loads(raw)
            if event.get("type") == "conversation.item.create":  # the setup echo was accepted first
                refusal = copy.deepcopy(REFUSED_CODE)
                refusal["error"]["event_id"] = "setup_session"
                self.put(refusal)
            await super().send(raw)

    async def run():
        adapter, wire = make(providers, "openai", LiveOptions(languages=("ru-RU",)), wire=LateRefusal())
        try:
            with pytest.raises(RealtimeSetupError) as info:
                await adapter.open()
            assert info.value.code == "provider_error"
            assert adapter.ready is False and adapter.recognition_held is None
            assert [event.get("event_id") for event in wire.sent
                    if event["type"] == "session.update"] == ["setup_session"], "the accepted setup is never retried"
        finally:
            await adapter.close()
    asyncio.run(run())


def test_a_refusal_of_the_unpinned_setup_keeps_the_previous_diagnostics(providers):
    """#4446: the one corrective setup is asked with no code; a refusal of that too -- the auto answer -- is not
    a code refusal and keeps the previous fatal diagnostics: the call never opens on it."""
    import json
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.contracts.realtime import RealtimeSetupError
    from tests._grok_openai_wire import Wire

    class RefusedTwice(Wire):
        async def send(self, raw):
            event = json.loads(raw)
            if event.get("type") == "session.update" and str(event.get("event_id", "")).startswith("setup"):
                self.sent.append(event)
                refusal = copy.deepcopy(REFUSED_CODE)
                refusal["error"]["event_id"] = event["event_id"]
                self.put(refusal)
                return
            await super().send(raw)

    async def run():
        adapter, wire = make(providers, "openai", LiveOptions(languages=("ru-RU",)), wire=RefusedTwice())
        try:
            with pytest.raises(RealtimeSetupError) as info:
                await adapter.open()
            assert info.value.code == "provider_error"
            assert adapter.ready is False and adapter.recognition_held is None
            assert [event.get("event_id") for event in wire.sent
                    if event["type"] == "session.update"] == [
                "setup_session", "setup_session_unpinned"], "one correction only; no third ask"
        finally:
            await adapter.close()
    asyncio.run(run())
