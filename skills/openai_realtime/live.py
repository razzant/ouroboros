"""OpenAI Realtime audio/tool session, sharing the measured initial layout.

Wire: https://developers.openai.com/api/docs/guides/realtime-conversations
Read 2026-10-21. Automatic truncation stays disabled. Only a playback-correlated
host interruption may truncate newly generated audio; seeded input is immutable.
"""
from __future__ import annotations

import base64
import asyncio
import json
import re
from dataclasses import replace

from ouroboros.contracts.live_conversation import Audio, ContextUpdate, Interrupt, LiveEvent, Respond, ToolOutputs, Video
from ouroboros.contracts.realtime import RealtimeSetupError, canonical_json
from ouroboros.realtime_session import JsonSession
from ouroboros.realtime_item_echo import item_matches
from . import _OUTPUT_FIELD_MAX, _tools, _usage, layout


def items(message):
    """Native tool history/results and images; text uses the measured fragmenter."""
    role = message.get("role")
    if role == "tool":
        if not isinstance(message.get("content"), str) or not message.get("tool_call_id"):
            raise RealtimeSetupError("tool_result", "OpenAI tool output must be text with its call id")
        return [{"type": "function_call_output", "call_id": message["tool_call_id"], "output": message["content"]}]
    calls = message.get("tool_calls", [])
    clean = {key: value for key, value in message.items() if key != "tool_calls"}
    content = clean.get("content")
    result = []
    if content or not calls:
        parts = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
        for part in parts:
            if part.get("type") == "image_url" and role == "user":
                url = part["image_url"]
                result.append({"type": "message", "role": role, "content": [
                    {"type": "input_image", "image_url": url["url"] if isinstance(url, dict) else url}]})
            elif part.get("type") == "text" and isinstance(part.get("text"), str):
                text = part["text"]
                for start in range(0, len(text), 256000) or (0,):
                    result.append({"type": "message", "role": role, "content": [{
                        "type": "output_text" if role == "assistant" else "input_text", "text": text[start:start + 256000]}]})
            else:
                raise RealtimeSetupError("content", "OpenAI cannot map this block without loss")
    for call in calls:
        function = call["function"]
        result.append({"type": "function_call", "call_id": call["id"], "name": function["name"],
                       "arguments": function["arguments"]})
    if role not in {"system", "user", "assistant"}:
        raise RealtimeSetupError("role", "unsupported OpenAI history role")
    return result


def transcription(languages):
    """Input transcription for setup and for an in-place update alike. gpt-4o-transcribe takes one ISO-639-1 code; with
    several recorded languages it gets none and detects each utterance itself: on 28.11.2026 a pinned code that was not
    the one spoken translated the speech into it (en on Russian), and detection was never worse than the best pin."""
    config = {"model": "gpt-4o-transcribe"}
    if len(languages) == 1:
        config["language"] = languages[0].split("-")[0].lower()
    return config


def echoed_transcription(session):
    """audio -> input -> transcription of an echo; a step that is null or not an object reads as absent, never fails."""
    for key in ("audio", "input", "transcription"):
        session = session.get(key) if isinstance(session, dict) else None
    return session


def transcription_echoed(requested, echoed):
    # The echo carries the whole object with "prompt": null added; an omitted language reads back null.
    return isinstance(echoed, dict) and all(echoed.get(key) == requested.get(key) for key in ("model", "language"))


def _at(event, key):
    """Where VAD put a speech boundary on the audio this connection appended (ms), when the event says."""
    value = event.get(key)
    return {"audio_ms": value} if type(value) in (int, float) and value >= 0 else {}


def code_refused(error, event_id, config):
    """The transcriber's refusal of the one code our event ``event_id`` pinned (#4446). Recorded 28.11.2026 for an
    invalid code: invalid_value naming this field and our event id, the session left as it was. The transcriber takes a
    fixed set of codes that a valid recorded tag (bn-BD, nb-NO) can miss; only this answer is asked again, once, with no
    code, so recognition detects each utterance as with several languages."""
    return ("language" in config and error.get("code") == "invalid_value"
            and error.get("param") == "session.audio.input.transcription.language" and error.get("event_id") == event_id)


class OpenAISession(JsonSession):
    silent_context_updates = True
    # ``LiveSession``: every write that carries a host-marked row, or a part of one, goes through ``_write_opening`` or
    # ``_write_rows``.
    checks_rows_at_write = True
    def __init__(self, selected, options, *, connect, observe):
        super().__init__(selected, options, connect=connect, observe=observe)
        messages = json.loads(selected.messages_json)
        places = [(place,) for place in range(len(messages))]  # the selected row each message is, for ``opening_rows``
        additions = [options.instructions] if options.instructions else []
        if len(options.languages) > 1:
            additions.append("Speech recognition here takes one language at a time, so with several recorded it "
                             "detects the language of each utterance itself.")
        if additions:
            position = 0
            while position < len(messages) and messages[position]["role"] == "system":
                position += 1
            messages.insert(position, {"role": "system", "content": "\n\n".join(additions)})
            places.insert(position, ())  # the call's own note is no selected row
        # The first system block remains the measured setup layout; all following
        # native items retain their order, tool ids and full text.
        first = replace(selected, messages_json=canonical_json(messages[:1]))
        events, _ = layout(first)
        # The selected rows each opening write carries, by its place in ``events`` (``_write_opening``).
        self.opening_rows = [places[0]] * len(events)
        for message, place in zip(messages[1:], places[1:]):
            for item in items(message):
                index = len(events)
                item = {**item, "id": f"setup_item_{index}"}
                events.append({"type": "conversation.item.create", "event_id": f"setup_event_{index}",
                    "previous_item_id": events[-1].get("item", {}).get("id", "root"), "item": item})
                self.opening_rows.append(place)
        session = events[0]["session"]
        session["output_modalities"] = ["audio"]
        allowance = selected.output_allowance_tokens
        session["max_output_tokens"] = allowance if allowance <= _OUTPUT_FIELD_MAX else "inf"
        # "inf" selects the model maximum, not the host's allowance or an
        # unlimited response. Only the host's dated route evidence can name it.
        self.output_bound_tokens = options.model_output_bound_tokens
        if session["max_output_tokens"] != "inf":
            self.output_bound_tokens = (min(allowance, self.output_bound_tokens)
                                        if self.output_bound_tokens is not None else allowance)
        session["audio"] = {"input": {"format": {"type": "audio/pcm", "rate": 24000},
            "transcription": transcription(options.languages), "turn_detection": None},
            "output": {"format": {"type": "audio/pcm", "rate": 24000}}}
        self.turn_detection = {"type": "server_vad", "create_response": False,
                               "interrupt_response": options.interruptions,
                               "silence_duration_ms": {"short": 300, "normal": 500, "long": 1000}[options.pause]}
        if options.thinking:
            session["reasoning"] = {"effort": options.thinking}
        if options.voice:
            session["audio"]["output"]["voice"] = options.voice
        self.events = events
        self.wire = {"model": selected.model, "input_sha256": selected.sha256, "events": events}
        self.pending = []
        self.text = {}
        self.responses = set()
        self.cancelled = set()
        self.pending_cancel = ""
        self.tools = tuple(json.loads(selected.tools_json))
        self.active_response = ""
        self.truncations = {}
        self.source_images, self.requested_deletions = {}, set()
        self.number = 0
        self.outstanding = {}
        self.tool_update = None
        # A recognition-language change: requested (config, tags it applies, future), then sent with its event id.
        self.language_request = self.language_update = None
        self.language_number = 0
        # The whole setup sent once more with no code after the transcriber refused its one (#4446); once that echo
        # confirms detection, what recognition holds instead of the list it opened with (the call records it).
        self.unpinned_setup = self.recognition_held = None
        # True only while open() awaits the setup session.update's own answer: an already accepted, late or foreign
        # error is never that refusal and never earns the one retry (#4446).
        self.setup_pending = False
        self.context_queue = []
        # A queued row whose earlier items went and whose next one waits for an answer to end: the row itself and
        # that item's place (``write_host_rows``).
        self.row_from = None
        self.context_lock = asyncio.Lock()
        self.response_requested = self.want_response = self.speech_active = False
        self.before_answer_context = None
        self.ordinary_answer = False
        self.cancel_now = ""  # an answer the server opened while the owner was speaking
        self.answer_failed = False  # a failed answer ends this connection: nothing more is written on it
        self.waiting_tools = set()
        self.input_transcripts, self.output_transcripts = set(), set()
        self.item_responses = {}  # output item -> the response it belongs to
        self.transcribed = set()
        self.ready = False

    @property
    def renewal_ready(self):
        # The feature separately waits for playback ACKs and its caption writer.
        return self.ready and not (self.speech_active or self.input_transcripts or self.output_transcripts
            or self.active_response or self.response_requested or self.want_response or self.context_queue
            or self.outstanding or self.tool_update is not None or self.waiting_tools or self.truncations
            or self.requested_deletions or self.language_request is not None or self.language_update is not None)

    @property
    def input_pending(self):
        return self.speech_active or bool(self.input_transcripts)

    def final_captions(self):
        events = [LiveEvent("caption", {"speaker": "ouroboros", "item_id": item, "text": text,
                  "final": True, "replace": True, "incomplete": True}) for item, text in self.text.items() if text]
        self.text.clear()
        return events

    async def open(self):
        await self.connect_wire()
        # The largest single message of the opening is the first thing this socket shows about its line.
        largest = max(self.events, key=lambda event: len(canonical_json(event)), default=None)
        for index, outgoing in enumerate(self.events):  # every event is written and its answer checked
            self.setup_pending = outgoing is self.events[0]
            # An event nothing paired with its rows is written like any other; which rows it carries is not known.
            carried = self.opening_rows[index] if index < len(self.opening_rows) else None
            await self._write_opening(outgoing, carried, measured=outgoing is largest)
            while True:
                event = await self.read()
                kind = event.get("type")
                if kind == "error":  # read() passes only the pending setup's refused code as benign (#4446)
                    if self.unpinned_setup is None:  # not the pending setup's refusal: previous fatal diagnostics
                        raise RealtimeSetupError("provider_error",
                                                 "provider refused a live event; see the task evidence")
                    outgoing = self.unpinned_setup
                    await self._write_opening(outgoing, carried)  # the one retry is its own write of the same rows
                    continue
                if kind == "session.updated" and outgoing["type"] == "session.update":
                    actual, expected = event.get("session", {}), outgoing["session"]
                    for field in ("instructions", "tools", "truncation", "output_modalities", "max_output_tokens"):
                        if actual.get(field) != expected[field]:
                            raise RealtimeSetupError("session_mismatch", f"OpenAI changed {field}")
                    if actual.get("audio", {}).get("input", {}).get("turn_detection") is not None:
                        raise RealtimeSetupError("session_mismatch", "OpenAI started VAD before complete setup")
                    if outgoing is self.unpinned_setup:  # detection holds only once the echo says so
                        if not transcription_echoed(expected["audio"]["input"]["transcription"],
                                                    echoed_transcription(actual)):
                            raise RealtimeSetupError("session_mismatch", "OpenAI changed transcription")
                        self.recognition_held = ()
                    self.setup_pending = False  # the setup's answer arrived: no later error can retry it
                    break
                if kind == "conversation.item.done" and outgoing.get("item", {}).get("id") == event.get("item", {}).get("id"):
                    actual, sent = event["item"], outgoing["item"]
                    if not item_matches(sent, actual):
                        raise RealtimeSetupError("item_mismatch", "OpenAI changed selected input")
                    expected = outgoing["previous_item_id"]
                    if event.get("previous_item_id") not in ({None, "root"} if expected == "root" else {expected}):
                        raise RealtimeSetupError("item_order", "OpenAI changed selected item order")
                    break
                if kind and (kind.startswith("response.") or kind in {"conversation.item.deleted", "conversation.item.truncated"}):
                    raise RealtimeSetupError("setup_mutated", "OpenAI responded or changed input before setup completed")
        await self.write({"type": "session.update", "session": {"type": "realtime", "audio": {"input": {
            "turn_detection": self.turn_detection}}}})
        while True:
            event = await self.read()
            if event.get("type") == "session.updated":
                effective = event.get("session", {})
                if effective.get("truncation") != "disabled":
                    raise RealtimeSetupError("session_mismatch", "OpenAI enabled truncation")
                self.check_output_bound(effective)
                self.check_turn_detection(effective)
                break
            if event.get("type", "").startswith("response.") or event.get("type") in {"conversation.item.deleted", "conversation.item.truncated"}:
                raise RealtimeSetupError("setup_mutated", "OpenAI responded or changed input before setup completed")
        self.ready = True
        await self.advance_context()
        self.pending.append(LiveEvent("ready", {"input_rate": 24000, "output_rate": 24000, "vision": True}))

    async def _write_opening(self, payload, positions, *, measured=False):
        """One opening write of the selected rows at ``positions`` (None: not known). Where the host guards one of
        them, its check runs inside that write, as the last await before it (``JsonSession.write_opening_rows``); a
        host without that method checked the opening before this connection opened."""
        checked = getattr(self, "write_opening_rows", None)
        if checked is None:
            return await (self.write_opening if measured else self.write)(payload)
        return await checked(payload, positions, measured=measured)

    async def _write_rows(self, rows, build, *, picture=False, still=None):
        """One write of host ``rows`` from a queued update or an answer's context, built by ``build(kept)`` from the
        rows that go (None: nothing is written); returns the rows written. The rows the host marked are read again
        inside the write, as the last await before it, and ``still()`` after that read: None when it no longer holds
        (``JsonSession.write_rows``). A host without that method marked none it had not read when it handed them over."""
        checked = getattr(self, "write_rows", None)
        if checked is not None:
            return await checked(rows, build, picture=picture, still=still)
        payload = build(rows)
        if payload is None:
            return ()
        await (self.write_picture if picture else self.write)(payload)
        return rows

    async def receive(self):
        if self.pending:
            events, self.pending = self.pending, []
            return events
        events = self.convert(await self.read())
        if self.answer_failed:
            return events  # its receipt and safe reason reach the host before anything could be written
        if self.cancel_now:
            rid, self.cancel_now = self.cancel_now, ""
            self.pending_cancel = rid
            await self.write({"type": "response.cancel", "response_id": rid, "event_id": "cancel_" + rid})
        await self.advance_context()
        return events

    @property
    def language_update_unanswered(self):
        """A recognition-language update was written and its answer has not arrived: only this connection's
        retirement releases what waits behind it (#4426)."""
        return self.language_update is not None

    async def update_languages(self, languages):
        """Change recognition in place: the tags it takes from now on (() = it detects each utterance), or None when the
        engine refused or echoed something else. Instructions, tools and history are untouched, so the cached prefix
        stays cached (28.11.2026: the next response read 31,488 of 31,635 input tokens from the cache, as without it)."""
        if not self.ready or self.language_request is not None or self.language_update is not None:
            return None
        tags = tuple(languages)
        config = transcription(tags)  # the receipt names what the wire took: the primary code it sends and echoes
        taken = (config["language"],) if "language" in config else ()
        request = (config, taken, asyncio.get_running_loop().create_future())
        self.language_request = request
        try:  # a request cancelled before it was written is withdrawn, never sent later
            await self.advance_context()
            return await request[2]
        finally:
            if self.language_request is not None and self.language_request[2] is request[2]:  # or its one retry
                self.language_request = None
            if not request[2].done():
                request[2].cancel()

    def language_refused(self, error):
        """28.11.2026: an invalid code is refused naming our event id; an unsupported field names none, only its param.
        A code the transcriber does not take is asked once more with none, alone on the wire, for the same answer."""
        pending = self.language_update
        if pending is None or not (error.get("event_id") == pending[0] or error.get("event_id") is None
                                   and str(error.get("param", "")).startswith("session.audio.input.transcription")):
            return False
        self.language_update = None
        if pending[3].done():
            return True
        if code_refused(error, pending[0], pending[1]):
            self.language_request = (transcription(()), (), pending[3])  # the next advance_context writes it
        else:
            pending[3].set_result(None)
        return True

    def is_benign_error(self, event):
        error = event.get("error")
        if event.get("type") != "error" or not isinstance(error, dict):
            return False
        if self.language_refused(error):
            return True  # the session keeps its previous recognition: detection is asked for, or the call renews
        setup = self.events[0]
        # setup_pending, not "not ready": the refusal must answer the setup update open() is still waiting for;
        # ready stays false through items and VAD, where an already accepted or late error is fatal as before.
        if self.setup_pending and self.unpinned_setup is None and code_refused(
                error, setup["event_id"], setup["session"]["audio"]["input"]["transcription"]):
            audio = setup["session"]["audio"]
            self.unpinned_setup = {**setup, "event_id": setup["event_id"] + "_unpinned", "session": {
                **setup["session"], "audio": {**audio, "input": {**audio["input"], "transcription": transcription(())}}}}
            return True  # open() sends the refused setup again whole, with no code, and checks it as any setup
        if (not self.pending_cancel or error.get("code") != "response_cancel_not_active"
                or error.get("event_id") not in (None, "cancel_" + self.pending_cancel)
                or error.get("response_id") not in (None, self.pending_cancel)
                or event.get("response_id") not in (None, self.pending_cancel)):
            return False
        # The probe's error has no client event id and follows response.done.
        # Allow one such reply to our cancel, only until the next response starts.
        self.pending_cancel = ""
        return True

    def check_output_bound(self, effective):
        if effective.get("max_output_tokens") != self.events[0]["session"]["max_output_tokens"]:
            raise RealtimeSetupError("session_mismatch", "OpenAI changed max_output_tokens")

    def check_turn_detection(self, effective):
        actual = effective.get("audio", {}).get("input", {}).get("turn_detection", {})
        if not isinstance(actual, dict) or any(actual.get(k) != v for k, v in self.turn_detection.items()):
            raise RealtimeSetupError("session_mismatch", "OpenAI changed turn_detection")

    async def advance_context(self):
        """Only this provider owns the ordering of item ACKs and responses."""
        async with self.context_lock:
            if not self.context_may_write():
                return
            if self.language_request is not None:
                # Its own session.update, alone on the wire until echoed (as a tool update): its echo is unambiguous.
                config, applied, done = self.language_request
                self.language_request = None
                if not done.done():
                    self.language_number += 1
                    self.language_update = (f"languages_{self.language_number}", config, applied, done)
                    await self.write({"type": "session.update", "event_id": self.language_update[0], "session": {
                        "type": "realtime", "audio": {"input": {"transcription": config}}}})
                    return
            while self.context_queue and not self.outstanding and self.tool_update is None:
                command = self.context_queue.pop(0)
                # Every row is mapped before the first write: one this adapter cannot carry writes nothing.
                outgoing = [(message, items(message)) for message in command.messages]
                if isinstance(command, ToolOutputs) and command.tools != self.tools:
                    self.tools = command.tools
                    self.tool_update = _tools(list(command.tools))
                    await self.write({"type": "session.update", "session": {"type": "realtime", "tools": self.tool_update}})
                written, waiting = await self.write_host_rows(outgoing)
                self.ordinary_answer |= isinstance(command, ToolOutputs) and any(
                    item["type"] == "function_call_output" and item["call_id"] not in command.silent for item in written)
                self.want_response |= (not isinstance(command, ContextUpdate) or command.respond) and any(item["type"] != "function_call_output" or
                    not isinstance(command, ToolOutputs) or item["call_id"] not in command.silent for item in written)
                if waiting:  # an answer began during the host's read: they go first once it has ended
                    self.context_queue.insert(0, replace(command, messages=waiting))
                    return
            if self.answer_may_start():
                if self.ordinary_answer:
                    self.ordinary_answer = False  # ACKs must not request another read for this same answer
                    rows = await self.before_answer_context() if self.before_answer_context else ()
                    _, waiting = await self.write_host_rows([(message, items(message)) for message in rows])
                    if waiting:
                        self.context_queue.insert(0, ContextUpdate(waiting, respond=False))
                    # The read awaited: speech, a queued update or a server answer may have come meanwhile. The answer
                    # stays owed (want_response) for the boundary that ends that, as before the read.
                    if self.outstanding or not self.answer_may_start():
                        return
                self.want_response, self.response_requested = False, True
                await self.write({"type": "response.create"})

    def context_may_write(self):
        return (self.ready and not self.answer_failed and not self.active_response and not self.response_requested
                and not self.outstanding and self.tool_update is None and self.language_update is None)

    def answer_may_start(self):
        """This adapter's own conditions for writing ``response.create`` now."""
        return (self.want_response and self.ready and not self.answer_failed and not self.active_response
                and not self.response_requested and not self.context_queue and not self.outstanding
                and self.tool_update is None and self.language_update is None and not self.speech_active
                and not self.waiting_tools)

    async def write_host_rows(self, outgoing):
        """Caller holds context_lock. Each host row's items in order, the row recorded (``hold_context``) right after
        its own last write: a later write that fails keeps that receipt. A row the host marked is read again inside
        the write of every item that carries it (``_write_rows``): text past 256,000 characters goes as several items,
        each its own awaited write. An item the host withdrew there is not written, the row's later items are not
        tried and the row is not recorded; an item of it that went before stays one written item, never a row. Returns
        the items written and the rows that wait: a row the host still allows whose read met an answer begun
        meanwhile, with every row after it. That row goes on from the item that waited (``row_from``), never from its
        first again."""
        written = []
        for index, (message, mapped) in enumerate(outgoing):
            start = 0
            if self.row_from is not None and self.row_from[0] is message:
                start, self.row_from = self.row_from[1], None
            for place in range(start, len(mapped)):
                item = mapped[place]
                if item["type"] == "function_call_output":
                    self.waiting_tools.discard(item["call_id"])
                went = await self.create_host_item(item, source=message.get("_call_frame_source", ""), row=message)
                if went is None:
                    self.row_from = (message, place)
                    return written, tuple(row for row, _ in outgoing[index:])
                if not went:
                    break
                written.append(item)
            else:
                self.hold_context([message])
        return written, ()

    async def create_host_item(self, item, *, source="", row=None):
        # Caller holds context_lock. Only explicitly source-labelled host images
        # replace one another; ordinary history and legacy Video commands stay intact.
        # ``row``: the host row this item carries, whole or in part (a camera frame has none). Nothing was written
        # and no echo is awaited when the host withdrew that row at this write (False) or an answer began during its
        # read (None).
        image = any(part.get("type") == "input_image" for part in item.get("content", []))
        previous = self.source_images.get(source) if source and image else None
        if previous:
            self.requested_deletions.add(previous)
            await self.write({"type": "conversation.item.delete", "item_id": previous})
        self.number += 1
        item = {**item, "id": f"host_item_{self.number}"}
        self.outstanding[item["id"]] = item
        if source and image:
            self.source_images[source] = item["id"]
        payload = {"type": "conversation.item.create", "item": item}
        if row is None:
            await (self.write_picture if image else self.write)(payload)
            return True
        kept = await self._write_rows((row,), lambda kept: payload if kept else None, picture=image,
                                      still=lambda: not self.active_response and not self.answer_failed)
        if not kept:
            self.outstanding.pop(item["id"], None)
        return None if kept is None else bool(kept)

    def convert(self, event):
        kind, item = event.get("type", ""), event.get("item_id", "")
        if kind == "session.updated":
            actual = event.get("session", {})
            if actual.get("truncation") != "disabled":
                raise RealtimeSetupError("provider_truncation", "OpenAI changed truncation policy")
            self.check_output_bound(actual)
            self.check_turn_detection(actual)
            if self.tool_update is not None:
                if actual.get("tools") != self.tool_update:
                    raise RealtimeSetupError("tools_mismatch", "OpenAI changed the ordinary tool catalog")
                self.tool_update = None
            elif self.language_update is not None:
                _, config, applied, done = self.language_update
                self.language_update = None
                taken = transcription_echoed(config, echoed_transcription(actual))
                if not done.done():
                    done.set_result(applied if taken else None)
        if kind == "conversation.item.done":
            actual = event.get("item", {})
            sent = self.outstanding.pop(actual.get("id"), None)
            if sent and not item_matches(sent, actual):
                raise RealtimeSetupError("item_mismatch", "OpenAI changed host context or tool output")
        if kind == "conversation.item.deleted":
            if item not in self.requested_deletions:
                raise RealtimeSetupError("provider_truncation", "OpenAI deleted conversation input")
            self.requested_deletions.remove(item)
            self.outstanding.pop(item, None)
        if kind == "conversation.item.truncated":
            if self.truncations.pop(item, None) != event.get("audio_end_ms"):
                raise RealtimeSetupError("provider_truncation", "unrequested OpenAI truncation")
        if kind == "response.created":
            self.pending_cancel = ""
            self.response_requested = False
            self.active_response = event["response"]["id"]
            if self.speech_active and self.options.interruptions:
                # 27.10 (383ca566): our response.create crossed the owner's next words. VAD cancels only a
                # response that exists when speech starts, so this one would talk over him. Its audio is
                # never played; the commit that ends his turn asks for the answer again.
                self.cancelled.add(self.active_response)
                self.cancel_now = self.active_response
            return [LiveEvent("response_started", {"response_id": self.active_response})]
        if kind == "input_audio_buffer.speech_started":
            self.speech_active = True
            self.input_transcripts.add(item)
            if self.options.interruptions and self.active_response:
                # interrupt_response=true makes VAD cancel before notifying us.
                # Keep the response active until its final usage receipt arrives.
                self.cancelled.add(self.active_response)
            return ([LiveEvent("input_started", {**({"item_id": item} if item else {}), **_at(event, "audio_start_ms")})]
                    + ([LiveEvent("speech_started", {"item_id": item})] if self.options.interruptions else []))
        if kind == "input_audio_buffer.speech_stopped":
            self.speech_active = False
            return [LiveEvent("input_done", _at(event, "audio_end_ms"))]
        if kind == "input_audio_buffer.committed":
            self.input_transcripts.add(item)
            self.want_response = self.ordinary_answer = True
        if kind == "response.output_audio.delta":
            self.output_transcripts.add(item)
            self.item_responses[item] = event.get("response_id") or self.active_response
            if self.item_responses[item] in self.cancelled:
                return []
            return [LiveEvent("audio", {"item_id": item, "rate": 24000,
                "pcm": base64.b64decode(event["delta"], validate=True)})]
        if kind == "response.output_audio_transcript.delta":
            self.output_transcripts.add(item)
            self.item_responses[item] = event.get("response_id") or self.item_responses.get(item) or self.active_response
            self.text[item] = self.text.get(item, "") + event["delta"]
            return [LiveEvent("caption", {"speaker": "ouroboros", "item_id": item, "text": event["delta"], "final": False})]
        if kind in {"response.output_audio_transcript.done", "conversation.item.input_audio_transcription.completed"}:
            speaker = "ouroboros" if kind.startswith("response.") else "owner"
            if speaker == "owner":
                key = (item, event.get("content_index", 0))
                if key not in self.transcribed:
                    raw = event.get("usage") or {}
                    details = raw.get("input_token_details") or {}
                    usage = {"image_input_tokens": 0, "video_input_tokens": 0, "audio_output_tokens": 0,
                             "cached_input_tokens": 0, "thinking_tokens": 0}
                    if raw.get("type") == "tokens":
                        usage.update({axis: value for axis, value in {
                            "text_input_tokens": details.get("text_tokens"),
                            "audio_input_tokens": details.get("audio_tokens"),
                            "text_output_tokens": raw.get("output_tokens"),
                        }.items() if type(value) is int and value >= 0})
                    self.observe("usage", canonical_json({"component": "input_transcription",
                        "model": self.events[0]["session"]["audio"]["input"]["transcription"]["model"],
                        "item_id": item, "content_index": key[1], "event_id": event.get("event_id"),
                        "usage": usage, "raw_usage": raw}))
                    self.transcribed.add(key)
            text = event.get("transcript", self.text.pop(item, ""))
            self.text.pop(item, None)
            (self.output_transcripts if speaker == "ouroboros" else self.input_transcripts).discard(item)
            if speaker == "ouroboros":
                self.item_responses.pop(item, None)
            return [LiveEvent("caption", {"speaker": speaker, "item_id": item, "text": text, "final": True})]
        if kind == "conversation.item.input_audio_transcription.failed":
            self.input_transcripts.discard(item)
            # The model still received the audio; these words close with no text, wherever newer ones stand.
            return [LiveEvent("caption", {"speaker": "owner", "item_id": item, "text": "", "final": True})]
        if kind == "response.done":
            response = event["response"]
            rid = response["id"]
            if rid in self.responses:
                return []
            self.responses.add(rid)
            if self.active_response == rid:
                self.active_response = ""
            self.response_requested = False
            status = response.get("status", "incomplete")
            if status == "cancelled" and (rid in self.cancelled or (response.get("status_details") or {}).get("reason") == "turn_detected"):
                status = "interrupted"
            partial = []
            if response.get("status") in ("cancelled", "incomplete"):
                if response.get("status") == "cancelled":
                    self.cancelled.add(rid)
                # Its item may never get a final transcript, and it no longer holds the connection busy. A cancelled
                # answer's words stay in self.text for final_captions(); an incomplete one's partial caption is final now.
                for owned in [key for key, owner in self.item_responses.items() if owner == rid]:
                    self.output_transcripts.discard(owned)
                    del self.item_responses[owned]
                    if response.get("status") == "incomplete" and self.text.get(owned):
                        partial.append(LiveEvent("caption", {"speaker": "ouroboros", "item_id": owned,  # as final_captions
                            "text": self.text.pop(owned), "final": True, "replace": True, "incomplete": True}))
            self.capture_response_context(rid)
            events = [*partial, LiveEvent("response_done", {"usage": _usage(response), "raw_usage": response.get("usage") or {},
                "response_id": rid, "status": status, "continues": False})]
            # Usage is settled first. ``incomplete`` (an output limit or a filter) keeps its partial caption and the
            # session for the next turn; ``failed`` (or no status) ends with the engine's own code, never its text,
            # which may echo credentials. Neither closed the socket, so neither says the provider ended it.
            if response.get("status") not in {"completed", "cancelled", "incomplete"}:
                self.answer_failed = True
                details = response.get("status_details") or {}
                code = next((str(value) for value in ((details.get("error") or {}).get("code"),
                             (details.get("error") or {}).get("type"), details.get("reason"))
                             if value and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", str(value))), "no code")
                events.append(LiveEvent("closed", {"reason": response.get("status"), "resumable": False,
                    "detail": f"OpenAI {'failed' if response.get('status') == 'failed' else 'ended'} its answer ({code})"}))
            for output in response.get("output", []) if response.get("status") == "completed" else ():
                if output.get("type") == "function_call":
                    self.waiting_tools.add(output["call_id"])
                    self.hold_tool_call(output['call_id'], output['name'], output['arguments'])
                    events.append(LiveEvent("tool_call", {"call_id": output["call_id"], "name": output["name"],
                                                          "arguments": output["arguments"]}))
            return events
        return []

    async def send(self, command):
        if self.answer_failed:
            return  # a failed answer ended this connection: no microphone, frame or command is written on it
        if isinstance(command, Audio):
            if command.rate != 24000 or len(command.pcm) % 2:
                raise RealtimeSetupError("audio_format", "OpenAI expects PCM16 mono at 24000 Hz")
            await self.write({"type": "input_audio_buffer.append", "audio": base64.b64encode(command.pcm).decode()})
            self.heard(len(command.pcm) / 48000)
        elif isinstance(command, Video):
            # Frames are observations. They do not trigger a response by themselves.
            async with self.context_lock:
                if self.answer_failed:
                    return  # its answer failed while this frame waited for the lock: nothing more on this connection
                await self.create_host_item({"type": "message", "role": "user",
                    "content": [{"type": "input_image", "image_url": "data:" + command.mime + ";base64,"
                                + base64.b64encode(command.data).decode()}]}, source=command.source)
        elif isinstance(command, Interrupt):
            if self.active_response and self.active_response not in self.cancelled:
                self.cancelled.add(self.active_response)
                self.pending_cancel = self.active_response
                await self.write({"type": "response.cancel", "response_id": self.active_response,
                                  "event_id": "cancel_" + self.active_response})
            if command.item_id:
                self.truncations[command.item_id] = command.played_ms
                await self.write({"type": "conversation.item.truncate", "item_id": command.item_id,
                                  "content_index": 0, "audio_end_ms": command.played_ms})
        elif isinstance(command, Respond):
            self.want_response = True
            await self.advance_context()
        elif isinstance(command, (ToolOutputs, ContextUpdate)):
            self.context_queue.append(command)
            await self.advance_context()
        else:
            raise RealtimeSetupError("command", "unsupported OpenAI live command")
