"""Live Conversation's vocabulary between the host, the call feature and a provider.

The host admits a call inside the owner's ordinary turn and gives the feature's
handler a ``LiveHost`` port. The feature runs the call: it opens provider
sessions through the port, moves media and captions, and replaces a session when
the provider or the host asks. The host fits the room's ordinary context to the
route's window at every (re)open, runs tools, writes history, prices every
response against the shared limit and owns Stop and Panic. A provider session
(``LiveSession``) speaks its wire and nothing else: it never selects context,
dispatches tools, reserves money or silently drops input.

Provider events (``LiveEvent.kind`` and its ``data``):
  ready            {input_rate, output_rate}: PCM16 mono rates the session takes and returns
  audio            {item_id, rate, pcm}
  caption          {speaker: "owner"|"ouroboros", item_id, text, final, replace?, incomplete?, audio_ms?}
                   a final input caption may carry its recording's known end on this connection's audio clock
  speech_started   {}: someone spoke over the answer (only where interruptions are on)
  input_started    {response_id?, item_id?, audio_ms?} / input_done {audio_ms?}: native input boundaries
                   (VAD, transcription), the only evidence that the input side is quiet;
                   a sent frame is not. audio_ms: where the boundary falls on the audio sent
                   on this connection, when the engine reports it.
                   response_id: a response already begun for these words, its transcript lagging;
                   item_id: optional utterance id; when given, a final owner caption with that
                   item_id closes those words when recognition ends (empty text on failure,
                   writing no empty history row); omitting item_id is supported
  response_started {response_id}
  response_done    {response_id, usage: {USAGE_AXES...}, raw_usage, status, continues}
                   status: completed | interrupted | cancelled | failed | incomplete;
                   continues: the provider's interaction goes on past this response
  tool_call        {call_id, name, arguments (JSON text)}
  resumable        {handle}: the latest handle a replacement session can resume with
  renew            {within_s, reason, resume}: replace this session within ``within_s``;
                   resume=True reopens with the latest handle (same server-side
                   conversation), False opens a fresh session the host refits
  closed           {reason, resumable}: the provider ended the connection
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Mapping, Protocol, Sequence

from ouroboros.contracts.realtime import CatalogModel, RealtimeInput, RealtimeSetupError

PAUSES = ("short", "normal", "long")


def _languages(value: Any) -> None:
    if not isinstance(value, tuple) or any(not isinstance(tag, str) or not tag.strip() for tag in value):
        raise RealtimeSetupError("configuration", "languages must be a tuple of language tags")


@dataclass(frozen=True)
class LiveConfig:
    """The call feature's configuration as the host reads it (``configure()``).

    The owner's choices for the next call. No time limit and no per-call money: the
    shared spending limit is the one limit. An empty model or voice means the
    engine's default.
    """

    enabled: bool = False
    provider: str = ""  # "<skill>:<name>" of a registered realtime provider
    model: str = ""
    voice: str = ""
    instructions: str = ""  # the owner's instructions for calls
    pause: str = "normal"
    interruptions: bool = True
    thinking: str = ""
    search: bool = False

    def __post_init__(self):
        if type(self.enabled) is not bool or type(self.interruptions) is not bool or type(self.search) is not bool:
            raise RealtimeSetupError("configuration", "enabled, interruptions and search are booleans")
        for name in ("provider", "model", "voice", "thinking"):
            value = getattr(self, name)
            if not isinstance(value, str) or value != value.strip() or len(value) > 160:
                raise RealtimeSetupError("configuration", f"invalid {name}")
        if not isinstance(self.instructions, str) or len(self.instructions) > 8000:
            words = "instructions must be text up to 8000 characters"
            raise RealtimeSetupError("configuration", words, notice={
                "code": "call_instructions_invalid", "template": words, "values": {},
            })
        if self.pause not in PAUSES:
            raise RealtimeSetupError("configuration", f"pause must be one of {PAUSES}")
        if self.enabled and not self.provider:
            raise RealtimeSetupError("configuration", "choose an engine before enabling calls")


@dataclass(frozen=True)
class LiveOptions:
    """What one provider session is opened with, besides the host-selected input."""

    voice: str = ""
    # The feature's call instructions, then the owner's. A provider sends them
    # after the host system text, inside the same budgeted input.
    instructions: str = ""
    languages: tuple[str, ...] = ()  # BCP-47 tags recognition should expect, most spoken first
    pause: str = "normal"
    interruptions: bool = True
    thinking: str = ""  # one of the model's thinking levels; "" = the provider's default
    search: bool = False
    resume_handle: str = ""  # from a ``resumable`` event: continue that server-side conversation
    # Fresh exact-route response-limit evidence supplied by the host. This is
    # independent of the selected allowance; absent evidence is never a default.
    model_output_bound_tokens: int | None = None

    def __post_init__(self):
        _languages(self.languages)
        if self.pause not in PAUSES:
            raise RealtimeSetupError("options", f"pause must be one of {PAUSES}")
        bound = self.model_output_bound_tokens
        if bound is not None and (type(bound) is not int or bound < 1):
            raise RealtimeSetupError("options", "model_output_bound_tokens must be a positive integer or None")


@dataclass(frozen=True)
class LiveEvent:
    kind: str
    data: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Audio:
    pcm: bytes
    rate: int


@dataclass(frozen=True)
class Video:
    data: bytes
    mime: str
    # A stable peer/source identity. Empty keeps the legacy unlabelled-frame path.
    source: str = ""


@dataclass(frozen=True)
class Interrupt:
    item_id: str = ""
    played_ms: int = 0


@dataclass(frozen=True)
class ToolOutputs:
    # Complete changes from the host's tool batch, including image blocks.
    messages: tuple[dict, ...]
    tools: tuple[dict, ...]
    # Tool call ids whose results open no spoken answer (a call tool marked silent).
    silent: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContextUpdate:
    messages: tuple[dict, ...]
    # Catch-up history may be delivered without offering a new turn. Old callers still answer.
    respond: bool = True


@dataclass(frozen=True)
class Respond:
    """Open one response that answers this host fact (the call's greeting).

    The fact is already in the selected input; a provider that needs content to
    open a response sends the fact as a host-labelled turn, never as owner words.
    """

    fact: str


class LiveSession(Protocol):
    # Optional: did the latest resumption update follow the last successful native
    # function-response write? An update may clear the handle. None means no write
    # on this connection; absent keeps legacy send-boundary ordering. Pixels do not count.
    resume_after_tool_response: bool | None
    # Opt in only when ContextUpdate(respond=False) never opens an answer.
    # Absent/False preserves sequential renewal for older provider implementations.
    silent_context_updates: bool = False
    selected: RealtimeInput
    wire: dict  # the physical setup before opening; the host seals it as evidence
    # Effective native output bound. None means unknown, including an unbounded
    # field with no fresh maximum.
    output_bound_tokens: int | None
    # Native input, transcription and playback work has reached a boundary where a
    # replacement session loses nothing. An optional `renewal_blockers` tuple of
    # names says which native obligations hold it false; the call's end-of-call
    # offer-wait fact reports them.
    renewal_ready: bool
    # Optional: words being said, or said and not yet recognised, apart from any open call.
    # A forced switch waits for it; a loss with it set leaves a hearing-gap fact. Absent: VAD events alone.
    input_pending: bool
    # Optional, bound by the host on a serving connection: awaited just before the adapter itself writes a response it
    # owes (to a tool result; OpenAI's also to committed speech); it writes and holds the rows it returns, then rechecks
    # its own conditions for that response, which stays owed when they no longer hold. A response the provider's own
    # turn detection starts gets no such read: nothing is promised there. Absent or None: no read.
    before_answer_context: Callable[[], Awaitable[Sequence[dict]]] | None
    # Opt in only when this adapter asks the host again about every host-marked row (``_host_text_sha256``: a source
    # row of the host's held notes) as the last await before every write that carries any of it, and records the row
    # (``hold_context``) only after its last: ``JsonSession.write_rows`` for a queued update's rows and an answer's
    # context, ``write_opening_rows`` for the opening. Inherited methods are no opt-in. Absent/False: the host hands it
    # no source row that states positions unless a provider of the call already holds it or an accepted request carried
    # it; those positions stay owed for the next ordinary request, while heads, notices and every other row travel.
    checks_rows_at_write: bool = False

    def final_captions(self) -> list[LiveEvent]: ...
    async def open(self) -> None: ...
    async def receive(self) -> list[LiveEvent]: ...
    async def send(self, command: Audio | Video | Interrupt | ToolOutputs | ContextUpdate | Respond) -> None: ...
    async def close(self) -> None: ...


# A provider's session factory: session(selected, options, *, observe) -> LiveSession.
# ``observe(direction, raw)`` records wire evidence in the task. Direction "usage"
# additionally reports {"usage": {USAGE_AXES...}, "raw_usage": {...}} for this
# physical connection, including idle time and closing tail. The host settles
# connected_seconds cumulative growth across these samples and response_done;
# it never sums watermarks or creates a synthetic response. close() publishes its
# final sample before returning, even after Stop or exhausted admission: settlement
# records spent usage and admits nothing new. Response ids dedupe across the call,
# including resumed connections; each connection starts its own time watermark.
# billable_audio_seconds is evidence. A separately billed component reports
# {"component": "input_transcription", "model": <the model that produced it, required>,
# "item_id", "content_index", "event_id", "usage", "raw_usage"} once per transcribed
# item; the host prices it under that model, never the voice model's tariff.
# A factory may take further keyword-only test hooks of its own.
SessionFactory = Callable[..., LiveSession]


@dataclass(frozen=True)
class CallTool:
    """A tool that exists only inside a call of the feature that registered it.

    The host runs it on the call's ordinary tool lane, records its call and result
    in history like any tool, and awaits ``handler(host, arguments)`` for the result
    text inside the call's invocation scope, so ``tool_call_log.current_tool_call_id()``
    names the call. A silent tool's result opens no spoken answer.
    """

    name: str
    description: str
    parameters: Mapping[str, Any]
    handler: Callable[..., Awaitable[str]]
    silent: bool = False


class ToolBatch(list):
    """History changes returned by LiveHost.tool_batch, with silent call ids.

    A list-compatible result keeps callers that only forward rows working; the
    feature forwards ``silent`` to ``ToolOutputs`` without inspecting tool names.
    """

    def __init__(self, rows=(), *, silent=()):
        super().__init__(rows)
        self.silent = tuple(silent)


class LiveHost(Protocol):
    """The admitted call's host port, given to the feature's handler and to its call tools."""

    hub: Any  # the call's peer hub (ouroboros.call_peers): media, captions and state to every peer
    config: LiveConfig  # the configuration this call was admitted with
    model: CatalogModel  # the selected model: vision, the knobs it honours, its route facts
    schemas: list  # the call's current tool schemas: the ordinary view plus the feature's call tools
    opening: str  # the host fact that opened this call; the greeting answers it once per call
    state: dict  # the feature's own per-call scratch; the host never reads it

    async def check(self) -> None:
        """Raise ``RealtimeSetupError`` when Stop, Panic, the shared limit or a disable ends the call."""

    async def session(self, consume: Callable[[LiveSession], Awaitable[Any]], options: LiveOptions) -> Any:
        """One physical connection: fit the current history to the route, open, ``consume``, close.

        The host refits the canonical history and tools at every call (never the
        first plan), adds its output-bound evidence to ``options`` and seals the
        provider's wire before dispatch. A known overflow the window ladder cannot
        fit refuses with a typed reason instead of cutting anything. A resume that
        history outran while opening raises ``prepared_stale``: its handle is spent,
        so the feature continues fresh.
        """

    def opening_attempt(self) -> Callable[..., Awaitable[Any]] | None:
        """Return an optional wrapper: ``await attempt(open_, *args)``.

        Use one for the same opening across ``prepare_session`` and ``session``,
        including a native resume or refit. The host clears its accounting window
        at transport handoff. Discard it on adoption or settling back to the
        serving connection. Older hosts need no wrapper.
        """
        return None

    async def mailbox(self) -> list[dict]:
        """Rows that reached this room since the last read, already in history."""

    def take_mail_answer(self) -> bool:
        """Claim an unanswered canonical mailbox delivery, even if its waiter was cancelled.

        Older hosts return False; their returned mailbox rows still request an answer.
        """
        return False

    def take_mail_rows(self) -> list[dict]:
        """What a cancelled ``mailbox`` waiter would have received, once: canonical rows no connection was given.

        A fresh fit holds them; a native resume must write them. Older hosts keep none.
        """
        return []

    async def prepare_session(self, options: LiveOptions) -> Any:
        """Optionally open a silent fitted successor while this connection serves.

        Return None for older hosts, or a lease with async run(consume)/close()
        and caught_up=False until adoption delivers new canonical rows. run owns
        adoption and releases the consumer result before retired close accounting;
        the host joins that cleanup at call end. No media goes to it before run;
        from run, as in session, the hub keeps capture until the feature declares
        the connection's rates at its Ready (hub.set_engine_rates).
        """
        return None

    async def tool_requested(self, call: dict) -> None:
        """Record that the engine requested this call, as a host fact before its effect; an id seen before
        records nothing. Older hosts return None and record nothing."""
        return None

    async def tool_batch(self, calls: Sequence[dict]) -> list[dict]:
        """Run ordinary and call tools on the serialized lane; return the history changes.

        History stays writable while an effect runs; its call and results are then written as one unit.
        A control ending the batch is raised after that unit states each call's result or unknown outcome.
        """

    def context_view_pending(self) -> bool:
        """An authored view is queued; a cached check with no store read."""

    async def apply_context_view(self) -> bool:
        """At a quiet boundary, apply the ordinary authored view; True requires a fresh prefix."""

    async def caption(self, speaker: str, text: str, item_id: str, *, heard: bool = False, played_ms: int = 0,
                      interrupted: bool = False, completed: bool = False, replace: bool = False,
                      speaker_label: str = "", played_by: str = "", played_peer: str = "") -> None:
        """Write one final caption to history: owner words, a heard participant, or spoken output."""
        # played_by and played_peer name the peer (its role and opaque id) whose own playback reports covered all
        # of a completed answer's audio, given only once its terminal receipt proved that audio whole; a written
        # caption alone never says it was heard, and a playback report says the audio played, not that it was understood.
        # A written row never changes: replace gives the same item's other words, which keep the proof written, and the
        # same words again write only proof that rose. A later version names the immutable first row (version_of),
        # retaining the original speaker without accepting new owner words. Unchanged replays do nothing.

    async def retain_frame(self, data: bytes, mime: str, *, source: str = "") -> str:
        """Retain exact bytes in this task's artifacts; return the absolute reader path.

        An older implementation may return empty to report that retention is unavailable.
        """
        return ""

    def timing_event(self, event: str, *, at: float | None = None) -> None:
        """Record a call timing boundary; older implementations may ignore it."""

    async def observe_context(self, row: dict) -> None:
        """Add a peer's observation to history as a labelled row, never as owner words."""

    async def record_fact(self, text: str) -> None:
        """Add the call's own observation (a peer joined, a hearing gap) to history as a host fact.

        A call tool's handler may record too; delivery stays the feature's, by an offer or the next fit.
        A host without its own record keeps the fact through ``observe_context``.
        """
        await self.observe_context({"role": "user", "content": "[Host fact; not owner words]\n" + text})

    def response_started(self, response_id: str) -> None:
        """Reserve this response once per call, across resumed connections; refusal ends the call."""

    def response_done(self, response_id: str, *, usage: Mapping[str, Any], raw_usage: Mapping[str, Any],
                      status: str) -> None:
        """Settle this call-lifetime response id once (unknown when unpriced, never zero)."""

    def fitted_frame_rows(self) -> tuple[dict, ...]:
        """Canonical image rows still sent as pixels by this fit; older hosts return none."""
        return ()

    async def delivery_fits(self, rows, schemas) -> bool:
        """Whether held input plus pending delivery fits this connection; unknown declines fallback."""
        return False

    async def offer_context_rows(self, session: LiveSession, rows: Sequence[dict],
                                 quiet: Callable[[], bool]) -> list[dict] | None:
        """Optional: rows to prepend to one already due offer of ``rows`` on ``session`` while ``quiet()`` holds;
        None declines this offer, which stays pending. Older hosts add none."""
        return []

    async def standing_context_rows(self, rows: Sequence[dict]) -> list[dict]:
        """Optional: ``rows`` a delayed ContextUpdate is about to write, less the host's rows withdrawn now (a held
        source row no provider holds whose link is no longer heard). Await it last before the write. Older hosts keep
        every row."""
        return list(rows)

    def unsent_context_rows(self, rows: Sequence[dict]) -> None:
        """Optional: ``rows`` a failed write took down undelivered; the host owes its held rows among them again."""

    def tool_results_delivered(self, rows) -> None:
        """Optional whole-delivery receipt; older hosts retain their existing bookkeeping."""

    async def tool_result_fallback(self, rows, schemas) -> list[dict] | None:
        """Optional fitting range of a retained complete result after a failed fresh fit."""
        return None

    def renewal_due(self) -> bool:
        """Held input + pending history/schema growth + working reserve needs a refit.

        Pending means rows/schemas added since the last usage receipt (or the
        sealed selection before the first receipt), including mailbox, peer and
        tool changes. Counts use the route's declared units and retain all rows.
        Check after adding canonical context and before sending ContextUpdate or
        ToolOutputs; when due, refit/reopen instead of sending the overflow.
        """
