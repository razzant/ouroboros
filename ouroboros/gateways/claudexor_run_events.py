"""One Claudexor run's own event journal as it is written (``GET /v2/runs/:id/events``).

Transport only, beside ``gateways/claudexor.py`` (docs/DEVELOPMENT.md "Gateway Boundary
Pattern"). The engine serves every persisted run event with its durable ``seq`` as the SSE
``id`` — the same cursor its run detail reports as ``lastSeq`` — and its secret-redacted JSON
line as ``data``; it resumes after ``Last-Event-ID`` and ends the stream at a terminal run
event. The run detail's ``timeline`` is a projection of the same journal WITHOUT that
identity, which is why a caller that must say exactly which events it showed reads here.

One call (``receive_run_events``) is one opening of the stream: it appends every whole frame to
the caller's read as it arrives, until the journal's own end, the engine's refusal, a byte
bound or a break, and closes it. No time ends it: a silent engine is not a dead one, whose
socket its computer closes (a remote engine's: the SSH tunnel's own keepalive), and only
``event: end`` ends the journal. It never retries or polls; a caller that needs it no more cuts
it (``cut_run_events``). A line ends only at CR, LF or CRLF, so U+0085, U+2028 and U+2029
inside a served JSON line stay text. Only whole frames count as read, so ``through_seq`` is
always a cursor the next opening can resume from exactly. The refusal is the stream's own
``event: error`` frame, sent without an ``id`` just before the engine closes the stream
(``run-events-stream.ts``); the journal has no event type ``error``, so its name alone marks
it. It ends the read as ``problem`` (``code``,
``retryable``, ``required_actions``) after every whole frame read before it. Only
``retryable: false`` says reconnecting cannot deliver the rest, as when retention reclaimed
the journal; an unreadable refusal is unknown, so it counts as retryable.
Presence of the route is negotiated from the engine's own catalog, like every other
optional route.
"""

from __future__ import annotations

import contextlib
import json
import socket
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, Iterable, Iterator, List, Optional, Tuple

import httpx

from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.gateways.claudexor_metadata import routes_listed

RUN_EVENTS_OPERATION = ("GET", "/v2/runs/:id/events")
# What one opening may bring into memory. It stops at the whole frame that reaches this and says
# so; once its events are handed over the next opening resumes from that cursor.
MAX_READ_BYTES = 8 * 1024 * 1024
# The catalog per exact engine identity (version, build sha): a route cannot appear or vanish
# without the engine changing, so one catalog read per identity per process, shared by every
# route question (the event stream's here, the compact wait's in ``claudexor_observation``).
_SUPPORT: Dict[Tuple[str, str], FrozenSet[Tuple[str, str]]] = {}
_SUPPORT_LOCK = threading.Lock()


@dataclass
class RunEvent:
    """One journal event exactly as served: its cursor, its type, its redacted line."""

    seq: int
    type: str
    data: str
    value: Optional[Dict[str, Any]] = None


@dataclass
class RunEventsRead:
    """What a stream brought and its reader has not taken away yet. ``through_seq`` is the last
    WHOLE event read; ``problem`` is the engine's refusal that ended it (``stop == "error"``)."""

    events: List[RunEvent] = field(default_factory=list)
    through_seq: int = 0
    ended: bool = False
    stop: str = ""  # end | error | bytes | broken; "" while the stream is open
    problem: Optional[Dict[str, Any]] = None  # {"code", "retryable", "required_actions"}


def engine_identity(gateway: Any) -> Tuple[str, str]:
    """The exact engine behind a handshaken gateway: ``(version, build sha)``."""
    return (str(getattr(gateway, "engine_version", "") or ""), str(getattr(gateway, "engine_build_sha", "") or ""))


def route_listed(gateway: Any, operation: Tuple[str, str], *, timeout_sec: Optional[float]) -> bool:
    """Does the engine's catalog list ``operation`` (``(method, path)``)? One catalog read per
    exact engine identity, shared by every route question; a hole on that read, or an answer that
    lists no route at all (``claudexor_metadata.routes_listed``), propagates typed and is not
    remembered, so no caller reads a timeout or an empty answer as "not listed"."""
    key = engine_identity(gateway)
    with _SUPPORT_LOCK:
        listed = _SUPPORT.get(key)
    if listed is None:
        rows = gateway.operations(timeout_sec=timeout_sec)
        if not routes_listed(rows):  # every engine lists its routes: none is a read that failed, never an absence
            raise ClaudexorUnavailable("malformed_response", "The engine's operation catalog listed no route.",
                                       status_code=200)
        listed = frozenset((row["method"], row["path"]) for row in rows
                           if isinstance(row.get("method"), str) and isinstance(row.get("path"), str))
        with _SUPPORT_LOCK:
            _SUPPORT[key] = listed
    return operation in listed


def route_known(gateway: Any, operation: Tuple[str, str]) -> Optional[bool]:
    """``route_listed`` from this process's memo alone, without a request: ``None`` while no catalog of
    this exact engine has been read."""
    with _SUPPORT_LOCK:
        listed = _SUPPORT.get(engine_identity(gateway))
    return None if listed is None else operation in listed


# Each harness row's declared ``liveInput`` per exact engine identity: a static profile facet of
# the engine build, unlike the row's presence (a harness's availability), which is never cached.
_LIVE_INPUT: Dict[Tuple[str, str], Dict[str, str]] = {}


def declared_live_input(gateway: Any, route: str, *, timeout_sec: Optional[float]) -> Optional[str]:
    """``route``'s declared ``liveInput`` (``"none"`` for a row without it), ``None`` when the
    capability catalog does not list the route. One catalog read — the engine's full harness
    doctor, seconds on a busy daemon, asked at every supervised wait before — per exact engine
    identity (version AND build sha) serves every later question; an unlisted route is asked
    again. The identity is the gateway's own handshake, else one this process remembers for the
    same daemon generation; with neither, the read is made and remembered by nobody (no
    handshake is spent here). A hole on a read propagates typed."""
    from ouroboros.gateways.claudexor_metadata import remembered_engine

    key = engine_identity(gateway) if getattr(gateway, "engine_version", "") else remembered_engine(gateway)
    key = key if key and all(key) else None
    with _SUPPORT_LOCK:
        known = (_LIVE_INPUT.get(key) or {}) if key else {}
    if route not in known:
        rows = gateway.agent_capabilities(timeout_sec=timeout_sec).get("harnesses") or []
        known = {**known, **{str(row["id"]): str(row.get("liveInput") or "none")
                             for row in rows if isinstance(row, dict) and row.get("id")}}
        if key:
            with _SUPPORT_LOCK:
                _LIVE_INPUT[key] = known
    return known.get(route)


def _refusal(response: Any) -> ClaudexorUnavailable:
    try:
        body = json.loads(response.read() or b"{}")
    except ValueError:
        body = {}
    body = body if isinstance(body, dict) else {}
    code = str(body.get("code") or f"http_{response.status_code}")
    message = str(body.get("message") or body.get("error") or response.status_code)[:500]
    return ClaudexorUnavailable(code, f"run event stream refused: {message}",
                                status_code=response.status_code)


def receive_run_events(gateway: Any, run_id: str, read: RunEventsRead, *,
                       opened: Callable[[Any], None] = lambda _response: None,
                       max_bytes: int = MAX_READ_BYTES) -> RunEventsRead:
    """Append the run's journal after ``read.through_seq`` to ``read``, event by event, until the stream stops
    (``read.stop``). ``opened`` gets the open response, for ``cut_run_events`` from another thread.

    A refusal or a transport failure before the stream opened raises the gateway's typed
    ``ClaudexorUnavailable``. An open stream that breaks, or closes without the journal's end, is no failure:
    what was read stands, and the engine's refusal inside the stream is ``read.problem``, never raised.
    """
    read.stop, read.problem, is_open, received = "", None, False, 0
    try:
        with gateway.open_run_events(run_id, read.through_seq) as response:
            if response.status_code >= 400:
                raise _refusal(response)
            is_open = True
            opened(response)
            frame: Dict[str, str] = {}
            for line in _lines(response.iter_text()):
                received += len(line.encode("utf-8")) + 1
                if line:
                    if not line.startswith(":"):
                        name, _, value = line.partition(":")
                        value = value[1:] if value.startswith(" ") else value
                        frame[name] = frame[name] + "\n" + value if name == "data" and name in frame else value
                elif frame:
                    if _dispatch(frame, read):
                        return read
                    frame = {}
                    if received > max_bytes:  # after a whole frame only: one larger than the bound still passes
                        read.stop = "bytes"
                        return read
    except httpx.HTTPError as exc:
        if not is_open:
            raise ClaudexorUnavailable(
                "daemon_unreachable", f"Claudexor run event stream unreachable: {type(exc).__name__}: {exc}",
            ) from exc
    read.stop = "broken"
    return read


def cut_run_events(response: Any) -> None:
    """End an open stream from another thread. A close does not wake the receive blocked on its socket everywhere
    (Linux); a shutdown does, and where it does not (Windows) the engine closes its side in answer."""
    stream = response.extensions.get("network_stream")
    sock = stream.get_extra_info("socket") if stream is not None else None
    if sock is not None:
        with contextlib.suppress(OSError):  # the stream ended first
            sock.shutdown(socket.SHUT_RDWR)


def _lines(chunks: Iterable[str]) -> Iterator[str]:
    """Event-stream lines from decoded text chunks, scanning each chunk once.

    Only CRLF, LF and CR end a line; ``str.splitlines`` and HTTPX ``iter_lines`` also
    cut at U+0085, U+2028 and U+2029, which JSON leaves unescaped inside a string. A CR
    that ends one chunk ends its line at once; an LF opening the next chunk is its CRLF
    pair, not an empty line. An unterminated tail is yielded at EOF as HTTPX did:
    without the blank line after it, it never completes a frame.
    """
    pending: List[str] = []
    after_cr = False
    for chunk in chunks:
        if after_cr and chunk.startswith("\n"):
            chunk, after_cr = chunk[1:], False
        if not chunk:
            continue
        after_cr = chunk.endswith("\r")
        lines = chunk.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if len(lines) > 1:
            pending.append(lines[0])
            yield "".join(pending)
            yield from lines[1:-1]
            pending = []
        if lines[-1]:
            pending.append(lines[-1])
    if pending:
        yield "".join(pending)


def _problem(data: str) -> Dict[str, Any]:
    """The engine's refusal frame as typed facts; anything it does not state is unknown."""
    try:
        value = json.loads(data)
    except ValueError:
        value = None
    value = value if isinstance(value, dict) else {}
    code, actions = value.get("code"), value.get("requiredActions")
    return {"code": code if isinstance(code, str) and code else "unknown",
            "retryable": value.get("retryable") is not False,
            "required_actions": [a for a in actions if isinstance(a, str)] if isinstance(actions, list) else []}


def _dispatch(frame: Dict[str, str], result: RunEventsRead) -> bool:
    """Take one whole SSE frame; answer whether it ended the stream."""
    if frame.get("event") == "end":
        result.stop, result.ended = "end", True
        return True
    if frame.get("event") == "error":  # with or without an ``id``: never a journal event, never a cursor
        result.problem, result.stop = _problem(frame.get("data", "")), "error"
        return True
    raw_id = frame.get("id", "")
    if not raw_id.isdigit() or "data" not in frame:
        return False
    seq = int(raw_id)
    if seq <= result.through_seq:
        return False
    try:
        value = json.loads(frame["data"])
    except ValueError:
        value = None
    result.events.append(RunEvent(seq=seq, type=frame.get("event", ""), data=frame["data"],
                                  value=value if isinstance(value, dict) else None))
    result.through_seq = seq
    return False
