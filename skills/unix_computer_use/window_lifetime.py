"""What one capture stream was asked, what it answered and what that proves. Standard library only.

ScreenCaptureKit answers on a thread of its own, sometimes long after the call that asked stopped waiting. A
``Request`` keeps the two apart: when the question was asked, when its own answer came (the first one stands) and when
a wait for it ended. A stage goes on only with an answer that came before its deadline; a later one is evidence, never
admission. ``StreamLife`` holds the one start and every stop request of one stream and is the only judge of whether
that stream can still be running. Its grounds are native: the stream's own end, a start that failed, or a stop that
answered. A wait that ran out, a call that raised and a window that disappeared prove nothing; a proof once given
stands whatever an older request answers later.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, NamedTuple

SLICE_S = 0.05  # the longest the run loop is serviced before a wait looks again


def wait_until(ready: Callable[[], Any], deadline: float, *, pump: Callable[[float], None], clock: Callable[[], float],
               cancelled: Callable[[], bool] = lambda: False) -> bool:
    """Service the main run loop until ``ready`` (True), or until ``deadline`` or a cancellation (False)."""
    while not ready():
        left = deadline - clock()
        if left <= 0 or cancelled():
            return False
        pump(min(SLICE_S, left))
        if not ready():
            time.sleep(0.005)  # a run loop with no source returns at once: never spin on it
    return True


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


class Stages:
    """The stages of one ``begin`` in the order they ran, and the time each took."""

    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock, self._since, self._spent = clock, clock(), {}
        self.name = ""

    def enter(self, name: str) -> None:
        now = self._clock()
        if self.name:
            self._spent[self.name] = self._spent.get(self.name, 0.0) + now - self._since
        self.name, self._since = name, now
        self._spent.setdefault(name, 0.0)

    def ms(self) -> dict[str, float]:
        self.enter(self.name)  # the running stage up to now
        return {name: _ms(spent) for name, spent in self._spent.items()}


class Answer(NamedTuple):
    """``kind`` is ``ok`` or ``error`` (the framework's answer, with its time), ``raised`` (the call itself failed; an
    answer may still come) or ``none``. ``value`` is that answer, error or exception."""
    kind: str
    value: Any = None
    at: float | None = None


class Request:
    """One question to the framework. Its first answer is frozen together with its time, on whichever thread it comes."""

    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock, self.asked_at = clock, clock()
        self._lock = threading.Lock()  # around that one fact alone: nothing native runs under it
        self._answer: Answer | None = None
        self._raised: Exception | None = None
        self._wait_ended_at: float | None = None

    def ask(self, call: Callable[[Callable[[Any, Any], None]], None]) -> "Request":
        self.asked_at = self._clock()
        try:
            call(self._answered)
        except Exception as exc:  # noqa: BLE001 - the bridge's failure is not the framework's answer
            self._raised = exc
        return self

    def _answered(self, value: Any, error: Any) -> None:
        kind, value = ("ok", value) if error is None else ("error", error)
        with self._lock:
            if self._answer is None:
                self._answer = Answer(kind, value, self._clock())

    def known(self, *, before: float | None = None) -> Answer:
        """What is known now, as one reading. ``before`` is the deadline of a stage that waited: an answer that came at
        or after it is not that stage's, even when the same turn of the run loop brought it."""
        with self._lock:
            answer = self._answer
        if answer is not None and (before is None or answer.at < before):
            return answer
        return Answer("none") if self._raised is None else Answer("raised", self._raised)

    def wait_ended(self, until: float) -> None:
        """The caller's own observation: its wait ran out unanswered. It stays beside an answer that comes later."""
        if self._wait_ended_at is None and self.known(before=until).kind == "none":
            self._wait_ended_at = self._clock()

    def facts(self, error_facts: Callable[[Any], dict[str, Any]]) -> dict[str, Any]:
        answer = self.known()
        out: dict[str, Any] = {"answer": answer.kind}
        if answer.at is not None:
            out["answer_ms"] = _ms(answer.at - self.asked_at)
        if self._wait_ended_at is not None:
            out["wait_ended_ms"] = _ms(self._wait_ended_at - self.asked_at)
        if answer.kind == "error":
            out.update(error_facts(answer.value))
        elif answer.kind == "raised":
            out["error"] = f"{type(answer.value).__name__}: {answer.value}"
        return out


class StreamLife:
    """One native stream from its start request until it is known not to run.

    ``held`` are the objects a late callback may still reach; they live as long as this does. ``not_running`` is the
    (domain, code) a stop answers when the stream was not running."""

    def __init__(self, bridge: Any, stream: Any, sink: Any, held: tuple[Any, ...], store: Any, clock: Callable[[], float],
                 *, error_facts: Callable[[Any], dict[str, Any]], not_running: tuple[str, int]) -> None:
        self._bridge, self.stream, self.sink, self.held, self._store = bridge, stream, sink, held, store
        self._clock, self._error_facts, self._not_running = clock, error_facts, not_running
        self.starting = Request(clock)
        self._start_requested = False
        self._stops: list[tuple[Request, bool]] = []  # each with whether the start had answered when it was asked

    def start(self) -> Request:
        self._start_requested = True
        return self.starting.ask(lambda answered: self._bridge.start(self.stream, lambda error: answered(None, error)))

    def ask_stop(self) -> None:
        request = Request(self._clock)
        self._stops.append((request, self.starting.known().kind in ("ok", "error")))
        request.ask(lambda answered: self._bridge.stop(self.stream, lambda error: answered(None, error)))

    def _confirms(self, request: Request, started: bool) -> bool:
        """No error, or "not running" when the start had answered before this stop was asked. Asked earlier, the same
        error may only mean the start was still under way, and the stream may have started since."""
        answer = request.known()
        if answer.kind != "error" or not started:
            return answer.kind == "ok"
        facts = self._error_facts(answer.value)
        return (facts.get("error_domain"), facts.get("error_code")) == self._not_running

    def witness(self, *, since: int | None = None) -> dict[str, Any]:
        """``{confirmed, detail}`` from what has answered so far; nothing is asked. ``since`` counts the stops asked
        before the caller's own. An unconfirmed detail speaks of the latest stop."""
        if self._store.stream_end is not None:
            return {"confirmed": True, "detail": "the stream reported its own end"}
        if not self._start_requested:
            return {"confirmed": True, "detail": "no stream was started"}
        if self.starting.known().kind == "error":
            return {"confirmed": True, "detail": "the stream never started"}
        proof = next((i for i, stop in enumerate(self._stops) if self._confirms(*stop)), None)
        if proof is not None:
            own = since is not None and proof >= since
            return {"confirmed": True, "detail": "its stop answered" if own else "an earlier stop answered"}
        last = self._stops[-1][0].known() if self._stops else Answer("none")
        if last.kind == "none":
            return {"confirmed": False, "detail": "no answer to the stop request"}
        if last.kind == "raised":
            return {"confirmed": False, "detail": f"the stop request raised {type(last.value).__name__}: {last.value}"}
        return {"confirmed": False, "detail": str(self._error_facts(last.value).get("error"))}

    def owes_stop(self) -> bool:
        """The start succeeded after every stop so far had been asked: they spoke of a stream that was not running
        yet, so the one that runs now is owed a stop of its own."""
        return (self.starting.known().kind == "ok" and bool(self._stops)
                and not any(started for _stop, started in self._stops) and not self.witness()["confirmed"])

    def ask_owed_stop(self) -> bool:
        """Submit the stop owed by a late successful start, without taking a wait budget."""
        if not self.owes_stop():
            return False
        self.ask_stop()
        return True

    def settled(self) -> bool:
        """Proven, or nothing asked is still unanswered: waiting longer can show nothing new."""
        asked = (self.starting, *(stop for stop, _started in self._stops[-1:]))
        return self.witness()["confirmed"] or all(request.known().kind != "none" for request in asked)

    def stop(self, until: float, *, pump: Callable[[float], None], asked: bool = False) -> dict[str, Any]:
        """The witness after at most one stop request of this call's own (``asked``: the caller made it already) and one
        more when the start answered only after it. Nothing is asked of a stream already known not to run."""
        since = len(self._stops) - (1 if asked else 0)
        if not asked:
            if self.witness()["confirmed"]:
                return self.witness()
            self.ask_stop()
        wait_until(lambda: self.settled() or self.owes_stop(), until, pump=pump, clock=self._clock)
        if self.ask_owed_stop():
            wait_until(self.settled, until, pump=pump, clock=self._clock)
        for request in (self.starting, *(stop for stop, _started in self._stops[since:])):
            request.wait_ended(until)
        return self.witness(since=since)

    def facts(self) -> dict[str, Any]:
        """Each request with its answer and times, in milliseconds from when it was asked: evidence beside ``witness``."""
        stops = [stop.facts(self._error_facts) for stop, _started in self._stops]
        return {"start": self.starting.facts(self._error_facts), **({"stops": stops} if stops else {})}

    def let_go(self) -> None:
        """Unhook the samples of a stream known not to run; the caller drops its last reference next."""
        try:
            self._bridge.remove_output(self.stream, self.sink)
        except Exception:  # noqa: BLE001 - the stream is over either way
            pass
