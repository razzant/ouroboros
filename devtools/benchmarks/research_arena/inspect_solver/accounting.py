"""Account for completed Inspect generations, including replies that triggered a limit.

The bridge's response filter runs too late to see a reply that crossed the cost limit.
Inspect 0.3.290 collects each completed generation before checking its cost, and checks
dispatch guards before each provider request, including internal retries.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


def refused(output: Any) -> bool:
    """One typed refusal per reply, even if a provider supplies both indicators."""
    return any(choice.stop_reason == "content_filter" or
               (choice.stop_details is not None and choice.stop_details.type in ("refusal", "content_filter"))
               for choice in output.choices)


def priced(usage: Any) -> bool:
    """Whether Inspect could account for the response under the operator's rates."""
    if usage is None or usage.total_cost is None or not math.isfinite(usage.total_cost) or usage.total_cost < 0:
        return False
    counts = (usage.input_tokens, usage.input_tokens_cache_read or 0,
              usage.input_tokens_cache_write or 0, usage.output_tokens)
    return min(counts) >= 0 and sum(counts) > 0


def billable(event: Any) -> bool:
    """Inspect also represents some rejected requests as outputs, keeping ModelCall.error true."""
    return (event.error is None and event.cache != "read"
            and not (event.call is not None and event.call.error))


class MissingUsage(RuntimeError):
    """Another request would spend money after a reply of unknown cost."""


class CallAccounting:
    """One solver's spending stop shared by all its concurrent samples.

    Each sample collects its own completed calls. Before any dispatch, drain all the active
    collectors so another sample cannot continue buying calls on the same unmetered route.
    No event or model input is retained here after accounting. The sandbox sees none of it.
    """

    def __init__(self, metered: bool) -> None:
        self.metered = metered
        self.stopped = False
        self.active: dict[int, tuple[list[Any], dict[str, Any], Any]] = {}

    def drain(self) -> None:
        from inspect_ai.event import ModelEvent

        for events, meta, log in self.active.values():
            while events:
                event = events.pop().event
                if event.error is not None or event.cache == "read":
                    continue
                if refused(event.output):
                    record = meta.setdefault("ouroboros", {})
                    record["provider_refusals"] = record.get("provider_refusals", 0) + 1
                if self.metered and billable(event) and not priced(event.output.usage):
                    meta["usage_unavailable"] = True
                    self.stopped = True
            # Inspect clears event.pending before calling a CLI's sink. A sink that raises
            # leaves the finished event in the transcript's pending set, before collection
            # and before cost recording. A late reply after a sink reset may still have
            # reached Inspect's cost recorder. Apply the same pricing test in both paths.
            if self.metered and any(isinstance(event, ModelEvent) and not event.pending and billable(event)
                                    and not priced(event.output.usage)
                                    for event in log.pending_events):
                meta["usage_unavailable"] = True
                self.stopped = True

    @contextmanager
    def observe(self, meta: dict[str, Any]) -> Iterator[None]:
        from inspect_ai.log import transcript
        from inspect_ai.model._model import collect_model_events, dispatch_guard
        from inspect_ai.util import LimitExceededError

        message = "Model usage or pricing unavailable. Further provider requests stopped."

        def before_dispatch() -> None:
            self.drain()
            if self.stopped:
                meta["usage_blocked"] = True
                # The bridge recognizes a limit and stops forwarding even if a CLI retries.
                raise LimitExceededError("custom", value=1, limit=0, message=message)

        self.drain()
        if self.stopped:
            meta["usage_blocked"] = True
            raise MissingUsage(message)
        with collect_model_events() as events, dispatch_guard(before_dispatch):
            self.active[id(events)] = (events, meta, transcript())
            try:
                yield
            except LimitExceededError as exc:
                if not meta.get("usage_blocked"):
                    raise
                # An accounting failure is retryable infrastructure, not an exhausted sample.
                raise MissingUsage(message) from exc
            finally:
                self.drain()
                del self.active[id(events)]
