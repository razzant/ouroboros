"""What a delegated run's journal and timeline say, and how it reaches the human.

Extracted from ``ouroboros/tools/delegate.py`` (size gate). The body follows each held run's
speech (``delegate_feed``) and publishes it here as typed records; an engine without the run's
journal keeps the timeline window view (``WindowObservations``, ``emit``). A ``delegate_wait``
wake reads its run's detail once (``tools/delegate._read_run``), with its rows' typed facts where
the engine's catalog announces them (``timeline_facts_request``), and renders its present state
(``present_payload``) beside what that snapshot reports of tool rows and compactions
(``observed_activity``); every read the host makes of a run is bounded (``bounded_poll``).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from ouroboros.utils import truncate_review_artifact

log = logging.getLogger(__name__)

_TIMELINE_TAIL = 12
_TIMELINE_LABEL_CHARS = 300
_TEXT_KINDS = ("thinking", "message")


def _rows(detail: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [row for row in (detail.get("timeline") or []) if isinstance(row, dict)]


def _bounded(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The last few session events, each label bounded.

    The same delivery class as the terminal payload, one surface over: a harness-supplied
    title is unbounded, and twelve long ones push the progress payload past the tool-result
    cap, where head-truncation severs the JSON. Bounded through the shared disclosed
    contract (OMISSION NOTE + original length, with its anti-waste floor) rather than a
    hand-rolled slice+ellipsis — DEVELOPMENT.md forbids new hand-rolled sites (P34R.5).

    A DISPLAY tail: it drops rows off the head and says nothing about them, which is the
    right shape for the STANDING timeline (whose head is old news the model has seen) and
    the wrong shape on its own for a BATCH (whose head is news that arrived one poll ago).
    A caller sizing a batch with it owes the reader the count — see `record`.
    """
    def _label(value: Any) -> Any:
        return truncate_review_artifact(value, _TIMELINE_LABEL_CHARS) \
            if isinstance(value, str) else value

    out = []
    for row in rows[-_TIMELINE_TAIL:]:
        item = {"type": _label(row.get("type")), "title": _label(row.get("title")),
                "severity": _label(row.get("severity"))}
        # ``messageId``/``outcome`` ride the engine's ``message.*`` rows: the
        # receipts a recovered nanny reconciles a delegate_message against (A26).
        for key in ("attemptId", "harnessId", "messageId", "outcome"):
            if isinstance(row.get(key), str) and row[key]:
                item[key] = _label(row[key])
        # The engine's opaque utterance key is compared whole, never cut.
        for key in ("speechKey", "speechOp"):
            if isinstance(row.get(key), str) and row[key]:
                item[key] = row[key]
        if row.get("textKind") in _TEXT_KINDS and isinstance(row.get("detail"), str):
            # The typed body preserves stream whitespace; the engine's title is
            # only a preview. Keep the same disclosed bound, without a second copy.
            item.update(title=_label(row["detail"]), textKind=row["textKind"],
                        textDelta=row.get("textDelta") is True)
            if row.get("textFinal") is True:
                item["textFinal"] = True
        out.append(item)
    return out


# The engine's typed tool and context facts on a timeline row: names, statuses and codes only. A tool row's title,
# detail, target and error summary may hold commands, search terms, output or credentials: they stay in the row's own
# timeline view (``timeline_tail``) and are never copied into ``observed_activity`` or its source.
_TOOL_TYPES = ("tool_call", "tool_result")
_TOOL_FACTS = (("toolName", "tool"), ("toolStatus", "status"), ("severity", "severity"), ("attemptId", "attempt"))
_COMPACTION_COMPLETED = "compaction_completed"  # a row's typed contextKind
_EXTENT_PREFIX = "timeline."  # the engine's typed sentinels: truncated, evidence_incomplete, evidence_unavailable
_SNAPSHOT = "run_detail_timeline_snapshot"
_UNREQUESTED = ("not_announced", "catalog_unread")  # ``timeline_facts_request`` outcomes that asked for no facts


def _preview(value: Any) -> Any:
    """A served string under the timeline's shared disclosed bound (``_bounded``); any other value as served."""
    return truncate_review_artifact(value, _TIMELINE_LABEL_CHARS) if isinstance(value, str) else value


def timeline_tail(detail: Dict[str, Any]) -> List[Dict[str, Any]]:
    return _bounded(_rows(detail))


def _event_type(row: Dict[str, Any]) -> str:
    """The row's typed ``harnessEventType``, ``""`` when it has none (absent, null or empty)."""
    value = row.get("harnessEventType")
    return value if isinstance(value, str) else ""


def _tool_facts(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """One tool row's facts (``_TOOL_FACTS``, exit code) exactly as served, None for a row naming no tool. A typed
    row says call or result (``type``); a row without a type (an older engine's, or one whose type is null or empty)
    names its tool and severity only, its type, status and code unreported: never read from its title, order,
    severity or exit code."""
    event = _event_type(row)
    if event in _TOOL_TYPES:
        item: Dict[str, Any] = {"type": event}
    elif not event and isinstance(row.get("toolName"), str) and row["toolName"]:
        item = {}
    else:
        return None
    for key, name in _TOOL_FACTS:
        if isinstance(row.get(key), str) and row[key]:
            item[name] = row[key]
    if isinstance(row.get("toolExitCode"), int) and not isinstance(row.get("toolExitCode"), bool):
        item["exit_code"] = row["toolExitCode"]
    return item


def observed_activity(detail: Dict[str, Any], *, facts: str = "", stage: Optional[Callable[[List[Dict[str, Any]]],
                      Dict[str, Any]]] = None, shown: int = _TIMELINE_TAIL) -> Dict[str, Any]:
    """What the one detail read's bounded timeline snapshot reports of the run's tool rows (``_tool_facts``) and
    completed context compactions (``contextKind``), each row on its own: no call is joined to a result (a use id
    is not proven unique across an attempt's helper threads), no work success is read from ``ok``, and counts are
    of rows in THIS snapshot, never distinct items or a lifetime total. Its extent is the engine's own typed
    ``timeline.*`` sentinel rows found anywhere in it (``extent_markers``); none there is ``not_reported_in_snapshot``.

    Call/result counts need a row with a typed ``harnessEventType``; without one, ``typed_fields`` says why (no
    rows; the read did not ask, ``facts``: ``not_announced`` or ``catalog_unread``; else not reported in this
    snapshot). Rows without a type count as ``untyped_tool_rows``. A count absent is unreported, never a zero.

    The last ``shown`` tool rows ride as ``tool_rows``, each served string under the timeline's disclosed bound;
    when they are not the snapshot's whole exact set (earlier rows, ``tool_rows_omitted``, or a shortened value),
    ``stage`` keeps that whole set once (``activity_source``) and ``tool_rows_source`` is its address, or says
    why there is none."""
    if not isinstance(detail.get("timeline"), list):
        return {"extent": _SNAPSHOT, "timeline": "absent"}
    rows = [row for row in _rows(detail) if not str(row.get("type") or "").startswith(_EXTENT_PREFIX)]
    markers = list(dict.fromkeys(_preview(str(row["type"])) for row in _rows(detail)
                                 if str(row.get("type") or "").startswith(_EXTENT_PREFIX)))
    out: Dict[str, Any] = {"extent": _SNAPSHOT, "rows": len(rows),
                           **({"extent_markers": markers} if markers else {"earlier_rows": "not_reported_in_snapshot"})}
    tools = [item for item in map(_tool_facts, rows) if item is not None]
    typed = [item for item in tools if "type" in item]
    if any(_event_type(row) for row in rows):
        results = [_preview(item.get("status", "unreported")) for item in typed if item["type"] == "tool_result"]
        out.update(tool_call_rows=len(typed) - len(results), tool_result_rows=len(results),
                   result_status_rows=dict(sorted(Counter(results).items())))
    else:
        out["typed_fields"] = "no_rows" if not rows else facts if facts in _UNREQUESTED else "not_reported_in_snapshot"
    if untyped := len(tools) - len(typed):
        out["untyped_tool_rows"] = untyped
    view = [{key: _preview(value) for key, value in item.items()} for item in tools[-shown:]] if shown > 0 else []
    if view:
        out["tool_rows"] = view
    if omitted := len(tools) - len(view):
        out["tool_rows_omitted"] = omitted
    if omitted or view != tools[len(tools) - len(view):]:
        out["tool_rows_source"] = _staged(stage, tools)
    if compactions := sum(row.get("contextKind") == _COMPACTION_COMPLETED for row in rows):
        out["compaction_completed_rows"] = compactions
    return out


def _staged(stage: Optional[Callable[[List[Dict[str, Any]]], Dict[str, Any]]], tools: List[Dict[str, Any]]) -> Any:
    if stage is None:
        return {"state": "not_staged"}
    try:
        return stage(tools)
    except Exception as exc:  # noqa: BLE001 - the wake keeps its counts; the missing source is said, not hidden
        log.warning("observed activity source was not staged", exc_info=True)
        return {"state": "unavailable", "reason": type(exc).__name__}


def activity_source(ctx: Any, run_id: str, *, view: bool = False) -> Callable[[Any], Dict[str, Any]]:
    """Where a wake's ``observed_activity`` keeps its snapshot's whole set of tool facts when it shows fewer: the
    task's actor-readable source store, write-once by digest, in the category an oversized wake spills to
    (``delegate_supervision._render_wake_payload``). Its address reads with ``read_file``. With ``view`` it keeps
    instead the read's whole ``observed_activity`` that its result had no room to show (``fit_activity``)."""
    def stage(body: Any) -> Dict[str, Any]:
        import pathlib

        from ouroboros import delegate_custody
        from ouroboros.artifacts import store_actor_source_bytes, task_id_for_artifacts

        held = ({"holds": "this read's whole observed_activity, which its result could not show beside the "
                 "questions", "observed_activity": body} if view else
                {"holds": "every tool row of this snapshot, its typed facts as served (no title, detail, target or "
                 "error text)", "tool_rows": body})
        data = json.dumps({"run_id": run_id, "extent": _SNAPSHOT, **held}, ensure_ascii=False, indent=2).encode("utf-8")
        return store_actor_source_bytes(pathlib.Path(getattr(ctx, "drive_root", None) or
                                                     delegate_custody.custody_root(ctx)),
                                        task_id_for_artifacts(ctx), category="tool_results",
                                        source_id=f"delegate-activity-{'view-' if view else ''}{run_id}", data=data,
                                        extension="json")
    return stage


def fit_activity(payload: Dict[str, Any], whole: Dict[str, Any], compact: Callable[[], Dict[str, Any]], limit: int,
                 kept: str = "withheld_for_the_questions", *,
                 source: Optional[Callable[[Any], Dict[str, Any]]] = None) -> None:
    """Install a read's ``observed_activity`` in the room ``payload`` leaves under ``limit`` after everything already
    in it, so nothing there (a question above all) yields to it: its whole view, else its counts beside the source
    of its rows (``compact``: ``shown=0``). Without room for either it is ``{"state": kept}`` saying where it is;
    given ``source`` (``activity_source(view=True)``), that state also carries where it keeps ``whole`` once (its
    ``root`` and ``path`` are the ``read_file`` arguments), or why it could not. That state stays even past
    ``limit``: an oversized wake keeps its exact whole at its own source (``_render_wake_payload``), so an answered
    read's activity is never dropped."""
    def fits(view: Dict[str, Any]) -> bool:
        payload["observed_activity"] = view
        return len(json.dumps(payload, ensure_ascii=False, indent=2)) <= limit

    if fits(whole) or fits(compact()):
        return
    payload["observed_activity"] = {"state": kept, **({"source": {key: value for key, value in _staged(
        source, whole).items() if key != "read"}} if source is not None else {})}


def compact_activity(whole: Dict[str, Any], stage: Optional[Callable[[Any], Dict[str, Any]]]) -> Dict[str, Any]:
    """``whole``'s counts without its shown rows, equal to ``observed_activity(..., shown=0)`` and made from ``whole``
    itself: its rows' source when it staged one, else its shown rows (then the snapshot's exact whole set) staged
    now, so one read stages one set once."""
    if "tool_rows" not in whole:
        return dict(whole)
    out = {key: value for key, value in whole.items() if key not in ("tool_rows", "tool_rows_omitted",
                                                                     "tool_rows_source")}
    out["tool_rows_omitted"] = len(whole["tool_rows"]) + int(whole.get("tool_rows_omitted") or 0)
    out["tool_rows_source"] = whole.get("tool_rows_source") or _staged(stage, whole["tool_rows"])
    return out


# The keys of a wake that carry its run's questions and their answer ids (``_fitted_pending``, the interactions payload).
ASKED = ("pending_interactions", "interactions_omitted", "interactions_note", "interactions_delivery")
_IN_WAKE_SOURCE = {"state": "in_full_wake_source"}


def fit_spilled_view(view: Dict[str, Any], budget: int, *, last: bool = False) -> None:
    """Fit the inline view of a wake whose exact whole is at its ``wake_delivery.source``
    (``delegate_supervision._render_wake_payload``) so the questions its run asked and their answer ids (``ASKED``)
    come before its activity. A checkpoint's own reason shows under the shared disclosed bound. Over ``budget`` the
    activity's shown rows yield first (``compact_activity``: its counts stay, its rows at the wake source); with
    ``last`` (the view's final shape) the activity then yields to the state naming that source, and only then
    question rows, from the tail and counted (``interactions_omitted``)."""
    checkpoint = view.get("inspection_checkpoint")
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("reason"), str):
        view["inspection_checkpoint"] = {**checkpoint, "reason": truncate_review_artifact(checkpoint["reason"], 600)}

    def over() -> bool:
        return len(json.dumps(view, ensure_ascii=False, indent=2)) > budget

    if over() and isinstance(view.get("observed_activity"), dict) and "tool_rows" in view["observed_activity"]:
        view["observed_activity"] = compact_activity(view["observed_activity"], lambda _rows: dict(_IN_WAKE_SOURCE))
    if not last:
        return
    if over() and "observed_activity" in view:
        view["observed_activity"] = dict(_IN_WAKE_SOURCE)
    rows, omitted = list(view.get("pending_interactions") or []), int(view.get("interactions_omitted") or 0)
    while rows and over():
        rows.pop()
        omitted += 1
        view["pending_interactions"], view["interactions_omitted"] = rows, omitted


@dataclass
class _Advance:
    """One movement of the run's journal cursor, and what arrived with it."""

    seq: int
    events: List[Dict[str, Any]]
    # What the batch published BEYOND the display tail `record` sizes it with, so a
    # reader is told how many rows the bounded batch does not show.
    events_omitted: int = 0


@dataclass
class WindowObservations:
    """What one run's timeline added between the details read of it (the window view of an
    engine without the run's journal, ``delegate_feed.Feed.window``)."""

    # The last timeline actually seen, kept whole: the only thing that can say which rows
    # of the NEXT one are new. See `_fresh`.
    _prev: List[Dict[str, Any]] = field(default_factory=list)

    def observe_baseline(self, detail: Dict[str, Any], seq: int) -> None:
        """Adopt what was ALREADY on the timeline as history, not as news.

        Without it the first real advance re-announced the whole standing tail as "new
        session events" — to the human's live stream and to the model alike — because the
        comparison in `_fresh` started from nothing while the run had been talking for a
        while.

        Only for a caller that is CAUGHT UP, though. `seq` is where the caller says it has
        read to, and one BEHIND the daemon's cursor (a `since_seq` under `lastSeq`) is
        asking for exactly the rows already standing there; adopting them would drop the
        very batch it called for. Rows carry no cursor of their own, so the choice is
        between the whole standing tail and none of it, and only a caught-up caller can
        be told nothing.
        """
        if int(seq or 0) >= int(detail.get("lastSeq") or 0):
            self._prev = _rows(detail)

    def record(self, detail: Dict[str, Any], seq: int) -> _Advance:
        """Observe ONE journal advance, and return what arrived with it.

        The batch is BOUNDED — a busy daemon can publish hundreds of rows between two
        reads — by a bound that COUNTS what it cut (``events_omitted``, shown by
        ``delegate_activity.progress_text``): measured against a harness emitting sixteen rows per cursor step,
        a silent cut lost the first four of every batch from the live line.
        """
        rows = _rows(detail)
        fresh = self._fresh(rows)
        advance = _Advance(seq=seq, events=_bounded(fresh), events_omitted=max(0, len(fresh) - _TIMELINE_TAIL))
        if rows:
            self._prev = rows
        return advance

    def _fresh(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """The rows of this timeline that the previous observation did not already hold.

        Read off the DATA, because nothing the daemon reports says how big a batch is.
        Not the CURSOR: it moves by one per FOUR rows against a harness that emits four
        timeline rows per `lastSeq` step (reading the batch off it there dropped three of
        every four rows from the live stream AND from the record, silently, which is the
        one failure this path exists to prevent), and by MORE than the rows added when
        journal entries never become timeline rows (reading the batch off it there
        re-emitted rows already reported as new). Not the LENGTH either, once the
        timeline is bounded and rolling and its length stops growing.

        So the tails are compared: the longest overlap between the END of the previous
        one and the START of this one is what survived the roll, and everything past it
        is new. A pure append overlaps at the previous tail's whole length, which is the
        answer `rows[seen:]` gave while that held; a timeline replaced outright overlaps
        nowhere, and then all of it is new. Rows compare by value — identical rows are
        indistinguishable by construction, so a roll that shifts an unchanging row out
        and an identical one in reads as no news, which is also all it is.
        """
        if not rows:
            return []          # nothing observed; the last real tail stays the reference
        for overlap in range(min(len(self._prev), len(rows)), 0, -1):
            if self._prev[-overlap:] == rows[:overlap]:
                return rows[overlap:]
        return rows


def poll_bound(seconds_left: float, *, strict: bool = False) -> float:
    """What one call with ``seconds_left`` of its caller's time may ASK the transport for.

    NARROWING in both directions, which is the only thing a bound is for. Never more
    than the caller has left, and never more than the read default the client would have
    used anyway: floored alone, the arithmetic RAISED the ask above that default whenever
    over a minute was left (measured: 1797.0, 1000.0, 61.0), so a hung daemon stopped
    failing at sixty seconds. And never less than the floor a bound is useful at: a
    nearly spent remainder that asked for its own 0.2s would turn every daemon into a
    timeout. ONE place computes it, for every caller, so they cannot drift.
    """
    from ouroboros.gateways.claudexor import _READ_TIMEOUT_SEC, SHORT_POLL_TIMEOUT_SEC

    if strict:
        return min(_READ_TIMEOUT_SEC, max(0.001, float(seconds_left)))
    return min(_READ_TIMEOUT_SEC, max(SHORT_POLL_TIMEOUT_SEC, float(seconds_left)))


def _strict_poll(gateway: Any, run_id: str, timeout: float) -> Dict[str, Any]:
    """Give each HTTP phase the full remainder, while bounding total wall time."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    holder: Dict[str, Any] = {}
    done = threading.Event()

    def call() -> None:
        try:
            holder["detail"] = gateway.get_run(run_id, timeout_sec=timeout)
        except BaseException as exc:
            holder["error"] = exc
        finally:
            done.set()

    threading.Thread(target=call, name=f"review-poll-{run_id}", daemon=True).start()
    if not done.wait(timeout=timeout):
        raise ClaudexorUnavailable(
            "poll_wall_timeout", f"Claudexor poll exceeded {timeout:g}s wall-clock bound",
        )
    if "error" in holder:
        raise holder["error"]
    return holder.get("detail") or {}


def is_transient_git_object_race(exc: Exception) -> bool:
    """Recognize ONLY Git's disappearing atomic-object scratch path.

    The engine's run reader loses a race against Git renaming ``.git/objects/…/
    tmp_obj_*`` into place and answers one poll with an ENOENT naming that scratch
    path — a fact about a file that existed a moment ago and exists again a moment
    later. The CI platform gate learned to retry exactly this shape (938094a9) while
    the production poll kept propagating it, so CI could pass on an engine whose
    live ``delegate_wait`` still failed. The matcher is deliberately this narrow:
    any other ENOENT, or the same errno on any other path, stays a real failure.
    """
    detail = str(exc).replace("\\", "/").lower()
    code = str(getattr(exc, "code", "") or "").upper()
    return (
        (code == "ENOENT" or "enoent" in detail)
        and "/.git/objects/" in detail
        and "/tmp_obj_" in detail
    )


def timeline_facts_request(gateway: Any) -> str:
    """Whether a wake's one detail read asks for its timeline rows' typed facts: ``requested`` where the engine's
    own catalog announces the run-detail opt-in (``claudexor_observation.timeline_facts_supported``), the catalog its
    descriptor generation shares with every route question, as this process already read it
    (``claudexor_metadata.known_operations``); ``not_announced`` for an engine, or a transport such as a linked
    Ouroboros, without it; ``catalog_unread`` while no read of that catalog has answered here (a cold worker, a remote
    engine without a descriptor generation). The inspection never reads the catalog itself: without ``requested``
    the plain read serves exactly as before. Never a probe of the parameter, never a second read of the detail."""
    from inspect import getattr_static

    from ouroboros.gateways.claudexor_metadata import known_operations
    from ouroboros.gateways.claudexor_observation import timeline_facts_supported

    if None in (getattr_static(gateway, name, None) for name in ("get_run_with_timeline_facts", "operations")):
        return "not_announced"
    operations = known_operations(gateway)
    if operations is None:
        return "catalog_unread"
    return "requested" if timeline_facts_supported(operations) else "not_announced"


def bounded_poll(
    gateway: Any, run_id: str, seconds_left: float, *, strict: bool = False, timeline_facts: bool = False,
) -> Dict[str, Any]:
    """One poll that may not ask for longer than its caller has left (``poll_bound``).

    The client's read default is minutes-scale, which is wrong for a read bounded by a
    deadline: started a moment before it, the read could answer a minute after it.
    Strict review polls add a total wall-clock guard; ordinary reads keep the short-poll
    floor and the phase-local timeout. ``timeline_facts`` (``timeline_facts_request``) is
    the same read with its rows' typed facts.

    A failure PROPAGATES, as the typed refusal the gateway already raised: swallowing it
    once handed the model a completed, uneventful wait nobody waited. One exception,
    matched as narrowly as it occurs: the engine's transient Git atomic-object race
    (``is_transient_git_object_race``) gets ONE immediate re-read while time is left —
    it is a lie about a file mid-rename, not a daemon that stopped answering.
    """
    deadline = time.monotonic() + max(0.0, float(seconds_left))

    def poll(remaining: float) -> Dict[str, Any]:
        bound = poll_bound(remaining, strict=strict)
        if strict:
            return _strict_poll(gateway, run_id, bound)
        if timeline_facts:
            return gateway.get_run_with_timeline_facts(run_id, timeout_sec=bound)
        return gateway.get_run(run_id, timeout_sec=bound)

    try:
        return poll(seconds_left)
    except Exception as exc:
        remaining = max(0.0, deadline - time.monotonic())
        if remaining > 0 and is_transient_git_object_race(exc):
            log.debug("transient Git object race on poll of %s; one re-read", run_id)
            return poll(remaining)
        raise


def waiting_expiry_clause(pending: Optional[List[Dict[str, Any]]], async_only: bool = False) -> str:
    """The honest expiry clause for a waiting note, keyed on the rows' own
    ``timeout_at`` (R2-7e). The engine benign-declines an unanswered question
    only when the row carries a ``timeout_at``; a null one means NO automatic
    expiry, and a note promising a benign decline there teaches the nanny to
    wait for a timeout that never comes. Claimed only when EVERY visible row
    carries one; rows absent entirely (a bare ``waitingOnUser`` flag) prove no
    expiry either. ``async_only`` is the caller's whole-set fact: such a question
    closes at its timeout with nothing sent and resumes nothing, since nothing
    was held. Otherwise only the rows that may hold the run speak for the run."""
    rows = [row for row in (pending or []) if isinstance(row, dict)]
    if not async_only:
        rows = [row for row in rows if row.get("delivery") != "async"]
    if not rows or any("timeout_at" not in row for row in rows):
        return "expiry details are unavailable in this observation; no deadline or absence of one is established"
    if async_only:
        if rows and all(str(row.get("timeout_at") or "").strip() for row in rows):
            return ("at each row's timeout_at an unanswered async question closes and nothing "
                    "is sent; the agent keeps working without an answer")
        return ("timeout_at is null here, so the question stays open while the agent keeps "
                "working; silence answers nothing")
    if rows and all(str(row.get("timeout_at") or "").strip() for row in rows):
        return ("the engine timeout benign-declines it (each row's timeout_at; "
                "the run then continues on stated assumptions)")
    return ("timeout_at is null here, so there is NO automatic expiry — the "
            "run waits until answered")


def _fitted_pending(payload: Dict[str, Any], pending: List[Dict[str, Any]],
                    budget: int) -> None:
    """Install a MEASURED pending-interactions projection onto ``payload`` (F2).

    The same shed discipline as the immediate ``waiting_on_user`` payload: rows
    shed from the TAIL with the cut COUNTED (``interactions_omitted``), measured
    on the rendered payload rather than estimated — two probes put a
    bounded-per-field projection at 24 459 and 51 719 chars against a 15 000
    budget, and the generic truncator then cut the JSON mid-structure. When even
    ONE row cannot fit, the rows yield entirely to the counted marker plus a
    pointer at the recoverable copy: the full set was already returned by the
    immediate ``waiting_on_user`` payload (staged whole to the task drive with a
    sha256 receipt when it spilled), and the run itself still holds it — an
    unparseable payload recovers nothing.
    """
    if not pending:
        return
    rows = list(pending)
    while rows:
        payload["pending_interactions"] = rows
        omitted = len(pending) - len(rows)
        if omitted:
            payload["interactions_omitted"] = omitted
        else:
            payload.pop("interactions_omitted", None)
        if len(json.dumps(payload, ensure_ascii=False, indent=2)) <= budget:
            return
        rows = rows[:-1]
    payload.pop("pending_interactions", None)
    payload["interactions_omitted"] = len(pending)
    payload["interactions_note"] = (
        "the pending question set could not fit this payload even one row at a "
        + ("time; the questions are still pending and the run keeps working"
           if payload.get("async_questions_only") is True else
           "time; the run is still PAUSED on it")
        + " — the full set was delivered by the "
        "immediate waiting_on_user return (staged to the task drive when it "
        "spilled), or re-read it with delegate_wait"
    )


def executor_observation(
    ctx: Any, run_id: str, advance: _Advance, detail: Dict[str, Any], entry: Any,
) -> Dict[str, Any]:
    """Latest typed actor in this owned run snapshot, never a liveness verdict.

    Read the original timeline, not its truncated prose/display tail. The
    summary route's observedModel belongs to a final attempt, so it cannot
    identify a later live/reviewer attempt. Current live detail supplies no
    per-attempt observed model; the requested model stays labelled as such.
    """
    from ouroboros.delegate_custody_usage import names_another_run
    from ouroboros.subagent_messages import executor_observation_meta

    task_id = str(getattr(ctx, "task_id", "") or "")
    if (getattr(entry, "task_id", None) != task_id
            or getattr(entry, "run_id", None) != run_id
            or names_another_run(detail, run_id)
            or detail.get("lastSeq") != advance.seq):
        return {}
    actor = next((row for row in reversed(_rows(detail))
                  if all(isinstance(row.get(key), str) and row[key]
                         for key in ("harnessId", "attemptId", "type"))), None)
    if actor is None:
        return {}
    attempt = getattr(ctx, "task_attempt", None)
    observation = {
        "task_id": task_id, "task_attempt": str(attempt) if attempt is not None else "",
        "run_id": run_id, "attempt_id": actor["attemptId"],
        "harness_id": actor["harnessId"], "phase": actor["type"], "revision": advance.seq,
    }
    if getattr(entry, "model", "") and getattr(entry, "route_id", None) == actor["harnessId"]:
        observation.update(model=entry.model, model_source="requested")
    return executor_observation_meta(observation, task_id=task_id, task_attempt=attempt)


def _hand_over(ctx: Any, frames: Any, what: str, meta: Any = dict, *, emit_fn: Any = None) -> bool:
    """Hand each frame of ``frames`` (a ``delegate_activity`` reader, not started yet) to the task's progress
    channel with ``meta()``, committing it only once handed over. Without a channel nothing is read, so retained
    frames stay pending for a delivery that has one (the body's feed always binds it). A broken channel, or one that
    answers False (it took nothing; None is a legacy acceptance), never aborts the caller or advances the cursor.
    True only when the reader ended with every frame it made handed over and committed."""
    from ouroboros import delegate_activity

    fn = emit_fn if emit_fn is not None else getattr(ctx, "emit_progress_fn", None)
    if not callable(fn):
        return False
    try:
        metadata = meta()
        for activity, commit in frames:
            if fn(delegate_activity.progress_text(activity), **metadata, delegated_activity=activity) is False:
                return False
            commit()
        return True
    except Exception:
        log.debug("delegated %s emit failed", what, exc_info=True)
        return False


def emit(ctx: Any, run_id: str, advance: _Advance, *,
         detail: Dict[str, Any], entry: Any, after_seq: int) -> None:
    """Publish the body's window advance as typed activity and its latest executor fact.

    ``Feed.window`` already selected the fallback for an engine without a readable journal.
    The activity owner replays unhanded frames before the window.
    """
    from ouroboros import delegate_activity

    def observed() -> Dict[str, Any]:
        observation = executor_observation(ctx, run_id, advance, detail, entry)
        return {"executor_observation": observation} if observation else {}
    with delegate_activity.handing_over(ctx, run_id):  # the speech thread may be handing over this run's words
        _hand_over(ctx, delegate_activity.window_observations(ctx, run_id, advance, after_seq=after_seq), "window",
                   observed)


def emit_stream(ctx: Any, run_id: str, read: Any, *, after_seq: int) -> bool:
    """Push the events of one journal read the body made (``delegate_feed``) to the live progress surface; True
    when the whole read was handed over (``_hand_over``)."""
    from ouroboros import delegate_activity

    with delegate_activity.handing_over(ctx, run_id):  # the window view may be handing over this run's words
        return _hand_over(ctx, delegate_activity.stream_observations(ctx, run_id, read, after=after_seq), "stream")


def emit_retained(ctx: Any, run_id: str) -> None:
    """Recover only what neither the bus nor history carried. If a newer put wins, retry framing the remaining
    retained ranges from their sources, outside the queue mutex; never trim the preview. An unreadable bus keeps
    the existing memo/cursor fallback, with no claim of global deduplication."""
    from ouroboros import delegate_activity
    from supervisor.event_observation import RetainedActivityPut, activity_spans, minus_spans, retained_activity_put

    fn = getattr(ctx, "emit_progress_fn", None)
    if not callable(fn):
        return
    snapshot, sampled, cuts = None, False, []
    raced = False

    def uncovered(task_id, spans):
        nonlocal snapshot, sampled
        if not sampled:
            snapshot, sampled = _uncarried(ctx, task_id, run_id, spans), True
        return None if snapshot is None else minus_spans(snapshot, cuts) if cuts else snapshot

    def deliver(text, *, delegated_activity):
        nonlocal raced
        source = delegated_activity["source"]
        if snapshot is None or source.get("kind") != "run_events" or not source.get("ref"):
            return fn(text, delegated_activity=delegated_activity)  # pending window or no source to re-frame
        offer = RetainedActivityPut((delegated_activity["task_id"], run_id))
        token = retained_activity_put.set(offer)
        try:
            accepted = fn(text, delegated_activity=delegated_activity)
        finally:
            retained_activity_put.reset(token)
        if offer.result is False or (offer.result is None and accepted is False):
            return False
        if offer.result:
            cuts.extend(offer.result)  # a conflict adds at least one seq that was in this candidate
            raced = True
            return False
        cuts.extend(activity_spans(delegated_activity))
        return True

    while True:
        with delegate_activity.handing_over(ctx, run_id):  # a feed beat may be handing over this run's words
            _hand_over(ctx, delegate_activity.retained_observations(ctx, run_id, uncovered), "retained",
                       emit_fn=deliver)
        if not raced:
            return
        raced = False


def _uncarried(ctx: Any, task_id: str, run_id: str, spans: List[Tuple[int, int]]) -> Optional[List[Tuple[int, int]]]:
    """The seqs of ``spans`` no frame of TASK's RUN carried: those the bus did not take, less those this task's own
    stored rows show (indexed, newest first, until none is left), or None when the bus cannot answer. Each row is
    decoded whole, a packed one too, and only its typed ``delegated_activity`` record names what it showed: its
    display text is never parsed for that. The rows are read only from the store as it is now: without waiting
    (``acquisition_budget(0)``) and never cutting one over (``existing_only``); a store not read proves nothing, so
    the rest replays."""
    from supervisor.event_observation import activity_spans, delivered_activity, minus_spans

    carried = delivered_activity(getattr(ctx, "event_queue", None), task_id, run_id)
    if carried is None:
        return None
    missing = minus_spans(spans, carried)  # the retained ranges joined once; a stored row only shrinks what is left
    if not missing:
        return missing
    try:
        from ouroboros import dialogue_store, store
        from ouroboros.delegate_custody import custody_root

        with store.acquisition_budget(0):
            for entry in dialogue_store.iter_probes(custody_root(ctx), "progress", (("task_id", task_id),),
                                                    newest_first=True, existing_only=True):
                record = entry.row.get("delegated_activity")
                if isinstance(record, dict) and record.get("task_id") == task_id and record.get("run_id") == run_id:
                    missing = minus_spans(missing, activity_spans(record))
                    if not missing:
                        break
    except Exception:
        log.debug("stored activity of %s could not be read", run_id, exc_info=True)
    return missing


def paused_note(pending_interactions: Optional[List[Dict[str, Any]]], async_only: bool = False) -> str:
    """The note of a run PAUSED on its own question(s): never "stuck" (owner 7=A /
    F13). Shared by the per-window payload and the wake, which keeps it when it
    drops the read's own keep-watching/cancel note. ``async_only`` (the whole set's
    fact, judged before any preview) names a run that keeps working instead."""
    if async_only:
        return ("The run is alive and KEEPS WORKING; the question(s) it asked are attention "
                "only and hold nothing (async_questions_only; see pending_interactions). "
                "Answer with delegate_answer when an answer would help — it reaches the "
                "agent as its next user message in this session —, escalate an "
                "above-authority question with the escalate verb (parent-first), or keep "
                f"waiting (call again) — {waiting_expiry_clause(pending_interactions, True)}. "
                "Do not cancel a run merely because it asked a question.")
    return ("The run is alive and PAUSED on the question(s) it already asked "
            "(waiting_on_user; see pending_interactions). Decide: answer with "
            "delegate_answer, escalate an above-authority question with the "
            "escalate verb (parent-first; the reply reaches your mailbox on a "
            "later round), or "
            f"keep waiting (call again) — {waiting_expiry_clause(pending_interactions)}. "
            "Do not cancel a run merely because it asked a question.")


def message_journal_receipt(ctx: Any, result: Any) -> Any:
    """Attach peer journal rows at the ordinary receipt boundary, never a wake.

    Receipts may repeat rows by message_id. No read cursor or ACK advances
    here, so losing a receipt before transcript insertion loses no message.
    The existing wake renderer retains oversized receipts before projecting.
    """
    from ouroboros.delegate_message_store import journal
    from ouroboros.delegate_shared import delegate_payload, delegate_result
    from ouroboros.tool_capabilities import tool_result_limit

    payload = delegate_payload(result)
    run_id = str(payload.get("run_id") or "")
    if not run_id or payload.get("message_id") or payload.get("ok") is False:
        return result
    rows = []
    try:
        rows = journal(ctx, run_id)
    except Exception:
        payload["peer_messages_delivery"] = {"complete": False, "reason": "journal_unavailable"}
    else:
        if not rows:
            return result
        payload["peer_messages"] = rows
    if len(json.dumps(payload, ensure_ascii=False, indent=2)) > tool_result_limit("delegate_wait"):
        from ouroboros.delegate_supervision import _render_wake_payload

        payload = delegate_payload(_render_wake_payload(ctx, payload))
        if "wake_delivery" in payload and rows:
            payload["wake_delivery"]["note"] = (
                f"Full receipt and {len(rows)} peer messages at source. Read before relying on omitted detail.")
    return delegate_result(payload, meta=result.meta)


# What this task's own ending does to an open run (``delegate_custody_reconcile._owner_terminal_is_deliberate`` and
# the maintenance sweep's spared handles), said where the run's state is read, before its owner chooses to end
# (audit 11.11, item 18: a fact at its birth, not a return at the finish door).
OWNER_END = ("If this task ends while this run is open (finish, stop, a failure it declares, a cancel, or a wrap-up at "
             "a deadline, budget or round limit), the next custody pass cancels the run (owner_task_gone); a provider "
             "or worker death of this task, or a task kept waiting for its human's answer, spares it.")


def present_payload(
    *,
    run_id: str,
    state: str,
    last_seq: int,
    moved: bool,
    elapsed_seconds: Optional[int],
    max_seconds: Optional[int],
    waiting_on_user: bool,
    detail: Dict[str, Any],
    budget: int,
    pending_interactions: Optional[List[Dict[str, Any]]] = None,
    async_questions_only: Optional[bool] = None,
    facts: str = "",
    stage: Optional[Callable[[List[Dict[str, Any]]], Dict[str, Any]]] = None,
    source: Optional[Callable[[Any], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """A live run's present state, as the one read of a ``delegate_wait`` wake found it, with what that
    read's timeline snapshot reports of its tool rows and compactions (``observed_activity``: ``facts``, ``stage``)
    in the room its other facts leave inside the envelope headroom the question payload keeps (``fit_activity``);
    when the questions fill that room, the activity's state still says where ``source``
    (``activity_source(view=True)``) keeps this read's whole view, the wake spilling whole if it must.

    ``moved``: its journal went past the wake's cursor, so the run's timeline tail rides
    along (``progress``); otherwise ``no_progress``. A question the model already saw keeps
    riding beside ``waiting_on_user`` (``pending_interactions``, the caller's BOUNDED
    projection), so a nanny that escalated it is re-shown what the run is paused on. It is
    MEASURED into the payload's whole ``budget`` (``_fitted_pending``), before the activity
    takes any room: per-field bounds alone left a many-question set at 24k/51k chars against a
    15k budget.

    ``async_questions_only`` is the fact about the WHOLE pending set; omitted, it is judged on
    the full ``detail`` (``claudexor_observation.question_attention``), never on
    ``pending_interactions``, a bounded preview that may shed the only blocking row. Present,
    the run keeps working: its questions hold nothing (the wake's note says so, ``paused_note``).

    A linked Ouroboros that holds its question or answer there now (``summary.peerHold``,
    ``gateways/peer.py``) rides as ``held_there`` with its next step.
    """
    payload: Dict[str, Any] = {
        "status": "progress" if moved else "no_progress",
        "run_id": run_id,
        "state": state,
        "last_seq": last_seq,
        "elapsed_seconds": elapsed_seconds,
        "max_seconds": max_seconds,
        "waiting_on_user": waiting_on_user,
        "owner_end": OWNER_END,
    }
    if async_questions_only is None:
        from ouroboros.gateways.claudexor_observation import question_attention

        async_questions_only = waiting_on_user and question_attention(detail)[1]
    if waiting_on_user and async_questions_only:
        payload["async_questions_only"] = True  # absent keeps the old meaning: a question holds the run
    if waiting_on_user:
        # The flat route fact of the immediate waiting payload: an answer resumes THIS session.
        from ouroboros.delegate_interactions import SAME_SESSION_CONTINUATION

        payload["continuation"] = SAME_SESSION_CONTINUATION["continuation"]
    if moved:
        payload["timeline_tail"] = timeline_tail(detail)
    else:
        payload["reason"] = "non_terminal_and_no_new_session_events_since_cursor"
    from ouroboros.delegate_custody_usage import summary_of
    from ouroboros.delegate_output import _PAYLOAD_ENVELOPE_HEADROOM

    _fitted_pending(payload, list(pending_interactions or []), budget)
    if isinstance(hold := summary_of(detail).get("peerHold"), dict):
        payload["held_there"] = dict(hold)
    whole = observed_activity(detail, facts=facts, stage=stage)  # the same read, in the room left
    fit_activity(payload, whole, lambda: compact_activity(whole, stage), budget - _PAYLOAD_ENVELOPE_HEADROOM,
                 "withheld_for_room", source=source)
    return payload
